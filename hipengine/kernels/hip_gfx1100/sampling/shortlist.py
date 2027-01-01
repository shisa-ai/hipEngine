"""The tokens near the best score of each row, and the weight of the whole row. See ``shortlist.hip``."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.registry import KernelKey, register

SHORTLIST_VARIANT = "near_best_f32"
_SOURCE = Path(__file__).with_name("shortlist.hip")
_PARTS = 8
_ROW = np.dtype([("best", "<f4"), ("listed", "<u4"), ("weight", "<f4", (_PARTS,))])
_TOKEN = np.dtype([("id", "<i4"), ("score", "<f4")])


def build_shortlist(*, profile: str = "decode", load: bool = True, **kwargs):
    return build_hip(sources=[_SOURCE], family="sampling_shortlist", profile=profile,
                     output_name="shortlist.so", load=load, **kwargs)


@dataclass(frozen=True)
class Shortlist:
    """The tokens of one row whose weight ``exp((score - best) / temperature)`` is at least ``exp(-margin)``."""

    ids: np.ndarray  # The best first, and the lower id first where scores are equal.
    scores: np.ndarray
    weight: float  # Of all tokens, listed or not.
    temperature: float
    margin: float
    vocabulary: int
    error: float  # How far the weight may be off.


class ShortlistKernel:
    """Lists the likely tokens of up to ``rows`` rows of FP32 scores that are on the device."""

    ROOM = 2048  # Tokens per row. A flatter row has no list.
    MARGIN = 10.0

    def __init__(self, vocabulary: int, rows: int, *, runtime: HipRuntime | None = None) -> None:
        if vocabulary < 1 or rows < 1:
            raise ValueError("a shortlist needs at least one token and one row")
        self.runtime = runtime or get_hip_runtime()
        self.vocabulary, self.rows = int(vocabulary), int(rows)
        self._launch = build_shortlist(load=True).hipengine_score_shortlist
        self._launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3 + [ctypes.c_float, ctypes.c_void_p]
        self._launch.restype = ctypes.c_int
        self._head = self.rows * _ROW.itemsize  # The lists follow the rows.
        sizes = {"bests": rows * _PARTS * 4, "temperatures": rows * 4, "result": self._head + rows * self.ROOM * _TOKEN.itemsize}
        self._buffers: dict[str, DeviceBuffer] = {}
        self._temperatures: tuple[float, ...] = ()
        try:
            for name, size in sizes.items():
                self._buffers[name] = malloc(size, runtime=self.runtime)
        except BaseException:
            self.close()
            raise

    def __call__(self, scores_ptr: int, temperatures: Sequence[float], *, stream: int = 0) -> list[Shortlist | None]:
        """The list of each row, or None if too many tokens are near its best one."""

        rows, wanted = len(temperatures), tuple(float(value) for value in temperatures)
        if not 1 <= rows <= self.rows:
            raise ValueError(f"this shortlist has room for {self.rows} rows, got {rows}")
        if not all(value > 0.0 for value in wanted):
            raise ValueError("a shortlist needs positive temperatures")
        if wanted != self._temperatures:
            self._temperatures = ()
            inverse = np.asarray([1.0 / max(value, 1e-6) for value in wanted], dtype=np.float32)
            copy_host_array_to_device(self._buffers["temperatures"], inverse, runtime=self.runtime)
            self._temperatures = wanted
        result = self._buffers["result"]
        error = self._launch(scores_ptr, self._buffers["bests"].ptr, self._buffers["temperatures"].ptr, result.ptr,
                             result.ptr + self._head, rows, self.vocabulary, self.ROOM, self.MARGIN, stream)
        if error != HIP_SUCCESS:
            raise HipError(error, f"shortlist: {self.runtime.error_string(error)}")
        host = np.empty(self._head + rows * self.ROOM * _TOKEN.itemsize, dtype=np.uint8)
        copy_device_to_host(host_array_ptr(host), result, host.nbytes, runtime=self.runtime)
        lists = host[self._head:].view(_TOKEN).reshape(rows, self.ROOM)
        return [self._row(row, tokens, temperature)
                for row, tokens, temperature in zip(host[:self._head].view(_ROW), lists, wanted)]

    def _row(self, row: np.void, tokens: np.ndarray, temperature: float) -> Shortlist | None:
        weight, listed = float(row["weight"].sum(dtype=np.float64)), int(row["listed"])
        if not np.isfinite(weight) or not np.isfinite(row["best"]):
            raise ValueError("the scores of a row are not finite")
        if listed > self.ROOM:
            return None
        order = np.lexsort((tokens["id"][:listed], -tokens["score"][:listed]))
        return Shortlist(tokens["id"][order].astype(np.int64), tokens["score"][order].astype(np.float64), weight,
                         temperature, self.MARGIN, self.vocabulary, 1e-5 * weight)  # The device adds in FP32.

    def close(self) -> None:
        while self._buffers:
            name = next(reversed(self._buffers))
            free(self._buffers[name], runtime=self.runtime)
            del self._buffers[name]


def register_shortlist_kernels(*, replace: bool = False) -> None:
    register(KernelKey("hip_gfx1100", "score_shortlist", "f32", SHORTLIST_VARIANT), ShortlistKernel, replace=replace)


register_shortlist_kernels()

__all__ = ["SHORTLIST_VARIANT", "Shortlist", "ShortlistKernel", "build_shortlist", "register_shortlist_kernels"]
