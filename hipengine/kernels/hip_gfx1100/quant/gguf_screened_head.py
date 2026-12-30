"""The likeliest token of a few rows from a sketch of the output head. See ``gguf_screened_head.hip``."""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.registry import KernelKey, register
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

_SOURCE = Path(__file__).with_name("gguf_screened_head.hip")
SCREENED_HEAD_VARIANT = "sign_sketch_argmax_k2048"
SCREENED_HEAD_ROWS = 16
_FEATURES = 2048
_QUANTS = {"gguf_q6_k": (6, 210, GGMLQuantizationType.Q6_K)}


def k_wave_flag() -> str:
    """A define that makes the shared row decoder a part of the build key."""

    digest = hashlib.sha256(_SOURCE.with_name("gguf_k_wave.h").read_bytes()).hexdigest()
    return f"-DGGUF_K_WAVE_HASH={digest}"


def build_gguf_screened_head(*, profile: str = "decode", load: bool = True, **kwargs):
    return build_hip(sources=[_SOURCE], family="gguf_screened_head", profile=profile,
                     output_name="gguf_screened_head.so", extra_flags=[k_wave_flag()], load=load, **kwargs)


class ScreenedHead:
    """The sketch of one output head, and the launches that find the likeliest tokens with it.

    ``launch`` runs kernels only, always the same for a number of rows, so it can be recorded. ``tokens``
    reads what the last launch found, or None if more rows could win than there was room for. The caller
    then needs the full head.
    """

    ROOM = 1 << 19  # Rows that may be left over in a pass. One input leaves about 600, and 38,000 at most seen.

    def __init__(self, weights_ptr: int, *, quant: str, vocabulary: int, rows: int, runtime: HipRuntime | None = None):
        self.bits, block_bytes, kind = _QUANTS[quant]
        if not 1 <= rows <= SCREENED_HEAD_ROWS:
            raise ValueError(f"a screened head takes 1 to {SCREENED_HEAD_ROWS} rows")
        self.weights_ptr, self.vocabulary, self.rows = weights_ptr, int(vocabulary), int(rows)
        self.runtime = runtime or get_hip_runtime()
        self._library = build_gguf_screened_head(load=True)
        self._buffers: list[DeviceBuffer] = []
        sizes = (ctypes.c_int64 * 9)()
        self._library.hipengine_gguf_screened_head_bytes(ctypes.c_int64(vocabulary), ctypes.c_int64(rows), sizes)
        try:
            self._mean = self._own(_FEATURES * 4)
            (self._signs, self._about, self._queries, self._upper, self._nominees, self._exact,
             self._results, self._seconds, self._closer) = (self._own(int(size)) for size in sizes)
            self._list, self._kept = self._own(self.ROOM * 4), self._own(self.ROOM * 4)
            row_bytes = _FEATURES // 256 * block_bytes
            copy_host_array_to_device(self._mean, self._common_direction(row_bytes, kind), runtime=self.runtime)
            self._call("sketch", (weights_ptr, self._mean.ptr, self._signs.ptr, self._about.ptr, self._seconds.ptr,
                                  self._closer.ptr), (self.bits, self.vocabulary), 0)
        except BaseException:
            self.close()
            raise

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    def _common_direction(self, row_bytes: int, kind: GGMLQuantizationType) -> np.ndarray:
        """The mean of 64 groups of 64 rows. Any direction is correct, and one that many rows share helps."""

        count = min(64, self.vocabulary)
        total = np.zeros(_FEATURES, dtype=np.float64)
        for first in np.linspace(0, self.vocabulary - count, 64, dtype=np.int64).tolist():
            raw = np.empty((count, row_bytes), dtype=np.uint8)
            copy_device_to_host(host_array_ptr(raw), DeviceBuffer(self.weights_ptr + first * row_bytes, raw.nbytes),
                                raw.nbytes, runtime=self.runtime)
            total += dequantize_gguf_data(raw, kind).sum(axis=0, dtype=np.float64)
        length = float(np.linalg.norm(total))
        if not np.isfinite(length):
            raise ValueError("the output head has values that are not finite")
        return (total / length if length else total).astype(np.float32)

    def _call(self, name: str, pointers: tuple, numbers: tuple, stream: int) -> None:
        fn = getattr(self._library, "hipengine_gguf_screened_head" + (f"_{name}" if name else ""))
        fn.argtypes = [ctypes.c_void_p] * len(pointers) + [ctypes.c_int64] * len(numbers) + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        error = fn(*pointers, *numbers, stream)
        if error != HIP_SUCCESS:
            raise HipError(error, f"screened head: {self.runtime.error_string(error)}")

    def launch(self, x_ptr: int, rows: int, *, stream: int = 0) -> None:
        """Find the likeliest tokens after ``rows`` FP32 inputs of the head."""

        if not 1 <= rows <= self.rows:
            raise ValueError(f"this screened head has room for {self.rows} rows, got {rows}")
        self._call("", (x_ptr, self.weights_ptr, self._mean.ptr, self._signs.ptr, self._about.ptr, self._seconds.ptr,
                        self._closer.ptr, self._queries.ptr, self._upper.ptr, self._nominees.ptr, self._exact.ptr,
                        self._list.ptr, self._kept.ptr, self._results.ptr),
                   (self.bits, self.vocabulary, rows, self.ROOM), stream)

    @property
    def result(self) -> tuple[int, int]:
        """Where the last launch left what ``tokens`` reads."""

        return self._results.ptr, self._results.nbytes

    def tokens(self, rows: int) -> np.ndarray | None:
        words = np.empty(SCREENED_HEAD_ROWS + 2, dtype=np.uint64)
        copy_device_to_host(host_array_ptr(words), self._results, words.nbytes, runtime=self.runtime)
        self.candidates, self.left = int(words[-2] & 0xFFFFFFFF), int(words[-1] & 0xFFFFFFFF)
        if self.candidates > self.ROOM:
            return None
        return (~words[:rows] & 0xFFFFFFFF).astype(np.int64)

    def close(self) -> None:
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()


def register_gguf_screened_head_kernels(*, replace: bool = False) -> None:
    for quant in _QUANTS:
        register(KernelKey("hip_gfx1100", "lm_head_argmax", quant, SCREENED_HEAD_VARIANT), ScreenedHead, replace=replace)


register_gguf_screened_head_kernels()

__all__ = ["SCREENED_HEAD_ROWS", "SCREENED_HEAD_VARIANT", "ScreenedHead", "build_gguf_screened_head", "k_wave_flag",
           "register_gguf_screened_head_kernels"]
