"""The likeliest token of a few rows from a sketch of the output head. See ``gguf_screened_head.hip``."""

from __future__ import annotations

import ctypes
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.registry import KernelKey, register
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

_SOURCE = Path(__file__).with_name("gguf_screened_head.hip")
SCREENED_HEAD_VARIANT = "two_signs_k2048"
SCREENED_HEAD_BF16_VARIANT = "two_signs_bf16"
SCREENED_HEAD_ROWS = 16


@dataclass(frozen=True)
class _Format:
    """Rows of an output head, and the inputs that its kernels read."""

    bits: int
    features: int
    input_bytes: int  # per value: FP32 or BF16

    @classmethod
    def of(cls, quant: str, features: int) -> _Format:
        if quant == "gguf_q6_k" and features == 2048:
            return cls(6, features, 4)
        if quant == "bf16" and 0 < features <= 4096:
            return cls(16, features, 2)
        raise ValueError(f"no screened head for {quant} rows of {features} features")

    @property
    def signs(self) -> int:
        return 2048 if self.features <= 2048 else 4096

    @property
    def row_bytes(self) -> int:
        return self.features // 256 * 210 if self.bits == 6 else self.features * 2

    def values(self, raw: np.ndarray) -> np.ndarray:
        if self.bits == 6:
            return dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K)
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def k_wave_flag() -> str:
    """A define that makes the shared row decoder a part of the build key."""

    digest = hashlib.sha256(_SOURCE.with_name("gguf_k_wave.h").read_bytes()).hexdigest()
    return f"-DGGUF_K_WAVE_HASH={digest}"


def build_gguf_screened_head(*, quant: str = "gguf_q6_k", features: int = 2048, profile: str = "decode",
                             load: bool = True, **kwargs):
    form = _Format.of(quant, features)
    flags, name = [k_wave_flag()], "gguf_screened_head.so"
    if form.bits != 6:
        flags += [f"-DHEAD_BITS={form.bits}", f"-DHEAD_FEATURES={features}"]
        name = f"screened_head_{quant}_{features}.so"
    return build_hip(sources=[_SOURCE], family="gguf_screened_head", profile=profile,
                     output_name=name, extra_flags=flags, load=load, **kwargs)


class _Owner:
    """Device buffers that are freed once, the last one first."""

    def __init__(self, quant: str, features: int, runtime: HipRuntime | None) -> None:
        self.runtime = runtime or get_hip_runtime()
        self.quant, self.form = quant, _Format.of(quant, features)
        self._library = build_gguf_screened_head(quant=quant, features=features, load=True)
        self._buffers: list[DeviceBuffer] = []

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self._buffers)

    def _sizes(self, vocabulary: int, rows: int) -> tuple[list[int], int]:
        """Bytes of the sketch's 4 buffers and of a user's 7, and the tokens that a row may keep."""

        sizes = (ctypes.c_int64 * 11)()
        kept = self._library.hipengine_gguf_screened_head_bytes(ctypes.c_int64(vocabulary), ctypes.c_int64(rows), sizes)
        return [int(size) for size in sizes], int(kept)

    def _call(self, name: str, pointers: tuple, numbers: tuple, stream: int) -> None:
        fn = getattr(self._library, "hipengine_gguf_screened_head" + name)
        fn.argtypes = [ctypes.c_void_p] * len(pointers) + [ctypes.c_int64] * len(numbers) + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        error = fn(*pointers, *numbers, stream)
        if error != HIP_SUCCESS:
            raise HipError(error, f"screened head: {self.runtime.error_string(error)}")

    def close(self) -> None:
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()


class HeadSketch(_Owner):
    """Two signs per weight of an output head. It belongs to the weights, and any number of heads can use it."""

    def __init__(self, weights_ptr: int, *, quant: str, vocabulary: int, features: int = 2048,
                 runtime: HipRuntime | None = None) -> None:
        super().__init__(quant, features, runtime)
        self.weights_ptr, self.vocabulary = weights_ptr, int(vocabulary)
        try:
            self._mean = self._own(self.form.signs * 4)
            copy_host_array_to_device(self._mean, self._common_direction(), runtime=self.runtime)
            signs = [self._own(size).ptr for size in self._sizes(self.vocabulary, 1)[0][:4]]
            self.pointers = (weights_ptr, self._mean.ptr, *signs)
            self._call("_sketch", self.pointers, (self.form.bits, self.vocabulary), 0)
        except BaseException:
            self.close()
            raise

    def _common_direction(self) -> np.ndarray:
        """The mean of 64 groups of 64 rows. Any direction is correct, and one that many rows share helps."""

        count, row_bytes = min(64, self.vocabulary), self.form.row_bytes
        total = np.zeros(self.form.features, dtype=np.float64)
        for first in np.linspace(0, self.vocabulary - count, 64, dtype=np.int64).tolist():
            raw = np.empty((count, row_bytes), dtype=np.uint8)
            copy_device_to_host(host_array_ptr(raw), DeviceBuffer(self.weights_ptr + first * row_bytes, raw.nbytes),
                                raw.nbytes, runtime=self.runtime)
            total += self.form.values(raw).sum(axis=0, dtype=np.float64)
        length = float(np.linalg.norm(total))
        if not np.isfinite(length):
            raise ValueError("the output head has values that are not finite")
        return np.pad(total / length if length else total, (0, self.form.signs - len(total))).astype(np.float32)


class ScreenedHead(_Owner):
    """The launches that find likely tokens with a sketch, and their scratch for up to ``rows`` rows at once.

    They run kernels only, always the same for a number of rows, so they can be recorded. More than
    ``SCREENED_HEAD_ROWS`` rows run one part after the other, each with results of its own.
    """

    ROOM = 1 << 19  # Tokens that the first sign may leave in a pass: about 600 per input, and 79,000 at most seen.
    DEVIATIONS = 6.5  # How far a bound lies above its estimate where the result has to be right.
    DRAFT_DEVIATIONS = 1.0  # The same for proposals: 99.9% of the best 16 are found, and the target checks them.

    def __init__(self, sketch: HeadSketch, rows: int) -> None:
        if rows < 1:
            raise ValueError("a screened head needs at least one row")
        super().__init__(sketch.quant, sketch.form.features, sketch.runtime)
        self.sketch, self.rows = sketch, int(rows)
        self._stride = self.form.features * self.form.input_bytes
        try:
            sizes, self._most_kept = self._sizes(sketch.vocabulary, min(self.rows, SCREENED_HEAD_ROWS))
            self._result_bytes = sizes[8]
            sizes[8] *= (self.rows + SCREENED_HEAD_ROWS - 1) // SCREENED_HEAD_ROWS
            (self._queries, self._upper, self._nominees, self._exact, self._results, self._kept,
             self._logits) = map(self._own, sizes[4:])
            self._list = self._own(self.ROOM * 4)
        except BaseException:
            self.close()
            raise

    def _launch(self, x_ptr: int, rows: int, deviations: float, lists: tuple[int, int, int], stream: int, part: int = 0) -> None:
        sketch = self.sketch
        self._call("", (x_ptr, *sketch.pointers, self._queries.ptr, self._upper.ptr, self._nominees.ptr,
                        self._exact.ptr, self._list.ptr, self._kept.ptr, self._results.ptr + part * self._result_bytes, *lists),
                   (self.form.bits, sketch.vocabulary, rows, self.ROOM, round(100 * deviations)), stream)

    def launch(self, x_ptr: int, rows: int, *, stream: int = 0) -> None:
        """Find the likeliest token after each of ``rows`` inputs of the head, for ``tokens`` to read."""

        if not 1 <= rows <= self.rows:
            raise ValueError(f"this screened head has room for {self.rows} rows, got {rows}")
        for part, first in enumerate(range(0, rows, SCREENED_HEAD_ROWS)):
            self._launch(x_ptr + first * self._stride, min(SCREENED_HEAD_ROWS, rows - first), self.DEVIATIONS,
                         (0, 0, 0), stream, part)

    def shortlist(self, x_ptr: int, rows: int, ids_ptr: int, values_ptr: int, *, stream: int = 0) -> None:
        """Write the 16 likeliest tokens after each input, best first, as ``int32`` and their FP32 logits.

        They are proposals, which may lack a token now and then. Any number of rows runs
        in parts.
        """

        most = min(self.rows, SCREENED_HEAD_ROWS)
        for first in range(0, rows, most):
            self._launch(x_ptr + first * self._stride, min(most, rows - first), self.DRAFT_DEVIATIONS,
                         (self._logits.ptr, ids_ptr + first * 64, values_ptr + first * 64), stream)

    def bounds(self, row: int) -> int:
        """Where the last launch of up to 16 rows left FP32 upper bounds of all logits of a row."""

        return self._upper.ptr + row * -(-self.sketch.vocabulary // 32) * 32 * 4

    @property
    def result(self) -> tuple[int, int]:
        """Where the last launch left what ``tokens`` reads."""

        return self._results.ptr, self._results.nbytes

    def tokens(self, rows: int) -> np.ndarray | None:
        """What the last ``launch`` found, or None if more tokens could win than there was room for.

        The caller then needs the full head.
        """

        parts = (rows + SCREENED_HEAD_ROWS - 1) // SCREENED_HEAD_ROWS
        words = np.empty((parts, self._result_bytes // 4), dtype=np.uint32)
        copy_device_to_host(host_array_ptr(words), self._results, words.nbytes, runtime=self.runtime)
        self.candidates = int(words[:, 2 * SCREENED_HEAD_ROWS].max())
        left = words[:, 2 * SCREENED_HEAD_ROWS + 2:][:, :SCREENED_HEAD_ROWS].reshape(-1)[:rows]
        self.left = int(left.sum())
        if self.candidates > self.ROOM or int(left.max()) > self._most_kept:
            return None
        return (~words[:, :2 * SCREENED_HEAD_ROWS:2].reshape(-1)[:rows]).astype(np.int64)


def register_gguf_screened_head_kernels(*, replace: bool = False) -> None:
    for quant, variant in (("gguf_q6_k", SCREENED_HEAD_VARIANT), ("bf16", SCREENED_HEAD_BF16_VARIANT)):
        register(KernelKey("hip_gfx1100", "head_sketch", quant, variant), HeadSketch, replace=replace)


register_gguf_screened_head_kernels()

__all__ = ["HeadSketch", "SCREENED_HEAD_BF16_VARIANT", "SCREENED_HEAD_ROWS", "SCREENED_HEAD_VARIANT", "ScreenedHead", "build_gguf_screened_head", "k_wave_flag",
           "register_gguf_screened_head_kernels"]
