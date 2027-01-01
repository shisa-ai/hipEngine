"""The likeliest token of a few rows from a sketch of the output head. See ``gguf_screened_head.hip``."""

from __future__ import annotations

import ctypes
import hashlib
from functools import partial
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
SCREENED_HEAD_ROWS = 16
SHORTLIST = 16  # Tokens that ``ScreenedHead.shortlist`` lists for a row.
WIDTHS = (2048, 2560)  # Of the heads that there are kernels for.
_QUANTS = {  # The kernels' number for the format, the bytes of 256 weights, and the format.
    "gguf_q6_k": (6, 210, GGMLQuantizationType.Q6_K), "gguf_q8_0": (8, 8 * 34, GGMLQuantizationType.Q8_0)}


def variant(width: int) -> str:
    return f"two_signs_k{width}"


def k_wave_flag() -> str:
    """A define that makes the shared row decoder a part of the build key."""

    digest = hashlib.sha256(_SOURCE.with_name("gguf_k_wave.h").read_bytes()).hexdigest()
    return f"-DGGUF_K_WAVE_HASH={digest}"


def build_gguf_screened_head(*, width: int = 2048, bits: int = 6, profile: str = "decode", load: bool = True, **kwargs):
    return build_hip(sources=[_SOURCE], family="gguf_screened_head", profile=profile,
                     output_name="gguf_screened_head.so", load=load,
                     extra_flags=[k_wave_flag(), f"-DSKETCH_WIDTH={width}", f"-DSKETCH_BITS={bits}"], **kwargs)


class _Owner:
    """Device buffers that are freed once, the last one first."""

    def __init__(self, runtime: HipRuntime | None, *, width: int, bits: int) -> None:
        self.runtime = runtime or get_hip_runtime()
        self._library = build_gguf_screened_head(width=width, bits=bits, load=True)
        self._buffers: list[DeviceBuffer] = []

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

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

    def __init__(self, weights_ptr: int, *, quant: str, vocabulary: int, width: int = 2048,
                 runtime: HipRuntime | None = None) -> None:
        self.bits, block_bytes, kind = _QUANTS[quant]
        super().__init__(runtime, width=width, bits=self.bits)
        self.weights_ptr, self.vocabulary, self.width = weights_ptr, int(vocabulary), int(width)
        try:
            self._mean = self._own(self.width * 4)
            row_bytes = self.width // 256 * block_bytes
            copy_host_array_to_device(self._mean, self._common_direction(row_bytes, kind), runtime=self.runtime)
            signs = [self._own(size).ptr for size in self._sizes(self.vocabulary, 1)[0][:4]]
            self.pointers = (weights_ptr, self._mean.ptr, *signs)
            self._call("_sketch", self.pointers, (self.bits, self.vocabulary), 0)
        except BaseException:
            self.close()
            raise

    def _common_direction(self, row_bytes: int, kind: GGMLQuantizationType) -> np.ndarray:
        """The mean of 64 groups of 64 rows. Any direction is correct, and one that many rows share helps."""

        count = min(64, self.vocabulary)
        total = np.zeros(self.width, dtype=np.float64)
        for first in np.linspace(0, self.vocabulary - count, 64, dtype=np.int64).tolist():
            raw = np.empty((count, row_bytes), dtype=np.uint8)
            copy_device_to_host(host_array_ptr(raw), DeviceBuffer(self.weights_ptr + first * row_bytes, raw.nbytes),
                                raw.nbytes, runtime=self.runtime)
            total += dequantize_gguf_data(raw, kind).sum(axis=0, dtype=np.float64)
        length = float(np.linalg.norm(total))
        if not np.isfinite(length):
            raise ValueError("the output head has values that are not finite")
        return (total / length if length else total).astype(np.float32)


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
        super().__init__(sketch.runtime, width=sketch.width, bits=sketch.bits)
        self.sketch, self.rows = sketch, int(rows)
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

    def _launch(self, x_ptr: int, rows: int, deviations: float, lists: tuple[int, int, int], stream: int, part: int = 0,
                vocabulary: int | None = None) -> None:
        sketch = self.sketch
        self._call("", (x_ptr, *sketch.pointers, self._queries.ptr, self._upper.ptr, self._nominees.ptr,
                        self._exact.ptr, self._list.ptr, self._kept.ptr, self._results.ptr + part * self._result_bytes, *lists),
                   (sketch.bits, vocabulary or sketch.vocabulary, rows, self.ROOM, round(100 * deviations)), stream)

    def launch(self, x_ptr: int, rows: int, *, stream: int = 0) -> None:
        """Find the likeliest token after each of ``rows`` FP32 inputs of the head, for ``tokens`` to read."""

        if not 1 <= rows <= self.rows:
            raise ValueError(f"this screened head has room for {self.rows} rows, got {rows}")
        for part, first in enumerate(range(0, rows, SCREENED_HEAD_ROWS)):
            self._launch(x_ptr + first * self.sketch.width * 4, min(SCREENED_HEAD_ROWS, rows - first), self.DEVIATIONS,
                         (0, 0, 0), stream, part)

    def shortlist(self, x_ptr: int, rows: int, ids_ptr: int, values_ptr: int, *, stream: int = 0,
                  vocabulary: int | None = None) -> None:
        """Write the 16 likeliest tokens after each input, best first, as ``int32`` and their FP32 logits.

        They are proposals, which may lack a token now and then. Any number of rows runs
        in parts. With ``vocabulary`` only so many first tokens are looked at, in groups of 32.
        """

        if vocabulary is not None and (not SHORTLIST <= vocabulary <= self.sketch.vocabulary or vocabulary % 32):
            raise ValueError(f"no shortlist of the first {vocabulary} of {self.sketch.vocabulary} tokens")

        most = min(self.rows, SCREENED_HEAD_ROWS)
        for first in range(0, rows, most):
            self._launch(x_ptr + first * self.sketch.width * 4, min(most, rows - first), self.DRAFT_DEVIATIONS,
                         (self._logits.ptr, ids_ptr + first * 64, values_ptr + first * 64), stream, vocabulary=vocabulary)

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
    for quant in _QUANTS:
        for width in WIDTHS:
            register(KernelKey("hip_gfx1100", "head_sketch", quant, variant(width)), partial(HeadSketch, width=width),
                     replace=replace)


register_gguf_screened_head_kernels()

__all__ = ["HeadSketch", "SCREENED_HEAD_ROWS", "SCREENED_HEAD_VARIANT", "ScreenedHead", "build_gguf_screened_head", "k_wave_flag",
           "register_gguf_screened_head_kernels", "variant"]
