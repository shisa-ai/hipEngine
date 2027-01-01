"""The likeliest tokens of a few rows from a sketch of the output head. See ``gguf_screened_head.hip``."""

from __future__ import annotations

import ctypes
import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.hip_gfx1100.sampling.shortlist import Shortlist
from hipengine.kernels.registry import KernelKey, register
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from hipengine.quant.gguf_t16 import unpack_gguf_q6_k_tile16, unpack_gguf_q6_k_tile16_qmicro_planar

_SOURCE = Path(__file__).with_name("gguf_screened_head.hip")
SCREENED_HEAD_BF16_VARIANT = "two_signs_bf16"
SCREENED_HEAD_ROWS = 16
SHORTLIST = 16  # Tokens that ``ScreenedHead.shortlist`` lists for a row.
_R = SCREENED_HEAD_ROWS
_RESULTS = np.dtype([("best", "<u8", _R), ("candidates", "<u4"), ("room", "<u4"), ("left", "<u4", _R),
                     ("floor", "<f4", _R), ("base", "<f4", _R), ("rest", "<u8", (_R, 3))])
_BLOCKS = {  # Quants in blocks: the kernels' number for it, the bytes of 256 weights, the format, and how tiles are read.
    "gguf_q6_k": (6, 210, GGMLQuantizationType.Q6_K, None), "gguf_q8_0": (8, 8 * 34, GGMLQuantizationType.Q8_0, None),
    "gguf_q6_k_t16_v1": (6, 210, GGMLQuantizationType.Q6_K, unpack_gguf_q6_k_tile16),
    "gguf_q6_k_t16_qmicro_planar_v1": (6, 210, GGMLQuantizationType.Q6_K, unpack_gguf_q6_k_tile16_qmicro_planar)}
_TILES = {None: 0, unpack_gguf_q6_k_tile16: 1, unpack_gguf_q6_k_tile16_qmicro_planar: 2}  # What the build calls them.
_BLOCK_SIGNS = {2048: 2048, 2304: 2560, 2560: 2560, 2816: 3072, 5120: 5120}  # Of a row with so many weights in blocks.
_NEAR = np.dtype([("token", "<i4"), ("logit", "<f4")])


@dataclass(frozen=True)
class _Format:
    """Rows of an output head, and the inputs that its kernels read."""

    bits: int
    features: int
    signs: int  # per row, and the values that are turned for them
    input_bytes: int  # per value: FP32 or BF16
    row_bytes: int
    blocks: GGMLQuantizationType | None = None
    unpack: Callable[[np.ndarray], np.ndarray] | None = None  # From tiles of 16 rows.

    @classmethod
    def of(cls, quant: str, features: int, inputs: str | None = None) -> _Format:
        inputs = inputs or ("bf16" if quant == "bf16" else "f32")
        if inputs not in ("f32", "bf16"):
            raise ValueError(f"no screened head for {inputs} inputs")
        input_bytes = 2 if inputs == "bf16" else 4
        if quant in _BLOCKS and features in _BLOCK_SIGNS:
            bits, block_bytes, kind, unpack = _BLOCKS[quant]
            return cls(bits, features, _BLOCK_SIGNS[features], input_bytes, features // 256 * block_bytes, kind, unpack)
        if quant == "bf16" and 0 < features <= 4096:
            return cls(16, features, next(signs for signs in (2048, 2560, 4096) if features <= signs), input_bytes, features * 2)
        raise ValueError(f"no screened head for {quant} rows of {features} features")

    def values(self, raw: np.ndarray) -> np.ndarray:
        if self.unpack is not None:
            raw = self.unpack(raw.reshape(1, len(raw) // 16, self.features // 256, -1))[0]
        if self.blocks is not None:
            return dequantize_gguf_data(raw, self.blocks)
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def variant(features: int, quant: str = "gguf_q6_k") -> str:
    """The registered head for rows of so many weights."""

    return SCREENED_HEAD_BF16_VARIANT if quant == "bf16" else f"two_signs_k{features}"


def k_wave_flag() -> str:
    """A define that makes the shared row decoder a part of the build key."""

    digest = hashlib.sha256(_SOURCE.with_name("gguf_k_wave.h").read_bytes()).hexdigest()
    return f"-DGGUF_K_WAVE_HASH={digest}"


def build_gguf_screened_head(*, quant: str = "gguf_q6_k", features: int = 2048, inputs: str | None = None,
                             profile: str = "decode", load: bool = True, **kwargs):
    form = _Format.of(quant, features, inputs)
    flags, name = [k_wave_flag()], "gguf_screened_head.so"
    if form != _Format.of("gguf_q6_k", 2048):  # What the source builds without flags.
        flags += [f"-DHEAD_BITS={form.bits}", f"-DHEAD_FEATURES={features}", f"-DHEAD_SIGNS={form.signs}",
                  f"-DHEAD_INPUT={8 * form.input_bytes}", f"-DHEAD_TILES={_TILES[form.unpack]}"]
        name = f"screened_head_{quant}_{features}_{'bf16' if form.input_bytes == 2 else 'f32'}.so"
    return build_hip(sources=[_SOURCE], family="gguf_screened_head", profile=profile,
                     output_name=name, extra_flags=flags, load=load, **kwargs)


class _Owner:
    """Device buffers that are freed once, the last one first."""

    def __init__(self, quant: str, features: int, runtime: HipRuntime | None, inputs: str | None = None) -> None:
        self.runtime = runtime or get_hip_runtime()
        self.quant, self.form = quant, _Format.of(quant, features, inputs)
        self._library = build_gguf_screened_head(quant=quant, features=features, inputs=inputs, load=True)
        self._buffers: list[DeviceBuffer] = []

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self._buffers)

    def _sizes(self, vocabulary: int, rows: int) -> tuple[list[int], int]:
        """Bytes of the sketch's 4 buffers and of a user's 8, and the tokens that a row may keep."""

        sizes = (ctypes.c_int64 * 12)()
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
        if self.form.unpack is not None and self.vocabulary % 16:
            raise ValueError("tiles hold 16 rows each")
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
        for first in (np.linspace(0, (self.vocabulary - count) // 16, 64, dtype=np.int64) * 16).tolist():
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

    ``inputs`` is "f32" or "bf16". By default, rows in blocks take FP32 and BF16 rows BF16.
    They run kernels only, always the same for a number of rows, so they can be recorded. More than
    ``SCREENED_HEAD_ROWS`` rows run one part after the other, each with results of its own.
    """

    ROOM = 1 << 19  # Tokens that the first sign may leave in a pass: about 600 per input, and 79,000 at most seen.
    DEVIATIONS = 6.5  # How far a bound lies above its estimate where the result has to be right.
    DRAFT_DEVIATIONS = 1.0  # The same for proposals: 99.9% of the best 16 are found, and the target checks them.
    # A draw gets every token down to MARGIN temperatures below the best one, but at most REACH below it. Flat rows
    # have thousands of tokens there. The weight of the others lies below their likely sum by all tests, and REST
    # standard deviations are added to it.
    MARGIN, REACH, REST = 10.0, 8.0, 6.0

    def __init__(self, sketch: HeadSketch, rows: int, *, inputs: str | None = None) -> None:
        if rows < 1:
            raise ValueError("a screened head needs at least one row")
        super().__init__(sketch.quant, sketch.form.features, sketch.runtime, inputs)
        self.sketch, self.rows = sketch, int(rows)
        self._stride = self.form.features * self.form.input_bytes
        try:
            sizes, self._most_kept = self._sizes(sketch.vocabulary, min(self.rows, SCREENED_HEAD_ROWS))
            self._result_bytes = sizes[8]
            sizes[8] *= (self.rows + SCREENED_HEAD_ROWS - 1) // SCREENED_HEAD_ROWS
            (self._queries, self._upper, self._nominees, self._exact, self._results, self._kept,
             self._logits, self._drawn) = map(self._own, sizes[4:])
            self._list = self._own(self.ROOM * 4)
            self._draws = self._own(SCREENED_HEAD_ROWS * 8)
            self._temperatures: tuple[float, ...] = ()
            self._draw_count = 0
        except BaseException:
            self.close()
            raise

    def _launch(self, x_ptr: int, rows: int, deviations: float, lists: tuple[int, int, int], stream: int, part: int = 0,
                *, draws: int = 0, vocabulary: int | None = None) -> None:
        sketch, results = self.sketch, self._drawn.ptr if draws else self._results.ptr + part * self._result_bytes
        self._call("", (x_ptr, *sketch.pointers, self._queries.ptr, self._upper.ptr, self._nominees.ptr,
                        self._exact.ptr, self._list.ptr, self._kept.ptr, results, *lists, draws),
                   (self.form.bits, vocabulary or sketch.vocabulary, rows, self.ROOM, round(100 * deviations)), stream)

    def launch(self, x_ptr: int, rows: int, *, stream: int = 0) -> None:
        """Find the likeliest token after each of ``rows`` inputs of the head, for ``tokens`` to read."""

        if not 1 <= rows <= self.rows:
            raise ValueError(f"this screened head has room for {self.rows} rows, got {rows}")
        for part, first in enumerate(range(0, rows, SCREENED_HEAD_ROWS)):
            self._launch(x_ptr + first * self._stride, min(SCREENED_HEAD_ROWS, rows - first), self.DEVIATIONS,
                         (0, 0, 0), stream, part)

    def launch_tokens(self, x_ptr: int, rows: int, tokens_ptr: int, *, token_bytes: int = 4, values_ptr: int = 0,
                      stream: int = 0) -> None:
        """Write the likeliest token after each input on the device, for a next step that the host does not wait for.

        Where the lists have no room for all tokens that could win, these launches compute the whole head.
        """

        self.launch(x_ptr, rows, stream=stream)
        for part, first in enumerate(range(0, rows, SCREENED_HEAD_ROWS)):
            count = min(SCREENED_HEAD_ROWS, rows - first)
            self._call("_tokens", (x_ptr + first * self._stride, self.sketch.weights_ptr,
                                   self._results.ptr + part * self._result_bytes, tokens_ptr + first * token_bytes,
                                   values_ptr and values_ptr + first * 4),
                       (self.form.bits, self.sketch.vocabulary, count, token_bytes), stream)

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
            self._launch(x_ptr + first * self._stride, min(most, rows - first), self.DRAFT_DEVIATIONS,
                         (self._logits.ptr, ids_ptr + first * 64, values_ptr + first * 64), stream, vocabulary=vocabulary)

    def launch_draws(self, x_ptr: int, temperatures: Sequence[float], *, stream: int = 0) -> None:
        """Find what a draw at these temperatures needs of each row, for ``shortlists`` to read."""

        rows, wanted = len(temperatures), tuple(float(value) for value in temperatures)
        if not 1 <= rows <= min(self.rows, SCREENED_HEAD_ROWS):
            raise ValueError(f"this screened head has room for {min(self.rows, SCREENED_HEAD_ROWS)} draws, got {rows}")
        if not all(0.0 < value < math.inf for value in wanted):
            raise ValueError("a draw needs a positive temperature")
        if wanted != self._temperatures[:rows]:  # The copy waits for the device. A request with more rows next time needs none.
            self._temperatures = ()
            filled = wanted + wanted[-1:] * (SCREENED_HEAD_ROWS - rows)
            draws = np.asarray([(1.0 / max(value, 1e-6), min(self.MARGIN * value, self.REACH)) for value in filled], np.float32)
            copy_host_array_to_device(self._draws, draws, runtime=self.runtime)
            self._temperatures = filled
        self._draw_count = rows
        self._launch(x_ptr, rows, self.DEVIATIONS, (self._logits.ptr, 0, 0), stream, draws=self._draws.ptr)

    def shortlists(self) -> list[Shortlist | None]:
        """What the last ``launch_draws`` found. None for a row with more likely tokens than there is room for."""

        rows = self._draw_count
        near = (self._drawn.nbytes - _RESULTS.itemsize) // _NEAR.itemsize // min(self.rows, SCREENED_HEAD_ROWS)
        host = np.empty(_RESULTS.itemsize + rows * near * _NEAR.itemsize, np.uint8)
        copy_device_to_host(host_array_ptr(host), self._drawn, host.nbytes, runtime=self.runtime)
        found = host[:_RESULTS.itemsize].view(_RESULTS)[0]
        lists = host[_RESULTS.itemsize:].view(_NEAR).reshape(rows, near)
        if found["candidates"] > self.ROOM:
            return [None] * rows
        return [self._shortlist(found, row, lists[row]) for row in range(rows)]

    def _shortlist(self, found: np.void, row: int, near: np.ndarray) -> Shortlist | None:
        count, temperature, floor = int(found["left"][row]), self._temperatures[row], found["floor"][row]
        if not np.isfinite(floor):
            raise ValueError("the scores of a row are not finite")
        if not 0 < count <= self._most_kept:  # None at all if the best nominee lies above its own bound.
            return None
        if count <= len(near):
            tokens, logits = near["token"][:count], near["logit"][:count]
        else:
            tokens, logits = (self._kept_part(buffer, row, count, kind) for buffer, kind in
                              ((self._kept, np.int32), (self._logits, np.float32)))
        order = np.lexsort((tokens, -logits))
        tokens, logits = tokens[order], logits[order]
        best = float(logits[0])
        weight = float(np.exp((logits.astype(np.float64) - best) / temperature).sum())
        likely, squares, most = (found["rest"][row] * 2.0**-40).tolist()
        # Nothing is known below the limit but this, and it was weighed beside the best nominee.
        rest = min(likely + self.REST * math.sqrt(squares), most) * math.exp((float(found["base"][row]) - best) / temperature)
        listed = slice(int(np.count_nonzero(logits >= floor)))
        weight += rest / 2
        return Shortlist(tokens[listed].astype(np.int64), logits[listed].astype(np.float64), weight, temperature,
                         (best - float(floor)) / temperature, self.sketch.vocabulary, rest / 2 + 1e-5 * weight)

    def _kept_part(self, buffer: DeviceBuffer, row: int, count: int, kind: type) -> np.ndarray:
        values = np.empty(count, kind)
        source = DeviceBuffer(buffer.ptr + row * self._most_kept * 4, values.nbytes)
        copy_device_to_host(host_array_ptr(values), source, values.nbytes, runtime=self.runtime)
        return values

    @property
    def result(self) -> tuple[int, int]:
        """Where the last launch left what ``tokens`` reads."""

        return self._results.ptr, self._results.nbytes

    @property
    def drawn(self) -> tuple[int, int]:
        """Where the last ``launch_draws`` left what ``shortlists`` reads."""

        return self._drawn.ptr, self._drawn.nbytes

    def tokens(self, rows: int) -> np.ndarray | None:
        """What the last ``launch`` found, or None if more tokens could win than there was room for.

        The caller then needs the full head.
        """

        best = self._best(rows)
        return None if best is None else (~best[:, 0]).astype(np.int64)

    def winners(self, rows: int) -> list[Shortlist | None]:
        """The same as lists of one token each, for requests that take the likeliest one. They are good for no draw.

        None for a row without any number.
        """

        best = self._best(rows)
        if best is None:
            return [None] * rows
        order = best[:, 1]
        logits = np.where(order & 0x80000000, order & 0x7FFFFFFF, ~order).astype(np.uint32).view(np.float32)
        return [Shortlist(np.array([token], np.int64), np.array([logit], np.float64), 1.0, 1.0, 0.0,
                          self.sketch.vocabulary, math.inf) if rank.any() else None
                for rank, token, logit in zip(best, ~best[:, 0], logits, strict=True)]

    def _best(self, rows: int) -> np.ndarray | None:
        """The ranks that the last ``launch`` found: for each row ``~token`` and the order of its logit."""

        parts = (rows + SCREENED_HEAD_ROWS - 1) // SCREENED_HEAD_ROWS
        words = np.empty((parts, self._result_bytes // 4), dtype=np.uint32)
        copy_device_to_host(host_array_ptr(words), self._results, words.nbytes, runtime=self.runtime)
        self.candidates = int(words[:, 2 * SCREENED_HEAD_ROWS].max())
        left = words[:, 2 * SCREENED_HEAD_ROWS + 2:][:, :SCREENED_HEAD_ROWS].reshape(-1)[:rows]
        self.left = int(left.sum())
        if self.candidates > self.ROOM or int(left.max()) > self._most_kept:
            return None
        return words[:, :2 * SCREENED_HEAD_ROWS].reshape(-1, 2)[:rows]


def register_gguf_screened_head_kernels(*, replace: bool = False) -> None:
    blocks = [(quant, variant(features, quant)) for quant in _BLOCKS for features in _BLOCK_SIGNS]
    for quant, name in (*blocks, ("bf16", SCREENED_HEAD_BF16_VARIANT)):
        register(KernelKey("hip_gfx1100", "head_sketch", quant, name), HeadSketch, replace=replace)


register_gguf_screened_head_kernels()

__all__ = ["HeadSketch", "SCREENED_HEAD_BF16_VARIANT", "SCREENED_HEAD_ROWS", "ScreenedHead", "build_gguf_screened_head", "k_wave_flag",
           "register_gguf_screened_head_kernels", "variant"]
