"""Lossless fixed-length 12-bit BF16 weight codec.

Each BF16 weight is stored as its raw low byte plus a 4-bit code holding the
sign and a 3-bit offset into a per-matrix window of eight high-byte exponent
values. Weights whose high-byte exponent falls outside the window are encoded
with a clamped offset and listed in an exact exception trailer carrying the
original 16-bit value. A matrix whose escape share exceeds the configured limit
returns ``None`` so callers keep plain BF16.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXPONENT_WINDOW = 8
PACKED_BYTES_PER_CHUNK = 12
# The source caps escapes at 0.5%; on gfx11 the bitmap/trailer scan crosses
# below plain BF16 around 0.1% escapes, so accept at most 0.05% (still above the
# 0.007-0.05% range reported for real checkpoints) and otherwise fall back.
MAX_ESCAPE_FRACTION = 0.0005


@dataclass(frozen=True)
class CodedBf16Matrix:
    """Packed 12-bit BF16 matrix plus its exact exception trailer."""

    packed: np.ndarray
    base: int
    rows: int
    cols: int
    exception_offsets: np.ndarray
    exception_positions: np.ndarray
    exception_bits: np.ndarray
    chunk_bitmap: np.ndarray
    escape_fraction: float

    @property
    def exception_count(self) -> int:
        return int(self.exception_positions.size)


def select_exponent_base(bits: np.ndarray) -> tuple[int, int]:
    """Return ``(base, escaped)`` for the best 8-value exponent window."""

    array = np.asarray(bits, dtype=np.uint16)
    if array.ndim != 2:
        raise ValueError("bits must be a 2-D uint16 array")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("bits must be non-empty")
    exponent_high = ((array >> np.uint16(8)) & np.uint16(0x7F)).reshape(-1)
    histogram = np.bincount(exponent_high, minlength=128).astype(np.int64)
    window_sums = np.convolve(
        histogram, np.ones(EXPONENT_WINDOW, dtype=np.int64), mode="valid"
    )
    base = int(np.argmax(window_sums))
    covered = int(window_sums[base])
    return base, int(array.size - covered)


def encode_bf16_12bit(
    bits: np.ndarray,
    *,
    max_escape_fraction: float = MAX_ESCAPE_FRACTION,
) -> CodedBf16Matrix | None:
    """Encode a 2-D BF16 bit matrix, or return ``None`` when not worthwhile."""

    array = np.asarray(bits, dtype=np.uint16)
    if array.ndim != 2:
        raise ValueError("bits must be a 2-D uint16 array")
    rows, cols = (int(array.shape[0]), int(array.shape[1]))
    if rows <= 0 or cols <= 0:
        raise ValueError("bits must be non-empty")
    if cols % EXPONENT_WINDOW != 0:
        return None
    array = np.ascontiguousarray(array, dtype=np.uint16)
    base, escaped = select_exponent_base(array)
    escape_fraction = float(escaped) / float(array.size)
    if escape_fraction > float(max_escape_fraction):
        return None

    low = (array & np.uint16(0xFF)).reshape(rows, cols // EXPONENT_WINDOW, EXPONENT_WINDOW)
    high = (array >> np.uint16(8)).astype(np.int32)
    sign = (high >> 7) & 1
    exponent_high = high & 0x7F
    offset = exponent_high - base
    in_window = (offset >= 0) & (offset < EXPONENT_WINDOW)
    clamped_offset = np.clip(offset, 0, EXPONENT_WINDOW - 1)
    codes = ((sign << 3) | clamped_offset).astype(np.uint8)
    codes = codes.reshape(rows, cols // EXPONENT_WINDOW, EXPONENT_WINDOW)

    chunks = cols // EXPONENT_WINDOW
    low_chunks = low.reshape(rows, chunks, EXPONENT_WINDOW)
    code_chunks = codes.reshape(rows, chunks, EXPONENT_WINDOW)
    low_first = low_chunks[:, :, 0:4]
    low_second = low_chunks[:, :, 4:8]
    code_bytes = (code_chunks[:, :, 0::2] & 0x0F) | (
        (code_chunks[:, :, 1::2] & 0x0F) << 4
    )
    packed = np.ascontiguousarray(
        np.concatenate((low_first, low_second, code_bytes), axis=-1), dtype=np.uint8
    ).reshape(rows, chunks * PACKED_BYTES_PER_CHUNK)

    escapes = ~in_window
    exception_offsets = np.zeros(rows + 1, dtype=np.int32)
    np.cumsum(escapes.sum(axis=1, dtype=np.int64), out=exception_offsets[1:])
    row_indices, col_indices = np.nonzero(escapes)
    exception_positions = np.ascontiguousarray(col_indices, dtype=np.int32)
    exception_bits = np.ascontiguousarray(array[row_indices, col_indices], dtype=np.uint16)
    chunk_escapes = escapes.reshape(rows, chunks, EXPONENT_WINDOW).any(axis=2)
    chunk_bitmap = np.ascontiguousarray(
        np.packbits(chunk_escapes, axis=1, bitorder="little"), dtype=np.uint8
    )
    return CodedBf16Matrix(
        packed=packed,
        base=int(base),
        rows=rows,
        cols=cols,
        exception_offsets=exception_offsets,
        exception_positions=exception_positions,
        exception_bits=exception_bits,
        chunk_bitmap=chunk_bitmap,
        escape_fraction=escape_fraction,
    )


def decode_bf16_12bit(coded: CodedBf16Matrix) -> np.ndarray:
    """Reconstruct exact BF16 bits from a packed matrix."""

    rows, cols = coded.rows, coded.cols
    chunks = cols // EXPONENT_WINDOW
    packed = np.asarray(coded.packed, dtype=np.uint8).reshape(
        rows, chunks, PACKED_BYTES_PER_CHUNK
    )
    low = packed[:, :, 0:8].reshape(rows, chunks, EXPONENT_WINDOW)
    code_bytes = packed[:, :, 8:12]
    codes = np.empty((rows, chunks, EXPONENT_WINDOW), dtype=np.uint8)
    codes[:, :, 0::2] = code_bytes & 0x0F
    codes[:, :, 1::2] = (code_bytes >> 4) & 0x0F
    sign = (codes >> 3) & 1
    offset = codes & 0x07
    high = (sign << 7) | (np.uint8(coded.base) + offset)
    bits = ((high.astype(np.uint16) << 8) | low.astype(np.uint16)).reshape(rows, cols)
    offsets = np.asarray(coded.exception_offsets, dtype=np.int64)
    positions = np.asarray(coded.exception_positions, dtype=np.int64)
    values = np.asarray(coded.exception_bits, dtype=np.uint16)
    for row in range(rows):
        start = int(offsets[row])
        end = int(offsets[row + 1])
        if start != end:
            bits[row, positions[start:end]] = values[start:end]
    return np.ascontiguousarray(bits, dtype=np.uint16)


__all__ = [
    "CodedBf16Matrix",
    "EXPONENT_WINDOW",
    "MAX_ESCAPE_FRACTION",
    "PACKED_BYTES_PER_CHUNK",
    "decode_bf16_12bit",
    "encode_bf16_12bit",
    "select_exponent_base",
]
