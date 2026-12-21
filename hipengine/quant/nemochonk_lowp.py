"""Load-time low-bit packing for NemoChonk dense projections.

The packed layouts follow the Crucible NemoChonk G32/G64 formats
(Apache-2.0, ``engine/model/nemochonk/kernels/{g32.h,g64.h}`` at
``v0.51.3``/``b8d0cec``), adapted to hipEngine's BF16 activation contract:

* Q4/Q5/Q6/Q8 G32: one signed BF16 scale per 32 weights, codes stored in
  the 32-row x 128-column ``LowOffset`` panel layout.  The low four bits of
  each code live in the first ``rows*cols/2`` bytes; Q5/Q6/Q8 add the
  high-bit plane immediately after it.
* Q8 G64: one BF16 scale per 64 weights, row-major int8 codes.

The packers are deterministic and torch-free.  They are only used at load
time; the decode kernels consume the raw pointers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G32_BITS = (4, 5, 6, 8)
G64_BITS = 8


def float32_to_bf16_bits(values: object) -> np.ndarray:
    """Round finite FP32 values to BF16 bit patterns (nearest, ties to even)."""

    array = np.ascontiguousarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return np.ascontiguousarray((rounded >> np.uint32(16)).astype(np.uint16))


def bf16_bits_to_float32(bits: object) -> np.ndarray:
    values = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32)
    return (values << np.uint32(16)).view(np.float32)


def round_bf16(values: object) -> np.ndarray:
    return bf16_bits_to_float32(float32_to_bf16_bits(values))


@dataclass(frozen=True)
class PackedLowp:
    """Contiguous packed weight planes ready for one H2D upload."""

    bits: int
    group_size: int
    rows: int
    cols: int
    layout: str
    codes: np.ndarray
    scales: np.ndarray

    @property
    def code_nbytes(self) -> int:
        return int(self.codes.nbytes)

    @property
    def scale_nbytes(self) -> int:
        return int(self.scales.nbytes)


def g32_layout_name(bits: int) -> str:
    if bits not in G32_BITS:
        raise ValueError(f"G32 bits must be one of {G32_BITS}, got {bits!r}")
    return f"g32_low_offset_b{bits}"


def g64_layout_name() -> str:
    return "g64_row_major_b8"


def _check_matrix(weight: object, *, bits: int, group_size: int) -> np.ndarray:
    array = np.asarray(weight)
    if array.ndim != 2:
        raise ValueError("weight must have rank 2 [out_features, in_features]")
    rows, cols = (int(array.shape[0]), int(array.shape[1]))
    if rows <= 0 or cols <= 0:
        raise ValueError("weight dimensions must be positive")
    if rows % 32 != 0:
        raise ValueError(f"G32/G64 packing requires rows divisible by 32, got {rows}")
    if cols % group_size != 0:
        raise ValueError(
            f"packing requires columns divisible by {group_size}, got {cols}"
        )
    values = np.asarray(array, dtype=np.float32)
    if not bool(np.isfinite(values).all()):
        raise ValueError("weight must contain only finite values")
    return values


def pack_g32(weight: object, bits: int) -> PackedLowp:
    """Pack a [rows, cols] BF16/FP32 matrix into Q4/Q5/Q6/Q8 G32.

    The scale fit matches Crucible's ``PackLowGroups``: nine candidate scales
    seeded from the signed peak, least-squares refit on the rounded codes,
    BF16-rounded scale, and the lowest-MSE candidate.  Codes use the
    asymmetric signed range ``[-2^(bits-1), 2^(bits-1)-1]``.
    """

    if bits not in G32_BITS:
        raise ValueError(f"G32 bits must be one of {G32_BITS}, got {bits!r}")
    values = _check_matrix(weight, bits=bits, group_size=32)
    rows, cols = values.shape
    if cols % 128 != 0:
        raise ValueError(f"G32 panel layout requires columns divisible by 128, got {cols}")
    groups = values.reshape(rows, cols // 32, 32)
    abs_groups = np.abs(groups)
    peak_abs = abs_groups.max(axis=2)
    has_negative_peak = np.any(groups == -peak_abs[..., None], axis=2)
    peak = np.where(has_negative_peak, -peak_abs, peak_abs).astype(np.float32)
    limit = 1 << (bits - 1)
    best_scale = np.zeros_like(peak, dtype=np.float32)
    best_mse = np.full_like(peak, np.inf, dtype=np.float32)
    for iteration in range(9):
        denominator = np.float32(limit - 1 + 0.25 * iteration)
        trial = np.where(
            peak != 0.0,
            -peak / denominator,
            np.float32(1.0),
        ).astype(np.float32)
        trial_safe = np.where(trial == 0.0, np.float32(1.0), trial)
        quantized = np.clip(
            np.rint(groups / trial_safe[..., None]),
            -limit,
            limit - 1,
        ).astype(np.float32)
        xy = np.sum(groups * quantized, axis=2, dtype=np.float32)
        xx = np.sum(quantized * quantized, axis=2, dtype=np.float32)
        ratio = np.where(xx != 0.0, xy / np.where(xx != 0.0, xx, 1.0), 0.0)
        candidate = round_bf16(ratio.astype(np.float32))
        residual = groups - quantized * candidate[..., None]
        mse = np.sum(residual * residual, axis=2, dtype=np.float32)
        better = mse < best_mse
        best_scale = np.where(better, candidate, best_scale)
        best_mse = np.where(better, mse, best_mse)
    safe_scale = np.where(best_scale == 0.0, np.float32(1.0), best_scale)
    final_codes = np.where(
        best_scale[..., None] != 0.0,
        np.rint(groups / safe_scale[..., None]),
        0.0,
    )
    final_codes = np.clip(final_codes, -limit, limit - 1).astype(np.int64)
    code_bits = final_codes & ((1 << bits) - 1)

    # LowOffset(row, j, cols) = (row & ~31)*cols + (j//128)*4096
    #                           + (row & 31)*128 + (j % 128).
    # A 32-row x 128-column block is contiguous, row-major within the block.
    ordered = (
        code_bits.reshape(rows // 32, 32, cols // 128, 128)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    packed_groups = ordered.reshape(-1, 8).astype(np.uint64)
    word = np.zeros(packed_groups.shape[0], dtype=np.uint64)
    for index in range(8):
        word |= packed_groups[:, index] << np.uint64(index * bits)
    low_bytes = (word & np.uint64(0xFFFFFFFF)).astype("<u4").view(np.uint8)
    if bits == 4:
        code_bytes = np.ascontiguousarray(low_bytes.reshape(-1))
    elif bits == 5:
        extra_bytes = (word >> np.uint64(32)).astype(np.uint8)
        code_bytes = np.ascontiguousarray(
            np.concatenate((low_bytes.reshape(-1), extra_bytes))
        )
    elif bits == 6:
        extra_words = ((word >> np.uint64(32)) & np.uint64(0xFFFF)).astype("<u2")
        extra_bytes = extra_words.view(np.uint8).reshape(-1)
        code_bytes = np.ascontiguousarray(
            np.concatenate((low_bytes.reshape(-1), extra_bytes))
        )
    else:
        extra_words = (word >> np.uint64(32)).astype("<u4")
        extra_bytes = extra_words.view(np.uint8).reshape(-1)
        code_bytes = np.ascontiguousarray(
            np.concatenate((low_bytes.reshape(-1), extra_bytes))
        )
    scales = np.ascontiguousarray(
        float32_to_bf16_bits(best_scale.reshape(-1))
    )
    return PackedLowp(
        bits=bits,
        group_size=32,
        rows=rows,
        cols=cols,
        layout=g32_layout_name(bits),
        codes=code_bytes,
        scales=scales,
    )


def dequantize_g32(packed: PackedLowp) -> np.ndarray:
    """Return the FP32 matrix represented by a G32 packed matrix."""

    if packed.bits not in G32_BITS or packed.group_size != 32:
        raise ValueError("not a G32 packed matrix")
    rows, cols = packed.rows, packed.cols
    if rows % 32 != 0 or cols % 128 != 0:
        raise ValueError("invalid G32 shape")
    count = rows * cols
    groups = count // 8
    low_plane = count // 2
    codes = np.frombuffer(packed.codes, dtype=np.uint8)
    if codes.size != count * packed.bits // 8:
        raise ValueError("packed code plane has the wrong size")
    low_words = codes[:low_plane].view("<u4")
    word = low_words.astype(np.uint64)
    if packed.bits >= 5:
        extra = codes[low_plane:]
        if packed.bits == 5:
            if extra.size != groups:
                raise ValueError("Q5 extra plane has the wrong size")
            word |= extra.astype(np.uint64) << np.uint64(32)
        elif packed.bits == 6:
            if extra.size != groups * 2:
                raise ValueError("Q6 extra plane has the wrong size")
            extra_words = extra.view("<u2").astype(np.uint64)
            word |= extra_words << np.uint64(32)
        else:
            if extra.size != groups * 4:
                raise ValueError("Q8 extra plane has the wrong size")
            extra_words = extra.view("<u4").astype(np.uint64)
            word |= extra_words << np.uint64(32)
    mask = np.uint64((1 << packed.bits) - 1)
    sign = np.int64(1 << (packed.bits - 1))
    modulus = np.int64(1 << packed.bits)
    codes_matrix = np.empty((groups, 8), dtype=np.int64)
    for index in range(8):
        raw = ((word >> np.uint64(index * packed.bits)) & mask).astype(np.int64)
        codes_matrix[:, index] = np.where(raw >= sign, raw - modulus, raw)
    ordered = codes_matrix.reshape(-1)
    restored = (
        ordered.reshape(rows // 32, cols // 128, 32, 128)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols)
    )
    scales = bf16_bits_to_float32(packed.scales).reshape(rows, cols // 32)
    return restored.astype(np.float32) * np.repeat(scales, 32, axis=1)


def pack_g64_q8(weight: object) -> PackedLowp:
    """Pack a [rows, cols] matrix into row-major Q8 G64."""

    values = _check_matrix(weight, bits=8, group_size=64)
    rows, cols = values.shape
    groups = values.reshape(rows, cols // 64, 64)
    peak = np.max(np.abs(groups), axis=2).astype(np.float32)
    scale = round_bf16((peak / np.float32(127.0)).astype(np.float32))
    safe_scale = np.where(scale == 0.0, np.float32(1.0), scale)
    quantized = np.where(
        scale[..., None] != 0.0,
        np.clip(np.rint(groups / safe_scale[..., None]), -127, 127),
        0.0,
    ).astype(np.int8)
    codes = np.ascontiguousarray(quantized.reshape(rows, cols))
    scales = np.ascontiguousarray(float32_to_bf16_bits(scale.reshape(-1)))
    return PackedLowp(
        bits=8,
        group_size=64,
        rows=rows,
        cols=cols,
        layout=g64_layout_name(),
        codes=codes.view(np.uint8),
        scales=scales,
    )


def dequantize_g64_q8(packed: PackedLowp) -> np.ndarray:
    if packed.bits != 8 or packed.group_size != 64 or packed.layout != g64_layout_name():
        raise ValueError("not a Q8 G64 packed matrix")
    rows, cols = packed.rows, packed.cols
    if rows % 32 != 0 or cols % 64 != 0:
        raise ValueError("invalid Q8 G64 shape")
    codes = np.frombuffer(packed.codes, dtype=np.int8).reshape(rows, cols)
    scales = bf16_bits_to_float32(packed.scales).reshape(rows, cols // 64)
    return codes.astype(np.float32) * np.repeat(scales, 64, axis=1)


def pack_for_projection(weight: object, bits: int) -> PackedLowp:
    if bits == 8:
        return pack_g64_q8(weight)
    return pack_g32(weight, bits)


__all__ = [
    "G32_BITS",
    "G64_BITS",
    "PackedLowp",
    "bf16_bits_to_float32",
    "dequantize_g32",
    "dequantize_g64_q8",
    "float32_to_bf16_bits",
    "g32_layout_name",
    "g64_layout_name",
    "pack_for_projection",
    "pack_g32",
    "pack_g64_q8",
    "round_bf16",
]
