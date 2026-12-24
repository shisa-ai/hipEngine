"""GGUF Q4_K quantization plugin metadata and repack helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any

import numpy as np

from hipengine.quant.gguf import QK_K, unpack_q4_k_scale_min
from hipengine.quant.registry import register_quant
from hipengine.quant.gguf_repack import Q4_K_PACK8_SHAPE, Q4_K_T16_SHAPE

GGUF_Q4_K_BLOCK_BYTES = 144
GGUF_Q4_K_SUBBLOCK = 32
GGUF_Q4_K_SUBBLOCKS = 8
GGUF_Q4_K_PACK = 8
GGUF_Q8_1_BLOCK = 32
GGUF_Q8_1_MMQ_BLOCK = 4 * GGUF_Q8_1_BLOCK
GGUF_Q8_1_MMQ_DS4_BYTES = 8 * np.dtype(np.uint16).itemsize + GGUF_Q8_1_MMQ_BLOCK

# P9.C12/P9.C13 tile-major Q4_K replacement-layout prototype.
# One tile stores 16 adjacent output columns for one 256-wide K block.
GGUF_Q4_K_TILE16_COLS = 16
GGUF_Q4_K_TILE16_D_OFFSET = 0
GGUF_Q4_K_TILE16_DMIN_OFFSET = GGUF_Q4_K_TILE16_D_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
GGUF_Q4_K_TILE16_SCALE_OFFSET = GGUF_Q4_K_TILE16_DMIN_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
GGUF_Q4_K_TILE16_MIN_OFFSET = GGUF_Q4_K_TILE16_SCALE_OFFSET + GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_TILE16_COLS
GGUF_Q4_K_TILE16_Q_OFFSET = GGUF_Q4_K_TILE16_MIN_OFFSET + GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_TILE16_COLS
# K values in one nibble-pair row of the tile.  A K-major tile stores one byte
# column's sixteen K values as one contiguous 16-byte block, so the 128-byte K
# tile is the transpose unit.
GGUF_Q4_K_TILE16_K_TILE = 16
GGUF_Q4_K_TILE16_BLOCK_BYTES = GGUF_Q4_K_TILE16_Q_OFFSET + GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_SUBBLOCK * (GGUF_Q4_K_TILE16_COLS // 2)

# Exact dual-matrix T16 decode screen. Corresponding gate/up payloads are
# adjacent at the natural vector-load granularity without changing the total
# resident bytes or the decoded arithmetic:
#
# - d/dmin: [column_pair8, gate_fp16x2, up_fp16x2]
# - scale/min: [subblock8, column_pair8, gate_u8x2, up_u8x2]
# - Q: [subblock8, lane32, half8cols, gate_u8x4, up_u8x4]
GGUF_Q4_K_TILE16_DUAL_D_OFFSET = 0
GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET = (
    GGUF_Q4_K_TILE16_DUAL_D_OFFSET + (GGUF_Q4_K_TILE16_COLS // 2) * 8
)
GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET = (
    GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET + (GGUF_Q4_K_TILE16_COLS // 2) * 8
)
GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET = (
    GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET
    + GGUF_Q4_K_SUBBLOCKS * (GGUF_Q4_K_TILE16_COLS // 2) * 4
)
GGUF_Q4_K_TILE16_DUAL_Q_OFFSET = (
    GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET
    + GGUF_Q4_K_SUBBLOCKS * (GGUF_Q4_K_TILE16_COLS // 2) * 4
)
GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES = (
    GGUF_Q4_K_TILE16_DUAL_Q_OFFSET
    + GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_SUBBLOCK * 2 * 8
)

# Byte-neutral T16-lite replacement-layout prototype. It preserves the T16
# Q4 nibble interleave but keeps each column's source-packed 12-byte scale/min
# field instead of expanding it to sixteen uint8 scale/min planes.
GGUF_Q4_K_TILE16_LITE_D_OFFSET = 0
GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET = (
    GGUF_Q4_K_TILE16_LITE_D_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
)
GGUF_Q4_K_TILE16_LITE_META_OFFSET = (
    GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
)
GGUF_Q4_K_TILE16_LITE_Q_OFFSET = (
    GGUF_Q4_K_TILE16_LITE_META_OFFSET + GGUF_Q4_K_TILE16_COLS * 12
)
GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES = (
    GGUF_Q4_K_TILE16_LITE_Q_OFFSET
    + GGUF_Q4_K_SUBBLOCKS
    * GGUF_Q4_K_SUBBLOCK
    * (GGUF_Q4_K_TILE16_COLS // 2)
)

# Byte-neutral Q4 qmicro replacement-layout prototype. It keeps the same
# d/dmin and Q payload positions as T16-lite, but stores the 6-bit scale/min
# coefficients as independently decodable four-column 24-bit records:
# [scale_or_min, subblock8, column_quartet4, byte3].
GGUF_Q4_K_TILE16_QMICRO_D_OFFSET = 0
GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET = (
    GGUF_Q4_K_TILE16_QMICRO_D_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
)
GGUF_Q4_K_TILE16_QMICRO_META_OFFSET = (
    GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET + GGUF_Q4_K_TILE16_COLS * 2
)
GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET = (
    GGUF_Q4_K_TILE16_QMICRO_META_OFFSET + 2 * GGUF_Q4_K_SUBBLOCKS * 4 * 3
)
GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES = (
    GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET
    + GGUF_Q4_K_SUBBLOCKS
    * GGUF_Q4_K_SUBBLOCK
    * (GGUF_Q4_K_TILE16_COLS // 2)
)


@dataclass(frozen=True)
class GGUFQ4KQuant:
    """GGUF block_q4_K weight-only quantization contract.

    The GGUF tensor layout is block-256 with eight 32-value subblocks.  Each
    block carries fp16 ``d``/``dmin`` plus packed 6-bit scale/min metadata; the
    HIP kernels preserve that math instead of translating to PARO/AWQ zeros.
    """

    name: str = "gguf_q4_k"
    weight_storage: str = "gguf_block_q4_k"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock32_scale_min"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_q4_k_gemv"


@dataclass(frozen=True)
class GGUFQ4KT16Quant:
    """T16 replacement-layout plugin key for GGUF block_q4_K weights."""

    name: str = "gguf_q4_k_t16_v1"
    weight_storage: str = "gguf_block_q4_k_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock32_scale_min"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


@dataclass(frozen=True)
class GGUFQ4KQMicroT16Quant:
    """Byte-neutral qmicro T16 plugin key for GGUF block_q4_K weights."""

    name: str = "gguf_q4_k_qmicro_t16_v1"
    weight_storage: str = "gguf_block_q4_k_qmicro_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock32_scale_min_packed24x4"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_qmicro_gemv"


@dataclass(frozen=True)
class GGUFQ4KPack8:
    """Lossless pack8 layout for GGUF Q4_K GEMV.

    ``qweight`` has shape ``[out_features / 8, in_features]`` and packs one
    4-bit Q4_K value for each of eight adjacent output channels into an int32.
    ``scales`` and ``mins`` have shape ``[in_features / 32, out_features]`` and
    store the precomputed FP32 terms for ``q * scale - min``.
    """

    qweight: np.ndarray
    scales: np.ndarray
    mins: np.ndarray
    in_features: int
    out_features: int

    @property
    def out_packed(self) -> int:
        return self.out_features // GGUF_Q4_K_PACK


@dataclass(frozen=True)
class GGUFQ4KTile16:
    """P9.C13 tile-major Q4_K prototype layout.

    ``tiles`` has shape ``[experts, out_tiles16, blocks_per_row, 2368]``.
    Each tile stores 16 adjacent output columns for one 256-wide K block:

    - fp16 ``d`` bits for each output column.
    - fp16 ``dmin`` bits for each output column.
    - predecoded uint8 scale/min for each of the 8 subblocks and 16 columns.
    - q4 nibbles arranged by ``[subblock, k_lane32, col_pair]`` so a WMMA
      kernel can load a B-fragment column vector with contiguous/coalesced
      accesses instead of 16 strided raw GGUF rows.

    This is a replacement-layout prototype, not a sidecar contract for default
    runtime use. A replay prototype may allocate it next to raw weights; a
    retained runtime path should materialize it instead of raw Q4 gate/up.
    """

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_Q4_K_TILE16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ4KTile16Lite:
    """Byte-neutral Q4_K T16 layout with source-packed scale/min metadata.

    ``tiles`` has shape ``[experts, out_tiles16, blocks_per_row, 2304]``.
    The d/dmin and Q4 payload have the same column-local arrangement as T16;
    the middle 192 bytes retain each column's exact 12-byte GGUF scale/min
    field transposed as ``[packed_byte, column]`` for coalesced coefficient
    loads. This makes the replacement layout byte-neutral with 16 raw Q4_K
    blocks while retaining T16's Q payload locality.
    """

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_Q4_K_TILE16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ4KTile16QMicro:
    """Byte-neutral T16-local Q4_K layout with 24-bit metadata quartets."""

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_Q4_K_TILE16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ4KMMQTile16Preview:
    """Host-side preview of the llama.cpp-style Q4_K MMQ tile operands.

    This is a diagnostic/oracle layout for the Q8_1-MMQ port, not a resident
    runtime weight format.  ``q4`` stores unpacked Q4_K nibbles for 16 adjacent
    output columns; ``scales`` and ``mins`` store the precomputed FP32
    ``d*scale`` and ``dmin*min`` terms used after the integer dot.
    """

    q4: np.ndarray
    scales: np.ndarray
    mins: np.ndarray
    in_features: int
    out_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_Q4_K_TILE16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


GGUF_Q4_K = register_quant(GGUFQ4KQuant())
GGUF_Q4_K_T16_V1 = register_quant(GGUFQ4KT16Quant())
GGUF_Q4_K_QMICRO_T16_V1 = register_quant(GGUFQ4KQMicroT16Quant())


def awq_pack8_shift_for_lane(lane: int) -> int:
    if lane < 0 or lane >= GGUF_Q4_K_PACK:
        raise ValueError("lane must be in [0, 7]")
    packed_pos = (4 + (lane >> 1)) if (lane & 1) else (lane >> 1)
    return packed_pos * 4



def _pack_q4_k_scale_min(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """Inverse of ``unpack_q4_k_scale_min`` for uint8 scale/min arrays."""

    sc = np.asarray(scales, dtype=np.uint8)
    mn = np.asarray(mins, dtype=np.uint8)
    if sc.shape != mn.shape or sc.shape[-1] != GGUF_Q4_K_SUBBLOCKS:
        raise ValueError("scales/mins must have matching shape ending in 8")
    packed = np.empty((*sc.shape[:-1], 12), dtype=np.uint8)
    packed[..., 0:4] = (sc[..., 0:4] & np.uint8(0x3F)) | ((sc[..., 4:8] & np.uint8(0x30)) << np.uint8(2))
    packed[..., 4:8] = (mn[..., 0:4] & np.uint8(0x3F)) | ((mn[..., 4:8] & np.uint8(0x30)) << np.uint8(2))
    packed[..., 8:12] = (sc[..., 4:8] & np.uint8(0x0F)) | ((mn[..., 4:8] & np.uint8(0x0F)) << np.uint8(4))
    return packed


def repack_gguf_q4_k_tile16_tile_bytes(shape: Any) -> int:
    """Return the byte count ``repack_gguf_q4_k_tile16`` produces for ``shape``.

    The raw tensor has byte shape ``[experts, out_features, bytes_per_row]`` and
    the tiles have ``[experts, out_features // 16, blocks_per_row, 2368]``, so
    the total is that product, with one tile per 16 columns per K block.
    A tile is 2368 bytes where the 16 raw Q4_K
    blocks it is built from are 2304, so the tiles alone are 1.02778 times the
    raw bytes, and a weight that keeps those raw blocks as well -- the Gemma 4
    expert gate/up stack does -- holds 2.02778 times the raw bytes in total.
    """

    experts, out_features, bytes_per_row = Q4_K_T16_SHAPE.validate(shape)
    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    out_tiles = out_features // GGUF_Q4_K_TILE16_COLS
    return int(experts) * int(out_tiles) * int(blocks_per_row) * GGUF_Q4_K_TILE16_BLOCK_BYTES


def _tile16_q_region(q_packed_cols: np.ndarray, *, column_major: bool) -> np.ndarray:
    """Flatten ``[E, B, sb, k, p]`` nibble-pair bytes into the tile's Q region.

    ``column_major`` selects the K-major byte order, which stores the byte for
    (byte column ``p``, K value ``k``) at ``p * 16 + (k % 16)`` inside the K
    tile.  That is a pure permutation of the row-major order: the same bytes,
    the same tile size, the same decoded values.
    """

    experts, blocks_per_row, subblocks, subblock, byte_cols = q_packed_cols.shape
    if not column_major:
        return q_packed_cols.reshape(experts, blocks_per_row, subblocks * subblock * byte_cols)
    k_tiles = subblock // GGUF_Q4_K_TILE16_K_TILE
    return (
        q_packed_cols.reshape(
            experts,
            blocks_per_row,
            subblocks,
            k_tiles,
            GGUF_Q4_K_TILE16_K_TILE,
            byte_cols,
        )
        .transpose(0, 1, 2, 3, 5, 4)
        .reshape(experts, blocks_per_row, subblocks * subblock * byte_cols)
    )


def _tile16_q_region_inverse(
    q_region: np.ndarray,
    *,
    experts: int,
    blocks_per_row: int,
    column_major: bool,
) -> np.ndarray:
    """Invert :func:`_tile16_q_region`, returning ``[E, B, sb, k, p]``."""

    shape = (
        experts,
        blocks_per_row,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        GGUF_Q4_K_TILE16_COLS // 2,
    )
    if not column_major:
        return q_region.reshape(shape)
    k_tiles = GGUF_Q4_K_SUBBLOCK // GGUF_Q4_K_TILE16_K_TILE
    return (
        q_region.reshape(
            experts,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
            k_tiles,
            GGUF_Q4_K_TILE16_COLS // 2,
            GGUF_Q4_K_TILE16_K_TILE,
        )
        .transpose(0, 1, 2, 3, 5, 4)
        .reshape(shape)
    )


def _write_q4_k_tile16_q_region(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    blocks_per_row: int,
    column_major: bool,
    q_offset: int,
) -> None:
    """Pack one 16-column Q4_K tile's Q region without an intermediate q copy."""

    qs6 = cols[..., 16:144].reshape(
        experts,
        GGUF_Q4_K_TILE16_COLS // 2,
        2,
        blocks_per_row,
        4,
        GGUF_Q4_K_SUBBLOCK,
    )
    c0 = qs6[:, :, 0]
    c1 = qs6[:, :, 1]
    lo = (c0 & np.uint8(0x0F)) | (
        (c1 & np.uint8(0x0F)) << np.uint8(4)
    )
    hi = (c0 >> np.uint8(4)) | (c1 & np.uint8(0xF0))
    q_region = dst[..., q_offset:]
    if column_major:
        q_view = q_region.reshape(
            experts,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_SUBBLOCK // GGUF_Q4_K_TILE16_K_TILE,
            GGUF_Q4_K_TILE16_COLS // 2,
            GGUF_Q4_K_TILE16_K_TILE,
        )
        q_view[:, :, 0::2, :, :, :] = (
            lo.reshape(
                experts,
                GGUF_Q4_K_TILE16_COLS // 2,
                blocks_per_row,
                4,
                GGUF_Q4_K_SUBBLOCK // GGUF_Q4_K_TILE16_K_TILE,
                GGUF_Q4_K_TILE16_K_TILE,
            )
            .transpose(0, 2, 3, 4, 1, 5)
        )
        q_view[:, :, 1::2, :, :, :] = (
            hi.reshape(
                experts,
                GGUF_Q4_K_TILE16_COLS // 2,
                blocks_per_row,
                4,
                GGUF_Q4_K_SUBBLOCK // GGUF_Q4_K_TILE16_K_TILE,
                GGUF_Q4_K_TILE16_K_TILE,
            )
            .transpose(0, 2, 3, 4, 1, 5)
        )
        return
    q_view = q_region.reshape(
        experts,
        blocks_per_row,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        GGUF_Q4_K_TILE16_COLS // 2,
    )
    q_view[:, :, 0::2, :, :] = lo.transpose(0, 2, 3, 4, 1)
    q_view[:, :, 1::2, :, :] = hi.transpose(0, 2, 3, 4, 1)


def _write_q4_k_scale_min_planes(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    blocks_per_row: int,
    scale_offset: int,
    q_offset: int,
) -> None:
    """Expand one 16-column tile's packed Q4_K scale/min metadata directly."""

    meta = cols[..., 4:16].reshape(
        experts,
        GGUF_Q4_K_TILE16_COLS,
        blocks_per_row,
        3,
        4,
    )
    d = meta[..., 0, :]
    m = meta[..., 1, :]
    md = meta[..., 2, :]
    sm = dst[..., scale_offset:q_offset].reshape(
        experts,
        blocks_per_row,
        2,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS,
    )
    sm[..., 0, 0:4, :] = (d & np.uint8(0x3F)).transpose(0, 2, 3, 1)
    sm[..., 0, 4:8, :] = (
        (md & np.uint8(0x0F)) | ((d >> np.uint8(2)) & np.uint8(0x30))
    ).transpose(0, 2, 3, 1)
    sm[..., 1, 0:4, :] = (m & np.uint8(0x3F)).transpose(0, 2, 3, 1)
    sm[..., 1, 4:8, :] = (
        (md >> np.uint8(4)) | ((m >> np.uint8(2)) & np.uint8(0x30))
    ).transpose(0, 2, 3, 1)


def _write_q4_k_qmicro_records(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    blocks_per_row: int,
    meta_offset: int,
    q_offset: int,
) -> None:
    """Pack one 16-column tile's qmicro scale/min records directly."""

    meta = cols[..., 4:16].reshape(
        experts,
        GGUF_Q4_K_TILE16_COLS,
        blocks_per_row,
        3,
        4,
    )
    d = meta[..., 0, :]
    m = meta[..., 1, :]
    md = meta[..., 2, :]
    scales = np.empty(
        (experts, GGUF_Q4_K_TILE16_COLS, blocks_per_row, GGUF_Q4_K_SUBBLOCKS),
        dtype=np.uint8,
    )
    mins = np.empty_like(scales)
    scales[..., 0:4] = d & np.uint8(0x3F)
    scales[..., 4:8] = (
        (md & np.uint8(0x0F)) | ((d >> np.uint8(2)) & np.uint8(0x30))
    )
    mins[..., 0:4] = m & np.uint8(0x3F)
    mins[..., 4:8] = (
        (md >> np.uint8(4)) | ((m >> np.uint8(2)) & np.uint8(0x30))
    )
    coeffs = np.stack((scales, mins), axis=3).transpose(0, 2, 3, 4, 1)
    quartets = coeffs.reshape(
        experts,
        blocks_per_row,
        2,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 4,
        4,
    ).astype(np.uint32)
    words = (
        quartets[..., 0]
        | (quartets[..., 1] << np.uint32(6))
        | (quartets[..., 2] << np.uint32(12))
        | (quartets[..., 3] << np.uint32(18))
    )
    records = dst[..., meta_offset:q_offset].reshape(
        experts,
        blocks_per_row,
        2,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 4,
        3,
    )
    records[..., 0] = words.astype(np.uint8)
    records[..., 1] = (words >> np.uint32(8)).astype(np.uint8)
    records[..., 2] = (words >> np.uint32(16)).astype(np.uint8)


def _quantize_q4_k_rows(weight: np.ndarray) -> np.ndarray:
    """Quantize ``[rows, in]`` FP32 weights to raw Q4_K bytes."""

    rows = weight.shape[0]
    x = weight.reshape(-1, GGUF_Q4_K_SUBBLOCK)
    low = np.minimum(x.min(axis=1), 0.0)
    high = x.max(axis=1)
    full = np.maximum(high - low, 1e-12) / 15.0
    center = (high + low) / 2.0
    sum_x = x.sum(axis=1)
    best = np.full(len(x), np.inf, dtype=np.float32)
    scale, minimum = full.copy(), low.copy()
    # Try the full range and two clipped ones; refit scale and minimum by least
    # squares to the rounded codes and keep the smallest squared error.
    for shrink in (1.0, 0.92, 0.84):
        step = full * np.float32(shrink)
        start = low if shrink == 1.0 else np.minimum(center - 7.5 * step, 0.0)
        code = np.clip(np.rint((x - start[:, None]) / step[:, None]), 0, 15)
        sum_q = code.sum(axis=1)
        sum_qq = np.einsum("ij,ij->i", code, code)
        sum_xq = np.einsum("ij,ij->i", x, code)
        det = GGUF_Q4_K_SUBBLOCK * sum_qq - sum_q * sum_q
        fit = (GGUF_Q4_K_SUBBLOCK * sum_xq - sum_q * sum_x) / np.where(det > 0, det, 1.0)
        offset = (sum_x - fit * sum_q) / GGUF_Q4_K_SUBBLOCK
        # The format stores a non-positive minimum.
        fit = np.where(offset > 0, sum_xq / np.maximum(sum_qq, 1.0), fit)
        offset = np.minimum(offset, 0.0)
        fit = np.maximum(fit, 1e-12)
        error = ((code * fit[:, None] + offset[:, None] - x) ** 2).sum(axis=1)
        better = error < best
        best[better], scale[better], minimum[better] = error[better], fit[better], offset[better]

    scale = scale.reshape(-1, GGUF_Q4_K_SUBBLOCKS)
    minimum = -minimum.reshape(-1, GGUF_Q4_K_SUBBLOCKS)
    d = (scale.max(axis=1, keepdims=True) / 63.0).astype(np.float16)
    dmin = (minimum.max(axis=1, keepdims=True) / 63.0).astype(np.float16)
    d32, dmin32 = d.astype(np.float32), dmin.astype(np.float32)
    ls = np.clip(np.rint(scale / np.where(d32 > 0, d32, 1.0)), 0, 63).astype(np.uint8)
    lm = np.clip(np.rint(minimum / np.where(dmin32 > 0, dmin32, 1.0)), 0, 63).astype(np.uint8)
    step = (d32 * ls).reshape(-1, 1)
    code = np.clip(
        np.rint((x + (dmin32 * lm).reshape(-1, 1)) / np.where(step > 0, step, 1.0)), 0, 15
    ).astype(np.uint8).reshape(-1, GGUF_Q4_K_SUBBLOCKS // 2, 2, GGUF_Q4_K_SUBBLOCK)

    raw = np.empty((len(d), GGUF_Q4_K_BLOCK_BYTES), dtype=np.uint8)
    raw[:, 0:2], raw[:, 2:4] = d.view(np.uint8), dmin.view(np.uint8)
    raw[:, 4:8] = ls[:, :4] | ((ls[:, 4:] & 0x30) << 2)
    raw[:, 8:12] = lm[:, :4] | ((lm[:, 4:] & 0x30) << 2)
    raw[:, 12:16] = (ls[:, 4:] & 0x0F) | ((lm[:, 4:] & 0x0F) << 4)
    raw[:, 16:] = (code[:, :, 0] | (code[:, :, 1] << 4)).reshape(len(d), -1)
    return raw.reshape(rows, -1)


def quantize_gguf_q4_k(weight: Any) -> np.ndarray:
    """Quantize a dense ``[out, in]`` weight to raw GGUF Q4_K row bytes.

    For weights the engine owns, such as drafter layers. It fits each 32-value
    subblock by plain least squares, without llama.cpp's importance weighting.
    """

    weight = np.asarray(weight)
    if weight.ndim != 2 or weight.shape[1] % QK_K:
        raise ValueError(f"Q4_K needs a rank-2 weight with in % {QK_K} == 0, got {weight.shape}")
    # NumPy releases the GIL here, and small slices keep the temporaries in cache.
    starts = range(0, weight.shape[0], 256)
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        return np.concatenate(list(pool.map(
            lambda at: _quantize_q4_k_rows(np.ascontiguousarray(weight[at:at + 256], dtype=np.float32)),
            starts)))


def repack_gguf_q4_k_tile16(raw_qweight: Any, *, column_major: bool = False) -> GGUFQ4KTile16:
    """Repack rank-3 raw GGUF Q4_K expert weights into Q4T16 tiles.

    ``raw_qweight`` must have GGUF byte shape ``[experts, out_features,
    bytes_per_row]``. The repack is bit-lossless: ``unpack_gguf_q4_k_tile16``
    reconstructs the original raw bytes exactly.

    ``column_major`` stores the Q region K-major so a decode lane reads one
    byte column's sixteen K values as a single 128-bit load instead of sixteen
    scalar byte loads.  The tile size, the metadata bytes and every decoded
    value are unchanged; only the order of the Q-region bytes differs.  A tile
    in one order is not readable by a kernel expecting the other.
    """

    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    experts, out_features, bytes_per_row = Q4_K_T16_SHAPE.validate(raw.shape)

    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    out_tiles = out_features // GGUF_Q4_K_TILE16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_Q4_K_TILE16_COLS,
        blocks_per_row,
        GGUF_Q4_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q4_K_TILE16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for out_tile in range(out_tiles):
        cols = blocks[:, out_tile]
        dst = tiles[:, out_tile]
        dst[..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET] = (
            cols[..., 0:2]
            .transpose(0, 2, 1, 3)
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS * 2)
        )
        dst[..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET] = (
            cols[..., 2:4]
            .transpose(0, 2, 1, 3)
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS * 2)
        )
        _write_q4_k_scale_min_planes(
            dst,
            cols,
            experts=experts,
            blocks_per_row=blocks_per_row,
            scale_offset=GGUF_Q4_K_TILE16_SCALE_OFFSET,
            q_offset=GGUF_Q4_K_TILE16_Q_OFFSET,
        )
        _write_q4_k_tile16_q_region(
            dst,
            cols,
            experts=experts,
            blocks_per_row=blocks_per_row,
            column_major=column_major,
            q_offset=GGUF_Q4_K_TILE16_Q_OFFSET,
        )

    return GGUFQ4KTile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def interleave_gguf_q4_k_tile16_dual(
    tiles_a: Any,
    tiles_b: Any,
) -> np.ndarray:
    """Interleave two exact T16 matrices for fused gate/up vector loads."""

    a = np.asarray(tiles_a, dtype=np.uint8)
    b = np.asarray(tiles_b, dtype=np.uint8)
    if (
        a.ndim != 4
        or a.shape != b.shape
        or a.shape[-1] != GGUF_Q4_K_TILE16_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles_a/tiles_b must have matching shape "
            "[experts, out_tiles16, blocks_per_row, 2368]"
        )
    prefix = a.shape[:-1]
    out = np.empty((*prefix, GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES), dtype=np.uint8)

    dual_d = out[
        ...,
        GGUF_Q4_K_TILE16_DUAL_D_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET,
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 8)
    dual_d[..., 0:4] = a[
        ..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 4)
    dual_d[..., 4:8] = b[
        ..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 4)

    dual_dmin = out[
        ...,
        GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET,
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 8)
    dual_dmin[..., 0:4] = a[
        ..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 4)
    dual_dmin[..., 4:8] = b[
        ..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 4)

    dual_scale = out[
        ...,
        GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET,
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        4,
    )
    dual_scale[..., 0:2] = a[
        ..., GGUF_Q4_K_TILE16_SCALE_OFFSET:GGUF_Q4_K_TILE16_MIN_OFFSET
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        2,
    )
    dual_scale[..., 2:4] = b[
        ..., GGUF_Q4_K_TILE16_SCALE_OFFSET:GGUF_Q4_K_TILE16_MIN_OFFSET
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        2,
    )

    dual_min = out[
        ...,
        GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_Q_OFFSET,
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        4,
    )
    dual_min[..., 0:2] = a[
        ..., GGUF_Q4_K_TILE16_MIN_OFFSET:GGUF_Q4_K_TILE16_Q_OFFSET
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        2,
    )
    dual_min[..., 2:4] = b[
        ..., GGUF_Q4_K_TILE16_MIN_OFFSET:GGUF_Q4_K_TILE16_Q_OFFSET
    ].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_COLS // 2,
        2,
    )

    dual_q = out[..., GGUF_Q4_K_TILE16_DUAL_Q_OFFSET:].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        2,
        8,
    )
    dual_q[..., 0:4] = a[..., GGUF_Q4_K_TILE16_Q_OFFSET:].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        2,
        4,
    )
    dual_q[..., 4:8] = b[..., GGUF_Q4_K_TILE16_Q_OFFSET:].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        2,
        4,
    )
    return out


def unpack_gguf_q4_k_tile16_dual(
    interleaved: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover both original T16 matrices from the exact dual interleave."""

    src = np.asarray(interleaved, dtype=np.uint8)
    if src.ndim != 4 or src.shape[-1] != GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES:
        raise ValueError(
            "interleaved must have shape "
            "[experts, out_tiles16, blocks_per_row, 4736]"
        )
    prefix = src.shape[:-1]
    a = np.empty((*prefix, GGUF_Q4_K_TILE16_BLOCK_BYTES), dtype=np.uint8)
    b = np.empty_like(a)

    dual_d = src[
        ...,
        GGUF_Q4_K_TILE16_DUAL_D_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET,
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 8)
    a[..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET] = (
        dual_d[..., 0:4].reshape(*prefix, GGUF_Q4_K_TILE16_COLS * 2)
    )
    b[..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET] = (
        dual_d[..., 4:8].reshape(*prefix, GGUF_Q4_K_TILE16_COLS * 2)
    )

    dual_dmin = src[
        ...,
        GGUF_Q4_K_TILE16_DUAL_DMIN_OFFSET:
        GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET,
    ].reshape(*prefix, GGUF_Q4_K_TILE16_COLS // 2, 8)
    a[..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET] = (
        dual_dmin[..., 0:4].reshape(*prefix, GGUF_Q4_K_TILE16_COLS * 2)
    )
    b[..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET] = (
        dual_dmin[..., 4:8].reshape(*prefix, GGUF_Q4_K_TILE16_COLS * 2)
    )

    for offset, end in (
        (GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET, GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET),
        (GGUF_Q4_K_TILE16_DUAL_MIN_OFFSET, GGUF_Q4_K_TILE16_DUAL_Q_OFFSET),
    ):
        dual_meta = src[..., offset:end].reshape(
            *prefix,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_TILE16_COLS // 2,
            4,
        )
        target_offset = (
            GGUF_Q4_K_TILE16_SCALE_OFFSET
            if offset == GGUF_Q4_K_TILE16_DUAL_SCALE_OFFSET
            else GGUF_Q4_K_TILE16_MIN_OFFSET
        )
        target_end = target_offset + GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_TILE16_COLS
        a[..., target_offset:target_end] = dual_meta[..., 0:2].reshape(
            *prefix,
            GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_TILE16_COLS,
        )
        b[..., target_offset:target_end] = dual_meta[..., 2:4].reshape(
            *prefix,
            GGUF_Q4_K_SUBBLOCKS * GGUF_Q4_K_TILE16_COLS,
        )

    dual_q = src[..., GGUF_Q4_K_TILE16_DUAL_Q_OFFSET:].reshape(
        *prefix,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_SUBBLOCK,
        2,
        8,
    )
    a[..., GGUF_Q4_K_TILE16_Q_OFFSET:] = dual_q[..., 0:4].reshape(
        *prefix,
        GGUF_Q4_K_TILE16_BLOCK_BYTES - GGUF_Q4_K_TILE16_Q_OFFSET,
    )
    b[..., GGUF_Q4_K_TILE16_Q_OFFSET:] = dual_q[..., 4:8].reshape(
        *prefix,
        GGUF_Q4_K_TILE16_BLOCK_BYTES - GGUF_Q4_K_TILE16_Q_OFFSET,
    )
    return a, b


def unpack_gguf_q4_k_tile16(
    packed: GGUFQ4KTile16 | np.ndarray,
    *,
    out_features: int | None = None,
    column_major: bool = False,
) -> np.ndarray:
    """Reconstruct raw GGUF Q4_K expert bytes from a Q4T16 tile layout.

    ``column_major`` must match the repack that produced ``packed``.
    """

    if isinstance(packed, GGUFQ4KTile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q4_K_TILE16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [experts, out_tiles16, blocks_per_row, 2368]")
    experts, out_tiles, blocks_per_row, _ = (int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2]), int(tiles.shape[3]))
    inferred_out = out_tiles * GGUF_Q4_K_TILE16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(f"out_features mismatch: expected {expected_out}, tile layout implies {inferred_out}")

    blocks = np.empty(
        (experts, inferred_out, blocks_per_row, GGUF_Q4_K_BLOCK_BYTES),
        dtype=np.uint8,
    )
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[:, out_tile * GGUF_Q4_K_TILE16_COLS : (out_tile + 1) * GGUF_Q4_K_TILE16_COLS]
        cols[..., 0:2] = src[..., GGUF_Q4_K_TILE16_D_OFFSET:GGUF_Q4_K_TILE16_DMIN_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS, 2
        ).transpose(0, 2, 1, 3)
        cols[..., 2:4] = src[..., GGUF_Q4_K_TILE16_DMIN_OFFSET:GGUF_Q4_K_TILE16_SCALE_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS, 2
        ).transpose(0, 2, 1, 3)
        sc = src[..., GGUF_Q4_K_TILE16_SCALE_OFFSET:GGUF_Q4_K_TILE16_MIN_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_TILE16_COLS
        ).transpose(0, 3, 1, 2)
        mn = src[..., GGUF_Q4_K_TILE16_MIN_OFFSET:GGUF_Q4_K_TILE16_Q_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_TILE16_COLS
        ).transpose(0, 3, 1, 2)
        cols[..., 4:16] = _pack_q4_k_scale_min(sc, mn)

        q_packed_cols = _tile16_q_region_inverse(
            src[..., GGUF_Q4_K_TILE16_Q_OFFSET:],
            experts=experts,
            blocks_per_row=blocks_per_row,
            column_major=column_major,
        )
        q = np.empty(
            (experts, blocks_per_row, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_SUBBLOCK, GGUF_Q4_K_TILE16_COLS),
            dtype=np.uint8,
        )
        q[..., 0::2] = q_packed_cols & np.uint8(0x0F)
        q[..., 1::2] = q_packed_cols >> np.uint8(4)
        q_by_col = q.transpose(0, 4, 1, 2, 3)  # [E, col, B, sb, lane32]
        qs_pairs = np.empty((experts, GGUF_Q4_K_TILE16_COLS, blocks_per_row, 4, GGUF_Q4_K_SUBBLOCK), dtype=np.uint8)
        for pair in range(4):
            qs_pairs[..., pair, :] = (q_by_col[..., 2 * pair, :] & np.uint8(0x0F)) | (
                (q_by_col[..., 2 * pair + 1, :] & np.uint8(0x0F)) << np.uint8(4)
            )
        cols[..., 16:144] = qs_pairs.reshape(experts, GGUF_Q4_K_TILE16_COLS, blocks_per_row, 128)

    return blocks.reshape(experts, inferred_out, blocks_per_row * GGUF_Q4_K_BLOCK_BYTES)


def repack_gguf_q4_k_tile16_lite(raw_qweight: Any) -> GGUFQ4KTile16Lite:
    """Repack rank-3 raw GGUF Q4_K weights into byte-neutral T16-lite tiles."""

    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    if raw.ndim != 3:
        raise ValueError(
            "raw_qweight must have GGUF expert byte shape "
            "[experts, out_features, bytes_per_row]"
        )
    experts, out_features, bytes_per_row = map(int, raw.shape)
    if experts <= 0:
        raise ValueError("experts must be positive")
    if out_features <= 0 or out_features % GGUF_Q4_K_TILE16_COLS != 0:
        raise ValueError("out_features must be positive and divisible by 16")
    if bytes_per_row <= 0 or bytes_per_row % GGUF_Q4_K_BLOCK_BYTES != 0:
        raise ValueError("bytes_per_row must be a positive multiple of 144")

    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    out_tiles = out_features // GGUF_Q4_K_TILE16_COLS
    blocks = raw.reshape(
        experts,
        out_features,
        blocks_per_row,
        GGUF_Q4_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (
            experts,
            out_tiles,
            blocks_per_row,
            GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES,
        ),
        dtype=np.uint8,
    )

    for out_tile in range(out_tiles):
        cols = blocks[
            :,
            out_tile
            * GGUF_Q4_K_TILE16_COLS : (out_tile + 1)
            * GGUF_Q4_K_TILE16_COLS,
        ]
        dst = tiles[:, out_tile]
        dst[
            ...,
            GGUF_Q4_K_TILE16_LITE_D_OFFSET:
            GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET,
        ] = (
            cols[..., 0:2]
            .transpose(0, 2, 1, 3)
            .reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_TILE16_COLS * 2,
            )
        )
        dst[
            ...,
            GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET:
            GGUF_Q4_K_TILE16_LITE_META_OFFSET,
        ] = (
            cols[..., 2:4]
            .transpose(0, 2, 1, 3)
            .reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_TILE16_COLS * 2,
            )
        )
        dst[
            ...,
            GGUF_Q4_K_TILE16_LITE_META_OFFSET:
            GGUF_Q4_K_TILE16_LITE_Q_OFFSET,
        ] = (
            cols[..., 4:16]
            .transpose(0, 2, 3, 1)
            .reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_TILE16_COLS * 12,
            )
        )

        qs_pairs = cols[..., 16:144].reshape(
            experts,
            GGUF_Q4_K_TILE16_COLS,
            blocks_per_row,
            4,
            GGUF_Q4_K_SUBBLOCK,
        )
        q = np.empty(
            (
                experts,
                GGUF_Q4_K_TILE16_COLS,
                blocks_per_row,
                GGUF_Q4_K_SUBBLOCKS,
                GGUF_Q4_K_SUBBLOCK,
            ),
            dtype=np.uint8,
        )
        for sb in range(GGUF_Q4_K_SUBBLOCKS):
            packed = qs_pairs[..., sb >> 1, :]
            q[..., sb, :] = (
                (packed >> np.uint8(4)) if (sb & 1) else packed
            ) & np.uint8(0x0F)
        q_tile = q.transpose(0, 2, 3, 4, 1)
        q_packed_cols = (q_tile[..., 0::2] & np.uint8(0x0F)) | (
            (q_tile[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
        )
        dst[..., GGUF_Q4_K_TILE16_LITE_Q_OFFSET:] = (
            q_packed_cols.reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_SUBBLOCKS
                * GGUF_Q4_K_SUBBLOCK
                * (GGUF_Q4_K_TILE16_COLS // 2),
            )
        )

    return GGUFQ4KTile16Lite(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q4_k_tile16_lite(
    packed: GGUFQ4KTile16Lite | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q4_K bytes from byte-neutral T16-lite tiles."""

    if isinstance(packed, GGUFQ4KTile16Lite):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if (
        tiles.ndim != 4
        or tiles.shape[-1] != GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape "
            "[experts, out_tiles16, blocks_per_row, 2304]"
        )
    experts, out_tiles, blocks_per_row, _ = map(int, tiles.shape)
    inferred_out = out_tiles * GGUF_Q4_K_TILE16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {inferred_out}"
        )

    blocks = np.empty(
        (
            experts,
            inferred_out,
            blocks_per_row,
            GGUF_Q4_K_BLOCK_BYTES,
        ),
        dtype=np.uint8,
    )
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[
            :,
            out_tile
            * GGUF_Q4_K_TILE16_COLS : (out_tile + 1)
            * GGUF_Q4_K_TILE16_COLS,
        ]
        cols[..., 0:2] = (
            src[
                ...,
                GGUF_Q4_K_TILE16_LITE_D_OFFSET:
                GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET,
            ]
            .reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_TILE16_COLS,
                2,
            )
            .transpose(0, 2, 1, 3)
        )
        cols[..., 2:4] = (
            src[
                ...,
                GGUF_Q4_K_TILE16_LITE_DMIN_OFFSET:
                GGUF_Q4_K_TILE16_LITE_META_OFFSET,
            ]
            .reshape(
                experts,
                blocks_per_row,
                GGUF_Q4_K_TILE16_COLS,
                2,
            )
            .transpose(0, 2, 1, 3)
        )
        cols[..., 4:16] = (
            src[
                ...,
                GGUF_Q4_K_TILE16_LITE_META_OFFSET:
                GGUF_Q4_K_TILE16_LITE_Q_OFFSET,
            ]
            .reshape(
                experts,
                blocks_per_row,
                12,
                GGUF_Q4_K_TILE16_COLS,
            )
            .transpose(0, 3, 1, 2)
        )

        q_packed_cols = src[
            ..., GGUF_Q4_K_TILE16_LITE_Q_OFFSET:
        ].reshape(
            experts,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_SUBBLOCK,
            GGUF_Q4_K_TILE16_COLS // 2,
        )
        q = np.empty(
            (
                experts,
                blocks_per_row,
                GGUF_Q4_K_SUBBLOCKS,
                GGUF_Q4_K_SUBBLOCK,
                GGUF_Q4_K_TILE16_COLS,
            ),
            dtype=np.uint8,
        )
        q[..., 0::2] = q_packed_cols & np.uint8(0x0F)
        q[..., 1::2] = q_packed_cols >> np.uint8(4)
        q_by_col = q.transpose(0, 4, 1, 2, 3)
        qs_pairs = np.empty(
            (
                experts,
                GGUF_Q4_K_TILE16_COLS,
                blocks_per_row,
                4,
                GGUF_Q4_K_SUBBLOCK,
            ),
            dtype=np.uint8,
        )
        for pair in range(4):
            qs_pairs[..., pair, :] = (
                q_by_col[..., 2 * pair, :] & np.uint8(0x0F)
            ) | (
                (q_by_col[..., 2 * pair + 1, :] & np.uint8(0x0F))
                << np.uint8(4)
            )
        cols[..., 16:144] = qs_pairs.reshape(
            experts,
            GGUF_Q4_K_TILE16_COLS,
            blocks_per_row,
            128,
        )

    return blocks.reshape(
        experts,
        inferred_out,
        blocks_per_row * GGUF_Q4_K_BLOCK_BYTES,
    )


def repack_gguf_q4_k_tile16_qmicro(
    raw_qweight: Any,
) -> GGUFQ4KTile16QMicro:
    """Repack Q4_K experts into byte-neutral T16-local qmicro tiles."""

    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    experts, out_features, bytes_per_row = Q4_K_T16_SHAPE.validate(raw.shape)

    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    out_tiles = out_features // GGUF_Q4_K_TILE16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_Q4_K_TILE16_COLS,
        blocks_per_row,
        GGUF_Q4_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (
            experts,
            out_tiles,
            blocks_per_row,
            GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES,
        ),
        dtype=np.uint8,
    )

    for out_tile in range(out_tiles):
        cols = blocks[:, out_tile]
        dst = tiles[:, out_tile]
        dst[
            ...,
            GGUF_Q4_K_TILE16_QMICRO_D_OFFSET:
            GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET,
        ] = (
            cols[..., 0:2]
            .transpose(0, 2, 1, 3)
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS * 2)
        )
        dst[
            ...,
            GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET:
            GGUF_Q4_K_TILE16_QMICRO_META_OFFSET,
        ] = (
            cols[..., 2:4]
            .transpose(0, 2, 1, 3)
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS * 2)
        )
        _write_q4_k_qmicro_records(
            dst,
            cols,
            experts=experts,
            blocks_per_row=blocks_per_row,
            meta_offset=GGUF_Q4_K_TILE16_QMICRO_META_OFFSET,
            q_offset=GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET,
        )
        _write_q4_k_tile16_q_region(
            dst,
            cols,
            experts=experts,
            blocks_per_row=blocks_per_row,
            column_major=False,
            q_offset=GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET,
        )

    return GGUFQ4KTile16QMicro(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q4_k_tile16_qmicro(
    packed: GGUFQ4KTile16QMicro | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw Q4_K bytes from T16-local qmicro tiles."""

    if isinstance(packed, GGUFQ4KTile16QMicro):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if (
        tiles.ndim != 4
        or tiles.shape[-1] != GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape "
            "[experts, out_tiles16, blocks_per_row, 2304]"
        )
    experts, out_tiles, blocks_per_row, _ = map(int, tiles.shape)
    inferred_out = out_tiles * GGUF_Q4_K_TILE16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {inferred_out}"
        )

    blocks = np.empty(
        (
            experts,
            inferred_out,
            blocks_per_row,
            GGUF_Q4_K_BLOCK_BYTES,
        ),
        dtype=np.uint8,
    )
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[
            :,
            out_tile
            * GGUF_Q4_K_TILE16_COLS : (out_tile + 1)
            * GGUF_Q4_K_TILE16_COLS,
        ]
        cols[..., 0:2] = (
            src[
                ...,
                GGUF_Q4_K_TILE16_QMICRO_D_OFFSET:
                GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET,
            ]
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS, 2)
            .transpose(0, 2, 1, 3)
        )
        cols[..., 2:4] = (
            src[
                ...,
                GGUF_Q4_K_TILE16_QMICRO_DMIN_OFFSET:
                GGUF_Q4_K_TILE16_QMICRO_META_OFFSET,
            ]
            .reshape(experts, blocks_per_row, GGUF_Q4_K_TILE16_COLS, 2)
            .transpose(0, 2, 1, 3)
        )

        records = src[
            ...,
            GGUF_Q4_K_TILE16_QMICRO_META_OFFSET:
            GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET,
        ].reshape(
            experts,
            blocks_per_row,
            2,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_TILE16_COLS // 4,
            3,
        )
        words = (
            records[..., 0].astype(np.uint32)
            | (records[..., 1].astype(np.uint32) << np.uint32(8))
            | (records[..., 2].astype(np.uint32) << np.uint32(16))
        )
        coeffs = np.stack(
            tuple(
                (
                    (words >> np.uint32(6 * lane)) & np.uint32(0x3F)
                ).astype(np.uint8)
                for lane in range(4)
            ),
            axis=-1,
        ).reshape(
            experts,
            blocks_per_row,
            2,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_TILE16_COLS,
        )
        scales = coeffs[:, :, 0].transpose(0, 3, 1, 2)
        mins = coeffs[:, :, 1].transpose(0, 3, 1, 2)
        cols[..., 4:16] = _pack_q4_k_scale_min(scales, mins)

        q_packed_cols = src[
            ..., GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET:
        ].reshape(
            experts,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
            GGUF_Q4_K_SUBBLOCK,
            GGUF_Q4_K_TILE16_COLS // 2,
        )
        q = np.empty(
            (
                experts,
                blocks_per_row,
                GGUF_Q4_K_SUBBLOCKS,
                GGUF_Q4_K_SUBBLOCK,
                GGUF_Q4_K_TILE16_COLS,
            ),
            dtype=np.uint8,
        )
        q[..., 0::2] = q_packed_cols & np.uint8(0x0F)
        q[..., 1::2] = q_packed_cols >> np.uint8(4)
        q_by_col = q.transpose(0, 4, 1, 2, 3)
        qs_pairs = np.empty(
            (
                experts,
                GGUF_Q4_K_TILE16_COLS,
                blocks_per_row,
                4,
                GGUF_Q4_K_SUBBLOCK,
            ),
            dtype=np.uint8,
        )
        for pair in range(4):
            qs_pairs[..., pair, :] = (
                q_by_col[..., 2 * pair, :] & np.uint8(0x0F)
            ) | (
                (q_by_col[..., 2 * pair + 1, :] & np.uint8(0x0F))
                << np.uint8(4)
            )
        cols[..., 16:144] = qs_pairs.reshape(
            experts,
            GGUF_Q4_K_TILE16_COLS,
            blocks_per_row,
            128,
        )

    return blocks.reshape(
        experts,
        inferred_out,
        blocks_per_row * GGUF_Q4_K_BLOCK_BYTES,
    )


def _bf16_u16_to_f32(arr: object) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(u16.shape).copy()


def pack_q8_1_mmq_ds4_from_bf16(x_bf16: object) -> np.ndarray:
    """Pack BF16 activations into llama.cpp-style DS4 ``block_q8_1_mmq`` bytes.

    The output has byte shape ``[rows, hidden / 128, 144]``. Each 144-byte block
    stores four FP16 ``(d, sum)`` pairs followed by 128 signed int8 quants. The
    sum is the original BF16 activation sum for each 32-wide Q8_1 subblock.
    """

    x = _bf16_u16_to_f32(x_bf16).astype(np.float32, copy=False)
    if x.ndim != 2:
        raise ValueError("x_bf16 must have shape [rows, hidden]")
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    if rows <= 0:
        raise ValueError("rows must be positive")
    if hidden <= 0 or hidden % GGUF_Q8_1_MMQ_BLOCK:
        raise ValueError("hidden dimension must be a positive multiple of 128 for DS4 Q8_1 MMQ")

    blocks = x.reshape(rows, hidden // GGUF_Q8_1_MMQ_BLOCK, 4, GGUF_Q8_1_BLOCK)
    max_abs = np.max(np.abs(blocks), axis=-1)
    d = (max_abs / 127.0).astype(np.float32)
    safe_d = np.where(d > 0.0, d, 1.0).astype(np.float32)
    qs = np.rint(blocks / safe_d[..., None]).clip(-127, 127).astype(np.int8)
    qs = np.where(d[..., None] > 0.0, qs, np.zeros_like(qs)).astype(np.int8, copy=False)
    sums = blocks.sum(axis=-1, dtype=np.float32).astype(np.float32)

    ds4 = np.empty((*d.shape, 2), dtype=np.uint16)
    ds4[..., 0] = d.astype(np.float16).view(np.uint16)
    ds4[..., 1] = sums.astype(np.float16).view(np.uint16)
    out = np.empty((rows, hidden // GGUF_Q8_1_MMQ_BLOCK, GGUF_Q8_1_MMQ_DS4_BYTES), dtype=np.uint8)
    out[..., :16] = ds4.reshape(rows, hidden // GGUF_Q8_1_MMQ_BLOCK, 8).view(np.uint8)
    out[..., 16:] = qs.reshape(rows, hidden // GGUF_Q8_1_MMQ_BLOCK, GGUF_Q8_1_MMQ_BLOCK).view(np.uint8)
    return np.ascontiguousarray(out)


def pack_gguf_q4_k_mmq_tile16_preview(raw_qweight: Any) -> GGUFQ4KMMQTile16Preview:
    """Build a host oracle preview of 16-column Q4_K MMQ tile operands.

    ``raw_qweight`` must have GGUF byte shape ``[out_features, bytes_per_row]``
    for one expert. The returned arrays are shaped like the future 16-column
    WMMA tile contract: ``q4`` is ``[out_tiles, 16, blocks, 8, 32]`` and
    ``scales``/``mins`` are ``[out_tiles, 16, blocks, 8]``.
    """

    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    if raw.ndim != 2:
        raise ValueError("raw_qweight must have GGUF byte shape [out_features, bytes_per_row]")
    out_features, bytes_per_row = (int(raw.shape[0]), int(raw.shape[1]))
    if out_features <= 0 or out_features % GGUF_Q4_K_TILE16_COLS != 0:
        raise ValueError("out_features must be positive and divisible by 16")
    if bytes_per_row <= 0 or bytes_per_row % GGUF_Q4_K_BLOCK_BYTES != 0:
        raise ValueError("bytes_per_row must be a positive multiple of 144")

    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    blocks = raw.reshape(out_features, blocks_per_row, GGUF_Q4_K_BLOCK_BYTES)
    d = blocks[..., 0:2].copy().view(np.float16).astype(np.float32).reshape(out_features, blocks_per_row)
    dmin = blocks[..., 2:4].copy().view(np.float16).astype(np.float32).reshape(out_features, blocks_per_row)
    sc, mn = unpack_q4_k_scale_min(blocks[..., 4:16].reshape(-1, 12))
    sc = sc.reshape(out_features, blocks_per_row, GGUF_Q4_K_SUBBLOCKS)
    mn = mn.reshape(out_features, blocks_per_row, GGUF_Q4_K_SUBBLOCKS)
    scales = d[..., None] * sc.astype(np.float32)
    mins = dmin[..., None] * mn.astype(np.float32)

    qs_pairs = blocks[..., 16:144].reshape(out_features, blocks_per_row, 4, GGUF_Q4_K_SUBBLOCK)
    q4_by_col = np.empty((out_features, blocks_per_row, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_SUBBLOCK), dtype=np.uint8)
    for sb in range(GGUF_Q4_K_SUBBLOCKS):
        packed = qs_pairs[..., sb >> 1, :]
        q4_by_col[..., sb, :] = ((packed >> np.uint8(4)) if (sb & 1) else packed) & np.uint8(0x0F)

    out_tiles = out_features // GGUF_Q4_K_TILE16_COLS
    return GGUFQ4KMMQTile16Preview(
        q4=q4_by_col.reshape(out_tiles, GGUF_Q4_K_TILE16_COLS, blocks_per_row, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_SUBBLOCK),
        scales=scales.reshape(out_tiles, GGUF_Q4_K_TILE16_COLS, blocks_per_row, GGUF_Q4_K_SUBBLOCKS).astype(np.float32),
        mins=mins.reshape(out_tiles, GGUF_Q4_K_TILE16_COLS, blocks_per_row, GGUF_Q4_K_SUBBLOCKS).astype(np.float32),
        in_features=blocks_per_row * QK_K,
        out_features=out_features,
    )


def _fp16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(bits, dtype=np.uint16)
    return u16.view(np.float16).astype(np.float32).reshape(u16.shape)


def gguf_q4_k_mmq_tile16_preview_matmul(x_q8_ds4: object, preview: GGUFQ4KMMQTile16Preview) -> np.ndarray:
    """Evaluate the DS4 Q8_1 x Q4_K MMQ preview in FP32 on CPU.

    This intentionally mirrors the scalar formula that the tiled WMMA port must
    preserve: ``sum((q4 * xq) * q4_scale * q8_d - q4_min * q8_sum)`` over each
    32-wide subblock.
    """

    x = np.ascontiguousarray(x_q8_ds4, dtype=np.uint8)
    if x.ndim != 3 or x.shape[-1] != GGUF_Q8_1_MMQ_DS4_BYTES:
        raise ValueError("x_q8_ds4 must have byte shape [rows, q8_blocks, 144]")
    rows = int(x.shape[0])
    expected_q8_blocks = preview.blocks_per_row * 2
    if int(x.shape[1]) != expected_q8_blocks:
        raise ValueError(f"x_q8_ds4 block count mismatch: expected {expected_q8_blocks}")

    out = np.zeros((rows, preview.out_features), dtype=np.float32)
    for out_tile in range(preview.out_tiles):
        for col in range(GGUF_Q4_K_TILE16_COLS):
            acc = np.zeros(rows, dtype=np.float32)
            for blk in range(preview.blocks_per_row):
                for sb in range(GGUF_Q4_K_SUBBLOCKS):
                    xb = x[:, blk * 2 + (sb >> 2)]
                    ds4 = xb[:, :16].copy().view(np.uint16).reshape(rows, 4, 2)
                    xd = _fp16_u16_to_f32(ds4[:, sb & 3, 0])
                    xsum = _fp16_u16_to_f32(ds4[:, sb & 3, 1])
                    xq_start = 16 + (sb & 3) * GGUF_Q8_1_BLOCK
                    xq = xb[:, xq_start : xq_start + GGUF_Q8_1_BLOCK].view(np.int8).astype(np.int32)
                    q4 = preview.q4[out_tile, col, blk, sb].astype(np.int32)
                    dot = xq @ q4
                    acc += (
                        preview.scales[out_tile, col, blk, sb] * xd * dot.astype(np.float32)
                        - preview.mins[out_tile, col, blk, sb] * xsum
                    ).astype(np.float32)
            out[:, out_tile * GGUF_Q4_K_TILE16_COLS + col] = acc
    return out


def repack_gguf_q4_k_pack8(raw_qweight: Any) -> GGUFQ4KPack8:
    """Repack raw GGUF ``block_q4_K`` bytes into a pack8 GEMV layout.

    The repack is lossless with respect to GGUF Q4_K math.  It moves the 4-bit
    quants for eight adjacent output channels into one int32 and precomputes
    per-32-value FP32 scale/min terms, avoiding repeated raw metadata decode in
    the device kernel.
    """

    raw = np.asarray(raw_qweight, dtype=np.uint8)
    out_features, bytes_per_row = Q4_K_PACK8_SHAPE.validate(raw.shape)

    blocks_per_row = bytes_per_row // GGUF_Q4_K_BLOCK_BYTES
    in_features = blocks_per_row * QK_K
    out_packed = out_features // GGUF_Q4_K_PACK
    groups32 = blocks_per_row * GGUF_Q4_K_SUBBLOCKS
    qweight_u32 = np.empty((out_packed, in_features), dtype=np.uint32)
    scales = np.empty((groups32, out_features), dtype=np.float32)
    mins = np.empty((groups32, out_features), dtype=np.float32)

    # Work in bounded row chunks so the vectorized nibble/metadata temporaries
    # stay cache-sized and peak host memory stays proportional to the chunk.
    blocks = raw.reshape(out_packed, GGUF_Q4_K_PACK, blocks_per_row, GGUF_Q4_K_BLOCK_BYTES)
    chunk_packs = max(1, 1024 // GGUF_Q4_K_PACK)
    for pack_start in range(0, out_packed, chunk_packs):
        pack_end = min(out_packed, pack_start + chunk_packs)
        n_packs = pack_end - pack_start
        chunk = blocks[pack_start:pack_end]
        q_bytes = qweight_u32[pack_start:pack_end].view(np.uint8).reshape(
            n_packs,
            blocks_per_row,
            QK_K,
            GGUF_Q4_K_PACK // 2,
        )
        qs = chunk[..., 16:144].reshape(
            n_packs,
            GGUF_Q4_K_PACK,
            blocks_per_row,
            4,
            1,
            GGUF_Q4_K_SUBBLOCK,
        )
        q = (
            (qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 1, 1, 2, 1))
            & np.uint8(0x0F)
        ).reshape(n_packs, GGUF_Q4_K_PACK, blocks_per_row, QK_K)
        # AWQ lane order maps nibbles as [0, 2, 4, 6, 1, 3, 5, 7] into the
        # little-endian bytes of the packed int32.
        q_bytes[..., 0] = q[:, 0] | (q[:, 2] << np.uint8(4))
        q_bytes[..., 1] = q[:, 4] | (q[:, 6] << np.uint8(4))
        q_bytes[..., 2] = q[:, 1] | (q[:, 3] << np.uint8(4))
        q_bytes[..., 3] = q[:, 5] | (q[:, 7] << np.uint8(4))

        d = (
            chunk[..., 0:2]
            .copy()
            .view(np.float16)
            .astype(np.float32)
            .reshape(n_packs, GGUF_Q4_K_PACK, blocks_per_row)
        )
        dmin = (
            chunk[..., 2:4]
            .copy()
            .view(np.float16)
            .astype(np.float32)
            .reshape(n_packs, GGUF_Q4_K_PACK, blocks_per_row)
        )
        sc, minv = unpack_q4_k_scale_min(
            chunk[..., 4:16].reshape(-1, 12)
        )
        sc = sc.reshape(
            n_packs,
            GGUF_Q4_K_PACK,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
        )
        minv = minv.reshape(
            n_packs,
            GGUF_Q4_K_PACK,
            blocks_per_row,
            GGUF_Q4_K_SUBBLOCKS,
        )
        scale_values = d[..., None] * sc.astype(np.float32)
        min_values = dmin[..., None] * minv.astype(np.float32)
        col_start = pack_start * GGUF_Q4_K_PACK
        col_end = pack_end * GGUF_Q4_K_PACK
        scales[:, col_start:col_end] = scale_values.transpose(2, 3, 0, 1).reshape(
            groups32,
            n_packs * GGUF_Q4_K_PACK,
        )
        mins[:, col_start:col_end] = min_values.transpose(2, 3, 0, 1).reshape(
            groups32,
            n_packs * GGUF_Q4_K_PACK,
        )

    return GGUFQ4KPack8(
        qweight=qweight_u32.view(np.int32),
        scales=scales,
        mins=mins,
        in_features=in_features,
        out_features=out_features,
    )


__all__ = [
    "GGUF_Q4_K",
    "GGUF_Q4_K_BLOCK_BYTES",
    "GGUF_Q4_K_PACK",
    "GGUF_Q4_K_TILE16_BLOCK_BYTES",
    "GGUF_Q4_K_TILE16_COLS",
    "GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES",
    "GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES",
    "GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES",
    "GGUF_Q4_K_TILE16_QMICRO_META_OFFSET",
    "GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET",
    "GGUF_Q4_K_SUBBLOCK",
    "GGUF_Q4_K_SUBBLOCKS",
    "GGUF_Q4_K_T16_V1",
    "GGUF_Q8_1_BLOCK",
    "GGUF_Q8_1_MMQ_BLOCK",
    "GGUF_Q8_1_MMQ_DS4_BYTES",
    "GGUFQ4KMMQTile16Preview",
    "GGUFQ4KPack8",
    "GGUFQ4KQMicroT16Quant",
    "GGUFQ4KTile16",
    "GGUFQ4KTile16Lite",
    "GGUFQ4KTile16QMicro",
    "GGUFQ4KQuant",
    "GGUFQ4KT16Quant",
    "GGUF_Q4_K_QMICRO_T16_V1",
    "awq_pack8_shift_for_lane",
    "gguf_q4_k_mmq_tile16_preview_matmul",
    "interleave_gguf_q4_k_tile16_dual",
    "pack_gguf_q4_k_mmq_tile16_preview",
    "pack_q8_1_mmq_ds4_from_bf16",
    "repack_gguf_q4_k_pack8",
    "quantize_gguf_q4_k",
    "repack_gguf_q4_k_tile16",
    "repack_gguf_q4_k_tile16_lite",
    "repack_gguf_q4_k_tile16_qmicro",
    "unpack_gguf_q4_k_tile16",
    "unpack_gguf_q4_k_tile16_dual",
    "unpack_gguf_q4_k_tile16_lite",
    "unpack_gguf_q4_k_tile16_qmicro",
]
