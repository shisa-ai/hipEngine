"""T16 replacement-layout helpers for GGUF K-family decode kernels.

These helpers are deliberately CPU-side and bit-lossless.  They define the
resident byte layouts that the P9.H3 HIP rows=1 decode kernels will consume, and
provide inverse transforms for tests/oracles.  Runtime benchmark paths must use
these layouts as replacements for covered raw GGUF tensors, not as always-on
sidecars next to raw expert weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.quant.gguf import QK_K, unpack_q4_k_scale_min
from hipengine.quant.registry import register_quant
from hipengine.quant.gguf_repack import (
    GGUFRepackShape, Q5_K_T16_SHAPE, Q6_K_T16_SHAPE,
    Q8_0_T16_SHAPE,
)

GGUF_T16_COLS = 16

GGUF_Q5_K_BLOCK_BYTES = 176
GGUF_Q5_K_SUBBLOCKS = 8
GGUF_Q5_K_SUBBLOCK = 32
GGUF_Q5_K_T16_D_OFFSET = 0
GGUF_Q5_K_T16_DMIN_OFFSET = GGUF_Q5_K_T16_D_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_K_T16_SCALE_OFFSET = GGUF_Q5_K_T16_DMIN_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_K_T16_MIN_OFFSET = GGUF_Q5_K_T16_SCALE_OFFSET + GGUF_Q5_K_SUBBLOCKS * GGUF_T16_COLS
GGUF_Q5_K_T16_QL_OFFSET = GGUF_Q5_K_T16_MIN_OFFSET + GGUF_Q5_K_SUBBLOCKS * GGUF_T16_COLS
GGUF_Q5_K_T16_QH_OFFSET = GGUF_Q5_K_T16_QL_OFFSET + GGUF_Q5_K_SUBBLOCKS * GGUF_Q5_K_SUBBLOCK * (GGUF_T16_COLS // 2)
GGUF_Q5_K_T16_BLOCK_BYTES = GGUF_Q5_K_T16_QH_OFFSET + GGUF_Q5_K_SUBBLOCKS * GGUF_Q5_K_SUBBLOCK * (GGUF_T16_COLS // 8)

# Byte-neutral Q5 qmicro keeps T16's d/dmin and quant planes while encoding
# each four-column group of 6-bit scale/min coefficients in one 24-bit record.
GGUF_Q5_K_QMICRO_T16_D_OFFSET = 0
GGUF_Q5_K_QMICRO_T16_DMIN_OFFSET = GGUF_Q5_K_QMICRO_T16_D_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_K_QMICRO_T16_META_OFFSET = GGUF_Q5_K_QMICRO_T16_DMIN_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_K_QMICRO_T16_QL_OFFSET = (
    GGUF_Q5_K_QMICRO_T16_META_OFFSET + 2 * GGUF_Q5_K_SUBBLOCKS * (GGUF_T16_COLS // 4) * 3
)
GGUF_Q5_K_QMICRO_T16_QH_OFFSET = (
    GGUF_Q5_K_QMICRO_T16_QL_OFFSET
    + GGUF_Q5_K_SUBBLOCKS * GGUF_Q5_K_SUBBLOCK * (GGUF_T16_COLS // 2)
)
GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES = (
    GGUF_Q5_K_QMICRO_T16_QH_OFFSET
    + GGUF_Q5_K_SUBBLOCKS * GGUF_Q5_K_SUBBLOCK * (GGUF_T16_COLS // 8)
)

# Planar Q5 qmicro: the qmicro ql/qh planes are reordered into the same
# 12-byte dp4a record shape as the Q6 planar qmicro (per subblock x column
# quartet x 4-quant pack: four col0/col1 low-nibble bytes, four col2/col3
# bytes, then four bytes of packed per-column high bits). d/dmin planes and
# the 24-bit scale/min metadata records are carried over unchanged.
GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES = 12  # matches GGUF_Q6_K_T16_QMICRO_RECORD_BYTES
GGUF_Q5_K_QMICRO_PLANAR_T16_BLOCK_BYTES = (
    GGUF_Q5_K_QMICRO_T16_QL_OFFSET
    + GGUF_Q5_K_SUBBLOCKS * (GGUF_T16_COLS // 4) * (GGUF_Q5_K_SUBBLOCK // 4)
    * GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES
)

GGUF_Q6_K_BLOCK_BYTES = 210
GGUF_Q6_K_GROUPS = 16
GGUF_Q6_K_T16_D_OFFSET = 0
GGUF_Q6_K_T16_SCALE_OFFSET = GGUF_Q6_K_T16_D_OFFSET + GGUF_T16_COLS * 2
GGUF_Q6_K_T16_QL_OFFSET = GGUF_Q6_K_T16_SCALE_OFFSET + GGUF_Q6_K_GROUPS * GGUF_T16_COLS
GGUF_Q6_K_T16_QH_OFFSET = GGUF_Q6_K_T16_QL_OFFSET + QK_K * (GGUF_T16_COLS // 2)
GGUF_Q6_K_T16_BLOCK_BYTES = GGUF_Q6_K_T16_QH_OFFSET + QK_K * (GGUF_T16_COLS // 4)
GGUF_Q6_K_T16_QMICRO_OFFSET = GGUF_Q6_K_T16_QL_OFFSET
GGUF_Q6_K_T16_QMICRO_RECORD_BYTES = 12

GGUF_Q8_0_BLOCK_BYTES = 34
GGUF_Q8_0_QK = 32
GGUF_Q8_0_T16_D_OFFSET = 0
GGUF_Q8_0_T16_Q_OFFSET = GGUF_Q8_0_T16_D_OFFSET + GGUF_T16_COLS * 2
GGUF_Q8_0_T16_BLOCK_BYTES = GGUF_Q8_0_T16_Q_OFFSET + GGUF_Q8_0_QK * GGUF_T16_COLS
# Bit-transpose table for the Q5_K QH plane.  A pair of packed column bytes
# maps to the two 8-bit subblock outputs contributed by those columns, so the
# QH permutation needs four lookups per column group instead of eight scalar
# shift/mask passes.  The table is 512 KiB and read-only after import.
_BIT_SPREAD = np.zeros(256, dtype=np.uint64)
for _spread_value in range(256):
    _spread_bits = 0
    for _spread_sb in range(8):
        if (_spread_value >> _spread_sb) & 1:
            _spread_bits |= 1 << (8 * _spread_sb)
    _BIT_SPREAD[_spread_value] = _spread_bits
_BIT_SPREAD_PAIR = (
    _BIT_SPREAD[:, None] | (_BIT_SPREAD[None, :] << np.uint64(1))
).ravel()


def _write_q5_k_scale_min_planes(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    chunk_tiles: int,
    blocks_per_row: int,
    scale_offset: int,
    q_offset: int,
) -> None:
    """Expand a chunk's packed Q5_K scale/min metadata into tile planes."""

    meta = cols[..., 4:16].reshape(
        experts,
        chunk_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        3,
        4,
    )
    d = meta[..., 0, :]
    m = meta[..., 1, :]
    md = meta[..., 2, :]
    sm = dst[..., scale_offset:q_offset].reshape(
        experts,
        chunk_tiles,
        blocks_per_row,
        2,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_T16_COLS,
    )
    sm[..., 0, 0:4, :] = (d & np.uint8(0x3F)).transpose(0, 1, 3, 4, 2)
    sm[..., 0, 4:8, :] = (
        (md & np.uint8(0x0F)) | ((d >> np.uint8(2)) & np.uint8(0x30))
    ).transpose(0, 1, 3, 4, 2)
    sm[..., 1, 0:4, :] = (m & np.uint8(0x3F)).transpose(0, 1, 3, 4, 2)
    sm[..., 1, 4:8, :] = (
        (md >> np.uint8(4)) | ((m >> np.uint8(2)) & np.uint8(0x30))
    ).transpose(0, 1, 3, 4, 2)


def _write_q5_k_qmicro_records(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    chunk_tiles: int,
    blocks_per_row: int,
    meta_offset: int,
    q_offset: int,
) -> None:
    """Pack a chunk's Q5_K qmicro scale/min records directly."""

    meta = cols[..., 4:16].reshape(
        experts,
        chunk_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        3,
        4,
    )
    d = meta[..., 0, :]
    m = meta[..., 1, :]
    md = meta[..., 2, :]
    scales = np.empty(
        (
            experts,
            chunk_tiles,
            GGUF_T16_COLS,
            blocks_per_row,
            GGUF_Q5_K_SUBBLOCKS,
        ),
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
    coeffs = np.stack((scales, mins), axis=-2).transpose(0, 1, 3, 4, 5, 2)
    quartets = coeffs.reshape(
        experts,
        chunk_tiles,
        blocks_per_row,
        2,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_T16_COLS // 4,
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
        chunk_tiles,
        blocks_per_row,
        2,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_T16_COLS // 4,
        3,
    )
    records[..., 0] = words.astype(np.uint8)
    records[..., 1] = (words >> np.uint32(8)).astype(np.uint8)
    records[..., 2] = (words >> np.uint32(16)).astype(np.uint8)


def _write_q5_k_ql_region(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    chunk_tiles: int,
    blocks_per_row: int,
    ql_offset: int,
    qh_offset: int,
) -> None:
    """Pack a chunk's Q5_K low-nibble plane directly into tile order."""

    ql6 = cols[..., 48:176].reshape(
        experts,
        chunk_tiles,
        GGUF_T16_COLS // 2,
        2,
        blocks_per_row,
        4,
        GGUF_Q5_K_SUBBLOCK,
    )
    c0 = ql6[:, :, :, 0]
    c1 = ql6[:, :, :, 1]
    lo = (c0 & np.uint8(0x0F)) | (
        (c1 & np.uint8(0x0F)) << np.uint8(4)
    )
    hi = (c0 >> np.uint8(4)) | (c1 & np.uint8(0xF0))
    ql_view = dst[..., ql_offset:qh_offset].reshape(
        experts,
        chunk_tiles,
        blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_Q5_K_SUBBLOCK,
        GGUF_T16_COLS // 2,
    )
    ql_view[:, :, :, 0::2, :, :] = lo.transpose(0, 1, 3, 4, 5, 2)
    ql_view[:, :, :, 1::2, :, :] = hi.transpose(0, 1, 3, 4, 5, 2)


def _write_q5_k_qh_region(
    dst: np.ndarray,
    cols: np.ndarray,
    *,
    experts: int,
    chunk_tiles: int,
    blocks_per_row: int,
    qh_offset: int,
) -> None:
    """Transpose a chunk's Q5_K high-bit plane with the pair lookup table."""

    qh_view = dst[..., qh_offset:].reshape(
        experts,
        chunk_tiles,
        blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_Q5_K_SUBBLOCK,
        GGUF_T16_COLS // 8,
    )
    qh_cols = cols[..., 16:48].reshape(
        experts,
        chunk_tiles,
        GGUF_T16_COLS // 8,
        8,
        blocks_per_row,
        GGUF_Q5_K_SUBBLOCK,
    )
    for group_idx in range(GGUF_T16_COLS // 8):
        group = qh_cols[:, :, group_idx]
        acc = np.zeros(
            (experts, chunk_tiles, blocks_per_row, GGUF_Q5_K_SUBBLOCK),
            dtype=np.uint64,
        )
        for col in range(0, 8, 2):
            idx = (
                group[:, :, col].astype(np.uint16) << np.uint16(8)
            ) | group[:, :, col + 1].astype(np.uint16)
            acc |= (
                _BIT_SPREAD_PAIR[idx.ravel()]
                .reshape(experts, chunk_tiles, blocks_per_row, GGUF_Q5_K_SUBBLOCK)
                << np.uint64(col)
            )
        out = acc.view(np.uint8).reshape(
            experts,
            chunk_tiles,
            blocks_per_row,
            GGUF_Q5_K_SUBBLOCK,
            8,
        )
        qh_view[:, :, :, :, :, group_idx] = out.transpose(0, 1, 2, 4, 3)


def _tile_chunks(out_tiles: int, chunk_tiles: int):
    if chunk_tiles >= out_tiles:
        yield 0, out_tiles
        return
    for start in range(0, out_tiles, chunk_tiles):
        yield start, min(out_tiles, start + chunk_tiles)



@dataclass(frozen=True)
class GGUFQ5KT16Quant:
    """T16 replacement-layout plugin key for GGUF block_q5_K weights."""

    name: str = "gguf_q5_k_t16_v1"
    weight_storage: str = "gguf_block_q5_k_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock32_scale_min"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


@dataclass(frozen=True)
class GGUFQ5KQMicroT16Quant:
    """Byte-neutral qmicro T16 plugin key for GGUF block_q5_K weights."""

    name: str = "gguf_q5_k_qmicro_t16_v1"
    weight_storage: str = "gguf_block_q5_k_qmicro_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock32_scale_min_packed24x4"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_qmicro_gemv"


@dataclass(frozen=True)
class GGUFQ6KT16Quant:
    """T16 replacement-layout plugin key for GGUF block_q6_K weights."""

    name: str = "gguf_q6_k_t16_v1"
    weight_storage: str = "gguf_block_q6_k_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock16_scale"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


@dataclass(frozen=True)
class GGUFQ6KT16QMicroPlanarQuant:
    """Planar-qmicro replacement-layout key for dense Q6T16 weights."""

    name: str = "gguf_q6_k_t16_qmicro_planar_v1"
    weight_storage: str = "gguf_block_q6_k_t16_qmicro_planar_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block256_subblock16_scale"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


@dataclass(frozen=True)
class GGUFQ80T16Quant:
    """T16 replacement-layout plugin key for GGUF block_q8_0 weights."""

    name: str = "gguf_q8_0_t16_v1"
    weight_storage: str = "gguf_block_q8_0_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block32_scale"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


@dataclass(frozen=True)
class GGUFQ5KTile16:
    """Tile-major Q5_K selected-expert replacement layout.

    ``tiles`` has shape ``[experts, out_tiles16, blocks_per_row, 2880]``.
    """

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_T16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ5KQMicroTile16:
    """Byte-neutral Q5_K T16 layout with packed 24-bit metadata records."""

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_T16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ6KTile16:
    """Tile-major Q6_K selected-expert replacement layout.

    ``tiles`` has shape ``[experts, out_tiles16, blocks_per_row, 3360]``.
    """

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_T16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K


@dataclass(frozen=True)
class GGUFQ80Tile16:
    """Tile-major Q8_0 dense/shared replacement layout.

    ``tiles`` has shape ``[out_tiles16, blocks_per_row, 544]``.
    """

    tiles: np.ndarray
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_T16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // GGUF_Q8_0_QK


GGUF_Q5_K_T16_V1 = register_quant(GGUFQ5KT16Quant())
GGUF_Q5_K_QMICRO_T16_V1 = register_quant(GGUFQ5KQMicroT16Quant())
GGUF_Q6_K_T16_V1 = register_quant(GGUFQ6KT16Quant())
GGUF_Q6_K_T16_QMICRO_PLANAR_V1 = register_quant(
    GGUFQ6KT16QMicroPlanarQuant()
)
GGUF_Q8_0_T16_V1 = register_quant(GGUFQ80T16Quant())


@dataclass(frozen=True)
class GGUFQ51T16Quant:
    """T16 replacement-layout plugin key for GGUF block_q5_1 expert weights."""

    name: str = "gguf_q5_1_t16_v1"
    weight_storage: str = "gguf_block_q5_1_t16_v1"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32_accum"
    scale_granularity: str = "block32_scale_min"
    calibration_artifact: str = "gguf"
    kernel_family: str = "gguf_t16_gemv"


GGUF_Q5_1_T16_V1 = register_quant(GGUFQ51T16Quant())

# Q5_1 tile layout: one tile per 16 output columns per 32-element K block.
# A raw Q5_1 block is 24 bytes (d fp16, m fp16, 32 high bits, 16 low-nibble
# bytes), so the header regions are 32 bytes each and the value region stores
# one pre-combined byte per (column, K value): ``v = low | (high << 4)``, the
# exact integer the production kernel decodes, stored col-major so one
# lane's thirty-two values (both 16-value K tiles of one block) are one
# contiguous 32-byte run: byte for (col, kt, k) at V + col*32 + kt*16 + k.
GGUF_Q5_1_BLOCK_BYTES = 24
GGUF_Q5_1_T16_D_OFFSET = 0
GGUF_Q5_1_T16_M_OFFSET = GGUF_Q5_1_T16_D_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_1_T16_V_OFFSET = GGUF_Q5_1_T16_M_OFFSET + GGUF_T16_COLS * 2
GGUF_Q5_1_T16_K_TILE = 16
GGUF_Q5_1_T16_V_KTILE_BYTES = GGUF_T16_COLS * GGUF_Q5_1_T16_K_TILE
GGUF_Q5_1_T16_BLOCK_BYTES = (
    GGUF_Q5_1_T16_V_OFFSET
    + 2 * GGUF_Q5_1_T16_V_KTILE_BYTES
)


@dataclass(frozen=True)
class GGUFQ51Tile16:
    """Tile-major Q5_1 selected-expert replacement layout.

    ``tiles`` has shape ``[experts, out_tiles16, blocks_per_row, 576]``
    where ``blocks_per_row = in_features // 32`` and each tile block covers
    16 output columns and one 32-element K block.
    """

    tiles: np.ndarray
    experts: int
    out_features: int
    in_features: int

    @property
    def out_tiles(self) -> int:
        return self.out_features // GGUF_T16_COLS

    @property
    def blocks_per_row(self) -> int:
        return self.in_features // 32


def repack_gguf_q5_1_tile16(raw_qweight: Any) -> GGUFQ51Tile16:
    """Repack rank-3 raw GGUF Q5_1 expert weights into Q5_1T16 tiles.

    Bit-lossless: :func:`unpack_gguf_q5_1_tile16` reconstructs the original
    raw bytes exactly. The value region stores ``low | (high << 4)`` per
    (column, K value) -- the same integer the device decoder derives from the
    nibble and high-bit planes -- so the tiles carry no arithmetic the raw
    blocks do not.
    """

    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    if raw.ndim != 3:
        raise ValueError(
            "raw_qweight must have GGUF Q5_1 expert byte shape "
            "[experts, out_features, bytes_per_row] (rank-3)"
        )
    experts, out_features, bytes_per_row = raw.shape
    if experts <= 0 or out_features <= 0 or out_features % GGUF_T16_COLS:
        raise ValueError(
            "out_features must be positive and divisible by "
            f"{GGUF_T16_COLS}"
        )
    if bytes_per_row <= 0 or bytes_per_row % GGUF_Q5_1_BLOCK_BYTES:
        raise ValueError(
            "bytes_per_row must be a positive multiple of "
            f"{GGUF_Q5_1_BLOCK_BYTES}"
        )
    blocks_per_row = bytes_per_row // GGUF_Q5_1_BLOCK_BYTES
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(experts, out_features, blocks_per_row, GGUF_Q5_1_BLOCK_BYTES)
    tiles = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_1_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for out_tile in range(out_tiles):
        cols = blocks[:, out_tile * GGUF_T16_COLS : (out_tile + 1) * GGUF_T16_COLS]
        # cols: [E, 16, B, 24]
        dst = tiles[:, out_tile]
        dst[..., GGUF_Q5_1_T16_D_OFFSET:GGUF_Q5_1_T16_M_OFFSET] = (
            cols[..., 0:2].transpose(0, 2, 1, 3).reshape(
                experts, blocks_per_row, GGUF_T16_COLS * 2
            )
        )
        dst[..., GGUF_Q5_1_T16_M_OFFSET:GGUF_Q5_1_T16_V_OFFSET] = (
            cols[..., 2:4].transpose(0, 2, 1, 3).reshape(
                experts, blocks_per_row, GGUF_T16_COLS * 2
            )
        )
        qh = cols[..., 4:8].view(np.uint32)  # [E, 16, B, 1]
        qs = cols[..., 8:24]  # [E, 16, B, 16] nibble pairs
        k = np.arange(32, dtype=np.uint16)
        low = np.empty((experts, GGUF_T16_COLS, blocks_per_row, 32), dtype=np.uint8)
        # A raw qs byte j holds elements j (low nibble) and j + 16 (high
        # nibble), exactly as the production decoder reads them.
        packed = qs[..., k & np.uint16(15)]  # [E, 16, B, 32]
        low[..., :] = np.where(
            k < 16,
            (packed & np.uint8(0x0F)),
            (packed >> np.uint8(4)),
        )
        high = ((qh >> k.reshape(1, 1, 1, 32)) & np.uint32(1)).astype(np.uint8)
        v = (low | (high << np.uint8(4))).reshape(
            experts, GGUF_T16_COLS, blocks_per_row, 2, GGUF_Q5_1_T16_K_TILE
        )
        # v: [E, 16, B, 2, 16] -- (col, k-tile, k-in-tile); store so that the
        # byte for (col, kt, k) lands at V + col*32 + kt*16 + k.
        v = v.transpose(0, 2, 1, 3, 4)  # [E, B, 16, 2, 16]
        dst[..., GGUF_Q5_1_T16_V_OFFSET:] = v.reshape(
            experts, blocks_per_row, GGUF_Q5_1_T16_BLOCK_BYTES - GGUF_Q5_1_T16_V_OFFSET
        )

    return GGUFQ51Tile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * 32,
    )


def unpack_gguf_q5_1_tile16(
    packed: GGUFQ51Tile16 | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q5_1 expert bytes from Q5_1T16 tiles."""

    if isinstance(packed, GGUFQ51Tile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q5_1_T16_BLOCK_BYTES:
        raise ValueError(
            "tiles must have shape "
            f"[experts, out_tiles16, blocks_per_row, {GGUF_Q5_1_T16_BLOCK_BYTES}]"
        )
    experts, out_tiles, blocks_per_row, _ = (
        int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2]), int(tiles.shape[3])
    )
    inferred_out = out_tiles * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {inferred_out}"
        )

    blocks = np.empty(
        (experts, inferred_out, blocks_per_row, GGUF_Q5_1_BLOCK_BYTES),
        dtype=np.uint8,
    )
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[:, out_tile * GGUF_T16_COLS : (out_tile + 1) * GGUF_T16_COLS]
        cols[..., 0:2] = src[..., GGUF_Q5_1_T16_D_OFFSET:GGUF_Q5_1_T16_M_OFFSET].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(0, 2, 1, 3)
        cols[..., 2:4] = src[..., GGUF_Q5_1_T16_M_OFFSET:GGUF_Q5_1_T16_V_OFFSET].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(0, 2, 1, 3)
        v = src[..., GGUF_Q5_1_T16_V_OFFSET:].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2, GGUF_Q5_1_T16_K_TILE
        ).transpose(0, 2, 1, 3, 4)  # [E, 16, B, 2, 16]
        v = v.reshape(experts, GGUF_T16_COLS, blocks_per_row, 32)
        low = v & np.uint8(0x0F)
        # A raw qs byte j holds elements j (low nibble) and j + 16 (high
        # nibble), the inverse of the repack's pairing.
        qs = low[..., 0:16] | (low[..., 16:32] << np.uint8(4))
        cols[..., 8:24] = qs
        high = (v >> np.uint8(4)) & np.uint8(1)
        qh = np.zeros((experts, GGUF_T16_COLS, blocks_per_row), dtype=np.uint32)
        for kk in range(32):
            qh |= high[..., kk].astype(np.uint32) << np.uint32(kk)
        cols[..., 4:8] = qh[..., :, :, None].view(np.uint8).reshape(
            experts, GGUF_T16_COLS, blocks_per_row, 4
        )

    return blocks.reshape(experts, inferred_out, blocks_per_row * GGUF_Q5_1_BLOCK_BYTES)


def _pack_q4_k_scale_min(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """Inverse of ``unpack_q4_k_scale_min`` for uint8 scale/min arrays."""

    sc = np.asarray(scales, dtype=np.uint8)
    mn = np.asarray(mins, dtype=np.uint8)
    if sc.shape != mn.shape or sc.shape[-1] != GGUF_Q5_K_SUBBLOCKS:
        raise ValueError("scales/mins must have matching shape ending in 8")
    packed = np.empty((*sc.shape[:-1], 12), dtype=np.uint8)
    packed[..., 0:4] = (sc[..., 0:4] & np.uint8(0x3F)) | ((sc[..., 4:8] & np.uint8(0x30)) << np.uint8(2))
    packed[..., 4:8] = (mn[..., 0:4] & np.uint8(0x3F)) | ((mn[..., 4:8] & np.uint8(0x30)) << np.uint8(2))
    packed[..., 8:12] = (sc[..., 4:8] & np.uint8(0x0F)) | ((mn[..., 4:8] & np.uint8(0x0F)) << np.uint8(4))
    return packed


def _as_expert_raw(raw_qweight: Any, *, shape: GGUFRepackShape) -> tuple[np.ndarray, int, int, int, int]:
    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    experts, out_features, bytes_per_row = shape.validate(raw.shape)
    return raw, experts, out_features, bytes_per_row, bytes_per_row // shape.block_bytes


def _as_dense_raw(raw_qweight: Any, *, shape: GGUFRepackShape) -> tuple[np.ndarray, int, int, int]:
    raw = np.ascontiguousarray(raw_qweight, dtype=np.uint8)
    out_features, bytes_per_row = shape.validate(raw.shape)
    return raw, out_features, bytes_per_row, bytes_per_row // shape.block_bytes


def repack_gguf_q5_k_tile16(raw_qweight: Any) -> GGUFQ5KTile16:
    """Repack rank-3 raw GGUF Q5_K expert weights into bit-lossless Q5T16 tiles."""

    raw, experts, out_features, _bytes_per_row, blocks_per_row = _as_expert_raw(
        raw_qweight,
        shape=Q5_K_T16_SHAPE,
    )
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        GGUF_Q5_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_K_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for tile_start, tile_end in _tile_chunks(out_tiles, 2):
        chunk_tiles = tile_end - tile_start
        cols = blocks[:, tile_start:tile_end]
        dst = tiles[:, tile_start:tile_end]
        dst[..., GGUF_Q5_K_T16_D_OFFSET:GGUF_Q5_K_T16_DMIN_OFFSET] = (
            cols[..., 0:2]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        dst[..., GGUF_Q5_K_T16_DMIN_OFFSET:GGUF_Q5_K_T16_SCALE_OFFSET] = (
            cols[..., 2:4]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        _write_q5_k_scale_min_planes(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            scale_offset=GGUF_Q5_K_T16_SCALE_OFFSET,
            q_offset=GGUF_Q5_K_T16_QL_OFFSET,
        )
        _write_q5_k_ql_region(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            ql_offset=GGUF_Q5_K_T16_QL_OFFSET,
            qh_offset=GGUF_Q5_K_T16_QH_OFFSET,
        )
        _write_q5_k_qh_region(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            qh_offset=GGUF_Q5_K_T16_QH_OFFSET,
        )

    return GGUFQ5KTile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q5_k_tile16(packed: GGUFQ5KTile16 | np.ndarray, *, out_features: int | None = None) -> np.ndarray:
    """Reconstruct raw GGUF Q5_K expert bytes from Q5T16 tiles."""

    if isinstance(packed, GGUFQ5KTile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q5_K_T16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [experts, out_tiles16, blocks_per_row, 2880]")
    experts, out_tiles, blocks_per_row, _ = (int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2]), int(tiles.shape[3]))
    inferred_out = out_tiles * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(f"out_features mismatch: expected {expected_out}, tile layout implies {inferred_out}")

    blocks = np.empty((experts, inferred_out, blocks_per_row, GGUF_Q5_K_BLOCK_BYTES), dtype=np.uint8)
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[:, out_tile * GGUF_T16_COLS : (out_tile + 1) * GGUF_T16_COLS]
        cols[..., 0:2] = src[..., GGUF_Q5_K_T16_D_OFFSET:GGUF_Q5_K_T16_DMIN_OFFSET].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(0, 2, 1, 3)
        cols[..., 2:4] = src[..., GGUF_Q5_K_T16_DMIN_OFFSET:GGUF_Q5_K_T16_SCALE_OFFSET].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(0, 2, 1, 3)
        sc = src[..., GGUF_Q5_K_T16_SCALE_OFFSET:GGUF_Q5_K_T16_MIN_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS
        ).transpose(0, 3, 1, 2)
        mn = src[..., GGUF_Q5_K_T16_MIN_OFFSET:GGUF_Q5_K_T16_QL_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS
        ).transpose(0, 3, 1, 2)
        cols[..., 4:16] = _pack_q4_k_scale_min(sc, mn)

        ql_packed_cols = src[..., GGUF_Q5_K_T16_QL_OFFSET:GGUF_Q5_K_T16_QH_OFFSET].reshape(
            experts,
            blocks_per_row,
            GGUF_Q5_K_SUBBLOCKS,
            GGUF_Q5_K_SUBBLOCK,
            GGUF_T16_COLS // 2,
        )
        ql = np.empty((experts, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS), dtype=np.uint8)
        ql[..., 0::2] = ql_packed_cols & np.uint8(0x0F)
        ql[..., 1::2] = ql_packed_cols >> np.uint8(4)
        ql_by_col = ql.transpose(0, 4, 1, 2, 3)
        ql_pairs = np.empty((experts, GGUF_T16_COLS, blocks_per_row, 4, GGUF_Q5_K_SUBBLOCK), dtype=np.uint8)
        for pair in range(4):
            ql_pairs[..., pair, :] = (ql_by_col[..., 2 * pair, :] & np.uint8(0x0F)) | (
                (ql_by_col[..., 2 * pair + 1, :] & np.uint8(0x0F)) << np.uint8(4)
            )
        cols[..., 48:176] = ql_pairs.reshape(experts, GGUF_T16_COLS, blocks_per_row, 128)

        qh_packed_cols = src[..., GGUF_Q5_K_T16_QH_OFFSET:].reshape(
            experts,
            blocks_per_row,
            GGUF_Q5_K_SUBBLOCKS,
            GGUF_Q5_K_SUBBLOCK,
            GGUF_T16_COLS // 8,
        )
        qh_bits = (
            qh_packed_cols[..., None] >> np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 1, 1, 8)
        ) & np.uint8(0x01)
        qh_by_col = qh_bits.reshape(experts, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS).transpose(0, 4, 1, 2, 3)
        qh_raw = np.zeros((experts, GGUF_T16_COLS, blocks_per_row, GGUF_Q5_K_SUBBLOCK), dtype=np.uint8)
        for sb in range(GGUF_Q5_K_SUBBLOCKS):
            qh_raw |= (qh_by_col[..., sb, :] & np.uint8(0x01)) << np.uint8(sb)
        cols[..., 16:48] = qh_raw

    return blocks.reshape(experts, inferred_out, blocks_per_row * GGUF_Q5_K_BLOCK_BYTES)


def convert_gguf_q5_k_tile16_to_qmicro(
    packed: GGUFQ5KTile16 | np.ndarray,
) -> GGUFQ5KQMicroTile16:
    """Compact expanded Q5T16 scale/min planes into exact 24-bit records."""

    tiles = np.asarray(packed.tiles if isinstance(packed, GGUFQ5KTile16) else packed, dtype=np.uint8)
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q5_K_T16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [experts, out_tiles16, blocks_per_row, 2880]")
    experts, out_tiles, blocks_per_row, _ = map(int, tiles.shape)
    compact = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )
    compact[..., :GGUF_Q5_K_QMICRO_T16_META_OFFSET] = tiles[..., :GGUF_Q5_K_T16_SCALE_OFFSET]
    scales = tiles[..., GGUF_Q5_K_T16_SCALE_OFFSET:GGUF_Q5_K_T16_MIN_OFFSET].reshape(
        experts, out_tiles, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS
    )
    mins = tiles[..., GGUF_Q5_K_T16_MIN_OFFSET:GGUF_Q5_K_T16_QL_OFFSET].reshape(
        experts, out_tiles, blocks_per_row, GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS
    )
    coeffs = np.stack((scales, mins), axis=-3).reshape(
        experts,
        out_tiles,
        blocks_per_row,
        2,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_T16_COLS // 4,
        4,
    ).astype(np.uint32)
    words = (
        coeffs[..., 0]
        | (coeffs[..., 1] << np.uint32(6))
        | (coeffs[..., 2] << np.uint32(12))
        | (coeffs[..., 3] << np.uint32(18))
    )
    records = np.stack(
        (
            words.astype(np.uint8),
            (words >> np.uint32(8)).astype(np.uint8),
            (words >> np.uint32(16)).astype(np.uint8),
        ),
        axis=-1,
    )
    compact[..., GGUF_Q5_K_QMICRO_T16_META_OFFSET:GGUF_Q5_K_QMICRO_T16_QL_OFFSET] = records.reshape(
        experts, out_tiles, blocks_per_row, -1
    )
    compact[..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET:GGUF_Q5_K_QMICRO_T16_QH_OFFSET] = tiles[
        ..., GGUF_Q5_K_T16_QL_OFFSET:GGUF_Q5_K_T16_QH_OFFSET
    ]
    compact[..., GGUF_Q5_K_QMICRO_T16_QH_OFFSET:] = tiles[..., GGUF_Q5_K_T16_QH_OFFSET:]
    return GGUFQ5KQMicroTile16(
        tiles=compact,
        experts=experts,
        out_features=out_tiles * GGUF_T16_COLS,
        in_features=blocks_per_row * QK_K,
    )


def repack_gguf_q5_k_qmicro_tile16(raw_qweight: Any) -> GGUFQ5KQMicroTile16:
    """Repack raw Q5_K experts into byte-neutral qmicro T16 tiles."""

    raw, experts, out_features, _bytes_per_row, blocks_per_row = _as_expert_raw(
        raw_qweight,
        shape=Q5_K_T16_SHAPE,
    )
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        GGUF_Q5_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (
            experts,
            out_tiles,
            blocks_per_row,
            GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES,
        ),
        dtype=np.uint8,
    )

    for tile_start, tile_end in _tile_chunks(out_tiles, 2):
        chunk_tiles = tile_end - tile_start
        cols = blocks[:, tile_start:tile_end]
        dst = tiles[:, tile_start:tile_end]
        dst[
            ...,
            GGUF_Q5_K_QMICRO_T16_D_OFFSET:GGUF_Q5_K_QMICRO_T16_DMIN_OFFSET,
        ] = (
            cols[..., 0:2]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        dst[
            ...,
            GGUF_Q5_K_QMICRO_T16_DMIN_OFFSET:GGUF_Q5_K_QMICRO_T16_META_OFFSET,
        ] = (
            cols[..., 2:4]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        _write_q5_k_qmicro_records(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            meta_offset=GGUF_Q5_K_QMICRO_T16_META_OFFSET,
            q_offset=GGUF_Q5_K_QMICRO_T16_QL_OFFSET,
        )
        _write_q5_k_ql_region(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            ql_offset=GGUF_Q5_K_QMICRO_T16_QL_OFFSET,
            qh_offset=GGUF_Q5_K_QMICRO_T16_QH_OFFSET,
        )
        _write_q5_k_qh_region(
            dst,
            cols,
            experts=experts,
            chunk_tiles=chunk_tiles,
            blocks_per_row=blocks_per_row,
            qh_offset=GGUF_Q5_K_QMICRO_T16_QH_OFFSET,
        )

    return GGUFQ5KQMicroTile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q5_k_qmicro_tile16(
    packed: GGUFQ5KQMicroTile16 | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q5_K bytes from qmicro T16 tiles."""

    if isinstance(packed, GGUFQ5KQMicroTile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [experts, out_tiles16, blocks_per_row, 2816]")
    experts, out_tiles, blocks_per_row, _ = map(int, tiles.shape)
    inferred_out = out_tiles * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(f"out_features mismatch: expected {expected_out}, tile layout implies {inferred_out}")

    expanded = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_K_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )
    expanded[..., :GGUF_Q5_K_T16_SCALE_OFFSET] = tiles[..., :GGUF_Q5_K_QMICRO_T16_META_OFFSET]
    records = tiles[
        ..., GGUF_Q5_K_QMICRO_T16_META_OFFSET:GGUF_Q5_K_QMICRO_T16_QL_OFFSET
    ].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        2,
        GGUF_Q5_K_SUBBLOCKS,
        GGUF_T16_COLS // 4,
        3,
    )
    words = (
        records[..., 0].astype(np.uint32)
        | (records[..., 1].astype(np.uint32) << np.uint32(8))
        | (records[..., 2].astype(np.uint32) << np.uint32(16))
    )
    coeffs = np.stack(
        tuple(
            ((words >> np.uint32(6 * lane)) & np.uint32(0x3F)).astype(np.uint8)
            for lane in range(4)
        ),
        axis=-1,
    ).reshape(experts, out_tiles, blocks_per_row, 2, GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS)
    expanded[..., GGUF_Q5_K_T16_SCALE_OFFSET:GGUF_Q5_K_T16_MIN_OFFSET] = coeffs[..., 0, :, :].reshape(
        experts, out_tiles, blocks_per_row, -1
    )
    expanded[..., GGUF_Q5_K_T16_MIN_OFFSET:GGUF_Q5_K_T16_QL_OFFSET] = coeffs[..., 1, :, :].reshape(
        experts, out_tiles, blocks_per_row, -1
    )
    expanded[..., GGUF_Q5_K_T16_QL_OFFSET:GGUF_Q5_K_T16_QH_OFFSET] = tiles[
        ..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET:GGUF_Q5_K_QMICRO_T16_QH_OFFSET
    ]
    expanded[..., GGUF_Q5_K_T16_QH_OFFSET:] = tiles[..., GGUF_Q5_K_QMICRO_T16_QH_OFFSET:]
    return unpack_gguf_q5_k_tile16(expanded, out_features=inferred_out)


def convert_gguf_q5_k_qmicro_tile16_to_planar(
    packed: GGUFQ5KQMicroTile16 | np.ndarray,
) -> GGUFQ5KQMicroTile16:
    """Reorder Q5 qmicro ql/qh planes into 12-byte planar dp4a records.

    Each record covers one (subblock, column-quartet, 4-quant pack) and
    stores four col0/col1 low-nibble bytes, four col2/col3 bytes, then four
    bytes of packed per-column high bits - the same shape the Q6 planar
    qmicro conversion produces, so the grouped dp4a kernel structure is
    shared. Adjacent packs are adjacent records for coalesced u32 loads.
    """

    tiles = np.asarray(
        packed.tiles if isinstance(packed, GGUFQ5KQMicroTile16) else packed,
        dtype=np.uint8,
    )
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES:
        raise ValueError(
            "tiles must have shape [experts, out_tiles16, blocks_per_row, 2816]"
        )
    experts, out_tiles, blocks_per_row, _ = map(int, tiles.shape)
    planar = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_K_QMICRO_PLANAR_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )
    planar[..., : GGUF_Q5_K_QMICRO_T16_QL_OFFSET] = tiles[
        ..., : GGUF_Q5_K_QMICRO_T16_QL_OFFSET
    ]

    ql = tiles[..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET : GGUF_Q5_K_QMICRO_T16_QH_OFFSET].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS // 2,
    )
    qh = tiles[..., GGUF_Q5_K_QMICRO_T16_QH_OFFSET :].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS // 8,
    )
    shifts = np.array([0, 4], dtype=np.uint8).reshape(1, 1, 1, 1, 1, 2, 1)
    low = np.swapaxes((ql[..., None, :] >> shifts) & np.uint8(0x0F), -1, -2).reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS,
    )
    bit_shifts = np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 1, 1, 8, 1)
    high = np.swapaxes((qh[..., None, :] >> bit_shifts) & np.uint8(0x01), -1, -2).reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_Q5_K_SUBBLOCK, GGUF_T16_COLS,
    )

    subblocks = GGUF_Q5_K_SUBBLOCKS
    lane32 = GGUF_Q5_K_SUBBLOCK
    records = planar[..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET:].reshape(
        experts, out_tiles, blocks_per_row,
        subblocks, GGUF_T16_COLS // 4, lane32 // 4,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    # record[..., sb, quartet, pack]: low01(4B) low23(4B) high(4B) where
    # byte k holds that k's values (low nibbles) / high bits for the 4 cols.
    cols = np.arange(GGUF_T16_COLS).reshape(4, 4)  # [quartet, col4]
    for quartet in range(GGUF_T16_COLS // 4):
        c = cols[quartet]
        low01 = low[..., c[0]] | (low[..., c[1]] << np.uint8(4))  # [.., sb, lane32]
        low23 = low[..., c[2]] | (low[..., c[3]] << np.uint8(4))
        high4 = (
            high[..., c[0]]
            | (high[..., c[1]] << np.uint8(1))
            | (high[..., c[2]] << np.uint8(2))
            | (high[..., c[3]] << np.uint8(3))
        )  # [.., sb, lane32] - 4 bits, one per col
        # lane32 = 4*pack + k
        low01_r = low01.reshape(
            experts, out_tiles, blocks_per_row, subblocks, lane32 // 4, 4
        )
        low23_r = low23.reshape(
            experts, out_tiles, blocks_per_row, subblocks, lane32 // 4, 4
        )
        high_r = high4.reshape(
            experts, out_tiles, blocks_per_row, subblocks, lane32 // 4, 4
        )
        records[:, :, :, :, quartet, :, 0:4] = low01_r
        records[:, :, :, :, quartet, :, 4:8] = low23_r
        records[:, :, :, :, quartet, :, 8:12] = high_r
    return GGUFQ5KQMicroTile16(
        tiles=planar,
        experts=experts,
        out_features=out_tiles * GGUF_T16_COLS,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q5_k_qmicro_planar_tile16(
    packed: GGUFQ5KQMicroTile16 | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q5_K bytes from planar qmicro tiles."""

    if isinstance(packed, GGUFQ5KQMicroTile16):
        planar = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        planar = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if (
        planar.ndim != 4
        or planar.shape[-1] != GGUF_Q5_K_QMICRO_PLANAR_T16_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape [experts, out_tiles16, blocks_per_row, 3328]"
        )
    experts, out_tiles, blocks_per_row, _ = map(int, planar.shape)
    qmicro = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )
    qmicro[..., : GGUF_Q5_K_QMICRO_T16_QL_OFFSET] = planar[
        ..., : GGUF_Q5_K_QMICRO_T16_QL_OFFSET
    ]
    records = planar[..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET:].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS // 4, GGUF_Q5_K_SUBBLOCK // 4,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    low01 = records[..., 0:4].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS // 4, GGUF_Q5_K_SUBBLOCK,
    )  # [..., sb, quartet, lane32]
    low23 = records[..., 4:8].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS // 4, GGUF_Q5_K_SUBBLOCK,
    )
    high4 = records[..., 8:12].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, GGUF_T16_COLS // 4, GGUF_Q5_K_SUBBLOCK,
    )
    lane32 = GGUF_Q5_K_SUBBLOCK
    ql_out = qmicro[..., GGUF_Q5_K_QMICRO_T16_QL_OFFSET : GGUF_Q5_K_QMICRO_T16_QH_OFFSET].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, lane32, GGUF_T16_COLS // 2,
    )
    qh_out = qmicro[..., GGUF_Q5_K_QMICRO_T16_QH_OFFSET :].reshape(
        experts, out_tiles, blocks_per_row,
        GGUF_Q5_K_SUBBLOCKS, lane32, GGUF_T16_COLS // 8,
    )
    # ql byte (sb, lane32, colpair): colpair even -> low01 of quartet colpair//2;
    # colpair odd -> low23 of quartet colpair//2.
    ql_out[..., :, :, 0::2] = np.moveaxis(low01, -2, -1)  # quartet axis -> colpair slot
    ql_out[..., :, :, 1::2] = np.moveaxis(low23, -2, -1)
    # qh byte (sb, lane32, colbyte): cols 8cb..8cb+7 = quartet 2cb in bits 0-3
    # and quartet 2cb+1 in bits 4-7.
    qh_out[..., :, :, 0] = high4[..., :, 0, :] | (high4[..., :, 1, :] << np.uint8(4))
    qh_out[..., :, :, 1] = high4[..., :, 2, :] | (high4[..., :, 3, :] << np.uint8(4))
    return unpack_gguf_q5_k_qmicro_tile16(
        GGUFQ5KQMicroTile16(
            tiles=qmicro,
            experts=experts,
            out_features=out_tiles * GGUF_T16_COLS,
            in_features=blocks_per_row * QK_K,
        ),
        out_features=out_tiles * GGUF_T16_COLS,
    )


def repack_gguf_q6_k_tile16(raw_qweight: Any) -> GGUFQ6KTile16:
    """Repack rank-3 raw GGUF Q6_K expert weights into bit-lossless Q6T16 tiles."""

    raw, experts, out_features, _bytes_per_row, blocks_per_row = _as_expert_raw(
        raw_qweight,
        shape=Q6_K_T16_SHAPE,
    )
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        GGUF_Q6_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q6_K_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for tile_start, tile_end in _tile_chunks(out_tiles, 64):
        chunk_tiles = tile_end - tile_start
        cols = blocks[:, tile_start:tile_end]
        dst = tiles[:, tile_start:tile_end]
        dst[..., GGUF_Q6_K_T16_D_OFFSET:GGUF_Q6_K_T16_SCALE_OFFSET] = (
            cols[..., 208:210]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        dst[..., GGUF_Q6_K_T16_SCALE_OFFSET:GGUF_Q6_K_T16_QL_OFFSET] = (
            cols[..., 192:208]
            .transpose(0, 1, 3, 4, 2)
            .reshape(
                experts,
                chunk_tiles,
                blocks_per_row,
                GGUF_Q6_K_GROUPS * GGUF_T16_COLS,
            )
        )

        ql6 = cols[..., 0:128].reshape(
            experts,
            chunk_tiles,
            GGUF_T16_COLS // 2,
            2,
            blocks_per_row,
            2,
            64,
        )
        c0 = ql6[:, :, :, 0]
        c1 = ql6[:, :, :, 1]
        ql_view = dst[..., GGUF_Q6_K_T16_QL_OFFSET:GGUF_Q6_K_T16_QH_OFFSET].reshape(
            experts,
            chunk_tiles,
            blocks_per_row,
            4,
            64,
            GGUF_T16_COLS // 2,
        )
        for group_idx in range(2):
            lo = (c0[..., group_idx, :] & np.uint8(0x0F)) | (
                (c1[..., group_idx, :] & np.uint8(0x0F)) << np.uint8(4)
            )
            hi = (c0[..., group_idx, :] >> np.uint8(4)) | (
                c1[..., group_idx, :] & np.uint8(0xF0)
            )
            ql_view[:, :, :, 2 * group_idx, :, :] = lo.transpose(
                0, 1, 3, 4, 2
            )
            ql_view[:, :, :, 2 * group_idx + 1, :, :] = hi.transpose(
                0, 1, 3, 4, 2
            )

        qh6 = cols[..., 128:192].reshape(
            experts,
            chunk_tiles,
            4,
            4,
            blocks_per_row,
            2,
            32,
        )
        qh_view = dst[..., GGUF_Q6_K_T16_QH_OFFSET:].reshape(
            experts,
            chunk_tiles,
            blocks_per_row,
            2,
            4,
            32,
            4,
        )
        for part in range(4):
            vals = (qh6 >> np.uint8(2 * part)) & np.uint8(0x03)
            packed = (
                vals[..., 0, :, :, :]
                | (vals[..., 1, :, :, :] << np.uint8(2))
                | (vals[..., 2, :, :, :] << np.uint8(4))
                | (vals[..., 3, :, :, :] << np.uint8(6))
            )
            qh_view[:, :, :, :, part, :, :] = packed.transpose(0, 1, 3, 4, 5, 2)

    return GGUFQ6KTile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def unpack_gguf_q6_k_tile16(packed: GGUFQ6KTile16 | np.ndarray, *, out_features: int | None = None) -> np.ndarray:
    """Reconstruct raw GGUF Q6_K expert bytes from Q6T16 tiles."""

    if isinstance(packed, GGUFQ6KTile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q6_K_T16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [experts, out_tiles16, blocks_per_row, 3360]")
    experts, out_tiles, blocks_per_row, _ = (int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2]), int(tiles.shape[3]))
    inferred_out = out_tiles * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(f"out_features mismatch: expected {expected_out}, tile layout implies {inferred_out}")

    blocks = np.empty((experts, inferred_out, blocks_per_row, GGUF_Q6_K_BLOCK_BYTES), dtype=np.uint8)
    for out_tile in range(out_tiles):
        src = tiles[:, out_tile]
        cols = blocks[:, out_tile * GGUF_T16_COLS : (out_tile + 1) * GGUF_T16_COLS]
        cols[..., 208:210] = src[..., GGUF_Q6_K_T16_D_OFFSET:GGUF_Q6_K_T16_SCALE_OFFSET].reshape(
            experts, blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(0, 2, 1, 3)
        cols[..., 192:208] = src[..., GGUF_Q6_K_T16_SCALE_OFFSET:GGUF_Q6_K_T16_QL_OFFSET].reshape(
            experts, blocks_per_row, GGUF_Q6_K_GROUPS, GGUF_T16_COLS
        ).transpose(0, 3, 1, 2)

        ql_packed_cols = src[..., GGUF_Q6_K_T16_QL_OFFSET:GGUF_Q6_K_T16_QH_OFFSET].reshape(
            experts,
            blocks_per_row,
            QK_K,
            GGUF_T16_COLS // 2,
        )
        ql = np.empty((experts, blocks_per_row, QK_K, GGUF_T16_COLS), dtype=np.uint8)
        ql[..., 0::2] = ql_packed_cols & np.uint8(0x0F)
        ql[..., 1::2] = ql_packed_cols >> np.uint8(4)
        ql_by_col = ql.transpose(0, 3, 1, 2).reshape(experts, GGUF_T16_COLS, blocks_per_row, 2, 2, 64)
        ql_raw = (ql_by_col[..., 0, :] & np.uint8(0x0F)) | ((ql_by_col[..., 1, :] & np.uint8(0x0F)) << np.uint8(4))
        cols[..., 0:128] = ql_raw.reshape(experts, GGUF_T16_COLS, blocks_per_row, 128)

        qh_packed_cols = src[..., GGUF_Q6_K_T16_QH_OFFSET:].reshape(
            experts,
            blocks_per_row,
            QK_K,
            GGUF_T16_COLS // 4,
        )
        qh = (
            qh_packed_cols[..., None] >> (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 1, 1, 4)
        ) & np.uint8(0x03)
        qh_by_col = qh.reshape(experts, blocks_per_row, QK_K, GGUF_T16_COLS).transpose(0, 3, 1, 2).reshape(
            experts, GGUF_T16_COLS, blocks_per_row, 2, 4, 32
        )
        qh_raw = np.zeros((experts, GGUF_T16_COLS, blocks_per_row, 2, 32), dtype=np.uint8)
        for part in range(4):
            qh_raw |= (qh_by_col[..., part, :] & np.uint8(0x03)) << np.uint8(2 * part)
        cols[..., 128:192] = qh_raw.reshape(experts, GGUF_T16_COLS, blocks_per_row, 64)

    return blocks.reshape(experts, inferred_out, blocks_per_row * GGUF_Q6_K_BLOCK_BYTES)


def _repack_gguf_q6_k_records(
    raw_qweight: Any,
    *,
    planar: bool,
) -> GGUFQ6KTile16:
    """Repack raw Q6_K bytes directly into interleaved or planar qmicro tiles."""

    raw, experts, out_features, _bytes_per_row, blocks_per_row = _as_expert_raw(
        raw_qweight,
        shape=Q6_K_T16_SHAPE,
    )
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(
        experts,
        out_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        GGUF_Q6_K_BLOCK_BYTES,
    )
    tiles = np.empty(
        (experts, out_tiles, blocks_per_row, GGUF_Q6_K_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for tile_start, tile_end in _tile_chunks(out_tiles, 64):
        chunk_tiles = tile_end - tile_start
        cols = blocks[:, tile_start:tile_end]
        dst = tiles[:, tile_start:tile_end]
        dst[..., GGUF_Q6_K_T16_D_OFFSET:GGUF_Q6_K_T16_SCALE_OFFSET] = (
            cols[..., 208:210]
            .transpose(0, 1, 3, 2, 4)
            .reshape(experts, chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        dst[..., GGUF_Q6_K_T16_SCALE_OFFSET:GGUF_Q6_K_T16_QL_OFFSET] = (
            cols[..., 192:208]
            .transpose(0, 1, 3, 4, 2)
            .reshape(
                experts,
                chunk_tiles,
                blocks_per_row,
                GGUF_Q6_K_GROUPS * GGUF_T16_COLS,
            )
        )
        records = dst[..., GGUF_Q6_K_T16_QMICRO_OFFSET:].reshape(
            experts,
            chunk_tiles,
            blocks_per_row,
            8,
            4,
            8,
            GGUF_Q6_K_T16_QMICRO_RECORD_BYTES,
        )
        if planar:
            rec_ql = records[..., 0:8].reshape(
                experts, chunk_tiles, blocks_per_row, 8, 4, 8, 2, 4
            )
        else:
            rec_ql = records[..., 0:8].reshape(
                experts, chunk_tiles, blocks_per_row, 8, 4, 8, 4, 2
            )
        ql_raw = cols[..., 0:128].reshape(
            experts,
            chunk_tiles,
            GGUF_T16_COLS,
            blocks_per_row,
            2,
            64,
        )
        qh_raw = cols[..., 128:192].reshape(
            experts,
            chunk_tiles,
            GGUF_T16_COLS,
            blocks_per_row,
            2,
            32,
        )
        for a_idx in range(8):
            group_idx = a_idx >> 2
            nibble_shift = 4 * ((a_idx >> 1) & 1)
            k_base = (a_idx & 1) * 32
            qla = ql_raw[:, :, :, :, group_idx, k_base : k_base + 32].reshape(
                experts,
                chunk_tiles,
                GGUF_T16_COLS // 2,
                2,
                blocks_per_row,
                8,
                4,
            )
            c0 = qla[:, :, :, 0]
            c1 = qla[:, :, :, 1]
            packed = (c0 >> np.uint8(nibble_shift)) & np.uint8(0x0F)
            packed |= (
                (c1 >> np.uint8(nibble_shift)) & np.uint8(0x0F)
            ) << np.uint8(4)
            packed = packed.reshape(
                experts,
                chunk_tiles,
                GGUF_T16_COLS // 4,
                2,
                blocks_per_row,
                8,
                4,
            ).transpose(0, 1, 4, 2, 3, 5, 6)
            if planar:
                rec_ql[:, :, :, a_idx, :, :, :] = packed.transpose(
                    0, 1, 2, 3, 5, 4, 6
                )
            else:
                rec_ql[:, :, :, a_idx, :, :, :] = packed.transpose(
                    0, 1, 2, 3, 5, 6, 4
                )

            qha = qh_raw[:, :, :, :, group_idx, :].reshape(
                experts,
                chunk_tiles,
                GGUF_T16_COLS // 4,
                4,
                blocks_per_row,
                8,
                4,
            )
            vals = (qha >> np.uint8(2 * (a_idx & 3))) & np.uint8(0x03)
            packed_qh = (
                vals[:, :, :, 0]
                | (vals[:, :, :, 1] << np.uint8(2))
                | (vals[:, :, :, 2] << np.uint8(4))
                | (vals[:, :, :, 3] << np.uint8(6))
            )
            records[..., 8:12][:, :, :, a_idx, :, :, :] = packed_qh.transpose(
                0, 1, 3, 2, 4, 5
            )

    return GGUFQ6KTile16(
        tiles=tiles,
        experts=experts,
        out_features=out_features,
        in_features=blocks_per_row * QK_K,
    )


def repack_gguf_q6_k_tile16_qmicro(raw_qweight: Any) -> GGUFQ6KTile16:
    """Repack Q6T16 with each K4/column-quartet payload in one 12-byte record.

    Metadata is identical to ``repack_gguf_q6_k_tile16``.  The 3,072-byte
    quant payload is reordered as ``[K32][col4][K4][QL8,QH4]`` so a selected
    prefill work item can replace twelve scalar byte gathers with three
    aligned dword loads.  The layout remains byte-neutral with raw Q6_K.
    """

    return _repack_gguf_q6_k_records(raw_qweight, planar=False)


def convert_gguf_q6_k_tile16_to_qmicro(
    packed: GGUFQ6KTile16 | np.ndarray,
) -> GGUFQ6KTile16:
    """Convert existing Q6T16 tiles to byte-neutral qmicro records."""

    if isinstance(packed, GGUFQ6KTile16):
        legacy_tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        legacy_tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = None
    if (
        legacy_tiles.ndim != 4
        or legacy_tiles.shape[-1] != GGUF_Q6_K_T16_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape "
            "[experts, out_tiles16, blocks_per_row, 3360]"
        )
    experts, out_tiles, blocks_per_row, _ = legacy_tiles.shape
    out_features = int(out_tiles) * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != out_features:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {out_features}"
        )
    tiles = np.empty_like(legacy_tiles)
    tiles[..., :GGUF_Q6_K_T16_QMICRO_OFFSET] = legacy_tiles[
        ..., :GGUF_Q6_K_T16_QMICRO_OFFSET
    ]
    ql = legacy_tiles[
        ..., GGUF_Q6_K_T16_QL_OFFSET:GGUF_Q6_K_T16_QH_OFFSET
    ].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        8,
        4,
        4,
        2,
    )
    qh = legacy_tiles[..., GGUF_Q6_K_T16_QH_OFFSET:].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        8,
        4,
        4,
    )
    records = tiles[..., GGUF_Q6_K_T16_QMICRO_OFFSET:].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        4,
        8,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    records[..., :8] = ql.transpose(0, 1, 2, 3, 6, 4, 5, 7).reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        4,
        8,
        8,
    )
    records[..., 8:] = qh.transpose(0, 1, 2, 3, 6, 4, 5)
    return GGUFQ6KTile16(
        tiles=tiles,
        experts=int(experts),
        out_features=out_features,
        in_features=int(blocks_per_row) * QK_K,
    )


def unpack_gguf_q6_k_tile16_qmicro(
    packed: GGUFQ6KTile16 | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q6_K bytes from the Q6T16 qmicro layout."""

    if isinstance(packed, GGUFQ6KTile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 4 or tiles.shape[-1] != GGUF_Q6_K_T16_BLOCK_BYTES:
        raise ValueError(
            "tiles must have shape [experts, out_tiles16, blocks_per_row, 3360]"
        )
    experts, out_tiles, blocks_per_row, _ = tiles.shape
    inferred_out = int(out_tiles) * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {inferred_out}"
        )

    legacy = np.empty_like(tiles)
    legacy[..., :GGUF_Q6_K_T16_QMICRO_OFFSET] = tiles[
        ..., :GGUF_Q6_K_T16_QMICRO_OFFSET
    ]
    records = tiles[..., GGUF_Q6_K_T16_QMICRO_OFFSET:].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        4,
        8,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    legacy[..., GGUF_Q6_K_T16_QL_OFFSET:GGUF_Q6_K_T16_QH_OFFSET] = (
        records[..., :8]
        .reshape(experts, out_tiles, blocks_per_row, 8, 4, 8, 4, 2)
        .transpose(0, 1, 2, 3, 5, 6, 4, 7)
        .reshape(
            experts,
            out_tiles,
            blocks_per_row,
            QK_K * (GGUF_T16_COLS // 2),
        )
    )
    legacy[..., GGUF_Q6_K_T16_QH_OFFSET:] = records[..., 8:].transpose(
        0, 1, 2, 3, 5, 6, 4
    ).reshape(
        experts,
        out_tiles,
        blocks_per_row,
        QK_K * (GGUF_T16_COLS // 4),
    )
    return unpack_gguf_q6_k_tile16(legacy, out_features=inferred_out)


def repack_gguf_q6_k_tile16_qmicro_planar(
    raw_qweight: Any,
) -> GGUFQ6KTile16:
    """Repack Q6T16 into byte-neutral planar qmicro records.

    Each 12-byte record stores four QL01 bytes, then four QL23 bytes, then
    four QH bytes.  This preserves the qmicro record size while making all
    three prefill inputs directly loadable as aligned dwords.
    """

    return _repack_gguf_q6_k_records(raw_qweight, planar=True)


def convert_gguf_q6_k_tile16_to_qmicro_planar(
    packed: GGUFQ6KTile16 | np.ndarray,
) -> GGUFQ6KTile16:
    """Convert existing Q6T16 tiles to byte-neutral planar qmicro records."""

    if isinstance(packed, GGUFQ6KTile16):
        legacy_tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        legacy_tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = None
    if (
        legacy_tiles.ndim != 4
        or legacy_tiles.shape[-1] != GGUF_Q6_K_T16_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape "
            "[experts, out_tiles16, blocks_per_row, 3360]"
        )
    experts, out_tiles, blocks_per_row, _ = legacy_tiles.shape
    out_features = int(out_tiles) * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != out_features:
        raise ValueError(
            f"out_features mismatch: expected {expected_out}, "
            f"tile layout implies {out_features}"
        )
    tiles = np.empty_like(legacy_tiles)
    tiles[..., :GGUF_Q6_K_T16_QMICRO_OFFSET] = legacy_tiles[
        ..., :GGUF_Q6_K_T16_QMICRO_OFFSET
    ]
    ql = legacy_tiles[
        ..., GGUF_Q6_K_T16_QL_OFFSET:GGUF_Q6_K_T16_QH_OFFSET
    ].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        8,
        4,
        4,
        2,
    )
    qh = legacy_tiles[..., GGUF_Q6_K_T16_QH_OFFSET:].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        8,
        4,
        4,
    )
    records = tiles[..., GGUF_Q6_K_T16_QMICRO_OFFSET:].reshape(
        experts,
        out_tiles,
        blocks_per_row,
        8,
        4,
        8,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    records[..., 0:8].reshape(
        experts, out_tiles, blocks_per_row, 8, 4, 8, 2, 4
    )[:] = ql.transpose(0, 1, 2, 3, 6, 4, 7, 5)
    records[..., 8:] = qh.transpose(0, 1, 2, 3, 6, 4, 5)
    return GGUFQ6KTile16(
        tiles=tiles,
        experts=int(experts),
        out_features=out_features,
        in_features=int(blocks_per_row) * QK_K,
    )


def unpack_gguf_q6_k_tile16_qmicro_planar(
    packed: GGUFQ6KTile16 | np.ndarray,
    *,
    out_features: int | None = None,
) -> np.ndarray:
    """Reconstruct raw GGUF Q6_K bytes from planar qmicro records."""

    if isinstance(packed, GGUFQ6KTile16):
        planar_tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        planar_tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if (
        planar_tiles.ndim != 4
        or planar_tiles.shape[-1] != GGUF_Q6_K_T16_BLOCK_BYTES
    ):
        raise ValueError(
            "tiles must have shape [experts, out_tiles16, blocks_per_row, 3360]"
        )
    tiles = planar_tiles.copy()
    records = tiles[..., GGUF_Q6_K_T16_QMICRO_OFFSET:].reshape(
        *tiles.shape[:-1],
        8,
        4,
        8,
        GGUF_Q5_K_QMICRO_PLANAR_T16_RECORD_BYTES,
    )
    ql01 = records[..., :4].copy()
    ql23 = records[..., 4:8].copy()
    records[..., :8:2] = ql01
    records[..., 1:8:2] = ql23
    return unpack_gguf_q6_k_tile16_qmicro(
        tiles,
        out_features=expected_out,
    )


def repack_gguf_q8_0_tile16(raw_qweight: Any) -> GGUFQ80Tile16:
    """Repack rank-2 raw GGUF Q8_0 weights into bit-lossless Q8T16 tiles."""

    raw, out_features, _bytes_per_row, blocks_per_row = _as_dense_raw(
        raw_qweight,
        shape=Q8_0_T16_SHAPE,
    )
    out_tiles = out_features // GGUF_T16_COLS
    blocks = raw.reshape(
        out_tiles,
        GGUF_T16_COLS,
        blocks_per_row,
        GGUF_Q8_0_BLOCK_BYTES,
    )
    tiles = np.empty(
        (out_tiles, blocks_per_row, GGUF_Q8_0_T16_BLOCK_BYTES),
        dtype=np.uint8,
    )

    for tile_start, tile_end in _tile_chunks(out_tiles, 8):
        chunk_tiles = tile_end - tile_start
        cols = blocks[tile_start:tile_end]
        dst = tiles[tile_start:tile_end]
        dst[..., GGUF_Q8_0_T16_D_OFFSET:GGUF_Q8_0_T16_Q_OFFSET] = (
            cols[..., 0:2]
            .transpose(0, 2, 1, 3)
            .reshape(chunk_tiles, blocks_per_row, GGUF_T16_COLS * 2)
        )
        dst[..., GGUF_Q8_0_T16_Q_OFFSET:] = (
            cols[..., 2:34]
            .transpose(0, 2, 3, 1)
            .reshape(chunk_tiles, blocks_per_row, GGUF_Q8_0_QK * GGUF_T16_COLS)
        )

    return GGUFQ80Tile16(
        tiles=tiles,
        out_features=out_features,
        in_features=blocks_per_row * GGUF_Q8_0_QK,
    )


def unpack_gguf_q8_0_tile16(packed: GGUFQ80Tile16 | np.ndarray, *, out_features: int | None = None) -> np.ndarray:
    """Reconstruct raw GGUF Q8_0 dense bytes from Q8T16 tiles."""

    if isinstance(packed, GGUFQ80Tile16):
        tiles = np.asarray(packed.tiles, dtype=np.uint8)
        expected_out = packed.out_features
    else:
        tiles = np.asarray(packed, dtype=np.uint8)
        expected_out = out_features
    if tiles.ndim != 3 or tiles.shape[-1] != GGUF_Q8_0_T16_BLOCK_BYTES:
        raise ValueError("tiles must have shape [out_tiles16, blocks_per_row, 544]")
    out_tiles, blocks_per_row, _ = (int(tiles.shape[0]), int(tiles.shape[1]), int(tiles.shape[2]))
    inferred_out = out_tiles * GGUF_T16_COLS
    if expected_out is not None and int(expected_out) != inferred_out:
        raise ValueError(f"out_features mismatch: expected {expected_out}, tile layout implies {inferred_out}")

    blocks = np.empty((inferred_out, blocks_per_row, GGUF_Q8_0_BLOCK_BYTES), dtype=np.uint8)
    for out_tile in range(out_tiles):
        src = tiles[out_tile]
        cols = blocks[out_tile * GGUF_T16_COLS : (out_tile + 1) * GGUF_T16_COLS]
        cols[..., 0:2] = src[..., GGUF_Q8_0_T16_D_OFFSET:GGUF_Q8_0_T16_Q_OFFSET].reshape(
            blocks_per_row, GGUF_T16_COLS, 2
        ).transpose(1, 0, 2)
        cols[..., 2:34] = src[..., GGUF_Q8_0_T16_Q_OFFSET:].reshape(
            blocks_per_row, GGUF_Q8_0_QK, GGUF_T16_COLS
        ).transpose(2, 0, 1)

    return blocks.reshape(inferred_out, blocks_per_row * GGUF_Q8_0_BLOCK_BYTES)


__all__ = [
    "GGUF_Q5_K_BLOCK_BYTES",
    "GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES",
    "GGUF_Q5_K_QMICRO_T16_DMIN_OFFSET",
    "GGUF_Q5_K_QMICRO_T16_D_OFFSET",
    "GGUF_Q5_K_QMICRO_T16_META_OFFSET",
    "GGUF_Q5_K_QMICRO_T16_QH_OFFSET",
    "GGUF_Q5_K_QMICRO_T16_QL_OFFSET",
    "GGUF_Q5_K_QMICRO_T16_V1",
    "GGUF_Q5_K_T16_BLOCK_BYTES",
    "GGUF_Q5_K_T16_V1",
    "GGUF_Q6_K_BLOCK_BYTES",
    "GGUF_Q6_K_T16_BLOCK_BYTES",
    "GGUF_Q6_K_T16_QMICRO_OFFSET",
    "GGUF_Q6_K_T16_QMICRO_PLANAR_V1",
    "GGUF_Q6_K_T16_QMICRO_RECORD_BYTES",
    "GGUF_Q6_K_T16_V1",
    "GGUF_Q8_0_BLOCK_BYTES",
    "GGUF_Q8_0_T16_BLOCK_BYTES",
    "GGUF_Q8_0_T16_V1",
    "GGUF_T16_COLS",
    "GGUFQ5KQMicroT16Quant",
    "GGUFQ5KQMicroTile16",
    "GGUFQ5KTile16",
    "GGUFQ5KT16Quant",
    "GGUFQ6KTile16",
    "GGUFQ6KT16QMicroPlanarQuant",
    "GGUFQ6KT16Quant",
    "GGUFQ80Tile16",
    "GGUFQ80T16Quant",
    "convert_gguf_q5_k_tile16_to_qmicro",
    "convert_gguf_q6_k_tile16_to_qmicro",
    "convert_gguf_q6_k_tile16_to_qmicro_planar",
    "repack_gguf_q5_k_qmicro_tile16",
    "repack_gguf_q5_k_tile16",
    "repack_gguf_q6_k_tile16",
    "repack_gguf_q6_k_tile16_qmicro",
    "repack_gguf_q6_k_tile16_qmicro_planar",
    "repack_gguf_q8_0_tile16",
    "unpack_gguf_q5_k_qmicro_tile16",
    "unpack_gguf_q5_k_tile16",
    "unpack_gguf_q6_k_tile16",
    "unpack_gguf_q6_k_tile16_qmicro",
    "unpack_gguf_q6_k_tile16_qmicro_planar",
    "unpack_gguf_q8_0_tile16",
]
