"""Lossless Q4_K tiles for matrices with one coefficient pair per 256 weights.

The reversible 16-output tile keeps T16's two FP16 planes, one byte per output for
scale and minimum respectively, then T16's K-major nibble pairs. The
coefficients may vary between blocks, even within one tile. No effective
factor is rounded at pack time.
"""

import numpy as np

from hipengine.quant.gguf_q4_k import (
    GGUF_Q4_K_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_MIN_OFFSET,
    GGUF_Q4_K_TILE16_Q_OFFSET,
    GGUF_Q4_K_TILE16_SCALE_OFFSET,
    _write_q4_k_tile16_q_region,
    unpack_gguf_q4_k_tile16,
)
from hipengine.quant.gguf_repack import Q4_K_T16_SHAPE

UNIFORM_WMMA = 'gguf_q4_k_uniform'
Q_OFFSET = 96
TILE_BYTES = Q_OFFSET + GGUF_Q4_K_TILE16_BLOCK_BYTES - GGUF_Q4_K_TILE16_Q_OFFSET


def is_uniform_t16(tiles: np.ndarray) -> bool:
    """Check the eight expanded scale and minimum planes without repacking."""
    if (tiles.dtype != np.uint8 or not tiles.flags.c_contiguous or tiles.ndim != 4
            or tiles.shape[-1] != GGUF_Q4_K_TILE16_BLOCK_BYTES or not tiles.size):
        raise ValueError('expected contiguous uint8 Q4_K T16 tiles')
    blocks = tiles.reshape(-1, GGUF_Q4_K_TILE16_BLOCK_BYTES)
    for start in range(0, len(blocks), 4096):
        planes = blocks[start:start + 4096, GGUF_Q4_K_TILE16_SCALE_OFFSET:GGUF_Q4_K_TILE16_Q_OFFSET]
        planes = planes.reshape(-1, 2, 8, 16)
        if not np.all(planes[:, :, 1:] == planes[:, :, :1]):
            return False
    return True


def try_pack_uniform_t16(raw: np.ndarray) -> np.ndarray | None:
    """Return compact tiles or None for a valid but nonuniform Q4_K matrix."""
    return _pack_uniform(raw, matrix=False)


def try_pack_uniform_wmma(raw: np.ndarray) -> np.ndarray | None:
    """Pack FP32 factors and nibble pairs for 16-column INT8 matrix operands.

    Each word contains eight consecutive codes of one output, with its first
    four codes in the low nibbles. Two masks and a shift recover the two
    four-byte operands. FP16 times a six-bit coefficient is exact in FP32.
    """
    return _pack_uniform(raw, matrix=True)


def _pack_uniform(raw: np.ndarray, *, matrix: bool) -> np.ndarray | None:
    if raw.dtype != np.uint8:
        raise ValueError('expected uint8 Q4_K storage')
    experts, outputs, width = Q4_K_T16_SHAPE.validate(raw.shape)
    groups = width // GGUF_Q4_K_BLOCK_BYTES
    blocks = raw.reshape(-1, 16, groups, GGUF_Q4_K_BLOCK_BYTES)
    tile_bytes = 128 + 2048 if matrix else TILE_BYTES
    tiles = np.empty((len(blocks), groups, tile_bytes), np.uint8)
    # Bound scratch independently of vocabulary size. For a uniform block
    # each four-byte plane repeats a single byte. The first two planes also
    # encode bits 4:5 of the last four coefficients in their top two bits.
    for start in range(0, len(blocks), 64):
        cols = blocks[start:start + 64]
        if cols.strides[-1] != 1:
            cols = np.ascontiguousarray(cols)
        dst = tiles[start:start + 64]
        meta = cols[..., 4:16].reshape(*cols.shape[:-1], 3, 4)
        if not np.all(meta == meta[..., :1]):
            return None
        sc, mn, low = (meta[..., i, 0] for i in range(3))
        if not (np.all((sc >> 6) == ((sc >> 4) & 3)) and
                np.all((mn >> 6) == ((mn >> 4) & 3)) and
                np.all(low == ((sc & 15) | (mn << 4)))):
            return None
        if matrix:
            factors = dst[..., :128].view('<f4')
            d = cols[..., :4].view('<f2').astype(np.float32)
            factors[..., :16] = (d[..., 0] * (sc & 63)).transpose(0, 2, 1)
            factors[..., 16:] = (d[..., 1] * (mn & 63)).transpose(0, 2, 1)
            # GGUF pairs K and K+32. Re-pair K and K+4 a word at a time,
            # writing straight into the interleaved tile, not a second layout.
            pairs = cols[..., 16:].view('<u4').reshape(len(cols), 16, groups, 4, 4, 2)
            words = dst[..., 128:].view('<u4').reshape(
                len(cols), groups, 4, 2, 4, 16).transpose(0, 5, 1, 2, 3, 4)
            mask = np.uint32(0x0f0f0f0f)
            a, b = pairs[..., 0], pairs[..., 1]
            words[..., 0, :] = (a & mask) | ((b & mask) << 4)
            words[..., 1, :] = ((a >> 4) & mask) | (b & ~mask)
            continue
        for offset in (0, 2):
            dst[..., offset * 16:(offset + 2) * 16].reshape(len(cols), groups, 16, 2)[:] = (
                cols[..., offset:offset + 2].transpose(0, 2, 1, 3)
            )
        dst[..., 64:80] = sc.transpose(0, 2, 1) & 63
        dst[..., 80:96] = mn.transpose(0, 2, 1) & 63
        _write_q4_k_tile16_q_region(dst, cols, experts=len(cols), blocks_per_row=groups,
                                    column_major=False, q_offset=Q_OFFSET)
    return tiles.reshape(experts, outputs // 16, groups, tile_bytes)


def unpack_uniform_t16(tiles: np.ndarray) -> np.ndarray:
    """Restore the exact GGUF bytes via the ordinary T16 decoder."""
    if tiles.dtype != np.uint8 or tiles.ndim != 4 or tiles.shape[-1] != TILE_BYTES:
        raise ValueError('expected uint8 uniform Q4_K tiles ending in 2144 bytes')
    expanded = np.empty((*tiles.shape[:-1], GGUF_Q4_K_TILE16_BLOCK_BYTES), np.uint8)
    expanded[..., :64] = tiles[..., :64]
    for start, dest in ((64, GGUF_Q4_K_TILE16_SCALE_OFFSET), (80, GGUF_Q4_K_TILE16_MIN_OFFSET)):
        expanded[..., dest:dest + 128].reshape(*tiles.shape[:-1], 8, 16)[:] = (
            tiles[..., None, start:start + 16]
        )
    expanded[..., GGUF_Q4_K_TILE16_Q_OFFSET:] = tiles[..., Q_OFFSET:]
    return unpack_gguf_q4_k_tile16(expanded)
