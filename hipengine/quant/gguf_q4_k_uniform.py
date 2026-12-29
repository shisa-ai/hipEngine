"""Lossless Q4_K tiles for matrices with one coefficient pair per 256 weights.

The reversible T16 tile keeps the original FP16 bases, coefficient bytes and
K-major nibble pairs. The matrix-ready strip stores exact products and pairs
codes four K values apart. Coefficients may vary between blocks. Neither
layout rounds effective factors at pack time.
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

UNIFORM_WMMA = 'gguf_q4_k_uniform_20_v1'
_WMMA_MAIN_BYTES = 64 + 2048  # One factor word and 32 code words per output.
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
    """Pack 16-column strips, or return None if any block needs ordinary T16.

    Each group starts with 16 pairs of low factor words, then 32 rows of
    nibble pairs (K and K+4). The strip ends with one byte per output and
    group for the two high nibbles. Keep each group and strip 64-byte aligned.
    """
    return _pack_uniform(raw, matrix=True)


def wmma_strip_bytes(groups: int) -> int:
    return groups * _WMMA_MAIN_BYTES + (groups + 3) // 4 * 64


def _pack_products(cols, sc, mn, main, high) -> bool:
    # A half times a six-bit integer has at most 17 significant bits. Check
    # the low seven bits and the 16-exponent window before dropping anything.
    # 0xfffff represents +0; signed zero and any outlier keep T16 instead.
    low = main[..., :64].view('<u2').reshape(*main.shape[:-1], 16, 2)
    bases = cols[..., :4].view('<f2').astype(np.float32)
    for i, (coeff, bias) in enumerate(((sc, 0x38000000), (mn, 0x38800000))):
        product = (bases[..., i] * (coeff & 63)).transpose(0, 2, 1).view('<u4')
        delta = product - np.uint32(bias)
        if np.any((product != 0) & ((delta >= (0xfffff << 7)) | ((delta & 127) != 0))):
            return False
        bits = np.where(product == 0, np.uint32(0xfffff), delta >> 7)
        low[..., i] = bits & 0xffff
        high |= ((bits >> 16) << (4 * i)).astype(np.uint8)
    return True


def _pack_uniform(raw: np.ndarray, *, matrix: bool) -> np.ndarray | None:
    if raw.dtype != np.uint8:
        raise ValueError('expected uint8 Q4_K storage')
    experts, outputs, width = Q4_K_T16_SHAPE.validate(raw.shape)
    groups = width // GGUF_Q4_K_BLOCK_BYTES
    blocks = raw.reshape(-1, 16, groups, GGUF_Q4_K_BLOCK_BYTES)
    if matrix:
        strips = np.empty((len(blocks), wmma_strip_bytes(groups)), np.uint8)
        end = groups * _WMMA_MAIN_BYTES
        tiles = strips[:, :end].reshape(len(blocks), groups, _WMMA_MAIN_BYTES)
        strips[:, end:] = 0
        high = strips[:, end:end + groups * 16].reshape(len(blocks), groups, 16)
    else:
        tiles = np.empty((len(blocks), groups, TILE_BYTES), np.uint8)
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
            if not _pack_products(cols, sc, mn, dst, high[start:start + 64]):
                return None
            # GGUF pairs K and K+32. Re-pair K and K+4 a word at a time,
            # writing straight into the interleaved tile, not a second layout.
            pairs = cols[..., 16:].view('<u4').reshape(len(cols), 16, groups, 4, 4, 2)
            words = dst[..., 64:].view('<u4').reshape(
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
    if matrix:
        return strips.reshape(experts, outputs // 16, -1)
    return tiles.reshape(experts, outputs // 16, groups, TILE_BYTES)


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
