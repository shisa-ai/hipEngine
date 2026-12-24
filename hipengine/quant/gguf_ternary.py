"""Balanced-ternary GGUF weight types and the rotation their rows are stored in.

Layouts follow TernaryNet/llama.cpp@ce0c72e (MIT), ``ggml/src/ggml-common.h``:

* ``T3_2``: 512 weights in {-1, 0, 1}, a grid scale per 128, 108 bytes.
* ``U9_2``: 256 weights in {-4 .. 4} (two trits), a grid scale per 128, 106 bytes.
* ``U27_1``: 128 weights in {-13 .. 13} (three trits), one fp16 scale, 80 bytes.

Every 128 trits take 26 bytes: ``qs[24]`` holds five trits a byte and ``qh[2]``
four. A weight listed in ``prism.hadamard.weight_names`` multiplies the rotated
input ``H (signs * x)`` instead of ``x``.
"""

from __future__ import annotations

import numpy as np

SUB = 128
T3_2_BLOCK, T3_2_BYTES = 512, 108
U9_2_BLOCK, U9_2_BYTES = 256, 106
U27_1_BLOCK, U27_1_BYTES = 128, 80


def _scale_grid() -> np.ndarray:
    grid = np.exp2((np.arange(256, dtype=np.float64) - 328) / 32).astype(np.float32)
    grid[0] = 0
    return grid


SCALE_GRID = _scale_grid()


def _trit_sources() -> tuple[np.ndarray, np.ndarray]:
    """Byte (``qs`` then ``qh``) and digit holding each of 128 weights."""
    byte, digit = np.empty(SUB, np.intp), np.empty(SUB, np.intp)
    for chunk in range(4):
        at, tail = 32 * chunk, 16 + 2 * chunk
        for i in range(5):
            for lane in range(4):
                byte[at + 4 * i + lane], digit[at + 4 * i + lane] = 4 * chunk + lane, i
        for i in range(2):
            byte[at + 20 + 4 * i:at + 24 + 4 * i] = tail + i
            digit[at + 20 + 4 * i:at + 24 + 4 * i] = range(4)
            byte[at + 28 + i], digit[at + 28 + i] = tail + i, 4
            byte[at + 30 + i], digit[at + 30 + i] = 24 + chunk // 2, 2 * (chunk % 2) + i
    return byte, digit


_BYTE, _DIGIT = _trit_sources()
# _TRITS[b, j] is digit j of byte b, already centred on zero.
_TRITS = np.stack([((np.arange(256) * 3**j) & 255) * 3 >> 8 for j in range(5)], axis=1).astype(np.int8) - 1


def _trits(qs: np.ndarray, qh: np.ndarray) -> np.ndarray:
    return _TRITS[np.concatenate((qs, qh), axis=-1)[..., _BYTE], _DIGIT]


def unpack_t3_2(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Codes ``[n, 4, 128]`` and scales ``[n, 4]``."""
    b = np.asarray(blocks, np.uint8).reshape(-1, T3_2_BYTES)
    return _trits(b[:, 12:].reshape(-1, 4, 24), b[:, 4:12].reshape(-1, 4, 2)), SCALE_GRID[b[:, :4]]


def unpack_u9_2(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Codes ``[n, 2, 128]`` and scales ``[n, 2]``."""
    b = np.asarray(blocks, np.uint8).reshape(-1, U9_2_BYTES)
    s = b[:, 2:].reshape(-1, 2, 52)
    return 3 * _trits(s[..., 2:26], s[..., :2]) + _trits(s[..., 26:50], s[..., 50:]), SCALE_GRID[b[:, :2]]


def unpack_u27_1(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Codes ``[n, 1, 128]`` and scales ``[n, 1]``."""
    b = np.ascontiguousarray(np.asarray(blocks, np.uint8).reshape(-1, U27_1_BYTES))
    codes = (9 * _trits(b[:, 4:28], b[:, 2:4]) + 3 * _trits(b[:, 28:52], b[:, 52:54])
             + _trits(b[:, 56:], b[:, 54:56]))
    return codes[:, None], b[:, :2].copy().view("<f2").astype(np.float32)


def _dequant(unpack):
    def blocks_to_float(blocks: np.ndarray) -> np.ndarray:
        codes, scales = unpack(blocks)
        return (codes.astype(np.float32) * scales[..., None]).reshape(len(codes), -1)

    return blocks_to_float


dequant_t3_2_blocks = _dequant(unpack_t3_2)
dequant_u9_2_blocks = _dequant(unpack_u9_2)
dequant_u27_1_blocks = _dequant(unpack_u27_1)


def rotate_input(x: np.ndarray, signs: np.ndarray, block: int) -> np.ndarray:
    """``H (signs * x)`` over each ``block`` of the last axis, H the orthonormal Sylvester-Walsh-Hadamard matrix."""
    width = x.shape[-1]
    if block < 1 or block & (block - 1) or width % block:
        raise ValueError(f"cannot rotate a width of {width} in blocks of {block}")
    y = (x * signs).reshape(*x.shape[:-1], -1, block)
    half = 1
    while half < block:
        y = y.reshape(*x.shape[:-1], -1, 2, half)
        a, b = y[..., 0, :], y[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2)
        half *= 2
    return y.reshape(x.shape) * x.dtype.type(block ** -0.5)


__all__ = ["SCALE_GRID", "dequant_t3_2_blocks", "dequant_u27_1_blocks", "dequant_u9_2_blocks",
           "rotate_input", "unpack_t3_2", "unpack_u27_1", "unpack_u9_2"]
