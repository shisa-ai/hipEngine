"""Torch-free reference decoders for MXFP4 and MXFP8 block quantization.

MXFP4 stores E2M1 values packed two per byte (low nibble first) with one
shared E8M0 exponent per 32 columns.  MXFP8 stores E4M3 values with one shared
E8M0 exponent per 32 columns.  These helpers decode reference weights only;
they do not simulate activation quantization.
"""

from __future__ import annotations

import numpy as np

E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_CODES = np.arange(256, dtype=np.uint8)
# Each packed byte holds the even element in the low nibble and the odd element
# in the high nibble.
E2M1_PAIRS = np.stack((E2M1_VALUES[_CODES & 15], E2M1_VALUES[_CODES >> 4]), axis=-1)

UE8M0_VALUES = np.empty(256, dtype=np.float32)
UE8M0_VALUES[:-1] = np.ldexp(np.ones(255, dtype=np.float32), np.arange(255) - 127)
UE8M0_VALUES[-1] = np.nan

E4M3_VALUES = np.empty(256, dtype=np.float32)
for _code in range(256):
    _sign = -1.0 if (_code & 128) else 1.0
    _exp = (_code >> 3) & 15
    _frac = (_code & 7) / 8.0
    if _exp == 15 and _frac == 7 / 8.0:
        E4M3_VALUES[_code] = np.nan
    elif _exp == 0:
        E4M3_VALUES[_code] = _sign * _frac * (2.0 ** -6)
    else:
        E4M3_VALUES[_code] = _sign * (1.0 + _frac) * (2.0 ** (_exp - 7))


def decode_mxfp4_expert(weights: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode packed E2M1 ``[rows, cols/2]`` with E8M0 ``[rows, cols/32]`` scales."""

    weights = np.asarray(weights, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    if weights.ndim != 2 or scales.ndim != 2:
        raise ValueError(f"MXFP4 weight and scale must be 2-D, got {weights.shape} and {scales.shape}")
    if weights.shape != (scales.shape[0], scales.shape[1] * 16):
        raise ValueError(
            f"incompatible MXFP4 layout: weight {weights.shape} vs scale {scales.shape}"
        )
    values = E2M1_PAIRS[weights].reshape(scales.shape[0], scales.shape[1], 32)
    values = values * UE8M0_VALUES[scales][..., None]
    return values.reshape(weights.shape[0], weights.shape[1] * 2).astype(np.float32)


def decode_mxfp8_expert(weights: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode E4M3 ``[rows, cols]`` with E8M0 ``[rows, cols/32]`` scales."""

    weights = np.asarray(weights, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    if weights.ndim != 2 or scales.ndim != 2:
        raise ValueError(f"MXFP8 weight and scale must be 2-D, got {weights.shape} and {scales.shape}")
    if weights.shape != (scales.shape[0], scales.shape[1] * 32):
        raise ValueError(
            f"incompatible MXFP8 layout: weight {weights.shape} vs scale {scales.shape}"
        )
    values = E4M3_VALUES[weights].reshape(scales.shape[0], scales.shape[1], 32)
    values = values * UE8M0_VALUES[scales][..., None]
    return values.reshape(weights.shape).astype(np.float32)


__all__ = [
    "E2M1_PAIRS",
    "E2M1_VALUES",
    "E4M3_VALUES",
    "UE8M0_VALUES",
    "decode_mxfp4_expert",
    "decode_mxfp8_expert",
]
