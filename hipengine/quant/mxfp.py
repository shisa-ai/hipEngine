"""Torch-free reference decoders and E4M3 block quantizers.

MXFP4 stores E2M1 values packed two per byte (low nibble first) with one
shared E8M0 exponent per 32 columns.  MXFP8 stores E4M3 values with one shared
E8M0 exponent per 32 columns.  The E4M3 helpers also simulate the activation
and cache quantization used by the NemoChonk FP8 indexer and KV paths.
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

E4M3_MAX = 448.0
_E4M3_POSITIVE = E4M3_VALUES[:127].copy()
_E4M3_MIDPOINTS = (
    (_E4M3_POSITIVE[:-1] + _E4M3_POSITIVE[1:]) * np.float32(0.5)
).astype(np.float32)


def ue8m0_scale_from_amax(
    amax: np.ndarray | float, floor: float = 0.0
) -> np.ndarray:
    """Round ``max(amax, floor) / 448`` up to a power-of-two FP32 scale."""

    values = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(floor))
    raw = (values / np.float32(E4M3_MAX)).astype(np.float32, copy=False)
    bits = raw.view(np.uint32)
    scale_bits = (bits + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    return scale_bits.view(np.float32)


def float32_to_e4m3_codes(values: np.ndarray) -> np.ndarray:
    """Round finite FP32 values to E4M3FN codes with saturation at 448."""

    array = np.asarray(values, dtype=np.float32)
    sign = ((array.view(np.uint32) >> np.uint32(24)) & np.uint32(0x80)).astype(
        np.uint8
    )
    magnitude = np.minimum(np.abs(array), np.float32(E4M3_MAX))
    index = np.searchsorted(_E4M3_MIDPOINTS, magnitude, side="left").astype(
        np.int32
    )
    tie = (index < 126) & (magnitude == _E4M3_MIDPOINTS[np.minimum(index, 125)])
    index = index + (tie & ((index & 1) == 1)).astype(np.int32)
    return (sign | index.astype(np.uint8)).astype(np.uint8)


def quantize_e4m3_rows(
    values: np.ndarray, *, amax_floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each last-axis row to E4M3FN with one UE8M0 scale per row."""

    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 0:
        raise ValueError("quantize_e4m3_rows expects at least one dimension")
    if array.size == 0:
        return np.zeros(array.shape, dtype=np.uint8), np.zeros(
            array.shape[:-1], dtype=np.float32
        )
    amax = np.max(np.abs(array), axis=-1)
    scales = ue8m0_scale_from_amax(amax, amax_floor)
    quant_scale = np.zeros_like(scales, dtype=np.float32)
    nonzero = scales != 0.0
    quant_scale[nonzero] = np.float32(1.0) / scales[nonzero]
    codes = float32_to_e4m3_codes(array * quant_scale[..., None])
    return codes, scales.astype(np.float32, copy=False)


def quantize_e4m3_blocks(
    values: np.ndarray, block_size: int, *, amax_floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize the last axis in contiguous blocks; return codes and block scales."""

    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 0 or block_size <= 0:
        raise ValueError("invalid values or block_size for E4M3 block quantization")
    width = array.shape[-1]
    if block_size >= width:
        codes, scales = quantize_e4m3_rows(array, amax_floor=amax_floor)
        return codes, scales[..., None]
    if width % block_size:
        pad = block_size - (width % block_size)
        array = np.pad(array, [(0, 0)] * (array.ndim - 1) + [(0, pad)])
    blocks = array.shape[-1] // block_size
    reshaped = array.reshape(array.shape[:-1] + (blocks, block_size))
    codes, scales = quantize_e4m3_rows(reshaped, amax_floor=amax_floor)
    return codes.reshape(array.shape), scales


def quantize_e4m3_dequant_blocks(
    values: np.ndarray, block_size: int, *, amax_floor: float = 0.0
) -> np.ndarray:
    """Quantize blocks and return the E4M3 values multiplied by their scales."""

    array = np.asarray(values, dtype=np.float32)
    codes, scales = quantize_e4m3_blocks(
        array, block_size, amax_floor=amax_floor
    )
    values_out = E4M3_VALUES[codes].astype(np.float32)
    width = array.shape[-1]
    if block_size >= width:
        dequant = values_out * scales
    else:
        dequant = values_out.reshape(scales.shape + (block_size,))
        dequant = (dequant * scales[..., None]).reshape(values_out.shape)
    return dequant[..., :width].astype(np.float32, copy=False)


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


def split_gguf_mxfp4(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Packed weights and scales, as ``decode_mxfp4_expert`` reads them, of GGUF rows of 17-byte blocks.

    A GGUF block is its scale, then values 0-15 in the low nibbles and 16-31 in the high ones.
    """

    blocks = np.asarray(blocks, dtype=np.uint8)
    blocks = blocks.reshape(*blocks.shape[:-1], -1, 17)
    pairs = np.ascontiguousarray(blocks[..., 1:]).view("<u2")
    first = (pairs & 0x0F) | ((pairs >> 4) & 0xF0)
    second = ((pairs >> 4) & 0x0F) | ((pairs >> 8) & 0xF0)
    packed = np.concatenate((first, second), axis=-1).astype(np.uint8)
    return packed.reshape(*blocks.shape[:-2], -1), np.ascontiguousarray(blocks[..., 0])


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
    "E4M3_MAX",
    "E4M3_VALUES",
    "UE8M0_VALUES",
    "decode_mxfp4_expert",
    "decode_mxfp8_expert",
    "float32_to_e4m3_codes",
    "quantize_e4m3_blocks",
    "quantize_e4m3_dequant_blocks",
    "quantize_e4m3_rows",
    "split_gguf_mxfp4",
    "ue8m0_scale_from_amax",
]
