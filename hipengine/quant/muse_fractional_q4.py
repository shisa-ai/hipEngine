"""Packed fractional Q4 language weights from Meta's packed_quant_config.json.

The integer product applies the offset to each group sum, not to the rounded
BF16 weights. It models integer matrix cores, not a BF16 dequantize-and-GEMM.
"""
from dataclasses import dataclass

import numpy as np

from hipengine.loading.safetensors import WeightIndex, read_tensor_storage_bytes


def quantize_activation(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic per-token INT8 with a stored FP16 scale and ties to even."""
    x = np.asarray(x, dtype=np.float32)
    peak = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.maximum(peak / 127, 2**-24).astype(np.float16)
    codes = np.rint(x / scale).clip(-127, 127).astype(np.int8)
    return codes, scale


@dataclass(frozen=True)
class FractionalQ4:
    packed: np.ndarray
    scale: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        if self.packed.dtype != np.uint8 or self.scale.dtype != np.float16 or self.offset.dtype != np.float16:
            raise ValueError("fractional Q4 requires U8 codes and F16 scales and offsets")
        if (self.packed.ndim != 2 or self.scale.ndim != 2 or self.scale.shape != self.offset.shape
                or not self.scale.size or self.packed.shape != (self.scale.shape[0], self.scale.shape[1] * 128)):
            raise ValueError("expected a scale and fractional offset per group of 256 weights")

    @classmethod
    def load(cls, index: WeightIndex, prefix: str) -> 'FractionalQ4':
        tensors = index.require([f'{prefix}.weight_{key}' for key in ('packed', 'scale', 'offset')])
        arrays = []
        for info, dtype in zip(tensors, ('U8', 'F16', 'F16'), strict=True):
            if info.dtype != dtype:
                raise ValueError(f'{info.name}: expected {dtype}, got {info.dtype}')
            arrays.append(np.frombuffer(read_tensor_storage_bytes(info), dtype={'U8': 'u1', 'F16': '<f2'}[dtype]).reshape(info.shape))
        return cls(*arrays)

    def codes(self) -> np.ndarray:
        return np.stack((self.packed & 15, self.packed >> 4), axis=-1).reshape(*self.scale.shape, 256)

    def tiles(self) -> np.ndarray:
        """[output tile, group, 33, 16] uint32, with one scale/offset header.

        Each successive word packs four low codes and the next four high
        codes. Transpose across 16 outputs so each half-wave reads one line.
        """
        n, groups = self.scale.shape
        if n % 16:
            raise ValueError('fractional Q4 tiles require a multiple of 16 outputs')
        tiles = np.empty((n // 16, groups, 33, 16), dtype=np.uint32)
        tiles[:, :, 0] = (self.scale.view(np.uint16).astype(np.uint32) |
                          (self.offset.view(np.uint16).astype(np.uint32) << 16)).reshape(
                              -1, 16, groups).transpose(0, 2, 1)
        for start in range(0, n, 256):
            block = self.packed[start:start + 256].reshape(-1, 16, groups, 32, 4)
            lo, hi = block[..., :2], block[..., 2:]
            data = np.empty_like(block)
            data[..., ::2] = (lo & 15) | (hi << 4)
            data[..., 1::2] = (lo >> 4) | (hi & 240)
            tiles[start // 16:start // 16 + len(block), :, 1:] = (
                data.view(np.uint32)[..., 0].transpose(0, 2, 3, 1))
        return tiles

    def dequantize(self) -> np.ndarray:
        """FP32 values before the optional BF16 weight rounding."""
        w = (self.codes().astype(np.float32) + self.offset[..., None]) * self.scale[..., None]
        return w.reshape(len(self.packed), -1)

    def integer_linear(self, x: np.ndarray) -> np.ndarray:
        """Reference with exact integer dot products and FP64 group accumulation."""
        if x.ndim != 2 or x.shape[1] != self.packed.shape[1] * 2:
            raise ValueError('input width must match the packed matrix')
        a, s = quantize_activation(x)
        a = a.reshape(len(x), -1, 256).astype(np.int32)
        codes = self.codes()
        out = np.zeros((len(x), len(codes)), dtype=np.float64)
        for i in range(self.scale.shape[1]):
            dot = a[:, i] @ codes[:, i].T
            correction = a[:, i].sum(axis=1, keepdims=True) * self.offset[:, i].astype(np.float64)
            out += (dot + correction) * self.scale[:, i]
        return out * s
