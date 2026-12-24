"""Symmetric INT4 group-128 expert weights (compressed-tensors ``pack-quantized``).

The checkpoint packs eight offset-binary nibbles (``q + 8``) into each little
endian int32, first value in the low nibble, with one BF16 scale per 128
values. On the device every expert is one block: ``[n, k / 2]`` code bytes,
then ``[n, k / 128]`` BF16 scales. The code bytes are the checkpoint's own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hipengine.quant.gguf import bf16_to_float32
from hipengine.quant.registry import register_quant

GROUP = 128


@dataclass(frozen=True)
class Int4G128Quant:
    name: str = "int4_g128"
    weight_storage: str = "int4_offset_binary_nibbles_bf16_scale"
    activation_preprocess: str = "none"
    compute_dtype: str = "fp32"
    scale_granularity: str = "group128_per_output_channel"
    calibration_artifact: str = "compressed_tensors_checkpoint"
    kernel_family: str = "int4_g128"


INT4_G128 = register_quant(Int4G128Quant())


def expert_bytes(n: int, k: int) -> int:
    """Bytes of one ``[n, k]`` expert: codes followed by scales."""
    if n <= 0 or k <= 0 or k % GROUP:
        raise ValueError("INT4 group-128 experts need positive rows and K divisible by 128")
    return n * (k // 2 + k // GROUP * 2)


def pack_expert(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Join ``[n, k / 2]`` checkpoint code bytes and ``[n, k / 128]`` BF16 scale bits."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    scales = np.ascontiguousarray(scales, dtype="<u2")
    if codes.ndim != 2 or scales.shape != (codes.shape[0], codes.shape[1] * 2 // GROUP) or codes.shape[1] % (GROUP // 2):
        raise ValueError("INT4 group-128 codes and scales disagree")
    return np.concatenate((codes.reshape(-1), scales.view(np.uint8).reshape(-1)))


def quantize_nibbles(q: np.ndarray) -> np.ndarray:
    """Pack signed values in [-8, 7] along the last axis, first value in the low nibble."""
    q = np.asarray(q)
    if q.shape[-1] % 2 or q.min() < -8 or q.max() > 7:
        raise ValueError("INT4 codes must be in [-8, 7] with an even last axis")
    u = (q + 8).astype(np.uint8)
    return u[..., ::2] | (u[..., 1::2] << 4)


def dequantize_expert(raw: np.ndarray, n: int, k: int) -> np.ndarray:
    """Exact FP32 values of one packed expert."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    if raw.size != expert_bytes(n, k):
        raise ValueError("INT4 group-128 expert has the wrong byte count")
    codes = raw[: n * k // 2].reshape(n, k // 2)
    scales = bf16_to_float32(raw[n * k // 2 :].view("<u2")).reshape(n, k // GROUP)
    q = np.empty((n, k), dtype=np.float32)
    q[:, ::2], q[:, 1::2] = codes & 15, codes >> 4
    return (q - 8) * np.repeat(scales, GROUP, axis=1)
