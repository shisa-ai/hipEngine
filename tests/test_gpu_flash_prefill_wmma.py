"""GPU operator gate for the 16/2/256 WMMA flash prefill attention owner."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.attention.flash_prefill_wmma import (
    build_flash_prefill_wmma,
    qwen35_flash_prefill_wmma_bf16_head_major,
)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    u32 = u32 + 0x7FFF + ((u32 >> 16) & 1)
    return (u32 >> 16).astype(np.uint16)


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _reference_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    rows: int,
    start: int,
) -> np.ndarray:
    scale = 256 ** -0.5
    out = np.zeros((rows, 16, 256), dtype=np.float32)
    for token in range(rows):
        position = start + token
        keys = slice(0, position + 1)
        for kv_head in range(2):
            scores = (q[token, kv_head * 8 : (kv_head + 1) * 8] @ k[kv_head, keys].T) * scale
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            out[token, kv_head * 8 : (kv_head + 1) * 8] = probs @ v[kv_head, keys]
    return out


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('token_major', [False, True])
def test_flash_prefill_wmma_matches_reference_on_gqa_16_2_d256(token_major) -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    build_flash_prefill_wmma(load=True)
    for rows, start, capacity in ((17, 0, 17), (24, 8, 64), (1, 64, 65)):
        rng = np.random.default_rng(rows * 1000 + start)
        q = _bf16_bits(rng.normal(0.0, 0.5, (rows, 16, 256)).astype(np.float32))
        k = _bf16_bits(rng.normal(0.0, 0.5, (2, capacity, 256)).astype(np.float32))
        v = _bf16_bits(rng.normal(0.0, 0.5, (2, capacity, 256)).astype(np.float32))
        out = np.empty_like(q)
        buffers = []
        try:
            dq = malloc(q.nbytes, runtime=runtime)
            dk = malloc(k.nbytes, runtime=runtime)
            dv = malloc(v.nbytes, runtime=runtime)
            do = malloc(out.nbytes, runtime=runtime)
            buffers.extend((dq, dk, dv, do))
            copy_host_to_device(dq, host_array_ptr(q), runtime=runtime)
            keys, values = (np.ascontiguousarray(x.swapaxes(0, 1)) if token_major else x for x in (k, v))
            copy_host_to_device(dk, host_array_ptr(keys), runtime=runtime)
            copy_host_to_device(dv, host_array_ptr(values), runtime=runtime)
            launch = qwen35_flash_prefill_wmma_bf16_head_major
            if token_major:
                from hipengine.kernels.hip_gfx1100.attention.flash_prefill_wmma import (
                    qwen35_flash_prefill_wmma_bf16_token_major as launch,
                )
            launch(
                dq.ptr,
                dk.ptr,
                dv.ptr,
                do.ptr,
                rows=rows,
                start=start,
                capacity=capacity,
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=256,
                scale=256 ** -0.5,
                runtime=runtime,
            )
            runtime.device_synchronize()
            copy_device_to_host(host_array_ptr(out), do, runtime=runtime)
        finally:
            for buffer in reversed(buffers):
                free(buffer, runtime=runtime)
        expected = _reference_attention(
            _bf16_to_f32(q).astype(np.float64),
            _bf16_to_f32(k).astype(np.float64),
            _bf16_to_f32(v).astype(np.float64),
            rows=rows,
            start=start,
        )
        actual = _bf16_to_f32(out)
        assert np.all(np.isfinite(actual))
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) <= 8e-3
        np.testing.assert_allclose(actual, expected, rtol=2.0e-2, atol=2.0e-2)
