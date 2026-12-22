"""GPU operator tests for SoloSpec LoRA delta kernels (BF16 rows, F32 weights)."""

from __future__ import annotations

import ctypes
import time

import numpy as np
import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP = True
except OSError:
    _HIP = False

pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm runtime not available")


def _f32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _allocate(array: np.ndarray):
    from hipengine.core.memory import malloc, copy_host_array_to_device
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    buffer = malloc(int(array.nbytes), runtime=runtime)
    copy_host_array_to_device(buffer, np.ascontiguousarray(array), runtime=runtime)
    return buffer, runtime


@pytest.mark.parametrize(
    "rows,in_features,out_features,rank",
    [(1, 6144, 5120, 128), (16, 6144, 5120, 128), (32, 6144, 5120, 128), (3, 256, 128, 32)],
)
def test_gpu_solospec_lora_delta_matches_float64_reference(
    rows: int, in_features: int, out_features: int, rank: int
):
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.speculative.solospec import (
        solospec_lora_delta_bf16,
        solospec_lora_workspace_nbytes,
    )

    rng = np.random.default_rng(1000 + rows)
    x = _f32_to_bf16_bits(rng.standard_normal((rows, in_features)).astype(np.float32) * 0.5)
    a = (rng.standard_normal((rank, in_features)) * 0.05).astype(np.float32)
    b = (rng.standard_normal((out_features, rank)) * 0.05).astype(np.float32)
    y = _f32_to_bf16_bits(rng.standard_normal((rows, out_features)).astype(np.float32))
    scale = 2.0

    x_buf, rt = _allocate(x)
    a_buf, _ = _allocate(a)
    b_buf, _ = _allocate(b)
    y_buf, _ = _allocate(y)
    h_buf, _ = _allocate(np.zeros((rows, rank), dtype=np.float32))
    assert h_buf.nbytes >= solospec_lora_workspace_nbytes(rows, rank)
    try:
        solospec_lora_delta_bf16(
            x_buf.ptr, a_buf.ptr, b_buf.ptr, y_buf.ptr, h_buf.ptr,
            rows, in_features, out_features, rank, scale, runtime=rt,
        )
        rt.device_synchronize()
        got_bits = np.empty((rows, out_features), dtype=np.uint16)
        from hipengine.core.memory import copy_device_to_host, host_array_ptr
        copy_device_to_host(host_array_ptr(got_bits), y_buf, runtime=rt)
    finally:
        for buf in (x_buf, a_buf, b_buf, y_buf, h_buf):
            free(buf, runtime=rt)

    x_f32 = _bf16_bits_to_f32(x).astype(np.float64)
    y_f32 = _bf16_bits_to_f32(y).astype(np.float64)
    h_ref = x_f32 @ a.astype(np.float64).T
    delta = scale * (h_ref @ b.astype(np.float64).T)
    expected_bits = _f32_to_bf16_bits((y_f32 + delta).astype(np.float32))
    got = _bf16_bits_to_f32(got_bits)
    expected = _bf16_bits_to_f32(expected_bits)
    np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-2)
    # Most entries should be bit-identical or one BF16 ULP apart.
    exact = float(np.mean(got_bits == expected_bits))
    assert exact > 0.9, f"only {exact:.3f} of entries matched the reference BF16 bits"


def test_gpu_solospec_lora_down_and_up_match_reference():
    from hipengine.core.memory import free, copy_device_to_host, host_array_ptr
    from hipengine.kernels.hip_gfx1100.speculative.solospec import (
        solospec_lora_down_bf16_f32,
        solospec_lora_up_add_bf16,
    )

    rows, in_features, out_features, rank = 5, 512, 256, 64
    rng = np.random.default_rng(7)
    x = _f32_to_bf16_bits(rng.standard_normal((rows, in_features)).astype(np.float32))
    a = (rng.standard_normal((rank, in_features)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((out_features, rank)) * 0.1).astype(np.float32)
    y = _f32_to_bf16_bits(rng.standard_normal((rows, out_features)).astype(np.float32))

    x_buf, rt = _allocate(x)
    a_buf, _ = _allocate(a)
    b_buf, _ = _allocate(b)
    y_buf, _ = _allocate(y)
    h_buf, _ = _allocate(np.zeros((rows, rank), dtype=np.float32))
    try:
        solospec_lora_down_bf16_f32(
            x_buf.ptr, a_buf.ptr, h_buf.ptr, rows, in_features, rank, runtime=rt
        )
        rt.device_synchronize()
        got_h = np.empty((rows, rank), dtype=np.float32)
        copy_device_to_host(host_array_ptr(got_h), h_buf, runtime=rt)
        expected_h = _bf16_bits_to_f32(x).astype(np.float64) @ a.astype(np.float64).T
        np.testing.assert_allclose(got_h, expected_h, rtol=1e-4, atol=1e-4)

        solospec_lora_up_add_bf16(
            h_buf.ptr, b_buf.ptr, y_buf.ptr, rows, rank, out_features, 2.0, runtime=rt
        )
        rt.device_synchronize()
        got_bits = np.empty((rows, out_features), dtype=np.uint16)
        copy_device_to_host(host_array_ptr(got_bits), y_buf, runtime=rt)
    finally:
        for buf in (x_buf, a_buf, b_buf, y_buf, h_buf):
            free(buf, runtime=rt)
    expected_bits = _f32_to_bf16_bits(
        (_bf16_bits_to_f32(y).astype(np.float64) + 2.0 * (expected_h @ b.astype(np.float64).T)).astype(np.float32)
    )
    np.testing.assert_allclose(
        _bf16_bits_to_f32(got_bits), _bf16_bits_to_f32(expected_bits), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("rows", [1, 16, 32])
def test_gpu_solospec_lora_delta_timing(rows: int):
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.speculative.solospec import (
        solospec_lora_delta_bf16,
        solospec_lora_workspace_nbytes,
    )

    in_features, out_features, rank = 6144, 5120, 128
    rng = np.random.default_rng(3)
    x = _f32_to_bf16_bits(rng.standard_normal((rows, in_features)).astype(np.float32))
    a = (rng.standard_normal((rank, in_features)) * 0.05).astype(np.float32)
    b = (rng.standard_normal((out_features, rank)) * 0.05).astype(np.float32)
    y = _f32_to_bf16_bits(rng.standard_normal((rows, out_features)).astype(np.float32))
    x_buf, rt = _allocate(x)
    a_buf, _ = _allocate(a)
    b_buf, _ = _allocate(b)
    y_buf, _ = _allocate(y)
    h_buf, _ = _allocate(np.zeros((rows, rank), dtype=np.float32))
    assert h_buf.nbytes >= solospec_lora_workspace_nbytes(rows, rank)
    try:
        for _ in range(10):
            solospec_lora_delta_bf16(
                x_buf.ptr, a_buf.ptr, b_buf.ptr, y_buf.ptr, h_buf.ptr,
                rows, in_features, out_features, rank, 2.0, runtime=rt,
            )
        rt.device_synchronize()
        samples = []
        for _ in range(50):
            start = time.perf_counter()
            solospec_lora_delta_bf16(
                x_buf.ptr, a_buf.ptr, b_buf.ptr, y_buf.ptr, h_buf.ptr,
                rows, in_features, out_features, rank, 2.0, runtime=rt,
            )
            rt.device_synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
    finally:
        for buf in (x_buf, a_buf, b_buf, y_buf, h_buf):
            free(buf, runtime=rt)
    median_ms = float(np.median(samples))
    print(f"rows={rows} median={median_ms:.4f} ms min={min(samples):.4f} max={max(samples):.4f}")
    assert 0.0 < median_ms < 50.0
