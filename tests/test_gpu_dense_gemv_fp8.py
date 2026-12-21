"""Weight-only FP8 dense GEMV kernel: decode, parity, and scale handling."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear import (
    dense_gemv_bf16_f32_out,
    dense_gemv_fp8_out_bf16,
    dense_gemv_fp8_out_f32,
    dense_gemv_out_bf16,
)
from hipengine.loading.llama_safetensors import fp8_e4m3fn_to_float32
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.gguf import bf16_to_float32
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


def _alloc(runtime, array, *, upload=False):
    buf = malloc(array.nbytes, runtime=runtime)
    if upload:
        copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
    return buf


def _fp8_f32(runtime, x_bits, codes, scales, *, rows, in_features, out_features, threads=128):
    out = np.empty((rows, out_features), dtype=np.float32)
    buffers = []
    try:
        dx = _alloc(runtime, x_bits, upload=True)
        dw = _alloc(runtime, codes, upload=True)
        ds = _alloc(runtime, scales, upload=True)
        dy = _alloc(runtime, out)
        buffers.extend((dx, dw, ds, dy))
        dense_gemv_fp8_out_f32(
            dx.ptr, dw.ptr, ds.ptr, dy.ptr,
            rows=rows, in_features=in_features, out_features=out_features,
            threads=threads, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), dy, runtime=runtime)
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=runtime)
    return out


def test_every_e4m3fn_code_decodes_through_the_kernel() -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    codes = np.arange(256, dtype=np.uint8).reshape(256, 1)
    x_bits = float_array_to_bf16_bits(np.ones((1, 1), dtype=np.float32))
    scales = np.ones(256, dtype=np.float32)
    actual = _fp8_f32(
        runtime, x_bits, codes, scales, rows=1, in_features=1, out_features=256
    ).reshape(-1)
    expected = fp8_e4m3fn_to_float32(codes.tobytes(), (256, 1)).reshape(-1)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("rows", (1, 2, 3, 4))
@pytest.mark.parametrize("in_features", (256, 2048))
def test_pow2_scales_match_bf16_shadow_bit_for_bit(rows: int, in_features: int) -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = np.random.default_rng(0xE4A3 + rows + in_features)
    out_features = 256
    # Finite codes only: NaN payloads are covered by the decode test above.
    codes = rng.integers(0, 0x7F, size=(out_features, in_features), dtype=np.uint8) | (
        rng.integers(0, 2, size=(out_features, in_features), dtype=np.uint8) << 7
    )
    scales = (2.0 ** rng.integers(-8, 3, size=out_features)).astype(np.float32)
    values = fp8_e4m3fn_to_float32(codes.tobytes(), (out_features, in_features))
    shadow_bits = float_array_to_bf16_bits(
        (values * scales[:, None]).astype(np.float32)
    )
    x_bits = float_array_to_bf16_bits(
        (rng.standard_normal((rows, in_features), dtype=np.float32) * 0.5).astype(np.float32)
    )

    actual = _fp8_f32(
        runtime, x_bits, codes, scales,
        rows=rows, in_features=in_features, out_features=out_features, threads=256,
    )

    out_shadow = np.empty((rows, out_features), dtype=np.float32)
    out_fp8 = np.empty((rows, out_features), dtype=np.float32)
    buffers = []
    try:
        dx = _alloc(runtime, x_bits, upload=True)
        dw = _alloc(runtime, shadow_bits, upload=True)
        df = _alloc(runtime, codes, upload=True)
        ds = _alloc(runtime, scales, upload=True)
        os_ = _alloc(runtime, out_shadow)
        of = _alloc(runtime, out_fp8)
        buffers.extend((dx, dw, df, ds, os_, of))
        dense_gemv_bf16_f32_out(
            dx.ptr, dw.ptr, os_.ptr,
            rows=rows, in_features=in_features, out_features=out_features,
            threads=256, runtime=runtime,
        )
        dense_gemv_fp8_out_f32(
            dx.ptr, df.ptr, ds.ptr, of.ptr,
            rows=rows, in_features=in_features, out_features=out_features,
            threads=256, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out_shadow), os_, runtime=runtime)
        copy_device_to_host(host_array_ptr(out_fp8), of, runtime=runtime)
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=runtime)

    np.testing.assert_array_equal(actual.view(np.uint32), out_fp8.view(np.uint32))
    np.testing.assert_array_equal(out_fp8.view(np.uint32), out_shadow.view(np.uint32))


@pytest.mark.parametrize("rows", (1, 3))
def test_arbitrary_scales_match_cpu_reference(rows: int) -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = np.random.default_rng(0x5CA1E + rows)
    in_features, out_features = 512, 128
    codes = rng.integers(0, 0x7F, size=(out_features, in_features), dtype=np.uint8) | (
        rng.integers(0, 2, size=(out_features, in_features), dtype=np.uint8) << 7
    )
    scales = rng.uniform(0.01, 0.2, size=out_features).astype(np.float32)
    x_bits = float_array_to_bf16_bits(
        rng.standard_normal((rows, in_features), dtype=np.float32).astype(np.float32)
    )
    actual = _fp8_f32(
        runtime, x_bits, codes, scales,
        rows=rows, in_features=in_features, out_features=out_features,
    )
    values = fp8_e4m3fn_to_float32(codes.tobytes(), (out_features, in_features))
    expected = (
        bf16_to_float32(x_bits).astype(np.float64)
        @ (values * scales[:, None]).astype(np.float64).T
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-4)


def test_bf16_output_path_rounds_the_same_f32_result() -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = np.random.default_rng(0xB0F8)
    in_features, out_features = 512, 64
    codes = rng.integers(0, 0x7F, size=(out_features, in_features), dtype=np.uint8)
    scales = (2.0 ** rng.integers(-4, 3, size=out_features)).astype(np.float32)
    x_bits = float_array_to_bf16_bits(
        rng.standard_normal((2, in_features), dtype=np.float32).astype(np.float32)
    )
    out_f32 = _fp8_f32(
        runtime, x_bits, codes, scales,
        rows=2, in_features=in_features, out_features=out_features,
    )
    out_bf16 = np.empty((2, out_features), dtype=np.uint16)
    buffers = []
    try:
        dx = _alloc(runtime, x_bits, upload=True)
        dw = _alloc(runtime, codes, upload=True)
        ds = _alloc(runtime, scales, upload=True)
        dy = _alloc(runtime, out_bf16)
        buffers.extend((dx, dw, ds, dy))
        dense_gemv_fp8_out_bf16(
            dx.ptr, dw.ptr, ds.ptr, dy.ptr,
            rows=2, in_features=in_features, out_features=out_features,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out_bf16), dy, runtime=runtime)
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=runtime)
    np.testing.assert_array_equal(out_bf16, float_array_to_bf16_bits(out_f32))
