"""GPU tests for NemoChonk low-bit packed G32 kernels."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    from hipengine.quant.nemochonk_lowp import float32_to_bf16_bits

    return np.ascontiguousarray(float32_to_bf16_bits(values))


def _bf16_float(bits: np.ndarray) -> np.ndarray:
    from hipengine.quant.nemochonk_lowp import bf16_bits_to_float32

    return bf16_bits_to_float32(bits)


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_pack_g32_roundtrip_and_panel_layout(bits: int) -> None:
    from hipengine.quant.nemochonk_lowp import dequantize_g32, pack_g32

    rng = np.random.default_rng(20261221 + bits)
    weight = rng.normal(0.0, 0.5, size=(64, 256)).astype(np.float32)
    packed = pack_g32(weight, bits)
    assert packed.codes.nbytes == 64 * 256 * bits // 8
    assert packed.scales.nbytes == 64 * (256 // 32) * 2
    decoded = dequantize_g32(packed)
    error = float(np.linalg.norm(decoded - weight) / np.linalg.norm(weight))
    # Q4/Q5/Q6 with a fitted per-32 scale: allow the expected quantization floor.
    assert error < {4: 0.22, 5: 0.13, 6: 0.08, 8: 0.02}[bits]


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_gpu_pack_g32_dequant_matches_cpu(bits: int) -> None:
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.nemochonk_lowp import nemochonk_pack_g32
    from hipengine.quant.nemochonk_lowp import dequantize_g32, pack_g32

    rng = np.random.default_rng(77 + bits)
    rows, cols = 64, 256
    weight = rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)
    bits_host = _bf16_bits(weight)
    packed = pack_g32(_bf16_float(bits_host), bits)
    runtime = get_hip_runtime()
    buffers = []
    try:
        src = runtime.malloc(bits_host.nbytes)
        buffers.append(src)
        runtime.memcpy(src, bits_host.ctypes.data, bits_host.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        low = runtime.malloc(rows * cols // 2)
        buffers.append(low)
        extra = runtime.malloc(max(1, packed.codes.nbytes - rows * cols // 2))
        buffers.append(extra)
        scales = runtime.malloc(packed.scales.nbytes)
        buffers.append(scales)
        nemochonk_pack_g32(
            src,
            low,
            extra if bits > 4 else 0,
            scales,
            rows,
            cols,
            bits=bits,
            runtime=runtime,
        )
        runtime.stream_synchronize(0)
        low_host = np.zeros(rows * cols // 2, dtype=np.uint8)
        runtime.memcpy(low_host.ctypes.data, low, low_host.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        extra_size = max(1, packed.codes.nbytes - rows * cols // 2)
        extra_host = np.zeros(extra_size, dtype=np.uint8)
        runtime.memcpy(extra_host.ctypes.data, extra, extra_host.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        scales_host = np.zeros(packed.scales.size, dtype=np.uint16)
        runtime.memcpy(scales_host.ctypes.data, scales, scales_host.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        from hipengine.quant.nemochonk_lowp import PackedLowp

        gpu_packed = PackedLowp(
            bits=bits,
            group_size=32,
            rows=rows,
            cols=cols,
            layout=packed.layout,
            codes=np.concatenate((low_host, extra_host[: packed.codes.nbytes - low_host.size])),
            scales=scales_host,
        )
        np.testing.assert_array_equal(gpu_packed.codes, packed.codes)
        np.testing.assert_array_equal(gpu_packed.scales, packed.scales)
        decoded = dequantize_g32(gpu_packed)
        np.testing.assert_allclose(decoded, dequantize_g32(packed), atol=0.0, rtol=0.0)
    finally:
        for ptr in buffers:
            runtime.free(ptr)


@pytest.mark.parametrize("bits", [4, 5, 6])
@pytest.mark.parametrize("rows", [1, 3, 8, 17, 256])
def test_gpu_lowp_gemv_and_prefill_match_dequantized(
    bits: int, rows: int
) -> None:
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.nemochonk_lowp import (
        nemochonk_lowp_gemv,
        nemochonk_lowp_prefill,
    )
    from hipengine.quant.nemochonk_lowp import dequantize_g32, pack_g32

    rng = np.random.default_rng(1234 + bits * 10 + rows)
    n, k = 128, 256
    weight = rng.normal(0.0, 0.4, size=(n, k)).astype(np.float32)
    packed = pack_g32(weight, bits)
    decoded = dequantize_g32(packed)
    x = _bf16_float(_bf16_bits(rng.normal(0.0, 0.5, size=(rows, k)).astype(np.float32)))
    expected = x @ decoded.T
    runtime = get_hip_runtime()
    buffers = []
    try:
        x_ptr = runtime.malloc(x.nbytes)
        buffers.append(x_ptr)
        x_bits = _bf16_bits(x)
        runtime.memcpy(x_ptr, x_bits.ctypes.data, x_bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        codes_ptr = runtime.malloc(packed.codes.nbytes)
        buffers.append(codes_ptr)
        runtime.memcpy(
            codes_ptr, packed.codes.ctypes.data, packed.codes.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        scales_ptr = runtime.malloc(packed.scales.nbytes)
        buffers.append(scales_ptr)
        runtime.memcpy(
            scales_ptr,
            packed.scales.ctypes.data,
            packed.scales.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
        )
        out_ptr = runtime.malloc(rows * n * 2)
        buffers.append(out_ptr)
        if rows <= 8:
            nemochonk_lowp_gemv(
                x_ptr,
                codes_ptr,
                scales_ptr,
                out_ptr,
                rows,
                k,
                n,
                bits=bits,
                runtime=runtime,
            )
        else:
            nemochonk_lowp_prefill(
                x_ptr,
                codes_ptr,
                scales_ptr,
                out_ptr,
                rows,
                k,
                n,
                bits=bits,
                runtime=runtime,
            )
        runtime.stream_synchronize(0)
        out_bits = np.zeros((rows, n), dtype=np.uint16)
        runtime.memcpy(out_bits.ctypes.data, out_ptr, out_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        got = _bf16_float(out_bits)
        rel = float(np.linalg.norm(got - expected) / (np.linalg.norm(expected) + 1e-8))
        assert np.isfinite(got).all()
        assert rel <= 4.0e-3, f"bits={bits} rows={rows} rel_l2={rel}"
        assert float(np.max(np.abs(got - expected))) <= 0.08
    finally:
        for ptr in buffers:
            runtime.free(ptr)


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_gpu_lowp_gemv_q8_f32_matches_dequantized(rows: int) -> None:
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.nemochonk_lowp import nemochonk_lowp_gemv
    from hipengine.quant.nemochonk_lowp import dequantize_g32, pack_g32

    rng = np.random.default_rng(4321 + rows)
    n, k = 128, 256
    weight = rng.normal(0.0, 0.4, size=(n, k)).astype(np.float32)
    packed = pack_g32(weight, 8)
    decoded = dequantize_g32(packed)
    x = _bf16_float(_bf16_bits(rng.normal(0.0, 0.5, size=(rows, k)).astype(np.float32)))
    expected = x @ decoded.T
    runtime = get_hip_runtime()
    buffers = []
    try:
        x_bits = _bf16_bits(x)
        x_ptr = runtime.malloc(x_bits.nbytes)
        buffers.append(x_ptr)
        runtime.memcpy(x_ptr, x_bits.ctypes.data, x_bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        codes_ptr = runtime.malloc(packed.codes.nbytes)
        buffers.append(codes_ptr)
        runtime.memcpy(
            codes_ptr, packed.codes.ctypes.data, packed.codes.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        scales_ptr = runtime.malloc(packed.scales.nbytes)
        buffers.append(scales_ptr)
        runtime.memcpy(
            scales_ptr, packed.scales.ctypes.data, packed.scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        out_ptr = runtime.malloc(rows * n * 4)
        buffers.append(out_ptr)
        nemochonk_lowp_gemv(
            x_ptr, codes_ptr, scales_ptr, out_ptr, rows, k, n,
            bits=8, out_f32=True, runtime=runtime,
        )
        runtime.stream_synchronize(0)
        got = np.zeros((rows, n), dtype=np.float32)
        runtime.memcpy(got.ctypes.data, out_ptr, got.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
    finally:
        for ptr in buffers:
            runtime.free(ptr)


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_gpu_lowp_expand_tile_product_matches_dequantized(bits: int) -> None:
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.nemochonk_expand import (
        nemochonk_bf16_pack_input,
        nemochonk_bf16_tile_product_packed,
        nemochonk_lowp_expand,
    )
    from hipengine.quant.nemochonk_lowp import dequantize_g32, pack_g32

    rng = np.random.default_rng(4321 + bits)
    rows, n, k = 256, 128, 256
    weight = rng.normal(0.0, 0.4, size=(n, k)).astype(np.float32)
    packed = pack_g32(weight, bits)
    decoded = dequantize_g32(packed)
    x_bits = _bf16_bits(rng.normal(0.0, 0.5, size=(rows, k)).astype(np.float32))
    x = _bf16_float(x_bits)
    expected = x @ decoded.T
    runtime = get_hip_runtime()
    buffers = []
    try:
        x_ptr = runtime.malloc(x_bits.nbytes)
        buffers.append(x_ptr)
        runtime.memcpy(x_ptr, x_bits.ctypes.data, x_bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        codes_ptr = runtime.malloc(packed.codes.nbytes)
        buffers.append(codes_ptr)
        runtime.memcpy(
            codes_ptr, packed.codes.ctypes.data, packed.codes.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        scales_ptr = runtime.malloc(packed.scales.nbytes)
        buffers.append(scales_ptr)
        runtime.memcpy(
            scales_ptr,
            packed.scales.ctypes.data,
            packed.scales.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
        )
        expanded = runtime.malloc(n * k * 2)
        buffers.append(expanded)
        packed_x = runtime.malloc(rows * k * 2)
        buffers.append(packed_x)
        out = runtime.malloc(rows * n * 2)
        buffers.append(out)
        nemochonk_lowp_expand(
            codes_ptr,
            scales_ptr,
            expanded,
            k,
            n,
            bits=bits,
            runtime=runtime,
        )
        nemochonk_bf16_pack_input(x_ptr, packed_x, rows, k, runtime=runtime)
        nemochonk_bf16_tile_product_packed(
            packed_x,
            expanded,
            out,
            rows,
            k,
            n,
            rows_tile=256,
            runtime=runtime,
        )
        runtime.stream_synchronize(0)
        out_bits = np.zeros((rows, n), dtype=np.uint16)
        runtime.memcpy(out_bits.ctypes.data, out, out_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        got = _bf16_float(out_bits)
        rel = float(np.linalg.norm(got - expected) / (np.linalg.norm(expected) + 1e-8))
        assert np.isfinite(got).all()
        assert rel <= 4.0e-3, f"bits={bits} rel_l2={rel}"
        assert float(np.max(np.abs(got - expected))) <= 0.08
    finally:
        for ptr in buffers:
            runtime.free(ptr)


def test_draft_head_reports_the_probability_of_its_winner() -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1151.nemochonk_lowp import nemochonk_lowp_draft_argmax
    from hipengine.quant.nemochonk_lowp import dequantize_g32, float32_to_bf16_bits, pack_g32

    rng = np.random.default_rng(7)
    width, vocab, prefix = 128, 4096, 2048
    tail = (vocab - prefix) // 32
    packed = pack_g32(rng.standard_normal((vocab, width)).astype(np.float32), 4)
    prior = rng.standard_normal(vocab).astype(np.float32)
    buffers = []

    def put(array):
        array = np.ascontiguousarray(array)
        buffers.append(malloc(array.nbytes))
        copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes)
        return buffers[-1]

    try:
        codes, scales, prior_buffer = put(packed.codes), put(packed.scales), put(prior)
        scratch = [put(np.zeros(size, np.float32)) for size in (prefix, tail, tail)]
        for sharpness in (0.0, 0.05, 0.3, 2.0, 40.0):  # From all alike to certain.
            x = float32_to_bf16_bits((rng.standard_normal(width) * sharpness).astype(np.float32))
            row = put(x)
            ids, probs = put(np.zeros(1, np.int32)), put(np.zeros(1, np.float32))
            nemochonk_lowp_draft_argmax(
                row.ptr, codes.ptr, scales.ptr, prior_buffer.ptr, 1, width, vocab, prefix=prefix, tail_count=tail,
                prefix_logits_ptr=scratch[0].ptr, tail_ids_ptr=scratch[1].ptr, tail_scores_ptr=scratch[2].ptr,
                out_ids_ptr=ids.ptr, out_probs_ptr=probs.ptr,
            )
            token, probability = np.zeros(1, np.int32), np.zeros(1, np.float32)
            copy_device_to_host(host_array_ptr(token), ids, 4)
            copy_device_to_host(host_array_ptr(probability), probs, 4)
            listed = np.r_[np.arange(prefix), prefix + 32 * np.arange(tail) + prior[prefix:].reshape(tail, 32).argmax(1)]
            activations = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            scores = dequantize_g32(packed).astype(np.float64)[listed] @ activations
            expected = 1.0 / np.exp(scores - scores.max()).sum()
            assert probability[0] == pytest.approx(expected, rel=2e-4)
            if sharpness:
                assert token[0] == listed[scores.argmax()]
    finally:
        for buffer in buffers:
            free(buffer)
