"""Fused decode kernels for Inkling GGUF production on gfx1151."""

import ctypes
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.core.hip import HipError, HipMemcpyKind, get_hip_runtime
from hipengine.kernels.backends import resolve_backend
from hipengine.kernels.hip_gfx1100.quant import gguf_nvfp4_gemv as nv
from hipengine.kernels.registry import resolve


def _gfx1151():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    backend = resolve_backend("auto", execution_device=True)
    if backend != "hip_gfx1151":
        pytest.skip("test requires gfx1151")
    return backend


def _upload(runtime, stack, array):
    ptr = runtime.malloc(array.nbytes)
    stack.callback(runtime.free, ptr)
    runtime.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
    return ptr


def _download(runtime, array, ptr):
    runtime.memcpy(array.ctypes.data, ptr, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)


def _nvfp4_weights(rng, experts, rows, n):
    weights = rng.integers(0, 256, (experts, rows, n // 64, 36), dtype=np.uint8)
    weights[..., :4] = rng.integers(0, 128, weights[..., :4].shape, dtype=np.uint8)
    return weights


@pytest.mark.parametrize("n,width,group,scaled", [(2304, 1152, 8, True), (64, 13, 3, False), (192, 7, 2, True)])
def test_fast_nvfp4_shared_situ_matches_parent_bitwise(n, width, group, scaled):
    backend = _gfx1151()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(4501)
    experts, routes = 4, 2 * group
    weights = _nvfp4_weights(rng, experts, 2 * width, n)
    hidden = rng.standard_normal((2, n), dtype=np.float32)
    ids = np.resize(np.array([0, 2, -1, 4, 2], np.int32), routes)
    scales = rng.uniform(0.05, 1.5, routes).astype(np.float32)
    caps = (7.0, 9.0)
    expected = np.full((routes, width), np.nan, np.float32)
    actual = expected.copy()
    key = dict(backend=backend, layer="moe_linear", quant="gguf_nvfp4")
    parent = resolve(**key, variant=nv.SHARED_SITU_VARIANT)
    fast = resolve(**key, variant=nv.SHARED_SITU_FAST_VARIANT)
    with ExitStack() as stack:
        wp = _upload(runtime, stack, weights)
        hp = _upload(runtime, stack, hidden)
        ip = _upload(runtime, stack, ids)
        sp = _upload(runtime, stack, scales) if scaled else 0
        ep = _upload(runtime, stack, expected)
        ap = _upload(runtime, stack, actual)
        parent(hp, wp, ep, ip, sp, routes, experts, n, width, *caps, routes_per_input=group)
        fast(hp, wp, ap, ip, sp, routes, experts, n, width, *caps, routes_per_input=group)
        _download(runtime, expected, ep)
        _download(runtime, actual, ap)
        with pytest.raises(HipError, match="wave2 shared-input SITU"):
            fast(hp, wp, ap, ip, sp, routes, experts, n, width, 0.0, caps[1], routes_per_input=group)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("scaled", [False, True])
def test_fast_nvfp4_down_mix_matches_parent_bitwise(scaled):
    backend = _gfx1151()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(4502)
    weights = _nvfp4_weights(rng, 3, 2304, 1152)
    ids = np.array([2, 1, 0, 2, 0, 1, 1, 2], np.int32)
    x = rng.standard_normal((8, 1152), dtype=np.float32)
    mix = rng.uniform(-1, 1, 8).astype(np.float32)
    scales = rng.uniform(-1, 1, 8).astype(np.float32)
    expected = np.empty(2304, np.float32)
    actual = np.empty(2304, np.float32)
    key = dict(backend=backend, layer="moe_linear", quant="gguf_nvfp4")
    parent = resolve(**key, variant=nv.DOWN_MIX_VARIANT)
    fast = resolve(**key, variant=nv.DOWN_MIX_FAST_VARIANT)
    with ExitStack() as stack:
        xp = _upload(runtime, stack, x)
        wp = _upload(runtime, stack, weights)
        ip = _upload(runtime, stack, ids)
        mp = _upload(runtime, stack, mix)
        sp = _upload(runtime, stack, scales) if scaled else 0
        ep = _upload(runtime, stack, expected)
        ap = _upload(runtime, stack, actual)
        parent(xp, wp, ep, ip, sp, mp, 3)
        fast(xp, wp, ap, ip, sp, mp, 3)
        _download(runtime, expected, ep)
        _download(runtime, actual, ap)
        with pytest.raises(HipError, match="outs2 top-eight down"):
            fast(xp, wp, ap, ip, sp, mp, 0)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _q5_k_weights(rng, experts, rows, n):
    weights = rng.integers(0, 256, (experts, rows, n // 256, 176), dtype=np.uint8)
    weights[..., :4] = np.array([0.0005, 0.0002], dtype="<f2").view(np.uint8)
    return weights


@pytest.mark.parametrize("n,width,group,scaled", [(2304, 1152, 8, True), (256, 17, 3, False), (512, 33, 2, True)])
def test_q5_k_shared_situ_matches_dense_reference(n, width, group, scaled):
    from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data

    backend = _gfx1151()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(4503)
    experts, routes = 3, 2 * group
    weights = _q5_k_weights(rng, experts, 2 * width, n)
    hidden = rng.normal(0, 0.05, (2, n)).astype(np.float32)
    ids = np.resize(np.array([0, 2, -1, 4, 1], np.int32), routes)
    scales = rng.uniform(0.05, 1.5, routes).astype(np.float32)
    caps = (7.0, 9.0)
    actual = np.full((routes, width), np.nan, np.float32)
    launch = resolve(backend=backend, layer="moe_linear", quant="gguf_q5_k",
                     variant="selected_q5_k_shared_situ_f32_f32_out")
    with ExitStack() as stack:
        wp = _upload(runtime, stack, weights)
        hp = _upload(runtime, stack, hidden)
        ip = _upload(runtime, stack, ids)
        sp = _upload(runtime, stack, scales) if scaled else 0
        ap = _upload(runtime, stack, actual)
        launch(hp, wp, ap, ip, sp, routes, experts, n, width, *caps, routes_per_input=group)
        _download(runtime, actual, ap)
        with pytest.raises(ValueError, match="SITU"):
            launch(hp, wp, ap, ip, sp, routes, experts, n, width, 0.0, caps[1], routes_per_input=group)
        with pytest.raises(ValueError, match="SITU"):
            launch(hp, wp, ap, ip, sp, routes, experts, n, width, *caps, routes_per_input=group + 1)
    expected = np.zeros((routes, width), np.float64)
    dense = dequantize_gguf_data(weights.reshape(experts, 2 * width, -1), Q.Q5_K).astype(np.float64)
    for route, expert in enumerate(ids):
        if not 0 <= expert < experts:
            continue
        pair = dense[expert] @ hidden[route // group].astype(np.float64)
        gate, up = pair[:width], pair[width:]
        scale = float(scales[route]) if scaled else 1.0
        gate *= scale
        up *= scale
        sigmoid = 1.0 / (1.0 + np.exp(-gate))
        expected[route] = caps[0] * np.tanh(gate / caps[0]) * sigmoid * (
            caps[1] * np.tanh(up / caps[1]))
    rel = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-12)
    assert rel < 5e-5
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-4)


def _q8_0_weights(rng, experts, rows, n):
    weights = rng.integers(0, 256, (experts, rows, n // 32, 34), dtype=np.uint8)
    weights[..., :2] = np.array([0.0005], dtype="<f2").view(np.uint8)
    return weights


@pytest.mark.parametrize("scaled", [False, True])
def test_q8_0_top8_down_mix_matches_dense_reference(scaled):
    from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data

    backend = _gfx1151()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(4504)
    experts, n, outputs = 3, 1152, 2304
    weights = _q8_0_weights(rng, experts, outputs, n)
    ids = np.array([2, 1, -1, 2, 0, 1, 1, 4], np.int32)
    x = rng.normal(0, 0.05, (8, n)).astype(np.float32)
    mix = rng.uniform(-1, 1, 8).astype(np.float32)
    scales = rng.uniform(-1, 1, 8).astype(np.float32)
    actual = np.full(outputs, np.nan, np.float32)
    fused = resolve(backend=backend, layer="moe_linear", quant="gguf_q8_0",
                    variant="selected_q8_0_top8_down_mix_f32_f32_out")
    with ExitStack() as stack:
        xp = _upload(runtime, stack, x)
        wp = _upload(runtime, stack, weights)
        ip = _upload(runtime, stack, ids)
        mp = _upload(runtime, stack, mix)
        sp = _upload(runtime, stack, scales) if scaled else 0
        ap = _upload(runtime, stack, actual)
        fused(xp, wp, ap, ip, sp, mp, experts)
        _download(runtime, actual, ap)
        with pytest.raises(ValueError, match="down mix"):
            fused(xp, wp, ap, ip, sp, mp, 0)
    dense = dequantize_gguf_data(weights.reshape(experts, outputs, -1), Q.Q8_0).astype(np.float64)
    ref = np.zeros(outputs, np.float64)
    for j, expert in enumerate(ids):
        if not 0 <= expert < experts:
            continue
        scale = float(scales[j]) if scaled else 1.0
        ref += (dense[expert] @ x[j].astype(np.float64)) * scale * float(mix[j])
    rel = np.linalg.norm(actual - ref) / max(np.linalg.norm(ref), 1e-12)
    assert rel < 5e-5
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=2e-4)
