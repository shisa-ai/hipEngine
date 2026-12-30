"""Exact GR-up reduction contract; the existing shuffle chain is the oracle."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import free
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests.test_gpu_qwen4_exp_pf3_moe_schedules import _alloc, _download, _upload

PARENT = "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32"
DPP = "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_f32"
K320_FULL = "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32"
K256_FULL = "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32"


def hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


def test_registry_preserves_parent_and_resolves_dpp():
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.registry import resolve

    register_gfx1151_kernels(replace=True)
    for backend in ("hip_gfx1100", "hip_gfx1151"):
        for suffix, name in (("wave_scale", PARENT), ("wave_scale_dpp", DPP),
                             ("wave_scale_dpp_k320_full_rows", K320_FULL),
                             ("wave_scale_dpp_k256_full_rows", K256_FULL)):
            assert resolve(
                backend=backend, layer="linear+gr_gated_mean", quant="gguf_q8_0",
                variant=f"coltile2_branch4_rowbatch4_{suffix}_f32_exact",
            ) is getattr(q8, name)


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("rows,k,h", [
    (1, 32, 6), (7, 96, 18), (17, 160, 64), (37, 320, 2560),
    (257, 320, 2560), (511, 320, 2560), (1023, 320, 2560),
    (1024, 320, 2560), (4096, 320, 2560),
    (9, 256, 2048), (12, 256, 2048), (100, 256, 2048), (260, 256, 2048), (777, 256, 2048), (1044, 256, 2048), (4096, 256, 2048),
])
def test_dpp_gate_and_mixed_match_parent_bits(rows, k, h):
    candidate = getattr(q8, DPP)  # RED: absent before implementation.
    rng = np.random.default_rng(20261005)
    x = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
    normalized = rng.normal(0, 0.2, (rows, 4, h)).astype(np.float32)
    if (rows, k, h) == (1044, 256, 2048):
        # Distinguish the branch partners in every wave-local eight-lane group.
        normalized *= np.array([1, -1, 32, -32], dtype=np.float32)[None, :, None]
    raw = rng.integers(0, 256, (4 * h, k // 32, 34), dtype=np.uint8)
    scales = rng.uniform(0.0001, 0.003, raw.shape[:2]).astype(np.float16)
    raw[..., :2] = scales.view(np.uint8).reshape(*raw.shape[:2], 2)
    raw = raw.reshape(4 * h, -1)
    runtime = get_hip_runtime()
    allocations = []
    try:
        dx, dn, dw = [_upload(v, runtime, allocations) for v in (x, normalized, raw)]
        gates = [_alloc((rows, 4, h), np.float32, runtime, allocations) for _ in range(2)]
        mixed = [_alloc((rows, h), np.float32, runtime, allocations) for _ in range(2)]

        def run(fn, slot):
            fn(dx.ptr, dw.ptr, dn.ptr, gates[slot].ptr, mixed[slot].ptr,
               rows, k, 4, h, runtime=runtime)
            runtime.device_synchronize()
            return (_download(gates[slot], (rows, 4, h), np.float32, runtime),
                    _download(mixed[slot], (rows, h), np.float32, runtime))

        parent = run(getattr(q8, PARENT), 0)
        for _ in range(2):
            actual = run(candidate, 1)
            for got, want in zip(actual, parent, strict=True):
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        full_name = {(256, 2048): K256_FULL, (320, 2560): K320_FULL}.get((k, h))
        if full_name is not None and rows % 4 == 0:
            full = run(getattr(q8, full_name), 0)
            for got, want in zip(full, parent, strict=True):
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        if full_name == K256_FULL and rows % 4 == 0:
            parallel = run(getattr(q8, K256_FULL.replace("full_rows_f32", "full_rows_parallel_f32")), 0)
            for got, want in zip(parallel, parent, strict=True):
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        unscaled = run(q8.gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32, 0)
        for got, want in zip(actual, unscaled, strict=True):
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        if h < 32:
            from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
                qwen4_exp_gated_mean_f32, qwen4_exp_sigmoid_f32,
            )
            q8.gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out(
                dx.ptr, dw.ptr, gates[0].ptr, rows, k, 4 * h, runtime=runtime)
            qwen4_exp_sigmoid_f32(gates[0].ptr, gates[0].ptr, rows * 4 * h, runtime=runtime)
            qwen4_exp_gated_mean_f32(dn.ptr, gates[0].ptr, mixed[0].ptr, rows, 4, h,
                                   runtime=runtime)
            runtime.device_synchronize()
            chain = (_download(gates[0], (rows, 4, h), np.float32, runtime),
                     _download(mixed[0], (rows, h), np.float32, runtime))
            for got, want in zip(actual, chain, strict=True):
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        if h < 32 or (rows, k, h) == (260, 256, 2048):
            from hipengine.kernels.cpu_reference.ops import linear
            from hipengine.kernels.cpu_reference.qwen4_exp import _sigmoid

            # Independently check representative rows of the native shape too.
            count = min(rows, 8)
            logits = linear(x[:count], dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0))
            gate = _sigmoid(logits).reshape(count, 4, h)
            got_rows = (v[:count] for v in (parallel if (rows, k, h) == (260, 256, 2048) else actual))
            for got, want in zip(got_rows, (gate, (normalized[:count] * gate).mean(axis=1)), strict=True):
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
                def log_softmax(a):
                    a = a.astype(np.float64)
                    a -= a.max(axis=-1, keepdims=True)
                    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))
                p, q = log_softmax(want), log_softmax(got)
                assert np.max(np.sum(np.exp(p) * (p - q), axis=-1)) <= 0.05
                assert np.mean(want.argmax(-1) == got.argmax(-1)) >= 0.9
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("rows,k,h", [(257, 320, 2560), (1024, 320, 2560)])
def test_strict_fused_up_owner_launches_and_tracks_the_wave_scale_owner(rows, k, h):
    """The strict hyper-connection read above 256 rows names this owner.

    Its entry point was once dropped from the kernel source while the strict
    route still resolved it, which left strict unable to prefill more than
    256 rows in one chunk.
    """

    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.registry import resolve

    register_gfx1151_kernels(replace=True)
    strict_owner = resolve(
        backend="hip_gfx1151", layer="linear+gr_gated_mean", quant="gguf_q8_0",
        variant="coltile2_branch4_rowbatch4_f32_exact",
    )
    rng = np.random.default_rng(20261013)
    x = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
    normalized = rng.normal(0, 0.2, (rows, 4, h)).astype(np.float32)
    raw = rng.integers(0, 256, (4 * h, k // 32, 34), dtype=np.uint8)
    scales = rng.uniform(0.0001, 0.003, raw.shape[:2]).astype(np.float16)
    raw[..., :2] = scales.view(np.uint8).reshape(*raw.shape[:2], 2)
    raw = raw.reshape(4 * h, -1)
    runtime = get_hip_runtime()
    allocations = []
    try:
        dx, dn, dw = [_upload(v, runtime, allocations) for v in (x, normalized, raw)]
        outputs = []
        for fn in (strict_owner, getattr(q8, PARENT)):
            gate = _alloc((rows, 4, h), np.float32, runtime, allocations)
            mixed = _alloc((rows, h), np.float32, runtime, allocations)
            fn(dx.ptr, dw.ptr, dn.ptr, gate.ptr, mixed.ptr, rows, k, 4, h, runtime=runtime)
            runtime.device_synchronize()
            outputs.append((_download(gate, (rows, 4, h), np.float32, runtime),
                            _download(mixed, (rows, h), np.float32, runtime)))
        for got, want in zip(*outputs, strict=True):
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)
