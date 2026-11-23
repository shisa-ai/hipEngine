"""Selected FP32 GEMV must preserve independent raw-GGUF projections."""
from contextlib import ExitStack
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment, load_backend_kernel_package, selected_device_arches
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import build_gguf_k_gemv
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import build_gguf_q4_k_gemv
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._gguf_synthetic_weights import make_q4_k_weight, make_q8_0_weight


@pytest.mark.parametrize('k', (768, 1536))
@pytest.mark.parametrize('weight_offset', (0, 1))
@pytest.mark.parametrize('fanout', (1, 2, 3, 8))
def test_q4_k_wavecol_reuses_expert_weights_without_reordering_outputs(fanout, weight_offset, k):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError as exc:
        pytest.skip(f'HIP unavailable: {exc}')
    if 'gfx1151' not in selected_device_arches():
        pytest.skip('requires a gfx1151 HIP device')
    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_gemv as q4

    load_backend_kernel_package('hip_gfx1151')
    pair = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                   variant='selected_wavecol_pairrows_f32')
    assert pair is getattr(q4, 'gguf_q4_k_selected_wavecol_pairrows_routebranch_f32', None)
    base = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                   variant='selected_wavecol_gemv_f32_f32_out')
    assert is_registered(KernelKey('hip_gfx1151', 'linear', 'gguf_q4_k',
                                   'selected_wavecol_aligned_gemv_f32_f32_out'))
    aligned = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                      variant='selected_wavecol_aligned_gemv_f32_f32_out')
    assert is_registered(KernelKey('hip_gfx1151', 'linear', 'gguf_q4_k',
                                   'selected_wavecol_uniform_gemv_f32_f32_out'))
    uniform = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                      variant='selected_wavecol_uniform_gemv_f32_f32_out')
    assert is_registered(KernelKey('hip_gfx1151', 'linear', 'gguf_q4_k',
                                   'selected_wavecol_uniform_fixed_gemv_f32_f32_out'))
    fixed = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                    variant='selected_wavecol_uniform_fixed_gemv_f32_f32_out')
    rt = get_hip_runtime()
    n = 13
    raw = make_q4_k_weight(4 * n, k).reshape(4, n, -1)
    ids = np.tile(np.array([3, 1, 3, 0, 3, 1, 2, 2], dtype=np.int64), 3)
    entries = np.array([[3, 0, 2], [0, 3, -1], [3, 4, -1], [1, 1, 5], [2, 6, 7]], dtype=np.int32)
    pairs = np.tile(entries, (3, 1))
    for block, offset in zip(np.split(pairs, 3), (0, 8, 16), strict=True):
        routes = block[:, 1:]
        routes[routes >= 0] += offset
    x_rows = len(ids) // fanout
    x = np.random.default_rng(589).standard_normal((x_rows, k), dtype=np.float32)
    out = np.empty((len(ids), n), dtype=np.float32)
    ref = np.empty_like(out)
    with hip_target_arch_environment('gfx1151'):
        lib = build_gguf_q4_k_gemv()
    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(2 * raw.nbytes + x.nbytes + 6 * 4096, runtime=rt)
        stack.callback(arena.close)

        def upload(a):
            ptr = arena.allocate(a.nbytes).ptr
            rt.memcpy(ptr, a.ctypes.data, a.nbytes, MemcpyKind.HOST_TO_DEVICE)
            return ptr

        wp, xp, ip, pp = map(upload, (raw, x, ids, pairs))
        assert wp % 16 == 0
        paired_weight = wp
        if weight_offset:
            paired_weight = arena.allocate(raw.nbytes + 16).ptr + weight_offset
            assert paired_weight % 16 == weight_offset
            rt.memcpy(paired_weight, raw.ctypes.data, raw.nbytes, MemcpyKind.HOST_TO_DEVICE)
        yp = arena.allocate(out.nbytes).ptr
        opts = dict(library=lib, runtime=rt)
        base(xp, ip, wp, yp, x_rows, len(ids), len(raw), k, n, **opts)
        rt.memcpy(ref.ctypes.data, yp, ref.nbytes, MemcpyKind.DEVICE_TO_HOST)
        for launch in (aligned, uniform, fixed):
            launch(xp, ip, paired_weight, yp, x_rows, len(ids), len(raw), k, n, **opts)
            rt.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
        for launch in (q4.gguf_q4_k_selected_wavecol_pairrows_f32,
                       q4.gguf_q4_k_selected_wavecol_pairrows_uniform_f32,
                       q4.gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32,
                       q4.gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32, pair):
            launch(xp, pp, paired_weight, yp, x_rows, len(ids), len(raw), k, n,
                   pair_count=len(pairs), **opts)
            rt.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
    dense = dequantize_gguf_data(raw[ids], GGMLQuantizationType.Q4_K)
    activations = np.repeat(x, len(ids) // x_rows, axis=0)
    np.testing.assert_allclose(out, np.einsum('rnk,rk->rn', dense, activations, dtype=np.float64),
                               atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize('tokens,heads,n,k', [(1, 32, 512, 192), (1, 64, 256, 512),
                                              (2, 3, 16, 192), (5, 2, 8, 512), (4, 3, 8, 32),
                                              (8, 2, 8, 512), (32, 64, 512, 192), (32, 32, 256, 512)])
def test_q8_0_head_tiles_match_selected_pack8(tokens, heads, n, k):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError as exc:
        pytest.skip(f'HIP unavailable: {exc}')
    if 'gfx1151' not in selected_device_arches():
        pytest.skip('requires a gfx1151 HIP device')
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q8_0_head_fourrows_f32, gguf_q8_0_head_pairrows_f32, gguf_q8_0_selected_pack8_gemv_f32_f32_out,
    )

    rt = get_hip_runtime()
    raw = make_q8_0_weight(heads * n, k).reshape(heads, n, -1)
    x = np.random.default_rng(412).standard_normal((tokens, heads, k), dtype=np.float32)
    ids = np.tile(np.arange(heads, dtype=np.int64), tokens)
    ref = np.empty((tokens, heads, n), dtype=np.float32)
    out = np.empty_like(ref)
    with hip_target_arch_environment('gfx1151'):
        lib = build_gguf_k_gemv()
    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(raw.nbytes + x.nbytes + ids.nbytes + out.nbytes + 5 * 4096, runtime=rt)
        stack.callback(arena.close)

        def upload(a):
            ptr = arena.allocate(a.nbytes).ptr
            rt.memcpy(ptr, a.ctypes.data, a.nbytes, MemcpyKind.HOST_TO_DEVICE)
            return ptr

        wp, xp, ip = map(upload, (raw, x, ids))
        yp = arena.allocate(out.nbytes).ptr
        opts = dict(library=lib, runtime=rt)
        gguf_q8_0_selected_pack8_gemv_f32_f32_out(xp, ip, wp, yp, ids.size, ids.size, heads, k, n, **opts)
        rt.memcpy(ref.ctypes.data, yp, ref.nbytes, MemcpyKind.DEVICE_TO_HOST)
        leaves = (gguf_q8_0_head_pairrows_f32, gguf_q8_0_head_fourrows_f32) if tokens % 4 == 0 else (
            gguf_q8_0_head_pairrows_f32,
        )
        for leaf in leaves:
            rt.memset(yp, 0xFF, out.nbytes)
            leaf(xp, wp, yp, tokens, heads, k, n, **opts)
            rt.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
    dense = dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0)
    oracle = np.einsum('thk,hnk->thn', x, dense, dtype=np.float64)
    np.testing.assert_allclose(out, oracle, atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize("qtype,builder,make_weight,k,variant,n", [
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 768,
     "selected_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 768,
     "selected_pack8_gemv_f32_f32_out", 64),
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 1536,
     "selected_wavecol_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q8_0, build_gguf_k_gemv, make_q8_0_weight, 192,
     "selected_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q8_0, build_gguf_k_gemv, make_q8_0_weight, 192,
     "selected_pack8_gemv_f32_f32_out", 64),
])
def test_selected_f32_gemv_matches_independent_launches(qtype, builder, make_weight, k, variant, n):
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    arches = selected_device_arches()
    arch = next((a for a in arches if a in ("gfx1151", "gfx1100")), None)
    if arch is None:
        pytest.skip("requires gfx1151 or gfx1100 HIP device")
    backend = f"hip_{arch}"
    load_backend_kernel_package(backend)
    dtype = f"gguf_{qtype.name.lower()}"
    scalar = resolve(backend=backend, layer="linear", quant=dtype, variant="gemv_f32_f32_out")
    assert is_registered(KernelKey(backend, "linear", dtype, variant))
    selected = resolve(backend=backend, layer="linear", quant=dtype, variant=variant)
    runtime = get_hip_runtime()
    ids = np.array([3, 1, 3, 0], dtype=np.int64)
    raw = make_weight(4 * n, k).reshape(4, n, -1)
    x = np.random.default_rng(412).standard_normal((len(ids), k), dtype=np.float32)
    with hip_target_arch_environment(arch):
        lib = builder()
    opts = dict(library=lib, runtime=runtime)
    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(raw.nbytes + x.nbytes + 6 * 4096, runtime=runtime)
        stack.callback(arena.close)

        def upload(a):
            buf = arena.allocate(a.nbytes)
            runtime.memcpy(buf.ptr, a.ctypes.data, a.nbytes, MemcpyKind.HOST_TO_DEVICE)
            return buf.ptr

        wp, xp, ip = upload(raw), upload(x), upload(ids)
        ref = np.empty((len(ids), n), dtype=np.float32)
        out = np.empty_like(ref)
        rp, op = arena.allocate(ref.nbytes).ptr, arena.allocate(out.nbytes).ptr
        for x_rows in (1, 2, len(ids)):
            lanes = len(ids) // x_rows
            for i, idx in enumerate(ids):
                scalar(xp + (i // lanes) * 4 * k, wp + int(idx) * raw[0].nbytes,
                       rp + i * 4 * n, 1, k, n, **opts)
            selected(xp, ip, wp, op, x_rows, len(ids), len(raw), k, n, **opts)
            runtime.memcpy(ref.ctypes.data, rp, ref.nbytes, MemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(out.ctypes.data, op, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
            dense = dequantize_gguf_data(raw[ids], qtype)
            # Use a higher-precision oracle so NumPy's reduction order cannot
            # dominate this tolerance. The GPU-to-GPU check above stays exact.
            expect = np.einsum("rnk,rk->rn", dense, np.repeat(x[:x_rows], lanes, axis=0), dtype=np.float64)
            np.testing.assert_allclose(out, expect, atol=2e-4, rtol=2e-5)
