"""Q4_K expert superblock projection: gather, identity, scatter, and padded writes."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.runtime.hy4_expert_plan import expert_tile_plan
from tests._rocm_guard import hip_runtime_available
from tests.test_gpu_hy4_expert_i8 import _alloc, _download, _q4_k_pack, _upload

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.mark.parametrize("gather,scatter", [(True, False), (False, True)])
def test_q4_superblock_projection_matches_fp64_and_preserves_padding(gather, scatter):
    from hipengine.core.hip import HipError, get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.backends import load_backend_kernel_package
    from hipengine.kernels.hip_gfx1151.hy4_expert_super import build_hy4_expert_super, hy4_expert_stage_super
    from hipengine.kernels.registry import resolve

    rng = np.random.default_rng(3741)
    # Even/odd tile pairs include different experts, 16+8, 16+9, and 16+16.
    # The last expert straddles a pair boundary; its tail has an empty partner.
    counts = [24, 25, 32, 1, 7, 8, 9, 16, 19]
    experts, top_k, n, k = len(counts), 3, 39, 768
    tokens = sum(counts) // top_k
    raw, weights = _q4_k_pack(rng, experts, n, k)
    ids = rng.permutation(np.repeat(np.arange(experts), counts)).reshape(tokens, top_k)
    plan = expert_tile_plan(ids)
    assert plan['tile_cnt'].tolist() == [16, 8, 16, 9, 16, 16, 1, 7, 8, 9, 16, 16, 3, 0]
    valid = plan['rowmask'].astype(bool)
    routes = plan['row_route'][valid]
    source = plan['row_src'].copy()
    source[~valid] = -1
    rows, tiles, ns = plan['rows'], plan['tiles'], k // 256
    x = rng.standard_normal((tokens, k), dtype=np.float32)
    x[::9] = 0
    x[1::4, ::17] *= 1024
    ref = np.stack([x[i // top_k].astype('d') @ weights[e].T for i, e in enumerate(ids.flat)])
    if not gather:
        compact = np.full((rows, k), np.nan, np.float32)
        compact[valid] = x[source[valid]]
        x = compact

    load_backend_kernel_package('hip_gfx1151')
    gemm = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k', variant='grouped_superblock_wmma_prefill_f32_f32')
    rt, lib, allocated = get_hip_runtime(), build_hy4_expert_super(), []
    opts = dict(runtime=rt, library=lib)
    def upload(a):
        return _upload(a, rt, allocated)
    def alloc(shape, dtype):
        return _alloc(shape, dtype, rt, allocated)
    try:
        xp, wp, src, mask = (upload(a) for a in (x, raw, source, plan['rowmask']))
        te, tr, tc, ro = (upload(plan[name]) for name in ('tile_expert', 'tile_row0', 'tile_cnt', 'row_route'))
        parts, scale, sums = alloc((rows, k, 2), np.float16), alloc((ns, rows), np.float32), alloc((ns, rows, 16), np.float16)
        output_rows = ids.size if scatter else rows
        sentinel = np.float32(-97013.5)
        dest = upload(np.full((output_rows + 2, n), sentinel, np.float32))
        with pytest.raises(HipError):
            hy4_expert_stage_super(xp, src, mask, parts, scale, sums, rows, k + 32, **opts)
        with pytest.raises(HipError):
            gemm(parts, scale, sums, wp, te, tr, tc, None, dest, rows - 1, n, k, tiles, **opts)
        hy4_expert_stage_super(xp, src if gather else None, mask, parts, scale, sums, rows, k, **opts)
        gemm(parts, scale, sums, wp, te, tr, tc, ro if scatter else None, dest + n * 4, rows, n, k, tiles, **opts)
        rt.stream_synchronize(0)
        got = _download(dest, (output_rows + 2, n), np.float32, rt)
        if scatter:
            # Start from a new sentinel buffer, so missed writes cannot inherit the control.
            paired = upload(np.full((output_rows + 2, n), sentinel, np.float32))
            gemm(parts, scale, sums, wp, te, tr, tc, ro, paired + n * 4, rows, n, k, tiles,
                 pair_tiles=True, **opts)
            rt.stream_synchronize(0)
            actual = _download(paired, (output_rows + 2, n), np.float32, rt)
            np.testing.assert_array_equal(actual.view(np.uint32), got.view(np.uint32))
        assert (got[[0, -1]] == sentinel).all()
        y = got[1:-1]
        if not scatter:
            assert (y[~valid] == sentinel).all()
            y, ref = y[valid], ref[routes]
        assert np.isfinite(y).all()
        scale_by_row = np.abs(ref).max(axis=1)
        error_by_row = np.abs(y.astype('d') - ref).max(axis=1)
        assert (error_by_row <= scale_by_row * 1.e-5).all()
    finally:
        for allocation in reversed(allocated):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('live', [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 512, 4096])
def test_single_part_experts(live):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.backends import load_backend_kernel_package
    from hipengine.kernels.hip_gfx1151.hy4_expert_super import build_hy4_expert_super, hy4_expert_stage_super
    from hipengine.kernels.registry import resolve

    load_backend_kernel_package('hip_gfx1151')
    project = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k', variant='single_part_superblock_f32')
    fused = resolve(backend='hip_gfx1151', layer='moe_gate_up', quant='gguf_q4_k', variant='single_part_swiglu_f32')
    rng = np.random.default_rng(431 + live)
    n, k = 39, 1536 if live == 512 else 512
    ids = rng.integers(0, 3, size=(live, 1))
    plan = expert_tile_plan(ids)
    rows, tiles = plan['rows'], plan['tiles']
    x = rng.standard_normal((live, k), dtype=np.float32) / np.float32(32)
    valid = plan['rowmask'].astype(bool)
    rt, allocations = get_hip_runtime(), []
    opts = dict(runtime=rt, library=build_hy4_expert_super(single_part=True))
    def put(a): return _upload(a, rt, allocations)
    def buf(shape, dtype): return _alloc(shape, dtype, rt, allocations)
    try:
        te, tr, tc, rs, mask, route = (put(plan[key]) for key in (
            'tile_expert', 'tile_row0', 'tile_cnt', 'row_src', 'rowmask', 'row_route'))
        parts, scale, sums = buf((rows, k), np.float16), buf((rows, k//256), np.float32), buf((rows, k//256, 16), np.float16)
        hy4_expert_stage_super(put(x), rs, mask, parts, scale, sums, rows, k, **opts)
        refs, weights = [], []
        for _ in range(2):
            raw, w = _q4_k_pack(rng, 3, n, k)
            weights.append(put(raw))
            ref = np.empty((live, n), np.float64)
            for expert in range(3):
                pick = ids[:, 0] == expert
                ref[pick] = x[pick].astype(np.float64) @ w[expert].T
            refs.append(ref)
        def check(out, expected, scatter):
            got = _download(out, (rows + 2, n), np.float32, rt)
            assert np.isnan(got[[0, -1]]).all()
            if scatter:
                assert np.isnan(got[1 + live:]).all()
                y = got[1:1 + live]
            else:
                assert np.isnan(got[1:-1][~valid]).all()
                y = got[1:-1][valid]
                expected = expected[plan['row_route'][valid]]
            assert np.isfinite(y).all()
            delta = y - expected
            rel = np.linalg.norm(delta) / np.linalg.norm(expected)
            print(live, 'relative L2', rel, 'max abs', np.max(np.abs(delta)))
            assert rel <= 2e-3
        for paired in (False, True):
            out = put(np.full((rows + 2, n), np.nan, np.float32))
            project(parts, scale, sums, weights[0], te, tr, tc, route, out + n*4, rows, n, k, tiles,
                    pair_tiles=paired, **opts)
            check(out, refs[0], True)
        for limit in (0., 2.5):
            out = put(np.full((rows + 2, n), np.nan, np.float32))
            fused(parts, scale, sums, *weights, te, tr, tc, out + n*4, rows, n, k, tiles, limit, **opts)
            g, u = refs
            if limit:
                g, u = np.minimum(g, limit), np.clip(u, -limit, limit)
            check(out, g / (1 + np.exp(-g)) * u, False)
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('limit', [0., 2.5])
def test_superblock_gate_up_matches_separate_projections(limit):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.backends import load_backend_kernel_package
    from hipengine.kernels.hip_gfx1151.hy4_expert_super import build_hy4_expert_super, hy4_expert_stage_super
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_swiglu
    from hipengine.kernels.registry import resolve

    load_backend_kernel_package('hip_gfx1151')
    project = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                      variant='grouped_superblock_wmma_prefill_f32_f32')
    fused = resolve(backend='hip_gfx1151', layer='moe_gate_up', quant='gguf_q4_k',
                    variant='grouped_superblock_swiglu_f32')
    rng = np.random.default_rng(712)
    n, k = 39, 512
    ids = np.repeat(np.arange(3), [8, 9, 16])[:, None]
    plan = expert_tile_plan(ids)
    assert plan['tile_cnt'].tolist() == [8, 9, 16, 0]
    valid = plan['rowmask'].astype(bool)
    rows, tiles = plan['rows'], plan['tiles']
    rt, allocations = get_hip_runtime(), []
    opts = dict(runtime=rt, library=build_hy4_expert_super())
    def put(a):
        return _upload(a, rt, allocations)
    def buf(shape, dtype):
        return _alloc(shape, dtype, rt, allocations)
    try:
        x = rng.standard_normal((len(ids), k), dtype=np.float32)
        gate, up = [put(_q4_k_pack(rng, 3, n, k)[0]) for _ in range(2)]
        te, tr, tc, rs, mask = (put(plan[key]) for key in ('tile_expert', 'tile_row0', 'tile_cnt', 'row_src', 'rowmask'))
        parts, scale, sums = buf((rows, k, 2), np.float16), buf((rows, k//256), np.float32), buf((rows, k//256, 16), np.float16)
        hy4_expert_stage_super(put(x), rs, mask, parts, scale, sums, rows, k, **opts)
        g, u, reference = [put(np.zeros((rows, n), np.float32)) for _ in range(3)]
        for w, y in ((gate, g), (up, u)):
            project(parts, scale, sums, w, te, tr, tc, None, y, rows, n, k, tiles, **opts)
        hy4_swiglu(g, u, reference, rows*n, limit, runtime=rt)
        sentinel = np.float32(-90123.5)
        out = put(np.full((rows+2, n), sentinel, np.float32))
        fused(parts, scale, sums, gate, up, te, tr, tc, out+n*4, rows, n, k, tiles, limit, **opts)
        rt.stream_synchronize(0)
        actual = _download(out, (rows+2, n), np.float32, rt)
        expected = _download(reference, (rows, n), np.float32, rt)
        assert np.isfinite(expected[valid]).all()
        np.testing.assert_array_equal(actual[1:-1][valid].view(np.uint32), expected[valid].view(np.uint32))
        assert (actual[[0, -1]] == sentinel).all() and (actual[1:-1][~valid] == sentinel).all()
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)
