"""Grouped projections on Q4_K and Q8_0 weights with exact int8 weights (gfx1151).

The int8 WMMA kernels are checked against a float reference built with the
repo's Q4_K dequantizer on synthetic experts with uneven route counts, an
odd tile count and both output mappings (identity and scatter to route order).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available
from tests.test_gpu_qwen4_exp_pf3_moe_schedules import (
    _alloc as _alloc_device, _download as _download_device, _upload as _upload_device,
)


def _raw(device):
    """The launch wrappers take raw device pointers; the shared helpers return DeviceBuffer."""
    return getattr(device, "ptr", device)


def _upload(array, runtime, allocations):
    return _raw(_upload_device(array, runtime, allocations))


def _alloc(shape, dtype, runtime, allocations):
    return _raw(_alloc_device(shape, dtype, runtime, allocations))


def _download(device, shape, dtype, runtime):
    if isinstance(device, int):
        from hipengine.core.memory import DeviceBuffer

        device = DeviceBuffer(ptr=device, nbytes=int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return _download_device(device, shape, dtype, runtime)

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")

EXPERTS, N, K, ROWS, TOP_K = 9, 48, 512, 7, 5  # K: two Q4_K super-blocks


def _q4_k_pack(rng: np.random.Generator, experts: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Random Q4_K blocks [experts * n, k // 2] plus their float32 weights."""
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

    blocks = k // 256
    qs = rng.integers(0, 256, size=(experts * n, blocks, 128), dtype=np.uint8)
    sc = rng.integers(1, 64, size=(experts * n, blocks, 8), dtype=np.uint8)
    mn = rng.integers(0, 64, size=(experts * n, blocks, 8), dtype=np.uint8)
    scales = np.zeros((experts * n, blocks, 12), dtype=np.uint8)
    scales[..., :4] = sc[..., :4] | ((sc[..., 4:] >> 4) << 6)
    scales[..., 4:8] = mn[..., :4] | ((mn[..., 4:] >> 4) << 6)
    scales[..., 8:] = (sc[..., 4:] & 0xF) | ((mn[..., 4:] & 0xF) << 4)
    d = (rng.random((experts * n, blocks)) * 0.01 + 1e-4).astype(np.float16)
    dmin = (rng.random((experts * n, blocks)) * 0.01 + 1e-4).astype(np.float16)
    raw = np.concatenate([d.view(np.uint8).reshape(-1, blocks, 2), dmin.view(np.uint8).reshape(-1, blocks, 2), scales, qs],
                         axis=2).reshape(experts * n, blocks * 144)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q4_K).astype(np.float64).reshape(experts, n, k)
    return raw, weights


@pytest.fixture(scope="module")
def case():
    rng = np.random.default_rng(20261126)
    raw, weights = _q4_k_pack(rng, EXPERTS, N, K)
    ids = rng.integers(0, EXPERTS, size=(ROWS, TOP_K))
    ids[0, :] = 4  # one expert with six routes, so tile counts are uneven
    x = rng.standard_normal((ROWS, K)).astype(np.float32)
    from hipengine.runtime.hy4_expert_plan import expert_tile_plan

    return raw, weights, ids, x, expert_tile_plan(ids)


def _reference(weights, ids, x, plan):
    routes = ids.reshape(-1)
    ref = np.stack([x[r // TOP_K].astype(np.float64) @ weights[e].T for r, e in enumerate(routes)])
    valid = plan["rowmask"] == 1
    return ref, plan["row_route"][valid], valid


@pytest.mark.parametrize("planes,limit", [(3, 3e-6), (2, 2e-4)])
def test_gpu_hy4_expert_i8_grouped_projection_matches_the_dequantized_reference(case, planes, limit):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        build_hy4_expert_i8, hy4_expert_gemm_q4k_i8, hy4_expert_stage_i8,
    )
    from hipengine.runtime.hy4_expert_plan import TILE

    raw, weights, ids, x, plan = case
    ref, routes_of_rows, valid = _reference(weights, ids, x, plan)
    runtime = get_hip_runtime()
    library = build_hy4_expert_i8()
    allocations: list = []
    try:
        rows, tiles, blocks = plan["rows"], plan["tiles"], K // 32
        xp = _upload(x, runtime, allocations)
        wp = _upload(raw, runtime, allocations)
        maps = {key: _upload(plan[key], runtime, allocations)
                for key in ("tile_expert", "tile_row0", "tile_cnt", "row_route", "row_src", "rowmask")}
        planes_p = _alloc((planes, rows, K), np.int8, runtime, allocations)
        da = _alloc((rows, blocks, planes), np.float32, runtime, allocations)
        xs = _alloc((rows, blocks), np.float32, runtime, allocations)
        out = _alloc((rows, N), np.float32, runtime, allocations)
        scattered = _alloc((routes_of_rows.size + 3, N), np.float32, runtime, allocations)

        hy4_expert_stage_i8(xp, maps["row_src"], maps["rowmask"], planes_p, da, xs, rows, K, planes,
                            runtime=runtime, library=library)
        hy4_expert_gemm_q4k_i8(planes_p, da, xs, wp, maps["tile_expert"], maps["tile_row0"], maps["tile_cnt"], None,
                               out, rows, N, K, tiles, planes, runtime=runtime, library=library)
        runtime.stream_synchronize(0)
        got = _download(out, (rows, N), np.float32, runtime).astype(np.float64)
        scale = np.abs(ref).max()
        # padding rows of the compact output are never written
        assert np.isfinite(got[valid]).all()
        rel = np.abs(got[valid] - ref[routes_of_rows]).max() / scale
        assert rel <= limit, rel

        # scatter to route order: every route row is written, padded rows are skipped
        hy4_expert_gemm_q4k_i8(planes_p, da, xs, wp, maps["tile_expert"], maps["tile_row0"], maps["tile_cnt"],
                               maps["row_route"], scattered, rows, N, K, tiles, planes, runtime=runtime, library=library)
        runtime.stream_synchronize(0)
        scattered_host = _download(scattered, (routes_of_rows.size + 3, N), np.float32, runtime).astype(np.float64)
        assert np.abs(scattered_host[:routes_of_rows.size] - ref).max() / scale <= limit
    finally:
        from hipengine.core.memory import free

        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)


def test_gpu_hy4_expert_i8_wrappers_reject_geometry_they_do_not_support(case):
    from hipengine.core.hip import HipError, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import build_hy4_expert_i8, hy4_expert_gemm_q4k_i8, hy4_expert_stage_i8

    raw, _, _, x, plan = case
    runtime = get_hip_runtime()
    library = build_hy4_expert_i8()
    allocations: list = []
    try:
        rows = plan["rows"]
        xp = _upload(x, runtime, allocations)
        wp = _upload(raw, runtime, allocations)
        mask = _upload(plan["rowmask"], runtime, allocations)
        planes_p = _alloc((3, rows, K), np.int8, runtime, allocations)
        da = _alloc((rows, K // 32, 3), np.float32, runtime, allocations)
        xs = _alloc((rows, K // 32), np.float32, runtime, allocations)
        out = _alloc((rows, N), np.float32, runtime, allocations)
        te = _upload(plan["tile_expert"], runtime, allocations)
        tr = _upload(plan["tile_row0"], runtime, allocations)
        tc = _upload(plan["tile_cnt"], runtime, allocations)
        with pytest.raises(HipError):
            hy4_expert_stage_i8(xp, None, mask, planes_p, da, xs, rows, K, 4, runtime=runtime, library=library)
        with pytest.raises(HipError):
            hy4_expert_gemm_q4k_i8(planes_p, da, xs, wp, te, tr, tc, None, out, rows, N, K + 32, plan["tiles"], 3,
                                   runtime=runtime, library=library)
        with pytest.raises(HipError):
            hy4_expert_gemm_q4k_i8(planes_p, da, xs, wp, te, tr, tc, None, out, rows, N, K, plan["tiles"] + 1, 3,
                                   runtime=runtime, library=library)
    finally:
        from hipengine.core.memory import free

        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)


@pytest.mark.parametrize('rows', [1, 5])
def test_hy4_decode_q4_routes(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_decode_q4

    rt, allocations = get_hip_runtime(), []
    rng = np.random.default_rng(419)
    k, n = 1536, 37
    raw, w = _q4_k_pack(rng, 7, n, k)
    ids = np.array([6, 2, 0, 2, 4], np.int64)
    x = rng.standard_normal((rows, k // 32, 32), dtype=np.float32)
    x[:, 0] = 0
    d = np.abs(x).max(axis=-1, keepdims=True) / np.float32(127)
    q = np.rint(x * np.divide(1, d, out=np.zeros_like(d), where=d != 0)).clip(-127, 127)
    ref = (w[ids] @ (q.astype(np.float64) * d).reshape(rows, k, 1)).squeeze(-1)
    try:
        def put(a): return _upload(a, rt, allocations)
        out = put(np.full((len(ids), n), np.nan, np.float32))
        scratch = _alloc((rows, k // 32, 9), np.int32, rt, allocations)
        hy4_decode_q4(put(x), put(ids), put(raw), out, rows, len(ids), 7, k, n, scratch=scratch, runtime=rt)
        got = _download(out, ref.shape, np.float32, rt)
        error = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        print(rows, error, np.max(np.abs(got - ref)))
        assert np.isfinite(got).all() and error <= 1e-5
        from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_swiglu

        other, _ = _q4_k_pack(rng, 7, n, k)
        up = put(np.full_like(got, np.nan))
        xp, ip, gate_w, up_w = map(put, (x, ids, raw, other))
        hy4_decode_q4(xp, ip, up_w, up, rows, len(ids), 7, k, n, scratch=scratch, runtime=rt)
        for limit in (0., 1.25):
            expected, fused = put(np.full_like(got, np.nan)), put(np.full_like(got, np.nan))
            hy4_swiglu(out, up, expected, got.size, limit, runtime=rt)
            hy4_decode_q4(xp, ip, gate_w, fused, rows, len(ids), 7, k, n, scratch=scratch,
                          up=up_w, limit=limit, runtime=rt)
            result = _download(fused, got.shape, np.float32, rt)
            assert np.isfinite(result).all()
            np.testing.assert_array_equal(result, _download(expected, got.shape, np.float32, rt))
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('k', [64, 192, 1024, 1536, 3072, 8192, 13824, 16384])
def test_hy4_decode_panel_q8(k):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_decode_panel_q8, hy4_pack_dense_panel
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    rng = np.random.default_rng(k)
    n = 48
    x = rng.standard_normal((k // 16, 16), dtype=np.float32)
    x[0] = 0
    x[1] *= 32
    raw = _q8_0_pack(rng.standard_normal((n, k), dtype=np.float32))
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0).astype(np.float64)
    d = np.abs(x).max(axis=1, keepdims=True) / np.float32(127)
    q = np.rint(x * np.divide(1, d, out=np.zeros_like(d), where=d != 0)).clip(-127, 127)
    ref = weights @ (q.astype(np.float64) * d).ravel()
    rt, allocations = get_hip_runtime(), []
    try:
        packed = _alloc(raw.shape, np.uint8, rt, allocations)
        hy4_pack_dense_panel(_upload(raw, rt, allocations), packed, n, k, runtime=rt)
        blocks = raw.view(np.uint8).reshape(n // 16, 16, k // 32, 34)
        panels = _download(packed, (n // 16, 16 * (k // 32) * 34), np.uint8, rt)
        codes = blocks[..., 2:].reshape(n // 16, 16, k // 32, 2, 16).transpose(0, 2, 3, 1, 4)
        np.testing.assert_array_equal(panels[:, :16 * k], codes.reshape(n // 16, -1))
        np.testing.assert_array_equal(panels[:, 16 * k:], blocks[..., :2].transpose(0, 2, 1, 3).reshape(n // 16, -1))
        scratch = _alloc((k // 16, 5), np.int32, rt, allocations)
        out = _upload(np.full(n + 1, np.nan, np.float32), rt, allocations)
        hy4_decode_panel_q8(_upload(x, rt, allocations), packed, scratch, out, n, k, runtime=rt)
        got = _download(out, (n + 1,), np.float32, rt)
        assert np.isnan(got[-1]) and np.isfinite(got[:-1]).all()
        error = np.linalg.norm(got[:-1] - ref) / np.linalg.norm(ref)
        print(k, 'relative L2', error, 'max abs', np.max(np.abs(got[:-1] - ref)))
        assert error <= 1e-5
        # Split the same three panels into unequal projections, with independent output guards.
        left = _upload(np.full(17, np.nan, np.float32), rt, allocations)
        right = _upload(np.full(33, np.nan, np.float32), rt, allocations)
        hy4_decode_panel_q8(_upload(x, rt, allocations), packed, scratch, left, 16, k,
                            pair=(packed + raw.nbytes // 3, right, 32), runtime=rt)
        for ptr, expected in ((left, got[:16]), (right, got[16:48])):
            result = _download(ptr, (len(expected) + 1,), np.float32, rt)
            assert np.isnan(result[-1])
            np.testing.assert_array_equal(result[:-1], expected)
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('rows', range(2, 9))
def test_hy4_decode_panel_rows_equal_single_rows(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        hy4_decode_panel_q8, hy4_decode_panel_q8_rows, hy4_pack_dense_panel,
    )
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    rng = np.random.default_rng(rows)
    rt, allocations = get_hip_runtime(), []
    try:
        for n, m, k in ((48, 32, 192), (32, 0, 1536), (16, 48, 3072)):
            x = rng.standard_normal((rows, k), dtype=np.float32)
            x[0, :16], x[-1, 16:32] = 0, 1e3
            raw = _q8_0_pack(rng.standard_normal((n + m, k), dtype=np.float32))
            packed = _alloc(raw.shape, np.uint8, rt, allocations)
            hy4_pack_dense_panel(_upload(raw, rt, allocations), packed, n + m, k, runtime=rt)
            scratch = _alloc((rows, k // 16, 5), np.int32, rt, allocations)
            xp = _upload(x, rt, allocations)
            one = _alloc((rows, n + m), np.float32, rt, allocations)
            for r in range(rows):
                hy4_decode_panel_q8(xp + r * k * 4, packed, scratch, one + r * (n + m) * 4, n + m, k, runtime=rt)
            left, right = (_upload(np.full(rows * w + 1, np.nan, np.float32), rt, allocations) for w in (n, m))
            pair = (packed + raw.nbytes // (n + m) * n, right, m) if m else None
            hy4_decode_panel_q8_rows(xp, packed, scratch, left, rows, n, k, pair=pair, runtime=rt)
            want = _download(one, (rows, n + m), np.float32, rt)
            for ptr, w, part in ((left, n, want[:, :n]), (right, m, want[:, n:])):
                got = _download(ptr, (rows * w + 1,), np.float32, rt)
                assert np.isnan(got[-1])
                np.testing.assert_array_equal(got[:-1].reshape(rows, w), part)
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('rows', range(1, 9))
def test_hy4_decode_heads_equal_one_head_at_a_time(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        hy4_decode_heads_q8_rows, hy4_decode_panel_q8, hy4_pack_dense_panel,
    )
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    rng = np.random.default_rng(rows)
    rt, allocations = get_hip_runtime(), []
    try:
        for heads, n, k in ((3, 32, 192), (5, 16, 512)):
            x = rng.standard_normal((rows, heads, k), dtype=np.float32)
            raw = _q8_0_pack(rng.standard_normal((heads * n, k), dtype=np.float32))
            packed = _alloc(raw.shape, np.uint8, rt, allocations)
            hy4_pack_dense_panel(_upload(raw, rt, allocations), packed, heads * n, k, runtime=rt)
            scratch = _alloc((rows * heads, k // 16, 5), np.int32, rt, allocations)
            xp, one = _upload(x, rt, allocations), _alloc((rows, heads, n), np.float32, rt, allocations)
            for r in range(rows):
                for h in range(heads):
                    at = r * heads + h
                    hy4_decode_panel_q8(xp + at * k * 4, packed + raw.nbytes // heads * h, scratch, one + at * n * 4,
                                        n, k, runtime=rt)
            out = _upload(np.full(rows * heads * n + 1, np.nan, np.float32), rt, allocations)
            hy4_decode_heads_q8_rows(xp, packed, scratch, out, rows, heads, k, n, runtime=rt)
            got = _download(out, (rows * heads * n + 1,), np.float32, rt)
            assert np.isnan(got[-1])
            np.testing.assert_array_equal(got[:-1].reshape(rows, heads, n), _download(one, (rows, heads, n), np.float32, rt))
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('live', [1, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129, 512, 4096])
def test_hy4_single_plane_q8(live):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        hy4_dense_panel_q8_single, hy4_expert_stage_i8, hy4_pack_dense_panel,
    )
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    rows, n, k = (live + 31) // 32 * 32, 48, 3072 if live == 512 else 192
    rng = np.random.default_rng(327 + live)
    x = rng.standard_normal((rows, k), dtype=np.float32)
    x[0, :32] = 0
    raw = _q8_0_pack(rng.standard_normal((n, k), dtype=np.float32))
    blocks = x[:live].reshape(live, -1, 32)
    d = np.abs(blocks).max(axis=2, keepdims=True) / np.float32(127)
    inv = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
    q = np.rint(blocks * inv).clip(-127, 127)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0).astype(np.float64)
    ref = (q.astype(np.float64) * d).reshape(live, k) @ weights.T
    rt, allocations = get_hip_runtime(), []
    try:
        def put(a): return _upload(a, rt, allocations)
        def alloc(shape, dtype): return _alloc(shape, dtype, rt, allocations)
        packed = alloc(raw.shape, np.uint8)
        hy4_pack_dense_panel(put(raw), packed, n, k, runtime=rt)
        planes = alloc((rows, k), np.int8)
        da, xs = [alloc((rows, k // 32), np.float32) for _ in range(2)]
        mask = put((np.arange(rows) < live).astype(np.int32))
        hy4_expert_stage_i8(put(x), None, mask, planes, da, xs, rows, k, 1, runtime=rt)
        starts = np.arange(0, rows, 16, dtype=np.int32)
        out = put(np.full((rows, n), np.nan, np.float32))
        hy4_dense_panel_q8_single(planes, da, packed, put(np.zeros_like(starts)), put(starts),
                                  put(np.clip(live - starts, 0, 16)), None, out, rows, n, k,
                                  len(starts), 1, runtime=rt)
        got = _download(out, (rows, n), np.float32, rt)
        assert np.isfinite(got[:live]).all() and np.isnan(got[live:]).all()
        delta = got[:live] - ref
        rel = np.linalg.norm(delta) / np.linalg.norm(ref)
        print(live, 'relative L2', rel, 'max abs', np.max(np.abs(delta)))
        assert rel <= 1e-5
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


# The last shape is over the 32 MB limit and runs as launches of 256 and 32 rows.
@pytest.mark.parametrize('rows,n,k,force_sliced', [(64, 48, 192, False), (64, 48, 2112, True),
                                                   (288, 16384, 3072, False)])
def test_gpu_hy4_dense_panel_preserves_q8_projection_bits(rows, n, k, force_sliced):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        build_hy4_expert_i8, hy4_dense_panel_q8_i8, hy4_expert_gemm_q8_i8,
        hy4_expert_stage_i8, hy4_pack_dense_panel,
    )
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    # k = 2112 exercises a short final K slice after 2048 inputs.
    rng = np.random.default_rng(29410)
    x = rng.standard_normal((rows, k), dtype=np.float32)
    raw = _q8_0_pack(rng.standard_normal((n, k), dtype=np.float32))
    expected = x.astype(np.float64) @ dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0).astype(np.float64).T
    rt = get_hip_runtime()
    opts = dict(runtime=rt, library=build_hy4_expert_i8())
    allocations = []
    try:
        def put(a): return _upload(a, rt, allocations)
        def alloc(shape, dtype): return _alloc(shape, dtype, rt, allocations)
        wp, bp = put(raw), alloc(raw.shape, np.uint8)
        hy4_pack_dense_panel(wp, bp, n, k, **opts)
        planes = alloc((3, rows, k), np.int8)
        da = alloc((rows, k // 32, 3), np.float32)
        xs = alloc((rows, k // 32), np.float32)
        hy4_expert_stage_i8(put(x), None, put(np.ones(rows, np.int32)), planes, da, xs, rows, k, 3, **opts)
        tiles = rows // 16
        plan = (put(np.zeros(tiles, np.int32)), put(np.arange(tiles, dtype=np.int32) * 16),
                put(np.full(tiles, 16, np.int32)), None)
        outputs = []
        for weight, project in ((wp, hy4_expert_gemm_q8_i8), (bp, hy4_dense_panel_q8_i8)):
            out = put(np.full((rows, n), np.nan, np.float32))
            if force_sliced and project is hy4_dense_panel_q8_i8:
                # Exercise the native entry on a small fixture, independent of dispatch policy.
                import ctypes
                from hipengine.core.ctypes_cache import signed_kernel_fn
                from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import _GEMM_Q8_ARGS

                fn = signed_kernel_fn(opts['library'], 'hipengine_hy4_dense_panel_q8_i8_sliced',
                                      _GEMM_Q8_ARGS, ctypes.c_int)
                rt.check(fn(planes, da, weight, *plan, out, rows, n, k, tiles, 3, 0))
            else:
                project(planes, da, weight, *plan, out, rows, n, k, tiles, 3, **opts)
            rt.stream_synchronize(0)
            outputs.append(_download(out, (rows, n), np.float32, rt))
        assert np.isfinite(outputs).all()
        np.testing.assert_array_equal(outputs[0].view(np.uint32), outputs[1].view(np.uint32))
        assert np.abs(outputs[1] - expected).max() <= 3e-6 * np.abs(expected).max()
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('k', [192, 2112])
def test_gpu_hy4_shared_scale_dense_projection(k):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        build_hy4_expert_i8, hy4_dense_panel_q8_i8, hy4_expert_stage_i8, hy4_pack_dense_panel,
    )
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    rows, n = 32, 48
    rng = np.random.default_rng(8165)
    x = rng.standard_normal((rows, k), dtype=np.float32)
    # One block with a scale of exactly one: exercise both signs of each carry.
    digits = [0, -128, 127, 128, -129, 32767, 32768, -32769, 127 * 65536, -127 * 65536]
    x[0, :32] = np.resize(digits, 32)
    mask = np.ones(rows, np.int32)
    mask[3] = 0
    raw = _q8_0_pack(rng.standard_normal((n, k), dtype=np.float32))
    ref = (x.astype(np.float64) * mask[:, None]) @ dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0).astype(np.float64).T
    rt = get_hip_runtime()
    opts = dict(runtime=rt, library=build_hy4_expert_i8())
    allocations = []
    try:
        def put(a): return _upload(a, rt, allocations)
        def alloc(shape, dtype): return _alloc(shape, dtype, rt, allocations)
        packed = alloc(raw.shape, np.uint8)
        hy4_pack_dense_panel(put(raw), packed, n, k, **opts)
        planes = alloc((3, k // 32, rows, 32), np.int8)
        scales = alloc((rows, k // 32), np.float32)
        hy4_expert_stage_i8(put(x), None, put(mask), planes, scales, None, rows, k, 3, shared_scale=True, **opts)
        rt.stream_synchronize(0)
        b = _download(planes, (3, k // 32, rows, 32), np.int8, rt).astype(np.int32)
        np.testing.assert_array_equal(b[0, 0, 0] + 256 * b[1, 0, 0] + 65536 * b[2, 0, 0], x[0, :32])
        assert not b[:, :, 3].any()
        out = put(np.full((rows, n), np.nan, np.float32))
        args = (planes, scales, packed, put(np.zeros(2, 'i')), put(np.array([0, 16], 'i')),
                put(np.full(2, 16, 'i')), None, out, rows, n, k, 2, 3)
        if k > 2048:
            # Exercise a partial final slice without allocating a model-sized fixture.
            import ctypes
            from hipengine.core.ctypes_cache import signed_kernel_fn
            from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import _GEMM_Q8_ARGS
            fn = signed_kernel_fn(opts['library'], 'hipengine_hy4_dense_panel_q8_shared_scale_sliced',
                                  _GEMM_Q8_ARGS, ctypes.c_int)
            rt.check(fn(*args, 0))
        else:
            hy4_dense_panel_q8_i8(*args, shared_scale=True, **opts)
        rt.stream_synchronize(0)
        y = _download(out, (rows, n), np.float32, rt)
        assert np.isfinite(y).all() and not y[3].any()
        assert (np.abs(y - ref).max(axis=1) <= 3e-6 * np.abs(ref).max(axis=1)).all()
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=rt)


@pytest.mark.parametrize('tokens', [1, 7, 15, 16, 17, 31, 32, 33, 37, 512, 4096])
@pytest.mark.parametrize("k,n", [(192, 48), (512, 16)])
def test_gpu_hy4_expert_i8_per_head_q8_projection_matches_the_dequantized_reference(k, n, tokens):
    """Expert = head: token-major [tokens, heads, k] input, raw Q8_0 [heads][n][k] weights."""
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        build_hy4_expert_i8, hy4_expert_gemm_q8_i8, hy4_expert_stage_i8,
        hy4_head_panel_q8_i8, hy4_pack_dense_panel,
    )
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from hipengine.runtime.hy4_expert_plan import TILE, expert_tile_plan
    from tests.test_gpu_qwen4exp_gr_iu8 import _q8_0_pack

    heads = 9 if tokens == 37 else 3
    rng = np.random.default_rng(20261126 + k)
    weights = rng.standard_normal((heads * n, k)).astype(np.float32)
    raw = _q8_0_pack(weights)
    ref = dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0).astype(np.float64).reshape(heads, n, k)
    src = rng.standard_normal((tokens, heads, k)).astype(np.float32)
    expected = np.stack([src[:, h].astype(np.float64) @ ref[h].T for h in range(heads)], axis=1)  # [tokens, heads, n]
    plan = expert_tile_plan(np.broadcast_to(np.arange(heads, dtype=np.int64), (tokens, heads)))
    if tokens == 37:
        assert plan["tiles"] == 28 and plan["tile_cnt"].tolist()[:3] == [16, 16, 5]
    col = (np.repeat(plan["tile_expert"], TILE) * k).astype(np.int32)

    runtime = get_hip_runtime()
    library = build_hy4_expert_i8()
    allocations: list = []
    try:
        rows, tiles = plan["rows"], plan["tiles"]
        sp = _upload(src, runtime, allocations)
        wp = _upload(raw, runtime, allocations)
        maps = {key: _upload(plan[key], runtime, allocations)
                for key in ("tile_expert", "tile_row0", "tile_cnt", "row_route", "row_src", "rowmask")}
        cm = _upload(col, runtime, allocations)
        planes_p = _alloc((3, rows, k), np.int8, runtime, allocations)
        da = _alloc((rows, k // 32, 3), np.float32, runtime, allocations)
        xs = _alloc((rows, k // 32), np.float32, runtime, allocations)
        out = _alloc((tokens * heads, n), np.float32, runtime, allocations)
        hy4_expert_stage_i8(sp, maps["row_src"], maps["rowmask"], planes_p, da, xs, rows, k, 3, col_map=cm,
                            pitch=heads * k, runtime=runtime, library=library)
        hy4_expert_gemm_q8_i8(planes_p, da, wp, maps["tile_expert"], maps["tile_row0"], maps["tile_cnt"],
                              maps["row_route"], out, rows, n, k, tiles, 3, runtime=runtime, library=library)
        runtime.stream_synchronize(0)
        got = _download(out, (tokens * heads, n), np.float32, runtime)
        packed = _alloc(raw.shape, np.uint8, runtime, allocations)
        packed_out = _upload(np.full((tokens * heads, n), np.nan, np.float32), runtime, allocations)
        hy4_pack_dense_panel(wp, packed, heads * n, k, runtime=runtime, library=library)
        hy4_head_panel_q8_i8(planes_p, da, packed, maps['tile_expert'], maps['tile_row0'], maps['tile_cnt'],
                             maps['row_route'], packed_out, rows, n, k, tiles, 3, runtime=runtime, library=library)
        runtime.stream_synchronize(0)
        got_packed = _download(packed_out, got.shape, np.float32, runtime)
        np.testing.assert_array_equal(got_packed.view(np.uint32), got.view(np.uint32))
        scale = np.abs(expected).max()
        assert np.isfinite(got).all()
        rel = np.abs(got - expected.reshape(tokens * heads, n)).max() / scale
        assert rel <= 3e-6, rel

        blocks = src.reshape(tokens, heads, -1, 32)
        d = np.abs(blocks).max(axis=-1, keepdims=True) / np.float32(127)
        inv = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
        quant = np.rint(blocks * inv).clip(-127, 127).astype(np.float64) * d
        expected = np.stack([quant[:, h].reshape(tokens, k) @ ref[h].T for h in range(heads)], axis=1)
        hy4_expert_stage_i8(sp, maps['row_src'], maps['rowmask'], planes_p, da, xs, rows, k, 1,
                            col_map=cm, pitch=heads * k, runtime=runtime, library=library)
        single = _upload(np.full(got.shape, np.nan, np.float32), runtime, allocations)
        hy4_head_panel_q8_i8(planes_p, da, packed, maps['tile_expert'], maps['tile_row0'], maps['tile_cnt'],
                             maps['row_route'], single, rows, n, k, tiles, 1, runtime=runtime, library=library)
        result = _download(single, got.shape, np.float32, runtime)
        assert np.isfinite(result).all()
        delta = result - expected.reshape(got.shape)
        error = np.linalg.norm(delta) / np.linalg.norm(expected)
        print(tokens, k, 'relative L2', error, 'max abs', np.max(np.abs(delta)))
        assert error <= 1e-5
    finally:
        from hipengine.core.memory import free

        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)


MODEL = Path(os.environ.get("HIPENGINE_HY4_MODEL", "/nonexistent"))
PROMPT = ("Planning a release: list the steps, name the risks for each step, and say what you would check "
          "before shipping. Keep the answer short and concrete.\n\n")


@pytest.mark.skipif(not MODEL.exists(), reason="set HIPENGINE_HY4_MODEL to the first Hy4 GGUF shard")
@pytest.mark.parametrize('profile', ['strict', 'production'])
def test_gpu_hy4_expert_i8_per_head_path_matches_the_scalar_kernel_across_layers(profile):
    """Key and value projections alternate within a layer and their plans are cached after
    the first layer; every call must still stage with its own projection's offsets."""
    from hipengine import LLM
    from hipengine.core.runtime import MemcpyKind
    from hipengine.runtime.hy4_device import Hy4DeviceSession

    tokens = 48
    llm = LLM(MODEL, backend="hip_gfx1151", max_sequence_length=64, max_active_requests=1,
              execution_profile=profile)
    try:
        llm.prepare()
        generator = llm._get_text_generator()
        # Production takes FP16 products first; these kernels are what it falls back to without them.
        generator.weights._dense_fp16 = generator.weights._fused_attention = None
        cfg = generator.model.config
        prompt = tuple(generator.tokenize(PROMPT * 3))[:tokens]
        assert len(prompt) == tokens
        original = Hy4DeviceSession._heads_grouped
        checked = []

        def comparing(self, ptr, src, dst, count, heads, k, n):
            served = original(self, ptr, src, dst, count, heads, k, n)
            if not served:
                return served
            runtime = self.runtime
            scratch = self._buf["eg"]  # idle outside the mixture section
            assert self._bytes["eg"] >= count * heads * n * 4
            if profile == 'production':
                # Independently quantize the token-major source, not the kernel's
                # staged rows: stale column maps must still fail this comparison.
                assert ptr in self.w._head_panels and self.w._head_panel_planes == 1
                blocks = _download(src, (count, heads, k // 32, 32), np.float32, runtime)
                scale = np.abs(blocks).max(axis=-1, keepdims=True) / np.float32(127)
                inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
                quantized = np.rint(blocks * inv).clip(-127, 127) * scale
                assert self._bytes['eu'] >= quantized.nbytes
                src = self._buf['eu']
                runtime.memcpy(src, quantized.ctypes.data, quantized.nbytes, MemcpyKind.HOST_TO_DEVICE)
            self.w._head_fourrows(src, ptr, scratch, count, heads, k, n, runtime=runtime,
                                  library=self._library(self.w._device[original_name[0]][2]))
            runtime.stream_synchronize(0)
            got = np.empty(count * heads * n, np.float32)
            want = np.empty(count * heads * n, np.float32)
            runtime.memcpy(got.ctypes.data, dst, got.nbytes, MemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(want.ctypes.data, scratch, want.nbytes, MemcpyKind.DEVICE_TO_HOST)
            checked.append((original_name[0], k, float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))))
            return served

        original_name = [""]
        original_heads = Hy4DeviceSession._heads

        def naming(self, name, src, dst, count, heads, k, n):
            original_name[0] = name
            return original_heads(self, name, src, dst, count, heads, k, n)

        Hy4DeviceSession._heads_grouped = comparing
        Hy4DeviceSession._heads = naming
        try:
            session = Hy4DeviceSession(cfg, generator.weights, generator.engram, 64, prompt_length=tokens)
            try:
                session.prefill_chunk(prompt, logits=False)
            finally:
                session.close()
        finally:
            Hy4DeviceSession._heads_grouped = original
            Hy4DeviceSession._heads = original_heads
        widths = sorted({k for _, k, _ in checked})
        assert len(checked) >= 8 and widths == sorted({cfg.kv_rank, cfg.qk - cfg.rope})
        worst = max(rel for _, _, rel in checked)
        assert worst <= 1e-5, checked
    finally:
        llm.close()
