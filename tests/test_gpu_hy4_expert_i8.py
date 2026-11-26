"""Grouped expert projection on Q4_K with exact int8 weights (gfx1151).

The int8 WMMA kernels are checked against a float reference built with the
repo's Q4_K dequantizer on synthetic experts with uneven route counts, an
odd tile count and both output mappings (identity and scatter to route order).
"""

from __future__ import annotations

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
