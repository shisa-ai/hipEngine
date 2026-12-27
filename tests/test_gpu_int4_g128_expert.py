"""INT4 group-128 expert kernels against float64."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.quant.int4_g128 import dequantize_expert, pack_expert, quantize_nibbles
from hipengine.runtime.hy4_expert_plan import expert_tile_plan
from tests._rocm_guard import hip_runtime_available
from tests.test_gpu_hy4_expert_i8 import _alloc, _download, _upload

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")
GUARD = np.float32(-97013.5)


def experts(rng, e, n, k):
    q = rng.integers(-8, 8, (e, n, k))
    q[:, :, ::k - 1] = -8  # The value without a positive counterpart.
    scale = (rng.uniform(1e-3, 3e-2, (e, n, k // 128)).astype("f4").view("u4") >> 16).astype("<u2")
    raw = np.stack([pack_expert(quantize_nibbles(a), s) for a, s in zip(q, scale)])
    return raw, np.stack([dequantize_expert(r, n, k) for r in raw]).astype("f8")


def silu_product(g, u, limit):
    g = np.minimum(g, limit)
    return g / (1 + np.exp(-g)) * np.clip(u, -limit, limit)


def rel_l2(y, ref):
    assert np.isfinite(y).all()
    return np.linalg.norm(y.astype("f8") - ref) / np.linalg.norm(ref)


class Device:
    def __enter__(self):
        from hipengine.core.hip import get_hip_runtime
        from hipengine.kernels.hip_gfx1151.int4_g128_expert import build_int4_g128_expert

        self.rt, self.owned = get_hip_runtime(), []
        self.opts = dict(runtime=self.rt, library=build_int4_g128_expert())
        return self

    def __exit__(self, *_):
        from hipengine.core.memory import free

        for a in reversed(self.owned):
            free(a, runtime=self.rt)

    def up(self, a):
        return _upload(a, self.rt, self.owned)

    def alloc(self, shape, dtype):
        return _alloc(shape, dtype, self.rt, self.owned)

    def output(self, rows, n):
        return self.up(np.full((rows + 2, n), GUARD, np.float32))

    def read(self, p, rows, n):
        self.rt.stream_synchronize(0)
        y = _download(p, (rows + 2, n), np.float32, self.rt)
        assert (y[[0, -1]] == GUARD).all()
        return y[1:-1]


# Single rows, one tile +-1, paired tiles +-1, a full chunk, and 4,096 routes.
@pytest.mark.parametrize("live", [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 512, 4096])
def test_grouped_projections(live):
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import (
        int4_g128_gate_up, int4_g128_gather, int4_g128_gemm, int4_g128_stage,
    )

    rng = np.random.default_rng(live)
    n, k, e, limit = 39, 1536 if live == 512 else 512, 3, 2.0
    gate_raw, gate = experts(rng, e, n, k)
    up_raw, up = experts(rng, e, n, k)
    ids = rng.integers(0, e, (live, 1))
    plan = expert_tile_plan(ids)
    rows, count, valid = plan["rows"], len(plan["units"]), plan["rowmask"].astype(bool)
    x = rng.standard_normal((live, k), dtype=np.float32)
    x[2::5] *= 1e-20
    x[3::7] = 0
    # Outliers stress the shared scale. Only the linear output is checked on them:
    # near the clamp, SwiGLU multiplies a relative error by its large partner.
    spiky = x.copy()
    spiky[1::4, ::17] *= 300
    ref_s = np.stack([gate[i] @ v.astype("f8") for i, v in zip(ids[:, 0], spiky)])
    ref_g = np.stack([gate[i] @ v.astype("f8") for i, v in zip(ids[:, 0], x)])
    ref_u = np.stack([up[i] @ v.astype("f8") for i, v in zip(ids[:, 0], x)])
    with Device() as d:
        gp, upp = d.up(gate_raw), d.up(up_raw)
        src, mask, te, units, tc, route = (d.up(plan[f]) for f in (
            "row_src", "rowmask", "tile_expert", "units", "tile_cnt", "row_route"))
        parts, scale = d.alloc((rows, k), np.float16), d.alloc((rows, k // 256), np.float32)
        out = d.output(live, n)
        for source, ref in ((spiky, ref_s), (x, ref_g)):
            int4_g128_stage(d.up(source[plan["row_src"]]), mask, parts, scale, rows, k, **d.opts)
            int4_g128_gemm(parts, scale, gp, te, units, tc, route, out + n * 4, rows, n, k, count, **d.opts)
            assert rel_l2(d.read(out, live, n), ref) <= 2e-3
        tokens, tokens_scale = d.alloc((live, k + 64), np.float16), d.alloc((live, k // 256), np.float32)
        int4_g128_stage(d.up(x), 0, tokens, tokens_scale, live, k, by_row=True, **d.opts)
        int4_g128_gather(tokens, tokens_scale, src, parts, scale, live, rows, k, **d.opts)
        results = []
        for rows_of, scales_of, pick in ((parts, scale, {}), (tokens, tokens_scale, dict(row_src=src, tokens=live))):
            fused = d.output(rows, n)
            int4_g128_gate_up(rows_of, scales_of, gp, upp, te, units, tc, fused + n * 4, rows, n, k, count, limit, **pick, **d.opts)
            results.append(d.read(fused, rows, n))
        y = results[0]
        np.testing.assert_array_equal(y, results[1])
        assert (y[~valid] == GUARD).all()
        ref = silu_product(ref_g, ref_u, limit)[plan["row_route"][valid]]
        assert rel_l2(y[valid], ref) <= 2e-3


def test_packed_experts_match_float64():
    """Gate and up into packed FP16, the down projection into FP16, and its weighted sum."""
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import (
        int4_g128_gate_up, int4_g128_gemm, int4_g128_stage, int4_g128_weighted_sum,
    )

    rng, tokens, routes, n, e, limit = np.random.default_rng(5), 70, 4, 512, 6, 10.0
    (gate_raw, gate), (up_raw, up), (down_raw, down) = (experts(rng, e, n, n) for _ in range(3))
    ids = np.stack([rng.choice(e, routes, replace=False) for _ in range(tokens)])
    plan, x = expert_tile_plan(ids), rng.standard_normal((tokens, n), dtype=np.float32)
    weights, rows, count = rng.random((tokens, routes), dtype=np.float32), plan["rows"], len(plan["units"])
    want = np.zeros((tokens, n))
    for t in range(tokens):
        for r, i in enumerate(ids[t]):
            v = x[t].astype("f8")
            want[t] += weights[t, r] * (down[i] @ silu_product(gate[i] @ v, up[i] @ v, limit))
    with Device() as d:
        src, te, units, tc, route = (d.up(plan[f]) for f in ("row_src", "tile_expert", "units", "tile_cnt", "row_route"))
        parts, packed = d.alloc((tokens, n + 64), np.float16), d.alloc((rows, n), np.float16)
        scale, scales = d.alloc((tokens, n // 256), np.float32), d.alloc((rows, n // 256), np.float32)
        half, out = d.alloc((tokens * routes, n), np.float16), d.output(tokens, n)
        int4_g128_stage(d.up(x), 0, parts, scale, tokens, n, by_row=True, **d.opts)
        int4_g128_gate_up(parts, scale, d.up(gate_raw), d.up(up_raw), te, units, tc, packed, rows, n, n, count, limit,
                          row_src=src, tokens=tokens, packed_scale=scales, **d.opts)
        int4_g128_gemm(packed, scales, d.up(down_raw), te, units, tc, route, half, rows, n, n, count, half=True, **d.opts)
        int4_g128_weighted_sum(half, d.up(weights), out + n * 4, tokens, routes, n, **d.opts)
        assert rel_l2(d.read(out, tokens, n), want) <= 3e-3


@pytest.mark.parametrize("rows,routes", [(1, 1), (1, 16), (7, 7), (16, 16), (33, 33), (5, 80), (31, 496), (4096, 4096)])
@pytest.mark.parametrize("dot4", [False, True])
def test_selected_projections(rows, routes, dot4):
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import int4_g128_selected

    rng = np.random.default_rng(rows * 100 + routes)
    n, k, e, limit = 39, 512 if rows > 100 else 1536, 5, 2.0
    gate_raw, gate = experts(rng, e, n, k)
    up_raw, up = experts(rng, e, n, k)
    ids = rng.integers(0, e, routes)
    x = rng.standard_normal((rows, k), dtype=np.float32)
    x[1::3, 32:64] = 0
    x[::2, ::31] *= 40
    exact = x.astype("f8")
    if dot4:  # The declared activation quantization, applied to the reference.
        blocks = x.reshape(-1, 32)
        step = np.abs(blocks).max(1, keepdims=True) / np.float32(127)
        inv = np.divide(np.float32(1), step, out=np.zeros_like(step), where=step > 0)
        exact = (np.rint(blocks * inv).astype("f8") * step.astype("f8")).reshape(rows, k)
    src = np.repeat(np.arange(rows), routes // rows)
    ref_g = np.stack([gate[i] @ exact[r] for i, r in zip(ids, src)])
    ref_u = np.stack([up[i] @ exact[r] for i, r in zip(ids, src)])
    with Device() as d:
        xp, gp, upp, ip = d.up(x), d.up(gate_raw), d.up(up_raw), d.up(ids.astype(np.int64))
        scratch = d.alloc((rows * k * 9 // 8,), np.uint8) if dot4 else 0
        out = d.output(routes, n)
        int4_g128_selected(xp, ip, gp, out + n * 4, rows, routes, e, k, n, scratch=scratch, **d.opts)
        assert rel_l2(d.read(out, routes, n), ref_g) <= 1e-5
        int4_g128_selected(xp, ip, gp, out + n * 4, rows, routes, e, k, n, scratch=scratch, up=upp, limit=limit, **d.opts)
        assert rel_l2(d.read(out, routes, n), silu_product(ref_g, ref_u, limit)) <= 1e-5


@pytest.mark.parametrize("tokens", range(1, 9))
def test_shared_rows_equal_separate_rows(tokens):
    """Sharing an expert's weight reads between tokens changes no output bit."""
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import int4_g128_selected, int4_g128_selected_shared

    rng = np.random.default_rng(tokens)
    n, k, e, top = 39, 1536, 9, 5
    gate, up = (experts(rng, e, n, k)[0] for _ in range(2))
    down = experts(rng, e, 23, k)[0]
    ids = np.stack([rng.choice(e, top, replace=False) for _ in range(tokens)])
    if tokens > 1:
        ids[:, 0] = 4  # One expert that every token uses.
        ids[:, 1:] = np.stack([rng.choice(np.delete(np.arange(e), 4), top - 1, replace=False) for _ in range(tokens)])
    x, act = (rng.standard_normal((rows, k), dtype=np.float32) for rows in (tokens, tokens * top))
    routes = tokens * top
    with Device() as d:
        ip, scratch = d.up(ids.astype(np.int64)), d.alloc((routes * k * 9 // 8,), np.uint8)
        members = d.alloc((routes, 9), np.int32)
        for source, rows, width, w, extra in ((x, tokens, n, gate, {"up": d.up(up), "limit": 2.}), (act, routes, 23, down, {})):
            xp, wp = d.up(source), d.up(w)
            one, many = d.output(routes, width), d.output(routes, width)
            args = rows, routes, e, k, width
            int4_g128_selected(xp, ip, wp, one + width * 4, *args, scratch=scratch, **extra, **d.opts)
            int4_g128_selected_shared(xp, ip, wp, many + width * 4, *args, tokens=tokens, scratch=scratch,
                                      members=members, **extra, **d.opts)
            np.testing.assert_array_equal(d.read(many, routes, width), d.read(one, routes, width))


def test_invalid_geometry_is_rejected_before_launch():
    from hipengine.core.hip import HipError
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import int4_g128_gemm, int4_g128_selected, int4_g128_stage

    with Device() as d:
        p = d.alloc((64,), np.float32)
        with pytest.raises(HipError):
            int4_g128_stage(p, 0, p, p, 16, 128, **d.opts)
        with pytest.raises(HipError):
            int4_g128_gemm(p, p, p, p, p, p, 0, p, 8, 32, 256, 1, **d.opts)
        with pytest.raises(HipError):
            int4_g128_selected(p, p, p, p, 3, 16, 4, 512, 32, **d.opts)
