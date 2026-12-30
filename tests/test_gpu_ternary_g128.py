"""Ternary GGUF products and the staged rotation against float64."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.quant.gguf import dequantize_gguf_data, quant_layout
from hipengine.quant.gguf_ternary import rotate_input
from tests._rocm_guard import hip_runtime_available
from tests.test_gpu_hy4_expert_i8 import _alloc, _download, _upload

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")
GUARD = np.float32(-97013.5)
T3_2, U9_2, U27_1 = 67, 73, 66


class Device:
    def __enter__(self):
        from hipengine.core.hip import get_hip_runtime
        from hipengine.kernels.hip_gfx1151 import ternary_g128

        self.rt, self.owned = get_hip_runtime(), []
        self.k, self.opts = ternary_g128, dict(runtime=self.rt, library=ternary_g128.build_ternary_g128())
        return self

    def __exit__(self, *_):
        from hipengine.core.memory import free

        for a in reversed(self.owned):
            free(a, runtime=self.rt)

    def up(self, a):
        return _upload(np.ascontiguousarray(a), self.rt, self.owned)

    def read(self, p, shape, dtype=np.float32):
        self.rt.stream_synchronize(0)
        return _download(p, shape, dtype, self.rt)

    def stage(self, x, signs, block):
        rows, k = x.shape
        out = _alloc((rows, self.k.staged_bytes(k)), np.uint8, self.rt, self.owned)
        self.k.ternary_stage(self.up(x.astype("f4")), None if signs is None else self.up(signs.astype("i1")), out,
                             rows, k, block, **self.opts)
        return out


def matrices(rng, kind, count, n, k):
    layout = quant_layout(kind)
    raw = rng.integers(0, 256, (count, n, k // layout.block_size, layout.type_size), dtype=np.uint8)
    if kind == U27_1:
        raw[..., :2] = np.frombuffer(rng.uniform(1e-3, 1e-1, raw.shape[:-1]).astype("<f2").tobytes(),
                                     np.uint8).reshape(*raw.shape[:-1], 2)
    else:  # Neighbouring grid scales, as in real rows, and one empty group.
        groups = layout.block_size // 128
        raw[..., :groups] = rng.integers(150, 200, (*raw.shape[:-1], groups))
        raw[0, 0, 0, 0] = 0
    raw = raw.reshape(count, n, -1)
    return raw, dequantize_gguf_data(raw, kind).astype("f8")


@pytest.mark.parametrize("block,k", [(512, 1536), (512, 5632), (1024, 7168), (1024, 22528)])
@pytest.mark.parametrize("rotated", [True, False])
def test_stage(block, k, rotated):
    rng = np.random.default_rng(k)
    x = rng.standard_normal((3, k)).astype("f4") * np.float32([[1], [1e-4], [300]])
    x[1, block:2 * block] = 0
    signs = rng.choice([-1, 1], k)
    with Device() as d:
        raw = d.read(d.stage(x, signs if rotated else None, block), (3, d.k.staged_bytes(k)), np.uint8)
    q = raw[:, :k].view("i1").astype("i4")
    scale = np.ascontiguousarray(raw[:, k:k + k // 32]).view("<f4")
    sums = np.ascontiguousarray(raw[:, k + k // 32:]).view("<i4")
    assert np.array_equal(sums, q.reshape(3, -1, 32).sum(-1))
    ref = rotate_input(x.astype("f8"), signs, block) if rotated else x.astype("f8")
    groups = ref.reshape(3, -1, 128)
    peak = abs(groups).max(-1)
    np.testing.assert_allclose(scale * 127, peak, rtol=3e-5, atol=1e-30)
    error = abs(q.reshape(3, -1, 128) * scale[..., None] - groups).max(-1)
    assert (error <= peak / 127 * 0.51).all()


@pytest.mark.parametrize("kind,n,k,block", [
    (T3_2, 300, 1536, 512), (T3_2, 129, 7168, 1024), (U9_2, 300, 1536, 512), (U9_2, 129, 7168, 1024),
    (T3_2, 5, 2560, 512), (U9_2, 33, 2560, 512), (U27_1, 130, 5632, 512), (U27_1, 5, 2560, 512)])
def test_product(kind, n, k, block):
    rng = np.random.default_rng(n + k)
    raw, dense = matrices(rng, kind, 3, n, k)
    x = rng.standard_normal((4, k)).astype("f4")
    signs = rng.choice([-1, 1], k)
    row_scale = rng.uniform(0.5, 2, (3, n)).astype("f4")
    ids = np.int32([2, -1, 0, 1])
    with Device() as d:
        w, s, i = d.up(raw), d.up(row_scale), d.up(ids)
        staged = d.stage(x, signs, block)
        q = d.read(staged, (4, d.k.staged_bytes(k)), np.uint8)
        # Exact products of the staged values isolate the kernel from activation rounding.
        exact = (q[:, :k].view("i1").reshape(4, -1, 128) *
                 np.ascontiguousarray(q[:, k:k + k // 32]).view("<f4")[..., None].astype("f8")).reshape(4, k)
        full = rotate_input(x.astype("f8"), signs, block)
        for per_job in (True, False):
            out = d.up(np.full((5, n), GUARD))
            d.k.ternary_product(kind, staged, w, out, n, k, row_scale=s, ids=i, jobs=4,
                                jobs_per_x=1 if per_job else 4, **d.opts)
            y = d.read(out, (5, n))
            assert (y[[1, 4]] == GUARD).all()
            for j in (0, 2, 3):
                m = dense[ids[j]] * row_scale[ids[j], :, None]
                src = j if per_job else 0
                terms = abs(m) @ abs(exact[src])
                assert (abs(y[j] - m @ exact[src]) <= 2e-6 * terms + 1e-30).all()
                ref = m @ full[src]
                if n >= 100:  # int8 activations cost 0.65%; a few rows are too small a sample.
                    assert np.linalg.norm(y[j] - ref) <= 9e-3 * np.linalg.norm(ref)


@pytest.mark.parametrize("kind,n,k,block", [(T3_2, 200, 1536, 512), (T3_2, 70, 7168, 1024), (U9_2, 70, 1536, 512),
                                           (U9_2, 33, 7168, 1024)])
@pytest.mark.parametrize("ids", [[2, 0, 2, 1, 2, 2, 0, 2, 3, 2], [1, 1], [0], [0, 2, 3, 1] * 9])
def test_jobs_that_share_a_matrix_give_the_same_bits(kind, n, k, block, ids):
    """One to nine uses of a matrix, one matrix that this tier does not hold."""
    rng = np.random.default_rng(n + len(ids))
    raw, _dense = matrices(rng, kind, 3, n, k)
    jobs = len(ids)
    with Device() as d:
        job_ids = d.up(np.int32(ids))
        options = dict(row_scale=d.up(rng.uniform(0.5, 2, (3, n)).astype("f4")), ids=job_ids,
                       id_map=d.up(np.int32([1, 0, 2, -1])), jobs=jobs, **d.opts)
        staged, w = d.stage(rng.standard_normal((jobs, k)), rng.choice([-1, 1], k), block), d.up(raw)
        groups, weight = d.up(np.full((jobs, 4), 7, np.int32)), d.up(rng.uniform(1, 2, jobs).astype("f4"))
        d.k.ternary_share_jobs(job_ids, groups, jobs, **d.opts)
        table = d.read(groups, (jobs * 4,), np.int32)
        runs = [*table[:2 * jobs].reshape(-1, 2).tolist(), *table[2 * jobs:2 * jobs + jobs // 3 * 4].reshape(-1, 4).tolist()]
        assert sorted(job for run in runs for job in run if job >= 0) == list(range(jobs))
        assert all(len({ids[job] for job in run if job >= 0}) <= 1 for run in runs)
        assert (table[2 * jobs + jobs // 3 * 4:] == 7).all()
        for mode in (dict(job_weight=weight), dict(clamp=16., jobs_per_x=2)):
            apart, shared = (d.up(np.full((jobs + 1, n), GUARD)) for _ in range(2))
            d.k.ternary_product(kind, staged, w, apart, n, k, **mode, **options)
            d.k.ternary_product(kind, staged, w, shared, n, k, groups=groups, **mode, **options)
            np.testing.assert_array_equal(d.read(shared, (jobs + 1, n), np.uint32), d.read(apart, (jobs + 1, n), np.uint32))


def test_a_plain_product_needs_no_ids_or_row_scale():
    rng = np.random.default_rng(1)
    raw, dense = matrices(rng, U27_1, 1, 200, 5632)
    x = rng.standard_normal((1, 5632)).astype("f4")
    with Device() as d:
        out = d.up(np.full((2, 200), GUARD))
        d.k.ternary_product(U27_1, d.stage(x, None, 512), d.up(raw), out, 200, 5632, **d.opts)
        y = d.read(out, (2, 200))
    ref = dense[0] @ x[0]
    assert (y[1] == GUARD).all() and np.linalg.norm(y[0] - ref) <= 9e-3 * np.linalg.norm(ref)


def test_routed_output_modes():
    """Tier maps, job weights, the activation, and BF16 input and output."""
    rng = np.random.default_rng(8)
    n, k = 200, 1536
    raw, dense = matrices(rng, T3_2, 3, n, k)
    x = (rng.standard_normal((2, k)).astype("<f4").view("<u4") >> 16).astype("<u2")
    values = (x.astype("<u4") << 16).view("<f4").astype("f8")
    ids, id_map, weight = np.int32([4, 0, 2, 1]), np.int32([1, -1, 2, -1, 0]), np.float32([0.5, 2, 1, 3])
    with Device() as d:
        staged = _alloc((2, d.k.staged_bytes(k)), np.uint8, d.rt, d.owned)
        d.k.ternary_stage(d.up(x), 0, staged, 2, k, 512, bf16=True, **d.opts)
        common = dict(ids=d.up(ids), id_map=d.up(id_map), jobs=4, jobs_per_x=2, **d.opts)
        w, relu, half = d.up(raw), d.up(np.full((4, n), GUARD)), d.up(np.full((4, n), 7, "<u2"))
        d.k.ternary_product(T3_2, staged, w, relu, n, k, clamp=16., **common)
        d.k.ternary_product(T3_2, staged, w, half, n, k, job_weight=d.up(weight), bf16_out=True, **common)
        relu, half = d.read(relu, (4, n)), d.read(half, (4, n), np.uint16)
    assert (relu[3] == GUARD).all() and (half[3] == 7).all()
    for j in range(3):
        y = dense[id_map[ids[j]]] @ values[j // 2]
        ref = np.maximum(16 * np.tanh(y / 16), 0) ** 2
        assert np.linalg.norm(relu[j] - ref) <= 2e-2 * np.linalg.norm(ref)
        got = (half[j].astype("<u4") << 16).view("<f4")
        assert np.linalg.norm(got - y * weight[j]) <= 1e-2 * np.linalg.norm(y * weight[j])


def staged_values(d, staged, rows, k):
    q = d.read(staged, (rows, d.k.staged_bytes(k)), np.uint8)
    scale = np.ascontiguousarray(q[:, k:k + k // 32]).view("<f4")
    return (q[:, :k].view("i1").reshape(rows, -1, 128) * scale[..., None].astype("f8")).reshape(rows, k)


@pytest.mark.parametrize("kind,n,k,block,rows", [
    (U27_1, 130, 5632, 512, 300), (U27_1, 64, 7168, 1024, 256), (U27_1, 33, 2560, 512, 1), (T3_2, 96, 1536, 512, 65),
    (U9_2, 96, 1536, 512, 257)])
def test_dense_panel(kind, n, k, block, rows):
    rng = np.random.default_rng(rows)
    raw, dense = matrices(rng, kind, 1, n, k)
    with Device() as d:
        staged = d.stage(rng.standard_normal((rows, k)), rng.choice([-1, 1], k), block)
        exact = staged_values(d, staged, rows, k)
        out = d.up(np.full((rows + 1, n), GUARD))
        d.k.ternary_dense_panel(kind, staged, d.up(raw), out, rows, n, k, **d.opts)
        y = d.read(out, (rows + 1, n))
    assert (y[rows] == GUARD).all()
    assert (abs(y[:rows] - exact @ dense[0].T) <= 2e-6 * (abs(exact) @ abs(dense[0]).T) + 1e-30).all()


@pytest.mark.parametrize("kind,n,k,block", [
    (U27_1, 130, 5632, 512), (U27_1, 5, 2560, 512), (T3_2, 33, 1536, 512), (U9_2, 129, 7168, 1024)])
@pytest.mark.parametrize("rows", range(2, 9))
def test_dense_rows(kind, n, k, block, rows):
    rng = np.random.default_rng(rows)
    raw, dense = matrices(rng, kind, 1, n, k)
    with Device() as d:
        staged = d.stage(rng.standard_normal((8, k)), rng.choice([-1, 1], k), block)
        exact = staged_values(d, staged, rows, k)
        out = d.up(np.full((rows + 1, n), GUARD))
        d.k.ternary_dense_rows(kind, staged, d.up(raw), out, rows, n, k, **d.opts)
        y = d.read(out, (rows + 1, n))
        for bad in (1, 9):
            with pytest.raises(Exception):
                d.k.ternary_dense_rows(kind, staged, d.up(raw), out, bad, n, k, **d.opts)
    assert (y[rows] == GUARD).all()
    assert (abs(y[:rows] - exact @ dense[0].T) <= 2e-6 * (abs(exact) @ abs(dense[0]).T) + 1e-30).all()


@pytest.mark.parametrize("rows", [1, 128, 300])
@pytest.mark.parametrize("kind,n,k,block", [(U27_1, 256, 2560, 512), (T3_2, 128, 1536, 512), (U9_2, 128, 7168, 1024)])
def test_expanded_bf16_product(kind, n, k, block, rows):
    from hipengine.kernels.hip_gfx1151.nemochonk_expand import nemochonk_bf16_tile_product_packed

    rng = np.random.default_rng(rows + k)
    raw, dense = matrices(rng, kind, 1, n, k)
    x = (rng.standard_normal((rows, k)).astype("<f4").view("<u4") >> 16).astype("<u2")
    signs = rng.choice([-1, 1], k).astype("i1")
    with Device() as d:
        panels = _alloc((-(-rows // 256) * 256, k), np.uint16, d.rt, d.owned)
        weights, out = _alloc((n, k), np.uint16, d.rt, d.owned), d.up(np.full((rows + 1, n), 7, "<u2"))
        d.k.ternary_rotate_panel(d.up(x), d.up(signs), panels, rows, k, block, **d.opts)
        d.k.ternary_expand_panel(kind, d.up(raw), weights, n, k, **d.opts)
        nemochonk_bf16_tile_product_packed(panels, weights, out, rows, k, n, rows_tile=128, runtime=d.rt)
        y = d.read(out, (rows + 1, n), np.uint16)
    assert (y[rows] == 7).all()
    y = (y[:rows].astype("<u4") << 16).view("<f4").astype("f8")
    ref = rotate_input((x.astype("<u4") << 16).view("<f4").astype("f8"), signs, block) @ dense[0].T
    assert np.linalg.norm(y - ref) <= 4e-3 * np.linalg.norm(ref)


@pytest.mark.parametrize("kind,n,k,block", [(T3_2, 650, 1536, 512), (U9_2, 64, 7168, 1024)])
def test_routed_panel(kind, n, k, block):
    """Tiles of every group size, an expert of the other tier, and unused tile slots."""
    rng = np.random.default_rng(k)
    raw, dense = matrices(rng, kind, 3, n, k)
    counts, experts = [64, 5, 9, 32, 33, 8, 128, 65, 17], [4, 4, 0, 2, 1, 3, 0, 1, 4]
    id_map = np.int32([1, 0, 0, -1, 2])
    starts, pairs = np.cumsum([0] + counts[:-1]), sum(counts)
    sources, x_row, out_row = 20, rng.integers(0, 20, pairs), rng.permutation(pairs)
    weight, row_scale = rng.uniform(0.1, 1, pairs).astype("f4"), rng.uniform(0.5, 2, (3, n)).astype("f4")
    with Device() as d:
        staged = d.stage(rng.standard_normal((sources, k)), rng.choice([-1, 1], k), block)
        exact = staged_values(d, staged, sources, k)
        table = [d.up(np.int32(list(v) + [0, 1])) for v in (experts, starts, counts)] + [d.up(np.int32([len(counts)]))]
        out, relu = d.up(np.full((pairs + 1, n), GUARD)), d.up(np.full((pairs, n), GUARD))
        common = dict(tiles=table, max_tiles=len(counts) + 2, row_scale=d.up(row_scale), id_map=d.up(id_map),
                      x_row=d.up(x_row.astype("i4")), out_row=d.up(out_row.astype("i4")), **d.opts)
        w = d.up(raw)
        d.k.ternary_routed_panel(kind, staged, w, out, n, k, row_weight=d.up(weight), **common)
        d.k.ternary_routed_panel(kind, staged, w, relu, n, k, clamp=16., **common)
        out, relu = d.read(out, (pairs + 1, n)), d.read(relu, (pairs, n))
    assert (out[pairs] == GUARD).all()
    for expert, start, count in zip(experts, starts, counts):
        rows = np.arange(start, start + count)
        got, active = out[out_row[rows]], relu[out_row[rows]]
        if id_map[expert] < 0:
            assert (got == GUARD).all() and (active == GUARD).all()
            continue
        m = dense[id_map[expert]] * row_scale[id_map[expert], :, None]
        x = exact[x_row[rows]]
        assert (abs(got - (x @ m.T) * weight[rows, None]) <= 2e-6 * (abs(x) @ abs(m).T) + 1e-30).all()
        ref = np.maximum(16 * np.tanh((x @ m.T) / 16), 0) ** 2
        np.testing.assert_allclose(active, ref, rtol=1e-4, atol=1e-4 * ref.max())


def test_bad_shapes_are_refused():
    with Device() as d:
        p = d.up(np.zeros(4096, "f4"))
        for kind, k in ((T3_2, 1280), (U9_2, 384), (U27_1, 100), (12, 512)):
            with pytest.raises(Exception, match="(?i)invalid"):
                d.k.ternary_product(kind, p, p, p, 4, k, **d.opts)
        with pytest.raises(Exception, match="(?i)invalid"):
            d.k.ternary_stage(p, 0, p, 1, 768, 512, **d.opts)


def test_products_are_registered_per_format():
    import hipengine.kernels.hip_gfx1151  # noqa: F401
    from hipengine.kernels.hip_gfx1151 import ternary_g128
    from hipengine.kernels.registry import resolve

    for kind, quant in ternary_g128.QUANT_NAMES.items():
        for variant, launch in ternary_g128.VARIANTS.items():
            kernel = resolve(backend="hip_gfx1151", layer="linear", quant=quant, variant=variant)
            assert (kernel.func, kernel.args) == (launch, (kind,))
