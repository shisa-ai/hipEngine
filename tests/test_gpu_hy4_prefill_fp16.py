"""One-pass attention and FP16 dense products of Hy4 prefill against float64 on gfx1151."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


class Device:
    def __init__(self):
        from hipengine.core.hip import get_hip_runtime

        self.runtime, self.live = get_hip_runtime(), []

    def alloc(self, nbytes):
        self.live.append(self.runtime.malloc(nbytes))
        return self.live[-1]

    def put(self, array):
        from hipengine.core.hip import MemcpyKind

        array = np.ascontiguousarray(array)
        ptr = self.alloc(array.nbytes)
        self.runtime.memcpy(ptr, array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
        return ptr

    def get(self, ptr, shape):
        from hipengine.core.hip import MemcpyKind

        out = np.empty(shape, np.float32)
        self.runtime.stream_synchronize(0)
        self.runtime.memcpy(out.ctypes.data, ptr, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return out

    def close(self):
        for ptr in self.live:
            self.runtime.free(ptr)


def attention(query, keys, sinks, pos0, window, scale):
    """Float64, with ``keys`` in order of position."""
    out = np.empty((*query.shape[:2], 512))
    for t in range(len(query)):
        pos = pos0 + t
        k = keys[max(0, pos - window + 1) if window else 0:pos + 1].astype(np.float64)
        s = query[t].astype(np.float64) @ k.T * scale
        top = np.maximum(s.max(-1), sinks)
        p = np.exp(s - top[:, None])
        out[t] = p @ k[:, :512] / (p.sum(-1) + np.exp(sinks - top))[:, None]
    return out


@pytest.mark.parametrize("pos0, tokens, window, ring", [
    (0, 1, 0, 0), (0, 200, 0, 0), (0, 512, 512, 1023), (512, 512, 0, 0), (512, 512, 512, 1023), (1500, 70, 0, 0),
    (3 * 512, 512, 512, 1023), (3 * 512, 37, 512, 1023), (7001, 130, 512, 1023), (90, 65, 50, 200),
    (0, 60, 512, 100), (40, 60, 512, 100),
    (0, 1, 0, 0), (4096, 1, 512, 1023), (4096, 9, 512, 1023), (1536, 9, 0, 0)])
@pytest.mark.parametrize("sharp", [1., 12.])
@pytest.mark.parametrize("packed", [False, True])
def test_fused_attention_matches_float64(pos0, tokens, window, ring, sharp, packed):
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_attention, fused_scratch_bytes

    rng, heads, end = np.random.default_rng(pos0 + tokens), 4, pos0 + tokens
    query = rng.standard_normal((tokens, heads, 576), np.float32) * np.float32(sharp)
    keys = rng.standard_normal((end, 576), np.float32)
    sinks, scale = rng.standard_normal(heads, np.float32) * np.float32(sharp), 1 / 16
    held = np.full((ring or end, 576), np.nan, np.float32)  # Rows that no query sees must not matter.
    first = max(0, pos0 - window + 1) if window else 0
    held[np.arange(first, end) % len(held)] = keys[first:]
    with closing(Device()) as d:
        pitch, source = (tokens + 63) // 64 * 64, query
        if packed:  # [head][16 values][row]; rows that pad the last tile must not matter.
            source = np.full((heads, 36, pitch, 16), np.nan, np.float16)
            source[:, :, :tokens] = query.reshape(tokens, heads, 36, 16).transpose(1, 2, 0, 3)
        out = d.alloc(pitch * heads * 512 * 4)
        scratch = d.alloc(fused_scratch_bytes(tokens, heads, (window or end) + tokens))
        fused_attention(d.put(source), d.put(held), d.put(sinks), out, scratch, tokens, heads, pos0, window, ring, scale,
                        packed=packed)
        got = d.get(out, (tokens, heads, 512)) if not packed else unpack(
            d.get(out, (heads * 32 * pitch * 8,)).view(np.float16), heads, tokens).astype(np.float64)
    want = attention(query, keys, sinks, pos0, window, scale)
    # What FP16 inputs alone cost in float64. Weights below 6e-8 vanish, so a row that is all sink counts absolutely.
    half = attention(query.astype(np.float16), keys.astype(np.float16), sinks, pos0, window, scale)
    size = np.linalg.norm(want, axis=-1) + 1e-3
    error, ideal = (np.linalg.norm(x - want, axis=-1) / size for x in (got, half))
    assert np.isfinite(got).all()
    assert error.max() < 1.5 * ideal.max() + 3e-4 and np.sqrt((error ** 2).mean()) < 1.2 * np.sqrt((ideal ** 2).mean()) + 1e-4


@pytest.mark.parametrize("rows, heads, n, k", [
    (1, 1, 128, 64), (129, 1, 1536, 3072), (300, 1, 48, 1536), (512, 1, 3072, 256), (200, 3, 512, 192), (130, 2, 256, 512),
    (300, 1, 3072, 192), (700, 1, 1040, 128), (513, 3, 528, 64), (2, 40, 48, 192)])
def test_dense_fp16_matches_float64(rows, heads, n, k):
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import dense_fp16, dense_scratch_bytes
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_pack_dense_panel

    rng = np.random.default_rng(rows + n)
    blocks = np.zeros((heads * n, k // 32), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    blocks["d"] = rng.uniform(1e-5, 3e-3, blocks.shape)
    blocks["q"] = rng.integers(-128, 128, (*blocks.shape, 32))
    w = (blocks["d"].astype(np.float64)[..., None] * blocks["q"]).reshape(heads, n, k)
    x = rng.standard_normal((rows, heads, k), np.float32) * np.exp(rng.uniform(-9, 9, (rows, 1, 1))).astype(np.float32)
    x[0, 0] = 0
    with closing(Device()) as d:
        packed, out = d.alloc(heads * n * (k // 32) * 34), d.alloc(rows * heads * n * 4)
        hy4_pack_dense_panel(d.put(blocks), packed, heads * n, k)
        dense_fp16(d.put(x), packed, out, d.alloc(dense_scratch_bytes(rows, heads, k)), rows, n, k, heads=heads)
        got = d.get(out, (rows, heads, n))
    want = np.einsum("hnk,rhk->rhn", w, x)
    norm = np.linalg.norm(want, axis=-1)
    error = np.linalg.norm(got - want, axis=-1)[norm > 0] / norm[norm > 0]
    assert not got[0, 0].any() and (error < 1e-3).all()


@pytest.mark.parametrize("packed, weights", [(True, 0), (False, 0), (False, 1), (False, 2)])
def test_a_row_gets_the_same_bits_in_any_batch(packed, weights):
    """Batches choose between kernels by their number of tiles, and a prompt can resume with any number of rows."""
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import FLOATS, PANELS, _kernel
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_pack_dense_panel

    rng, rows, heads, n, k, inputs_apart, pitch = np.random.default_rng(7), 700, 4, 256, 512, 704, 768
    blocks = np.zeros((heads * n, k // 32), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    blocks["d"] = rng.uniform(1e-3, 3e-3, blocks.shape)
    blocks["q"] = rng.integers(-128, 128, (*blocks.shape, 32))
    x = rng.standard_normal((heads, k // 16, inputs_apart, 16), np.float32).astype(np.float16)
    gate = rng.standard_normal((heads, n // 16, pitch, 16), np.float32).astype(np.float16)
    with closing(Device()) as d:
        panels, inputs, gates, spare = d.put(blocks), d.put(x), d.put(gate), d.alloc(heads * n * k * 2)
        if weights == FLOATS:
            panels = d.put((blocks["d"].astype(np.float32)[..., None] * blocks["q"]).reshape(heads * n, k))
        elif weights == PANELS:
            source, panels = panels, d.alloc(blocks.nbytes)
            hy4_pack_dense_panel(source, panels, heads * n, k)

        def run(first, count):
            size = pitch * heads * n * (2 if packed else 4)
            out = d.alloc(size)
            d.runtime.memset(out, 0xFF, size)
            d.runtime.check(_kernel("_gemm", 6, 10)(
                inputs + first * 32, 0, gates + first * 32 if packed else 0, panels, out, spare, count, inputs_apart,
                pitch, heads, n, k, k // 16, n // 16, int(packed), weights, 0))
            if packed:
                return d.get(out, (size // 4,)).view(np.uint16).reshape(heads, n // 16, pitch, 16)[:, :, :count]
            return d.get(out, (pitch, heads, n)).view(np.uint32)[:count].transpose(1, 2, 0)[..., None]

        whole = run(0, rows)
        for first, count in ((0, 1), (3, 9), (512, 31), (512, 33), (100, 140), (512, 188)):
            assert np.array_equal(run(first, count), whole[:, :, first:first + count]), (first, count)


def unpack(blocks, heads, rows):
    """[head][16 values][row] to [rows][heads][values]."""
    return blocks.reshape(heads, -1, (rows + 63) // 64 * 64, 16)[:, :, :rows].transpose(2, 0, 1, 3).reshape(rows, heads, -1)


@pytest.mark.parametrize("rows, pos0, part", [(1, 0, 1), (9, 700, 9), (32, 0, 32), (130, 5, 130), (512, 1024, 512),
                                              (137, 1024, 128), (521, 3, 512)])
def test_packed_attention_chain_matches_float64(rows, pos0, part):
    """Projections, rotary queries, attention and gated values, handed on as FP16 blocks. Attention goes ``part`` by part."""
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_attention, fused_scratch_bytes, rope_queries
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import dense_packed, dense_scratch_bytes, dense_stage, row_pitch
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_pack_dense_panel

    rng, heads, qk, value, hidden, end = np.random.default_rng(rows), 4, 256, 192, 512, pos0 + rows
    pitch = row_pitch(rows)

    def matrix(n, k, size):
        blocks = np.zeros((n, k // 32), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
        blocks["d"] = rng.uniform(.5, 1, blocks.shape) * size / 73 / np.sqrt(k)
        blocks["q"] = rng.integers(-127, 128, (*blocks.shape, 32))
        packed = d.alloc(n * (k // 32) * 34)
        hy4_pack_dense_panel(d.put(blocks), packed, n, k)
        return packed, (blocks["d"].astype(np.float64)[..., None] * blocks["q"]).reshape(n, k)

    with closing(Device()) as d:
        (q_b, wq), (gate, wg) = matrix(heads * qk, hidden, 1.5), matrix(heads * value, hidden, 1.)
        (k_b, wk), (v_b, wv) = matrix(heads * 512, qk - 64, 1.), matrix(heads * value, 512, 1.)
        (last, wo), x = matrix(256, heads * value, 1.), rng.standard_normal((rows, hidden), np.float32)
        angle = np.arange(end)[:, None] * 10000. ** (-np.arange(32) / 32)
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
        keys, sinks = rng.standard_normal((end, 576), np.float32), rng.standard_normal(heads, np.float32)
        stage, scale = d.alloc(dense_scratch_bytes(pitch, 1, hidden)), d.alloc(rows * 4)
        q, query, v, g, out, y = (d.alloc(pitch * heads * n * 2) for n in (qk, 576, 512, value, value, 256))
        dense_stage(d.put(x), stage, scale, rows, hidden)
        dense_packed(stage, scale, q_b, q, rows, heads * qk, hidden)
        dense_packed(stage, scale, gate, g, rows, heads * value, hidden)
        dense_packed(q, 0, k_b, query, rows, 512, qk - 64, heads=heads, steps=qk // 16, out_steps=36)
        cosines, sines, history, sink = (d.put(a) for a in (cos, sin, keys, sinks))
        scratch = d.alloc(fused_scratch_bytes(rows, heads, end))
        for at in range(0, rows, part):
            some = min(part, rows - at)
            rope_queries(q + at * 32, query + at * 32, cosines, sines, some, heads, qk, 64, pos0 + at, pitch=pitch)
            fused_attention(query + at * 32, history, sink, v + at * 32, scratch, some, heads, pos0 + at, 0, 0, 1 / 16,
                            packed=True, pitch=pitch)
        dense_packed(v, 0, v_b, out, rows, value, 512, heads=heads, gate=g)
        dense_packed(out, 0, last, y, rows, 256, heads * value, packed=False)
        got = d.get(y, (rows, 256))
        mid = unpack(d.get(query, (heads * 36 * pitch * 8,)).view(np.float16), heads, rows)
    wide = (x.astype(np.float64) @ wq.T).reshape(rows, heads, qk)
    tail, c, s = wide[..., -64:].reshape(rows, heads, 32, 2), cos[pos0:, None], sin[pos0:, None]
    turned = np.stack((tail[..., 0] * c - tail[..., 1] * s, tail[..., 1] * c + tail[..., 0] * s), -1).reshape(rows, heads, 64)
    latent = np.einsum("hnk,rhk->rhn", wk.reshape(heads, 512, -1), wide[..., :-64])
    want = np.concatenate((latent, turned), -1)
    assert np.linalg.norm(mid - want) < 2e-3 * np.linalg.norm(want)
    values = np.einsum("hnk,rhk->rhn", wv.reshape(heads, value, 512), attention(want, keys, sinks, pos0, 0, 1 / 16))
    gated = values.reshape(rows, -1) / (1 + np.exp(-(x.astype(np.float64) @ wg.T)))
    want = gated @ wo.T
    assert np.isfinite(got).all() and np.linalg.norm(got - want) < 3e-3 * np.linalg.norm(want)


@pytest.mark.parametrize("floats", [True, False])
def test_dense_with_other_weight_layouts_matches_float64(floats):
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import BLOCKS, FLOATS, dense_packed, dense_scratch_bytes, dense_stage, row_pitch

    rng, rows, n, k = np.random.default_rng(1), 150, 176, 256
    w, x = (rng.standard_normal(shape, np.float32) for shape in ((n, k), (rows, k)))
    source = w
    if not floats:
        source = np.zeros((n, k // 32), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
        source["d"], source["q"] = rng.uniform(1e-3, 3e-2, source.shape), rng.integers(-128, 128, (*source.shape, 32))
        w = (source["d"].astype(np.float64)[..., None] * source["q"]).reshape(n, k)
    with closing(Device()) as d:
        stage, scale, out = d.alloc(dense_scratch_bytes(row_pitch(rows), 1, k)), d.alloc(rows * 4), d.alloc(rows * n * 4)
        dense_stage(d.put(x), stage, scale, rows, k)
        dense_packed(stage, scale, d.put(source), out, rows, n, k, packed=False, weights=FLOATS if floats else BLOCKS,
                     spare=d.alloc(n * k * 2) if floats else 0)
        got = d.get(out, (rows, n))
    want = x.astype(np.float64) @ w.T
    assert np.linalg.norm(got - want) < 1e-3 * np.linalg.norm(want)


@pytest.mark.parametrize("pos0, tokens", [(2048, 512), (2049, 70), (7001, 33), (2048, 1), (4096, 9)])
def test_selected_attention_matches_float64(pos0, tokens):
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_selected_attention, selected_scratch_bytes
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import row_pitch

    rng, heads, end, pitch = np.random.default_rng(pos0), 32, pos0 + tokens, row_pitch(tokens)
    query, keys = rng.standard_normal((tokens, heads, 576), np.float32), rng.standard_normal((end, 576), np.float32)
    sinks, stride = rng.standard_normal(heads, np.float32), (end - 1) // 4
    active = np.full((tokens, stride), -1, np.int32)
    for t in range(tokens):
        active[t, :511] = np.sort(rng.choice((pos0 + t) // 4, 511, replace=False))
    packed = np.full((heads, 36, pitch, 16), np.nan, np.float16)
    packed[:, :, :tokens] = query.reshape(tokens, heads, 36, 16).transpose(1, 2, 0, 3)
    with closing(Device()) as d:
        out = d.alloc(heads * 512 * pitch * 2)
        fused_selected_attention(d.put(packed), d.put(keys), d.put(active), d.put(sinks), out,
                                 d.alloc(selected_scratch_bytes(end)), tokens, pos0, stride, 1 / 16)
        got = unpack(d.get(out, (heads * 256 * pitch,)).view(np.float16), heads, tokens)
    want = np.empty(got.shape)
    for t in range(tokens):
        pos = pos0 + t
        seen = np.r_[(active[t, :511, None] * 4 + np.arange(4)).ravel(), pos // 4 * 4:pos + 1]
        want[t] = attention(query[t:t + 1], keys[seen], sinks, len(seen) - 1, 0, 1 / 16)[0]
    error = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    assert np.isfinite(got).all() and error.max() < 3e-3 and np.sqrt((error ** 2).mean()) < 1e-3


@pytest.mark.parametrize("pos0, tokens", [(2560, 512), (2561, 70), (7003, 33)])
def test_a_history_that_grows_piece_by_piece_equals_a_new_one(pos0, tokens):
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_selected_attention, selected_scratch_bytes

    rng, before, end, room = np.random.default_rng(pos0), pos0 - 200, pos0 + tokens, pos0 + tokens + 301
    query = rng.standard_normal((32 * 36 * 512 * 16,), np.float32).astype(np.float16)
    keys, sinks = rng.standard_normal((end, 576), np.float32), rng.standard_normal(32, np.float32)
    active = np.sort(np.stack([rng.choice(before // 4, 511, replace=False) for _ in range(512)])).astype(np.int32)
    with closing(Device()) as d:
        q, a, s, scratch = d.put(query), d.put(active), d.put(sinks), d.alloc(selected_scratch_bytes(room))
        new, grown = d.alloc(32 * 512 * 512 * 2), d.alloc(32 * 512 * 512 * 2)
        run = lambda k, out, tokens, pos0, **part: fused_selected_attention(
            q, k, a, s, out, scratch, tokens, pos0, 511, 1 / 16, pitch=512, **part)
        full = d.put(keys)
        run(full, new, tokens, pos0)
        want = d.get(new, (32 * 256 * 512,)).view(np.uint32)
        d.runtime.memset(scratch, 0xFF, selected_scratch_bytes(room))
        run(full, grown, tokens, pos0, packed=-1, room=room)  # Only the groups that are read; the rest stays NaN.
        sparse = d.get(grown, (32 * 256 * 512,)).view(np.uint32)
        d.runtime.memset(scratch, 0xFF, selected_scratch_bytes(room))
        run(d.put(keys[:pos0]), grown, 200, before, room=room)
        keys[:pos0 // 4 * 4] = np.nan  # Whole groups of the earlier call are not read again.
        run(d.put(keys), grown, tokens, pos0, packed=pos0, room=room)
        got = d.get(grown, (32 * 256 * 512,)).view(np.uint32)
    rows = lambda v: v.view(np.float16).reshape(32, 32, 512, 16)[:, :, :tokens]
    assert np.isfinite(rows(want)).all() and np.array_equal(rows(got), rows(want))
    assert np.array_equal(rows(sparse), rows(want))


@pytest.mark.parametrize("pos0, tokens", [(2048, 512), (2050, 33), (20001, 70), (2048, 1), (4096, 9), (16380, 9), (70003, 5)])
@pytest.mark.parametrize("ties", [0, 40, 1])
def test_index_history_keeps_the_best_groups(pos0, tokens, ties):
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import index_history

    rng, groups = np.random.default_rng(pos0), (pos0 + tokens - 1) // 4
    query, pools = rng.standard_normal((tokens, 16, 128), np.float32), rng.standard_normal((groups, 128), np.float32)
    weights = rng.standard_normal((tokens, 16), np.float32)  # Some scores are negative.
    if ties:  # Of 40 different scores, or of one: more than a selection can collect before it cuts.
        pools = pools[rng.integers(0, ties, groups)]
    with closing(Device()) as d:
        scores, active = d.alloc(tokens * groups * 4), d.alloc(tokens * groups * 4)
        index_history(d.put(query), d.put(weights), d.put(pools), scores, active, d.alloc(256 * (16 * tokens + groups)),
                      tokens, pos0)
        got, kept = d.get(scores, (tokens, groups)), d.get(active, (tokens, groups)).view(np.int32)[:, :511]
    want = (np.maximum(np.einsum("thd,gd->thg", query.astype(np.float64), pools), 0) * weights[..., None]).sum(1)
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
    for t in range(tokens):
        complete = (pos0 + t) // 4
        best = np.lexsort((np.arange(complete), -got[t, :complete].astype(np.float64)))[:511]
        assert np.array_equal(kept[t], np.sort(best))


@pytest.mark.parametrize("ties", [0, 40])
def test_index_history_selects_a_long_history_as_it_does_for_each_part_of_the_tokens(ties):
    """Past 16,384 groups, 128 tokens at a time share one buffer of scores."""
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import index_history

    pos0, tokens = 70001, 300
    rng, groups = np.random.default_rng(3), (pos0 + tokens - 1) // 4
    query, pools = rng.standard_normal((tokens, 16, 128), np.float32), rng.standard_normal((groups, 128), np.float32)
    weights = rng.standard_normal((tokens, 16), np.float32)
    if ties:
        pools = pools[rng.integers(0, ties, groups)]
    with closing(Device()) as d:
        scratch, history = d.alloc(256 * (16 * tokens + groups)), d.put(pools)

        def select(first, last):
            stride = (pos0 + last - 1) // 4
            active = d.alloc((last - first) * stride * 4)
            index_history(d.put(query[first:last]), d.put(weights[first:last]), history,
                          d.alloc((last - first) * stride * 4), active, scratch, last - first, pos0 + first)
            return d.get(active, (last - first, stride)).view(np.int32)[:, :511]

        whole = select(0, tokens)
        for first in range(0, tokens, 50):  # Few enough for a buffer of their own.
            assert np.array_equal(whole[first:first + 50], select(first, first + 50))
