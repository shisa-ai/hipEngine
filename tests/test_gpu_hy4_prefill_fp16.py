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
    (0, 60, 512, 100), (40, 60, 512, 100)])
@pytest.mark.parametrize("sharp", [1., 12.])
def test_fused_attention_matches_float64(pos0, tokens, window, ring, sharp):
    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_attention, fused_scratch_bytes

    rng, heads, end = np.random.default_rng(pos0 + tokens), 4, pos0 + tokens
    query = rng.standard_normal((tokens, heads, 576), np.float32) * np.float32(sharp)
    keys = rng.standard_normal((end, 576), np.float32)
    sinks, scale = rng.standard_normal(heads, np.float32) * np.float32(sharp), 1 / 16
    held = np.full((ring or end, 576), np.nan, np.float32)  # Rows that no query sees must not matter.
    first = max(0, pos0 - window + 1) if window else 0
    held[np.arange(first, end) % len(held)] = keys[first:]
    with closing(Device()) as d:
        out = d.alloc(tokens * heads * 512 * 4)
        scratch = d.alloc(fused_scratch_bytes(tokens, heads, (window or end) + tokens))
        fused_attention(d.put(query), d.put(held), d.put(sinks), out, scratch, tokens, heads, pos0, window, ring, scale)
        got = d.get(out, (tokens, heads, 512))
    want = attention(query, keys, sinks, pos0, window, scale)
    # What FP16 inputs alone cost in float64. Weights below 6e-8 vanish, so a row that is all sink counts absolutely.
    half = attention(query.astype(np.float16), keys.astype(np.float16), sinks, pos0, window, scale)
    size = np.linalg.norm(want, axis=-1) + 1e-3
    error, ideal = (np.linalg.norm(x - want, axis=-1) / size for x in (got, half))
    assert np.isfinite(got).all()
    assert error.max() < 1.5 * ideal.max() + 3e-4 and np.sqrt((error ** 2).mean()) < 1.2 * np.sqrt((ideal ** 2).mean()) + 1e-4


@pytest.mark.parametrize("rows, heads, n, k", [
    (1, 1, 128, 64), (129, 1, 1536, 3072), (300, 1, 48, 1536), (512, 1, 3072, 256), (200, 3, 512, 192), (130, 2, 256, 512)])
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
