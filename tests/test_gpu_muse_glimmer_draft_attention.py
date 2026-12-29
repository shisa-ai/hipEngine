"""GPU tier: the DFlash non-causal WMMA draft window attention matches the
non-causal scalar reference (cosine + argmax), across window boundaries.

The drafter attends its block rows over a sliding window of context plus the
whole block bidirectionally (mask key > position - window, no causal upper
bound). The WMMA block-flash is a production route (online softmax), so it is
compared to the scalar Gemma4 block kernel run with window=0 and an explicit
non-causal keep mask (the true reference), not bit-exact. Requires ROCm.
"""
from __future__ import annotations

import ctypes
from contextlib import ExitStack

import numpy as np
import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP = True
except OSError:
    _HIP = False

pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm runtime not available")


def _bf16(x: np.ndarray) -> np.ndarray:
    from hipengine.loading.materialize import float_array_to_bf16_bits
    return float_array_to_bf16_bits(np.ascontiguousarray(x, dtype=np.float32))


def _to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("tokens,context,window", [
    (5, 4096, 2048),     # window filled (long-context regime)
    (5, 100, 2048),      # context shorter than window
    (8, 3000, 2048),     # larger block, window filled
    (2, 2048, 2048),     # minimal block at the window edge
    (5, 4096, 0),        # no window (attend whole prefix & block)
])
def test_draft_flash_matches_noncausal_scalar(tokens, context, window):
    from hipengine.core.memory import malloc, free, copy_host_array_to_device, copy_device_to_host
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1100.gemma4.gemma4_attention import gemma4_attention_prefill_bf16
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_draft_attention import (
        muse_glimmer_draft_flash_attention,
    )

    rt = get_hip_runtime()
    n_q, n_kv, d = 32, 8, 128
    position_offset = context
    keys = position_offset + tokens
    key_start = max(0, position_offset - window + 1) if window > 0 else 0
    span = keys - key_start
    row_offset = position_offset - key_start
    rng = np.random.default_rng(0)
    q = _bf16(rng.standard_normal(tokens * n_q * d) * 0.3)
    k = _bf16(rng.standard_normal(span * n_kv * d) * 0.3)
    v = _bf16(rng.standard_normal(span * n_kv * d) * 0.3)
    qpos = np.arange(position_offset, keys)[:, None]
    kpos = np.arange(key_start, keys)[None, :]
    mask = np.ascontiguousarray((kpos > qpos - window).astype(np.uint8) if window > 0
                                else np.ones((tokens, span), dtype=np.uint8))
    scale = d ** -0.5

    qb = malloc(q.nbytes, runtime=rt); kb = malloc(k.nbytes, runtime=rt)
    vb = malloc(v.nbytes, runtime=rt); mb = malloc(mask.nbytes, runtime=rt)
    ref_b = malloc(tokens * n_q * d * 2, runtime=rt); got_b = malloc(tokens * n_q * d * 2, runtime=rt)
    try:
        copy_host_array_to_device(qb, q, runtime=rt)
        copy_host_array_to_device(kb, k, runtime=rt)
        copy_host_array_to_device(vb, v, runtime=rt)
        copy_host_array_to_device(mb, mask, runtime=rt)
        # Reference: scalar block kernel, window=0 (no causal trim) + explicit mask.
        gemma4_attention_prefill_bf16(
            qb.ptr, kb.ptr, vb.ptr, mb.ptr, ref_b.ptr, tokens=tokens,
            num_heads=n_q, num_kv_heads=n_kv, head_dim=d, scale=scale, keys=span,
            window=0, row_offset=row_offset, runtime=rt)
        muse_glimmer_draft_flash_attention(
            qb.ptr, kb.ptr, vb.ptr, got_b.ptr, n_q_heads=n_q, n_kv_heads=n_kv,
            keys=span, tokens=tokens, window=window, scale=scale, runtime=rt)
        rt.device_synchronize()
        ref = np.empty(tokens * n_q * d, dtype=np.uint16)
        got = np.empty_like(ref)
        copy_device_to_host(ref.ctypes.data, ref_b, runtime=rt)
        copy_device_to_host(got.ctypes.data, got_b, runtime=rt)
    finally:
        for b in (qb, kb, vb, mb, ref_b, got_b):
            free(b, runtime=rt)

    rf = _to_f32(ref).reshape(tokens, n_q, d)
    gf = _to_f32(got).reshape(tokens, n_q, d)
    assert np.isfinite(gf).all()
    cos = float(np.sum(rf * gf) / (np.linalg.norm(rf) * np.linalg.norm(gf)))
    assert cos >= 0.999, f"cosine {cos} < 0.999"
    # Argmax over the head dim must agree (the draft proposes by argmax).
    assert np.array_equal(np.argmax(rf, axis=-1), np.argmax(gf, axis=-1))


@pytest.mark.parametrize('tokens,keys,window,heads,kv_heads', [
    (1, 15, 0, 1, 1), (7, 16, 3, 8, 2), (15, 17, 0, 16, 1),
    (3, 31, 1, 4, 1), (4, 32, 16, 8, 2), (5, 33, 7, 4, 1),
    (16, 127, 0, 32, 8), (16, 128, 0, 32, 8), (16, 129, 0, 32, 8),
    (16, 528, 2048, 32, 8), (16, 2063, 2048, 32, 8),
    (17, 2064, 49, 8, 2), (33, 131, 1, 4, 1),
    (17, 33, 16, 6, 2), (33, 65, 17, 8, 2), (4096, 4096, 64, 1, 1),
])
def test_draft_flash_window_and_partial_tiles(tokens, keys, window, heads, kv_heads):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_draft_attention import (
        muse_glimmer_draft_flash_attention,
    )

    rng = np.random.default_rng(387 * tokens + keys)
    q, k, v = [_bf16(rng.standard_normal((n, h, 128)))
               for n, h in ((tokens, heads), (keys, kv_heads), (keys, kv_heads))]
    scale = 128 ** -0.5
    with ExitStack() as stack:
        def upload(x):
            b = malloc(x.nbytes)
            stack.callback(free, b)
            copy_host_array_to_device(b, x)
            return b.ptr

        out = malloc(q.nbytes)
        stack.callback(free, out)
        inputs = tuple(map(upload, (q, k, v)))
        # Cap splits with a partial-sized workspace and guard its high end.
        # A partial tile holds four tokens even on a ragged last tile.
        splits = 3 if tokens == 17 else 32
        size = ((tokens + 3) // 4) * kv_heads * 16 * 130 * 4 * splits if heads == 4 * kv_heads else 64
        scratch = malloc(size + 64)
        stack.callback(free, scratch)
        workspace = DeviceBuffer(scratch.ptr, size)
        guard = DeviceBuffer(scratch.ptr + size, 64)
        results = []
        for poison in (0xffff, 0):
            get_hip_runtime().memset(scratch.ptr, poison & 255, scratch.nbytes)
            bits = np.full_like(q, poison)
            copy_host_array_to_device(out, bits)
            muse_glimmer_draft_flash_attention(*inputs, out.ptr, n_q_heads=heads, n_kv_heads=kv_heads,
                                              keys=keys, tokens=tokens, window=window, scale=scale,
                                              partials=workspace)
            copy_device_to_host(bits.ctypes.data, out)
            canary = np.empty(32, dtype=np.uint16)
            copy_device_to_host(canary.ctypes.data, guard)
            np.testing.assert_array_equal(canary, poison)
            results.append(bits)
    np.testing.assert_array_equal(*results)
    got = _to_f32(results[0])
    q, k, v = (_to_f32(x).astype(np.float64) for x in (q, k, v))
    ref = np.empty_like(q)
    # The lower bound moves by row; later draft tokens remain visible.
    for h in range(heads):
        kv = h // (heads // kv_heads)
        for first in range(0, tokens, 64):
            rows = slice(first, first + 64)
            scores = q[rows, h] @ k[:, kv].T * scale
            if window:
                pos = keys - tokens + first + np.arange(len(scores))
                scores[np.arange(keys) <= pos[:, None] - window] = -np.inf
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            ref[rows, h] = (p / p.sum(axis=1, keepdims=True)) @ v[:, kv]
    delta = got - ref
    error = np.linalg.norm(delta) / np.linalg.norm(ref)
    print(tokens, keys, window, heads, 'rel_l2', error, 'max_abs', np.abs(delta).max())
    assert np.isfinite(got).all() and error <= 8e-3


@pytest.mark.parametrize('capacity_delta,split', [(-1, False), (0, True), (1, True), (16384, True)])
def test_draft_flash_splits_only_when_two_whole_partials_fit(capacity_delta, split):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, free, malloc
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_draft_attention import (
        muse_glimmer_draft_flash_attention,
    )

    # Two tiles for five queries with four heads each; the tail has to
    # reserve a full tile. Probe the first byte above the usable range.
    stride = 2 * 16 * 130 * 4
    capacity = 2 * stride + capacity_delta
    rt = get_hip_runtime()
    with ExitStack() as stack:
        def buffer(n, poison=0):
            buf = malloc(n)
            stack.callback(free, buf)
            rt.memset(buf.ptr, poison, n)
            return buf

        q, k, v = buffer(5 * 4 * 128 * 2), buffer(257 * 128 * 2), buffer(257 * 128 * 2)
        out = buffer(q.nbytes, 0xff)
        scratch = buffer(4 * stride, 0xff)
        muse_glimmer_draft_flash_attention(
            q.ptr, k.ptr, v.ptr, out.ptr, n_q_heads=4, n_kv_heads=1, keys=257,
            tokens=5, window=0, scale=128 ** -0.5, partials=DeviceBuffer(scratch.ptr, capacity),
        )
        data = np.empty(scratch.nbytes, dtype=np.uint8)
        copy_device_to_host(data.ctypes.data, scratch)
        assert bool(np.any(data != 0xff)) is split
        assert np.all(data[capacity:] == 0xff)
        result = np.empty(out.nbytes, dtype=np.uint8)
        copy_device_to_host(result.ctypes.data, out)
        assert not np.any(result)
