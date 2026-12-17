"""Compare ordered (bit-exact) and chunked one-row lag-table attention with the block kernel."""

import ctypes
from contextlib import closing
from functools import partial

import numpy as np
import pytest

from hipengine.runtime.inkling2_device_attention import Inkling2DeviceAttention


def _device():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend

    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    return get_hip_runtime(), hip_target_arch_for_backend(backend)


def test_packed_prefix_and_fp32_tail_match_rounded_full_cache():
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.kernels.hip_gfx1100.attention import inkling2_target_attention as attn

    rt, arch = _device()
    capacity, prefix = 8263, 8192
    rng = np.random.default_rng(156)
    with closing(Inkling2DeviceAttention(runtime=rt, geometry=[(capacity, 3, 1, 128, 64)], launch=None,
                                          write=None)) as owner:
        def upload(x):
            ptr = owner._allocate(x.nbytes)
            owner._upload(ptr, x, x.dtype)
            return ptr

        def rand(*shape):
            return rng.standard_normal(shape, dtype=np.float32)

        k, v, spans = owner._make_bank(capacity, 1, 128)
        keys, values = rand(capacity, 128), rand(capacity, 128)
        for ptr, x in ((k, keys), (v, values)):
            owner._upload(ptr, x, np.float32)
            x[:prefix] = x[:prefix].astype(np.float16)
        attn.launch_pack_prefix(k, v, prefix * 128, scratch=owner._allocate(prefix * 128 * 2), target_arch=arch)
        row = capacity - 1
        owner._upload(spans.token_positions.ptr, np.arange(capacity), np.int32)
        owner._upload(spans.live_counts.ptr, [capacity, row], np.int32)
        mask = np.arange(capacity) % 7 == 0
        mask[-1] = False
        owner._upload(spans.evict_mask.ptr, mask, np.uint8)
        q = rand(3, 128)
        out = np.empty_like(q)
        dst = owner._allocate(out.nbytes)
        zeros = upload(np.zeros(64 * 16, np.float32))
        keys[-1], values[-1] = rand(128), rand(128)
        attn.launch_decode_table_flash(upload(q), k, v, zeros, zeros, dst, spans, 3, 1, 128, 64,
                                       upload(keys[-1]), upload(values[-1]), 1, gain=zeros, table=zeros,
                                       rel_width=16, partial=owner._allocate(3 * 130 * 130 * 4),
                                       packed_rows=prefix, target_arch=arch)
        rt.memcpy(out.ctypes.data, dst, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        scores = q.astype(float) @ keys[~mask].T / np.sqrt(128)
        weights = np.exp(scores)
        expected = 0.5 * (weights @ values[~mask]) / (weights.sum(axis=1, keepdims=True) + 1)
        np.testing.assert_allclose(out, expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("capacity,nq,nk,dim,extent,rel_width", [
    (7, 4, 2, 67, 15, 5), (33, 24, 8, 128, 33, 16), (64, 3, 3, 128, 32, 1), (5, 6, 2, 16, 9, 32),
    (130, 8, 4, 96, 64, 7), (519, 4, 2, 67, 39, 7), (521, 6, 2, 128, 57, 16),
    (709, 24, 8, 128, 97, 16), (1024, 6, 2, 128, 57, 16), (1025, 6, 2, 128, 57, 16),
    (1217, 3, 1, 128, 113, 16), (1089, 4, 2, 128, 67, 16), (1107, 6, 2, 128, 29, 16)])
def test_one_row_decode_from_the_lag_table_matches_the_block_kernel(capacity, nq, nk, dim, extent, rel_width):
    runtime, arch = _device()
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.core.memory import free, malloc
    from hipengine.kernels.hip_gfx1100.attention import inkling2_target_attention as attn

    rng = np.random.default_rng(196 + capacity)
    n = capacity + 13  # the ring wraps, and the positions cross the bias extent
    query, key, value, sink = (rng.standard_normal((n, *shape), dtype=np.float32) for shape in
                               ((nq, dim), (nk, dim), (nk, dim), (nq,)))
    rel = rng.standard_normal((n, nq, rel_width), dtype=np.float32)
    table = rng.standard_normal((extent, rel_width), dtype=np.float32)
    logits = rng.uniform(-32.0, 32.0, (n, nq * dim)).astype(np.float32)
    owner = dict(runtime=runtime, geometry=[(capacity, nq, nk, dim, extent)],
                 launch=partial(attn.launch_target_attention, target_arch=arch),
                 write=partial(attn.launch_cache_write, target_arch=arch),
                 block_table=partial(attn.launch_attention_block_table_sigmoid, target_arch=arch))
    with (
        closing(Inkling2DeviceAttention(**owner)) as control,
        closing(Inkling2DeviceAttention(
            **owner, decode_table=partial(attn.launch_decode_table_attention, target_arch=arch),
            decode_chunked=partial(attn.launch_decode_table_chunked, target_arch=arch),
            decode_flash=partial(attn.launch_decode_table_flash, target_arch=arch))) as decoded,
    ):
        buffers = [malloc(array.nbytes, runtime=runtime) for array in (query, key, value, rel, sink, logits, table)]
        outs = [malloc(query[0].nbytes, runtime=runtime) for _ in range(2)]
        try:
            for buffer, array in zip(buffers, (query, key, value, rel, sink, logits, table), strict=True):
                runtime.memcpy(buffer.ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            q, k, v, r, s, g, t = (buffer.ptr for buffer in buffers)

            def step(state, i, out):
                def offset(ptr, array):
                    return ptr + i * array[0].nbytes

                state.step_block_resident(0, i, offset(q, query), offset(k, key), offset(v, value), offset(r, rel),
                                          offset(s, sink), offset(g, logits), out, t, rel_width, 1)

            for i in range(n):
                # Rotate the visible slots after wrap. A skipped write must not
                # make an old key visible when its slot reopens.
                if i in (n - 2, n - 1) or (capacity == 1107 and n - 7 <= i < n - 3):
                    if i < n - 3:
                        mask = (np.arange(capacity) % 4 != i - (n - 7)).astype(np.uint8)
                    else:
                        mask = (np.arange(capacity) % 2 if i == n - 2 else np.ones(capacity)).astype(np.uint8)
                    for state in (control, decoded):
                        ptr = state.banks[0][2].evict_mask.ptr
                        runtime.memcpy(ptr, mask.ctypes.data, mask.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                step(control, i, outs[0].ptr)
                step(decoded, i, outs[1].ptr)
                runtime.stream_synchronize(0)
                expected, actual = (np.empty((nq, dim), np.float32) for _ in range(2))
                for out, host in zip(outs, (expected, actual), strict=True):
                    runtime.memcpy(host.ctypes.data, out.ptr, host.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
                if dim == 128 and rel_width == 16 and i in (512, capacity, n - 8 if capacity == 1107 else n - 3):
                    # Independent float64 oracle before and after wrap. Map logical lags
                    # to their original token rows rather than copying the device ring.
                    start = max(0, i + 1 - capacity)
                    lag = np.arange(i - start, -1, -1)
                    for head in range(nq):
                        kv = head // (nq // nk)
                        scores = key[start:i + 1, kv].astype(float) @ query[i, head] / np.sqrt(dim)
                        scores[lag < extent] += table[lag[lag < extent]].astype(float) @ rel[i, head]
                        high = max(scores.max(), sink[i, head])
                        weights = np.exp(scores - high)
                        reference = weights @ value[start:i + 1, kv] / (weights.sum() + np.exp(sink[i, head] - high))
                        gate = logits[i].reshape(nq, dim)[head].astype(float)
                        np.testing.assert_allclose(actual[head], reference / (1 + np.exp(-gate)),
                                                   atol=2e-6, rtol=1e-5)
                if min(i + 1, capacity) >= 513:
                    assert decoded.value_partials
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
                else:
                    assert not decoded.value_partials
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            np.testing.assert_array_equal(actual, 0.0)
            # Both owners stand after the last row (position n - 1 plus one row).
            assert decoded.positions[0] == control.positions[0] == n
        finally:
            for buffer in (*buffers, *outs):
                free(buffer, runtime=runtime)
