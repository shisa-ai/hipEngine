import ctypes

import numpy as np
import pytest

from hipengine.runtime.inkling2_device_block_attention import Inkling2DeviceBlockAttention
from hipengine.runtime.inkling2_device_draft_kv import Inkling2DeviceDraftKV


@pytest.mark.parametrize("queries,keys,heads,kv_heads,dim", [(20, 20, 16, 16, 64), (8, 37, 24, 8, 128)])
def test_noncausal_attention_matches_cpu(queries, keys, heads, kv_heads, dim):
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.backends import resolve_backend
    from hipengine.kernels.hip_gfx1100.attention.inkling2_block_attention import launch_block_attention

    if resolve_backend("auto", execution_device=True) != "hip_gfx1100":
        pytest.skip("test requires gfx1100")
    rng = np.random.default_rng(721)
    q = rng.standard_normal((queries, heads, dim), dtype=np.float32)
    k, v = rng.standard_normal((2, keys, kv_heads, dim), dtype=np.float32)
    rk, rv = (np.repeat(a.astype(np.float64), heads // kv_heads, axis=1) for a in (k, v))
    scores = np.einsum("qhd,khd->qhk", q, rk) / np.sqrt(dim)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    ref = np.einsum("qhk,khd->qhd", p, rv)
    rt = get_hip_runtime()
    with Inkling2DeviceBlockAttention(runtime=rt, launch=launch_block_attention) as attn:
        out = attn(q, k, v)
        np.testing.assert_allclose(out, ref, rtol=5e-6, atol=1e-6)
        np.testing.assert_array_equal(attn(q[:1], k, v), out[:1])
        cfg = {"num_key_value_heads": kv_heads, "head_dim": dim, "local_layer_ids": [0],
               "sliding_window_size": 3, "num_hidden_layers": 2}
        draft = Inkling2DeviceDraftKV(keys + 1, cfg, runtime=rt, attend=attn)
        try:
            for layer in (0, 1):
                for position in range(keys - 2):
                    draft.append(layer, position, k[position], v[position])
            end = keys - 2
            for layer, start in [(0, end - 2), (1, 0)]:
                expected = attn(q, k[start:], v[start:])
                actual = draft.attend(layer, start, end, q, k[end:], v[end:])
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(draft.attend(layer, start, end, q, k[end:], v[end:]), expected)
            assert draft.positions == [end, end]
        finally:
            draft.close()
    np.testing.assert_array_equal(out.argmax(axis=-1), ref.argmax(axis=-1))
    rp = np.exp(ref - ref.max(axis=-1, keepdims=True)); rp /= rp.sum(axis=-1, keepdims=True)
    gp = np.exp(out.astype(np.float64) - out.max(axis=-1, keepdims=True)); gp /= gp.sum(axis=-1, keepdims=True)
    assert np.max(np.sum(rp * (np.log(rp) - np.log(gp)), axis=-1)) <= 0.05


@pytest.mark.parametrize('length,end,rows', [(13, 0, 2), (19, 19, 5), (63, 104, 2), (1024, 1094, 8)])
def test_draft_ring_attention_and_pointwise(length, end, rows):
    from contextlib import ExitStack

    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError as exc:
        pytest.skip(f'HIP unavailable: {exc}')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.memory import free, malloc
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.cpu_reference.muse_glimmer_dflash import rope_tables_neox
    from hipengine.kernels.hip_gfx1100.attention import inkling2_draft as ops

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('test requires RDNA3')
    arch = hip_target_arch_for_backend(backend)
    rt = get_hip_runtime()
    rng = np.random.default_rng(88)
    cfg = dict(num_key_value_heads=8, head_dim=128, local_layer_ids=[0], sliding_window_size=length,
               num_hidden_layers=1)
    with ExitStack() as owner:
        def upload(x):
            b = malloc(x.nbytes, runtime=rt)
            owner.callback(free, b, runtime=rt)
            rt.memcpy(b.ptr, x.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return b.ptr

        def check(ptr, expected):
            actual = np.empty(expected.shape, 'f')
            rt.memcpy(actual.ctypes.data, ptr, actual.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=4e-6)

        cache = Inkling2DeviceDraftKV(end + rows, cfg, runtime=rt, attend=None)
        owner.callback(cache.close)
        q = rng.normal(size=(rows, 24, 128)).astype('f')
        k, v = rng.normal(size=(2, end + rows, 8, 128)).astype('f')
        if end:
            cache.append_block(0, 0, k[:end], v[:end])
        start = max(0, end - length + 1)
        with pytest.raises(ValueError):
            cache.resident_prefix(0, start, end + 1)
        kp, vp, size = cache.resident_prefix(0, start, end)
        x, key, value, out = map(upload, (q, k[end:], v[end:], q))
        ops.launch_ring(x, key, value, kp, vp, out, rows, start, end, size, 24, 8, target_arch=arch)
        scores = np.einsum('rngd,tnd->rngt', q.reshape(rows, 8, 3, 128), k[start:].astype('d')) / np.sqrt(128)
        p = np.exp(scores - scores.max(-1, keepdims=True))
        check(out, np.einsum('rngt,tnd->rngd', p / p.sum(-1, keepdims=True), v[start:]).reshape(q.shape))
        assert cache.positions == [end]
        gain = rng.normal(size=128).astype('f')
        cs = np.stack(rope_tables_neox(np.arange(end, end + rows), 128, 1e6))
        ops.launch_rotate(x, upload(gain), upload(cs), rows, 24, 1e-6, target_arch=arch)
        a = q.astype('d')
        a = a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-6) * gain
        rotated = np.concatenate((-a[..., 64:], a[..., :64]), axis=-1)
        check(x, a * cs[0, :, None] + rotated * cs[1, :, None])
        ops.launch_silu(key, value, k[end:].size, target_arch=arch)
        z = k[end:].astype('d')
        check(key, z / (1 + np.exp(-z)) * v[end:])
