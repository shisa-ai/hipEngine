"""Glimmer producers must match BF16 materialization followed by INT8 preparation."""
from contextlib import ExitStack

import numpy as np
import pytest


def _f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


_SHAPES = [(1, 256), (7, 512), (15, 6400), (16, 6656), (17, 6912), (16, 7936), (16, 8192),
           (33, 768), (4096, 512)]


@pytest.mark.parametrize('producer,rows,k', [
    *((producer, m, k) for m, k in _SHAPES for producer in ('silu', 'norm')),
    ('silu', 16, 19968),
])
def test_uniform_activation_handoff(hip_test_target_arch, producer, rows, k):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('requires the gfx1100 uniform verifier')
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_add_rmsnorm_rmsnorm,
    )
    from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import prepare, workspace_bytes
    from hipengine.kernels.registry import resolve
    from hipengine.loading.materialize import float_array_to_bf16_bits
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    fused = resolve(backend='hip_gfx1100', layer='quantize', quant=UNIFORM_WMMA,
                    variant=producer + '_group_int8')
    rng = np.random.default_rng(3467 * rows + k)
    a, b = [float_array_to_bf16_bits(rng.normal(0, 2, (rows, k)).astype('f')) for _ in range(2)]
    if rows > 1:
        a[0, :256] = b[0, :256] = 0
        a[1, :256] = b[1, :256] = float_array_to_bf16_bits(np.array([1e-6], 'f'))[0]
    x, y = _f32(a).astype(np.float64), _f32(b).astype(np.float64)
    rt = get_hip_runtime()
    size = workspace_bytes(rows, k)
    with ExitStack() as stack:
        def alloc(n):
            buf = malloc(n)
            stack.callback(free, buf)
            return buf

        def upload(values):
            buf = alloc(values.nbytes)
            copy_host_array_to_device(buf, values)
            return buf.ptr

        def read(buf, dtype=np.uint8):
            dst = np.empty(buf.nbytes // np.dtype(dtype).itemsize, dtype)
            copy_device_to_host(dst.ctypes.data, buf)
            return dst

        stream = rt.stream_create()
        stack.callback(rt.stream_destroy, stream)
        kw = dict(stream=stream, runtime=rt)
        left, right = upload(a), upload(b)
        bf16, baseline, scratch = alloc(a.nbytes), alloc(size), alloc(size + 64)
        if producer == 'silu':
            silu_mul_separate_out_bf16(left, right, bf16.ptr, rows, k, **kw)
            expected = x * (1.0 / (1.0 + np.exp(-x))) * y
            args = (left, right, scratch.ptr, rows, k)
        else:
            post = rng.uniform(.2, 1.5, k).astype('f')
            pre = rng.uniform(.1, 2, k).astype('f')
            residual, actual = alloc(a.nbytes), alloc(a.nbytes)
            weights = (upload(post), upload(pre))
            muse_glimmer_add_rmsnorm_rmsnorm(
                left, right, *weights, residual.ptr, bf16.ptr, rows=rows, hidden_size=k,
                post_eps=1e-6, pre_eps=1e-5, **kw,
            )
            first = y + x * post / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)
            r = _f32(float_array_to_bf16_bits(first.astype('f'))).astype(np.float64)
            expected = r * pre / np.sqrt(np.mean(r * r, axis=1, keepdims=True) + 1e-5)
            args = (left, right, *weights, actual.ptr, scratch.ptr, rows, k, 1e-6, 1e-5)
        prepare(bf16.ptr, baseline.ptr, rows, k, **kw)
        rt.stream_synchronize(stream)
        values = _f32(read(bf16, np.uint16)).reshape(rows, k)
        delta = values - expected
        error = np.linalg.norm(delta) / np.linalg.norm(expected)
        print(producer, rows, k, 'rel_l2', error, 'max_abs', np.abs(delta).max())
        assert np.isfinite(values).all() and error <= 8e-3
        # Quantize exactly the rounded BF16 values. In particular, using the
        # unrounded product to choose a scale can change codes in other lanes.
        groups = values.reshape(-1, 256)
        scales = np.maximum(np.max(np.abs(groups), axis=1) / np.float32(127), np.float32(2**-24))
        codes = np.rint(groups / scales[:, None]).clip(-127, 127).astype(np.int8)
        sums = codes.sum(axis=1, dtype=np.int32)
        reference = np.concatenate([v.ravel().view(np.uint8) for v in (codes, sums, scales)])
        np.testing.assert_array_equal(read(baseline), reference)
        for poison in (0xff, 0):
            rt.memset_async(scratch.ptr, poison, scratch.nbytes, stream)
            if producer == 'norm':
                rt.memset_async(actual.ptr, poison, actual.nbytes, stream)
            fused(*args, **kw)
            rt.stream_synchronize(stream)
            data = read(scratch)
            np.testing.assert_array_equal(data[:size], reference)
            np.testing.assert_array_equal(data[size:], poison)
            if producer == 'norm':
                np.testing.assert_array_equal(read(actual), read(residual))
