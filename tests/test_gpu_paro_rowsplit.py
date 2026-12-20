"""Check the PARO packed FP16 GDN chain against grouped-head FP64 math."""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, malloc
from hipengine.kernels.cpu_reference.ops import gdn_prefill_chunkwise_wy_segments
from hipengine.kernels.registry import resolve


@pytest.mark.parametrize('lengths', [(1,), (3,), (4,), (5,), (7,), (33,), (511,), (512,), (513,), (4096,), (1, 7, 33)])
def test_grouped_rowsplit(lengths, hip_test_target_arch):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    if hip_test_target_arch != 'gfx1151':
        pytest.skip('PARO row splitting is registered on gfx1151')
    fn = resolve(backend='hip_gfx1151', layer='gdn_prefill_recurrent', quant='w4_paro', variant='fp16_rowsplit_segments')
    rt = get_hip_runtime()
    n, count = sum(lengths), len(lengths)
    k, h, d = 2, 4, 128
    rng = np.random.default_rng(2150 + n)
    raw = rng.normal(0, .25, (n, 2*k+h, d)).astype(np.float32)
    a, b = rng.normal(size=(2, n, h)).astype(np.float16)
    bias, log = rng.normal(size=(2, h)).astype(np.float32)
    state = rng.normal(0, .1, (count+1, h, d, d)).astype(np.float32)
    cu = np.array([0, *np.cumsum(lengths)], np.int32)
    slots = np.arange(count, 0, -1, dtype=np.int64)
    q, key, v = np.split(raw.astype(np.float64), [k, 2*k], axis=1)

    def normalize(x):
        norm = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
        return np.repeat(x/norm, h//k, axis=1)

    beta = 1 / (1 + np.exp(-b.astype(np.float64)))
    decay = np.exp(-np.exp(log.astype(np.float64)) * np.logaddexp(0, a.astype(np.float64)+bias))
    ref = gdn_prefill_chunkwise_wy_segments(normalize(q)/np.sqrt(d), normalize(key), v, beta, decay,
                                           state, cu, slots, chunk_size=16)
    buffers = []

    def upload(x):
        buf = malloc(x.nbytes, runtime=rt)
        buffers.append(buf)
        copy_host_to_device(buf, x.ctypes.data, x.nbytes, runtime=rt)
        return buf.ptr

    try:
        inputs = [upload(x) for x in (raw, a, b, bias, log)]
        scratch = [upload(np.full((n, heads), np.nan, np.float32)) for heads in (h, h, k, k)]
        meta = [upload(cu), upload(slots)]
        for repeat in range(2):
            out = np.full((n, h, d), np.nan, np.float32)
            result = np.empty_like(state)
            fn(*inputs, *scratch, upload(state), upload(out), *meta, n, count, k, h, d, d, runtime=rt)
            rt.device_synchronize()
            for buf, dst in zip(buffers[-2:], (result, out), strict=True):
                copy_device_to_host(dst.ctypes.data, buf, dst.nbytes, runtime=rt)
            np.testing.assert_array_equal(result[0], state[0])
            for actual, expected in zip((out, result[1:]), (ref[0], ref[1][1:]), strict=True):
                assert np.isfinite(actual).all()
                error = actual.astype(np.float64) - expected
                relative = np.linalg.norm(error.ravel()) / np.linalg.norm(expected.ravel())
                print(lengths, 'max_abs', np.abs(error).max(), 'relative_l2', relative)
                assert relative <= 1e-5
            if repeat:
                np.testing.assert_array_equal(out, first_out)
                np.testing.assert_array_equal(result, first_state)
            first_out, first_state = out, result
    finally:
        for buf in buffers:
            free(buf, runtime=rt)
