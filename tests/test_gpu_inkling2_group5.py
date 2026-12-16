import ctypes
from contextlib import ExitStack

import numpy as np
import pytest


@pytest.mark.parametrize('width,outputs', [(160, (16, 32, 8, 24, 40)), (2304, (3072, 3072, 1024, 1024, 384))])
def test_five_projections_preserve_individual_reductions(width, outputs):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('requires HIP')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import resolve_backend
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as kernels

    if resolve_backend('auto', execution_device=True) != 'hip_gfx1151':
        pytest.skip('requires gfx1151')
    grouped = kernels.gguf_q8_0_group5_pack8_f32_f32_out
    rt = get_hip_runtime()
    lib = kernels.build_gguf_k_gemv(target_arch='gfx1151', load=True)
    rng = np.random.default_rng(813)
    with ExitStack() as stack:
        def upload(array):
            ptr = rt.malloc(array.nbytes)
            stack.callback(rt.free, ptr)
            rt.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return ptr

        args, refs = [], []
        for i, m in enumerate(outputs):
            x = rng.standard_normal(width, dtype=np.float32)
            w = rng.integers(-128, 128, (m, width // 32, 34), dtype=np.int8)
            w[:, :, :2] = np.array([0.015625], np.float16).view(np.int8)
            actual, expected = np.full(m, np.nan, np.float32), np.empty(m, np.float32)
            src, weight, dst, control = map(upload, (x, w, actual, expected))
            single = kernels.gguf_q8_0_gemv_f32_f32_out if i == 4 else kernels.gguf_q8_0_pack8_gemv_f32_f32_out
            single(src, weight, control, 1, width, m, library=lib, runtime=rt)
            args.append((src, weight, dst, m))
            ref = (w[:, :, 2:].reshape(m, width).astype(np.float64) @ x) / 64
            refs.append((actual, expected, dst, control, ref))
        grouped(args, width, library=lib, runtime=rt)
        for actual, expected, dst, control, ref in refs:
            for arr, ptr in ((actual, dst), (expected, control)):
                rt.memcpy(arr.ctypes.data, ptr, arr.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize('count,width,last', [(4, 32, 8), (6, 32, 8), (5, 31, 8), (5, 0, 8),
                                               (5, 32, 7), (5, 32, 9), (5, 32, 0)])
def test_group5_rejects_incomplete_geometry_before_launch(count, width, last):
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import gguf_q8_0_group5_pack8_f32_f32_out

    projections = [(1, 2, 3, 8)] * (count - 1) + [(1, 2, 3, last)]
    with pytest.raises(ValueError, match='group5'):
        gguf_q8_0_group5_pack8_f32_f32_out(projections, width, library=None, runtime=None)
