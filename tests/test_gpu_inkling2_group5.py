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


@pytest.mark.parametrize('rows', range(2, 9))
@pytest.mark.parametrize('width,outputs', [(160, (16, 32, 8, 24, 40)), (2304, (3072, 1024, 384)), (3072, (2304,))])
def test_rows_that_share_weights_keep_the_bits_they_have_alone(width, outputs, rows):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('requires HIP')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as kernels

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('requires gfx1100 or gfx1151')
    rt = get_hip_runtime()
    lib = kernels.build_gguf_k_gemv(target_arch=hip_target_arch_for_backend(backend), load=True)
    rng = np.random.default_rng(rows)
    with ExitStack() as stack:
        def upload(array):
            ptr = rt.malloc(array.nbytes)
            stack.callback(rt.free, ptr)
            rt.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return ptr

        group, checks = [], []
        for m in outputs:
            x = rng.standard_normal((rows, width), dtype=np.float32)
            w = rng.integers(-128, 128, (m, width // 32, 34), dtype=np.int8)
            w[:, :, :2] = np.array([0.015625], np.float16).view(np.int8)
            together, alone = np.full((rows, m), np.nan, np.float32), np.full((rows, m), np.nan, np.float32)
            src, weight, dst, control = map(upload, (x, w, together, alone))
            for row in range(rows):
                kernels.gguf_q8_0_pack8_gemv_f32_f32_out(src + row * width * 4, weight, control + row * m * 4, 1, width, m,
                                                         library=lib, runtime=rt)
            group.append((src, weight, dst, m))
            checks.append((together, alone, dst, control, x.astype(np.float64) @ w[:, :, 2:].reshape(m, width).T / 64))
        kernels.gguf_q8_0_group_pack8_rows_f32_f32_out(group, rows, width, library=lib, runtime=rt)
        for together, alone, dst, control, exact in checks:
            for array, ptr in ((together, dst), (alone, control)):
                rt.memcpy(array.ctypes.data, ptr, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(together.view(np.uint32), alone.view(np.uint32))
            np.testing.assert_allclose(together, exact, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize('count,rows,width,last', [(0, 2, 32, 8), (6, 2, 32, 8), (1, 1, 32, 8), (1, 9, 32, 8),
                                                    (2, 4, 31, 8), (2, 4, 32, 12)])
def test_a_group_of_rows_rejects_what_it_has_no_kernel_for(count, rows, width, last):
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import gguf_q8_0_group_pack8_rows_f32_f32_out

    with pytest.raises(ValueError, match='group of pack8 rows'):
        gguf_q8_0_group_pack8_rows_f32_f32_out([(1, 2, 3, 8)] * (count - 1) + [(1, 2, 3, last)] * (count > 0), rows, width,
                                               library=None, runtime=None)
