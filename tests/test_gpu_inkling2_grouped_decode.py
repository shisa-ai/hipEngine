"""Grouped Q8_0 decode must preserve the individual pack8 reductions."""
import ctypes
from contextlib import ExitStack

import numpy as np
import pytest


@pytest.mark.parametrize('width,heads,kv', [(256, 64, 32), (2304, 3072, 1024)])
def test_grouped_decode_matches_pack8(width, heads, kv):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('requires HIP')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.memory import free, malloc
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as kernels

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('requires RDNA3')
    grouped = kernels.gguf_q8_0_group4_pack8_f32_f32_out
    rt = get_hip_runtime()
    lib = kernels.build_gguf_k_gemv(target_arch=hip_target_arch_for_backend(backend))
    rng = np.random.default_rng(718)
    with ExitStack() as stack:
        def upload(array):
            buf = malloc(array.nbytes, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            rt.memcpy(buf.ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return buf.ptr

        args, outputs = [], []
        for m in (heads, heads, kv, kv):
            x = rng.standard_normal(width, dtype=np.float32)
            w = rng.integers(-128, 128, (m, width // 32, 34), dtype=np.int8)
            w[:, :, :2] = np.array([0.015625], np.float16).view(np.int8)
            actual, expected = np.full(m, np.nan, np.float32), np.empty(m, np.float32)
            src, weight, dst, control = map(upload, (x, w, actual, expected))
            kernels.gguf_q8_0_pack8_gemv_f32_f32_out(src, weight, control, 1, width, m, library=lib, runtime=rt)
            args.append((src, weight, dst, m))
            ref = (w[:, :, 2:].reshape(m, width).astype(np.float64) @ x) / 64
            outputs.append((actual, expected, dst, control, ref))
        grouped(args, width, library=lib, runtime=rt)
        for actual, expected, dst, control, ref in outputs:
            for arr, ptr in ((actual, dst), (expected, control)):
                rt.memcpy(arr.ctypes.data, ptr, arr.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize('width', [256, 2304])
@pytest.mark.parametrize('f32_count', [0, 1, 3])
def test_grouped_decode_five_and_f32_matches_individual_launches(width, f32_count):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('requires HIP')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1100.linear.narrow_f32_gemm import small_rows
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as kernels

    backend = resolve_backend('auto', execution_device=True)
    if backend != 'hip_gfx1151':
        pytest.skip('group5 is registered for gfx1151')
    rt = get_hip_runtime()
    lib = kernels.build_gguf_k_gemv(target_arch=hip_target_arch_for_backend(backend))
    rng = np.random.default_rng(719 + width + f32_count)
    with ExitStack() as stack:
        def upload(array):
            ptr = rt.malloc(array.nbytes)
            stack.callback(rt.free, ptr)
            rt.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return ptr

        q8_args, q8_out = [], []
        for m in (3072, 384, 3072, 1024, 1024):
            x = rng.standard_normal(width, dtype=np.float32)
            w = rng.integers(-128, 128, (m, width // 32, 34), dtype=np.int8)
            w[:, :, :2] = np.array([0.015625], np.float16).view(np.int8)
            actual = np.full(m, np.nan, np.float32)
            expected = np.empty(m, np.float32)
            src, weight, dst, control = map(upload, (x, w, actual, expected))
            kernels.gguf_q8_0_pack8_gemv_f32_f32_out(src, weight, control, 1, width, m, library=lib, runtime=rt)
            q8_args.append((src, weight, dst, m))
            q8_out.append((actual, expected, dst, control))
        f32_args, f32_out = [], []
        for m in (24, 32, 32)[:f32_count]:
            x = rng.standard_normal(width, dtype=np.float32)
            w = (rng.standard_normal((m, width)) * 0.05).astype(np.float32)
            actual = np.full(m, np.nan, np.float32)
            expected = np.empty(m, np.float32)
            src, weight, dst, control = map(upload, (x, w, actual, expected))
            assert small_rows(src, weight, control, 1, width, m)
            f32_args.append((src, weight, dst, m))
            f32_out.append((actual, expected, dst, control))
        kernels.gguf_q8_0_group5_pack8_f32_f32_out(q8_args, width, library=lib, runtime=rt, f32=f32_args)
        for actual, expected, dst, control in q8_out + f32_out:
            for arr, ptr in ((actual, dst), (expected, control)):
                rt.memcpy(arr.ctypes.data, ptr, arr.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
