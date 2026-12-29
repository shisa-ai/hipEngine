"""Uniform Q4_K matrix projection against quantized-activation FP64 math."""
from contextlib import ExitStack

import numpy as np
import pytest


@pytest.mark.parametrize('rows,k,n', [
    (1, 256, 16), (2, 19968, 256), (7, 768, 1040), (8, 512, 1024), (9, 6656, 256),
    (4, 33280, 128), (16, 33280, 1056),
    (15, 512, 144), (16, 6656, 1056), (17, 768, 144), (33, 512, 144), (4096, 512, 144),
])
def test_group_int8_product(hip_test_target_arch, rows, k, n):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import prepare, project, workspace_bytes
    from hipengine.loading.materialize import float_array_to_bf16_bits
    from hipengine.quant.gguf import _dequant_q4_k_blocks
    from hipengine.quant.gguf_q4_k import _pack_q4_k_scale_min, repack_gguf_q4_k_tile16
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import project_t16, project_t16_bf16
    from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_wmma

    rt = get_hip_runtime()
    rng = np.random.default_rng(54)
    raw = rng.integers(256, size=(n, k // 256, 144), dtype=np.uint8)
    raw[..., :4] = rng.uniform(.0001, .002, (n, k // 256, 2)).astype('<f2').view('u1')
    raw[..., 4:16] = _pack_q4_k_scale_min(*(
        rng.integers(64, size=(n, k // 256, 1), dtype=np.uint8).repeat(8, -1) for _ in range(2)))
    tiles = try_pack_uniform_wmma(raw.reshape(1, n, -1))
    weights = _dequant_q4_k_blocks(raw.reshape(-1, 144)).reshape(n, k).astype(np.float64)
    bits = float_array_to_bf16_bits(rng.normal(size=(rows, k)).astype(np.float32))
    if rows > 1:
        bits[-1, :256] = 0
    x = (bits.astype(np.uint32) << 16).view(np.float32).reshape(rows, -1, 256)
    scales = np.maximum(np.abs(x).max(axis=2, keepdims=True) / np.float32(127), np.float32(2**-24))
    codes = np.rint(x / scales).clip(-127, 127)
    expected = (codes.astype(np.float64) * scales).reshape(rows, k) @ weights.T
    actual = np.full((rows, n), np.nan, np.float32)
    with ExitStack() as stack, hip_target_arch_environment(hip_test_target_arch):
        def alloc(size):
            buf = malloc(size, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            return buf

        def upload(array):
            buf = alloc(array.nbytes)
            copy_host_array_to_device(buf, array, runtime=rt)
            return buf

        a, w, y = upload(bits), upload(tiles), upload(actual)
        scratch = alloc(workspace_bytes(rows, k))
        prepare(a.ptr, scratch.ptr, rows, k, runtime=rt)
        project(scratch.ptr, w.ptr, y.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(actual.ctypes.data, y, runtime=rt)
        # Reusing the activation workspace must not change a single output bit.
        again = np.empty_like(actual)
        project(scratch.ptr, w.ptr, y.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(again.ctypes.data, y, runtime=rt)
        np.testing.assert_array_equal(actual, again)
        # Read the exact same tiles as ordinary decode and prefill. Poison the
        # result first so a missing tail store cannot pass by coincidence.
        resident = upload(repack_gguf_q4_k_tile16(raw.reshape(1, n, -1)).tiles)
        out = upload(np.full_like(actual, np.nan))
        project_t16(scratch.ptr, resident.ptr, out.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(again.ctypes.data, out, runtime=rt)
        np.testing.assert_array_equal(again, actual)
        rounded = np.full(actual.shape, 0xffff, np.uint16)
        direct = upload(rounded)
        project_t16_bf16(scratch.ptr, resident.ptr, direct.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(rounded.ctypes.data, direct, runtime=rt)
        np.testing.assert_array_equal(rounded, float_array_to_bf16_bits(actual))
    diff = actual - expected
    error = np.linalg.norm(diff) / np.linalg.norm(expected)
    print(rows, k, n, 'rel_l2', error, 'max_abs', np.abs(diff).max())
    assert np.isfinite(actual).all() and error <= 1e-5
