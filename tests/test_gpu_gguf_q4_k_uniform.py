"""Uniform Q4_K matrix projection against quantized-activation FP64 math."""
from contextlib import ExitStack

import numpy as np
import pytest


@pytest.mark.parametrize('rows,k,n', [
    (1, 256, 16), (1, 6656, 256), (1, 1280, 144), (2, 19968, 256),
    (7, 768, 1040), (8, 512, 1024), (9, 6656, 256),
    (3, 512, 64), (4, 33280, 128), (5, 768, 144), (6, 768, 144), (16, 33280, 1056),
    (16, 6656, 256), (16, 19968, 1056), (16, 4096, 1040),
    (15, 512, 1056), (16, 512, 1024), (17, 512, 1056), (16, 4096, 6656),
    (39, 6656, 256), (47, 512, 1040), (48, 768, 144), (49, 512, 1040),
    (63, 512, 144), (64, 768, 1040), (65, 512, 1040),
    (127, 512, 1040), (128, 512, 1040), (129, 512, 1040), (255, 512, 4096), (256, 512, 4112),
    (257, 512, 6656), (257, 512, 6832),
    # Multiple prompt slabs, including partial rows and final column strips.
    (511, 768, 1040), (512, 768, 4112), (513, 768, 6672),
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
        if hip_test_target_arch == 'gfx1100':
            from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import (
                project_attention_bf16, project_bf16,
            )

            for reader in (project_bf16, project_attention_bf16):
                copy_host_array_to_device(direct, np.full_like(rounded, 0xffff), runtime=rt)
                reader(scratch.ptr, w.ptr, direct.ptr, rows, k, n, runtime=rt)
                copy_device_to_host(rounded.ctypes.data, direct, runtime=rt)
                np.testing.assert_array_equal(rounded, float_array_to_bf16_bits(actual))
            _check_dense_consumers(a, resident, w, rows, k, n, x.reshape(rows, k), weights, upload, rt)
    diff = actual - expected
    error = np.linalg.norm(diff) / np.linalg.norm(expected)
    print(rows, k, n, 'rel_l2', error, 'max_abs', np.abs(diff).max())
    assert np.isfinite(actual).all() and error <= 1e-5


@pytest.mark.parametrize('k,widths', [
    (256, (16, 32)), (512, (1040, 1056)), (6656, (1024, 1008, 16)),
    (6656, (1056, 256, 256, 1056)), (6656, (1040, 1024, 1040)), (6656, (2048, 2048)),
    (256, (1040, 1040)), (2304, (1280, 1280)), (6912, (1536, 1536)),
    (6656, (4096, 256, 256, 4096)), (512, (128, 64, 64, 128)),
])
def test_grouped_full_tile_preserves_split_order(hip_test_target_arch, k, widths):
    _check_group(hip_test_target_arch, k, widths, 16, narrow=False)


@pytest.mark.parametrize('rows,k,n,count', [
    (1, 256, 16, 2), (7, 768, 128, 16), (8, 512, 256, 6), (9, 2304, 128, 4),
    (15, 512, 1008, 10), (16, 6656, 1024, 10),
])
def test_narrow_batch_preserves_each_plane(hip_test_target_arch, rows, k, n, count):
    _check_group(hip_test_target_arch, k, [n] * count, rows, narrow=True)


def _check_group(hip_test_target_arch, k, widths, m, *, narrow):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('gfx1100 compact verifier')
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import (
        prepare, project_bf16, project_group_bf16, project_narrow_batch_bf16, workspace_bytes,
    )
    from hipengine.loading.materialize import float_array_to_bf16_bits
    from hipengine.quant.gguf import _dequant_q4_k_blocks
    from hipengine.quant.gguf_q4_k import _pack_q4_k_scale_min
    from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_wmma

    rng = np.random.default_rng(k + sum(widths))
    x = float_array_to_bf16_bits(rng.standard_normal((m, k)).astype(np.float32))
    rows = (x.astype(np.uint32) << 16).view(np.float32).reshape(m, -1, 256)
    scales = np.abs(rows).max(axis=2, keepdims=True) / np.float32(127)
    quantized = (np.rint(rows / scales).astype(np.float64) * scales).reshape(m, k)
    with ExitStack() as stack:
        def upload(a):
            buf = malloc(a.nbytes)
            stack.callback(free, buf)
            copy_host_array_to_device(buf, a)
            return buf

        scratch = upload(np.zeros(workspace_bytes(m, k), np.uint8))
        prepare(upload(x).ptr, scratch.ptr, m, k)
        segments, checks = [], []
        for n in widths:
            raw = rng.integers(256, size=(n, k // 256, 144), dtype=np.uint8)
            raw[..., :4] = rng.uniform(.0001, .0004, (n, k // 256, 2)).astype('<f2').view('u1')
            raw[..., 4:16] = _pack_q4_k_scale_min(*(
                rng.integers(64, size=(n, k // 256, 1), dtype=np.uint8).repeat(8, -1) for _ in range(2)))
            tiles = try_pack_uniform_wmma(raw.reshape(1, n, -1))
            weights = _dequant_q4_k_blocks(raw.reshape(-1, 144))
            reference = quantized @ weights.reshape(n, k).astype(np.float64).T
            w, y = upload(tiles), upload(np.zeros((m, n), np.uint16))
            project_bf16(scratch.ptr, w.ptr, y.ptr, m, k, n)
            baseline = np.empty((m, n), np.uint16)
            copy_device_to_host(baseline.ctypes.data, y)
            segments.append((w.ptr, y.ptr, n))
            checks.append((y, baseline, reference))
        for poison in (0xffff, 0):
            for y, baseline, _ in checks:
                copy_host_array_to_device(y, np.full_like(baseline, poison))
            if narrow:
                project_narrow_batch_bf16(scratch.ptr, [(w, y) for w, y, _ in segments], m, k, widths[0])
            else:
                project_group_bf16(scratch.ptr, segments, m, k)
            for y, baseline, reference in checks:
                got = np.empty_like(baseline)
                copy_device_to_host(got.ctypes.data, y)
                np.testing.assert_array_equal(got, baseline)
                delta = (got.astype(np.uint32) << 16).view(np.float32) - reference
                error = np.linalg.norm(delta) / np.linalg.norm(reference)
                print(k, got.shape, 'rel_l2', error, 'max_abs', np.abs(delta).max())
                assert np.isfinite(delta).all() and error <= 8e-3
        if len(widths) == 2 and widths[0] == widths[1] and widths[0] > 1024:
            _check_swiglu(scratch.ptr, segments, checks, k, upload)


def _check_swiglu(scratch, segments, checks, k, upload):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device
    from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import project_swiglu_bf16

    (gate, g, n), (up, u, _) = segments
    expected = np.empty((16, n), np.uint16)
    product = upload(expected)
    silu_mul_separate_out_bf16(g, u, product.ptr, 16, n)
    copy_device_to_host(expected.ctypes.data, product)
    a, b = [check[2] for check in checks]
    reference = a / (1.0 + np.exp(-a)) * b
    rt = get_hip_runtime()
    stream = rt.stream_create()
    try:
        for poison in (0xffff, 0):
            copy_host_array_to_device(product, np.full_like(expected, poison))
            project_swiglu_bf16(scratch, gate, up, product.ptr, 16, k, n, stream=stream, runtime=rt)
            rt.stream_synchronize(stream)
            got = np.empty_like(expected)
            copy_device_to_host(got.ctypes.data, product)
            np.testing.assert_array_equal(got, expected)
            delta = (got.astype(np.uint32) << 16).view(np.float32) - reference
            error = np.linalg.norm(delta) / np.linalg.norm(reference)
            print('swiglu', k, n, 'rel_l2', error, 'max_abs', np.abs(delta).max())
            assert np.isfinite(delta).all() and error <= 8e-3
    finally:
        rt.stream_destroy(stream)


def _check_dense_consumers(a, resident, compact, rows, k, n, x, weights, upload, rt):
    """The fast model also runs ordinary decode, exact sampling and prompt prefill."""
    from hipengine.core.memory import copy_device_to_host
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_t16_selected_prefill as pp
    from hipengine.kernels.hip_gfx1100.quant import gguf_t16_selected_gemv as ar
    from hipengine.kernels.registry import resolve
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    paths = [('t16_wmma_prefill_bf16_bf16_out', a, pp.gguf_q4_k_t16_wmma_prefill_bf16_bf16_out),
             ('t16_wmma_prefill_fp16_in_bf16_out', upload(x.astype(np.float16)),
              pp.gguf_q4_k_t16_wmma_prefill_gfx1100_fp16_in_bf16_out)]
    if rows == 1:
        paths.append(('dense_single_local32_bf16_bf16_out', a, ar.gguf_q4_k_t16_dense_single_local32_bf16_bf16_out))
    elif rows <= 8:
        paths.append(('dense_rowtile_gemv_bf16_bf16_out', a, ar.gguf_q4_k_t16_verify_bf16_bf16_out))
    reference = x.astype(np.float64) @ weights.T
    # Compare the FP16 operand conversion separately from BF16 output
    # rounding. The latter is checked bit-for-bit against the old kernels.
    half_reference = x.astype(np.float16).astype(np.float64) @ weights.astype(np.float16).astype(np.float64).T
    assert np.linalg.norm(half_reference - reference) / np.linalg.norm(reference) <= 2e-3
    for variant, src, baseline in paths:
        project = resolve(backend='hip_gfx1100', layer='linear', quant=UNIFORM_WMMA, variant=variant)
        outputs = []
        for fn, tiles in ((baseline, resident), (project, compact)):
            bits = np.full((rows, n), 0xffff, dtype=np.uint16)
            out = upload(bits)
            fn(src.ptr, tiles.ptr, out.ptr, rows, k, n, runtime=rt)
            copy_device_to_host(bits.ctypes.data, out, runtime=rt)
            outputs.append(bits)
        np.testing.assert_array_equal(*outputs)
        delta = (bits.astype(np.uint32) << 16).view(np.float32) - reference
        error = np.linalg.norm(delta) / np.linalg.norm(reference)
        print(variant, rows, k, n, 'rel_l2', error, 'max_abs', np.abs(delta).max())
        assert np.isfinite(delta).all() and error <= 8e-3
