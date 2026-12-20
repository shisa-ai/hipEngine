"""Check grouped INT4 weight tiles and per-token INT8 against FP64."""
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.quant.muse_fractional_q4 import FractionalQ4


@pytest.mark.parametrize('rows, k', [(1, 256), (1, 6656), (2, 19968), (4, 4096), (7, 512), (15, 512),
                                    (16, 6656), (17, 512), (32, 6656), (33, 512), (4096, 512)])
def test_fractional_q4_product(hip_test_target_arch, rows, k):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.quant.muse_fractional_q4 import (
        draft_product, embedding, pack, prepare, project, workspace_bytes,
    )
    from hipengine.loading.materialize import float_array_to_bf16_bits

    try:
        rt = get_hip_runtime()
    except RuntimeError:
        pytest.skip('no HIP runtime')
    rng = np.random.default_rng(42)
    n = 144
    x = rng.standard_normal((rows, k), dtype=np.float32)
    if rows > 1:
        x[-1] = 0
    w = FractionalQ4(rng.integers(256, size=(n, k // 2), dtype=np.uint8),
                     rng.uniform(.001, .1, (n, k // 256)).astype(np.float16),
                     rng.uniform(-13, -2, (n, k // 256)).astype(np.float16))
    expected = w.integer_linear(x)
    actual = np.empty((rows, n), np.float32)
    with ExitStack() as stack, hip_target_arch_environment(hip_test_target_arch):
        def alloc(size):
            buf = malloc(size, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            return buf

        def upload(array):
            buf = alloc(array.nbytes)
            copy_host_array_to_device(buf, array, runtime=rt)
            return buf.ptr

        out = alloc(actual.nbytes)
        reference = w.tiles()
        packed = alloc(reference.nbytes)
        pack(upload(w.packed), upload(w.scale), upload(w.offset), packed.ptr, n, k, runtime=rt)
        check = np.empty_like(reference)
        copy_device_to_host(check.ctypes.data, packed, runtime=rt)
        np.testing.assert_array_equal(check, reference)
        tiles = packed.ptr
        ids = rng.integers(n, size=rows, dtype=np.int64)
        emb = np.empty((rows, k), dtype=np.uint16)
        dest = alloc(emb.nbytes)
        embedding(upload(ids), tiles, dest.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(emb.ctypes.data, dest, runtime=rt)
        np.testing.assert_array_equal(emb, float_array_to_bf16_bits(w.dequantize()[ids]))
        work = alloc(workspace_bytes(rows, k))
        prepare(upload(x), work.ptr, rows, k, runtime=rt)
        project(work.ptr, tiles, out.ptr, rows, k, n, runtime=rt)
        copy_device_to_host(actual.ctypes.data, out, runtime=rt)
        # The next projection shares x but reads a different panel of weights.
        stride = reference.strides[0]
        project(work.ptr, tiles + stride, out.ptr, rows, k, n - 16, runtime=rt)
        panel = np.empty_like(actual)
        copy_device_to_host(panel.ctypes.data, out, runtime=rt)
        np.testing.assert_array_equal(panel.ravel()[:rows * (n - 16)].reshape(rows, -1), actual[:, 16:])
        if rows in (2, 4, 16, 17, 32):
            # Production K widths and wider verifier blocks must use the decode reduction order.
            project(work.ptr, tiles, out.ptr, rows, k, n, exact=True, runtime=rt)
            exact = np.empty_like(actual)
            copy_device_to_host(exact.ctypes.data, out, runtime=rt)
            prepare(upload(x[:1]), work.ptr, 1, k, runtime=rt)
            project(work.ptr, tiles, out.ptr, 1, k, n, runtime=rt)
            copy_device_to_host(panel.ctypes.data, out, runtime=rt)
            np.testing.assert_array_equal(exact[0], panel[0])
            assert np.linalg.norm(exact - expected) / np.linalg.norm(expected) < 1e-5
        # The official assistant uses unquantized BF16 activations, not INT8.
        bits = float_array_to_bf16_bits(x)
        draft = np.empty_like(actual, dtype=np.uint16)
        draft_product(upload(bits), tiles, out.ptr, rows, k, n, runtime=rt)
        from hipengine.core.memory import DeviceBuffer
        copy_device_to_host(draft.ctypes.data, DeviceBuffer(out.ptr, draft.nbytes), runtime=rt)
        def decode(a):
            return (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        ref = decode(bits) @ decode(float_array_to_bf16_bits(w.dequantize())).T
        draft_diff = decode(draft) - ref
        draft_err = np.linalg.norm(draft_diff) / np.linalg.norm(ref)
        print(rows, 'assistant rel_l2', draft_err, 'max_abs', np.abs(draft_diff).max())
        assert np.isfinite(draft_diff).all() and draft_err < 0.003
    assert np.isfinite(actual).all()
    err = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    print(rows, 'rel_l2', err, 'max_abs', np.abs(actual - expected).max())
    assert err < 1e-5
