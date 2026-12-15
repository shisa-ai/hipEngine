from contextlib import ExitStack
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
    build_dense_gemv,
    dense_gemv_out_f32,
    qwen4_gdn_coeff_pair_f32,
)


@pytest.mark.parametrize('rows', (1, 512, 777, 4096))
def test_qwen4_gdn_coeff_pair_preserves_both_fp32_projections(rows):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP runtime is not available')

    runtime = get_hip_runtime()
    lib = build_dense_gemv()
    rng = np.random.default_rng(2718)
    with ExitStack() as stack:
        def upload(shape):
            data = rng.normal(0, .2, shape).astype(np.float32)
            buffer = malloc(data.nbytes, runtime=runtime)
            stack.callback(free, buffer, runtime=runtime)
            copy_host_array_to_device(buffer, data, runtime=runtime)
            return buffer

        def read(buffer):
            data = np.empty((rows, 32), np.float32)
            copy_device_to_host(host_array_ptr(data), buffer, data.nbytes, runtime=runtime)
            assert np.isfinite(data).all()
            return data.view(np.uint32)

        x = upload((rows, 2048))
        alpha, beta = (upload((32, 2048)) for _ in range(2))
        ya, yb = (upload((rows, 32)) for _ in range(2))
        for weight, out in ((alpha, ya), (beta, yb)):
            dense_gemv_out_f32(x.ptr, weight.ptr, out.ptr, rows, 2048, 32, library=lib, runtime=runtime)
        runtime.device_synchronize()
        expected = [read(out) for out in (ya, yb)]
        for out in (ya, yb):
            runtime.memset_async(out.ptr, 255, rows * 32 * 4, 0)
        qwen4_gdn_coeff_pair_f32(x.ptr, alpha.ptr, beta.ptr, ya.ptr, yb.ptr, rows, library=lib, runtime=runtime)
        runtime.device_synchronize()
        for out, reference in zip((ya, yb), expected, strict=True):
            np.testing.assert_array_equal(read(out), reference)
