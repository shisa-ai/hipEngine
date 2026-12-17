"""Run the same registered cast with native HIP and a custom gfx11 Loom root."""
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.backends import HIP_TARGET_ARCH_BACKEND
from hipengine.kernels.hip_gfx1100.convert.loom_cast import BF16_TO_F32
from hipengine.kernels.registry import KernelKey, is_registered, resolve


def test_swappable_cast(hip_test_target_arch):
    if not find_loom_compiler():
        pytest.skip('loom-compile unavailable')
    backend = HIP_TARGET_ARCH_BACKEND[hip_test_target_arch]
    rt = get_hip_runtime()
    with ExitStack() as stack:
        module = stack.enter_context(BF16_TO_F32.prepare(backend, runtime=rt))
        x = np.arange(65536, dtype=np.uint16)
        y = np.empty(x.size, dtype=np.float32)
        ref = (x.astype(np.uint32) << 16).view(np.float32)
        dx, dy = malloc(x.nbytes, runtime=rt), malloc(y.nbytes, runtime=rt)
        for buf in (dx, dy):
            stack.callback(free, buf, runtime=rt)
        copy_host_array_to_device(dx, x, runtime=rt)
        for variant, library in (('', None), ('loom', module)):
            assert is_registered(KernelKey(backend, 'cast_bf16_to_f32', 'fp32', variant))
            op = resolve(backend=backend, layer='cast_bf16_to_f32', quant='fp32', variant=variant)
            for n in (1, 7, 33, 255, 256, 257, 4096, 65536):
                rt.memset(dy.ptr, 255, y.nbytes)
                op(dx.ptr, dy.ptr, n, library=library, runtime=rt)
                copy_device_to_host(host_array_ptr(y), dy, runtime=rt)
                np.testing.assert_array_equal(y[:n], ref[:n])
                assert np.isnan(y[n:]).all()
