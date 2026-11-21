"""Exact routed FP32 sum for the Hy4 device-resident projection chain."""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import load_backend_kernel_package, selected_device_arches
from hipengine.kernels.registry import KernelKey, is_registered, resolve


@pytest.mark.parametrize('rows, routes, width', [(1, 16, 1536), (32, 16, 1536), (3, 5, 23)])
def test_hy4_routed_sum_matches_numpy_bits(rows, routes, width):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError as exc:
        pytest.skip(f'HIP unavailable: {exc}')
    if 'gfx1151' not in selected_device_arches():
        pytest.skip('requires gfx1151')
    backend = 'hip_gfx1151'
    load_backend_kernel_package(backend)
    key = KernelKey(backend, 'moe_weighted_sum', 'fp32', 'ordered')
    assert is_registered(key)
    launch = resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)
    rng = np.random.default_rng(47)
    a = rng.standard_normal((rows, routes, width), dtype=np.float32)
    w = rng.standard_normal((rows, routes), dtype=np.float32)
    a[0, :, 0] = -0.0
    expected = (a * w[..., None]).sum(axis=-2)
    out = np.empty_like(expected)
    runtime = get_hip_runtime()
    arena = DeviceMemoryArena.create(a.nbytes + w.nbytes + out.nbytes + 3 * 4096, runtime=runtime)
    try:
        ap, wp, op = (arena.allocate(buf.nbytes).ptr for buf in (a, w, out))
        for dst, val in ((ap, a), (wp, w)):
            runtime.memcpy(dst, val.ctypes.data, val.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch(ap, wp, op, rows, routes, width, runtime=runtime)
        runtime.memcpy(out.ctypes.data, op, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
        np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
    finally:
        arena.close()
