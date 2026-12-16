import ctypes
import numpy as np
import pytest
from contextlib import ExitStack
from hipengine.core.hip import get_hip_runtime, HipMemcpyKind as Copy
from hipengine.kernels.hip_gfx1100.moe import inkling2_route_tiles as tiles
from hipengine.kernels.hip_gfx1100.moe.laguna_router import laguna_sigmoid_correction_topk_f32
from hipengine.kernels.backends import resolve_backend


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4, 5])
def test_fused_routes(seed):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('requires HIP')
    if resolve_backend('auto', execution_device=True) != 'hip_gfx1151':
        pytest.skip('requires gfx1151')
    rng = np.random.default_rng(seed)
    rt = get_hip_runtime()
    logits = rng.normal(size=128).astype('f')
    bias = rng.normal(size=128).astype('f')
    if seed < 2:
        logits.fill(-100 if seed else 0)
        bias.fill(0)
    tables = rng.normal(size=(2, 128)).astype('f')
    with ExitStack() as stack:
        def put(x):
            p = rt.malloc(x.nbytes)
            stack.callback(rt.free, p)
            rt.memcpy(p, x.ctypes.data, x.nbytes, Copy.HOST_TO_DEVICE)
            return p

        def get(p, n, dtype='f'):
            a = np.empty(n, dtype)
            rt.memcpy(a.ctypes.data, p, a.nbytes, Copy.DEVICE_TO_HOST)
            return a

        x, b = put(logits), put(bias)
        arrays = [(128, 'f'), (128, 'f'), (8, 'int64'), (8, 'f'), (8, 'f')]
        control = [put(np.empty(n, t)) for n, t in arrays]
        laguna_sigmoid_correction_topk_f32(x, b, *control, 1, 128, 8, 8.)
        pointers = [put(np.empty(n, t)) for n, t in arrays]
        ids, gs, ds = [put(np.empty(8, 'i')) for _ in range(3)]
        gt = put(tables[0]) if seed & 1 else 0
        dt = put(tables[1]) if seed & 2 else 0
        tiles.launch_decode_routes(x, b, *pointers, ids, gt, gs, dt, ds, 8.)
        for p, c, (n, t) in zip(pointers, control, arrays, strict=True):
            np.testing.assert_array_equal(get(p, n, t), get(c, n, t))
        order = get(control[2], 8, 'int64')
        np.testing.assert_array_equal(get(ids, 8, 'i'), order)
        if gt:
            np.testing.assert_array_equal(get(gs, 8), tables[0, order])
        if dt:
            np.testing.assert_array_equal(get(ds, 8), tables[1, order])
        prob = 1 / (1 + np.exp(-logits.astype('d')))
        np.testing.assert_allclose(get(pointers[0], 128), prob, rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(order, np.argsort(-(prob + bias), kind='stable')[:8])
