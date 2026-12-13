import ctypes
from types import SimpleNamespace

import numpy as np
import pytest


def test_inkling_dspark_keeps_q8_projections_packed_and_releases_them():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import memory_stats
    from hipengine.core.rocblas import Rocblas
    from hipengine.kernels.backends import resolve_backend
    from hipengine.loading.inkling2_dspark_gguf_device import Inkling2DSparkDeviceProjections
    from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data

    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    rng = np.random.default_rng(41)
    q8 = rng.integers(0, 256, (48, 34), dtype=np.uint8)
    q8[:, :2] = np.array([0.0078125], dtype="<f2").view(np.uint8)
    dense = rng.normal(size=(12, 32)).astype(np.float32)
    weights = SimpleNamespace(names={
        "ctx": SimpleNamespace(ggml_type=Q.Q8_0, shape=(48, 32)),
        "recurrent": SimpleNamespace(ggml_type=Q.F32, shape=dense.shape),
    }, raw=lambda name: q8 if name == "ctx" else pytest.fail(name),
       dense=lambda name, rows: dense[rows] if name == "recurrent" else pytest.fail("expanded a packed matrix"))
    unpacked = dequantize_gguf_data(q8, Q.Q8_0)
    start = memory_stats()["current_allocated_bytes"]
    blas = Rocblas.load()
    try:
        with Inkling2DSparkDeviceProjections(weights, runtime=get_hip_runtime(), blas=blas, backend=backend) as owner:
            for shape in ((32,), (2, 32), (4, 32), (7, 32)):
                x = rng.normal(size=shape).astype(np.float32)
                actual = owner.project("ctx", x)
                np.testing.assert_allclose(actual, x.astype(np.float64) @ unpacked.T, rtol=2e-5, atol=3e-6)
                single, multi = owner._q8_single, owner._q8_multi
                owner._q8_single = owner._q8_multi = None
                np.testing.assert_array_equal(actual, owner.project("ctx", x))
                owner._q8_single, owner._q8_multi = single, multi
                np.testing.assert_allclose(owner.project("recurrent", x), x @ dense.T, rtol=2e-5, atol=3e-6)
            ptr, shape, packed = owner._matrix("ctx", None)
            assert shape == (48, 32) and packed == Q.Q8_0 and ptr.nbytes == q8.nbytes
            assert owner._matrix("ctx", None)[0] is ptr
    finally:
        blas.close()
    assert memory_stats()["current_allocated_bytes"] == start


@pytest.mark.parametrize('packed', [False, True])
def test_single_proposal_correction_uses_latent_rows_only(packed):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError as exc:
        pytest.skip(f'HIP unavailable: {exc}')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.memory import memory_stats
    from hipengine.core.rocblas import Rocblas
    from hipengine.kernels.backends import resolve_backend
    from hipengine.loading.inkling2_dspark_gguf_device import Inkling2DSparkDeviceProjections
    from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('test requires RDNA3')
    rng = np.random.default_rng(37)
    rank, width = 32, 64
    inputs = 2 * (rank + width)
    raw = rng.integers(0, 256, (3 * rank, inputs // 32 * 34), dtype=np.uint8)
    raw.reshape(-1, 34)[:, :2] = np.array([0.0009765625], dtype='<f2').view(np.uint8)
    joint = dequantize_gguf_data(raw, Q.Q8_0).reshape(3 * rank, inputs)
    proj = rng.normal(scale=.1, size=(width, rank)).astype('f')
    bias = rng.normal(size=3 * rank).astype('f')
    out_bias = rng.normal(size=width).astype('f')
    data = {'markov_head.rnn_proj.weight': joint, 'markov_head.hidden_out.weight': proj,
            'markov_head.rnn_proj.bias': bias, 'markov_head.hidden_out.bias': out_bias}
    names = {name: SimpleNamespace(shape=a.shape, ggml_type=Q.F32) for name, a in data.items()}
    if packed:
        names['markov_head.rnn_proj.weight'].ggml_type = Q.Q8_0
    weights = SimpleNamespace(names=names, raw=lambda name: raw, dense=lambda name, rows=...: data[name][rows])
    x = rng.normal(size=inputs).astype('f')
    x[:rank] = 0
    expected = x[2 * rank:2 * rank + width] + (proj.astype('d') @ np.tanh(joint[-rank:].astype('d') @ x
                                                                         + bias[-rank:]) + out_bias)
    rt, blas = get_hip_runtime(), Rocblas.load()
    start = memory_stats()['current_allocated_bytes']
    try:
        with Inkling2DSparkDeviceProjections(weights, runtime=rt, blas=blas, backend=backend) as owner:
            src = owner._scratch('_input', x.nbytes).ptr
            tmp = owner._scratch('_output', (3 * rank + width) * 4).ptr
            dst = tmp + 3 * rank * 4
            rt.memcpy(src, x.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            owner._correct(src, tmp, dst, width, rank)
            actual = np.empty(width, 'f')
            rt.memcpy(actual.ctypes.data, dst, actual.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-6)
    finally:
        blas.close()
    assert memory_stats()['current_allocated_bytes'] == start
