"""Two-wave Q4 physical admission follows backend geometry, not old env."""
import pytest
from hipengine.kernels.hip_gfx1100.quant import gguf_k_t16_selected_prefill as kernels
from hipengine.kernels.hip_gfx1100.quant import gguf_t16_selected_gemv as gemv
from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
from hipengine.kernels.registry import resolve


def test_exact_q4_verify_geometry_is_backend_local(monkeypatch):
    gemv.register_gguf_t16_selected_gemv_kernels()
    register_gfx1151_kernels(replace=True)
    key = dict(layer='linear', quant='gguf_q4_k_t16_v1', variant='dense_rowtile_gemv_bf16_bf16_out')
    assert resolve(backend='hip_gfx1151', **key) is gemv.gguf_q4_k_t16_dense_rowtile_bf16_bf16_out
    launch = resolve(backend='hip_gfx1100', **key)
    assert launch is gemv.gguf_q4_k_t16_verify_bf16_bf16_out
    calls = []
    for leaf in ('rowtile', 'rowtile16_w2', 'rowtile_col4'):
        monkeypatch.setattr(gemv, f'gguf_q4_k_t16_dense_{leaf}_bf16_bf16_out',
                            lambda *args, name=leaf, **kw: calls.append((name, args, kw)))
    for rows, outputs, expected in (
        (2, 256, 'rowtile_col4'), (5, 1024, 'rowtile_col4'),
        (3, 1040, 'rowtile'), (4, 1040, 'rowtile16_w2'),
        (5, 19968, 'rowtile16_w2'), (7, 6656, 'rowtile16_w2'), (8, 4096, 'rowtile16_w2'),
    ):
        args = (1, 2, 3, rows, 6656, outputs)
        launch(*args, stream=42)
        assert calls.pop() == (expected, args, {'stream': 42})


@pytest.mark.parametrize('value', ['0', 'invalid'])
def test_retired_w2_flag_preserves_admitted_leaf(monkeypatch, value):
    monkeypatch.setenv('HIPENGINE_GGUF_Q4_T16_ROWTILE16_W2', value)
    if hasattr(kernels, '_Q4_ROWTILE16_W2_RESOLVED'):
        monkeypatch.setattr(kernels, '_Q4_ROWTILE16_W2_RESOLVED', None)
    assert kernels._q4_physical_rowtile(6, (6144, 5120)) is (
        kernels.gguf_q4_k_t16_dense_rowtile16_w2_bf16_bf16_out)
    assert kernels._q4_physical_rowtile(5, (6144, 5120)) is (
        kernels.gguf_q4_k_t16_dense_rowtile_bf16_bf16_out)
