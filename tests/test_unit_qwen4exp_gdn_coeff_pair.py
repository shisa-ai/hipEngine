from types import SimpleNamespace

import pytest

from hipengine.runtime import qwen4_exp_runner as runner


@pytest.mark.parametrize('rows', [1, 2, 3, 4, 5, 17])
def test_gdn_verify_inputs_admission(monkeypatch, rows):
    def weight(layout, quant, n):
        spec = SimpleNamespace(layout=layout, quant_key=quant, source=SimpleNamespace(shape=(n, 2048)))
        return SimpleNamespace(backend='hip_gfx1100', spec=spec)

    weights = {
        'attn_qkv': weight(runner.LAYOUT_RAW_GGUF, 'gguf_q8_0', 8192),
        'attn_gate': weight(runner.LAYOUT_RAW_GGUF, 'gguf_q8_0', 4096),
        'ssm_alpha': weight(runner.LAYOUT_DENSE_F32, 'f32', 32),
        'ssm_beta': weight(runner.LAYOUT_DENSE_F32, 'f32', 32),
    }
    select = runner._gdn_verify_inputs_kernel
    args = (weights, rows, 2048, 8192, 4096, 32)
    kernel = object()
    monkeypatch.setattr(runner, 'resolve', lambda **kw: kernel)
    monkeypatch.setattr(runner, 'is_registered', lambda key: False)
    assert select(*args) is None
    monkeypatch.setattr(runner, 'is_registered', lambda key: key.quant == 'gguf_q8_0')
    assert select(*args) is (kernel if 2 <= rows <= 4 else None)
    assert select(*args, single_decode=True) is (kernel if rows == 1 else None)
    assert select(weights, rows, 2048, 4096, 4096, 32) is None
    for owner, attr, value in ((weights['attn_gate'].spec, 'quant_key', 'gguf_q5_k'),
                               (weights['attn_qkv'].spec, 'layout', 'packed'),
                               (weights['ssm_alpha'].spec, 'layout', 'packed'),
                               (weights['ssm_beta'], 'backend', 'other'),
                               (weights['ssm_beta'].spec.source, 'shape', (32, 1024))):
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, value)
            assert select(*args) is None


def test_gfx1100_registers_exact_coefficient_pair():
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import qwen4_gdn_coeff_pair_f32
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels

    register_qwen4_exp_kernels()
    assert runner.resolve(backend='hip_gfx1100', layer='linear_pair', quant='f32',
                          variant=runner.QWEN4_GDN_COEFF_PAIR_VARIANT) is qwen4_gdn_coeff_pair_f32


@pytest.mark.parametrize('rows,k,n,layout,registered,expected', [
    (1, 2048, 32, 'dense_f32', True, True),
    (511, 2048, 32, 'dense_f32', True, False),
    (512, 2048, 32, 'dense_f32', True, True),
    (777, 2048, 32, 'dense_f32', True, True),
    (4096, 2048, 32, 'dense_f32', True, True),
    (4097, 2048, 32, 'dense_f32', True, False),
    (7, 2048, 32, 'dense_f32', True, False),
    (777, 2048, 48, 'dense_f32', True, False),
    (777, 2560, 32, 'dense_f32', True, False),
    (777, 2048, 32, 'raw_gguf', True, False),
    (777, 2048, 32, 'dense_f32', False, False),
])
def test_gdn_coeff_pair_admission(monkeypatch, rows, k, n, layout, registered, expected):
    from hipengine.loading.qwen4_exp_materialize import LAYOUT_DENSE_F32

    if layout == 'dense_f32':
        layout = LAYOUT_DENSE_F32
    calls = []
    def weight(ptr):
        spec = SimpleNamespace(layout=layout, quant_key='f32', source=SimpleNamespace(shape=(n, k)))
        return SimpleNamespace(backend='hip_gfx1151', spec=spec,
                               allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=ptr)))

    monkeypatch.setattr(runner, 'is_registered', lambda key: registered)
    monkeypatch.setattr(runner, 'resolve', lambda **kw: lambda *a, **kw: calls.append((a, kw)))
    runtime = object()
    assert runner.try_qwen4_exp_gdn_coeff_pair(
        weight(0x2000), weight(0x3000), 0x1000, 0x4000, 0x5000,
        rows, k, n, stream=17, runtime=runtime,
    ) is expected
    assert calls == ([((0x1000, 0x2000, 0x3000, 0x4000, 0x5000, rows),
                       dict(stream=17, runtime=runtime))] if expected else [])
