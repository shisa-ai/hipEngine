from types import SimpleNamespace

import pytest

from hipengine.runtime import qwen4_exp_runner as runner


@pytest.mark.parametrize('rows,k,n,layout,registered,expected', [
    (1, 2048, 32, 'dense_f32', True, True),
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
