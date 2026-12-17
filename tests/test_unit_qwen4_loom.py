"""Only the bound prefill owner may select the external raw projection."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hipengine.runtime import qwen4_exp_runner as runner
from hipengine.runtime.gguf_linear import record_gguf_linear_dispatch


def test_loom_prefill_scope(monkeypatch):
    native, loom = Mock(), Mock()
    monkeypatch.setattr(runner, 'launch_gguf_linear', native)
    monkeypatch.setattr(runner, 'resolve', lambda **key: loom)
    runtime = object()
    owner = NS(loom_package='trusted', backend='hip_gfx1100', runtime=runtime)
    weight = NS(backend=owner.backend, spec=NS(layout=runner.LAYOUT_RAW_GGUF,
                quant_key='gguf_q8_0', source=NS(shape=(8192, 2048))),
                allocation=lambda name: NS(tensor=NS(ptr=5)))
    factory = Mock(return_value=NS(backend=owner.backend, runtime=runtime))
    monkeypatch.setattr(runner, 'LoomQ8', factory)

    def project(rows):
        runner._prefill_projection(weight, 1, 2, rows, 2048, 8192,
            activation_dtype=runner.GGUF_ACTIVATION_F32, output_dtype=runner.GGUF_OUTPUT_F32,
            stream=7, runtime=runtime)

    project(512)
    with runner._loom_prefill(owner, 512):
        weight.spec.layout = 'packed'
        project(512)
        weight.spec.layout = runner.LAYOUT_RAW_GGUF
    factory.assert_not_called()
    with record_gguf_linear_dispatch() as records, runner._loom_prefill(owner, 512):
        for rows in (1, 127, 128, 129, 2033, 4096, 4097):
            project(rows)
        weight.spec.layout = 'packed'
        project(512)
        weight.spec.layout = runner.LAYOUT_RAW_GGUF
        weight.spec.quant_key = 'gguf_q5_k'
        project(512)
        weight.spec.quant_key = 'gguf_q8_0'
        with runner._loom_prefill(NS(loom_package=None), 512):
            project(512)
        project(512)
    project(512)
    assert [r['rows'] for r in records] == [128, 129, 2033, 4096, 512]
    assert all(r['key']['variant'] == 'loom_q8_128x256_f32_f32_out' for r in records)
    assert native.call_count == 9 and loom.call_count == 5
    factory.assert_called_once()
    loom.assert_called_with(1, 5, 2, 512, 2048, 8192, stream=7, runtime=runtime,
                            library=factory.return_value)
    owner.loom_package = 'other'
    with pytest.raises(RuntimeError, match='package'):
        with runner._loom_prefill(owner, 512):
            project(512)
    owner.loom_package = 'trusted'
    with pytest.raises(RuntimeError, match='runtime'):
        with runner._loom_prefill(owner, 512):
            runtime = object()
            project(512)
