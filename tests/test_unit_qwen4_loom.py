"""Only the bound prefill owner may select the bundled raw projection."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hipengine.runtime import qwen4_exp_runner as runner
from hipengine.runtime.gguf_linear import record_gguf_linear_dispatch


def test_packaged_matrix_source(tmp_path, monkeypatch):
    from hipengine.kernels.hip_gfx1100.quant.loom_q8 import _source
    monkeypatch.chdir(tmp_path)
    source = _source(2048, 8192)
    assert 'kernel.def target(@wave) @hipengine_q8' in source
    assert 'template.def<@pfmoe.q8_f16.tile_128x256>' in source
    assert 'template.def<@tensor.matrix.store_bf16_wave32>' in source


def test_loom_prefill_scope(monkeypatch):
    native, loom = Mock(), Mock()
    monkeypatch.setattr(runner, 'launch_gguf_linear', native)
    monkeypatch.setattr(runner, 'resolve', lambda **key: loom)
    runtime = object()
    owner = NS(loom_q8_enabled=True, backend='hip_gfx1100', runtime=runtime)
    weight = NS(backend=owner.backend, spec=NS(layout=runner.LAYOUT_RAW_GGUF,
                quant_key='gguf_q8_0', source=NS(shape=(8192, 2048))),
                allocation=lambda name: NS(tensor=NS(ptr=5)))
    factory = Mock(return_value=NS(backend=owner.backend, runtime=runtime))
    monkeypatch.setattr(runner, 'LoomQ8', factory)

    def project(rows, k=2048, n=8192):
        weight.spec.source.shape = (n, k)
        runner._prefill_projection(weight, 1, 2, rows, k, n,
            activation_dtype=runner.GGUF_ACTIVATION_F32, output_dtype=runner.GGUF_OUTPUT_F32,
            stream=7, runtime=runtime)

    project(512)
    with runner._loom_prefill(owner, 512):
        weight.spec.layout = 'packed'
        project(512)
        weight.spec.layout = runner.LAYOUT_RAW_GGUF
    factory.assert_not_called()
    with record_gguf_linear_dispatch() as records, runner._loom_prefill(owner, 512):
        for rows in (1023, 1024, 1025, 1536):
            project(rows, 4096, 2048)
        for rows in (1, 127, 128, 129, 2033, 2047, 2048, 2049, 4096, 4097):
            project(rows)
        weight.spec.layout = 'packed'
        project(512)
        weight.spec.layout = runner.LAYOUT_RAW_GGUF
        weight.spec.quant_key = 'gguf_q5_k'
        project(512)
        weight.spec.quant_key = 'gguf_q8_0'
        with runner._loom_prefill(NS(loom_q8_enabled=False), 512):
            project(512)
        project(512)
    project(512)
    assert [r['rows'] for r in records] == [1023, 128, 129, 2033, 2047, 512]
    assert all(r['key']['variant'] == 'loom_q8_128x256_f32_f32_out' for r in records)
    assert native.call_count == 15 and loom.call_count == 6
    factory.assert_called_once()
    loom.assert_called_with(1, 5, 2, 512, 2048, 8192, stream=7, runtime=runtime,
                            library=factory.return_value)
    with pytest.raises(RuntimeError, match='runtime'):
        with runner._loom_prefill(owner, 512):
            runtime = object()
            project(512)
