"""Cold artifact selection follows geometry and tensor types, never file metadata or identity."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine import LLM
from hipengine.models.qwen4_exp import QWEN4_EXP_GGUF


def _shards(monkeypatch, *, mutation=None):
    import hipengine.loading as loading

    rows = json.loads((Path(__file__).parent / 'fixtures/qwen4exp_ud_q4_k_xl_inventory.json').read_text())['tensors']
    if mutation:
        mutation(rows)
    tensors = tuple(SimpleNamespace(name=n, ggml_type=t, shape=tuple(s)) for n, t, s in rows)
    paths = [Path('/renamed/model-1.gguf'), Path('/renamed/model-2.gguf')]
    infos = [SimpleNamespace(path=p, architecture='qwen4exp', metadata={'general.file_type': 15}, tensors=ts)
             for p, ts in zip(paths, ((), tensors))]
    monkeypatch.setattr(loading, 'discover_gguf_files', lambda path: paths)
    monkeypatch.setattr(loading, 'load_gguf_index', lambda path: infos[paths.index(path)])
    return infos[0], infos


def test_auto_quant_uses_all_shards_not_filename_or_file_type(monkeypatch):
    first, infos = _shards(monkeypatch)
    # Real split GGUFs may store architecture only in the empty first shard.
    infos[1].architecture = None
    llm = LLM('/renamed/model.gguf', backend='cpu_reference')
    llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF
    assert llm.resolved_quant == 'gguf_ud_q4_k_xl'
    assert llm.quant == 'auto'


def _embedding(rows):
    return next(row for row in rows if row[0] == 'token_embd.weight')


@pytest.mark.parametrize('mutation', [
    lambda rows: rows.pop(0),
    lambda rows: _embedding(rows).__setitem__(1, 30),
    lambda rows: rows.append(list(rows[0])),
    lambda rows: next(r for r in rows if r[0] == 'blk.11.attn_q.weight').__setitem__(1, 14),
])
def test_auto_quant_follows_capability_not_inventory_identity(monkeypatch, mutation):
    # A different tensor inventory in the same geometry and expert storage
    # class inherits the family plan: no digest or known-good list decides.
    first, _ = _shards(monkeypatch, mutation=mutation)
    assert QWEN4_EXP_GGUF.resolve_default_quant(first, model_path='/renamed/model.gguf') == 'gguf_ud_q4_k_xl'


def test_flash_next_without_q5_1_down_experts_selects_the_q4_k_m_plan(monkeypatch):
    def all_q6_k_down(rows):
        for row in rows:
            if row[0].endswith('.ffn_down_exps.weight'):
                row[1] = 14
    first, _ = _shards(monkeypatch, mutation=all_q6_k_down)
    assert QWEN4_EXP_GGUF.resolve_default_quant(first, model_path='/renamed/model.gguf') == 'gguf_q4_k_m'


def test_an_undeclared_geometry_needs_an_explicit_quant(monkeypatch):
    first, _ = _shards(monkeypatch, mutation=lambda rows: _embedding(rows)[2].__setitem__(1, 3072))
    llm = LLM('/renamed/model.gguf')
    llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF
    with pytest.raises(ValueError, match='hidden size 3072.*explicit quant'):
        _ = llm.resolved_quant
    assert llm._resolved_quant is None


def test_explicit_quant_does_not_infer_or_override(monkeypatch):
    first, _ = _shards(monkeypatch, mutation=lambda rows: rows.clear())
    llm = LLM('/renamed/model.gguf', quant='gguf_q4_k_m')
    llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF
    assert llm.resolved_quant == 'gguf_q4_k_m'


def _assert_auto_and_explicit_ud_select_identical_profile_manifest(monkeypatch):
    from hipengine.generation.qwen4_exp_profiles import register_qwen4_exp_gfx1151_profiles
    from hipengine.kernels import backends

    # This fixture compares profile selection without executing device work.
    monkeypatch.setattr(backends, 'selected_device_arches', lambda **kwargs: ('gfx1151',))
    register_qwen4_exp_gfx1151_profiles()
    first, _ = _shards(monkeypatch)
    engines = [LLM('/renamed/model.gguf', backend='hip_gfx1151', quant=q)
               for q in ('auto', 'gguf_ud_q4_k_xl')]
    for llm in engines:
        llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF
    assert engines[0].resolved_execution_profile == 'production'
    assert engines[0].execution_profile_manifest == engines[1].execution_profile_manifest
    assert engines[0].execution_profile_manifest_sha256 == engines[1].execution_profile_manifest_sha256


def test_auto_and_explicit_ud_select_identical_profile_manifest():
    import subprocess
    import sys

    subprocess.run([sys.executable, '-c',
        "import runpy, pytest; ns = runpy.run_path(" + repr(__file__) + "); "
        "ns['_assert_auto_and_explicit_ud_select_identical_profile_manifest'](pytest.MonkeyPatch())"
    ], check=True, timeout=60)


def test_mixed_architecture_shards_fail_closed(monkeypatch):
    first, infos = _shards(monkeypatch)
    infos[1].architecture = 'other'
    with pytest.raises(ValueError, match='explicit.*quant'):
        QWEN4_EXP_GGUF.resolve_default_quant(first, model_path='/renamed/model.gguf')
