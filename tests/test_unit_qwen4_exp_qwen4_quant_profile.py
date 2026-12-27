"""Qwen4-35B-A3B resolves to its own plan key and inherits the UD production lane.

Auto selection reads the geometry from the header. The Qwen4-35B-A3B key has
its own strict plan (its exact shape-specific routes), and its production plan
inherits the family's UD lane except for the dense projection, which retains
the strict arithmetic to pass the model-quality gate.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine import LLM
from hipengine.models.qwen4_exp import QWEN4_35B_A3B_UD_Q4_K_XL, QWEN4_EXP_GGUF

_FIXTURES = Path(__file__).parent / "fixtures"
_QWEN4_INVENTORY = "qwen4_35b_a3b_ud_q4_k_xl_inventory.json"
_FLASH_NEXT_INVENTORY = "qwen4exp_ud_q4_k_xl_inventory.json"


def _shards(monkeypatch, fixture: str):
    import hipengine.loading as loading

    rows = json.loads((_FIXTURES / fixture).read_text())["tensors"]
    tensors = tuple(SimpleNamespace(name=n, ggml_type=t, shape=tuple(s)) for n, t, s in rows)
    paths = [Path("/renamed/model-1.gguf"), Path("/renamed/model-2.gguf")]
    infos = [
        SimpleNamespace(path=p, architecture=None, metadata={"general.file_type": 15}, tensors=ts)
        for p, ts in zip(paths, ((), tensors))
    ]
    monkeypatch.setattr(loading, "discover_gguf_files", lambda path: paths)
    monkeypatch.setattr(loading, "load_gguf_index", lambda path: infos[paths.index(path)])
    return infos[0]


def test_qwen4_inventory_resolves_to_its_own_quant(monkeypatch) -> None:
    first = _shards(monkeypatch, _QWEN4_INVENTORY)
    llm = LLM("/renamed/model.gguf", backend="cpu_reference")
    llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF

    assert llm.resolved_quant == QWEN4_35B_A3B_UD_Q4_K_XL == "gguf_qwen4_35b_a3b_ud_q4_k_xl"


def test_flash_next_inventory_keeps_its_quant(monkeypatch) -> None:
    first = _shards(monkeypatch, _FLASH_NEXT_INVENTORY)
    llm = LLM("/renamed/model.gguf", backend="cpu_reference")
    llm._weight_index, llm._model_plugin = first, QWEN4_EXP_GGUF

    assert llm.resolved_quant == "gguf_ud_q4_k_xl"


def _assert_qwen4_layout_inherits_the_ud_production_plan():
    from hipengine.generation.qwen4_exp_profiles import register_qwen4_exp_gfx1151_profiles
    from hipengine.kernels import backends

    # Compares profile selection without executing device work.
    backends.selected_device_arches = lambda **kwargs: ("gfx1151",)
    register_qwen4_exp_gfx1151_profiles()

    def engine(quant=QWEN4_35B_A3B_UD_Q4_K_XL, **kwargs):
        llm = LLM("/renamed/model.gguf", backend="hip_gfx1151", quant=quant, **kwargs)
        llm._weight_index = SimpleNamespace(path=Path("/x"), architecture="qwen4exp", metadata={}, tensors=())
        llm._model_plugin = QWEN4_EXP_GGUF
        return llm

    def selected(engine_object):
        return {
            (row["layer"], row["scope"]): row["selected_variant"]
            for row in engine_object.execution_profile_manifest["selections"]
        }

    default = engine()
    production = engine(execution_profile="production")
    assert default.resolved_execution_profile == production.resolved_execution_profile == "production"
    assert selected(default) == selected(production)
    strict = engine(execution_profile="strict")
    fast = engine(execution_profile="fast")
    assert fast.resolved_execution_profile == "fast"
    assert fast.execution_profile_fell_back_to_strict is False
    assert selected(default) == selected(fast)
    assert set(selected(fast)) == set(selected(strict))
    for dtype in ("bf16", "f32"):
        key = ("dense_gemv", f"prefill_rows_ge64_n_ge16_k_multiple32_dense_projection_{dtype}")
        assert selected(production)[key] == "f16_wmma_f32_hidden_f32_out"
        assert selected(strict)[key] == "f32_hidden_f32_out"

    # The UD lane's routed F16 experts and WMMA attention run on top of the
    # Qwen4 exact plan, with the same choices as Flash-Next's UD production.
    changed = {key for key, variant in selected(production).items() if variant != selected(strict)[key]}
    assert ("moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up") in changed
    assert selected(fast)[("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16")] == (
        "wmma_f16_masked_prefill_f32")
    flash_next = engine(quant="gguf_ud_q4_k_xl", execution_profile="production")
    for key in changed:
        if key[1] in {"prefill_rows_512_4096_k2048_n2048_or_8192_dense_bf16",
                      "prefill_rows_512_4096_k2048_n128_or_512_dense_bf16"}:
            assert selected(production)[key] == "f16_wmma_f32_hidden_f32_out"
        else:
            assert selected(production)[key] == selected(flash_next)[key], key

    # batch_invariant has no plan: it is refused, not run as strict.
    with pytest.raises(Exception, match="no batch_invariant execution-profile plan"):
        _ = engine(execution_profile="batch_invariant").resolved_execution_profile


def test_qwen4_layout_inherits_the_ud_production_plan() -> None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, pytest; ns = runpy.run_path(" + repr(__file__) + "); "
            "ns['_assert_qwen4_layout_inherits_the_ud_production_plan']()",
        ],
        check=True,
        timeout=60,
    )


def test_every_declared_geometry_has_a_recognized_ud_layout() -> None:
    from hipengine.loading.qwen4_exp_gguf import QWEN4_EXP_GEOMETRIES

    assert tuple(geometry.name for geometry in QWEN4_EXP_GEOMETRIES) == QWEN4_EXP_GGUF.declared_geometries


def test_a_plan_cannot_bind_to_another_geometrys_artifact() -> None:
    from hipengine.generation import qwen4_exp_profiles as profiles

    def generator(geometry):
        config = SimpleNamespace(geometry=geometry)
        return SimpleNamespace(_resident=SimpleNamespace(plan=SimpleNamespace(config=config)))

    flash_next_plan = SimpleNamespace(manifest={"quant": "gguf_ud_q4_k_xl"})
    qwen4_plan = SimpleNamespace(manifest={"quant": QWEN4_35B_A3B_UD_Q4_K_XL})

    # Each layout binds to its own geometry.
    profiles._check_layout_geometry(generator("qwen3_8_flash_next"), flash_next_plan)
    profiles._check_layout_geometry(generator("qwen4_35b_a3b"), qwen4_plan)

    # An explicit quant is not checked against the artifact, so the plan is.
    with pytest.raises(ValueError, match=r"this artifact is 'qwen4_35b_a3b'.*quant='gguf_qwen4_35b_a3b_ud_q4_k_xl'"):
        profiles._check_layout_geometry(generator("qwen4_35b_a3b"), flash_next_plan)
    with pytest.raises(ValueError, match="this artifact is 'qwen3_8_flash_next'.*quant='gguf_ud_q4_k_xl'"):
        profiles._check_layout_geometry(generator("qwen3_8_flash_next"), qwen4_plan)

    # A generator built on a caller's runner carries no artifact, and a quant
    # that names no declared layout is not geometry-checked.
    profiles._check_layout_geometry(SimpleNamespace(_resident=None), flash_next_plan)
    profiles._check_layout_geometry(generator("qwen4_35b_a3b"), SimpleNamespace(manifest={"quant": "bf16"}))
