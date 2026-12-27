"""Check singleton and physical batch ownership of selected expert kernels."""

from types import SimpleNamespace

import pytest

from hipengine.execution_profiles import ExecutionProfile
from hipengine.generation.qwen4_exp_ar_batch import make_qwen4_exp_ar_batch_runner
from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions
from hipengine.generation.qwen4_exp_profiles import (
    QWEN4_35B_A3B_QUANT,
    register_qwen4_exp_gfx1151_profiles,
)
from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
from hipengine.runtime import qwen4_exp_batch_runner as batch_runner
from hipengine.runtime import qwen4_exp_runner as runner
from tests.test_unit_qwen4_exp_profiles import _resolve
from tests.test_unit_qwen4exp_batch_expert_down_forwarding import _step
from tests.test_unit_qwen4exp_batch_runner import _fake_runner, _install_step_fakes

from hipengine.runtime.gguf_linear import batch_rowtile_session

PARENT = "selected_gemv_bf16_bf16_out"
PACK8 = "selected_pack8_gemv_bf16_bf16_out"
BLOCK = "selected_k512_block_t32_decode_bf16_bf16_out"
QUANTS = frozenset({"gguf_q5_k", "gguf_q6_k"})


@pytest.mark.parametrize("rows", [2, 7, 16, 17])
@pytest.mark.parametrize("gate", [True, False])
def test_selected_batch_pack8_requires_matching_step(rows, gate):
    register_gfx1151_kernels()
    select = (runner._qwen4_exp_selected_gate_decode_variant if gate
              else runner._qwen4_exp_selected_down_decode_variant)
    args = dict(backend="hip_gfx1151", quant="gguf_q5_k" if gate else "gguf_q6_k",
                rows=rows, selected_rows=8 * rows, in_features=2048 if gate else 512,
                out_features=512 if gate else 2048, experts=256)
    if not gate:
        args["published"] = QUANTS
    assert select(**args) == PARENT
    with batch_rowtile_session(rows):
        assert select(**args) == ("selected_batch_pack8_bf16_bf16_out" if rows <= 16 else PARENT)
        for change in ({"selected_rows": rows * 4}, {"in_features": 1024}, {"experts": 512},
                       {"backend": "unregistered"}, {"out_features": 1536}):
            assert select(**(args | change)) == PARENT
    with batch_rowtile_session(rows + 1):
        assert select(**args) == PARENT


@pytest.mark.parametrize("quant", sorted(QUANTS))
@pytest.mark.parametrize("overrides", [
    {}, {"rows": 2}, {"selected_rows": 4}, {"in_features": 768}, {"out_features": 2560},
    {"experts": 512}, {"published": frozenset()},
])
def test_selected_pack8_decode_scope(monkeypatch, quant, overrides):
    registered = []
    # The window kernels cover other quants; Q5_K and Q6_K never register them.
    monkeypatch.setattr(runner, "is_registered", lambda key: (
        "window8" not in key.variant and (registered.append(key) or True)))
    args = dict(backend="test", quant=quant, rows=1, selected_rows=8,
                in_features=512, out_features=2048, experts=256, published=QUANTS)
    expected = PACK8 if "selected_rows" in overrides else PARENT if overrides else BLOCK
    assert runner._qwen4_exp_selected_down_decode_variant(**(args | overrides)) == expected
    assert bool(registered) == (expected != PARENT)
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant == PACK8)
    assert runner._qwen4_exp_selected_down_decode_variant(**args) == PACK8
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert runner._qwen4_exp_selected_down_decode_variant(**args) == PARENT


@pytest.mark.parametrize("overrides", [
    {}, {"rows": 2}, {"selected_rows": 16}, {"in_features": 512},
    {"out_features": 2048}, {"experts": 512}, {"quant": "gguf_q6_k"},
])
def test_q5k_gate_decode_geometry_and_fallback(monkeypatch, overrides):
    monkeypatch.setattr(runner, "is_registered", lambda key: key.quant == "gguf_q5_k")
    args = dict(backend="test", quant="gguf_q5_k", rows=1, selected_rows=8,
                in_features=2048, out_features=512, experts=256)
    fallback = "selected_k2048_dpp_decode_bf16_bf16_out"
    assert runner._qwen4_exp_selected_gate_decode_variant(**(args | overrides)) == (
        PARENT if overrides else "selected_k2048_block_t32_decode_bf16_bf16_out"
    )
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant == fallback)
    assert runner._qwen4_exp_selected_gate_decode_variant(**args) == fallback
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert runner._qwen4_exp_selected_gate_decode_variant(**args) == PARENT


@pytest.mark.parametrize("overrides", [
    {}, {"rows": 2}, {"selected_rows": 16}, {"in_features": 1024},
    {"out_features": 256}, {"experts": 128}, {"up_quant": "gguf_q5_k"},
])
def test_fused_q4_gate_decode_geometry_and_fallback(monkeypatch, overrides):
    parent = "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out"
    native = "selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out"
    args = dict(backend="test", gate_quant="gguf_q4_k", up_quant="gguf_q4_k",
                rows=1, selected_rows=8, in_features=2048, out_features=512, experts=256)
    monkeypatch.setattr(runner, "is_registered", lambda key: key.quant == "gguf_q4_k")
    wanted = parent if overrides else native
    if overrides.keys() & {"rows", "up_quant"}:
        wanted = None
    key = runner._qwen4_exp_fused_gate_decode_key(**(args | overrides))
    assert (key.variant if key is not None else None) == wanted
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant == parent)
    assert runner._qwen4_exp_fused_gate_decode_key(**args).variant == parent
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert runner._qwen4_exp_fused_gate_decode_key(**args) is None


def test_moe_graph_key_includes_pack8_choice():
    keys = []
    scratch = SimpleNamespace(closed=False, runtime=object(),
                              output=SimpleNamespace(ptr=1), selected=object(), routing=object())
    cache = SimpleNamespace(run=lambda key, **kwargs: keys.append(key))
    for choice in (frozenset(), QUANTS, frozenset()):
        runner.run_qwen4_exp_moe(0, {}, scratch=scratch, rows=1, hidden=2048,
                                 ffn=512, experts=256, top_k=8, graph_cache=cache,
                                 graph_key="layer", selected_down_decode_pack8=choice)
    assert keys[0] == keys[2] and keys[0] != keys[1]


def test_batch_owner_carries_choice_to_both_layers_and_keys_replay(monkeypatch):
    _install_step_fakes(monkeypatch)
    batch = _fake_runner(slots=1)
    monkeypatch.setattr(batch_runner, "Qwen4ExpGGUFBatchRunner", lambda *a, **kw: batch)
    generator = SimpleNamespace(
        _resident=object(), backend="hip_gfx1151", selected_down_decode_pack8=QUANTS,
        runner=SimpleNamespace(max_sequence_length=4096, runtime=object()),
    )
    assert make_qwen4_exp_ar_batch_runner(generator, state_slots=1) is batch
    assert batch.selected_down_decode_pack8 == QUANTS
    seen = {}

    def recorder(name):
        def layer(residual_ptr, weights, **kwargs):
            seen[name] = kwargs["selected_down_decode_pack8"], kwargs["graph_key"]
            return SimpleNamespace(ptr=residual_ptr + 0x10)
        return layer

    monkeypatch.setattr(batch_runner, "run_qwen4_exp_batch_gdn_layer", recorder("gdn"))
    monkeypatch.setattr(batch_runner, "run_qwen4_exp_batch_qsa_layer", recorder("qsa"))
    _step(batch, 1)
    first = dict(seen)
    assert first.keys() == {"gdn", "qsa"}
    batch.selected_down_decode_pack8 = frozenset()
    _step(batch, 1)
    for name, (choice, key) in first.items():
        assert choice == QUANTS and seen[name][0] == frozenset()
        assert key is not None and seen[name][1] != key


def test_qwen4_profile_publishes_to_existing_and_serving_runners():
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    for quant, expected in ((QWEN4_35B_A3B_QUANT, QUANTS), ("gguf_q4_k_m", frozenset())):
        resolved = _resolve(ExecutionProfile.STRICT, quant=quant)
        generator = SimpleNamespace(runner=SimpleNamespace())
        resolved.binder(generator, resolved)
        for owner in (generator, generator.runner, _inherit_lane_decisions(generator, SimpleNamespace())):
            assert owner.selected_down_decode_pack8 == expected
        rows = [r for r in resolved.manifest["selections"]
                if r["scope"].startswith("qwen4exp_c1_routed_down_pack8_")]
        assert {r["registry_quant"] for r in rows} == expected
        assert all(r["selected_variant"] == BLOCK and r["strict_fallback_variant"] == PACK8 for r in rows)


@pytest.mark.parametrize("rows", [1, 4, 9])
def test_published_quant_uses_the_window_kernels_at_any_row_count(monkeypatch, rows):
    gemv = "selected_window8_t32_gemv_bf16_bf16_out"
    dual = "selected_dual_silu_window8_t32_gemv_bf16_bf16_out"
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant in (gemv, dual))
    shape = dict(backend="test", rows=rows, selected_rows=8 * rows, experts=256)
    down = dict(quant="gguf_iq3_s", in_features=512, out_features=2048, **shape)
    gate = dict(gate_quant="gguf_iq3_s", up_quant="gguf_iq3_s",
                in_features=2048, out_features=512, **shape)
    published = frozenset({"gguf_iq3_s"})
    assert runner._qwen4_exp_selected_down_decode_variant(**down, published=published) == gemv
    assert runner._qwen4_exp_fused_gate_decode_key(**gate, published=published).variant == dual
    assert runner._qwen4_exp_selected_down_decode_variant(**down, published=frozenset()) == PARENT
    assert runner._qwen4_exp_fused_gate_decode_key(**gate) is None
    assert runner._qwen4_exp_fused_gate_decode_key(
        **(gate | {"up_quant": "gguf_iq4_xs"}), published=published) is None
