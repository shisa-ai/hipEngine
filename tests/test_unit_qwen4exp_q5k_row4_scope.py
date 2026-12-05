"""Q5_K row4 admission is owned by the measured runner, not the process."""

from types import SimpleNamespace

import pytest

from hipengine.runtime import qwen4_exp_runner as module
from scripts.qwen4exp_halo_box_campaign_ab import _apply_mode, route_scope

LEGACY_ENV = "HIPENGINE_QWEN4_EXP_GROUPED_ROW4_PREFILL"


def _weights(quant="gguf_q5_k"):
    weight = SimpleNamespace(spec=SimpleNamespace(quant_key=quant))
    return {"expert_gate": weight, "expert_up": weight}


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 131, 512])
@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("stale", ["0", "1"])
def test_dispatch_uses_published_choice_with_unchanged_guards(monkeypatch, rows, published, stale):
    monkeypatch.setenv(LEGACY_ENV, stale)
    monkeypatch.setattr(module, "is_registered", lambda key: True)
    assert module.qwen4_exp_grouped_row4_prefill_selected(
        _weights(), rows=rows, backend="fake", published=published,
    ) is (published and rows >= 64)


def test_missing_either_registration_keeps_the_parent(monkeypatch):
    monkeypatch.setattr(module, "is_registered", lambda key: key.quant == "gguf_q5_k")
    weights = _weights()
    weights["expert_up"] = _weights("missing")["expert_up"]
    assert not module.qwen4_exp_grouped_row4_prefill_selected(
        weights, rows=131, backend="fake", published=True)


@pytest.mark.parametrize("overrides,expected", [
    ({}, "gguf_q5_k"),
    ({"quant": "gguf_q6_k"}, "gguf_q6_k"),
    ({"quant": "gguf_q8_0"}, None),
    ({"rows": 63}, None),
    ({"in_features": 640}, None),
    ({"map_ready": False}, None),
    ({"published": False}, None),
])
def test_grouped_k_down_needs_a_current_map_and_supported_shape(monkeypatch, overrides, expected):
    monkeypatch.setattr(module, "is_registered", lambda key: True)
    args = dict(backend="fake", quant="gguf_q5_k", rows=64, in_features=512,
                out_features=2560, experts=512, map_ready=True, published=True)
    args.update(overrides)
    key = module._qwen4_exp_k_grouped_down_key(**args)
    assert (None if key is None else key.quant) == expected
    if key is not None:
        assert key.variant == "selected_grouped_row4_gemv_bf16_bf16_out"
        monkeypatch.setattr(module, "is_registered", lambda key: False)
        assert module._qwen4_exp_k_grouped_down_key(**args) is None


@pytest.mark.parametrize("shape,expected", [
    ({}, "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out"),
    ({"in_features": 768}, "selected_grouped_row4_gemv_bf16_bf16_out"),
    ({"out_features": 2560}, "selected_grouped_row4_gemv_bf16_bf16_out"),
    ({"experts": 512}, "selected_grouped_row4_gemv_bf16_bf16_out"),
    ({"rows": 63}, None),
])
def test_k512_down_reuse_checks_geometry_and_falls_back(monkeypatch, shape, expected):
    monkeypatch.setattr(module, "is_registered", lambda key: "col8" not in key.variant)
    args = dict(backend="fake", quant="gguf_q6_k", rows=259, in_features=512,
                out_features=2048, experts=256, map_ready=True, published=True)
    key = module._qwen4_exp_k_grouped_down_key(**(args | shape))
    assert (key.variant if key else None) == expected
    monkeypatch.setattr(module, "is_registered", lambda key: "dpp" not in key.variant)
    assert module._qwen4_exp_k_grouped_down_key(**args).variant == (
        "selected_grouped_k512_col4_gemv_bf16_bf16_out"
    )
    monkeypatch.setattr(module, "is_registered", lambda key: not any(tile in key.variant for tile in ("col4", "col8")))
    assert module._qwen4_exp_k_grouped_down_key(**args).variant == (
        "selected_grouped_k512_reuse_gemv_bf16_bf16_out"
    )
    monkeypatch.setattr(module, "is_registered", lambda key: "k512" not in key.variant)
    assert module._qwen4_exp_k_grouped_down_key(**args).variant == (
        "selected_grouped_row4_gemv_bf16_bf16_out"
    )


def test_grouped_down_prefers_registered_col8_and_keeps_col4_fallback(monkeypatch):
    col8 = "selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out"
    col4 = "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out"
    coalesced = "selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out"
    keys = {("gguf_q6_k", coalesced), ("gguf_q6_k", col8), ("gguf_q6_k", col4), ("gguf_q5_k", col4)}
    monkeypatch.setattr(module, "is_registered", lambda key: (key.quant, key.variant) in keys)
    args = dict(backend="fake", rows=777, in_features=512, out_features=2048,
                experts=256, map_ready=True, published=True)
    assert module._qwen4_exp_k_grouped_down_key(quant="gguf_q6_k", **args).variant == coalesced
    keys.remove(("gguf_q6_k", coalesced))
    assert module._qwen4_exp_k_grouped_down_key(quant="gguf_q6_k", **args).variant == col8
    assert module._qwen4_exp_k_grouped_down_key(quant="gguf_q5_k", **args).variant == col4
    keys.remove(("gguf_q6_k", col8))
    assert module._qwen4_exp_k_grouped_down_key(quant="gguf_q6_k", **args).variant == col4


@pytest.mark.parametrize("rows,sorted_rows,want_pingpong", [
    (777, True, False), (1023, True, False), (1024, True, True),
    (1025, True, True), (4096, True, True), (4096, False, False),
])
def test_q5k_pingpong_requires_sorted_bulk_rows(monkeypatch, rows, sorted_rows, want_pingpong):
    parent = "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out"
    pingpong = "selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out"
    available = {parent, pingpong}
    monkeypatch.setattr(module, "is_registered", lambda key: key.variant in available)
    args = dict(backend="fake", quant="gguf_q5_k", rows=rows, in_features=512,
                out_features=2048, experts=256, map_ready=True, published=True,
                sorted_top_k=8 if sorted_rows else None)
    assert module._qwen4_exp_k_grouped_down_key(**args).variant == (pingpong if want_pingpong else parent)
    available.remove(pingpong)
    assert module._qwen4_exp_k_grouped_down_key(**args).variant == parent


def test_nested_scopes_restore_each_owner_after_failure():
    owner = SimpleNamespace(q5k_row4_prefill=True)
    neighbor = SimpleNamespace(q5k_row4_prefill=False)
    with pytest.raises(RuntimeError, match="test failure"):
        with module.q5k_row4_prefill(owner, False):
            assert owner.q5k_row4_prefill is False
            with module.q5k_row4_prefill(owner, True):
                assert owner.q5k_row4_prefill is True
                assert neighbor.q5k_row4_prefill is False
            assert owner.q5k_row4_prefill is False
            raise RuntimeError("test failure")
    assert owner.q5k_row4_prefill is True
    assert neighbor.q5k_row4_prefill is False


@pytest.mark.parametrize("mode", ["before", "after"])
def test_campaign_scope_binds_runner_and_leaves_legacy_env_alone(mode):
    owner = SimpleNamespace(q5k_row4_prefill=True)
    env = {LEGACY_ENV: "stale"}
    _apply_mode(mode, environment=env, route_package="q5k-row4")
    assert env == {LEGACY_ENV: "stale"}
    with route_scope("q5k-row4", mode, owner, environment=env):
        assert owner.q5k_row4_prefill is (mode == "after")
        assert env == {LEGACY_ENV: "stale"}
    assert owner.q5k_row4_prefill is True


def test_campaign_scope_requires_owner():
    with pytest.raises(ValueError, match="runner"):
        with route_scope("q5k-row4", "after"):
            pass
