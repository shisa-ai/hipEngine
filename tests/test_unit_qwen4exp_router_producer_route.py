"""Router producer selection and strict-fallback contract."""

from __future__ import annotations

import pytest

from hipengine.generation import qwen4_exp_profiles as profiles
from hipengine.runtime import qwen4_exp_runner as runner

_ENV = "HIPENGINE_QWEN4_EXP_ROUTER_VARIANT"


def test_named_variants_agree_between_profile_and_runner() -> None:
    assert profiles._ROUTER_TILE4_VARIANT == runner._ROUTER_PRODUCER_TILE4_VARIANT
    assert profiles._ROUTER_WARP_REDUCE_VARIANT == runner._ROUTER_PRODUCER_WARP_REDUCE_VARIANT
    assert profiles._ROUTER_DPP_VARIANT == runner._ROUTER_PRODUCER_DPP_VARIANT


def test_profile_selects_shipped_tile_by_default(monkeypatch) -> None:
    monkeypatch.setenv(_ENV, profiles._ROUTER_WARP_REDUCE_VARIANT)
    assert profiles._selected_router_producer_variant() == profiles._ROUTER_TILE4_VARIANT


def test_ud_production_selects_dpp_by_default_with_parent_rollback(monkeypatch) -> None:
    monkeypatch.setenv(_ENV, profiles._ROUTER_TILE4_VARIANT)
    assert profiles._selected_router_producer_variant(recovery=True) == profiles._ROUTER_DPP_VARIANT


def test_runner_uses_the_linear_path_below_two_rows(monkeypatch) -> None:
    for rows in (0, 1):
        for value in (None, profiles._ROUTER_WARP_REDUCE_VARIANT, profiles._ROUTER_DPP_VARIANT):
            monkeypatch.setenv(_ENV, profiles._ROUTER_DPP_VARIANT)
            assert runner._qwen4_exp_router_producer_variant(rows, requested=value) is None


def test_runner_defaults_to_the_shipped_tile(monkeypatch) -> None:
    monkeypatch.setenv(_ENV, runner._ROUTER_PRODUCER_WARP_REDUCE_VARIANT)
    assert runner._qwen4_exp_router_producer_variant(2) == runner._ROUTER_PRODUCER_TILE4_VARIANT


def test_runner_selects_the_named_producer(monkeypatch) -> None:
    monkeypatch.setenv(_ENV, runner._ROUTER_PRODUCER_TILE4_VARIANT)
    assert runner._qwen4_exp_router_producer_variant(
        1024, requested=runner._ROUTER_PRODUCER_WARP_REDUCE_VARIANT,
    ) == runner._ROUTER_PRODUCER_WARP_REDUCE_VARIANT


def test_runner_selects_the_dpp_producer(monkeypatch) -> None:
    monkeypatch.setenv(_ENV, runner._ROUTER_PRODUCER_TILE4_VARIANT)
    assert runner._qwen4_exp_router_producer_variant(
        1024, requested=runner._ROUTER_PRODUCER_DPP_VARIANT,
    ) == runner._ROUTER_PRODUCER_DPP_VARIANT


@pytest.mark.parametrize('rows,k,n,available,fast', [
    (1,2048,256,True,False), (32,2048,256,True,False), (33,2048,256,True,True),
    (777,2048,256,True,True), (4096,2048,256,True,True), (4097,2048,256,True,False),
    (777,2560,256,True,False), (777,2048,512,True,False), (777,2048,256,False,False),
])
def test_fixed_router_replaces_only_supported_tile4(rows, k, n, available, fast, monkeypatch):
    parent = runner._ROUTER_PRODUCER_TILE4_VARIANT
    variant = 'f32_hidden_k2048_e256_vector_dpp_exact'
    monkeypatch.setattr(runner, 'is_registered', lambda key: available and key.variant == variant)
    select = runner._qwen4_exp_router_geometry_variant
    assert select(parent, 'mock', rows, k, n) == (variant if fast else parent)
    assert select(runner._ROUTER_PRODUCER_DPP_VARIANT, 'mock', rows, k, n) == runner._ROUTER_PRODUCER_DPP_VARIANT
    assert select(None, 'mock', rows, k, n) is None


def test_runner_rejects_an_unrecognized_variant() -> None:
    with pytest.raises(ValueError, match="router_producer_variant"):
        runner._qwen4_exp_router_producer_variant(1024, requested="f32_hidden_not_a_variant")


def _router_selection(selections) -> object:
    matches = [s for s in selections if s.layer == "router_logits"]
    assert len(matches) == 1
    return matches[0]


def test_strict_stays_pinned_to_the_exact_parent() -> None:
    strict = _router_selection(profiles._strict_selections())
    assert strict.selected_variant == profiles._ROUTER_TILE4_VARIANT
    assert strict.selected_variant != profiles._ROUTER_WARP_REDUCE_VARIANT
    assert strict.selected_variant != profiles._ROUTER_DPP_VARIANT


def test_ud_production_promotes_dpp_and_keeps_the_exact_fallback() -> None:
    production = _router_selection(profiles._production_selections(recovery=True))
    assert production.selected_variant == profiles._ROUTER_UD_LOGITS_SELECTED_VARIANT
    assert production.selected_variant == profiles._ROUTER_DPP_VARIANT
    assert production.strict_fallback_variant == profiles._ROUTER_TILE4_VARIANT
    assert production.evidence_artifact.endswith("qwen4exp-router-dpp/README.md")


def test_q4_k_m_production_router_is_unchanged() -> None:
    production = _router_selection(profiles._production_selections())
    assert production.selected_variant == profiles._ROUTER_TILE4_VARIANT
