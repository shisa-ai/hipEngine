"""An MTP head found beside a target is not a request when no provider supports it.

A model whose speculative provider is not registered for the loaded layout
(for example a new storage layout of a known architecture) must still generate
plainly. The decline applies only to automatic discovery: a requested provider
keeps failing by name.
"""

from __future__ import annotations

import pytest

from hipengine import llm
from hipengine.models.qwen4_exp import QWEN4_35B_A3B_UD_Q4_K_XL
from hipengine.speculative.registry import (
    resolve_speculative_provider,
    resolve_speculative_provider_candidate_budget,
    speculative_provider_registered,
)

_TARGET = dict(provider="qwen4_exp_mtp", target_model="qwen4_exp_gguf", backend="hip_gfx1151")


def test_registration_is_asked_with_the_resolvers_lookup() -> None:
    assert speculative_provider_registered(**_TARGET, quant="gguf_ud_q4_k_xl") is True
    assert speculative_provider_registered(**_TARGET, quant=QWEN4_35B_A3B_UD_Q4_K_XL) is True
    assert speculative_provider_registered(**_TARGET, quant="unregistered_layout") is False
    assert speculative_provider_registered(
        **{**_TARGET, "provider": "no_such_provider"}, quant="gguf_ud_q4_k_xl"
    ) is False


def test_an_unregistered_discovered_head_is_declined_with_a_reason() -> None:
    reason = llm._automatic_provider_decline_reason(
        requested=False, **_TARGET, quant="unregistered_layout"
    )

    assert reason == "no speculative provider registered for this model, backend, and quantization"


def test_a_registered_discovered_head_and_any_request_are_never_declined() -> None:
    assert llm._automatic_provider_decline_reason(
        requested=False, **_TARGET, quant="gguf_ud_q4_k_xl"
    ) is None
    assert llm._automatic_provider_decline_reason(
        requested=True, **_TARGET, quant="unregistered_layout"
    ) is None


@pytest.mark.parametrize("resolve", [resolve_speculative_provider, resolve_speculative_provider_candidate_budget])
def test_a_requested_provider_still_fails_by_name(resolve) -> None:
    with pytest.raises(KeyError, match="unregistered speculative provider.*qwen4_exp_mtp"):
        resolve(provider="qwen4_exp_mtp", **{k: v for k, v in _TARGET.items() if k != "provider"},
                quant="unregistered_layout")


@pytest.mark.parametrize("tiled, variant, drafts", [
    (True, "qwen4exp_gdn_rowsplit_prefill", True),
    (True, None, False),  # The default tiled kernel keeps only the last state.
    (False, "qwen4exp_gdn_rowsplit_prefill", False),
    (False, None, False),  # The strict plan.
])
def test_a_profile_that_cannot_take_a_draft_back_says_so(tiled, variant, drafts) -> None:
    from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator

    generator = Qwen4ExpGGUFTextGenerator.__new__(Qwen4ExpGGUFTextGenerator)
    generator.backend = "hip_gfx1151"
    generator.gdn_colwarps_prefill, generator.gdn_tile16_variant = tiled, variant
    reason = generator.speculative_decline_reason
    assert reason is None if drafts else "cannot be taken back" in reason
