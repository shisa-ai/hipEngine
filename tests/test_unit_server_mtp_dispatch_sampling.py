"""The MTP batch route must not silently drop a request's thinking budget.

``_mtp_dispatch_sampling`` decides what the dispatched batch carries, and the
policy decides which form of the request the route is meant to serve:

- ``hint`` asks for the raw-argmax-exact form, so the sampler-level budget fields
  are cleared while the rendered prompt keeps its thinking hints;
- ``hard`` asks for the budget, which the sampled route applies per row.

The dispatch used to relax unconditionally. That was invisible while the hard
policy refused the route, and it served a live ``--speculative-mtp-thinking
hard`` request with its budget silently dropped once the sampled route began
serving one. A "sampled mode" condition cannot separate the two policies -- a
hint request is sampled too once the route is chosen -- so the policy itself is
what the dispatch reads.
"""

from __future__ import annotations

import pytest

from hipengine.generation.sampling import (
    relax_thinking_budget_for_mtp,
    speculative_serving_sampling_mode,
)
from hipengine.llm import SamplingParams
from hipengine.server.speculation_routing import _mtp_dispatch_sampling


def _budget(**overrides) -> SamplingParams:
    values = {
        "temperature": 0.0,
        "thinking_close_token_ids": (7,),
        "thinking_hard_token_cap": 8,
    }
    values.update(overrides)
    return SamplingParams(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"temperature": 0.7},
        {"eos_token_id": 2},
        {"logprobs": True, "top_logprobs": 3},
        {"stop_token_ids": (5,)},
        {"temperature": 0.7, "repetition_penalty": 1.2},
    ],
)
def test_the_hard_policy_keeps_the_budget_in_every_servable_shape(overrides) -> None:
    params = _budget(**overrides)
    dispatched = _mtp_dispatch_sampling(params, thinking_policy="hard")
    assert dispatched is params
    assert dispatched.thinking_hard_token_cap == 8
    assert dispatched.thinking_close_token_ids == (7,)


def test_the_hint_policy_still_relaxes_the_budget() -> None:
    params = _budget()
    dispatched = _mtp_dispatch_sampling(params, thinking_policy="hint")
    assert dispatched is not params
    assert dispatched == relax_thinking_budget_for_mtp(params)
    assert dispatched.thinking_hard_token_cap is None
    assert dispatched.thinking_close_token_ids == ()
    # The request still samples through the route the hint policy chose for it.
    assert speculative_serving_sampling_mode(params) == "sampled"


def test_an_unset_policy_keeps_the_previous_relaxation() -> None:
    params = _budget()
    assert _mtp_dispatch_sampling(params) == relax_thinking_budget_for_mtp(params)


def test_a_request_without_enforcement_is_returned_unchanged() -> None:
    params = SamplingParams(temperature=0.7)
    assert _mtp_dispatch_sampling(params, thinking_policy="hard") is params
    assert _mtp_dispatch_sampling(params, thinking_policy="hint") is params


def test_hint_keeps_the_budget_when_json_forcing_needs_its_phase() -> None:
    # Live gfx1151 Qwen3.8-27B: a JSON-schema request on the automatic MTP
    # route had its budget relaxed, which also dropped the reasoning-phase
    # tracker that keeps JSON forcing out of the template-opened <think>.
    # JSON was forced from token 0 and failed the schema (17 tokens), while
    # the same request without MTP reasoned and answered valid JSON.
    params = _budget(json_object_close_forcing=True)
    assert relax_thinking_budget_for_mtp(params) is params
    assert _mtp_dispatch_sampling(params, thinking_policy="hint") is params


def test_hint_keeps_the_budget_a_required_tool_call_waits_on() -> None:
    # Tokens queued for after thinking are invalid without its phase tracker,
    # so relaxing the budget turned `tool_choice: required` into a 400.
    params = _budget(post_thinking_forced_tokens_pending=(41, 42))
    assert _mtp_dispatch_sampling(params, thinking_policy="hint") is params


def test_hint_still_relaxes_without_an_answer_phase_constraint() -> None:
    # Validate the other side: the same budget without a phase-dependent
    # constraint is still relaxed for the raw-argmax route.
    params = _budget(json_object_close_forcing=False)
    assert relax_thinking_budget_for_mtp(params).thinking_hard_token_cap is None


class _Provider:
    def __init__(self, capabilities):
        self.speculative_capabilities = capabilities


@pytest.mark.parametrize(("configured", "requested", "capabilities", "expected"), [
    # auto: a provider that verifies the budget serves it on MTP, so keep it.
    ("auto", None, {"processed_target_verification": True,
                    "supported_sampling_fields": ["temperature", "thinking_budget"]}, "hard"),
    ("hint", "auto", {"processed_target_verification": True,
                      "supported_sampling_fields": ["thinking_budget"]}, "hard"),
    # Declaring processed verification without the budget field: relax.
    ("auto", None, {"processed_target_verification": True,
                    "supported_sampling_fields": ["temperature"]}, "hint"),
    # A field list without processed verification declares nothing.
    ("auto", None, {"processed_target_verification": False,
                    "supported_sampling_fields": ["thinking_budget"]}, "hint"),
    ("auto", None, {}, "hint"),
    # An explicit policy is honored as given, whatever the provider declares.
    ("hint", None, {"processed_target_verification": True,
                    "supported_sampling_fields": ["thinking_budget"]}, "hint"),
    ("auto", "hint", {"processed_target_verification": True,
                      "supported_sampling_fields": ["thinking_budget"]}, "hint"),
    ("hard", None, {}, "hard"),
    ("auto", "hard", {}, "hard"),
])
def test_thinking_policy_resolves_auto_by_provider_capability(configured, requested, capabilities, expected):
    from types import SimpleNamespace

    from hipengine.server.speculation_routing import _request_speculative_mtp_thinking

    config = SimpleNamespace(speculative_mtp_thinking=configured)
    request = SimpleNamespace(
        speculative_mtp=None if requested is None else {"enabled": True, "thinking": requested}
    )
    assert _request_speculative_mtp_thinking(
        config, request, sampling=SamplingParams(), engine=_Provider(capabilities)
    ) == expected
    # Without a loaded engine auto has nothing to verify with: relax.
    named = requested or configured
    assert _request_speculative_mtp_thinking(config, request, sampling=SamplingParams()) == ("hint" if named == "auto" else named)


class _AttachedHeadEngine:
    """An LLM whose generator attached its MTP head itself: no named provider."""

    speculative_capabilities: dict = {}

    def __init__(self, verifier):
        self.speculative_mtp_verifier_capabilities = verifier


def test_hint_reads_a_self_attached_head_verifier():
    from types import SimpleNamespace

    from hipengine.server.speculation_routing import _request_speculative_mtp_thinking

    config = SimpleNamespace(speculative_mtp_thinking="auto")
    request = SimpleNamespace(speculative_mtp=None)
    verifier = {"processed_target_verification": True, "supported_sampling_fields": ["thinking_budget"]}
    assert _request_speculative_mtp_thinking(
        config, request, sampling=SamplingParams(), engine=_AttachedHeadEngine(verifier)
    ) == "hard"
    assert _request_speculative_mtp_thinking(
        config, request, sampling=SamplingParams(), engine=_AttachedHeadEngine({})
    ) == "hint"


def test_llm_verifier_capabilities_never_load_and_cover_attached_heads():
    from hipengine.llm import LLM

    llm = object.__new__(LLM)
    llm._text_generator = None
    assert llm.speculative_mtp_verifier_capabilities == {}

    class _Generator:
        def speculative_capabilities(self):
            return {"processed_target_verification": True, "supported_sampling_fields": ["thinking_budget"]}

    llm._text_generator = _Generator()
    assert llm.speculative_mtp_verifier_capabilities["supported_sampling_fields"] == ["thinking_budget"]


class _PlanEngine:
    def __init__(self, verifier):
        self.speculative_mtp_verifier_capabilities = verifier
        self.modes = []

    def resolve_speculative_mtp_serving_plan(self, **kwargs):
        self.modes.append(kwargs["sampling_mode"])
        return {"admitted": True}


_VERIFIER = {"processed_target_verification": True, "supported_sampling_fields": ["thinking_budget"]}


@pytest.mark.parametrize(("verifier", "temperature", "extra", "expected"), [
    # Greedy with only a budget is processed argmax for a verifying provider.
    (_VERIFIER, 0.0, {}, "processed_argmax"),
    # Without that provider hint relaxes the budget: plain greedy.
    ({}, 0.0, {}, "greedy_fast"),
    # A request that samples stays sampled.
    (_VERIFIER, 0.7, {}, "sampled"),
    # Another processor keeps the vocabulary's own answer.
    (_VERIFIER, 0.0, {"repetition_penalty": 1.1}, "sampled"),
])
def test_automatic_plan_names_budgeted_argmax_processed(verifier, temperature, extra, expected):
    from types import SimpleNamespace

    from hipengine import SamplingParams
    from hipengine.server.speculation_routing import _engine_speculative_mtp_serving_plan

    sampling = SamplingParams(
        temperature=temperature,
        thinking_close_token_ids=(7,),
        thinking_hard_token_cap=16,
        thinking_soft_close_window=4,
        **extra,
    )
    engine = _PlanEngine(verifier)
    _engine_speculative_mtp_serving_plan(
        SimpleNamespace(speculative_mtp_thinking="auto"),
        SimpleNamespace(speculative_mtp=None),
        engine=engine,
        sampling=sampling,
        prompts=("prompt",),
    )
    assert engine.modes == [expected]
