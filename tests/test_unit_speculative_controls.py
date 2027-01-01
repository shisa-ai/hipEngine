"""One declaration decides which request controls a speculative provider serves."""
from __future__ import annotations

from dataclasses import fields as dataclass_fields
from importlib import import_module
from types import SimpleNamespace as NS

import pytest

from hipengine import SamplingParams
from hipengine.generation.registry import GenerationRequest
from hipengine.generation.speculative_controls import (
    CONTROL_FIELDS,
    FINISH_RULE_CONTROLS,
    NON_CONTROL_FIELDS,
    SESSION_CONTROL,
    TARGET_DISTRIBUTION_CONTROLS,
    ControlSupport,
    requested_controls,
)

# One request per control that asks for it and for as little else as possible.
ASKS = {
    "temperature": dict(temperature=0.7),
    "seed": dict(temperature=0.7, seed=3),
    "row_seeds": dict(temperature=0.7, row_seeds=(3,)),
    "top_p": dict(temperature=0.7, top_p=0.9),
    "top_k": dict(temperature=0.7, top_k=4),
    "min_p": dict(temperature=0.7, min_p=0.1),
    "logit_bias": dict(logit_bias=((4, 3.0),)),
    "repetition_penalty": dict(repetition_penalty=1.3),
    "presence_penalty": dict(presence_penalty=0.4),
    "frequency_penalty": dict(frequency_penalty=0.2),
    "suppress_token_ids": dict(suppress_token_ids=(7,)),
    "min_tokens": dict(min_tokens=2, eos_token_id=9),
    "ignore_eos": dict(ignore_eos=True),
    "eos_token_id": dict(eos_token_id=9),
    "stop_token_ids": dict(stop_token_ids=(5,)),
    "stop_token_sequences": dict(stop_token_sequences=((5, 6),)),
    "logprobs": dict(logprobs=True),
    "top_logprobs": dict(logprobs=True, top_logprobs=2),
    "thinking_budget": dict(thinking_close_token_ids=(5,), thinking_hard_token_cap=2),
    "forced_tokens_pending": dict(forced_tokens_pending=(5,)),
    "post_thinking_forced_tokens_pending": dict(
        post_thinking_forced_tokens_pending=(5,), thinking_close_token_ids=(6,),
        thinking_hard_token_cap=2),
    "force_sequence_completion_token_sequences": dict(
        force_sequence_completion_token_sequences=((5, 6),)),
    "json_object_close_forcing": dict(json_object_close_forcing=True),
    "tool_call_constraint": dict(tool_call_constraint=dict(tool_names=("f",))),
    "grammar": dict(grammar={"format": "json_schema", "value": {"type": "object"}}),
    "resident_session_key": dict(resident_session_key="s"),
}

PROVIDERS = (
    ("qwen35_gguf_dflash2", "Qwen35DFlash2TextProvider"),
    ("qwen35_gguf_eagle4", "Qwen35EAGLE4TextProvider"),
    ("qwen35_gguf_dspine", "Qwen35DSpineTextProvider"),
    ("laguna_dflash", "LagunaDFlashTextProvider"),
    ("muse_glimmer_dflash", "MuseGlimmerDFlashTextProvider"),
    ("muse_glimmer_solospec", "MuseGlimmerSoloSpecTextProvider"),
    ("muse_fractional_q4", "FractionalProvider"),
    ("gemma4_mtp", "Gemma4MTPTextProvider"),
    ("inkling2_dspark", "Inkling2DSparkProvider"),
    ("qwen4_exp_mtp", "Qwen4ExpMTPTextProvider"),
    ("qwen4_dflash2", "Qwen4DFlash2Provider"),
)


def _request(**overrides):
    base = dict(prompts=("p",), max_tokens=8, temperature=0.0, top_p=1.0, ignore_eos=False)
    return GenerationRequest(**{**base, **overrides})


def test_every_request_field_is_classified():
    """A new request field must be named a control or not before it can ship."""

    controls = {name for names in CONTROL_FIELDS.values() for name in names}
    assert not controls & NON_CONTROL_FIELDS
    assert controls | NON_CONTROL_FIELDS == {f.name for f in dataclass_fields(GenerationRequest)}
    assert set(ASKS) == set(CONTROL_FIELDS)


@pytest.mark.parametrize("name", ASKS)
def test_asking_for_a_control_names_it(name):
    assert name in requested_controls(_request(**ASKS[name]))
    # The server classifies ``SamplingParams`` by the same rule.
    params = SamplingParams(max_tokens=8, **ASKS[name])
    assert requested_controls(params) == requested_controls(_request(**ASKS[name]))


def test_a_plain_greedy_request_asks_for_nothing():
    assert requested_controls(_request()) == ()
    assert requested_controls(_request(top_p=0.5, top_k=3, min_p=0.2, seed=4, row_seeds=(4,))) == ()


def test_sampling_support_does_not_imply_seed_support():
    unseeded = ControlSupport(("temperature",), processed=True)
    assert unseeded.unsupported(_request(temperature=0.7)) == ()
    assert unseeded.unsupported(_request(temperature=0.7, seed=0)) == ("seed",)
    with pytest.raises(NotImplementedError, match="row_seeds"):
        unseeded.require(_request(temperature=0.7, row_seeds=(0,)), provider="unseeded")


def test_raw_argmax_cannot_declare_a_control_that_changes_the_token():
    with pytest.raises(ValueError, match="raw target argmax cannot honor: logit_bias"):
        ControlSupport(("ignore_eos", "logit_bias"))
    with pytest.raises(ValueError, match="unknown request controls: tempreature"):
        ControlSupport(("tempreature",), processed=True)


def test_published_capabilities_are_not_trusted_beyond_what_they_prove():
    legacy = ControlSupport(("stop_token_ids",))
    read = lambda caps: ControlSupport.from_capabilities(caps, undeclared=legacy)  # noqa: E731
    assert read({}) is legacy
    # The flag without a list, or a list without the flag, lifts no selection guard.
    assert read({"processed_target_verification": True}).fields == ()
    assert read({"supported_sampling_fields": ["temperature", "ignore_eos"]}).fields == ("ignore_eos",)
    for support in (ControlSupport(TARGET_DISTRIBUTION_CONTROLS, processed=True),
                    ControlSupport(FINISH_RULE_CONTROLS)):
        assert read(support.as_capabilities()) == support


@pytest.mark.parametrize("module,name", PROVIDERS)
def test_every_provider_declares_its_controls(module, name):
    provider = getattr(import_module(f"hipengine.generation.{module}"), name)
    assert isinstance(provider.controls, ControlSupport)


def test_no_registered_provider_is_missing_here():
    from hipengine.speculative import registry

    registry.register_builtin_speculative_providers()
    modules = set()
    for registration in registry._REGISTRY.values():
        factory = registration.factory
        while hasattr(factory, "func"):
            factory = factory.func
        if factory.__module__.startswith("hipengine."):
            modules.add(factory.__module__)
    assert modules == {f"hipengine.generation.{module}" for module, _ in PROVIDERS}


@pytest.mark.parametrize("name", ASKS)
def test_a_stand_in_provider_needs_no_server_change(name):
    """The provider, its capabilities and the server give one answer per control."""

    from hipengine.server.speculation_routing import _provider_speculative_sampling_blockers

    class StandIn:
        controls = ControlSupport((*FINISH_RULE_CONTROLS, "temperature", "logit_bias"), processed=True)

    engine = NS(speculative_capabilities=StandIn.controls.as_capabilities())
    request = _request(**ASKS[name])
    refused = StandIn.controls.unsupported(request)
    params = SamplingParams(max_tokens=8, **ASKS[name])
    for generic in (True, False):
        assert _provider_speculative_sampling_blockers(engine, params, generic=generic) == refused
    if refused:
        with pytest.raises(NotImplementedError, match=refused[0]):
            StandIn.controls.require(request, provider="stand-in")
    else:
        StandIn.controls.require(request, provider="stand-in")
    assert (name in refused) == (name not in StandIn.controls.fields)
    assert SESSION_CONTROL not in StandIn.controls.fields
