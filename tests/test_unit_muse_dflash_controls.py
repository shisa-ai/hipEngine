"""Muse Glimmer DFlash emits raw target argmax, so it must refuse what that ignores."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from hipengine.generation.muse_fractional_q4 import FractionalProvider
from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
from hipengine.generation.registry import GenerationRequest


def _prepare(**fields):
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    provider.target = NS(tokenize=lambda text: (1, 2, 3))
    base = dict(prompts=("p",), max_tokens=8, temperature=0.0, top_p=1.0, ignore_eos=False)
    return provider._prepare_request(GenerationRequest(**{**base, **fields}))


@pytest.mark.parametrize("name,fields", [
    ("logit_bias", dict(logit_bias=((4, 3.0),))),
    ("repetition_penalty", dict(repetition_penalty=1.3)),
    ("presence_penalty", dict(presence_penalty=0.4)),
    ("frequency_penalty", dict(frequency_penalty=0.2)),
    ("suppress_token_ids", dict(suppress_token_ids=(7,))),
    ("min_tokens", dict(min_tokens=4, eos_token_id=7)),
    ("thinking_budget", dict(thinking_close_token_ids=(5,), thinking_hard_token_cap=2)),
    ("force_sequence_completion", dict(force_sequence_completion_token_sequences=((5, 6),))),
    ("json_object_close_forcing", dict(json_object_close_forcing=True)),
    ("tool_call_constraint", dict(tool_call_constraint=dict(tool_names=("f",)))),
    ("temperature", dict(temperature=0.7)),
    ("logprobs", dict(logprobs=True)),
    ("stop_token_sequences", dict(stop_token_sequences=((5, 6),))),
    ("forced_tokens_pending", dict(forced_tokens_pending=(5,))),
])
def test_a_control_raw_argmax_would_ignore_is_refused_by_name(name, fields):
    with pytest.raises(NotImplementedError, match=name.split("_")[0]):
        _prepare(**fields)


@pytest.mark.parametrize("fields", [
    {}, dict(ignore_eos=True), dict(eos_token_id=7), dict(stop_token_ids=(7,)),
    # A filter cannot remove the token greedy decoding already takes.
    dict(top_p=0.9, top_k=4, min_p=0.1),
])
def test_controls_the_cycle_applies_are_served(fields):
    assert _prepare(**fields) == (1, 2, 3)


@pytest.mark.parametrize("provider", [MuseGlimmerDFlashTextProvider, FractionalProvider])
def test_the_draft_route_refuses_the_session_key_its_target_refuses(provider):
    """Reusing the last request's prefix is not keeping a named session's KV."""

    request = GenerationRequest(prompts=("p",), max_tokens=8, temperature=0.0, top_p=1.0,
                                ignore_eos=False, resident_session_key="s")
    with pytest.raises(NotImplementedError, match="resident session"):
        object.__new__(MuseGlimmerGGUFGenerator)._validate_request(request)
    draft = object.__new__(provider)
    draft.target = NS(tokenize=lambda text: (1, 2, 3))
    with pytest.raises(NotImplementedError, match="resident_session_key"):
        draft._prepare_request(request)
