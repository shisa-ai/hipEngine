"""Muse Glimmer DFlash admits only controls implemented by target verification."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from hipengine.generation.muse_fractional_q4 import FractionalProvider
from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
from hipengine.generation.registry import GenerationRequest


def test_fast_greedy_capabilities_and_failure_cleanup():
    from contextlib import nullcontext
    from unittest.mock import Mock

    session = Mock(_decode_poisoned=False)
    session.uniform_verification.return_value = nullcontext()
    target = Mock(uniform_verify_variant='uniform_int8_bf16', _lock=nullcontext())
    target.tokenize.return_value = (1, 2, 3)
    target._ensure_session.return_value = session
    provider = MuseGlimmerDFlashTextProvider(target, NS(provider='dflash', draft_model='draft', candidate_budget=7))
    caps = provider.capabilities()
    assert caps['execution_path'] == 'muse_glimmer_dflash_uniform_int8'
    assert caps['tree_supported'] and not caps['adaptive_depth']
    assert caps['candidate_budget'] == 15
    provider._drafter = Mock()
    provider._drafter.tokens = (1, 2, 3)
    provider._row_steps = Mock(side_effect=RuntimeError('interrupted'))
    request = GenerationRequest(prompts=('p',), max_tokens=8, temperature=0., top_p=1., ignore_eos=False)
    with pytest.raises(RuntimeError, match='interrupted'):
        next(provider.frame(request, (1, 2, 3), NS(session=session, drafter=None)))
    session.reset.assert_called_once()
    provider._drafter.reset.assert_called_once()
    assert not provider._drafter_tokens


@pytest.mark.parametrize('block, supported', [(8, False), (15, False), (16, True), (32, True)])
def test_fast_tree_needs_a_full_tile_and_automatic_budget(block, supported):
    provider = MuseGlimmerDFlashTextProvider(NS(uniform_verify_variant='uniform_int8_bf16'),
                                           NS(provider='dflash', draft_model='draft', candidate_budget=7))
    provider._dcfg = NS(block_size=block, selector_top_k=16, target_layers=(0,))
    assert provider.capabilities()['tree_supported'] is supported
    provider.adaptive_depth = False
    assert not provider.capabilities()['tree_supported']


@pytest.mark.parametrize('fields, sampled', [
    ({}, False), (dict(ignore_eos=True, stop_token_ids=(7,)), False),
    # A filter alone cannot change a greedy choice.
    (dict(top_p=.9, top_k=4), False),
    (dict(temperature=.7, seed=4), True), (dict(repetition_penalty=1.3), True),
])
@pytest.mark.parametrize('uniform, draws', [(None, None), ('int8', None), ('int8', 'int8')])
def test_draws_and_greedy_requests_select_their_verifier_separately(fields, sampled, uniform, draws):
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    provider.target = NS(uniform_verify_variant=uniform, sampled_verify_variant=draws)
    base = dict(prompts=("p",), max_tokens=8, temperature=0.0, top_p=1.0, ignore_eos=False)
    request = GenerationRequest(**{**base, **fields})
    assert provider._integer_variant(request) == (draws if sampled else uniform)


def _prepare(**fields):
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    provider.target = NS(tokenize=lambda text: (1, 2, 3))
    base = dict(prompts=("p",), max_tokens=8, temperature=0.0, top_p=1.0, ignore_eos=False)
    return provider._prepare_request(GenerationRequest(**{**base, **fields}))


@pytest.mark.parametrize("name,fields", [
    ("grammar", dict(grammar={"format": "json_schema", "value": {"type": "object"}})),
    ("min_tokens", dict(min_tokens=4, eos_token_id=7)),
    ("thinking_budget", dict(thinking_close_token_ids=(5,), thinking_hard_token_cap=2)),
    ("force_sequence_completion", dict(force_sequence_completion_token_sequences=((5, 6),))),
    ("json_object_close_forcing", dict(json_object_close_forcing=True)),
    ("tool_call_constraint", dict(tool_call_constraint=dict(tool_names=("f",)))),
    ("logprobs", dict(logprobs=True)),
    ("stop_token_sequences", dict(stop_token_sequences=((5, 6),))),
    ("forced_tokens_pending", dict(forced_tokens_pending=(5,))),
])
def test_unimplemented_control_is_refused_by_name(name, fields):
    with pytest.raises(NotImplementedError, match=name.split("_")[0]):
        _prepare(**fields)


@pytest.mark.parametrize("fields", [
    dict(temperature=0.7, seed=4, top_p=.9, top_k=12, min_p=.05),
    dict(logit_bias=((4, 3.0),), repetition_penalty=1.3, presence_penalty=.4,
         frequency_penalty=.2, suppress_token_ids=(7,)),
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
