"""Every draft provider applies what it declares and refuses the rest by name."""
from __future__ import annotations

import pytest

from hipengine import LLM
from tests.support.speculative_contract import (
    CASES,
    CONTROLS,
    SAMPLED,
    asks_for,
    observed,
    reference,
    request_for,
    target_scores,
)

SESSION = dict(resident_session_key="s")


@pytest.fixture(params=CASES)
def case(request, monkeypatch, tmp_path):
    return CASES[request.param](monkeypatch, tmp_path)


def _streamed(case, request) -> tuple:
    chunks = list(getattr(case.generator, f"stream_{case.route}_detailed")(request))
    ids = next(c.generated_token_ids for c in reversed(chunks) if c.generated_token_ids is not None)
    return tuple(ids), "".join(chunk.text for chunk in chunks)


def test_the_tables_cover_every_provider_and_control():
    from tests.test_unit_speculative_controls import ASKS, PROVIDERS

    assert set(CASES) == {name for _, name in PROVIDERS}
    assert set(CONTROLS) | {"resident_session_key"} == set(ASKS)


def test_the_target_publishes_its_provider_declaration(case):
    """The server learns the declaration through the target; a lost link refuses everything."""

    llm = LLM("unused.gguf", speculative_provider=case.provider.provider_name, draft_model="unused",
              speculative_candidate_budget=3)
    llm._text_generator = case.generator
    published = llm.speculative_capabilities
    assert published["supported_sampling_fields"] == list(case.provider.controls.fields)
    assert published["processed_target_verification"] is case.provider.controls.processed


def test_drafting_changes_nothing_when_no_control_is_asked_for(case):
    tokenizer = case.generator.tokenizer
    for first in range(20, 30):
        request = request_for((first, 2, 3, 4, 5))
        assert observed(case.generate(request)) == observed(reference(request, tokenizer))
    assert case.drafts.calls > 10


@pytest.mark.parametrize("control", CONTROLS)
def test_a_declared_control_is_applied_and_an_undeclared_one_refused(case, control):
    tokenizer = case.generator.tokenizer
    request = asks_for(control, tokenizer)
    refused = case.provider.controls.unsupported(request)
    assert (control in refused) == (control not in case.provider.controls.fields)
    if refused:
        with pytest.raises(NotImplementedError, match=refused[0]):
            case.generate(request)
        return
    output = case.generate(request)
    if request.temperature > 0 and not case.same_draws:
        _check_sampled_law(case, request, control, output)
        return
    assert observed(output) == observed(reference(request, tokenizer))
    if case.streams:
        assert _streamed(case, request) == (output.generated_token_ids, output.text)


def _check_sampled_law(case, request, control, output):
    """A provider with its own draws: reproducible, seeded, and inside the filters."""

    from dataclasses import replace

    ids = output.generated_token_ids
    assert case.generate(request).generated_token_ids == ids
    draws = {case.generate(replace(request, **{control: value})).generated_token_ids
             for value in ((11, 12, 13) if control == "seed" else ((11,), (12,), (13,)))
             } if control in {"seed", "row_seeds"} else {
                 case.generate(replace(request, seed=value)).generated_token_ids for value in range(8)}
    assert len(draws) > 1
    if control in {"top_k", "top_p", "min_p"}:
        for sampled in draws | {ids}:
            for index, token in enumerate(sampled):
                assert token in _allowed([*request.prompts[0], *sampled[:index]], request)


def _allowed(history, request) -> set[int]:
    """The tokens the request's filters leave possible after ``history``."""

    import numpy as np

    scores = target_scores(history).astype(np.float64) / request.temperature
    p = np.exp(scores - scores.max())
    p /= p.sum()
    order = np.argsort(-p)
    if request.top_k:
        order = order[:request.top_k]
    if request.top_p < 1:
        order = order[:int(np.searchsorted(np.cumsum(p[order]), request.top_p)) + 1]
    return {int(token) for token in order if p[token] >= request.min_p * p.max()}


def test_a_session_key_is_refused(case):
    """No draft route keeps a named session's KV, so none may accept its key."""

    with pytest.raises(NotImplementedError, match="resident.session"):
        case.generate(request_for(**SESSION))


def test_a_seeded_answer_repeats_after_other_requests(case):
    if "seed" not in case.provider.controls.fields:
        pytest.skip("this provider does not sample")
    seeded = request_for(**SAMPLED, seed=7)
    first = case.generate(seeded).generated_token_ids
    case.generate(request_for((9, 9, 9, 9), **SAMPLED, seed=8))
    assert case.generate(seeded).generated_token_ids == first
