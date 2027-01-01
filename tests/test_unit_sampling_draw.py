"""``draw_token`` picks what a full sort of the vocabulary picks, and looks at few tokens for that."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation import sampling as S
from hipengine.generation.registry import GenerationRequest
from hipengine.generation.row_scores import DeviceScores, RowScores

TOKENS = 6000


def _params(**values):
    return GenerationRequest(prompts=((1, 2, 3),), max_tokens=8, ignore_eos=True, **{"temperature": 0.7, "top_p": 1.0, "top_k": 0, **values})


def _scores(rng, shape):
    if shape == "peaked":
        scores = rng.standard_normal(TOKENS) * 2
        scores[rng.integers(TOKENS, size=3)] = 20, 18.5, 17
    elif shape == "ties":
        scores = np.round(rng.standard_normal(TOKENS) * 2)
    elif shape == "flat":
        scores = rng.standard_normal(TOKENS) * 0.05
    else:
        scores = rng.standard_normal(TOKENS) * 3
        if shape == "masked":
            scores[rng.random(TOKENS) < 0.95] = -np.inf
    return scores.astype(np.float32).astype(np.float64)


@pytest.mark.parametrize("shape", ["peaked", "wide", "ties", "flat", "masked"])
@pytest.mark.parametrize("limits", [
    {}, {"top_p": 0.95}, {"top_p": 0.5}, {"top_k": 1}, {"top_k": 20}, {"top_k": 20, "top_p": 0.9}, {"min_p": 0.05},
    {"top_p": 0.9, "min_p": 0.2}, {"top_k": 500, "min_p": 0.001}, {"top_p": 1e-6},
], ids=str)
@pytest.mark.parametrize("allowed", [None, 0.9, 0.01])
def test_a_draw_is_that_of_the_full_sort(shape, limits, allowed):
    rng = np.random.default_rng(len(str(limits)) * 7 + len(shape))
    for temperature in (0.3, 1.0):
        params, scores = _params(temperature=temperature, **limits), _scores(rng, shape)
        keeps = None if allowed is None else rng.random(TOKENS) < allowed
        if keeps is not None:
            keeps[rng.integers(TOKENS, size=5)] = True
        rule = None if keeps is None else keeps.__getitem__
        ids, probabilities = S.processed_support(scores, params, temperature=temperature, token_allowed=rule)
        for draw in (0.0, *rng.random(20), 1 - 1e-9):
            expected, probability = S.sample_support(ids, probabilities, draw)
            drawn = S.draw_token(scores, params, temperature=temperature, draw=draw, token_allowed=rule)
            assert drawn.token_id == expected
            assert drawn.probability is not None or (allowed is not None or "top_k" in limits) and "top_p" not in limits
            if drawn.probability is not None:
                assert drawn.probability == pytest.approx(probability, rel=2e-3)


@pytest.mark.parametrize("limits", [{}, {"top_p": 0.95}, {"top_k": 20, "top_p": 0.95}, {"min_p": 0.05}], ids=str)
def test_a_certain_token_needs_few_checks_of_a_rule(limits):
    scores, asked = _scores(np.random.default_rng(3), "peaked"), []
    S.draw_token(scores, _params(**limits), temperature=0.7, draw=0.4, token_allowed=lambda token: asked.append(token) or True)
    assert 1 <= len(asked) <= 32


def test_a_greedy_token_is_checked_from_the_best_down():
    scores, asked = _scores(np.random.default_rng(4), "peaked"), []
    best = np.argsort(-scores)[:3]
    assert S._constraint_candidate_ids(scores, lambda token: asked.append(token) or token == best[2], limit=1).tolist() == [best[2]]
    assert asked == best.tolist()


def test_nothing_left_is_an_error():
    scores = _scores(np.random.default_rng(5), "wide")
    with pytest.raises(ValueError, match="removed all"):
        S.draw_token(scores, _params(), temperature=1.0, draw=0.5, token_allowed=lambda token: False)
    with pytest.raises(ValueError):
        S.draw_token(np.full(9, -np.inf), _params(), temperature=1.0, draw=0.5)


def _shortlist(scores, temperature, margin=10.0, error=1e-5, off=1e-6):
    distance = (scores - scores.max()) / temperature
    ids = np.flatnonzero(distance >= -margin)
    ids = ids[np.lexsort((ids, -scores[ids]))]
    weight = float(np.exp(distance).sum() * (1 + off))
    return SimpleNamespace(ids=ids, scores=scores[ids], weight=weight, error=error * weight,
                           temperature=temperature, margin=margin, vocabulary=scores.size)


def _not_needed():
    raise AssertionError("the whole row was read")


@pytest.mark.parametrize("shape", ["peaked", "wide", "ties", "masked"])
@pytest.mark.parametrize("limits", [
    {}, {"top_p": 0.95}, {"top_k": 20, "top_p": 0.9}, {"top_k": 3}, {"top_k": 3000}, {"min_p": 0.05}, {"temperature": 0.0},
], ids=str)
@pytest.mark.parametrize("allowed", [None, 0.9, 0.01])
def test_a_shortlist_gives_the_token_of_the_whole_row(monkeypatch, shape, limits, allowed):
    rng = np.random.default_rng(len(str(limits)) + len(shape))
    params, whole = _params(**limits), 0
    keeps = rng.random(TOKENS) < (allowed or 1.0)
    monkeypatch.setattr(S, "_text_rule", lambda *_: (allowed is not None, lambda token: bool(keeps[token])))
    for step in range(40):
        scores = _scores(rng, shape)
        keeps[np.argsort(-scores)[100]] = True
        found = []
        for row in (scores, RowScores(_shortlist(scores, 0.7), lambda: found.append(1) or scores.astype(np.float32))):
            state = S.RowSamplingState(prompt_tokens=(1,), seed=step, row_index=0)
            found.append(S.select_token(row, params, state, token_text_for_id=str))
        assert found[-1].token_id == found[0].token_id
        assert found[-1].logit == pytest.approx(found[0].logit)
        assert (state.step_index, state.generated_tokens[-1]) == (1, found[0].token_id)
        whole += len(found) - 2
    if shape == "peaked" and allowed != 0.01 and limits.get("top_k") != 3000:
        assert whole == 0  # A flat row, or a rule that forbids nearly everything, needs the whole row.


@pytest.mark.parametrize("limits", [{}, {"top_p": 0.95}, {"top_p": 0.5}, {"top_k": 20, "top_p": 0.9}, {"min_p": 0.05}], ids=str)
@pytest.mark.parametrize("error", [1e-3, 0.02])
def test_a_list_with_a_rough_weight_still_gives_the_token_of_the_whole_row(limits, error):
    rng, params, reads = np.random.default_rng(len(str(limits))), _params(**limits), []
    for step in range(200):
        scores, tokens = _scores(rng, "peaked" if step % 2 else "wide"), []
        listed = _shortlist(scores, 0.7, margin=6.0, error=error, off=rng.choice([-0.9, 0.0, 0.9]) * error)
        for row in (scores, RowScores(listed, lambda: reads.append(1) or scores.astype(np.float32))):
            state = S.RowSamplingState(prompt_tokens=(1,), seed=step, row_index=0)
            tokens.append(S.select_token(row, params, state).token_id)
        assert tokens[0] == tokens[1]
    # An unclear number of tokens is no matter if each gives the same. Half of the rows are wide.
    assert len(reads) < (100 if error < 0.01 else 120)


@pytest.mark.parametrize("values", [
    {"presence_penalty": 1.5}, {"repetition_penalty": 1.1}, {"frequency_penalty": 0.4}, {"logit_bias": {3: -5.0}},
    {"suppress_token_ids": (4,)}, {"min_tokens": 2, "eos_token_id": 5}, {"presence_penalty": 30.0},
], ids=str)
@pytest.mark.parametrize("limits", [{}, {"top_p": 0.9}, {"top_k": 20, "top_p": 0.95}, {"temperature": 0.0}], ids=str)
def test_a_request_that_lowers_scores_can_use_the_list(values, limits):
    rng, reads = np.random.default_rng(len(str(values)) + len(str(limits))), []
    for step in range(60):
        scores = _scores(rng, "wide")
        best = np.argsort(-scores)[:12]
        history = (*(int(token) for token in rng.choice(best, 5)), 1, 1, 2)
        values = {**values, **({"suppress_token_ids": (int(best[0]),)} if "suppress_token_ids" in values else {}),
                  **({"eos_token_id": int(best[0])} if "min_tokens" in values else {}),
                  **({"logit_bias": {int(best[0]): -5.0}} if "logit_bias" in values else {})}
        params, tokens = _params(**{**limits, **values}), []
        temperature = float(params.temperature) or 1.0
        for row in (scores, RowScores(_shortlist(scores, temperature), lambda: reads.append(1) or scores.astype(np.float32))):
            state = S.RowSamplingState(prompt_tokens=history, seed=step, row_index=0)
            result = S.select_token(row, params, state)
            tokens.append((result.token_id, pytest.approx(result.logit)))
        assert tokens[0] == tokens[1]
    if values.get("presence_penalty") != 30.0:  # That can push all listed tokens below the end of the list.
        assert len(reads) <= 6, len(reads)


@pytest.mark.parametrize("values", [
    {"presence_penalty": -0.5}, {"repetition_penalty": 0.9}, {"logit_bias": {3: 5.0}}, {"logprobs": True}, {"temperature": 0.9},
], ids=str)
def test_a_request_that_raises_scores_reads_the_whole_row(values):
    scores, reads = _scores(np.random.default_rng(6), "peaked"), []
    row = RowScores(_shortlist(scores, 0.7), lambda: reads.append(1) or scores.astype(np.float32))
    S.select_token(row, _params(**values), S.RowSamplingState(prompt_tokens=(1,), seed=1, row_index=0))
    assert reads == [1]


def test_scores_are_saved_before_the_device_overwrites_them_unless_a_token_was_chosen():
    rows, reads = np.arange(12, dtype=np.float32).reshape(3, 4), []
    lists = [_shortlist(rows[0], 1.0), None, _shortlist(rows[2], 1.0)]
    owner = DeviceScores(lambda ptr, temperatures: lists, lambda row: reads.append(row) or rows[row].copy())
    tokens, given = owner.rows(0, (1.0, 1.0, 1.0))
    assert tokens.tolist() == [3, 3, 3] and reads == [1]  # A row without a list has to be read for its best token.
    given[0].settled = True
    owner.before_overwriting()
    rows[:] = -1
    assert reads == [1, 2] and np.asarray(given[2]).tolist() == [8, 9, 10, 11]
    with pytest.raises(RuntimeError, match="overwritten"):
        np.asarray(given[0])
    del given
    owner.rows(0, (1.0, 1.0, 1.0))
    owner.before_overwriting()
    assert reads == [1, 2, 1]  # Nobody holds these rows any more.


def test_a_grammar_allows_what_its_mask_allows():
    """The matcher itself would also accept a text's beginning where only that one text can follow."""

    llguidance = pytest.importorskip("llguidance")
    from hipengine.generation.grammar import GrammarSession

    session = GrammarSession(llguidance.LLTokenizer("byte"), {"format": "choice", "value": ["</function>", "none"]})
    allowed = session.allowed_tokens()
    assert allowed.dtype == bool
    assert allowed[ord("<")] and allowed[ord("n")] and not allowed[ord("f")]
    scores = np.random.default_rng(8).standard_normal(len(allowed)).astype(np.float32)
    np.testing.assert_array_equal(np.isfinite(session.mask_logits(scores)), allowed)
    for step in range(30):
        params, states = _params(), [S.RowSamplingState(prompt_tokens=(1,), seed=step, row_index=0) for _ in range(2)]
        listed = S.select_listed_token(_shortlist(scores.astype(np.float64), 0.7), params, states[0], allows=allowed.__getitem__)
        assert listed.token_id == S.select_token(session.mask_logits(scores), params, states[1]).token_id


def test_a_rule_may_answer_with_numbers():
    scores = _scores(np.random.default_rng(9), "wide")
    keeps = (np.arange(TOKENS) % 3 == 0).astype(np.uint8)
    tokens = [S.draw_token(scores, _params(), temperature=1.0, draw=draw, token_allowed=rule).token_id
              for draw in (0.1, 0.5, 0.9) for rule in (keeps.__getitem__, keeps.astype(bool).__getitem__)]
    assert tokens[::2] == tokens[1::2] and all(token % 3 == 0 for token in tokens)
