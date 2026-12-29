"""Shared rules for how deep to draft and when to copy."""
import pytest

from hipengine.speculative.draft_policy import SURE_MATCH, UNSURE_COPY, ChainPolicy, CopyDrafts


def test_chain_goes_on_while_likely_and_drops_an_unlikely_draft():
    policy = ChainPolicy(max_drafts=3, draft_on=0.5, check=0.3)
    assert policy.goes_on(0.5, 1) and not policy.goes_on(0.49, 1)
    assert not policy.goes_on(1.0, 3)
    assert policy.keeps(0.3) and not policy.keeps(0.29)


def _answers(prompt, answer, limit=7, **options):
    """What is copied at every length of the answer; every copy is checked against the rest of it."""
    drafts, result = CopyDrafts(prompt, **options), {}
    at = 1
    while at <= len(answer):
        copied = drafts.propose(answer[:at], limit)
        right = 0
        while right < len(copied) and at + right < len(answer) and copied[right] == answer[at + right]:
            right += 1
        if copied:
            result[at] = (len(copied), right)
            drafts.observe(right)
        at += right + 1
    return result


def test_long_matches_copy_in_full_and_short_ones_briefly():
    prompt = tuple(range(100, 200))
    copies = _answers(prompt, prompt[:80])
    first = min(copies)
    assert first >= 12 and copies[first] == (UNSURE_COPY, UNSURE_COPY)
    assert all(count == 7 for at, (count, _right) in copies.items() if SURE_MATCH <= at < 70)


def test_a_short_match_needs_the_drafter_to_agree_and_a_long_one_does_not():
    prompt = tuple(range(100, 200))
    for length, needs in ((14, True), (40, False)):
        answer = prompt[:length]
        for first in (prompt[length], 7):
            drafts = CopyDrafts(prompt)
            drafts.propose(answer[:12], 7)
            copied = drafts.propose(answer, 7, first=first)
            assert bool(copied) == (first == prompt[length] or not needs)
            if copied:
                assert copied == prompt[length:length + len(copied)]


def test_limits_and_text_without_repeats():
    prompt = tuple(range(100, 200))
    drafts = CopyDrafts(prompt)
    assert drafts.propose(prompt[:40], 0) == ()
    assert drafts.propose(prompt[:40], 2) == prompt[40:42]
    assert _answers(prompt, tuple(range(300, 360))) == {}
    # Sampled answers need a longer match.
    assert min(_answers(prompt, prompt[:80], sampled=True)) >= SURE_MATCH


def test_a_drafter_that_did_not_run_yet_copies_only_after_a_long_match():
    prompt = list(range(100, 160))
    assert CopyDrafts(prompt).propose(prompt[:15], 7, sure=True) == ()
    assert CopyDrafts(prompt).propose(prompt[:30], 7, sure=True) == tuple(prompt[30:37])


def test_probability_of_the_best_token_from_the_best_score_of_every_block():
    from hipengine.speculative.draft_policy import top_probability

    assert top_probability([5.0]) == 1.0
    assert top_probability([1.0, 1.0]) == pytest.approx(0.5)
    assert top_probability([1000.0, 0.0, -float("inf")]) == pytest.approx(1.0)
