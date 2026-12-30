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


@pytest.mark.parametrize('width', [2, 4, 7, 15])
def test_short_match_can_replace_a_paid_block_but_not_widen_it(width):
    prompt = tuple(range(100, 200))
    drafts = CopyDrafts(prompt)
    answer = prompt[:14]
    assert drafts.propose(answer, 15, short_limit=width) == prompt[14:14 + width]
    drafts.observe(width)
    assert drafts.diagnostics()['accepted_tokens'] == width
    assert drafts.propose(prompt[:33], 15, short_limit=width) == prompt[33:48]
    assert CopyDrafts(prompt).propose(answer, 3, short_limit=width) == prompt[14:14 + min(width, 3)]
    assert CopyDrafts(prompt).propose(answer, 15, short_limit=width, sure=True) == ()
    assert CopyDrafts(prompt, sampled=True).propose(answer, 15, short_limit=width) == ()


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


def test_only_copies_that_were_checked_are_counted():
    prompt = tuple(range(100, 200))

    def counts(drafts):
        return tuple(drafts.diagnostics()[name] for name in ("calls", "hit_cycles", "proposed_tokens", "accepted_tokens"))

    # Seven tokens are found after a short match, and four are offered.
    drafts = CopyDrafts(prompt)
    assert len(drafts.propose(prompt[:14], 7)) == UNSURE_COPY and counts(drafts) == (1, 0, 0, 0)
    drafts.observe(3)
    assert counts(drafts) == (1, 1, UNSURE_COPY, 3)
    # None are offered where the drafter disagrees, or has not run.
    drafts = CopyDrafts(prompt)
    assert drafts.propose(prompt[:14], 7, first=7) == () == drafts.propose(prompt[:15], 7, sure=True)
    assert counts(drafts) == (2, 0, 0, 0)
    # The drafter leaves one offer and shortens the next two, one of them to nothing.
    drafts = CopyDrafts(prompt)
    assert len(drafts.propose(prompt[:30], 7)) == 7 == len(drafts.propose(prompt[:31], 7))
    drafts.observe(3, checked=3)
    assert counts(drafts) == (2, 1, 3, 3)
    drafts.propose(prompt[:35], 7)
    drafts.observe(0, checked=0)
    assert counts(drafts) == (3, 1, 3, 3)
    drafts.propose(prompt[:36], 7)
    with pytest.raises(ValueError):
        drafts.observe(3, checked=2)


def test_probability_of_the_best_token_from_the_best_score_of_every_block():
    from hipengine.speculative.draft_policy import top_probability

    assert top_probability([5.0]) == 1.0
    assert top_probability([1.0, 1.0]) == pytest.approx(0.5)
    assert top_probability([1000.0, 0.0, -float("inf")]) == pytest.approx(1.0)


def test_a_wide_pass_makes_further_rows_cheap_and_comes_in_steps():
    from hipengine.speculative.draft_policy import CycleCosts, rows_worth_checking

    costs = CycleCosts(fixed=6.0, request=0.5, even=24.0, further=0.25)
    assert [costs.check(8, rows) for rows in (8, 24, 64)] == [18.0, 34.0, 44.0]
    likely = [[0.8**n for n in range(1, 8)]] * 8
    even = CycleCosts(fixed=6.0, request=0.5)
    alone = rows_worth_checking(likely, lambda rows: even.check(8, rows), most=64)
    wide = rows_worth_checking(likely, lambda rows: costs.check(8, rows), most=64)
    assert sum(alone) < 24 and wide == [7] * 8
    # Between the steps nothing is chosen, unless there are no more drafts.
    steps = lambda rows: rows <= 16 or rows % 8 == 0  # noqa: E731
    odd = [[0.9, 0.8, 0.7, 0.6, 0.5], [0.9, 0.85, 0.8, 0.75, 0.7], [0.95, 0.9, 0.85, 0.8, 0.75, 0.7]]
    assert sum(rows_worth_checking(odd, lambda rows: 1.0 + 0.01 * rows, most=64, fits=steps)) + 3 == 19
    assert sum(rows_worth_checking(odd, lambda rows: 1.0 + 0.01 * rows, most=18, fits=steps)) + 3 == 18
    assert (sum(rows_worth_checking(likely, lambda rows: 6.0 + 0.5 * rows, most=64, fits=steps)) + 8) % 8 == 0
