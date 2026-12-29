"""What one request drafts in shared cycles, and which rows a full pass gives it."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_exp_request_drafts import COSTS, RequestDrafts, rows_to_check
from hipengine.speculative.draft_policy import ChainPolicy, CycleCosts, DraftPace, Drafts, rows_worth_checking
from tests._qwen4exp_ar_batch_fixtures import FakeDraft

PROMPT = tuple(range(1, 31))


def _request(*, policy=ChainPolicy(), draft=None, prompt=PROMPT):
    draft = draft or FakeDraft()
    draft.position = len(prompt)
    return RequestDrafts(draft, prompt, hidden=np.zeros(1), policy=policy)


def _hidden(*values):
    return np.array(values, dtype=np.float32)[:, None]


@pytest.mark.parametrize("kept,position", [(1, 31), (2, 32), (3, 33), (4, 34)])
def test_the_drafter_reads_exactly_what_the_target_keeps(kept, position):
    drafts = _request()
    offer = drafts.offer([50], position=30, most=3, requests=1)
    assert offer.tokens == [51, 52, 53] and drafts.cost == 1.0
    drafts.follow(50, 3, kept=kept, accepted=kept - 1, hidden_rows=_hidden(1, 2, 3, 4), requests=1)
    assert drafts.draft.position == drafts.position == position and drafts.hidden == kept
    assert not drafts.draft.read, "a drafted chain has been read already"


def test_fewer_drafts_may_be_checked_than_offered():
    drafts = _request()
    drafts.offer([50], position=30, most=3, requests=4)
    drafts.follow(50, 1, kept=2, accepted=1, hidden_rows=_hidden(1, 2), requests=4)
    assert drafts.position == 32 and drafts.hidden == 2


def test_tokens_that_were_not_drafted_are_read_in_one_go_before_the_next_draft():
    drafts = _request()
    for step, token in enumerate((50, 60, 70)):
        assert drafts.offer([50, 60, 70][:step + 1], position=30 + step, most=0, requests=1) == Drafts((), ())
        drafts.follow(token, 0, kept=1, accepted=0, hidden_rows=_hidden(step + 1), requests=1)
    assert drafts.draft.position == 30 and drafts.position == 33 and not drafts.draft.read
    drafts.offer([50, 60, 70, 80], position=33, most=2, requests=1)
    assert drafts.draft.read == [(50, 60, 70)]


def test_a_copy_is_offered_before_the_drafter_is_asked():
    text = tuple(range(1, 41))
    drafts = _request(prompt=(*text, 0, 0))
    drafts.draft.chain = lambda *args: pytest.fail("drafted although the prompt has the text")
    offer = drafts.offer(list(text[:30]), position=42, most=5, requests=2)
    assert offer.copied and list(offer.tokens) == [31, 32, 33, 34, 35] and drafts.cost == 0
    assert offer.likely[0] > offer.likely[-1] > 0.8
    drafts.follow(30, 5, kept=6, accepted=5, hidden_rows=_hidden(*range(6)), requests=2)
    assert drafts.position == 48 and drafts.diagnostics()["rests"] == 0


@pytest.mark.parametrize("policy,period,copied", [
    (None, 4, False), (None, 5, True), (ChainPolicy(), 3, False), (ChainPolicy(), 4, True)])
def test_a_short_copy_replaces_no_draft(policy, period, copied):
    """Text that repeats every few tokens can only be copied up to its end."""

    answer = [60 + i % period for i in range(40)]
    offer = _request(policy=policy).offer(answer, position=30, most=5, requests=1)
    assert offer.copied is copied and len(offer.tokens) == (period if copied else 5)


def test_a_cycle_that_failed_leaves_the_drafter_where_it_was():
    drafts = _request()
    drafts.offer([50], position=30, most=3, requests=1)
    drafts.withdraw()
    assert drafts.draft.position == drafts.position == 30
    assert drafts.offer([50], position=30, most=3, requests=1).tokens == [51, 52, 53]
    drafts.withdraw()
    with pytest.raises(RuntimeError, match="stands at 30"):
        drafts.offer([50], position=31, most=3, requests=1)


def test_a_drafter_with_taps_holds_rows_and_needs_no_hidden_ones():
    held, draft = [], FakeDraft()
    draft.taps, draft.captured = {3: lambda *args: None}, {3: 4}
    draft.hold = lambda rows: held.append(rows)
    drafts = _request(draft=draft)
    drafts.offer([50], position=30, most=3, requests=1)
    drafts.follow(50, 3, kept=2, accepted=1, hidden_rows=None, requests=1)
    assert held == [2]
    drafts.withdraw()
    assert not draft.captured


def test_a_depth_that_was_asked_for_is_kept_whatever_it_yields():
    drafts = _request(policy=None)
    drafts.draft.likely = 0.01
    position, generated = 30, [50]
    for _ in range(40):
        offer = drafts.offer(generated, position=position, most=2, requests=8)
        assert len(offer.tokens) == 2
        drafts.follow(generated[-1], 2, kept=1, accepted=0, hidden_rows=_hidden(1, 1, 1), requests=8)
        position, generated = position + 1, [*generated, 40]
    assert drafts.pace.rests == 0


# -- which rows -----------------------------------------------------------

def _offer(*likely, cost=2.0):
    return Drafts(list(range(len(likely))), likely), cost


def test_the_rows_of_a_pass_go_to_the_likeliest_drafts():
    sure, doubtful = _offer(0.95, 0.9, 0.85, 0.8), _offer(0.4, 0.1)
    assert rows_to_check([sure, doubtful], requests=2, most=16) == [4, 1]
    assert rows_to_check([sure, doubtful], requests=2, most=5) == [3, 0]
    assert rows_to_check([sure, doubtful], requests=2, most=2) == [0, 0]
    # A request without a drafter takes a row as well, and its token counts.
    assert rows_to_check([sure], requests=3, most=5) == [2]
    assert rows_to_check([], requests=2, most=16) == []


def test_a_doubtful_draft_is_worth_less_the_more_requests_share_the_pass():
    doubtful = _offer(0.25)
    assert rows_to_check([doubtful], requests=1, most=16) == [1]
    assert rows_to_check([doubtful], requests=8, most=16) == [0]


def test_a_pass_without_a_limit_is_as_before():
    likely = [(0.9, 0.8), (0.7,)]
    assert rows_worth_checking(likely, lambda rows: 10 + rows) == [2, 1]
    assert rows_worth_checking(likely, lambda rows: 10 + rows, most=3) == [1, 0]


# -- resting --------------------------------------------------------------

def _run(pace, accepted, *, requests, cycles, cost=5.0):
    rate, drafted = COSTS.plain_rate(requests), []
    for index in range(cycles):
        drafted.append(pace.drafts(requests))
        if drafted[-1]:
            pace.saw(accepted[index % len(accepted)], cost, rate, requests)
    return drafted


def test_plain_decoding_gets_faster_with_more_requests():
    costs = CycleCosts(fixed=6.0, request=0.5)
    assert costs.check(1, 1) == 7.5 and costs.check(4, 9) == 17
    assert costs.plain_rate(1) < costs.plain_rate(2) < costs.plain_rate(8)


def test_drafts_that_pay_never_rest_and_a_bad_stretch_does_not_matter():
    assert all(_run(DraftPace(), [2], requests=1, cycles=200))
    assert all(_run(DraftPace(), [0, 0, 0, 3, 0, 4], requests=1, cycles=200))


def test_drafts_that_do_not_pay_rest_longer_each_time():
    pace = DraftPace()
    drafted = _run(pace, [0], requests=4, cycles=400)
    pauses = [len(run) for run in "".join("x" if d else "." for d in drafted).split("x") if run]
    assert pauses[:4] == [16, 32, 64, 64] and pace.rests >= 4
    assert sum(drafted) < 40


def test_the_same_drafts_pay_for_one_request_and_not_for_eight():
    assert all(_run(DraftPace(), [1], requests=1, cycles=100))
    assert not all(_run(DraftPace(), [1], requests=8, cycles=100))


def test_a_rest_ends_when_other_requests_leave():
    pace = DraftPace()
    while pace.drafts(4):
        pace.saw(0, 5.0, COSTS.plain_rate(4), 4)
    assert not pace.drafts(4) and pace.drafts(3)
