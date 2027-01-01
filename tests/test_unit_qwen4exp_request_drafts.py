"""What one request drafts in shared cycles, and which rows a full pass gives it."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_exp_request_drafts import (
    RequestDrafts, choose_drafters, offer_together, rows_to_check)
from hipengine.speculative.draft_policy import (
    ChainPolicy, CycleCosts, DraftPace, Drafts, MeasuredCosts, rows_worth_checking, worth_drafting)
from tests._qwen4exp_ar_batch_fixtures import FakeDraft

PROMPT = tuple(range(1, 31))


def _request(*, policy=ChainPolicy(), draft=None, prompt=PROMPT, common=None):
    draft = draft or FakeDraft()
    draft.position = len(prompt)
    return RequestDrafts(draft, prompt, hidden=np.zeros(1), policy=policy, common=common)


def _hidden(*values):
    return np.array(values, dtype=np.float32)[:, None]


@pytest.mark.parametrize("kept,position", [(1, 31), (2, 32), (3, 33), (4, 34)])
def test_the_drafter_reads_exactly_what_the_target_keeps(kept, position):
    drafts = _request()
    offer = drafts.offer([50], position=30, most=3)
    assert offer.tokens == [51, 52, 53] and drafts.cost == 1.0
    drafts.follow(50, 3, kept=kept, accepted=kept - 1, hidden_rows=_hidden(1, 2, 3, 4))
    assert drafts.draft.position == drafts.position == position and drafts.hidden == kept
    assert not drafts.draft.read, "a drafted chain has been read already"


def test_fewer_drafts_may_be_checked_than_offered():
    drafts = _request()
    drafts.offer([50], position=30, most=3)
    drafts.follow(50, 1, kept=2, accepted=1, hidden_rows=_hidden(1, 2))
    assert drafts.position == 32 and drafts.hidden == 2


def test_tokens_that_were_not_drafted_are_read_in_one_go_before_the_next_draft():
    drafts = _request()
    for step, token in enumerate((50, 60, 70)):
        assert drafts.offer([50, 60, 70][:step + 1], position=30 + step, most=0) == Drafts((), ())
        drafts.follow(token, 0, kept=1, accepted=0, hidden_rows=_hidden(step + 1))
    assert drafts.draft.position == 30 and drafts.position == 33 and not drafts.draft.read
    drafts.offer([50, 60, 70, 80], position=33, most=2)
    assert drafts.draft.read == [(50, 60, 70)]


def test_a_copy_is_offered_before_the_drafter_is_asked():
    text = tuple(range(1, 41))
    drafts = _request(prompt=(*text, 0, 0))
    drafts.draft.chain = lambda *args: pytest.fail("drafted although the prompt has the text")
    offer = drafts.offer(list(text[:30]), position=42, most=5)
    assert offer.copied and list(offer.tokens) == [31, 32, 33, 34, 35] and drafts.cost == 0
    assert offer.likely[0] > offer.likely[-1] > 0.8
    drafts.follow(30, 5, kept=6, accepted=5, hidden_rows=_hidden(*range(6)))
    assert drafts.position == 48 and drafts.diagnostics()["rests"] == 0


@pytest.mark.parametrize("policy,period,copied", [
    (None, 4, False), (None, 5, True), (ChainPolicy(), 3, False), (ChainPolicy(), 4, True)])
def test_a_short_copy_replaces_no_draft(policy, period, copied):
    """Text that repeats every few tokens can only be copied up to its end."""

    answer = [60 + i % period for i in range(40)]
    offer = _request(policy=policy).offer(answer, position=30, most=5)
    assert offer.copied is copied and len(offer.tokens) == (period if copied else 5)


def test_a_cycle_that_failed_leaves_the_drafter_where_it_was():
    drafts = _request()
    drafts.offer([50], position=30, most=3)
    drafts.withdraw()
    assert drafts.draft.position == drafts.position == 30
    assert drafts.offer([50], position=30, most=3).tokens == [51, 52, 53]
    drafts.withdraw()
    with pytest.raises(RuntimeError, match="stands at 30"):
        drafts.offer([50], position=31, most=3)


def test_a_drafter_with_taps_holds_rows_and_needs_no_hidden_ones():
    held, draft = [], FakeDraft()
    draft.taps, draft.captured = {3: lambda *args: None}, {3: 4}
    draft.hold = lambda rows: held.append(rows)
    drafts = _request(draft=draft)
    drafts.offer([50], position=30, most=3)
    drafts.follow(50, 3, kept=2, accepted=1, hidden_rows=None)
    assert held == [2]
    drafts.withdraw()
    assert not draft.captured


def test_a_depth_that_was_asked_for_is_kept_whatever_it_yields():
    drafts = _request(policy=None)
    drafts.draft.likely = 0.01
    position, generated = 30, [50]
    for _ in range(40):
        offer = drafts.offer(generated, position=position, most=2)
        assert len(offer.tokens) == 2
        drafts.follow(generated[-1], 2, kept=1, accepted=0, hidden_rows=_hidden(1, 1, 1))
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


# -- who drafts -----------------------------------------------------------

def _drafter():
    drafts = _request()
    drafts.draft.block_cost = 2.0
    return drafts


def _course(drafters, yields, *, cycles, cost=5.0, others=0, waiting=0):
    """Who drafts in each cycle, if a draft of request ``i`` always yields ``yields[i]`` tokens for ``cost``."""

    course = []
    for _ in range(cycles):
        choose_drafters([(drafts, 5) for drafts in drafters], requests=len(drafters) + others, most=16, waiting=waiting)
        course.append([not drafts.resting for drafts in drafters])
        for drafts, accepted in zip(drafters, yields, strict=True):
            if not drafts.resting:
                drafts.pace.saw(accepted, cost - 2.0, 2.0)
    return np.array(course)


def test_a_pass_costs_by_requests_and_rows():
    costs = CycleCosts(fixed=6.0, request=0.5)
    assert costs.check(1, 1) == 7.5 and costs.check(4, 9) == 17


def test_one_request_drafts_whenever_that_gives_more_tokens_per_time():
    # 5 units more on 8.2: a draft has to yield 0.61 tokens, and 0.78 with the margin. It is tried again now and then.
    assert _course([_drafter()], [1.0], cycles=300).all()
    assert _course([_drafter()], [0.3], cycles=300)[100:].mean() < 0.3


def test_four_draft_together_where_one_of_them_alone_would_not():
    good = (2.6, 3.7, 2.0)
    assert worth_drafting([good] * 4, requests=4, check=lambda rows: 12.0 + rows) == [True] * 4
    assert worth_drafting([good], requests=4, check=lambda rows: 12.0 + rows) == [False]
    assert _course([_drafter() for _ in range(4)], [2.6] * 4, cost=5.7, cycles=300).all()


def test_easy_text_does_not_carry_hard_text():
    easy, hard = (3.0, 4.0, 2.0), (0.2, 3.0, 2.0)
    assert worth_drafting([easy, hard], requests=2, check=lambda rows: 9.0 + rows) == [True, False]
    assert worth_drafting([hard, easy], requests=2, check=lambda rows: 9.0 + rows) == [False, True]
    assert worth_drafting([], requests=3, check=lambda rows: 10.5 + rows) == []


def test_a_new_request_starts_with_what_the_others_saw():
    common = DraftPace()
    first = [DraftPace(common) for _ in range(4)]
    assert first[0].expects(7.0, 2.0) == (7.0, 7.0, 2.0)
    for pace in first * 8:
        pace.saw(1, 2, 0.7)
    tokens, rows, cost = DraftPace(common).expects(7.0, 2.0)
    assert 1.0 < tokens < 1.8 and 2.0 < rows < 2.8 and 0.7 < cost < 0.9
    easy = DraftPace(common)
    for _ in range(4):
        easy.saw(5, 7, 0.7)
    assert easy.expects(7.0, 2.0)[0] > 3.5  # Its own drafts count more.
    for _ in range(1500):
        common.goes(False)
    assert DraftPace(common).expects(7.0, 2.0)[0] > 6.0  # Nobody has drafted for long, so it is worth a try again.


def test_a_new_request_tries_one_draft_where_the_others_do_without():
    common = DraftPace()
    drafters = [_request(common=common) for _ in range(8)]
    for drafts in drafters[:6]:
        for _ in range(12):
            drafts.pace.saw(0, 2, 2.0)
    tried = []
    for _ in range(3):
        choose_drafters([(drafts, 5) for drafts in drafters], requests=8, most=16)
        tried.append([place for place, drafts in enumerate(drafters) if not drafts.resting])
        for place in tried[-1]:
            drafters[place].pace.saw(0, 1, 2.0)
    assert tried == [[6], [7], []]


def test_drafts_that_fill_a_wide_pass_are_worth_more_than_a_few():
    """Eight requests with one good draft in three each fill the rows that cost full price, and seven go beyond them."""

    wide = CycleCosts(fixed=6.7, request=0.5, even=28.0, further=0.35)
    check = lambda rows: wide.check(8, 8 + rows)  # noqa: E731
    assert worth_drafting([(0.8, 2.0, 0.7)] * 8, requests=8, check=check) == [False] * 8  # Prose.
    assert worth_drafting([(2.5, 7.0, 0.7)] * 8, requests=8, check=check) == [True] * 8  # Code.
    assert worth_drafting([(2.5, 7.0, 0.7)] * 8, requests=8, check=lambda rows: 18.7 + rows) == [False] * 8


def test_drafts_that_do_not_pay_are_tried_again_now_and_then():
    drafters = [_drafter() for _ in range(4)]
    late = _course(drafters, [0.5] * 4, cycles=600)[100:]
    assert 0 < late.mean() < 0.1
    assert all(drafts.diagnostics()["rests"] > 1 for drafts in drafters)
    # Once the text is easier they all come back.
    assert _course(drafters, [2.8] * 4, cycles=300)[-100:].all()


def test_eight_requests_try_once_each_where_one_token_cannot_make_up_for_the_time():
    """The pass has eight rows for their drafts."""

    course = _course([_drafter() for _ in range(8)], [1.0] * 8, cycles=50)
    assert np.array_equal(course[:8], np.eye(8, dtype=bool)) and not course[8:].any()


def test_requests_that_wait_for_their_prompt_count_as_well():
    drafters = [_drafter() for _ in range(2)]
    assert not _course(drafters, [3.0] * 2, cycles=20, waiting=6).any()
    assert _course(drafters, [3.0] * 2, cycles=20).all()


def test_a_chain_is_no_deeper_than_the_pass_has_room():
    chains, blocks = [_request() for _ in range(4)], [_drafter() for _ in range(4)]
    for drafters, tokens in ((chains, 4), (blocks, 5)):
        choose_drafters([(drafts, 5) for drafts in drafters], requests=4, most=16)
        assert not any(drafts.resting for drafts in drafters)
        assert [len(drafts.offer([50], position=30, most=5).tokens) for drafts in drafters] == [tokens] * 4
    choose_drafters([(chains[0], 5)], requests=1, most=16)
    assert len(_request().offer([50], position=30, most=5).tokens) == 5


def test_a_depth_that_was_asked_for_never_rests():
    fixed = _request(policy=None)
    fixed.draft.block_cost = 2.0
    choose_drafters([(fixed, 5)], requests=8, most=16)
    assert not fixed.resting and len(fixed.offer([50], position=30, most=5).tokens) == 5


@pytest.mark.parametrize("policy", [ChainPolicy(), None])
def test_nobody_drafts_for_rows_that_the_pass_does_not_have(policy):
    drafters = [_request(policy=policy) for _ in range(3)]
    for requests in (16, 17, 32):
        choose_drafters([(drafts, 5) for drafts in drafters], requests=requests, most=max(16, requests))
        for drafts in drafters:
            assert not drafts.offer([50], position=30, most=5).tokens and drafts.draft.position == 30


def test_requests_that_asked_for_a_depth_share_the_rows_and_take_turns():
    drafters = [_request(policy=None) for _ in range(6)]
    def rooms(requests, turn, depth=5):
        choose_drafters([(drafts, depth) for drafts in drafters], requests=requests, most=16, turn=turn)
        return [drafts.room for drafts in drafters]
    assert rooms(6, 0) == [2, 2, 2, 2, 1, 1] and rooms(6, 5) == [2, 2, 2, 1, 1, 2]
    assert rooms(6, 0, depth=1) == [1] * 6
    assert np.array([rooms(12, turn) for turn in range(6)]).sum(0).tolist() == [4] * 6
    assert rooms(12, 1) == [0, 1, 1, 1, 1, 0]
    # What they leave goes to the others.
    free = _request()
    choose_drafters([(drafters[0], 3), (free, 5)], requests=2, most=16)
    assert (drafters[0].room, free.room, free.resting) == (3, 11, False)
    choose_drafters([(drafters[0], 3), (free, 5)], requests=2, most=5)
    assert (drafters[0].room, free.room, free.resting) == (3, 0, True)


def test_without_its_drafter_a_request_offers_short_copies():
    answer = [*range(70, 80), *range(5, 19)]  # It ends in 14 tokens of the prompt, too few to be sure.
    drafts = _request()
    assert not drafts.offer(answer, position=30, most=5).copied
    drafts.withdraw()
    drafts.resting = True
    offer = drafts.offer(answer, position=30, most=5)
    assert offer.copied and list(offer.tokens) == [19, 20, 21, 22] and drafts.cost == 0
    assert offer.likely == pytest.approx([0.7, 0.49, 0.343, 0.2401])


class _BlockDraft(FakeDraft):
    """Drafts for all who ask in one pass."""

    passes = None
    block_cost = 2.0

    @classmethod
    def propose_together(cls, drafts, starts, hidden, mosts, policies):
        assert len(hidden) == len(drafts)
        cls.passes.append((list(starts), list(mosts)))
        return [(tuple(start + 1 + i for i in range(most)), (0.5,) * most, 0.7) for start, most in zip(starts, mosts)]

    def cost_beside(self, blocks):
        return 2.0 / blocks

    def propose_likely(self, *args, **kwargs):
        raise AssertionError("asked alone")


def test_requests_that_need_the_drafter_ask_it_together():
    _BlockDraft.passes = []
    asking, resting, copying, deep = (_request(draft=_BlockDraft()) for _ in range(4))
    resting.resting = True
    copying._offer = None
    copying.copies.propose = lambda *args, **kwargs: (7, 8, 9, 10)
    deep.deepest = 2
    offers = offer_together([
        (asking, [50], 30, 3), (resting, [60], 30, 3), (copying, [70], 30, 5), (deep, [80], 30, 5)])
    assert _BlockDraft.passes == [([50, 80], [3, 2])]
    assert [list(offer.tokens) for offer in offers] == [[51, 52, 53], [], [7, 8, 9, 10], [81, 82]]
    assert [offer.copied for offer in offers] == [False, False, True, False]
    assert [drafts.cost for drafts in (asking, resting, copying, deep)] == [0.7, 0.0, 0.0, 0.7]
    assert not offer_together([(resting, [60], 30, 3)])[0].tokens and len(_BlockDraft.passes) == 1


def test_requests_of_a_chain_drafter_are_asked_one_after_another():
    several = [_request() for _ in range(3)]
    offers = offer_together([(drafts, [50 + i], 30, 2) for i, drafts in enumerate(several)])
    assert [offer.tokens for offer in offers] == [[51, 52], [52, 53], [53, 54]]


def test_the_price_of_a_block_falls_with_the_number_of_requests_that_draft():
    drafts = _request(draft=_BlockDraft())
    assert drafts.draft_cost(3) == 2.0 and drafts.draft_cost(3, beside=4) == 0.5
    assert _request().draft_cost(3, beside=4) == 3.0


def test_measured_costs_lie_on_straight_lines_between_the_measured_passes():
    costs = MeasuredCosts(request=0.5, rows=((1, 7.0), (2, 8.0), (8, 14.0)))
    assert [costs.check(0, rows) for rows in (1, 2, 5, 8)] == [7.0, 8.0, 11.0, 14.0]
    assert costs.check(4, 5) == 13.0
    assert costs.check(0, 14) == 20.0  # The last line goes on.


def test_drafts_are_priced_by_the_number_that_draft():
    """Two that draft side by side can be worth it at a price for two, though each expects the price of one alone."""

    expected = [(1.0, 4.0, 9.0), (1.0, 4.0, 9.0), (0.0, 4.0, 9.0)]
    settings = dict(requests=3, check=lambda rows: 10.0 + 0.25 * rows)
    assert worth_drafting(expected, **settings) == [False] * 3
    assert worth_drafting(expected, **settings, price=lambda count: 1.0) == [True, True, False]
    assert worth_drafting(expected, **settings, price=lambda count: 1.0 if count == 3 else 9.0) == [False] * 3
