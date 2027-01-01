"""Chains of several requests in shared passes of the draft layer, without a device."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.runtime import qwen4_exp_mtp_slots as slots_module
from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner
from hipengine.runtime.qwen4_exp_mtp_slots import MTPDraftSlots
from hipengine.speculative.draft_policy import ChainPolicy

WIDTH = 8


def _scores(chance):
    """Sixteen scores whose best token has this probability."""

    return np.log(np.array([chance] + [(1 - chance) / 15] * 15, dtype=np.float32))


class _Table(MTPDraftSlots):
    """The real chains over a pass that answers token + 1, as likely as ``chances`` says for the token."""

    def __init__(self, slots, chances=()):
        self.slots, self.taken, self.chances, self.passes = slots, 0, dict(chances), []
        self.config, self.runtime, self.states = NS(residual_width=WIDTH), None, None
        self.index = NS(cursor_host=np.zeros(slots, np.int64), pooled_count_host=np.zeros(slots, np.int64))

    def _pass(self, slots, positions, tokens, places):
        self.passes.append((list(slots), list(positions), list(tokens), list(places)))
        self.index.pooled_count_host[slots] = np.array(positions) // 4
        ids = np.zeros((len(slots), 16), np.int32)
        ids[:, 0] = np.array(tokens) + 1
        return ids, np.stack([_scores(self.chances.get(token, 0.9)) for token in tokens])


class _Draft:
    def __init__(self, table, slot, position):
        self.slots, self.slot, self.position, self.max_sequence_length = table, slot, position, 100
        self.index, self.scored_tokens = NS(count=position, pooled_count=0), 98_304

    def _require_open(self):
        pass

    def adopt_prefix_position(self, position):
        self.position = self.index.count = position


@pytest.fixture(autouse=True)
def _no_device(monkeypatch):
    sent = []
    monkeypatch.setattr(slots_module, "enqueue_host_array_to_device", lambda buffer, array, *a, **k: sent.append(array.shape))
    return sent


def _propose(table, drafts, starts, mosts, policies):
    return Qwen4ExpGGUFMTPDraftRunner.propose_together(
        drafts, starts, [np.zeros(WIDTH, np.float32)] * len(drafts), mosts, policies)


def test_chains_of_different_lengths_leave_the_passes_one_by_one(_no_device):
    table = _Table(4, {21: 0.5, 31: 0.2})
    drafts = [_Draft(table, slot, position) for slot, position in ((2, 40), (0, 7), (3, 12))]
    policy = ChainPolicy(max_drafts=5, draft_on=0.75, check=0.45)
    answers = _propose(table, drafts, [10, 20, 30], [3, 5, 5], [None, policy, policy])
    assert [list(tokens) for tokens, _, _ in answers] == [[11, 12, 13], [21, 22], [31]]
    assert answers[0][1] == (1.0,) * 3 and answers[1][1] == pytest.approx((0.9, 0.45)) and answers[2][1] == pytest.approx((0.9,))
    # Each pass has the requests that go on, and says in which row of the last one the state of each is.
    assert table.passes == [
        ([2, 0, 3], [40, 7, 12], [10, 20, 30], [0, 1, 2]), ([2, 0, 3], [41, 8, 13], [11, 21, 31], [0, 1, 2]),
        ([2], [42], [12], [0])]
    # The last draft of the third request is not checked, so the layer has read its root only.
    assert [draft.position for draft in drafts] == [43, 9, 13]
    assert drafts[0].index.pooled_count == 10 and _no_device == [(3, WIDTH)]
    share = table.pass_cost(3) / 3
    assert [cost for _, _, cost in answers] == pytest.approx([2 * share + table.pass_cost(1), 2 * share, 2 * share])


def test_a_request_with_rare_tokens_gets_the_whole_vocabulary_for_all():
    table = _Table(2)
    drafts = [_Draft(table, slot, 30) for slot in range(2)]
    _propose(table, drafts, [5, 6], [1, 1], [None, None])
    assert table.scored_tokens == 98_304
    drafts[1].scored_tokens = None
    _propose(table, drafts, [5, 6], [1, 1], [None, None])
    assert table.scored_tokens is None


def test_a_request_whose_first_draft_is_unlikely_has_read_its_last_token():
    table = _Table(1, {5: 0.1})
    draft = _Draft(table, 0, 30)
    assert _propose(table, [draft], [5], [5], [ChainPolicy()])[0][:2] == ((), ())
    assert draft.position == 31


def test_more_requests_than_a_pass_has_room_for_take_turns():
    table = _Table(20)
    drafts = [_Draft(table, slot, 10 + slot) for slot in range(20)]
    answers = _propose(table, drafts, list(range(100, 120)), [1] * 20, [None] * 20)
    assert [len(slots) for slots, *_ in table.passes] == [16, 4] and [tokens for tokens, _, _ in answers] == [
        (token,) for token in range(101, 121)]


def test_a_draft_that_is_not_where_its_index_is_is_refused_before_the_pass():
    table = _Table(2)
    draft = _Draft(table, 1, 9)
    draft.index.count = 8
    with pytest.raises(RuntimeError, match="8 keys at position 9"):
        _propose(table, [draft], [1], [1], [None])
    with pytest.raises(ValueError, match="capacity"):
        _propose(table, [_Draft(table, 0, 98)], [1], [3], [None])
    assert not table.passes


def test_drafts_without_a_common_table_are_asked_one_by_one():
    asked = []
    drafts = [NS(slots=None, propose_likely=lambda *a, i=i, **k: asked.append((i, a[0], a[2])) or i) for i in range(2)]
    assert _propose(None, drafts, [7, 8], [1, 2], [None, None]) == [0, 1] and asked == [(0, 7, 1), (1, 8, 2)]


def test_side_by_side_a_draft_is_cheaper_than_alone():
    each = [MTPDraftSlots.pass_cost(rows) / rows for rows in (1, 2, 4, 8, 16)]
    assert each == sorted(each, reverse=True) and each[3] < 0.3 * each[0]


def test_each_draft_takes_its_part_of_the_table():
    from hipengine.core.memory import DeviceBuffer

    table = _Table(3)
    table.attention = NS(key_cache=DeviceBuffer(0x1000, 300), value_cache=DeviceBuffer(0x2000, 300))
    table.index.raw_keys, table.index.pooled_keys = DeviceBuffer(0x3000, 600), DeviceBuffer(0x4000, 30)
    table.take()
    slot, cache, keys = table.take()
    assert slot == 1 and [(part.ptr, part.nbytes) for part in (*cache, *keys)] == [
        (0x1000 + 100, 100), (0x2000 + 100, 100), (0x3000 + 200, 200), (0x4000 + 10, 10)]
    table.take()
    with pytest.raises(ValueError, match="3 draft slots are taken"):
        table.take()


class _State:
    closed = False

    def close(self):
        self.closed = True


def _movable(monkeypatch, *, free=1 << 30, fails=False):
    """A draft that owns its state, and the tables that were made for it."""

    config = NS(attention_kv_head_count=2, attention_key_length=256, indexer_key_length=128)
    draft = Qwen4ExpGGUFMTPDraftRunner.__new__(Qwen4ExpGGUFMTPDraftRunner)
    draft.closed, draft.slots, draft.position, draft.config, draft.max_sequence_length = False, None, 0, config, 1_024
    draft.runtime, draft.index, draft.attention = NS(mem_get_info=lambda: (free, free)), _State(), _State()
    tables = []

    def allocate():
        if fails:
            raise MemoryError("out of memory")
        draft.index, draft.attention = _State(), _State()

    draft._allocate_state = allocate
    monkeypatch.setattr(MTPDraftSlots, "supports", staticmethod(lambda _: True))
    monkeypatch.setattr(MTPDraftSlots, "__init__", lambda self, first, slots: tables.append(self))
    monkeypatch.setattr(MTPDraftSlots, "close", lambda self: setattr(self, "closed", True))
    return draft, tables


def test_a_draft_that_moves_gives_its_own_memory_back(monkeypatch):
    draft, tables = _movable(monkeypatch)
    before = draft.index, draft.attention
    assert draft.share_slots(4) and draft.slots is tables[0]
    assert all(state.closed for state in before) and not draft.index.closed and not draft.attention.closed
    assert draft.share_slots(8) and len(tables) == 1, "it moves once"


def test_a_draft_that_cannot_move_stays_as_it_is(monkeypatch):
    draft, tables = _movable(monkeypatch, fails=True)
    before = draft.index, draft.attention
    with pytest.raises(MemoryError):
        draft.share_slots(4)
    assert tables[0].closed and draft.slots is None and (draft.index, draft.attention) == before
    assert not any(state.closed for state in before)


def test_a_table_for_more_than_half_of_the_free_memory_is_refused(monkeypatch):
    needed = 4 * 1_024 * (2 * 2 * 256 * 2 + 2 * 128 * 4)
    draft, tables = _movable(monkeypatch, free=2 * needed - 2)
    with pytest.raises(MemoryError, match="out of memory"):
        draft.share_slots(4)
    assert not tables and draft.slots is None
    draft, tables = _movable(monkeypatch, free=2 * needed)
    assert draft.share_slots(4) and len(tables) == 1
