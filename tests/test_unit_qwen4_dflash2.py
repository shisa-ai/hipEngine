"""Only verified target rows may extend the DFlash2 context."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft, chain_length
from hipengine.speculative.draft_vocab import DEFAULT_PREFIX_SIZE as COMMON_TOKENS
from hipengine.speculative.registry import register_builtin_speculative_providers, resolve_speculative_provider
from hipengine.generation.qwen4_exp_profiles import QWEN4_35B_A3B_QUANT


def test_draft_head_capability(monkeypatch):
    from hipengine.kernels.hip_gfx1100.quant import loom_q6

    monkeypatch.setattr(loom_q6, 'find_loom_compiler', lambda: 'loom-compile')
    select = loom_q6.draft_head_factory
    assert select('hip_gfx1100', 'gguf_q6_k', 248320) is not None
    assert select('hip_gfx1151', 'gguf_q6_k', 248320) is None
    assert select('hip_gfx1100', 'gguf_q5_k', 248320) is None
    assert select('hip_gfx1100', 'gguf_q6_k', 248319) is None
    monkeypatch.setattr(loom_q6, 'find_loom_compiler', lambda: None)
    assert select('hip_gfx1100', 'gguf_q6_k', 248320) is None


def test_registry():
    register_builtin_speculative_providers()
    assert resolve_speculative_provider(provider='qwen4_exp_dflash2', target_model='qwen4_exp_gguf',
                                        backend='hip_gfx1100', quant=QWEN4_35B_A3B_QUANT)


def test_narrow_products_only_use_registered_kernels():
    from hipengine.generation.qwen4_dflash2 import narrow_products

    assert narrow_products('hip_gfx1100') is None
    assert narrow_products('hip_gfx1151') is not None


def test_reset_and_restore_use_bounded_draft_context():
    draft = object.__new__(Qwen4DFlash2Draft)
    calls = []
    draft.model = SimpleNamespace(
        ctx_len=20,
        reset_context=lambda: calls.append('reset'),
        truncate=lambda position: calls.append(('truncate', position)),
    )
    draft.captured = {0: 1}
    draft.reset()
    assert calls == ['reset'] and not draft.captured
    draft.captured = {0: 1}
    draft.restore(SimpleNamespace(position=13))
    assert calls == ['reset', ('truncate', 13)] and not draft.captured


def _draft(*, capacity=32):
    draft = object.__new__(Qwen4DFlash2Draft)
    draft.model = SimpleNamespace(ctx_len=13)
    draft.captured = {i: 4 for i in range(5)}
    draft.layers = tuple(draft.captured)
    draft.max_sequence_length, draft.capacity, draft.held = 64, capacity, 0
    draft._first = draft
    return draft


@pytest.mark.parametrize('accepted', [1, 2, 4])
def test_commit_and_cancel(accepted):
    draft = _draft()
    called = []
    draft._append = called.append
    checkpoint = draft.snapshot()
    draft.trim(13 + accepted)
    assert called == [accepted] and draft.position == 13 + accepted
    draft.restore(checkpoint)
    assert draft.position == 13 and not draft.captured
    with pytest.raises(RuntimeError, match='capture'):
        draft.trim(14)
    assert called == [accepted]


def test_held_rows_are_read_in_one_go(monkeypatch):
    """In cycles without a draft the accepted rows stay in the tap scratch, one behind the other."""

    from hipengine.generation import qwen4_dflash2 as module

    copies, read, draft = [], [], _draft(capacity=40)
    draft.captured.clear()
    draft.runtime = SimpleNamespace(
        stream_is_capturing=lambda stream: False, memcpy_async=lambda to, ptr, size, *args: copies.append((to, size)))
    draft.buffers = {layer: SimpleNamespace(ptr=0x100000 * (layer + 1)) for layer in draft.layers}
    draft._append = read.append
    row = 2048 * 4
    for held, rows, kept in ((0, 3, 2), (2, 1, 1), (3, 4, 1)):
        assert draft.held == held
        for layer in draft.layers:
            draft.capture(layer, 0x1, rows, 0)
        assert copies[-1] == (0x500000 + held * row, rows * row)
        draft.hold(kept)
    assert draft.position == 17 and not read
    before = draft.snapshot()
    draft.read_held()
    assert read == [4] and draft.held == 0 and draft.position == before.position == draft.model.ctx_len == 17
    # The scratch always has room for the longest chain of a check, 32 rows.
    for _ in range(5):
        for layer in draft.layers:
            draft.capture(layer, 0x1, 32, 0)
        draft.hold(7)
    assert read == [4, 14, 14] and draft.position == 52
    draft.restore(SimpleNamespace(position=50))
    assert draft.held == 5 and draft.position == 50, "rows that were not read yet are just forgotten"
    with pytest.raises(RuntimeError, match='capture'):
        draft.hold(1)


def test_likely_drafts_come_with_their_chances():
    draft = _draft()
    scores = _scores(0.9, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9)
    draft._block = lambda start: ([start + i for i in range(1, 8)], scores)
    tokens, likely, cost = draft.propose_likely(10, None, 3, policy=object())
    assert tokens == (11, 12, 13) and cost == draft.block_cost
    assert np.allclose(likely, (0.9, 0.45, 0.405), atol=1e-6)
    assert draft.propose_likely(10, None, 2)[1] == (1.0, 1.0), "a depth that was asked for is not questioned"
    scores[0, 0] = np.nan
    assert draft.propose_likely(10, None, 2, policy=object())[1] == (1.0, 1.0)


def test_several_requests_draft_in_as_few_passes_as_they_fit_into():
    first, passes = _draft(), []
    others = [_draft() for _ in range(9)]
    for draft in others:
        draft._first = first
    first.batch = object()

    def blocks(drafts, starts):
        passes.append((tuple(drafts), tuple(starts)))
        return [([start + i for i in range(1, 8)], _scores(*[0.9] * 7)) for start in starts]

    first._blocks = blocks
    starts, mosts = list(range(10, 100, 10)), [1, 2, 3, 4, 5, 6, 7, 1, 2]
    answers = Qwen4DFlash2Draft.propose_together(others, starts, [None] * 9, mosts, [None] * 8 + [object()])
    assert passes == [(tuple(others[:8]), tuple(starts[:8])), ((others[8],), (90,))]
    assert [tokens for tokens, _, _ in answers] == [
        tuple(start + i for i in range(1, most + 1)) for start, most in zip(starts, mosts)]
    assert [cost for _, _, cost in answers] == [first.cost_beside(8)] * 8 + [first.block_cost]
    assert first.cost_beside(8) < first.cost_beside(2) < first.block_cost < 2.0
    assert np.allclose(answers[8][1], (0.9, 0.81), atol=1e-6) and set(answers[0][1]) == {1.0}


def _scores(*winners):
    """Selector logits over 16 candidates whose winner has the given probability."""
    rows = []
    for p in winners:
        rows.append(np.log([p] + [(1.0 - p) / 15] * 15))
    return np.array(rows, dtype=np.float32)


def test_a_confident_draft_is_verified_whole_and_a_doubtful_one_is_cut():
    assert chain_length(_scores(*[0.99] * 7), 7) == 7
    assert chain_length(_scores(*[0.99] * 7), 3) == 3
    assert chain_length(_scores(0.95, 0.95, 0.1, 0.99, 0.99, 0.99, 0.99), 7) == 2
    # One token always goes along: a cycle verifies at least two rows.
    assert chain_length(_scores(*[0.0667] * 7), 7) == 1
    # Where a check costs less beside one more row, an unsure draft is left out sooner.
    unsure = _scores(0.9, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6)
    assert chain_length(unsure, 7, 2.0) < chain_length(unsure, 7, 14.0)


def test_scores_that_are_not_finite_do_not_choose():
    scores = _scores(*[0.5] * 7)
    scores[2, 3] = np.nan
    assert chain_length(scores, 7) == 7


def test_a_pass_for_several_requests_scores_what_suits_all():
    from hipengine.speculative.draft_vocab import common_to_all

    assert common_to_all([COMMON_TOKENS, COMMON_TOKENS]) == COMMON_TOKENS
    assert common_to_all([COMMON_TOKENS, None]) is None and common_to_all([None]) is None and common_to_all([]) is None


def test_a_draft_scores_the_common_tokens_unless_the_text_uses_others():
    draft = Qwen4DFlash2Draft.__new__(Qwen4DFlash2Draft)
    draft.model = SimpleNamespace(vocab_size=248320)
    draft.begin_draft_vocabulary(())
    assert draft.scored_tokens is None
    draft.prepare_draft_vocabulary([5] * 40, anchor=5)
    assert draft.scored_tokens == COMMON_TOKENS
    draft.prepare_draft_vocabulary([5] * 30 + [200_000], anchor=200_000)
    assert draft.scored_tokens == COMMON_TOKENS
    draft.prepare_draft_vocabulary([5] * 30 + [200_000, 200_001], anchor=200_001)
    assert draft.scored_tokens is None
    # Only the recent text counts.
    draft.prepare_draft_vocabulary([200_000] * 9 + [5] * 32, anchor=5)
    assert draft.scored_tokens == COMMON_TOKENS
    draft.model.vocab_size = COMMON_TOKENS
    draft.prepare_draft_vocabulary([5] * 40, anchor=5)
    assert draft.scored_tokens is None
