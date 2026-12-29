"""Only verified target rows may extend the DFlash2 context."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft, chain_length
from hipengine.speculative.draft_vocab import DEFAULT_PREFIX_SIZE as COMMON_TOKENS
from hipengine.speculative.registry import register_builtin_speculative_providers, resolve_speculative_provider
from hipengine.generation.qwen4_exp_profiles import QWEN4_35B_A3B_QUANT


def test_mixed_target_cannot_export_request_local_taps(monkeypatch):
    from hipengine.generation import qwen4_exp_gguf as serving

    monkeypatch.setattr(serving, '_shared_mtp_target_enabled', lambda: True)
    owner = SimpleNamespace(fits=lambda extent: True, runner=SimpleNamespace(supports_mixed_target=True))
    pool = SimpleNamespace(_ar_batch=owner, _row_extent=lambda row: 32)
    row = SimpleNamespace(request=SimpleNamespace(), grammar=None, mtp_budget=3, requires_mixed_taps=True)
    assert not serving.Qwen4ExpResidentServingRunner._batch_row(pool, row)
    row.requires_mixed_taps = False
    assert serving.Qwen4ExpResidentServingRunner._batch_row(pool, row)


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


@pytest.mark.parametrize('accepted', [1, 2, 4])
def test_commit_and_cancel(accepted):
    draft = object.__new__(Qwen4DFlash2Draft)
    draft.model = SimpleNamespace(ctx_len=13)
    draft.captured = {i: 4 for i in range(5)}
    draft.layers = tuple(draft.captured)
    draft.max_sequence_length = 32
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
