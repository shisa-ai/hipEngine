"""Only verified target rows may extend the DFlash2 context."""
from types import SimpleNamespace

import pytest

from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft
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
