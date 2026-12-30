"""Long-prompt prefill chunks before the DFlash sliding window are skipped."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.muse_glimmer_dflash import _inject_prompt_taps
from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter


def test_muse_tap_sink_skips_chunks_before_last_window():
    events = []

    class Drafter:
        def skip_to(self, position):
            events.append(("skip", position))

        def inject(self, taps, begin):
            events.append(("inject", begin, len(taps)))

    _inject_prompt_taps(Drafter(), 4, 12, [0] * 4, 0)
    _inject_prompt_taps(Drafter(), 4, 12, [0] * 4, 4)
    _inject_prompt_taps(Drafter(), 4, 12, [0] * 4, 8)
    assert events == [("skip", 4), ("inject", 4, 4), ("inject", 8, 4)]


def test_muse_tap_sink_injects_all_without_window():
    events = []

    class Drafter:
        def skip_to(self, position):
            events.append(("skip", position))

        def inject(self, taps, begin):
            events.append(("inject", begin, len(taps)))

    _inject_prompt_taps(Drafter(), 0, 100, [0] * 4, 0)
    assert events == [("inject", 0, 4)]


def test_muse_staged_tap_sink_uses_absolute_window_and_no_host_injection():
    from unittest.mock import Mock, call

    d = Mock()
    for begin in (0, 4, 8):
        _inject_prompt_taps(d, 4, 12, 4, begin)
    assert d.mock_calls == [call.skip_to(4), call.inject_staged(4, 4), call.inject_staged(4, 8)]
    _inject_prompt_taps(d, 0, 100, 1, 0)
    d.inject_staged.assert_called_with(1, 0)
    d.inject.assert_not_called()


def test_dflash2_skip_to_advances_absolute_cursor():
    d = object.__new__(DFlash2NativeDrafter)
    d.sliding_window = 4
    d.max_context_len = 100
    d.ctx_len = 0
    d._kv_start = 0
    d._context_chunk = 4
    d.hidden_size = 1
    d._kv_capacity = 32
    d._write_ctx_kv = lambda *args: None
    d.skip_to(50)
    assert (d.ctx_len, d._kv_start) == (50, 50)
    assert d.can_resume(50) is False
    d._append_ctx_kv(0, np.arange(50, 54, dtype=np.int32), 4)
    assert (d.ctx_len, d._kv_start) == (54, 50)
    assert d.can_resume(54) is True
    with pytest.raises(ValueError, match="advance forward"):
        d.skip_to(53)
    with pytest.raises(ValueError, match="overflow"):
        d.skip_to(101)


def test_qwen4_dflash2_prompt_chunk_skips_before_window():
    draft = object.__new__(Qwen4DFlash2Draft)
    draft.model = SimpleNamespace(
        sliding_window=4, ctx_len=0, _kv_start=0,
        skip_to=lambda position: setattr(draft.model, "ctx_len", position) or setattr(draft.model, "_kv_start", position),
    )
    draft.captured, draft.held = {0: 2}, 0
    calls = []
    draft.trim = lambda end: calls.append(end)
    out = draft.prime_prompt_device_chunk(
        (1, 2, 3, 4), None, previous_hidden=None, check_cancelled=lambda: None,
        total_prompt_tokens=20,
    )
    assert out.size == 0
    assert draft.captured == {}
    assert draft.model.ctx_len == 4 and draft.model._kv_start == 4
    assert calls == []
    draft.prime_prompt_device_chunk(
        (1, 2), None, previous_hidden=None, check_cancelled=lambda: None,
        total_prompt_tokens=None,
    )
    assert calls == [6]
