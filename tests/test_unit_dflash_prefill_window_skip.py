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


def _prompt_draft(window=4):
    """A DFlash2 draft whose context only remembers the positions that it has read."""

    draft = object.__new__(Qwen4DFlash2Draft)
    model = draft.model = SimpleNamespace(sliding_window=window, ctx_len=0, start=0, rows=[])

    def skip_to(position):
        model.ctx_len = model.start = position
        model.rows.clear()

    def append(rows, first=0):
        draft.read.append((first, rows))
        model.rows.extend(range(model.ctx_len, model.ctx_len + rows))

    model.skip_to, draft._append = skip_to, append
    draft.layers, draft.captured, draft.held, draft.read = (0, 1), {}, 0, []
    draft.max_sequence_length, draft.capacity = 64, 64
    return draft


def _read(draft, pieces, stands_at):
    for piece in pieces:
        draft.captured = dict.fromkeys(draft.layers, piece)
        out = draft.prime_prompt_device_chunk(
            (1,) * piece, None, previous_hidden=None, check_cancelled=lambda: None,
            stands_at=stands_at if stands_at is not None else draft.position + piece)
        assert out.size == 0 and draft.captured == {}


def test_qwen4_dflash2_reads_only_what_its_window_reaches_from_the_end_of_the_prompt():
    draft = _prompt_draft()
    _read(draft, (4, 4, 6, 2), stands_at=16)
    # The first two pieces lie before the window, and the third ends in it: only its last two rows are read.
    assert draft.read == [(4, 2), (0, 2)]
    assert draft.model.rows == [12, 13, 14, 15] and draft.position == 16
    # A prompt within the window, and one longer by a single token.
    for length, rows in ((3, [0, 1, 2]), (4, [0, 1, 2, 3]), (5, [1, 2, 3, 4])):
        draft = _prompt_draft()
        _read(draft, (length,), stands_at=length)
        assert draft.model.rows == rows and draft.position == length


def test_qwen4_dflash2_has_a_whole_window_wherever_its_state_may_be_stored():
    draft = _prompt_draft()
    for piece in (6, 1, 2, 9, 3):  # Each piece ends where the prompt could be stored.
        _read(draft, (piece,), stands_at=None)
        end = draft.position
        assert draft.model.rows[-4:] == list(range(end - 4, end))


def test_qwen4_dflash2_without_a_place_to_stand_reads_everything():
    draft = _prompt_draft()
    draft.captured = {0: 6, 1: 6}
    draft.prime_prompt_device_chunk((1,) * 6, None, previous_hidden=None, check_cancelled=lambda: None)
    assert draft.model.rows == [0, 1, 2, 3, 4, 5]
    draft.captured = {0: 3, 1: 2}  # A layer without all rows of the piece.
    with pytest.raises(RuntimeError, match="capture"):
        draft.prime_prompt_device_chunk((1,) * 6, None, previous_hidden=None, check_cancelled=lambda: None, stands_at=12)
