"""A verified block's logits rows are readable only until the next LM-head write."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.verify_logits import VerifiedLogits, invalidate_verify_logits

VOCAB = 16


@pytest.fixture
def session(monkeypatch):
    import ctypes

    from hipengine.runtime import verify_logits

    monkeypatch.setattr(
        verify_logits, "copy_device_to_host",
        lambda host, source, nbytes, runtime: ctypes.memmove(host, source.ptr, nbytes))
    store = np.zeros((8, VOCAB), np.float32)
    return NS(runner=NS(vocab_size=VOCAB), store=store,
              _verify_logits_buf=DeviceBuffer(store.ctypes.data, store.nbytes))


def _write(session, *rows):
    """One LM-head write, as every writer does it: retire old views, then write."""
    invalidate_verify_logits(session)
    session.store[: len(rows)] = rows
    return VerifiedLogits.of_latest_write(session, [int(np.argmax(row)) for row in rows])


def _row(top, other):
    row = np.zeros(VOCAB, np.float32)
    row[top], row[other] = 5.0, 4.0
    return row


def test_rows_with_the_same_winner_keep_their_own_distribution(session):
    # Same greedy token, different distributions: argmax cannot tell them apart.
    first, second = _row(3, 1), _row(3, 9)
    view = _write(session, first, second)
    assert np.array_equal(view.read(0, runtime=None), first)
    assert np.array_equal(view.read(1, runtime=None), second)


def test_a_later_block_with_the_same_winners_retires_the_view(session):
    stale = _write(session, _row(3, 1), _row(4, 1))
    fresh = _write(session, _row(3, 9), _row(4, 9))
    with pytest.raises(RuntimeError, match="overwritten"):
        stale.read(0, runtime=None)
    assert fresh.read(0, runtime=None)[9] == 4.0


def test_growth_or_close_retires_the_view(session):
    view = _write(session, _row(3, 1))
    session._verify_logits_buf = None
    with pytest.raises(RuntimeError, match="overwritten"):
        view.read(0, runtime=None)


def test_a_writer_that_does_not_retire_views_is_still_caught(session):
    view = _write(session, _row(3, 1))
    session.store[0] = _row(5, 1)
    with pytest.raises(RuntimeError, match="do not match"):
        view.read(0, runtime=None)


def test_rows_outside_the_block_are_refused(session):
    view = _write(session, _row(3, 1))
    for row in (-1, 1):
        with pytest.raises(IndexError):
            view.read(row, runtime=None)
