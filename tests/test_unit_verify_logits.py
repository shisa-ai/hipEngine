"""A verified block's logits rows are readable only until the next LM-head write."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import verify_logits
from hipengine.runtime.qwen35_gguf_state import ResidentStateStorage, StateMemory
from hipengine.runtime.verify_logits import VerifiedLogits

VOCAB = 16


class _Heap:
    """Host memory that remembers which allocations are live."""

    def __init__(self, room=None):
        self.live, self.room = {}, room

    def allocate(self, nbytes, *, runtime):
        if self.room is not None and len(self.live) >= self.room:
            raise MemoryError("device memory is full")
        store = np.zeros(nbytes, np.uint8)
        self.live[store.ctypes.data] = store
        return DeviceBuffer(store.ctypes.data, nbytes)

    def release(self, buffer, *, runtime):
        del self.live[buffer.ptr]

    @property
    def memory(self):
        return StateMemory(None, self.allocate, self.release)


@pytest.fixture
def heap(monkeypatch):
    heap = _Heap()

    def copy(host, source, nbytes, runtime):
        assert any(start <= source.ptr and source.ptr + nbytes <= start + store.nbytes
                   for start, store in heap.live.items()), "read of freed memory"
        ctypes.memmove(host, source.ptr, nbytes)

    monkeypatch.setattr(verify_logits, "copy_device_to_host", copy)
    return heap


def _grow(session, heap, rows):
    session._state_storage().head.ensure(
        rows=rows, vocab_size=VOCAB, block_capacity=VOCAB, q8_1_bytes=8, memory=heap.memory)


@pytest.fixture
def session(heap):
    storage = ResidentStateStorage()
    session = NS(runner=NS(vocab_size=VOCAB), _state_storage=lambda: storage)
    _grow(session, heap, 4)
    return session


def _write(session, *rows):
    """One LM-head write: ask the owner for the buffer, then fill it."""
    buffer = session._state_storage().head.for_writing()
    data = np.stack(rows).astype(np.float32)
    ctypes.memmove(buffer.ptr, data.ctypes.data, data.nbytes)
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


def test_a_view_does_not_outlive_a_larger_buffer_or_teardown(session, heap):
    view = _write(session, _row(3, 1))
    _grow(session, heap, 3)  # Already fits: nothing is replaced.
    assert view.read(0, runtime=None)[1] == 4.0
    _grow(session, heap, 6)
    with pytest.raises(RuntimeError, match="overwritten"):
        view.read(0, runtime=None)

    view = _write(session, _row(3, 1))
    session._state_storage().head.close(heap.memory)
    with pytest.raises(RuntimeError, match="overwritten"):
        view.read(0, runtime=None)
    assert heap.live == {}
    # A session that is used again starts new counts from where the old ones ended.
    _grow(session, heap, 4)
    with pytest.raises(RuntimeError, match="overwritten"):
        view.read(0, runtime=None)


def test_growth_that_does_not_fit_leaves_the_old_buffers_in_use(session, heap):
    view = _write(session, _row(3, 1))
    heap.room = len(heap.live) + 2
    with pytest.raises(MemoryError):
        _grow(session, heap, 6)
    assert session._state_storage().head.rows == 4 and len(heap.live) == 6
    assert view.read(0, runtime=None)[1] == 4.0


def test_a_writer_that_bypasses_the_owner_is_still_caught(session):
    view = _write(session, _row(3, 1))
    data = _row(5, 1)
    ctypes.memmove(session._state_storage().head.logits.ptr, data.ctypes.data, data.nbytes)
    with pytest.raises(RuntimeError, match="do not match"):
        view.read(0, runtime=None)


def test_rows_outside_the_block_are_refused(session):
    view = _write(session, _row(3, 1))
    for row in (-1, 1):
        with pytest.raises(IndexError):
            view.read(row, runtime=None)


def test_a_block_that_only_found_its_tokens_gets_its_logits_when_somebody_reads_them(session):
    head, asked = session._state_storage().head, []
    head.wrote((0x500, 2))
    view = VerifiedLogits.of_latest_write(session, [3, 4])

    def block_logits():
        asked.append(head.source)
        head.source = None
        data = np.stack([_row(3, 1), _row(4, 9)]).astype(np.float32)
        ctypes.memmove(head.logits.ptr, data.ctypes.data, data.nbytes)
        return head.logits

    session.block_logits = block_logits
    assert np.array_equal(view.read(1, runtime=None), _row(4, 9)) and np.array_equal(view.read(0, runtime=None), _row(3, 1))
    assert asked == [(0x500, 2)]
    _write(session, _row(1, 2))  # A block with logits is not asked again, and ends the view.
    assert head.source is None
    with pytest.raises(RuntimeError, match="overwritten"):
        view.read(0, runtime=None)
