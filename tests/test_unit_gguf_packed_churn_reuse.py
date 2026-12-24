"""Packed slots are reused only for rows that still belong to their session.

Contracts under test (CPU, fake device):

- decode, verification and graph replay share one record of the slots, so one
  of them reusing a slot is visible to the others;
- a slot keeps rows only for the same session, and only rows that session has
  committed; a rewound, replaced or cancelled session is imported again;
- Conv/GDN state is reused only when the packed copy is the current one;
- results waiting in the slots reach their sessions before other work.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.qwen35_gguf_runner import PackedSlots, Qwen35GGUFResidentSession

from tests.test_unit_gguf_packed_kv_import_skip import _sync_fixture
from tests.test_unit_gguf_packed_verify_layout import _rebind_test_state


def _record_reuse(owner, session, *, position: int = 256) -> None:
    """Make ``owner``'s recorded reuse tokens describe ``session`` exactly."""

    owner._packed_slots.hold(
        (session,), (position,), linear_current=True, deferred_layout=object()
    )


def test_packed_decode_reuse_skips_import_for_the_same_occupant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: a genuine continuation still reuses and imports nothing.

    Without this case the rejection tests below would pass even if reuse were
    impossible, so they would prove nothing about the guard.
    """

    owner, session, layout, packed_state, kv_copies, fused_calls = _sync_fixture(
        monkeypatch
    )
    _record_reuse(owner, session)

    imported = owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == ()
    assert kv_copies == []
    assert fused_calls == []


def test_packed_decode_reuse_rejects_a_reassigned_private_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different occupant at the same position must not inherit the slot.

    Reusing here would attend over the previous occupant's KV.
    """

    owner, session, layout, packed_state, kv_copies, fused_calls = _sync_fixture(
        monkeypatch
    )
    previous_occupant = object.__new__(Qwen35GGUFResidentSession)
    owner._packed_slots.hold((previous_occupant,), (256,), linear_current=True)

    imported = owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == (0,)
    assert kv_copies == [(0, 0, 0, 256, False)]
    assert len(fused_calls) == 1


def test_packed_decode_imports_only_the_rows_it_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session moved on without the slot: only the new rows are copied."""

    owner, session, layout, packed_state, kv_copies, fused_calls = _sync_fixture(
        monkeypatch
    )
    owner._packed_slots.hold((session,), (128,), linear_current=True)

    imported = owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == (0,)
    assert kv_copies == [(0, 0, 128, 128, False)]
    assert len(fused_calls) == 1


def test_packed_decode_cancel_clears_reuse_for_the_next_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cancel path must force a re-import on the next round.

    ``discard_packed_decode_state`` is what a cancellation runs once every
    bound session is terminal. If it left the reuse tokens behind, the next
    round would bind a fresh occupant and skip its KV import.
    """

    owner, session, layout, packed_state, kv_copies, fused_calls = _sync_fixture(
        monkeypatch
    )
    _record_reuse(owner, session)

    assert owner.discard_packed_decode_state() is True
    assert owner._packed_slots == PackedSlots()

    imported = owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == (0,)
    assert kv_copies == [(0, 0, 0, 256, False)]


def test_packed_decode_reuse_is_judged_per_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replaced member is imported whole; its neighbour keeps its KV rows.

    The neighbour's Conv/GDN state is imported again, because the round in
    between overwrote the packed copy without recording a result.
    """

    owner, session, _layout, _packed_state, kv_copies, fused_calls = _sync_fixture(
        monkeypatch
    )
    other = object.__new__(Qwen35GGUFResidentSession)
    other.scratch = SimpleNamespace(
        layer_conv_states=(None, DeviceBuffer(ptr=0x800000, nbytes=64)),
        layer_recurrent_states=(None, DeviceBuffer(ptr=0x900000, nbytes=64)),
    )
    other._position = 1024
    layout = gguf_runner._build_gguf_packed_verify_layout(
        (
            gguf_runner._GGUFPackedVerifySlotBlock(
                input_token_ids=tuple(range(8)), start_position=256
            ),
            gguf_runner._GGUFPackedVerifySlotBlock(
                input_token_ids=(7,), start_position=1024
            ),
        ),
        slot_capacity=2048,
    )
    packed_state = replace(
        _rebind_test_state(slot_count=2, blocks_per_slot=4),
        layer_conv_states=(None, DeviceBuffer(ptr=0xA00000, nbytes=64)),
        layer_recurrent_states=(None, DeviceBuffer(ptr=0xB00000, nbytes=64)),
    )
    owner._packed_slots.hold((session, other), (256, 1024), linear_current=True)

    imported = owner._sync_packed_decode_initial_state(
        (session, other), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == ()
    assert kv_copies == []
    assert fused_calls == []

    # Slot 1 is now occupied by a different session at the same position.
    replacement = object.__new__(Qwen35GGUFResidentSession)
    replacement.scratch = SimpleNamespace(
        layer_conv_states=(None, DeviceBuffer(ptr=0xC00000, nbytes=64)),
        layer_recurrent_states=(None, DeviceBuffer(ptr=0xD00000, nbytes=64)),
    )
    replacement._position = 1024

    imported = owner._sync_packed_decode_initial_state(
        (session, replacement), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
    )

    assert imported == (0, 1)
    assert kv_copies == [(1, 0, 0, 1024, False)]


def _verify_sync(owner, session, packed_state, *, start_position: int) -> None:
    owner.backend = "hip_gfx1100"
    session.runner = owner.runner
    owner._sync_packed_verify_initial_state(
        [{"session": session}],
        SimpleNamespace(cu_seqlens=(0,), row_positions=(start_position,)),
        packed_state,
        runtime=SimpleNamespace(memcpy_async=lambda *args: None),
        stream=0,
    )


def test_verification_takes_the_slots_over_from_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    owner, session, _layout, packed_state, kv_copies, _ = _sync_fixture(monkeypatch)
    previous = object.__new__(Qwen35GGUFResidentSession)
    previous.scratch, previous._position = session.scratch, 256
    owner._packed_slots.hold((previous,), (256,), linear_current=True)

    _verify_sync(owner, session, packed_state, start_position=256)

    assert kv_copies == [(0, 0, 0, 256, False)]
    # Decode of the previous group must not find its old rows any more.
    assert owner._packed_slots.rows_held(0, previous) == 0
    assert owner._packed_slots.linear_current is False


def test_verification_first_returns_deferred_decode_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, session, _layout, packed_state, kv_copies, _ = _sync_fixture(monkeypatch)
    _record_reuse(owner, session)
    flushed = []

    def flush(*, stream=0):
        flushed.append(list(kv_copies))
        owner._packed_slots.deferred_layout = None
        return True

    owner.flush_packed_decode_state = flush
    _verify_sync(owner, session, packed_state, start_position=256)
    assert flushed == [[]]

    owner.flush_packed_decode_state = lambda *, stream=0: False
    owner._packed_slots.deferred_layout = object()
    with pytest.raises(RuntimeError, match="verification could not flush"):
        _verify_sync(owner, session, packed_state, start_position=256)


def test_rejected_candidate_rows_are_imported_again(monkeypatch: pytest.MonkeyPatch) -> None:
    owner, session, _layout, packed_state, kv_copies, _ = _sync_fixture(monkeypatch)
    _verify_sync(owner, session, packed_state, start_position=256)
    kv_copies.clear()

    # Eight candidate rows were written, two accepted; a scalar step follows.
    owner.record_packed_commit(session, 258)
    session._position = 259
    _verify_sync(owner, session, packed_state, start_position=259)

    assert kv_copies == [(0, 0, 258, 1, False)]


def test_rewound_session_does_not_match_its_old_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    owner, session, _layout, packed_state, kv_copies, _ = _sync_fixture(monkeypatch)
    session.__dict__["_packed_ws_state"] = owner._packed_workspace_state()
    owner._packed_slots.hold((session,), (256,), linear_current=True)

    session._position = 100
    session._position = 200
    _verify_sync(owner, session, packed_state, start_position=200)

    assert kv_copies == [(0, 0, 0, 200, False)]

    owner._packed_slots.hold(
        (session,), (200,), linear_current=True, deferred_layout=object()
    )
    with pytest.raises(RuntimeError, match="cannot rewind"):
        session._position = 100


@pytest.mark.parametrize("packed_is_current", (True, False))
def test_changing_who_holds_the_linear_state_flushes_first(
    monkeypatch: pytest.MonkeyPatch, packed_is_current: bool,
) -> None:
    owner, session, layout, packed_state, _kv_copies, fused_calls = _sync_fixture(monkeypatch)
    owner._packed_slots.hold(
        (session,), (256,), linear_current=packed_is_current, deferred_layout=object()
    )
    flushed = []

    def flush(*, stream=0):
        flushed.append(len(fused_calls))
        owner._packed_slots.deferred_layout = None
        return True

    owner.flush_packed_decode_state = flush
    owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state,
        runtime=SimpleNamespace(), stream=0,
        copy_linear_state=not packed_is_current,
    )

    assert flushed == [0]
    assert len(fused_calls) == (0 if packed_is_current else 1)


def test_new_request_at_position_zero_does_not_inherit_linear_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unowned slot holds no rows, which is not the same as rows up to zero."""

    owner, session, _layout, packed_state, kv_copies, fused_calls = _sync_fixture(monkeypatch)
    previous = object.__new__(Qwen35GGUFResidentSession)
    owner._packed_slots.hold((previous,), (0,), linear_current=True)
    session._position = 0
    layout = gguf_runner._build_gguf_packed_verify_layout(
        (gguf_runner._GGUFPackedVerifySlotBlock(input_token_ids=(1, 2), start_position=0),),
        slot_capacity=512,
    )

    imported = owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state, runtime=SimpleNamespace(), stream=0
    )

    assert imported == (0,)
    assert len(fused_calls) == 1
    assert kv_copies == []


def test_graph_over_the_slots_is_closed_when_another_group_takes_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, session, layout, packed_state, _kv_copies, _ = _sync_fixture(monkeypatch)
    previous = object.__new__(Qwen35GGUFResidentSession)
    previous.scratch, previous._position = session.scratch, 256
    closed = []

    def record(name):
        graph = SimpleNamespace(closed=False)

        def close():
            graph.closed = True
            closed.append(name)

        graph.close = close
        owner._graph_lifetime().register(graph)

    owner._packed_slots.hold((session,), (256,), linear_current=True)
    record("same group")
    owner._sync_packed_decode_initial_state(
        (session,), layout, packed_state, runtime=SimpleNamespace(), stream=0
    )
    assert closed == []

    owner._sync_packed_decode_initial_state(
        (previous,), layout, packed_state, runtime=SimpleNamespace(), stream=0
    )
    assert closed == ["same group"]

    record("before verification")
    _verify_sync(owner, session, packed_state, start_position=256)
    assert closed == ["same group", "before verification"]


@pytest.mark.parametrize(
    "call",
    (
        lambda session: session.step(1),
        lambda session: session.step_async_top1(1, stream=0),
        lambda session: session.verify_target_block((1, 2)),
        lambda session: session.verify_target_block_serial_exact((1, 2)),
        lambda session: session.step_rows((1,)),
    ),
    ids=("step", "step_async", "verify_block", "verify_serial", "step_rows"),
)
def test_scalar_execution_first_collects_its_deferred_packed_results(
    monkeypatch: pytest.MonkeyPatch, call
) -> None:
    """A caller that forgets to flush must not decode from the older state."""

    owner, session, *_ = _sync_fixture(monkeypatch)
    session.__dict__["_packed_ws_state"] = owner._packed_workspace_state()
    session.runner = SimpleNamespace(
        vocab_size=8, weights=object(), hidden_size=4, __dict__={}
    )
    session.runtime = SimpleNamespace()
    session.scratch.max_positions = 1024
    session._target_scratch_owner = session.scratch
    session.max_batch_size = 1
    session._token_buf = session._hidden_a = session._hidden_b = session._logits_buf = object()

    class Flushed(Exception):
        pass

    def flush(*, stream=0):
        raise Flushed

    session.flush_packed_decode_state = flush
    owner._packed_slots.hold(
        (session,), (256,), linear_current=True, deferred_layout=object()
    )
    with pytest.raises(Flushed):
        call(session)

    # Another group's deferred results are not this session's concern.
    owner._packed_slots.hold(
        (object(),), (256,), linear_current=True, deferred_layout=object()
    )
    session._use_own_state(stream=0)


def test_verified_rows_cannot_be_committed_once_the_slots_changed_hands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The commit would copy another request's rows into this session."""

    owner, session, _layout, packed_state, _kv, _fused = _sync_fixture(monkeypatch)
    _verify_sync(owner, session, packed_state, start_position=256)
    left = SimpleNamespace(claim=owner._packed_slots.claim)
    owner._require_verified_rows(left)

    # Accepting one row's drafts and resetting an unrelated session change nothing here.
    owner.record_packed_commit(session, 258)
    owner._packed_slots.release(object())
    owner._require_verified_rows(left)

    _verify_sync(owner, session, packed_state, start_position=256)
    with pytest.raises(RuntimeError, match="overwritten before their commit"):
        owner._require_verified_rows(left)


@pytest.mark.parametrize("work", ("slot_reset", "state_clone", "recurrent_copy"))
def test_other_rows_results_keep_waiting_while_one_session_works_on_its_own(
    monkeypatch: pytest.MonkeyPatch, work: str,
) -> None:
    owner, session, _layout, _packed, _kv, _fused = _sync_fixture(monkeypatch)
    session.__dict__["_packed_ws_state"] = owner._packed_workspace_state()
    session.runtime = SimpleNamespace()
    session.scratch.zero_states = lambda runtime, *, stream=0, set_position=False: None
    session._target_scratch_owner = session.scratch
    session._reset_current_slot_only = True
    session._set_full_attention_position_device = lambda position, *, stream=0: None
    flushes = []

    def flush(*, stream=0):
        flushes.append(stream)
        owner._packed_slots.deferred_layout = None
        return True

    session.flush_packed_decode_state = flush

    def run() -> None:
        if work == "slot_reset":
            session.reset(stream=3)
        elif work == "state_clone":
            session._commit_prefix_state_clone(256, stream=3)
        else:
            monkeypatch.setattr(
                gguf_runner.RecurrentStateCopy, "capture", lambda *a, **k: "copy")
            assert session.capture_recurrent_state() == "copy"

    others = (object(), object())
    waiting = object()
    owner._packed_slots.hold(others, (5, 7), linear_current=True, deferred_layout=waiting)
    run()
    assert flushes == []
    assert owner._packed_slots.deferred_layout is waiting
    assert owner._packed_slots.holds(others)

    owner._packed_slots.hold(
        (others[0], session), (5, 256), linear_current=True, deferred_layout=waiting)
    run()
    assert len(flushes) == 1


@pytest.mark.parametrize("continues", (True, False))
def test_only_the_same_group_keeps_its_graphs_and_waiting_results(
    monkeypatch: pytest.MonkeyPatch, continues: bool,
) -> None:
    owner, session, _layout, _packed, _kv, _fused = _sync_fixture(monkeypatch)
    events = []
    owner._invalidate_live_packed_decode_graphs = lambda: events.append("close graphs")
    owner.flush_packed_decode_state = lambda *, stream=0: events.append("flush") or True
    group = (session, object())
    owner._packed_slots.hold(group, (5, 7), linear_current=True, deferred_layout=object())

    owner._take_packed_slots(
        "decode", stream=0, continues=group if continues else tuple(reversed(group)))

    assert events == ([] if continues else ["close graphs", "flush"])
