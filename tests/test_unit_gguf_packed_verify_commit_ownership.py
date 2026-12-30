"""Verified rows are committed only by the session whose slot still holds them.

A verification can leave its rows in the shared packed slots until the accept is known.
The bytes may outlive the right to them: the slot is reset, handed to another request, or
used again by the same session. Each case runs the real verification sync and the real
result descriptors, then watches every write of the three commit paths.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hipengine.core import DType, Device, Tensor
from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.qwen35_gguf_runner import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen35GGUFResidentSession,
)

from tests.test_unit_gguf_packed_verify_layout import _rebind_test_state

START, ROWS, HIDDEN = 256, 2, 4


class _Group:
    """Two sessions, ``a`` and ``b``, whose verified rows wait in slots 0 and 1."""

    def __init__(self, monkeypatch) -> None:
        self.writes: list[str] = []
        self.names: dict[int, str] = {}
        monkeypatch.setattr(
            Qwen35GGUFResidentSession, "_copy_session_packed_kv_segments",
            lambda _self, session, *args, packed_to_session, **kwargs:
                self._write(session) if packed_to_session else None)
        monkeypatch.setattr(
            Qwen35GGUFResidentSession, "_fused_linear_state_pair_copy",
            lambda _self, copies, **kwargs: [
                self._write_ptr(ptr) for copy in copies for ptr in (copy[1], copy[3])] or True)
        monkeypatch.setattr(
            gguf_runner, "set_decode_position_i64",
            lambda position, context, *args, **kwargs: self._write_ptr(position))
        for name in ("_commit_external_verify_state_row_device",
                     "_commit_external_pre_output_norm_hidden_row_device"):
            monkeypatch.setattr(
                Qwen35GGUFResidentSession, name,
                lambda session, *args, **kwargs: self._write(session))

        self.runtime = SimpleNamespace(
            memcpy_async=lambda dst, *args: self._write_ptr(dst),
            device_synchronize=lambda: None, stream_synchronize=lambda stream: None)
        self.runner = SimpleNamespace(
            hidden_size=HIDDEN, weights=SimpleNamespace(
                config=SimpleNamespace(layer_types=(FULL_ATTENTION, LINEAR_ATTENTION))))
        self.owner = object.__new__(Qwen35GGUFResidentSession)
        buffer = DeviceBuffer(ptr=0x10000, nbytes=4096)
        for name, value in dict(
            backend="hip_gfx1100", runner=self.runner, runtime=self.runtime,
            _verify_hidden_seed_buf=buffer, _prefill_token_buf=buffer,
            _verify_lm_out_indices_i32=buffer,
            _verify_linear_state_row_pair=lambda layer: (buffer, buffer),
        ).items():
            setattr(self.owner, name, value)
        self.packed = replace(
            _rebind_test_state(slot_count=2, blocks_per_slot=4),
            layer_conv_states=(None, buffer), layer_recurrent_states=(None, buffer))
        self.a, self.b, self.other = (self._session(name) for name in ("a", "b", "other"))
        self.results = self.verify(self.a, self.b)

    def _write_ptr(self, ptr) -> None:
        self.writes.append(self.names.get(int(ptr) & ~0xFFFFF, "slots"))

    def _write(self, session) -> None:
        self.writes.append(self.names[session.base])

    def _session(self, name: str):
        session = object.__new__(Qwen35GGUFResidentSession)
        base = (len(self.names) + 1) << 20
        self.names[base] = name
        part = [DeviceBuffer(ptr=base + 256 * index, nbytes=64) for index in range(6)]
        session.__dict__.update(
            base=base, runner=self.runner, runtime=self.runtime, _runtime_state_library=None,
            _packed_ws_state=self.owner._packed_workspace_state(), _reset_current_slot_only=True,
            _ensure_verify_block_buffers=lambda rows, *, runtime: None,
            _set_full_attention_position_device=lambda position, *, stream=0: None)
        session.scratch = SimpleNamespace(
            layer_conv_states=(None, part[1]), layer_recurrent_states=(None, part[2]),
            hidden_seed_fp32=part[3], position_buf=part[4], context_buf=part[5],
            position_host=[START], context_host=[START + 1],
            zero_states=lambda runtime, *, stream=0, set_position=False: None)
        session._target_scratch_owner = session.scratch
        session._verify_hidden_seed_buf = part[0]
        session._position = START
        return session

    def verify(self, *sessions):
        jobs = [
            dict(session=session, request_id=index, resident_slot=index, transaction_id=1)
            for index, session in enumerate(sessions)]
        layout = SimpleNamespace(
            cu_seqlens=(0, ROWS, 2 * ROWS), row_positions=(START, START + 1) * 2)
        self.owner._sync_packed_verify_initial_state(
            jobs, layout, self.packed, runtime=self.runtime, stream=0)
        described = self.owner._describe_packed_verify_device_outputs(
            jobs, layout, self.packed, self.owner._verify_hidden_seed_buf,
            self.owner._verify_hidden_seed_buf)
        self.writes.clear()
        return described

    def commit(self, path: str, results, sessions) -> None:
        if path == "single":
            for result, session in zip(results, sessions, strict=True):
                self.owner._commit_deferred_packed_verify_state(
                    result.deferred_packed_state, session,
                    commit_row_index=0, position=START + 1, hidden_rows=1)
            return
        counts = Tensor.from_handle(0x9000, (len(sessions),), DType.INT32, Device("hip", 0))
        accept = SimpleNamespace(accepted_counts=counts, commit_positions=counts)
        if path == "device":
            self.owner._commit_deferred_packed_verify_states_batch_device(
                results, sessions, accept_buffers=accept)
        else:
            self.owner._commit_deferred_packed_verify_states_batch(
                [SimpleNamespace(deferred_packed_state=result.deferred_packed_state,
                                 token_ids=[7] * ROWS) for result in results],
                sessions, accepted_counts=[0] * len(sessions), accept_buffers=accept)


def _reuse_b(group: _Group) -> None:
    group.b.reset()
    group.b._position = START
    group.verify(group.a, group.b)


PATHS = ("single", "batch", "device")
ALLOWED = {
    "nothing happened": lambda group: None,
    "a session outside the group was reset": lambda group: group.other.reset(),
    "a peer committed first": lambda group: group.owner.record_packed_commit(group.a, START + 1),
}
# Every one of these takes the rows of ``b`` away.
REFUSED = {
    "its slot was reset": lambda group: group.b.reset(),
    "its state was replaced by a clone":
        lambda group: group.b._commit_prefix_state_clone(START, stream=0),
    "another request took the slot":
        lambda group: (group.b.reset(), group.verify(group.a, group.other)),
    "the same session was reset and verified again": _reuse_b,
    "the workspace was replaced":
        lambda group: group.owner._free_packed_verify_workspace(runtime=group.runtime),
}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("event", ALLOWED)
def test_rows_still_held_are_committed(monkeypatch, path, event) -> None:
    group = _Group(monkeypatch)
    ALLOWED[event](group)
    group.commit(path, group.results, (group.a, group.b))
    assert {"a", "b"} == set(group.writes)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("event", REFUSED)
def test_rows_no_longer_held_are_refused_before_any_write(monkeypatch, path, event) -> None:
    group = _Group(monkeypatch)
    REFUSED[event](group)
    group.writes.clear()
    with pytest.raises(RuntimeError, match="no longer belong"):
        group.commit(path, group.results[1:], (group.b,))
    assert group.writes == []


@pytest.mark.parametrize("path", ("batch", "device"))
def test_one_lost_row_refuses_its_group_before_any_write(monkeypatch, path) -> None:
    """The first row is fine, and must not be written before the second is checked."""

    group = _Group(monkeypatch)
    group.b.reset()
    with pytest.raises(RuntimeError, match="no longer belong"):
        group.commit(path, group.results, (group.a, group.b))
    assert group.writes == []


@pytest.mark.parametrize("path", PATHS)
def test_a_peer_keeps_its_rows_when_another_slot_is_reset(monkeypatch, path) -> None:
    group = _Group(monkeypatch)
    group.b.reset()
    group.commit(path, group.results[:1], (group.a,))
    assert set(group.writes) == {"a"}


@pytest.mark.parametrize("path", PATHS)
def test_rows_are_not_committed_into_another_session(monkeypatch, path) -> None:
    group = _Group(monkeypatch)
    with pytest.raises(RuntimeError, match="no longer belong"):
        group.commit(path, group.results[:1], (group.b,))
    assert group.writes == []


@pytest.mark.parametrize("change", ["reset", "clone", "rewind"])
def test_a_session_checked_in_foreign_slots_leaves_them_when_its_rows_change(monkeypatch, change) -> None:
    """A pool gives the same object to the next request, whose rows are other ones."""

    group = _Group(monkeypatch)
    # ``visitor`` has slots of its own, and is checked in those of ``group.owner``.
    visitor = group._session("visitor")
    visitor.__dict__["_packed_ws_state"] = gguf_runner._PackedWorkspaceState()
    slots = group.owner._packed_slots
    slots.hold((group.a, visitor), (START, START), linear_current=True)
    visitor._position = START + ROWS
    visitor._position = START  # A rejected draft: the committed rows are the same.
    assert slots.rows_held(1, visitor) == START

    if change == "reset":
        visitor.reset()
        visitor._position = START
    elif change == "clone":
        visitor._commit_prefix_state_clone(START, stream=0)
    else:
        visitor._position = START - 1
        visitor._position = START

    assert slots.rows_held(1, visitor) == 0 and not slots.linear_held(1, visitor, START)
    assert slots.rows_held(0, group.a) == START
