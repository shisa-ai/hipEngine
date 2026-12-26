"""The copy of a NextN drafter's state: what is in it, and what a slot holds after it was put back.

A prompt that goes on from a stored beginning gives its drafter no hidden rows for that. So the
drafter's state is copied to the host where the prompt is stored, and written into the slot of the
request that comes later. These tests check the bytes with a device made of host memory.
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import DeviceBuffer
import hipengine.runtime.qwen35_gguf_nextn as nextn_module
from hipengine.runtime.qwen35_gguf_nextn import (
    Qwen35GGUFNextNExecutor,
    Qwen35GGUFNextNPrefixCheckpoint,
)

PHYSICAL_SLOTS = 2
MAX_POSITIONS = 8
ROW_NBYTES = 16
HIDDEN_NBYTES = 32
STATE_NBYTES = 64
DEVICE_BYTES = 1 << 20
# Bump allocations live above the scratch regions the tests hand the executor.
BUMP_BASE = 1 << 19


class _FakeDevice:
    """A byte-accurate fake device: a pointer is an offset into one bytearray.

    Copies really move bytes, so a device-to-host capture followed by a
    host-to-device restore can be compared byte for byte without a GPU.
    """

    def __init__(self) -> None:
        self.memory = bytearray(DEVICE_BYTES)
        self._bump = BUMP_BASE
        self.allocation_sizes: dict[int, int] = {}
        self.frees: list[int] = []
        self.calls: list[tuple[int, int, int, int]] = []

    @property
    def allocations(self) -> tuple[int, ...]:
        return tuple(self.allocation_sizes)

    def malloc(self, nbytes: int) -> int:
        ptr = self._bump
        self._bump += (int(nbytes) + 63) & ~63
        if self._bump > DEVICE_BYTES:
            raise MemoryError("fake device is full")
        self.allocation_sizes[ptr] = int(nbytes)
        return ptr

    def free(self, ptr: int) -> None:
        self.frees.append(int(ptr))

    def write(self, ptr: int, payload: bytes) -> None:
        self.memory[int(ptr) : int(ptr) + len(payload)] = payload

    def fill(self, ptr: int, nbytes: int, value: int) -> None:
        self.memory[int(ptr) : int(ptr) + int(nbytes)] = bytes([value]) * int(nbytes)

    def read(self, ptr: int, nbytes: int) -> bytes:
        return bytes(self.memory[int(ptr) : int(ptr) + int(nbytes)])

    def memcpy(self, dst, src, nbytes, kind) -> None:
        count = int(nbytes)
        kind = int(kind)
        self.calls.append((int(dst), int(src), count, kind))
        if kind == int(HipMemcpyKind.DEVICE_TO_DEVICE):
            self.memory[int(dst) : int(dst) + count] = self.memory[
                int(src) : int(src) + count
            ]
        elif kind == int(HipMemcpyKind.DEVICE_TO_HOST):
            ctypes.memmove(int(dst), bytes(self.memory[int(src) : int(src) + count]), count)
        elif kind == int(HipMemcpyKind.HOST_TO_DEVICE):
            self.memory[int(dst) : int(dst) + count] = ctypes.string_at(int(src), count)
        else:
            raise AssertionError(f"unexpected memcpy kind {kind}")

    def memset(self, ptr, value, nbytes) -> None:
        self.fill(ptr, nbytes, value)

    def device_synchronize(self) -> None:
        return None


def _cursor(value: int) -> np.ndarray:
    """Stand-in for the slot's pinned host cursor cell."""

    cell = np.zeros(1, dtype=np.int64)
    cell[0] = int(value)
    return cell


def _cache(ptr: int) -> DeviceBuffer:
    return DeviceBuffer(ptr, PHYSICAL_SLOTS * MAX_POSITIONS * ROW_NBYTES)


def _slot_scratch(*, position: int, context: int, ptr_base: int = 0x1000):
    """One provider slot view: two layers, the second without full attention."""

    return SimpleNamespace(
        layer_conv_states=(
            DeviceBuffer(ptr_base + 0x000, STATE_NBYTES),
            DeviceBuffer(ptr_base + 0x100, STATE_NBYTES),
        ),
        layer_recurrent_states=(
            DeviceBuffer(ptr_base + 0x200, STATE_NBYTES),
            DeviceBuffer(ptr_base + 0x300, STATE_NBYTES),
        ),
        full_key_caches=(
            _cache(ptr_base + 0x400),
            None,
        ),
        full_value_caches=(
            _cache(ptr_base + 0x800),
            None,
        ),
        position_host=_cursor(position),
        context_host=_cursor(context),
        position_buf=DeviceBuffer(ptr_base + 0xC00, 8),
        context_buf=DeviceBuffer(ptr_base + 0xC08, 8),
        max_positions=MAX_POSITIONS,
        hidden_size=HIDDEN_NBYTES // 2,
    )


def _executor(monkeypatch, device: _FakeDevice, scratches: dict[int, SimpleNamespace]):
    """Bind an executor to ``device`` without touching global memory stats."""

    def fake_malloc(nbytes: int, *, runtime=None) -> DeviceBuffer:
        del runtime
        return DeviceBuffer(device.malloc(int(nbytes)), int(nbytes))

    def fake_free(buffer, *, runtime=None) -> None:
        del runtime
        device.free(buffer.ptr)

    def fake_copy_host_array_to_device(buffer, array, nbytes=None, *, runtime) -> None:
        del runtime
        count = array.nbytes if nbytes is None else int(nbytes)
        device.memcpy(buffer.ptr, int(array.ctypes.data), count,
                      HipMemcpyKind.HOST_TO_DEVICE)

    def fake_copy_device_to_host(host_ptr, buffer, nbytes=None, *, runtime) -> None:
        del runtime
        device.memcpy(host_ptr, buffer.ptr, buffer.nbytes if nbytes is None else nbytes,
                      HipMemcpyKind.DEVICE_TO_HOST)

    monkeypatch.setattr(nextn_module, "malloc", fake_malloc)
    monkeypatch.setattr(nextn_module, "free", fake_free)
    monkeypatch.setattr(
        nextn_module, "copy_host_array_to_device", fake_copy_host_array_to_device
    )
    monkeypatch.setattr(nextn_module, "copy_device_to_host", fake_copy_device_to_host)

    executor = object.__new__(Qwen35GGUFNextNExecutor)
    executor.runtime = device
    executor.max_requests = len(scratches)
    executor._request_slots = {rid: slot for slot, rid in enumerate(scratches)}
    executor._batch_sessions = None
    by_slot = {slot: scratch for slot, scratch in enumerate(scratches.values())}
    executor.scratch = SimpleNamespace(
        slot_count=PHYSICAL_SLOTS,
        for_slot=lambda slot, span_role: by_slot[int(slot)],
    )
    return executor


HIDDEN = DeviceBuffer(0x2000, HIDDEN_NBYTES)


def _fill(device, scratch, seed):
    """Give every state and cache of a slot view bytes of its own."""

    for index, buffer in enumerate((*scratch.layer_conv_states, *scratch.layer_recurrent_states,
                                    scratch.full_key_caches[0], scratch.full_value_caches[0])):
        device.write(buffer.ptr, np.random.default_rng((seed, index)).bytes(buffer.nbytes))


def _states(scratch):
    return [state for pair in zip(scratch.layer_conv_states, scratch.layer_recurrent_states) for state in pair]


def _rows(device, scratch, slot, first, last):
    return [device.read(cache.ptr + (slot * MAX_POSITIONS + first) * ROW_NBYTES, (last - first) * ROW_NBYTES)
            for cache in (scratch.full_key_caches[0], scratch.full_value_caches[0])]


def _pair(monkeypatch, *, known=5):
    """An executor with a request 7 that has read ``known`` tokens, and a request 8 in a used slot."""

    source = _slot_scratch(position=known - 1, context=known, ptr_base=0x1000)
    destination = _slot_scratch(position=0, context=0, ptr_base=0x5000)
    device = _FakeDevice()
    for seed, scratch in enumerate((source, destination)):
        _fill(device, scratch, seed)
    device.write(HIDDEN.ptr, bytes(range(HIDDEN_NBYTES)))
    return device, _executor(monkeypatch, device, {7: source, 8: destination}), source, destination


def test_a_copy_has_the_rows_before_its_position_and_takes_no_device_memory(monkeypatch) -> None:
    device, executor, source, _destination = _pair(monkeypatch)
    copy = executor.snapshot_prefix_state(7, prefix_len=5, boundary_hidden=HIDDEN)
    assert isinstance(copy, Qwen35GGUFNextNPrefixCheckpoint) and copy.prefix_len == 5
    assert [rows.tobytes() for rows in copy.rows] == _rows(device, source, 0, 0, 5)
    assert [state.tobytes() for state in copy.states] == [device.read(state.ptr, state.nbytes) for state in _states(source)]
    assert copy.hidden.tobytes() == bytes(range(HIDDEN_NBYTES))
    assert copy.nbytes == 2 * 5 * ROW_NBYTES + 4 * STATE_NBYTES + HIDDEN_NBYTES
    assert not device.allocations
    assert not any(array.flags.writeable for array in (*copy.rows, *copy.states, copy.hidden))


@pytest.mark.parametrize("position, context, prefix, request_id, error", [
    (3, 4, 5, 7, "has read 4 tokens"), (3, 4, 0, 7, "has read 4 tokens"), (3, 4, 3, 99, "active request"),
    (MAX_POSITIONS, MAX_POSITIONS + 1, MAX_POSITIONS + 1, 7, "has read 9 tokens"),
])
def test_a_copy_needs_a_drafter_that_stands_there(monkeypatch, position, context, prefix, request_id, error) -> None:
    executor = _executor(monkeypatch, _FakeDevice(), {7: _slot_scratch(position=position, context=context)})
    with pytest.raises(ValueError, match=error):
        executor.snapshot_prefix_state(request_id, prefix_len=prefix, boundary_hidden=HIDDEN)


@pytest.mark.parametrize("position", [None, 5, 6, MAX_POSITIONS])
def test_a_restored_slot_has_the_copy_and_zeros_up_to_where_the_target_goes_on(monkeypatch, position) -> None:
    device, executor, source, destination = _pair(monkeypatch)
    copy = executor.snapshot_prefix_state(7, prefix_len=5, boundary_hidden=HIDDEN)
    at = position or 5
    behind, others = _rows(device, destination, 1, at, MAX_POSITIONS), _rows(device, destination, 0, 0, MAX_POSITIONS)
    executor.restore_prefix_state(copy, 8, position)
    assert _rows(device, destination, 1, 0, 5) == _rows(device, source, 0, 0, 5)
    assert _rows(device, destination, 1, 5, at) == [bytes((at - 5) * ROW_NBYTES)] * 2
    # Neither the rows behind nor another request's slot in the same caches are written.
    assert _rows(device, destination, 1, at, MAX_POSITIONS) == behind
    assert _rows(device, destination, 0, 0, MAX_POSITIONS) == others
    assert [device.read(state.ptr, STATE_NBYTES) for state in _states(destination)] == [s.tobytes() for s in copy.states]
    assert (destination.position_host[0], destination.context_host[0]) == (at - 1, at)
    assert device.read(destination.position_buf.ptr, 8) == np.int64(at - 1).tobytes()
    assert device.read(destination.context_buf.ptr, 8) == np.int64(at).tobytes()


def test_a_drafter_that_knows_nothing_starts_with_zeros(monkeypatch) -> None:
    """Not with what an earlier request left in the slot: the same prompt has to get the same drafts."""

    device, executor, _source, destination = _pair(monkeypatch)
    executor.restore_prefix_state(None, 8, 6)
    assert _rows(device, destination, 1, 0, 6) == [bytes(6 * ROW_NBYTES)] * 2
    assert not any(any(device.read(state.ptr, STATE_NBYTES)) for state in _states(destination))
    assert destination.context_host[0] == 6


def test_clone_request_state_uploads_position_and_context_through_the_owning_helper(
    monkeypatch,
) -> None:
    source = _slot_scratch(position=4, context=5, ptr_base=0x1000)
    destination = _slot_scratch(position=0, context=0, ptr_base=0x5000)
    device = _FakeDevice()
    executor = _executor(monkeypatch, device, {7: source, 8: destination})
    executor._batch_sessions = [SimpleNamespace(_position=5), SimpleNamespace(_position=0)]
    executor._provider_root_state_metadata = {}

    uploads = []
    fake_upload = nextn_module.copy_host_array_to_device

    def recording_upload(buffer, array, nbytes=None, *, runtime):
        uploads.append((buffer, array, nbytes, runtime))
        return fake_upload(buffer, array, nbytes, runtime=runtime)

    monkeypatch.setattr(
        nextn_module, "copy_host_array_to_device", recording_upload
    )
    device.calls.clear()

    executor.clone_request_state(7, 8)

    # The clone publishes the source cursor into the destination slot while
    # leaving the source untouched.
    assert int(destination.position_host[0]) == 4
    assert int(destination.context_host[0]) == 5
    assert int(source.position_host[0]) == 4
    assert int(source.context_host[0]) == 5
    # A session's cursor is the next position, one past the last consumed one.
    assert [session._position for session in executor._batch_sessions] == [5, 5]

    # Only the two cursor cells cross the owning upload boundary. Each upload
    # carries the destination buffer, the live host owner, and its exact size.
    assert len(uploads) == 2
    assert [buffer for buffer, _array, _nbytes, _runtime in uploads] == [
        destination.position_buf,
        destination.context_buf,
    ]
    assert [array for _buffer, array, _nbytes, _runtime in uploads] == [
        destination.position_host,
        destination.context_host,
    ]
    assert [nbytes for _buffer, _array, nbytes, _runtime in uploads] == [8, 8]
    assert all(runtime is device for _buffer, _array, _nbytes, runtime in uploads)

    assert [
        call
        for call in device.calls
        if call[3] == int(HipMemcpyKind.HOST_TO_DEVICE)
    ] == [
        (
            int(destination.position_buf.ptr),
            int(destination.position_host.ctypes.data),
            8,
            int(HipMemcpyKind.HOST_TO_DEVICE),
        ),
        (
            int(destination.context_buf.ptr),
            int(destination.context_host.ctypes.data),
            8,
            int(HipMemcpyKind.HOST_TO_DEVICE),
        ),
    ]
    assert device.read(destination.position_buf.ptr, 8) == np.asarray(
        [4], dtype=np.int64
    ).tobytes()
    assert device.read(destination.context_buf.ptr, 8) == np.asarray(
        [5], dtype=np.int64
    ).tobytes()


def _queueing_executor(monkeypatch, device, scratches):
    """An executor that primes a prompt in one pass at its end, as a wide MoE provider does.

    The pass itself is replaced by one that keeps the real pass's contract: it wants the
    session's cursor on its first row, and leaves both cursors behind its last.
    """

    executor = _executor(monkeypatch, device, scratches)
    executor._batch_sessions = [SimpleNamespace(_position=0) for _ in scratches]
    executor._bulk_prompt_prime = True
    executor._prompt_prime_rows = {}
    executor._prompt_priming_staging = {}
    passes: list[tuple[int, int, int]] = []

    def one_pass(request_id: int, *, stream: int) -> None:
        positions = sorted(executor._prompt_prime_rows.get(request_id, {}))
        if not positions:
            return
        slot = executor._request_slots[request_id]
        assert executor._batch_sessions[slot]._position == positions[0]
        scratch = executor.scratch.for_slot(slot, span_role="decode")
        for cache in (scratch.full_key_caches[0], scratch.full_value_caches[0]):
            for position in positions:
                row = cache.ptr + (slot * MAX_POSITIONS + position) * ROW_NBYTES
                device.fill(row, ROW_NBYTES, 0x80 + position)
        executor._batch_sessions[slot]._position = positions[-1] + 1
        scratch.position_host[0] = positions[-1]
        scratch.context_host[0] = positions[-1] + 1
        passes.append((request_id, positions[0], len(positions)))

    executor._prime_prompt_rows_bulk = one_pass
    return executor, passes


def test_a_snapshot_runs_the_prompt_rows_that_were_only_queued(monkeypatch) -> None:
    source = _slot_scratch(position=0, context=1, ptr_base=0x1000)
    destination = _slot_scratch(position=0, context=1, ptr_base=0x5000)
    device = _FakeDevice()
    executor, passes = _queueing_executor(monkeypatch, device, {7: source, 8: destination})
    executor._prompt_prime_rows[7] = {position: 100 + position for position in range(5)}

    checkpoint = executor.snapshot_prefix_state(7, prefix_len=5, boundary_hidden=HIDDEN)

    rows = b"".join(bytes([0x80 + position]) * ROW_NBYTES for position in range(5))
    assert checkpoint.rows[0].tobytes() == checkpoint.rows[1].tobytes() == rows and checkpoint.prefix_len == 5

    # The rest of the prompt continues behind the snapshot, in the request that took it
    # and in one that starts from it. Neither repeats a row.
    executor.restore_prefix_state(checkpoint, 8)
    for request_id in (7, 8):
        executor._prompt_prime_rows[request_id] = {5: 105, 6: 106}
        executor.finish_prompt_priming(request_id)
    assert passes == [(7, 0, 5), (7, 5, 2), (8, 5, 2)]
    assert executor._prompt_prime_rows == {}


def test_a_snapshot_that_misses_its_boundary_loses_no_queued_row(monkeypatch) -> None:
    scratch = _slot_scratch(position=0, context=1)
    executor, passes = _queueing_executor(monkeypatch, _FakeDevice(), {7: scratch})
    executor._prompt_prime_rows[7] = {position: 100 + position for position in range(4)}

    with pytest.raises(ValueError, match="has read 4 tokens"):
        executor.snapshot_prefix_state(7, prefix_len=5, boundary_hidden=HIDDEN)

    executor._prompt_prime_rows.setdefault(7, {}).update({4: 104})
    executor.finish_prompt_priming(7)
    assert passes == [(7, 0, 4), (7, 4, 1)]


@pytest.mark.parametrize("change, position", [
    (lambda slot: (setattr(slot, "layer_conv_states", slot.layer_conv_states[:1]),
                   setattr(slot, "layer_recurrent_states", slot.layer_recurrent_states[:1])), None),
    (lambda slot: setattr(slot, "max_positions", 4), None),
    (lambda slot: setattr(slot, "full_key_caches", (None, None)), None),
    (lambda slot: None, 4), (lambda slot: None, MAX_POSITIONS + 1),
])
def test_a_slot_that_does_not_fit_is_not_written(monkeypatch, change, position) -> None:
    device, executor, _source, destination = _pair(monkeypatch)
    copy = executor.snapshot_prefix_state(7, prefix_len=5, boundary_hidden=HIDDEN)
    change(destination)
    before = bytes(device.memory)
    with pytest.raises(ValueError, match="GGUF NextN"):
        executor.restore_prefix_state(copy, 8, position)
    assert bytes(device.memory) == before and destination.context_host[0] == 0
