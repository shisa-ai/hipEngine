"""Resident GGUF state storage, independent of layer execution and scheduling.

Canonical bindings borrow pool-owned KV and own root scratch only. Slot bindings
borrow root scratch, but have separate cursors and leases. Verifier and rollback
stores own their buffers; resizing publishes only a complete replacement. These
are storage backends, not a second speculative transaction coordinator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind


@dataclass(frozen=True)
class StateMemory:
    """The allocation operations selected by the runtime adapter."""

    runtime: object
    allocate: Callable
    release: Callable

    def free_all(self, buffers) -> None:
        for buffer in reversed(tuple(buffers)):
            if buffer is not None:
                self.release(buffer, runtime=self.runtime)

    def allocate_all(self, sizes) -> tuple:
        """Return a complete owner set, or release every acquired owner."""
        buffers = []
        try:
            for size in sizes:
                buffers.append(
                    None if size is None else self.allocate(int(size), runtime=self.runtime)
                )
        except BaseException:
            self.free_all(buffers)
            raise
        return tuple(buffers)


@dataclass(frozen=True)
class CanonicalLinearState:
    """Borrowed per-layer canonical state; never frees the source buffers."""

    conv: tuple
    recurrent: tuple

    @property
    def pairs(self) -> tuple:
        return tuple(zip(self.conv, self.recurrent, strict=True))

    @property
    def buffers(self) -> tuple:
        return tuple(buffer for pair in self.pairs for buffer in pair if buffer is not None)

    def paired_sizes(self, rows: int) -> tuple:
        sizes = []
        for conv, recurrent in self.pairs:
            if (conv is None) != (recurrent is None):
                raise RuntimeError("linear-attention state families are not paired")
            sizes.extend(
                (None, None) if conv is None
                else (int(rows) * int(conv.nbytes), int(rows) * int(recurrent.nbytes))
            )
        return tuple(sizes)


@dataclass(frozen=True)
class TargetHiddenRow:
    """The row the last target token came from, which the next draft starts from.

    ``ptr`` is 0 when there is none. The row is the trunk's, before the output norm, unless
    ``normalized``. Whoever publishes a row says both at once.
    """

    ptr: int = 0
    normalized: bool = False


@dataclass
class CanonicalResidentState:
    """One logical cursor/KV binding over an owning root or borrowed slot."""

    scratch: object | None = None
    scratch_owner: object | None = None
    layout: object | None = None
    position: int = 0
    kv_pool: object | None = None
    kv_allocation: object | None = None
    owns_scratch: bool = True
    hidden_row: TargetHiddenRow = TargetHiddenRow()

    def linear(self) -> CanonicalLinearState:
        if self.scratch is None:
            raise RuntimeError("GGUF resident session is closed")
        return CanonicalLinearState(
            tuple(self.scratch.layer_conv_states),
            tuple(self.scratch.layer_recurrent_states),
        )

    def close_scratch(self, memory: StateMemory) -> None:
        if self.owns_scratch and self.scratch_owner is not None:
            memory.free_all(self.scratch_owner.buffers)
        self.scratch_owner = None
        self.scratch = None
        self.layout = None


@dataclass
class VerifyBlockStorage:
    hidden_seed: object | None = None
    hidden_a: object | None = None
    hidden_b: object | None = None
    conv_out: object | None = None
    token_ids: object | None = None
    token_counter: object | None = None
    rows: int = 0
    populated: int = 0

    @property
    def buffers(self) -> tuple:
        return (self.hidden_seed, self.hidden_a, self.hidden_b, self.conv_out,
                self.token_ids, self.token_counter)

    def _publish(self, buffers, rows: int) -> None:
        (self.hidden_seed, self.hidden_a, self.hidden_b, self.conv_out,
         self.token_ids, self.token_counter) = buffers
        self.rows = int(rows)
        self.populated = 0

    def ensure(self, *, rows: int, hidden_size: int, qkv_width: int,
               memory: StateMemory) -> None:
        rows = int(rows)
        if rows <= 0:
            raise ValueError("verify block rows must be positive")
        if rows <= self.rows:
            return
        hidden_bytes = rows * int(hidden_size) * DType.FP32.itemsize
        new = memory.allocate_all((
            hidden_bytes, hidden_bytes, hidden_bytes,
            rows * int(qkv_width) * DType.FP32.itemsize if qkv_width > 0 else None,
            rows * DType.INT64.itemsize, DType.INT64.itemsize,
        ))
        previous = self.buffers
        self._publish(new, rows)
        memory.free_all(previous)

    def close(self, memory: StateMemory) -> None:
        previous = self.buffers
        self._publish((None,) * 6, 0)
        memory.free_all(previous)


@dataclass
class VerifyHeadStorage:
    """LM-head output of the last verified block: its logits and top tokens.

    A block's rows last until the next write. A reader that comes back later keeps
    the value of ``writes`` from its own block and compares it.
    """

    logits: object | None = None
    q8_1: object | None = None
    block_values: object | None = None
    block_indices: object | None = None
    out_indices: object | None = None
    out_values: object | None = None
    rows: int = 0
    writes: int = 0

    @property
    def buffers(self) -> tuple:
        return (self.logits, self.q8_1, self.block_values, self.block_indices,
                self.out_indices, self.out_values)

    def _publish(self, buffers, rows: int) -> None:
        (self.logits, self.q8_1, self.block_values, self.block_indices,
         self.out_indices, self.out_values) = buffers
        self.rows = int(rows)
        self.writes += 1

    def for_writing(self) -> object | None:
        """Hand out the logits buffer for one write, ending the last block's rows."""
        self.writes += 1
        return self.logits

    def ensure(self, *, rows: int, vocab_size: int, block_capacity: int,
               q8_1_bytes: int, memory: StateMemory) -> None:
        rows = int(rows)
        if rows <= self.rows:
            return
        new = memory.allocate_all((
            rows * int(vocab_size) * DType.FP32.itemsize, int(q8_1_bytes),
            rows * int(block_capacity) * DType.FP32.itemsize,
            rows * int(block_capacity) * DType.INT32.itemsize,
            rows * DType.INT32.itemsize, rows * DType.FP32.itemsize,
        ))
        previous = self.buffers
        self._publish(new, rows)
        memory.free_all(previous)

    def close(self, memory: StateMemory) -> None:
        previous = self.buffers
        self._publish((None,) * 6, 0)
        memory.free_all(previous)


@dataclass
class LinearStateStorage:
    """Paired provisional rows or producer-owned initial-state snapshots."""

    conv: tuple = ()
    recurrent: tuple = ()
    rows: int = 0
    users: int = 0

    def ensure(self, source: CanonicalLinearState, *, rows: int,
               memory: StateMemory, exact: bool = False) -> None:
        rows = int(rows)
        if rows <= 0:
            raise ValueError("verify linear-state rows must be positive")
        if not exact and rows <= self.rows:
            return
        sizes = source.paired_sizes(rows)
        old = tuple(buffer for pair in zip(self.conv, self.recurrent, strict=True)
                    for buffer in pair)
        if exact and len(old) == len(sizes) and all(
            (buffer is None if size is None else
             buffer is not None and int(buffer.nbytes) == size)
            for buffer, size in zip(old, sizes, strict=True)
        ):
            return
        if self.users:
            raise RuntimeError("cannot replace an active initial-state snapshot binding")
        new = memory.allocate_all(sizes)
        self.conv, self.recurrent = new[::2], new[1::2]
        self.rows = rows
        memory.free_all(old)

    def close(self, memory: StateMemory) -> None:
        if self.users:
            raise RuntimeError("cannot free an active initial-state snapshot binding")
        old = (*self.conv, *self.recurrent)
        self.conv = self.recurrent = ()
        self.rows = 0
        memory.free_all(old)


@dataclass(frozen=True)
class LinearRowCopies:
    """Conv/recurrent rows of one size each, as the address lists a fused copy takes."""

    conv_sources: np.ndarray
    conv_destinations: np.ndarray
    recurrent_sources: np.ndarray
    recurrent_destinations: np.ndarray
    conv_row_nbytes: int
    recurrent_row_nbytes: int

    @classmethod
    def of(cls, copies: Sequence[tuple]) -> "LinearRowCopies | None":
        """Take (conv source, destination, recurrent source, destination, conv bytes,
        recurrent bytes) per row. None if one kernel cannot copy them all."""

        if len({(int(copy[4]), int(copy[5])) for copy in copies}) != 1:
            return None
        addresses = (np.asarray(column, dtype=np.uint64) for column in list(zip(*copies))[:4])
        return cls(*addresses, int(copies[0][4]), int(copies[0][5]))

    def __len__(self) -> int:
        return len(self.conv_sources)

    @property
    def tables(self) -> tuple:
        return (self.conv_sources, self.conv_destinations,
                self.recurrent_sources, self.recurrent_destinations)


@dataclass
class LinearCopyTables:
    """Device tables of the fused recurrent-state copy: four address lists and a row index.

    Every copy writes all its addresses here first, so none depends on what the one before
    left. The buffers only grow. ``queued`` says that a copy since the last wait went to a
    stream which uploads do not wait for, so it may still have to read the tables. The stream
    itself is not kept: a decode graph destroys its own.
    """

    buffers: tuple = ()
    capacity: int = 0
    written: tuple = ()  # what the device holds, per buffer
    queued: bool = False

    def reserve(self, entries: int, memory: StateMemory) -> None:
        entries = int(entries)
        if entries <= self.capacity:
            return
        size = entries * np.dtype(np.uint64).itemsize
        self._settle(memory.runtime)  # first: if it fails, nothing new is left unowned
        new = memory.allocate_all((size, size, size, size, DType.INT32.itemsize))
        old, self.buffers = self.buffers, new
        self.capacity, self.written = entries, (None,) * len(new)
        memory.free_all(old)

    def write(self, copies: LinearRowCopies, *, row: int | None, stream: int,
              memory: StateMemory, upload: Callable) -> tuple:
        """Return the buffers for one copy on ``stream``.

        ``row`` offsets every source by that many rows. None leaves the index alone, for a
        copy that takes it from a device buffer of its own.
        """

        self.reserve(len(copies), memory)
        values = (*copies.tables, None if row is None else np.asarray([row], dtype=np.int32))
        changed = [index for index, value in enumerate(values)
                   if value is not None and not np.array_equal(value, self.written[index])]
        if changed:
            self._settle(memory.runtime)
            written = list(self.written)
            for index in changed:
                written[index] = None  # unknown if the upload fails
                self.written = tuple(written)
                upload(self.buffers[index], values[index], values[index].nbytes,
                       runtime=memory.runtime)
                written[index] = values[index]
            self.written = tuple(written)
        # A copy that uploads nothing has not waited for the earlier ones.
        self.queued = self.queued or bool(stream)
        return self.buffers

    def _settle(self, runtime) -> None:
        if self.queued:
            runtime.device_synchronize()
            self.queued = False

    def close(self, memory: StateMemory) -> None:
        old, self.buffers = self.buffers, ()
        self.capacity, self.written, self.queued = 0, (), False
        memory.free_all(old)


@dataclass
class LinearRollbackStorage:
    """Reusable device backups; transaction commit/rollback stays with callers."""

    buffers: tuple = ()

    def capture(self, source: CanonicalLinearState, memory: StateMemory) -> list:
        states = source.buffers
        if len(states) != len(self.buffers) or any(
            int(state.nbytes) != int(backup.nbytes)
            for state, backup in zip(states, self.buffers, strict=False)
        ):
            new = memory.allocate_all(state.nbytes for state in states)
            old, self.buffers = self.buffers, new
            memory.free_all(old)
        snapshot = list(zip(states, self.buffers, strict=True))
        for state, backup in snapshot:
            memory.runtime.memcpy(backup.ptr, state.ptr, state.nbytes,
                                  HipMemcpyKind.DEVICE_TO_DEVICE)
        return snapshot

    @staticmethod
    def restore(snapshot, runtime) -> None:
        for state, backup in snapshot:
            runtime.memcpy(state.ptr, backup.ptr, state.nbytes,
                           HipMemcpyKind.DEVICE_TO_DEVICE)

    def close(self, memory: StateMemory) -> None:
        old, self.buffers = self.buffers, ()
        memory.free_all(old)


@dataclass
class RecurrentStateCopy:
    """An owned copy of one session's recurrent states at one position.

    Its holder decides when to keep and drop it; what it contains, whether it
    still describes the session, and its device lifetime are decided here.
    """

    position: int
    states: list  # (live state, copy) pairs
    storage: LinearRollbackStorage
    memory: StateMemory

    @classmethod
    def capture(cls, source: CanonicalLinearState, *, position: int,
                memory: StateMemory) -> "RecurrentStateCopy":
        storage = LinearRollbackStorage()
        try:
            states = storage.capture(source, memory)
        except BaseException:
            if storage.buffers:
                memory.runtime.device_synchronize()
            storage.close(memory)
            raise
        return cls(int(position), states, storage, memory)

    @property
    def nbytes(self) -> int:
        return sum(int(buffer.nbytes) for buffer in self.storage.buffers)

    def require_source(self, source: CanonicalLinearState) -> None:
        """Refuse to restore after close, or into states that are not the copied ones."""
        live = source.buffers
        if not self.storage.buffers or len(live) != len(self.states) or any(
            int(state.ptr) != int(copied.ptr)
            for state, (copied, _copy) in zip(live, self.states, strict=False)
        ):
            raise RuntimeError("recurrent state copy does not belong to this session's live state")

    def close(self) -> None:
        if self.storage.buffers:
            self.memory.runtime.device_synchronize()  # a queued copy may still use them
        self.storage.close(self.memory)


@dataclass
class ResidentStateStorage:
    """Slot-local resources; packed workspace ownership is shared separately."""

    canonical: CanonicalResidentState = field(default_factory=CanonicalResidentState)
    block: VerifyBlockStorage = field(default_factory=VerifyBlockStorage)
    head: VerifyHeadStorage = field(default_factory=VerifyHeadStorage)
    linear_rows: LinearStateStorage = field(default_factory=LinearStateStorage)
    initial: LinearStateStorage = field(default_factory=LinearStateStorage)
    rollback: LinearRollbackStorage = field(default_factory=LinearRollbackStorage)
    copy_tables: LinearCopyTables = field(default_factory=LinearCopyTables)


def resident_state_field(section: str, name: str) -> property:
    """Compatibility accessors for existing session consumers, not duplicate state.

    Only this adapter touches the session. Storage implementations above receive
    explicit geometry, borrowed buffers and memory operations, never a session.
    """
    def store(session):
        return getattr(session._state_storage(), section)

    def get(session):
        return getattr(store(session), name)

    def set_value(session, value):
        setattr(store(session), name, value)

    return property(get, set_value)
