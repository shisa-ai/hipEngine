"""The state of a GGUF hybrid request, as the store of prompts sees it.

``PromptReuse`` decides what is stored, reused and dropped. This module only says how the
state of one request is kept and put back: K/V pages of the pool, which prompts and requests
share, the Conv and GDN state after one position, and a copy of the drafter's state.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory
from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
from hipengine.kvcache.prompt_parts import HostCopy, StatePart, StoredState

PAGE_TOKENS = 256


class PlacementRefused(RuntimeError):
    """The request could share the stored pages, but it is better or only possible to go without them."""


class PromptPages:
    """One K/V pool, with the calls that ``SharedPages`` makes. A slot is a ``PromptSlot``."""

    def __init__(self, pool: Any):
        self.pool, self.reclaim = pool, lambda shared=None: False
        self.refcount, self.in_use, self.release_pages = pool.refcount, pool.actively_leased, pool.release_blocks

    def retain_prefix(self, slot: PromptSlot, end: int) -> tuple[int, ...]:
        # Deferred results are written back first: that skips every page which is shared.
        slot.finish_writes()
        pages = slot.pages(end)
        self.pool.retain_blocks(pages)
        return pages

    def restore_prefix(self, slot: PromptSlot, pages: Sequence[int]) -> bool:
        slot.owner.place_on_stored_pages(slot, pages)
        return True


class RecurrentState(StatePart):
    """The Conv and GDN state of all layers. Prefill kernels can also write a copy in the middle of a call."""

    costly = True

    def __init__(self, slot: PromptSlot):
        session = slot.session
        self.slot = slot
        self.kind = ("recurrent", id(getattr(session, "runner", None)), str(getattr(session, "kv_storage_dtype", "")),
                     str(getattr(session, "kv_storage_layout", "")))
        self.nbytes = recurrent_bytes(session)

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        copied = self.slot.captured is not None and self.slot.captured.position == end
        # A session that is full has no room for a longer prompt either.
        return copied or end == cursor and end < self.slot.session.scratch.max_positions

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Any | None:
        slot, snapshot = self.slot, self.slot.captured
        if snapshot is not None and snapshot.position == end:
            slot.captured = None
        else:
            began = time.perf_counter()
            try:
                snapshot = slot.session.capture_prefix_state_snapshot(position=end)
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
                return None
            slot.owner._prefix_phase_add("capture_clone_state", began)
        state.own(snapshot, lambda held: held.close())
        if int(snapshot.position) != end or tuple(snapshot.block_ids) != slot.pages(end):
            raise RuntimeError("GGUF state snapshot describes another position or other pages")
        return snapshot

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        start = time.perf_counter()
        self.slot.copied_bytes = int(self.slot.session.clone_prefix_state_from_snapshot(kept[-1]))
        self.slot.owner._prefix_phase_add("admission_restore_state", start)


class DrafterInputs(NamedTuple):
    """A known checkpoint, if any, followed by the rows a plain prefill sent to its sink."""

    base: Any
    chunks: tuple[np.ndarray, ...]

    @property
    def nbytes(self) -> int:
        return (0 if self.base is None else self.base.nbytes) + sum(chunk.nbytes for chunk in self.chunks)


class PlainPromptSink:
    """Copy just the reusable rows, without loading a provider or advancing a draft slot."""

    capture_only = True  # Recording rows must not select the active provider's recurrence.

    def __init__(self, row: Any, hidden_size: int):
        self.request_id, self.hidden_size = row.request_id, hidden_size
        self.start_position = row.prefix_reused_tokens
        self.total_rows = len(row.prompt_ids) - self.start_position
        self.end, self.runtime = row.prompt_run.last, row.lease.session.runtime
        self.reserved_bytes = (self.end - self.start_position) * hidden_size * 2
        previous = row.drafter.inputs or DrafterInputs(row.drafter.copy, ())
        self.base, self.chunks = previous.base, list(previous.chunks)
        self.cursor = self.start_position

    @property
    def pending(self) -> bool:
        return 0 <= self.cursor < self.end

    def consume(self, *, request_id: int, chunk_start: int, hidden_ptr: int, rows: int, stream: int) -> None:
        if not self.pending:
            return
        if (request_id != self.request_id or self.start_position + chunk_start != self.cursor
                or stream != 0 or rows <= 0 or hidden_ptr <= 0):
            # Never publish a partial timeline. The synchronous copy below is
            # ordered with its producer only on the default serving stream.
            self.cursor = -1
            self.chunks.clear()
            return
        count = min(rows, self.end - self.cursor)
        try:
            data = np.empty((count, self.hidden_size * 2), np.uint8)
            copy_device_to_host(host_array_ptr(data), DeviceBuffer(hidden_ptr, data.nbytes), runtime=self.runtime)
            data.flags.writeable = False
            self.chunks.append(data)
            self.cursor += count
        except Exception as error:
            if is_device_fault(error):
                raise
            self.cursor = -1
            self.chunks.clear()

    def finish(self, *, request_id: int, total_rows: int, stream: int) -> None:
        # A boundary may already have been saved before the final chunk.
        if request_id != self.request_id or total_rows != self.total_rows:
            raise ValueError("plain prompt sink does not belong to this prompt")


class DrafterPrompt:
    """What the drafter of one request gets from stored prompts, and gives to them.

    Its stream reads the prompt from ``start`` on, with ``copy`` as its state. The copy can
    know fewer tokens than that, or be None. While the drafter reads, it copies its state at
    ``ends()``. The copies wait here until the target's state at the same place is stored.
    """

    def __init__(self) -> None:
        self.copy: Any = None
        self.start = 0
        self.ends: Callable[[], Sequence[int]] = tuple
        self.copies: dict[int, Any] = {}
        self.inputs: DrafterInputs | None = None
        self.capture: PlainPromptSink | None = None


class DrafterState(StatePart):
    """The drafter's copy, on the host. A target never waits for it or reads a prompt again for it."""

    kind, late = "drafter", True

    def __init__(self, drafter: DrafterPrompt):
        self.drafter = drafter

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        return end in self.drafter.copies

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Any:
        copy = self.drafter.copies.pop(end)
        state.own(HostCopy(copy.nbytes), HostCopy.free)
        # A real checkpoint supersedes its inputs. Existing borrowers own
        # immutable references; a future hit needs only the smaller copy.
        if PlainInputsState.kind in state.kept:
            state.release(lambda kind: kind == PlainInputsState.kind)
        return copy

    def resume(self, kept: Sequence[Any], known: int, end: int) -> None:
        self.drafter.copy, self.drafter.start = kept[-1] if kept else None, end


class PlainInputsState(StatePart):
    """Optional host rows for a drafter that has not read this prefix yet."""

    kind, late = "drafter_inputs", True

    def __init__(self, drafter: DrafterPrompt):
        self.drafter = drafter

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        sink = self.drafter.capture
        return sink is not None and sink.start_position < end == sink.cursor

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Any:
        if DrafterState.kind in state.kept:
            return None
        sink = self.drafter.capture
        inputs = DrafterInputs(sink.base, tuple(sink.chunks))
        state.own(HostCopy(inputs.nbytes), HostCopy.free)
        return inputs

    def resume(self, kept: Sequence[Any], known: int, end: int) -> None:
        if kept and known == end:
            self.drafter.inputs = kept[-1]


class PromptSlot:
    """One admitted request. ``owner`` is the runner that places it in the pool."""

    prefill_rows, stays = PAGE_TOKENS, False
    held_tokens = (np.empty(0, np.int64), None)

    def __init__(self, owner: Any, row: Any, session: Any, pages: PromptPages):
        self.owner, self.row, self.session = owner, row, session
        self.runtime, self.kv_pages = getattr(session, "runtime", None), (pages, self)
        self.captured: Any = None  # A state that a prefill call has copied on its way.
        self.copied_bytes = 0
        self.refused: tuple[str, int] | None = None  # Why not to share stored pages, and how many tokens they hold.

    def other_state(self) -> tuple[StatePart, ...]:
        return RecurrentState(self), DrafterState(self.row.drafter), PlainInputsState(self.row.drafter)

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        """A failed restore starts over, without pages and without state."""

        if not len(tokens):
            self.owner.release_request_pages(self.row, self.session)

    def finish_writes(self) -> None:
        finish = getattr(self.session, "finish_own_writes", None)
        if callable(finish):
            finish()

    def pages(self, end: int) -> tuple[int, ...]:
        pages = tuple(int(page) for page in self.row.kv_allocation.block_ids[:end // PAGE_TOKENS])
        if len(pages) * PAGE_TOKENS != end:
            raise RuntimeError("the K/V pages of the request end before its state")
        return pages


def recurrent_bytes(session: Any) -> int:
    """Size of the state that a copy takes."""

    scratch = getattr(session, "scratch", None)
    return sum(int(getattr(buffer, "nbytes", 0)) for name in ("layer_conv_states", "layer_recurrent_states")
               for buffer in getattr(scratch, name, None) or () if buffer is not None)


def snapshots(states: Iterable[StoredState]) -> list[Any]:
    """The recurrent copies of stored states."""

    return [kept for state in states for kind, kept in state.kept.items() if kind[0] == "recurrent"]


def stored_pages(states: Iterable[StoredState]) -> set[int]:
    """The K/V pages of stored states."""

    return {int(page) for state in states for kind, kept in state.kept.items() if kind[0] == "pages" for page in kept}
