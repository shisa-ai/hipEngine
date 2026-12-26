"""The state of a GGUF hybrid request, as the store of prompts sees it.

``PromptReuse`` decides what is stored, reused and dropped. This module only says how the
state of one request is kept and put back: K/V pages of the pool, which prompts and requests
share, the Conv and GDN state after one position, and a drafter's checkpoint, which stays in
the drafter's own store.
"""
from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from hipengine.core.failure import is_out_of_memory
from hipengine.kvcache.prompt_parts import StatePart, StoredState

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


class DrafterState(StatePart):
    """The checkpoint that the drafter stores for the same tokens and pages, if it has one.

    The drafter takes and restores it. It goes with the target's state, and a request that
    drafts can only use a beginning that has one.
    """

    kind, extra = "drafter", True

    def __init__(self, slot: PromptSlot):
        self.slot = slot

    def _drafter(self) -> Any:
        return getattr(self.slot.owner, "_mtp2_adapter", None)

    def fits(self, stored: StoredState) -> bool:
        if int(getattr(self.slot.row, "mtp2_candidate_budget", 0)) <= 0:
            return True
        has, name = getattr(self._drafter(), "has_prefix_checkpoint", None), stored.kept[self.kind]
        if callable(has) and has(*name):
            return True
        self.slot.lacking = max(self.slot.lacking, len(name[0]))
        return False

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        return True

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return state.own((self.slot.tokens(end), self.slot.pages(end)), self._discard)

    def _discard(self, name: tuple[tuple[int, ...], tuple[int, ...]]) -> None:
        discard = getattr(self._drafter(), "discard_prefix_checkpoint", None)
        if callable(discard):
            discard(*name)

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        """The drafter does that when it opens its stream for the rest of the prompt."""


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
        self.lacking = 0  # Tokens of the longest beginning that lacked the drafter's part.

    def other_state(self) -> tuple[StatePart, ...]:
        return RecurrentState(self), DrafterState(self)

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

    def tokens(self, end: int) -> tuple[int, ...]:
        row = self.row
        generated = () if row.slot is None else row.slot.generated_ids
        return tuple(int(token) for token in (*row.prompt_ids, *generated)[:end])


def recurrent_bytes(session: Any) -> int:
    """Size of the state that a copy takes."""

    scratch = getattr(session, "scratch", None)
    return sum(int(getattr(buffer, "nbytes", 0)) for name in ("layer_conv_states", "layer_recurrent_states")
               for buffer in getattr(scratch, name, None) or () if buffer is not None)


def snapshots(states: Iterable[StoredState]) -> list[Any]:
    """The recurrent copies of stored states."""

    return [kept for state in states for kind, kept in state.kept.items() if kind[0] == "recurrent"]


def names(states: Iterable[StoredState]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Tokens and pages of stored states."""

    return [state.kept[DrafterState.kind] for state in states if DrafterState.kind in state.kept]
