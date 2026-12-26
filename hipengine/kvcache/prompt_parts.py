"""How the state of a session is kept, with one part for each kind of state.

``PromptReuse`` decides when a state is stored, restored and dropped. A part knows how:
what to copy or to share, what that costs, and which sessions it can go back to. No part
knows about the others. The K/V cache gets its part from what a session states about it,
and an architecture adds parts only for state of its own:

* ``CopiedRows``: K/V rows in memory of the session's own, copied step by step.
* ``SharedPages``: K/V pages of a pool, held by sessions and stored prompts together.
* ``CopiedArrays``: arrays that describe one position, as a recurrence has them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from hipengine.core.failure import is_out_of_memory, raise_all
from hipengine.core.hip import HipMemcpyKind


class StoredState:
    """What is kept of a session at one position, by the ``kind`` of each part.

    It owns memory and pages from the moment they are taken, so a failure at any point can be undone.
    """

    __slots__ = ("kept", "_owned")

    def __init__(self):
        self.kept: dict[Any, Any] = {}
        self._owned: list[tuple[Callable[[Any], None], Any]] = []

    def own(self, thing: Any, release: Callable[[Any], None]) -> Any:
        self._owned.append((release, thing))
        return thing

    def block(self, runtime: Any, nbytes: int) -> int | None:
        """New device memory. None if there is none: generation needs it more than a later prompt."""

        if not nbytes:
            return 0
        try:
            return self.own(runtime.malloc(nbytes), runtime.free)
        except Exception as error:
            if not is_out_of_memory(error):
                raise
            return None

    def release(self) -> None:
        """Give everything back. What fails is kept for a second call."""

        owned, self._owned, failed = self._owned, [], []
        for release, thing in owned:
            try:
                release(thing)
            except Exception as error:
                failed.append(error)
                self._owned.append((release, thing))
        raise_all(failed)


class StatePart:
    """One kind of state of one session."""

    kind: Any  # What it is, its layout and whose memory it is in. Only a stored part of equal kind can go back.
    nbytes = 0  # Device memory that each stored one takes for itself.
    follows = False  # A stored one holds a single step, and is of no use without those before it.
    extra = False  # Ordinary requests to the same model run without it, as they do without a drafter's state.
    costly = False  # A copy waits for the device. It is worth that once for each prompt.

    def fits(self, stored: StoredState) -> bool:
        """Whether ``stored`` has what this session needs."""

        return self.kind in stored.kept

    def rewinds(self, held: int) -> bool:
        """Whether the session, which holds ``held`` tokens, can go on from an earlier one."""

        return False

    def reaches(self, end: int, cursor: int) -> bool:
        """Whether the state at ``end`` can be had from a session that has gone on to ``cursor``."""

        return end == cursor

    def ask(self, give_way: Callable[[Callable[[StoredState], int]], bool]) -> None:
        """Whom to ask for memory: ``give_way(helps)`` drops the stored state that ``helps`` most, if any does."""

    def save(self, state: StoredState, end: int, cursor: int) -> Any | None:
        """Keep the state at ``end``, which ``reaches`` allows. None without memory for it."""

        raise NotImplementedError

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        """Put the state at ``end`` back into a session that holds ``done`` tokens. ``kept`` has the earlier steps too."""

        raise NotImplementedError


class KVRows(NamedTuple):
    """One array of a K/V cache. Row ``n`` is at ``n % held`` and belongs to ``tokens`` positions from ``n * tokens`` on."""

    ptr: int
    row_bytes: int
    held: int
    tokens: int = 1
    window: int = 0  # Logical attention span in tokens, independent of physical ring capacity.


def block_bytes(layout: Sequence[KVRows], step: int) -> int:
    """Size of the rows that one prefill step adds, or 0 when they cannot be stored in one piece."""

    if step <= 1 or not layout or any(step % a.tokens or a.held * a.tokens < step for a in layout):
        return 0
    return sum(step // a.tokens * a.row_bytes for a in layout)


class CopiedRows(StatePart):
    """K/V rows, copied into one block for each prefill step."""

    follows = True

    def __init__(self, runtime: Any, layout: Sequence[KVRows], step: int):
        self.runtime, self.layout, self.step = runtime, layout, step
        self.kind = ("rows", step, tuple((a.row_bytes, a.tokens) for a in layout))
        self.nbytes = block_bytes(layout, step)

    def rewinds(self, held: int) -> bool:
        """Not once a ring has dropped rows: it lacks those before its new end."""

        return all(held <= a.held * a.tokens for a in self.layout)

    def _copies(self, block: int, first: int, end: int, only: int | None = None) -> Iterator[tuple[int, int, int]]:
        """(address in the session, address in the block, bytes) for the step at ``first`` in a session that ends at ``end``.

        ``only`` picks the array at one address.

        A ring holds only its latest rows, so an early step may have none left there.
        """

        for array in self.layout:
            base, rows = first // array.tokens, self.step // array.tokens
            row = max(base, end // array.tokens - array.held)
            while row < base + rows and only in (None, array.ptr):
                at = row % array.held
                count = min(base + rows - row, array.held - at)
                yield array.ptr + at * array.row_bytes, block + (row - base) * array.row_bytes, count * array.row_bytes
                row += count
            block += rows * array.row_bytes

    def reaches(self, end: int, cursor: int) -> bool:
        """As long as no ring has dropped rows of that step."""

        return all((end - self.step) // a.tokens >= cursor // a.tokens - a.held for a in self.layout)

    def save(self, state: StoredState, end: int, cursor: int) -> int | None:
        block = state.block(self.runtime, self.nbytes)
        if block is not None:
            for held, saved, size in self._copies(block, end - self.step, cursor):
                self.runtime.memcpy(saved, held, size, HipMemcpyKind.DEVICE_TO_DEVICE)
        return block

    def restore(self, kept: Sequence[int], done: int, end: int) -> None:
        for step in range(done // self.step, len(kept)):
            for held, saved, size in self._copies(kept[step], step * self.step, end):
                self.runtime.memcpy(held, saved, size, HipMemcpyKind.DEVICE_TO_DEVICE)


class WindowRows(CopiedRows):
    """Only the last step is visible. The ring may also hold slack for a whole incoming chunk."""

    def __init__(self, runtime, layout, step):
        super().__init__(runtime, layout, step)
        self.kind = ('window', self.kind)
        self._early: dict[int, StoredState] = {}  # Steps inside the chunk that is being read, by their end.

    def expect(self, ends: Sequence[int]) -> None:
        """Get ready to copy the windows at ``ends``, which the ring will have dropped after the chunk."""
        self.forget()
        for end in ends:
            state = StoredState()
            block = state.block(self.runtime, self.nbytes)
            if block is None:
                return
            state.kept[self.kind] = block
            self._early[end] = state

    def forget(self) -> None:
        while self._early:
            self._early.popitem()[1].release()

    def written(self, ptr: int, end: int) -> None:
        """The session has written the array at ``ptr`` up to ``end``."""
        state = self._early.get(end)
        if state is not None:
            for held, saved, size in self._copies(state.kept[self.kind], end - self.step, end, ptr):
                self.runtime.memcpy(saved, held, size, HipMemcpyKind.DEVICE_TO_DEVICE)

    def reaches(self, end: int, cursor: int) -> bool:
        return end in self._early or super().reaches(end, cursor)

    def save(self, state: StoredState, end: int, cursor: int) -> int | None:
        early = self._early.pop(end, None)
        if early is None:
            return super().save(state, end, cursor)
        state.own(early, StoredState.release)
        return early.kept[self.kind]

    def restore(self, kept: Sequence[int], done: int, end: int) -> None:
        # Masked slots still enter value products. Never multiply a zero weight by stale NaNs.
        for array in self.layout:
            self.runtime.memset(array.ptr, 0, array.held * array.row_bytes)
        for held, saved, size in self._copies(kept[-1], end - self.step, end):
            self.runtime.memcpy(held, saved, size, HipMemcpyKind.DEVICE_TO_DEVICE)


class SharedPages(StatePart):
    """The pages of one slot of a pool. A stored prompt refers to them, and a writer gets its own copy.

    The pool counts the references (``refcount``), adds one to each page of a beginning
    (``retain_prefix``), gives them up together or not at all (``release_pages``), puts
    them into a slot (``restore_prefix``), knows which a running request holds (``in_use``)
    and calls ``reclaim`` when it has no free page. A writer that needs a copy of a page
    names that page: it needs none once nobody shares it.
    ``behind`` is how many tokens fewer the slot holds than the session has read.
    """

    def __init__(self, pool: Any, slot: int, *, behind: int = 0, extra: bool = False):
        self.pool, self.slot, self.behind, self.extra = pool, slot, behind, extra
        self.kind = ("pages", id(pool))  # Not those of a pool built again. Stored pages keep theirs, and its id, alive.

    def rewinds(self, held: int) -> bool:
        return True

    def reaches(self, end: int, cursor: int) -> bool:
        return True

    def ask(self, give_way: Callable[[Callable[[StoredState], int]], bool]) -> None:
        self.pool.reclaim = lambda shared=None: give_way(lambda state: self._helps(state, shared))

    def _helps(self, state: StoredState, shared: int | None) -> int:
        """2 if dropping ``state`` frees a page, or leaves ``shared`` to its writer alone. 1 if it does so once
        other stored states are gone too, and 0 if a running request keeps the pages in any case.

        Who holds the last page of a beginning also holds those before it. So if that one stays in use, all do.
        """

        pages = state.kept.get(self.kind)
        if not pages:
            return 0
        if self.pool.refcount(pages[-1]) == 1 or shared in pages and self.pool.refcount(shared) == 2:
            return 2
        return 0 if self.pool.in_use(pages[-1]) else 1

    def save(self, state: StoredState, end: int, cursor: int) -> Sequence[int]:
        return state.own(self.pool.retain_prefix(self.slot, end - self.behind), self.pool.release_pages)

    def restore(self, kept: Sequence[Sequence[int]], done: int, end: int) -> None:
        if not self.pool.restore_prefix(self.slot, kept[-1]):
            raise RuntimeError("the stored K/V pages do not fit this slot")


class CopiedArrays(StatePart):
    """Arrays that describe one position, copied into one block. ``arrays(end)`` gives the address and size of each."""

    def __init__(self, runtime: Any, name: str, arrays: Callable[[int], Sequence[tuple[int, int]]], *, extra: bool = False):
        self.runtime, self.arrays, self.extra = runtime, arrays, extra
        sizes = tuple(size for _ptr, size in arrays(1))
        self.kind, self.nbytes = (name, sizes), sum(sizes)

    def _copy(self, end: int, block: int, *, back: bool) -> None:
        copy = getattr(self.runtime, "memcpy_async", None)  # In the order of the stream, with no wait on the host.
        for live, size in self.arrays(end):
            pair = (live, block) if back else (block, live)
            if copy is None:
                self.runtime.memcpy(*pair, size, HipMemcpyKind.DEVICE_TO_DEVICE)
            else:
                copy(*pair, size, HipMemcpyKind.DEVICE_TO_DEVICE, 0)
            block += size

    def save(self, state: StoredState, end: int, cursor: int) -> int | None:
        block = state.block(self.runtime, self.nbytes)
        if block is not None:
            self._copy(end, block, back=False)
        return block

    def restore(self, kept: Sequence[int], done: int, end: int) -> None:
        self._copy(end, kept[-1], back=True)


class SessionState:
    """All parts of one session's state, stored and put back together.

    ``prefill_rows`` says where: a prompt that resumes there takes the steps of a cold one.
    """

    def __init__(self, session: Any):
        self.session, self.step, self.parts = session, int(getattr(session, "prefill_rows", 1)), ()
        self.window = None
        kv = self._kv()
        if kv is not None:
            self.parts = (kv, *(session.other_state() if hasattr(session, "other_state") else ()))
        self.nbytes = sum(part.nbytes for part in self.parts)
        self.follows = any(part.follows for part in self.parts)
        kinds = [part.kind for part in self.parts if not part.extra]
        if self.window:
            kinds.append(self.window.kind)
        self.costly = any(part.costly for part in self.parts)
        self.scope = repr((self.step, kinds)).encode()

    def _kv(self) -> StatePart | None:
        """The K/V cache in the form it has. None if it cannot be stored."""

        if hasattr(self.session, "kv_pages"):
            return SharedPages(*self.session.kv_pages)
        layout = self.session.kv_rows() if hasattr(self.session, "kv_rows") else ()
        if not block_bytes(layout, self.step):
            return None
        if not self.session.stays:
            windows = [row for row in layout if 0 < row.window <= self.step]
            if windows and len(windows) < len(layout):
                self.window = WindowRows(self.session.runtime, windows, self.step)
                layout = [row for row in layout if not 0 < row.window <= self.step]
        return CopiedRows(self.session.runtime, layout, self.step)

    def reaches(self, end: int, cursor: int) -> bool:
        return all(part.reaches(end, cursor) for part in self.parts)

    def fits(self, stored: StoredState) -> bool:
        return all(part.fits(stored) for part in self.parts)

    def resumable(self, stored: StoredState) -> bool:
        return self.fits(stored) and (not self.window or self.window.kind in stored.kept)

    def bytes_of(self, tokens: int) -> int:
        """Memory to store a prompt of this length once."""

        steps = -(-tokens // self.step) if self.follows else 1
        return self.nbytes * steps + (self.window.nbytes * min(steps, 6) if self.window else 0)

    def common(self, ids: np.ndarray, tags: np.ndarray) -> int:
        """How much of a prompt the session itself still holds and can go on from, in full prefill steps."""

        held, held_tags = self.session.held_tokens
        held = np.asarray(held, np.int64)
        n = min(len(held), len(ids) - 1)  # The last token is always read: its logits choose the first output token.
        same = held[:n] == ids[:n]
        same &= tags[:n] == (0 if held_tags is None else np.asarray(held_tags, np.uint64)[:n])
        common = n if same.all() else int(np.argmin(same))
        common -= common % self.step
        return common if common == len(held) or all(part.rewinds(len(held)) for part in self.parts) else 0

    def save(self, end: int, cursor: int, discard: Callable[[StoredState, int], None], *,
             snapshot: bool = False, window_only: bool = False) -> StoredState | None:
        """The state at ``end`` of a session that stands at ``cursor``. ``discard`` gets one that is not complete."""

        stored = StoredState()
        parts = () if window_only else self.parts
        if snapshot:
            parts = (*parts, self.window)
        size = sum(part.nbytes for part in parts)
        try:
            for part in parts:
                kept = part.save(stored, end, cursor)
                if kept is None:
                    break
                stored.kept[part.kind] = kept
            else:
                return stored
        except BaseException:
            discard(stored, size)
            raise
        discard(stored, size)
        return None

    def attach_window(self, stored: StoredState, end: int, cursor: int, discard) -> bool:
        window = self.save(end, cursor, discard, snapshot=True, window_only=True)
        if window is None:
            return False
        stored.own(window, StoredState.release)
        stored.kept.update(window.kept)
        return True

    def restore(self, steps: Sequence[StoredState], done: int, end: int) -> None:
        for part in self.parts:
            part.restore([stored.kept[part.kind] for stored in steps], done, end)
        if self.window:
            self.window.restore([steps[-1].kept[self.window.kind]], done, end)
