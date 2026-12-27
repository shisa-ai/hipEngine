"""How the state of a session is kept, with one part for each kind of state.

``PromptReuse`` decides when a state is stored, restored and dropped. A part knows how:
what to copy or to share, what that costs, and which sessions it can go back to. No part
knows about the others. The K/V cache gets its part from what a session states about it,
and an architecture adds parts only for state of its own:

* ``CopiedRows``: K/V rows in memory of the session's own. Each stored prompt has a copy of those
  that the one before it lacks.
* ``WindowRows``: rows of layers that only see the last step. A few stored prompts have a copy, and the
  others can only be continued by a later one.
* ``SharedPages``: K/V pages of a pool, held by sessions and stored prompts together.
* ``CopiedArrays``: arrays that describe one position, as a recurrence has them.
* ``HostValue``: a value on the host that describes one position.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory, raise_all
from hipengine.core.hip import HipMemcpyKind
from hipengine.kvcache.host_parking import HostParkingArena


class Block:
    """Memory of a stored state. It can move from the device to the host, and is read from where it is."""

    __slots__ = ("runtime", "ptr", "nbytes", "extent")

    def __init__(self, runtime: Any, ptr: int, nbytes: int):
        self.runtime, self.ptr, self.nbytes, self.extent = runtime, ptr, nbytes, None

    @property
    def to_device(self) -> HipMemcpyKind:
        return HipMemcpyKind.DEVICE_TO_DEVICE if self.extent is None else HipMemcpyKind.HOST_TO_DEVICE

    @property
    def from_device(self) -> HipMemcpyKind:
        return HipMemcpyKind.DEVICE_TO_DEVICE if self.extent is None else HipMemcpyKind.DEVICE_TO_HOST

    @classmethod
    def on_host(cls, runtime: Any, arena: HostParkingArena, nbytes: int) -> Block:
        block = cls(runtime, 0, nbytes)
        if nbytes:
            extent = arena.allocate(nbytes)
            block.ptr, block.extent = extent.ptr, (arena, extent)
        return block

    def move(self, arena: HostParkingArena) -> Block:
        """Move to the host, and return the device memory that it had. The owner has to release that.

        If this fails, the block is where it was.
        """

        extent = arena.allocate(self.nbytes)
        try:
            arena.copy_device_to_host(extent, self.ptr, self.nbytes)
        except BaseException:
            arena.free(extent)
            raise
        left = Block(self.runtime, self.ptr, self.nbytes)
        self.ptr, self.extent = extent.ptr, (arena, extent)
        return left

    def free(self) -> None:
        if self.extent is not None:
            arena, extent = self.extent
            arena.free(extent)
        elif self.nbytes:
            self.runtime.free(self.ptr)


class HostCopy:
    """Arrays on the host that a stored state has from the start. They count like a block, and stay where they are."""

    __slots__ = ("nbytes",)
    extent = None

    def __init__(self, nbytes: int):
        self.nbytes = nbytes

    def free(self) -> None:
        """The arrays go with the last reference to them."""


class Answer(NamedTuple):
    """What followed a prompt: the greedy token, and the logits if somebody asked for them."""

    token: int | None
    logits: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        return 0 if self.logits is None else self.logits.nbytes


_LEFT = object()  # The kind of device memory whose content has moved to the host.


class StoredState:
    """What is kept of a session at one position, by the ``kind`` of each part.

    It owns memory and pages from the moment they are taken, so a failure at any point can be undone.
    Everything that is taken for a stored prompt belongs to one of these, also before the prompt is stored
    and while it moves. Only ``release`` gives anything back.
    """

    __slots__ = ("kept", "links", "answer", "arena", "_saving", "_owned")

    def __init__(self, arena: HostParkingArena | None = None):
        self.arena = arena  # Where new blocks go, if not to the device.
        self.kept: dict[Any, Any] = {}
        self.links: set[Any] = set()  # The kinds that a later stored prompt continues.
        self.answer: Answer | None = None  # What the model answered to exactly this prompt.
        self._saving: Any = None
        self._owned: list[tuple[Any, Callable[[Any], None] | None, Any]] = []

    def own(self, thing: Any, release: Callable[[Any], None]) -> Any:
        self._owned.append((self._saving, release, thing))
        return thing

    def block(self, runtime: Any, nbytes: int) -> Block | None:
        """New memory, on the device unless this state has an ``arena``. None if there is none: generation needs it
        more than a later prompt."""

        try:
            if self.arena is not None:
                return self.own(Block.on_host(runtime, self.arena, nbytes), Block.free)
            return self.own(Block(runtime, runtime.malloc(nbytes) if nbytes else 0, nbytes), Block.free)
        except Exception as error:
            if not is_out_of_memory(error):
                raise
            return None

    def take(self, other: StoredState) -> None:
        """Own what ``other`` owns, for the part that is being saved."""

        self._owned += [(self._saving, release, thing) for _, release, thing in other._owned]
        other._owned, other.kept = [], {}

    def add(self, parts: Sequence[StatePart], start: int, end: int, cursor: int) -> bool:
        """Keep ``parts`` too. If one cannot be kept, False, and what the others took is theirs until the ``release``."""

        for part in parts:
            if not part.exists(end) or part.late and not part.reaches(start, end, cursor):
                continue
            self._saving = part.kind
            kept = part.save(self, start, end, cursor)
            if kept is None and part.late:
                continue
            if kept is None:
                return False
            self.kept[part.kind] = kept
            if part.follows:
                self.links.add(part.kind)
        return True

    def nbytes(self) -> tuple[int, int]:
        """Memory of its blocks: of those where they were saved, and of those that moved to the host."""

        blocks = [thing for _, _, thing in self._owned if isinstance(thing, (Block, HostCopy))]
        hosted = sum(block.nbytes for block in blocks if block.extent is not None)
        return sum(block.nbytes for block in blocks) - hosted, hosted

    def move(self, arena: HostParkingArena) -> None:
        """Move its blocks to the host. One that finds no room there raises ``MemoryError``, and a second call goes on.

        What a block leaves behind on the device is released like everything else.
        """

        self.release(lambda kind: kind is _LEFT)
        for _, release, thing in tuple(self._owned):
            if release is not None and isinstance(thing, Block) and thing.extent is None and thing.nbytes:
                self._owned.append((_LEFT, Block.free, thing.move(arena)))
                self.release(lambda kind: kind is _LEFT)

    def release(self, kinds: Callable[[Any], bool] = lambda kind: True) -> None:
        """Give everything back, or only some ``kinds``. What fails is kept for a second call.

        Not after a device fault: its memory may be free already, so nobody releases it again.
        """

        owned, self._owned, failed = self._owned, [], []
        self.kept = {kind: kept for kind, kept in self.kept.items() if not kinds(kind)}
        for kind, release, thing in owned:
            if release is not None and kinds(kind):
                try:
                    release(thing)
                    continue
                except Exception as error:
                    failed.append(error)
                    if is_device_fault(error):
                        release = None
            self._owned.append((kind, release, thing))
        raise_all(failed)

    def unfinished(self) -> bool:
        """Whether another ``release`` would try anything."""

        return any(release is not None for _, release, _ in self._owned)

    def private(self) -> bool:
        """Whether it has more than later stored prompts continue."""

        return any(kind not in self.links for kind in self.kept)

    def strip(self) -> None:
        """Keep only what later stored prompts continue."""

        self.answer = None
        self.release(lambda kind: kind not in self.links)


class StatePart:
    """One kind of state of one session."""

    kind: Any  # What it is, its layout and whose memory it is in. Only a stored part of equal kind can go back.
    nbytes = 0  # Device memory that each stored one takes for itself.
    follows = False  # A stored one holds what the prompt before it lacks, and is of no use without that.
    costly = False  # A copy waits for the device. It is worth that once for each prompt.
    late = False  # It may know less of the prompt than the rest does, as a drafter may, or be missing. Nobody waits for it.

    def fits(self, stored: StoredState) -> bool:
        """Whether ``stored`` has what this session needs."""

        return self.kind in stored.kept

    def exists(self, end: int) -> bool:
        """Whether there is such a state at ``end`` at all. Some only have one where the whole prompt has been read."""

        return True

    def rewinds(self, held: int) -> bool:
        """Whether the session, which holds ``held`` tokens, can go on from an earlier one."""

        return False

    def size(self, start: int, end: int) -> int:
        """Device memory to keep the state at ``end``, or what comes after ``start`` if it ``follows``."""

        return self.nbytes

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        """Whether that can be had from a session that has gone on to ``cursor``."""

        return end == cursor

    def ask(self, give_way: Callable[[Callable[[StoredState], int]], bool]) -> None:
        """Whom to ask for memory: ``give_way(helps)`` drops the stored state that ``helps`` most, if any does."""

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Any | None:
        """Keep it, where ``reaches`` allows that. None without memory for it."""

        raise NotImplementedError

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        """Put the state at ``end`` back into a session that holds ``done`` tokens.

        ``kept`` is what was saved, and before it what it follows."""

    def replays(self, kept: Sequence[Any], known: int, end: int) -> int:
        """For a ``late`` part of a session that can go on from ``end``: from where it should read again instead, so that
        this part gets what it lacks. ``kept`` and ``known`` are those of ``resume``."""

        return end

    def resume(self, kept: Sequence[Any], known: int, end: int) -> None:
        """For a ``late`` part, in place of ``restore``: the session goes on from ``end``. The longest stored state of
        this part comes last in ``kept`` and knows ``known`` tokens, and before it is what it follows. There may be
        none. The part decides what to do about the rest."""

        raise NotImplementedError


class KVRows(NamedTuple):
    """One array of a K/V cache. Row ``n`` is at ``n % held`` and belongs to ``tokens`` positions from ``n * tokens`` on."""

    ptr: int
    row_bytes: int
    held: int
    tokens: int = 1
    window: int = 0  # How many of the latest positions a token sees. 0 for all.


def block_bytes(layout: Sequence[KVRows], step: int) -> int:
    """Size of the rows that one prefill step adds, or 0 when they cannot be stored in one piece."""

    if step <= 1 or not layout or any(step % a.tokens or a.held * a.tokens < step for a in layout):
        return 0
    return sum(step // a.tokens * a.row_bytes for a in layout)


class CopiedRows(StatePart):
    """K/V rows, copied into one block for each stored prompt. ``name`` tells apart those of a drafter."""

    follows = True

    def __init__(self, runtime: Any, layout: Sequence[KVRows], step: int, name: str = "rows", *, late: bool = False):
        self.runtime, self.layout, self.step, self.late = runtime, layout, step, late
        self.kind = (name, step, tuple((a.row_bytes, a.tokens) for a in layout))
        self.nbytes = block_bytes(layout, step)

    def size(self, start: int, end: int) -> int:
        return sum((end // a.tokens - start // a.tokens) * a.row_bytes for a in self.layout)

    def rewinds(self, held: int) -> bool:
        """Not once a ring has dropped rows: it lacks those before its new end."""

        return all(held <= a.held * a.tokens for a in self.layout)

    def _copies(self, block: int, start: int, end: int, cursor: int,
                only: int | None = None) -> Iterator[tuple[int, int, int]]:
        """(address in the session, address in the block, bytes) for the tokens from ``start`` to ``end`` of a session
        that stands at ``cursor``. ``only`` picks the array at one address.

        A ring holds only its latest rows, so early tokens may have none left there.
        """

        for array in self.layout:
            base, stop = start // array.tokens, end // array.tokens
            row = max(base, cursor // array.tokens - array.held)
            while row < stop and only in (None, array.ptr):
                at = row % array.held
                count = min(stop - row, array.held - at)
                yield array.ptr + at * array.row_bytes, block + (row - base) * array.row_bytes, count * array.row_bytes
                row += count
            block += (stop - base) * array.row_bytes

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        """As long as no ring has dropped rows of these tokens."""

        return all(start // a.tokens >= cursor // a.tokens - a.held for a in self.layout)

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> tuple[Block, int, int] | None:
        block = state.block(self.runtime, self.size(start, end))
        if block is None:
            return None
        for held, saved, size in self._copies(block.ptr, start, end, cursor):
            self.runtime.memcpy(saved, held, size, block.from_device)
        return block, start, end

    def restore(self, kept: Sequence[tuple[Block, int, int]], done: int, end: int) -> None:
        for block, first, last in kept:
            if last > done:
                for held, saved, size in self._copies(block.ptr, first, last, end):
                    self.runtime.memcpy(held, saved, size, block.to_device)

    def resume(self, kept: Sequence[tuple[Block, int, int]], known: int, end: int) -> None:
        """Rows that are not stored are zero, and not what another prompt left there."""

        for start, stop in ((0, kept[0][1]), (known, end)) if kept else ((0, end),):
            for held, _, size in self._copies(0, start, stop, end):
                self.runtime.memset(held, 0, size)
        self.restore(kept, 0, end)


class WindowRows(CopiedRows):
    """Only the last step is visible. The ring may also hold slack for a whole incoming chunk."""

    follows = False

    def __init__(self, runtime: Any, layout: Sequence[KVRows], step: int):
        super().__init__(runtime, layout, step, "window")
        # Steps inside the chunk that is being read, by their end, and the arrays each of them still lacks.
        self._early: dict[int, tuple[StoredState, set[int]]] = {}

    def size(self, start: int, end: int) -> int:
        return self.nbytes

    def expect(self, ends: Sequence[int]) -> None:
        """Get ready to copy the windows at ``ends``, which the ring will have dropped after the chunk."""

        for end in ends:
            early = StoredState()
            block = early.block(self.runtime, self.nbytes)
            if block is None:
                return
            early.kept[self.kind] = block, end - self.step, end
            self._early[end] = early, {array.ptr for array in self.layout}

    def forget(self) -> list[StoredState]:
        """The windows that no stored prompt took. Whoever calls this has to release them."""

        early, self._early = self._early, {}
        return [state for state, _ in early.values()]

    def written(self, ptr: int, end: int) -> None:
        """The session has written the array at ``ptr`` up to ``end``."""

        if end in self._early:
            early, lacks = self._early[end]
            for held, saved, size in self._copies(early.kept[self.kind][0].ptr, end - self.step, end, end, ptr):
                self.runtime.memcpy(saved, held, size, HipMemcpyKind.DEVICE_TO_DEVICE)
            lacks.discard(ptr)

    def _copied(self, end: int) -> bool:
        return end in self._early and not self._early[end][1]

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        return self._copied(end) or super().reaches(end - self.step, end, cursor)

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> tuple[Block, int, int] | None:
        if not self._copied(end):
            return super().save(state, end - self.step, end, cursor)
        early, _ = self._early.pop(end)
        kept = early.kept[self.kind]
        state.take(early)
        return kept

    def restore(self, kept: Sequence[tuple[Block, int, int]], done: int, end: int) -> None:
        # Masked slots still enter value products. Never multiply a zero weight by stale NaNs.
        for array in self.layout:
            self.runtime.memset(array.ptr, 0, array.held * array.row_bytes)
        super().restore(kept[-1:], end - self.step, end)


class SharedPages(StatePart):
    """The pages of one slot of a pool. A stored prompt refers to them, and a writer gets its own copy.

    The pool counts the references (``refcount``), adds one to each page of a beginning
    (``retain_prefix``), gives them up together or not at all (``release_pages``), puts
    them into a slot (``restore_prefix``), knows which a running request holds (``in_use``)
    and calls ``reclaim`` when it has no free page. A writer that needs a copy of a page
    names that page: it needs none once nobody shares it.
    ``behind`` is how many tokens fewer the slot holds than the session has read. If the slot may
    be ``late``, the pool can also give it empty rows (``blank``).
    """

    def __init__(self, pool: Any, slot: int, *, behind: int = 0, late: bool = False):
        self.pool, self.slot, self.behind, self.late = pool, slot, behind, late
        self.kind = ("pages", id(pool))  # Not those of a pool built again. Stored pages keep theirs, and its id, alive.

    def rewinds(self, held: int) -> bool:
        return True

    def reaches(self, start: int, end: int, cursor: int) -> bool:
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

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Sequence[int]:
        return state.own(self.pool.retain_prefix(self.slot, end - self.behind), self.pool.release_pages)

    def restore(self, kept: Sequence[Sequence[int]], done: int, end: int) -> None:
        if not self.pool.restore_prefix(self.slot, kept[-1] if kept else ()):
            raise RuntimeError("the stored K/V pages do not fit this slot")

    def resume(self, kept: Sequence[Sequence[int]], known: int, end: int) -> None:
        if end:
            self.restore(kept, 0, end)
            self.pool.blank(self.slot, max(0, known - self.behind), end - self.behind)


class CopiedArrays(StatePart):
    """Arrays that describe one position, copied into one block. ``arrays(end)`` gives the address and size of each.

    A size may depend on ``end``, as that of a window over the latest rows does."""

    def __init__(self, runtime: Any, name: str, arrays: Callable[[int], Sequence[tuple[int, int]]], *, late: bool = False):
        self.runtime, self.arrays, self.late = runtime, arrays, late
        self.kind = (name, tuple(size for _ptr, size in arrays(1)))

    def size(self, start: int, end: int) -> int:
        return sum(size for _ptr, size in self.arrays(end))

    def _copy(self, end: int, block: Block, *, back: bool) -> None:
        copy = getattr(self.runtime, "memcpy_async", None)  # In the order of the stream, with no wait on the host.
        at, kind = block.ptr, block.to_device if back else block.from_device
        for live, size in self.arrays(end):
            pair = (live, at) if back else (at, live)
            if copy is None or block.extent is not None:  # Nobody waits for the device before host memory goes.
                self.runtime.memcpy(*pair, size, kind)
            else:
                copy(*pair, size, kind, 0)
            at += size

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Block | None:
        block = state.block(self.runtime, self.size(start, end))
        if block is not None:
            self._copy(end, block, back=False)
        return block

    def restore(self, kept: Sequence[Block], done: int, end: int) -> None:
        self._copy(end, kept[-1], back=True)

    def resume(self, kept: Sequence[Block], known: int, end: int) -> None:
        """They describe one position. At any other one they are zero."""

        if known == end:
            return self.restore(kept, 0, end) if kept else None
        for ptr, size in self.arrays(end):
            self.runtime.memset(ptr, 0, size)


class HostValue(StatePart):
    """A value on the host that describes one position. ``get()`` returns a copy of it, or None if there is none now.
    ``put`` takes one back, or None if it is ``late`` and there is none for this position."""

    def __init__(self, name: str, get: Callable[[], Any], put: Callable[[Any], None], *, late: bool = False):
        self.kind, self.get, self.put, self.late = (name,), get, put, late

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> Any | None:
        return self.get()

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        self.put(kept[-1])

    def resume(self, kept: Sequence[Any], known: int, end: int) -> None:
        if end:
            self.put(kept[-1] if known == end else None)


class Stops:
    """Where the prefill of a session can end, if that is not the end of each step. Then its state is stored at a few
    of these positions only, each with the rows since the one before."""

    least = 1  # A shorter beginning saves less than its restore costs.
    apart = 512  # Two stored states closer than this save a later prompt little.
    early = 0  # How far before its end to store a prompt, where the end itself is not worth a state of its own.
    long = 8192  # From this length on, a state at each quarter lets a change deep in the history resume near it.
    call: int  # Most tokens of one call.

    def resumes(self, at: int, prompt_tokens: int, whole: bool) -> bool:
        """Whether a prompt can go on from ``at`` and do as well as a cold one. ``whole``: a prompt ended there."""

        return True

    def split(self, start: int, limit: int, end: int) -> int:
        """Where a call from ``start`` to ``end`` can stop early, at ``limit`` or before. ``start`` if nowhere."""

        return start


class SessionState:
    """All parts of one session's state, stored and put back together.

    ``prefill_rows`` says where, unless the session has ``stops``: a prompt that resumes there takes the steps of a cold one.
    """

    def __init__(self, session: Any):
        self.session, self.step, self.parts = session, int(getattr(session, "prefill_rows", 1)), ()
        self.late: tuple[StatePart, ...] = ()  # What may be behind. All ``parts`` stand at the same position.
        self.stops: Stops | None = getattr(session, "stops", None)
        self.window: WindowRows | None = None  # Not every stored state has it, but one to resume from does.
        kv = self._kv()
        if kv is not None:
            parts = (kv, *(session.other_state() if hasattr(session, "other_state") else ()))
            self.parts = tuple(part for part in parts if not part.late)
            self.late = tuple(part for part in parts if part.late)
        self.follows = any(part.follows for part in self.parts)
        self.costly = any(part.costly for part in self.parts)
        self.scope = repr((self.step, [part.kind for part in self._all()])).encode()

    def _all(self) -> tuple[StatePart, ...]:
        return self.parts if self.window is None else (*self.parts, self.window)

    def _kv(self) -> StatePart | None:
        """The K/V cache in the form it has. None if it cannot be stored."""

        if hasattr(self.session, "kv_state"):
            return self.session.kv_state()
        if hasattr(self.session, "kv_pages"):
            return SharedPages(*self.session.kv_pages)
        layout = self.session.kv_rows() if hasattr(self.session, "kv_rows") else ()
        if not block_bytes(layout, self.step):
            return None
        if not self.session.stays and self.stops is None:
            windows = [row for row in layout if 0 < row.window <= self.step]
            if windows and len(windows) < len(layout):
                self.window = WindowRows(self.session.runtime, windows, self.step)
                layout = [row for row in layout if not 0 < row.window <= self.step]
        return CopiedRows(self.session.runtime, layout, self.step)

    def size(self, start: int, end: int, cursor: int | None = None) -> int:
        """Device memory to store what comes after ``start``, for a session that stands at ``cursor`` if that is known."""

        late = [part for part in self.late if cursor is None or part.reaches(start, end, cursor)]
        return sum(part.size(start, end) for part in (*self.parts, *late))

    def bytes_of(self, tokens: int) -> int:
        """Memory to store a prompt of this length once."""

        steps = -(-tokens // self.step)
        return self.size(0, steps * self.step) + (self.window.nbytes * min(steps, 6) if self.window else 0)

    def reaches(self, end: int, cursor: int, start: int | None = None) -> bool:
        start = end - self.step if start is None else start
        return all(part.reaches(start, end, cursor) for part in self.parts)

    def fits(self, stored: StoredState) -> bool:
        return all(part.fits(stored) for part in self._all())

    def resumes(self, at: int, prompt_tokens: int, whole: bool) -> bool:
        return self.stops is None or self.stops.resumes(at, prompt_tokens, whole)

    def common(self, ids: np.ndarray, tags: np.ndarray) -> int:
        """How much of a prompt the session itself still holds and can go on from, in full prefill steps."""

        held, held_tags = self.session.held_tokens
        held = np.asarray(held, np.int64)
        n = min(len(held), len(ids) - 1)  # The last token is always read: its logits choose the first output token.
        same = held[:n] == ids[:n]
        same &= tags[:n] == (0 if held_tags is None else np.asarray(held_tags, np.uint64)[:n])
        common = n if same.all() else int(np.argmin(same))
        common -= common % self.step
        return common if common == len(held) or self.rewinds(len(held)) else 0

    def save(self, start: int, end: int, cursor: int, discard: Callable[[StoredState], None], *,
             window: bool = False, arena: HostParkingArena | None = None) -> StoredState | None:
        """The state at ``end``, after what is stored up to ``start``, of a session that stands at ``cursor``.
        ``discard`` gets one that is not complete. With an ``arena`` it goes straight to the host."""

        stored = StoredState(arena)
        try:
            if stored.add((*(self._all() if window else self.parts), *self.late), start, end, cursor):
                return stored
        except BaseException as error:
            discard(stored)
            if is_out_of_memory(error):
                return None
            raise
        discard(stored)
        return None

    def missing(self, stored: StoredState, end: int, *, link: bool = False) -> list[StatePart]:
        """What ``stored`` lacks of this session at ``end``. A ``link`` only needs what the stored state after it continues."""

        return [part for part in self.parts if part.exists(end)
                and not (part.kind in stored.kept or link and not part.follows)]

    def rewinds(self, held: int) -> bool:
        """Whether the session, which holds ``held`` tokens, can go on from any full step before that."""

        return all(part.rewinds(held) for part in self.parts)

    def restore(self, chain: Sequence[StoredState], done: int, end: int) -> None:
        for part in self._all():
            if part.exists(end):
                part.restore([stored.kept[part.kind] for stored in (chain if part.follows else chain[-1:])], done, end)
