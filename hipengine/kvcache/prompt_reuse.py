"""Reuse of stored prompts: the one owner of its decisions.

A session states where its K/V cache is, what other state it has, the tokens it holds, and
how to continue after a given beginning. It needs all of that to run at all. Everything
else is decided here: whether the cache is on, which beginning a prompt can use, where to
save, how much stays, what goes first when memory runs out, and what a failure may cost.
How each kind of state is kept is up to its part (``prompt_parts.py``), and nothing here
depends on which parts there are.

Every prompt takes the same steps: find the longest usable beginning, borrow it, restore
it or start cold, save at the ends of prefill steps, return what was borrowed. Several
prompts may be under way at once.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from threading import RLock
from typing import Any, Protocol

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory, raise_all
from hipengine.kvcache.host_parking import HostParkingArena, HostParkingUnavailable
from hipengine.kvcache.prefix_store import (
    PrefixStore, StoredPrefix, prefix_cache_diagnostics, prefix_keys, resolve_prefix_cache_mode, stored_prefix_budget,
)
from hipengine.kvcache.prompt_parts import Answer, KVRows, SessionState, StatePart, Stops, StoredState

STORED_PROMPT_BYTES = 32 << 30
STORED_ANSWER_BYTES = 32 << 20  # On the host. An answer is the logits of one position.
REWRITTEN_TOKENS = 32  # A chat template ends a prompt with a header, which the next turn may render differently.
HEADER_TOKENS = 8  # The part of it that usually does: whether the model shall think.


class PromptSession(Protocol):
    """What reuse needs to know about the state of one conversation.

    Its K/V cache is either in memory of its own (``kv_rows``) or in a pool (``kv_pages``).
    Only an architecture with more state than that has ``other_state``.
    """

    runtime: Any
    prefill_rows: int  # Tokens of a full prefill step. A resumed prompt keeps the steps of a cold one.
    stays: bool  # Whether the session, with its rows, is still there for the next request.

    @property
    def held_tokens(self) -> tuple[np.ndarray, np.ndarray | None]:
        """The tokens whose rows it holds, and their image tags."""

    def kv_rows(self) -> Sequence[KVRows]: ...

    kv_pages: tuple[Any, int]  # The pool and the slot in it.

    def kv_state(self) -> StatePart: ...  # Only for a cache that is neither.

    stops: Stops  # Only if a prefill does not simply end after each step.

    def other_state(self) -> Sequence[StatePart]: ...

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        """Continue after ``tokens``, whose state is in place. No tokens: start over."""


class SparseStops:
    """Where to store one prompt whose session has ``stops``: at its end or a little before, at the last stop before
    that, at the first one, at each quarter if it is long, and where it parts from an earlier or a waiting prompt.
    """

    def __init__(self, stops: Stops, prompt_tokens: int, start: int, matched: int, shared: int):
        self.stops, self.prompt_tokens, self.stored = stops, prompt_tokens, start
        self.shared = shared if start < shared < prompt_tokens else 0
        self.parted = matched if start + stops.apart <= matched < prompt_tokens else 0
        self.near = prompt_tokens - stops.early if stops.early else 0
        self.planned: list[int] | None = None  # If that was settled before the prefill.

    def _parts(self, end: int) -> bool:
        return self.parted - self.stops.call < end <= self.parted

    def take(self, at: int, most: int) -> int:
        """How much of a call to run, so that it ends where the prompt parts from another one, or a little before its end."""

        if at < self.shared < at + most:
            most = self.shared - at
        for stop in sorted((self.parted, self.near)):
            if at < stop < at + most:
                end = self.stops.split(at, stop, at + most)
                if end > at and end - self.stored >= self.stops.apart and (end == self.near or self._parts(end)):
                    return end - at
        return most

    def wants(self, end: int) -> bool:
        if self.planned is not None:
            return end in self.planned
        if end == self.shared:
            return True
        if end <= self.stored or end < self.stops.least:
            return False
        if end == self.prompt_tokens and self.near:
            return False
        if end == self.prompt_tokens or not self.stored:
            return True
        quarters = 4 if self.prompt_tokens >= self.stops.long else 1
        return end - self.stored >= self.stops.apart and (
            self._parts(end) or end >= self.prompt_tokens - self.stops.call
            or end * quarters // self.prompt_tokens > self.stored * quarters // self.prompt_tokens)

    def plan(self, ends: Sequence[int], size: Callable[[int, int], int], budget: int) -> list[int]:
        """Settle which of ``ends`` it wants. If not all of them fit, the last one that does is worth most."""

        start, found = self.stored, []
        ends = [end for end in ends if size(start, end) <= budget]
        near = max((end for end in ends if end < self.prompt_tokens), default=0)
        for end in ends:
            if self.stored and 0 < near - end < self.stops.apart and not self._parts(end):
                continue  # The last stop before the end is worth more: the next prompt often differs after it.
            if end == ends[-1] and end >= self.stops.least or self.wants(end):
                found.append(end)
                self.stored = end
        while len(found) > 1 and size(start, found[-1]) + (len(found) - 1) * size(0, 0) > budget:
            del found[0]
        self.stored, self.planned = start, found
        return found


def _common(ids: np.ndarray, tags: Any, other: np.ndarray, other_tags: Any) -> int:
    """How many tokens two prompts share at their beginning."""

    n = min(len(ids), len(other))
    same = ids[:n] == other[:n]
    if tags is not None or other_tags is not None:
        same &= np.asarray(np.zeros(n) if tags is None else tags[:n], np.uint64) == np.asarray(
            np.zeros(n) if other_tags is None else other_tags[:n], np.uint64)
    return n if same.all() else int(np.argmin(same))


class PromptRun:
    """One prompt: where its prefill starts, where it stops, and what is saved while it runs."""

    def __init__(self, reuse: PromptReuse, prompt_tokens: int, state: SessionState | None = None):
        self._reuse, self._state, self.prompt_tokens, self.start = reuse, state, prompt_tokens, 0
        self._names: dict[int, bytes] = {}  # Of every beginning that ends with a full step.
        self._passing: StoredPrefix | None = None  # What ``here`` stored last.
        self._saved = 0  # What ends before was stored when it was read, or never will be.
        self._tail: StoredPrefix | None = None  # What the next step to be saved continues.
        self._loan: Any = None
        self._ids: tuple[np.ndarray, Any] | None = None
        self._sparse: SparseStops | None = None
        self._compared: dict[int, tuple[Any, int]] = {}  # Waiting prompts, and how many tokens they share with this one.
        self.answer: Answer | None = None  # Of a repeated prompt that was asked for one. Then ``start`` is its end.
        self.matched = self.saves = 0  # How far any stored prompt agrees, and how often this one was stored.
        self.missed: str | None = None  # Why it started cold.
        self.copied, self.hosted = 0, False  # Bytes that were copied back, and whether from the host.

    @property
    def session(self) -> Any:
        return None if self._state is None else self._state.session

    @property
    def stores(self) -> bool:
        """Whether the state after any call may be stored. A window of the prompt then has to be whole at each."""

        return self._sparse is not None or bool(self._names)

    @property
    def last(self) -> int:
        """Where the last full step of the prompt ends, or 0 if nothing is stored.

        Where a copy is costly there is one near the end, and it is not in the header: the next turn could not use it.
        """

        if not self._names:
            return 0
        most = self.prompt_tokens - HEADER_TOKENS * self._state.costly
        return max(0, most) // self._state.step * self._state.step

    def take(self, at: int, most: int) -> int:
        """How many of the next ``most`` tokens to read in one call, so that what is worth storing can be stored.

        A state that cannot be had later has to be taken where a call ends, and each more
        call costs time. A generator that reads single steps does not have to ask.
        """

        most = min(most, self.prompt_tokens - at)
        if self._sparse is not None:
            return self._sparse.take(at, most)
        if not self._names:
            return most
        if self._state.follows:
            return min(most, self._state.step - at % self._state.step)
        for stop in self.ends():
            if at < stop < at + most and not self._state.reaches(stop, at + most):
                return stop - at
        return most

    def ends(self) -> list[int]:
        """Where a state is worth a call of its own.

        This is the last full step. A prompt that ends shortly after it also needs the one
        before: the next prompt often differs in its last few tokens. Not where a copy is
        costly, see ``last``. And where a stored or a waiting prompt parts from this one, because the next
        prompts with the same beginning go on from there.
        """

        if not self._names or self._sparse is not None or not self.last:
            return []
        step, last = self._state.step, self.last
        ends = {last}
        if self.prompt_tokens - last < REWRITTEN_TOKENS and not self._state.costly:
            ends.add(last - step)
        shared = [self.matched, *(self._shares(ids, tags) for ids, tags in self._reuse.waiting())]
        ends.update(end for end in shared if self.start + Stops.apart <= end < last)
        return sorted(ends)

    def _shares(self, ids: Sequence[int], tags: Any) -> int:
        """In full steps, how much of a waiting prompt this one stores."""

        if id(ids) not in self._compared:
            self._compared[id(ids)] = ids, min(_common(*self._ids, np.asarray(ids, np.int64), tags), len(ids) - 1)
        return min(self._compared[id(ids)][1] // self._state.step * self._state.step, self.last)

    def plan(self, ends: Sequence[int]) -> list[int]:
        """Where to store the prompt, for a prefill that will stop at ``ends`` and can only copy its state on the way."""

        return [] if self._sparse is None else self._sparse.plan(ends, self._state.size, self._reuse.budget)

    def caught_up(self) -> None:
        """A late part reached the restored boundary. The session won't cross it again."""

        with self._reuse._lock:
            entry = self._reuse._store.peek(self._names.get(self.start))
            if entry is not None:
                self._reuse._add_late(self._state, entry, self.start - self._state.step, self.start)

    def done(self, end: int, answer: Answer | None = None) -> None:
        """The prefill has reached ``end``. ``answer`` is what the model answered to the whole prompt."""

        if self._sparse is not None:
            if self._sparse.wants(end):
                self._store_stop(end, answer)
        elif self._names:
            only = self.ends() if self._state.costly and not self._state.follows else None
            self._tail = self._reuse._save(self._state, self._names, self._saved, end, self._tail, only)
            self._saved = end
            if self._state.follows and self._tail is None and end >= self._state.step:
                self._names = {}  # No room: a later step is useless without this one.

    @contextmanager
    def reading(self, start: int, end: int) -> Iterator[None]:
        """Around one prefill call that reads up to ``end``, for a session that can copy its windows on the way."""

        state = self._state
        window = state.window if self._names else None
        try:
            if window is not None:
                steps = range(start // state.step * state.step + state.step, end, state.step)
                window.expect([at for at in steps if self._reuse._wants_window(state, self._names, at)])
                state.session.captures = window.written
            yield
            self.done(end)
        finally:
            if window is not None:
                state.session.captures = None
                self._reuse._discard(window.forget())

    def _store_stop(self, end: int, answer: Answer | None = None) -> None:
        entry = self._reuse._save_stop(self, end, self._tail)
        if entry is None:
            return  # Perhaps there is room at the next stop, which then holds these rows too.
        self._tail, self._sparse.stored = entry, end
        if end == self.prompt_tokens and answer is not None:
            self._reuse._answered(entry, answer)

    def here(self, tokens: Sequence[int], tags: Any = None) -> None:
        """The session holds ``tokens`` now, perhaps some that it generated. Store that, if a step ends here.

        It takes the place of the one before, unless another prompt has used that one. A session with ``stops`` calls
        this once, at the end of its reply, and closes the run after that.
        """

        state = self._state
        if self._sparse is not None:
            if len(tokens) >= state.stops.least:
                prompt, saves, self._ids = self._tail, self.saves, (np.asarray(tokens, np.int64), tags)
                self._store_stop(len(tokens))
                if self.saves > saves:
                    self._reuse._goes_first(self._tail, prompt)
            return
        if state is not None and not state.follows and len(tokens) % state.step == 0 and state.reaches(len(tokens), len(tokens)):
            self._passing = self._reuse._save_passing(state, tokens, tags, self._passing)

    def stored(self, tokens: Sequence[int], tags: Any = None) -> StoredState | None:
        """What is stored of exactly ``tokens``, if anything is. It stays only until the next call."""

        return None if self._state is None else self._reuse._find(self._state, tokens, tags)

    def close(self) -> None:
        """The prompt has been read, or given up."""

        self._names, self._tail, self._sparse = {}, None, None
        self._reuse._reading.pop(id(self), None)
        self._borrow(None)

    def _borrow(self, entry: StoredPrefix | None) -> None:
        """Hold ``entry``, and give back the one before."""

        if entry is None and self._loan is None:
            return
        with self._reuse._lock:
            old, self._loan = self._loan, None
            if entry is not None:
                self._loan = self._reuse._store.borrow(entry)
                self._loan.__enter__()
            if old is not None:
                old.__exit__(None, None, None)
                self._reuse._close_host()
                if entry is None and self._reuse.most is not None:
                    self._reuse.fit()

    def diagnostics(self) -> dict[str, Any]:
        return {**prefix_cache_diagnostics(
            mode=self._reuse.mode, prompt_tokens=self.prompt_tokens, reused_tokens=self.start,
            source_kind="prefill_chunks" if self._state is None or self._state.follows else "checkpoint",
            lookup=self._state is not None),
            "cache_resident_entries": len(self._reuse), "cache_resident_bytes": self._reuse.nbytes}


class PromptReuse:
    """Stored prompts of one loaded model, for sessions with up to ``context`` tokens.

    One thread runs the model. Another may turn the cache off or close it at any
    time, also while a prompt is being restored: what that prompt reads is borrowed.
    Pages of a pool are only safe with the thread that runs the model, so a model
    that shares them passes the ``lock`` that this thread holds.
    """

    def __init__(self, context: int, *, limit: int = STORED_PROMPT_BYTES, lock: Any = None,
                 available: Callable[[], int] | None = None, host_limit: int = 0, save_to_host: bool = False):
        # Whether a state that the device has no room for is saved to the host at once. All its parts have to be copies.
        self._save_to_host = save_to_host
        self._available = available
        self.context, self.mode = context, resolve_prefix_cache_mode(None)
        self._limit, self._lock = limit, RLock() if lock is None else lock
        self._store, self._sized = PrefixStore(0), 0
        self._host_limit, self._host, self._closed = host_limit, None, False  # What memory there is on the host.
        self.most: int | None = None  # How many states may be stored.
        # Called with all stored states when that changes. A storage strategy that shares its memory with something
        # else keeps its account here. False when the states take too much of it.
        self.settle: Callable[[list[StoredState]], bool] = lambda states: True
        # The prompts that will be read later, each with its ``tags``, in this order.
        self.waiting: Callable[[], Iterable[tuple[Sequence[int], Any]]] = lambda: ()
        self._reading: dict[int, PromptRun] = {}  # Those that are read now, if what they store can be told before.
        self._grid = 1, b""  # The step and scope of the latest session.

    def __len__(self) -> int:
        return len(self._store)

    @property
    def nbytes(self) -> int:
        return self._store.nbytes

    @property
    def budget(self) -> int:
        return self._store.budget

    @property
    def host_limit(self) -> int:
        return self._host_limit

    @property
    def counts(self) -> dict[str, int]:
        """What happened since the start, for reports."""

        store = self._store
        return {"hits": store.hits, "misses": store.misses, "saves": store.saves, "evictions": store.evictions,
                **({"host_moves": store.moves, "host_bytes": store.hosted} if self._host_limit else {})}

    def configure(self, config: Any) -> None:
        """Bind ``--prefix-cache``."""

        with self._lock:
            self.mode = resolve_prefix_cache_mode(getattr(config, "prefix_cache", None))
            if self.mode == "off":
                self.clear()

    def clear(self) -> None:
        """Release everything that is stored, for instance before its pool goes."""

        failed = []
        with self._lock:
            for step in (self._store.clear, self._settled):
                try:
                    step()
                except Exception as error:
                    failed.append(error)
        raise_all(failed)

    def close(self) -> None:
        with self._lock:
            self.mode, self._closed = "off", True
            try:
                self.clear()
            finally:
                self._close_host()

    def _open_host(self, runtime: Any) -> None:
        """Let stored prompts move to the host when the device has no room, where the runtime can do that."""

        if self._host_limit and self._host is None and not self._closed:
            try:
                self._host = HostParkingArena(runtime, capacity_bytes=self._host_limit)
            except HostParkingUnavailable:
                self._host_limit = 0
                return
            self._store.to_host, self._store.host_budget = (lambda state: state.move(self._host)), self._host_limit

    def _close_host(self) -> None:
        if self._closed and self._host is not None and not self._store.held():  # Not while a prompt reads from it.
            self._host.close()
            self._host = self._store.to_host = None

    def _settled(self) -> bool:
        return self.settle([entry.state for entry in self._store.held()])

    def fit(self, entry: StoredPrefix | None = None) -> bool:
        """Drop what is too much. False if a new ``entry`` is too much on its own, and then it is gone too."""

        with self._lock:
            while True:
                many, settled = self.most is not None and len(self.states()) > self.most, self._settled()
                if settled and not many:
                    return True
                with self._store.hold(*(() if entry is None else (entry,))):
                    if self._store.evict(move=not many):
                        continue
                if settled and entry is not None and entry.parent is not None and entry.parent.leases:
                    return True  # It takes the place of what it continues, as soon as that is returned.
                if entry is not None and entry.children:
                    return settled  # Not a new one. Another prompt that continues it is read from now.
                if entry is not None:
                    self._store.remove(entry)
                    self._settled()
                return False

    def _discard(self, states: list[StoredState]) -> None:
        with self._lock:
            self._store.discard(*states)

    def trim(self, nbytes: int) -> None:
        with self._lock:
            self._store.trim(nbytes)

    def _size(self, state: SessionState) -> None:
        """Use request-specific headroom when supplied, otherwise share free memory."""
        if self._available is not None:
            self._store.budget = min(self._limit, self.nbytes + max(0, self._available()))
        elif self._sized != self.context:
            runtime = state.session.runtime
            free, one = int(runtime.mem_get_info()[0]) + self._store.nbytes, state.bytes_of(self.context)
            share = stored_prefix_budget(runtime, self._limit)
            self._store.budget, self._sized = max(share, min(one, free // 2, self._limit)), self.context
        self._open_host(state.session.runtime)

    def unread(self, ids: Sequence[int]) -> PromptRun:
        """A prompt that has not looked for a stored beginning."""

        return PromptRun(self, len(ids))

    @contextmanager
    def prompt(self, session: Any, ids: Sequence[int], tags: Any = None) -> Iterator[PromptRun]:
        """``begin``, for a prompt that is read in one go."""

        run = self.begin(session, ids, tags)
        try:
            yield run
        finally:
            run.close()

    def begin(self, session: Any, ids: Sequence[int], tags: Any = None, *, held: int = 0, shared: int = 0,
              repeat: Callable[[Answer], bool] | None = None) -> PromptRun:
        """Prepare ``session`` for ``ids``. The caller runs the prefill from ``start`` on, reports each
        step, and closes the run when the prompt has been read or has ended in any other way.

        ``tags`` name the content of images, one per token, 0 for text. A session that got
        the state after ``held`` tokens from another one goes on from there. Prompts that
        wait share the first ``shared`` tokens. With ``repeat``, a prompt that was answered
        before, in a way that it accepts, does not need to be read at all.
        """

        state = SessionState(session) if self.mode != "off" else None
        if state is None or not state.parts:
            run = self.unread(ids)
            run.missed = "cache_off" if state is None else "unsupported_layout"
            return run
        run = PromptRun(self, len(ids), state)
        try:
            self._begin(run, np.asarray(ids, np.int64), tags, held, shared, repeat)
        except BaseException:
            run.close()  # The caller never gets it.
            raise
        return run

    def _begin(self, run: PromptRun, ids: np.ndarray, tags: Any, held: int, shared: int,
               repeat: Callable[[Answer], bool] | None) -> None:
        state = run._state
        session = state.session
        with self._lock:
            self._size(state)
        for part in (*state.parts, *state.late):
            part.ask(self.give_way)
        names = {} if state.stops is not None else prefix_keys(
            ids, range(state.step, len(ids) + 1, state.step), tags, state.scope)
        self._grid = state.step, state.scope
        if held:
            run.start = run._saved = held
            self._resume_late(state, names, held)
            run._names, run._ids = names, (ids, tags)
            self._reading[id(run)] = run
            return
        live = state.common(ids, np.zeros(len(ids), np.uint64) if tags is None else np.asarray(tags, np.uint64))
        with self._lock:
            if state.stops is not None:
                names = self._store.names(ids, tags, state.scope)
            entry = self._repeated(state, names.get(len(ids)), repeat)
            if entry is not None:
                run.answer = entry.state.answer
            else:
                entry = self._store.find(ids, tags, names=names, usable=lambda stored: (
                    state.fits(stored.state) and (stored.tokens == shared or state.resumes(stored.tokens, len(ids), stored.whole))))
            run.matched = self._agrees(state, ids, tags, names)
            run.missed = "miss" if entry is None else None
            run._borrow(entry)
        held = len(session.held_tokens[0]) // state.step * state.step
        if live < held:
            self._keep_overwritten(state, held)
        run.start, tail = live, None
        if entry is not None and entry.tokens > live:
            run.start = entry.tokens if self._restore(state, entry, ids, tags, live) else 0
            if run.start:
                links = entry.chain() if state.follows else [entry]
                run.copied = sum(link.nbytes + link.hosted for link in links)
                if state.window is not None:  # Only the last one goes back.
                    run.copied -= sum(state.window.nbytes for link in links[:-1] if state.window.fits(link.state))
                run.hosted = any(link.hosted for link in links)
            else:
                run.answer, run.missed = None, "restore_failed"
            tail = entry if run.start and state.follows else None
        run.start = self._resume_late(state, names, run.start, (ids, tags))
        while tail is not None and tail.tokens > run.start:
            tail = tail.parent
        if tail is None:
            run.close()  # Nothing reads from the entry any more.
        if not session.stays:  # One that stays keeps its state. It is copied when another prompt overwrites it.
            run._tail, run._saved = tail, run.start
            if state.stops is None or run.start < len(ids):
                run._names, run._ids = names, (ids, tags)
            if state.stops is None:
                self._reading[id(run)] = run
            elif run.start < len(ids):
                run._sparse = SparseStops(state.stops, len(ids), run.start, run.matched, shared)

    def later(self, ids: Sequence[int], tags: Any = None) -> bool:
        """Whether one of the ``waiting`` prompts should wait longer.

        That is so while another one, which is read now or before it, is about to store more of it than there is.
        """

        if self.mode == "off":
            return False
        with self._lock:
            step, scope = self._grid
            for run in self._reading.values():
                if run._names and (end := run._shares(ids, tags)) > run._saved and self._lacks(ids, tags, end, scope):
                    return True
            for other, other_tags in self.waiting():
                if other is ids:
                    break
                if ids[:Stops.apart] == other[:Stops.apart]:
                    end = min(_common(np.asarray(ids, np.int64), tags, np.asarray(other, np.int64), other_tags), len(ids) - 1)
                    end = end // step * step
                    if self._lacks(ids, tags, end, scope) and self._lacks(other, other_tags, end, scope):
                        return True
        return False

    def _lacks(self, ids: Sequence[int], tags: Any, end: int, scope: bytes) -> bool:
        """Whether ``end`` tokens of a prompt are clearly more than what is stored of it. Then it is stored there."""

        if end < Stops.apart:
            return False
        entry = self._store.longest(ids, tags, scope)
        return end - (0 if entry is None else entry.tokens) >= Stops.apart

    def _repeated(self, state: SessionState, name: bytes | None,
                  repeat: Callable[[Answer], bool] | None) -> StoredPrefix | None:
        entry = None if repeat is None else self._store.peek(name)
        if entry is None or entry.bare or entry.state.answer is None or not state.fits(entry.state) or not repeat(entry.state.answer):
            return None
        return self._store.hit(entry)

    def _answered(self, entry: StoredPrefix, answer: Answer) -> None:
        """Keep the answer to a stored prompt, and those of the latest ones as long as there is room."""

        with self._lock:
            entry.state.answer = answer
            left = STORED_ANSWER_BYTES
            for stored in sorted(self._store, key=lambda entry: entry.used, reverse=True):
                if stored.state.answer is not None:
                    left -= stored.state.answer.nbytes
                    if left < 0:
                        stored.state.answer = None

    def _agrees(self, state: SessionState, ids: np.ndarray, tags: Any, names: dict[int, bytes]) -> int:
        """How many tokens of a prompt, at most, some stored prompt begins with. Without ``stops``, in full steps."""

        most = 0
        for entry in self._store:
            if state.stops is None:
                while entry.names.get(most + state.step, b"") == names.get(most + state.step):
                    most += state.step
            elif entry.ids is not None and entry.tokens > most and entry.ids[2] == state.scope:
                stored, stored_tags, _scope = entry.ids
                most = max(most, _common(stored[:entry.tokens], stored_tags, ids, tags))
        return most

    def holds(self, session: Any, ids: Sequence[int], tokens: int, tags: Any = None) -> bool:
        """Whether a prompt could go on from a stored beginning of ``tokens`` or more."""

        state = SessionState(session)
        with self._lock:
            for end, name in self._store.names(ids, tags, state.scope).items():
                entry = self._store.peek(name)
                if tokens <= end < len(ids) and entry is not None and not entry.bare and state.fits(entry.state):
                    return self.mode != "off"
        return False

    def _restore(self, state: SessionState, entry: StoredPrefix, ids: np.ndarray, tags: Any, live: int) -> bool:
        """Put back what comes after ``live``. False when that failed and the session has started over."""

        end, resume = entry.tokens, state.session.resume
        try:
            resume(ids[:live], None if tags is None else tags[:live])
            state.restore([link.state for link in entry.chain()], live, end)
            resume(ids[:end], None if tags is None else tags[:end])
        except Exception as error:
            if is_device_fault(error):
                raise
            resume(ids[:0], None)  # The prompt starts cold only if this succeeds.
            return False
        return True

    def _resume_late(self, state: SessionState, names: dict[int, bytes], start: int,
                     prompt: tuple[np.ndarray, Any] | None = None) -> int:
        """Tell the parts that may be behind where the session goes on, with the most that is stored of each.

        They can ask it to read some of the ``prompt`` again, if it can go back. Returns where it goes on then.
        """

        with self._lock:
            stored = []
            for part in state.late:
                last = next((entry for end, name in sorted(names.items(), reverse=True) if end <= start
                             and (entry := self._store.peek(name)) is not None and part.kind in entry.state.kept), None)
                links = [] if last is None else last.chain() if part.follows else [last]
                lacks = [n for n, link in enumerate(links, 1) if part.kind not in link.state.kept]
                stored.append(links[max(lacks, default=0):])
            with self._store.hold(*{id(link): link for links in stored for link in links}.values()):
                late = [(part, [link.state.kept[part.kind] for link in links], links[-1].tokens if links else 0)
                        for part, links in zip(state.late, stored, strict=True)]
                again = min((part.replays(kept, known, start) for part, kept, known in late), default=start)
                if again < start and prompt is not None and state.rewinds(start):
                    ids, tags = prompt
                    state.session.resume(ids[:again], None if tags is None else tags[:again])
                    start = again
                for part, kept, known in late:
                    part.resume(kept, known, start)
        return start

    def _add_late(self, state: SessionState, entry: StoredPrefix, start: int, cursor: int) -> None:
        """Store a part that was behind when ``entry`` was stored."""

        parts = [part for part in state.late
                 if part.kind not in entry.state.kept and part.reaches(start, entry.tokens, cursor)]
        if parts and self._store.extend(entry, sum(part.size(start, entry.tokens) for part in parts),
                                        lambda: self._add_parts(entry.state, parts, start, entry.tokens, cursor)):
            self.fit()

    def _keep_overwritten(self, state: SessionState, held: int) -> None:
        """Save what the session holds of another prompt."""

        tokens, tags = state.session.held_tokens
        names = prefix_keys(tokens, range(state.step, held + 1, state.step), tags, state.scope)
        self._save(state, names, 0, len(tokens), None)

    def _save(self, state: SessionState, names: dict[int, bytes], after: int, cursor: int,
              tail: StoredPrefix | None, only: Sequence[int] | None = None) -> StoredPrefix | None:
        """Store the beginnings that end behind ``after``, of a session that stands at ``cursor``. Returns the last one.
        ``only`` picks some of them.

        ``tail`` is stored already. Where a step needs the one before it, all have to
        continue ``tail``, and None says that no later step can be stored.
        """

        for end in range(after // state.step * state.step + state.step, cursor + 1, state.step):
            if (only is None or end in only) and state.reaches(end, cursor):
                if state.follows and end - state.step != (tail.tokens if tail else 0):
                    return None
                tail = self._save_one(state, names, end, cursor, tail if state.follows else None)
                if tail is None and state.follows:
                    return None
        return tail

    def _wants_window(self, state: SessionState, names: dict[int, bytes], end: int) -> bool:
        """Whether to keep the sliding windows at ``end``: early shared instructions, both possible ends
        of a turn, and a fork that was not seen before."""

        step = state.step
        if end <= 4 * step or end >= (len(names) - 1) * step:
            return True
        with self._lock:
            return names[end] in self._store and names[end + step] not in self._store

    def _save_one(self, state: SessionState, names: dict[int, bytes], end: int, cursor: int,
                  parent: StoredPrefix | None) -> StoredPrefix | None:
        with self._lock:
            if self.mode == "off":
                return None
            old = self._store.get(names[end])
            start, window = end - state.step, state.window
            if old is not None:
                self._add_late(state, old, start, cursor)
            keep = window is not None and window.reaches(start, end, cursor) and self._wants_window(state, names, end)
            if keep and old is not None:
                if not window.fits(old.state):  # A second prompt parts here from the first, or it was given up.
                    self._store.extend(old, window.nbytes,
                                       lambda: self._add_parts(old.state, [window], start, end, cursor))
                    self.fit()
            if old is not None:
                return old if self._store.peek(old.key) is old else None
            entry = self._add(state, names, start, end, cursor, parent, window=keep)
            return entry if entry is not None and self.fit(entry) else None

    def _add(self, state: SessionState, names: dict[int, bytes], start: int, end: int, cursor: int,
             parent: StoredPrefix | None, *, window: bool = False) -> StoredPrefix | None:
        def add(nbytes: int, arena: HostParkingArena | None = None) -> StoredPrefix | None:
            return self._store.add(names[end], end, nbytes,
                                   lambda: state.save(start, end, cursor, self._store.discard, window=window, arena=arena),
                                   parent=parent, names=names)

        nbytes = state.size(start, end, cursor) + (state.window.nbytes if window else 0)
        entry = add(nbytes)
        if entry is not None or not self._save_to_host or self._host is None or nbytes > self._host_limit:
            return entry
        with self._store.borrow(parent):
            while entry is None:
                entry = add(0, self._host)
                if entry is None and not self._store.drop_hosted():
                    return None
        return entry

    def _save_stop(self, run: PromptRun, end: int, parent: StoredPrefix | None) -> StoredPrefix | None:
        """Store the state at ``end``, where the session stands, with the rows that ``parent`` lacks."""

        state, names, (ids, tags) = run._state, run._names, run._ids
        with self._lock:
            if self.mode == "off":
                return None
            if end not in names:
                names[end] = prefix_keys(ids, (end,), tags, state.scope)[end]
            entry = self._store.get(names[end])
            if entry is None:
                start = parent.tokens if parent is not None else 0
                entry = self._add(state, names, start, end, end, parent) if state.reaches(end, end, start) else None
                if entry is not None:
                    entry.ids = (ids, None if tags is None else np.asarray(tags, np.uint64), state.scope)
                    entry.whole = entry.turn = False
                    run.saves += 1
            elif state.missing(entry.state, end) and not self._complete(state, entry, end):
                return None
            else:
                self._add_late(state, entry, entry.parent.tokens if entry.parent is not None else 0, end)
            if entry is None or not self.fit(entry):
                return None
            if end == len(ids):
                entry.whole = True
            if end >= len(ids) - state.stops.early:
                entry.turn = True
            run._borrow(entry)  # The next one needs it.
            return entry

    def _goes_first(self, reply: StoredPrefix, prompt: StoredPrefix | None) -> None:
        """What a session holds after its reply goes before its prompt: more clients send that again."""

        with self._lock:
            reply.turn = False
            if prompt is not None:
                self._store.get(prompt.key)

    def _complete(self, state: SessionState, entry: StoredPrefix, cursor: int) -> bool:
        """Add what an entry gave up, or never had because its prompt ended elsewhere."""

        with self._store.hold(entry):  # What makes room for one link must not be the entry that needs it.
            for link in entry.chain():
                start = link.parent.tokens if link.parent is not None else 0
                parts = state.missing(link.state, link.tokens, link=link is not entry)
                if not all(part.reaches(start, link.tokens, cursor) for part in parts):
                    return False
                if parts and not self._store.extend(link, sum(part.size(start, link.tokens) for part in parts),
                                                    lambda: self._add_parts(link.state, parts, start, link.tokens, cursor)):
                    return False
            return True

    @staticmethod
    def _add_parts(stored: StoredState, parts: list[StatePart], start: int, end: int, cursor: int) -> bool:
        kinds, whole = {part.kind for part in parts}, False
        try:
            whole = stored.add(parts, start, end, cursor)
        except Exception as error:
            if not is_out_of_memory(error):
                raise
        finally:
            if not whole:
                stored.release(kinds.__contains__)
        return whole

    def _save_passing(self, state: SessionState, tokens: Sequence[int], tags: Any,
                    old: StoredPrefix | None) -> StoredPrefix | None:
        """Store all that a session holds, in the place of ``old``. Its prompt stays longer: more clients send that again."""

        end = len(tokens)
        names = prefix_keys(tokens, range(state.step, end + 1, state.step), tags, state.scope)
        with self._lock:
            if self.mode == "off" or names[end] in self._store:
                return old
            if old is not None and not old.turn and not old.leases and self._store.get(old.key) is old:
                self._store.remove(old)
            own = [entry for entry in map(self._store.get, names.values()) if entry is not None]
            with self._store.borrow(own[-1] if own else None):  # It does not make room for this.
                entry = self._save_one(state, names, end, end, None)
            if entry is not None:
                for prompt in own or (None,):
                    self._goes_first(entry, prompt)
            return entry

    def _find(self, state: SessionState, ids: Sequence[int], tags: Any) -> StoredState | None:
        with self._lock:
            entry = self._store.get(prefix_keys(ids, (len(ids),), tags, state.scope)[len(ids)])
            return None if entry is None else entry.state

    def states(self) -> list[StoredState]:
        """What can be matched now, for reports."""

        with self._lock:
            return [entry.state for entry in self._store if not entry.bare]

    def give_way(self, helps: Callable[[StoredState], int] | None = None) -> bool:
        """Drop the stored state that is worth least, of those that help most. False if none helps."""

        with self._lock:
            if not self._store.evict(helps=helps):
                return False
            self._settled()
            return True

    def with_room(self, make: Callable[[], Any]) -> Any:
        """``make()``. Each time memory runs out, stored prompts give way, twice as many as before."""

        count = 1
        while True:
            try:
                return make()
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
                if not self.give_way():
                    raise
                for _ in range(count - 1):
                    if not self.give_way():
                        break
                count *= 2
