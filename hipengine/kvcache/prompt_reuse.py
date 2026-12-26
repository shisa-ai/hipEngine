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

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from threading import RLock
from typing import Any, Protocol

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory
from hipengine.kvcache.prefix_store import (
    PrefixStore, StoredPrefix, prefix_cache_diagnostics, prefix_keys, stored_prefix_budget,
)
from hipengine.kvcache.prompt_parts import KVRows, SessionState, StatePart, StoredState
from hipengine.kvcache.radix import resolve_prefix_cache_mode

STORED_PROMPT_BYTES = 32 << 30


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

    def other_state(self) -> Sequence[StatePart]: ...

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        """Continue after ``tokens``, whose state is in place. No tokens: start over."""


class PromptRun:
    """One prompt: where its prefill starts, where it stops, and what is saved while it runs."""

    def __init__(self, reuse: PromptReuse, prompt_tokens: int, state: SessionState | None = None):
        self._reuse, self._state, self.prompt_tokens, self.start = reuse, state, prompt_tokens, 0
        self._names: dict[int, bytes] = {}  # Of every beginning that ends with a full step.
        self._saved = 0  # What ends before was stored when it was read, or never will be.
        self._tail: StoredPrefix | None = None  # What the next step to be saved continues.
        self._loan: Any = None

    def take(self, at: int, most: int) -> int:
        """How many of the next ``most`` tokens to read in one call, so that what is worth storing can be stored.

        This is above all the state at the last two full steps, because the next prompt
        often differs shortly before the end. A state that cannot be had later has to be
        taken where a call ends. But a call that ends at the last full step anyway is not
        split when the one before it would save the next prompt no more than a step.
        A generator that reads single steps does not have to ask.
        """

        most = min(most, self.prompt_tokens - at)
        if not self._names:
            return most
        step = self._state.step
        last, end = self.prompt_tokens // step * step, (at + most) // step * step
        if self._state.follows:
            return min(most, step - at % step)
        if end <= at or self._state.reaches(max(at, last - step), at + most):
            return most
        if end == last and last - step > at and (end < at + most or last - at > 2 * step):
            end -= step
        return end - at

    def done(self, end: int) -> None:
        """The prefill has reached ``end``."""

        if self._names:
            self._tail = self._reuse._save(self._state, self._names, self._saved, end, self._tail)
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
                window.forget()

    def close(self) -> None:
        """The prompt has been read, or given up."""

        self._names, self._tail = {}, None
        loan, self._loan = self._loan, None
        if loan is not None:
            with self._reuse._lock:
                loan.__exit__(None, None, None)

    def diagnostics(self) -> dict[str, Any]:
        return prefix_cache_diagnostics(
            mode=self._reuse.mode, prompt_tokens=self.prompt_tokens, reused_tokens=self.start,
            source_kind="prefill_chunks" if self._state is None or self._state.follows else "checkpoint",
            lookup=self._state is not None)


class PromptReuse:
    """Stored prompts of one loaded model, for sessions with up to ``context`` tokens.

    One thread runs the model. Another may turn the cache off or close it at any
    time, also while a prompt is being restored: what that prompt reads is borrowed.
    Pages of a pool are only safe with the thread that runs the model, so a model
    that shares them passes the ``lock`` that this thread holds.
    """

    def __init__(self, context: int, *, limit: int = STORED_PROMPT_BYTES, lock: Any = None,
                 available: Callable[[], int] | None = None):
        self._available = available
        self.context, self.mode = context, resolve_prefix_cache_mode(None)
        self._limit, self._lock = limit, RLock() if lock is None else lock
        self._store, self._sized = PrefixStore(StoredState.release, 0), 0

    def __len__(self) -> int:
        return len(self._store)

    @property
    def nbytes(self) -> int:
        return self._store.nbytes

    def configure(self, config: Any) -> None:
        """Bind ``--prefix-cache``."""

        with self._lock:
            self.mode = resolve_prefix_cache_mode(getattr(config, "prefix_cache", None))
            if self.mode == "off":
                self._store.clear()

    def clear(self) -> None:
        """Release everything that is stored, for instance before its pool goes."""

        with self._lock:
            self._store.clear()

    def close(self) -> None:
        with self._lock:
            self.mode = "off"
            self._store.clear()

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

    def begin(self, session: Any, ids: Sequence[int], tags: Any = None) -> PromptRun:
        """Prepare ``session`` for ``ids``. The caller runs the prefill from ``start`` on, reports each
        step, and closes the run when the prompt has been read or has ended in any other way.

        ``tags`` name the content of images, one per token, 0 for text.
        """

        state = SessionState(session) if self.mode != "off" else None
        if state is None or not state.parts:
            return self.unread(ids)
        ids, run = np.asarray(ids, np.int64), PromptRun(self, len(ids), state)
        live = state.common(ids, np.zeros(len(ids), np.uint64) if tags is None else np.asarray(tags, np.uint64))
        with self._lock:
            self._size(state)
            for part in state.parts:
                part.ask(self.give_way)
            entry = self._store.find(ids, tags, scope=state.scope, usable=state.resumable)
            run._loan = self._store.borrow(entry)
            run._loan.__enter__()
        try:
            held = len(session.held_tokens[0]) // state.step * state.step
            if live < held:
                self._keep_overwritten(state, held)
            run.start, tail = live, None
            if entry is not None and entry.tokens > live:
                run.start = entry.tokens if self._restore(state, entry, ids, tags, live) else 0
                tail = entry if run.start and state.follows else None
        except BaseException:
            run.close()
            raise
        if tail is None:
            run.close()  # Nothing reads from the entry any more.
        if not session.stays:  # One that stays keeps its state. It is copied when another prompt overwrites it.
            run._names = prefix_keys(ids, range(state.step, len(ids) + 1, state.step), tags, state.scope)
            run._tail, run._saved = tail, run.start
        return run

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

    def _keep_overwritten(self, state: SessionState, held: int) -> None:
        """Save what the session holds of another prompt."""

        tokens, tags = state.session.held_tokens
        names = prefix_keys(tokens, range(state.step, held + 1, state.step), tags, state.scope)
        self._save(state, names, 0, len(tokens), None)

    def _save(self, state: SessionState, names: dict[int, bytes], after: int, cursor: int,
              tail: StoredPrefix | None) -> StoredPrefix | None:
        """Store the beginnings that end behind ``after``, of a session that stands at ``cursor``. Returns the last one.

        ``tail`` is stored already. Where a step needs the one before it, all have to
        continue ``tail``, and None says that no later step can be stored.
        """

        for end in range(after // state.step * state.step + state.step, cursor + 1, state.step):
            if state.reaches(end, cursor):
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
            return self._store.get(names[end]) is not None and not self._store.contains(names[end + step])

    def _save_one(self, state: SessionState, names: dict[int, bytes], end: int, cursor: int,
                  parent: StoredPrefix | None) -> StoredPrefix | None:
        with self._lock:
            if self.mode == "off":
                return None
            old = self._store.get(names[end])
            if old is not None and not state.fits(old.state):  # An ordinary request stored it, and this one drafts.
                if old.children:
                    return None
                self._store.remove(old)
                old = None
            # A replay through a previously unseen fork can now supply its missing window too.
            size, snapshot = state.nbytes, False
            if state.window:
                snapshot = state.window.reaches(end, cursor) and self._wants_window(state, names, end)
                if snapshot and old is not None:
                    if not state.resumable(old.state):
                        self._store.extend(old, state.window.nbytes,
                                           lambda: state.attach_window(old.state, end, cursor, self._store.discard))
                    return old
                if snapshot:
                    size += state.window.nbytes
            return self._store.add(names[end], end, size,
                                   lambda: state.save(end, cursor, self._store.discard, snapshot=snapshot),
                                   parent=parent, names=names)

    def give_way(self, frees: Callable[[StoredState], bool] | None = None) -> bool:
        """Drop the stored state that is worth least, first among those that free what is short. False without any."""

        with self._lock:
            return self._store.evict(frees=frees)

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
