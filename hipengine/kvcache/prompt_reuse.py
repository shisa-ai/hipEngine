"""Reuse of stored prompts: the one owner of its decisions.

A session describes its K/V arrays (``KVRows``), the tokens they hold, and how to
continue after a given beginning. It needs all of that to run at all. Everything
else is decided here: whether the cache is on, which beginning a prompt can use, when
rows are copied out and back, how much stays, what goes first, and what a failure
may cost.

Every prompt takes the same steps: find the longest usable beginning, borrow it,
restore it or start cold, save each full prefill step, return what was borrowed.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from threading import RLock
from typing import Any, NamedTuple, Protocol

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory
from hipengine.core.hip import HipMemcpyKind
from hipengine.kvcache.prefix_store import (
    PrefixStore, StoredPrefix, prefix_cache_diagnostics, prefix_keys, stored_prefix_budget,
)
from hipengine.kvcache.radix import resolve_prefix_cache_mode

STORED_PROMPT_BYTES = 32 << 30


class KVRows(NamedTuple):
    """One array of a K/V cache. Row ``n`` is at ``n % held`` and belongs to ``tokens`` positions from ``n * tokens`` on."""

    ptr: int
    row_bytes: int
    held: int
    tokens: int = 1


class PromptSession(Protocol):
    """What reuse needs to know about the K/V cache of one conversation."""

    runtime: Any
    prefill_rows: int  # Tokens of a full prefill step. A resumed prompt keeps the steps of a cold one.
    stays: bool  # Whether the session, with its rows, is still there for the next request.

    @property
    def held_tokens(self) -> tuple[np.ndarray, np.ndarray | None]:
        """The tokens whose rows it holds, and their image tags."""

    def kv_rows(self) -> Sequence[KVRows]: ...

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        """Continue after ``tokens``, whose rows are in place. No tokens: start over."""


def block_bytes(layout: Sequence[KVRows], step: int) -> int:
    """Size of the rows that one prefill step adds, or 0 when they cannot be stored in one piece."""

    if step <= 1 or not layout or any(step % a.tokens or a.held * a.tokens < step for a in layout):
        return 0
    return sum(step // a.tokens * a.row_bytes for a in layout)


def _scope(layout: Sequence[KVRows], step: int) -> bytes:
    """What a stored step has to have in common with the session it goes back to, besides the model."""

    return repr((step, [(a.row_bytes, a.tokens) for a in layout])).encode()


def _copies(layout: Sequence[KVRows], block: int, first: int, step: int, end: int) -> Iterator[tuple[int, int, int]]:
    """(address in the session, address in the block, bytes) for the step at ``first`` in a session that ends at ``end``.

    A ring holds only its latest rows, so an early step may have none left there.
    """

    for array in layout:
        base, rows = first // array.tokens, step // array.tokens
        row = max(base, end // array.tokens - array.held)
        while row < base + rows:
            at = row % array.held
            count = min(base + rows - row, array.held - at)
            yield array.ptr + at * array.row_bytes, block + (row - base) * array.row_bytes, count * array.row_bytes
            row += count
        block += rows * array.row_bytes


def _common_steps(session: PromptSession, ids: np.ndarray, tags: np.ndarray) -> int:
    """How much of a prompt the session itself still holds, in full prefill steps.

    A ring that has dropped rows cannot go back: it lacks those before its new end.
    """

    held, held_tags = session.held_tokens
    held = np.asarray(held, np.int64)
    wrapped = any(len(held) > a.held * a.tokens for a in session.kv_rows())
    n = min(len(held), len(ids) - 1)  # The last token is always read: its logits choose the first output token.
    same = held[:n] == ids[:n]
    same &= tags[:n] == (0 if held_tags is None else np.asarray(held_tags, np.uint64)[:n])
    common = n if same.all() else int(np.argmin(same))
    common -= common % session.prefill_rows
    return 0 if wrapped and common < len(held) else common


class PromptRun:
    """One prompt: where its prefill starts, and what is saved while it runs."""

    def __init__(self, reuse: PromptReuse, session: Any, ids: Sequence[int], start: int | None,
                 tail: StoredPrefix | None = None, keys: dict[int, bytes] | None = None):
        self._reuse, self._session, self._tail, self._keys = reuse, session, tail, keys or {}
        self.prompt_tokens, self.looked_up, self.start = len(ids), start is not None, start or 0

    def done(self, end: int) -> None:
        """The prefill has reached ``end``."""

        key = self._keys.pop(end, None)
        if key is not None:
            self._tail = self._reuse._save(self._session, key, end, end, self._tail)
            if self._tail is None:
                self._keys.clear()  # No room: a later step is useless without this one.

    def diagnostics(self) -> dict[str, Any]:
        return prefix_cache_diagnostics(
            mode=self._reuse.mode, prompt_tokens=self.prompt_tokens, reused_tokens=self.start,
            source_kind="prefill_chunks", lookup=self.looked_up)


class PromptReuse:
    """Stored prompts of one loaded model, for sessions with up to ``context`` tokens.

    One thread runs the model. Another may turn the cache off or close it at any
    time, also while a prompt is being restored: what that prompt reads is borrowed.
    """

    def __init__(self, context: int, *, limit: int = STORED_PROMPT_BYTES):
        self.context, self.mode = context, resolve_prefix_cache_mode(None)
        self._limit, self._lock = limit, RLock()
        self._runtime: Any = None  # That of the sessions. The mode is set before there is one.
        self._store = PrefixStore(lambda block: self._runtime.free(block), 0)
        self._sized = 0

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

    def close(self) -> None:
        with self._lock:
            self.mode = "off"
            self._store.clear()

    def _size(self, session: Any, step: int, size: int) -> None:
        """A quarter of the free memory. One full context stays storable while half of it is enough for that."""

        if self._sized != self.context:
            self._runtime = session.runtime
            free, one = int(self._runtime.mem_get_info()[0]) + self._store.nbytes, -(-self.context // step) * size
            share = stored_prefix_budget(self._runtime, self._limit)
            self._store.budget, self._sized = max(share, min(one, free // 2, self._limit)), self.context

    @contextmanager
    def prompt(self, session: Any, ids: Sequence[int], tags: Any = None) -> Iterator[PromptRun]:
        """Prepare ``session`` for ``ids``. The caller runs the prefill from ``start`` on and reports each step.

        ``tags`` name the content of images, one per token, 0 for text.
        """

        step = int(getattr(session, "prefill_rows", 1))
        layout = session.kv_rows() if self.mode != "off" and hasattr(session, "kv_rows") else ()
        size = block_bytes(layout, step)
        if not size:
            yield PromptRun(self, session, ids, None)
            return
        ids = np.asarray(ids, np.int64)
        row_tags = np.zeros(len(ids), np.uint64) if tags is None else np.asarray(tags, np.uint64)
        live = _common_steps(session, ids, row_tags)
        with self._lock:
            self._size(session, step, size)
            entry = self._store.find(ids, tags, scope=_scope(layout, step))
            loan = self._store.borrow(entry)
            loan.__enter__()
        try:
            held = len(session.held_tokens[0]) // step * step
            if live < held:
                self._keep_overwritten(session, held)
            start, tail = live, None
            if entry is not None and entry.tokens > live:
                start = entry.tokens if self._restore(session, entry, ids, tags, live, step) else 0
                tail = entry if start else None
            # A session that stays keeps its own rows. They are copied when another prompt overwrites them.
            ends = () if session.stays else range(step, len(ids) + 1, step)
            keys = {end: key for end, key in prefix_keys(ids, ends, tags, _scope(layout, step)).items() if end > start}
            yield PromptRun(self, session, ids, start, tail, keys)
        finally:
            with self._lock:
                loan.__exit__(None, None, None)

    def _restore(self, session: Any, entry: StoredPrefix, ids: np.ndarray, tags: Any, live: int, step: int) -> bool:
        """Copy the steps after ``live`` back. False when that failed and the session has started over."""

        layout, end = session.kv_rows(), entry.tokens
        try:
            session.resume(ids[:live], None if tags is None else tags[:live])
            for link in entry.chain()[live // step:]:
                for held, saved, size in _copies(layout, link.state, link.tokens - step, step, end):
                    session.runtime.memcpy(held, saved, size, HipMemcpyKind.DEVICE_TO_DEVICE)
            session.resume(ids[:end], None if tags is None else tags[:end])
        except Exception as error:
            if is_device_fault(error):
                raise
            session.resume(ids[:0], None)  # The prompt starts cold only if this succeeds.
            return False
        return True

    def _keep_overwritten(self, session: Any, held: int) -> None:
        """Save what the session holds of another prompt."""

        tokens, tags = session.held_tokens
        step, tail, cursor = session.prefill_rows, None, len(tokens)
        keys = prefix_keys(tokens, range(step, held + 1, step), tags, _scope(session.kv_rows(), step))
        for end, key in keys.items():
            tail = self._save(session, key, end, cursor, tail)
            if tail is None:
                return

    def _save(self, session: Any, key: bytes, end: int, cursor: int, parent: StoredPrefix | None) -> StoredPrefix | None:
        layout, step = session.kv_rows(), session.prefill_rows
        size, first = block_bytes(layout, step), end - step
        if any(first // a.tokens < cursor // a.tokens - a.held for a in layout):
            return None  # A ring has dropped some of these rows already.

        def copy(block: int) -> None:
            for held, saved, count in _copies(layout, block, first, step, cursor):
                session.runtime.memcpy(saved, held, count, HipMemcpyKind.DEVICE_TO_DEVICE)

        with self._lock:
            if self.mode == "off":
                return None
            save = lambda: self._store.save_copy(session.runtime, size, copy)
            return self._store.add(key, end, size, save, parent=parent)

    def with_room(self, make: Callable[[], Any]) -> Any:
        """``make()``. Each time memory runs out, stored prompts give way, twice as many as before."""

        count = 1
        while True:
            try:
                return make()
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
                with self._lock:
                    if not self._store.evict():
                        raise
                    for _ in range(count - 1):
                        if not self._store.evict():
                            break
                count *= 2
