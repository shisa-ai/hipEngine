"""Stored prompt prefixes: lookup by content, eviction within a memory budget, reporting.

An entry is the state of a model after the first ``tokens`` tokens of some
prompt. The store never looks inside that state. Each model keeps it in the
form that suits its architecture:

* Copied KV, in blocks of one prefill chunk. A block only holds what its chunk
  added, so its ``parent`` holds the chunk before it and cannot leave first.
* A recurrent state together with references to shared KV pages. One entry is
  complete, so it has no parent.

Prefixes are named by a digest of their token ids and image tags, so prompts
share the entries of their common beginning and different images never match.
Models whose whole state lives in the shared page pool use ``RadixCache``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from hashlib import blake2b
from typing import Any

import numpy as np


def prefix_keys(tokens: Sequence[int], ends: Iterable[int], tags: Any = None) -> dict[int, bytes]:
    """The name of each beginning ``tokens[:end]``. ``tags`` holds one content tag per token, 0 for text."""
    rows = np.zeros((len(tokens), 2), "<u8")
    rows[:, 0] = np.asarray(tokens, np.int64)
    if tags is not None:
        rows[:, 1] = np.asarray(tags, np.uint64)[:len(tokens)]
    keys, digest, at = {}, blake2b(digest_size=16), 0
    for end in sorted(set(ends)):
        digest.update(rows[at:end].tobytes())
        keys[end], at = digest.digest(), end
    return keys


class StoredPrefix:
    __slots__ = ("key", "tokens", "state", "nbytes", "parent", "children", "used")

    def __init__(self, key, tokens, state, nbytes, parent):
        self.key, self.tokens, self.state, self.nbytes, self.parent = key, tokens, state, nbytes, parent
        self.children = self.used = 0

    def chain(self) -> list[StoredPrefix]:
        """This entry and those it continues, first chunk first."""
        found, entry = [], self
        while entry is not None:
            found.append(entry)
            entry = entry.parent
        return found[::-1]


class PrefixStore:
    """Entries of one model within ``budget`` bytes. The caller serializes access."""

    def __init__(self, release: Callable[[Any], None], budget: int):
        self._release, self.budget = release, int(budget)
        self._entries: dict[bytes, StoredPrefix] = {}
        self._clock = self.nbytes = self.hits = self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[StoredPrefix]:
        return iter(self._entries.values())

    def _touch(self, entry: StoredPrefix) -> StoredPrefix:
        self._clock += 1
        for link in entry.chain():
            link.used = self._clock
        return entry

    def get(self, key: bytes) -> StoredPrefix | None:
        entry = self._entries.get(key)
        return None if entry is None else self._touch(entry)

    def find(self, tokens: Sequence[int], tags: Any = None, *, limit: int | None = None,
             usable: Callable[[Any], bool] | None = None) -> StoredPrefix | None:
        """The longest stored beginning of a prompt, shorter than the prompt.

        The last token is always evaluated: its logits choose the first output token.
        """
        limit = len(tokens) - 1 if limit is None else min(limit, len(tokens) - 1)
        keys = prefix_keys(tokens, {e.tokens for e in self if e.tokens <= limit}, tags)
        for key in reversed(keys.values()):
            entry = self._entries.get(key)
            if entry is not None and (usable is None or usable(entry.state)):
                self.hits += 1
                return self._touch(entry)
        self.misses += 1
        return None

    def add(self, key: bytes, tokens: int, nbytes: int, save: Callable[[], Any], *,
            parent: StoredPrefix | None = None, keep: StoredPrefix | None = None) -> StoredPrefix | None:
        """Store what ``save()`` returns, or find it already stored.

        Returns None when there is no room: ``save`` returned None, or only
        ``parent``, ``keep`` and entries that others continue are left to evict.
        """
        entry = self._entries.get(key)
        if entry is None:
            while self.nbytes + nbytes > self.budget:
                if nbytes > self.budget or not self.evict(parent, keep):
                    return None
            state = save()
            if state is None:
                return None
            entry = self._entries[key] = StoredPrefix(key, tokens, state, nbytes, parent)
            self.nbytes += nbytes
            if parent is not None:
                parent.children += 1
        return self._touch(entry)

    def evict(self, *keep: StoredPrefix | None) -> bool:
        """Drop the least recently used entry that no other entry continues."""
        ends = [e for e in self if not e.children and e not in keep]
        if not ends:
            return False
        self.remove(min(ends, key=lambda e: e.used))
        return True

    def remove(self, entry: StoredPrefix) -> None:
        if entry.children:
            raise ValueError("another stored prefix continues this one")
        del self._entries[entry.key]
        self.nbytes -= entry.nbytes
        if entry.parent is not None:
            entry.parent.children -= 1
        self._release(entry.state)

    def clear(self) -> None:
        entries, self._entries, self.nbytes = self._entries, {}, 0
        for entry in entries.values():
            self._release(entry.state)


def save_copy(runtime: Any, nbytes: int, copy: Callable[[int], None]) -> int | None:
    """A new device block filled by ``copy(block)``. None without memory: generation needs it more than a later prompt."""
    try:
        block = runtime.malloc(nbytes)
    except (MemoryError, RuntimeError):
        return None
    try:
        copy(block)
    except BaseException:
        runtime.free(block)
        raise
    return block


def prefix_cache_diagnostics(*, mode: str, prompt_tokens: int, reused_tokens: int, source_kind: str,
                             lookup: bool | None = None) -> dict[str, Any]:
    """The ``prefix_cache`` block of a request. The server's ``cached_tokens`` count comes from it."""
    reused = int(reused_tokens)
    return {"mode": mode, "lookup": mode != "off" if lookup is None else lookup, "matched_tokens": reused,
            "reused_tokens": reused, "prefilled_tokens": int(prompt_tokens) - reused, "source_kind": source_kind}
