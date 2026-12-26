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

from hipengine.core.hip import is_out_of_memory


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
    """Entries of one model within ``budget`` bytes.

    The caller serializes access, and that includes the time between a match and
    the end of the copy from it: nothing else keeps a matched entry alive.
    """

    def __init__(self, release: Callable[[Any], None], budget: int):
        self._release, self.budget = release, int(budget)
        self._entries: dict[bytes, StoredPrefix] = {}
        self._leaving: list[StoredPrefix] = []  # No longer matched, and not released yet.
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

    def trim(self, nbytes: int) -> None:
        """Evict until the entries hold at most ``nbytes``."""
        while self.nbytes > nbytes and self.evict():
            pass

    def remove(self, entry: StoredPrefix) -> None:
        if entry.children:
            raise ValueError("another stored prefix continues this one")
        del self._entries[entry.key]
        if entry.parent is not None:
            entry.parent.children -= 1
        self._leave([entry])

    def clear(self) -> None:
        """Release everything, also what an earlier failure left over."""
        left, self._leaving = self._leaving, []
        entries, self._entries = [*left, *self._entries.values()], {}
        self._leave(entries)

    def discard(self, state: Any, nbytes: int) -> None:
        """Release a state that did not become an entry."""
        self.nbytes += nbytes
        self._leave([StoredPrefix(b"", 0, state, nbytes, None)])

    def _leave(self, entries: list[StoredPrefix]) -> None:
        """Release each entry. One that fails still counts in ``nbytes`` and is tried again by ``clear``."""
        self._leaving += entries
        failed = None
        for entry in entries:
            try:
                self._release(entry.state)
            except Exception as error:
                failed = failed or error
            else:
                self._leaving.remove(entry)
                self.nbytes -= entry.nbytes
        if failed is not None:
            raise failed


def stored_prefix_budget(runtime: Any, limit: int) -> int:
    """Memory for stored prompts: a quarter of what is free, and at most ``limit``."""
    return min(limit, int(runtime.mem_get_info()[0]) // 4)


def host_available_bytes() -> int | None:
    """Linux MemAvailable, or None when the host does not publish it."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as lines:
            for line in lines:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def eviction_order(prefixes: Sequence[Sequence[int]], turns: Sequence[Sequence[int]]) -> list[int]:
    """Which complete states to give up first, as positions in ``prefixes``.

    ``prefixes`` go from least to most recently used, and ``turns`` are those that
    end where a prompt did. An earlier turn of a single conversation goes before
    any conversation's latest one. Otherwise agents that take turns would each
    evict the one that is next. A beginning that several conversations share is
    worth as much as a latest turn.
    """
    def continues(longer: Sequence[int], prefix: Sequence[int]) -> bool:
        n = len(prefix)
        # Its last token tells most prompts apart, which saves the long comparison.
        return n < len(longer) and longer[n - 1] == prefix[-1] and longer[:n] == prefix

    latest = [turn for turn in turns if not any(continues(other, turn) for other in turns)]
    return sorted(range(len(prefixes)), key=lambda i: sum(continues(turn, prefixes[i]) for turn in latest) != 1)


def save_copy(runtime: Any, nbytes: int, copy: Callable[[int], None]) -> int | None:
    """A new device block filled by ``copy(block)``. None without memory: generation needs it more than a later prompt."""
    try:
        block = runtime.malloc(nbytes)
    except Exception as error:
        if not is_out_of_memory(error):
            raise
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
