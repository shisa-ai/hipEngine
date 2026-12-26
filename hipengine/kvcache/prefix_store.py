"""Stored prompt prefixes: lookup by content, eviction within a memory budget, reporting.

An entry is the state of a model after the first ``tokens`` tokens of some
prompt. The store never looks inside that state. Each model keeps it in the
form that suits its architecture:

* Copied KV, in blocks of one prefill chunk. A block only holds what its chunk
  added, so its ``parent`` holds the chunk before it and cannot leave first.
* A recurrent state together with references to shared KV pages. One entry is
  complete, so it has no parent.

``prompt_parts.py`` has these forms, and ``prompt_reuse.py`` decides what to do with them.

Prefixes are named by a digest of their token ids and image tags, so prompts
share the entries of their common beginning and different images never match.
Models whose whole state lives in the shared page pool use ``RadixCache``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from hashlib import blake2b
from typing import Any

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory, raise_all


def prefix_keys(tokens: Sequence[int], ends: Iterable[int], tags: Any = None, scope: bytes = b"") -> dict[int, bytes]:
    """The name of each beginning ``tokens[:end]``. ``tags`` holds one content tag per token, 0 for text.

    States that cannot stand in for each other need a different ``scope``.
    """
    rows = np.zeros((len(tokens), 2), "<u8")
    rows[:, 0] = np.asarray(tokens, np.int64)
    if tags is not None:
        rows[:, 1] = np.asarray(tags, np.uint64)[:len(tokens)]
    keys, digest, at = {}, blake2b(scope, digest_size=16), 0
    for end in sorted(set(ends)):
        digest.update(rows[at:end].tobytes())
        keys[end], at = digest.digest(), end
    return keys


class StoredPrefix:
    __slots__ = ("key", "tokens", "state", "nbytes", "parent", "names", "turn", "children", "used", "leases")

    def __init__(self, key, tokens, state, nbytes, parent, names=None):
        self.key, self.tokens, self.state, self.nbytes, self.parent = key, tokens, state, nbytes, parent
        self.names = names or {}  # Of the prompt's beginnings, by their length.
        self.turn = True  # A prompt ended near here, or went on from here.
        self.children = self.used = self.leases = 0

    def continues(self, other: StoredPrefix) -> bool:
        return other.tokens < self.tokens and self.names.get(other.tokens) == other.key

    def chain(self) -> list[StoredPrefix]:
        """This entry and those it continues, first chunk first."""
        found, entry = [], self
        while entry is not None:
            found.append(entry)
            entry = entry.parent
        return found[::-1]


class PrefixStore:
    """Entries of one model within ``budget`` bytes.

    The caller serializes the calls. Between them, only ``borrow`` keeps a matched
    entry alive: whoever reads from one has to hold it until the read has ended.

    The store owns a state from its first allocation until ``release`` has returned,
    also one that never becomes an entry. ``release`` tries every part of a state and
    raises at the end. A second call tries the parts that are left.
    """

    def __init__(self, release: Callable[[Any], None], budget: int):
        self._release, self.budget = release, int(budget)
        self._entries: dict[bytes, StoredPrefix] = {}
        self._leaving: list[StoredPrefix] = []  # No longer matched, and not released yet.
        self._clock = self.nbytes = self.hits = self.misses = self.saves = self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[StoredPrefix]:
        return iter(self._entries.values())

    def __contains__(self, key: bytes) -> bool:
        return key in self._entries

    def held(self) -> list[StoredPrefix]:
        """All entries that still have memory, also those that can no longer be matched."""
        return [*self._entries.values(), *self._leaving]

    def _touch(self, entry: StoredPrefix) -> StoredPrefix:
        self._clock += 1
        for link in entry.chain():
            link.used = self._clock
        return entry

    def get(self, key: bytes) -> StoredPrefix | None:
        entry = self._entries.get(key)
        return None if entry is None else self._touch(entry)

    def find(self, tokens: Sequence[int], tags: Any = None, *, limit: int | None = None,
             usable: Callable[[Any], bool] | None = None, scope: bytes = b"") -> StoredPrefix | None:
        """The longest stored beginning of a prompt, shorter than the prompt.

        The last token is always evaluated: its logits choose the first output token.
        """
        limit = len(tokens) - 1 if limit is None else min(limit, len(tokens) - 1)
        keys = prefix_keys(tokens, {e.tokens for e in self if e.tokens <= limit}, tags, scope)
        for key in reversed(keys.values()):
            entry = self._entries.get(key)
            if entry is not None and (usable is None or usable(entry.state)):
                self.hits += 1
                entry.turn = True
                return self._touch(entry)
        self.misses += 1
        return None

    def _room(self, nbytes: int, keep: StoredPrefix | None) -> bool:
        while self.nbytes + nbytes > self.budget:
            if nbytes > self.budget or not self.evict(keep):
                return False
        return True

    def extend(self, entry: StoredPrefix, nbytes: int, attach: Callable[[], bool]) -> bool:
        """Add a missing part without replacing a link that other entries still need."""
        if self._entries.get(entry.key) is not entry or not self._room(nbytes, entry) or not attach():
            return False
        entry.nbytes += nbytes
        self.nbytes += nbytes
        return True

    def add(self, key: bytes, tokens: int, nbytes: int, save: Callable[[], Any], *,
            parent: StoredPrefix | None = None, names: dict[int, bytes] | None = None) -> StoredPrefix | None:
        """Store what ``save()`` returns, or find it already stored.

        ``names`` are those of the prompt's beginnings, for ``evict`` to tell what continues what.

        Returns None when there is no room: ``save`` returned None, or only ``parent``,
        borrowed entries and those that others continue are left to evict. Also when
        ``parent`` was dropped meanwhile, because nothing can be restored without it.
        """
        entry = self._entries.get(key)
        if entry is None:
            if parent is not None and self._entries.get(parent.key) is not parent:
                return None
            if not self._room(nbytes, parent):
                return None
            state = save()
            if state is None:
                return None
            entry = self._entries[key] = StoredPrefix(key, tokens, state, nbytes, parent, names)
            self.nbytes += nbytes
            self.saves += 1
            if parent is not None:
                parent.children += 1
        return self._touch(entry)

    @contextmanager
    def borrow(self, entry: StoredPrefix | None) -> Iterator[None]:
        """Keep ``entry`` and those it continues alive. What is dropped meanwhile is released at the end."""
        links = [] if entry is None else entry.chain()
        for link in links:
            link.leases += 1
        try:
            yield
        finally:
            for link in links:
                link.leases -= 1
            self._leave([link for link in links if link in self._leaving])

    def evict(self, keep: StoredPrefix | None = None, helps: Callable[[Any], int] | None = None) -> bool:
        """Drop the entry that is worth least, of those that no other needs and nobody borrows.

        ``eviction_order`` says which. If something is short, only the states that ``helps``
        rates highest are considered. One that it rates 0 stays, because dropping it is for nothing.
        """
        whole = [e for e in self if not e.children]
        ends = sorted((e for e in whole if not e.leases and e is not keep), key=lambda e: e.used)
        if helps is not None:
            rated = [helps(e.state) for e in ends]
            ends = [e for e, rating in zip(ends, rated, strict=True) if rating == max(rated) > 0]
        if not ends:
            return False
        self.remove(ends[eviction_order(ends, [e for e in whole if e.turn], StoredPrefix.continues)[0]])
        self.evictions += 1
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
        """Release everything, also what an earlier failure left over. A borrowed entry goes when it is returned."""
        entries, self._entries = [*self._leaving, *self._entries.values()], {}
        self._leave(entries)

    def save_copy(self, runtime: Any, nbytes: int, copy: Callable[[int], None]) -> int | None:
        """A new device block filled by ``copy(block)``, for ``add``. ``release`` has to take such a block.

        None without memory: generation needs it more than a later prompt.
        """
        try:
            block = runtime.malloc(nbytes)
        except Exception as error:
            if not is_out_of_memory(error):
                raise
            return None
        try:
            copy(block)
        except BaseException:
            self.discard(block, nbytes)
            raise
        return block

    def discard(self, state: Any, nbytes: int) -> None:
        """Release a state that did not become an entry."""
        self.nbytes += nbytes
        self._leave([StoredPrefix(b"", 0, state, nbytes, None)])

    def _leave(self, entries: list[StoredPrefix]) -> None:
        """Release each entry nobody borrows. One that fails still counts in ``nbytes`` and is tried again by ``clear``.

        Not after a device fault, though. Whether the memory is free is unknown then, and by the next try its
        address may belong to somebody else. It counts until the process ends.
        """
        self._leaving += [entry for entry in entries if entry not in self._leaving]
        failed = []
        for entry in entries:
            if entry.leases:
                continue
            self._leaving.remove(entry)
            try:
                self._release(entry.state)
            except Exception as error:
                failed.append(error)
                if not is_device_fault(error):
                    self._leaving.append(entry)
            else:
                self.nbytes -= entry.nbytes
        raise_all(failed)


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


def _continues(longer: Sequence[int], prefix: Sequence[int]) -> bool:
    n = len(prefix)
    # Its last token tells most prompts apart, which saves the long comparison.
    return n < len(longer) and longer[n - 1] == prefix[-1] and longer[:n] == prefix


def eviction_order(prefixes: Sequence[Any], turns: Sequence[Any],
                   continues: Callable[[Any, Any], bool] = _continues) -> list[int]:
    """Which complete states to give up first, as positions in ``prefixes``.

    ``prefixes`` go from least to most recently used, and ``turns`` are those that
    end where a prompt did. Both are token sequences, or anything else that
    ``continues(longer, prefix)`` can compare. An earlier turn of a single conversation
    goes before any conversation's latest one. Otherwise agents that take turns would
    each evict the one that is next. A beginning that several conversations share is
    worth as much as a latest turn.
    """
    latest = [turn for turn in turns if not any(continues(other, turn) for other in turns)]
    return sorted(range(len(prefixes)), key=lambda i: sum(continues(turn, prefixes[i]) for turn in latest) != 1)


def prefix_cache_diagnostics(*, mode: str, prompt_tokens: int, reused_tokens: int, source_kind: str,
                             lookup: bool | None = None) -> dict[str, Any]:
    """The ``prefix_cache`` block of a request. The server's ``cached_tokens`` count comes from it."""
    reused = int(reused_tokens)
    return {"mode": mode, "lookup": mode != "off" if lookup is None else lookup, "matched_tokens": reused,
            "reused_tokens": reused, "prefilled_tokens": int(prompt_tokens) - reused, "source_kind": source_kind}
