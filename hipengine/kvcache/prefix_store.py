"""Stored prompt prefixes: lookup by content, eviction within a memory budget, reporting.

An entry is the state of a model after the first ``tokens`` tokens of some
prompt. The store never looks inside that state. Each model keeps it in the
form that suits its architecture:

* Copied KV. An entry only holds the rows that its ``parent`` lacks, so the parent
  cannot leave first. If it has more than rows, for instance a recurrent state, it can
  give that up: then it is ``bare``, no longer matched, and goes with the last entry
  that continues it.
* A recurrent state together with references to shared KV pages. One entry is
  complete, so it has no parent.

What leaves the device can stay on the host, if the owner of the store gives it a way there.

``prompt_parts.py`` has these forms, and ``prompt_reuse.py`` decides what to do with them.

Prefixes are named by a digest of their token ids and image tags, so prompts
share the entries of their common beginning and different images never match.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from hashlib import blake2b
from typing import Any

import numpy as np

from hipengine.core.failure import is_device_fault, is_out_of_memory, raise_all


PREFIX_CACHE_CHOICES = ("off", "radix")
PREFIX_CACHE_DEFAULT = "radix"  # HIPENGINE_PREFIX_CACHE=off or --prefix-cache off turns it off.


def resolve_prefix_cache_mode(value: str | None) -> str:
    """The mode that ``value`` names, and the default without one."""

    mode = str(value or PREFIX_CACHE_DEFAULT).strip().lower()
    if mode not in PREFIX_CACHE_CHOICES:
        raise ValueError(f"prefix cache must be one of {PREFIX_CACHE_CHOICES!r}")
    return mode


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
    __slots__ = ("key", "tokens", "state", "nbytes", "parent", "names", "turn", "children", "used", "leases",
                 "hosted", "bare", "ids", "whole")

    def __init__(self, key, tokens, state, nbytes, parent, names=None):
        self.key, self.tokens, self.state, self.nbytes, self.parent = key, tokens, state, nbytes, parent
        self.names = names or {}  # Of the prompt's beginnings, by their length.
        self.turn = True  # A prompt ended near here, or went on from here.
        self.children = self.used = self.leases = 0
        self.hosted, self.bare = 0, False  # Its memory on the host, and whether only what others continue is left.
        self.ids: Any = None  # The token ids and image tags of its prompt, where somebody has to compare them.
        self.whole = True  # That prompt ends exactly here.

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

    ``parts`` knows more about a state: whether it has a ``private`` part, how to ``strip``
    that, its ``nbytes`` on the device and the host, and whether anything is left to
    ``release`` (``unfinished``). Without it a state is one piece, and ``add`` is told its size.
    """

    def __init__(self, release: Callable[[Any], None], budget: int, parts: Any = None):
        self._release, self.budget, self._parts = release, int(budget), parts
        self.to_host: Callable[[Any], None] | None = None  # Moves a state there, or raises MemoryError.
        self.host_budget = self.hosted = self.moves = 0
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

    def peek(self, key: bytes | None) -> StoredPrefix | None:
        return self._entries.get(key)

    def get(self, key: bytes) -> StoredPrefix | None:
        entry = self._entries.get(key)
        return None if entry is None else self._touch(entry)

    def names(self, tokens: Sequence[int], tags: Any = None, scope: bytes = b"") -> dict[int, bytes]:
        """The names of all beginnings of a prompt that may be stored, also of the whole."""

        return prefix_keys(tokens, {e.tokens for e in self if e.tokens <= len(tokens)}, tags, scope)

    def hit(self, entry: StoredPrefix) -> StoredPrefix:
        self.hits += 1
        entry.turn = True
        return self._touch(entry)

    def find(self, tokens: Sequence[int], tags: Any = None, *, limit: int | None = None,
             usable: Callable[[StoredPrefix], bool] | None = None, scope: bytes = b"",
             names: dict[int, bytes] | None = None) -> StoredPrefix | None:
        """The longest stored beginning of a prompt, shorter than the prompt.

        The last token is always evaluated: its logits choose the first output token.
        """
        entry = self.longest(tokens, tags, scope, limit=limit, usable=usable, names=names)
        if entry is not None:
            return self.hit(entry)
        self.misses += 1
        return None

    def longest(self, tokens: Sequence[int], tags: Any = None, scope: bytes = b"", *, limit: int | None = None,
                usable: Callable[[StoredPrefix], bool] | None = None,
                names: dict[int, bytes] | None = None) -> StoredPrefix | None:
        """What ``find`` would find, without using it."""

        limit = len(tokens) - 1 if limit is None else min(limit, len(tokens) - 1)
        for end, key in reversed((self.names(tokens, tags, scope) if names is None else names).items()):
            entry = self._entries.get(key)
            if end <= limit and entry is not None and not entry.bare and (usable is None or usable(entry)):
                return entry
        return None

    def _room(self, nbytes: int) -> bool:
        while self.nbytes + nbytes > self.budget:
            if nbytes > self.budget or not self.evict():
                return False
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
            with self.hold(*(() if parent is None else (parent,))):
                state = save() if self._room(nbytes) else None
                if state is None:
                    return None
                entry = self._entries[key] = StoredPrefix(key, tokens, state, 0, parent, names)
                self._count(entry, nbytes)
                self.saves += 1
                if parent is not None:
                    parent.children += 1
        return self._touch(entry)

    def extend(self, entry: StoredPrefix, nbytes: int, save: Callable[[], bool]) -> bool:
        """Store more of the same position with ``entry``. False if there is no room, or ``save()`` says so."""
        if self._entries.get(entry.key) is not entry:
            return False
        with self.hold(entry):
            more = 0
            try:
                if not self._room(nbytes) or not save():
                    return False
                more = nbytes
            finally:
                self._count(entry, entry.nbytes + more)  # Also what a failed ``save`` could not give back.
            if entry.bare:
                entry.bare = not self._parts.private(entry.state)
            return True

    @contextmanager
    def hold(self, *entries: StoredPrefix) -> Iterator[None]:
        """Keep ``entries`` as they are, whatever makes room meanwhile.

        This is the only thing that does. At the end goes what was dropped in the meantime, and
        what was only there for others that have left.
        """
        for entry in entries:
            entry.leases += 1
        try:
            yield
        finally:
            for entry in entries:
                entry.leases -= 1
            gone = [entry for entry in entries if entry in self._leaving]
            for entry in reversed(entries):
                if self._entries.get(entry.key) is entry and self._unneeded(entry):
                    gone += self._detach(entry)
            self._leave(gone)

    def borrow(self, entry: StoredPrefix | None) -> Any:
        """``hold`` an entry and all that it continues, to read from them."""

        return self.hold(*(() if entry is None else entry.chain()))

    def evict(self, helps: Callable[[Any], int] | None = None) -> bool:
        """Drop the entry that is worth least, of those that no other needs and nobody borrows.

        ``eviction_order`` says which. If something is short, only the states that ``helps``
        rates highest are considered. One that it rates 0 stays, because dropping it is for nothing.
        With room on the host, its memory moves there, and it can still be matched.
        """
        entry = self._least(helps, lambda e: e.nbytes or not e.hosted)
        if entry is None:
            return False
        if self._move(entry):
            self.moves += 1
        else:
            self._drop(entry)
        return True

    def _drop(self, entry: StoredPrefix) -> None:
        self.evictions += 1
        if not entry.children:
            return self.remove(entry)
        entry.bare, entry.turn = True, False
        try:
            self._parts.strip(entry.state)
        finally:
            self._count(entry, entry.nbytes)

    def _count(self, entry: StoredPrefix, nbytes: int) -> None:
        """Record the memory of ``entry``: what its parts have, or ``nbytes`` if it is one piece."""
        device, hosted = (nbytes, 0) if self._parts is None else self._parts.nbytes(entry.state)
        self.nbytes += device - entry.nbytes
        self.hosted += hosted - entry.hosted
        entry.nbytes, entry.hosted = device, hosted

    def _move(self, entry: StoredPrefix) -> bool:
        """Move ``entry`` to the host. What is worth least there makes room. False if that did not empty the device."""
        if self.to_host is None or not entry.nbytes or entry.nbytes + entry.hosted > self.host_budget:
            return False
        with self.hold(entry):
            while True:
                try:
                    self.to_host(entry.state)
                    moved = True
                except Exception as error:
                    if not is_out_of_memory(error):
                        raise
                    moved = False
                finally:
                    self._count(entry, entry.nbytes)
                if moved:
                    return not entry.nbytes  # After a fault, some memory may never be free again.
                least = self._least(None, lambda e: e.hosted)
                if least is None:
                    return False
                self._drop(least)

    def _least(self, helps: Callable[[Any], int] | None, among: Callable[[StoredPrefix], Any]) -> StoredPrefix | None:
        whole = [e for e in self if not e.children or self._parts is not None and self._parts.private(e.state)]
        ends = sorted((e for e in whole if among(e) and not e.leases), key=lambda e: e.used)
        if helps is not None:
            rated = [helps(e.state) for e in ends]
            ends = [e for e, rating in zip(ends, rated, strict=True) if rating == max(rated) > 0]
        if not ends:
            return None
        return ends[eviction_order(ends, [e for e in whole if e.turn], StoredPrefix.continues)[0]]

    def trim(self, nbytes: int) -> None:
        """Evict until the entries hold at most ``nbytes``."""
        while self.nbytes > nbytes and self.evict():
            pass

    def remove(self, entry: StoredPrefix) -> None:
        if entry.children:
            raise ValueError("another stored prefix continues this one")
        self._leave(self._detach(entry))

    @staticmethod
    def _unneeded(entry: StoredPrefix) -> bool:
        return entry.bare and not entry.children and not entry.leases

    def _detach(self, entry: StoredPrefix) -> list[StoredPrefix]:
        """Take ``entry`` out, and those before it that were only there for it."""
        gone = []
        while True:
            del self._entries[entry.key]
            gone.append(entry)
            entry = entry.parent
            if entry is None:
                return gone
            entry.children -= 1
            if self._entries.get(entry.key) is not entry or not self._unneeded(entry):
                return gone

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
            self.discard(block, nbytes=nbytes)
            raise
        return block

    def discard(self, *states: Any, nbytes: int = 0) -> None:
        """Release states that did not become entries. ``nbytes`` is the size of each, where ``parts`` cannot tell."""
        entries = [StoredPrefix(b"", 0, state, 0, None) for state in states]
        for entry in entries:
            self._count(entry, nbytes)
        self._leave(entries)

    def _leave(self, entries: list[StoredPrefix]) -> None:
        """Release each entry nobody borrows. One that fails still counts in ``nbytes`` and is tried again by ``clear``.

        Not after a device fault, though. Whether the memory is free is unknown then, and by the next try its
        address may belong to somebody else. It counts until the process ends. The other parts of the same state
        are still tried again.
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
                if not is_device_fault(error) if self._parts is None else self._parts.unfinished(entry.state):
                    self._leaving.append(entry)
                self._count(entry, entry.nbytes)
            else:
                self._count(entry, 0)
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
