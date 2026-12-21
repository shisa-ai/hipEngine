"""Bounded per-piece token-id LRU for tokenizer prompt encoding.

Chat prompts repeat large template/system/earlier-turn pieces across turns.
Caching exact piece text avoids re-encoding those pieces while preserving the
tokenizer's exact ids: a miss just calls the underlying encoder, and callers
must only split at tokenizer-safe added-token boundaries.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Sequence
from threading import RLock


_DEFAULT_MAX_BYTES = 256 * 1024 * 1024


class PieceTokenCache:
    """Thread-safe bounded LRU keyed by exact piece text.

    Size counts UTF-8 text bytes plus four bytes per token id. No single entry
    may exceed one eighth of the bound, so one huge piece cannot flush the
    cache. Values are stored as ``array('I')`` to keep memory proportional to
    the id count.
    """

    def __init__(self, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        limit = int(max_bytes)
        if limit <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = limit
        self.max_entry_bytes = max(1, limit // 8)
        self._entries: OrderedDict[str, array] = OrderedDict()
        self._sizes: dict[str, int] = {}
        self._total_bytes = 0
        self._lock = RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._sizes.clear()
            self._total_bytes = 0

    def get(self, text: str) -> array | None:
        with self._lock:
            value = self._entries.get(text)
            if value is None:
                self.misses += 1
                return None
            self._entries.move_to_end(text)
            self.hits += 1
            return value

    def put(self, text: str, token_ids: Sequence[int]) -> None:
        text_bytes = len(text.encode("utf-8"))
        value = array("I", (int(token_id) for token_id in token_ids))
        size = text_bytes + value.itemsize * len(value)
        if size > self.max_entry_bytes:
            return
        with self._lock:
            previous = self._sizes.pop(text, None)
            if previous is not None:
                self._entries.pop(text, None)
                self._total_bytes -= previous
            while self._entries and self._total_bytes + size > self.max_bytes:
                _, old = self._entries.popitem(last=False)
                self._total_bytes -= self._sizes.pop(_, 0)
                self.evictions += 1
            self._entries[text] = value
            self._sizes[text] = size
            self._total_bytes += size
