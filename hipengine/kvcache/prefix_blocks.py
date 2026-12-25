"""Reusable prompt prefixes for sessions that prefill in fixed-size chunks.

A block holds what one full prefill chunk adds to a session. Blocks form a tree
keyed by the chunk's content, so prompts share the blocks of their common
beginning. A restored session continues at a chunk boundary with the state a
cold session has there, and the remaining chunks are the calls the cold prompt
would make.

The cache knows nothing about a model's layout. A session provides:

* ``prefix_block_bytes``: size of one chunk's state, or 0 when it cannot be restored;
* ``save_prefix(block)``: copy the full chunk that ends at the cursor into ``block``;
* ``load_prefix(blocks, tokens)``: start a fresh session after ``tokens``.

Both copies must be complete when the call returns. State that describes one
position only, such as a recurrent matrix, fits as part of the block that ends
there. Models whose KV lives in the shared page pool use ``RadixCache`` instead.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Any


class _Block:
    __slots__ = ("parent", "key", "ptr", "children", "used")

    def __init__(self, parent, key, ptr):
        self.parent, self.key, self.ptr = parent, key, ptr
        self.children: dict[Hashable, _Block] = {}
        self.used = 0


class PrefixBlockCache:
    """Blocks owned by one weight set. The caller serializes access."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._root = _Block(None, None, 0)
        self._blocks: set[_Block] = set()
        self._clock = 0

    def __len__(self):
        return len(self._blocks)

    def _touch(self, block):
        self._clock += 1
        block.used = self._clock

    def match(self, keys: Iterable[Hashable]) -> list[_Block]:
        """The longest stored run of ``keys`` from the start of a prompt."""
        found, node = [], self._root
        for key in keys:
            node = node.children.get(key)
            if node is None:
                break
            self._touch(node)
            found.append(node)
        return found

    def store(self, parent: _Block | None, key: Hashable, session, limit: int) -> _Block | None:
        """Keep the chunk ``session`` just evaluated after ``parent``; None when there is no room."""
        parent = parent or self._root
        block = parent.children.get(key)
        if block is None:
            while len(self._blocks) >= limit:
                if not self._evict(parent):
                    return None
            try:
                ptr = self.runtime.malloc(session.prefix_block_bytes)
            except (MemoryError, RuntimeError):
                return None  # Generation needs the memory more than a later prompt does.
            try:
                session.save_prefix(ptr)
            except BaseException:
                self.runtime.free(ptr)
                raise
            block = parent.children[key] = _Block(parent, key, ptr)
            self._blocks.add(block)
        self._touch(block)
        return block

    def prefill(self, session, tokens: Sequence[int], rows: int, *, limit: int,
                run: Callable[[int, Callable[[int], None]], Any],
                chunk_key: Callable[[int], Hashable] | None = None) -> tuple[Any, int]:
        """Prefill ``tokens`` from the longest stored prefix. Returns ``run``'s result and the tokens skipped.

        ``run(start, done)`` evaluates the tokens from ``start`` in chunks of
        ``rows`` and calls ``done(end)`` after each. ``chunk_key(first)`` names
        what a chunk depends on beyond its tokens, such as image content.
        """
        keys = [(tuple(tokens[at:at + rows]), None if chunk_key is None else chunk_key(at))
                for at in range(0, len(tokens) - rows + 1, rows)]
        # The last token is always evaluated: its logits choose the first output token.
        blocks = self.match(keys[:(len(tokens) - 1) // rows])
        start = len(blocks) * rows
        if blocks:
            session.load_prefix([block.ptr for block in blocks], tokens[:start])
        tail, storing = blocks[-1] if blocks else None, True

        def done(end):
            nonlocal tail, storing
            if storing and end % rows == 0:
                tail = self.store(tail, keys[end // rows - 1], session, limit)
                storing = tail is not None

        return run(start, done), start

    def _evict(self, keep) -> bool:
        """Free the least recently used block nothing continues from."""
        leaves = [b for b in self._blocks if not b.children and b is not keep]
        if not leaves:
            return False
        block = min(leaves, key=lambda b: b.used)
        del block.parent.children[block.key]
        self._blocks.remove(block)
        self.runtime.free(block.ptr)
        return True

    def clear(self):
        blocks, self._blocks = self._blocks, set()
        self._root.children.clear()
        for block in blocks:
            self.runtime.free(block.ptr)
