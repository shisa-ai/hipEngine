"""Token-id radix prefix cache scaffolding.

This is a host-only model of the prefix-cache contract used by C5.  It indexes
committed token prefixes at complete KV-block boundaries, so partial tail blocks
are never reused until they become complete.  The dynamic pool remains the owner
of block refcounts; this trie records which live request ids keep a prefix entry
valid and removes those refs on cancellation/reclaim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

PREFIX_CACHE_CHOICES = ("off", "radix")
# Prefix reuse is on by default for both entry points: it measured -18.6% wall
# and +22.9% output rate on the served multi-turn lanes. Set
# HIPENGINE_PREFIX_CACHE=off (or --prefix-cache off) to disable it; see
# benchmarks/README.md for the bit-exactness bound that comes with it. The
# gfx1100 numerical gate is still open and tracked in docs/REFACTOR.md.
PREFIX_CACHE_DEFAULT = "radix"


def resolve_prefix_cache_mode(value: str | None) -> str:
    """Normalize a user-facing prefix-cache mode."""

    mode = (
        PREFIX_CACHE_DEFAULT
        if value is None or value == ""
        else str(value).strip().lower()
    )
    if mode not in PREFIX_CACHE_CHOICES:
        raise ValueError(f"prefix cache must be one of {PREFIX_CACHE_CHOICES!r}")
    return mode


@dataclass(frozen=True, slots=True)
class PrefixCacheMatch:
    """Best block-aligned prefix-cache match for a token row."""

    matched_tokens: tuple[int, ...]
    block_ids: tuple[int, ...]
    remaining_tokens: tuple[int, ...]

    @property
    def hit(self) -> bool:
        return bool(self.block_ids)

    @property
    def matched_token_count(self) -> int:
        return len(self.matched_tokens)

    @property
    def matched_block_count(self) -> int:
        return len(self.block_ids)


@dataclass(frozen=True, slots=True)
class PrefixCacheInsert:
    """Summary of one request insertion into the prefix cache."""

    request_id: int
    cached_tokens: int
    cached_blocks: int


@dataclass(frozen=True, slots=True)
class PrefixCacheCancel:
    """Summary of removing one request's prefix-cache ownership."""

    request_id: int
    removed_entries: int
    removed_blocks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PrefixCacheEntryState:
    """Pointer-independent state attached to one live radix prefix node."""

    matched_tokens: tuple[int, ...]
    block_ids: tuple[int, ...]
    owner_request_ids: tuple[int, ...]
    cache_owned: bool
    eviction_state: str

    @property
    def refcount(self) -> int:
        return len(self.owner_request_ids)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "matched_tokens": list(self.matched_tokens),
            "block_ids": list(self.block_ids),
            "owner_request_ids": list(self.owner_request_ids),
            "refcount": self.refcount,
            "cache_owned": self.cache_owned,
            "eviction_state": self.eviction_state,
        }


@dataclass(frozen=True, slots=True)
class PrefixCacheStats:
    """Small stats payload for diagnostics and metrics."""

    entries: int
    live_requests: int
    hits: int
    misses: int
    partial_block_misses: int

    def to_json_dict(self) -> dict[str, int]:
        return {
            "entries": self.entries,
            "live_requests": self.live_requests,
            "hits": self.hits,
            "misses": self.misses,
            "partial_block_misses": self.partial_block_misses,
        }


@dataclass(slots=True)
class _RadixNode:
    parent: "_RadixNode | None" = None
    token: int = -1
    children: dict[int, "_RadixNode"] = field(default_factory=dict)
    block_ids: tuple[int, ...] = ()
    owner_request_ids: set[int] = field(default_factory=set)
    cache_owned: bool = False
    eviction_state: str = "resident"

    @property
    def live(self) -> bool:
        return bool(self.block_ids) and (bool(self.owner_request_ids) or self.cache_owned)

    def child(self, token: int) -> "_RadixNode":
        node = self.children.get(token)
        if node is None:
            node = self.children[token] = _RadixNode(parent=self, token=token)
        return node

    def prune(self) -> None:
        """Drop this node and its ancestors up to the first one still in use."""

        node = self
        while node.parent is not None and not node.live and not node.children:
            if node.parent.children.get(node.token) is node:
                del node.parent.children[node.token]
            node = node.parent


class RadixCache:
    """Block-aligned token-id trie for prefix sharing.

    ``insert`` records prefix nodes only at full ``block_size`` token
    boundaries.  ``match`` returns the deepest live block-aligned prefix.  A
    request owns every node it inserted; ``cancel`` removes that ownership so a
    cancelled request no longer keeps prefix blocks reusable.
    """

    def __init__(self, *, block_size: int, mode: str = "radix") -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        resolved = resolve_prefix_cache_mode(mode)
        if resolved != "radix":
            raise ValueError("RadixCache requires mode='radix'")
        self.block_size = int(block_size)
        self.mode = resolved
        self._root = _RadixNode()
        self._request_nodes: dict[int, tuple[_RadixNode, ...]] = {}
        self._hits = 0
        self._misses = 0
        self._partial_block_misses = 0

    @property
    def stats(self) -> PrefixCacheStats:
        return PrefixCacheStats(
            entries=self._entry_count(self._root),
            live_requests=len(self._request_nodes),
            hits=self._hits,
            misses=self._misses,
            partial_block_misses=self._partial_block_misses,
        )

    def insert(
        self,
        request_id: int,
        tokens: Iterable[int],
        block_ids: Sequence[int],
    ) -> PrefixCacheInsert:
        """Index one request's complete-block token prefixes."""

        rid = int(request_id)
        if rid in self._request_nodes:
            raise ValueError(f"request_id {rid} is already indexed")
        token_tuple = tuple(int(token) for token in tokens)
        block_tuple = tuple(int(block_id) for block_id in block_ids)
        if any(token < 0 for token in token_tuple):
            raise ValueError("tokens must be non-negative")
        if any(block_id < 0 for block_id in block_tuple):
            raise ValueError("block ids must be non-negative")
        complete_blocks = min(len(token_tuple) // self.block_size, len(block_tuple))
        if complete_blocks <= 0:
            self._request_nodes[rid] = ()
            return PrefixCacheInsert(request_id=rid, cached_tokens=0, cached_blocks=0)
        full_token_count = complete_blocks * self.block_size
        # Look for a conflict first: a refused request must not own a part of its path.
        known: _RadixNode | None = self._root
        for token in token_tuple[:full_token_count]:
            known = known.children.get(token)
            if known is None:
                break
            if known.live and known.block_ids != block_tuple[: len(known.block_ids)]:
                raise ValueError("live prefix cache entry has conflicting block ids")
        node = self._root
        owned_nodes: list[_RadixNode] = []
        for depth, token in enumerate(token_tuple[:full_token_count], start=1):
            node = node.child(token)
            if depth % self.block_size != 0:
                continue
            block_count = depth // self.block_size
            prefix_blocks = block_tuple[:block_count]
            if not node.owner_request_ids and not node.cache_owned:
                node.eviction_state = "resident"
            node.block_ids = prefix_blocks
            node.owner_request_ids.add(rid)
            owned_nodes.append(node)
        self._request_nodes[rid] = tuple(owned_nodes)
        return PrefixCacheInsert(
            request_id=rid,
            cached_tokens=full_token_count,
            cached_blocks=complete_blocks,
        )

    def match(self, tokens: Iterable[int]) -> PrefixCacheMatch:
        """Return the deepest live block-aligned cached prefix."""

        token_tuple = tuple(int(token) for token in tokens)
        if any(token < 0 for token in token_tuple):
            raise ValueError("tokens must be non-negative")
        node = self._root
        best_depth = 0
        best_blocks: tuple[int, ...] = ()
        traversed = 0
        for token in token_tuple:
            child = node.children.get(token)
            if child is None:
                break
            node = child
            traversed += 1
            if node.live:
                best_depth = traversed
                best_blocks = node.block_ids
        if best_blocks:
            self._hits += 1
        else:
            self._misses += 1
            if traversed and traversed < self.block_size:
                self._partial_block_misses += 1
        return PrefixCacheMatch(
            matched_tokens=token_tuple[:best_depth],
            block_ids=best_blocks,
            remaining_tokens=token_tuple[best_depth:],
        )

    def cancel(self, request_id: int) -> PrefixCacheCancel:
        """Remove a request's ownership from all prefix entries."""

        rid = int(request_id)
        nodes = self._request_nodes.pop(rid, ())
        removed_blocks: list[int] = []
        removed_entries = 0
        for node in nodes:
            if rid not in node.owner_request_ids:
                continue
            node.owner_request_ids.remove(rid)
            removed_entries += 1
            if not node.owner_request_ids and not node.cache_owned:
                removed_blocks.extend(node.block_ids)
                node.block_ids = ()
                node.eviction_state = "empty"
        # They all lie on one path, so where the climb from the deepest stops,
        # every node above still has a child.
        if nodes:
            nodes[-1].prune()
        return PrefixCacheCancel(
            request_id=rid,
            removed_entries=removed_entries,
            removed_blocks=tuple(removed_blocks),
        )

    def retain_entry(
        self,
        tokens: Iterable[int],
        block_ids: Sequence[int],
    ) -> PrefixCacheEntryState:
        """Give the cache durable ownership of one exact block boundary."""

        token_tuple = tuple(int(token) for token in tokens)
        block_tuple = tuple(int(block_id) for block_id in block_ids)
        if not token_tuple or len(token_tuple) % self.block_size != 0:
            raise ValueError("retained prefix tokens must end at a complete block boundary")
        if len(block_tuple) != len(token_tuple) // self.block_size:
            raise ValueError("retained prefix block ids must cover the exact token boundary")
        if any(block_id < 0 for block_id in block_tuple):
            raise ValueError("block ids must be non-negative")
        node = self._node_for_tokens(token_tuple)
        if node is None or not node.live:
            raise KeyError("no live prefix cache entry for tokens")
        if node.block_ids != block_tuple:
            raise ValueError("live prefix cache entry has conflicting block ids")
        node.cache_owned = True
        node.eviction_state = "resident"
        return _entry_state_from_node(token_tuple, node)

    def evict_entry(self, tokens: Iterable[int]) -> PrefixCacheEntryState:
        """Drop durable cache ownership while preserving live request owners."""

        token_tuple = tuple(int(token) for token in tokens)
        node = self._node_for_tokens(token_tuple)
        if node is None or not node.cache_owned:
            raise KeyError("no cache-owned prefix entry for tokens")
        node.cache_owned = False
        node.eviction_state = "resident" if node.owner_request_ids else "empty"
        if not node.owner_request_ids:
            node.block_ids = ()
        node.prune()
        return _entry_state_from_node(token_tuple, node)

    def split_entry(
        self,
        tokens: Iterable[int],
        keep_tokens: Iterable[int],
        keep_block_ids: Sequence[int],
    ) -> PrefixCacheEntryState:
        """Move a cache-owned entry boundary to a page-aligned prefix.

        The tail entry loses cache ownership; the kept prefix node becomes the
        cache-owned entry (or keeps its existing compatible ownership when a
        shorter nested snapshot already covers the prefix).
        """

        token_tuple = tuple(int(token) for token in tokens)
        keep_tuple = tuple(int(token) for token in keep_tokens)
        block_tuple = tuple(int(block_id) for block_id in keep_block_ids)
        if (
            not token_tuple
            or len(token_tuple) % self.block_size != 0
            or not keep_tuple
            or len(keep_tuple) % self.block_size != 0
            or len(keep_tuple) >= len(token_tuple)
            or token_tuple[: len(keep_tuple)] != keep_tuple
        ):
            raise ValueError("split prefix must be a non-empty page-aligned strict prefix")
        if len(block_tuple) != len(keep_tuple) // self.block_size:
            raise ValueError("split prefix block ids must cover the exact token boundary")
        if any(block_id < 0 for block_id in block_tuple):
            raise ValueError("block ids must be non-negative")
        node = self._node_for_tokens(token_tuple)
        if node is None or not node.cache_owned:
            raise KeyError("no cache-owned prefix entry for tokens")
        if node.block_ids[: len(block_tuple)] != block_tuple:
            raise ValueError("live prefix cache entry has conflicting block ids")
        prefix_node = self._root
        for token in keep_tuple:
            prefix_node = prefix_node.child(token)
        if prefix_node.live and prefix_node.block_ids != block_tuple:
            raise ValueError("live prefix cache entry has conflicting block ids")
        node.cache_owned = False
        node.eviction_state = "resident" if node.owner_request_ids else "empty"
        if not node.owner_request_ids:
            node.block_ids = ()
        if not prefix_node.block_ids:
            prefix_node.block_ids = block_tuple
        prefix_node.cache_owned = True
        prefix_node.eviction_state = "resident"
        node.prune()
        return _entry_state_from_node(keep_tuple, prefix_node)

    def entry_state(self, tokens: Iterable[int]) -> PrefixCacheEntryState:
        """Return pointer-independent state for an exact live prefix entry."""

        token_tuple = tuple(int(token) for token in tokens)
        node = self._node_for_tokens(token_tuple)
        if node is None or not node.live:
            raise KeyError("no live prefix cache entry for tokens")
        return _entry_state_from_node(token_tuple, node)

    def mark_entry_eviction_state(self, tokens: Iterable[int], eviction_state: str) -> PrefixCacheEntryState:
        """Update tier/eviction state on a radix node without rewriting block ids."""

        state = str(eviction_state)
        if not state:
            raise ValueError("eviction_state must be a non-empty string")
        token_tuple = tuple(int(token) for token in tokens)
        node = self._node_for_tokens(token_tuple)
        if node is None or not node.live:
            raise KeyError("no live prefix cache entry for tokens")
        node.eviction_state = state
        return _entry_state_from_node(token_tuple, node)

    def entry_states(self) -> tuple[PrefixCacheEntryState, ...]:
        """Return all live prefix entries without exposing block pointers."""

        states: list[PrefixCacheEntryState] = []
        path: list[int] = []
        if self._root.live:
            states.append(_entry_state_from_node((), self._root))
        stack = [iter(sorted(self._root.children.items()))]
        while stack:
            try:
                token, node = next(stack[-1])
            except StopIteration:
                stack.pop()
                if path:
                    path.pop()
                continue
            path.append(token)
            if node.live:
                states.append(_entry_state_from_node(tuple(path), node))
            stack.append(iter(sorted(node.children.items())))
        return tuple(states)

    def _node_for_tokens(self, tokens: tuple[int, ...]) -> _RadixNode | None:
        if any(token < 0 for token in tokens):
            raise ValueError("tokens must be non-negative")
        node = self._root
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                return None
            node = child
        return node

    def _entry_count(self, node: _RadixNode) -> int:
        count = 0
        stack = [node]
        while stack:
            current = stack.pop()
            if current.live:
                count += 1
            stack.extend(current.children.values())
        return count


def _entry_state_from_node(tokens: tuple[int, ...], node: _RadixNode) -> PrefixCacheEntryState:
    return PrefixCacheEntryState(
        matched_tokens=tokens,
        block_ids=node.block_ids,
        owner_request_ids=tuple(sorted(node.owner_request_ids)),
        cache_owned=bool(node.cache_owned),
        eviction_state=node.eviction_state,
    )


__all__ = [
    "PREFIX_CACHE_CHOICES",
    "PrefixCacheCancel",
    "PrefixCacheEntryState",
    "PrefixCacheInsert",
    "PrefixCacheMatch",
    "PrefixCacheStats",
    "RadixCache",
    "resolve_prefix_cache_mode",
]
