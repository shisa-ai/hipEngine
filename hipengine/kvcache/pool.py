"""Chunked KV pool bookkeeping for continuous-batching admission.

``ChunkedKVPool`` is the deterministic host model used by scheduler tests.
``DeviceChunkedKVPool`` applies the same append-only identity and idle-tail
shrink contract to callback-owned runtime allocations without importing a
backend into policy code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class KVPoolAllocation:
    """Allocated fixed-page KV block ids."""

    block_ids: tuple[int, ...]
    pointers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class KVPoolSharedAdmission:
    """Admission result containing shared-prefix and private suffix blocks."""

    block_ids: tuple[int, ...]
    pointers: tuple[int, ...]
    reused_block_ids: tuple[int, ...]
    allocated_block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class KVPoolCopyOnWriteFork:
    """Copy-on-write fork preserving shared prefix blocks and private suffix."""

    first_divergent_token: int
    block_ids: tuple[int, ...]
    pointers: tuple[int, ...]
    shared_block_ids: tuple[int, ...]
    shared_pointers: tuple[int, ...]
    forked_block_ids: tuple[int, ...]
    forked_pointers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class KVPoolStats:
    """Observable fake KV-pool counters used by scheduler/bench tests."""

    current_pages: int
    current_bytes: int
    high_water_observed_pages: int
    high_water_observed_bytes: int
    free_pages: int
    refcounted_pages: int
    grow_events: int
    grow_failures: int
    shrink_events: int
    prefix_reuse_events: int
    prefix_reused_pages: int
    cow_fork_events: int
    cow_forked_pages: int

    def to_json_dict(self) -> dict[str, int]:
        return {
            "current_pages": self.current_pages,
            "current_bytes": self.current_bytes,
            "high_water_observed_pages": self.high_water_observed_pages,
            "high_water_observed_bytes": self.high_water_observed_bytes,
            "free_pages": self.free_pages,
            "refcounted_pages": self.refcounted_pages,
            "grow_events": self.grow_events,
            "grow_failures": self.grow_failures,
            "shrink_events": self.shrink_events,
            "prefix_reuse_events": self.prefix_reuse_events,
            "prefix_reused_pages": self.prefix_reused_pages,
            "cow_fork_events": self.cow_fork_events,
            "cow_forked_pages": self.cow_forked_pages,
        }


@dataclass(frozen=True, slots=True)
class KVPoolChunk:
    """One append-only chunk of KV page ids."""

    start_block_id: int
    pages: int

    @property
    def block_ids(self) -> range:
        return range(self.start_block_id, self.start_block_id + self.pages)


class ChunkedKVPool:
    """Host-only chunked page allocator with stable block ids.

    Growth appends fresh block ids past the historical high-water id.  Idle
    shrink removes only fully-free tail chunks and never rewrites the pointer of
    a block id that remains in the pool.
    """

    def __init__(
        self,
        *,
        page_bytes: int,
        initial_pages: int,
        low_water_pages: int | None = None,
        high_water_pages: int | None = None,
        chunk_pages: int | None = None,
        idle_grace_seconds: float = 0.0,
        base_pointer: int = 0x10000000,
    ) -> None:
        if page_bytes <= 0:
            raise ValueError("page_bytes must be positive")
        if initial_pages <= 0:
            raise ValueError("initial_pages must be positive")
        if low_water_pages is not None and low_water_pages <= 0:
            raise ValueError("low_water_pages must be positive")
        if high_water_pages is not None and high_water_pages < initial_pages:
            raise ValueError("high_water_pages cannot be below initial_pages")
        if chunk_pages is not None and chunk_pages <= 0:
            raise ValueError("chunk_pages must be positive")
        if idle_grace_seconds < 0:
            raise ValueError("idle_grace_seconds must be non-negative")
        if base_pointer < 0:
            raise ValueError("base_pointer must be non-negative")
        self.page_bytes = int(page_bytes)
        self.low_water_pages = int(low_water_pages if low_water_pages is not None else initial_pages)
        if self.low_water_pages > int(initial_pages):
            raise ValueError("low_water_pages cannot exceed initial_pages")
        self.high_water_pages = None if high_water_pages is None else int(high_water_pages)
        self.chunk_pages = int(chunk_pages if chunk_pages is not None else initial_pages)
        self.idle_grace_seconds = float(idle_grace_seconds)
        self.base_pointer = int(base_pointer)
        self._chunks: list[KVPoolChunk] = []
        self._free_block_ids: set[int] = set()
        self._refcounts: dict[int, int] = {}
        self._known_pointers: dict[int, int] = {}
        self._next_block_id = 0
        self._grow_events = 0
        self._grow_failures = 0
        self._shrink_events = 0
        self._prefix_reuse_events = 0
        self._prefix_reused_pages = 0
        self._cow_fork_events = 0
        self._cow_forked_pages = 0
        self._last_active_seconds = 0.0
        self._high_water_observed_pages = 0
        self._append_chunk(int(initial_pages))

    @property
    def chunks(self) -> tuple[KVPoolChunk, ...]:
        return tuple(self._chunks)

    @property
    def stats(self) -> KVPoolStats:
        free = len(self._free_block_ids)
        refcounted = sum(1 for block_id in self._known_live_block_ids() if self._refcounts.get(block_id, 0) > 0)
        current = self.current_pages
        return KVPoolStats(
            current_pages=current,
            current_bytes=current * self.page_bytes,
            high_water_observed_pages=self._high_water_observed_pages,
            high_water_observed_bytes=self._high_water_observed_pages * self.page_bytes,
            free_pages=free,
            refcounted_pages=refcounted,
            grow_events=self._grow_events,
            grow_failures=self._grow_failures,
            shrink_events=self._shrink_events,
            prefix_reuse_events=self._prefix_reuse_events,
            prefix_reused_pages=self._prefix_reused_pages,
            cow_fork_events=self._cow_fork_events,
            cow_forked_pages=self._cow_forked_pages,
        )

    @property
    def current_pages(self) -> int:
        return sum(chunk.pages for chunk in self._chunks)

    def pointer_for(self, block_id: int) -> int:
        try:
            return self._known_pointers[int(block_id)]
        except KeyError as exc:
            raise KeyError(f"unknown block id {int(block_id)}") from exc

    def refcount(self, block_id: int) -> int:
        return int(self._refcounts.get(int(block_id), 0))

    def allocate(self, pages: int, *, now_seconds: float = 0.0) -> KVPoolAllocation:
        """Allocate fixed pages, growing by chunks when admission needs them."""

        if pages <= 0:
            raise ValueError("pages must be positive")
        self._last_active_seconds = float(now_seconds)
        if len(self._free_block_ids) < int(pages):
            self._grow_for_missing_pages(int(pages) - len(self._free_block_ids))
        if len(self._free_block_ids) < int(pages):
            self._grow_failures += 1
            raise MemoryError("KV pool cannot grow enough pages for admission")
        block_ids = tuple(sorted(self._free_block_ids)[: int(pages)])
        for block_id in block_ids:
            self._free_block_ids.remove(block_id)
            self._refcounts[block_id] = 1
        return KVPoolAllocation(
            block_ids=block_ids,
            pointers=tuple(self.pointer_for(block_id) for block_id in block_ids),
        )

    def incref(self, block_ids: tuple[int, ...] | list[int]) -> None:
        for raw_block_id in block_ids:
            block_id = int(raw_block_id)
            if block_id not in self._known_live_block_ids():
                raise KeyError(f"unknown live block id {block_id}")
            if self._refcounts.get(block_id, 0) <= 0:
                raise ValueError("cannot incref a free block")
            self._refcounts[block_id] += 1

    def admit_with_shared_prefix(
        self,
        prefix_block_ids: tuple[int, ...] | list[int],
        *,
        suffix_pages: int,
        now_seconds: float = 0.0,
    ) -> KVPoolSharedAdmission:
        """Admit a request by sharing prefix pages and allocating suffix pages.

        Prefix pages must already be live.  Their refcounts are incremented
        before the private suffix is allocated; if suffix allocation fails, the
        prefix increments are rolled back so admission is atomic from the fake
        pool's perspective.
        """

        prefix = tuple(int(block_id) for block_id in prefix_block_ids)
        if len(set(prefix)) != len(prefix):
            raise ValueError("shared prefix block ids must be unique")
        if suffix_pages < 0:
            raise ValueError("suffix_pages must be non-negative")
        if not prefix and int(suffix_pages) == 0:
            raise ValueError("admission must reuse or allocate at least one page")
        for block_id in prefix:
            if block_id not in self._known_live_block_ids():
                raise KeyError(f"unknown live block id {block_id}")
            if self._refcounts.get(block_id, 0) <= 0:
                raise ValueError("cannot share a free prefix block")
        self._last_active_seconds = float(now_seconds)
        if prefix:
            self.incref(prefix)
            self._prefix_reuse_events += 1
            self._prefix_reused_pages += len(prefix)
        suffix = KVPoolAllocation(block_ids=(), pointers=())
        try:
            if int(suffix_pages) > 0:
                suffix = self.allocate(int(suffix_pages), now_seconds=now_seconds)
        except Exception:
            if prefix:
                self.release(prefix, now_seconds=now_seconds)
                self._prefix_reuse_events -= 1
                self._prefix_reused_pages -= len(prefix)
            raise
        block_ids = (*prefix, *suffix.block_ids)
        return KVPoolSharedAdmission(
            block_ids=block_ids,
            pointers=tuple(self.pointer_for(block_id) for block_id in block_ids),
            reused_block_ids=prefix,
            allocated_block_ids=suffix.block_ids,
        )

    def fork_copy_on_write(
        self,
        prefix_block_ids: tuple[int, ...] | list[int],
        *,
        suffix_pages: int,
        first_divergent_token: int,
        now_seconds: float = 0.0,
    ) -> KVPoolCopyOnWriteFork:
        """Fork a request at the first divergent token.

        Prefix blocks remain shared and get an additional reference.  Divergent
        suffix pages are freshly allocated, so two forks from the same prefix
        keep prefix pointers identical while writing independent suffix KV.
        """

        if first_divergent_token < 0:
            raise ValueError("first_divergent_token must be non-negative")
        if suffix_pages <= 0:
            raise ValueError("suffix_pages must be positive for copy-on-write fork")
        admission = self.admit_with_shared_prefix(
            prefix_block_ids,
            suffix_pages=int(suffix_pages),
            now_seconds=now_seconds,
        )
        self._cow_fork_events += 1
        self._cow_forked_pages += len(admission.allocated_block_ids)
        return KVPoolCopyOnWriteFork(
            first_divergent_token=int(first_divergent_token),
            block_ids=admission.block_ids,
            pointers=admission.pointers,
            shared_block_ids=admission.reused_block_ids,
            shared_pointers=tuple(self.pointer_for(block_id) for block_id in admission.reused_block_ids),
            forked_block_ids=admission.allocated_block_ids,
            forked_pointers=tuple(self.pointer_for(block_id) for block_id in admission.allocated_block_ids),
        )

    def release(self, block_ids: tuple[int, ...] | list[int], *, now_seconds: float = 0.0) -> None:
        """Drop one reference per block and return zero-refcount pages to free list."""

        self._last_active_seconds = float(now_seconds)
        for raw_block_id in block_ids:
            block_id = int(raw_block_id)
            if block_id not in self._known_live_block_ids():
                raise KeyError(f"unknown live block id {block_id}")
            count = self._refcounts.get(block_id, 0)
            if count <= 0:
                raise ValueError("block is already free")
            if count == 1:
                self._refcounts[block_id] = 0
                self._free_block_ids.add(block_id)
            else:
                self._refcounts[block_id] = count - 1

    def shrink_idle(self, *, now_seconds: float) -> int:
        """Free fully idle tail chunks after the configured grace period."""

        if float(now_seconds) - self._last_active_seconds < self.idle_grace_seconds:
            return 0
        freed_pages = 0
        while len(self._chunks) > 1 and self.current_pages > self.low_water_pages:
            tail = self._chunks[-1]
            tail_ids = set(tail.block_ids)
            if any(self._refcounts.get(block_id, 0) > 0 for block_id in tail_ids):
                break
            pages_to_free = min(tail.pages, self.current_pages - self.low_water_pages)
            if pages_to_free != tail.pages:
                break
            self._chunks.pop()
            for block_id in tail_ids:
                self._free_block_ids.discard(block_id)
                self._refcounts.pop(block_id, None)
            freed_pages += tail.pages
            self._shrink_events += 1
        return freed_pages

    def block_pointer_map(self, block_ids: tuple[int, ...] | list[int]) -> dict[int, int]:
        return {int(block_id): self.pointer_for(int(block_id)) for block_id in block_ids}

    def _grow_for_missing_pages(self, missing_pages: int) -> None:
        while missing_pages > 0:
            grow_pages = self.chunk_pages
            if self.high_water_pages is not None:
                remaining = self.high_water_pages - self.current_pages
                if remaining <= 0:
                    return
                grow_pages = min(grow_pages, remaining)
            self._append_chunk(grow_pages)
            self._grow_events += 1
            missing_pages -= grow_pages

    def _append_chunk(self, pages: int) -> None:
        if pages <= 0:
            return
        chunk = KVPoolChunk(start_block_id=self._next_block_id, pages=int(pages))
        self._chunks.append(chunk)
        for block_id in chunk.block_ids:
            self._known_pointers[block_id] = self.base_pointer + block_id * self.page_bytes
            self._refcounts[block_id] = 0
            self._free_block_ids.add(block_id)
        self._next_block_id += int(pages)
        self._high_water_observed_pages = max(self._high_water_observed_pages, self.current_pages)

    def _known_live_block_ids(self) -> set[int]:
        known: set[int] = set()
        for chunk in self._chunks:
            known.update(chunk.block_ids)
        return known


@dataclass(frozen=True, slots=True)
class DeviceKVPoolAllocation:
    """One request reservation backed by a single device KV chunk."""

    request_id: int
    block_ids: tuple[int, ...]
    pointers: tuple[int, ...]
    chunk_start_block_id: int
    backing: Any
    reused_block_ids: tuple[int, ...] = ()
    allocated_block_ids: tuple[int, ...] = ()
    first_divergent_token: int | None = None
    # Authoritative page bound for pools whose pages are reached through a
    # pointer-table indirection rather than one contiguous backing chunk. The
    # global pool grows by appending chunks while keeping page ids stable, so
    # its allocations are valid against the pool's capacity, not against the
    # first chunk's page count. None keeps the single-chunk contract.
    pool_page_capacity: int | None = None


def backing_pages(allocation: DeviceKVPoolAllocation) -> tuple[int, ...]:
    """Translate logical page order to indices relative to the bound plane.

    Chunk allocations start at their chunk's first block; global allocations
    start at zero. Neither the order nor adjacency follows from lease ownership.
    """
    start = int(allocation.chunk_start_block_id)
    # The eager comprehension avoids generator overhead on short row copies.
    return tuple([int(block) - start for block in allocation.block_ids])


def contiguous_backing_page(allocation: DeviceKVPoolAllocation) -> int | None:
    """Return the first local page if a single raw view covers this lease."""
    pages = backing_pages(allocation)
    if not pages:
        raise ValueError("device KV allocation must contain pages")
    first = pages[0]
    if pages != tuple(range(first, first + len(pages))):
        return None
    if first < 0:
        raise ValueError("device KV block precedes its backing chunk")
    return first


class DeviceKVContiguityError(MemoryError):
    """Raised when a device KV admission cannot produce a required contiguous run.

    Subclasses ``MemoryError`` so existing admission fallbacks keep working; the
    long-context packed prefill path additionally distinguishes it to report that
    a shared prefix was declined for placement reasons rather than capacity.
    """


class KVStorageFault(RuntimeError):
    """Raised when released KV storage cannot be restored to a usable state.

    A pool that retracts physical backing transactionally can be left holding
    pages it already unmapped if the restore also fails. Such a pool must not
    keep admitting requests: the pages it still advertises would not be backed by
    device memory. Providers raise this so the pool can fail closed instead of
    serving a write that faults or corrupts an unrelated allocation.
    """


@dataclass(frozen=True, slots=True)
class DeviceKVPoolStats:
    """Observable counters for callback-backed device KV chunks."""

    current_pages: int
    current_bytes: int
    high_water_observed_pages: int
    high_water_observed_bytes: int
    free_pages: int
    refcounted_pages: int
    pinned_pages: int
    grow_events: int
    grow_failures: int
    shrink_events: int
    prefix_reuse_events: int
    prefix_reused_pages: int
    cow_fork_events: int
    cow_forked_pages: int
    retired_pages: int = 0
    retired_bytes: int = 0

    def to_json_dict(self) -> dict[str, int]:
        return {
            "current_pages": self.current_pages,
            "current_bytes": self.current_bytes,
            "high_water_observed_pages": self.high_water_observed_pages,
            "high_water_observed_bytes": self.high_water_observed_bytes,
            "free_pages": self.free_pages,
            "refcounted_pages": self.refcounted_pages,
            "pinned_pages": self.pinned_pages,
            "grow_events": self.grow_events,
            "grow_failures": self.grow_failures,
            "shrink_events": self.shrink_events,
            "prefix_reuse_events": self.prefix_reuse_events,
            "prefix_reused_pages": self.prefix_reused_pages,
            "cow_fork_events": self.cow_fork_events,
            "cow_forked_pages": self.cow_forked_pages,
            "retired_pages": self.retired_pages,
            "retired_bytes": self.retired_bytes,
        }


@dataclass(slots=True)
class _DeviceKVPoolChunkState:
    descriptor: KVPoolChunk
    backing: Any
    free_block_ids: set[int]


class DeviceChunkedKVPool:
    """Generation-1 single-backing compatibility allocator.

    The allocator invokes ``allocate_chunk`` only when it appends a chunk and
    ``free_chunk`` only for fully-free, graph-unpinned tail chunks. A request's
    pages always come from one backing chunk so legacy kernels with a base
    pointer plus int32 block-table ABI can address every page. Generation-2
    production backends use ``GlobalKVPoolSet`` and stable arbitrary-page
    pointer tables instead. Logical block ids remain monotonic here and are
    never reused after shrink.
    """

    generation2_compatible = False
    compatibility_reason = "legacy_single_backing_base_pointer_abi"

    def __init__(
        self,
        *,
        page_bytes: int,
        initial_pages: int,
        low_water_pages: int | None = None,
        high_water_pages: int | None = None,
        chunk_pages: int | None = None,
        idle_grace_seconds: float = 0.0,
        allocate_chunk: Callable[[int, int], Any],
        free_chunk: Callable[[Any], None],
        page_pointer: Callable[[Any, int], int],
    ) -> None:
        if page_bytes <= 0:
            raise ValueError("page_bytes must be positive")
        if initial_pages <= 0:
            raise ValueError("initial_pages must be positive")
        if low_water_pages is not None and low_water_pages <= 0:
            raise ValueError("low_water_pages must be positive")
        if high_water_pages is not None and high_water_pages < initial_pages:
            raise ValueError("high_water_pages cannot be below initial_pages")
        if chunk_pages is not None and chunk_pages <= 0:
            raise ValueError("chunk_pages must be positive")
        if idle_grace_seconds < 0:
            raise ValueError("idle_grace_seconds must be non-negative")
        self.page_bytes = int(page_bytes)
        self.low_water_pages = int(low_water_pages if low_water_pages is not None else initial_pages)
        if self.low_water_pages > int(initial_pages):
            raise ValueError("low_water_pages cannot exceed initial_pages")
        self.high_water_pages = None if high_water_pages is None else int(high_water_pages)
        self.chunk_pages = int(chunk_pages if chunk_pages is not None else initial_pages)
        self.idle_grace_seconds = float(idle_grace_seconds)
        self._allocate_chunk = allocate_chunk
        self._free_chunk = free_chunk
        self._page_pointer = page_pointer
        self._chunks: list[_DeviceKVPoolChunkState] = []
        self._refcounts: dict[int, int] = {}
        self._retained_refcounts: dict[int, int] = {}
        self._pin_counts: dict[int, int] = {}
        self._request_allocations: dict[int, DeviceKVPoolAllocation] = {}
        self._next_block_id = 0
        self._grow_events = 0
        self._grow_failures = 0
        self._shrink_events = 0
        self._retired_pages = 0
        self._prefix_reuse_events = 0
        self._prefix_reused_pages = 0
        self._cow_fork_events = 0
        self._cow_forked_pages = 0
        self._last_active_seconds = 0.0
        self._high_water_observed_pages = 0
        self._append_device_chunk(int(initial_pages), count_growth=False)

    @property
    def chunks(self) -> tuple[KVPoolChunk, ...]:
        return tuple(chunk.descriptor for chunk in self._chunks)

    @property
    def current_pages(self) -> int:
        return sum(chunk.descriptor.pages for chunk in self._chunks)

    @property
    def stats(self) -> DeviceKVPoolStats:
        current = self.current_pages
        return DeviceKVPoolStats(
            current_pages=current,
            current_bytes=current * self.page_bytes,
            high_water_observed_pages=self._high_water_observed_pages,
            high_water_observed_bytes=self._high_water_observed_pages * self.page_bytes,
            free_pages=sum(len(chunk.free_block_ids) for chunk in self._chunks),
            refcounted_pages=sum(1 for count in self._refcounts.values() if count > 0),
            pinned_pages=sum(1 for count in self._pin_counts.values() if count > 0),
            grow_events=self._grow_events,
            grow_failures=self._grow_failures,
            shrink_events=self._shrink_events,
            prefix_reuse_events=self._prefix_reuse_events,
            prefix_reused_pages=self._prefix_reused_pages,
            cow_fork_events=self._cow_fork_events,
            cow_forked_pages=self._cow_forked_pages,
            retired_pages=self._retired_pages,
            retired_bytes=self._retired_pages * self.page_bytes,
        )

    @property
    def allocations(self) -> dict[int, DeviceKVPoolAllocation]:
        return dict(self._request_allocations)

    def pointer_for(self, block_id: int) -> int:
        block = int(block_id)
        chunk = self._chunk_for_block(block)
        return int(self._page_pointer(chunk.backing, block - chunk.descriptor.start_block_id))

    def refcount(self, block_id: int) -> int:
        return int(self._refcounts.get(int(block_id), 0))

    def actively_leased(self, block_id: int) -> bool:
        """True while a request lease holds this page beyond its cache refs.

        Mirrors ``GlobalDeviceKVPool.actively_leased`` so prefix pressure skips
        the same reclaimable-nothing entries on both pool implementations.
        """

        block = int(block_id)
        return (
            int(self._refcounts.get(block, 0))
            - int(self._retained_refcounts.get(block, 0))
        ) > 0

    def pin_count(self, block_id: int) -> int:
        return int(self._pin_counts.get(int(block_id), 0))

    def retain_blocks(self, block_ids: tuple[int, ...] | list[int]) -> None:
        """Hold cache-owned references independent of request allocations."""

        blocks = tuple(int(block_id) for block_id in block_ids)
        if not blocks or len(set(blocks)) != len(blocks):
            raise ValueError("retained device KV block ids must be non-empty and unique")
        for block_id in blocks:
            self._chunk_for_block(block_id)
            if self._refcounts.get(block_id, 0) <= 0:
                raise ValueError("cannot retain a free device KV page")
        for block_id in blocks:
            self._refcounts[block_id] += 1
            self._retained_refcounts[block_id] = (
                self._retained_refcounts.get(block_id, 0) + 1
            )

    def release_blocks(self, block_ids: tuple[int, ...] | list[int]) -> None:
        """Drop cache-owned references and free pages after their last owner."""

        blocks = tuple(int(block_id) for block_id in block_ids)
        if not blocks or len(set(blocks)) != len(blocks):
            raise ValueError("released device KV block ids must be non-empty and unique")
        for block_id in blocks:
            self._chunk_for_block(block_id)
            if self._retained_refcounts.get(block_id, 0) <= 0:
                raise ValueError("device KV page has no retained reference")
            if self._refcounts.get(block_id, 0) <= 0:
                raise RuntimeError("device KV retained refcount drift")
        for block_id in blocks:
            chunk = self._chunk_for_block(block_id)
            retained = self._retained_refcounts[block_id]
            total = self._refcounts[block_id]
            self._retained_refcounts[block_id] = retained - 1
            self._refcounts[block_id] = total - 1
            if total == 1 and self._pin_counts.get(block_id, 0) == 0:
                chunk.free_block_ids.add(block_id)

    def allocate(
        self,
        request_id: int,
        pages: int,
        *,
        now_seconds: float = 0.0,
        require_contiguous: bool = False,
    ) -> DeviceKVPoolAllocation:
        """Reserve pages atomically, growing one real backing chunk if needed.

        Chunk placement always selects one contiguous free run inside a single
        backing chunk, so ``require_contiguous`` is satisfied by construction and
        only documents the caller's requirement.
        """

        del require_contiguous
        rid = int(request_id)
        count = int(pages)
        if count <= 0:
            raise ValueError("pages must be positive")
        if rid in self._request_allocations:
            raise ValueError(f"request_id {rid} already has a device KV allocation")
        self._last_active_seconds = float(now_seconds)
        chunk = self._find_chunk(count)
        if chunk is None:
            chunk = self._grow_for_allocation(count)
        if chunk is None:
            self._grow_failures += 1
            raise MemoryError("device KV pool high-water rejection")
        block_ids = self._contiguous_free_block_ids(chunk, count)
        if len(block_ids) != count:
            raise RuntimeError("device KV pool selected a chunk without a contiguous free run")
        for block_id in block_ids:
            chunk.free_block_ids.remove(block_id)
            self._refcounts[block_id] = 1
        allocation = DeviceKVPoolAllocation(
            request_id=rid,
            block_ids=block_ids,
            pointers=tuple(self.pointer_for(block_id) for block_id in block_ids),
            chunk_start_block_id=chunk.descriptor.start_block_id,
            backing=chunk.backing,
            allocated_block_ids=block_ids,
        )
        self._request_allocations[rid] = allocation
        return allocation

    def admit_with_shared_prefix(
        self,
        request_id: int,
        prefix_block_ids: tuple[int, ...] | list[int],
        *,
        suffix_pages: int,
        now_seconds: float = 0.0,
        require_contiguous: bool = False,
    ) -> DeviceKVPoolAllocation:
        """Share live prefix pages and reserve a private suffix in one backing.

        The current GGUF attention ABI binds one base backing plus an int32
        block table, so a request cannot span device chunks.  All validation is
        completed before refcounts or free-page state change.

        ``require_contiguous`` makes the admission fail with
        ``DeviceKVContiguityError`` instead of returning a prefix-plus-suffix
        allocation with a page gap.  The long-context packed prefill path can
        only reach a context at or above the AOTriton slot threshold through a
        slot-local contiguous KV view, so a caller that will need one asks for
        contiguity here and falls back to a private allocation when it is
        unavailable.
        """

        rid = int(request_id)
        prefix = tuple(int(block_id) for block_id in prefix_block_ids)
        private_count = int(suffix_pages)
        if rid in self._request_allocations:
            raise ValueError(f"request_id {rid} already has a device KV allocation")
        if len(set(prefix)) != len(prefix):
            raise ValueError("shared device prefix block ids must be unique")
        if private_count < 0:
            raise ValueError("suffix_pages must be non-negative")
        if not prefix:
            if private_count <= 0:
                raise ValueError("admission must reuse or allocate at least one device KV page")
            return self.allocate(rid, private_count, now_seconds=now_seconds)

        chunk = self._chunk_for_block(prefix[0])
        for block_id in prefix:
            if self._chunk_for_block(block_id) is not chunk:
                raise ValueError("shared device prefix must belong to one backing chunk")
            if self._refcounts.get(block_id, 0) <= 0:
                raise ValueError("cannot share a free device prefix page")
        private = self._shared_suffix_block_ids(chunk, prefix, private_count)
        if len(private) != private_count:
            raise MemoryError("device KV shared admission needs private suffix pages in the same backing chunk")
        block_ids = (*prefix, *private)
        if require_contiguous and block_ids != tuple(
            range(block_ids[0], block_ids[0] + len(block_ids))
        ):
            raise DeviceKVContiguityError(
                "device KV shared admission cannot place a contiguous prefix-plus-suffix run"
            )

        self._last_active_seconds = float(now_seconds)
        for block_id in prefix:
            self._refcounts[block_id] += 1
        for block_id in private:
            chunk.free_block_ids.remove(block_id)
            self._refcounts[block_id] = 1
        block_ids = (*prefix, *private)
        allocation = DeviceKVPoolAllocation(
            request_id=rid,
            block_ids=block_ids,
            pointers=tuple(self.pointer_for(block_id) for block_id in block_ids),
            chunk_start_block_id=chunk.descriptor.start_block_id,
            backing=chunk.backing,
            reused_block_ids=prefix,
            allocated_block_ids=private,
        )
        self._request_allocations[rid] = allocation
        self._prefix_reuse_events += 1
        self._prefix_reused_pages += len(prefix)
        return allocation

    def fork_copy_on_write(
        self,
        request_id: int,
        prefix_block_ids: tuple[int, ...] | list[int],
        *,
        suffix_pages: int,
        first_divergent_token: int,
        now_seconds: float = 0.0,
        require_contiguous: bool = False,
    ) -> DeviceKVPoolAllocation:
        """Fork a live prefix onto request-private suffix pages."""

        divergent = int(first_divergent_token)
        if divergent < 0:
            raise ValueError("first_divergent_token must be non-negative")
        if int(suffix_pages) <= 0:
            raise ValueError("suffix_pages must be positive for device copy-on-write fork")
        admission = self.admit_with_shared_prefix(
            int(request_id),
            prefix_block_ids,
            suffix_pages=int(suffix_pages),
            now_seconds=now_seconds,
            require_contiguous=bool(require_contiguous),
        )
        fork = DeviceKVPoolAllocation(
            request_id=admission.request_id,
            block_ids=admission.block_ids,
            pointers=admission.pointers,
            chunk_start_block_id=admission.chunk_start_block_id,
            backing=admission.backing,
            reused_block_ids=admission.reused_block_ids,
            allocated_block_ids=admission.allocated_block_ids,
            first_divergent_token=divergent,
        )
        self._request_allocations[int(request_id)] = fork
        self._cow_fork_events += 1
        self._cow_forked_pages += len(fork.allocated_block_ids)
        return fork

    def release(self, request_id: int, *, now_seconds: float = 0.0) -> DeviceKVPoolAllocation:
        """Release one request while preserving shared or graph-pinned pages."""

        rid = int(request_id)
        try:
            allocation = self._request_allocations.pop(rid)
        except KeyError as exc:
            raise KeyError(f"request_id {rid} has no device KV allocation") from exc
        self._last_active_seconds = float(now_seconds)
        for block_id in allocation.block_ids:
            chunk = self._chunk_for_block(block_id)
            count = self._refcounts.get(block_id, 0)
            if count <= 0:
                raise RuntimeError("device KV allocation refcount drift")
            self._refcounts[block_id] = count - 1
            if count == 1 and self._pin_counts.get(block_id, 0) == 0:
                chunk.free_block_ids.add(block_id)
        return allocation

    def pin(self, block_ids: tuple[int, ...] | list[int]) -> None:
        for raw_block_id in block_ids:
            block_id = int(raw_block_id)
            self._chunk_for_block(block_id)
            if self._refcounts.get(block_id, 0) <= 0:
                raise ValueError("cannot graph-pin an unreferenced device KV page")
            self._pin_counts[block_id] = self._pin_counts.get(block_id, 0) + 1

    def unpin(self, block_ids: tuple[int, ...] | list[int]) -> None:
        for raw_block_id in block_ids:
            block_id = int(raw_block_id)
            chunk = self._chunk_for_block(block_id)
            count = self._pin_counts.get(block_id, 0)
            if count <= 0:
                raise ValueError("device KV page is not graph-pinned")
            if count == 1:
                self._pin_counts[block_id] = 0
                if self._refcounts.get(block_id, 0) == 0:
                    chunk.free_block_ids.add(block_id)
            else:
                self._pin_counts[block_id] = count - 1

    def shrink_idle(self, *, now_seconds: float) -> int:
        """Free only fully-free and graph-unpinned tail chunks after grace."""

        if float(now_seconds) - self._last_active_seconds < self.idle_grace_seconds:
            return 0
        freed_pages = 0
        while len(self._chunks) > 1 and self.current_pages > self.low_water_pages:
            tail = self._chunks[-1]
            tail_ids = tuple(tail.descriptor.block_ids)
            if any(self._refcounts.get(block_id, 0) > 0 for block_id in tail_ids):
                break
            if any(self._pin_counts.get(block_id, 0) > 0 for block_id in tail_ids):
                break
            if len(tail.free_block_ids) != tail.descriptor.pages:
                raise RuntimeError("device KV tail free-page accounting drift")
            if tail.descriptor.pages > self.current_pages - self.low_water_pages:
                break
            self._free_chunk(tail.backing)
            self._chunks.pop()
            for block_id in tail_ids:
                self._refcounts.pop(block_id, None)
                self._retained_refcounts.pop(block_id, None)
                self._pin_counts.pop(block_id, None)
            freed_pages += tail.descriptor.pages
            self._shrink_events += 1
        if freed_pages:
            self._retired_pages += freed_pages
        return freed_pages

    def close(self) -> None:
        if self._request_allocations:
            raise RuntimeError("cannot close device KV pool with live request allocations")
        if any(count > 0 for count in self._retained_refcounts.values()):
            raise RuntimeError("cannot close device KV pool with retained references")
        if any(count > 0 for count in self._pin_counts.values()):
            raise RuntimeError("cannot close device KV pool with graph-pinned pages")
        while self._chunks:
            chunk = self._chunks.pop()
            self._free_chunk(chunk.backing)
            self._retired_pages += chunk.descriptor.pages
        self._refcounts.clear()
        self._retained_refcounts.clear()
        self._pin_counts.clear()

    def _find_chunk(self, pages: int) -> _DeviceKVPoolChunkState | None:
        candidates = [
            chunk
            for chunk in self._chunks
            if len(self._contiguous_free_block_ids(chunk, int(pages))) == int(pages)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda chunk: (len(chunk.free_block_ids), chunk.descriptor.start_block_id))

    @staticmethod
    def _contiguous_free_block_ids(
        chunk: _DeviceKVPoolChunkState,
        pages: int,
    ) -> tuple[int, ...]:
        count = int(pages)
        run: list[int] = []
        previous: int | None = None
        for block_id in sorted(chunk.free_block_ids):
            if previous is None or block_id == previous + 1:
                run.append(block_id)
            else:
                run = [block_id]
            if len(run) == count:
                return tuple(run)
            previous = block_id
        return ()

    @staticmethod
    def _shared_suffix_block_ids(
        chunk: _DeviceKVPoolChunkState,
        prefix: tuple[int, ...],
        count: int,
    ) -> tuple[int, ...]:
        """Pick private suffix pages, preferring a run directly after the prefix.

        A suffix that continues the shared prefix keeps the whole allocation one
        contiguous run, which the long-context packed prefill path requires and
        which also keeps the request inside a single raw-cache window.  The
        lowest-free fallback preserves the previous placement behavior.
        """

        if count <= 0:
            return ()
        tail = int(prefix[-1]) + 1
        adjacent = tuple(range(tail, tail + count))
        if all(block_id in chunk.free_block_ids for block_id in adjacent):
            return adjacent
        return tuple(sorted(chunk.free_block_ids)[:count])

    def _grow_for_allocation(self, pages: int) -> _DeviceKVPoolChunkState | None:
        grow_pages = max(int(pages), self.chunk_pages)
        if self.high_water_pages is not None:
            remaining = self.high_water_pages - self.current_pages
            if remaining < int(pages):
                return None
            grow_pages = min(grow_pages, remaining)
        return self._append_device_chunk(grow_pages, count_growth=True)

    def _append_device_chunk(
        self,
        pages: int,
        *,
        count_growth: bool,
    ) -> _DeviceKVPoolChunkState:
        start = self._next_block_id
        try:
            backing = self._allocate_chunk(start, int(pages))
        except Exception:
            if count_growth:
                self._grow_failures += 1
            raise
        descriptor = KVPoolChunk(start_block_id=start, pages=int(pages))
        chunk = _DeviceKVPoolChunkState(
            descriptor=descriptor,
            backing=backing,
            free_block_ids=set(descriptor.block_ids),
        )
        self._chunks.append(chunk)
        for block_id in descriptor.block_ids:
            self._refcounts[block_id] = 0
            self._retained_refcounts[block_id] = 0
            self._pin_counts[block_id] = 0
        self._next_block_id += int(pages)
        if count_growth:
            self._grow_events += 1
        self._high_water_observed_pages = max(self._high_water_observed_pages, self.current_pages)
        return chunk

    def _chunk_for_block(self, block_id: int) -> _DeviceKVPoolChunkState:
        block = int(block_id)
        for chunk in self._chunks:
            start = chunk.descriptor.start_block_id
            if start <= block < start + chunk.descriptor.pages:
                return chunk
        raise KeyError(f"unknown live device KV block id {block}")


__all__ = [
    "ChunkedKVPool",
    "DeviceChunkedKVPool",
    "DeviceKVContiguityError",
    "DeviceKVPoolAllocation",
    "DeviceKVPoolStats",
    "KVStorageFault",
    "KVPoolAllocation",
    "KVPoolChunk",
    "KVPoolCopyOnWriteFork",
    "KVPoolSharedAdmission",
    "KVPoolStats",
]
