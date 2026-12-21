"""Prompt-prefix checkpoints for Flash-Next (Qwen4Exp) serving.

A checkpoint restores a request-owned c1 runner (and, for MTP rows, its draft)
to the exact state it had after prefilling ``depth`` prompt tokens. Two kinds of
state make that up:

* Append-only rows. Every QSA layer's K/V rows, raw index keys and pooled index
  blocks, plus the draft's single-layer equivalents. A row below ``depth`` never
  changes once written, so checkpoints share them: rows live in refcounted
  segments, and a later checkpoint of the same computation references the
  earlier segments and copies only the rows written since.
* Private state at one position. The GDN recurrent matrices, GDN and PLE conv
  histories, the residual and the PLE n-gram history describe exactly one
  position and cannot be rolled back, so each checkpoint owns a copy.

Segments are shared by provenance, not by token content: a segment is reused
only by checkpoints taken from runners that restored it, so a restored request
continues exactly as the run that wrote those rows would have. Two independent
cold prefills of the same text never share rows.

The cache holds device memory under one byte budget and evicts the least
recently used checkpoint first, except that a small protected LRU segment (at
most half of the entry and byte budgets) keeps checkpoints that are reused or
shared within an admitted batch ahead of one-off prompt endings. A lookup that
finds nothing usable is a cache miss with a named reason; it never refuses the
request.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import DeviceBuffer, free, malloc
from hipengine.kvcache.host_parking import (
    DEFAULT_SLAB_BYTES,
    HostExtent,
    HostParkingArena,
    HostParkingUnavailable,
)

# Shortest prefix worth restoring or capturing: one KV block.
MIN_PREFIX_TOKENS = 256
# Root checkpoint target: the first completed prefill boundary at or after one
# KV block. Shared system prompts make this boundary stable across branches.
ROOT_PREFIX_TOKENS = MIN_PREFIX_TOKENS
# A capture closer than this to the previous one on the same row adds little.
MIN_CAPTURE_SPACING_TOKENS = 512
# Short edits can switch a wide prefill to different projection arithmetic.
MIN_BRANCH_SUFFIX_TOKENS = 512
# Long prompts also keep evenly spaced checkpoints so an edit deep in the
# history restores near the edit rather than from the start.
GRID_MIN_PROMPT_TOKENS = 8192
GRID_POINTS = 3
DEFAULT_MAX_ENTRIES = 64
# Exact-retry payloads are host logits (or a single argmax token). Bound the
# host logit tier independently of the device checkpoint budget.
DEFAULT_MAX_LOGIT_ENTRIES = 16
DEFAULT_MAX_LOGIT_BYTES = 32 << 20
DEFAULT_LIMIT_CAP_BYTES = 32 << 30
_LIMIT_ENV = "HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES"
DEFAULT_HOST_PARK_CAP_BYTES = 8 << 30
DEFAULT_HOST_PARK_SLAB_BYTES = DEFAULT_SLAB_BYTES
_HOST_PARK_ENV = "HIPENGINE_PREFIX_HOST_PARK_BYTES"


class PrefixCacheUnsupported(RuntimeError):
    """The runner layout cannot be checkpointed (a named capability miss)."""


@dataclass(frozen=True)
class _Plane:
    """One append-only runner buffer: ``granularity`` tokens per unit."""

    base: int
    unit_bytes: int
    granularity: int
    capacity_units: int

    def units(self, start: int, end: int) -> tuple[int, int]:
        return start // self.granularity, end // self.granularity


def _identity_blocks(attention: Any) -> None:
    blocks = np.asarray(attention.block_host)
    if blocks.ndim != 1 or not np.array_equal(blocks, np.arange(blocks.size)):
        raise PrefixCacheUnsupported(
            "prefix checkpoints need a contiguous c1 block table"
        )


def _attention_planes(attention: Any, index: Any) -> list[_Plane]:
    _identity_blocks(attention)
    positions = int(attention.max_positions)
    blocks = int(np.asarray(attention.block_host).size)
    rows = blocks * int(attention.block_size)
    row_bytes = int(attention.key_cache.nbytes) // rows
    ratio = int(index.compression_ratio)
    capacity = int(index.capacity)
    pooled_blocks = capacity // ratio
    if capacity < positions or pooled_blocks <= 0:
        raise PrefixCacheUnsupported("QSA index capacity is below the KV capacity")
    return [
        _Plane(int(attention.key_cache.ptr), row_bytes, 1, rows),
        _Plane(int(attention.value_cache.ptr), row_bytes, 1, rows),
        _Plane(int(index.raw_keys.ptr), int(index.raw_keys.nbytes) // capacity, 1, capacity),
        _Plane(
            int(index.pooled_keys.ptr),
            int(index.pooled_keys.nbytes) // pooled_blocks,
            ratio,
            pooled_blocks,
        ),
    ]


def target_planes(runner: Any) -> tuple[_Plane, ...]:
    try:
        pairs = tuple(zip(runner.attention_states, runner.index_states, strict=True))
        runner.state.owned_buffers
    except (AttributeError, ValueError) as error:
        raise PrefixCacheUnsupported(f"runner exposes no checkpointable state: {error}") from error
    if not pairs:
        raise PrefixCacheUnsupported("runner has no QSA attention state")
    planes: list[_Plane] = []
    for attention, index in pairs:
        planes.extend(_attention_planes(attention, index))
    return tuple(planes)


def draft_planes(draft: Any) -> tuple[_Plane, ...]:
    try:
        attention, index = draft.attention, draft.index
    except AttributeError as error:
        raise PrefixCacheUnsupported(f"draft exposes no checkpointable state: {error}") from error
    return tuple(_attention_planes(attention, index))


def _layout(planes: Sequence[_Plane]) -> tuple[tuple[int, int], ...]:
    return tuple((plane.unit_bytes, plane.granularity) for plane in planes)


class _Segment:
    """Rows ``[start, end)`` of every plane, in one device allocation."""

    def __init__(
        self,
        runtime: Any,
        start: int,
        end: int,
        target: Sequence[_Plane],
        draft: Sequence[_Plane] | None,
    ) -> None:
        self.runtime = runtime
        self.start = int(start)
        self.end = int(end)
        self.has_draft = draft is not None
        self._offsets: list[int] = []
        total = 0
        for plane in (*target, *(draft or ())):
            first, last = plane.units(self.start, self.end)
            self._offsets.append(total)
            total += (last - first) * plane.unit_bytes
        self.nbytes = total
        self.refs = 0
        self.buffer: DeviceBuffer | None = (
            malloc(total, runtime=runtime) if total > 0 else None
        )

    def _pairs(self, target, draft):
        planes = (*target, *(draft if self.has_draft and draft is not None else ()))
        return zip(planes, self._offsets[: len(planes)], strict=True)

    def copy_from(self, target, draft) -> None:
        if self.buffer is None:
            return
        for plane, offset in self._pairs(target, draft):
            first, last = plane.units(self.start, self.end)
            if last > first:
                self.runtime.memcpy(
                    self.buffer.ptr + offset,
                    plane.base + first * plane.unit_bytes,
                    (last - first) * plane.unit_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )

    def copy_to(self, target, draft) -> int:
        if self.buffer is None:
            return 0
        copied = 0
        for plane, offset in self._pairs(target, draft):
            first, last = plane.units(self.start, self.end)
            if last > first:
                size = (last - first) * plane.unit_bytes
                self.runtime.memcpy(
                    plane.base + first * plane.unit_bytes,
                    self.buffer.ptr + offset,
                    size,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                copied += size
        return copied

    def close(self) -> None:
        if self.buffer is not None:
            free(self.buffer, runtime=self.runtime)
            self.buffer = None


@dataclass
class PrefixChain:
    """Segments a live row's runner provably holds, covering ``[0, depth)``."""

    segments: tuple[_Segment, ...] = ()
    depth: int = 0
    lineage: int = 0

    @property
    def has_draft(self) -> bool:
        return all(segment.has_draft for segment in self.segments)


@dataclass(eq=False)
class PrefixSnapshot:
    """One allocation owner; eviction compares identity, not token arrays."""
    tokens: np.ndarray
    depth: int
    segments: tuple[_Segment, ...]
    recurrent: DeviceBuffer
    ple_hash_states: Mapping[int, Any]
    previous_hidden: np.ndarray | None
    kind: str
    last_used: int = 0
    lineage: int = 0
    # Raw prompt-end logits for an exact retry (never post-processed or
    # sampled) and the argmax token for the greedy token-only path.
    logits: np.ndarray | None = None
    token_id: int | None = None
    # Protected LRU segment: reused or batch-shared checkpoints survive
    # one-off prompt endings until the protected half-budget is reclaimed.
    hits: int = 0
    protected: bool = False

    @property
    def has_draft(self) -> bool:
        return self.previous_hidden is not None and all(
            segment.has_draft for segment in self.segments
        )


@dataclass(eq=False)
class ParkedPrefixSnapshot:
    """A checkpoint parked in one bounded pinned-host extent."""

    tokens: np.ndarray
    depth: int
    segment_specs: tuple[tuple[int, int, bool, int], ...]
    _has_draft: bool
    recurrent_bytes: int
    ple_hash_states: Mapping[int, Any]
    previous_hidden: np.ndarray | None
    kind: str
    last_used: int
    lineage: int
    extent: HostExtent
    heap_bytes: int
    logits: np.ndarray | None = None
    token_id: int | None = None
    hits: int = 0
    protected: bool = False

    @property
    def has_draft(self) -> bool:
        return self._has_draft


@dataclass(frozen=True)
class PrefixLookup:
    snapshot: PrefixSnapshot | ParkedPrefixSnapshot | None
    matched_tokens: int
    reason: str | None
    exact: bool = False


def default_limit_bytes(runtime: Any) -> int:
    """Half of free device memory, capped at 32 GiB, unless set explicitly."""

    raw = os.environ.get(_LIMIT_ENV)
    if raw not in (None, ""):
        value = int(raw)
        if value < 0:
            raise ValueError(f"{_LIMIT_ENV} must be non-negative")
        return value
    free_bytes, _ = runtime.mem_get_info()
    return int(min(DEFAULT_LIMIT_CAP_BYTES, int(free_bytes) // 2))


def _host_available_bytes() -> int | None:
    """Linux MemAvailable, or None when the host does not publish it."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    fields = line.split()
                    if len(fields) >= 2:
                        return int(fields[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def default_host_park_limit_bytes() -> int:
    """Bounded pinned-host parking budget, unless set explicitly.

    Default: at most 8 GiB and one quarter of the host's available RAM at
    cache construction. ``0`` disables parking. An explicit value is honored
    as-is; allocation failures remain a cache miss rather than a request error.
    """

    raw = os.environ.get(_HOST_PARK_ENV)
    if raw not in (None, ""):
        value = int(raw)
        if value < 0:
            raise ValueError(f"{_HOST_PARK_ENV} must be non-negative")
        return value
    available = _host_available_bytes()
    if available is None:
        return 0
    return int(min(DEFAULT_HOST_PARK_CAP_BYTES, max(0, available // 4)))


def capture_targets(prompt_tokens: int, chunk: int) -> tuple[int, ...]:
    """Depths a fresh request tries to checkpoint before its prompt end.

    The last chunk boundary before the end lets an identical prompt (a retry or
    regenerate) prefill at most one chunk. Long prompts add evenly spaced grid
    points. Each target is captured at the first completed prefill boundary at
    or past it.
    """

    length = int(prompt_tokens)
    targets: set[int] = set()
    if length > ROOT_PREFIX_TOKENS:
        targets.add(ROOT_PREFIX_TOKENS)
    tail = length - int(chunk)
    if tail >= MIN_PREFIX_TOKENS:
        targets.add(tail)
    if length >= GRID_MIN_PROMPT_TOKENS:
        for point in range(1, GRID_POINTS + 1):
            targets.add(length * point // (GRID_POINTS + 1))
    return tuple(sorted(targets))


def _alloc_device(nbytes: int, runtime: Any) -> DeviceBuffer:
    if int(nbytes) <= 0:
        return DeviceBuffer(0, 0)
    return malloc(int(nbytes), runtime=runtime)


def _free_device(buffer: DeviceBuffer, runtime: Any) -> None:
    if buffer.nbytes > 0:
        free(buffer, runtime=runtime)


class Qwen4ExpPrefixCache:
    """Prefix checkpoints with a device budget and an optional host park tier."""

    def __init__(
        self,
        runtime: Any,
        *,
        limit_bytes: int | None = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        host_limit_bytes: int | None = None,
        host_slab_bytes: int | None = None,
        max_logit_entries: int = DEFAULT_MAX_LOGIT_ENTRIES,
        max_logit_bytes: int = DEFAULT_MAX_LOGIT_BYTES,
    ) -> None:
        self.runtime = runtime
        self._limit_bytes = None if limit_bytes is None else int(limit_bytes)
        self.max_entries = int(max_entries)
        self.max_logit_entries = int(max_logit_entries)
        self.max_logit_bytes = int(max_logit_bytes)
        if self.max_logit_entries < 0 or self.max_logit_bytes < 0:
            raise ValueError("logit cache bounds must be non-negative")
        self._snapshots: list[PrefixSnapshot] = []
        self._parked: list[ParkedPrefixSnapshot] = []
        self._segments: set[_Segment] = set()
        self._clock = 0
        self._layout: tuple[Any, ...] | None = None
        self._lineage_clock = 0
        self._lineage_last_used: dict[int, int] = {}
        self._parked_heap_bytes = 0
        self._host_limit_bytes = (
            default_host_park_limit_bytes()
            if host_limit_bytes is None
            else int(host_limit_bytes)
        )
        if self._host_limit_bytes < 0:
            raise ValueError("host parking budget must be non-negative")
        self._host_arena: HostParkingArena | None = None
        self._host_parking_reason: str | None = None
        if self._host_limit_bytes > 0:
            try:
                self._host_arena = HostParkingArena(
                    runtime,
                    capacity_bytes=self._host_limit_bytes,
                    slab_bytes=(
                        DEFAULT_HOST_PARK_SLAB_BYTES
                        if host_slab_bytes is None
                        else int(host_slab_bytes)
                    ),
                )
            except HostParkingUnavailable as error:
                self._host_parking_reason = f"host_parking_unavailable: {error}"
        self.counters: dict[str, int] = {
            "lookups": 0, "hits": 0, "reused_tokens": 0, "captures": 0,
            "capture_bytes": 0, "restore_bytes": 0, "evictions": 0,
            "host_parks": 0, "host_park_bytes": 0, "host_restores": 0,
            "host_restore_bytes": 0, "host_direct_restores": 0,
            "host_evictions": 0, "host_park_failures": 0,
            "exact_retries": 0, "exact_logit_retries": 0,
            "exact_token_retries": 0, "logit_captures": 0,
            "logit_evictions": 0, "protected_promotions": 0,
            "protected_demotions": 0,
        }
        self.fallback_reasons: dict[str, int] = {}
        self.capture_skips: dict[str, int] = {}
        self.closed = False

    # -- accounting -------------------------------------------------------

    @property
    def limit_bytes(self) -> int:
        if self._limit_bytes is None:
            self._limit_bytes = default_limit_bytes(self.runtime)
        return self._limit_bytes

    @property
    def host_limit_bytes(self) -> int:
        return self._host_limit_bytes

    @property
    def resident_bytes(self) -> int:
        return sum(segment.nbytes for segment in self._segments) + sum(
            snapshot.recurrent.nbytes for snapshot in self._snapshots
        )

    @property
    def entries(self) -> int:
        return len(self._snapshots)

    @property
    def parked_entries(self) -> int:
        return len(self._parked)

    @property
    def host_bytes(self) -> int:
        committed = 0 if self._host_arena is None else self._host_arena.committed_bytes
        return committed + self._parked_heap_bytes

    @property
    def protected_entries(self) -> int:
        return sum(
            1 for item in (*self._snapshots, *self._parked) if item.protected
        )

    @property
    def protected_bytes(self) -> int:
        return sum(
            self._snapshot_charge(item)
            for item in (*self._snapshots, *self._parked) if item.protected
        )

    def _snapshot_charge(self, item: PrefixSnapshot | ParkedPrefixSnapshot) -> int:
        if isinstance(item, ParkedPrefixSnapshot):
            return sum(spec[3] for spec in item.segment_specs) + item.recurrent_bytes
        return sum(segment.nbytes for segment in item.segments) + item.recurrent.nbytes

    def _protect(self, item: PrefixSnapshot | ParkedPrefixSnapshot) -> None:
        if item.protected:
            return
        if self.max_entries < 2 or self.limit_bytes <= 0:
            return
        half_entries = self.max_entries // 2
        half_bytes = self.limit_bytes // 2
        charge = self._snapshot_charge(item)
        if half_entries <= 0 or charge > half_bytes:
            return
        others = [
            other for other in (*self._snapshots, *self._parked)
            if other.protected and other is not item
        ]
        protected_bytes = sum(self._snapshot_charge(other) for other in others)
        while others and (
            len(others) >= half_entries or protected_bytes + charge > half_bytes
        ):
            victim = min(
                others,
                key=lambda other: (
                    self._lineage_last_used.get(other.lineage, other.last_used),
                    other.last_used,
                ),
            )
            victim.protected = False
            protected_bytes -= self._snapshot_charge(victim)
            others.remove(victim)
            self.counters["protected_demotions"] += 1
        if len(others) >= half_entries or protected_bytes + charge > half_bytes:
            return
        item.protected = True
        self.counters["protected_promotions"] += 1

    def _record_hit(self, item: PrefixSnapshot | ParkedPrefixSnapshot) -> None:
        item.hits += 1
        self.counters["hits"] += 1
        self._protect(item)

    @property
    def logit_entries(self) -> int:
        return sum(
            1 for item in (*self._snapshots, *self._parked)
            if item.logits is not None
        )

    @property
    def logit_bytes(self) -> int:
        return sum(
            int(item.logits.nbytes)
            for item in (*self._snapshots, *self._parked)
            if item.logits is not None
        )

    def note_exact_retry(self, *, used_logits: bool) -> None:
        self.counters["exact_retries"] += 1
        key = "exact_logit_retries" if used_logits else "exact_token_retries"
        self.counters[key] += 1

    def _prepare_exact_payload(
        self,
        logits: np.ndarray | None,
        token_id: int | None,
    ) -> tuple[np.ndarray | None, int | None]:
        array = None
        if logits is not None:
            values = np.asarray(logits, dtype=np.float32)
            if values.ndim != 1:
                raise ValueError("exact-retry logits must be a one-dimensional row")
            array = np.array(values, dtype=np.float32, copy=True)
        if token_id is None and array is not None:
            token = int(np.argmax(array))
        else:
            token = None if token_id is None else int(token_id)
        return array, token

    def _assign_exact_payload(
        self,
        item: PrefixSnapshot | ParkedPrefixSnapshot,
        logits: np.ndarray | None,
        token_id: int | None,
    ) -> None:
        if logits is None and token_id is None:
            return
        array, token = self._prepare_exact_payload(logits, token_id)
        old_bytes = 0 if item.logits is None else int(item.logits.nbytes)
        if array is not None and (
            self.max_logit_entries <= 0 or int(array.nbytes) > self.max_logit_bytes
        ):
            array = None
        if logits is not None:
            item.logits = array
            if array is not None:
                self.counters["logit_captures"] += 1
        if token is not None:
            item.token_id = token
        if isinstance(item, ParkedPrefixSnapshot):
            new_bytes = 0 if item.logits is None else int(item.logits.nbytes)
            delta = new_bytes - old_bytes
            item.heap_bytes += delta
            self._parked_heap_bytes += delta
        self._trim_logits(protected=item)

    def _trim_logits(self, *, protected: object | None = None) -> None:
        candidates = [
            item for item in (*self._snapshots, *self._parked)
            if item is not protected and item.logits is not None
        ]
        while self.logit_entries > self.max_logit_entries or self.logit_bytes > self.max_logit_bytes:
            if not candidates:
                break
            victim = min(
                candidates,
                key=lambda item: (
                    1 if item.protected else 0,
                    self._lineage_last_used.get(item.lineage, item.last_used),
                    item.last_used,
                ),
            )
            old_bytes = int(victim.logits.nbytes)
            victim.logits = None
            if isinstance(victim, ParkedPrefixSnapshot):
                victim.heap_bytes = max(0, victim.heap_bytes - old_bytes)
                self._parked_heap_bytes = max(0, self._parked_heap_bytes - old_bytes)
            self.counters["logit_evictions"] += 1
            candidates.remove(victim)

    def stats(self) -> dict[str, Any]:
        arena_stats = (
            {} if self._host_arena is None else self._host_arena.stats()
        )
        return {
            **self.counters,
            "snapshot_entries": len(self._snapshots),
            "parked_entries": len(self._parked),
            "snapshot_limit": self.max_entries,
            "resident_bytes": self.resident_bytes,
            "resident_limit_bytes": int(self._limit_bytes or 0),
            "segment_count": len(self._segments),
            "segment_bytes": sum(segment.nbytes for segment in self._segments),
            "host_parking_enabled": self._host_arena is not None,
            "host_parking_reason": self._host_parking_reason,
            "host_limit_bytes": self._host_limit_bytes,
            "host_bytes": self.host_bytes,
            "host_committed_bytes": int(arena_stats.get("committed_bytes", 0)),
            "host_payload_bytes": int(arena_stats.get("payload_bytes", 0)),
            "host_heap_bytes": self._parked_heap_bytes,
            "host_slab_count": int(arena_stats.get("slab_count", 0)),
            "host_arena": arena_stats,
            "protected_entries": self.protected_entries,
            "protected_bytes": self.protected_bytes,
            "logit_entries": self.logit_entries,
            "logit_bytes": self.logit_bytes,
            "max_logit_entries": self.max_logit_entries,
            "max_logit_bytes": self.max_logit_bytes,
            "fallback_reasons": dict(self.fallback_reasons),
            "capture_skips": dict(self.capture_skips),
        }

    def note_fallback(self, reason: str) -> None:
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1

    def _skip(self, reason: str) -> None:
        self.capture_skips[reason] = self.capture_skips.get(reason, 0) + 1

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _new_lineage(self) -> int:
        self._lineage_clock += 1
        lineage = self._lineage_clock
        self._lineage_last_used[lineage] = self._tick()
        return lineage

    # -- lookup -----------------------------------------------------------

    def lookup(
        self, prompt_ids: Sequence[int], *, need_draft: bool,
        chunk_grid: tuple[int, int] | None = None,
        allow_exact: bool = False,
        need_logits: bool = False,
    ) -> PrefixLookup:
        """Deepest checkpoint that is a strict prefix of ``prompt_ids``.

        ``matched_tokens`` is the longest common prefix with any checkpoint,
        usable or not; a caller can capture there for the next branch.
        ``chunk_grid`` gives the regular stride and the final split before a
        wide tail. A deeper prompt end can turn that tail into a scalar append.
        With ``allow_exact`` an equal-length prompt-end checkpoint is returned
        as ``exact=True``; ``need_logits`` requires its raw logits payload,
        otherwise a greedy token-only payload is also usable.
        """

        self.counters["lookups"] += 1
        prompt = np.asarray(prompt_ids, dtype=np.int64)
        length = int(prompt.size)
        best: PrefixSnapshot | ParkedPrefixSnapshot | None = None
        exact_best: PrefixSnapshot | ParkedPrefixSnapshot | None = None
        matched = 0
        saw_depth_only = False
        exact_unusable = False
        boundary_mismatch = False
        for snapshot in (*self._snapshots, *self._parked):
            depth = snapshot.depth
            span = min(depth, length)
            equal = prompt[:span] == snapshot.tokens[:span]
            common = span if bool(equal.all()) else int(np.argmin(equal))
            matched = max(matched, common)
            if common == depth and depth == length:
                if not allow_exact:
                    continue
                if need_draft and not snapshot.has_draft:
                    exact_unusable = True
                    continue
                if snapshot.logits is None and snapshot.token_id is None:
                    exact_unusable = True
                    continue
                if need_logits and snapshot.logits is None:
                    exact_unusable = True
                    continue
                if exact_best is None or snapshot.last_used > exact_best.last_used:
                    exact_best = snapshot
                continue
            if common != depth or depth >= length:
                continue
            if chunk_grid is not None and snapshot.kind != "cohort":
                stride, final_split = chunk_grid
                if depth > final_split or (depth != final_split and depth % stride):
                    boundary_mismatch = True
                    continue
            if snapshot.kind == "divergence" and length - depth < MIN_BRANCH_SUFFIX_TOKENS:
                continue
            if need_draft and not snapshot.has_draft:
                saw_depth_only = True
                continue
            if best is None or (depth, snapshot.last_used) > (best.depth, best.last_used):
                best = snapshot
        if exact_best is not None:
            exact_best.last_used = self._tick()
            self._lineage_last_used[exact_best.lineage] = exact_best.last_used
            return PrefixLookup(exact_best, matched, None, exact=True)
        if best is None:
            reason = "draft_state_not_cached" if saw_depth_only else "no_cached_prefix"
            if boundary_mismatch and not saw_depth_only:
                reason = "prefill_boundary_mismatch"
            elif exact_unusable and not saw_depth_only:
                reason = "exact_payload_unavailable"
            return PrefixLookup(None, matched, reason)
        best.last_used = self._tick()
        self._lineage_last_used[best.lineage] = best.last_used
        return PrefixLookup(best, matched, None)

    def has_cohort_prefix(
        self,
        prompt_ids: Sequence[int],
        *,
        depth: int,
        need_draft: bool,
    ) -> bool:
        """Whether a usable checkpoint covers the cohort boundary without counting a lookup."""

        if self.closed:
            return False
        minimum = int(depth)
        prompt = np.asarray(prompt_ids, dtype=np.int64)
        length = int(prompt.size)
        if minimum <= 0 or length <= minimum:
            return False
        for snapshot in (*self._snapshots, *self._parked):
            snapshot_depth = int(snapshot.depth)
            if snapshot_depth < minimum or snapshot_depth >= length:
                continue
            if need_draft and not snapshot.has_draft:
                continue
            if bool(np.array_equal(prompt[:snapshot_depth], snapshot.tokens[:snapshot_depth])):
                return True
        return False

    # -- restore ----------------------------------------------------------

    def restore(
        self,
        snapshot: PrefixSnapshot | ParkedPrefixSnapshot,
        runner: Any,
        draft: Any | None,
    ) -> tuple[PrefixChain, int]:
        """Write ``snapshot`` into a freshly reset runner (and draft)."""

        target = target_planes(runner)
        drafts = None if draft is None else draft_planes(draft)
        self._check_layout(runner, target, drafts)
        if drafts is not None and not snapshot.has_draft:
            raise ValueError("checkpoint has no draft state")
        host_copied = 0
        if isinstance(snapshot, ParkedPrefixSnapshot):
            if drafts is None and any(spec[2] for spec in snapshot.segment_specs):
                # The parked row layout includes draft planes that this caller
                # cannot reconstruct; copy only the target planes in place.
                return self._restore_parked_direct(
                    snapshot, target, drafts, runner, draft
                )
            rehydrated, host_copied = self._rehydrate(snapshot, target, drafts)
            if rehydrated is None:
                return self._restore_parked_direct(
                    snapshot, target, drafts, runner, draft
                )
            snapshot = rehydrated
        copied = host_copied
        for segment in snapshot.segments:
            copied += segment.copy_to(target, drafts)
        offset = 0
        for buffer in runner.state.owned_buffers.values():
            self.runtime.memcpy(
                buffer.ptr, snapshot.recurrent.ptr + offset, buffer.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            offset += buffer.nbytes
        copied += offset
        runner.adopt_prefix_cursor(snapshot.depth, snapshot.ple_hash_states)
        if draft is not None:
            draft.adopt_prefix_position(snapshot.depth)
        chain = self._chain(snapshot.segments, snapshot.depth, snapshot.lineage)
        snapshot.last_used = self._tick()
        self._lineage_last_used[snapshot.lineage] = snapshot.last_used
        self._record_hit(snapshot)
        self.counters["reused_tokens"] += snapshot.depth
        self.counters["restore_bytes"] += copied
        return chain, copied

    def _restore_parked_direct(
        self,
        parked: ParkedPrefixSnapshot,
        target: Sequence[_Plane],
        drafts: Sequence[_Plane] | None,
        runner: Any,
        draft: Any | None,
    ) -> tuple[PrefixChain, int]:
        extent = parked.extent
        offset = 0
        copied = 0
        for start, end, has_draft, nbytes in parked.segment_specs:
            plane_offset = 0
            for plane in target:
                first, last = plane.units(start, end)
                size = (last - first) * plane.unit_bytes
                if size:
                    self.runtime.memcpy(
                        plane.base + first * plane.unit_bytes,
                        extent.ptr + offset + plane_offset,
                        size,
                        HipMemcpyKind.HOST_TO_DEVICE,
                    )
                    copied += size
                plane_offset += size
            if has_draft and drafts is not None:
                for plane in drafts:
                    first, last = plane.units(start, end)
                    size = (last - first) * plane.unit_bytes
                    if size:
                        self.runtime.memcpy(
                            plane.base + first * plane.unit_bytes,
                            extent.ptr + offset + plane_offset,
                            size,
                            HipMemcpyKind.HOST_TO_DEVICE,
                        )
                        copied += size
                    plane_offset += size
            expected_full = not (has_draft and drafts is None)
            if plane_offset > nbytes or (expected_full and plane_offset != nbytes):
                raise PrefixCacheUnsupported("parked checkpoint segment layout changed")
            offset += nbytes
        recurrent_offset = offset
        buffer_offset = 0
        for buffer in runner.state.owned_buffers.values():
            if buffer_offset + buffer.nbytes > parked.recurrent_bytes:
                raise PrefixCacheUnsupported("parked checkpoint recurrent layout changed")
            if buffer.nbytes:
                self.runtime.memcpy(
                    buffer.ptr,
                    extent.ptr + recurrent_offset + buffer_offset,
                    buffer.nbytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
                copied += buffer.nbytes
            buffer_offset += buffer.nbytes
        if buffer_offset != parked.recurrent_bytes:
            raise PrefixCacheUnsupported("parked checkpoint recurrent layout changed")
        runner.adopt_prefix_cursor(parked.depth, parked.ple_hash_states)
        if draft is not None:
            draft.adopt_prefix_position(parked.depth)
        parked.last_used = self._tick()
        self._lineage_last_used[parked.lineage] = parked.last_used
        self._record_hit(parked)
        self.counters["reused_tokens"] += parked.depth
        self.counters["restore_bytes"] += copied
        self.counters["host_restore_bytes"] += copied
        self.counters["host_direct_restores"] += 1
        return PrefixChain((), 0, parked.lineage), copied

    def _rehydrate(
        self,
        parked: ParkedPrefixSnapshot,
        target: Sequence[_Plane],
        drafts: Sequence[_Plane] | None,
    ) -> tuple[PrefixSnapshot | None, int]:
        needed = sum(spec[3] for spec in parked.segment_specs) + parked.recurrent_bytes
        if not self._make_room(needed, protected_parked={id(parked)}):
            return None, 0
        segments: list[_Segment] = []
        recurrent: DeviceBuffer | None = None
        copied = 0
        offset = 0
        try:
            for start, end, has_draft, nbytes in parked.segment_specs:
                segment = _Segment(
                    self.runtime,
                    start,
                    end,
                    target,
                    drafts if has_draft else None,
                )
                if segment.nbytes != nbytes:
                    segment.close()
                    raise PrefixCacheUnsupported("parked checkpoint segment layout changed")
                segments.append(segment)
                if segment.buffer is not None:
                    self.runtime.memcpy(
                        segment.buffer.ptr,
                        parked.extent.ptr + offset,
                        nbytes,
                        HipMemcpyKind.HOST_TO_DEVICE,
                    )
                    copied += nbytes
                offset += nbytes
            recurrent = _alloc_device(parked.recurrent_bytes, self.runtime)
            if parked.recurrent_bytes:
                self.runtime.memcpy(
                    recurrent.ptr,
                    parked.extent.ptr + offset,
                    parked.recurrent_bytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
                copied += parked.recurrent_bytes
        except Exception:
            for segment in segments:
                segment.close()
            if recurrent is not None:
                _free_device(recurrent, self.runtime)
            raise
        self._remove_parked(parked)
        snapshot = PrefixSnapshot(
            tokens=parked.tokens.copy(),
            depth=parked.depth,
            segments=tuple(segments),
            recurrent=recurrent,
            ple_hash_states=MappingProxyType(dict(parked.ple_hash_states)),
            previous_hidden=(
                None if parked.previous_hidden is None
                else np.array(parked.previous_hidden, dtype=np.float32, copy=True)
            ),
            kind=parked.kind,
            last_used=self._tick(),
            lineage=parked.lineage,
            logits=parked.logits,
            token_id=parked.token_id,
            hits=parked.hits,
            protected=parked.protected,
        )
        for segment in segments:
            self._segments.add(segment)
            segment.refs += 1
        self._snapshots.append(snapshot)
        self._lineage_last_used[snapshot.lineage] = snapshot.last_used
        self.counters["host_restores"] += 1
        self.counters["host_restore_bytes"] += copied
        return snapshot, copied

    # -- capture ----------------------------------------------------------

    def capture(
        self,
        tokens: Sequence[int],
        runner: Any,
        draft: Any | None,
        *,
        chain: PrefixChain,
        previous_hidden: np.ndarray | None,
        kind: str,
        logits: np.ndarray | None = None,
        token_id: int | None = None,
        shared: bool = False,
    ) -> tuple[PrefixChain, PrefixSnapshot | None, str | None]:
        """Checkpoint ``runner`` at ``len(tokens)``; extend ``chain``.

        Returns the row's new chain, the snapshot (or ``None``) and the reason
        a capture was skipped. A skip never affects the request.
        """

        depth = len(tokens)
        if int(runner.position) != depth or chain.depth > depth:
            self._skip("cursor_mismatch")
            return chain, None, "cursor_mismatch"
        if draft is not None and (
            int(draft.position) != depth or previous_hidden is None or not chain.has_draft
        ):
            draft = None
        token_array = np.asarray(tokens, dtype=np.int64)
        for snapshot in (*self._snapshots, *self._parked):
            if snapshot.depth == depth and np.array_equal(snapshot.tokens, token_array) and (
                draft is None or snapshot.has_draft
            ):
                snapshot.last_used = self._tick()
                self._lineage_last_used[snapshot.lineage] = snapshot.last_used
                self._assign_exact_payload(snapshot, logits, token_id)
                if shared:
                    self._protect(snapshot)
                self._skip("duplicate")
                return chain, None, "duplicate"
        target = target_planes(runner)
        drafts = None if draft is None else draft_planes(draft)
        self._check_layout(runner, target, drafts)
        recurrent_bytes = sum(
            buffer.nbytes for buffer in runner.state.owned_buffers.values()
        )
        new_segment_bytes = 0
        if depth > chain.depth:
            for plane in (*target, *(drafts or ())):
                first, last = plane.units(chain.depth, depth)
                new_segment_bytes += (last - first) * plane.unit_bytes
        if not self._make_room(new_segment_bytes + recurrent_bytes):
            self._skip("budget")
            return chain, None, "budget"
        segment = None
        recurrent = None
        try:
            if depth > chain.depth:
                segment = _Segment(self.runtime, chain.depth, depth, target, drafts)
                segment.copy_from(target, drafts)
            recurrent = _alloc_device(recurrent_bytes, self.runtime)
            offset = 0
            for buffer in runner.state.owned_buffers.values():
                if buffer.nbytes:
                    self.runtime.memcpy(
                        recurrent.ptr + offset, buffer.ptr, buffer.nbytes,
                        HipMemcpyKind.DEVICE_TO_DEVICE,
                    )
                offset += buffer.nbytes
        except Exception:
            if segment is not None:
                segment.close()
            if recurrent is not None:
                _free_device(recurrent, self.runtime)
            self._skip("device_alloc_failed")
            return chain, None, "device_alloc_failed"
        lineage = chain.lineage or self._new_lineage()
        segments = chain.segments + (() if segment is None else (segment,))
        if segment is not None:
            self._segments.add(segment)
        new_chain = self._chain(segments, depth, lineage)
        self.release_chain(chain)
        snapshot = PrefixSnapshot(
            tokens=token_array.copy(),
            depth=depth,
            segments=segments,
            recurrent=recurrent,
            ple_hash_states=MappingProxyType(dict(runner.ple_hash_states)),
            previous_hidden=(
                None if draft is None
                else np.array(previous_hidden, dtype=np.float32, copy=True)
            ),
            kind=str(kind),
            last_used=self._tick(),
            lineage=lineage,
        )
        for item in segments:
            item.refs += 1
        self._snapshots.append(snapshot)
        self._lineage_last_used[lineage] = snapshot.last_used
        self._assign_exact_payload(snapshot, logits, token_id)
        if shared:
            self._protect(snapshot)
        self.counters["captures"] += 1
        self.counters["capture_bytes"] += (0 if segment is None else segment.nbytes) + recurrent_bytes
        return new_chain, snapshot, None

    # -- ownership --------------------------------------------------------

    def _chain(
        self, segments: tuple[_Segment, ...], depth: int, lineage: int = 0
    ) -> PrefixChain:
        for segment in segments:
            segment.refs += 1
        return PrefixChain(segments, int(depth), int(lineage))

    def release_chain(self, chain: PrefixChain) -> None:
        for segment in chain.segments:
            self._unref(segment)
        chain.segments = ()
        chain.depth = 0
        chain.lineage = 0

    def _unref(self, segment: _Segment) -> None:
        segment.refs -= 1
        if segment.refs <= 0 and segment in self._segments:
            self._segments.discard(segment)
            segment.close()

    def _evict(self, snapshot: PrefixSnapshot) -> None:
        self._snapshots.remove(snapshot)
        _free_device(snapshot.recurrent, self.runtime)
        for segment in snapshot.segments:
            self._unref(segment)
        self.counters["evictions"] += 1

    def _evict_parked(self, parked: ParkedPrefixSnapshot) -> None:
        self._remove_parked(parked)
        self.counters["host_evictions"] += 1

    def _remove_parked(self, parked: ParkedPrefixSnapshot) -> None:
        self._parked.remove(parked)
        if self._host_arena is not None:
            self._host_arena.free(parked.extent)
        self._parked_heap_bytes -= parked.heap_bytes

    def _evict_oldest_parked_lineage(self, protected: set[int] | None = None) -> bool:
        protected_ids = protected or set()
        lineages: dict[int, list[ParkedPrefixSnapshot]] = {}
        for parked in self._parked:
            if id(parked) in protected_ids:
                continue
            lineages.setdefault(parked.lineage, []).append(parked)
        if not lineages:
            return False
        lineage = min(
            lineages,
            key=lambda key: (
                1 if any(item.protected for item in lineages[key]) else 0,
                self._lineage_last_used.get(key, 0),
                min(item.last_used for item in lineages[key]),
            ),
        )
        for parked in tuple(lineages[lineage]):
            self._evict_parked(parked)
        return True

    def _park_snapshot(
        self,
        snapshot: PrefixSnapshot,
        *,
        protected_parked: set[int] | None = None,
    ) -> bool:
        arena = self._host_arena
        if arena is None:
            return False
        segment_bytes = sum(segment.nbytes for segment in snapshot.segments)
        total_bytes = segment_bytes + snapshot.recurrent.nbytes
        new_heap = snapshot.tokens.nbytes + (
            0 if snapshot.previous_hidden is None else snapshot.previous_hidden.nbytes
        ) + (0 if snapshot.logits is None else int(snapshot.logits.nbytes))
        if total_bytes <= 0 or total_bytes + new_heap > self._host_limit_bytes:
            return False
        while True:
            effective = self._host_limit_bytes - (self._parked_heap_bytes + new_heap)
            try:
                extent = arena.allocate(total_bytes, capacity_bytes=effective)
                break
            except MemoryError:
                if not self._evict_oldest_parked_lineage(protected_parked):
                    return False
            except Exception:
                self.counters["host_park_failures"] += 1
                return False
        offset = 0
        try:
            for segment in snapshot.segments:
                if segment.buffer is not None:
                    arena.copy_device_to_host(
                        extent, segment.buffer.ptr, segment.nbytes, offset=offset
                    )
                offset += segment.nbytes
            if snapshot.recurrent.nbytes:
                arena.copy_device_to_host(
                    extent,
                    snapshot.recurrent.ptr,
                    snapshot.recurrent.nbytes,
                    offset=offset,
                )
        except Exception:
            try:
                arena.free(extent)
            except Exception:
                pass
            self.counters["host_park_failures"] += 1
            return False
        parked = ParkedPrefixSnapshot(
            tokens=snapshot.tokens,
            depth=snapshot.depth,
            segment_specs=tuple(
                (segment.start, segment.end, segment.has_draft, segment.nbytes)
                for segment in snapshot.segments
            ),
            _has_draft=snapshot.has_draft,
            recurrent_bytes=snapshot.recurrent.nbytes,
            ple_hash_states=MappingProxyType(dict(snapshot.ple_hash_states)),
            previous_hidden=snapshot.previous_hidden,
            kind=snapshot.kind,
            last_used=snapshot.last_used,
            lineage=snapshot.lineage,
            extent=extent,
            heap_bytes=new_heap,
            logits=snapshot.logits,
            token_id=snapshot.token_id,
            hits=snapshot.hits,
            protected=snapshot.protected,
        )
        self._snapshots.remove(snapshot)
        _free_device(snapshot.recurrent, self.runtime)
        for segment in snapshot.segments:
            self._unref(segment)
        self._parked.append(parked)
        self._parked_heap_bytes += new_heap
        self._lineage_last_used[snapshot.lineage] = snapshot.last_used
        self.counters["host_parks"] += 1
        self.counters["host_park_bytes"] += total_bytes
        return True

    def _make_room(
        self, nbytes: int, *, protected_parked: set[int] | None = None
    ) -> bool:
        # Evicting a checkpoint whose rows a live row still holds frees only its
        # private state; those rows stay until the row releases its chain.
        limit = self.limit_bytes
        held_by_snapshots: dict[_Segment, int] = {}
        for snapshot in self._snapshots:
            for segment in snapshot.segments:
                held_by_snapshots[segment] = held_by_snapshots.get(segment, 0) + 1
        pinned = sum(
            segment.nbytes for segment in self._segments
            if segment.refs > held_by_snapshots.get(segment, 0)
        )
        if pinned + nbytes > limit:
            # Evicting every checkpoint would still not make room; keep them.
            return False
        while self._snapshots and (
            self.resident_bytes + nbytes > limit or len(self._snapshots) >= self.max_entries
        ):
            victim = min(
                self._snapshots,
                key=lambda item: (
                    1 if item.protected else 0,
                    self._lineage_last_used.get(item.lineage, item.last_used),
                    item.last_used,
                    item.depth,
                ),
            )
            if self._park_snapshot(victim, protected_parked=protected_parked):
                continue
            self._evict(victim)
        return self.resident_bytes + nbytes <= limit and len(self._snapshots) < self.max_entries

    def _check_layout(self, runner, target, drafts) -> None:
        layout = (
            _layout(target),
            tuple(buffer.nbytes for buffer in runner.state.owned_buffers.values()),
            None if drafts is None else _layout(drafts),
        )
        if self._layout is None:
            self._layout = layout[:2]
            self._draft_layout = layout[2]
            return
        if layout[:2] != self._layout:
            raise PrefixCacheUnsupported("runner layout differs from cached checkpoints")
        if layout[2] is not None:
            if getattr(self, "_draft_layout", None) is None:
                self._draft_layout = layout[2]
            elif layout[2] != self._draft_layout:
                raise PrefixCacheUnsupported("draft layout differs from cached checkpoints")

    def clear(self) -> None:
        for snapshot in tuple(self._snapshots):
            self._evict(snapshot)
        for parked in tuple(self._parked):
            self._remove_parked(parked)

    def close(self) -> None:
        if self.closed:
            return
        self.clear()
        for segment in tuple(self._segments):
            segment.close()
        self._segments.clear()
        if self._host_arena is not None:
            self._host_arena.close()
        self.closed = True

__all__ = [
    "DEFAULT_HOST_PARK_CAP_BYTES",
    "MIN_BRANCH_SUFFIX_TOKENS",
    "MIN_CAPTURE_SPACING_TOKENS",
    "MIN_PREFIX_TOKENS",
    "ROOT_PREFIX_TOKENS",
    "ParkedPrefixSnapshot",
    "PrefixCacheUnsupported",
    "PrefixChain",
    "PrefixLookup",
    "PrefixSnapshot",
    "Qwen4ExpPrefixCache",
    "capture_targets",
    "default_host_park_limit_bytes",
    "default_limit_bytes",
    "draft_planes",
    "target_planes",
]
