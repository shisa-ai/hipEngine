"""Torch-free HIP memory helpers.

No HIP library is loaded on import. Allocation/copy helpers load the runtime lazily only when
called.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from threading import Lock

from hipengine.core.hip import get_hip_runtime
from hipengine.core.runtime import DeviceRuntime, MemcpyKind


@dataclass(frozen=True)
class DeviceBuffer:
    ptr: int
    nbytes: int

    def __post_init__(self) -> None:
        if self.ptr < 0:
            raise ValueError("device pointer must be non-negative")
        if self.nbytes < 0:
            raise ValueError("buffer size must be non-negative")


class DeviceMemoryArena:
    """One owning device allocation with aligned non-owning buffer views."""

    def __init__(
        self,
        owner: DeviceBuffer,
        *,
        runtime: DeviceRuntime,
        alignment: int = 4096,
    ) -> None:
        if owner.ptr == 0 or owner.nbytes <= 0:
            raise ValueError("device arena owner must be a non-empty allocation")
        self.owner = owner
        self.runtime = runtime
        self.alignment = _validate_alignment(alignment)
        self._offset = 0
        self.requested_bytes = 0
        self.allocation_count = 0
        self._active: dict[int, int] = {}
        self.closed = False

    @classmethod
    def create(
        cls,
        capacity_bytes: int,
        *,
        runtime: DeviceRuntime | None = None,
        alignment: int = 4096,
    ) -> "DeviceMemoryArena":
        parsed_alignment = _validate_alignment(alignment)
        capacity = _align_up(_validate_allocation_size(capacity_bytes), parsed_alignment)
        selected_runtime = runtime or get_hip_runtime()
        owner = malloc(capacity, runtime=selected_runtime)
        return cls(owner, runtime=selected_runtime, alignment=parsed_alignment)

    @property
    def capacity_bytes(self) -> int:
        return int(self.owner.nbytes)

    @property
    def used_bytes(self) -> int:
        return self._offset

    def allocate(self, nbytes: int) -> DeviceBuffer:
        if self.closed:
            raise RuntimeError("device arena is closed")
        size = _validate_allocation_size(nbytes)
        offset = _align_up(self._offset, self.alignment)
        end = offset + size
        if end > self.capacity_bytes:
            raise MemoryError(
                f"device arena capacity {self.capacity_bytes} cannot fit "
                f"{size} bytes at aligned offset {offset}"
            )
        view = DeviceBuffer(ptr=int(self.owner.ptr) + offset, nbytes=size)
        self._offset = end
        self.requested_bytes += size
        self.allocation_count += 1
        self._active[view.ptr] = size
        return view

    def owns(self, buffer: DeviceBuffer) -> bool:
        start = int(self.owner.ptr)
        end = start + int(self.owner.nbytes)
        return start <= int(buffer.ptr) and int(buffer.ptr) + int(buffer.nbytes) <= end

    def release(self, buffer: DeviceBuffer) -> None:
        """Release one logical view without freeing its shared HIP owner."""

        expected = self._active.pop(int(buffer.ptr), None)
        if expected is not None and expected != int(buffer.nbytes):
            raise ValueError("device arena view size does not match its allocation")

    def rewind(self) -> None:
        """Reuse the allocation from the start, invalidating every live view.

        Keeps the same HIP owner instead of freeing and reallocating it, which
        is what makes a per-call bump region cheap. Only valid when the caller
        holds no outstanding views from the previous region.
        """
        if self.closed:
            raise RuntimeError("device arena is closed")
        self._offset = 0
        self.requested_bytes = 0
        self.allocation_count = 0
        self._active.clear()

    def close(self) -> None:
        if self.closed:
            return
        free(self.owner, runtime=self.runtime)
        self._active.clear()
        self.closed = True


def malloc(nbytes: int, *, runtime: DeviceRuntime | None = None) -> DeviceBuffer:
    runtime = runtime or get_hip_runtime()
    ptr = runtime.malloc(nbytes)
    buffer = DeviceBuffer(ptr=ptr, nbytes=nbytes)
    _MEMORY_STATS.record_malloc(buffer)
    return buffer


def free(buffer: DeviceBuffer, *, runtime: DeviceRuntime | None = None) -> None:
    runtime = runtime or get_hip_runtime()
    runtime.free(buffer.ptr)
    _MEMORY_STATS.record_free(buffer)


def copy_host_to_device(
    buffer: DeviceBuffer,
    host_ptr: int,
    nbytes: int | None = None,
    *,
    runtime: DeviceRuntime | None = None,
) -> None:
    runtime = runtime or get_hip_runtime()
    count = buffer.nbytes if nbytes is None else nbytes
    _check_copy_size(count, buffer.nbytes)
    runtime.memcpy(buffer.ptr, host_ptr, count, MemcpyKind.HOST_TO_DEVICE)


def enqueue_host_to_device(
    buffer: DeviceBuffer,
    host_ptr: int,
    nbytes: int | None = None,
    *,
    stream: int = 0,
    runtime: DeviceRuntime | None = None,
) -> None:
    """Enqueue a H2D upload on ``stream`` without draining queued work.

    ``copy_host_to_device`` uses the synchronous ``hipMemcpy``, which waits for
    every kernel already enqueued on the stream. A caller that reads the result
    immediately wants that; a caller whose copy is only a staging step in the
    middle of a forward pass does not -- it stalls the host and starves the
    device behind it (measured: a sync copy behind a deep queue costs
    milliseconds of host time, an enqueued one ~11 us,
    ``scratch/d8_async_h2d_screen.py``).

    Ordering against later readers on the same stream is what makes the data
    visible to kernels launched after this call. The host source may be a
    temporary pageable allocation: ROCm stages pageable memory during the call,
    so no reference needs to outlive it (covered by
    ``test_enqueue_host_to_device_consumes_a_temporary_pageable_source``).
    """

    runtime = runtime or get_hip_runtime()
    count = buffer.nbytes if nbytes is None else nbytes
    _check_copy_size(count, buffer.nbytes)
    runtime.memcpy_async(buffer.ptr, host_ptr, count, MemcpyKind.HOST_TO_DEVICE, stream)


def copy_host_array_to_device(
    buffer: DeviceBuffer,
    array: object,
    nbytes: int | None = None,
    *,
    runtime: DeviceRuntime | None = None,
) -> None:
    """Upload a contiguous array while retaining its owner through the copy.

    Unlike passing ``host_array_ptr(temporary)`` to the pointer-only API, the
    array argument remains alive until the synchronous H2D copy returns. This
    helper adds no device-wide synchronization and is not an async upload API.
    The default size is the source size, not the possibly padded destination.
    """
    count = _host_array_copy_size(buffer, array, nbytes)
    copy_host_to_device(buffer, host_array_ptr(array), count, runtime=runtime)


def enqueue_host_array_to_device(
    buffer: DeviceBuffer,
    array: object,
    nbytes: int | None = None,
    *,
    stream: int = 0,
    runtime: DeviceRuntime | None = None,
) -> None:
    """:func:`copy_host_array_to_device` for a reader that follows on ``stream``.

    The array is consumed before the call returns (:func:`enqueue_host_to_device`).
    """
    count = _host_array_copy_size(buffer, array, nbytes)
    enqueue_host_to_device(buffer, host_array_ptr(array), count, stream=stream, runtime=runtime)


def _host_array_copy_size(buffer: DeviceBuffer, array: object, nbytes: int | None) -> int:
    flags = getattr(array, "flags", None)
    if not getattr(flags, "c_contiguous", False):
        raise ValueError("host upload requires a C-contiguous array")
    source_size = int(getattr(array, "nbytes"))
    count = source_size if nbytes is None else nbytes
    _check_copy_size(count, source_size)
    _check_copy_size(count, buffer.nbytes)
    return count


def copy_device_to_host(
    host_ptr: int,
    buffer: DeviceBuffer,
    nbytes: int | None = None,
    *,
    runtime: DeviceRuntime | None = None,
) -> None:
    runtime = runtime or get_hip_runtime()
    count = buffer.nbytes if nbytes is None else nbytes
    _check_copy_size(count, buffer.nbytes)
    runtime.memcpy(host_ptr, buffer.ptr, count, MemcpyKind.DEVICE_TO_HOST)


def host_array_ptr(array: object) -> int:
    """Return a ctypes pointer address for contiguous array-like objects.

    NumPy arrays expose ``ctypes.data``; this helper avoids importing NumPy in core modules.
    """

    ctypes_view = getattr(array, "ctypes", None)
    data = getattr(ctypes_view, "data", None)
    if data is None:
        raise TypeError("object does not expose a ctypes.data pointer")
    return int(data)


def host_buffer_ptr(buffer: ctypes.Array) -> int:
    return int(ctypes.addressof(buffer))


def memory_stats() -> dict[str, int]:
    """Return process-local hipEngine device allocation counters.

    The counters cover allocations made through :func:`malloc`, which is the
    torch-free path used by hipEngine runtime/model buffers, plus the physical
    device bytes committed into a stable-address VMM arena (see
    :func:`record_device_commit`).  They do not include allocations made
    internally by HIP/AOTriton libraries, and they never count a VMM address
    reservation, which is not physical memory.  They do preserve a real
    high-water mark for hipEngine-owned device memory even after temporary
    workspaces are released.
    """

    return _MEMORY_STATS.snapshot()


def record_device_commit(ptr: int, nbytes: int) -> None:
    """Record the physical device bytes committed into a stable-address arena.

    :class:`hipengine.core.virtual_memory.VirtualMemoryBuffer` maps physical
    granules into a reserved address range. Those granules are real device
    memory but are not allocated through :func:`malloc`, so without this they
    are invisible to the allocation counters. Calling this with an increasing
    ``nbytes`` for a stable ``ptr`` updates the live size in place; ``nbytes``
    of zero releases the record. The address reservation itself is never
    recorded because it is not physical.
    """

    _MEMORY_STATS.record_commit(int(ptr), int(nbytes))


def live_allocation_histogram(*, min_bytes: int = 0) -> dict[str, int]:
    """Summarize currently live tracked allocations at or above ``min_bytes``.

    Returns the allocation count, their total bytes, and the largest single
    allocation. Capacity campaigns use this to attribute a whole-card peak to
    concrete resident buffers instead of inferring from counters alone.
    """

    if min_bytes < 0:
        raise ValueError("min_bytes must be non-negative")
    return _MEMORY_STATS.live_histogram(min_bytes=min_bytes)


def reset_memory_stats() -> None:
    """Reset counters while preserving currently live tracked allocations."""

    _MEMORY_STATS.reset()


@dataclass
class _MemoryStats:
    current_allocated_bytes: int = 0
    peak_allocated_bytes: int = 0
    total_allocated_bytes: int = 0
    total_freed_bytes: int = 0
    active_allocations: int = 0
    peak_allocations: int = 0


class _MemoryStatsTracker:
    def __init__(self) -> None:
        self._lock = Lock()
        self._live: dict[int, int] = {}
        self._stats = _MemoryStats()

    def record_malloc(self, buffer: DeviceBuffer) -> None:
        if buffer.ptr == 0 or buffer.nbytes <= 0:
            return
        with self._lock:
            old_nbytes = self._live.get(buffer.ptr)
            if old_nbytes is not None:
                self._stats.current_allocated_bytes -= old_nbytes
                self._stats.active_allocations -= 1
            self._live[buffer.ptr] = int(buffer.nbytes)
            self._stats.current_allocated_bytes += int(buffer.nbytes)
            self._stats.total_allocated_bytes += int(buffer.nbytes)
            self._stats.active_allocations += 1
            self._stats.peak_allocated_bytes = max(
                self._stats.peak_allocated_bytes,
                self._stats.current_allocated_bytes,
            )
            self._stats.peak_allocations = max(self._stats.peak_allocations, self._stats.active_allocations)

    def record_commit(self, ptr: int, nbytes: int) -> None:
        """Record or release the physical commitment of a stable-address arena.

        A growing VMM arena calls this repeatedly with the same ``ptr`` and a
        larger ``nbytes``; the live size is updated in place and only the delta
        moves the cumulative totals. ``nbytes`` of zero releases the record.
        """

        base = int(ptr)
        size = int(nbytes)
        if base == 0:
            return
        with self._lock:
            old_nbytes = self._live.get(base)
            if size <= 0:
                if old_nbytes is None:
                    return
                self._live.pop(base, None)
                self._stats.current_allocated_bytes -= old_nbytes
                self._stats.total_freed_bytes += old_nbytes
                self._stats.active_allocations -= 1
                if self._stats.current_allocated_bytes < 0 or self._stats.active_allocations < 0:
                    self._stats.current_allocated_bytes = max(0, self._stats.current_allocated_bytes)
                    self._stats.active_allocations = max(0, self._stats.active_allocations)
                return
            if old_nbytes is not None:
                self._stats.current_allocated_bytes -= old_nbytes
            else:
                self._stats.active_allocations += 1
            delta = size - (0 if old_nbytes is None else old_nbytes)
            self._live[base] = size
            self._stats.current_allocated_bytes += size
            if delta > 0:
                self._stats.total_allocated_bytes += delta
            elif delta < 0:
                self._stats.total_freed_bytes += -delta
            self._stats.peak_allocated_bytes = max(
                self._stats.peak_allocated_bytes,
                self._stats.current_allocated_bytes,
            )
            self._stats.peak_allocations = max(
                self._stats.peak_allocations, self._stats.active_allocations
            )

    def record_free(self, buffer: DeviceBuffer) -> None:
        if buffer.ptr == 0:
            return
        with self._lock:
            nbytes = self._live.pop(buffer.ptr, None)
            if nbytes is None:
                return
            self._stats.current_allocated_bytes -= nbytes
            self._stats.total_freed_bytes += nbytes
            self._stats.active_allocations -= 1
            if self._stats.current_allocated_bytes < 0 or self._stats.active_allocations < 0:
                # Defensive clamp; this should not happen with tracked pointers.
                self._stats.current_allocated_bytes = max(0, self._stats.current_allocated_bytes)
                self._stats.active_allocations = max(0, self._stats.active_allocations)

    def reset(self) -> None:
        with self._lock:
            current = sum(self._live.values())
            active = len(self._live)
            self._stats = _MemoryStats(
                current_allocated_bytes=current,
                peak_allocated_bytes=current,
                total_allocated_bytes=0,
                total_freed_bytes=0,
                active_allocations=active,
                peak_allocations=active,
            )

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats.__dict__)

    def live_histogram(self, *, min_bytes: int) -> dict[str, int | list[list[int]]]:
        with self._lock:
            sizes = [nbytes for nbytes in self._live.values() if nbytes >= min_bytes]
        counts: dict[int, int] = {}
        for nbytes in sizes:
            counts[nbytes] = counts.get(nbytes, 0) + 1
        top = sorted(counts.items(), key=lambda item: (-item[0] * item[1]))[:12]
        return {
            "allocation_count": len(sizes),
            "total_bytes": sum(sizes),
            "largest_bytes": max(sizes, default=0),
            "top_sizes": [[nbytes, count] for nbytes, count in top],
        }


_MEMORY_STATS = _MemoryStatsTracker()


def _validate_alignment(alignment: int) -> int:
    parsed = int(alignment)
    if parsed <= 0 or parsed & (parsed - 1):
        raise ValueError("alignment must be a positive power of two")
    return parsed


def _validate_allocation_size(nbytes: int) -> int:
    parsed = int(nbytes)
    if parsed <= 0:
        raise ValueError("allocation size must be positive")
    return parsed


def _align_up(value: int, alignment: int) -> int:
    return (int(value) + int(alignment) - 1) // int(alignment) * int(alignment)


def _check_copy_size(nbytes: int, capacity: int) -> None:
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    if nbytes > capacity:
        raise ValueError(f"copy size {nbytes} exceeds device buffer size {capacity}")
