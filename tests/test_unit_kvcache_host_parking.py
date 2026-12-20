"""Unit tests for the bounded pinned-host parking arena."""

from __future__ import annotations

import pytest

from hipengine.core.runtime import MemcpyKind
from hipengine.kvcache.host_parking import (
    HostParkingArena,
    HostParkingUnavailable,
)


class _HostRuntime:
    def __init__(self, *, capacity=1 << 20):
        self.memory = bytearray(capacity)
        self.top = 64
        self.live = {}
        self.allocations = 0
        self.frees = 0
        self.copies = []
        self.fail = False

    def host_malloc(self, nbytes):
        if self.fail:
            raise MemoryError("pinned allocation refused")
        size = int(nbytes)
        ptr = self.top
        self.top += (size + 63) // 64 * 64
        if self.top > len(self.memory):
            raise MemoryError("host memory exhausted")
        self.live[ptr] = size
        self.allocations += 1
        return ptr

    def host_free(self, ptr):
        address = int(ptr)
        if address not in self.live:
            raise RuntimeError("invalid host free")
        del self.live[address]
        self.frees += 1

    def memcpy(self, dst, src, nbytes, kind):
        self.copies.append((int(dst), int(src), int(nbytes), kind))
        self.memory[int(dst):int(dst) + int(nbytes)] = self.memory[
            int(src):int(src) + int(nbytes)
        ]


def test_arena_reuses_coalesced_spans_and_releases_empty_slabs() -> None:
    runtime = _HostRuntime()
    arena = HostParkingArena(
        runtime, capacity_bytes=8192, slab_bytes=8192, alignment=4096
    )
    first = arena.allocate(4096)
    second = arena.allocate(4096)
    assert first.ptr != second.ptr
    assert arena.committed_bytes == 8192 and arena.payload_bytes == 8192
    assert arena.slab_count == 1 and arena.active_extents == 2
    with pytest.raises(MemoryError):
        arena.allocate(1)

    arena.free(first)
    assert arena.committed_bytes == 8192 and arena.payload_bytes == 4096
    reused = arena.allocate(4096)
    assert reused.ptr == first.ptr
    assert arena.payload_bytes == 8192

    arena.free(second)
    arena.free(reused)
    assert arena.committed_bytes == 0 and arena.payload_bytes == 0
    assert arena.slab_count == 0 and arena.active_extents == 0
    assert not runtime.live
    assert runtime.allocations == runtime.frees == 1
    with pytest.raises(ValueError):
        arena.free(reused)
    arena.close()


def test_arena_honors_tighter_effective_capacity_and_copy_ranges() -> None:
    runtime = _HostRuntime()
    arena = HostParkingArena(
        runtime, capacity_bytes=16384, slab_bytes=4096, alignment=4096
    )
    extent = arena.allocate(4096)
    with pytest.raises(MemoryError):
        arena.allocate(4096, capacity_bytes=4096)
    second = arena.allocate(4096, capacity_bytes=8192)
    assert arena.committed_bytes == 8192
    arena.copy_device_to_host(extent, 100, 16, offset=8)
    arena.copy_host_to_device(200, extent, 32)
    assert runtime.copies == [
        (extent.ptr + 8, 100, 16, MemcpyKind.DEVICE_TO_HOST),
        (200, extent.ptr, 32, MemcpyKind.HOST_TO_DEVICE),
    ]
    with pytest.raises(ValueError):
        arena.copy_host_to_device(200, extent, 4096, offset=1)
    arena.free(extent)
    arena.free(second)
    assert not runtime.live
    arena.close()


def test_arena_reports_unavailable_runtime_and_allocation_failure() -> None:
    with pytest.raises(HostParkingUnavailable):
        HostParkingArena(object(), capacity_bytes=4096)
    runtime = _HostRuntime()
    runtime.fail = True
    arena = HostParkingArena(runtime, capacity_bytes=4096, slab_bytes=4096)
    with pytest.raises(MemoryError):
        arena.allocate(4096)
    assert arena.committed_bytes == 0 and not runtime.live
    arena.close()
