"""Bounded page-locked host arena for parked prefix-cache state.

The arena owns a small set of lazily committed pinned slabs and hands out
aligned extents from their free spans. Freeing an extent coalesces its span
with neighbours and releases an empty slab back to the runtime, so host memory
can shrink when parked sessions are evicted. The cache owns the byte budget;
this module only enforces the capacity passed to each allocation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hipengine.core.failure import is_device_fault, raise_all
from hipengine.core.runtime import MemcpyKind

DEFAULT_SLAB_BYTES = 64 << 20
DEFAULT_ALIGNMENT = 4096


class HostParkingUnavailable(RuntimeError):
    """The runtime has no pinned host allocation API."""


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


@dataclass(eq=False)
class HostExtent:
    """One active allocation inside a pinned slab."""

    ptr: int
    nbytes: int
    aligned_bytes: int
    slab: "_HostSlab"
    offset: int
    active: bool = True


@dataclass(eq=False)
class _HostSlab:
    slab_id: int
    ptr: int
    nbytes: int
    free: list[list[int]] = field(default_factory=list)
    extents: dict[int, HostExtent] = field(default_factory=dict)


class HostParkingArena:
    """Bounded pinned-host arena with coalescing free spans."""

    def __init__(
        self,
        runtime: Any,
        *,
        capacity_bytes: int,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        alignment: int = DEFAULT_ALIGNMENT,
    ) -> None:
        if not callable(getattr(runtime, "host_malloc", None)) or not callable(
            getattr(runtime, "host_free", None)
        ):
            raise HostParkingUnavailable("runtime does not expose host_malloc/host_free")
        if int(capacity_bytes) < 0:
            raise ValueError("host arena capacity must be non-negative")
        if int(slab_bytes) <= 0:
            raise ValueError("host arena slab size must be positive")
        if int(alignment) <= 0:
            raise ValueError("host arena alignment must be positive")
        self.runtime = runtime
        self.capacity_bytes = int(capacity_bytes)
        self.slab_bytes = int(slab_bytes)
        self.alignment = int(alignment)
        self._slabs: list[_HostSlab] = []
        self._next_slab_id = 0
        self._committed_bytes = 0
        self._payload_bytes = 0
        self._allocations = 0
        self._frees = 0
        self._slab_releases = 0
        self.closed = False

    # -- accounting -------------------------------------------------------

    @property
    def committed_bytes(self) -> int:
        return self._committed_bytes

    @property
    def payload_bytes(self) -> int:
        return self._payload_bytes

    @property
    def slab_count(self) -> int:
        return len(self._slabs)

    @property
    def active_extents(self) -> int:
        return sum(len(slab.extents) for slab in self._slabs)

    def stats(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "committed_bytes": self._committed_bytes,
            "payload_bytes": self._payload_bytes,
            "slab_bytes": self.slab_bytes,
            "slab_count": len(self._slabs),
            "active_extents": self.active_extents,
            "allocations": self._allocations,
            "frees": self._frees,
            "slab_releases": self._slab_releases,
        }

    # -- allocation -------------------------------------------------------

    def allocate(
        self,
        nbytes: int,
        *,
        capacity_bytes: int | None = None,
    ) -> HostExtent:
        """Allocate an extent, optionally under a tighter effective capacity."""

        if self.closed:
            raise RuntimeError("host arena is closed")
        requested = int(nbytes)
        if requested <= 0:
            raise ValueError("host extent size must be positive")
        aligned = _align_up(requested, self.alignment)
        limit = self.capacity_bytes if capacity_bytes is None else min(
            self.capacity_bytes, int(capacity_bytes)
        )
        if limit < 0 or aligned > limit or self._committed_bytes > limit:
            raise MemoryError("host arena capacity exhausted")

        best: tuple[int, _HostSlab, int] | None = None
        for slab in self._slabs:
            for index, (offset, size) in enumerate(slab.free):
                if size < aligned:
                    continue
                slack = size - aligned
                if best is None or slack < best[0]:
                    best = (slack, slab, index)
        if best is not None:
            _slack, slab, index = best
            offset, size = slab.free[index]
            if size == aligned:
                slab.free.pop(index)
            else:
                slab.free[index] = [offset + aligned, size - aligned]
            extent = HostExtent(
                ptr=slab.ptr + offset,
                nbytes=requested,
                aligned_bytes=aligned,
                slab=slab,
                offset=offset,
            )
            slab.extents[offset] = extent
            self._payload_bytes += requested
            self._allocations += 1
            return extent

        remaining = limit - self._committed_bytes
        if remaining < aligned:
            raise MemoryError("host arena capacity exhausted")
        slab_size = min(max(self.slab_bytes, aligned), remaining)
        slab_size = (slab_size // self.alignment) * self.alignment
        if slab_size < aligned:
            slab_size = aligned
        if slab_size > remaining:
            raise MemoryError("host arena capacity exhausted")
        ptr = self._allocate_host(slab_size)
        slab = _HostSlab(
            slab_id=self._next_slab_id,
            ptr=ptr,
            nbytes=slab_size,
            free=[[0, slab_size]],
        )
        self._next_slab_id += 1
        self._slabs.append(slab)
        self._committed_bytes += slab_size
        offset, size = slab.free.pop(0)
        if size > aligned:
            slab.free.append([offset + aligned, size - aligned])
        extent = HostExtent(
            ptr=slab.ptr + offset,
            nbytes=requested,
            aligned_bytes=aligned,
            slab=slab,
            offset=offset,
        )
        slab.extents[offset] = extent
        self._payload_bytes += requested
        self._allocations += 1
        return extent

    def free(self, extent: HostExtent) -> None:
        """Release one extent and return an empty slab to the runtime.

        If the runtime refuses the slab, the extent is still active and a second call tries again.
        """

        if not isinstance(extent, HostExtent):
            raise TypeError("host arena free requires a HostExtent")
        if not extent.active:
            raise ValueError("host extent has already been freed")
        slab = extent.slab
        if (
            not any(item is slab for item in self._slabs)
            or slab.extents.get(extent.offset) is not extent
        ):
            raise ValueError("host extent is not owned by this arena")
        if len(slab.extents) == 1:
            self._return(slab)
        del slab.extents[extent.offset]
        extent.active = False
        self._payload_bytes -= extent.nbytes
        self._frees += 1
        spans = sorted([*slab.free, [extent.offset, extent.aligned_bytes]])
        merged: list[list[int]] = []
        for offset, size in spans:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                merged[-1][1] += size
            else:
                merged.append([offset, size])
        slab.free = merged

    def _return(self, slab: _HostSlab) -> None:
        """Give a slab back to the runtime. After a device fault it may be free already: it still counts as
        committed, and nobody uses or frees it again."""

        try:
            self._free_host(slab.ptr)
        except Exception as error:
            if is_device_fault(error):
                self._slabs.remove(slab)
            raise
        self._slabs.remove(slab)
        self._committed_bytes -= slab.nbytes
        self._slab_releases += 1

    # -- copies -----------------------------------------------------------

    def _check_range(self, extent: HostExtent, offset: int, nbytes: int) -> None:
        if not extent.active:
            raise ValueError("host extent has been freed")
        start = int(offset)
        count = int(nbytes)
        if start < 0 or count < 0 or start + count > extent.nbytes:
            raise ValueError("host extent copy is out of bounds")

    def copy_device_to_host(
        self,
        extent: HostExtent,
        device_ptr: int,
        nbytes: int,
        *,
        offset: int = 0,
    ) -> None:
        self._check_range(extent, offset, nbytes)
        if int(nbytes) == 0:
            return
        self.runtime.memcpy(
            extent.ptr + int(offset),
            int(device_ptr),
            int(nbytes),
            MemcpyKind.DEVICE_TO_HOST,
        )

    def copy_host_to_device(
        self,
        device_ptr: int,
        extent: HostExtent,
        nbytes: int,
        *,
        offset: int = 0,
    ) -> None:
        self._check_range(extent, offset, nbytes)
        if int(nbytes) == 0:
            return
        self.runtime.memcpy(
            int(device_ptr),
            extent.ptr + int(offset),
            int(nbytes),
            MemcpyKind.HOST_TO_DEVICE,
        )

    # -- lifetime ---------------------------------------------------------

    def _allocate_host(self, nbytes: int) -> int:
        try:
            ptr = int(self.runtime.host_malloc(int(nbytes)))
        except HostParkingUnavailable:
            raise
        except Exception as exc:
            raise MemoryError(
                f"pinned host allocation of {int(nbytes)} bytes failed: {exc}"
            ) from exc
        if ptr <= 0:
            raise MemoryError("pinned host allocation returned a null pointer")
        return ptr

    def _free_host(self, ptr: int) -> None:
        self.runtime.host_free(int(ptr))

    def close(self) -> None:
        """Give every slab back. A second call tries those that the runtime has refused."""

        self.closed = True
        self._payload_bytes, failed = 0, []
        for slab in tuple(self._slabs):
            for extent in slab.extents.values():
                extent.active = False
            slab.extents.clear()
            try:
                self._return(slab)
            except Exception as error:
                failed.append(error)
        raise_all(failed)


__all__ = [
    "DEFAULT_ALIGNMENT",
    "DEFAULT_SLAB_BYTES",
    "HostExtent",
    "HostParkingArena",
    "HostParkingUnavailable",
]
