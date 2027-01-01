"""Lazy ctypes wrapper for the HIP runtime.

Importing this module does not load ``libamdhip64.so`` and does not call the GPU. The shared
library is loaded only when ``get_hip_runtime()`` or ``HipRuntime.load()`` is called.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from hipengine.core.gpu_stall import StallGuard
from hipengine.core.runtime import MemcpyKind

_LOG = logging.getLogger(__name__)
HIP_SUCCESS: Final[int] = 0
# hipErrorNotReady: a poll answer ("the event is still in flight"), not a
# failure. `HipRuntime.event_query` treats it as False instead of raising.
_HIP_ERROR_NOT_READY: Final[int] = 600
HIP_HOST_REGISTER_MAPPED: Final[int] = 0x02
DEFAULT_HIP_LIBRARY: Final[str] = "libamdhip64.so"
HIP_GRAPH_NODE_TYPE_KERNEL: Final[int] = 0
HIP_GRAPH_NODE_TYPE_MEMCPY: Final[int] = 1


class HipDim3(ctypes.Structure):
    """ctypes layout of HIP's three-uint ``dim3`` value."""

    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class HipKernelNodeParams(ctypes.Structure):
    """ctypes layout of ``hipKernelNodeParams`` from ``hip_runtime_api.h``."""

    # Keep the declaration order from ROCm's hip_runtime_api.h. It differs
    # from CUDA's historical presentation and is ABI-significant on ROCm.
    _fields_ = [
        ("blockDim", HipDim3),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
        ("func", ctypes.c_void_p),
        ("gridDim", HipDim3),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("sharedMemBytes", ctypes.c_uint),
    ]


HipMemcpyKind = MemcpyKind


class HipPos(ctypes.Structure):
    """ctypes layout of HIP's ``hipPos`` value."""

    _fields_ = [("x", ctypes.c_size_t), ("y", ctypes.c_size_t), ("z", ctypes.c_size_t)]


class HipPitchedPtr(ctypes.Structure):
    """ctypes layout of HIP's ``hipPitchedPtr`` value."""

    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("pitch", ctypes.c_size_t),
        ("xsize", ctypes.c_size_t),
        ("ysize", ctypes.c_size_t),
    ]


class HipExtent(ctypes.Structure):
    """ctypes layout of HIP's ``hipExtent`` value."""

    _fields_ = [("width", ctypes.c_size_t), ("height", ctypes.c_size_t), ("depth", ctypes.c_size_t)]


class HipMemcpy3DParms(ctypes.Structure):
    """ctypes layout of ``hipMemcpy3DParms`` from ``driver_types.h``.

    Field order follows ROCm's header exactly (ABI-significant): ``srcArray``,
    ``srcPos``, ``srcPtr``, ``dstArray``, ``dstPos``, ``dstPtr``, ``extent``,
    ``kind``. Used by ``hipGraphMemcpyNodeGetParams`` to read back the copy a
    captured memcpy node will perform.
    """

    _fields_ = [
        ("srcArray", ctypes.c_void_p),
        ("srcPos", HipPos),
        ("srcPtr", HipPitchedPtr),
        ("dstArray", ctypes.c_void_p),
        ("dstPos", HipPos),
        ("dstPtr", HipPitchedPtr),
        ("extent", HipExtent),
        ("kind", ctypes.c_int),
    ]


HIP_ERROR_OUT_OF_MEMORY = 2


class HipError(RuntimeError):
    """Raised when a HIP runtime call returns a non-success code."""

    def __init__(self, code: int, message: str):
        self.code = int(code)
        super().__init__(f"HIP error {self.code}: {message}")


# ``hipMemcpy`` pins ordinary host pages for each 32 MiB of a large copy. With another GPU busy in
# a second process, the device has read such pages after they were unmapped: the copy reported
# success and left up to 32 MiB of a weight wrong. Copies of 64 KiB or more go through a buffer
# that stays page-locked instead; smaller ones were never seen to fail and keep the direct call.
_PAGEABLE_COPY_DIRECT_BYTES = 64 * 1024
_COPY_STAGING_BYTES = 32 * 1024 * 1024


@dataclass
class HipRuntime:
    """Loaded HIP runtime library with typed entry points."""

    library: ctypes.CDLL
    # Wraps every call that can block on the GPU; see hipengine/core/gpu_stall.py. Which calls block
    # was measured with work pending, because the HIP header does not say so for most of them.
    # tests/test_unit_gpu_stall.py fails when a new HIP call is neither guarded nor listed there.
    stall_guard: StallGuard = field(default_factory=StallGuard, repr=False, compare=False)
    _zero_free_devices: set[str] = field(default_factory=set, init=False, repr=False, compare=False)
    # Host ranges the caller page-locked, by start address; copies from them need no staging.
    _pinned_ranges: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    # Owners of memory that they can do without, such as stored prompts. When an allocation fails,
    # each is asked to free some, and returns whether it did.
    reclaimers: list[Callable[[], bool]] = field(default_factory=list, init=False, repr=False, compare=False)
    _copy_staging_ptr: int = field(default=0, init=False, repr=False, compare=False)
    _copy_staging_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False)

    @classmethod
    def load(cls, path: str = DEFAULT_HIP_LIBRARY) -> "HipRuntime":
        runtime = cls(ctypes.CDLL(path))
        runtime._configure()
        return runtime

    def malloc(self, nbytes: int) -> int:
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        ptr = ctypes.c_void_p()
        while True:
            result = self.library.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes))
            if int(result) == HIP_SUCCESS:
                return 0 if ptr.value is None else int(ptr.value)
            # A failed hipMalloc leaves HIP's sticky last error set; compiled
            # launchers return hipGetLastError(), so a handled shortage would
            # otherwise fail the next kernel launch on another allocation.
            clear = getattr(self.library, "hipGetLastError", None)
            if callable(clear):
                clear()
            if int(result) != HIP_ERROR_OUT_OF_MEMORY or not any(
                    reclaim() for reclaim in tuple(self.reclaimers)):
                break
        self.check(result)
        return 0 if ptr.value is None else int(ptr.value)

    def free(self, ptr: int) -> None:
        with self.stall_guard:  # hipFree waits for work that uses the allocation
            result = self.library.hipFree(ctypes.c_void_p(ptr))
        self.check(result)

    def host_malloc(self, nbytes: int, *, coherent: bool = False) -> int:
        """Allocate page-locked host storage for asynchronous transfers.

        ``coherent`` lets a running kernel and the CPU see each other's writes.
        """
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        ptr = ctypes.c_void_p()
        self.check(self.library.hipHostMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes),
                                               ctypes.c_uint(0x40000000 if coherent else 0)))
        self._pinned_ranges[int(ptr.value)] = nbytes
        return int(ptr.value)

    def host_free(self, ptr: int) -> None:
        """Release storage allocated by host_malloc, after its last transfer."""
        with self.stall_guard:
            self.check(self.library.hipHostFree(ctypes.c_void_p(ptr)))
        self._pinned_ranges.pop(ptr, None)

    def host_register(self, ptr: int, nbytes: int, *, flags: int = 0) -> None:
        """Page-lock a host range and optionally map it into the device address space."""

        if ptr <= 0:
            raise ValueError("ptr must be positive")
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        self.check(
            self.library.hipHostRegister(
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(nbytes),
                ctypes.c_uint(flags),
            )
        )
        self._pinned_ranges[ptr] = nbytes

    def host_unregister(self, ptr: int) -> None:
        if ptr <= 0:
            raise ValueError("ptr must be positive")
        with self.stall_guard:
            self.check(self.library.hipHostUnregister(ctypes.c_void_p(ptr)))
        self._pinned_ranges.pop(ptr, None)

    def host_get_device_pointer(self, ptr: int, *, flags: int = 0) -> int:
        """Return the device-visible address for a registered mapped host range."""

        if ptr <= 0:
            raise ValueError("ptr must be positive")
        device_ptr = ctypes.c_void_p()
        self.check(
            self.library.hipHostGetDevicePointer(
                ctypes.byref(device_ptr),
                ctypes.c_void_p(ptr),
                ctypes.c_uint(flags),
            )
        )
        return 0 if device_ptr.value is None else int(device_ptr.value)

    def memcpy(self, dst: int, src: int, nbytes: int, kind: HipMemcpyKind | int) -> None:
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        direction = int(kind)
        if nbytes >= _PAGEABLE_COPY_DIRECT_BYTES and direction in (
            HipMemcpyKind.HOST_TO_DEVICE, HipMemcpyKind.DEVICE_TO_HOST
        ):
            upload = direction == HipMemcpyKind.HOST_TO_DEVICE
            if not self._is_pinned(src if upload else dst, nbytes):
                self._memcpy_staged(dst, src, nbytes, direction, upload=upload)
                return
        self._memcpy_direct(dst, src, nbytes, direction)

    def _is_pinned(self, ptr: int, nbytes: int) -> bool:
        return any(
            start <= ptr and ptr + nbytes <= start + size
            for start, size in tuple(self._pinned_ranges.items())
        )

    def _memcpy_staged(self, dst: int, src: int, nbytes: int, kind: int, *, upload: bool) -> None:
        """Copy between device memory and ordinary host memory through page-locked storage."""

        with self._copy_staging_lock:
            if not self._copy_staging_ptr:
                self._copy_staging_ptr = self.host_malloc(_COPY_STAGING_BYTES)
            staging = self._copy_staging_ptr
            for offset in range(0, nbytes, _COPY_STAGING_BYTES):
                count = min(_COPY_STAGING_BYTES, nbytes - offset)
                if upload:
                    ctypes.memmove(staging, src + offset, count)
                    self._memcpy_direct(dst + offset, staging, count, kind)
                else:
                    self._memcpy_direct(staging, src + offset, count, kind)
                    ctypes.memmove(dst + offset, staging, count)

    def _memcpy_direct(self, dst: int, src: int, nbytes: int, kind: int) -> None:
        with self.stall_guard:
            result = self.library.hipMemcpy(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(src),
                ctypes.c_size_t(nbytes),
                kind,
            )
        self.check(result)

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: HipMemcpyKind | int, stream: int) -> None:
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        with self.stall_guard:  # blocks for pageable host memory
            self.check(
                self.library.hipMemcpyAsync(
                    ctypes.c_void_p(dst),
                    ctypes.c_void_p(src),
                    ctypes.c_size_t(nbytes),
                    int(kind),
                    ctypes.c_void_p(stream),
                )
            )

    def memset(self, dst: int, value: int, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        with self.stall_guard:  # blocks for host memory and unaligned device ranges
            self.check(self.library.hipMemset(ctypes.c_void_p(dst), ctypes.c_int(value), ctypes.c_size_t(nbytes)))

    def memset_async(self, dst: int, value: int, nbytes: int, stream: int) -> None:
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        with self.stall_guard:
            self.check(
                self.library.hipMemsetAsync(
                    ctypes.c_void_p(dst),
                    ctypes.c_int(value),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_void_p(stream),
                )
            )

    def mem_get_info(self) -> tuple[int, int]:
        """Return the HIP budget, checking local VRAM on a zero-free report."""

        free_bytes = ctypes.c_size_t()
        total_bytes = ctypes.c_size_t()
        self.check(self.library.hipMemGetInfo(ctypes.byref(free_bytes), ctypes.byref(total_bytes)))
        # KFD can report zero even while hipMalloc succeeds on a discrete GPU.
        # Require the same physical device and capacity: an APU's VRAM aperture
        # is not its HIP memory budget. After a confirmed zero, HIP can report
        # only the allocator's cached blocks (2 MiB after a small inference).
        # Remember the affected device, not the available byte count.
        if total_bytes.value and (not free_bytes.value or self._zero_free_devices):
            from hipengine.util.amdgpu_vram import list_amdgpu_cards

            try:
                pci = self.device_pci_bus_id().lower()
                if free_bytes.value and pci not in self._zero_free_devices:
                    return free_bytes.value, total_bytes.value
                for card in list_amdgpu_cards():
                    if pci and card.pci_id.lower() == pci and card.vram_total_bytes == total_bytes.value:
                        used = int(card.vram_used_path.read_text())
                        if 0 <= used <= total_bytes.value:
                            if used < total_bytes.value:
                                self._zero_free_devices.add(pci)
                            return total_bytes.value - used, total_bytes.value
                        break
            except (OSError, RuntimeError, ValueError):
                pass  # With no independent accounting, preserve the HIP result.
        return int(free_bytes.value), int(total_bytes.value)

    def stream_priority_range(self) -> tuple[int, int]:
        """Return HIP's ``(least, greatest)`` stream scheduling priorities."""

        least = ctypes.c_int()
        greatest = ctypes.c_int()
        self.check(
            self.library.hipDeviceGetStreamPriorityRange(
                ctypes.byref(least),
                ctypes.byref(greatest),
            )
        )
        return int(least.value), int(greatest.value)

    def stream_create(
        self,
        *,
        nonblocking: bool = True,
        priority: int | None = None,
    ) -> int:
        stream = ctypes.c_void_p()
        flags = 0x01 if nonblocking else 0x00
        if priority is None:
            self.check(
                self.library.hipStreamCreateWithFlags(
                    ctypes.byref(stream),
                    ctypes.c_uint(flags),
                )
            )
        else:
            self.check(
                self.library.hipStreamCreateWithPriority(
                    ctypes.byref(stream),
                    ctypes.c_uint(flags),
                    ctypes.c_int(priority),
                )
            )
        return 0 if stream.value is None else int(stream.value)

    def stream_destroy(self, stream: int) -> None:
        with self.stall_guard:  # blocks while the stream has work
            self.check(self.library.hipStreamDestroy(ctypes.c_void_p(stream)))

    def stream_synchronize(self, stream: int) -> None:
        with self.stall_guard:
            result = self.library.hipStreamSynchronize(ctypes.c_void_p(stream))
        self.check(result)

    def stream_wait_event(self, stream: int, event: int, *, flags: int = 0) -> None:
        self.check(
            self.library.hipStreamWaitEvent(
                ctypes.c_void_p(stream),
                ctypes.c_void_p(event),
                ctypes.c_uint(flags),
            )
        )

    def stream_begin_capture(self, stream: int, mode: int = 2) -> None:
        self.check(self.library.hipStreamBeginCapture(ctypes.c_void_p(stream), ctypes.c_int(mode)))

    def stream_end_capture(self, stream: int) -> int:
        graph = ctypes.c_void_p()
        self.check(self.library.hipStreamEndCapture(ctypes.c_void_p(stream), ctypes.byref(graph)))
        return 0 if graph.value is None else int(graph.value)

    def stream_is_capturing(self, stream: int) -> bool:
        """Whether ``stream`` is inside an active or invalidated capture.

        ``hipStreamIsCapturing`` reports ``None``, ``Active`` or
        ``Invalidated``. This returns ``True`` for anything but ``None``:
        host-synchronizing work is illegal in both capturing states, and a
        caller deciding whether it may synchronize or read a device buffer back
        must treat an invalidated capture the same as an active one.
        """

        status = ctypes.c_int()
        self.check(
            self.library.hipStreamIsCapturing(ctypes.c_void_p(stream), ctypes.byref(status))
        )
        return int(status.value) != 0

    def stream_captured_nodes(self, stream: int) -> int:
        """How many nodes the capture on ``stream`` has recorded so far."""

        function = self._inspection_function("hipStreamGetCaptureInfo_v2")
        status, graph = ctypes.c_int(), ctypes.c_void_p()
        self.check(function(ctypes.c_void_p(stream), ctypes.byref(status), None,
                            ctypes.byref(graph), None, None))
        if status.value != 1 or not graph.value:
            raise RuntimeError("the stream is not capturing")
        count = ctypes.c_size_t()
        self.check(self._inspection_function("hipGraphGetNodes")(graph, None, ctypes.byref(count)))
        return int(count.value)

    def graph_instantiate(self, graph: int) -> int:
        graph_exec = ctypes.c_void_p()
        error_node = ctypes.c_void_p()
        log_buffer = ctypes.create_string_buffer(4096)
        self.check(
            self.library.hipGraphInstantiate(
                ctypes.byref(graph_exec),
                ctypes.c_void_p(graph),
                ctypes.byref(error_node),
                log_buffer,
                ctypes.c_size_t(len(log_buffer)),
            )
        )
        return 0 if graph_exec.value is None else int(graph_exec.value)

    def graph_launch(self, graph_exec: int, stream: int) -> None:
        with self.stall_guard:
            self.check(self.library.hipGraphLaunch(ctypes.c_void_p(graph_exec), ctypes.c_void_p(stream)))

    def graph_exec_destroy(self, graph_exec: int) -> None:
        self.check(self.library.hipGraphExecDestroy(ctypes.c_void_p(graph_exec)))

    def graph_destroy(self, graph: int) -> None:
        self.check(self.library.hipGraphDestroy(ctypes.c_void_p(graph)))

    def graph_nodes(self, graph: int) -> tuple[int, ...]:
        """Return a stable copied snapshot of all native HIP graph node handles."""

        count = ctypes.c_size_t()
        function = self._inspection_function("hipGraphGetNodes")
        self.check(function(ctypes.c_void_p(graph), None, ctypes.byref(count)))
        if count.value == 0:
            return ()
        capacity = int(count.value)
        nodes = (ctypes.c_void_p * capacity)()
        filled = ctypes.c_size_t(capacity)
        self.check(function(ctypes.c_void_p(graph), nodes, ctypes.byref(filled)))
        if int(filled.value) != capacity:
            raise RuntimeError("HIP graph node count changed during inspection")
        return tuple(int(node or 0) for node in nodes)

    def graph_edges(self, graph: int) -> tuple[tuple[int, int], ...]:
        """Return copied ``(from, to)`` dependency edges for a HIP graph."""

        count = ctypes.c_size_t()
        function = self._inspection_function("hipGraphGetEdges")
        self.check(function(ctypes.c_void_p(graph), None, None, ctypes.byref(count)))
        if count.value == 0:
            return ()
        capacity = int(count.value)
        sources = (ctypes.c_void_p * capacity)()
        destinations = (ctypes.c_void_p * capacity)()
        filled = ctypes.c_size_t(capacity)
        self.check(
            function(
                ctypes.c_void_p(graph),
                sources,
                destinations,
                ctypes.byref(filled),
            )
        )
        if int(filled.value) != capacity:
            raise RuntimeError("HIP graph edge count changed during inspection")
        return tuple(
            (int(source or 0), int(destination or 0))
            for source, destination in zip(sources, destinations, strict=True)
        )

    def graph_node_type(self, node: int) -> int:
        node_type = ctypes.c_int()
        function = self._inspection_function("hipGraphNodeGetType")
        self.check(function(ctypes.c_void_p(node), ctypes.byref(node_type)))
        return int(node_type.value)

    def graph_kernel_node_params(self, node: int) -> HipKernelNodeParams:
        params = HipKernelNodeParams()
        function = self._inspection_function("hipGraphKernelNodeGetParams")
        self.check(function(ctypes.c_void_p(node), ctypes.byref(params)))
        return params

    def graph_memcpy_node_params(self, node: int) -> tuple[int, int, int]:
        """Return the ``(src, dst, count_bytes)`` a captured memcpy node will run.

        HIP stores 1-D copies as ``hipMemcpy3DParms``: the pointers land in
        ``srcPtr``/``dstPtr`` and the byte count in ``extent.width`` (per the
        header, width is bytes for linear memory). Callers that know what the
        node must copy should cross-check the returned count rather than trust
        this reconstruction.
        """

        params = HipMemcpy3DParms()
        function = self._inspection_function("hipGraphMemcpyNodeGetParams")
        self.check(function(ctypes.c_void_p(node), ctypes.byref(params)))
        return (
            int(params.srcPtr.ptr or 0),
            int(params.dstPtr.ptr or 0),
            int(params.extent.width),
        )

    def graph_exec_memcpy_node_set_1d(
        self,
        graph_exec: int,
        node: int,
        *,
        dst: int,
        src: int,
        count: int,
        kind: HipMemcpyKind | int,
    ) -> None:
        """Re-target one memcpy node of an instantiated graph.

        This is the per-replay update for copies whose destination is a
        position the graph cannot know at capture time (the Gemma 4 KV
        append): the executable keeps every other parameter, and the host
        supplies the one value that moves each step.
        """

        function = self._inspection_function("hipGraphExecMemcpyNodeSetParams1D")
        self.check(
            function(
                ctypes.c_void_p(graph_exec),
                ctypes.c_void_p(node),
                ctypes.c_void_p(dst),
                ctypes.c_void_p(src),
                ctypes.c_size_t(count),
                ctypes.c_int(int(kind)),
            )
        )

    def kernel_name_ref_by_ptr(self, function_ptr: int, stream: int = 0) -> str:
        function = self._inspection_function("hipKernelNameRefByPtr")
        raw = function(ctypes.c_void_p(function_ptr), ctypes.c_void_p(stream))
        if not raw:
            raise RuntimeError(f"HIP returned no kernel name for function {function_ptr:#x}")
        return raw.decode("utf-8", errors="strict")

    def current_device(self) -> int:
        device = ctypes.c_int()
        function = self._inspection_function("hipGetDevice")
        self.check(function(ctypes.byref(device)))
        return int(device.value)

    def device_pci_bus_id(self, device: int | None = None) -> str:
        selected = self.current_device() if device is None else int(device)
        output = ctypes.create_string_buffer(32)
        function = self._inspection_function("hipDeviceGetPCIBusId")
        self.check(function(output, ctypes.c_int(len(output)), ctypes.c_int(selected)))
        return output.value.decode("ascii", errors="strict")

    def _inspection_function(self, name: str):
        function = getattr(self.library, name, None)
        if function is None:
            raise RuntimeError(f"HIP runtime does not export required graph inspection API {name}")
        return function

    def event_create(self, *, flags: int = 0) -> int:
        event = ctypes.c_void_p()
        self.check(self.library.hipEventCreateWithFlags(ctypes.byref(event), ctypes.c_uint(flags)))
        return 0 if event.value is None else int(event.value)

    def event_destroy(self, event: int) -> None:
        self.check(self.library.hipEventDestroy(ctypes.c_void_p(event)))

    def event_record(self, event: int, stream: int = 0) -> None:
        self.check(self.library.hipEventRecord(ctypes.c_void_p(event), ctypes.c_void_p(stream)))

    def event_synchronize(self, event: int) -> None:
        with self.stall_guard:
            result = self.library.hipEventSynchronize(ctypes.c_void_p(event))
        self.check(result)

    def event_query(self, event: int) -> bool:
        """True once the event has completed; False while the device is behind it.

        ``hipEventQuery`` answers ``hipErrorNotReady`` for an event the device
        has not reached, which is a poll result rather than a failure.
        """
        result = int(self.library.hipEventQuery(ctypes.c_void_p(event)))
        if result == 0:
            return True
        if result == _HIP_ERROR_NOT_READY:
            return False
        self.check(result)
        return False

    def event_elapsed_time_ms(self, start: int, stop: int) -> float:
        elapsed = ctypes.c_float()
        self.check(
            self.library.hipEventElapsedTime(
                ctypes.byref(elapsed),
                ctypes.c_void_p(start),
                ctypes.c_void_p(stop),
            )
        )
        return float(elapsed.value)

    def device_synchronize(self) -> None:
        with self.stall_guard:
            result = self.library.hipDeviceSynchronize()
        self.check(result)

    def error_string(self, code: int) -> str:
        raw = self.library.hipGetErrorString(int(code))
        if not raw:
            return "<unknown>"
        return raw.decode("utf-8", errors="replace")

    def check(self, code: int) -> None:
        if int(code) != HIP_SUCCESS:
            raise HipError(int(code), self.error_string(int(code)))

    def _configure(self) -> None:
        self.library.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.library.hipMalloc.restype = ctypes.c_int
        self.library.hipFree.argtypes = [ctypes.c_void_p]
        self.library.hipFree.restype = ctypes.c_int
        self.library.hipHostMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self.library.hipHostMalloc.restype = ctypes.c_int
        self.library.hipHostFree.argtypes = [ctypes.c_void_p]
        self.library.hipHostFree.restype = ctypes.c_int
        self.library.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.library.hipHostRegister.restype = ctypes.c_int
        self.library.hipHostUnregister.argtypes = [ctypes.c_void_p]
        self.library.hipHostUnregister.restype = ctypes.c_int
        self.library.hipHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        self.library.hipHostGetDevicePointer.restype = ctypes.c_int
        self.library.hipMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.library.hipMemcpy.restype = ctypes.c_int
        self.library.hipMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.library.hipMemcpyAsync.restype = ctypes.c_int
        self.library.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.library.hipMemset.restype = ctypes.c_int
        self.library.hipMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
        self.library.hipMemsetAsync.restype = ctypes.c_int
        self.library.hipMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.library.hipMemGetInfo.restype = ctypes.c_int
        self.library.hipDeviceGetStreamPriorityRange.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.library.hipDeviceGetStreamPriorityRange.restype = ctypes.c_int
        self.library.hipStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.library.hipStreamCreateWithFlags.restype = ctypes.c_int
        self.library.hipStreamCreateWithPriority.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint,
            ctypes.c_int,
        ]
        self.library.hipStreamCreateWithPriority.restype = ctypes.c_int
        self.library.hipStreamDestroy.argtypes = [ctypes.c_void_p]
        self.library.hipStreamDestroy.restype = ctypes.c_int
        self.library.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.library.hipStreamSynchronize.restype = ctypes.c_int
        self.library.hipStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        self.library.hipStreamWaitEvent.restype = ctypes.c_int
        self.library.hipStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.library.hipStreamBeginCapture.restype = ctypes.c_int
        self.library.hipStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.library.hipStreamEndCapture.restype = ctypes.c_int
        self.library.hipStreamIsCapturing.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.library.hipStreamIsCapturing.restype = ctypes.c_int
        self.library.hipGraphInstantiate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.hipGraphInstantiate.restype = ctypes.c_int
        self.library.hipGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.library.hipGraphLaunch.restype = ctypes.c_int
        self.library.hipGraphExecDestroy.argtypes = [ctypes.c_void_p]
        self.library.hipGraphExecDestroy.restype = ctypes.c_int
        self.library.hipGraphDestroy.argtypes = [ctypes.c_void_p]
        self.library.hipGraphDestroy.restype = ctypes.c_int
        inspection_signatures = {
            "hipStreamGetCaptureInfo_v2": (
                [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p],
                ctypes.c_int,
            ),
            "hipGraphGetNodes": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int),
            "hipGraphGetEdges": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int),
            "hipGraphNodeGetType": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            "hipGraphKernelNodeGetParams": ([ctypes.c_void_p, ctypes.POINTER(HipKernelNodeParams)], ctypes.c_int),
            "hipGraphMemcpyNodeGetParams": ([ctypes.c_void_p, ctypes.POINTER(HipMemcpy3DParms)], ctypes.c_int),
            "hipGraphExecMemcpyNodeSetParams1D": (
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
                ctypes.c_int,
            ),
            "hipKernelNameRefByPtr": ([ctypes.c_void_p, ctypes.c_void_p], ctypes.c_char_p),
            "hipGetDevice": ([ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            "hipDeviceGetPCIBusId": ([ctypes.c_char_p, ctypes.c_int, ctypes.c_int], ctypes.c_int),
        }
        for name, (argtypes, restype) in inspection_signatures.items():
            function = getattr(self.library, name, None)
            if function is not None:
                function.argtypes = argtypes
                function.restype = restype
        self.library.hipEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.library.hipEventCreateWithFlags.restype = ctypes.c_int
        self.library.hipEventDestroy.argtypes = [ctypes.c_void_p]
        self.library.hipEventDestroy.restype = ctypes.c_int
        self.library.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.library.hipEventRecord.restype = ctypes.c_int
        self.library.hipEventSynchronize.argtypes = [ctypes.c_void_p]
        self.library.hipEventSynchronize.restype = ctypes.c_int
        self.library.hipEventQuery.argtypes = [ctypes.c_void_p]
        self.library.hipEventQuery.restype = ctypes.c_int
        self.library.hipEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.library.hipEventElapsedTime.restype = ctypes.c_int
        self.library.hipDeviceSynchronize.argtypes = []
        self.library.hipDeviceSynchronize.restype = ctypes.c_int
        self.library.hipGetErrorString.argtypes = [ctypes.c_int]
        self.library.hipGetErrorString.restype = ctypes.c_char_p


_DEFAULT_RUNTIME: HipRuntime | None = None


def get_hip_runtime(path: str = DEFAULT_HIP_LIBRARY) -> HipRuntime:
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        # Runtime queue policy is read during HIP/HSA initialization, so apply
        # backend metadata before loading libamdhip64 rather than in a runner.
        from hipengine.kernels.backends import configure_hip_process_environment

        configure_hip_process_environment()
        _DEFAULT_RUNTIME = HipRuntime.load(path)
        atexit.register(_finish_before_exit, _DEFAULT_RUNTIME)
    return _DEFAULT_RUNTIME


def loaded_hip_runtime() -> HipRuntime | None:
    """The runtime of this process if anything has used the GPU. Never loads it."""

    return _DEFAULT_RUNTIME


def _finish_before_exit(runtime: HipRuntime) -> None:
    """Wait for the GPU while the stall guard still runs.

    HIP's own exit handler waits too, but after Python has stopped. A queue that stalls
    then stays stalled, and the process never ends.
    """

    try:
        runtime.device_synchronize()
    except HipError as error:
        _LOG.warning("the GPU did not finish its work before exit: %s", error)


_COMPUTE_UNITS: dict[int, int] = {}


def parse_rocminfo_compute_units(text: str) -> tuple[int, ...]:
    """Compute units of each GPU agent in ``rocminfo`` output, in device order.

    Only agents whose ``Name`` is an ISA (``gfx...``) are counted; ``rocminfo`` also
    reports the CPU agent, which has its own unrelated "Compute Unit" count. Keeping
    the per-agent values in order lets the caller select by device ordinal instead of
    guessing from a maximum.
    """

    import re

    units: list[int] = []
    for block in re.split(r"^Agent \d+", text, flags=re.M)[1:]:
        name = re.search(r"^\s*Name:\s*(gfx[0-9a-z]+)\s*$", block, re.M)
        count = re.search(r"^\s*Compute Unit:\s*(\d+)\s*$", block, re.M)
        if name is not None and count is not None:
            units.append(int(count.group(1)))
    return tuple(units)


def _rocminfo_compute_units(device: int) -> int | None:
    import subprocess

    try:
        completed = subprocess.run(
            ["rocminfo"], check=False, text=True, capture_output=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    units = parse_rocminfo_compute_units(completed.stdout)
    return units[device] if 0 <= device < len(units) else None


def device_compute_units(device: int = 0) -> int | None:
    """Compute units on ``device``, or ``None`` when the probe cannot answer.

    Grid sizing reads this, so an unknown answer stays ``None`` and the caller picks
    its own documented fallback rather than inheriting a number that silently
    under-fills a device of a different size.

    The unit is compute units, because that is what wave slots are counted in. HIP's
    own device properties report something else: on these RDNA3 hosts
    ``hipDeviceProp_t.multiProcessorCount`` and
    ``hipDeviceGetAttribute(hipDeviceAttributeMultiprocessorCount, dev)`` both return
    48 for a 96-CU gfx1100 under ROCm 7.2, because they count work-group processors
    and a WGP packs two CUs that share an LDS. Halving the count here would halve the
    planned grid, so the source is ``rocminfo``, whose per-agent ``Compute Unit`` is
    the CU count.

    The count is a SKU property rather than an ISA one: gfx1100 covers 80, 84 and 96
    enabled CUs (RX 7900 GRE, RX 7900 XT, RX 7900 XTX and the W7900), and harvesting
    is per card, so it is read from the device instead of derived from the arch
    string. The value is cached per device; the probe is a subprocess, so call it once
    at runtime construction, not per launch.
    """

    if device in _COMPUTE_UNITS:
        return _COMPUTE_UNITS[device]
    units = _rocminfo_compute_units(device)
    if units is not None:
        _COMPUTE_UNITS[device] = units
    return units


def is_default_runtime_loaded() -> bool:
    return _DEFAULT_RUNTIME is not None


def reset_default_runtime_for_tests() -> None:
    global _DEFAULT_RUNTIME
    _DEFAULT_RUNTIME = None


_capture_stream: int | None = None


def capture_stream() -> int:
    """Stream every wrapped launch should join, or 0 (the legacy default) outside capture.

    Kernel wrappers resolve their stream argument through this helper when the caller
    passes a falsy stream (``None`` or ``0``, the legacy default), so a single
    session-wide flag reroutes every wrapped launch onto a capturing stream without
    touching call sites. While a capture is active there is no way to opt back out
    to stream 0; outside a capture this returns 0, the legacy behavior.
    """

    return _capture_stream if _capture_stream else 0


def set_capture_stream(stream: int | None) -> None:
    global _capture_stream
    _capture_stream = stream
