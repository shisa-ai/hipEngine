"""Recover a stalled gfx1151 compute queue by having KFD unmap and remap it.

On gfx1151 a compute queue sometimes stops with intact work pending: no error, no reset, and a
wait that never returns. Remapping the queue saves and restores its waves, and the work then
finishes. Setting the queue's CU mask to all ones forces that remap, needs no privilege, and on
healthy work only costs the save and restore. Evidence and reproducer:
``docs/reference/DEBUG-GFX1151-SERVING-STALL.md``.
"""

from __future__ import annotations

import ctypes
import fcntl
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, NamedTuple

_LOG = logging.getLogger(__name__)
_KFD: Final[Path] = Path("/sys/class/kfd/kfd")
_GFX1151: Final[int] = 110501
_COMPUTE_QUEUE: Final[int] = 0
_IOC_SET_CU_MASK: Final[int] = 0x40104B1A  # AMDKFD_IOW(0x1A, struct kfd_ioctl_set_cu_mask_args)
# User CU masks would be overwritten by the all-ones mask, so leave such processes alone.
_CU_MASK_ENV: Final[tuple[str, ...]] = ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")


class _SetCuMaskArgs(ctypes.Structure):
    _fields_ = [
        ("queue_id", ctypes.c_uint32),
        ("num_cu_mask", ctypes.c_uint32),
        ("cu_mask_ptr", ctypes.c_uint64),
    ]


def gfx1151_gpu_ids(kfd: Path = _KFD) -> frozenset[int]:
    """KFD ids of the gfx1151 GPUs on this host."""

    found = set()
    for node in kfd.glob("topology/nodes/*"):
        try:
            if f"gfx_target_version {_GFX1151}\n" in (node / "properties").read_text():
                found.add(int((node / "gpu_id").read_text()))
        except (OSError, ValueError):
            continue
    return frozenset(found)


def remap_compute_queues(
    gpu_ids: frozenset[int],
    *,
    kfd: Path = _KFD,
    ioctl: Callable[[int, int, ctypes.Structure], int] = fcntl.ioctl,
) -> int:
    """Remap this process's compute queues on ``gpu_ids``. Returns how many were remapped."""

    remapped = 0
    mask = (ctypes.c_uint32 * 2)(0xFFFFFFFF, 0xFFFFFFFF)
    device = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
    try:
        for queue in sorted(kfd.glob(f"proc/{os.getpid()}/queues/*")):
            try:
                if int((queue / "type").read_text()) != _COMPUTE_QUEUE or int((queue / "gpuid").read_text()) not in gpu_ids:
                    continue
                ioctl(device, _IOC_SET_CU_MASK, _SetCuMaskArgs(int(queue.name), 64, ctypes.addressof(mask)))
                remapped += 1
            except (OSError, ValueError) as error:
                _LOG.warning("could not remap compute queue %s: %s", queue.name, error)
    finally:
        os.close(device)
    return remapped


class _Wait:
    """One thread's blocked call."""

    __slots__ = ("attempted", "depth", "remapped", "remaps", "started")

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.attempted = 0.0
        self.remapped = 0.0  # last successful remap
        self.remaps = 0
        self.depth = 1


class GpuWait(NamedTuple):
    """A call that is blocked now."""

    thread: int
    seconds: float
    remaps: int


class StallGuard:
    """Context manager around calls that block until the GPU finishes.

    It knows which calls are blocked, and how many have finished. On a gfx1151 a daemon thread also
    remaps the queues whenever a call has blocked for ``limit_s``, and again for every further ``limit_s``.
    """

    def __init__(self, *, limit_s: float = 2.0, remap: Callable[[], int] | None = None) -> None:
        self.limit_s = float(limit_s)
        self.remaps = 0
        self.finished = 0  # Lost updates do not matter: this only shows that something goes on.
        gpu_ids = frozenset() if remap else gfx1151_gpu_ids()
        masked = [name for name in _CU_MASK_ENV if os.environ.get(name)]
        if gpu_ids and masked:
            _LOG.warning("gfx1151 stall recovery is off because %s is set", " and ".join(masked))
            gpu_ids = frozenset()
        self._remap = remap or (lambda: remap_compute_queues(gpu_ids))
        self.active = bool(remap or gpu_ids)
        self._waits: dict[int, _Wait] = {}  # by thread id
        self._thread: threading.Thread | None = None
        self._start = threading.Lock()

    def __enter__(self) -> None:
        wait = self._waits.get(threading.get_ident())
        if wait:  # a finalizer freed a buffer inside another guarded call
            wait.depth += 1
            return
        self._waits[threading.get_ident()] = _Wait()
        if self.active and self._thread is None:
            self._launch()

    def __exit__(self, *_: object) -> None:
        wait = self._waits[threading.get_ident()]
        wait.depth -= 1
        if wait.depth:
            return
        del self._waits[threading.get_ident()]
        self.finished += 1
        if wait.remapped:
            _LOG.warning("GPU wait finished %.0f ms after the queue remap", 1000 * (time.monotonic() - wait.remapped))
        elif wait.attempted:
            _LOG.warning("GPU wait finished after %.1f s without a successful queue remap", time.monotonic() - wait.started)

    def waiting(self) -> list[GpuWait]:
        """The calls that are blocked now."""

        now = time.monotonic()
        return [GpuWait(thread, now - wait.started, wait.remaps) for thread, wait in list(self._waits.items())]

    def _launch(self) -> None:
        with self._start:
            if self._thread is None:
                self._thread = threading.Thread(target=self._watch, name="gfx1151-stall-guard", daemon=True)
                self._thread.start()

    def _watch(self) -> None:
        while True:
            time.sleep(self.limit_s / 8)
            now = time.monotonic()
            late = [wait for wait in list(self._waits.values())
                    if now - max(wait.started, wait.attempted) >= self.limit_s]
            if not late:
                continue
            previous = [wait.remapped for wait in late]
            for wait in late:  # set first: the wait can end as soon as a queue is remapped
                wait.attempted = wait.remapped = time.monotonic()
            blocked = now - min(wait.started for wait in late)
            try:
                count, reason = self._remap(), "no compute queue was remapped"
            except OSError as error:
                count, reason = 0, str(error)
            if count:
                self.remaps += 1
                for wait in late:
                    wait.remaps += 1
                _LOG.warning("GPU wait exceeded %.1f s; remapped %d compute queue(s) in case of a gfx1151 queue stall",
                             blocked, count)
                continue
            for wait, before in zip(late, previous, strict=True):
                wait.remapped = before
            _LOG.error("GPU wait exceeded %.1f s and the queue remap failed: %s", blocked, reason)
