"""Which GPUs the router may place models on, without opening any of them."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hipengine.kernels.backends import (
    HIP_TARGET_ARCH_BACKEND,
    _parse_visible_device_indices,
    _visible_logical_device_arches,
    detect_hip_physical_device_arches,
)

_KFD_PROCESSES = Path("/sys/class/kfd/kfd/proc")


@dataclass(frozen=True)
class GpuSet:
    """The usable GPUs, numbered by the ``HIP_VISIBLE_DEVICES`` value that selects each."""

    indices: tuple[int, ...]
    # False when there is nothing to choose between: the worker then sees the
    # same devices the router was started with.
    selects: bool

    def worker_env(self, gpu: int) -> dict[str, str]:
        return {"HIP_VISIBLE_DEVICES": str(gpu)} if self.selects else {}


def usable_gpus(env: Mapping[str, str] | None = None) -> GpuSet:
    env = os.environ if env is None else env
    # HIP_VISIBLE_DEVICES indexes what ROCR_VISIBLE_DEVICES leaves visible.
    rocr_only = {key: value for key, value in env.items() if key != "HIP_VISIBLE_DEVICES"}
    arches = _visible_logical_device_arches(detect_hip_physical_device_arches(), rocr_only)
    allowed = _parse_visible_device_indices(env.get("HIP_VISIBLE_DEVICES"))
    if not arches or allowed == ():
        # No HIP device list, or a selection that is not made of indices.
        return GpuSet((0,), selects=False)
    if allowed is None:
        allowed = tuple(
            index for index, arch in enumerate(arches) if arch in HIP_TARGET_ARCH_BACKEND
        ) or (0,)
    return GpuSet(allowed, selects=len(arches) > 1)


def process_vram_bytes(pid: int) -> int | None:
    """GPU memory the kernel driver has given one process."""

    try:
        return sum(int(path.read_text()) for path in (_KFD_PROCESSES / str(pid)).glob("vram_*"))
    except (OSError, ValueError):
        return None
