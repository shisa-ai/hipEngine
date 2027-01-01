"""Kernels that wait in a loop for other workgroups or the CPU: each needs a reason why those have started.

A launch gets the room that is free. A workgroup that waits for one without room waits as long as others hold that room,
and it keeps its own meanwhile. ``test_gpu_qwen4exp_gr_read_shared_gpu.py`` shows what one foreign wave then does.
"""
from pathlib import Path
import re

KERNELS = Path(__file__).resolve().parents[1] / "hipengine/kernels"
WAITS = {
    "hip_gfx1100/fused/qwen4_exp_mixer.hip": 1,  # For items that running workgroups have taken from a counter.
    "hip_gfx1100/moe/qwen4_exp_router.hip": 1,  # The same.
    "hip_gfx1100/moe/router.hip": 1,  # For the launch before it on the same queue.
    "hip_gfx1151/nemochonk.hip": 1,  # For threads of the CPU, which need nothing from the GPU, and for a minute at most.
}


def test_every_kernel_that_waits_for_others_is_known():
    loop = re.compile(r"\bwhile\s*\([^;{]*?(?:atomic_load|atomicAdd|atomicOr|atomicCAS|volatile)", re.S)
    found = {}
    for path in KERNELS.rglob("*"):
        if path.suffix in {".hip", ".h", ".hpp", ".cu", ".cuh"}:
            if count := len(loop.findall(path.read_text())):
                found[str(path.relative_to(KERNELS))] = count
    assert found == WAITS
