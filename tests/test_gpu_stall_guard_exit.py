"""The stall guard covers the wait for the GPU when a process ends."""
from __future__ import annotations

import subprocess
import sys

import pytest

from hipengine.core.gpu_stall import gfx1151_gpu_ids

PROGRAM = """
from hipengine.core.hip import get_hip_runtime
runtime = get_hip_runtime()
size = 2 << 30
block = runtime.malloc(size)
stream = runtime.stream_create()
for value in range(60):
    runtime.memset_async(block, value, size, stream)
runtime.stall_guard.limit_s = 0.1
print("submitted", flush=True)
"""


@pytest.mark.skipif(not gfx1151_gpu_ids(), reason="requires a gfx1151")
def test_work_left_at_the_end_of_a_process_is_watched():
    done = subprocess.run([sys.executable, "-c", PROGRAM], capture_output=True, text=True, timeout=120)
    if "submitted" not in done.stdout:
        pytest.skip(f"HIP device unavailable: {done.stderr[-300:]}")
    assert done.returncode == 0
    assert "GPU wait exceeded" in done.stderr
