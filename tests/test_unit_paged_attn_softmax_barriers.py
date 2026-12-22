"""Softmax reductions must not reuse the shared row max before every warp reads it.

The kernels publish the row max in slot 0 of a shared buffer and then reuse the
same buffer for partial sums. Without a barrier in between, a slow warp can read
a partial sum as its max. The result is wrong only when warps drift apart, so
output tests rarely catch it.
"""

from __future__ import annotations

import re
from pathlib import Path

import hipengine

KERNELS = Path(hipengine.__file__).parent / "kernels"
READ = re.compile(r"const float \w*max\w* = (\w+)\[0\];")


def _unguarded_reads(source: str) -> tuple[int, list[int]]:
    """Count row-max reads, and list those whose buffer is refilled unguarded.

    Only refills at a per-thread index count. A constant index has one writer,
    which is how the QSA kernels keep running statistics in the same slot.
    """

    lines = source.splitlines()
    sites, unguarded = 0, []
    for index, line in enumerate(lines):
        match = READ.search(line)
        if match is None:
            continue
        sites += 1
        write = re.compile(rf"\b{match.group(1)}\[(?!\d+\])[^\]]+\]\s*\+?=[^=]")
        for later in lines[index + 1:]:
            if "__syncthreads()" in later or later.startswith("}"):
                break
            if write.search(later):
                unguarded.append(index + 1)
                break
    return sites, unguarded


def test_every_shared_row_max_is_read_before_its_slot_is_reused() -> None:
    total, unguarded = 0, {}
    for path in sorted(KERNELS.rglob("*.hip")):
        sites, lines = _unguarded_reads(path.read_text(errors="replace"))
        total += sites
        if lines:
            unguarded[str(path.relative_to(KERNELS))] = lines
    assert total >= 27
    assert unguarded == {}


def test_scan_detects_a_missing_barrier() -> None:
    racy = "const float max_score = warp_buf[0];\nwarp_buf[warp_id] = local_sum;\n"
    safe = racy.replace("\nwarp_buf", "\n__syncthreads();\nwarp_buf", 1)
    single_writer = "const float old_max = stats[0];\nstats[0] = new_max;\n"
    assert _unguarded_reads(racy) == (1, [1])
    assert _unguarded_reads(safe) == (1, [])
    assert _unguarded_reads(single_writer) == (1, [])
