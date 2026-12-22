"""Softmax reductions must not reuse the shared row max before every warp reads it.

The paged attention kernels publish the row max in slot 0 of a shared buffer and
then reuse the same buffer for partial exponential sums. Without a barrier in
between, a slow warp can read warp 0's partial sum as its max. The result is
wrong only when warps drift apart, so output tests rarely catch it.
"""

from __future__ import annotations

import re
from pathlib import Path

import hipengine

SOURCE = (
    Path(hipengine.__file__).parent / "kernels/hip_gfx1100/attention/paged_attn_decode.hip"
)
READ = re.compile(r"const float max_score = (\w+)\[0\];")


def _unguarded_reads(source: str) -> tuple[int, list[int]]:
    lines = source.splitlines()
    sites, unguarded = 0, []
    for index, line in enumerate(lines):
        match = READ.search(line)
        if match is None:
            continue
        sites += 1
        write = re.compile(rf"\b{match.group(1)}\[[^\]]+\]\s*\+?=[^=]")
        for later in lines[index + 1:]:
            if "__syncthreads()" in later:
                break
            if write.search(later):
                unguarded.append(index + 1)
                break
    return sites, unguarded


def test_every_shared_row_max_is_read_before_its_slot_is_reused() -> None:
    sites, unguarded = _unguarded_reads(SOURCE.read_text())
    assert sites >= 8
    assert unguarded == []


def test_scan_detects_a_missing_barrier() -> None:
    racy = "const float max_score = warp_buf[0];\nwarp_buf[warp_id] = local_sum;\n"
    safe = racy.replace("\nwarp_buf", "\n__syncthreads();\nwarp_buf", 1)
    assert _unguarded_reads(racy) == (1, [1])
    assert _unguarded_reads(safe) == (1, [])
