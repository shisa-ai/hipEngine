"""Page placement must not choose the prefill executor.

The slot-local and packed executors use different attention kernels and
output-row masks. A gapped KV allocation, left behind by an evicted prefix
source, used to switch a short prompt from one to the other, so greedy output
depended on what the server ran before.
"""

from __future__ import annotations

import pytest

from hipengine.runtime import qwen35_gguf_runner as gguf_runner


@pytest.mark.parametrize("slot_local_requested", [False, True])
def test_gapped_gather_slab_uses_the_contiguous_executor(slot_local_requested) -> None:
    decisions = {
        gapped: gguf_runner._packed_prefill_executor(
            slot_local_requested=slot_local_requested, retained_prefix=False,
            gapped=gapped, gapped_gather=gapped, direct_int8=False,
        )
        for gapped in (False, True)
    }
    assert decisions[True] == decisions[False] == (slot_local_requested, True)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (dict(retained_prefix=True, gapped=True, gapped_gather=False, direct_int8=True), (True, False)),
        (dict(retained_prefix=False, gapped=True, gapped_gather=False, direct_int8=False), (False, False)),
        (dict(retained_prefix=False, gapped=False, gapped_gather=False, direct_int8=True), (True, False)),
    ],
)
def test_layout_constrained_slabs_keep_their_executor(kwargs, expected) -> None:
    for requested in (False, True):
        assert gguf_runner._packed_prefill_executor(
            slot_local_requested=requested, **kwargs
        ) == expected
