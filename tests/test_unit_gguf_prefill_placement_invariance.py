"""Page placement must not choose the prefill executor.

The slot-local and packed executors use different attention kernels and
output-row masks. A gapped KV allocation, left behind by an evicted prefix
source, used to switch a short prompt from one to the other, so greedy output
depended on what the server ran before.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


from hipengine.core.dtype import DType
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


def _short_prompt_session(*, production=True, heads=(16, 2, 256), storage=DType.BF16,
                          buffers=True, capacity=4096, block_ids=(16, 17)):
    scratch = SimpleNamespace(
        head_major_key_cache=object() if buffers else None,
        head_major_value_cache=object() if buffers else None,
        head_major_kv_capacity=capacity,
    )
    config = SimpleNamespace(head_count=heads[0], head_count_kv=heads[1], key_length=heads[2])
    return SimpleNamespace(
        launch_decision_owner=SimpleNamespace(production=production),
        runner=SimpleNamespace(backend="hip_gfx1151", weights=SimpleNamespace(config=config)),
        kv_storage_dtype=storage,
        _bulk_prefill_scratch=scratch,
        _device_kv_allocation=SimpleNamespace(block_ids=block_ids, chunk_start_block_id=0),
    )


def _uses_wmma(session, *, sessions=1, length=55) -> bool:
    return gguf_runner.Qwen35GGUFResidentSession._short_prefill_uses_wmma_flash(
        session, (session,) * sessions, (length,) * sessions
    )


@pytest.mark.parametrize("length", [1, 55, 511])
def test_short_production_prefill_uses_wmma_for_every_placement(length) -> None:
    for block_ids in ((0, 1), (16, 17), (16, 40)):
        assert _uses_wmma(_short_prompt_session(block_ids=block_ids), length=length)


@pytest.mark.parametrize("override", [
    dict(production=False), dict(heads=(24, 4, 256)), dict(storage=DType.INT8_PER_TOKEN_HEAD),
    dict(buffers=False), dict(capacity=54),
])
def test_short_prefill_keeps_native_without_the_wmma_capability(override) -> None:
    assert not _uses_wmma(_short_prompt_session(**override))


def test_packed_short_prompts_keep_one_native_launch() -> None:
    assert not _uses_wmma(_short_prompt_session(), sessions=2)
