"""NextN prompt rows are appended in bounded batched runs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer
from hipengine.core.tensor import Tensor
from hipengine.runtime import qwen35_gguf_nextn as nextn_mod
from hipengine.runtime.qwen35_gguf_nextn import Qwen35GGUFNextNExecutor


def _executor(monkeypatch):
    executor = object.__new__(Qwen35GGUFNextNExecutor)
    executor.hidden_size = 8
    executor._bulk_prompt_prime = False
    executor._proposal_graph_runtime_library = object()
    executor._prompt_priming_staging = {}
    executor._slot = lambda _request_id: 0
    executor._batch_sessions = [SimpleNamespace(_position=0)]
    slot_scratch = SimpleNamespace(
        position_host=np.zeros((1,), dtype=np.int64),
        context_host=np.zeros((1,), dtype=np.int64),
        position_buf=DeviceBuffer(0x2000, 8),
        context_buf=DeviceBuffer(0x3000, 8),
    )
    executor.scratch = SimpleNamespace(
        max_positions=2048, for_slot=lambda _slot, **_kwargs: slot_scratch
    )
    executor.runtime = SimpleNamespace()
    positions: list[int] = []
    monkeypatch.setattr(
        nextn_mod,
        "set_decode_position_i64",
        lambda _p, _c, value, **_kwargs: positions.append(int(value)),
    )
    runs: list[tuple[int, int, int, int]] = []
    executor._append_prompt_kv_rows = (
        lambda request_id, tokens, *, start, target_hidden_ptr, stream: runs.append(
            (tuple(tokens.tolist())[0], int(tokens.size), start, target_hidden_ptr)
        )
    )
    return executor, slot_scratch, positions, runs


def test_contiguous_prompt_rows_are_split_into_bounded_runs(monkeypatch) -> None:
    executor, slot_scratch, positions, runs = _executor(monkeypatch)
    limit = nextn_mod._NEXTN_PROMPT_PRIME_ROWS
    tokens = tuple(range(100, 100 + limit + 3))

    executor.enqueue_prompt_rows(
        7,
        tokens,
        position_start=5,
        target_hidden_base_ptr=0x10000,
        hidden_stride_bytes=16,
        stream=3,
    )

    assert runs == [
        (100, limit, 5, 0x10000),
        (100 + limit, 3, 5 + limit, 0x10000 + limit * 16),
    ]
    # One cursor publication for the whole span, not one per row.
    assert positions == [5 + limit + 2]
    assert int(slot_scratch.position_host[0]) == 5 + limit + 2
    assert int(slot_scratch.context_host[0]) == 5 + limit + 3
    assert executor._batch_sessions[0]._position == 5 + limit + 3


def test_prompt_prime_workspace_is_bounded_by_the_run_not_the_context(monkeypatch) -> None:
    allocated: list[int] = []

    def fake_malloc(nbytes, *, runtime):
        allocated.append(int(nbytes))
        return DeviceBuffer(0x100000 * len(allocated), int(nbytes))

    monkeypatch.setattr(nextn_mod, "malloc", fake_malloc)
    monkeypatch.setattr(nextn_mod, "host_array_ptr", lambda array: array)
    monkeypatch.setattr(
        nextn_mod, "copy_device_to_host", lambda dst, *_a, **_k: dst.fill(0)
    )
    monkeypatch.setattr(nextn_mod, "copy_host_array_to_device", lambda *_a, **_k: None)

    def allocate(blocks: int, max_positions: int):
        allocated.clear()
        scratch = nextn_mod._NextNPromptPrimeScratch.allocate(
            SimpleNamespace(hidden_size=8, kv_width=4),
            Tensor.from_handle(0x50, (blocks,), DType.INT32, Device("hip", 0)),
            max_positions=max_positions,
            block_size=256,
            cos_table=DeviceBuffer(1, 1),
            sin_table=DeviceBuffer(2, 1),
            runtime=object(),
        )
        return scratch, tuple(allocated)

    small, small_sizes = allocate(2, 512)
    large, large_sizes = allocate(1024, 262144)

    assert small_sizes[:-1] == large_sizes[:-1]
    assert large_sizes[-1] == nextn_mod._NEXTN_PROMPT_PRIME_ROWS * 1024 * 4
    assert len(small.buffers) == len(small_sizes)
    view = large.for_rows(
        300, 7, key_cache=DeviceBuffer(3, 1), value_cache=DeviceBuffer(4, 1)
    )
    assert (view.start, view.rows) == (300, 7)
    assert view.append_spans.max_live_count == 306
    assert tuple(view.positions_tensor.shape) == (7,)
