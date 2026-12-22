"""Qwen3.5 DFlash2 cycle: token accounting, tap appends and prompt windowing."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.runtime.qwen35_gguf_runner import (
    DFlash2HiddenCaptureTargets,
    Qwen35GGUFResidentSession,
)
from hipengine.core.memory import DeviceBuffer
from hipengine.speculative import dflash2_cycle as cycle


def _case(monkeypatch, *, wrong_at, on_device=True):
    """A target that always continues n -> n+1; draft ``wrong_at`` misses."""
    appended, freed, allocated = [], [], []
    native = NS(block_size=8, ctx_len=0, sliding_window=2048,
                config=NS(target_layer_ids=(0, 2), mask_token_id=0))

    def append(ptrs, rows, positions, *, tap_dtype):
        assert len(ptrs) == 2 and list(positions) == list(range(native.ctx_len, native.ctx_len + rows))
        appended.append((rows, tap_dtype))
        native.ctx_len += rows

    native.append_target_taps_device = append
    native.reset_context = lambda: setattr(native, "ctx_len", 0)
    native.skip_to = lambda position: setattr(native, "ctx_len", position)
    session = NS(runner=NS(hidden_size=4), position=0, last_native_spec_target_submitted=on_device)
    session.reset = lambda: setattr(session, "position", 0)

    def prefill(ids, **kwargs):
        session.position = len(ids)
        return NS(token_id=100)

    session.prefill = prefill
    session._commit_verify_linear_state_row = lambda k, position: setattr(session, "position", position)

    def propose(_session, _native, _ids, bonus, _runtime):
        return [bonus + i + 1 if i != wrong_at else 9 for i in range(7)]

    def verify(_session, tokens, **kwargs):
        assert kwargs["capture_layer_output_hidden"] == [0, 2]
        rows = len(tokens)
        host = {layer: np.zeros((rows, 4), np.float32) for layer in (0, 2)}
        return NS(token_ids=[tokens[0] + i + 1 for i in range(rows)],
                  layer_output_hidden_device={0: 11, 2: 12} if on_device else None,
                  layer_output_hidden=None if on_device else host)

    def malloc(nbytes, runtime):
        allocated.append(DeviceBuffer(1000 + len(allocated), nbytes))
        return allocated[-1]

    monkeypatch.setattr(cycle, "_propose", propose)
    monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target", verify)
    monkeypatch.setattr(cycle, "malloc", malloc)
    monkeypatch.setattr(cycle, "free", lambda buffer, runtime: freed.append(buffer))
    monkeypatch.setattr(cycle, "copy_host_array_to_device", lambda *a, **k: None)
    return session, native, appended, allocated, freed


@pytest.mark.parametrize("on_device", [True, False])
@pytest.mark.parametrize("wrong_at", [0, 3, 7])
@pytest.mark.parametrize("budget", [1, 7])
@pytest.mark.parametrize("limit", [0, 1, 20])
def test_cycle_emits_the_target_sequence(monkeypatch, on_device, wrong_at, budget, limit):
    session, native, appended, allocated, freed = _case(
        monkeypatch, wrong_at=wrong_at, on_device=on_device)
    result = cycle.run_dflash2_cycle(
        session, native, prompt_ids=(1, 2, 3), max_new_tokens=limit,
        runtime=NS(device_synchronize=lambda: None), candidate_budget=budget)
    assert result["finished"] and result["output_ids"] == list(range(100, 100 + limit))
    assert appended[0] == (3, "bf16")
    assert all(dtype == "fp32" for _, dtype in appended[1:])
    if limit:
        accepted = result["diagnostics"]["accepted_draft_tokens"]
        assert accepted + result["draft_forwards"] == limit
        # The final block needs no context: nothing drafts after it.
        assert len(appended) == result["draft_forwards"]
        assert session.position == 3 + limit
    assert freed and sorted(b.ptr for b in freed) == sorted(b.ptr for b in allocated)


def test_long_prompt_captures_only_the_draft_window(monkeypatch):
    session, native, appended, allocated, _ = _case(monkeypatch, wrong_at=0)
    native.sliding_window = 5
    seen = []
    inner = session.prefill
    session.prefill = lambda ids, **kw: (seen.append(kw["dflash2_capture"]), inner(ids, **kw))[1]
    assert cycle._prefill_with_taps(
        session, native, tuple(range(12)), [0, 2], NS(device_synchronize=lambda: None)) == 100
    assert (seen[0].start_row, seen[0].rows) == (7, 5)
    assert {b.nbytes for b in allocated} == {5 * 4 * 2}
    assert appended == [(5, "bf16")] and native.ctx_len == 12


@pytest.mark.parametrize("start_row", [0, 3, 4, 7])
def test_prefill_capture_clips_rows_before_the_window(start_row):
    total, chunk = 10, 4
    copies = []
    runtime = NS(memcpy_async=lambda dst, src, nbytes, kind, stream: copies.append((dst, src, nbytes)))
    targets = DFlash2HiddenCaptureTargets(
        hidden_size=1, rows=total - start_row, start_row=start_row,
        buffers={1: DeviceBuffer(5000, (total - start_row) * 2)})
    for begin in range(0, total, chunk):
        Qwen35GGUFResidentSession._capture_dflash2_prefill_taps(
            None, layer_id=0, src_ptr=100 + begin * 2, chunk_start=begin,
            chunk_rows=min(chunk, total - begin), targets=targets, runtime=runtime)
    covered = {}
    for dst, src, nbytes in copies:
        for offset in range(0, nbytes, 2):
            covered[(dst + offset - 5000) // 2] = (src + offset - 100) // 2
    assert covered == {row - start_row: row for row in range(start_row, total)}
