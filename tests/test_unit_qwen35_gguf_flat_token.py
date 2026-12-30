from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from hipengine.dispatch import WorkItem, WorkKind
from hipengine.generation import GenerationRequest, GenerationStreamChunk
from hipengine.generation import qwen35_gguf
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner


class _Tokenizer:
    eos_token_id = 99


def _request(request_id: int = 0) -> GenerationRequest:
    return GenerationRequest(
        prompts=(f"request-{request_id}",),
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=True,
    )


def _runner(monkeypatch, *, profile: str = "production"):
    monkeypatch.setattr(
        qwen35_gguf,
        "hip_target_arch_environment",
        lambda arch: nullcontext(),
    )
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.generator = SimpleNamespace(
        target_arch="gfx1151",
        execution_profile=profile,
        execution_profile_fell_back_to_strict=False,
        dms_metadata_path=None,
        tokenizer=_Tokenizer(),
    )
    runner._route_counts = Counter()
    runner._rows = {}
    runner._last_flat_token_plan = None
    runner._execution_mutation_window = "unknown"
    runner._execution_step_request_id = None
    runner._execution_stepped_request_ids = set()
    runner._execution_committed_request_ids = set()
    runner._execution_completed_prefill_request_ids = set()
    runner._execution_device_phase_empty = False
    runner._begin_execution_step = lambda: None
    runner._mark_execution_stepped = lambda ids: runner._execution_stepped_request_ids.update(ids)
    runner._native_stream_chunk = lambda row: GenerationStreamChunk(text="")
    runner._finish_native_prefill = lambda row, result, *, native_compact_prefill: setattr(
        row, "slot", SimpleNamespace(generated_ids=[int(result.token_id)])
    )

    def record_native_token(row, token_id):
        row.slot.generated_ids.append(int(token_id))
        row.slot.prev_token = int(token_id)
        row.slot.seq_position += 1

    runner._record_native_token = record_native_token
    owner = SimpleNamespace()
    prefill_session = SimpleNamespace(
        position=2,
        kv_attention_source="paged",
    )
    decode_session = SimpleNamespace(
        position=5,
        kv_attention_source="paged",
    )
    runner._acquire_lease = lambda: SimpleNamespace(session=prefill_session)
    runner._packed_execution_owner = lambda session: owner
    runner._decode_session = decode_session
    runner._prefill_session = prefill_session
    calls = []

    def prefill_batch_native(
        prompts,
        *,
        sessions,
        full_prompt_lengths,
        return_logits,
        return_hidden_seeds,
        sample_output,
    ):
        calls.append(
            (
                tuple(tuple(prompt) for prompt in prompts),
                tuple(sessions),
                tuple(full_prompt_lengths),
                return_logits,
                return_hidden_seeds,
                sample_output,
            )
        )
        return [
            SimpleNamespace(token_id=7),
            SimpleNamespace(token_id=8),
        ][: len(prompts)]

    owner.prefill_batch_native = prefill_batch_native
    runner._flat_calls = calls
    return runner


def _rows(runner):
    prefill_row = SimpleNamespace(
        request_id=0,
        request=_request(0),
        sampling_request=None,
        prompt_ids=(1, 2, 3, 4),
        prompt_run=None,
        prefill_tokens_seen=0,
        prefill_ms=0.0,
        prefill_chunk_count=0,
        lease=None,
        slot=None,
        native_greedy=True,
        native_sampled=False,
        native_sampler=False,
        prefix_reused_tokens=0,
        mtp2_candidate_budget=0,
        resumable_prefill=None,
    )
    decode_row = SimpleNamespace(
        request_id=1,
        request=_request(1),
        sampling_request=None,
        prompt_ids=(1, 2),
        prompt_run=None,
        prefill_tokens_seen=2,
        prefill_ms=0.0,
        prefill_chunk_count=1,
        lease=None,
        slot=SimpleNamespace(
            session=runner._decode_session,
            prev_token=9,
            seq_position=5,
            generated_ids=[9],
            done=False,
            packed_decode_owner=None,
            native_decode_steps=0,
        ),
        native_greedy=True,
        native_sampled=False,
        native_sampler=False,
        prefix_reused_tokens=0,
        mtp2_candidate_budget=0,
        resumable_prefill=None,
        first_token_emitted=True,
    )
    runner._rows = {0: prefill_row, 1: decode_row}
    prefill_work = WorkItem(
        kind=WorkKind.PREFILL,
        request_ids=(0,),
        row_to_request=(0,),
        token_rows=((1, 2),),
        slot_ids=(0,),
        active_mask=(True, False),
    )
    decode_work = WorkItem(
        kind=WorkKind.DECODE,
        request_ids=(1,),
        row_to_request=(1,),
        slot_ids=(1,),
        active_mask=(False, True),
    )
    return prefill_row, decode_row, prefill_work, decode_work


def test_qwen35_flat_token_batch_runs_prefill_and_decode_rows_together(monkeypatch) -> None:
    runner = _runner(monkeypatch)
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    generated = runner.flat_token_batch(prefill_work, decode_work, commit=True)
    assert generated is not None
    assert [token.request_id for token in generated] == [1]
    assert generated[0].token_id == 8
    assert runner._flat_calls == [
        (
            ((1, 2), (9,)),
            (runner._prefill_session, runner._decode_session),
            (4, 6),
            False,
            False,
            True,
        )
    ]
    assert prefill_row.prefill_tokens_seen == 2
    assert prefill_row.prefill_chunk_count == 1
    assert decode_row.slot.generated_ids == [9, 8]
    assert decode_row.slot.seq_position == 6
    assert runner._route_counts["flat_token_steps"] == 1
    assert runner._route_counts["flat_token_prefill_rows"] == 1
    assert runner._route_counts["flat_token_decode_rows"] == 1
    assert runner._last_flat_token_plan["prefill_final"] is False


def test_flat_token_batch_captures_only_the_prefill_rows_for_later_drafting(monkeypatch):
    runner = _runner(monkeypatch)
    prefill, decode, prefill_work, decode_work = _rows(runner)
    sink = object()
    owner = runner._packed_execution_owner(runner._prefill_session)
    runner._plain_prompt_sink = lambda row: sink if row is prefill else pytest.fail("decode row captured")
    seen = {}

    def packed(prompts, **kwargs):
        seen.update(kwargs)
        return [SimpleNamespace(token_id=7), SimpleNamespace(token_id=8)]

    owner.prefill_batch_native = packed
    result = runner.flat_token_batch(prefill_work, decode_work, commit=True)
    assert result[0].token_id == 8
    assert seen["target_hidden_chunk_sinks"] == (sink, None)
    assert seen["target_hidden_request_ids"] == (prefill.request_id, decode.request_id)
    assert seen["target_hidden_chunk_starts"] == (0, 0)
    assert seen["finish_target_hidden_sinks"] is False


def test_qwen35_flat_token_batch_declines_strict_and_malformed_shapes(monkeypatch) -> None:
    runner = _runner(monkeypatch, profile="strict")
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    assert runner.flat_token_batch(prefill_work, decode_work, commit=True) is None
    assert runner._flat_calls == []

    runner = _runner(monkeypatch)
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    decode_row.native_sampled = True
    assert runner.flat_token_batch(prefill_work, decode_work, commit=True) is None

    runner = _runner(monkeypatch)
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    decode_row.slot.session.position = 4
    assert runner.flat_token_batch(prefill_work, decode_work, commit=True) is None

    runner = _runner(monkeypatch)
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    prefill_row.prompt_ids = (2, 2, 3, 4)
    assert runner.flat_token_batch(prefill_work, decode_work, commit=True) is None

    runner = _runner(monkeypatch)
    prefill_row, decode_row, prefill_work, decode_work = _rows(runner)
    with pytest.raises(ValueError, match="commit=True"):
        runner.flat_token_batch(prefill_work, decode_work, commit=False)
