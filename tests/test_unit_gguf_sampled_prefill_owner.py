"""The logits producer owns packed sampling; the slot owns the selected token."""

from collections import Counter
from types import SimpleNamespace

import pytest

from hipengine.generation import GenerationRequest
from hipengine.generation import qwen35_gguf as gguf
from hipengine.generation.sampling import SampleResult, SamplingMode


@pytest.mark.parametrize("shared_owner", [False, True])
def test_native_prefill_samples_from_logits_owner_and_commits_to_slot(
    monkeypatch, shared_owner
):
    monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", "1")
    calls = []

    class Session:
        position = 0
        # Force block-table prefill even for a standalone session.
        kv_attention_source = "int8_direct"
        _device_kv_allocation = SimpleNamespace(block_ids=(8,), chunk_start_block_id=8)
        logits_ready = False

        def prefill_batch_native(self, prompts, *, sessions, **kwargs):
            assert kwargs["require_logits"] is True
            assert kwargs["return_logits"] is False
            assert sessions == [slot]
            sessions[0].position = len(prompts[0])
            self.logits_ready = True
            return [SimpleNamespace(token_id=0, logits=None)]

        def sample_native_from_packed_logits(self, row, params, state, *, output_session):
            assert self.logits_ready, "sampling read a slot instead of the packed logits owner"
            assert row == 0
            assert output_session is slot
            calls.append((self, output_session))
            state.observe(7)
            return SampleResult(
                token_id=7, logit=1.0, logprob=-0.2,
                mode=SamplingMode.GPU_SAMPLE, candidate_count=2,
            )

    slot = Session()
    owner = Session() if shared_owner else slot
    request = GenerationRequest(
        prompts=((10, 11),), max_tokens=2, temperature=0.7, top_p=0.95,
        ignore_eos=True,
    )
    row = gguf._GGUFResidentLoopRow(
        request_id=1, batch_id=0, row_index=0, request=request,
        prompt_ids=(10, 11), native_greedy=False, native_sampled=True,
        submitted_at=0.0,
        lease=gguf._GGUFResidentSessionLease(session=slot, pool_key=("test",)),
    )
    runner = gguf.Qwen35GGUFResidentModelRunner.__new__(gguf.Qwen35GGUFResidentModelRunner)
    runner.generator = SimpleNamespace(tokenizer=SimpleNamespace(
        eos_token_id=99, decode=lambda ids, **kwargs: "sample",
    ))
    runner._resident_batch_owner = owner if shared_owner else None
    runner._route_counts = Counter()
    runner._fallback_reasons = Counter()
    runner._prefix_cache = None
    runner._prefix_phase_add = lambda *a: None

    runner._prefill_sampled_chunk(row, row.prompt_ids, final_chunk=True)

    assert calls == [(owner, slot)]
    assert row.slot.generated_ids == [7]
    assert row.sampling_state.generated_tokens == [7]
    assert row.full_vocab_logits_d2h is False
    assert row.logits_d2h_bytes == 0
    assert runner._route_counts["native_sampler_row_launches"] == 1


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("cap,length,widths", [
    (0, 2019, [2019]), (1024, 1024, [1024]), (1024, 2019, [1024, 995]),
    (1024, 2049, [1024, 1023, 2]),
])
def test_sampled_prefill_is_cut_to_the_row_cap(monkeypatch, native, cap, length, widths):
    monkeypatch.setattr(gguf, "backend_package_capability", lambda backend, name, default=None: (
        {"geometry": cap} if name == "GGUF_WHOLE_PROMPT_PREFILL_MAX_ROWS" else default))
    calls, finished = [], []
    sink = object()

    class Stop(Exception):
        pass

    class Session:
        position = 0
        runner = SimpleNamespace(
            backend="hip_gfx1151", weights=SimpleNamespace(geometry="geometry"))

        def prefill_batch_native(self, prompts, **kwargs):
            calls.append((prompts[0], kwargs))
            self.position += len(prompts[0])
            return [SimpleNamespace(token_id=0, logits=None)]

    session = Session()
    row = SimpleNamespace(
        slot=None, request_id=1, prompt_ids=tuple(range(length)), native_sampler=native,
        mtp2_candidate_budget=1, prefix_reused_tokens=0, incremental_prefill=None, prefill_ms=0.0, prefill_chunk_count=0,
        lease=SimpleNamespace(session=session))
    runner = gguf.Qwen35GGUFResidentModelRunner.__new__(gguf.Qwen35GGUFResidentModelRunner)
    runner._resident_batch_owner = None
    runner._prefix_cache = None
    monkeypatch.setattr(runner, "_prepare_sampled_prefill", lambda row: (None, None), raising=False)
    monkeypatch.setattr(runner, "_packed_execution_owner", lambda s: s, raising=False)
    monkeypatch.setattr(
        runner, "_begin_mtp2_prompt_streaming", lambda rows: (sink,), raising=False)

    def finish(rows, sinks, *, success):
        finished.append(success)
        raise Stop  # the prefill calls are complete here

    monkeypatch.setattr(runner, "_finish_mtp2_prompt_streaming", finish, raising=False)
    with pytest.raises(Stop):
        runner._prefill_sampled_chunk(row, row.prompt_ids, final_chunk=True)

    assert finished == [True]
    assert [len(tokens) for tokens, _ in calls] == widths
    assert tuple(token for tokens, _ in calls for token in tokens) == row.prompt_ids
    last = [False] * (len(widths) - 1) + [True]
    # The adapter closes the sink, once the prompt is complete.
    assert not any(kw["finish_target_hidden_sinks"] for _, kw in calls)
    assert [kw.get("sample_output", True) for _, kw in calls] == last
    assert [kw["return_logits"] for _, kw in calls] == [x and not native for x in last]
    starts = [kw["target_hidden_chunk_starts"][0] for _, kw in calls]
    assert starts == [sum(widths[:i]) for i in range(len(widths))]
    assert all(kw["full_prompt_lengths"] == [length] for _, kw in calls)
