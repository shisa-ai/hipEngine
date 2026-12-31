"""Exercise Laguna's bounded service child with real target and drafter weights."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest


def test_repeated_code_and_long_prompts_reuse_only_clean_laguna_sessions(monkeypatch, hip_test_target_arch):
    model = os.environ.get("HIPENGINE_TEST_LAGUNA_GGUF")
    draft = os.environ.get("HIPENGINE_TEST_LAGUNA_DRAFTER")
    if not model or not draft or not Path(model).is_file() or not Path(draft).is_dir():
        pytest.skip("set HIPENGINE_TEST_LAGUNA_GGUF and HIPENGINE_TEST_LAGUNA_DRAFTER")
    if hip_test_target_arch != "gfx1151":
        pytest.skip("Laguna public generation requires gfx1151")

    from hipengine import LLM, SamplingParams
    from hipengine.chat.poolside_v1 import render_poolside_v1_chat
    from hipengine.core.memory import copy_device_to_host, host_array_ptr
    from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled
    from hipengine.generation.registry import GenerationRequest
    from hipengine.runtime.laguna_gguf_runner import LagunaGGUFResidentSession
    from hipengine.speculative.laguna_dflash import LagunaDFlashResidentDrafter

    # A finite prediction on the last row can hide a bad earlier row. The
    # drafter consumes every captured BF16 value, including the first token.
    prefill = LagunaGGUFResidentSession.prefill

    def check_prefill(self, token_ids, *, capture_rows=None, stream=0):
        result = prefill(self, token_ids, capture_rows=capture_rows, stream=stream)
        if capture_rows is None:
            return result
        bits = np.empty((capture_rows.rows, capture_rows.hidden_size), dtype=np.uint16)
        for depth, buffer in capture_rows.buffers.items():
            copy_device_to_host(host_array_ptr(bits), buffer, runtime=self.runtime)
            invalid = (bits & 0x7F80) == 0x7F80
            assert not invalid.any(), (depth, result.position, np.flatnonzero(invalid.any(axis=1)))
        return result

    monkeypatch.setattr(LagunaGGUFResidentSession, "prefill", check_prefill)

    # Record actual appends, not the configured maximum. Separate the initial
    # prompt from accepted decode rows by their absolute positions.
    appends = []
    append = LagunaDFlashResidentDrafter.append_target_hidden

    def observe(self, captures, *, positions, stream=0):
        append(self, captures, positions=positions, stream=stream)
        appends.append(tuple(positions))

    monkeypatch.setattr(LagunaDFlashResidentDrafter, "append_target_hidden", observe)
    llm = LLM(model, backend="hip_gfx1151", speculative_provider="dflash", draft_model=draft,
              speculative_candidate_budget=4, max_sequence_length=2048, max_active_requests=1)
    try:
        suite = Path(__file__).resolve().parents[1] / "benchmarks/prompts/mtpbench-code-repetition.jsonl"
        prompts = [tuple(llm.tokenize(render_poolside_v1_chat(
            json.loads(line)["messages"], enable_thinking=False, add_generation_prompt=True,
        ))) for line in suite.read_text(encoding="utf-8").splitlines()]
        # Two 64-row passes used to change the first prediction on this prompt.
        boundary = (prompts[0] * 2)[:128]
        prompts.append(boundary)
        # Cross the drafter's window, and end on a partial chunk.
        prompts.append((prompts[0] * (1025 // len(prompts[0]) + 1))[:1025])
        params = SamplingParams(max_tokens=32, temperature=0, kv_storage="bf16")
        provider = llm._get_text_generator()._speculative_provider
        owner = None
        for ids in prompts:
            appends.clear()
            first = llm.generate_speculative_detailed([ids], params)[0]
            assert first.telemetry.diagnostics["cycles"] > 0
            if owner is None:
                owner = provider._idle
            assert owner is not None and provider._idle is owner
            assert owner.prefill_chunk_size == 1024 and owner.drafter.max_append_rows == 128
            if ids == boundary:
                plain, = llm.generate_detailed([ids], SamplingParams(max_tokens=1, temperature=0, kv_storage="bf16"))
                assert first.generated_token_ids[:1] == plain.generated_token_ids
            # The drafter gets every row that it can still see, once and in order.
            prompt_rows = [p for p in appends if p[0] < len(ids)]
            assert [row for p in prompt_rows for row in p] == list(range(max(0, len(ids) - 512), len(ids)))
            assert max(map(len, prompt_rows)) <= 128
            chunks = list(llm.stream_speculative_detailed(ids, params))
            assert chunks[-1].generated_token_ids == first.generated_token_ids
            assert "".join(chunk.text for chunk in chunks) == first.text
            assert chunks[-1].telemetry.timing["provider_load_ms"] == 0
            assert provider._idle is owner
            assert owner.target.position == -1 and owner.drafter.committed_context_tokens == 0

        # Cancel during the first chunk. No second chunk may run, and
        # the next call must not inherit a partially primed session.
        token = GenerationCancellationToken()

        def interrupt(self, captures, *, positions, stream=0):
            observe(self, captures, positions=positions, stream=stream)
            token.cancel()

        appends.clear()
        with monkeypatch.context() as patch:
            patch.setattr(LagunaDFlashResidentDrafter, "append_target_hidden", interrupt)
            request = GenerationRequest(prompts=(prompts[-1],), max_tokens=32, temperature=0,
                                        top_p=1, ignore_eos=False, kv_storage="bf16", cancellation_token=token)
            handle = llm._get_text_generator().submit_speculative_child(request, streaming=True)
            with pytest.raises(GenerationCancelled):
                handle.result()
        assert [row for p in appends for row in p] == list(range(1025 - 512, 1024))
        assert provider._idle is None and owner.closed and owner.target.closed and owner.drafter._closed
        retry, = llm.generate_speculative_detailed([prompts[-1]], params)
        assert retry.generated_token_ids == first.generated_token_ids
        assert provider._idle is not None and provider._idle is not owner
        owner = provider._idle
    finally:
        llm.close()
    assert owner.closed and owner.target.closed and owner.drafter._closed
