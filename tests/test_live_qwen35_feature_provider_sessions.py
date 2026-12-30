"""Real LLM requests for target-session reuse (explicit target and drafter paths)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests._rocm_guard import hip_runtime_available
# Register at collection so pytest's per-test registry restore retains the
# lazily imported graph launcher for both parametrized provider requests.
from hipengine.speculative import native_cycle_graph  # noqa: F401


@pytest.mark.parametrize("method", ["eagle4", "dspine", "dflash2"])
def test_public_feature_provider_reuses_target_and_matches_ar(method):
    if not hip_runtime_available():
        pytest.skip("HIP runtime unavailable")
    model = os.environ.get("HIPENGINE_TEST_QWEN38_GGUF")
    drafter_env = {
        "eagle4": "HIPENGINE_TEST_EAGLE4_DRAFTER",
        "dspine": "HIPENGINE_TEST_DSPINE_DRAFTER",
        "dflash2": "HIPENGINE_TEST_DFLASH2_DRAFTER",
    }[method]
    drafter = os.environ.get(drafter_env)
    if not model or not drafter or not Path(model).is_file() or not Path(drafter).is_dir():
        pytest.skip(f"set HIPENGINE_TEST_QWEN38_GGUF and {drafter_env}")
    from hipengine import LLM, SamplingParams

    llm = LLM(model, backend="hip_gfx1151", speculative_provider=method, draft_model=drafter,
              max_sequence_length=256, max_active_requests=1)
    params = SamplingParams(temperature=0, max_tokens=17, ignore_eos=True)
    try:
        for i, prompt in enumerate((
            "Explain why the sky is blue in one sentence.",
            "日本語で短く、猫について教えてください。",
        )):
            ar = llm.generate_detailed([prompt], params)[0]
            output = llm.generate_speculative_detailed([prompt], params)[0]
            assert len(output.generated_token_ids) == params.max_tokens
            assert output.generated_token_ids == ar.generated_token_ids
            assert output.telemetry.decode_state.execution_path.startswith(f"qwen35_gguf_{method}_")
            diag = output.telemetry.diagnostics
            assert diag["target_session_reused"] is (i > 0)
            assert diag["graph_verify_cycles"] == diag["draft_forwards"] > 0
            chunks = list(llm.stream_speculative_detailed(prompt, params))
            assert len(chunks) > 2
            assert chunks[0].finish_details is None
            assert "".join(chunk.text for chunk in chunks) == output.text
            assert chunks[-1].generated_token_ids == ar.generated_token_ids
            assert chunks[-1].telemetry.diagnostics["target_session_reused"] is True
            assert sum(chunk.finish_details is not None for chunk in chunks) == 1
        if method == "dflash2":
            # Greedy control matches AR. A sampled draw can fall on a boundary that
            # single-row and block verification round differently, so it must repeat.
            close = tuple(llm._get_text_generator().tokenize("</think>"))
            for temperature in (0.0, 0.7):
                controlled = SamplingParams(
                    temperature=temperature, top_p=0.95, seed=11, max_tokens=33, ignore_eos=True,
                    thinking_close_token_ids=close, thinking_hard_token_cap=12)
                route = (llm.generate_detailed if temperature == 0.0
                         else llm.generate_speculative_detailed)
                want = route([prompt], controlled)[0]
                got = llm.generate_speculative_detailed([prompt], controlled)[0]
                assert got.generated_token_ids == want.generated_token_ids
                assert got.finish_details == want.finish_details
                assert got.finish_details.reasoning_tokens == 12 + len(close)
            # Storage starts at 128 committed tokens. The last emitted token
            # has not run through the target, so it is not in the checkpoint.
            generator = llm._get_text_generator()
            store = generator._speculative_provider._prompts
            history = tuple(generator.tokenize("List the planets and one fact about each. " * 24))
            question = tuple(generator.tokenize("\nNow name the largest one."))
            for committed, expected in ((125, 0), (127, 0), (128, 128), (129, 129), (178, 178)):
                store.clear()
                first = history[:committed - params.max_tokens + 1]
                reply = llm.generate_speculative_detailed([first], params)[0].generated_token_ids
                assert len(first) + len(reply) - 1 == committed
                turn = first + tuple(reply) + question
                chunks = list(llm.stream_speculative_detailed(turn, params))
                resumed = chunks[-1]
                cache = resumed.telemetry.diagnostics["prefix_cache"]
                assert cache["reused_tokens"] == expected
                assert cache["prefilled_tokens"] == len(turn) - expected
                store.clear()
                cold = llm.generate_speculative_detailed([turn], params)[0]
                assert cold.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
                assert resumed.generated_token_ids == cold.generated_token_ids
                assert "".join(chunk.text for chunk in chunks) == cold.text
        # Closing the public iterator must retire its service child, even though
        # the target and draft caches remain available for subsequent requests.
        stream = llm.stream_speculative_detailed("Write a detailed story about a cat.",
                                                 SamplingParams(temperature=0, max_tokens=65, ignore_eos=True))
        next(stream)
        stream.close()
        assert llm.live_loop_snapshot()["engine_service"]["active_children"] == 0
        recovered = llm.generate_speculative_detailed([prompt], params)[0]
        assert recovered.generated_token_ids == ar.generated_token_ids
    finally:
        llm.close()
