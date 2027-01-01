"""Hy4.1 prompt reuse on a synthetic checkpoint: a restored prompt equals a cold one."""
from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.core.generators import drained
from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("hy41p")
    checkpoint(path, config(sparse=True, dfly=True, vision=True))
    tokenizer_files(path)
    return path


def tokens(seed, count):
    return tuple(int(t) for t in np.random.default_rng(seed).integers(0, 58, count))


def reused(output):
    return output.telemetry.diagnostics["prefix_cache"]["reused_tokens"]


@pytest.mark.parametrize("profile", ["production", "strict"])
def test_restored_logits_equal_a_cold_prefill(model, profile):
    from hipengine import LLM

    with closing(LLM(str(model), max_sequence_length=4096, execution_profile=profile)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()._read_prompt.__self__  # The generator, not its engine loop.

        def run(ids, forced, capacity):
            session = gen._make_session(capacity, len(ids))
            try:
                logits, run = drained(gen._read_prompt(session, ids, None, check=None))
                return np.stack([logits, *(session.step(t) for t in forced)]), run
            finally:
                session.close()

        shared, forced = tokens(0, 3000), tokens(1, 24)
        # Dense and sparse histories, a chunk boundary, and a prompt that leaves the shared part.
        for prompt, expected in ((shared[:1500], 0), (shared[:2600], 1024), (shared[:2560], 2048),
                                 (shared[:2561], 2560), (shared[:700] + tokens(2, 1900), 512), (shared, 2560)):
            # The same request shape cold and warm: capacity picks the attention row groups.
            capacity = len(prompt) + 40
            warm, skipped = run(prompt, forced, capacity)
            assert skipped.start == expected
            stored, gen.reuse = gen.reuse, PromptReuse(4096)
            gen.reuse.configure(SimpleNamespace(prefix_cache="off"))
            cold, none = run(prompt, forced, capacity)
            gen.reuse = stored
            assert not none.diagnostics()["lookup"]
            np.testing.assert_array_equal(warm, cold)


@pytest.mark.parametrize("tail", [1, 3, 9, 40])
@pytest.mark.parametrize("rows", [512, 2048])
def test_long_window_fork_matches_cold_logits(model, rows, tail):
    from hipengine import LLM

    common = tokens(5, 5 * 512 + 8)
    with closing(LLM(str(model), max_sequence_length=4096)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()._read_prompt.__self__
        gen.weights.prefill_rows = rows
        for seed, expected in [(1, 0), (2, 4 * 512), (3, 5 * 512), (1, 7 * 512)]:
            prompt = common + tokens(seed, 2 * 512 - 8 + tail)
            with closing(gen._make_session(4096, len(prompt))) as warm:
                logits, run = drained(gen._read_prompt(warm, prompt, None, check=None))
                assert run.start == expected
                got = np.stack([logits, warm.step(7)])
            with closing(gen._make_session(4096, len(prompt))) as cold:
                assert cold.rows == rows + tail
                logits = drained(gen._prefill(cold, prompt, check=None))
                np.testing.assert_array_equal(got, np.stack([logits, cold.step(7)]))


@pytest.mark.parametrize("tail", [0, 1, 300])
def test_last_tokens_that_join_a_chunk_leave_the_same_restore_points(model, tail, monkeypatch):
    from hipengine import LLM
    from hipengine.generation import hy4_gguf
    from hipengine.runtime import hy4_device

    prompt, seen = tokens(6, 7 * 512 + tail), []
    with closing(LLM(str(model), max_sequence_length=4096)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()._read_prompt.__self__
        gen.weights.prefill_rows = 2048
        for joins in (True, False):
            if not joins:
                for module in (hy4_gguf, hy4_device):
                    monkeypatch.setattr(module, "joins_tail", lambda weights: False)
            gen.reuse.clear()
            with closing(gen._make_session(4096, len(prompt))) as session:
                drained(gen._read_prompt(session, prompt, None, check=None))
            entries = sorted(gen.reuse._store, key=lambda entry: entry.tokens)
            seen.append([(e.tokens, e.nbytes, sorted(map(str, e.state.kept))) for e in entries])
    assert seen[0] == seen[1] and seen[0][-1][0] == 7 * 512


def test_public_requests_reuse_and_off_does_not(model):
    from hipengine import LLM, SamplingParams

    first, longer = tokens(3, 1300), tokens(3, 1300) + tokens(4, 900)
    outputs = {}
    for mode in ("radix", "off"):
        with closing(LLM(str(model), max_sequence_length=4096, prefix_cache=mode)) as llm:
            for name, params in (("greedy", SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)),
                                 ("sampled", SamplingParams(max_tokens=16, temperature=.9, seed=5, ignore_eos=True))):
                rows = [llm.generate_detailed([ids], params)[0] for ids in (first, longer)]
                outputs[mode, name] = [r.generated_token_ids for r in rows], [reused(r) for r in rows]
            gen = llm._get_text_generator()
            assert len(gen.reuse) == (4 if mode == "radix" else 0)
    for name, counts in (("greedy", [0, 1024]), ("sampled", [1024, 2048])):
        assert outputs["radix", name] == (outputs["off", name][0], counts)
        assert outputs["off", name][1] == [0, 0]


def test_images_reuse_only_their_own_pixels(model):
    from hipengine import LLM, SamplingParams

    from tests.test_gpu_hy41_vision import picture

    params = SamplingParams(max_tokens=8, temperature=0, ignore_eos=True)
    prompt = "look <s1> " + "and tell me more about it " * 60
    with closing(LLM(str(model), max_sequence_length=4096)) as llm:
        cold, warm, other = (llm.generate_multimodal_detailed(prompt, picture(seed), params) for seed in (0, 0, 1))
        assert warm.generated_token_ids == cold.generated_token_ids
        assert reused(cold) == reused(other) == 0 and reused(warm) >= 512
        # The same token IDs without pixels are a different prompt.
        ids = llm._get_text_generator()._image_prompt(prompt, picture(0))[1]
        assert reused(llm.generate_detailed([ids], params)[0]) == 0


@pytest.mark.parametrize("stream", [False, True])
def test_server_reports_cached_tokens(model, stream):
    import json

    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(model), served_model_name="hy41", max_context_tokens=4096))
    messages = [{"role": "user", "content": "please read this text with care " * 40}]
    cached = []
    with TestClient(app) as client:
        for _ in range(2):
            body = {"model": "hy41", "messages": messages, "max_tokens": 6, "temperature": .8, "stream": stream}
            if stream:
                body["stream_options"] = {"include_usage": True}
            response = client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            if stream:
                events = [json.loads(line[6:]) for line in response.text.splitlines()
                          if line.startswith("data: {")]
                usage = next(e["usage"] for e in reversed(events) if e.get("usage"))
            else:
                usage = response.json()["usage"]
            cached.append(usage["prompt_tokens_details"]["cached_tokens"])
            messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "and now"}]
    assert cached[0] == 0 and cached[1] >= 1024
