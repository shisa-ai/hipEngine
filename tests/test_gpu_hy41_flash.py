"""Hy4.1 Flash end to end on a synthetic checkpoint, through the public API."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from hipengine.core.generators import drained
from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("hy41")
    checkpoint(path)
    tokenizer_files(path)
    return path


def teacher_forced(session, tokens, prompt):
    out = [session.prefill_chunk(tokens[:prompt])]
    out += [session.step(t) for t in tokens[prompt:]]
    return np.stack(out)


def run(kind, gen, tokens, prompt):
    session = kind(gen.model.config, gen.weights, gen.engram, len(tokens), prompt_length=prompt)
    try:
        return teacher_forced(session, tokens, prompt)
    finally:
        getattr(session, "close", lambda: None)()


def test_expert_kernels_agree_with_the_strict_forward(model):
    """Bind only the INT4 expert kernels, so other production arithmetic cannot hide an error.

    The random network multiplies small differences by about 50, hence the bounds.
    """
    from hipengine import LLM
    from hipengine.runtime.hy4_device import Hy4DeviceSession, missing_capability
    from hipengine.runtime.hy4_runner import Hy4Session

    with closing(LLM(str(model), backend="hip_gfx1151", max_sequence_length=256, execution_profile="strict")) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        w = gen.weights
        assert gen.execution_profile == "strict" and missing_capability(w, gen.model.config) is None
        # Below and above the grouped threshold, off the tile size, and past the sliding window.
        for prompt in (1, 7, 33, 150):
            tokens = tuple(int(t) for t in np.random.default_rng(prompt).integers(0, 58, prompt + 6))
            assert not w._decode_dot4 and w._g128_gemm is None
            strict = run(Hy4DeviceSession, gen, tokens, prompt)
            spread = np.linalg.norm(strict - strict.mean(-1, keepdims=True), axis=-1)

            def error(kind):
                return (np.linalg.norm(run(kind, gen, tokens, prompt) - strict, axis=-1) / spread).max()

            assert error(Hy4Session) < 1e-3
            gen._bind_expert_prefill(w)
            assert error(Hy4DeviceSession) < 1e-2
            w._g128_gemm = w._g128_gate_up = None
            gen._bind_expert_decode(w)
            assert 0 < error(Hy4DeviceSession) < .3  # Miswired experts give about 1.4.
            w._decode_dot4.clear()


def test_histories_past_one_sort(tmp_path, monkeypatch):
    """Split score matrices change nothing, and prefill agrees with decoding beyond 16K positions."""
    from hipengine import LLM
    from hipengine.runtime import hy4_device

    cfg = config(sparse=True)
    cfg["text_config"]["max_position_embeddings"] = 1 << 20
    checkpoint(tmp_path, cfg)
    tokenizer_files(tmp_path)

    def last_rows(gen, tokens, prompt):
        s = hy4_device.Hy4DeviceSession(gen.model.config, gen.weights, gen.engram, len(tokens), prompt_length=prompt)
        try:
            for start in range(0, prompt, s.rows):
                logits = s.prefill_chunk(tokens[start:min(start + s.rows, prompt)])
            for token in tokens[prompt:]:
                logits = s.step(token)
            return logits, s._score_rows
        finally:
            s.close()

    def close(a, b, bound):
        return np.linalg.norm(a - b) < bound * np.linalg.norm(b - b.mean())

    with closing(LLM(str(tmp_path), backend="hip_gfx1151", max_sequence_length=20000, execution_profile="strict")) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        ids = np.random.default_rng(0).integers(0, 58, 18001).tolist()
        whole, rows = last_rows(gen, ids[:3001], 3001)
        assert rows == 512
        with monkeypatch.context() as patch:
            patch.setattr(hy4_device, "_SCORE_FLOATS", 3001 * 2 * 100)
            split, rows = last_rows(gen, ids[:3001], 3001)
        assert rows == 96 and close(split, whole, 1e-3)
        prefilled, _ = last_rows(gen, ids, 18001)
        decoded, _ = last_rows(gen, ids, 17998)
        assert close(decoded, prefilled, 1e-3)


def test_public_generation_uses_the_device_route(model, monkeypatch):
    from hipengine import LLM, SamplingParams
    from hipengine.generation import hy4_gguf

    made = []

    class Spy(hy4_gguf.Hy4DeviceSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(hy4_gguf, "Hy4DeviceSession", Spy)
    params = SamplingParams(max_tokens=8, temperature=0, ignore_eos=True)
    with closing(LLM(str(model), max_sequence_length=256)) as llm:
        prompt = "hello world, this is a test of the route. " * 2
        first, second = (llm.generate([prompt], params) for _ in range(2))
        assert first == second and len(made) == 2
        gen = llm._get_text_generator()
        assert gen.execution_profile == "production" and not gen.execution_profile_fell_back_to_strict
        assert gen.weights._g128_gemm is not None and gen.weights._decode_dot4
        assert gen.tokenize("ab1") == (1, 2, 28)


@pytest.mark.parametrize("drafts", [False, True])
def test_the_sketch_of_the_head_gives_the_same_answers(tmp_path, drafts):
    from hipengine import LLM, SamplingParams

    checkpoint(tmp_path, config(dfly=drafts))
    tokenizer_files(tmp_path)
    asks = [dict(temperature=0), dict(temperature=0, repetition_penalty=1.2), dict(temperature=0.3, seed=3),
            dict(temperature=1.0, seed=4, top_p=0.9), dict(temperature=0, logprobs=True, top_logprobs=2)]
    with closing(LLM(str(tmp_path), max_sequence_length=256, prefix_cache="off")) as llm:
        def answer(**ask):
            return llm.generate_detailed(["a prompt to go on from"], SamplingParams(max_tokens=24, ignore_eos=True, **ask))[0]

        likeliest = answer(temperature=0).generated_token_ids[0]
        asks.append(dict(temperature=0, suppress_token_ids=(likeliest,)))
        found = [answer(**ask) for ask in asks]
        weights = llm._get_text_generator().weights
        screen, weights.head_screen = weights.head_screen, None
        try:
            whole = [answer(**ask) for ask in asks]
        finally:
            weights.head_screen = screen
        assert screen.left > 0
        for one, other in zip(found, whole, strict=True):
            assert one.generated_token_ids == other.generated_token_ids and one.token_logprobs == other.token_logprobs
        assert likeliest not in found[-1].generated_token_ids


def test_streamed_text_matches_the_complete_answer(model):
    from hipengine import LLM, SamplingParams

    with closing(LLM(str(model), max_sequence_length=256)) as llm:
        prompt = "hello world, this is a stream. "
        for extra in ({}, {"stop": True}):
            params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)
            whole, = llm.generate_detailed(prompt, params)
            if extra:  # End on two consecutive tokens of the free-running answer.
                params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True,
                                        stop_token_sequences=(tuple(whole.generated_token_ids[9:11]),))
                whole, = llm.generate_detailed(prompt, params)
                assert whole.finish_details.reason == "stop"
            chunks = list(llm.stream_detailed(prompt, params))
            assert "".join(c.text for c in chunks) == whole.text
            assert chunks[-1].generated_token_ids == whole.generated_token_ids
            assert chunks[-1].finish_details == whole.finish_details
            assert len(chunks) > len(whole.generated_token_ids) // 2  # Not one block at the end.
        # An abandoned stream releases its session, so the next request runs.
        stream = llm.stream_detailed(prompt, params)
        next(stream)
        stream.close()
        assert llm.generate_detailed(prompt, params)[0].text == whole.text


@pytest.mark.parametrize("tail", [0, 1, 5, 31, 40, 300])
def test_large_chunks_equal_single_pieces(tmp_path_factory, tail):
    """Pieces that share one pass over the experts keep every bit of their own results, and so do the last tokens."""
    from hipengine import LLM

    path = tmp_path_factory.mktemp("hy41-chunks")
    checkpoint(path, config(sparse=True))
    tokenizer_files(path)
    ids = np.random.default_rng(3).integers(0, 58, 5 * 512 + tail).tolist()
    with closing(LLM(str(path), max_sequence_length=4096)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        with closing(gen._make_session(4096, len(ids))) as session:
            for at in range(0, len(ids), 512):
                logits = session.prefill_chunk(ids[at:at + 512])
            alone = np.stack([logits, session.step(7), session.step(9)])
        for rows in (512, 1024, 2048):
            gen.weights.prefill_rows = rows
            with closing(gen._make_session(4096, len(ids))) as session:
                assert session.joins_tail and session.rows == rows + tail and session.prefill_rows == 512
                calls, read = [], session.prefill_chunk
                session.prefill_chunk = lambda tokens, **kwargs: calls.append(len(tokens)) or read(tokens, **kwargs)
                logits = drained(gen._prefill(session, ids, check=None))
                assert sum(calls) == len(ids) and calls[-1] == 512 + tail
                np.testing.assert_array_equal(np.stack([logits, session.step(7), session.step(9)]), alone)
