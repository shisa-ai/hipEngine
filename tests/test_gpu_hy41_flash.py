"""Hy4.1 Flash end to end on a synthetic checkpoint, through the public API."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from tests._hy41_checkpoint import checkpoint, tokenizer_files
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
