"""The recorded greedy PARO step against the same step run eagerly, on real weights."""
import hashlib
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
from test_live_paro_mtp_rollback import _hip_available

pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is unavailable")


def _model():
    model = Path(os.environ.get(
        "HIPENGINE_TEST_PARO_MTP_MODEL", "/models/hipengine/Qwen3.6-35B-A3B-PARO-packed-MTP-BF16"))
    if not model.is_dir():
        pytest.skip("packed PARO model is unavailable")
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (model / name).exists():
            pytest.skip(f"packed PARO model is incomplete: missing {name}")
    return model


# First, because the shared session below keeps a second copy of the model loaded.
@pytest.mark.parametrize("policy", ["protect_decode", "fair"])  # Of LLM.generate() and of serve.
def test_a_lone_request_records_its_steps_until_another_prompt_is_read(policy, monkeypatch, hip_test_target_arch):
    from hipengine import LLM, SamplingParams
    from hipengine.generation.qwen35_paro import Qwen35ParoResidentModelRunner as Runner

    monkeypatch.setenv("HIPENGINE_PREFILL_DECODE_POLICY", policy)
    recorded, steps, answers, threads = Runner._try_greedy_graph, [], [], []
    prompt, params = "Write a story about a lighthouse keeper.", SamplingParams(max_tokens=200, ignore_eos=True)

    def step(self, row, position):
        steps.append(recorded(self, row, position))
        if len(steps) == 60 and with_other:
            threads.append(threading.Thread(target=lambda: answers.append(
                llm.generate_detailed(["The capital of Japan is"], SamplingParams(max_tokens=1))[0].text)))
            threads[0].start()
        return steps[-1]

    with_other = False
    # Two slots suffice for the concurrent one-token prompt. The default of
    # eight does not fit beside the model in the 24 GB of a W7900.
    llm = LLM(str(_model()), max_active_requests=2 if hip_test_target_arch == "gfx1100" else 8, max_sequence_length=1024)
    try:
        monkeypatch.setattr(Runner, "_try_greedy_graph", lambda self, row, position: False)
        eager = llm.generate_detailed([prompt], params)[0].generated_token_ids
        monkeypatch.setattr(Runner, "_try_greedy_graph", step)
        assert llm.generate_detailed([prompt], params)[0].generated_token_ids == eager
        assert steps == [True] * 199
        steps.clear()
        with_other = True
        tokens = llm.generate_detailed([prompt], params)[0].generated_token_ids
        threads[0].join()
        assert tokens == eager
        assert [answer.strip() for answer in answers] == ["Tokyo"]
        if policy == "protect_decode":  # Admitted at once, but read after the first answer.
            assert steps == [True] * 199
        else:  # Read in between: the first request goes on step by step, and records no second time.
            assert steps[:60] == [True] * 60 and not steps[-1]
            assert steps == sorted(steps, reverse=True)
    finally:
        llm.close()


@pytest.fixture(scope="module")
def session():
    from hipengine.runtime.qwen35_paro_runner import Qwen35ParoNextTokenRunner, Qwen35ParoResidentSession

    with Qwen35ParoResidentSession(Qwen35ParoNextTokenRunner(_model()), max_sequence_length=2048) as session:
        yield session


def _host(session, ptr, nbytes, dtype=np.uint8):
    out = np.empty(nbytes // np.dtype(dtype).itemsize, dtype)
    copy_device_to_host(host_array_ptr(out), DeviceBuffer(ptr, nbytes), runtime=session.runtime)
    return out


def _decode(session, prompt, steps, *, recorded):
    """Token, logits after every step, and the recurrent and K/V state at the end."""

    session.reset()
    session.prefill_native(prompt, sample=True)
    start, end = len(prompt), len(prompt) + steps
    splits = -(-end // session.decode_chunk_size)
    seen = []

    def look():
        session.runtime.device_synchronize()
        logits = _host(session, session.lm_logits.ptr, session.vocab_size * 4, np.float32)
        assert np.isfinite(logits).all()
        seen.append((int(logits.argmax()), hashlib.sha256(logits.tobytes()).hexdigest()))

    if recorded:
        with session.capture_decode_graph(position=start, max_replay_steps=steps) as graph:
            for _ in range(steps):
                graph.replay(1)
                look()
    else:
        # The graph plans its attention for the last step, so the eager steps do here too: from
        # 1,024 planned tokens on another kernel reads the cache, which rounds differently.
        session._decode_graph_context_limit = end
        try:
            session._set_position(start)
            for step in range(steps):
                session._step_from_device_token(
                    position=start + step, num_splits=splits, advance_position=True, stream=0)
                look()
        finally:
            session._decode_graph_context_limit = None
    state = {}
    for layers in (session.linear_states, session.full_caches):
        for layer, owner in layers.items():
            for part in (2, 3):
                state[layer, part] = hashlib.sha256(_host(session, owner[part].ptr, owner[part].nbytes)).hexdigest()
    return seen, state


# Chunks of 256 tokens, the switch of kernels at 1,024, and one length next to neither.
@pytest.mark.parametrize("prompt,steps", [(4, 40), (250, 12), (600, 90), (1015, 20), (1300, 8)])
def test_recorded_greedy_steps_equal_eager_ones(session, prompt, steps):
    tokens = [(7919 * k) % 50000 + 100 for k in range(prompt)]
    eager = _decode(session, tokens, steps, recorded=False)
    first = _decode(session, tokens, steps, recorded=True)
    assert [token for token, _ in first[0]] == [token for token, _ in eager[0]]
    assert first == eager
    assert _decode(session, tokens, steps, recorded=True) == eager  # Also after a reset.
