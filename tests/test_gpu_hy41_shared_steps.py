"""Several Hy4.1 sessions that take their steps together, on synthetic checkpoints."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module", params=["dense", "sparse"])
def served(request, tmp_path_factory):
    from hipengine import LLM

    path = tmp_path_factory.mktemp("shared")
    checkpoint(path, config(sparse=request.param == "sparse", dfly=True))
    tokenizer_files(path)
    with closing(LLM(str(path), max_sequence_length=4096, max_active_requests=8, prefix_cache="off")) as llm:
        llm.prepare()
        # Prompts on both sides of the length from which the sparse layers select what they read.
        yield llm, [5, 2070, 130, 2045] if request.param == "sparse" else [5, 40, 130, 21]


def opened(gen, prompt, *, drafts=False, room=80):
    from hipengine.runtime.hy4_device import Hy4DeviceSession
    from hipengine.runtime.hy4_dfly import Hy4DflySession

    kind, options = (Hy4DflySession, {"drafter": gen.model.dfly}) if drafts else (Hy4DeviceSession, {})
    session = kind(gen.model.config, gen.weights, gen.engram, len(prompt) + room, prompt_length=len(prompt), **options)
    for at in range(0, len(prompt), session.rows):
        logits = session.prefill_chunk(prompt[at:at + session.rows], logits=at + session.rows >= len(prompt))
    return session, logits


def prompts(lengths):
    rng = np.random.default_rng(4)
    return [rng.integers(0, 58, n).tolist() for n in lengths]


def fetched(session, name, count):
    from hipengine.core.hip import MemcpyKind

    out = np.empty(count, np.float32)
    session._synchronize()
    session.runtime.memcpy(out.ctypes.data, session._buf[name], out.nbytes, MemcpyKind.DEVICE_TO_HOST)
    return out


def test_a_shared_step_has_the_bits_of_steps_of_their_own(served):
    from hipengine.runtime.hy4_device import Hy4SharedSteps

    llm, lengths = served
    gen = llm._get_text_generator().inner
    asked = prompts(lengths)
    alone, beside = ([opened(gen, prompt)[0] for prompt in asked] for _ in range(2))
    shared = Hy4SharedSteps(gen.model.config, gen.weights, gen.engram)
    rng = np.random.default_rng(5)
    try:
        for step in range(12):
            members = [0, 1, 2, 3] if step < 5 else [3, 1] if step < 8 else [2, 0, 3]
            tokens = rng.integers(0, 58, len(members)).tolist()
            found = shared.step_rows([beside[i] for i in members], tokens)
            if step == 10:  # Steps of its own in between.
                members, tokens, found = [1], [7], [beside[1].step(7)]
            for i, token, row in zip(members, tokens, found, strict=True):
                np.testing.assert_array_equal(np.asarray(row), alone[i].step(token), err_msg=f"step {step}, session {i}")
                assert (beside[i].position, beside[i].history) == (alone[i].position, alone[i].history)
            if step == 10:
                for i in (2, 0, 3):
                    alone[i].step(int(beside[i].history[-1]))
    finally:
        for session in (*alone, *beside, shared):
            session.close()


def test_a_session_drafts_again_after_shared_steps(served, monkeypatch):
    from hipengine.runtime.hy4_device import Hy4DeviceSession, Hy4SharedSteps

    llm, lengths = served
    gen = llm._get_text_generator().inner
    # The checks of its own score attention in FP16 and a single row in FP32, which this random network blows up.
    monkeypatch.setattr(gen.weights, "_half_scores", None)
    asked = prompts(lengths)[:3]
    plain, drafting = ([opened(gen, prompt, drafts=drafts)[0] for prompt in asked] for drafts in (False, True))
    shared = Hy4SharedSteps(gen.model.config, gen.weights, gen.engram)
    rng = np.random.default_rng(6)
    try:
        for step in range(18):
            tokens = rng.integers(0, 58, 3).tolist()
            want = [session.step(token) for session, token in zip(plain, tokens, strict=True)]
            if step % 6 < 3:  # Also where a check has left tokens that the next ones do not follow.
                got = [session.step(token) for session, token in zip(drafting, tokens, strict=True)]
            else:
                got = shared.step_rows(drafting, tokens)
            for row, exact in zip(got, want, strict=True):  # Drafts without shared steps are off by up to 0.09 here.
                assert np.linalg.norm(row - exact) < 0.15 * np.linalg.norm(exact - exact.mean()), step
        assert all(session.stats["drafts"] >= 8 for session in drafting)
    finally:
        for session in (*plain, *drafting, shared):
            session.close()
    # The drafter starts from the state that a step of its own leaves.
    sessions, control = [opened(gen, prompt, drafts=True)[0] for prompt in asked[:2]], opened(gen, asked[0], drafts=True)[0]
    shared = Hy4SharedSteps(gen.model.config, gen.weights, gen.engram)
    try:
        shared.step_rows(sessions, [5, 6])
        Hy4DeviceSession.step(control, 5)
        width = gen.model.config.hidden
        assert sessions[0]._source == 0
        np.testing.assert_array_equal(fetched(sessions[0], "d_target", width), fetched(control, "d_target", width))
    finally:
        for session in (*sessions, control, shared):
            session.close()


def test_a_shared_step_refuses_what_a_step_would(served):
    from hipengine.runtime.hy4_device import Hy4SharedSteps

    llm, _ = served
    gen = llm._get_text_generator().inner
    sessions = [opened(gen, [1, 2, 3], room=1)[0] for _ in range(2)]
    shared = Hy4SharedSteps(gen.model.config, gen.weights, gen.engram)
    try:
        with pytest.raises(ValueError, match="2 to 8 sessions"):
            shared.step_rows(sessions[:1], [1])
        with pytest.raises(ValueError, match="vocabulary"):
            shared.step_rows(sessions, [1, 64])
        assert [session.position for session in sessions] == [3, 3]
        shared.step_rows(sessions, [1, 2])
        with pytest.raises(ValueError, match="room"):
            shared.step_rows(sessions, [1, 2])
    finally:
        for session in (*sessions, shared):
            session.close()


@pytest.mark.parametrize("ask", [dict(temperature=0), dict(temperature=0.8, seed=3), dict(temperature=0, logprobs=True, top_logprobs=2)], ids=str)
def test_requests_share_steps_through_the_public_interface(served, ask):
    from hipengine import SamplingParams

    llm, _ = served
    runner = llm._get_text_generator()._runner
    texts = ["one prompt", "another prompt, which is longer", "a third", "and the last of the four prompts"]
    params = SamplingParams(max_tokens=20, ignore_eos=True, **ask)
    runner.pass_widths.clear()
    together = llm.generate_detailed(texts, params)
    assert runner.pass_widths[4] >= 10 and llm._get_text_generator().inner._shared is not None
    again = llm.generate_detailed(texts, params)
    assert [(o.text, o.generated_token_ids, o.token_logprobs) for o in together] == [
        (o.text, o.generated_token_ids, o.token_logprobs) for o in again]
    for text, output in zip(texts, together, strict=True):
        assert output.prompt_tokens == len(llm.tokenize(text)) and len(output.generated_token_ids) == 20
        assert len(output.token_logprobs) == (20 if "logprobs" in ask else 0)
