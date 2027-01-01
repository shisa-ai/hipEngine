"""Live tier: several Muse Glimmer 1.5 conversations that share their steps and checks."""

from __future__ import annotations

from contextlib import ExitStack, closing

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from tests._rocm_guard import hip_runtime_available
from tests.support.muse_glimmer_artifacts import DRAFT_15 as DRAFT, TARGET_15 as TARGET

pytestmark = pytest.mark.skipif(
    not hip_runtime_available() or not TARGET.exists() or not DRAFT.exists(),
    reason="needs ROCm and the local Muse Glimmer 1.5 artifacts")

PROMPTS = ("Write a merge sort in Python.", "Explain why the sky is blue, in three paragraphs.",
           "def f(x):\n    return x + 1\n" * 30, "List ten European capitals with one fact each.")


@pytest.fixture(scope="module")
def llm():
    with closing(LLM(str(TARGET), max_sequence_length=2048, prefix_cache="off", draft_model=str(DRAFT),
                     speculative_provider="dflash", max_active_requests=4)) as llm:
        yield llm


@pytest.fixture(scope="module")
def generator(llm):
    inner = llm._get_text_generator()
    while hasattr(type(inner), "inner"):
        inner = inner.inner
    return inner


def _read(generator, sessions):
    ids = [list(generator.tokenize(prompt)) for prompt in PROMPTS]
    return [int(np.argmax(session.prefill(tokens))) for session, tokens in zip(sessions, ids)]


def test_a_step_has_the_same_bits_alone_and_in_company(generator):
    from hipengine.runtime.muse_glimmer_shared import Check, SharedChecks

    main = generator._ensure_session()
    with ExitStack() as owned:
        sessions = [owned.enter_context(closing(main.sibling())) for _ in range(8)]
        beside, alone = sessions[:4], sessions[4:]
        shared = owned.enter_context(closing(SharedChecks(main, ())))
        tokens = _read(generator, beside)
        assert _read(generator, alone) == tokens
        for step in range(9):
            members = (0, 1, 2, 3) if step < 4 else (3, 1) if step < 6 else (2, 0, 1)
            found = shared.run([Check(beside[i], (tokens[i],), greedy=False) for i in members])
            for i, (row,) in zip(members, found, strict=True):
                want = alone[i].decode_step(tokens[i], remaining_steps=40)
                np.testing.assert_array_equal(row, want, err_msg=f"step {step}, conversation {i}")
                assert beside[i].history.tolist() == alone[i].history.tolist()
                tokens[i] = int(want.argmax())


def test_a_shared_int8_check_agrees_with_one_of_its_own(generator):
    from hipengine.runtime.muse_glimmer_shared import Check, SharedChecks

    main, taps = generator._ensure_session(), tuple(generator._speculative_provider._ensure_drafter().config.target_layers)
    continuation = list(generator.tokenize(" and then it returns the sorted list, which is what we want"))
    with ExitStack() as owned:
        sessions = [owned.enter_context(closing(main.sibling())) for _ in range(6)]
        beside, alone = sessions[:3], sessions[3:]
        shared = owned.enter_context(closing(SharedChecks(main, taps)))
        _read(generator, beside), _read(generator, alone)
        for session in sessions:
            owned.enter_context(session.uniform_verification(generator.uniform_verify_variant))
        rows = (5, 7, 4)
        checks = [Check(session, continuation[:count], taps, greedy=False) for session, count in zip(beside, rows)]
        found = shared.run(checks)
        for session, count in zip(beside, rows):
            session.truncate(session.length - count)
        again = shared.run(checks)
        for session, count, one, two in zip(alone, rows, found, again, strict=True):
            np.testing.assert_array_equal(one, two)
            want, _ = session.verify_with_taps(continuation[:count], taps)
            assert np.linalg.norm(one - want) < 2e-2 * np.linalg.norm(want - want.mean(axis=1, keepdims=True))
            np.testing.assert_array_equal(one.argmax(axis=1), want.argmax(axis=1))


def test_drafts_in_company_are_those_that_a_request_gets_alone(generator):
    main, drafter = generator._ensure_session(), generator._speculative_provider._ensure_drafter()
    taps, mask = tuple(drafter.config.target_layers), generator._speculative_provider._dcfg.mask_token_id
    with ExitStack() as owned:
        sessions = [owned.enter_context(closing(main.sibling())) for _ in range(3)]
        drafters = [owned.enter_context(closing(drafter.sibling())) for _ in range(3)]
        anchors = []
        for session, own, prompt in zip(sessions, drafters, PROMPTS):
            logits, _ = session.prefill_with_taps(list(generator.tokenize(prompt)), taps, tap_sink=own.inject)
            anchors.append(int(np.argmax(logits)))
        owned.enter_context(main.uniform_verification(generator.uniform_verify_variant))
        for widths in ((5, 6, 5), (2, 9), (4, 2, 3)):
            blocks = [np.array([anchor] + [mask] * (width - 1)) for anchor, width in zip(anchors, widths)]
            held = [own.context_length for own in drafters]
            together = drafter.draft_blocks(list(zip(drafters, blocks)), verifier=main._int8_verify)
            assert together == drafter.draft_blocks(list(zip(drafters, blocks)), verifier=main._int8_verify)
            alone = [own.draft_block_ids(block, verifier=main._int8_verify) for own, block in zip(drafters, blocks)]
            assert [len(ids) for ids in together] == [width - 1 for width in widths]
            assert together == alone and held == [own.context_length for own in drafters]
        with pytest.raises(ValueError, match="more than the 16"):
            drafter.draft_blocks([(own, np.array([1] + [mask] * 7)) for own in drafters], verifier=main._int8_verify)


def _ask(engine, generator, asked, *, drafts):
    from hipengine.generation.registry import GenerationRequest

    requests = [GenerationRequest(prompts=(tuple(generator.tokenize(prompt)),), top_p=1.0, ignore_eos=True, **asked)
                for prompt in PROMPTS[:3]]
    submit = engine.submit_speculative_detailed if drafts else engine.submit_detailed
    submissions = [submit(request) for request in requests]
    while not all(map(engine.generation_complete, submissions)):
        engine.poll(max_ticks=1)
    return [engine.take_result(submission)[0] for submission in submissions]


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("asked", [dict(max_tokens=40, temperature=0.0), dict(max_tokens=24, temperature=0.8, seed=7)], ids=str)
def test_requests_together_answer_as_alone(llm, generator, drafts, asked):
    engine = llm._get_text_generator()
    runner = engine._runner
    runner.pass_widths.clear()
    together = _ask(engine, generator, asked, drafts=drafts)
    assert runner.pass_widths.get(3, 0) >= 4
    assert [o.generated_token_ids for o in _ask(engine, generator, asked, drafts=drafts)] == [
        o.generated_token_ids for o in together]
    params = SamplingParams(ignore_eos=True, **asked)
    generate = llm.generate_speculative_detailed if drafts else llm.generate_detailed
    alone = [generate([prompt], params)[0] for prompt in PROMPTS[:3]]
    if not drafts or not asked["temperature"]:  # Draws from INT8 rows may differ with the number of rows.
        assert [o.generated_token_ids for o in together] == [o.generated_token_ids for o in alone]
    if drafts:
        assert all(o.telemetry.diagnostics["specdec2_mtp2"]["accepted_draft_tokens"] > 0 for o in together)
    assert not any(lane.busy for lane in generator._lanes)


def test_a_cancelled_answer_gives_its_conversation_back(llm, generator):
    from hipengine.generation.registry import GenerationRequest

    engine = llm._get_text_generator()
    requests = [GenerationRequest(prompts=(tuple(generator.tokenize(prompt)),), top_p=1.0, ignore_eos=True,
                                  max_tokens=60, temperature=0.0) for prompt in PROMPTS[:2]]
    first, second = (engine.submit_speculative_detailed(request) for request in requests)
    for _ in range(12):
        engine.poll(max_ticks=1)
    engine.abort_submission(first, reason="disconnect")
    assert sum(lane.busy for lane in generator._lanes) == 1
    while not engine.generation_complete(second):
        engine.poll(max_ticks=1)
    left, = engine.take_result(second)
    params = SamplingParams(max_tokens=60, temperature=0.0, ignore_eos=True)
    assert left.generated_token_ids == llm.generate_speculative_detailed([PROMPTS[1]], params)[0].generated_token_ids
