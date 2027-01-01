"""Drafts of several requests in one pass of the MTP layer, against the drafts of each alone."""
from contextlib import closing
import os

import numpy as np
import pytest

from hipengine import LLM
from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner, follow_target_plan
from hipengine.speculative.draft_policy import ChainPolicy


def test_requests_draft_the_same_together_as_alone(hip_test_target_arch):
    target, head = os.getenv("QWEN4_TEST_TARGET"), os.getenv("QWEN4_TEST_MTP")
    if hip_test_target_arch not in ("gfx1100", "gfx1151") or not target or not head:
        pytest.skip("requires gfx1100 or gfx1151, QWEN4_TEST_TARGET and QWEN4_TEST_MTP")
    lengths = (40, 700, 2_600, 5_000, 300)  # On both sides of where the attention starts to select.
    with closing(LLM(target, draft_model=head, max_sequence_length=6_144, max_active_requests=1, prefix_cache="off")) as llm:
        generator = llm._get_text_generator()
        provider, runner = generator._speculative_provider, generator.runner
        first = provider.draft
        follow_target_plan(first, generator)
        others, lent = [], first.slots
        try:
            first.slots = None
            assert first.share_slots(len(lengths))
            for _ in lengths[1:]:
                draft = Qwen4ExpGGUFMTPDraftRunner(
                    provider._resident, target_config=runner.config, max_sequence_length=runner.max_sequence_length,
                    backend=generator.backend, runtime=runner.runtime, lender=first)
                follow_target_plan(draft, generator)
                others.append(draft)
            drafts, rng = [first, *others], np.random.default_rng(3)
            assert [draft.slot for draft in drafts] == list(range(len(lengths)))
            states, starts = [], []
            for draft, length in zip(drafts, lengths, strict=True):
                rows = rng.normal(0, 2, (length, runner.config.residual_width)).astype(np.float32)
                tokens = rng.integers(1_000, 60_000, length).tolist()
                draft.prime_prompt(tokens, rows)
                states.append(rows[-1])
                starts.append(tokens[-1] + 1)

            def rewind():
                for draft, length in zip(drafts, lengths, strict=True):
                    draft.trim(length)

            for policy, mosts in ((None, [4, 1, 3, 4, 2]), (ChainPolicy(5, 0.3, 0.1), [5] * 5)):
                alone = [draft.propose_likely(start, state, most, policy=policy)
                         for draft, start, state, most in zip(drafts, starts, states, mosts, strict=True)]
                ends = [draft.position for draft in drafts]
                rewind()
                for order in ((0, 1, 2, 3, 4), (3, 0, 4), (2,), (4, 3, 2, 1, 0)):
                    pick = lambda values: [values[i] for i in order]
                    together = first.propose_together(
                        pick(drafts), pick(starts), pick(states), pick(mosts), [policy] * len(order))
                    for i, answer in zip(order, together, strict=True):
                        assert answer[0] == alone[i][0], (order, i)
                        assert np.allclose(answer[1], alone[i][1], atol=0.05), (order, i)
                        assert drafts[i].position == drafts[i].index.count == ends[i]
                    rewind()
            replay = first.slots.replay
            assert replay is not None and replay.replays > replay.captures and not replay.refused
            # A pass leaves the keys where the draft alone reads on.
            first.propose_together(drafts[:2], starts[:2], states[:2], [2, 2], [None, None])
            after = first.propose_likely(starts[0], states[0], 2)
            rewind()
            first.propose_likely(starts[0], states[0], 2)
            assert after[0] == first.propose_likely(starts[0], states[0], 2)[0]
        finally:
            for draft in others:
                draft.close()
            if lent is not None:
                lent.close()
