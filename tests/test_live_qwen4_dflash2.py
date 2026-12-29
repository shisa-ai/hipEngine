"""DFlash2 cancellation, owner reuse and target-verified public streaming."""
from contextlib import closing
import os

import pytest

from hipengine import LLM, SamplingParams


def test_dflash2_owner_reuse(hip_test_target_arch, monkeypatch):
    target = os.getenv('QWEN4_TEST_TARGET')
    sidecar = os.getenv('QWEN4_TEST_DFLASH2')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target or not sidecar:
        pytest.skip('requires gfx1100 or gfx1151, QWEN4_TEST_TARGET and QWEN4_TEST_DFLASH2')
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=512,
                     max_active_requests=1, prefix_cache='off', draft_model=sidecar,
                     speculative_provider='qwen4_exp_dflash2')) as llm:
        prompt = 'Continue the list of numbers: 1, 2, 3, 4, 5, 6,'
        params = SamplingParams(max_tokens=33, temperature=0, ignore_eos=True, speculative_mtp=True)

        def run():
            chunks = list(llm.stream_speculative_mtp_detailed(prompt, params))
            last = chunks[-1]
            diag = last.telemetry.diagnostics
            assert diag['speculative_provider'] == 'qwen4_exp_dflash2'
            assert diag['target_hidden_handoff'] == 'device_hc_mixed'
            assert len(last.generated_token_ids) == params.max_tokens
            assert sum(len(c['candidates']) for c in diag['cycles']) == diag['proposed_draft_tokens']
            assert sum(c['accepted'] for c in diag['cycles']) == diag['accepted_draft_tokens'] > 0
            return last.generated_token_ids, ''.join(chunk.text for chunk in chunks)

        monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', 'hipgraph')
        first = run()
        monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', 'pm4')
        assert run() == first
        replay = llm._get_text_generator().runner._verify_replay
        # gfx1151 replays checks only where attention is sparse, far beyond this prompt.
        assert replay.replays > 0 or hip_test_target_arch == 'gfx1151'
        with closing(llm.stream_speculative_mtp_detailed('Explain solar energy.', params)) as stream:
            for _ in range(5):
                next(stream)
        assert run() == first
        assert llm.generate([prompt], params)[0] == first[1]


def test_dflash2_copies_repeated_text(hip_test_target_arch, monkeypatch):
    """A copied check has no proposal; the drafter's context still ends where the target does."""
    from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft as Draft

    target, sidecar = os.getenv('QWEN4_TEST_TARGET'), os.getenv('QWEN4_TEST_DFLASH2')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target or not sidecar:
        pytest.skip('requires gfx1100 or gfx1151, QWEN4_TEST_TARGET and QWEN4_TEST_DFLASH2')
    text = '\n'.join(f'{i}. Shelf {i * 37 % 91} holds {i * 13 % 50} boxes.' for i in range(1, 31))
    copied, read = [], Draft.read_checked_tokens
    monkeypatch.setattr(Draft, 'read_checked_tokens', lambda self, tokens, *rest: (
        copied.append(len(tokens)), read(self, tokens, *rest))[1])
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=2048,
                     max_active_requests=1, prefix_cache='off', draft_model=sidecar)) as llm:
        prompt = llm._get_text_generator().render_chat_prompt(
            [{'role': 'user', 'content': f'Repeat this list word for word, nothing else.\n\n{text}'}],
            enable_thinking=False)
        for temperature in (0.0, 0.7):
            answers = []
            for speculative in (True, True, False):
                copied.clear()
                output, = llm.generate_detailed([prompt], SamplingParams(
                    temperature=temperature, seed=3, max_tokens=128, ignore_eos=True, speculative_mtp=speculative))
                answers.append(output.generated_token_ids)
                assert not speculative or temperature or len(copied) >= 8 and max(copied) == 8
            assert answers[0] == answers[1]
            assert temperature or answers[0] == answers[2]
