"""DFlash2 cancellation, owner reuse and target-verified public streaming."""
from contextlib import closing
import os

import pytest

from hipengine import LLM, SamplingParams


def test_dflash2_owner_reuse(hip_test_target_arch, monkeypatch):
    target = os.getenv('QWEN4_TEST_TARGET')
    sidecar = os.getenv('QWEN4_TEST_DFLASH2')
    if hip_test_target_arch != 'gfx1100' or not target or not sidecar:
        pytest.skip('requires gfx1100, QWEN4_TEST_TARGET and QWEN4_TEST_DFLASH2')
    with closing(LLM(target, backend='hip_gfx1100', kv_storage='bf16', max_sequence_length=512,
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
        assert replay.replays > 0
        with closing(llm.stream_speculative_mtp_detailed('Explain solar energy.', params)) as stream:
            for _ in range(5):
                next(stream)
        assert run() == first
        assert llm.generate([prompt], params)[0] == first[1]
