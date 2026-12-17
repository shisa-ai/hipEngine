"""Public one-slot replay across dense/sparse boundaries and cancellation."""
from contextlib import closing
import os

import pytest

from hipengine import LLM, SamplingParams


def test_qwen4_step_replay(hip_test_target_arch, monkeypatch):
    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch != 'gfx1100' or not target:
        pytest.skip('requires gfx1100 and QWEN4_TEST_TARGET')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    with closing(LLM(target, backend='hip_gfx1100', kv_storage='bf16', max_sequence_length=4352,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        params = SamplingParams(max_tokens=17, temperature=0, ignore_eos=True)
        generator = llm._get_text_generator()
        service = generator.create_resident_model_runner(capacity=1)
        service.prepare()
        batch = service._ar_batch.runner
        owner = batch._step_replay
        assert owner.options['transport'] == 'pm4'

        def run(prompt):
            chunks = list(llm.stream_detailed(prompt, params))
            assert len(chunks[-1].generated_token_ids) == params.max_tokens
            return chunks[-1].generated_token_ids, ''.join(c.text for c in chunks)

        for length in (512, 4096, 2045):
            prompt = tuple(100 + i % 1000 for i in range(length))
            batch._step_replay = None
            try:
                reference = run(prompt)
            finally:
                batch._step_replay = owner
            with closing(llm.stream_detailed(prompt, params)) as stream:
                for _ in range(6):
                    next(stream)
            assert run(prompt) == reference
        assert llm.generate([prompt], params)[0] == reference[1]
        assert owner.captures == 2 and owner.replays > 0
    assert not owner.entries and owner.context is None
