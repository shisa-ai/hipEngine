"""Compare moving verifier state with eager execution across partial commits."""
from contextlib import closing
import os

import numpy as np
import pytest

from hipengine import LLM
from hipengine.generation.qwen4_exp_gguf import _qwen4_exp_compact_prefill_kwargs


def test_verify_replay(hip_test_target_arch, monkeypatch):
    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch != 'gfx1100' or not target:
        pytest.skip('requires gfx1100 and QWEN4_TEST_TARGET')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    with closing(LLM(target, backend='hip_gfx1100', kv_storage='bf16', max_sequence_length=4352,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        llm.prepare(max_sequence_length=4352)
        runner = llm._get_text_generator().runner
        for width in (3, 4):
            for length in (512, 777, 2049, 3073, 4096, 4095):
                runner.reset()
                prompt = tuple(100 + i % 1000 for i in range(length))
                runner.prefill(prompt, **_qwen4_exp_compact_prefill_kwargs())
                ref = None
                for transport in ('hipgraph', 'pm4', 'pm4'):
                    monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', transport)
                    tx = runner.begin_device_transaction(reuse_snapshot=True)
                    result = runner.verify_target_block_state_rows(prompt[:width], capture_logits=True)
                    runner.commit_target_block_rows(width - 1)
                    assert all(ix.count == length + width - 1 for ix in runner.index_states)
                    logits = runner.step(80).logits.copy()
                    runner.rollback_device_transaction(tx)
                    assert runner.position == length
                    actual = (result.logits, result.hidden_seeds, logits)
                    if ref is None:
                        ref = tuple(np.array(x, copy=True) for x in actual)
                    else:
                        for expected, observed in zip(ref, actual):
                            np.testing.assert_array_equal(expected, observed)
            owner = runner._verify_replay
            assert owner.captures >= 2 and owner.replays > 0
    assert not owner.entries and owner.context is None
