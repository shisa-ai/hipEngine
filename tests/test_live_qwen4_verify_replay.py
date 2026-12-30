"""Compare replayed draft checks with single launches across partial commits."""
from contextlib import closing
from functools import partial
import os
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine import LLM
from hipengine.core.memory import copy_device_to_host, free, host_array_ptr, malloc
from hipengine.generation.qwen4_dflash2 import MixedTaps, Qwen4DFlash2Draft
from hipengine.generation.qwen4_exp_gguf import _qwen4_exp_compact_prefill_kwargs
from hipengine.runtime import qwen4_exp_step_replay

TAPS = (1, 20, 30)


@pytest.fixture(scope='module')
def runner(hip_test_target_arch):
    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target:
        pytest.skip('requires gfx1100 or gfx1151, and QWEN4_TEST_TARGET')
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=12288,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        llm.prepare(max_sequence_length=12288)
        runner = llm._get_text_generator().runner
        yield runner
        owner = runner._verify_replay
    assert not owner.entries and owner.context is None


@pytest.fixture
def taps(runner):
    """What a DFlash2 draft copies out of the target, without its weights."""
    draft = SimpleNamespace(capacity=8, held=0, captured={}, runtime=runner.runtime,
                            buffers={layer: malloc(8 * 2048 * 4, runtime=runner.runtime) for layer in TAPS})
    yield draft, MixedTaps({layer: partial(Qwen4DFlash2Draft.capture, draft, layer) for layer in TAPS}, draft.captured)
    runner.mixed_taps = None
    for buffer in draft.buffers.values():
        free(buffer, runtime=runner.runtime)


def check(runner, monkeypatch, prompt, width, read=lambda: ()):
    """One check with single launches and two through the graph, each rolled back."""
    ref, length = None, runner.position
    for transport in ('hipgraph', 'pm4', 'pm4'):
        monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', transport)
        tx = runner.begin_device_transaction(reuse_snapshot=True)
        result = runner.verify_target_block_state_rows(prompt[:width], capture_logits=True)
        got = [np.array(x, copy=True) for x in (result.logits, result.hidden_seeds, *read())]
        runner.commit_target_block_rows(max(1, width - 1))
        assert all(ix.count == length + max(1, width - 1) for ix in runner.index_states)
        got.append(runner.step(80).logits.copy())
        runner.rollback_device_transaction(tx)
        assert runner.position == length
        ref = ref or got
        for expected, observed in zip(ref, got, strict=True):
            np.testing.assert_array_equal(expected, observed)


def read_prompt(runner, length):
    runner.reset()
    prompt = tuple(100 + i % 1000 for i in range(length))
    runner.prefill(prompt, **_qwen4_exp_compact_prefill_kwargs())
    return prompt


# 2,049: attention turns sparse within the check, so nothing is replayed. 4,096 and 8,190: the graph scores twice the blocks.
@pytest.mark.parametrize('length', (512, 777, 2049, 3073, 4096, 8190))
def test_verify_replay(runner, monkeypatch, length):
    monkeypatch.setattr(qwen4_exp_step_replay, 'VERIFY_CAPTURE_CHECKS', 1)
    prompt = read_prompt(runner, length)
    for width in (3, 5, 8, 2, 4):
        if runner._verify_replay is not None:
            runner._verify_replay.replays = 0
        check(runner, monkeypatch, prompt, width)
        crosses = length < runner.index_states[0].dense_equivalent_limit < length + width
        # A wider check than any before brings larger buffers, and drops the graphs that name the old ones.
        assert bool(runner._verify_replay.replays) != crosses


@pytest.mark.parametrize('length', (777, 3073))
def test_verify_replay_copies_the_features_of_a_draft(runner, taps, monkeypatch, length):
    monkeypatch.setattr(qwen4_exp_step_replay, 'VERIFY_CAPTURE_CHECKS', 1)
    prompt, (draft, runner.mixed_taps) = read_prompt(runner, length), taps

    def read():
        for layer in TAPS:
            assert draft.captured.pop(layer) == 4
            rows = np.empty((4, 2048), np.uint32)
            copy_device_to_host(host_array_ptr(rows), draft.buffers[layer], rows.nbytes, runtime=runner.runtime)
            yield rows

    monkeypatch.setattr(runner, 'step', partial(step_without_taps, runner, runner.step))
    check(runner, monkeypatch, prompt, 4, read)
    assert runner._verify_replay.replays > 0


def step_without_taps(runner, step, *args, **kwargs):
    taps, runner.mixed_taps = runner.mixed_taps, None
    try:
        return step(*args, **kwargs)
    finally:
        runner.mixed_taps = taps
