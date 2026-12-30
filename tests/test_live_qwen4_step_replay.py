"""Public one-slot replay across dense/sparse boundaries and cancellation."""
from contextlib import closing
import os

import pytest

from hipengine import LLM, SamplingParams
from hipengine.core.memory import memory_stats


def test_qwen4_step_replay(hip_test_target_arch, monkeypatch):
    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target:
        pytest.skip('requires gfx1100 or gfx1151 and QWEN4_TEST_TARGET')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    before = memory_stats()
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=4352,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        params = SamplingParams(max_tokens=17, temperature=0, ignore_eos=True)
        generator = llm._get_text_generator()
        service = generator.create_resident_model_runner(capacity=1)
        service.prepare()
        batch = service._ar_batch.runner
        owner = batch._step_replay
        assert owner.options['transport'] == 'pm4'

        from hipengine.runtime import qwen4_exp_batch_runner as layers
        original = layers.run_qwen4_exp_gr_read
        deferred = []

        def record_read(*args, **kwargs):
            pending = kwargs.get('pending_write')
            if pending and pending[3]:
                deferred.append(args[0])
            return original(*args, **kwargs)

        monkeypatch.setattr(layers, 'run_qwen4_exp_gr_read', record_read)

        def run(prompt):
            chunks = list(llm.stream_detailed(prompt, params))
            assert len(chunks[-1].generated_token_ids) == params.max_tokens
            return chunks[-1].generated_token_ids, ''.join(c.text for c in chunks)

        if hip_test_target_arch == 'gfx1151':
            short = run(tuple(range(100, 612)))
            assert not owner.entries and owner.context is None
            params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True)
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
        if hip_test_target_arch == 'gfx1151':
            prior = owner.replays
            params = SamplingParams(max_tokens=17, temperature=0, ignore_eos=True)
            assert run(tuple(range(100, 612))) == short
            assert owner.replays > prior
        assert owner.captures == 2 and owner.replays > 0
        assert sum(sub.launches for sub in owner.entries.values()) == owner.captures + owner.replays
        assert not batch.graph_stats['reject'] and not batch.graph_stats['eager']
        # Each PLE stage needs a materialized residual. The head can consume
        # the last layer's deferred result just like another attention read.
        expected = sum(i + 1 not in batch._ple_layers for i in range(len(batch.config.layer_types)))
        assert len(deferred) == owner.captures * expected > 0
    assert not owner.entries and owner.context is None
    after = memory_stats()
    for key in ('current_allocated_bytes', 'active_allocations'):
        assert after[key] == before[key]


def test_a_lone_request_replays_in_any_slot(hip_test_target_arch, monkeypatch):
    """Short, long, and across the change to sparse attention; steps of two requests lie in between."""

    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target:
        pytest.skip('requires gfx1100 or gfx1151 and QWEN4_TEST_TARGET')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=4352,
                     max_active_requests=3, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True)
        llm.generate([(5, 6, 7)], SamplingParams(max_tokens=2, temperature=0))
        batch = llm._get_text_generator()._resident_model_runner._ar_batch.runner
        replay = batch._step_replay
        assert batch.state_slots == 3 and replay is not None

        def run(prompt):
            return llm.generate_detailed([prompt], params)[0].generated_token_ids

        prompts = [tuple(100 + i % 1000 for i in range(length)) for length in (512, 2045, 4096)]
        batch._step_replay = None
        expected = [run(prompt) for prompt in prompts]
        batch._step_replay = replay
        for slot in (0, 1):
            # Whoever holds the first slot sends the request to the second.
            other = batch.admit(0, positions=64) if slot else None
            for prompt, tokens in zip(prompts, expected, strict=True):
                before = replay.replays
                assert run(prompt) == tokens
                assert replay.replays - before > 100
            if other is not None:
                batch.release(0, other)
        assert {(sparse, at) for sparse, _, at in replay.entries} == {(False, 0), (True, 0), (True, 1)}
        # Two requests share steps of two rows, which are not recorded. A lone one after them replays again.
        before = replay.replays
        assert all(len(out.generated_token_ids) == 129 for out in llm.generate_detailed(prompts[:2], params))
        assert replay.replays - before < 20
        assert run(prompts[0]) == expected[0] and replay.replays - before > 100
