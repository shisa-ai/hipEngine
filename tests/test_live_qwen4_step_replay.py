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


def test_recorded_passes_have_the_bits_of_unrecorded_ones(hip_test_target_arch, monkeypatch):
    """Steps and checks of one to eight requests at different positions, up to 64 rows."""

    import numpy as np

    from hipengine.generation.qwen4_exp_ar_batch import make_qwen4_exp_ar_batch_runner
    from hipengine.runtime import qwen4_exp_step_replay as replay_module

    target = os.getenv('QWEN4_TEST_TARGET')
    if hip_test_target_arch not in ('gfx1100', 'gfx1151') or not target:
        pytest.skip('requires gfx1100 or gfx1151 and QWEN4_TEST_TARGET')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    monkeypatch.setattr(replay_module, 'ROWS_CAPTURE_STEPS', 1)
    with closing(LLM(target, backend=f'hip_{hip_test_target_arch}', kv_storage='bf16', max_sequence_length=1024,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        llm.generate([(5, 6, 7)], SamplingParams(max_tokens=2, temperature=0))
        generator = llm._get_text_generator()
        with closing(make_qwen4_exp_ar_batch_runner(
                generator, state_slots=8, max_positions=1024, check_rows=64)) as batch:
            replay = batch._step_replay
            rng = np.random.default_rng(1)
            turns = []
            for shape in ([1], [4], [2, 1], [4, 4], [1] * 4, [4] * 4, [1, 3, 1, 2], [1] * 8, [2] * 8, [5, 1, 1, 1, 6],
                          [16, 8], [3] * 8, [8] * 4, [7, 1, 9, 12, 1, 2], [8] * 8,
                          [32], [24, 1, 7], [32, 32]) * 2:
                slots = rng.permutation(8)[:len(shape)].tolist()
                turns.append((slots, [rng.integers(1000, 90000, size=rows).tolist() for rows in shape],
                              [int(rng.integers(1, rows + 1)) for rows in shape]))

            def run(owner):
                batch._step_replay = owner
                tokens = [batch.admit(slot, positions=1000) for slot in range(8)]
                results = []
                for slots, texts, kept in turns:
                    out = batch.check([(slot, tokens[slot], text) for slot, text in zip(slots, texts)],
                                      capture_logits=True, capture_hidden=True)
                    batch.commit_check(kept)
                    step = batch.step([7 + slot for slot in slots], slots=slots, owners=[tokens[slot] for slot in slots])
                    results += [out.logits, out.hidden, step.logits]
                for slot in range(8):
                    batch.release(slot, tokens[slot])
                return results

            expected = run(None)
            assert all(np.array_equal(left, right) for left, right in zip(run(replay), expected, strict=True))
            assert not replay.refused and replay.captures >= 10 and replay.replays >= 10
            batch._step_replay = replay
