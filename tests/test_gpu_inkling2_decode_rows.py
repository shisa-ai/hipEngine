"""Several prompts in one request decode together on the packed Inkling GGUF route.

The resident runner advances a request's sessions through ``decode_rows``; in ``fast`` two to four
rows go through the counted expert projections. The model is a multi-gigabyte local file, so these
tests run only when ``HIPENGINE_INKLING2_MINI_GGUF`` points at it and a HIP runtime loads.
"""

from __future__ import annotations

import ctypes
import os
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from hipengine import LLM, SamplingParams

PROMPTS = (
    "The capital of France is",
    "Write two sentences about tide pools.",
    "12 times 17 is",
    "名古屋の有名な食べ物をひとつ挙げてください。",
)
PARAMS = dict(max_tokens=24, temperature=0.0, ignore_eos=True)


def _skip_unless_runnable() -> str:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    model = os.environ.get("HIPENGINE_INKLING2_MINI_GGUF", "")
    if not model or not Path(model).is_file():
        pytest.skip("HIPENGINE_INKLING2_MINI_GGUF must point at the Inkling 2 GGUF model")
    return model


@pytest.mark.parametrize('profile', ['fast', 'production'])
def test_experts_match_independent_rows_at_each_overlap(monkeypatch, profile):
    with closing(LLM(model=_skip_unless_runnable(), execution_profile=profile,
                     max_sequence_length=256, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        owner = text.projection
        visit = next(v for v in text.plan.visits if text.mapping.layers[v.weight_layer].gate_up.weight.shape[0] >= 32)
        width = text.mapping.layers[visit.weight_layer].gate_up.weight.shape[-1]
        rng = np.random.default_rng(71)
        calls = []
        plan = owner._plan_counted_gate

        def counted(bank, inputs, **kwargs):
            calls.append(len(inputs))
            return plan(bank, inputs, **kwargs)

        monkeypatch.setattr(owner, '_plan_counted_gate', counted)
        for rows in (2, 3, 4):
            for stride in (8, 4, 0):  # disjoint, adjacent rows share four, identical
                jobs = [(np.arange(8, dtype=np.int32) + i * stride, rng.random(8, dtype=np.float32),
                         rng.normal(0, .1, width).astype(np.float32), None) for i in range(rows)]
                expected = [owner.project_experts_mixed(visit, *job[:3]).copy() for job in jobs]
                calls.clear()
                actual = owner.project_experts_mixed_rows(visit, jobs)
                assert calls == ([rows] if profile == 'fast' else [])
                np.testing.assert_array_equal(np.stack(actual).view(np.uint32), np.stack(expected).view(np.uint32))


def test_provisional_target_continues_from_only_the_accepted_prefix():
    """Changing the rejected suffix must not change the next logits at the same projection width."""
    with closing(LLM(model=_skip_unless_runnable(), execution_profile='production',
                     max_sequence_length=4096, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        width = text.config['sliding_window_size']
        prompt = llm.tokenize(PROMPTS[0])
        proposed = tuple(llm.tokenize(PROMPTS[3])[:5])
        continuation = llm.tokenize(PROMPTS[1])[:3]
        assert len(proposed) == 5 and len(continuation) == 3
        start = 2 * width - 2
        assert start + 4 * len(continuation) + 3 + len(proposed) <= 4096
        with (closing(text.session(4096)) as live, closing(text.session(4096)) as control,
              closing(text.session(4096)) as prefix):
            for session in (live, control, prefix):
                for offset in range(0, start, 512):
                    count = min(512, start - offset)
                    session.prefill_block((prompt * count)[:count], logits=False)
            # Repeated rejection and cancellation must not leak any writes into the next trial.
            for keep in (0, None, 3, 5):
                before = control.position
                if keep is None:
                    with pytest.raises(GeneratorExit):
                        with live.provisional_block(proposed) as (_, accept):
                            accept(2)
                            raise GeneratorExit
                else:
                    with live.provisional_block(proposed) as (_, accept):
                        accept(keep)
                    if keep:
                        # Hold the projection width fixed: shorter tiles can round differently.
                        alternate = proposed[:keep] + tuple((t + 1) % text.config['vocab_size'] for t in proposed[keep:])
                        with control.provisional_block(alternate) as (_, commit):
                            commit(keep)
                        prefix.step_block(proposed[:keep])
                assert live.position == control.position == prefix.position == before + (keep or 0)
                assert live.attention.positions == control.attention.positions == prefix.attention.positions
                assert live._undo is None
                for token in continuation:
                    actual, expected, independent = (s.step(token) for s in (live, control, prefix))
                    np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
                    np.testing.assert_allclose(actual, independent, atol=1e-4, rtol=1e-5)
                    assert actual.argmax() == independent.argmax()


def test_resident_verification_keeps_only_the_selected_target_rows(monkeypatch):
    with closing(LLM(model=_skip_unless_runnable(), execution_profile='production',
                     max_sequence_length=4096, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        if not text.resident_decode:
            pytest.skip('requires resident execution')
        prompt = llm.tokenize(PROMPTS[0])
        tokens = (llm.tokenize(PROMPTS[1]) * 9)[:9]
        taps = (0, 3, len(text.plan.visits))
        resident = text._resident_body
        widths = []

        def observe(session, h, **kwargs):
            if session._undo is not None:
                widths.append(len(h))
            return resident(session, h, **kwargs)

        monkeypatch.setattr(text, '_resident_body', observe)
        with closing(text.session(4096)) as live, closing(text.session(4096)) as control:
            start = text.config['sliding_window_size'] - 1
            for s in (live, control):
                s.prefill_block((prompt * start)[:start], logits=False)
            for n, keep in ((1, 0), (2, 0), (5, 3), (8, 8), (9, 0)):
                widths.clear()
                captured, expected = {}, {}
                with live.provisional_block(tokens[:n], boundaries=taps, captured=captured) as (scores, accept):
                    accept(keep)
                assert widths == ([n] if 2 <= n <= 8 else [])
                with control.provisional_block(tokens[:n], capture=expected.__setitem__) as (reference, _):
                    np.testing.assert_allclose(scores, reference, atol=1e-4, rtol=1e-5)
                    np.testing.assert_array_equal(scores.argmax(axis=1), reference.argmax(axis=1))
                    assert set(captured) == set(taps)
                    for tap in taps:
                        np.testing.assert_allclose(captured[tap], expected[tap], atol=1e-4, rtol=1e-5)
                if keep:
                    control.prefill_block(tokens[:keep], logits=False)
                assert live.position == control.position
                assert live.attention.positions == control.attention.positions
                np.testing.assert_allclose(live.step(prompt[0]), control.step(prompt[0]), atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize('fuse_sink', [False, True])
def test_decode_preparation_matches_separate_kv_writes_across_wrap(monkeypatch, fuse_sink):
    with closing(LLM(model=_skip_unless_runnable(), execution_profile='production',
                     max_sequence_length=2048, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        owner = text.projection
        if fuse_sink and llm.resolved_backend == 'hip_gfx1100':
            pytest.skip('the fused sink projection is registered only on gfx1151')
        if not fuse_sink:
            monkeypatch.setattr(owner, '_prepare_sink', None)
        route = '_prepare_sink' if fuse_sink else '_prepare_decode_kv'
        launch = getattr(owner, route)
        post = owner._q8_post
        assert launch is not None and post is not None
        histories = set()

        def projected(x, weight, out, history, *args):
            histories.add(history)
            return post(x, weight, out, history, *args)
        calls = set()

        def observed(*args, **kwargs):
            calls.add(bool(kwargs['deltas'][0]))
            return launch(*args, **kwargs)

        prompt = llm.tokenize(PROMPTS[0])
        start = text.config['sliding_window_size'] - 2
        with closing(text.session(2048)) as live, closing(text.session(2048)) as control:
            for session in (live, control):
                session.prefill_block((prompt * start)[:start], logits=False)
            for token in prompt[:5]:
                with monkeypatch.context() as separate:
                    separate.setattr(owner, '_prepare_sink', None)
                    separate.setattr(owner, '_prepare_decode_kv', None)
                    separate.setattr(owner, '_q8_post', None)
                    expected = control.step(token)
                monkeypatch.setattr(owner, route, observed)
                monkeypatch.setattr(owner, '_q8_post', projected)
                np.testing.assert_array_equal(live.step(token).view('u4'), expected.view('u4'))
            assert calls == {False, True}
            assert histories == {buf.ptr for (_, key), buf in live.convolution.histories.items()
                                 if key == 'attn_sconv'} and histories
            assert live.attention.positions == control.attention.positions


def test_graph_replay_matches_eager_across_log_scale_floor(monkeypatch):
    with closing(LLM(model=_skip_unless_runnable(), execution_profile='production',
                     max_sequence_length=256, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        prompt = llm.tokenize(PROMPTS[3])
        # Exercise the real position-dependent factor without an 8K prefill in the regression suite.
        monkeypatch.setitem(text.config, 'log_scaling_n_floor', len(prompt) + 2)
        with closing(text.session(256)) as live, closing(text.session(256)) as eager:
            for session in (live, eager):
                session.prefill_block(prompt, logits=False)
            before = text._graph_replays
            for token in prompt[:6]:
                with monkeypatch.context() as control:
                    control.setattr(text, 'decode_graph', False)
                    expected = eager.step(token)
                np.testing.assert_array_equal(live.step(token).view('u4'), expected.view('u4'))
            assert text._graph_replays - before == 5
            assert live.attention.positions == eager.attention.positions


def test_eager_block_after_graph_replay_uses_current_position():
    with closing(LLM(model=_skip_unless_runnable(), execution_profile='production',
                     max_sequence_length=256, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        if not text.decode_graph or not text.resident_decode:
            pytest.skip('requires resident graph replay')
        prompt = llm.tokenize(PROMPTS[0])
        block = llm.tokenize(PROMPTS[1])[:3]
        with closing(text.session(256)) as live, closing(text.session(256)) as control:
            for session in (live, control):
                session.prefill_block(prompt, logits=False)
                session.step(prompt[0])
                session.step(prompt[1])
                assert id(session) in text._graphs
            text.release_session(control)
            np.testing.assert_array_equal(live.step_block(block), control.step_block(block))
            np.testing.assert_array_equal(live.step(prompt[2]), control.step(prompt[2]))


def test_neighbor_prefill_grows_scratch_between_graph_steps():
    model = _skip_unless_runnable()
    with closing(LLM(model=model, execution_profile='production', max_sequence_length=256,
                     prefix_cache='off', speculative_mtp_serving='off')) as llm:
        text = llm._get_text_generator().model
        if not text.decode_graph or not text.resident_decode:
            pytest.skip('requires resident graph replay')
        prompt = llm.tokenize(PROMPTS[0])
        with closing(text.session(256)) as live:
            token = int(live.prefill_block(prompt).argmax())
            first = live.step(token)
            old = text._graphs[id(live)]
            assert live.attention.capture_headers is None
            with closing(text.session(256)) as neighbor:
                neighbor.prefill_block((prompt * 128)[:128])
            assert text.projection.scratch_generation > old['scratch_generation']
            second = live.step(int(first.argmax()))
            assert text._graphs[id(live)] is not old
            third = live.step(int(second.argmax()))
        with closing(text.session(256)) as isolated:
            token = int(isolated.prefill_block(prompt).argmax())
            for expected in (first, second, third):
                actual = isolated.step(token)
                np.testing.assert_array_equal(actual, expected)
                token = int(actual.argmax())
        assert not text._graphs


@pytest.mark.parametrize("profile", ["strict", "fast", "production"])
def test_batched_prompts_match_single_prompts_and_decode_together(profile):
    model = _skip_unless_runnable()
    params = SamplingParams(**PARAMS)
    with closing(LLM(model=model, execution_profile=profile, max_sequence_length=256,
                     prefix_cache="off", speculative_mtp_serving="off")) as llm:
        text = llm._get_text_generator().model
        alone = [llm.generate_detailed([prompt], params)[0] for prompt in PROMPTS]
        for rows in (2, 3, 4):
            widths = []
            decode_rows, pass_of, heads = text.decode_rows, text._shared_hidden, text.projection.greedy_heads
            shared_widths, head_widths = set(), set()

            def counted(rows, _decode_rows=decode_rows, _widths=widths, **kwargs):
                _widths.append(len(rows))
                return _decode_rows(rows, **kwargs)

            text.decode_rows = counted
            text._shared_hidden = lambda rows, _run=pass_of: shared_widths.add(len(rows)) or _run(rows)
            text.projection.greedy_heads = lambda hidden, _run=heads: head_widths.add(len(hidden)) or _run(hidden)
            try:
                together = llm.generate_detailed(list(PROMPTS[:rows]), params)
            finally:
                text.decode_rows, text._shared_hidden, text.projection.greedy_heads = decode_rows, pass_of, heads
            assert [out.generated_token_ids for out in together] == [
                out.generated_token_ids for out in alone[:rows]]
            assert all(out.telemetry.diagnostics["execution_path"] == "inkling2_gguf_packed_hip"
                       for out in together)
            assert not text._graphs
            if profile == 'production' and text.decode_graph and text.resident_decode:
                assert rows in shared_widths and rows in head_widths
            # Admission can stagger the first steps before the whole cohort is active.
            assert rows in widths and max(widths) == rows


@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_a_session_gets_the_same_bits_alone_and_in_a_shared_pass(rows):
    """Prompts of other lengths and a session that leaves must not change a bit of the rest."""
    with closing(LLM(model=_skip_unless_runnable(), execution_profile="production", max_sequence_length=512,
                     prefix_cache="off", speculative_mtp_serving="off")) as llm:
        generator = llm._get_text_generator()
        text = generator.model
        prompts = [generator.tokenize(PROMPTS[i % 4] * (1 + 3 * i)) for i in range(rows)]
        sessions = [text.session(512) for _ in range(2 * rows)]
        try:
            alone, together = sessions[:rows], sessions[rows:]
            tokens = [int(np.argmax(session.prefill_block(prompt))) for session, prompt in zip(alone, prompts, strict=True)]
            for session, prompt in zip(together, prompts, strict=True):
                session.prefill_block(prompt)
            assert text._can_share(together)
            for step in range(10):
                live = rows if step < 7 or rows == 2 else rows - 1
                expected = np.stack([text._decode_hidden(session, token) for session, token in zip(alone[:live], tokens)])
                found = np.stack(text._shared_hidden(list(zip(together[:live], tokens))))
                np.testing.assert_array_equal(found.view(np.uint32), expected.view(np.uint32))
                tokens = [int(row.argmax()) for row in text.projection.project_decode_head(expected)]
        finally:
            for session in sessions:
                session.close()


def test_requests_together_answer_as_alone_with_forbidden_tokens_and_sampling():
    with closing(LLM(model=_skip_unless_runnable(), execution_profile="production", max_sequence_length=256,
                     prefix_cache="off", speculative_mtp_serving="off")) as llm:
        prompts = list(PROMPTS[:3])
        plain = [out.generated_token_ids for out in llm.generate_detailed(prompts, SamplingParams(**PARAMS))]
        for extra in (dict(suppress_token_ids=(plain[0][2], plain[1][5])), dict(temperature=0.7, seed=5)):
            params = SamplingParams(**{**PARAMS, **extra})
            together = [out.generated_token_ids for out in llm.generate_detailed(prompts, params)]
            if "seed" not in extra:
                assert together == [llm.generate_detailed([p], params)[0].generated_token_ids for p in prompts]
                assert not {plain[0][2], plain[1][5]} & set(sum(map(list, together), []))
            else:
                assert together == [out.generated_token_ids for out in llm.generate_detailed(prompts, params)]
