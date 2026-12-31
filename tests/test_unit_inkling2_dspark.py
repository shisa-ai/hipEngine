from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation import GenerationRequest
from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator
from hipengine.generation.inkling2_mini import Inkling2ReferenceGenerator

from hipengine.runtime.inkling2_gguf import Inkling2GGUFText
from hipengine.runtime.inkling2_mini_dspark import Inkling2DSparkSession, markov_step


@pytest.mark.parametrize('logits', [False, True])
def test_resident_draft_prompt_captures_all_rows_but_scores_last_separately(logits):
    model = Inkling2GGUFText.__new__(Inkling2GGUFText)
    model.plan = SimpleNamespace(visits=(0, 1, 2))
    model.project_logits = model.cap_logits = lambda x: x
    rows = np.arange(6, dtype=np.float32).reshape(3, 2)
    session = SimpleNamespace(position=7, _undo=None, _embed_block=lambda tokens: rows,
                              _output_hidden=lambda row, blocks: row + (10 if row.ndim == 2 else 1))

    def body(owner, h, *, limit, recording, boundaries, captured):
        assert owner is session and recording is limit is None and boundaries == {1, 3}
        captured[1] = h.copy()
        return h, [h]

    model._resident_body = body
    captured = {}
    scores = model.prefill_with_taps(session, (0, 1, 2), {1, 3}, captured, logits=logits)
    assert session.position == 10
    np.testing.assert_array_equal(captured[1], rows)
    np.testing.assert_array_equal(captured[3], rows + 10)
    if logits:
        np.testing.assert_array_equal(scores, rows[-1] + 1)
    else:
        assert scores is None


def test_resident_draft_capture_commits_one_row_and_includes_final_norm():
    model = Inkling2GGUFText.__new__(Inkling2GGUFText)
    model.plan = SimpleNamespace(visits=(0, 1, 2))
    model.project_logits = model.cap_logits = lambda x: x
    session = SimpleNamespace(position=7, _undo=None, _embed_step=lambda token, embedding: np.ones(2, np.float32),
                              _output_hidden=lambda row, blocks: row + blocks[0])

    def body(owner, rows, *, limit, recording, boundaries, captured):
        assert owner is session and limit is recording is None
        assert boundaries == {1, 3}
        captured[1] = rows[0].copy()
        return rows * 2, [rows * 3]

    model._resident_body = body
    captured = {}
    scores = model.decode_with_taps(session, 9, {1, 3}, captured)
    assert session.position == 8 and set(captured) == {1, 3}
    np.testing.assert_array_equal(captured[1], [1, 1])
    np.testing.assert_array_equal(captured[3], [5, 5])
    np.testing.assert_array_equal(scores, captured[3])


@pytest.mark.parametrize('combine,count,expected_calls', [(True, 1, 1), (False, 1, 2), (True, 2, 3)])
@pytest.mark.parametrize('selection', ['host', 'device', 'fallback'])
def test_draft_head_projects_corrected_hidden_once_only_at_depth_one(combine, count, expected_calls, selection):
    cfg = dict(block_size=3, num_hidden_layers=0, num_attention_heads=1, num_key_value_heads=1,
               head_dim=2, rope_theta=10000., rms_norm_eps=1e-6, markov_rank=1)
    head = np.array([[1, 0], [0, 1], [10, 10]], np.float32)
    calls = []

    def project(name, x, *, limit):
        assert name == 'unembed.weight' and limit == 2
        calls.append(x)
        return x @ head[:limit].T

    def dense(name, *args):
        if name == 'markov_head.hidden_out.bias':
            return np.array([-2., 1.], np.float32)
        if name == 'markov_head.rnn_proj.bias':
            return np.zeros(3, np.float32)
        return np.ones(2, np.float32)

    weights = SimpleNamespace(dense=dense)
    target = SimpleNamespace(weights=weights, project=project,
                             config=dict(rms_norm_eps=1e-6, unpadded_vocab_size=2, final_logit_softcapping=30.))
    model = SimpleNamespace(weights=weights, target=target, cfg=cfg, kv_factory=None, combine_draft_head=combine,
                            project=lambda name, x: np.zeros(3 if 'rnn_proj' in name else 2, np.float32))
    def greedy(x, cap):
        assert combine and count == 1 and cap == 30.
        calls.append(x)
        return 0 if selection == 'device' else np.array([1000., 1001.], np.float32)

    model.greedy_head = None if selection == 'host' else greedy
    session = Inkling2DSparkSession(model, 8)
    session.context = np.zeros(2, np.float32)
    # Saturated logits tie after softcapping, so host fallback must pick the first ID.
    expected = 0 if combine and count == 1 and selection != 'host' else 1
    assert session.propose(0, count) == (expected,) * count
    assert len(calls) == expected_calls
    if expected_calls == 1:
        np.testing.assert_allclose(calls[0], np.ones(2) / np.sqrt(1 + 1e-6) + [-2., 1.], atol=1e-6)


@pytest.mark.parametrize('decision,expected', [(1, 1), (np.array([1000., 1001.], np.float32), 0)])
def test_resident_single_proposal_preserves_softcap_tie_break(decision, expected):
    cfg = dict(block_size=3, num_hidden_layers=0, num_key_value_heads=1, head_dim=2, rope_theta=10000.)
    weights = SimpleNamespace(dense=lambda *args: np.ones(2, np.float32))
    target = SimpleNamespace(weights=weights, config=dict(rms_norm_eps=1e-6, final_logit_softcapping=30.))
    model = SimpleNamespace(cfg=cfg, weights=weights, target=target, kv_factory=None,
                            draft_body=lambda *a: pytest.fail('unexpected host head'))
    session = Inkling2DSparkSession(model, 8)
    session.context = np.array([1., 2.], np.float32)

    def single(cache, position, h, cos, sin, *, anchor, context):
        assert anchor == 4 and position == 0 and context is session.context
        assert h.shape == (2, 2)
        return decision

    model.single_proposal = single
    assert session.propose(4, 1) == (expected,)
    assert session.position == 0


def test_prompt_context_block_matches_serial_after_wrap_and_rejects_overflow():
    cfg = dict(num_hidden_layers=2, num_key_value_heads=1, head_dim=4, local_layer_ids=(0,),
               sliding_window_size=3, rope_theta=10000., rms_norm_eps=1e-6)
    rng = np.random.default_rng(27)
    model = SimpleNamespace(cfg=cfg, kv_factory=None, taps=(5, 1), fuse=rng.random((3, 2), dtype=np.float32),
                            weights=SimpleNamespace(dense=lambda name: np.ones(4, np.float32)),
                            project=lambda name, x: x + ('v_proj' in name))
    groups = []

    def grouped(names, x):
        groups.append(names)
        return tuple(model.project(name, x) for name in names)

    serial = Inkling2DSparkSession(model, 10)
    batch = Inkling2DSparkSession(SimpleNamespace(**vars(model), project_many=grouped), 10)
    for count in (2, 8):
        features = {i: rng.random((count, 4), dtype=np.float32) for i in (1, 5)}
        for j in range(count):
            serial.append({i: x[j] for i, x in features.items()})
        batch.append_block(features)
        assert batch.position == serial.position
        np.testing.assert_array_equal(batch.context, serial.context)
        for x, y in zip(batch.keys + batch.values, serial.keys + serial.values):
            np.testing.assert_array_equal(x[:batch.position], y[:serial.position])
    with pytest.raises(ValueError, match='capacity'):
        batch.append_block(features)
    assert batch.position == 10
    assert groups == [(f'layers.{i}.self_attn.k_proj_ctx.weight', f'layers.{i}.self_attn.v_proj_ctx.weight')
                      for i in (0, 1, 0, 1)]


def test_markov_head_carries_state_and_adds_target_unembed_correction_before_softcap():
    state = np.array([0.5], dtype=np.float32)
    latent = np.arctanh(0.75)
    joint_w = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    joint_b = np.zeros(3, dtype=np.float32)
    out_w = np.array([[2.0]], dtype=np.float32)
    out_b = np.array([0.5], dtype=np.float32)
    head = np.array([[1], [-1]], dtype=np.float32)
    logits, new_state = markov_step(state, np.array([-latent]), np.array([latent]), np.zeros(1), np.array([1, 0]),
                                   joint_w, joint_b, out_w, out_b, head, 2)
    np.testing.assert_allclose(new_state, [-0.125], atol=1e-7)
    np.testing.assert_allclose(logits, 2 * np.tanh([1.5, -1]), rtol=1e-6)
    np.testing.assert_array_equal(state, [0.5])


@pytest.mark.parametrize("generator", [Inkling2ReferenceGenerator, Inkling2GGUFGenerator])
def test_serial_verification_drops_failed_suffix_and_only_commits_target_tokens(generator):
    seen = []
    draft_seen = []

    class Target:
        def step(self, token, *, logits=True, capture=None):
            seen.append(token)
            if capture is not None:
                capture(0, token)
            scores = np.full(8, -10.0, dtype=np.float32)
            scores[token + 1] = 10
            return scores if logits else None

    gen = generator.__new__(generator)
    gen.model = SimpleNamespace(session=lambda _: Target(), ffn_device_output=False,
                                projection=SimpleNamespace(supports_device_activation=False))
    gen.max_sequence_length = 6
    gen.eos_token_id = 7
    gen.detokenize = lambda tokens: str(tokens)
    draft = SimpleNamespace(append=lambda f: draft_seen.append(f[0]),
                            propose=lambda anchor, depth: (2, 7, 7) if anchor == 1 else (4,))
    drafter = SimpleNamespace(taps=(0,), cfg={"block_size": 4}, session=lambda _: draft)
    request = GenerationRequest(prompts=((0,),), max_tokens=4, temperature=0, top_p=1, ignore_eos=False)
    output, = gen._generate_batch(request, drafter=drafter)
    assert output.generated_token_ids == (1, 2, 3, 4)
    assert seen == draft_seen == [0, 1, 2, 3]
    assert output.telemetry.diagnostics["speculative_mtp"] == {
        "provider": "dspark", "verification": "serial_target", "proposed_tokens": 4, "accepted_tokens": 2,
    }
    seen.clear()
    baseline, = gen.generate_detailed(request)
    assert baseline.generated_token_ids == output.generated_token_ids


@pytest.mark.parametrize('depth', [1, 3])
@pytest.mark.parametrize('temperature', [0.0, 0.8])
@pytest.mark.parametrize('stop', [False, True])
def test_serial_copy_only_replaces_draft_predictions(depth, temperature, stop):
    text = tuple(range(1, 33))
    prompt = (*text, 40, 41, 42, 43, 44, 45, 46, 0)
    answer = (*text, 40, 41, 47, 48, 49)
    expected = answer[:25] if stop else answer
    seen, taps, calls = [], [], []

    class Target:
        def step(self, token, *, logits=True, capture=None):
            seen.append(token)
            if capture is not None:
                capture(0, token)
            if logits:
                scores = np.full(64, -100.0, dtype=np.float32)
                scores[answer[len(seen) - len(prompt)]] = 10.0
                return scores

    def propose(anchor, limit):
        assert taps == seen
        calls.append(anchor)
        return (60,) * limit

    gen = Inkling2GGUFGenerator.__new__(Inkling2GGUFGenerator)
    gen.prefill_block_width = 1
    gen.model = SimpleNamespace(session=lambda _: Target(), ffn_device_output=False,
                                projection=SimpleNamespace(supports_device_activation=False))
    gen.max_sequence_length, gen.eos_token_id, gen.detokenize = 128, 63, str
    draft = SimpleNamespace(append=lambda f: taps.append(f[0]), propose=propose)
    drafter = SimpleNamespace(taps=(0,), cfg={'block_size': depth + 1}, session=lambda _: draft)
    request = GenerationRequest(prompts=(prompt,), max_tokens=len(answer), temperature=temperature,
                                top_p=1, seed=17, ignore_eos=True, stop_token_ids=(25,) if stop else ())
    baseline, = gen.generate_detailed(request)
    assert baseline.generated_token_ids == expected
    for _ in range(2):  # Each request owns its history.
        seen.clear()
        taps.clear()
        calls.clear()
        output, = gen._generate_batch(request, drafter=drafter)
        assert output.generated_token_ids == expected
        assert output.finish_details == baseline.finish_details
        assert seen == taps == [*prompt, *expected[:-1]]
        assert calls[0] == 1 and 24 not in calls
        stats = output.telemetry.diagnostics['speculative_mtp']
        lookup = stats['prompt_lookup']
        assert lookup['sampled'] is bool(temperature)
        assert stats['accepted_tokens'] == lookup['accepted_tokens'] > 0
        assert lookup['proposed_tokens'] <= depth * lookup['hit_cycles']
        if stop:
            assert lookup['proposed_tokens'] == lookup['accepted_tokens']
        else:
            assert 47 in calls and calls[-1] == 48  # Resume at the correction, not the rejected suffix.
            assert lookup['proposed_tokens'] == lookup['accepted_tokens'] + 1


@pytest.mark.parametrize('packed', [False, True])
def test_verification_mode_does_not_change_resident_prompt_or_first_token(packed):
    seen = []

    def prefill(session, tokens, taps, captured, *, logits):
        assert logits and taps == {0}
        captured[0] = np.array(tokens)
        return np.array([0., 1., 0.], dtype=np.float32)

    gen = Inkling2ReferenceGenerator.__new__(Inkling2ReferenceGenerator)
    gen.packed_verification = packed
    gen.prefill_block_width = 8
    gen.model = SimpleNamespace(session=lambda _: SimpleNamespace(), resident_decode=True,
                                resident_block=True, prefill_with_taps=prefill)
    gen.max_sequence_length, gen.eos_token_id = 8, 2
    gen.detokenize = str
    draft = SimpleNamespace(append_block=lambda f: seen.extend(f[0]))
    drafter = SimpleNamespace(taps=(0,), cfg={'block_size': 2}, session=lambda _: draft)
    request = GenerationRequest(prompts=((0, 1, 0),), max_tokens=1, temperature=0, top_p=1, ignore_eos=False)
    output, = gen._generate_batch(request, drafter=drafter)
    assert output.generated_token_ids == (1,)
    assert seen == [0, 1, 0]


def test_packed_verifier_commits_matching_prefix_and_emits_replacement_once():
    target_tokens, draft_tokens, commits = [], [], []

    def scores(token):
        result = np.full(8, -10, dtype=np.float32)
        result[token + 1] = 10
        return result

    class Target:
        def step(self, token, *, logits=True, capture=None):
            target_tokens.append(token)
            if capture is not None:
                capture(0, token)
            return scores(token) if logits else None

        @contextmanager
        def provisional_block(self, tokens, *, boundaries, captured):
            assert boundaries == {0}
            captured[0] = np.array(tokens)

            def keep(n):
                commits.append(n)
                target_tokens.extend(tokens[:n])

            yield np.stack([scores(token) for token in tokens]), keep

    gen = Inkling2ReferenceGenerator.__new__(Inkling2ReferenceGenerator)
    gen.packed_verification = True
    gen.model = SimpleNamespace(session=lambda _: Target())
    gen.max_sequence_length, gen.eos_token_id = 8, 7
    gen.detokenize = str
    draft = SimpleNamespace(append=lambda f: draft_tokens.append(f[0]),
                            propose=lambda anchor, n: ((2, 5, 5) if anchor == 1 else (4, 5, 6))[:n])
    drafter = SimpleNamespace(taps=(0,), cfg={"block_size": 4}, session=lambda _: draft)
    request = GenerationRequest(prompts=((0,),), max_tokens=5, temperature=0, top_p=1, ignore_eos=False)
    output, = gen._generate_batch(request, drafter=drafter)
    assert output.generated_token_ids == (1, 2, 3, 4, 5)
    assert commits == [2, 2]
    assert target_tokens == [0, 1, 2, 3, 4]
    assert draft_tokens == [0, 1, 2]
    assert output.telemetry.diagnostics["speculative_mtp"] == {
        "provider": "dspark", "verification": "packed_target", "proposed_tokens": 5,
        "accepted_tokens": 3, "target_blocks": 2,
    }
