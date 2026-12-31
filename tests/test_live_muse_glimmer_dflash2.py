"""Live tier: Muse Glimmer 1.5 DFlash2 exactness, acceptance, and public surface.

Requires ROCm + the local 1.5 target/draft artifacts. Exact verification must
match true AR token-for-token. Fast tests check the INT8 path, repeated
outputs, draws against one-row INT8 passes, and cache isolation.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace

import pytest

from tests.support.muse_glimmer_artifacts import DRAFT_15 as DRAFT, TARGET_15 as TARGET

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP_AVAILABLE = True
except OSError:
    _HIP_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _HIP_AVAILABLE, reason="ROCm runtime not available")

PROMPT = "The capital of France is"
MAX_TOKENS = 24


@pytest.fixture(scope="module")
def generator():
    if not TARGET.exists() or not DRAFT.exists():
        pytest.skip("local Muse Glimmer 1.5 artifacts not found")
    from hipengine.generation.muse_glimmer_dflash import (
        make_muse_glimmer_dflash_text_provider,
    )
    from hipengine.generation import register_builtin_generators
    from hipengine.generation.registry import resolve_text_generator
    from hipengine.kernels.backends import resolve_backend
    from hipengine.loading.gguf import scan_gguf
    from hipengine.models.muse_glimmer import MUSE_GLIMMER_GGUF
    from hipengine.speculative.registry import SpeculativeProviderConfig

    register_builtin_generators()
    factory = resolve_text_generator(
        model="muse_glimmer_gguf", backend=resolve_backend(execution_device=True),
        quant="gguf_q4_k_m",
    )
    gen = factory(
        model_path=TARGET, weight_index=scan_gguf(TARGET),
        model_plugin=MUSE_GLIMMER_GGUF, max_sequence_length=9216,
    )
    provider = make_muse_glimmer_dflash_text_provider(
        target_generator=gen,
        config=SpeculativeProviderConfig(
            provider="dflash", draft_model=DRAFT, candidate_budget=4,
        ),
    )
    gen.attach_speculative_provider(provider)
    yield gen, provider
    gen.close()


def _request(prompt: str | tuple[int, ...], max_tokens: int = MAX_TOKENS):
    from hipengine.generation.registry import GenerationRequest

    return GenerationRequest(
        prompts=(prompt,), max_tokens=max_tokens, temperature=0.0,
        top_p=1.0, ignore_eos=False,
    )


def test_dflash2_ids_equal_true_ar_and_accept(generator) -> None:
    gen, provider = generator
    ar = gen.generate_detailed(_request(PROMPT))[0]
    before = replace(provider.counters)
    spec = gen.generate_speculative_detailed(_request(PROMPT))[0]
    assert spec.generated_token_ids == ar.generated_token_ids
    assert spec.text == ar.text
    assert spec.generated_token_ids[0] == 13796  # " Paris"
    # The country names change before the phrase is long enough for lookup.
    # The verbatim sequence test below checks accepted copies separately.
    counters = provider.counters
    assert counters.draft_forwards > before.draft_forwards
    assert counters.proposed > before.proposed
    assert counters.accepted - before.accepted > counters.lookup_accepted - before.lookup_accepted
    print(
        f"\nDFlash2 1.5 economics: accepted {counters.accepted}/{counters.proposed} "
        f"({counters.accepted / counters.proposed:.1%}), committed {counters.committed}, "
        f"target forwards {counters.target_forwards}, draft forwards {counters.draft_forwards}"
    )


def test_staged_prompt_taps_match_host_across_chunks_and_reuse(generator):
    import numpy as np
    from hipengine.core.memory import copy_device_to_host
    from hipengine.kernels.registry import KernelKey, is_registered
    from hipengine.loading.materialize import float_array_to_bf16_bits

    gen, provider = generator
    s = gen._ensure_session()
    if not is_registered(KernelKey(s.backend, 'bf16_copy_strided_rows', 'bf16')):
        pytest.skip('no strided BF16 copy on this backend')
    d = provider._ensure_drafter()
    layers = tuple(reversed(d.config.target_layers))
    chunk = s.prefill_chunk
    prompt = tuple(gen.tokenize(PROMPT))
    ids = (prompt * (chunk // len(prompt) + 3))[:chunk + 3]
    s.reset()
    logits, host = s.prefill_with_taps(ids, layers)
    expected = float_array_to_bf16_bits(host)
    staged = []

    def capture(count, begin):
        actual = np.empty_like(expected[begin:begin + count])
        copy_device_to_host(actual.ctypes.data, d.tap_destination, actual.nbytes, runtime=s.runtime)
        np.testing.assert_array_equal(actual, expected[begin:begin + count])
        staged.append((count, begin))

    for start in (0, chunk):
        s.runtime.memset(d.tap_destination.ptr, 0xff, d.tap_destination.nbytes)
        result, empty = s.prefill_with_taps(
            ids, layers, start=start, staged_sink=(d.tap_destination, capture),
            tap_sink=lambda *_: pytest.fail('unexpected prompt download'),
        )
        np.testing.assert_array_equal(result, logits)
        assert empty.size == 0
    assert staged == [(chunk, 0), (3, chunk), (3, chunk)]
    s.reset()
    d.reset()


def test_selector_edges_reconstruct_greedy_path_without_logits(generator, monkeypatch):
    import numpy as np

    gen, provider = generator
    gen.generate_speculative_detailed(_request(PROMPT))
    draft = provider._ensure_drafter()
    anchor = int(gen._ensure_session().history[-1])
    monkeypatch.setattr(draft, '_copy_logits', lambda *_: pytest.fail('full vocabulary download'))
    from hipengine.runtime import muse_glimmer_dflash as runtime

    downloads = []
    download = runtime.copy_device_to_host

    def track(dst, src, **kwargs):
        downloads.append(src.ptr)
        return download(dst, src, **kwargs)

    monkeypatch.setattr(runtime, 'copy_device_to_host', track)
    previous = None
    for width in (1, 7, draft.config.block_size - 1):
        block = np.asarray([anchor] + [draft.config.mask_token_id] * width, dtype=np.int64)
        expected = draft.draft_block_ids(block)
        downloads.clear()
        ids, scores = draft.draft_block_edges(block)
        assert downloads == [draft.topk_ids.ptr]
        if previous is not None:
            for old, snapshot in previous:
                np.testing.assert_array_equal(old, snapshot)
        previous = [(a, a.copy()) for a in (ids, scores)]
        k = draft.config.selector_top_k
        assert ids.shape == (width, k) and scores.shape == (width, k, k)
        assert np.isfinite(scores).all()
        parent = 0
        for row, token in enumerate(expected):
            parent = int(scores[row, parent].argmax())
            assert ids[row, parent] == token


@pytest.mark.parametrize("width", [1, 2, 5, 8, 16])
def test_greedy_verify_matches_logits_after_rejected_suffix(generator, width):
    import numpy as np

    gen, provider = generator
    session = gen._ensure_session()
    layers = provider._ensure_drafter().config.target_layers
    session.reset()
    session.prefill(gen.tokenize(PROMPT))
    start = session.length
    ids = list(range(100, 100 + width))
    logits, taps = session.verify_with_taps(ids, layers)
    session.truncate(start)
    session.verify_with_taps([42] * 16, layers)
    session.truncate(start)
    picks, actual_taps = session.verify_greedy_with_taps(ids, layers)
    np.testing.assert_array_equal(picks, logits.argmax(axis=1))
    np.testing.assert_array_equal(actual_taps, taps)
    assert session.length == start + width
    if width > 1:
        assert (width, tuple(layers)) in session._verify_graph_exec
        from hipengine.core.memory import DeviceBuffer, copy_device_to_host
        from hipengine.loading.materialize import float_array_to_bf16_bits

        session.truncate(start)
        draft = provider._ensure_drafter()
        picked, host = session.verify_greedy_with_taps(ids, layers, tap_destination=draft._inj_feat)
        assert host is None
        np.testing.assert_array_equal(picked, picks)
        bits = np.empty(taps.shape, np.uint16)
        copy_device_to_host(bits.ctypes.data, DeviceBuffer(draft._inj_feat.ptr, bits.nbytes), runtime=session.runtime)
        np.testing.assert_array_equal(bits, float_array_to_bf16_bits(taps))


def test_eager_decode_matches_production_verification(generator, monkeypatch):
    import numpy as np

    gen, provider = generator
    session = gen._ensure_session()
    layers = provider._ensure_drafter().config.target_layers
    session.reset()
    session.prefill(gen.tokenize(PROMPT))
    start = session.length
    ids = [123, 13796, 26, 589]
    logits, taps = session.verify_with_taps(ids, layers)
    session.truncate(start)
    monkeypatch.setattr(session, '_ensure_decode_graph', lambda *_: None)
    for i, token in enumerate(ids):
        np.testing.assert_array_equal(session.decode_step(token), logits[i])
    session.truncate(start)
    for i, token in enumerate(ids):
        actual, features = session.decode_with_taps(token, layers)
        np.testing.assert_array_equal(actual, logits[i])
        np.testing.assert_array_equal(features[0], taps[i])


def test_tree_commit_skips_siblings_and_resumes(generator):
    import numpy as np
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host
    from hipengine.loading.materialize import float_array_to_bf16_bits
    from hipengine.speculative.generic import TreeDraftRequest, compile_tree_draft
    from hipengine.speculative.interfaces import TargetVerifyBatch

    gen, provider = generator
    session = gen._ensure_session()
    draft = provider._ensure_drafter()
    layers = draft.config.target_layers
    session.reset()
    session.prefill(gen.tokenize(PROMPT))
    start = session.length
    root = 123
    for depth in (3, 0, 2):
        tokens = [root]
        expected = []
        for _ in range(depth + 1):
            logits, taps = session.decode_with_taps(tokens[-1], layers)
            expected.append(taps[0])
            tokens.append(int(logits.argmax()))
        continuation, _ = session.decode_with_taps(tokens[-1], layers)
        session.truncate(start)
        candidates = [1234 + i for i in range(7)]
        for i in range(depth):
            candidates[2*i+1] = tokens[i+1]
        for i in range(depth + 1):
            if candidates[2*i] == tokens[i+1]:
                candidates[2*i] += 1
            if i == depth and i < 3 and candidates[2*i+1] == tokens[-1]:
                candidates[2*i+1] += 1
        request = TreeDraftRequest(0, start, tuple(candidates), (-1, -1, 1, 1, 3, 3, 5))
        proposal = compile_tree_draft([request], max_verifier_rows=7, resident_slots={0: 0}, cycle_id=0)
        batch = TargetVerifyBatch.from_draft(proposal, root_tokens=(root,), root_positions=(start,))
        result = session.verify_tree_greedy(batch, layers, draft.tap_destination)
        assert result.accepted_tokens == (tuple(tokens[1:-1]),)
        assert result.next_tokens == (tokens[-1],)
        assert session.history[start:].tolist() == tokens[:-1]
        bits = np.empty(np.shape(expected), np.uint16)
        copy_device_to_host(bits.ctypes.data, DeviceBuffer(draft.tap_destination.ptr, bits.nbytes),
                            runtime=session.runtime)
        np.testing.assert_array_equal(bits, float_array_to_bf16_bits(np.asarray(expected)))
        resumed, _ = session.decode_with_taps(tokens[-1], layers)
        np.testing.assert_array_equal(resumed, continuation)
        session.truncate(start)


def test_tree_stops_and_repeated_requests_match_ar(generator):
    gen, provider = generator
    req = _request('Explain why the sky is blue in simple terms.', 48)
    expected = gen.generate_detailed(req)[0].generated_token_ids
    stop = next(t for i, t in enumerate(expected) if i > 10 and t not in expected[:i])
    before = provider.counters.tree_forwards
    for request in (replace(req, stop_token_ids=(stop,)), req, replace(req, max_tokens=13)):
        ar = gen.generate_detailed(request)[0]
        spec = gen.generate_speculative_detailed(request)[0]
        assert spec.generated_token_ids == ar.generated_token_ids
        assert spec.finish_details.reason == ar.finish_details.reason
        session = gen._ensure_session()
        returned = (*gen.tokenize(request.prompts[0]), *spec.generated_token_ids)
        assert tuple(session.history) == returned[:session.length]
        assert provider._ensure_drafter().context_length == session.length
    assert provider.counters.tree_forwards > before


def test_seeded_target_draws_survive_rejections_stops_and_reuse(generator):
    gen, provider = generator
    req = replace(_request(PROMPT, 37), temperature=.75, top_p=.95, min_p=.03, top_k=32,
                  seed=42, repetition_penalty=1.1, presence_penalty=.3, frequency_penalty=.1)
    expected = gen.generate_detailed(req)[0]
    stop = next(t for i, t in enumerate(expected.generated_token_ids)
                if i > 5 and t not in expected.generated_token_ids[:i])
    before = provider.counters.draft_forwards
    for request in (req, replace(req, stop_token_ids=(stop,)), replace(req, row_seeds=(99,)), req):
        ar = gen.generate_detailed(request)[0]
        spec = gen.generate_speculative_detailed(request)[0]
        assert spec.generated_token_ids == ar.generated_token_ids
        assert spec.finish_details == ar.finish_details
    assert provider.counters.draft_forwards > before


@pytest.mark.parametrize('drafting', [False, True])
def test_prefill_cancellation_stops_between_chunks_and_recovers(generator, monkeypatch, drafting):
    from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled

    gen, provider = generator
    session = gen._ensure_session()
    session.reset()
    token = GenerationCancellationToken()
    token.set_cancel_dispatch(lambda details: None)  # Scheduler defers acknowledgement.
    req = _request((123,) * (session.prefill_chunk * 2 + 1), 4)
    run = gen.generate_speculative_detailed if drafting else gen.generate_detailed
    forward = session._forward_block
    calls = []

    def cancel_after_chunk(*args, **kwargs):
        result = forward(*args, **kwargs)
        calls.append(session.length)
        token.cancel()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(session, '_forward_block', cancel_after_chunk)
        with pytest.raises(GenerationCancelled):
            run(replace(req, cancellation_token=token))
    assert calls == [session.prefill_chunk]
    assert not token.cancelled
    if drafting:
        assert not provider._drafter_tokens.size
    resumed = run(req)[0]
    session.reset()
    assert resumed.generated_token_ids == gen.generate_detailed(req)[0].generated_token_ids


def test_copy_lookup_is_verified_and_request_local(generator):
    gen, provider = generator
    source = " ".join(f"item_{i:03d}" for i in range(40))
    request = _request(f"Repeat the following sequence verbatim:\n{source}\n\nSequence:\n", 96)
    ar = gen.generate_detailed(request)[0]
    before = replace(provider.counters)
    spec = gen.generate_speculative_detailed(request)[0]
    assert spec.generated_token_ids == ar.generated_token_ids
    now = provider.counters
    assert now.lookup_forwards > before.lookup_forwards
    assert now.lookup_accepted > before.lookup_accepted
    assert spec.telemetry.diagnostics['specdec2_mtp2'] == {
        'cycles': (now.lookup_forwards - before.lookup_forwards) + (now.draft_forwards - before.draft_forwards),
        'generated_draft_tokens': now.proposed - before.proposed,
        'accepted_draft_tokens': now.accepted - before.accepted,
        'mtp_output_tokens': len(ar.generated_token_ids),
    }
    held = provider.counters.lookup_forwards
    gen.generate_speculative_detailed(_request(PROMPT, 8))
    assert provider.counters.lookup_forwards == held


def test_long_draft_cache_compaction_and_resume(generator, tmp_path):
    gen, provider = generator
    draft = provider._ensure_drafter()
    request = _request('The capital of France is Paris. ' * 1100, 12)
    size = len(gen.tokenize(request.prompts[0]))
    assert draft._kv_capacity < size < draft.max_context - 32
    ar = gen.generate_detailed(request)[0]
    spec = gen.generate_speculative_detailed(request)[0]
    assert spec.generated_token_ids == ar.generated_token_ids
    assert draft.kv_start > 0
    import numpy as np

    block = np.array([spec.generated_token_ids[-1]] + [draft.config.mask_token_id] * 4)
    expected = draft.draft_block(block).copy()
    gen.save_context(tmp_path)
    old_start = draft.kv_start
    draft.reset()
    # Overwrite live rows before restoring to detect missing snapshot reads.
    for pair in draft._kv:
        for buf in pair:
            draft.runtime.memset(buf.ptr, 0, buf.nbytes)
    gen.load_context(tmp_path)
    assert draft.kv_start == old_start
    np.testing.assert_array_equal(draft.draft_block(block), expected)
    assert gen.generate_speculative_detailed(request)[0].generated_token_ids == ar.generated_token_ids


@pytest.mark.parametrize('room', [1, 3, 5, 11])
def test_speculation_uses_last_context_slots(generator, room):
    gen, provider = generator
    session = gen._ensure_session()
    head = gen.tokenize(PROMPT)
    ids = (head * (session.max_context // len(head) + 1))[:session.max_context - room]
    req = _request(ids, room)
    ar = gen.generate_detailed(req)[0]
    spec = gen.generate_speculative_detailed(req)[0]
    assert ar.generated_token_ids == spec.generated_token_ids
    assert session.history.size <= len(ids) + len(spec.generated_token_ids)
    assert provider._ensure_drafter().context_length == session.history.size


@pytest.mark.parametrize('profile', ['production', 'fast'])
def test_integer_verifier_shares_resident_tiles_and_isolates_generated_kv(
    hip_test_target_arch, monkeypatch, profile,
):
    from contextlib import closing
    from hipengine import LLM, SamplingParams

    if not TARGET.is_file() or not DRAFT.is_file():
        pytest.skip('requires local Glimmer 1.5 target and draft')
    if profile == 'production' and hip_test_target_arch != 'gfx1100':
        pytest.skip('production verifies exactly on this GPU')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    with closing(LLM(str(TARGET), backend=f'hip_{hip_test_target_arch}', execution_profile=profile,
                     speculative_provider='dflash', draft_model=str(DRAFT), max_sequence_length=2048)) as llm:
        assert llm.resolved_execution_profile == profile
        gen = llm._get_text_generator()
        session = gen._ensure_session()
        from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

        weights = [w for w in session.loaded.weights.values() if w.spec.uniform_t16]
        assert weights and all(w.spec.quant_key == UNIFORM_WMMA for w in weights)
        assert all(set(w._allocations) == {'tiles'} for w in weights)
        pointers = [w.allocation('tiles').tensor.ptr for w in weights]
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=35)
        ids = tuple(gen.tokenize(PROMPT))
        ordinary, = llm.generate_detailed([ids], params)
        ar_graph = session._graph_exec
        ar_context = session._graph_context
        if hip_test_target_arch == 'gfx1151':
            assert ar_graph.name == 'pm4' and ar_graph.context_owner is ar_context
            assert ar_graph.launches == params.max_tokens - 1
        from hipengine.runtime.muse_glimmer import UniformVerifier

        drafter = gen._speculative_provider._ensure_drafter()
        draft_weights = [w for w in drafter._weights.values() if w.spec.uniform_t16]
        assert draft_weights and all(w.spec.quant_key == UNIFORM_WMMA for w in draft_weights)
        assert all(set(w._allocations) == {'tiles'} for w in draft_weights)
        project = UniformVerifier.linear
        injections = []
        features = []
        fused = set()
        down = UniformVerifier.silu_down

        def track_down(self, *args, **kwargs):
            used = down(self, *args, **kwargs)
            if used:
                _, gate, up, *_ = args
                if gate == drafter.ff_gate.ptr:
                    assert up == drafter.ff_up.ptr
                    fused.add('draft')
                else:
                    assert (gate, up) == (session.ff_gate.ptr, session.ff_up.ptr)
                    fused.add('target')
            return used

        monkeypatch.setattr(UniformVerifier, 'silu_down', track_down)
        with session.uniform_verification(gen.uniform_verify_variant):
            swiglu = session._int8_verify.project_swiglu
            group = session._int8_verify.project_group

        def track_swiglu(work, gate, up, product, rows, k, n, **kwargs):
            assert work == session._uniform_workspace.work
            if product == drafter.ff_act.ptr:
                assert (rows, k, n) == (16, drafter.config.n_embd, drafter.config.n_ff)
                fused.add('draft_product')
            else:
                assert (product, rows, k, n) == (session.ff_act.ptr, 16, session.config.n_embd, session.config.n_ff)
                fused.add('project')
            return swiglu(work, gate, up, product, rows, k, n, **kwargs)

        def track_group(work, segments, rows, k, **kwargs):
            if len(segments) == 3:
                assert work == session._uniform_workspace.work
                assert (rows, k) == (16, drafter.config.n_embd)
                assert [out for _, out, _ in segments] == [drafter.q_bf16.ptr, drafter.k_bf16.ptr, drafter.v_bf16.ptr]
                fused.add('draft_qkv')
            return group(work, segments, rows, k, **kwargs)

        workspace = session._uniform_workspace

        def track_input(x, dyn, base, work, *args, **kwargs):
            assert (x, dyn, work) == (drafter.normed.ptr, drafter.conv_dyn.ptr, workspace.work)
            fused.add('conv_input')
            return workspace.prepare_conv(x, dyn, base, work, *args, **kwargs)

        def track_output(x, dyn, base, skip, weight, out, norm, *args, **kwargs):
            assert (dyn, norm) == (drafter.conv_dyn.ptr, drafter.normed.ptr)
            assert {skip, out} == {drafter.hidden_a.ptr, drafter.hidden_b.ptr}
            fused.add('conv_output')
            return workspace.conv_add_norm(x, dyn, base, skip, weight, out, norm, *args, **kwargs)

        def track_attention(q, k, v, work, partials, **kwargs):
            assert (q, work, partials) == (session.q_rot_f32.ptr, workspace.work, session.attn_partials.ptr)
            assert kwargs['gate_ptr'] == session.gate_bf16.ptr
            fused.add('tree_attention' if kwargs['paths_ptr'] else 'chain_attention')
            return workspace.prepare_attention(q, k, v, work, partials, **kwargs)

        def track_batch(work, segments, rows, k, n, **kwargs):
            assert work == workspace.work and rows == features[-1]
            assert len(segments) == 2 * drafter.config.n_layers
            assert (k, n) == (drafter.config.n_embd, drafter.config.n_kv_heads * drafter.config.head_dim)
            fused.add('batch_kv')
            return workspace.project_narrow(work, segments, rows, k, n, **kwargs)

        def track_candidates(logits, hidden, projection, out, values, scores, scratch, *args, **kwargs):
            assert logits == drafter.logits_bf16.ptr + 2 * drafter.vocab_size
            assert scratch == drafter.logits_f32.ptr
            fused.add('candidates')
            return workspace.draft_candidates(logits, hidden, projection, out, values, scores, scratch, *args, **kwargs)

        traced = replace(workspace, project_swiglu=track_swiglu, project_group=track_group,
                         prepare_conv=track_input, conv_add_norm=track_output, prepare_attention=track_attention,
                         project_narrow=track_batch, draft_candidates=track_candidates)
        monkeypatch.setattr(session, '_uniform_workspace', traced)

        def track(self, weight, x, *args, **kwargs):
            if x == drafter._inj_feat.ptr:
                assert drafter.context_length >= len(ids)
                assert self.work == drafter._inj_normed.ptr
                features.append(args[1])
            if x == drafter._inj_normed.ptr:
                assert drafter.context_length >= len(ids)
                injections.append(kwargs['prepared'])
            return project(self, weight, x, *args, **kwargs)

        monkeypatch.setattr(UniformVerifier, 'linear', track)
        select = drafter.select_tree
        assert select is not None

        def track_selection(ids, scores):
            selected = select(ids, scores)
            if selected is not None:
                fused.add('host_tree')
            return selected

        monkeypatch.setattr(drafter, 'select_tree', track_selection)
        first, = llm.generate_speculative_detailed([ids], params)
        assert 'host_tree' in fused
        assert {'project', 'draft_qkv', 'draft_product', 'conv_input', 'conv_output', 'tree_attention'} <= fused
        assert 'draft' not in fused  # The fused product does not populate ff_gate or ff_up.
        assert features and all(0 < rows <= 16 for rows in features)
        # Only rounds with another draft ahead need generated features.
        assert sum(features) < len(first.generated_token_ids) - 1
        assert not injections and {'batch_kv', 'candidates'} <= fused
        assert 'uniform_int8' in first.telemetry.decode_state.execution_path
        assert tuple(session.history) == ids
        assert session._int8_verify is None
        provider = gen._speculative_provider
        assert provider.counters.tree_forwards > 0
        drafts = provider.counters.draft_forwards
        seed = first.generated_token_ids[0]
        for limit, stops, reason in ((1, (), 'length'), (8, (seed,), 'stop')):
            short, = llm.generate_speculative_detailed([ids], SamplingParams(
                temperature=0, max_tokens=limit, ignore_eos=True, stop_token_ids=stops))
            assert tuple(short.generated_token_ids) == (seed,)
            assert short.finish_details.reason == reason
            assert short.telemetry.diagnostics['specdec2_mtp2'] == {
                'cycles': 0, 'generated_draft_tokens': 0, 'accepted_draft_tokens': 0, 'mtp_output_tokens': 1,
            }
            assert not any(short.telemetry.diagnostics['verify_graph']['launches'].values())
            assert provider.counters.draft_forwards == drafts
            assert tuple(session.history) == ids
        pair, = llm.generate_speculative_detailed([ids], SamplingParams(
            temperature=0, max_tokens=2, ignore_eos=True))
        assert pair.generated_token_ids == first.generated_token_ids[:2]
        assert provider.counters.draft_forwards == drafts
        assert tuple(session.history) == ids and drafter.context_length == len(ids)
        key = (16, tuple(drafter.config.target_layers), 'uniform_int8', 'tree')
        cold = session._verify_graph_exec[key]
        assert cold.name == 'hipgraph' and session._graph_context is ar_context
        assert cold.launches == provider.counters.tree_forwards
        assert first.telemetry.diagnostics['verify_graph']['launches']['hipgraph'] >= cold.launches
        # Exercise the same promotion at the next request, without hundreds of warmup rounds.
        monkeypatch.setattr(session, '_TREE_WARMUP', cold.launches)
        assert pointers == [w.allocation('tiles').tensor.ptr for w in weights]
        # Repeat with individual projections and the FP32 selector, keeping the same target tree.
        with monkeypatch.context() as control:
            control.setattr(session, '_uniform_workspace', replace(traced, project_narrow=None, draft_candidates=None))
            repeated, = llm.generate_speculative_detailed([ids], params)
        assert injections and not injections[0] and any(injections)
        assert first.generated_token_ids == repeated.generated_token_ids
        native = session._verify_graph_exec[key]
        stats = repeated.telemetry.diagnostics['verify_graph']
        counts = repeated.telemetry.diagnostics['specdec2_mtp2']
        assert counts == first.telemetry.diagnostics['specdec2_mtp2']
        assert counts['cycles'] >= cold.launches > 0
        assert counts['mtp_output_tokens'] == len(repeated.generated_token_ids)
        assert cold.closed and not session._pending_tree
        assert native.name == 'pm4' and not stats['fallback']
        assert stats['launches']['pm4'] == native.launches == native.launch_attempts == cold.launches
        context = session._graph_context
        assert context.children == 1 + int(ar_context is not None) and native.context_owner is context
        provider.adaptive_depth = False
        provider.candidate_budget = 15
        trees = provider.counters.tree_forwards
        chain, = llm.generate_speculative_detailed([ids], params)
        assert chain.generated_token_ids == first.generated_token_ids
        assert chain.telemetry.diagnostics['verify_graph']['launches']['pm4'] == 0
        assert provider.counters.tree_forwards == trees
        provider.adaptive_depth = True
        resumed, = llm.generate_detailed([ids], params)
        assert resumed.generated_token_ids == ordinary.generated_token_ids
        if hip_test_target_arch == 'gfx1151':
            assert ar_graph.name == 'pm4' and ar_graph.context_owner is context
            assert context.children == 2 and not resumed.telemetry.diagnostics['decode_graph']['fallback']
            assert llm.generate([ids], params) == [resumed.text]
            assert ar_graph.launches == 3 * (params.max_tokens - 1)
        injections.clear()
        features.clear()
        fused.clear()
        sample = SamplingParams(temperature=.7, seed=31, top_k=10, max_tokens=12)
        spec, = llm.generate_speculative_detailed([ids], sample)
        path = spec.telemetry.decode_state.execution_path
        if gen.sampled_verify_variant:
            assert 'uniform_int8' in path and features and not injections
            assert tuple(session.history) == ids
        else:
            ar, = llm.generate_detailed([ids], sample)
            assert ar.generated_token_ids == spec.generated_token_ids
            assert 'target_draws' in path
            assert not injections and not features and not fused
        assert native.launches == cold.launches
        fused.clear()

        # The two drafts see the same injected KV. Compare selector scores,
        # not just the tokens that survive target verification.
        import numpy as np

        block = np.asarray([seed] + [drafter.config.mask_token_id] * 15, dtype=np.int64)
        with session.uniform_verification(gen.uniform_verify_variant):
            actual = drafter.draft_block_edges(block, verifier=session._int8_verify)
            assert {'draft_qkv', 'draft_product', 'conv_input', 'conv_output'} <= fused and 'draft' not in fused
            unfused = replace(session._int8_verify, project_group=None, project_swiglu=None,
                              prepare_conv=None, conv_add_norm=None, draft_candidates=None)
            expected = drafter.draft_block_edges(block, verifier=unfused)
            assert 'draft' in fused
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        fused.clear()

        # Bypass the graph cache for the unfused oracle so it cannot
        # accidentally replay the very graph under test.
        session.reset()
        session.prefill(ids)
        taps = tuple(drafter.config.target_layers)
        for width in (1, 7, 16, 17):
            block = np.asarray(first.generated_token_ids[:width], dtype=np.int64)
            before = session.verify_launches.copy()
            with session.uniform_verification(gen.uniform_verify_variant):
                actual = session.verify_with_taps(block, taps)
                session.truncate(len(ids))
                session._int8_verify = replace(session._int8_verify, prepare_norm=None, prepare_silu=None,
                                               project_swiglu=None, prepare_attention=None)
                expected = session._forward_block(block, position_offset=len(ids), tap_layers=taps,
                                                  all_logits=True, exact_multirow=True)
                session.truncate(len(ids))
            stats = session.verify_graph_stats(before)
            assert not stats['fallback']
            assert stats['launches'] == {'hipgraph': int(width > 1), 'pm4': 0, 'aql': 0}
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        # Tail rows still use the rounded SiLU producer. The full-width
        # graph may have been captured by the earlier chain request.
        assert {'target', 'chain_attention'} <= fused and 'draft' not in fused
    assert native.closed and context.closed and not context.children


def _draws_one_by_one(gen, request):
    """What INT8 rows give one at a time, without any draft."""
    from hipengine.generation.sampling import row_sampling_state, select_token

    session, ids = gen._ensure_session(), request.prompt_token_ids(0, gen.tokenize)
    state, stops, out = row_sampling_state(request, ids), gen.stop_ids(request), []
    with session.uniform_verification(gen.sampled_verify_variant):
        row = session.prefill(ids)
        while True:
            out.append(int(select_token(row, request, state).token_id))
            if out[-1] in stops or len(out) == request.max_tokens:
                break
            row = session.verify_with_taps([out[-1]], ())[0][0]
    session.truncate(len(ids))
    return tuple(out)


def test_int8_draws_match_one_row_passes(hip_test_target_arch):
    from contextlib import closing
    from hipengine import LLM

    if not TARGET.is_file() or not DRAFT.is_file():
        pytest.skip('requires local Glimmer 1.5 target and draft')
    with closing(LLM(str(TARGET), backend=f'hip_{hip_test_target_arch}', execution_profile='fast',
                     speculative_provider='dflash', draft_model=str(DRAFT), max_sequence_length=2048)) as llm:
        gen = llm._get_text_generator()
        provider, session = gen._speculative_provider, gen._ensure_session()
        sampled = replace(_request(PROMPT, 24), temperature=.8, top_p=.95, top_k=40, min_p=.02, seed=42,
                          repetition_penalty=1.1, presence_penalty=.3)
        source = ' '.join(f'item_{i:03d}' for i in range(40))
        copied = replace(_request(f'Repeat the following sequence verbatim:\n{source}\n\nSequence:\n', 48),
                         temperature=.3, seed=5)
        plain, = gen.generate_detailed(sampled)
        seen = []
        # Penalties alone, a lone last token, and no room for a full tile.
        long = tuple(gen.tokenize('The river runs past the mill and under the old bridge. ' * 200))[:2048 - 21]
        for request in (sampled, replace(sampled, seed=7), copied, replace(sampled, temperature=0.),
                        replace(sampled, max_tokens=2), replace(sampled, prompts=(long,), max_tokens=20)):
            want = _draws_one_by_one(gen, request)
            for _ in range(1 if seen else 2):  # The second request reuses the prompt.
                got, = gen.generate_speculative_detailed(request)
                assert got.generated_token_ids == want
                assert 'uniform_int8' in got.telemetry.decode_state.execution_path
                assert session.history.size == got.prompt_tokens and session._int8_verify is None
            seen.append(want)
        stop = next(t for i, t in enumerate(seen[0]) if i > 5 and t not in seen[0][:i])
        ended, = gen.generate_speculative_detailed(replace(sampled, stop_token_ids=(stop,)))
        assert ended.finish_details.reason == 'stop' and ended.generated_token_ids == seen[0][:seen[0].index(stop) + 1]
        assert len(set(seen)) == 6 and provider.counters.lookup_accepted and provider.counters.accepted
        # An ordinary request must not continue from INT8 rows.
        assert gen.generate_detailed(sampled)[0].generated_token_ids == plain.generated_token_ids


@pytest.mark.parametrize('profile', ['production', 'fast'])
def test_public_candidate_budget_fixes_copy_and_draft_width(hip_test_target_arch, profile):
    from contextlib import closing
    from hipengine import LLM, SamplingParams

    if not TARGET.is_file() or not DRAFT.is_file():
        pytest.skip('requires local Glimmer 1.5 target and draft')
    with closing(LLM(str(TARGET), backend=f'hip_{hip_test_target_arch}', execution_profile=profile,
                     draft_model=str(DRAFT), speculative_candidate_budget=4, max_sequence_length=2048)) as llm:
        provider = llm._get_text_generator()._speculative_provider
        caps = llm.speculative_capabilities
        assert caps['candidate_budget'] == 4 and not caps['tree_supported'] and not caps['adaptive_depth']
        source = ' '.join(f'item_{i:03d}' for i in range(40))
        prompt = f'Repeat the following sequence verbatim:\n{source}\n\nSequence:\n'
        params = SamplingParams(temperature=0, max_tokens=96, ignore_eos=True)
        out, = llm.generate_speculative_detailed([prompt], params)
        integer = profile == 'fast' or hip_test_target_arch == 'gfx1100'
        assert ('uniform_int8' in out.telemetry.decode_state.execution_path) == integer
        counts = out.telemetry.diagnostics['specdec2_mtp2']
        assert provider.counters.lookup_forwards and provider.counters.draft_forwards
        assert not provider.counters.tree_forwards
        assert counts['generated_draft_tokens'] == 4 * counts['cycles']
        again, = llm.generate_speculative_detailed([prompt], params)
        assert again.generated_token_ids == out.generated_token_ids
        assert again.telemetry.diagnostics['specdec2_mtp2'] == counts


def test_public_llm_surface_uses_dflash2_provider() -> None:
    if not TARGET.exists() or not DRAFT.exists():
        pytest.skip("local Muse Glimmer 1.5 artifacts not found")
    import hipengine
    from hipengine import SamplingParams

    llm = hipengine.LLM(
        model=str(TARGET), speculative_provider="dflash",
        draft_model=str(DRAFT), max_sequence_length=2048,
    )
    try:
        assert llm.supports_speculative
        caps = llm.speculative_capabilities
        assert caps.get("provider") == "dflash"
        outputs = llm.generate_speculative_detailed(
            [PROMPT], SamplingParams(temperature=0.0, max_tokens=16)
        )
        assert len(outputs) == 1
        assert outputs[0].generated_token_ids[0] == 13796
        assert "Paris" in outputs[0].text
    finally:
        llm.close()
