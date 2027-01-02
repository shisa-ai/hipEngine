"""Public Hy4 path on the pinned Nace artifact; opt in with HIPENGINE_HY4_MODEL.

The generator selects the device-resident session inside the dense attention range and the
host session beyond it, so both routes are checked through ``LLM``.
"""
from __future__ import annotations

from collections import Counter
import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from hipengine.generation import hy4_gguf
from hipengine.kernels import launch_census
from hipengine.kernels.backends import selected_device_arches
from hipengine.loading.gguf import scan_gguf
from hipengine.loading.hy4_engram import ENGRAM_TABLE
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights


@pytest.fixture
def hy4_model(monkeypatch):
    path = os.environ.get("HIPENGINE_HY4_MODEL")
    if not path:
        pytest.skip("set HIPENGINE_HY4_MODEL to the first Nace Hy4 Q4_K_M shard")
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    if "gfx1151" not in selected_device_arches():
        pytest.skip("this Hy4 route requires a gfx1151 HIP device")
    info = scan_gguf(Path(path))
    table = info.tensor(ENGRAM_TABLE)
    file_id = info.path.stat()
    pread = os.pread
    offsets = []

    def observe(fd, size, offset):
        if table.data_offset <= offset < table.data_offset + table.nbytes:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) == (file_id.st_dev, file_id.st_ino):
                assert size == 54
                assert (offset - table.data_offset) % size == 0
                offsets.append(offset)
        return pread(fd, size, offset)

    monkeypatch.setattr(os, "pread", observe)
    return path, offsets


def _host_session(self, needed, prompt_length):
    return Hy4Session(self.model.config, self.weights, self.engram, needed, prompt_length=prompt_length)


def _head_projection_names(cfg):
    return [f'blk.{layer}.attn_{role}_b.weight' for layer in range(cfg.layers) for role in ('k', 'v')]


def _capital_of_france(llm):
    """Raw prompt and two greedy steps from llama.cpp PR #32517 at b7c3f5da."""
    prompt = "The capital of France is"
    assert llm.tokenize(prompt) == (802, 8778, 299, 12749, 341)
    (out,) = llm.generate_detailed(prompt, SamplingParams(max_tokens=2, temperature=0))
    return prompt, out


def _four_token_prefix(llm, prompt):
    # Use the same prompt prefix at a complete four-token width. The
    # launch census observes the default leaf, not a substituted dispatcher.
    (short,) = llm.generate_detailed([list(llm.tokenize(prompt)[:4])], SamplingParams(max_tokens=2, temperature=0))
    return short


@pytest.mark.parametrize('profile', ['strict', 'fast', None])
def test_hy4_forcing_tracks_public_generation(hy4_model, profile, monkeypatch):
    from contextlib import closing
    from scripts.quality_gate import teacher_force

    path, _ = hy4_model
    monkeypatch.delenv('HIPENGINE_EXECUTION_PROFILE', raising=False)
    with closing(LLM(path, backend='hip_gfx1151', max_sequence_length=131072 + 8,
                     execution_profile=profile, max_active_requests=1)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        assert gen.execution_profile == (profile or 'production')
        assert not gen.execution_profile_fell_back_to_strict
        if profile is None:
            assert gen.weights._dense_panel_planes == gen.weights._head_panel_planes == 1
            from hipengine.kernels.hip_gfx1151.attention.hy4_value import half_values, wmma_scores

            assert gen.weights._half_scores is wmma_scores
            assert gen.weights._value_product is half_values
            assert gen.weights._expert_super is not None
            assert gen.weights._decode_panel is not None
            assert gen.weights._decode_dot4
        runner = gen.runner
        params = SamplingParams(max_tokens=3, temperature=0, ignore_eos=True, seed=12345)
        ids = list(llm.tokenize('Test prefill and decode. ' * 160))
        assert len(ids) >= 513
        for length in (31, 33, 513):
            prompt = ids[:length]
            text, = llm.generate(prompt, params)
            out, = llm.generate_detailed(prompt, params)
            assert out.finish_details.sampler_mode == 'greedy_fast' and out.text == text
            expected = list(out.generated_token_ids)
            first = teacher_force(runner, prompt, expected)
            assert first.finite and first.argmax == expected
            session = runner._session
            assert isinstance(session, hy4_gguf.Hy4DeviceSession)
            assert session.position == session.capacity == length + len(expected) - 1
            runner.prefill_for_scoring(ids[4:11], steps=1)
            assert session._closed
            runner.reset()  # abandon the shorter request before its first decode
            second = teacher_force(runner, prompt, expected)
            assert second.row_sha256 == first.row_sha256
        # A short prompt can reserve everything that the device holds. Only what is longer runs on the host.
        bound = hy4_gguf.sparse_limit(gen.model.config)
        runner.prefill_for_scoring(ids[:7], steps=min(bound, gen.max_sequence_length) - 7)
        assert isinstance(runner._session, hy4_gguf.Hy4DeviceSession)
        if bound < gen.max_sequence_length:
            runner.prefill_for_scoring(ids[:7], steps=bound - 6)
            assert isinstance(runner._session, Hy4Session)
    assert runner._session is None


def test_hy4_device_session_public_route(hy4_model, monkeypatch):
    """The default route keeps activations on the device and still reads Engram row by row."""
    path, offsets = hy4_model
    built = []
    real = hy4_gguf.Hy4DeviceSession

    def counting(*args, **kwargs):
        session = real(*args, **kwargs)
        built.append(session)
        return session

    head_launches = Counter()
    record_launch = launch_census.record_launch

    def check_launch(quant, symbol, rows, in_features, out_features, num_experts=1):
        if symbol in ('hipengine_gguf_q8_0_head_pairrows_f32', 'hipengine_gguf_q8_0_head_fourrows_f32'):
            head_launches[(symbol, rows // num_experts)] += 1
        return record_launch(quant, symbol, rows, in_features, out_features, num_experts)

    monkeypatch.setattr(hy4_gguf, 'Hy4DeviceSession', counting)
    monkeypatch.setattr(launch_census, 'record_launch', check_launch)
    llm = LLM(path, backend="hip_gfx1151", max_sequence_length=256)
    try:
        prompt, out = _capital_of_france(llm)
        assert out.generated_token_ids == (5586, 23990)
        assert out.finish_details.sampler_mode == "greedy_fast"
        assert 0 < len(offsets) <= 6 * 4 * 16
        assert len(built) == 1 and built[0]._closed
        expected_heads = _head_projection_names(llm._get_text_generator().model.config)
        # The five-token prompt and single-token decode are not four-token tiles.
        assert head_launches == {('hipengine_gguf_q8_0_head_pairrows_f32', 5): len(expected_heads),
                                 ('hipengine_gguf_q8_0_head_pairrows_f32', 1): len(expected_heads)}
        head_launches.clear()
        short = _four_token_prefix(llm, prompt)
        assert short.finish_details.sampler_mode == "greedy_fast"
        assert head_launches == {('hipengine_gguf_q8_0_head_fourrows_f32', 4): len(expected_heads),
                                 ('hipengine_gguf_q8_0_head_pairrows_f32', 1): len(expected_heads)}
        assert len(built) == 2 and built[1]._closed
    finally:
        llm.close()


def test_hy4_host_session_dispatch_contract(hy4_model, monkeypatch):
    """The host session's projection schedule, reached for requests beyond the dense range."""
    path, offsets = hy4_model
    monkeypatch.setattr(hy4_gguf.Hy4GGUFGenerator, "_make_session", _host_session)
    group, linear = Hy4Weights.dense_group, Hy4Weights.linear
    project = Hy4Weights._project_router_tiles
    original_heads = Hy4Weights.project_heads
    original_stage = Hy4Weights._stage_expert_routes
    staged_route_widths = []
    in_group = False
    dispatched = set()
    routed_input_groups = []
    router_shapes = []
    head_shapes = []
    head_launches = Counter()
    record_launch = launch_census.record_launch

    def check_launch(quant, symbol, rows, in_features, out_features, num_experts=1):
        if symbol in ('hipengine_gguf_q8_0_head_pairrows_f32', 'hipengine_gguf_q8_0_head_fourrows_f32'):
            head_launches[(symbol, rows // num_experts)] += 1
        return record_launch(quant, symbol, rows, in_features, out_features, num_experts)

    def check_heads(self, name, x):
        out = original_heads(self, name, x)
        head_shapes.append((name, x.shape[0]))
        return out

    def check_router(self, matrix, x):
        router_shapes.append(x.shape)
        return project(self, matrix, x)

    def check_group(self, names, x):
        nonlocal in_group
        in_group = True
        try:
            result = group(self, names, x)
        finally:
            in_group = False
        dispatched.add((len(names), x.ndim))
        if names[0].endswith('.ffn_routed_down.weight'):
            routed_input_groups.append((names, x.ndim))
        return result

    def check_linear(self, name, x, indices=None):
        assert not in_group, 'the grouped projection unexpectedly fell back'
        assert not name.endswith(('.attn_k_b.weight', '.attn_v_b.weight')), 'explicit head indexing was used'
        return linear(self, name, x, indices)

    def check_stage(self, codec, n, ids):
        staged_route_widths.append(ids.ndim)
        return original_stage(self, codec, n, ids)

    monkeypatch.setattr(launch_census, 'record_launch', check_launch)
    monkeypatch.setattr(Hy4Weights, '_stage_expert_routes', check_stage)
    monkeypatch.setattr(Hy4Weights, 'dense_group', check_group)
    monkeypatch.setattr(Hy4Weights, 'linear', check_linear)
    monkeypatch.setattr(Hy4Weights, 'project_heads', check_heads)
    monkeypatch.setattr(Hy4Weights, '_project_router_tiles', check_router)
    llm = LLM(path, backend="hip_gfx1151", max_sequence_length=256)
    try:
        prompt, out = _capital_of_france(llm)
        assert out.generated_token_ids == (5586, 23990)
        assert out.finish_details.sampler_mode == "greedy_fast"
        assert 0 < len(offsets) <= 6 * 4 * 16
        assert dispatched == {(2, 1), (2, 2), (3, 1), (3, 2)}
        generator = llm._get_text_generator()
        cfg = generator.model.config
        routed_names = [tuple(f'blk.{layer}.{name}.weight' for name in
                              ('ffn_routed_down', 'ffn_gate_shexp', 'ffn_up_shexp'))
                        for layer in range(cfg.dense_layers, cfg.layers)]
        assert routed_input_groups == [(names, 1) for names in routed_names]
        # Prefill stages twice per routed layer; decode stages once.
        assert staged_route_widths == [2] * (2 * len(routed_names)) + [1] * len(routed_names)
        expected = [(5, cfg.hidden)] * (cfg.layers - cfg.dense_layers)
        assert router_shapes == (expected if generator.weights._threaded_router else [])
        expected_heads = _head_projection_names(cfg)
        assert head_shapes == [(name, width) for width in (5, 1) for name in expected_heads]
        assert head_launches == {('hipengine_gguf_q8_0_head_pairrows_f32', width): len(expected_heads)
                                 for width in (5, 1)}

        head_launches.clear()
        short = _four_token_prefix(llm, prompt)
        assert short.finish_details.sampler_mode == 'greedy_fast'
        assert head_launches == {('hipengine_gguf_q8_0_head_fourrows_f32', 4): len(expected_heads),
                                 ('hipengine_gguf_q8_0_head_pairrows_f32', 1): len(expected_heads)}
    finally:
        llm.close()


def test_hy4_device_crosses_sparse_boundary(hy4_model, monkeypatch):
    from contextlib import closing
    from hipengine.runtime import hy4_device

    path, _ = hy4_model
    calls = []
    history = hy4_device.hy4_sparse_history

    def traced(*args, **kwargs):
        calls.append(args[-2:])
        return history(*args, **kwargs)

    monkeypatch.setattr(hy4_device, 'hy4_sparse_history', traced)
    with closing(LLM(path, backend='hip_gfx1151', max_sequence_length=2304, max_active_requests=1)) as llm:
        sentence = ('A lantern lit the path from the river to the old stone bridge. '
                    'The wind carried the sound of water through the pines.\n')
        ids = llm.tokenize(sentence * 110)[:2061]
        runner = llm._get_text_generator().runner
        x = runner.prefill_for_scoring(ids[:2048], steps=3).logits
        assert not calls and np.isfinite(x).all() and x.argmax() == 269
        for pos, expected in [(2048, 279), (2049, 1765)]:
            x = runner.step(ids[pos]).logits
            assert np.isfinite(x).all() and x.argmax() == expected
            assert calls.count((pos, 1)) == 12
        session = runner._session
        runner.reset()
        assert session._closed and runner._session is None
        params = SamplingParams(max_tokens=3, temperature=0, ignore_eos=True)
        text, = llm.generate(ids, params)
        assert calls.count((2048, 13)) == 12 and calls.count((2061, 1)) == 12
        assert llm.generate(ids, params) == [text]


def test_hy4_nace_crosses_sliding_and_sparse_boundaries(hy4_model, monkeypatch):
    # Keep exercising the independent host implementation alongside the device route.
    monkeypatch.setattr(hy4_gguf.Hy4GGUFGenerator, '_make_session', _host_session)
    path, offsets = hy4_model
    # Both width-1 and width-512 llama.cpp agree at these teacher positions.
    checkpoints = {511: 491, 512: 32, 513: 48160, 2047: 269, 2048: 279, 2049: 1765}
    observed = {}
    wrapped = set()
    sparse = set()
    step, prefill = Hy4Session.step, Hy4Session.prefill_chunk
    attention, attention_chunk = Hy4Session._attention, Hy4Session._attention_chunk
    indexer, select = Hy4Session._update_indexer, Hy4Session._indexer_select
    bulk_widths = []

    def record(pos, out):
        if pos in checkpoints:
            assert np.isfinite(out).all()
            observed[pos] = int(out.argmax())

    def check_step(self, token, *, logits=True):
        pos = self.position
        out = step(self, token, logits=logits or pos in checkpoints)
        record(pos, out)
        return out if logits else None

    def check_prefill(self, tokens, *, logits=True, check=None):
        start = self.position
        end = start + len(tokens)
        cuts = sorted({pos + 1 for pos in checkpoints if start <= pos < end} | {end})
        bulk_widths.append(len(tokens))
        for stop in cuts:
            pos = self.position
            out = prefill(self, tokens[pos - start:stop - start],
                          logits=stop - 1 in checkpoints or (stop == end and logits), check=check)
            record(stop - 1, out)
        return out if logits else None

    def check_window(self, layer, rows):
        if self.cfg.sliding[layer] and self.position + rows > self.cfg.window:
            assert len(self.keys[layer]) == self.cfg.window
            wrapped.add(layer)

    def check_attention(self, layer, x):
        check_window(self, layer, 1)
        return attention(self, layer, x)

    def check_attention_chunk(self, layer, x):
        check_window(self, layer, len(x))
        return attention_chunk(self, layer, x)

    def check_indices(self, layer, pos, active):
        if not isinstance(active, slice):
            assert len(active) <= self.cfg.index_top_k
            assert np.unique(active).size == active.size
            assert active.min() >= 0 and active.max() == pos
            sparse.add(layer)
        return active

    def check_indexer(self, layer, x, qr, pos, base):
        return check_indices(self, layer, pos, indexer(self, layer, x, qr, pos, base))

    def check_select(self, layer, pos, base, *operands):
        return check_indices(self, layer, pos, select(self, layer, pos, base, *operands))

    monkeypatch.setattr(Hy4Session, "step", check_step)
    monkeypatch.setattr(Hy4Session, "prefill_chunk", check_prefill)
    monkeypatch.setattr(Hy4Session, "_attention", check_attention)
    monkeypatch.setattr(Hy4Session, "_attention_chunk", check_attention_chunk)
    monkeypatch.setattr(Hy4Session, "_update_indexer", check_indexer)
    monkeypatch.setattr(Hy4Session, "_indexer_select", check_select)
    llm = LLM(path, backend="hip_gfx1151", max_sequence_length=2304)
    try:
        sentence = ("A lantern lit the path from the river to the old stone bridge. "
                    "The wind carried the sound of water through the pines.\n")
        suffix = llm.tokenize("\nThe capital city of Japan is")
        prefix = llm.tokenize(sentence * 110)
        ids = (*prefix[:2061 - len(suffix)], *suffix)
        assert len(ids) == 2061
        (out,) = llm.generate_detailed([ids], SamplingParams(max_tokens=3, temperature=0))
        assert observed == checkpoints
        assert len(wrapped) == 30 and len(sparse) == 12
        assert out.prompt_tokens == len(ids)
        assert len(out.generated_token_ids) == 3
        assert out.finish_details.sampler_mode == "greedy_fast"
        assert sum(bulk_widths) == len(ids) and max(bulk_widths) > 1
        # Chunked lookups may deduplicate rows, but must cover the same offsets
        # as serial execution, including the transition into decode.
        g = llm._get_text_generator()
        layout = g.model.config.engram
        sequence = (*ids, *out.generated_token_ids[:-1])
        base = g.engram.tensor.data_offset
        expected = set()
        for layer in layout.layers:
            rows, valid = layout.hash_rows(layer, sequence)
            expected.update(base + 54 * int(row) for row in np.unique(rows[valid]))
        assert set(offsets) == expected
        assert len(expected) <= len(offsets) <= len(sequence) * layout.columns * len(layout.layers)
    finally:
        llm.close()
