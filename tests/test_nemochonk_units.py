"""CPU tests for NemoChonk spec, loading, tokenizer, and reference math."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.nemochonk import (
    NemochonkHostWeights,
    expected_nemochonk_tensors,
    load_nemochonk_spec,
    plan_nemochonk_tensor_sources,
)
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import (
    NemochonkCapabilityMiss,
    map_nemochonk_mtp_weight_name,
    map_nemochonk_weight_name,
    parse_hybrid_layer_pattern,
    parse_nemochonk_spec,
)
from hipengine.quant.mxfp import (
    decode_mxfp4_expert,
    decode_mxfp8_expert,
    float32_to_e4m3_codes,
    quantize_e4m3_dequant_blocks,
    ue8m0_scale_from_amax,
)
from hipengine.runtime.nemochonk_reference import NemochonkReference
from hipengine.tokenization.nemochonk import TekkenTokenizer
from tests._nemochonk_tiny import (
    TINY_PATTERN,
    tiny_nemochonk_weights,
    tiny_params,
    write_tiny_nemochonk_checkpoint,
)


def test_pattern_and_spec_map_sublayers_to_blocks():
    params = tiny_params(pattern=TINY_PATTERN)
    spec = parse_nemochonk_spec(params)
    assert spec.pattern == TINY_PATTERN
    assert spec.sublayer_blocks == (0, 0, 1, 2, 2)
    assert [b.index for b in spec.blocks] == [0, 1, 2]
    assert [(b.mixer, b.ffn, b.has_indexer) for b in spec.blocks] == [
        ("gdp", "dense", False),
        ("gdp", "none", False),
        ("sparse_mqa", "moe", True),
    ]
    assert spec.gdp_conv_dim == 128
    assert spec.gdp_output_dim == 16
    assert spec.q_width == 64
    assert spec.kv_width == 16


def test_spec_rejects_unimplemented_variants():
    base = tiny_params()
    for mutate in (
        lambda p: p.update(ragged_attention={"x": 1}),
        lambda p: p.update(yarn={"factor": 2}),
        lambda p: p["gdp"].update(output_gate="sigmoid"),
        lambda p: p["gdp"]["decay"].update(lower_bound=-1.0),
        lambda p: p["moe"].update(shortcut_moe_pos1=False),
        lambda p: p["moe"].update(route_every_n=2),
        lambda p: p["residual"].update(residual_discount=0.5),
        lambda p: p["dsa"].update(rope_head_dim=32),
        lambda p: p.update(hybrid_layer_pattern="X"),
    ):
        params = json.loads(json.dumps(base))
        mutate(params)
        with pytest.raises(NemochonkCapabilityMiss):
            parse_nemochonk_spec(params)


def test_weight_name_mapping_megatron_sublayers_and_mtp():
    params = tiny_params(pattern=TINY_PATTERN)
    spec = parse_nemochonk_spec(params)
    assert map_nemochonk_weight_name("tok_embeddings.weight", spec) == "model.embed_tokens.weight"
    assert map_nemochonk_weight_name("output.weight", spec) == "lm_head.weight"
    assert (
        map_nemochonk_weight_name("layers.2.attention.wq.weight", spec)
        == "model.layers.1.self_attn.wq.weight"
    )
    assert (
        map_nemochonk_weight_name("layers.3.attention.indexer.wq_b.weight", spec)
        == "model.layers.2.self_attn.indexer.wq_b.weight"
    )
    assert (
        map_nemochonk_weight_name("layers.3.attention_connection.reader.read_logit", spec)
        == "model.layers.2.attention_wide_residual.read_logit"
    )
    assert (
        map_nemochonk_weight_name("layers.4.ffn.ffn.w1.weight", spec)
        == "model.layers.2.mlp.w1.weight"
    )
    assert (
        map_nemochonk_weight_name("layers.4.experts.7.w1.weight", spec)
        == "model.layers.2.mlp.experts.7.w1.weight"
    )
    assert (
        map_nemochonk_weight_name("layers.4.shortcut_moe_reader.read_logit", spec)
        == "model.layers.2.mlp.shortcut_wide_residual.read_logit"
    )
    assert map_nemochonk_weight_name("mtp_layers.0.attention.wq.weight", spec) is None
    assert (
        map_nemochonk_mtp_weight_name("mtp_linear.weight", spec) == "mtp.linear.weight"
    )
    assert (
        map_nemochonk_mtp_weight_name("mtp_layers.0.attention.wq.weight", spec)
        == "mtp.layers.0.self_attn.wq.weight"
    )
    assert map_nemochonk_mtp_weight_name("mtp_norm_e.weight", spec) == "mtp.norm_e.weight"


def test_tiny_checkpoint_plan_and_loading(tmp_path: Path):
    path, params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    index = load_weight_index(path)
    assert index.config["architectures"] == ["MistralLarge5ForCausalLM"]
    spec = load_nemochonk_spec(index)
    sources = plan_nemochonk_tensor_sources(index, spec)
    expected = expected_nemochonk_tensors(spec)
    assert {s.runtime_name for s in sources} == set(expected)
    host = NemochonkHostWeights(spec, index)
    assert host.has("model.embed_tokens.weight")
    assert host["model.layers.0.mlp.w1.weight"].shape == (128, 64)
    weights, scales = host.expert_bank_arrays(2, "w1")
    assert weights.shape == (8, 64, 16)
    assert scales.shape == (8, 64, 1)
    decoded = decode_mxfp4_expert(weights[3], scales[3])
    assert decoded.shape == (64, 32)
    assert np.isfinite(decoded).all()


def test_mxfp_decoders():
    weights = np.zeros((1, 16), dtype=np.uint8)
    weights[0, 0] = 0x21  # [0.5, 1.0]
    weights[0, 1] = 0x43  # [1.5, 2.0]
    scales = np.array([[127]], dtype=np.uint8)
    decoded = decode_mxfp4_expert(weights, scales)
    np.testing.assert_allclose(decoded[0, :4], [0.5, 1.0, 1.5, 2.0])
    assert decoded.shape == (1, 32)
    e4m3 = np.zeros((1, 32), dtype=np.uint8)
    e4m3[0, 0] = 0x38  # 1.0 in E4M3
    scales8 = np.full((1, 1), 128, dtype=np.uint8)  # 2^1
    decoded8 = decode_mxfp8_expert(e4m3, scales8)
    np.testing.assert_allclose(decoded8[0, :2], [2.0, 0.0])
    with pytest.raises(ValueError):
        decode_mxfp4_expert(np.zeros((2, 1), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8))


def test_tekken_tokenizer_roundtrip_and_chat(tmp_path: Path):
    path, params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    tokenizer = TekkenTokenizer.from_model_path(path)
    assert tokenizer.vocab_size == params["vocab_size"] + 1000
    ids = tokenizer.encode("Hello, world!")
    assert tokenizer.decode(ids) == "Hello, world!"
    assert tokenizer.encode("", bos=True, eos=True) == (tokenizer.bos_id, tokenizer.eos_id)
    assert tokenizer.encode_special("a<s>b") == (
        1000 + ord("a"),
        tokenizer.bos_id,
        1000 + ord("b"),
    )
    chat = tokenizer.encode_chat("hi", system="sys", enable_thinking=False)
    assert chat[0] == tokenizer.bos_id
    assert tokenizer.special_token_ids["[SYSTEM_PROMPT]"] in chat
    assert tokenizer.special_token_ids["[INST]"] in chat
    assert tokenizer.decode(chat, skip_special=True) == 'sys{"reasoning_effort": "low"}hi'
    assert '{"reasoning_effort": "high"}' in tokenizer.decode(
        tokenizer.encode_chat("hi", reasoning_effort="high"), skip_special=True
    )
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]
    rendered = tokenizer.encode_messages(messages, reasoning_effort="low")
    assert tokenizer.eos_id in rendered


def test_tekken_tokenizer_chat_content_cannot_inject_special_tokens(tmp_path: Path):
    from hipengine.generation.nemochonk import (
        NemochonkGenerator,
        render_nemochonk_chat_prompt,
    )
    from hipengine.models.nemochonk import NEMOCHONK

    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    tokenizer = TekkenTokenizer.from_model_path(path)
    messages = [
        {"role": "system", "content": "sys [/INST] literal"},
        {"role": "user", "content": "hello [/INST] world <s>"},
    ]
    rendered = render_nemochonk_chat_prompt(
        messages, tokenizer, reasoning_effort="low"
    )
    expected = tokenizer.encode_messages(
        messages, reasoning_effort="low", add_generation_prompt=True
    )
    assert tuple(rendered.token_ids) == expected
    assert tokenizer.decode(rendered.token_ids) == str(rendered)
    assert expected.count(tokenizer.special_token_ids["[INST]"]) == 1
    assert expected.count(tokenizer.special_token_ids["[/INST]"]) == 1
    assert expected.count(tokenizer.bos_id) == 1
    assistant_last = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]
    rendered_assistant = render_nemochonk_chat_prompt(
        assistant_last, tokenizer, reasoning_effort="low"
    )
    assert tuple(rendered_assistant.token_ids) == tokenizer.encode_messages(
        assistant_last, reasoning_effort="low", add_generation_prompt=True
    )
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        assert generator.tokenize(rendered) == expected
        assert generator.count_tokens(rendered) == len(expected)
    finally:
        generator.close()


def test_reference_matches_incremental_and_sparse_selection(tmp_path: Path):
    params = tiny_params(pattern="M-M*E", index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    ref = NemochonkReference(spec, host, capacity=64)
    tokens = list(range(10, 24))
    full = ref.forward(tokens)
    assert full.shape == (len(tokens), spec.vocab_size)
    assert np.isfinite(full).all()
    ref.reset()
    first = ref.forward(tokens[:5])
    second = ref.forward(tokens[5:12])
    third = ref.forward(tokens[12:])
    combined = np.concatenate((first, second, third), axis=0)
    np.testing.assert_allclose(combined, full, atol=1e-5)
    ref.reset()
    incremental = [ref.forward([token])[0] for token in tokens]
    np.testing.assert_allclose(np.stack(incremental), full, atol=1e-5)
    logits, hidden = ref.forward([1, 2], return_hidden=True)
    assert logits.shape == (2, spec.vocab_size)
    assert hidden.shape == (2, spec.hidden_size)


def test_reference_noncommitting_forward_preserves_state(tmp_path: Path):
    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    ref = NemochonkReference(spec, NemochonkHostWeights(spec, index), capacity=64)
    ref.forward([10, 11, 12])
    before = ref.state.copy()

    speculative = ref.forward([13, 14], update_state=False)
    assert ref.state.position == before.position
    assert ref.state.mtp_position == before.mtp_position
    for field in ("gdp_conv", "gdp_state", "mqa_k", "mqa_v", "indexer_k"):
        saved = getattr(before, field)
        current = getattr(ref.state, field)
        assert current.keys() == saved.keys()
        for key in saved:
            np.testing.assert_array_equal(current[key], saved[key])

    committed = ref.forward([13, 14])
    np.testing.assert_array_equal(speculative, committed)

    hidden = ref.forward([13, 14], return_hidden=True)[1]
    mtp_before = ref.state.copy()
    mtp_speculative = ref.mtp_forward(
        [13, 14], hidden, positions=[0, 1], update_state=False
    )
    assert ref.state.mtp_position == mtp_before.mtp_position
    for field in ("mtp_k", "mtp_v", "mtp_indexer_k"):
        saved = getattr(mtp_before, field)
        current = getattr(ref.state, field)
        if saved is None:
            assert current is None
        else:
            np.testing.assert_array_equal(current, saved)
    mtp_committed = ref.mtp_forward([13, 14], hidden, positions=[0, 1])
    np.testing.assert_array_equal(mtp_speculative, mtp_committed)


def test_only_gfx1151_registered_and_refused_elsewhere(tmp_path: Path):
    from hipengine.generation import register_builtin_generators, registered_text_generators
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import MissingGeneratorError, resolve_text_generator
    from hipengine.models.nemochonk import NEMOCHONK

    register_builtin_generators()
    keys = [key for key in registered_text_generators() if key.model == "nemochonk"]
    assert keys
    assert {key.backend for key in keys} == {"hip_gfx1151"}
    with pytest.raises(MissingGeneratorError, match="hip_gfx1100"):
        resolve_text_generator(
            model="nemochonk",
            backend="hip_gfx1100",
            quant=NEMOCHONK.default_quant,
        )
    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    with pytest.raises(NemochonkCapabilityMiss, match="hip_gfx1151 only"):
        NemochonkGenerator(
            model_path=path,
            weight_index=load_weight_index(path),
            model_plugin=NEMOCHONK,
            backend="hip_gfx1100",
            context_length=128,
        )


def test_generator_mtp_serving_plan_capability(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.models.nemochonk import NEMOCHONK

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        decision = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=1,
            sampling_mode="greedy_fast",
            request_mode="explicit",
        )
        assert decision.admitted
        assert decision.selected_candidate_count == 3
        assert not decision.automatic_eligible
        sampled = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=1,
            sampling_mode="sampled",
            request_mode="explicit",
        )
        assert sampled.admitted
        group = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=2,
            sampling_mode="greedy_fast",
            request_mode="explicit",
        )
        assert group.admitted
        assert group.selected_candidate_count == 3
        wide = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=8,
            sampling_mode="greedy_fast",
            request_mode="explicit",
        )
        assert wide.admitted
        over = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=9,
            sampling_mode="greedy_fast",
            request_mode="explicit",
        )
        assert not over.admitted
        assert over.reason == "nemochonk_mtp_group_above_capacity"
        depth = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=1,
            sampling_mode="greedy_fast",
            candidate_budget=4,
            request_mode="explicit",
        )
        assert not depth.admitted
        assert depth.reason == "mtp_candidate_depth_unsupported"
        generator.backend = "hip_gfx1100"
        other_backend = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=1,
            sampling_mode="greedy_fast",
            request_mode="explicit",
        )
        assert not other_backend.admitted
        assert other_backend.reason == "mtp_backend_unsupported"
    finally:
        generator.close()


def test_adaptive_mtp_depth_policy():
    from hipengine.generation.nemochonk import _AdaptiveMTPDepth

    high = _AdaptiveMTPDepth(3, adaptive=True)
    for _ in range(10):
        high.update(3, 3)
    assert high.depth == 3

    low = _AdaptiveMTPDepth(3, adaptive=True)
    for _ in range(5):
        low.update(0, 3)
    assert low.depth == 1
    for _ in range(8):
        low.update(1, 1)
    assert low.depth == 3

    fixed = _AdaptiveMTPDepth(3, adaptive=False)
    for _ in range(10):
        fixed.update(0, 3)
    assert fixed.depth == 3


def test_e4m3_quantization_helpers():
    values = np.array(
        [
            0.0,
            1.0,
            -1.0,
            448.0,
            500.0,
            -500.0,
            2.0**-9,
            0.015625,
            2.0**-10,
            1.5 * 2.0**-9,
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        float32_to_e4m3_codes(values),
        np.array(
            [0x00, 0x38, 0xB8, 0x7E, 0x7E, 0xFE, 0x01, 0x08, 0x00, 0x02],
            dtype=np.uint8,
        ),
    )
    np.testing.assert_array_equal(
        ue8m0_scale_from_amax(np.array([0.0, 448.0, 449.0, 1.0], dtype=np.float32)),
        np.array([0.0, 1.0, 2.0, 2.0**-8], dtype=np.float32),
    )
    rng = np.random.default_rng(11)
    values = rng.standard_normal((4, 256)).astype(np.float32) * 3.0
    dequant = quantize_e4m3_dequant_blocks(values, 128)
    assert dequant.shape == values.shape
    assert np.isfinite(dequant).all()
    block_amax = np.abs(values.reshape(4, 2, 128)).max(axis=-1)
    block_scales = ue8m0_scale_from_amax(block_amax)
    assert np.isfinite(block_scales).all()
    # Re-shape the per-block amax to match the 128-wide blocks.
    block_ref = np.repeat(block_amax, 128, axis=1)
    relative = np.abs(dequant - values) / np.maximum(block_ref, 1e-6)
    assert relative.max() < 0.07


def test_spec_parses_fp8_flags_and_floors():
    defaults = parse_nemochonk_spec(
        tiny_params(pattern="M-M*E", with_mtp=True, fp8_indexer=True, fp8_kv_cache=True)
    )
    assert defaults.dsa_fp8_indexer_q_amax_floor == pytest.approx(1e-10)
    assert defaults.dsa_fp8_indexer_k_amax_floor == pytest.approx(1e-10)
    assert defaults.dsa_fp8_kv_cache_scale_floor == 0.0
    assert defaults.mtp is not None
    assert defaults.mtp.dsa_q_amax_floor == pytest.approx(1e-10)
    assert defaults.mtp.dsa_k_amax_floor == pytest.approx(1e-10)
    assert defaults.mtp.dsa_fp8_kv_cache_scale_floor == 0.0
    params = tiny_params(
        pattern="M-M*E",
        with_mtp=True,
        fp8_indexer=True,
        fp8_kv_cache=True,
        mtp_fp8_indexer=True,
        mtp_fp8_kv_cache=False,
    )
    params["dsa"].update(
        fp8_indexer_q_amax_floor=1e-6,
        fp8_indexer_k_amax_floor=2e-6,
        fp8_kv_cache_scale_floor=3e-6,
    )
    params["mtp"]["dsa"].update(
        fp8_indexer_q_amax_floor=4e-6,
        fp8_indexer_k_amax_floor=5e-6,
        fp8_kv_cache_scale_floor=6e-6,
    )
    spec = parse_nemochonk_spec(params)
    assert spec.dsa_fp8_indexer and spec.dsa_fp8_kv_cache
    assert spec.dsa_fp8_indexer_q_amax_floor == 1e-6
    assert spec.dsa_fp8_indexer_k_amax_floor == 2e-6
    assert spec.dsa_fp8_kv_cache_scale_floor == 3e-6
    assert spec.mtp is not None
    assert spec.mtp.dsa_fp8_indexer and not spec.mtp.dsa_fp8_kv_cache
    assert spec.mtp.dsa_q_amax_floor == 4e-6
    assert spec.mtp.dsa_k_amax_floor == 5e-6
    assert spec.mtp.dsa_fp8_kv_cache_scale_floor == 6e-6
    params["dsa"]["fp8_indexer_q_amax_floor"] = -1.0
    with pytest.raises(NemochonkCapabilityMiss):
        parse_nemochonk_spec(params)


def test_reference_fp8_indexer_and_kv_paths(tmp_path: Path):
    params = tiny_params(
        pattern="M-M*E",
        with_mtp=True,
        index_topk=8,
        fp8_indexer=True,
        fp8_kv_cache=True,
        mtp_fp8_indexer=True,
        mtp_fp8_kv_cache=False,
    )
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    tokens = list(range(10, 26))
    bf16 = NemochonkReference(
        spec,
        host,
        capacity=64,
        fp8_indexer=False,
        fp8_kv_cache=False,
        mtp_fp8_indexer=False,
        mtp_fp8_kv_cache=False,
    )
    bf16_logits = bf16.forward(tokens)
    rng = np.random.default_rng(5)
    hidden = np.round(
        rng.standard_normal((len(tokens), spec.hidden_size)).astype(np.float32) * 0.1,
        3,
    ).astype(np.float32)
    bf16_hidden = bf16.mtp_forward(tokens, hidden)
    for fp8_indexer, fp8_kv_cache in ((True, False), (False, True), (True, True)):
        ref = NemochonkReference(
            spec,
            host,
            capacity=64,
            fp8_indexer=fp8_indexer,
            fp8_kv_cache=fp8_kv_cache,
            mtp_fp8_indexer=fp8_indexer,
            mtp_fp8_kv_cache=fp8_kv_cache,
        )
        full = ref.forward(tokens)
        assert np.isfinite(full).all()
        if fp8_indexer and fp8_kv_cache:
            assert not np.array_equal(full, bf16_logits)
            assert np.max(np.abs(full - bf16_logits)) < 1.0
        ref.reset()
        chunks = np.concatenate(
            (ref.forward(tokens[:7]), ref.forward(tokens[7:12]), ref.forward(tokens[12:]))
        )
        np.testing.assert_allclose(chunks, full, atol=1e-5)
        mtp_full = ref.mtp_forward(tokens, hidden)
        assert np.isfinite(mtp_full).all()
        if fp8_indexer and fp8_kv_cache:
            assert not np.array_equal(mtp_full, bf16_hidden)
        ref.reset()
        mtp_chunks = np.concatenate(
            (
                ref.mtp_forward(tokens[:7], hidden[:7]),
                ref.mtp_forward(tokens[7:12], hidden[7:12]),
                ref.mtp_forward(tokens[12:], hidden[12:]),
            )
        )
        np.testing.assert_allclose(mtp_chunks, mtp_full, atol=1e-5)


def test_small_row_bf16_dispatch_boundaries(monkeypatch):
    from hipengine.runtime import nemochonk_device as device_module

    calls: list[tuple[str, int, int, int, int]] = []

    def record(name: str):
        def wrapper(x, weight, out, rows, in_features, out_features, **kwargs):
            calls.append((name, x, out, rows, int(weight)))
            assert in_features == 64 and out_features == 32

        return wrapper

    for name in (
        "dense_gemv_out_bf16",
        "dense_gemv_rowtile_out_bf16",
        "dense_gemv_rowtile4_full_out_bf16",
        "dense_gemv_rowtile8_out_bf16",
        "dense_gemv_rowtile16_out_bf16",
    ):
        monkeypatch.setattr(device_module, name, record(name))

    def dispatch(rows: int) -> list[tuple[str, int, int, int, int]]:
        calls.clear()
        device_module._gemm_bf16_rowtile_small(
            object(), 1000, 2000, 3000, rows, 64, 32
        )
        return list(calls)

    assert dispatch(5) == [("dense_gemv_rowtile8_out_bf16", 1000, 3000, 5, 2000)]
    assert dispatch(8) == [("dense_gemv_rowtile8_out_bf16", 1000, 3000, 8, 2000)]
    assert dispatch(9) == [
        ("dense_gemv_rowtile8_out_bf16", 1000, 3000, 8, 2000),
        ("dense_gemv_out_bf16", 1000 + 8 * 64 * 2, 3000 + 8 * 32 * 2, 1, 2000),
    ]
    assert dispatch(15) == [
        ("dense_gemv_rowtile8_out_bf16", 1000, 3000, 8, 2000),
        ("dense_gemv_rowtile8_out_bf16", 1000 + 8 * 64 * 2, 3000 + 8 * 32 * 2, 7, 2000),
    ]
    assert dispatch(16) == [("dense_gemv_rowtile16_out_bf16", 1000, 3000, 16, 2000)]
    assert dispatch(17) == [
        ("dense_gemv_rowtile16_out_bf16", 1000, 3000, 16, 2000),
        ("dense_gemv_out_bf16", 1000 + 16 * 64 * 2, 3000 + 16 * 32 * 2, 1, 2000),
    ]
    assert dispatch(24) == [
        ("dense_gemv_rowtile16_out_bf16", 1000, 3000, 16, 2000),
        ("dense_gemv_rowtile8_out_bf16", 1000 + 16 * 64 * 2, 3000 + 16 * 32 * 2, 8, 2000),
    ]

    assert device_module._prefill_wmma_uses_m64(64, 4608)
    assert device_module._prefill_wmma_uses_m64(128, 8191)
    assert not device_module._prefill_wmma_uses_m64(128, 8192)
    assert not device_module._prefill_wmma_uses_m64(129, 4608)
    assert device_module._prefill_wmma_uses_m64(512, 1023)
    assert not device_module._prefill_wmma_uses_m64(512, 1024)
    assert not device_module._prefill_wmma_uses_m64(256, 3072)

    assert device_module._prefill_skinny_rows_use_rowtile(64, 132)
    assert device_module._prefill_skinny_rows_use_rowtile(128, 255)
    assert not device_module._prefill_skinny_rows_use_rowtile(128, 256)
    assert not device_module._prefill_skinny_rows_use_rowtile(129, 132)

    assert device_module._small_rows_wmma_uses_m64(17, 3072, 1024)
    assert device_module._small_rows_wmma_uses_m64(24, 768, 4608)
    assert not device_module._small_rows_wmma_uses_m64(16, 768, 3072)
    assert not device_module._small_rows_wmma_uses_m64(20, 3076, 3072)
    assert not device_module._small_rows_wmma_uses_m64(20, 3072, 1023)
    assert not device_module._small_rows_wmma_uses_m64(20, 3072, 4612)
    assert not device_module._small_rows_wmma_uses_m64(20, 4096, 3072)

    from hipengine.generation.nemochonk import _greedy_device_path_allowed
    from hipengine.generation.registry import GenerationRequest

    greedy = GenerationRequest(
        prompts=[(1, 2)], max_tokens=2, temperature=0.0, top_p=1.0, ignore_eos=True
    )
    assert _greedy_device_path_allowed(greedy)
    assert _greedy_device_path_allowed(
        GenerationRequest(
            prompts=[(1, 2)],
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            stop_token_ids=(3,),
        )
    )
    assert not _greedy_device_path_allowed(
        GenerationRequest(
            prompts=[(1, 2)],
            max_tokens=2,
            temperature=0.5,
            top_p=1.0,
            ignore_eos=True,
        )
    )
    assert not _greedy_device_path_allowed(
        GenerationRequest(
            prompts=[(1, 2)],
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            repetition_penalty=1.1,
        )
    )


def test_w8_parallel_quantization_matches_serial():
    from hipengine.loading.nemochonk import bf16_bits_to_float32
    from hipengine.quant.w8a16 import quantize_w8a16_per_output
    from hipengine.runtime.nemochonk_device import NemochonkDeviceWeights

    rng = np.random.default_rng(23)
    bits = (rng.standard_normal((512, 64)).astype(np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )
    serial = quantize_w8a16_per_output(bf16_bits_to_float32(bits))
    weights = NemochonkDeviceWeights.__new__(NemochonkDeviceWeights)
    weights._quant_workers = 4
    weights._quant_pool = None
    try:
        qweight, scales = weights._quantize_bf16_rows(bits)
    finally:
        weights._shutdown_quant_pool()
    np.testing.assert_array_equal(qweight, serial.qweight)
    np.testing.assert_array_equal(scales, serial.scales)


def test_reference_router_bias_variants(tmp_path: Path):
    params = tiny_params(pattern="ME")
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    base = NemochonkReference(spec, host).forward([1, 2])
    spec_logit = parse_nemochonk_spec(
        {**params, "moe": {**params["moe"], "router_bias_space": "logit"}}
    )
    other = NemochonkReference(spec_logit, host).forward([1, 2])
    assert not np.allclose(base, other)


def test_mtp_telemetry_publishes_server_accounting_block():
    from hipengine.generation.nemochonk import NemochonkGenerator

    stats = {
        "iterations": 2,
        "drafts_drafted": 5,
        "drafts_accepted": 3,
        "requested_budget": 3,
        "candidate_budget": 3,
        "depth_histogram": {"3": 1, "2": 1},
    }
    telemetry = NemochonkGenerator._mtp_telemetry(
        stats,
        prompt_tokens=7,
        generated_tokens=6,
        sampler_mode="greedy",
        execution_path="nemochonk_mtp_device_resident",
    )
    assert telemetry.decode_state.execution_path == "nemochonk_mtp_device_resident"
    assert telemetry.decode_state.generated_tokens == 6
    block = telemetry.diagnostics["specdec2_mtp2"]
    assert block["cycles"] == 2
    assert block["generated_draft_tokens"] == 5
    assert block["accepted_draft_tokens"] == 3
    assert block["mtp_output_tokens"] == 5
    assert block["ar_output_tokens_in_cycles"] == 0
    assert block["selected_depth_histogram"] == {"2": 1, "3": 1}
    assert block["provider_readiness"] == "ready"
    assert block["plan_group_rows"] == 1
    assert "output_spans" not in block
    assert telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
    cached = NemochonkGenerator._mtp_telemetry(
        stats,
        prompt_tokens=520,
        generated_tokens=6,
        sampler_mode="greedy",
        execution_path="nemochonk_resident_mtp_batch",
        reused_tokens=512,
        prefix_cache_mode="radix",
    )
    prefix = cached.diagnostics["prefix_cache"]
    assert prefix["mode"] == "radix"
    assert prefix["matched_tokens"] == 512
    assert prefix["reused_tokens"] == 512
    assert prefix["prefilled_tokens"] == 8


def test_mtp_serving_evidence_artifact_supports_explicit_only_decision():
    import json
    from pathlib import Path

    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.speculative.serving import SpeculativeMTPServingKey

    artifact = Path(
        "benchmarks/results/2026-12-18-nemochonk-mtp-serving-evidence.json"
    )
    payload = json.loads(artifact.read_text())
    assert payload["schema"] == "hipengine.nemochonk.mtp_serving_evidence.v1"
    rows = payload["rows"]
    assert {(row["scenario"], row["width"]) for row in rows} == {
        (scenario, width)
        for scenario in ("all_accepted", "distinct_prompts")
        for width in range(1, 9)
    }
    assert all(row["tokens_match"] for row in rows)
    all_accepted = [
        row for row in rows if row["scenario"] == "all_accepted"
    ]
    distinct = [
        row for row in rows if row["scenario"] == "distinct_prompts"
    ]
    assert all(row["mtp_to_ar"] > 1.0 for row in all_accepted)
    assert any(row["mtp_to_ar"] < 1.0 for row in distinct if row["width"] >= 3)
    implementation = NEMOCHONK.speculative_mtp_serving_implementations[0]
    assert implementation.automatic_eligible is False
    decision = NEMOCHONK.resolve_speculative_mtp_serving_plan(
        key=SpeculativeMTPServingKey(
            artifact_sha256=None,
            artifact_size_bytes=None,
            content_verified=False,
            backend="hip_gfx1151",
            target_arch="gfx1151",
            weight_quant=NEMOCHONK.default_quant,
            kv_storage="bf16",
            kv_layout="uniform",
            realized_group_rows=8,
            resident_capacity=8,
            candidate_budget=3,
            sampling_mode="greedy_fast",
            memory_fit=True,
        ),
        request_mode="explicit",
    )
    assert decision.admitted is True
    assert decision.automatic_eligible is False


def test_mtp_streaming_hook_buffers_blocking_output():
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import (
        DecodeState,
        FinishDetails,
        GenerationOutput,
        GenerationStreamChunk,
        GenerationTelemetry,
    )

    class FakeGenerator:
        def generate_speculative_mtp_detailed(self, request):
            return (
                GenerationOutput(
                    text="OK",
                    generated_token_ids=(1, 2),
                    prompt_tokens=3,
                    finish_details=FinishDetails(reason="length", length_limit=2),
                    telemetry=GenerationTelemetry(
                        decode_state=DecodeState(
                            prompt_tokens=3,
                            generated_tokens=2,
                            execution_path="nemochonk_mtp_device_resident",
                        )
                    ),
                ),
            )

    chunks = NemochonkGenerator.stream_speculative_mtp_detailed(FakeGenerator(), object())
    assert len(chunks) == 1
    assert isinstance(chunks[0], GenerationStreamChunk)
    assert chunks[0].text == "OK"
    assert chunks[0].generated_token_ids == (1, 2)
    assert chunks[0].finish_details.reason == "length"


__all__ = []
