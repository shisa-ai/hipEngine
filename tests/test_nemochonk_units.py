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
from hipengine.quant.mxfp import decode_mxfp4_expert, decode_mxfp8_expert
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
        assert not group.admitted
        assert group.reason == "nemochonk_mtp_group_above_one_row"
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


__all__ = []
