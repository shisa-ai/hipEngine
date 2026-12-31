"""CPU tests for NemoChonk spec, loading, tokenizer, and reference math."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest

from hipengine.kvcache.prompt_reuse import PromptReuse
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
    write_tiny_tekken,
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


def test_tekken_stream_keeps_only_complete_utf8_prefixes(tmp_path: Path):
    tokenizer = TekkenTokenizer.from_file(write_tiny_tekken(tmp_path, vocab_size=256))
    ids = tokenizer.encode("a日🙂�")
    expected = ["a", "a", "a", "a日", "a日", "a日", "a日", "a日🙂", "a日🙂", "a日🙂", "a日🙂�"]
    assert [tokenizer.decode(ids[:i], final=False) for i in range(1, len(ids) + 1)] == expected
    assert tokenizer.decode(ids[:3]) == "a�"
    assert tokenizer.decode((*ids[:3], tokenizer.bos_id), final=False) == "a�<s>"
    assert tokenizer.decode((*ids[:3], ids[0]), final=False) == "a�a"


def test_tekken_stream_decoder_adds_up_to_the_full_decode(tmp_path: Path):
    tokenizer = TekkenTokenizer.from_file(write_tiny_tekken(tmp_path, vocab_size=256))
    offset = tokenizer.num_special_tokens
    rng = np.random.default_rng(5)
    # Bytes that start, continue, break or cannot appear in UTF-8 sequences.
    alphabet = [offset + b for b in (0x41, 0x80, 0xA0, 0xBF, 0xC3, 0xE2, 0xED, 0xF0, 0xF4, 0xFF)]
    alphabet += [tokenizer.bos_id, tokenizer.eos_id]
    for _ in range(300):
        ids = [int(token) for token in rng.choice(alphabet, size=12)]
        stream, text = tokenizer.stream_decoder(), ""
        for count, token in enumerate(ids, 1):
            text += stream.push(token)
            assert text == tokenizer.decode(ids[:count], final=False)
        assert text + stream.finish() == tokenizer.decode(ids)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        stream.push(tokenizer.vocab_size)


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


def test_original_weights_registered_on_both_radeons(tmp_path: Path):
    from hipengine.generation import register_builtin_generators, registered_text_generators
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import MissingGeneratorError, resolve_text_generator
    from hipengine.models.nemochonk import NEMOCHONK

    register_builtin_generators()
    keys = [key for key in registered_text_generators() if key.model == "nemochonk"]
    assert keys
    assert {key.backend for key in keys if key.quant == NEMOCHONK.default_quant} == {
        "hip_gfx1151", "hip_gfx1100"
    }
    factory = resolve_text_generator(
        model="nemochonk", backend="hip_gfx1100", quant=NEMOCHONK.default_quant
    )
    with pytest.raises(MissingGeneratorError, match="hip_gfx1100"):
        resolve_text_generator(model="nemochonk", backend="hip_gfx1100", quant="unsupported")
    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    generator = factory(model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK)
    try:
        assert isinstance(generator, NemochonkGenerator)
        assert generator.backend == "hip_gfx1100"
    finally:
        generator.close()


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
        assert decision.automatic_eligible
        sampled = generator.resolve_speculative_mtp_serving_plan(
            realized_group_rows=1,
            sampling_mode="sampled",
            request_mode="explicit",
        )
        assert sampled.admitted
        assert sampled.selected_route == "speculative_mtp" and sampled.selected_candidate_count == 3
        from hipengine import SamplingParams
        from hipengine.generation.sampling import speculative_serving_sampling_mode

        for params in (SamplingParams(temperature=0, logprobs=True), SamplingParams(temperature=.7)):
            plan = generator.resolve_speculative_mtp_serving_plan(
                realized_group_rows=1, sampling_mode=speculative_serving_sampling_mode(params),
            )
            assert plan.admitted and not plan.automatic_eligible  # the mode can run on explicit requests
            assert plan.selected_route == "default" and plan.selected_candidate_count == 0
            assert not plan.static_eligibility.eligible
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
        assert other_backend.admitted
        assert other_backend.selected_candidate_count == 3
    finally:
        generator.close()


@pytest.mark.parametrize('cold, default, budget, expected', [
    (True, True, 3, 1), (True, False, 3, 3), (True, False, 2, 2),
    (False, True, 3, 3), (True, True, None, 1), (False, True, None, 3),
])
def test_mtp_depth_respects_explicit_budget_when_spilling(cold, default, budget, expected):
    from types import SimpleNamespace
    from hipengine.generation.nemochonk import _mtp_depth_controller

    generator = SimpleNamespace(
        _weights=SimpleNamespace(residency=SimpleNamespace(cold={7} if cold else set())),
        speculative_candidate_budget=budget,
        speculative_candidate_budget_is_default=default,
    )
    controller = _mtp_depth_controller(generator, SimpleNamespace(depth=3))
    assert controller.depth == expected
    assert controller.adaptive == (budget is None and not cold)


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

    # Three-cycle window: two bad cycles keep depth 3, the third drops to 1.
    quick = _AdaptiveMTPDepth(3, adaptive=True)
    quick.update(2, 3)
    quick.update(2, 3)
    assert quick.depth == 3
    quick.update(2, 3)
    assert quick.depth == 1
    for _ in range(3):
        quick.update(1, 1)
    assert quick.depth == 3

    # Width-aware thresholds: width 2 needs >0.75, width 4 needs perfect.
    width_two = _AdaptiveMTPDepth(3, adaptive=True)
    for _ in range(3):
        width_two.update(2, 3, width=2)
    assert width_two.depth == 1
    width_four = _AdaptiveMTPDepth(3, adaptive=True)
    for _ in range(3):
        width_four.update(3, 3, width=4)
    assert width_four.depth == 3
    for _ in range(3):
        width_four.update(2, 3, width=4)
    assert width_four.depth == 1
    # Once a wider resident batch drops to depth 1 it stays there.
    for _ in range(10):
        width_four.update(1, 1, width=4)
    assert width_four.depth == 1

    # Widths 4-7 fall back to AR only after two depth-1 cycles stay below 90%.
    fallback = _AdaptiveMTPDepth(3, adaptive=True)
    fallback.update(2, 3, width=5)
    assert fallback.depth == 1
    fallback.update(0, 1, width=5)
    assert not fallback.ar_fallback
    fallback.update(1, 1, width=5)
    assert fallback.ar_fallback
    # High acceptance, narrow batches and width 8 never trigger AR fallback.
    for width, accepted in ((5, 1), (3, 0), (8, 0)):
        stable = _AdaptiveMTPDepth(3, adaptive=True)
        stable.update(2, 3, width=width)
        assert stable.depth == 1
        for _ in range(4):
            stable.update(accepted, 1, width=width)
        assert not stable.ar_fallback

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

    assert device_module._prefill_narrow_uses_w32(64, 768)
    assert device_module._prefill_narrow_uses_w32(512, 512)
    assert not device_module._prefill_narrow_uses_w32(512, 768)
    assert not device_module._prefill_narrow_uses_w32(1024, 512)
    assert device_module._prefill_narrow_uses_w32(1024, 132)

    assert device_module._prefill_w8_eligible(512, 12288)
    assert device_module._prefill_w8_eligible(512, 1536)
    assert device_module._prefill_w8_eligible(1024, 768)
    assert not device_module._prefill_w8_eligible(512, 768)
    assert not device_module._prefill_w8_eligible(1024, 3072)
    assert not device_module._prefill_w8_eligible(512, 4608)

    assert not device_module._prefill_w8_uses_256x64(512, 1536)
    assert device_module._prefill_w8_uses_256x64(1024, 1536)
    assert device_module._prefill_w8_uses_256x64(512, 3072)
    assert not device_module._prefill_w8_uses_256x64(1024, 3072)
    assert not device_module._prefill_w8_uses_256x64(512, 12288)

    assert device_module._prefill_bf16_uses_256x64(256, 8192)
    assert device_module._prefill_bf16_uses_256x64(1024, 18432)
    assert not device_module._prefill_bf16_uses_256x64(255, 18432)
    assert not device_module._prefill_bf16_uses_256x64(1024, 8191)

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
        PromptReuse(1024).unread(range(7)),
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
    run = PromptReuse(1024).unread(range(520))
    run.start = 512
    cached = NemochonkGenerator._mtp_telemetry(
        stats,
        run,
        generated_tokens=6,
        sampler_mode="greedy",
        execution_path="nemochonk_resident_mtp_batch",
    )
    prefix = cached.diagnostics["prefix_cache"]
    assert prefix["mode"] == "radix"
    assert prefix["matched_tokens"] == 512
    assert prefix["reused_tokens"] == 512
    assert prefix["prefilled_tokens"] == 8


def test_mtp_serving_evidence_artifact_supports_the_automatic_decision():
    import json
    from pathlib import Path

    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.speculative.serving import SpeculativeMTPServingKey

    artifacts = (
        Path("benchmarks/results/2026-12-18-nemochonk-mtp-serving-evidence.json"),
        Path("benchmarks/results/2026-12-19-nemochonk-mtp-policy-evidence.json"),
    )
    for artifact in artifacts:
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
        assert any(
            row["mtp_to_ar"] < 1.0 for row in distinct if row["width"] >= 3
        )
    for arch, mode, automatic in (
        ("gfx1151", "greedy_fast", True), ("gfx1151", "sampled", False),
        ("gfx1151", "processed_argmax", False), ("gfx1100", "greedy_fast", False),
    ):
        decision = NEMOCHONK.resolve_speculative_mtp_serving_plan(
            key=SpeculativeMTPServingKey(
                artifact_sha256=None,
                artifact_size_bytes=None,
                content_verified=False,
                backend=f"hip_{arch}",
                target_arch=arch,
                weight_quant=NEMOCHONK.default_quant,
                kv_storage="bf16",
                kv_layout="uniform",
                realized_group_rows=8,
                resident_capacity=8,
                candidate_budget=3,
                sampling_mode=mode,
                memory_fit=True,
            ),
            request_mode="explicit",
        )
        assert decision.admitted is True
        assert decision.automatic_eligible is automatic


@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize("ternary,limit", [(False, 3), (True, 4)])
def test_only_automatic_drafts_have_a_slot_limit(automatic, ternary, limit):
    from types import SimpleNamespace

    from hipengine.generation.nemochonk import (
        NemochonkGenerator, NemochonkResidentModelRunner, NemochonkTernaryGenerator, _NemochonkResidentRow,
    )
    from hipengine.generation.registry import GenerationRequest

    request = GenerationRequest(
        prompts=("x",), max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=False, speculative_mtp_automatic=automatic)
    resident = object.__new__(NemochonkResidentModelRunner)
    resident._rows, resident.capacity, resident._mtp_runner = {}, 8, None
    resident._free_slots = list(range(resident.capacity))
    resident.generator = SimpleNamespace(
        spec=SimpleNamespace(mtp=SimpleNamespace(depth=3)), _lock=contextlib.nullcontext(),
        _validate_request=lambda request, *, speculative: None, _ensure_mtp_runner=lambda *, state_slots: object(),
        speculative_candidate_budget=3,
        _automatic_draft_slots=(NemochonkTernaryGenerator if ternary else NemochonkGenerator)._automatic_draft_slots,
    )
    for request_id in range(resident.capacity):
        resident._rows[request_id] = _NemochonkResidentRow(
            request_id=request_id, request=request, prompt_ids=(1,), row_index=0, sampling=None, grammar=None)
        resident._rows[request_id].slot = resident._free_slots.pop(0)
        resident.register_speculative_request(request_id, 3)
        expected = 0 if automatic and request_id >= limit else 3
        assert resident.speculative_live_candidate_count(request_id, 3) == expected
    assert all(row.candidate_budget == 3 for row in resident._rows.values())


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


def test_tekken_tokenizer_tool_chat_and_special_markers(tmp_path: Path):
    tekken = write_tiny_tekken(tmp_path, vocab_size=256)
    tokenizer = TekkenTokenizer.from_file(tekken)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a key",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string", "enum": ["A", "B"]}},
                    "required": ["key"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Look up A [TOOL_CALLS] literal"},
        {
            "role": "assistant",
            "reasoning_content": "think",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "lookup", "arguments": '{"key": "A"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "found"},
    ]
    ids = tokenizer.encode_messages(
        messages,
        tools=tools,
        reasoning_effort="low",
        add_generation_prompt=False,
    )
    assert ids[0] == tokenizer.bos_id
    assert ids.count(tokenizer.special_token_ids["[AVAILABLE_TOOLS]"]) == 1
    assert ids.count(tokenizer.special_token_ids["[TOOL_CALLS]"]) == 1
    assert ids.count(tokenizer.special_token_ids["[ARGS]"]) == 1
    assert ids.count(tokenizer.special_token_ids["[TOOL_RESULTS]"]) == 1
    assert ids.count(tokenizer.special_token_ids["[THINK]"]) == 1
    assert ids.count(tokenizer.special_token_ids["[/THINK]"]) == 1
    assert tokenizer.decode(ids, skip_special=True).count("[TOOL_CALLS]") == 1
    decoded = tokenizer.decode(ids, skip_special=False)
    assert '"name": "lookup"' in decoded
    assert '[TOOL_CALLS]lookup[ARGS]{"key": "A"}' in decoded
    assert "[TOOL_RESULTS]found[/TOOL_RESULTS]" in decoded
    with pytest.raises(ValueError, match="valid JSON"):
        tokenizer.encode_messages(
            [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "lookup", "arguments": "not json"}}
                    ],
                },
            ],
            tools=tools,
            reasoning_effort="low",
        )


def test_mistral_tool_parser_roundtrip_and_errors():
    from hipengine.chat.nemochonk import MistralV15ToolParser

    parser = MistralV15ToolParser()
    parsed = parser.parse(
        '[THINK]need a tool[/THINK][TOOL_CALLS]lookup[ARGS]{"key": "A"}'
        '[TOOL_CALLS]lookup[ARGS]{"key": "B"}</s>'
    )
    assert parsed.content == "<think>need a tool</think>"
    assert [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls] == [
        ("lookup", {"key": "A"}),
        ("lookup", {"key": "B"}),
    ]
    assert parsed.invalid_blocks == ()
    plain = parser.parse("[THINK]reason[/THINK]answer</s>")
    assert plain.content == "<think>reason</think>answer"
    assert plain.tool_calls == ()
    malformed = parser.parse(
        '[THINK]x[/THINK][TOOL_CALLS]lookup[ARGS]{"key": bad}'
    )
    assert malformed.tool_calls == ()
    assert malformed.invalid_blocks
    assert "[TOOL_CALLS]" in malformed.content
    trailing = parser.parse('[TOOL_CALLS]lookup[ARGS]{"key":"A"} extra')
    assert trailing.tool_calls == ()
    assert trailing.invalid_blocks


def _mistral_tool_spec(mode="required", *, parallel=True, thinking=True):
    spec = {
        "format": "mistral_v15_tools",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string", "enum": ["A", "B"]}
                        },
                        "required": ["key"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "mode": mode,
        "parallel": parallel,
        "special_token_ids": {
            "tool_calls": 9,
            "args": 32,
            "think_open": 34,
            "think_close": 35,
        },
    }
    if thinking:
        spec["thinking_markers"] = ["[THINK]", "[/THINK]"]
    return spec


def _assert_grammar_accepts(tokenizer, spec, text):
    from hipengine.generation.grammar import GrammarSession, make_tokenizer

    grammar = GrammarSession(make_tokenizer(tokenizer), spec)
    for token_id in tokenizer.encode_special(text):
        logits = np.zeros(tokenizer.vocab_size, dtype=np.float32)
        logits[token_id] = 10.0
        assert grammar.select(logits) == token_id
    logits = np.zeros(tokenizer.vocab_size, dtype=np.float32)
    logits[tokenizer.eos_id] = 10.0
    assert grammar.select(logits) == tokenizer.eos_id


@pytest.mark.parametrize("parallel", (True, False))
def test_after_a_call_an_auto_reply_can_only_call_again_or_end(tmp_path: Path, parallel):
    """Text after a call would be refused by the parser, after the call was streamed."""

    from hipengine.generation.grammar import GrammarSession, make_tokenizer

    tokenizer = TekkenTokenizer.from_file(write_tiny_tekken(tmp_path, vocab_size=256))
    grammar = GrammarSession(make_tokenizer(tokenizer), _mistral_tool_spec("auto", parallel=parallel))
    for token_id in tokenizer.encode_special('Looking.[TOOL_CALLS]lookup[ARGS]{"key":"A"}'):
        logits = np.zeros(tokenizer.vocab_size, dtype=np.float32)
        logits[token_id] = 10.0
        assert grammar.select(logits) == token_id
    masked = grammar.mask_logits(np.zeros(tokenizer.vocab_size, dtype=np.float32))
    allowed = {9, tokenizer.eos_id} if parallel else {tokenizer.eos_id}
    assert set(np.flatnonzero(np.isfinite(masked)).tolist()) == allowed


def test_mistral_tool_grammar_modes_and_thinking(tmp_path: Path):
    from hipengine.generation.grammar import GrammarSession, make_tokenizer

    tokenizer = TekkenTokenizer.from_file(write_tiny_tekken(tmp_path, vocab_size=256))
    ll_tokenizer = make_tokenizer(tokenizer)
    thinking = "[THINK]plan[/THINK]"
    call = '[TOOL_CALLS]lookup[ARGS]{"key":"A"}'
    for mode in ("required", "auto"):
        for parallel in (True, False):
            for with_thinking in (False, True):
                spec = _mistral_tool_spec(
                    mode, parallel=parallel, thinking=with_thinking
                )
                prefix = thinking if with_thinking else ""
                _assert_grammar_accepts(tokenizer, spec, prefix + call)
                if parallel:
                    _assert_grammar_accepts(tokenizer, spec, prefix + call + call)
                else:
                    grammar = GrammarSession(ll_tokenizer, spec)
                    for token_id in tokenizer.encode_special(prefix + call):
                        logits = np.zeros(tokenizer.vocab_size, dtype=np.float32)
                        logits[token_id] = 10.0
                        assert grammar.select(logits) == token_id
                    mask = np.frombuffer(
                        grammar.matcher.compute_logit_bias(), dtype=np.uint8
                    )
                    assert mask[9] == 0
                if mode == "auto":
                    _assert_grammar_accepts(tokenizer, spec, prefix + "plain answer")
                else:
                    grammar = GrammarSession(ll_tokenizer, spec)
                    mask = np.frombuffer(
                        grammar.matcher.compute_logit_bias(), dtype=np.uint8
                    )
                    assert mask[ord("p") + 1000] == 0


def test_json_schema_grammar_accepts_mistral_thinking_prefix(tmp_path: Path):
    tokenizer = TekkenTokenizer.from_file(write_tiny_tekken(tmp_path, vocab_size=256))
    spec = {
        "format": "json_schema",
        "value": {
            "type": "object",
            "properties": {"result": {"const": 7}},
            "required": ["result"],
            "additionalProperties": False,
        },
        "thinking_markers": ["[THINK]", "[/THINK]"],
        "special_token_ids": {"think_open": 34, "think_close": 35},
    }
    _assert_grammar_accepts(tokenizer, spec, '[THINK]reason[/THINK]{"result":7}')
    _assert_grammar_accepts(tokenizer, spec, '{"result":7}')


def test_server_grammar_spec_uses_mistral_tool_format(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.server.request_sampling import _grammar_sampling_spec
    from hipengine.server.schemas import ChatCompletionRequest

    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        tools = _mistral_tool_spec()["tools"]
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "x"}],
            tools=tools,
            tool_choice="required",
        )
        spec = _grammar_sampling_spec(request, generator)
        assert spec["format"] == "mistral_v15_tools"
        assert spec["mode"] == "required"
        assert spec["thinking_markers"] == ["[THINK]", "[/THINK]"]
        assert spec["special_token_ids"] == {
            "tool_calls": 9,
            "args": 32,
            "think_open": 34,
            "think_close": 35,
        }
        schema_request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "x"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "x",
                    "schema": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                },
            },
        )
        schema_spec = _grammar_sampling_spec(schema_request, generator)
        assert schema_spec["format"] == "json_schema"
        assert schema_spec["thinking_markers"] == ["[THINK]", "[/THINK]"]
        assert generator.chat_tool_parser.name == "mistral_v15_tool_calls"
        assert generator.supports_grammar is True
        assert generator.model_owned_tool_grammar_format == "mistral_v15_tools"
    finally:
        generator.close()


def test_generator_allows_ar_grammar_and_refuses_speculative_grammar(tmp_path: Path):
    from hipengine.generation.nemochonk import (
        NemochonkGenerator,
        _greedy_device_path_allowed,
    )
    from hipengine.generation.registry import GenerationRequest
    from hipengine.models.nemochonk import NEMOCHONK

    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        grammar_request = GenerationRequest(
            prompts=("x",),
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=False,
            grammar={"format": "choice", "value": ["x"]},
        )
        generator._validate_request(grammar_request)
        with pytest.raises(NotImplementedError, match="grammar-constrained speculative"):
            generator._validate_request(grammar_request, speculative=True)
        assert not _greedy_device_path_allowed(grammar_request)
        forcing_request = GenerationRequest(
            prompts=("x",),
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=False,
            json_object_close_forcing=True,
        )
        generator._validate_request(forcing_request)
        with pytest.raises(NotImplementedError, match="json_object close forcing"):
            generator._validate_request(forcing_request, speculative=True)
        assert not _greedy_device_path_allowed(forcing_request)
    finally:
        generator.close()


def test_nemochonk_prefill_chunk_policy_defaults_and_override(tmp_path: Path):
    from types import SimpleNamespace

    from hipengine.generation import EngineLoopConfig
    from hipengine.generation.nemochonk import (
        NemochonkGenerator,
        NemochonkResidentModelRunner,
    )
    from hipengine.llm import (
        _apply_single_request_prefill_chunk_default,
        _engine_loop_config_with_generator_defaults,
    )
    from hipengine.models.nemochonk import NEMOCHONK

    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model")
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        assert generator.engine_loop_config_defaults == {
            "max_prefill_chunk_tokens": 512,
            "prefill_decode_policy": "fair",
        }
        assert generator.single_request_max_prefill_chunk_tokens == 16384
        base = EngineLoopConfig()
        concurrent = _engine_loop_config_with_generator_defaults(base, generator)
        assert concurrent.max_prefill_chunk_tokens == 512
        assert concurrent.prefill_decode_policy == "fair"
        single = _apply_single_request_prefill_chunk_default(
            concurrent, generator, resident_capacity=1
        )
        assert single.max_prefill_chunk_tokens == 16384
        assert (
            _apply_single_request_prefill_chunk_default(
                concurrent, generator, resident_capacity=2
            )
            == concurrent
        )
        pinned = _apply_single_request_prefill_chunk_default(
            concurrent,
            generator,
            resident_capacity=1,
            environ={"HIPENGINE_MAX_PREFILL_CHUNK_TOKENS": "256"},
        )
        assert pinned.max_prefill_chunk_tokens == 512
    finally:
        generator.close()

    resident = object.__new__(NemochonkResidentModelRunner)
    prompt, generating = (SimpleNamespace(slot=i, prompt_ids=(1, 2), position=2 * i) for i in range(2))
    resident._rows = {1: prompt, 2: generating}
    resident._prefill_chunk_size = 512
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=1024)) == 512
    resident._rows = {1: prompt, 2: prompt}
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=16384)) == 4096
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=1024)) == 1024
    resident._prefill_chunk_size = 1024
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=1024)) == 1024
    resident._prefill_chunk_size = 2048
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=2048)) == 2048
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=1024)) == 1024
    resident._prefill_chunk_size = 5
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=128)) == 128
    resident._prefill_chunk_size = 1024
    assert resident._device_prefill_budget(SimpleNamespace(max_tokens=256)) == 256


def _resident_with_rows(*sizes, prefix_cache="off"):
    from types import SimpleNamespace

    from hipengine.generation.nemochonk import NemochonkResidentModelRunner
    from hipengine.kvcache.prompt_reuse import PromptReuse, PromptRun

    def reading(prompt):
        run = PromptRun(PromptReuse(prompt), prompt, SimpleNamespace(
            step=512, follows=False, costly=False, reaches=lambda end, cursor: end == cursor))
        run._names = dict.fromkeys(range(512, prompt + 1, 512), b"") if prefix_cache != "off" else {}
        return run

    resident = object.__new__(NemochonkResidentModelRunner)
    resident._prefill_chunk_size = 512
    resident.generator = SimpleNamespace(prefix_cache_mode=prefix_cache, _reuse=PromptReuse(0))
    resident._rows = {
        index: SimpleNamespace(
            prompt_ids=(1,) * prompt,
            request=SimpleNamespace(max_tokens=output),
            reading=reading(prompt),
            slot=None,
            position=0,
            prefill_tokens_seen=0,
            images=None,
        )
        for index, (prompt, output) in enumerate(sizes)
    }
    return resident


@pytest.mark.parametrize(
    ("prompt", "generating", "prefix_cache", "calls"),
    [
        (10_300, False, "off", [4096, 4096, 2108]),
        # The state at 10240 stays available to the next prompt.
        (10_300, False, "radix", [4096, 4096, 2048, 60]),
        # These end too close behind a step: the next prompt may differ before it.
        (10_271, False, "radix", [4096, 4096, 1536, 512, 31]),
        (4096, False, "radix", [3584, 512]),
        (1200, False, "radix", [1024, 176]),
        (300, False, "radix", [300]),
        (1200, True, "off", [512, 512, 176]),
    ],
)
def test_nemochonk_prefill_calls_are_wide_until_a_request_generates(prompt, generating, prefix_cache, calls):
    from types import SimpleNamespace

    resident = _resident_with_rows((prompt, 8), (5, 8), prefix_cache=prefix_cache)
    if generating:
        resident._rows[1].slot, resident._rows[1].position = 1, 5
    row, device, seen = resident._rows[0], SimpleNamespace(max_tokens=16384), []
    while row.position < prompt:
        row.prefill_tokens_seen = min(prompt, row.prefill_tokens_seen + 512)
        while take := resident._prefill_take(row, device):
            row.position += take
            seen.append(take)
    assert seen == calls


@pytest.mark.parametrize(
    ("prompt", "reused", "calls"),
    [
        (10_300, 0, [4096, 4096, 2048, 60]),
        (30_063, 16_384, [4096, 4096, 4096, 1024, 367]),
        # The last wide call ends at the checkpoint.
        (8492, 0, [4096, 4096, 300]),
        # Here the prompt ends just behind it, so the step before is stored too.
        (8200, 0, [4096, 3584, 512, 8]),
        (30_063, 29_696, [367]),
    ],
)
def test_only_the_last_nemochonk_prefill_call_stops_early_for_its_checkpoints(prompt, reused, calls):
    """A server with one request slot hands out whole prompts, which take several calls when the device limit is lower."""
    from types import SimpleNamespace

    resident = _resident_with_rows((prompt, 8), prefix_cache="radix")
    row, device, seen = resident._rows[0], SimpleNamespace(max_tokens=4096), []
    row.position = reused
    while row.position < prompt:
        row.prefill_tokens_seen = min(prompt, row.prefill_tokens_seen + 16_384)
        while take := resident._prefill_take(row, device):
            row.position += take
            seen.append(take)
    assert seen == calls


def test_nemochonk_admission_waits_for_room_in_the_shared_pool():
    from types import SimpleNamespace

    # Each request holds its prompt, output limit and 16 draft tokens, in pages of 16 tokens.
    resident = _resident_with_rows((100, 44), (200, 40), (16, 16), (5000, 5000))
    store = SimpleNamespace(
        pool_pages=20, max_pages_per_slot=20, prefix_pages_for_position=lambda tokens: (tokens + 15) // 16
    )
    resident._require_device_runner = lambda: SimpleNamespace(kv_store=store)
    pending = [SimpleNamespace(request_id=index) for index in range(4)]
    assert resident.plan_admission(pending[:1], max_items=8) == (0,)
    # Request 1 needs 16 pages and 10 are left. Request 2 would fit but must not overtake it.
    assert resident.plan_admission(pending, max_items=8) == (0,)
    resident._rows[0].slot = 0
    assert resident.plan_admission(pending[1:], max_items=8) == ()
    assert resident.plan_admission(pending[2:], max_items=8) == (2,)
    # One request can use the whole pool once it is empty.
    resident._rows[0].slot = None
    assert resident.plan_admission(pending[3:], max_items=8) == (3,)
    assert resident.plan_admission(pending[2:3], max_items=0) == ()


def test_nemochonk_admits_a_prompt_once_it_can_go_on_from_an_earlier_one(monkeypatch):
    from types import SimpleNamespace

    resident = _resident_with_rows((100, 4), (100, 4), (100, 4), (100, 4))
    resident._require_device_runner = lambda: SimpleNamespace(kv_store=SimpleNamespace(
        pool_pages=20, max_pages_per_slot=20, prefix_pages_for_position=lambda tokens: 1))
    pending, waits = [SimpleNamespace(request_id=index) for index in range(4)], {1, 2}
    ids = [row.prompt_ids for row in resident._rows.values()]
    monkeypatch.setattr(resident.generator._reuse, "later",
                        lambda prompt, tags: next(i for i, other in enumerate(ids) if other is prompt) in waits)
    for row in resident._rows.values():
        row.prompt_ids = tuple(list(row.prompt_ids))  # Equal prompts that are different objects.
    ids[:] = [row.prompt_ids for row in resident._rows.values()]
    assert resident.plan_admission(pending, max_items=2) == (0, 3)  # Others may overtake them.
    waits.clear()
    assert resident.plan_admission(pending[1:3], max_items=2) == (1, 2)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151"])
def test_the_image_kernels_are_built_for_the_backend_that_asks(monkeypatch, arch):
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as vision
    from hipengine.kernels.registry import resolve

    vision.register_hy4_vision_kernels()
    built = []
    monkeypatch.setattr(vision, "_library", lambda target: built.append(target))
    monkeypatch.setattr(vision, "signed_kernel_fn", lambda library, name, *types: lambda *args: 0)
    runtime = type("Runtime", (), {"check": staticmethod(lambda status: None)})()
    for name, args in (("pack", (1, 2, 3, 16)), ("product", (1, 2, 3, 4, 16, 16)), ("gated", (1, 2, 3, 4, 5, 16, 16)),
                       ("attention", (1, 2, 3, 4, 5, 6, 2, 128))):
        resolve(backend=f"hip_{arch}", layer=f"vision_{name}", quant="fp16", variant=vision.VARIANT)(*args, runtime=runtime)
    assert built == [arch] * 4
