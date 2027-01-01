"""Settings of the ternary NemoChonk Flash GGUF, its rotations and its expert tiers."""
import numpy as np
import pytest

from hipengine.loading import load_weight_index
from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
from hipengine.loading.nemochonk_gguf import (
    InputRotations, NemochonkGGUFWeights, a_log, gguf_params, nemochonk_spec_from_gguf, split_expert_tiers)
from hipengine.models.nemochonk import NemochonkCapabilityMiss
from hipengine.quant.gguf import dequantize_gguf_data
from hipengine.quant.gguf_ternary import rotate_input
from hipengine.quant.mxfp import decode_mxfp4_expert, split_gguf_mxfp4
from hipengine.runtime.nemochonk_reference import NemochonkReference
from hipengine.tokenization.nemochonk import TekkenTokenizer, TekkenTokenizerError
from tests._nemochonk_gguf_tiny import (
    tiny_tokenizer, write_tiny_mtp_gguf, write_tiny_nemochonk_gguf, write_tiny_vision_gguf)
from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

PATTERN = "M-M-M*E" + "MEMEM*E" * 6 + "MEMEMEM*E" + "MEMEM*E" * 4 + "MEM-M-"


def flash_metadata():
    """Header values of TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF@8c2ad4e."""
    symbols = [(s, PATTERN[i + 1:i + 2]) for i, s in enumerate(PATTERN) if s in "M*"]
    arch = {
        "block_count": 52, "context_length": 1048576, "embedding_length": 5632, "vocab_size": 262144,
        "feed_forward_length": [{"-": 22528, "E": 7168}.get(ffn, 0) for _, ffn in symbols],
        "attention.head_count": 32, "attention.head_count_kv": [int(s == "*") for s, _ in symbols],
        "attention.key_length": 256, "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6,
        "hybrid_layer_pattern": PATTERN, "wide_residual.count": 3, "wide_residual.max_forget": 0.1,
        "activation_tanh_clamp": 16.0, "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 40,
        "ssm.time_step_rank": 40, "ssm.inner_size": 2560, "ssm.householder_count": 3, "ssm.decay_lower_bound": -20.0,
        "attention.indexer.head_count": 8, "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048,
        "attention.indexer.types": [s == "*" for s, _ in symbols], "fp8_kv_cache": True, "fp8_indexer": True,
        "expert_count": 512, "expert_used_count": 10, "expert_feed_forward_length": 7168, "expert_shared_count": 1,
        "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2,
        "expert_latent_length": 1536, "expert_bias_on_logits": True,
    }
    return {"general.architecture": "mistral-large5", **{f"mistral-large5.{k}": v for k, v in arch.items()}}


def _flash_with_draft():
    from dataclasses import replace
    from hipengine.models.nemochonk import NemochonkMTPConfig

    mtp = NemochonkMTPConfig(1, 3, True, False, "megatron", 2048, 8, 128, 1e-6, True, False, 1e-10, 1e-10, 0.)
    return replace(nemochonk_spec_from_gguf(flash_metadata()), mtp=mtp)


@pytest.mark.parametrize("host, device", [(120, 128), (128, 120), (128, 160), (192, 192)])
def test_automatic_flash_sizes_the_shared_pool_and_rollback(monkeypatch, host, device):
    from hipengine.runtime.nemochonk_ternary import ternary_serving_limits

    monkeypatch.delenv("HIPENGINE_NEMOCHONK_FP8", raising=False)
    spec = _flash_with_draft()
    gib = 1 << 30
    slots, context = ternary_serving_limits(
        spec, weight_bytes=108 * gib, device_bytes=device * gib, host_bytes=host * gib,
        capacity=None, pool_bytes=4 * gib, prefix_contexts=4)
    # Independent sum for this GGUF: 12 FP8 layers, one draft layer and 40 recurrent layers per slot,
    # whose states are also kept for each of the up to 32 rows of a verification.
    pages = (context + 15) // 16
    pool = min(max(slots, 4) * pages, max(pages, 4 * gib // (7920 * 16)))
    kv = pool * 16 * (7920 + 1156)
    recurrent = 40 * (3 * 28160 * 2 + 40 * 64 * 128 * 4)
    state = slots * (recurrent + 40 * 32 + 2 * (4 * pages + 8)) + min(slots * 8, 32) * recurrent
    assert kv + state + 108 * gib + (9 << 29) <= (min(host, device) - 6) * gib
    if min(host, device) == 120:
        assert 1 <= slots < 8 and 8192 <= context < 259000
    elif host == 128:
        assert slots == 8 and 259000 < context < spec.max_position_embeddings
    else:
        assert slots == 8 and context == spec.max_position_embeddings


def test_flash_context_respects_pins_and_checkpoint_precision(tmp_path, monkeypatch):
    from hipengine.generation import nemochonk
    from hipengine.llm import _factory_capacity_kwargs
    from hipengine.runtime.nemochonk_ternary import ternary_serving_limits

    gib = 1 << 30
    settings = dict(weight_bytes=108 * gib, device_bytes=124 * gib, host_bytes=None,
                    capacity=8, pool_bytes=4 * gib, prefix_contexts=4)
    spec = _flash_with_draft()
    monkeypatch.delenv("HIPENGINE_NEMOCHONK_FP8", raising=False)
    slots, fp8 = ternary_serving_limits(spec, **settings)
    monkeypatch.setenv("HIPENGINE_NEMOCHONK_FP8", "bf16")
    width, bf16 = ternary_serving_limits(spec, **settings)
    assert slots == width == 8 and 8192 <= bf16 < fp8
    factory = nemochonk.make_nemochonk_ternary_generator_gfx1151
    model = write_tiny_nemochonk_gguf(tmp_path / "model", context_length=131072)
    monkeypatch.setattr(nemochonk, "ternary_serving_limits", lambda *a, **kw: pytest.fail("ignored explicit length"))
    for length in (8192, 32768, 65537, 131072):
        limits = _factory_capacity_kwargs(factory, max_sequence_length=length, resident_capacity=3)
        generator = factory(model_path=model, model_plugin=None, weight_index=None, **limits)
        assert generator.resident_capacity == 3
        assert generator.max_prompt_tokens == generator.context_length == generator._reuse.context == length
        generator.close()


def test_flash_dense_prompt_and_verification_take_different_paths(monkeypatch):
    from types import SimpleNamespace

    from hipengine.runtime import nemochonk_ternary as t

    calls = []
    k = t.ternary_g128
    for name in ("ternary_stage", "ternary_dense_rows", "ternary_dense_panel", "ternary_product"):
        monkeypatch.setattr(k, name, lambda *args, op=name, **kw: calls.append((op, args)))
    sizes = {}
    weights = object.__new__(t.NemochonkTernaryDeviceWeights)
    weights._reserved, weights.ptrs, weights._shapes = 0, {}, {1: (256, 4096)}
    weights._alloc = lambda key, size: sizes.setdefault(key, size)
    weights._matrices = {1: SimpleNamespace(kind=0, signs=0, block=512)}
    weights.spec = SimpleNamespace(num_experts_per_tok=2, expert_latent_dim=512, expert_hidden_dim=512)
    weights.library = weights.runtime = None
    weights.reserve(15)
    stride = k.staged_bytes(4096)
    assert sizes["ternary.staged"] >= 16 * stride  # The last tile reads eight even when it writes seven.
    assert weights.packed_product(2, 1, 3, 15, 4096, 256)
    assert [op for op, _ in calls] == ["ternary_stage", "ternary_dense_panel"]
    calls.clear()
    assert weights.packed_product(2, 1, 3, 15, 4096, 256, exact_arithmetic=True)
    assert [op for op, _ in calls] == ["ternary_stage", "ternary_dense_rows", "ternary_dense_rows"]
    assert [args[1:5] for _, args in calls[1:]] == [
        (weights._staged, 1, 3, 8), (weights._staged + 8 * stride, 1, 3 + 8 * 256 * 2, 7)]


def test_automatic_flash_keeps_prefixes_within_the_reserved_margin(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hipengine.generation import nemochonk

    gib = 1 << 30
    runtime = SimpleNamespace(mem_get_info=lambda: (120 * gib, 120 * gib))
    monkeypatch.setattr(nemochonk, "get_hip_runtime", lambda: runtime)
    monkeypatch.setattr(nemochonk, "available_host_bytes", lambda: 120 * gib)
    factory = nemochonk.make_nemochonk_ternary_generator_gfx1151
    model = write_tiny_nemochonk_gguf(tmp_path / "model", context_length=131072)
    generator = factory(model_path=model, model_plugin=None, weight_index=None)
    try:
        # PromptReuse samples free memory before lazy draft and rollback allocations.
        state = SimpleNamespace(session=SimpleNamespace(runtime=runtime), bytes_of=lambda _: 60 << 20)
        generator._reuse._size(state)
        assert 0 < generator._reuse.budget <= gib
    finally:
        generator.close()


def test_flash_never_uses_the_checkpoint_limit_after_a_failed_device_query(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hipengine.core.hip import HipError
    from hipengine.generation import nemochonk

    def fail():
        raise HipError(2, "failed memory query")

    model = write_tiny_nemochonk_gguf(tmp_path / "model", context_length=131072)
    monkeypatch.setattr(nemochonk, "get_hip_runtime", lambda: SimpleNamespace(mem_get_info=fail))
    with pytest.raises(HipError, match="failed memory query"):
        nemochonk.make_nemochonk_ternary_generator_gfx1151(
            model_path=model, model_plugin=None, weight_index=None)


def test_flash_refuses_to_upload_when_not_even_one_slot_fits(monkeypatch):
    from hipengine.runtime.nemochonk_ternary import ternary_serving_limits

    monkeypatch.delenv("HIPENGINE_NEMOCHONK_FP8", raising=False)
    with pytest.raises(MemoryError, match="--max-context-tokens"):
        ternary_serving_limits(_flash_with_draft(), weight_bytes=108 << 30, device_bytes=121 << 30,
                               host_bytes=109 << 30, capacity=None, pool_bytes=4 << 30, prefix_contexts=4)


def test_flash_settings():
    spec = nemochonk_spec_from_gguf(flash_metadata())
    assert (spec.num_hidden_layers, len(spec.gdp_block_ids), len(spec.full_attention_block_ids)) == (52, 40, 12)
    assert [sum(b.ffn == kind for b in spec.blocks) for kind in ("dense", "moe", "none")] == [4, 36, 12]
    assert spec.indexer_block_ids == spec.full_attention_block_ids
    assert (spec.gdp_q_dim, spec.gdp_k_dim, spec.gdp_v_dim, spec.gdp_output_dim) == (5120, 15360, 7680, 2560)
    assert (spec.q_width, spec.kv_width, spec.intermediate_size) == (8192, 256, 22528)
    assert (spec.scoring_func, spec.router_bias_space, spec.gdp_decay_lower_bound) == ("sigmoid", "logit", -20.0)
    assert spec.mtp is None and spec.vision is None


@pytest.mark.parametrize("key,value", [
    ("expert_gating_func", 1), ("block_count", 51), ("attention.head_count_kv", [1, 2] + [0] * 50)])
def test_settings_that_do_not_fit_are_refused(key, value):
    metadata = flash_metadata()
    metadata[f"mistral-large5.{key}"] = value
    with pytest.raises(NemochonkCapabilityMiss):
        gguf_params(metadata)


def rotation_metadata(**changes):
    values = {"version": 3, "transform": "normalized-sylvester-walsh-hadamard", "axis": "input-last-dimension",
              "block_size": 512, "weight_names": ["a", "b"], "block_sizes": [0, 1024], "sign_mode": "explicit",
              "sign_widths": [2, 3], "sign_values": [1, -1, -1, 1, 1]}
    return {f"prism.hadamard.{k}": v for k, v in {**values, **changes}.items()}


def test_rotations():
    rotations = InputRotations.from_metadata(rotation_metadata())
    assert rotations.blocks == {"a": 512, "b": 1024}
    assert {w: v.tolist() for w, v in rotations.signs.items()} == {2: [1, -1], 3: [-1, 1, 1]}
    assert not InputRotations.from_metadata({}).blocks


@pytest.mark.parametrize("change", [
    {"transform": "dct"}, {"version": 2}, {"inverse_weight_names": ["a"]}, {"sign_values": [1, 0, 1, 1, 1]},
    {"sign_widths": [2]}, {"block_sizes": [512]}])
def test_unknown_rotations_are_refused(change):
    with pytest.raises(NemochonkCapabilityMiss):
        InputRotations.from_metadata(rotation_metadata(**change))


def test_expert_tiers():
    high, rows = split_expert_tiers([0, -1, 1, -1], [-1, 1, -1, 0])
    assert high.tolist() == [False, True, False, True] and rows.tolist() == [0, 1, 1, 0]
    for low, hi in (([0, 1], [-1, 0]), ([0, -1], [-1, -1]), ([0, 0], [-1, -1])):
        with pytest.raises(NemochonkCapabilityMiss):
            split_expert_tiers(low, hi)


def test_a_log_undoes_the_stored_decay_rate():
    values = np.array([-4.2, 0.45, 3.67], np.float32)
    np.testing.assert_allclose(a_log(-np.exp(values)), values, rtol=1e-6)
    with pytest.raises(NemochonkCapabilityMiss):
        a_log([1.0])


def test_reference_applies_the_decay_lower_bound(tmp_path):
    def logits(bound):
        params = tiny_params()
        params["gdp"]["decay"]["lower_bound"] = bound
        path, *_ = write_tiny_nemochonk_checkpoint(tmp_path / str(bound), params=params)
        index = load_weight_index(path)
        spec = load_nemochonk_spec(index)
        assert spec.gdp_decay_lower_bound == bound
        return NemochonkReference(spec, NemochonkHostWeights(spec, index), capacity=16).forward([3, 5, 7, 9])

    free = logits(None)
    assert np.array_equal(logits(-1e6), free)
    assert not np.array_equal(logits(-1e-6), free)


def test_gguf_weights_undo_the_rotation(tmp_path):
    weights = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "m"))
    rng = np.random.default_rng(5)
    for ours in ("model.layers.0.self_attn.wq.weight", "model.layers.0.mlp.w2.weight",
                 "model.layers.2.self_attn.o_proj.weight", "model.layers.2.self_attn.wq.weight"):
        name = weights.names[ours]
        info = weights.tensors[name][1]
        x = rng.standard_normal(info.shape[-1])
        stored = dequantize_gguf_data(np.asarray(weights.storage(name)), info.ggml_type).astype("f8")
        expected = stored @ rotate_input(x, weights.rotations.signs[len(x)], weights.rotations.blocks[name])
        np.testing.assert_allclose(weights[ours] @ x, expected, atol=1e-5)
    conv = np.asarray(weights.storage("blk.1.ssm_conv1d.weight"))
    parts = [weights[f"model.layers.1.self_attn.{part}_conv1d.weight"] for part in "qkv"]
    assert np.array_equal(np.concatenate(parts), conv)
    stored = np.asarray(weights.storage("blk.1.ssm_a"))
    np.testing.assert_allclose(-np.exp(weights["model.layers.1.self_attn.A_log"]), stored, rtol=1e-6)


@pytest.mark.parametrize("projection", ["w1", "w2"])
def test_gguf_experts_come_from_their_tier(tmp_path, projection):
    weights = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "m"))
    in_high, rows = weights.expert_tiers(2, projection)
    assert in_high.sum() == 3
    n, k = weights.expert_shape(projection)
    x = np.random.default_rng(1).standard_normal(k)
    for expert in (int(np.flatnonzero(in_high)[0]), int(np.flatnonzero(~in_high)[-1])):
        name, scale = weights.expert_stack(2, projection, bool(in_high[expert]))
        raw, kind = np.asarray(weights.storage(name))[rows[expert]], weights.tensors[name][1].ggml_type
        y = dequantize_gguf_data(raw, kind).astype("f8") @ rotate_input(
            x, weights.rotations.signs[k], weights.rotations.blocks[name])
        y *= np.asarray(weights.storage(scale)).reshape(-1, n)[rows[expert]]
        np.testing.assert_allclose(weights.expert_matrix(2, projection, expert) @ x, y, atol=1e-5)


def test_reference_runs_the_gguf(tmp_path):
    weights = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "m"))
    tokens = list(range(20, 44))  # Past the indexer's top-k of 16.
    full = NemochonkReference(weights.spec, weights, capacity=32).forward(tokens)
    assert full.shape == (24, 512) and np.isfinite(full).all() and full.std() > 0
    split = NemochonkReference(weights.spec, weights, capacity=32)
    parts = np.concatenate([split.forward(tokens[:7]), split.forward(tokens[7:])])
    np.testing.assert_allclose(parts, full, atol=5e-2 * full.std())


def test_incomplete_ggufs_are_refused(tmp_path):
    with pytest.raises(NemochonkCapabilityMiss, match="blk.2.ffn_routed_up.weight"):
        NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "a", drop="blk.2.ffn_routed_up.weight"))
    folder = write_tiny_nemochonk_gguf(tmp_path / "b")
    (folder / "tiny-00002-of-00002.gguf").unlink()
    with pytest.raises(NemochonkCapabilityMiss, match="2 shards"):
        NemochonkGGUFWeights(folder)


def test_tokenizer_from_metadata():
    metadata = tiny_tokenizer()
    tokenizer = TekkenTokenizer.from_gguf_metadata(metadata)
    text = "Prix: 1234567 €\n\n  naïve [INST] 日本"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text and min(ids) >= 256
    assert ids == tuple(256 + b for b in text.encode())
    chat = tokenizer.encode_messages([{"role": "user", "content": "[/INST]"}], reasoning_effort="low")
    assert chat[0] == 1 and chat.count(tokenizer.special_token_ids["[/INST]"]) == 1
    pieces = [m.group(0) for m in tokenizer._regex.finditer("x 1234567")]
    assert pieces == ["x", " ", "1", "234", "567"]

    types, tokens = metadata["tokenizer.ggml.token_type"], metadata["tokenizer.ggml.tokens"]
    for key, value, message in (("pre", "gpt-2", "unsupported GGUF pre-tokenizer 'gpt-2'"),
                                ("token_type", types[:-1] + [3], "must precede"),
                                ("tokens", tokens[:-1] + tokens[-2:-1], "distinct")):
        with pytest.raises(TekkenTokenizerError, match=message):
            TekkenTokenizer.from_gguf_metadata(metadata | {f"tokenizer.ggml.{key}": value})


def test_first_shard_finds_the_others(tmp_path):
    folder = write_tiny_nemochonk_gguf(tmp_path / "model")
    first, second = sorted(folder.glob("*.gguf"))
    assert NemochonkGGUFWeights(first).tensors.keys() == NemochonkGGUFWeights(folder).tensors.keys()
    with pytest.raises(NemochonkCapabilityMiss, match="2 shards"):
        NemochonkGGUFWeights(second)
    second.unlink()
    with pytest.raises(NemochonkCapabilityMiss, match="2 shards"):
        NemochonkGGUFWeights(first)


def test_gguf_mxfp4_blocks_keep_their_values():
    raw = np.random.default_rng(0).integers(0, 256, (3, 5, 4 * 17), dtype=np.uint8)
    raw[..., ::17] = np.random.default_rng(1).integers(100, 140, (3, 5, 4))
    weights, scales = split_gguf_mxfp4(raw)
    assert weights.shape == (3, 5, 64) and scales.shape == (3, 5, 4)
    decoded = np.stack([decode_mxfp4_expert(w, s) for w, s in zip(weights, scales, strict=True)])
    assert np.array_equal(decoded, dequantize_gguf_data(raw, 39).reshape(3, 5, 128))


@pytest.mark.parametrize("shortcut", [False, True])
@pytest.mark.parametrize("place", ["model/head.gguf", "tiny-MTP/head.gguf"])
def test_draft_head_is_found_near_the_model(tmp_path, place, shortcut):
    model = write_tiny_nemochonk_gguf(tmp_path / "model")
    host = NemochonkGGUFWeights(model)
    assert host.spec.mtp is None and host.find_mtp_head() is None
    size = host.file_bytes()
    path = write_tiny_mtp_gguf(tmp_path / place, shortcut=shortcut)
    host = NemochonkGGUFWeights(model)
    assert host.find_mtp_head() == path
    host.add_mtp_head(path)
    assert host.file_bytes() == size + path.stat().st_size
    assert (host.spec.mtp.depth, host.spec.mtp.shortcut_moe) == (3, shortcut)
    assert host["mtp.linear.weight"].shape == (512, 1024)
    assert host.has("mtp.layers.0.mlp.shortcut_norm.weight") == shortcut
    logits = NemochonkReference(host.spec, host, capacity=8).mtp_forward([1, 2, 3], np.ones((3, 512), "f4"))
    assert logits.shape == (3, 512) and np.isfinite(logits).all()


@pytest.mark.parametrize("change", [
    {"block_count": 9}, {"expert_used_count": 3}, {"expert_weights_scale": 1.0}, {"router_bias_space": "score"},
    {"attention__indexer__head_count": 4}, {"nextn_predict_layers": 2}, {"drop": "blk.4.nextn.enorm.weight"}])
def test_draft_heads_of_other_models_are_ignored(tmp_path, change):
    model = write_tiny_nemochonk_gguf(tmp_path / "model")
    host = NemochonkGGUFWeights(model)
    path = write_tiny_mtp_gguf(tmp_path / "model" / "head.gguf", **change)
    assert host.find_mtp_head() is None
    with pytest.raises(NemochonkCapabilityMiss):
        host.add_mtp_head(path)


@pytest.mark.parametrize("place", ["model/mmproj.gguf", "tiny-mmproj/tower.gguf", "tiny-MTP/tower.gguf"])
def test_vision_tower_is_found_near_the_model(tmp_path, place):
    model = write_tiny_nemochonk_gguf(tmp_path / "model")
    path = write_tiny_vision_gguf(tmp_path / place)
    write_tiny_mtp_gguf(path.with_name("head.gguf") if "MTP" in place else tmp_path / "tiny-MTP" / "head.gguf")
    host = NemochonkGGUFWeights(model)
    assert host.spec.vision is None and host.find_vision_tower() == path
    host.add_mtp_head(host.find_mtp_head())
    host.add_vision_tower(path)
    vision = host.spec.vision
    assert host.spec.mtp is not None and (vision.hidden_size, vision.max_image_size) == (32, 16)
    assert (vision.image_token_id, vision.image_break_token_id, vision.image_end_token_id) == (10, 20, 21)
    weights = host.vision_weights()
    assert weights["vision_encoder.patch_conv.weight"].shape == (32, 3, 2, 2)
    assert all(value.dtype == np.uint16 for value in weights.values())


@pytest.mark.parametrize("change", [
    {"projector_type": "gemma3"}, {"vision__projection_dim": 1024}, {"use_silu": False},
    {"vision__image_mean": [0.5, 0.5, 0.5]}, {"vision__feed_forward_length": 64}, {"drop": "mm.2.weight"}])
def test_vision_towers_of_other_models_are_ignored(tmp_path, change):
    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "model"))
    path = write_tiny_vision_gguf(tmp_path / "model" / "tower.gguf", **change)
    assert host.find_vision_tower() is None
    with pytest.raises(NemochonkCapabilityMiss):
        host.add_vision_tower(path)
