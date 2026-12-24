"""Hy4.1 Flash safetensors mapping on a synthetic checkpoint."""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from hipengine.loading.hy4_engram import ENGRAM_TABLE
from hipengine.loading.hy4_safetensors import (
    ARCHITECTURE, Hy4CheckpointError, build_hy4_checkpoint, e4m3_round_trip, quantize_q8_0,
)
from hipengine.loading.safetensors import MissingTensorError, load_weight_index
from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data
from hipengine.quant.int4_g128 import INT4_G128, dequantize_expert, expert_bytes, quantize_nibbles
from hipengine.quant.mxfp import E4M3_VALUES

HIDDEN, LATENT, FF, EXPERTS, VOCAB = 128, 128, 128, 3, 64
SIZES = {"2": [[5, 7], [11, 13]]}


def config():
    rope = {"rope_type": "default", "mrope_section": [12, 10, 10]}
    return {
        "architectures": [ARCHITECTURE], "model_type": "hy_v4_flash", "image_token_id": 60, "video_token_id": 61,
        "text_config": {
            "num_hidden_layers": 3, "hidden_size": HIDDEN, "vocab_size": VOCAB, "max_position_embeddings": 4096,
            "hc_mult": 2, "rms_norm_eps": 1e-5, "hc_eps": 1e-6, "hc_magnitude": 2.0, "q_lora_rank": 64,
            "kv_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
            "swa_qk_nope_head_dim": 32, "swa_qk_rope_head_dim": 32, "swa_v_head_dim": 64,
            "num_attention_heads": 2, "swa_num_attention_heads": 4, "sliding_window": 8,
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse"], "first_k_dense_replace": 1,
            "rope_parameters": {"sliding_attention": {**rope, "rope_theta": 1e4},
                                "deepseek_sparse_attention": {**rope, "rope_theta": 1e7}},
            "index_n_heads": 2, "index_head_dim": 64, "index_topk": 16, "compressed_indexer_compress_ratio": 4,
            "intermediate_size": 256, "n_shared_experts": 1, "n_routed_experts": EXPERTS, "num_experts_per_tok": 2,
            "moe_intermediate_size": FF, "routed_expert_hidden_size": LATENT, "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0, "engram_layer_ids": [2], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
            "engram_n_embed_per_ngram": 64, "engram_layer_head_vocab_sizes": SIZES, "engram_pad_id": 3,
            "engram_seed": 0,
        },
    }


def bf16(x):
    return (np.asarray(x, "<f4").view("<u4") >> 16).astype("<u2")


def checkpoint(path, cfg=None, drop=()):
    """Write shards and return the FP32 (or raw) source values by name."""
    rng = np.random.default_rng(7)
    truth, blobs = {}, {}

    def put(name, array, dtype):
        blobs[name] = dtype, array.shape, array.tobytes()

    def half(name, *shape):
        value = bf16(rng.standard_normal(shape))
        truth[name] = (value.astype("<u4") << 16).view("<f4")
        put(name, value, "BF16")

    def full(name, *shape):
        truth[name] = rng.standard_normal(shape).astype("<f4")
        put(name, truth[name], "F32")

    def fp8(name, n, k):
        codes = rng.integers(0, 127, (n, k)).astype("u1") | (rng.integers(0, 2, (n, k)) << 7).astype("u1")
        scale = bf16(rng.uniform(.001, .01, (-(-n // 128), -(-k // 128))))
        s = (scale.astype("<u4") << 16).view("<f4")
        truth[name] = np.array([[E4M3_VALUES[codes[i, j]] * s[i // 128, j // 128] for j in range(k)] for i in range(n)], "f4")
        put(name, codes, "F8_E4M3")
        put(name + "_scale", scale, "BF16")

    def experts(name, n, k):
        q = rng.integers(-8, 8, (EXPERTS, n, k))
        u = (q + 8).astype("<u4").reshape(EXPERTS, n, k // 8, 8)
        words = np.zeros((EXPERTS, n, k // 8), "<u4")
        for i in range(8):
            words |= u[..., i] << (4 * i)
        scale = bf16(rng.uniform(.01, .1, (EXPERTS, n, k // 128)))
        put(name + "_packed", words.view("<i4"), "I32")
        put(name + "_scale", scale, "BF16")
        truth[name] = q * np.repeat((scale.astype("<u4") << 16).view("<f4"), 128, axis=-1)

    half("model.embed_tokens.weight", VOCAB, HIDDEN)
    half("lm_head.weight", VOCAB, HIDDEN)
    half("model.norm.weight", HIDDEN)
    full("model.hc_head.hc_head_base", 2)
    full("model.hc_head.hc_head_fn", 2, 2 * HIDDEN)
    full("model.hc_head.hc_head_scale", 1)
    for i, heads in enumerate((2, 2, 4)):
        p, a, m = (f"model.layers.{i}." + s for s in ("", "self_attn.", "mlp."))
        for norm in ("input_layernorm", "post_attention_layernorm", "self_attn.post_proj_norm"):
            half(p + norm + ".weight", HIDDEN)
        linear = half if i == 0 else fp8
        linear(a + "linear_gate.weight", heads * 64, HIDDEN)
        linear(a + "o_proj.weight", HIDDEN, heads * 64)
        linear(a + "q_b_proj.weight", heads * 64, 64)
        half(a + "q_a_proj.weight", 64, HIDDEN)
        half(a + "q_a_layernorm.weight", 64)
        half(a + "kv_a_proj_with_mqa.weight", 96, HIDDEN)
        half(a + "kv_a_layernorm.weight", 64)
        half(a + "kv_b_proj.weight", heads * 96, 64)
        full(a + "learnable_sink_param", heads)
        for site in ("attn", "mlp"):
            h = p + f"hc_{site}_layer.hc_pre."
            full(h + "hc_base", 4)
            full(h + "hc_fn", 4, 2 * HIDDEN)
            full(h + "hc_scale", 2)
        if i < 2:
            x = a + "compressed_indexer."
            half(x + "head_weight_projection.weight", 2, HIDDEN)
            full(x + "intra_group_ape", 4, 64)
            full(x + "key_gate_projection.weight", 64, 64)
            full(x + "key_value_projection.weight", 64, 64)
            full(x + "key_norm.weight", 64)
            half(x + "query_projection.weight", 128, 64)
            half(x + "token_key_norm.weight", 64)
            half(x + "token_key_projection.weight", 64, HIDDEN)
        if i == 0:
            half(m + "gate_proj.weight", 256, HIDDEN)
            half(m + "up_proj.weight", 256, HIDDEN)
            half(m + "down_proj.weight", HIDDEN, 256)
            half(m + "post_fc2_norm.weight", HIDDEN)
            continue
        half(m + "combine_output_norm.weight", HIDDEN)
        half(m + "gate.weight", EXPERTS, HIDDEN)
        full(m + "gate.e_score_correction_bias", EXPERTS)
        half(m + "routed_expert_down_proj.weight", LATENT, HIDDEN)
        half(m + "routed_expert_up_proj.weight", HIDDEN, LATENT)
        for part, shape in (("gate", (FF, HIDDEN)), ("up", (FF, HIDDEN)), ("down", (HIDDEN, FF))):
            half(f"{m}shared_experts.{part}_proj.weight", *shape)
        experts(m + "experts.gate_up_proj", 2 * FF, LATENT)
        experts(m + "experts.down_proj", LATENT, FF)
    g = "model.layers.1.engram_layer."
    for h in range(2):
        half(f"{g}key_projs.{h}.weight", HIDDEN, 128)
        half(f"{g}key_projs.{h}.bias", HIDDEN)
        half(f"{g}norm_key.{h}.weight", HIDDEN)
        half(f"{g}norm_query.{h}.weight", HIDDEN)
        half(f"{g}unified_per_hc_scales.{h}", HIDDEN)
    for h in range(4):
        half(f"{g}lookup_per_head_norms.{h}.weight", 32)
    half(g + "value_proj.weight", HIDDEN, 128)
    half(g + "value_proj.bias", HIDDEN)
    half(g + "unified_pre_gamma", HIDDEN)
    half(g + "multi_head_embedding.embedding.weight", 36, 32)
    truth[g + "lookup_table"] = np.arange(62, dtype="<i4") // 2
    put(g + "lookup_table", truth[g + "lookup_table"], "I32")

    names = [n for n in blobs if n not in drop]
    weight_map = {}
    for part in range(2):
        header, body = {}, b""
        for name in names[part::2]:
            dtype, shape, data = blobs[name]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(body), len(body) + len(data)]}
            body += data
            weight_map[name] = f"model-{part}.safetensors"
        head = json.dumps(header).encode()
        (path / f"model-{part}.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + body)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps(cfg or config()))
    return truth


@pytest.fixture
def loaded(tmp_path):
    truth = checkpoint(tmp_path)
    model = build_hy4_checkpoint(load_weight_index(tmp_path))
    yield model, truth
    model.files.close()


def values(model, name):
    _, t = model.weights[name]
    raw = t.payload()
    assert raw.nbytes == t.nbytes
    if t.codec == INT4_G128.name:
        e, n, k = t.shape
        return np.stack([dequantize_expert(r, n, k) for r in raw.reshape(e, expert_bytes(n, k))])
    if t.codec is Q.F32:
        return raw.view("<f4").reshape(t.shape)
    if t.codec is Q.BF16:
        return dequantize_gguf_data(raw.view("<u2"), Q.BF16).reshape(t.shape)
    return dequantize_gguf_data(raw.reshape(*t.shape[:-1], -1), t.codec)


def assert_q8(actual, expected):
    """Q8_0 rounding is half a step of each block's peak, plus the FP16 scale."""
    peak = np.abs(expected.reshape(-1, 32)).max(1, keepdims=True)
    error = np.abs(actual.reshape(-1, 32) - expected.reshape(-1, 32))
    assert (error <= peak * (.5 / 127 + 1e-3)).all()


def test_experts_split_gate_and_up_and_keep_codes_exact(loaded):
    model, truth = loaded
    for i in (1, 2):
        fused = truth[f"model.layers.{i}.mlp.experts.gate_up_proj"]
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_gate_exps.weight"), fused[:, :FF])
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_up_exps.weight"), fused[:, FF:])
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_down_exps.weight"),
                                      truth[f"model.layers.{i}.mlp.experts.down_proj"])


def test_dense_projections_cover_bf16_and_fp8_block_scales(loaded):
    model, truth = loaded
    for i in (0, 1, 2):
        for ours, theirs in (("attn_gate", "linear_gate"), ("attn_output", "o_proj"), ("attn_q_b", "q_b_proj")):
            assert_q8(values(model, f"blk.{i}.{ours}.weight"), truth[f"model.layers.{i}.self_attn.{theirs}.weight"])
    np.testing.assert_array_equal(values(model, "output.weight"), truth["lm_head.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.ffn_gate_inp.weight"), truth["model.layers.1.mlp.gate.weight"])


def test_kv_projection_is_split_per_head_with_transposed_keys(loaded):
    model, truth = loaded
    for i, heads in ((1, 2), (2, 4)):
        fused = truth[f"model.layers.{i}.self_attn.kv_b_proj.weight"].reshape(heads, 96, 64)
        k, v = values(model, f"blk.{i}.attn_k_b.weight"), values(model, f"blk.{i}.attn_v_b.weight")
        assert_q8(v, fused[:, 32:])
        assert_q8(k, np.ascontiguousarray(fused[:, :32].transpose(0, 2, 1)))


def test_engram_operands_and_sandwich_norms(loaded):
    model, truth = loaded
    g = "model.layers.1.engram_layer."
    kv = values(model, "blk.1.engram_kv.weight")
    assert_q8(kv[HIDDEN:2 * HIDDEN], truth[g + "key_projs.1.weight"])
    assert_q8(kv[2 * HIDDEN:], truth[g + "value_proj.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.engram_kv_b.weight")[2], truth[g + "value_proj.bias"])
    np.testing.assert_array_equal(values(model, "blk.1.engram_gate.weight")[1],
                                  truth[g + "norm_key.1.weight"] * truth[g + "norm_query.1.weight"])
    np.testing.assert_array_equal(values(model, "blk.0.post_ffw_norm.weight"), truth["model.layers.0.mlp.post_fc2_norm.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.post_ffw_norm.weight"),
                                  truth["model.layers.1.mlp.combine_output_norm.weight"])
    assert ENGRAM_TABLE not in model.weights


def test_engram_hash_matches_the_reference_definition(loaded):
    model, truth = loaded
    layout = model.config.engram
    table = np.arange(62) // 2
    mult = np.random.default_rng(10007 * 2).integers(0, max(1, (2**63 - 1) // 31 // 2), size=3, dtype=np.int64) * 2 + 1
    tokens = [5, 9, 60, 11, 63, 3, 20]  # image token, ID past the map, padding
    ids, valid = layout.hash_rows(1, tokens)
    assert valid.tolist() == [True, True, False, True, True, False, True]
    padded = [3, 3, *tokens]
    compress = [int(table[t] if t < 62 else table[3]) for t in padded]
    for t in range(len(tokens)):
        w = [compress[t + 2 - j] * int(mult[j]) for j in range(3)]
        expected, base = [], 0
        for order, sizes in enumerate(SIZES["2"]):
            mixed = w[0] ^ w[1] if order == 0 else w[0] ^ w[1] ^ w[2]
            for size in sizes:
                expected.append(base + mixed % size)
                base += size
        assert ids[t].tolist() == expected
    # Chunk boundaries keep the masked token as history.
    np.testing.assert_array_equal(layout.hash_rows(1, tokens[3:], history=tokens[1:3])[0], ids[3:])


def test_engram_reader_round_trips_selected_rows(loaded):
    model, truth = loaded
    table = truth["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"]
    ids = np.random.default_rng(3).integers(0, 36, (40, 4))
    valid = np.ones(40, bool)
    valid[7] = False
    with model.open_engram() as reader:
        rows = reader.read_rows(ids, valid)
        assert not rows[7].any()
        np.testing.assert_array_equal(rows[valid], e4m3_round_trip(table)[ids[valid]])
        with pytest.raises(IndexError):
            reader.read_rows(np.full((1, 4), 36))
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_rows(ids)


def test_e4m3_round_trip_picks_the_nearest_representable_value():
    x = np.random.default_rng(1).standard_normal((50, 96)).astype("f4") * np.logspace(-6, 0, 96, dtype="f4")
    x[0] = 0
    grid = np.unique(E4M3_VALUES[np.isfinite(E4M3_VALUES)]).astype("f8")
    scale = np.maximum(np.abs(x).max(1, keepdims=True), 1e-12) / 448
    target = (x / scale).astype("f8")
    best = np.abs(target[..., None] - grid).min(-1)
    actual = (e4m3_round_trip(x) / scale).astype("f8")
    assert np.abs(np.abs(actual - target) - best).max() < 1e-4
    ties = np.array([448, 8.5, 9.5, 17, 19], "f4")
    np.testing.assert_array_equal(e4m3_round_trip(ties), [448, 8, 10, 16, 20])


def test_q8_0_encoder_decodes_with_the_gguf_codec():
    x = np.random.default_rng(0).standard_normal((5, 96)).astype("f4")
    x[1, :32] = 0
    assert_q8(dequantize_gguf_data(quantize_q8_0(x), Q.Q8_0), x)


def test_nibbles_reject_out_of_range():
    with pytest.raises(ValueError):
        quantize_nibbles(np.array([8, 0]))


def test_incomplete_or_unsupported_checkpoints_fail_by_name(tmp_path):
    checkpoint(tmp_path, drop=("model.layers.2.mlp.gate.weight",))
    with pytest.raises(MissingTensorError, match="layers.2.mlp.gate"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
    bad = config()
    bad["text_config"]["gated_mla"] = False
    checkpoint(tmp_path, bad)
    with pytest.raises(Hy4CheckpointError, match="gated_mla"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
    checkpoint(tmp_path)
    shard = tmp_path / "model-1.safetensors"
    shard.write_bytes(shard.read_bytes()[:-8])
    with pytest.raises(Hy4CheckpointError, match="truncated"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
