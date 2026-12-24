"""Synthetic Hy4.1 Flash checkpoints with every tensor kind of the published one."""
from __future__ import annotations

import json
import struct

import numpy as np

from hipengine.loading.hy4_safetensors import ARCHITECTURE
from hipengine.quant.mxfp import E4M3_VALUES
from hipengine.tokenization.gguf import _HY4_SPLITS, bytes_to_unicode

HIDDEN, LATENT, FF, EXPERTS, VOCAB, HC = 128, 512, 512, 24, 64, 4
SIZES = {"2": [[5, 7], [11, 13]]}


def config():
    rope = {"rope_type": "default", "mrope_section": [12, 10, 10]}
    return {
        "architectures": [ARCHITECTURE], "model_type": "hy_v4_flash", "image_token_id": 60, "video_token_id": 61,
        "text_config": {
            "num_hidden_layers": 3, "hidden_size": HIDDEN, "vocab_size": VOCAB, "max_position_embeddings": 4096,
            "hc_mult": HC, "rms_norm_eps": 1e-5, "hc_eps": 1e-6, "hc_magnitude": 2.0, "q_lora_rank": 64,
            "kv_lora_rank": 128, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
            "swa_qk_nope_head_dim": 32, "swa_qk_rope_head_dim": 32, "swa_v_head_dim": 64,
            "num_attention_heads": 2, "swa_num_attention_heads": 4, "sliding_window": 8,
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse"], "first_k_dense_replace": 1,
            "rope_parameters": {"sliding_attention": {**rope, "rope_theta": 1e4},
                                "deepseek_sparse_attention": {**rope, "rope_theta": 1e7}},
            "index_n_heads": 2, "index_head_dim": 64, "index_topk": 256, "compressed_indexer_compress_ratio": 4,
            "intermediate_size": 256, "n_shared_experts": 1, "n_routed_experts": EXPERTS, "num_experts_per_tok": 4,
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
    full("model.hc_head.hc_head_base", HC)
    full("model.hc_head.hc_head_fn", HC, HC * HIDDEN)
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
        half(a + "kv_a_proj_with_mqa.weight", 160, HIDDEN)
        half(a + "kv_a_layernorm.weight", 128)
        half(a + "kv_b_proj.weight", heads * 96, 128)
        full(a + "learnable_sink_param", heads)
        for site in ("attn", "mlp"):
            h = p + f"hc_{site}_layer.hc_pre."
            full(h + "hc_base", 2 * HC)
            full(h + "hc_fn", 2 * HC, HC * HIDDEN)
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
    for h in range(HC):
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


def tokenizer_files(path):
    """A 64-token byte vocabulary with the published tokenizer's structure."""
    symbols = bytes_to_unicode()
    pieces = [symbols[b] for b in b" abcdefghijklmnopqrstuvwxyz0123456789.,!?ABCDEFGHIJKLMNOPQR"]
    special = VOCAB - len(pieces)
    added = [{"id": len(pieces) + i, "content": f"<s{i}>", "special": i != 1} for i in range(special)]
    splits = [{"type": "Split", "pattern": {"Regex": p.replace(chr(92) + chr(34), chr(34))}, "behavior": "Isolated"} for p in _HY4_SPLITS]
    (path / "tokenizer.json").write_text(json.dumps({
        "added_tokens": added, "pre_tokenizer": {"type": "Sequence", "pretokenizers": splits},
        "model": {"type": "BPE", "vocab": {p: i for i, p in enumerate(pieces)}, "merges": []}}))
    (path / "generation_config.json").write_text(json.dumps({"eos_token_id": len(pieces), "pad_token_id": 3}))
    (path / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}")
