"""Tiny synthetic NemoChonk checkpoint fixture for unit and GPU tests."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.loading.nemochonk import float32_to_bf16_bits, round_bf16
from hipengine.models.nemochonk import (
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
    parse_nemochonk_spec,
)

TINY_PATTERN = "M-M*E"


def tiny_params(
    *,
    pattern: str = TINY_PATTERN,
    dim: int = 64,
    head_dim: int = 16,
    heads: int = 4,
    kv_heads: int = 1,
    hidden_dim: int = 128,
    vocab_size: int = 256,
    gdp_qk_heads: int = 2,
    gdp_qk_head_dim: int = 16,
    gdp_v_head_dim: int = 8,
    gdp_householder: int = 2,
    num_experts: int = 8,
    experts_per_tok: int = 2,
    expert_hidden_dim: int = 64,
    expert_latent_dim: int = 32,
    index_topk: int = 8,
    index_heads: int = 2,
    index_head_dim: int = 8,
    max_position_embeddings: int = 1024,
    with_mtp: bool = False,
    fp8_indexer: bool = False,
    fp8_kv_cache: bool = False,
    mtp_fp8_indexer: bool | None = None,
    mtp_fp8_kv_cache: bool | None = None,
    with_vision: bool = False,
) -> dict[str, Any]:
    if mtp_fp8_indexer is None:
        mtp_fp8_indexer = fp8_indexer
    if mtp_fp8_kv_cache is None:
        mtp_fp8_kv_cache = fp8_kv_cache
    blocks, _ = parse_hybrid_layer_pattern(pattern)
    sharing = []
    for ch in pattern:
        if ch in "M*":
            if ch == "*":
                sharing.append("full")
            else:
                sharing.append("off")
        else:
            sharing.append("off")
    return {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "rope_theta": 10000,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": max_position_embeddings,
        "ragged_attention": None,
        "nope": "nope",
        "softmax_tanh_gating": None,
        "llama_4_scaling": None,
        "q_lora_rank": None,
        "qk_rope_head_dim": None,
        "qk_nope_head_dim": None,
        "kv_lora_rank": None,
        "v_head_dim": None,
        "ssmax_scaling": False,
        "lerope": False,
        "dsa": {
            "topk": index_topk,
            "n_heads": index_heads,
            "head_dim": index_head_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": ",".join(sharing),
            "fp8_indexer": fp8_indexer,
            "fp8_kv_cache": fp8_kv_cache,
        },
        "yarn": None,
        "kv_sharing": None,
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": num_experts,
            "num_experts_per_tok": experts_per_tok,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.0,
            "expert_hidden_dim": expert_hidden_dim,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent_dim,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "vision_encoder": (
            {
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "intermediate_size": 12,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "mm_projector_id": "patch_merge",
                "spatial_merge_size": 2,
                "hidden_size": 8,
                "num_channels": 3,
                "image_size": 8,
                "max_image_size": 8,
                "patch_size": 2,
                "rope_theta": 10000.0,
                "add_pre_mm_projector_layer_norm": True,
                "adapter_bias": False,
                "projector_gelu_tanh_approximate": True,
            }
            if with_vision
            else None
        ),
        "mtp": (
            {
                "n_layers": 1,
                "depth": 3,
                "ragged_attention": None,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "dspark": None,
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": index_topk,
                    "n_heads": index_heads,
                    "head_dim": index_head_dim,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_indexer": mtp_fp8_indexer,
                    "fp8_kv_cache": mtp_fp8_kv_cache,
                },
            }
            if with_mtp
            else None
        ),
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_qk_heads,
            "n_v_heads": gdp_qk_heads,
            "qk_head_dim": gdp_qk_head_dim,
            "v_head_dim": gdp_v_head_dim,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": gdp_householder,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    payload = bytearray()
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)


def _quantize_mxfp4(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float matrix to packed E2M1 with E8M0 block scales."""

    rows, cols = values.shape
    if cols % 32:
        raise ValueError("MXFP4 test quantization needs columns divisible by 32")
    blocks = cols // 32
    reshaped = np.asarray(values, dtype=np.float32).reshape(rows, blocks, 32)
    amax = np.max(np.abs(reshaped), axis=-1)
    # E8M0 scale: 2^(ceil(log2(amax / 6))) so the largest magnitude fits E2M1.
    with np.errstate(divide="ignore"):
        exponent = np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int32)
    exponent = np.clip(exponent + 127, 0, 254)
    scale_values = np.ldexp(np.ones_like(exponent, dtype=np.float32), exponent - 127)
    normalized = reshaped / scale_values[..., None]
    candidates = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    flat = normalized.reshape(-1)
    codes = np.empty(flat.shape[0], dtype=np.uint8)
    for start in range(0, flat.shape[0], 1 << 16):
        part = flat[start:start + (1 << 16), None]
        codes[start:start + (1 << 16)] = np.argmin(np.abs(candidates - part), axis=1)
    codes = codes.reshape(rows, blocks, 32)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    packed = packed.reshape(rows, cols // 2)
    return packed, exponent.astype(np.uint8)


def tiny_nemochonk_weights(params: dict[str, Any], *, seed: int = 7) -> dict[str, np.ndarray]:
    """Return checkpoint-named arrays (BF16 values as float32 for test helpers)."""

    rng = np.random.default_rng(seed)
    dim = int(params["dim"])
    pattern = params["hybrid_layer_pattern"]
    blocks, sublayer_blocks = parse_hybrid_layer_pattern(pattern)
    spec = parse_nemochonk_spec(params)
    blocks = spec.blocks
    vocab = int(params["vocab_size"])
    gdp = params["gdp"]
    moe = params["moe"]
    dsa = params["dsa"]
    streams = int(params["residual"]["wide_residual"]["num_residuals"])
    q_dim = gdp["n_qk_heads"] * gdp["qk_head_dim"]
    k_dim = gdp["n_qk_heads"] * gdp["num_householder"] * gdp["qk_head_dim"]
    v_dim = gdp["n_v_heads"] * gdp["num_householder"] * gdp["v_head_dim"]
    out_dim = gdp["n_v_heads"] * gdp["v_head_dim"]
    q_width = int(params["n_heads"]) * int(params["head_dim"])
    kv_width = int(params["n_kv_heads"]) * int(params["head_dim"])
    index_width = int(dsa["n_heads"]) * int(dsa["head_dim"])

    def matrix(rows: int, cols: int, scale: float = 0.1) -> np.ndarray:
        return round_bf16((rng.standard_normal((rows, cols)) * scale).astype(np.float32))

    def vector(count: int, scale: float = 0.1) -> np.ndarray:
        return round_bf16((rng.standard_normal(count) * scale).astype(np.float32))

    weights: dict[str, np.ndarray] = {
        "tok_embeddings.weight": matrix(vocab, dim, 0.5),
        "norm.weight": round_bf16(1.0 + vector(dim, 0.05)),
        "output.weight": matrix(vocab, dim, 0.1),
        "wide_residual_readout.read_logit": vector(streams, 0.1),
    }
    for block in blocks:
        sub = block.sublayer
        prefix = f"layers.{sub}"
        weights[f"{prefix}.attention_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        for leaf in (
            "attention_connection.reader.read_logit",
            "attention_connection.writer.write_logit",
            "attention_connection.writer.discount.retention_logit",
        ):
            weights[f"{prefix}.{leaf}"] = vector(streams, 0.1)
        if block.is_gdp:
            weights[f"{prefix}.attention.wq.weight"] = matrix(q_dim, dim)
            weights[f"{prefix}.attention.wk.weight"] = matrix(k_dim, dim)
            weights[f"{prefix}.attention.wv.weight"] = matrix(v_dim, dim)
            weights[f"{prefix}.attention.wo_gate.weight"] = matrix(out_dim, dim)
            weights[f"{prefix}.attention.wo.weight"] = matrix(dim, out_dim)
            weights[f"{prefix}.attention.w_decay.weight"] = matrix(gdp["n_v_heads"], dim, 0.05)
            weights[f"{prefix}.attention.w_beta.weight"] = matrix(
                gdp["n_v_heads"] * gdp["num_householder"], dim, 0.05
            )
            weights[f"{prefix}.attention.q_conv1d.weight"] = matrix(q_dim, 4, 0.1)
            weights[f"{prefix}.attention.k_conv1d.weight"] = matrix(k_dim, 4, 0.1)
            weights[f"{prefix}.attention.v_conv1d.weight"] = matrix(v_dim, 4, 0.1)
            weights[f"{prefix}.attention.o_norm.weight"] = round_bf16(1.0 + vector(out_dim, 0.05))
            weights[f"{prefix}.attention.decay.A_log"] = round_bf16(
                np.log(np.linspace(0.1, 1.0, gdp["n_v_heads"]).astype(np.float32))
            )
            weights[f"{prefix}.attention.decay.dt_bias"] = vector(gdp["n_v_heads"], 0.1)
        else:
            weights[f"{prefix}.attention.wq.weight"] = matrix(q_width, dim)
            weights[f"{prefix}.attention.wk.weight"] = matrix(kv_width, dim)
            weights[f"{prefix}.attention.wv.weight"] = matrix(kv_width, dim)
            weights[f"{prefix}.attention.wo.weight"] = matrix(dim, q_width)
            if block.has_indexer:
                idx = f"{prefix}.attention.indexer"
                weights[f"{idx}.q_input_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
                weights[f"{idx}.q_input_norm.bias"] = vector(dim, 0.05)
                weights[f"{idx}.wq_b.weight"] = matrix(index_width, dim)
                weights[f"{idx}.wk.weight"] = matrix(int(dsa["head_dim"]), dim)
                weights[f"{idx}.weights_proj.weight"] = matrix(int(dsa["n_heads"]), dim)
                weights[f"{idx}.k_norm.weight"] = round_bf16(1.0 + vector(int(dsa["head_dim"]), 0.05))
                weights[f"{idx}.k_norm.bias"] = vector(int(dsa["head_dim"]), 0.05)
        if block.has_ffn:
            weights[f"{prefix}.ffn_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
            for leaf in (
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
            ):
                weights[f"{prefix}.{leaf}"] = vector(streams, 0.1)
            if block.ffn == "dense":
                inter = int(params["hidden_dim"])
                weights[f"{prefix}.ffn.ffn.w1.weight"] = matrix(inter, dim)
                weights[f"{prefix}.ffn.ffn.w2.weight"] = matrix(dim, inter)
            else:
                latent = int(moe["expert_latent_dim"])
                expert_hidden = int(moe["expert_hidden_dim"])
                shared_inter = expert_hidden * int(moe["num_shared_experts"])
                weights[f"{prefix}.shortcut_moe_pre_norm.weight"] = round_bf16(
                    1.0 + vector(dim, 0.05)
                )
                weights[f"{prefix}.shortcut_moe_reader.read_logit"] = vector(streams, 0.1)
                weights[f"{prefix}.gate.weight"] = matrix(int(moe["num_experts"]), dim, 0.05)
                weights[f"{prefix}.router_biases"] = vector(int(moe["num_experts"]), 0.05)
                weights[f"{prefix}.routed_expert_down_proj.weight"] = matrix(latent, dim)
                weights[f"{prefix}.routed_expert_norm.weight"] = round_bf16(
                    1.0 + vector(latent, 0.05)
                )
                weights[f"{prefix}.routed_expert_up_proj.weight"] = matrix(dim, latent)
                weights[f"{prefix}.shared_experts.w1.weight"] = matrix(shared_inter, dim)
                weights[f"{prefix}.shared_experts.w2.weight"] = matrix(dim, shared_inter)
                for expert in range(int(moe["num_experts"])):
                    w1 = (rng.standard_normal((expert_hidden, latent)) * 0.1).astype(np.float32)
                    w2 = (rng.standard_normal((latent, expert_hidden)) * 0.1).astype(np.float32)
                    packed1, scale1 = _quantize_mxfp4(w1)
                    packed2, scale2 = _quantize_mxfp4(w2)
                    weights[f"{prefix}.experts.{expert}.w1.weight"] = packed1
                    weights[f"{prefix}.experts.{expert}.w1.weight_scale"] = scale1
                    weights[f"{prefix}.experts.{expert}.w2.weight"] = packed2
                    weights[f"{prefix}.experts.{expert}.w2.weight_scale"] = scale2
    if params.get("vision_encoder"):
        vis = params["vision_encoder"]
        vh = int(vis["hidden_size"])
        vinter = int(vis["intermediate_size"])
        vpatch = int(vis["patch_size"])
        vmerge = int(vis["spatial_merge_size"])
        weights["vision_encoder.patch_conv.weight"] = matrix(
            vh, int(vis["num_channels"]) * vpatch * vpatch, 0.05
        ).reshape(vh, int(vis["num_channels"]), vpatch, vpatch)
        weights["vision_encoder.ln_pre.weight"] = round_bf16(1.0 + vector(vh, 0.05))
        weights["pre_mm_projector_norm.weight"] = round_bf16(1.0 + vector(vh, 0.05))
        weights["patch_merger.merging_layer.weight"] = matrix(vh, vh * vmerge * vmerge, 0.05)
        weights["vision_language_adapter.w_in.weight"] = matrix(dim, vh, 0.05)
        weights["vision_language_adapter.w_out.weight"] = matrix(dim, dim, 0.05)
        for layer in range(int(vis["num_hidden_layers"])):
            vp = f"vision_encoder.transformer.layers.{layer}"
            weights[f"{vp}.attention_norm.weight"] = round_bf16(1.0 + vector(vh, 0.05))
            weights[f"{vp}.ffn_norm.weight"] = round_bf16(1.0 + vector(vh, 0.05))
            for proj in ("wq", "wk", "wv", "wo"):
                weights[f"{vp}.attention.{proj}.weight"] = matrix(vh, vh, 0.05)
            weights[f"{vp}.feed_forward.w1.weight"] = matrix(vinter, vh, 0.05)
            weights[f"{vp}.feed_forward.w3.weight"] = matrix(vinter, vh, 0.05)
            weights[f"{vp}.feed_forward.w2.weight"] = matrix(vh, vinter, 0.05)
    if params.get("mtp"):
        mtp = params["mtp"]
        mtp_dsa = mtp["dsa"]
        mtp_prefix = "mtp_layers.0"
        weights["mtp_linear.weight"] = matrix(dim, 2 * dim, 0.05)
        weights["mtp_norm_e.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights["mtp_norm_h.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights["mtp_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights[f"{mtp_prefix}.attention_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights[f"{mtp_prefix}.ffn_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights[f"{mtp_prefix}.shortcut_moe_pre_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights[f"{mtp_prefix}.attention.wq.weight"] = matrix(q_width, dim)
        weights[f"{mtp_prefix}.attention.wk.weight"] = matrix(kv_width, dim)
        weights[f"{mtp_prefix}.attention.wv.weight"] = matrix(kv_width, dim)
        weights[f"{mtp_prefix}.attention.wo.weight"] = matrix(dim, q_width)
        idx = f"{mtp_prefix}.attention.indexer"
        idx_width = int(mtp_dsa["n_heads"]) * int(mtp_dsa["head_dim"])
        weights[f"{idx}.q_input_norm.weight"] = round_bf16(1.0 + vector(dim, 0.05))
        weights[f"{idx}.q_input_norm.bias"] = vector(dim, 0.05)
        weights[f"{idx}.wq_b.weight"] = matrix(idx_width, dim)
        weights[f"{idx}.wk.weight"] = matrix(int(mtp_dsa["head_dim"]), dim)
        weights[f"{idx}.weights_proj.weight"] = matrix(int(mtp_dsa["n_heads"]), dim)
        weights[f"{idx}.k_norm.weight"] = round_bf16(1.0 + vector(int(mtp_dsa["head_dim"]), 0.05))
        weights[f"{idx}.k_norm.bias"] = vector(int(mtp_dsa["head_dim"]), 0.05)
        latent = int(moe["expert_latent_dim"])
        expert_hidden = int(moe["expert_hidden_dim"])
        shared_inter = expert_hidden * int(moe["num_shared_experts"])
        weights[f"{mtp_prefix}.gate.weight"] = matrix(int(moe["num_experts"]), dim, 0.05)
        weights[f"{mtp_prefix}.router_biases"] = vector(int(moe["num_experts"]), 0.05)
        weights[f"{mtp_prefix}.routed_expert_down_proj.weight"] = matrix(latent, dim)
        weights[f"{mtp_prefix}.routed_expert_norm.weight"] = round_bf16(1.0 + vector(latent, 0.05))
        weights[f"{mtp_prefix}.routed_expert_up_proj.weight"] = matrix(dim, latent)
        weights[f"{mtp_prefix}.shared_experts.w1.weight"] = matrix(shared_inter, dim)
        weights[f"{mtp_prefix}.shared_experts.w2.weight"] = matrix(dim, shared_inter)
        for expert in range(int(moe["num_experts"])):
            w1 = (rng.standard_normal((expert_hidden, latent)) * 0.1).astype(np.float32)
            w2 = (rng.standard_normal((latent, expert_hidden)) * 0.1).astype(np.float32)
            packed1, scale1 = _quantize_mxfp4(w1)
            packed2, scale2 = _quantize_mxfp4(w2)
            weights[f"{mtp_prefix}.experts.{expert}.w1.weight"] = packed1
            weights[f"{mtp_prefix}.experts.{expert}.w1.weight_scale"] = scale1
            weights[f"{mtp_prefix}.experts.{expert}.w2.weight"] = packed2
            weights[f"{mtp_prefix}.experts.{expert}.w2.weight_scale"] = scale2
    return weights


def write_tiny_nemochonk_checkpoint(
    directory: Path,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 7,
) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
    """Write params.json, one consolidated shard, index, and a tiny Tekken file."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    params = tiny_params() if params is None else params
    weights = tiny_nemochonk_weights(params, seed=seed)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name, value in weights.items():
        if name.endswith(".router_biases"):
            array = np.ascontiguousarray(value, dtype=np.float32)
            tensors[name] = ("F32", array.shape, array.tobytes())
        elif value.dtype == np.uint8:
            array = np.ascontiguousarray(value, dtype=np.uint8)
            tensors[name] = ("U8", array.shape, array.tobytes())
        else:
            array = np.ascontiguousarray(value, dtype=np.float32)
            bits = float32_to_bf16_bits(array)
            tensors[name] = ("BF16", array.shape, bits.tobytes())
    shard_name = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(directory / shard_name, tensors)
    index = {
        "metadata": {"total_size": sum(len(raw) for _, _, raw in tensors.values())},
        "weight_map": {name: shard_name for name in tensors},
    }
    (directory / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (directory / "consolidated.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    write_tiny_tekken(directory, vocab_size=int(params["vocab_size"]))
    return directory, params, weights


def write_tiny_tekken(directory: Path, *, vocab_size: int = 256) -> Path:
    """Write a byte-level Tekken file with the standard special-token ranks."""

    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 14, "token_str": "[PREFIX]", "is_control": True},
        {"rank": 15, "token_str": "[MIDDLE]", "is_control": True},
        {"rank": 16, "token_str": "[SUFFIX]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": True},
        {"rank": 35, "token_str": "[/THINK]", "is_control": True},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    num_special = 1000
    vocab = []
    for index in range(256):
        vocab.append(
            {
                "rank": index,
                "token_bytes": base64.b64encode(bytes([index])).decode("ascii"),
                "token_str": None,
            }
        )
    data = {
        "config": {
            "pattern": r"(?s).",
            "num_vocab_tokens": 256 + num_special,
            "default_vocab_size": 256 + num_special,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            }
        },
    }
    path = Path(directory) / "tekken.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


__all__ = [
    "TINY_PATTERN",
    "tiny_nemochonk_weights",
    "tiny_params",
    "write_tiny_nemochonk_checkpoint",
    "write_tiny_tekken",
]
