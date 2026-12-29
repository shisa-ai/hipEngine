"""A tiny two-shard NemoChonk GGUF in the ternary release's formats, with random weights."""
from __future__ import annotations

import struct
from dataclasses import replace
from pathlib import Path

import numpy as np

from hipengine.loading.nemochonk import (
    expected_nemochonk_mtp_tensors, expected_nemochonk_tensors, expected_nemochonk_vision_tensors)
from hipengine.loading.nemochonk_gguf import (
    _MTP, _MTP_SHORTCUT, _VISION, _VISION_LAYER, EXPERT_STACKS, gguf_tensor_names, nemochonk_spec_from_gguf)
from hipengine.generation.nemochonk_multimodal import PIXTRAL_MEAN, PIXTRAL_STD
from hipengine.models.nemochonk import NemochonkMTPConfig, NemochonkVisionConfig
from hipengine.quant.gguf import quant_layout
from hipengine.tokenization.gguf import bytes_to_unicode

F32, Q6_K, BF16, MXFP4, U27_1, T3_2, U9_2 = 0, 14, 30, 39, 66, 67, 73
PATTERN = "M-M*EME"
WIDTHS = (512, 1024, 8192)


def tiny_metadata() -> dict:
    symbols = [(s, PATTERN[i + 1:i + 2]) for i, s in enumerate(PATTERN) if s in "M*"]
    arch = {
        "block_count": len(symbols), "context_length": 4096, "embedding_length": 512, "vocab_size": 512,
        "feed_forward_length": [{"-": 1024, "E": 1024}.get(ffn, 0) for _, ffn in symbols],
        "attention.head_count": 32, "attention.head_count_kv": [int(s == "*") for s, _ in symbols],
        "attention.key_length": 256, "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6,
        "hybrid_layer_pattern": PATTERN, "wide_residual.count": 3, "wide_residual.max_forget": 0.1,
        "activation_tanh_clamp": 16.0, "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 8,
        "ssm.time_step_rank": 8, "ssm.inner_size": 512, "ssm.householder_count": 3, "ssm.decay_lower_bound": -20.0,
        "attention.indexer.head_count": 8, "attention.indexer.key_length": 128, "attention.indexer.top_k": 16,
        "attention.indexer.types": [s == "*" for s, _ in symbols], "fp8_kv_cache": True, "fp8_indexer": True,
        "expert_count": 16, "expert_used_count": 4, "expert_feed_forward_length": 1024, "expert_shared_count": 1,
        "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2,
        "expert_latent_length": 512, "expert_bias_on_logits": True,
    }
    return {"general.architecture": "mistral-large5", **{f"mistral-large5.{k}": v for k, v in arch.items()}}


def tiny_tokenizer() -> dict:
    """256 control tokens and the 256 bytes."""
    names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
             "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]",
             "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG_BREAK]", "[IMG_END]"]
    names += [f"<SPECIAL_{i}>" for i in range(len(names), 256)]
    prefix = "tokenizer.ggml."
    return {prefix + "model": "gpt2", prefix + "pre": "tekken-num3", prefix + "bos_token_id": 1,
            prefix + "eos_token_id": 2, prefix + "padding_token_id": 11, prefix + "unknown_token_id": 0,
            prefix + "tokens": names + [bytes_to_unicode()[i] for i in range(256)],
            prefix + "token_type": [3] * 256 + [1] * 256}


def short(values) -> np.ndarray:
    """FP32 values that BF16 represents, as the release's router and convolution weights."""
    return (np.asarray(values, "<f4").view("<u4") & 0xFFFF0000).view("<f4")


def packed(rng, kind: int, rows: int, width: int) -> np.ndarray:
    """Random stored rows whose decoded values are near 1 / sqrt(width)."""
    layout = quant_layout(kind)
    raw = rng.integers(0, 256, (rows, width // layout.block_size, layout.type_size), dtype=np.uint8)
    rms = width ** -0.5

    def half(values):
        return np.asarray(values, "<f2").reshape(-1, 1).view(np.uint8).reshape(*raw.shape[:2], 2)

    if kind == U27_1:
        raw[..., :2] = half(rng.uniform(0.8, 1.2, raw.shape[:2]) * rms / 7.8)
    elif kind == Q6_K:
        raw[..., 192:208] = rng.integers(20, 60, (*raw.shape[:2], 16))
        raw[..., 208:] = half(rng.uniform(0.8, 1.2, raw.shape[:2]) * rms / 700)
    else:
        groups, unit = (4, 0.82) if kind == T3_2 else (2, 2.6)
        k = round(328 + 32 * np.log2(rms / unit))
        raw[..., :groups] = rng.integers(k - 8, k + 9, (*raw.shape[:2], groups))
    return raw.reshape(rows, -1)


def tiny_tensors(metadata: dict, seed: int = 0) -> tuple[dict, dict]:
    """``{name: (type, ggml shape, bytes)}`` and the rotated weights' blocks."""
    rng, spec = np.random.default_rng(seed), nemochonk_spec_from_gguf(metadata)
    tensors, rotated = {}, {}

    def put(name, kind, shape, raw):
        tensors[name] = (kind, tuple(reversed(shape)), np.ascontiguousarray(raw).tobytes())

    def block_of(name):
        wide = ("ffn_down.", "ffn_down_exps", "ffn_down_shexp")
        return 1024 if any(w in name for w in wide) or name in sparse_outputs else 512

    sparse_outputs = {f"blk.{b}.attn_output.weight" for b in spec.full_attention_block_ids}
    shapes = expected_nemochonk_tensors(spec)
    for ours, name in gguf_tensor_names(spec).items():
        shape = tuple(shapes[ours][1])
        if name in ("token_embd.weight", "output.weight"):
            put(name, Q6_K, shape, packed(rng, Q6_K, *shape))
        elif len(shape) == 1:
            if name.endswith("ssm_a"):
                value = -np.exp(rng.uniform(-3, 1, shape))
            elif "norm" in name and name.endswith("weight"):
                value = rng.uniform(0.7, 1.3, shape)
            else:
                value = rng.normal(0, 0.5, shape)
            put(name, F32, shape, value.astype("<f4"))
        elif any(part in name for part in ("ssm_", "indexer.")):
            value = rng.normal(0, shape[-1] ** -0.5, shape).astype("<f4")
            put(name, BF16, shape, (value.view("<u4") >> 16).astype("<u2"))
        elif "gate_inp" in name:
            put(name, F32, shape, short(rng.normal(0, shape[-1] ** -0.5, shape)))
        else:
            put(name, U27_1, shape, packed(rng, U27_1, *shape))
            rotated[name] = block_of(name)
    for block in spec.blocks:
        stem = f"blk.{block.index}."
        if block.is_gdp:
            shape = (spec.gdp_conv_dim, spec.gdp_conv_kernel)
            put(stem + "ssm_conv1d.weight", F32, shape, short(rng.normal(0, 0.6, shape)))
        if not block.is_moe:
            continue
        for projection, stack in EXPERT_STACKS.items():
            latent, inner = spec.expert_latent_dim, spec.expert_hidden_dim
            n, k = (inner, latent) if projection == "w1" else (latent, inner)
            order = rng.permutation(spec.num_experts)
            for suffix, tier, kind, ids in (("", "lo", T3_2, order[3:]), ("_hi", "hi", U9_2, order[:3])):
                name = f"{stem}ffn_{stack}_exps{suffix}"
                put(f"{name}.weight", kind, (len(ids), n, k), packed(rng, kind, len(ids) * n, k))
                put(f"{name}.scale", F32, (len(ids), n), rng.uniform(0.7, 1.3, (len(ids), n)).astype("<f4"))
                rotated[f"{name}.weight"] = block_of(f"{name}.weight")
                rows = np.full(spec.num_experts, -1, "<f4")
                rows[ids] = np.arange(len(ids))
                put(f"{stem}ffn_{stack}_map_{tier}.weight", F32, (spec.num_experts, 1), rows)
    return tensors, rotated


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(value) -> tuple[int, bytes]:
    if isinstance(value, (bool, np.bool_)):
        return 7, struct.pack("<?", value)
    if isinstance(value, (int, np.integer)):
        return 5, struct.pack("<i", value)
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        return 8, _string(value)
    items = [_value(item) for item in value]
    return 9, struct.pack("<IQ", items[0][0], len(items)) + b"".join(raw for _, raw in items)


def write_gguf(path: Path, metadata: dict, tensors: dict) -> None:
    head, body = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))), bytearray()
    for key, value in metadata.items():
        kind, raw = _value(value)
        head += _string(key) + struct.pack("<I", kind) + raw
    for name, (kind, shape, raw) in tensors.items():
        body += bytes(-len(body) % 32)
        head += _string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, len(body))
        body += raw
    path.write_bytes(bytes(head) + bytes(-len(head) % 32) + bytes(body))


def write_tiny_nemochonk_gguf(folder: Path, *, seed: int = 0, drop: str | None = None, **settings) -> Path:
    """``settings`` replace architecture values, with ``__`` for a dot."""
    folder.mkdir(parents=True, exist_ok=True)
    metadata = tiny_metadata() | {f"mistral-large5.{k.replace('__', '.')}": v for k, v in settings.items()}
    tensors, rotated = tiny_tensors(metadata, seed)
    tensors.pop(drop, None)
    signs = np.random.default_rng(seed + 1).choice([-1, 1], sum(WIDTHS))
    prefix = "prism.hadamard."
    metadata |= tiny_tokenizer() | {
        prefix + "version": 3, prefix + "transform": "normalized-sylvester-walsh-hadamard",
        prefix + "axis": "input-last-dimension", prefix + "sign_mode": "explicit", prefix + "block_size": 512,
        prefix + "weight_names": list(rotated), prefix + "block_sizes": list(rotated.values()),
        prefix + "sign_widths": list(WIDTHS), prefix + "sign_values": signs.tolist()}
    names = list(tensors)
    half = len(names) // 2
    for i, part in enumerate((names[:half], names[half:])):
        split = {"split.no": i, "split.count": 2, "split.tensors.count": len(names)}
        write_gguf(folder / f"tiny-0000{i + 1}-of-00002.gguf", {**(metadata if i == 0 else {}), **split},
                   {name: tensors[name] for name in part})
    return folder


def write_tiny_mtp_gguf(path: Path, *, seed: int = 5, shortcut: bool = False, drop: str | None = None,
                        model: dict | None = None, **settings) -> Path:
    """A draft head for ``write_tiny_nemochonk_gguf`` in a file of its own. ``model`` are that model's settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    spec = nemochonk_spec_from_gguf(
        tiny_metadata() | {f"mistral-large5.{k.replace('__', '.')}": v for k, v in (model or {}).items()})
    config = NemochonkMTPConfig(1, 3, True, shortcut, "megatron", spec.index_topk, 8, 128, 1e-6, True, False,
                                1e-10, 1e-10, 0.0)
    metadata = {
        "block_count": len(spec.blocks) + 1, "nextn_predict_layers": 1, "expert_used_count": spec.num_experts_per_tok,
        "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2,
        "router_bias_space": "logit", "attention.head_count": spec.num_attention_heads,
        "attention.layer_norm_epsilon": 1e-6, "attention.indexer.head_count": 8, "attention.indexer.key_length": 128,
        "attention.indexer.top_k": spec.index_topk,
    } | {k.replace("__", "."): v for k, v in settings.items()}
    shapes = expected_nemochonk_mtp_tensors(replace(spec, mtp=config))
    tensors = {}
    for ours, theirs in (_MTP | (_MTP_SHORTCUT if shortcut else {})).items():
        kind, shape = shapes[ours]
        name = f"blk.{len(spec.blocks)}.{theirs}"
        if kind == "mxfp4":
            count, rows, half = shape
            raw = rng.integers(0, 256, (count, rows, half // 16, 17), dtype=np.uint8)
            raw[..., 0] = rng.integers(119, 123, raw.shape[:-1])
            tensors[name] = (MXFP4, (half * 2, rows, count), raw.tobytes())
            continue
        if len(shape) > 1:
            value = rng.normal(0, shape[-1] ** -0.5, shape)
        else:
            value = rng.uniform(0.7, 1.3, shape) if "norm" in name and name.endswith("weight") else rng.normal(0, 0.1, shape)
        value = value.astype("<f4")
        plain = "exp_probs_b" in name
        tensors[name] = (F32 if plain else BF16, tuple(reversed(shape)),
                         value.tobytes() if plain else (value.view("<u4") >> 16).astype("<u2").tobytes())
    tensors.pop(drop, None)
    write_gguf(path, {"general.architecture": "nemochonk", **{f"nemochonk.{k}": v for k, v in metadata.items()}}, tensors)
    return path


def write_tiny_vision_gguf(path: Path, *, seed: int = 9, drop: str | None = None, **settings) -> Path:
    """A vision tower for ``write_tiny_nemochonk_gguf`` in a file of its own."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    config = NemochonkVisionConfig(32, 2, 4, 48, 2, 2, 16, 16, 3, 10000.0, 10, 20, 21, "patch_merge", True, False, True)
    metadata = {
        "projector_type": "pixtral", "use_silu": True, "rope.freq_base": config.rope_theta,
        "vision.projection_dim": 512, "vision.image_size": config.image_size, "vision.patch_size": config.patch_size,
        "vision.embedding_length": config.hidden_size, "vision.feed_forward_length": config.intermediate_size,
        "vision.block_count": config.num_hidden_layers, "vision.attention.head_count": config.num_attention_heads,
        "vision.attention.layer_norm_epsilon": 1e-5, "vision.spatial_merge_size": config.spatial_merge_size,
        "vision.image_mean": [float(v) for v in PIXTRAL_MEAN], "vision.image_std": [float(v) for v in PIXTRAL_STD],
    } | {k.replace("__", "."): v for k, v in settings.items()}
    names = _VISION | {f"vision_encoder.transformer.layers.{layer}.{a}.weight": f"v.blk.{layer}.{b}.weight"
                       for layer in range(config.num_hidden_layers) for a, b in _VISION_LAYER.items()}
    shapes = expected_nemochonk_vision_tensors(config) | {
        "vision_language_adapter.w_in.weight": (512, config.hidden_size),
        "vision_language_adapter.w_out.weight": (512, 512)}
    tensors = {}
    for ours, shape in shapes.items():
        width = int(np.prod(shape[1:]))
        value = rng.normal(0, width ** -0.5, shape) if len(shape) > 1 else rng.uniform(0.7, 1.3, shape)
        bits = (value.astype("<f4").view("<u4") >> 16).astype("<u2")
        tensors[names[ours]] = (BF16, tuple(reversed(shape)), bits.tobytes())
    tensors.pop(drop, None)
    write_gguf(path, {"general.architecture": "clip", **{f"clip.{k}": v for k, v in metadata.items()}}, tensors)
    return path
