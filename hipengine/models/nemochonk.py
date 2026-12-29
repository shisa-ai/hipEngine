"""Mistral Large 5 / NemoChonk model plugin metadata and weight-name mapping.

The checkpoint uses Mistral's consolidated ``params.json`` layout: ``layers.N``
is the *sublayer* index in ``hybrid_layer_pattern`` (72 characters), while the
decoder has 40 blocks (one per ``M`` or ``*`` mixer).  FFN tensors are named
with their block's mixer sublayer index.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from hipengine.models.registry import register_model
from hipengine.speculative.serving import (
    SpeculativeMTPServingDecision,
    SpeculativeMTPServingImplementation,
    SpeculativeMTPServingKey,
    resolve_speculative_mtp_serving_plan,
    unsupported_contract,
)

NEMOCHONK_NAME = "nemochonk"
NEMOCHONK_ARCHITECTURES = (
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "mistral-large5",
)
NEMOCHONK_DEFAULT_QUANT = "mxfp4_mxfp8_bf16"
NEMOCHONK_TERNARY_QUANT = "gguf_ternary"

_MIXER_SYMBOLS = {"M": "gdp", "*": "sparse_mqa"}
_FFN_SYMBOLS = {"-": "dense", "E": "moe"}
_SHARING_MODES = {"full": "full", "shared": "shared", "off": "off"}


class NemochonkCapabilityMiss(ValueError):
    """The checkpoint declares a NemoChonk variant this implementation cannot run."""


@dataclass(frozen=True)
class NemochonkBlockSpec:
    """One decoder block: one mixer plus at most one feed-forward."""

    index: int
    sublayer: int
    mixer: str
    ffn: str
    has_indexer: bool
    indexer_sharing: str

    @property
    def is_gdp(self) -> bool:
        return self.mixer == "gdp"

    @property
    def is_sparse_mqa(self) -> bool:
        return self.mixer == "sparse_mqa"

    @property
    def has_ffn(self) -> bool:
        return self.ffn != "none"

    @property
    def is_moe(self) -> bool:
        return self.ffn == "moe"


@dataclass(frozen=True)
class NemochonkMTPConfig:
    n_layers: int
    depth: int
    is_moe: bool
    shortcut_moe: bool
    norm_strategy: str
    dsa_topk: int
    dsa_n_heads: int
    dsa_head_dim: int
    dsa_norm_eps: float
    dsa_fp8_indexer: bool
    dsa_fp8_kv_cache: bool
    dsa_q_amax_floor: float
    dsa_k_amax_floor: float
    dsa_fp8_kv_cache_scale_floor: float


@dataclass(frozen=True)
class NemochonkVisionConfig:
    """Pixtral vision tower, patch-merge projector and language adapter."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    patch_size: int
    spatial_merge_size: int
    image_size: int
    max_image_size: int
    num_channels: int
    rope_theta: float
    image_token_id: int
    image_break_token_id: int
    image_end_token_id: int
    mm_projector_id: str
    add_pre_mm_projector_layer_norm: bool
    adapter_bias: bool
    projector_gelu_tanh_approximate: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_merge_size(self) -> int:
        return self.patch_size * self.spatial_merge_size


@dataclass(frozen=True)
class NemochonkSpec:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tied_embeddings: bool
    pattern: str
    blocks: tuple[NemochonkBlockSpec, ...]
    # GDP linear attention
    gdp_qk_heads: int
    gdp_v_heads: int
    gdp_qk_head_dim: int
    gdp_v_head_dim: int
    gdp_conv_kernel: int
    gdp_num_householder: int
    gdp_decay_lower_bound: float | None
    # wide residuals
    num_residual_streams: int
    wide_residual_max_forget: float
    # latent MoE
    num_experts: int
    num_experts_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: int
    expert_latent_dim: int
    router_bias_space: str
    use_load_balancing_bias: bool
    scoring_func: str
    # DSA sparse attention
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    indexer_norm_eps: float
    dsa_fp8_indexer: bool
    dsa_fp8_kv_cache: bool
    dsa_fp8_indexer_q_amax_floor: float
    dsa_fp8_indexer_k_amax_floor: float
    dsa_fp8_kv_cache_scale_floor: float
    # activation
    activation_clamp_scale: float
    # MTP
    mtp: NemochonkMTPConfig | None
    # vision declared by the checkpoint
    vision_declared: bool
    # raw checkpoint sublayer -> block mapping
    sublayer_blocks: tuple[int, ...]
    # parsed Pixtral vision config when the checkpoint declares one
    vision: NemochonkVisionConfig | None = None

    @property
    def gdp_q_dim(self) -> int:
        return self.gdp_qk_heads * self.gdp_qk_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.gdp_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim

    @property
    def gdp_v_dim(self) -> int:
        return self.gdp_v_heads * self.gdp_num_householder * self.gdp_v_head_dim

    @property
    def gdp_output_dim(self) -> int:
        return self.gdp_v_heads * self.gdp_v_head_dim

    @property
    def gdp_conv_dim(self) -> int:
        return self.gdp_q_dim + self.gdp_k_dim + self.gdp_v_dim

    @property
    def q_width(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def full_attention_block_ids(self) -> tuple[int, ...]:
        return tuple(block.index for block in self.blocks if block.is_sparse_mqa)

    @property
    def gdp_block_ids(self) -> tuple[int, ...]:
        return tuple(block.index for block in self.blocks if block.is_gdp)

    @property
    def indexer_block_ids(self) -> tuple[int, ...]:
        return tuple(block.index for block in self.blocks if block.has_indexer)

    def layer_sequence(self) -> tuple[str, ...]:
        """Return the per-block primitive layer keys in execution order."""

        sequence = ["embed", "wide_residual_streams"]
        for block in self.blocks:
            sequence.append("gdp" if block.is_gdp else "sparse_mqa")
            if block.ffn == "dense":
                sequence.append("dense_ffn")
            elif block.ffn == "moe":
                sequence.append("latent_moe")
        sequence.extend(("wide_residual_readout", "rmsnorm", "lm_head"))
        return tuple(sequence)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[NemochonkBlockSpec], list[int]]:
    """Parse ``hybrid_layer_pattern`` into block specs and sublayer->block map.

    Each block starts at an ``M`` or ``*`` mixer.  A following ``-`` or ``E``
    belongs to that mixer as its FFN; two consecutive mixers leave the first
    block with no FFN.
    """

    if not isinstance(pattern, str) or not pattern:
        raise NemochonkCapabilityMiss("hybrid_layer_pattern must be a non-empty string")
    mixers: list[tuple[str, int]] = []
    ffns: list[str] = []
    sublayer_blocks: list[int] = []
    block = -1
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            block += 1
            mixers.append((_MIXER_SYMBOLS[symbol], index))
            ffns.append("none")
            sublayer_blocks.append(block)
        elif symbol in _FFN_SYMBOLS:
            if block < 0:
                raise NemochonkCapabilityMiss(
                    f"hybrid_layer_pattern {pattern!r} starts with FFN symbol {symbol!r}"
                )
            if ffns[block] != "none":
                raise NemochonkCapabilityMiss(
                    f"hybrid_layer_pattern {pattern!r} has two FFNs for block {block}"
                )
            ffns[block] = _FFN_SYMBOLS[symbol]
            sublayer_blocks.append(block)
        else:
            raise NemochonkCapabilityMiss(
                f"hybrid_layer_pattern {pattern!r} has unknown symbol {symbol!r} at {index}"
            )
    blocks = [
        NemochonkBlockSpec(
            index=block_index,
            sublayer=sublayer,
            mixer=mixer,
            ffn=ffn,
            has_indexer=False,
            indexer_sharing="off",
        )
        for block_index, ((mixer, sublayer), ffn) in enumerate(zip(mixers, ffns, strict=True))
    ]
    return blocks, sublayer_blocks


def _require(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise NemochonkCapabilityMiss(f"params.json is missing required field {key!r}")
    return mapping[key]


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return float(value)


def _nonnegative_floor(value: Any, name: str, *, default: float = 0.0) -> float:
    floor = float(default if value is None else value)
    if not math.isfinite(floor) or floor < 0.0:
        raise NemochonkCapabilityMiss(
            f"{name} must be a finite non-negative number, got {value!r}"
        )
    return floor


def _parse_sharing(dsa: Mapping[str, Any], pattern: str, blocks: Sequence[NemochonkBlockSpec]) -> list[NemochonkBlockSpec]:
    sharing = dsa.get("sharing")
    if sharing is None:
        # Without a sharing string every full-attention block owns an indexer.
        return [
            NemochonkBlockSpec(
                index=b.index,
                sublayer=b.sublayer,
                mixer=b.mixer,
                ffn=b.ffn,
                has_indexer=b.is_sparse_mqa,
                indexer_sharing="full" if b.is_sparse_mqa else "off",
            )
            for b in blocks
        ]
    modes = str(sharing).split(",")
    if len(modes) == 1 and len(pattern) > 1:
        modes = modes * len(pattern)
    if len(modes) != len(pattern):
        raise NemochonkCapabilityMiss(
            f"dsa.sharing has {len(modes)} entries for a {len(pattern)}-sublayer pattern"
        )
    mixer_modes = [modes[i] for i, ch in enumerate(pattern) if ch in _MIXER_SYMBOLS]
    result: list[NemochonkBlockSpec] = []
    for block, raw_mode in zip(blocks, mixer_modes, strict=True):
        mode = _SHARING_MODES.get(raw_mode)
        if mode is None:
            raise NemochonkCapabilityMiss(f"unknown dsa.sharing mode {raw_mode!r}")
        if block.mixer != "sparse_mqa" and mode != "off":
            raise NemochonkCapabilityMiss(
                f"dsa.sharing mode {raw_mode!r} on non-attention block {block.index}"
            )
        result.append(
            NemochonkBlockSpec(
                index=block.index,
                sublayer=block.sublayer,
                mixer=block.mixer,
                ffn=block.ffn,
                has_indexer=mode == "full",
                indexer_sharing=mode,
            )
        )
    return result


def parse_nemochonk_spec(config: Mapping[str, Any]) -> NemochonkSpec:
    """Validate a Mistral ``params.json`` mapping against this implementation."""

    if not isinstance(config, Mapping):
        raise NemochonkCapabilityMiss("NemoChonk config must be a JSON object")
    if config.get("ragged_attention") is not None:
        raise NemochonkCapabilityMiss("ragged_attention is not implemented")
    if config.get("yarn") is not None:
        raise NemochonkCapabilityMiss("yarn positional scaling is not implemented")
    if config.get("softmax_tanh_gating") is not None:
        raise NemochonkCapabilityMiss("softmax_tanh_gating is not implemented")
    if config.get("llama_4_scaling") is not None:
        raise NemochonkCapabilityMiss("llama_4_scaling is not implemented")
    if config.get("lerope"):
        raise NemochonkCapabilityMiss("lerope is not implemented")
    if config.get("dsa", {}).get("rope_head_dim", 0) not in (0, None):
        raise NemochonkCapabilityMiss("indexer rotary embeddings are not implemented")
    if config.get("layer_naming_convention", "megatron") != "megatron":
        raise NemochonkCapabilityMiss(
            f"unsupported layer_naming_convention {config.get('layer_naming_convention')!r}"
        )
    if config.get("ffn_type", "squared_relu") != "squared_relu":
        raise NemochonkCapabilityMiss(f"unsupported ffn_type {config.get('ffn_type')!r}")

    pattern = str(_require(config, "hybrid_layer_pattern"))
    raw_blocks, sublayer_blocks = parse_hybrid_layer_pattern(pattern)
    raw_n_layers = int(_require(config, "n_layers"))
    if raw_n_layers != len(pattern):
        raise NemochonkCapabilityMiss(
            f"n_layers={raw_n_layers} does not match {len(pattern)} pattern sublayers"
        )

    gdp = _require(config, "gdp")
    if int(gdp["n_v_heads"]) != int(gdp["n_qk_heads"]):
        raise NemochonkCapabilityMiss("GDP requires n_v_heads == n_qk_heads")
    if gdp.get("output_gate") != "mamba2":
        raise NemochonkCapabilityMiss(f"unsupported GDP output_gate {gdp.get('output_gate')!r}")
    decay = gdp.get("decay") or {}
    if decay.get("activation", "softplus") != "softplus":
        raise NemochonkCapabilityMiss(f"unsupported GDP decay activation {decay.get('activation')!r}")
    gdp_decay_lower_bound = _optional_float(
        decay.get("lower_bound", gdp.get("decay_lower_bound")), "gdp.decay.lower_bound"
    )

    moe = _require(config, "moe")
    if moe.get("route_every_n", 1) != 1:
        raise NemochonkCapabilityMiss("MoE route_every_n != 1 is not implemented")
    if int(moe.get("first_k_dense_replace", 0)) != 0:
        raise NemochonkCapabilityMiss("MoE first_k_dense_replace != 0 is not implemented")
    if moe.get("shortcut_moe_pos1") is not True:
        raise NemochonkCapabilityMiss("MoE requires shortcut_moe_pos1=true")
    if moe.get("expert_latent_rms_norm") is not True:
        raise NemochonkCapabilityMiss("MoE requires expert_latent_rms_norm=true")
    if int(moe.get("num_expert_groups", 1)) != 1 or int(moe.get("num_expert_groups_per_tok", 1)) != 1:
        raise NemochonkCapabilityMiss("group-limited MoE routing is not implemented")
    if moe.get("experts_fake_quant", "mxfp4") != "mxfp4":
        raise NemochonkCapabilityMiss(
            f"unsupported routed expert storage {moe.get('experts_fake_quant')!r}"
        )
    renorm = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
    scoring_func = "sigmoid" if renorm == "NORMALIZED_SIGMOID" else "softmax"
    if renorm not in ("NORMALIZED_SIGMOID", "WEIGHTS"):
        raise NemochonkCapabilityMiss(f"unsupported MoE renorm_strategy {renorm!r}")
    router_bias_space = str(moe.get("router_bias_space", "score"))
    if router_bias_space not in ("score", "logit"):
        raise NemochonkCapabilityMiss(f"unsupported router_bias_space {router_bias_space!r}")

    residual = _require(config, "residual")
    wide = residual.get("wide_residual") or {}
    if wide.get("wide_embedding"):
        raise NemochonkCapabilityMiss("wide_embedding=true is not implemented")
    if residual.get("residual_discount") is not None:
        raise NemochonkCapabilityMiss("residual_discount is not implemented")

    dsa = config.get("dsa") or {}
    if not dsa.get("topk"):
        raise NemochonkCapabilityMiss("dsa.topk is required")
    blocks = tuple(_parse_sharing(dsa, pattern, raw_blocks))

    vision_raw = config.get("vision_encoder")
    vision = vision_raw is not None
    vision_config = _parse_vision_config(vision_raw) if isinstance(vision_raw, Mapping) else None
    if vision and vision_config is None:
        raise NemochonkCapabilityMiss("vision_encoder must be a configuration object")
    mtp_raw = config.get("mtp")
    mtp: NemochonkMTPConfig | None = None
    if isinstance(mtp_raw, Mapping) and mtp_raw:
        mtp_dsa = mtp_raw.get("dsa") or dsa
        mtp = NemochonkMTPConfig(
            n_layers=int(mtp_raw.get("n_layers", 1)),
            depth=int(mtp_raw.get("depth", 3)),
            is_moe=bool(mtp_raw.get("is_moe", True)),
            shortcut_moe=bool(mtp_raw.get("shortcut_moe", False)),
            norm_strategy=str(mtp_raw.get("norm_strategy", "eagle")),
            dsa_topk=int(mtp_dsa.get("topk", dsa.get("topk", 0))),
            dsa_n_heads=int(mtp_dsa.get("n_heads", dsa.get("n_heads", 0))),
            dsa_head_dim=int(mtp_dsa.get("head_dim", dsa.get("head_dim", 0))),
            dsa_norm_eps=float(mtp_dsa.get("norm_eps", dsa.get("norm_eps", 1e-6))),
            dsa_fp8_indexer=bool(mtp_dsa.get("fp8_indexer", True)),
            dsa_fp8_kv_cache=bool(mtp_dsa.get("fp8_kv_cache", False)),
            dsa_q_amax_floor=_nonnegative_floor(
                mtp_dsa.get("fp8_indexer_q_amax_floor"),
                "mtp.dsa.fp8_indexer_q_amax_floor",
                default=1e-10,
            ),
            dsa_k_amax_floor=_nonnegative_floor(
                mtp_dsa.get("fp8_indexer_k_amax_floor"),
                "mtp.dsa.fp8_indexer_k_amax_floor",
                default=1e-10,
            ),
            dsa_fp8_kv_cache_scale_floor=_nonnegative_floor(
                mtp_dsa.get("fp8_kv_cache_scale_floor"),
                "mtp.dsa.fp8_kv_cache_scale_floor",
            ),
        )
        if mtp.norm_strategy not in ("megatron", "eagle"):
            raise NemochonkCapabilityMiss(f"unsupported MTP norm_strategy {mtp.norm_strategy!r}")
        if mtp_raw.get("index_share_for_mtp_iteration"):
            raise NemochonkCapabilityMiss("MTP index_share_for_mtp_iteration is not implemented")

    hidden = int(_require(config, "dim"))
    heads = int(_require(config, "n_heads"))
    head_dim = int(_require(config, "head_dim"))
    if heads * head_dim != hidden:
        # The text mixer may still be well-defined; keep the declared fields.
        pass

    return NemochonkSpec(
        hidden_size=hidden,
        num_hidden_layers=len(blocks),
        num_attention_heads=heads,
        num_key_value_heads=int(_require(config, "n_kv_heads")),
        head_dim=head_dim,
        intermediate_size=int(_require(config, "hidden_dim")),
        vocab_size=int(_require(config, "vocab_size")),
        rms_norm_eps=float(_require(config, "norm_eps")),
        rope_theta=float(config.get("rope_theta", 10000.0)),
        max_position_embeddings=int(config.get("max_position_embeddings", 1048576)),
        tied_embeddings=bool(config.get("tied_embeddings", False)),
        pattern=pattern,
        blocks=blocks,
        gdp_qk_heads=int(gdp["n_qk_heads"]),
        gdp_v_heads=int(gdp["n_v_heads"]),
        gdp_qk_head_dim=int(gdp["qk_head_dim"]),
        gdp_v_head_dim=int(gdp["v_head_dim"]),
        gdp_conv_kernel=int(gdp["conv_kernel_size"]),
        gdp_num_householder=int(gdp["num_householder"]),
        gdp_decay_lower_bound=gdp_decay_lower_bound,
        num_residual_streams=int(wide.get("num_residuals", 3)),
        wide_residual_max_forget=float((wide.get("retention") or {}).get("max_forget", 0.1)),
        num_experts=int(moe["num_experts"]),
        num_experts_per_tok=int(moe["num_experts_per_tok"]),
        routed_scale=float(moe.get("routed_scale", 1.0)),
        expert_hidden_dim=int(moe["expert_hidden_dim"]),
        num_shared_experts=int(moe.get("num_shared_experts", 1)),
        expert_latent_dim=int(moe["expert_latent_dim"]),
        router_bias_space=router_bias_space,
        use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
        scoring_func=scoring_func,
        index_topk=int(dsa["topk"]),
        index_n_heads=int(dsa["n_heads"]),
        index_head_dim=int(dsa["head_dim"]),
        indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
        dsa_fp8_indexer=bool(dsa.get("fp8_indexer", True)),
        dsa_fp8_kv_cache=bool(dsa.get("fp8_kv_cache", False)),
        dsa_fp8_indexer_q_amax_floor=_nonnegative_floor(
            dsa.get("fp8_indexer_q_amax_floor"),
            "dsa.fp8_indexer_q_amax_floor",
            default=1e-10,
        ),
        dsa_fp8_indexer_k_amax_floor=_nonnegative_floor(
            dsa.get("fp8_indexer_k_amax_floor"),
            "dsa.fp8_indexer_k_amax_floor",
            default=1e-10,
        ),
        dsa_fp8_kv_cache_scale_floor=_nonnegative_floor(
            dsa.get("fp8_kv_cache_scale_floor"),
            "dsa.fp8_kv_cache_scale_floor",
        ),
        activation_clamp_scale=float(config.get("squared_relu_tanh_clamp_scale", 16.0)),
        mtp=mtp,
        vision_declared=vision,
        sublayer_blocks=tuple(sublayer_blocks),
        vision=vision_config,
    )


def _parse_vision_config(raw: Mapping[str, Any]) -> NemochonkVisionConfig:
    def require(key: str) -> Any:
        if key not in raw:
            raise NemochonkCapabilityMiss(f"vision_encoder.{key} is required")
        return raw[key]

    config = NemochonkVisionConfig(
        hidden_size=int(require("hidden_size")),
        num_hidden_layers=int(require("num_hidden_layers")),
        num_attention_heads=int(require("num_attention_heads")),
        intermediate_size=int(require("intermediate_size")),
        patch_size=int(require("patch_size")),
        spatial_merge_size=int(raw.get("spatial_merge_size", 1)),
        image_size=int(raw.get("image_size", raw.get("max_image_size", 0))),
        max_image_size=int(raw.get("max_image_size", raw.get("image_size", 0))),
        num_channels=int(raw.get("num_channels", 3)),
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        image_token_id=int(require("image_token_id")),
        image_break_token_id=int(require("image_break_token_id")),
        image_end_token_id=int(require("image_end_token_id")),
        mm_projector_id=str(raw.get("mm_projector_id", "")),
        add_pre_mm_projector_layer_norm=bool(raw.get("add_pre_mm_projector_layer_norm", False)),
        adapter_bias=bool(raw.get("adapter_bias", False)),
        projector_gelu_tanh_approximate=bool(
            raw.get("projector_gelu_tanh_approximate", False)
        ),
    )
    if config.hidden_size <= 0 or config.num_attention_heads <= 0:
        raise NemochonkCapabilityMiss("vision_encoder hidden_size and num_attention_heads must be positive")
    if config.hidden_size % config.num_attention_heads:
        raise NemochonkCapabilityMiss("vision_encoder hidden_size must divide by num_attention_heads")
    if config.head_dim % 2:
        raise NemochonkCapabilityMiss("Pixtral vision RoPE requires an even head dimension")
    if config.patch_size <= 0 or config.spatial_merge_size <= 0:
        raise NemochonkCapabilityMiss("vision_encoder patch_size and spatial_merge_size must be positive")
    if config.mm_projector_id != "patch_merge":
        raise NemochonkCapabilityMiss(
            f"unsupported vision projector {config.mm_projector_id!r}; expected 'patch_merge'"
        )
    if config.add_pre_mm_projector_layer_norm is not True:
        raise NemochonkCapabilityMiss("Pixtral vision requires pre_mm_projector_norm")
    if config.adapter_bias:
        raise NemochonkCapabilityMiss("vision_language_adapter bias is not implemented")
    if config.num_channels != 3:
        raise NemochonkCapabilityMiss(
            f"Pixtral vision requires 3 RGB channels, got {config.num_channels}"
        )
    if config.image_size <= 0 or config.max_image_size <= 0:
        raise NemochonkCapabilityMiss("vision_encoder image_size/max_image_size must be positive")
    return config


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map every pattern sublayer index to its decoder block index."""

    _blocks, mapping = parse_hybrid_layer_pattern(pattern)
    return mapping


def _map_sublayer_name(rest: str) -> str:
    connection = (
        ("attention_connection.reader.read_logit", "attention_wide_residual.read_logit"),
        ("attention_connection.writer.write_logit", "attention_wide_residual.write_logit"),
        (
            "attention_connection.writer.discount.retention_logit",
            "attention_wide_residual.retention_logit",
        ),
        ("ffn_connection.reader.read_logit", "ffn_wide_residual.read_logit"),
        ("ffn_connection.writer.write_logit", "ffn_wide_residual.write_logit"),
        (
            "ffn_connection.writer.discount.retention_logit",
            "ffn_wide_residual.retention_logit",
        ),
    )
    for source, target in connection:
        if rest == source:
            return target
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest[len("attention_norm."):]
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest[len("ffn_norm."):]
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest[len("shortcut_moe_pre_norm."):]
    if rest == "shortcut_moe_reader.read_logit":
        return "mlp.shortcut_wide_residual.read_logit"
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest[len("attention.wo."):]
    if rest.startswith("attention."):
        return "self_attn." + rest[len("attention."):]
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest[len("ffn.ffn."):]
    if rest.startswith("feed_forward."):
        return "mlp." + rest[len("feed_forward."):]
    if rest.startswith(
        ("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")
    ):
        return "mlp." + rest
    return rest


_VISION_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
)


def map_nemochonk_weight_name(raw_name: str, spec: NemochonkSpec) -> str | None:
    """Map one consolidated checkpoint tensor name to its runtime name.

    Vision and MTP tensors return ``None``; use
    :func:`map_nemochonk_mtp_weight_name` for the MTP head.
    """

    if raw_name.startswith("mtp_") or ".image_tokens_fake_quantizer" in raw_name:
        return None
    if raw_name.startswith(_VISION_PREFIXES):
        return None
    if raw_name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if raw_name == "norm.weight":
        return "model.norm.weight"
    if raw_name == "output.weight":
        return "lm_head.weight"
    if raw_name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"
    if raw_name.startswith("layers."):
        parts = raw_name.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return raw_name
        sublayer = int(parts[1])
        if sublayer >= len(spec.sublayer_blocks):
            raise NemochonkCapabilityMiss(
                f"sublayer index {sublayer} in {raw_name!r} exceeds pattern length"
            )
        block = spec.sublayer_blocks[sublayer]
        return f"model.layers.{block}.{_map_sublayer_name(parts[2])}"
    return raw_name


def map_nemochonk_mtp_weight_name(
    raw_name: str, spec: NemochonkSpec, *, layer_offset: int | None = None
) -> str | None:
    """Map consolidated ``mtp_*`` tensors to ``mtp.*`` runtime names."""

    if not raw_name.startswith("mtp_"):
        return None
    if raw_name.startswith("mtp_linear."):
        return "mtp.linear." + raw_name[len("mtp_linear."):]
    if raw_name.startswith("mtp_norm_e."):
        return "mtp.norm_e." + raw_name[len("mtp_norm_e."):]
    if raw_name.startswith("mtp_norm_h."):
        return "mtp.norm_h." + raw_name[len("mtp_norm_h."):]
    if raw_name.startswith("mtp_norm."):
        return "mtp.norm." + raw_name[len("mtp_norm."):]
    if raw_name.startswith("mtp_layers."):
        parts = raw_name.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return raw_name
        index = int(parts[1])
        return f"mtp.layers.{index}.{_map_sublayer_name(parts[2])}"
    return None


@dataclass(frozen=True)
class NemochonkModel:
    """Architecture-level plugin for Mistral Large 5 / NemoChonk checkpoints."""

    name: str = NEMOCHONK_NAME
    architectures: tuple[str, ...] = NEMOCHONK_ARCHITECTURES
    default_quant: str = NEMOCHONK_DEFAULT_QUANT
    default_backend: str = "auto"
    vision_supported: bool = True
    vision_scope: str = "Pixtral vision tower with 2x2 patch-merge projector and language adapter"
    mtp_supported: bool = True
    mtp_scope: str = "single-layer sequential MTP drafter"
    generation_surfaces: tuple[str, ...] = ("text",)
    # Resident capacity 1-8, BF16 KV, and the checkpoint's depth-3 drafter
    # with per-slot MTP state and batched draft/verify passes. Retained serving
    # evidence (benchmarks/results/2026-12-19-nemochonk-mtp-policy-evidence.json)
    # measured adaptive MTP at 1.10-1.71x AR on all-accepted prompts and
    # 0.89-1.04x AR on mixed-acceptance distinct prompts at widths 3-8 (widths
    # 5-7 below AR, width 8 1.00x). On 2026-12-29 two served requests made 32.5
    # tok/s with drafts and 43.1 without. One alone took 979 s instead of 1,107
    # for 45 questions of scripts/model_evals.py, and up to 9% longer on prose.
    # Greedy requests on gfx1151 therefore draft without asking only while they
    # run alone (the resident runner sees to that). Other requests, and
    # gfx1100, where that is not measured, draft when they ask for it.
    speculative_mtp_serving_implementations: tuple[
        SpeculativeMTPServingImplementation, ...
    ] = (
        SpeculativeMTPServingImplementation(
            name="nemochonk_mtp_bf16_batched_chain_automatic",
            kv_storage="bf16",
            backends=(("hip_gfx1151", "gfx1151"),),
            max_candidate_count=3,
            max_group_rows=8,
            group_rejection_reason="nemochonk_mtp_group_above_capacity",
            sampling_modes=("greedy_fast",),
            automatic_eligible=True,
        ),
        SpeculativeMTPServingImplementation(
            name="nemochonk_mtp_bf16_batched_chain",
            kv_storage="bf16",
            backends=(("hip_gfx1151", "gfx1151"), ("hip_gfx1100", "gfx1100")),
            max_candidate_count=3,
            max_group_rows=8,
            group_rejection_reason="nemochonk_mtp_group_above_capacity",
            sampling_modes=("greedy_fast", "processed_argmax", "sampled"),
            automatic_eligible=False,
        ),
    )

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        key: SpeculativeMTPServingKey,
        request_mode: str = "automatic",
    ) -> SpeculativeMTPServingDecision:
        """Resolve the NemoChonk MTP capability declaration before mutation."""

        candidates = [
            implementation
            for implementation in self.speculative_mtp_serving_implementations
            if implementation.kv_storage == key.kv_storage
        ]
        compatible = [
            implementation
            for implementation in candidates
            if (key.backend, key.target_arch) in implementation.backends
        ]
        for implementation in compatible:
            if key.sampling_mode in implementation.sampling_modes:
                plan = implementation.resolve(key, request_mode=request_mode)
                # Admission describes what an explicit request can run. A
                # sampled mode (including logprobs) is not a request to draft.
                if request_mode == "automatic" and plan.admitted and not plan.automatic_eligible:
                    return replace(plan, selected_route="default", selected_candidate_count=0)
                return plan
        if candidates:
            return (compatible or candidates)[0].resolve(
                key, request_mode=request_mode
            )
        return unsupported_contract(
            resolve_speculative_mtp_serving_plan(
                (), key=key, request_mode=request_mode
            )
        )

    def resolve_default_quant(self, weight_index, *, model_path: str) -> str:
        """A safetensors index carries an HF config, a GGUF header does not."""
        is_gguf = getattr(weight_index, "config", None) is None
        return NEMOCHONK_TERNARY_QUANT if is_gguf else self.default_quant

    def layer_sequence(self) -> tuple[str, ...]:
        return (
            "embed",
            "wide_residual_streams",
            "gdp",
            "sparse_mqa",
            "dense_ffn",
            "latent_moe",
            "wide_residual_readout",
            "rmsnorm",
            "lm_head",
        )


NEMOCHONK = register_model(NemochonkModel())

__all__ = [
    "NEMOCHONK",
    "NEMOCHONK_ARCHITECTURES",
    "NEMOCHONK_DEFAULT_QUANT",
    "NEMOCHONK_NAME",
    "NEMOCHONK_TERNARY_QUANT",
    "NemochonkBlockSpec",
    "NemochonkCapabilityMiss",
    "NemochonkMTPConfig",
    "NemochonkModel",
    "NemochonkSpec",
    "NemochonkVisionConfig",
    "blocks_of_sublayers",
    "map_nemochonk_mtp_weight_name",
    "map_nemochonk_weight_name",
    "parse_hybrid_layer_pattern",
    "parse_nemochonk_spec",
]
