"""NemoChonk / Mistral Large 5 safetensors loading (host and device)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.loading.safetensors import (
    TensorInfo,
    WeightIndex,
    _parse_safetensors_header_and_data_start,
    read_tensor_storage_bytes,
)
from hipengine.models.nemochonk import (
    NemochonkCapabilityMiss,
    NemochonkSpec,
    map_nemochonk_mtp_weight_name,
    map_nemochonk_weight_name,
    parse_nemochonk_spec,
)
from hipengine.quant.mxfp import decode_mxfp4_expert


class NemochonkWeightError(ValueError):
    pass


def bf16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    values = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32)
    return (values << np.uint32(16)).view(np.float32)


def float32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return np.ascontiguousarray((rounded >> np.uint32(16)).astype(np.uint16))


def round_bf16(values: np.ndarray) -> np.ndarray:
    return bf16_bits_to_float32(float32_to_bf16_bits(values))


def load_nemochonk_spec(index: WeightIndex) -> NemochonkSpec:
    return parse_nemochonk_spec(index.config)


def _dense_shape_plan(spec: NemochonkSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return canonical runtime tensor name -> (kind, shape) for the text model.

    ``kind`` is one of ``bf16`` (stored BF16, uploaded raw), ``f32`` (small
    vector converted from BF16/FP32 to FP32), ``mxfp4`` (packed U8 weights),
    or ``mxfp4_scale`` (U8 E8M0 scales).
    """

    plan: dict[str, tuple[str, tuple[int, ...]]] = {
        "model.embed_tokens.weight": ("bf16", (spec.vocab_size, spec.hidden_size)),
        "model.norm.weight": ("f32", (spec.hidden_size,)),
        "lm_head.weight": ("bf16", (spec.vocab_size, spec.hidden_size)),
        "model.wide_residual_readout.read_logit": ("f32", (spec.num_residual_streams,)),
    }
    for block in spec.blocks:
        prefix = f"model.layers.{block.index}"
        streams = spec.num_residual_streams
        plan[f"{prefix}.input_layernorm.weight"] = ("f32", (spec.hidden_size,))
        for leaf in ("read_logit", "write_logit", "retention_logit"):
            plan[f"{prefix}.attention_wide_residual.{leaf}"] = ("f32", (streams,))
        if block.is_gdp:
            attn = f"{prefix}.self_attn"
            plan[f"{attn}.wq.weight"] = ("bf16", (spec.gdp_q_dim, spec.hidden_size))
            plan[f"{attn}.wk.weight"] = ("bf16", (spec.gdp_k_dim, spec.hidden_size))
            plan[f"{attn}.wv.weight"] = ("bf16", (spec.gdp_v_dim, spec.hidden_size))
            plan[f"{attn}.wo_gate.weight"] = ("bf16", (spec.gdp_output_dim, spec.hidden_size))
            plan[f"{attn}.o_proj.weight"] = ("bf16", (spec.hidden_size, spec.gdp_output_dim))
            plan[f"{attn}.w_decay.weight"] = ("bf16", (spec.gdp_v_heads, spec.hidden_size))
            plan[f"{attn}.w_beta.weight"] = (
                "bf16",
                (spec.gdp_v_heads * spec.gdp_num_householder, spec.hidden_size),
            )
            plan[f"{attn}.q_conv1d.weight"] = ("bf16", (spec.gdp_q_dim, spec.gdp_conv_kernel))
            plan[f"{attn}.k_conv1d.weight"] = ("bf16", (spec.gdp_k_dim, spec.gdp_conv_kernel))
            plan[f"{attn}.v_conv1d.weight"] = ("bf16", (spec.gdp_v_dim, spec.gdp_conv_kernel))
            plan[f"{attn}.o_norm.weight"] = ("f32", (spec.gdp_output_dim,))
            plan[f"{attn}.A_log"] = ("f32", (spec.gdp_v_heads,))
            plan[f"{attn}.dt_bias"] = ("f32", (spec.gdp_v_heads,))
        else:
            attn = f"{prefix}.self_attn"
            plan[f"{attn}.wq.weight"] = ("bf16", (spec.q_width, spec.hidden_size))
            plan[f"{attn}.wk.weight"] = ("bf16", (spec.kv_width, spec.hidden_size))
            plan[f"{attn}.wv.weight"] = ("bf16", (spec.kv_width, spec.hidden_size))
            plan[f"{attn}.o_proj.weight"] = ("bf16", (spec.hidden_size, spec.q_width))
            if block.has_indexer:
                indexer = f"{attn}.indexer"
                plan[f"{indexer}.q_input_norm.weight"] = ("f32", (spec.hidden_size,))
                plan[f"{indexer}.q_input_norm.bias"] = ("f32", (spec.hidden_size,))
                plan[f"{indexer}.wq_b.weight"] = (
                    "bf16",
                    (spec.index_n_heads * spec.index_head_dim, spec.hidden_size),
                )
                plan[f"{indexer}.wk.weight"] = ("bf16", (spec.index_head_dim, spec.hidden_size))
                plan[f"{indexer}.weights_proj.weight"] = (
                    "bf16",
                    (spec.index_n_heads, spec.hidden_size),
                )
                plan[f"{indexer}.k_norm.weight"] = ("f32", (spec.index_head_dim,))
                plan[f"{indexer}.k_norm.bias"] = ("f32", (spec.index_head_dim,))
        if block.has_ffn:
            plan[f"{prefix}.post_attention_layernorm.weight"] = ("f32", (spec.hidden_size,))
            for leaf in ("read_logit", "write_logit", "retention_logit"):
                plan[f"{prefix}.ffn_wide_residual.{leaf}"] = ("f32", (streams,))
            if block.ffn == "dense":
                plan[f"{prefix}.mlp.w1.weight"] = (
                    "bf16",
                    (spec.intermediate_size, spec.hidden_size),
                )
                plan[f"{prefix}.mlp.w2.weight"] = (
                    "bf16",
                    (spec.hidden_size, spec.intermediate_size),
                )
            else:
                mlp = f"{prefix}.mlp"
                shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
                plan[f"{mlp}.shortcut_norm.weight"] = ("f32", (spec.hidden_size,))
                plan[f"{mlp}.shortcut_wide_residual.read_logit"] = ("f32", (streams,))
                plan[f"{mlp}.gate.weight"] = ("bf16", (spec.num_experts, spec.hidden_size))
                plan[f"{mlp}.router_biases"] = ("f32", (spec.num_experts,))
                plan[f"{mlp}.routed_expert_down_proj.weight"] = (
                    "bf16",
                    (spec.expert_latent_dim, spec.hidden_size),
                )
                plan[f"{mlp}.routed_expert_norm.weight"] = ("f32", (spec.expert_latent_dim,))
                plan[f"{mlp}.routed_expert_up_proj.weight"] = (
                    "bf16",
                    (spec.hidden_size, spec.expert_latent_dim),
                )
                plan[f"{mlp}.shared_experts.w1.weight"] = (
                    "bf16",
                    (shared_inter, spec.hidden_size),
                )
                plan[f"{mlp}.shared_experts.w2.weight"] = (
                    "bf16",
                    (spec.hidden_size, shared_inter),
                )
                plan[f"{mlp}.experts.w1.weight"] = (
                    "mxfp4",
                    (spec.num_experts, spec.expert_hidden_dim, spec.expert_latent_dim // 2),
                )
                plan[f"{mlp}.experts.w1.weight_scale"] = (
                    "mxfp4_scale",
                    (spec.num_experts, spec.expert_hidden_dim, spec.expert_latent_dim // 32),
                )
                plan[f"{mlp}.experts.w2.weight"] = (
                    "mxfp4",
                    (spec.num_experts, spec.expert_latent_dim, spec.expert_hidden_dim // 2),
                )
                plan[f"{mlp}.experts.w2.weight_scale"] = (
                    "mxfp4_scale",
                    (spec.num_experts, spec.expert_latent_dim, spec.expert_hidden_dim // 32),
                )
    return plan


def expected_nemochonk_tensors(spec: NemochonkSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    return _dense_shape_plan(spec)
def expected_nemochonk_vision_tensors(
    vision: Any,
) -> dict[str, tuple[int, ...]]:
    """Canonical Pixtral vision tensor name -> expected shape."""

    h = int(vision.hidden_size)
    inter = int(vision.intermediate_size)
    patch = int(vision.patch_size)
    merge = int(vision.spatial_merge_size)
    out = {
        "vision_encoder.patch_conv.weight": (
            h,
            int(vision.num_channels),
            patch,
            patch,
        ),
        "vision_encoder.ln_pre.weight": (h,),
        "pre_mm_projector_norm.weight": (h,),
        "patch_merger.merging_layer.weight": (h, h * merge * merge),
    }
    for layer in range(int(vision.num_hidden_layers)):
        prefix = f"vision_encoder.transformer.layers.{layer}"
        out[f"{prefix}.attention_norm.weight"] = (h,)
        out[f"{prefix}.ffn_norm.weight"] = (h,)
        for projection in ("wq", "wk", "wv", "wo"):
            out[f"{prefix}.attention.{projection}.weight"] = (h, h)
        out[f"{prefix}.feed_forward.w1.weight"] = (inter, h)
        out[f"{prefix}.feed_forward.w3.weight"] = (inter, h)
        out[f"{prefix}.feed_forward.w2.weight"] = (h, inter)
    # Adapter input/output dimensions come from the text model; the loader
    # validates those two tensors explicitly against the checkpoint.
    return out


def _vision_tensor_raw_name(index: WeightIndex, canonical: str) -> str | None:
    if canonical in index.tensors:
        return canonical
    prefixed = "mm_embeddings." + canonical
    if prefixed in index.tensors:
        return prefixed
    return None


def plan_nemochonk_vision_tensors(
    index: WeightIndex,
    spec: NemochonkSpec,
) -> dict[str, TensorInfo]:
    """Resolve and validate every Pixtral vision/adapter tensor in ``index``."""

    vision = spec.vision
    if vision is None:
        raise NemochonkWeightError("checkpoint does not declare vision_encoder")
    expected = expected_nemochonk_vision_tensors(vision)
    expected["vision_language_adapter.w_in.weight"] = (spec.hidden_size, vision.hidden_size)
    expected["vision_language_adapter.w_out.weight"] = (spec.hidden_size, spec.hidden_size)
    resolved: dict[str, TensorInfo] = {}
    missing: list[str] = []
    for canonical, shape in expected.items():
        raw = _vision_tensor_raw_name(index, canonical)
        if raw is None:
            missing.append(canonical)
            continue
        info = index.tensors[raw]
        if tuple(info.shape) != tuple(shape):
            raise NemochonkWeightError(
                f"vision tensor {raw!r} has shape {tuple(info.shape)}, expected {tuple(shape)}"
            )
        if info.dtype not in ("BF16", "F32", "F16"):
            raise NemochonkWeightError(
                f"vision tensor {raw!r} has unsupported dtype {info.dtype!r}"
            )
        resolved[canonical] = info
    if missing:
        preview = ", ".join(missing[:8])
        more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
        raise NemochonkWeightError(
            f"checkpoint is missing required vision tensors: {preview}{more}"
        )
    return resolved


def read_nemochonk_vision_tensor(info: TensorInfo) -> np.ndarray:
    """Read one vision tensor as contiguous float32."""

    payload = read_tensor_storage_bytes(info)
    if info.dtype == "BF16":
        bits = np.frombuffer(payload, dtype=np.uint16)
        return np.ascontiguousarray(
            bf16_bits_to_float32(bits).reshape(info.shape), dtype=np.float32
        )
    if info.dtype == "F32":
        return np.ascontiguousarray(
            np.frombuffer(payload, dtype=np.float32).reshape(info.shape), dtype=np.float32
        )
    if info.dtype == "F16":
        return np.ascontiguousarray(
            np.frombuffer(payload, dtype=np.float16).astype(np.float32).reshape(info.shape),
            dtype=np.float32,
        )
    raise NemochonkWeightError(f"vision tensor {info.name!r} has unsupported dtype {info.dtype!r}")




def expected_nemochonk_mtp_tensors(spec: NemochonkSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Canonical runtime name -> (kind, shape) for the MTP drafter."""

    if spec.mtp is None:
        return {}
    mtp = spec.mtp
    if mtp.n_layers != 1:
        raise NemochonkCapabilityMiss(
            f"MTP n_layers={mtp.n_layers} is not implemented (only a single shared layer)"
        )
    hidden = spec.hidden_size
    plan: dict[str, tuple[str, tuple[int, ...]]] = {
        "mtp.linear.weight": ("bf16", (hidden, 2 * hidden)),
        "mtp.norm_e.weight": ("f32", (hidden,)),
        "mtp.norm_h.weight": ("f32", (hidden,)),
        "mtp.norm.weight": ("f32", (hidden,)),
        "mtp.layers.0.input_layernorm.weight": ("f32", (hidden,)),
        "mtp.layers.0.post_attention_layernorm.weight": ("f32", (hidden,)),
        "mtp.layers.0.self_attn.wq.weight": ("bf16", (spec.q_width, hidden)),
        "mtp.layers.0.self_attn.wk.weight": ("bf16", (spec.kv_width, hidden)),
        "mtp.layers.0.self_attn.wv.weight": ("bf16", (spec.kv_width, hidden)),
        "mtp.layers.0.self_attn.o_proj.weight": ("bf16", (hidden, spec.q_width)),
        "mtp.layers.0.self_attn.indexer.q_input_norm.weight": ("f32", (hidden,)),
        "mtp.layers.0.self_attn.indexer.q_input_norm.bias": ("f32", (hidden,)),
        "mtp.layers.0.self_attn.indexer.wq_b.weight": (
            "bf16",
            (mtp.dsa_n_heads * mtp.dsa_head_dim, hidden),
        ),
        "mtp.layers.0.self_attn.indexer.wk.weight": ("bf16", (mtp.dsa_head_dim, hidden)),
        "mtp.layers.0.self_attn.indexer.weights_proj.weight": (
            "bf16",
            (mtp.dsa_n_heads, hidden),
        ),
        "mtp.layers.0.self_attn.indexer.k_norm.weight": ("f32", (mtp.dsa_head_dim,)),
        "mtp.layers.0.self_attn.indexer.k_norm.bias": ("f32", (mtp.dsa_head_dim,)),
    }
    if mtp.is_moe:
        latent = spec.expert_latent_dim
        expert_hidden = spec.expert_hidden_dim
        shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
        plan.update(
            {
                "mtp.layers.0.mlp.gate.weight": ("bf16", (spec.num_experts, hidden)),
                "mtp.layers.0.mlp.router_biases": ("f32", (spec.num_experts,)),
                "mtp.layers.0.mlp.routed_expert_down_proj.weight": ("bf16", (latent, hidden)),
                "mtp.layers.0.mlp.routed_expert_norm.weight": ("f32", (latent,)),
                "mtp.layers.0.mlp.routed_expert_up_proj.weight": ("bf16", (hidden, latent)),
                "mtp.layers.0.mlp.shared_experts.w1.weight": (
                    "bf16",
                    (shared_inter, hidden),
                ),
                "mtp.layers.0.mlp.shared_experts.w2.weight": (
                    "bf16",
                    (hidden, shared_inter),
                ),
                "mtp.layers.0.mlp.experts.w1.weight": (
                    "mxfp4",
                    (spec.num_experts, expert_hidden, latent // 2),
                ),
                "mtp.layers.0.mlp.experts.w1.weight_scale": (
                    "mxfp4_scale",
                    (spec.num_experts, expert_hidden, latent // 32),
                ),
                "mtp.layers.0.mlp.experts.w2.weight": (
                    "mxfp4",
                    (spec.num_experts, latent, expert_hidden // 2),
                ),
                "mtp.layers.0.mlp.experts.w2.weight_scale": (
                    "mxfp4_scale",
                    (spec.num_experts, latent, expert_hidden // 32),
                ),
            }
        )
        if mtp.shortcut_moe:
            plan["mtp.layers.0.mlp.shortcut_norm.weight"] = ("f32", (hidden,))
    else:
        inter = spec.intermediate_size
        plan.update(
            {
                "mtp.layers.0.mlp.w1.weight": ("bf16", (inter, hidden)),
                "mtp.layers.0.mlp.w2.weight": ("bf16", (hidden, inter)),
            }
        )
    return plan


def plan_nemochonk_mtp_tensor_sources(
    index: WeightIndex, spec: NemochonkSpec
) -> tuple[NemochonkTensorSource, ...]:
    """Validate checkpoint coverage for the MTP drafter tensors."""

    expected = expected_nemochonk_mtp_tensors(spec)
    if not expected:
        return ()
    raw_to_canonical: dict[str, str] = {}
    for raw in index.tensors:
        canonical = map_nemochonk_mtp_weight_name(raw, spec)
        if canonical is None or raw.endswith((".qscale_weight", ".qscale_act")):
            continue
        raw_to_canonical[raw] = canonical
    canonical_to_raw: dict[str, str] = {}
    for raw, canonical in raw_to_canonical.items():
        canonical_to_raw.setdefault(canonical, raw)
    expert_sources: dict[str, dict[str, TensorInfo]] = {}
    for raw, info in index.tensors.items():
        if not raw.startswith("mtp_layers."):
            continue
        parts = raw.split(".")
        if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
            continue
        rest = ".".join(parts[4:])
        if rest in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
            key = f"mtp.layers.{int(parts[1])}.mlp.experts.{rest}"
            expert_sources.setdefault(key, {})[f"{int(parts[3])}:{rest}"] = info
    resolved: list[NemochonkTensorSource] = []
    missing: list[str] = []
    for runtime_name, (kind, shape) in expected.items():
        if ".mlp.experts." in runtime_name:
            found = expert_sources.get(runtime_name)
            if found is None:
                missing.append(runtime_name)
                continue
            first = next(iter(found.values()))
            resolved.append(
                NemochonkTensorSource(runtime_name, kind, shape, first, first)
            )
            continue
        raw = canonical_to_raw.get(runtime_name)
        if raw is None:
            missing.append(runtime_name)
            continue
        info = index.tensors[raw]
        if tuple(info.shape) != tuple(shape):
            raise NemochonkWeightError(
                f"MTP tensor {raw!r} has shape {tuple(info.shape)}, expected {tuple(shape)} "
                f"for {runtime_name}"
            )
        resolved.append(NemochonkTensorSource(runtime_name, kind, shape, info))
    if missing:
        preview = ", ".join(missing[:8])
        more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
        raise NemochonkWeightError(f"checkpoint is missing MTP tensors: {preview}{more}")
    return tuple(resolved)


@dataclass(frozen=True)
class NemochonkTensorSource:
    """One canonical runtime tensor and the checkpoint tensors that feed it."""

    runtime_name: str
    kind: str
    shape: tuple[int, ...]
    info: TensorInfo
    scale_info: TensorInfo | None = None


def _checkpoint_name_map(index: WeightIndex, spec: NemochonkSpec) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in index.tensors:
        canonical = map_nemochonk_weight_name(raw, spec)
        if canonical is None:
            continue
        mapping[raw] = canonical
    return mapping


def plan_nemochonk_tensor_sources(
    index: WeightIndex, spec: NemochonkSpec
) -> tuple[NemochonkTensorSource, ...]:
    """Validate checkpoint coverage and resolve each canonical tensor source."""

    expected = expected_nemochonk_tensors(spec)
    raw_to_canonical = _checkpoint_name_map(index, spec)
    canonical_to_raw: dict[str, str] = {}
    for raw, canonical in raw_to_canonical.items():
        if raw.endswith(".qscale_weight") or raw.endswith(".qscale_act"):
            continue
        canonical_to_raw.setdefault(canonical, raw)

    # Routed experts are stored one tensor per expert; gather the per-expert
    # names and verify the stacked geometry matches the spec.
    expert_sources: dict[str, dict[str, TensorInfo]] = {}
    for raw, info in index.tensors.items():
        if not raw.startswith("layers."):
            continue
        parts = raw.split(".")
        if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
            continue
        expert = int(parts[3])
        sublayer = int(parts[1])
        if sublayer >= len(spec.sublayer_blocks):
            continue
        block = spec.sublayer_blocks[sublayer]
        rest = ".".join(parts[4:])
        if rest in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
            key = f"model.layers.{block}.mlp.experts.{rest}"
            expert_sources.setdefault(key, {})[f"{expert}:{rest}"] = info

    resolved: list[NemochonkTensorSource] = []
    missing: list[str] = []
    for runtime_name, (kind, shape) in expected.items():
        if ".mlp.experts." in runtime_name:
            found = expert_sources.get(runtime_name)
            if found is None:
                missing.append(runtime_name)
                continue
            # Keep the first expert's TensorInfo as a representative; the
            # device materializer walks the index directly for the stack.
            first = next(iter(found.values()))
            resolved.append(
                NemochonkTensorSource(
                    runtime_name=runtime_name,
                    kind=kind,
                    shape=shape,
                    info=first,
                    scale_info=first,
                )
            )
            continue
        raw = canonical_to_raw.get(runtime_name)
        if raw is None:
            missing.append(runtime_name)
            continue
        info = index.tensors[raw]
        if tuple(info.shape) != tuple(shape):
            raise NemochonkWeightError(
                f"tensor {raw!r} has shape {tuple(info.shape)}, expected {tuple(shape)} "
                f"for {runtime_name}"
            )
        resolved.append(NemochonkTensorSource(runtime_name, kind, shape, info))
    if missing:
        preview = ", ".join(missing[:8])
        more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
        raise NemochonkWeightError(f"checkpoint is missing required tensors: {preview}{more}")
    return tuple(resolved)


def _read_tensor_as_float32(info: TensorInfo) -> np.ndarray:
    payload = read_tensor_storage_bytes(info)
    if info.dtype == "BF16":
        bits = np.frombuffer(payload, dtype=np.uint16)
        return bf16_bits_to_float32(bits).reshape(info.shape).copy()
    if info.dtype == "F32":
        return np.frombuffer(payload, dtype=np.float32).reshape(info.shape).copy()
    if info.dtype == "F16":
        return np.frombuffer(payload, dtype=np.float16).astype(np.float32).reshape(info.shape)
    raise NemochonkWeightError(f"tensor {info.name!r} has unsupported dense dtype {info.dtype!r}")


class NemochonkHostWeights:
    """Lazy host-side weights for the NumPy reference and tiny fixtures."""

    def __init__(
        self,
        spec: NemochonkSpec,
        index: WeightIndex | None = None,
        *,
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.spec = spec
        self.index = index
        self._arrays: dict[str, np.ndarray] = {}
        self._sources: dict[str, TensorInfo] = {}
        self._expert_sources: dict[str, dict[int, tuple[TensorInfo, TensorInfo]]] = {}
        if arrays is not None:
            for name, value in arrays.items():
                self._arrays[name] = np.asarray(value)
            return
        if index is None:
            raise ValueError("NemochonkHostWeights needs a WeightIndex or arrays")
        raw_to_canonical = _checkpoint_name_map(index, spec)
        for raw, canonical in raw_to_canonical.items():
            if raw.endswith((".qscale_weight", ".qscale_act")):
                continue
            if ".experts." in raw:
                continue
            self._sources.setdefault(canonical, index.tensors[raw])
        for raw, info in index.tensors.items():
            if not raw.startswith("mtp_"):
                continue
            if raw.endswith((".qscale_weight", ".qscale_act")):
                continue
            if ".experts." in raw:
                parts = raw.split(".")
                if len(parts) >= 6 and parts[2] == "experts" and parts[3].isdigit():
                    rest = ".".join(parts[4:])
                    if rest in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                        projection = rest.split(".", 1)[0]
                        key = f"mtp.layers.{int(parts[1])}.mlp.experts.{projection}"
                        entry = self._expert_sources.setdefault(key, {})
                        expert = int(parts[3])
                        prev = entry.get(expert, (None, None))
                        if rest.endswith(".weight"):
                            entry[expert] = (info, prev[1])
                        else:
                            entry[expert] = (prev[0], info)
                continue
            canonical = map_nemochonk_mtp_weight_name(raw, spec)
            if canonical is not None:
                self._sources.setdefault(canonical, info)
        for raw, info in index.tensors.items():
            if not raw.startswith("layers."):
                continue
            parts = raw.split(".")
            if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
                continue
            sublayer = int(parts[1])
            if sublayer >= len(spec.sublayer_blocks):
                continue
            block = spec.sublayer_blocks[sublayer]
            expert = int(parts[3])
            rest = ".".join(parts[4:])
            if rest == "w1.weight":
                prefix = f"model.layers.{block}.mlp.experts.w1"
            elif rest == "w2.weight":
                prefix = f"model.layers.{block}.mlp.experts.w2"
            elif rest == "w1.weight_scale":
                prefix = f"model.layers.{block}.mlp.experts.w1"
            elif rest == "w2.weight_scale":
                prefix = f"model.layers.{block}.mlp.experts.w2"
            else:
                continue
            entry = self._expert_sources.setdefault(prefix, {})
            if rest.endswith(".weight"):
                prev = entry.get(expert, (None, None))
                entry[expert] = (info, prev[1])
            else:
                prev = entry.get(expert, (None, None))
                entry[expert] = (prev[0], info)

    def has(self, name: str) -> bool:
        return name in self._arrays or name in self._sources or name in self._expert_sources

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._arrays:
            return self._arrays[name]
        if name in self._expert_sources:
            raise KeyError(f"{name} is an expert bank; use expert_matrix()")
        info = self._sources.get(name)
        if info is None:
            raise KeyError(f"NemoChonk weight {name!r} is not loaded")
        value = _read_tensor_as_float32(info)
        self._arrays[name] = value
        return value

    def expert_bank_arrays(self, block: int | str, projection: str) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(block, str):
            key = f"{block}.mlp.experts.{projection}"
        else:
            key = f"model.layers.{block}.mlp.experts.{projection}"
        if f"{key}.weight" in self._arrays:
            return (
                np.asarray(self._arrays[f"{key}.weight"], dtype=np.uint8),
                np.asarray(self._arrays[f"{key}.weight_scale"], dtype=np.uint8),
            )
        entries = self._expert_sources[key]
        first_weight, first_scale = entries[min(entries)]
        if first_weight is None or first_scale is None:
            raise NemochonkWeightError(f"expert bank {key} is missing weight or scale tensors")
        count = len(entries)
        weights = np.empty((count, *first_weight.shape), dtype=np.uint8)
        scales = np.empty((count, *first_scale.shape), dtype=np.uint8)
        for expert, (weight_info, scale_info) in entries.items():
            if weight_info is None or scale_info is None:
                raise NemochonkWeightError(f"expert {expert} of {key} is missing weight or scale")
            weights[expert] = np.frombuffer(
                read_tensor_storage_bytes(weight_info), dtype=np.uint8
            ).reshape(weight_info.shape)
            scales[expert] = np.frombuffer(
                read_tensor_storage_bytes(scale_info), dtype=np.uint8
            ).reshape(scale_info.shape)
        return weights, scales

    def expert_matrix(self, block: int | str, projection: str, expert: int) -> np.ndarray:
        weights, scales = self.expert_bank_arrays(block, projection)
        if not 0 <= expert < weights.shape[0]:
            raise IndexError(f"expert {expert} out of range for block {block} {projection}")
        return decode_mxfp4_expert(weights[expert], scales[expert])


__all__ = [
    "NemochonkHostWeights",
    "expected_nemochonk_vision_tensors",
    "plan_nemochonk_vision_tensors",
    "read_nemochonk_vision_tensor",
    "expected_nemochonk_mtp_tensors",
    "plan_nemochonk_mtp_tensor_sources",
    "NemochonkTensorSource",
    "NemochonkWeightError",
    "bf16_bits_to_float32",
    "expected_nemochonk_tensors",
    "float32_to_bf16_bits",
    "load_nemochonk_spec",
    "plan_nemochonk_tensor_sources",
    "round_bf16",
]
