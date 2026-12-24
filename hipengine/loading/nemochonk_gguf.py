"""Mistral Large 5 GGUF files in TernaryNet's layout: settings, input rotations and expert tiers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.models.nemochonk import NemochonkCapabilityMiss, NemochonkSpec, parse_nemochonk_spec

ARCHITECTURE = "mistral-large5"
_ROTATION = "prism.hadamard."


def gguf_params(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The checkpoint's settings under their Mistral ``params.json`` names."""

    def get(key: str) -> Any:
        try:
            return metadata[f"{ARCHITECTURE}.{key}"]
        except KeyError:
            raise NemochonkCapabilityMiss(f"the GGUF has no {ARCHITECTURE}.{key}") from None

    if metadata.get("general.architecture") != ARCHITECTURE:
        raise NemochonkCapabilityMiss(f"not a {ARCHITECTURE} GGUF: {metadata.get('general.architecture')!r}")
    if not get("expert_weights_norm") or int(get("expert_gating_func")) != 2:
        raise NemochonkCapabilityMiss("only normalized sigmoid expert weights are implemented")
    pattern = str(get("hybrid_layer_pattern"))
    kv_heads = {int(n) for n in get("attention.head_count_kv") if n}
    if len(kv_heads) != 1:
        raise NemochonkCapabilityMiss(f"attention blocks disagree on KV heads: {sorted(kv_heads)}")
    mixers = [i for i, symbol in enumerate(pattern) if symbol in "M*"]
    widths = get("feed_forward_length")
    if len(mixers) != int(get("block_count")) or len(widths) != len(mixers):
        raise NemochonkCapabilityMiss(f"{pattern!r} does not describe {get('block_count')} blocks")
    dense = {int(w) for i, w in zip(mixers, widths, strict=True) if pattern[i + 1:i + 2] == "-"}
    if len(dense) != 1:
        raise NemochonkCapabilityMiss(f"dense blocks disagree on width: {sorted(dense)}")
    sharing = ["off"] * len(pattern)
    for i, full in zip(mixers, get("attention.indexer.types"), strict=True):
        if full:
            sharing[i] = "full"
    heads = int(get("ssm.group_count"))
    return {
        "dim": get("embedding_length"), "n_layers": len(pattern), "hybrid_layer_pattern": pattern,
        "n_heads": get("attention.head_count"), "n_kv_heads": kv_heads.pop(), "head_dim": get("attention.key_length"),
        "hidden_dim": dense.pop(), "vocab_size": get("vocab_size"),
        "norm_eps": get("attention.layer_norm_rms_epsilon"), "max_position_embeddings": get("context_length"),
        "squared_relu_tanh_clamp_scale": get("activation_tanh_clamp"),
        "gdp": {
            "n_qk_heads": heads, "n_v_heads": get("ssm.time_step_rank"), "qk_head_dim": get("ssm.state_size"),
            "v_head_dim": int(get("ssm.inner_size")) // heads, "conv_kernel_size": get("ssm.conv_kernel"),
            "num_householder": get("ssm.householder_count"), "output_gate": "mamba2",
            "decay": {"lower_bound": metadata.get(f"{ARCHITECTURE}.ssm.decay_lower_bound")},
        },
        "residual": {"wide_residual": {"num_residuals": get("wide_residual.count"),
                                       "retention": {"max_forget": get("wide_residual.max_forget")}}},
        "moe": {
            "num_experts": get("expert_count"), "num_experts_per_tok": get("expert_used_count"),
            "expert_hidden_dim": get("expert_feed_forward_length"), "num_shared_experts": get("expert_shared_count"),
            "expert_latent_dim": get("expert_latent_length"), "routed_scale": get("expert_weights_scale"),
            "router_bias_space": "logit" if get("expert_bias_on_logits") else "score",
            "shortcut_moe_pos1": True, "expert_latent_rms_norm": True,
        },
        "dsa": {
            "topk": get("attention.indexer.top_k"), "n_heads": get("attention.indexer.head_count"),
            "head_dim": get("attention.indexer.key_length"), "norm_eps": get("attention.layer_norm_epsilon"),
            "fp8_indexer": get("fp8_indexer"), "fp8_kv_cache": get("fp8_kv_cache"), "sharing": ",".join(sharing),
        },
    }


def nemochonk_spec_from_gguf(metadata: Mapping[str, Any]) -> NemochonkSpec:
    return parse_nemochonk_spec(gguf_params(metadata))


@dataclass(frozen=True)
class InputRotations:
    """Weights that read ``H (signs * x)``, with the Hadamard block of each."""

    blocks: Mapping[str, int]
    signs: Mapping[int, np.ndarray]

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> InputRotations:
        version = metadata.get(_ROTATION + "version")
        if version is None:
            return cls({}, {})
        expected = {"transform": "normalized-sylvester-walsh-hadamard", "axis": "input-last-dimension",
                    "sign_mode": "explicit"}
        for key, value in expected.items():
            if metadata.get(_ROTATION + key) != value:
                raise NemochonkCapabilityMiss(f"unsupported {_ROTATION}{key}: {metadata.get(_ROTATION + key)!r}")
        if version not in (1, 3) or metadata.get(_ROTATION + "inverse_weight_names"):
            raise NemochonkCapabilityMiss("rotated lookup tables are not implemented")
        names = [str(name) for name in metadata[_ROTATION + "weight_names"]]
        default = int(metadata[_ROTATION + "block_size"])
        sizes = metadata.get(_ROTATION + "block_sizes") or [default] * len(names)
        widths = [int(w) for w in metadata[_ROTATION + "sign_widths"]]
        values = np.asarray(metadata[_ROTATION + "sign_values"], np.int8)
        if len(sizes) != len(names) or sum(widths) != values.size or not np.isin(values, (-1, 1)).all():
            raise NemochonkCapabilityMiss("the GGUF's rotation tables are inconsistent")
        ends = np.cumsum(widths)
        return cls({name: int(size) or default for name, size in zip(names, sizes, strict=True)},
                   {w: values[end - w:end] for w, end in zip(widths, ends, strict=True)})


def a_log(stored: np.ndarray) -> np.ndarray:
    """Mistral's ``A_log`` from the GGUF's ``ssm_a``, which holds ``-exp(A_log)``."""
    stored = np.asarray(stored, np.float32)
    if not (stored < 0).all():
        raise NemochonkCapabilityMiss("ssm_a must hold negative decay rates")
    return np.log(-stored)


def split_expert_tiers(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per expert, whether the nine-level stack holds it and its row in the stack that does."""
    low, high = (np.asarray(m, np.float32).reshape(-1).astype(np.int64) for m in (low, high))
    in_high = high >= 0
    if low.shape != high.shape or (in_high == (low >= 0)).any():
        raise NemochonkCapabilityMiss("every expert must be in exactly one tier")
    rows = np.where(in_high, high, low)
    for tier in (in_high, ~in_high):
        if not np.array_equal(np.sort(rows[tier]), np.arange(tier.sum())):
            raise NemochonkCapabilityMiss("an expert tier's rows are not a permutation")
    return in_high, rows


__all__ = ["ARCHITECTURE", "InputRotations", "a_log", "gguf_params", "nemochonk_spec_from_gguf", "split_expert_tiers"]
