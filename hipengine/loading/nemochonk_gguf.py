"""Mistral Large 5 GGUF files in TernaryNet's layout: settings, input rotations and expert tiers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo, discover_gguf_files, scan_gguf
from hipengine.loading.nemochonk import (
    NemochonkHostWeights, bf16_bits_to_float32, expected_nemochonk_mtp_tensors, expected_nemochonk_tensors,
    expected_nemochonk_vision_tensors)
from hipengine.models.nemochonk import (
    NemochonkCapabilityMiss, NemochonkMTPConfig, NemochonkSpec, NemochonkVisionConfig, parse_nemochonk_spec)
from hipengine.quant.gguf import dequantize_gguf_data, numpy_storage_dtype
from hipengine.quant.gguf_ternary import rotate_input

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


_GDP = {"wq.weight": "attn_q.weight", "wk.weight": "attn_k.weight", "wv.weight": "attn_v.weight",
        "wo_gate.weight": "attn_gate.weight", "o_proj.weight": "attn_output.weight",
        "w_decay.weight": "ssm_alpha.weight", "w_beta.weight": "ssm_beta.weight",
        "o_norm.weight": "ssm_norm.weight", "A_log": "ssm_a", "dt_bias": "ssm_dt.bias"}
_MQA = {name: _GDP[name] for name in ("wq.weight", "wk.weight", "wv.weight", "o_proj.weight")}
_INDEXER = {"q_input_norm.weight": "q_norm.weight", "q_input_norm.bias": "q_norm.bias",
            "wq_b.weight": "attn_q_b.weight", "wk.weight": "attn_k.weight", "weights_proj.weight": "proj.weight",
            "k_norm.weight": "k_norm.weight", "k_norm.bias": "k_norm.bias"}
_WIDE = {"read_logit": "read", "write_logit": "write", "retention_logit": "retain"}
_MOE = {"shortcut_norm.weight": "ffn_shortcut_norm.weight", "gate.weight": "ffn_gate_inp.weight",
        "shortcut_wide_residual.read_logit": "wres_shortcut_read.weight", "router_biases": "exp_probs_b.bias",
        "routed_expert_down_proj.weight": "ffn_routed_down.weight", "routed_expert_norm.weight": "ffn_routed_norm.weight",
        "routed_expert_up_proj.weight": "ffn_routed_up.weight", "shared_experts.w1.weight": "ffn_up_shexp.weight",
        "shared_experts.w2.weight": "ffn_down_shexp.weight"}
_CONV = ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")
EXPERT_STACKS = {"w1": "up", "w2": "down"}


def gguf_tensor_names(spec: NemochonkSpec) -> dict[str, str]:
    """Runtime name to GGUF name, for everything but the experts and the merged convolution."""
    names = {"model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight",
             "model.norm.weight": "output_norm.weight",
             "model.wide_residual_readout.read_logit": "output_wres_read.weight"}
    for block in spec.blocks:
        ours, theirs = f"model.layers.{block.index}.", f"blk.{block.index}."

        def add(prefix: str, table: Mapping[str, str], stem: str = "", suffix: str = "") -> None:
            names.update({f"{ours}{prefix}{a}": f"{theirs}{stem}{b}{suffix}" for a, b in table.items()})

        add("", {"input_layernorm.weight": "attn_norm.weight"})
        add("attention_wide_residual.", _WIDE, "wres_attn_", ".weight")
        add("self_attn.", _GDP if block.is_gdp else _MQA)
        if block.has_indexer:
            add("self_attn.indexer.", _INDEXER, "indexer.")
        if block.has_ffn:
            add("", {"post_attention_layernorm.weight": "ffn_norm.weight"})
            add("ffn_wide_residual.", _WIDE, "wres_ffn_", ".weight")
        if block.ffn == "dense":
            add("mlp.", {"w1.weight": "ffn_up.weight", "w2.weight": "ffn_down.weight"})
        elif block.is_moe:
            add("mlp.", _MOE)
    return names


MTP_ARCHITECTURE = "nemochonk"
_MTP_LAYER = "mtp.layers.0."
_MTP = {"mtp.linear.weight": "nextn.eh_proj.weight", "mtp.norm_e.weight": "nextn.enorm.weight",
        "mtp.norm_h.weight": "nextn.hnorm.weight", "mtp.norm.weight": "nextn.shared_head_norm.weight",
        _MTP_LAYER + "input_layernorm.weight": "attn_norm.weight",
        _MTP_LAYER + "post_attention_layernorm.weight": "ffn_norm.weight",
        **{f"{_MTP_LAYER}self_attn.{a}": b for a, b in _MQA.items()},
        **{f"{_MTP_LAYER}self_attn.indexer.{a}": f"indexer.{b}" for a, b in _INDEXER.items()},
        **{f"{_MTP_LAYER}mlp.{a}": b for a, b in _MOE.items() if "shortcut" not in a},
        _MTP_LAYER + "mlp.routed_expert_down_proj.weight": "ffn_latent_down.weight",
        _MTP_LAYER + "mlp.routed_expert_up_proj.weight": "ffn_latent_up.weight",
        **{f"{_MTP_LAYER}mlp.experts.{a}.weight": f"ffn_{b}_exps.weight" for a, b in EXPERT_STACKS.items()}}
_MTP_SHORTCUT = {_MTP_LAYER + "mlp.shortcut_norm.weight": _MOE["shortcut_norm.weight"]}


def mtp_head_from_gguf(info: GGUFModelInfo, spec: NemochonkSpec) -> tuple[NemochonkMTPConfig, dict[str, str]]:
    """Settings and tensor names of a draft head that is a GGUF of its own, made for the model of ``spec``.

    Such a file is the block after the model's last one. Its header does not hold the draft depth,
    how the inputs are normalized, or which caches are FP8: they are those of Mistral's checkpoints.
    """

    def get(key: str) -> Any:
        try:
            return info.metadata[f"{MTP_ARCHITECTURE}.{key}"]
        except KeyError:
            raise NemochonkCapabilityMiss(f"the draft head has no {MTP_ARCHITECTURE}.{key}") from None

    if info.architecture != MTP_ARCHITECTURE or int(get("nextn_predict_layers")) != 1:
        raise NemochonkCapabilityMiss(f"{info.path.name} is not a one-layer NemoChonk draft head")
    if not get("expert_weights_norm") or int(get("expert_gating_func")) != 2:
        raise NemochonkCapabilityMiss("only normalized sigmoid expert weights are implemented")
    ours = {"block_count": len(spec.blocks) + 1, "expert_used_count": spec.num_experts_per_tok,
            "attention.head_count": spec.num_attention_heads, "router_bias_space": spec.router_bias_space}
    for key, value in ours.items():
        if get(key) != value:
            raise NemochonkCapabilityMiss(f"the draft head has {key} {get(key)!r}, the model needs {value!r}")
    if not np.isclose(get("expert_weights_scale"), spec.routed_scale, rtol=1e-6):
        raise NemochonkCapabilityMiss("the draft head scales its experts differently from the model")
    prefix = f"blk.{len(spec.blocks)}."
    found = {tensor.name: tensor for tensor in info.tensors}
    shortcut = all(prefix + name in found for name in _MTP_SHORTCUT.values())
    names = {ours: prefix + theirs for ours, theirs in (_MTP | (_MTP_SHORTCUT if shortcut else {})).items()}
    if found.keys() != set(names.values()):
        raise NemochonkCapabilityMiss(
            f"tensors that do not fit a draft head: {sorted(found.keys() ^ set(names.values()))[:4]}")
    config = NemochonkMTPConfig(
        n_layers=1, depth=3, is_moe=True, shortcut_moe=shortcut, norm_strategy="megatron",
        dsa_topk=int(get("attention.indexer.top_k")), dsa_n_heads=int(get("attention.indexer.head_count")),
        dsa_head_dim=int(get("attention.indexer.key_length")),
        dsa_norm_eps=float(get("attention.layer_norm_epsilon")), dsa_fp8_indexer=True, dsa_fp8_kv_cache=False,
        dsa_q_amax_floor=1e-10, dsa_k_amax_floor=1e-10, dsa_fp8_kv_cache_scale_floor=0.0)
    for name, (kind, shape) in expected_nemochonk_mtp_tensors(replace(spec, mtp=config)).items():
        if kind == "mxfp4_scale":
            continue  # Inside the blocks of its weights.
        tensor = found[names[name]]
        if kind == "mxfp4":
            shape = (*shape[:-1], shape[-1] * 2)
        types = {"mxfp4": {"MXFP4"}, "bf16": {"BF16"}}.get(kind, {"BF16", "F32"})
        if tensor.shape != tuple(shape) or tensor.ggml_type_name not in types:
            raise NemochonkCapabilityMiss(
                f"{tensor.name} is {tensor.ggml_type_name} {tensor.shape}, expected {sorted(types)} {tuple(shape)}")
    return config, names


_VISION = {"vision_encoder.patch_conv.weight": "v.patch_embd.weight", "vision_encoder.ln_pre.weight": "v.pre_ln.weight",
           "pre_mm_projector_norm.weight": "mm.input_norm.weight",
           "patch_merger.merging_layer.weight": "mm.patch_merger.weight",
           "vision_language_adapter.w_in.weight": "mm.1.weight", "vision_language_adapter.w_out.weight": "mm.2.weight"}
_VISION_LAYER = {"attention_norm": "ln1", "ffn_norm": "ln2", "attention.wq": "attn_q", "attention.wk": "attn_k",
                 "attention.wv": "attn_v", "attention.wo": "attn_out", "feed_forward.w1": "ffn_gate",
                 "feed_forward.w2": "ffn_down", "feed_forward.w3": "ffn_up"}


def vision_from_gguf(
    info: GGUFModelInfo, spec: NemochonkSpec, tokens: list[str]
) -> tuple[NemochonkVisionConfig, dict[str, str]]:
    """Settings and tensor names of a vision tower (mmproj GGUF) for the model of ``spec`` with ``tokens``."""

    def get(key: str) -> Any:
        try:
            return info.metadata[f"clip.{key}"]
        except KeyError:
            raise NemochonkCapabilityMiss(f"the vision tower has no clip.{key}") from None

    if info.architecture != "clip" or info.metadata.get("clip.projector_type") != "pixtral":
        raise NemochonkCapabilityMiss(f"{info.path.name} is not a Pixtral vision tower")
    if get("vision.projection_dim") != spec.hidden_size:
        raise NemochonkCapabilityMiss(
            f"the vision tower is for hidden size {get('vision.projection_dim')}, the model has {spec.hidden_size}")
    from hipengine.generation.nemochonk_multimodal import PIXTRAL_MEAN, PIXTRAL_STD
    fixed = {"use_silu": True, "vision.attention.layer_norm_epsilon": 1e-5, "vision.image_mean": PIXTRAL_MEAN,
             "vision.image_std": PIXTRAL_STD}
    for key, value in fixed.items():
        if not np.allclose(get(key), value, rtol=1e-5, atol=0):
            raise NemochonkCapabilityMiss(f"unsupported clip.{key}: {get(key)!r}")
    ids = {}
    for field, token in (("image", "[IMG]"), ("image_break", "[IMG_BREAK]"), ("image_end", "[IMG_END]")):
        if token not in tokens:
            raise NemochonkCapabilityMiss(f"the tokenizer has no {token}")
        ids[f"{field}_token_id"] = tokens.index(token)
    size = int(get("vision.image_size"))
    # A tower of these files is Mistral's: its projector has no bias, a norm first and the approximate GELU.
    config = NemochonkVisionConfig(
        hidden_size=int(get("vision.embedding_length")), num_hidden_layers=int(get("vision.block_count")),
        num_attention_heads=int(get("vision.attention.head_count")),
        intermediate_size=int(get("vision.feed_forward_length")), patch_size=int(get("vision.patch_size")),
        spatial_merge_size=int(get("vision.spatial_merge_size")), image_size=size, max_image_size=size, num_channels=3,
        rope_theta=float(get("rope.freq_base")), mm_projector_id="patch_merge", adapter_bias=False,
        add_pre_mm_projector_layer_norm=True, projector_gelu_tanh_approximate=True, **ids)
    names = _VISION | {
        f"vision_encoder.transformer.layers.{layer}.{ours}.weight": f"v.blk.{layer}.{theirs}.weight"
        for layer in range(config.num_hidden_layers) for ours, theirs in _VISION_LAYER.items()}
    found = {tensor.name: tensor for tensor in info.tensors}
    shapes = expected_nemochonk_vision_tensors(config) | {
        "vision_language_adapter.w_in.weight": (spec.hidden_size, config.hidden_size),
        "vision_language_adapter.w_out.weight": (spec.hidden_size, spec.hidden_size)}
    for name, shape in shapes.items():
        tensor = found.get(names[name])
        if tensor is None or tensor.shape != tuple(shape) or tensor.ggml_type_name not in ("BF16", "F32"):
            have = "is missing" if tensor is None else f"is {tensor.ggml_type_name} {tensor.shape}"
            raise NemochonkCapabilityMiss(f"{names[name]} {have}, expected BF16 or F32 {tuple(shape)}")
    return config, names


class NemochonkGGUFWeights(NemochonkHostWeights):
    """Host access to a (sharded) GGUF under the runtime names.

    ``storage`` returns the packed bytes, whose matrices expect rotated input.
    ``[]`` and ``expert_matrix`` return FP32 matrices for unrotated input. Nothing
    is cached.
    """

    def __init__(self, path: str | Path) -> None:
        shards = [scan_gguf(p) for p in discover_gguf_files(path)]
        # A draft head may be in the same folder.
        shards = [shard for shard in shards if shard.architecture == ARCHITECTURE] or shards
        count = int(shards[0].metadata.get("split.count", 1) or 1)
        suffix = f"-00001-of-{count:05d}.gguf"
        if len(shards) == 1 and count > 1 and shards[0].path.name.endswith(suffix):
            # The first shard names the model; the others are next to it.
            first = shards[0].path
            stem = first.name.removesuffix(suffix)
            others = [first.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(2, count + 1)]
            shards += [scan_gguf(p) for p in others if p.is_file()]
        self.path, self.metadata = shards[0].path, shards[0].metadata
        numbers = [int(shard.metadata.get("split.no", 0)) for shard in shards]
        if numbers != list(range(count)):
            raise NemochonkCapabilityMiss(f"the GGUF has {count} shards, found numbers {numbers}")
        self.tensors: dict[str, tuple[Path, GGUFTensorInfo]] = {
            tensor.name: (shard.path, tensor) for shard in shards for tensor in shard.tensors}
        super().__init__(nemochonk_spec_from_gguf(self.metadata), arrays={})
        self.rotations = InputRotations.from_metadata(self.metadata)
        self.names = gguf_tensor_names(self.spec)
        self._check()

    def _check(self) -> None:
        spec = self.spec
        expected = {name: tuple(shape) for name, (_, shape) in expected_nemochonk_tensors(spec).items()
                    if ".mlp.experts." not in name and not name.endswith(_CONV)}
        if expected.keys() != self.names.keys():
            raise NemochonkCapabilityMiss(f"unmapped weights: {sorted(expected.keys() ^ self.names.keys())[:4]}")
        shapes = {self.names[name]: shape for name, shape in expected.items()}
        for block in spec.blocks:
            if block.is_gdp:
                shapes[f"blk.{block.index}.ssm_conv1d.weight"] = (spec.gdp_conv_dim, spec.gdp_conv_kernel)
            if block.is_moe:
                for projection, stack in EXPERT_STACKS.items():
                    n, k = self.expert_shape(projection)
                    in_high, _ = self.expert_tiers(block.index, projection)
                    for high, rows in ((True, int(in_high.sum())), (False, int((~in_high).sum()))):
                        if rows:
                            name = self._stack(block.index, projection, high)
                            shapes[f"{name}.weight"] = (rows, n, k)
                            shapes[f"{name}.scale"] = (rows, n)
        for name, shape in shapes.items():
            if name not in self.tensors:
                raise NemochonkCapabilityMiss(f"the GGUF has no {name}")
            found = self.tensors[name][1].shape
            if int(np.prod(found)) != int(np.prod(shape)) or found[-1] != shape[-1]:
                raise NemochonkCapabilityMiss(f"{name} has shape {found}, expected {shape}")

    def _find(self, read, *folders: str) -> Path | None:
        """The first GGUF ``read`` accepts, next to the model or in a nearby folder whose name has one of ``folders``."""
        from hipengine.loading.qwen4_exp_mtp_gguf import discover_qwen4_exp_mtp_sidecar

        def fits(info: GGUFModelInfo) -> bool:
            try:
                read(info)
            except NemochonkCapabilityMiss:
                return False
            return True

        return discover_qwen4_exp_mtp_sidecar(self.path, accept=fits, folders=folders)

    def find_mtp_head(self) -> Path | None:
        return self._find(lambda info: mtp_head_from_gguf(info, self.spec), "mtp")

    def find_vision_tower(self) -> Path | None:
        return self._find(self._vision, "mmproj", "vision", "mtp")

    def _vision(self, info: GGUFModelInfo) -> tuple[NemochonkVisionConfig, dict[str, str]]:
        return vision_from_gguf(info, self.spec, list(self.metadata.get("tokenizer.ggml.tokens", ())))

    def file_bytes(self) -> int:
        """Size of the files the weights come from."""
        return sum(path.stat().st_size for path in {path for path, _ in self.tensors.values()})

    def add_mtp_head(self, path: str | Path) -> None:
        """Take the draft head from its own GGUF."""
        info = scan_gguf(path)
        config, names = mtp_head_from_gguf(info, self.spec)
        self._add(info, names, mtp=config)

    def add_vision_tower(self, path: str | Path) -> None:
        """Take the vision tower from its own GGUF."""
        info = scan_gguf(path)
        config, names = self._vision(info)
        self._vision_names = names
        self._add(info, names, vision=config, vision_declared=True)

    def _add(self, info: GGUFModelInfo, names: Mapping[str, str], **settings: Any) -> None:
        self.spec = replace(self.spec, **settings)
        self.names.update(names)
        self.tensors.update({tensor.name: (info.path, tensor) for tensor in info.tensors})

    def vision_weights(self) -> dict[str, np.ndarray]:
        """The vision tower's tensors as stored: FP32, or uint16 bits of BF16."""
        return {ours: self.storage(theirs) for ours, theirs in self._vision_names.items()}

    def expert_shape(self, projection: str) -> tuple[int, int]:
        latent, inner = self.spec.expert_latent_dim, self.spec.expert_hidden_dim
        return (inner, latent) if projection == "w1" else (latent, inner)

    @staticmethod
    def _stack(block: int, projection: str, high: bool) -> str:
        return f"blk.{block}.ffn_{EXPERT_STACKS[projection]}_exps{'_hi' if high else ''}"

    def expert_stack(self, block: int, projection: str, high: bool) -> tuple[str, str]:
        """GGUF names of one tier's weights and row scales."""
        name = self._stack(block, projection, high)
        return f"{name}.weight", f"{name}.scale"

    def expert_tiers(self, block: int, projection: str) -> tuple[np.ndarray, np.ndarray]:
        stem = f"blk.{block}.ffn_{EXPERT_STACKS[projection]}_map_"
        return split_expert_tiers(self.storage(f"{stem}lo.weight"), self.storage(f"{stem}hi.weight"))

    def storage(self, name: str) -> np.ndarray:
        """Read-only map of a GGUF tensor as stored."""
        if name not in self.tensors:
            raise NemochonkCapabilityMiss(f"the GGUF has no {name}")
        path, info = self.tensors[name]
        return np.memmap(path, mode="r", dtype=numpy_storage_dtype(info.ggml_type), offset=info.data_offset,
                         shape=info.byte_shape)

    def _float32(self, name: str, expert: int | None = None) -> np.ndarray:
        raw, info = self.storage(name), self.tensors[name][1]
        if expert is not None:
            raw = raw[expert]
        if info.ggml_type_name == "BF16":
            values = bf16_bits_to_float32(np.asarray(raw))
        else:
            values = np.asarray(dequantize_gguf_data(raw, info.ggml_type), np.float32)
        block = self.rotations.blocks.get(name)
        if block is None:
            return values
        # (H S)^T applied to each row: H is symmetric.
        return rotate_input(values, np.float32(1), block) * self.rotations.signs[values.shape[-1]]

    def has(self, name: str) -> bool:
        return name in self.names or (name.endswith(_CONV) and self._conv_owner(name) in self.tensors)

    @staticmethod
    def _conv_owner(name: str) -> str:
        return f"blk.{name.split('.')[2]}.ssm_conv1d.weight"

    def __getitem__(self, name: str) -> np.ndarray:
        if name.endswith(_CONV):
            spec = self.spec
            ends = np.cumsum([0, spec.gdp_q_dim, spec.gdp_k_dim, spec.gdp_v_dim])
            part = next(i for i, leaf in enumerate(_CONV) if name.endswith(leaf))
            values = self._float32(self._conv_owner(name)).reshape(spec.gdp_conv_dim, spec.gdp_conv_kernel)
            return values[ends[part]:ends[part + 1]]
        if name not in self.names:
            raise KeyError(f"NemoChonk weight {name!r} is not in the GGUF")
        values = self._float32(self.names[name])
        return a_log(values) if name.endswith(".A_log") else values

    def expert_matrix(self, block: int | str, projection: str, expert: int) -> np.ndarray:
        if str(block).startswith("mtp."):
            return self._float32(self.names[f"{block}.mlp.experts.{projection}.weight"], expert)
        in_high, rows = self.expert_tiers(int(block), projection)
        if not 0 <= expert < len(rows):
            raise IndexError(f"expert {expert} out of range for block {block} {projection}")
        row = int(rows[expert])
        weight, scale = self.expert_stack(int(block), projection, bool(in_high[expert]))
        row_scale = np.asarray(self.storage(scale)).reshape(-1, self.expert_shape(projection)[0])[row]
        return self._float32(weight, row) * row_scale[:, None]


__all__ = ["ARCHITECTURE", "EXPERT_STACKS", "InputRotations", "MTP_ARCHITECTURE", "NemochonkGGUFWeights", "a_log",
           "gguf_params", "gguf_tensor_names", "mtp_head_from_gguf", "nemochonk_spec_from_gguf", "split_expert_tiers",
           "vision_from_gguf"]
