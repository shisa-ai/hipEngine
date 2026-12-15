"""Validated split GGUF inventory for the Hy4 Flash text trunk."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from hipengine.loading.gguf import GGUFFormatError, GGUFModelInfo, GGUFTensorInfo, scan_gguf
from hipengine.loading.hy4_engram import ARCHITECTURE, ENGRAM_TABLE, EngramLayout
from hipengine.quant.gguf import GGMLQuantizationType as Q


_SPLIT_NAME = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")


def _split_count(initial: GGUFModelInfo) -> int:
    count = initial.metadata.get("split.count", 1)
    if type(count) is not int or not 1 <= count <= 99999:
        raise GGUFFormatError(f"invalid Hy4 split.count: {count!r}")
    return count


def hy4_shards(path: Path, initial: GGUFModelInfo) -> tuple[GGUFModelInfo, ...]:
    """Find the declared split, starting from the first shard or its directory."""
    count = _split_count(initial)
    if count == 1:
        return (initial,)
    match = _SPLIT_NAME.fullmatch(initial.path.name)
    if match is None or int(match[2]) != 1 or int(match[3]) != count:
        raise GGUFFormatError("Hy4 requires the first GGUF shard or its directory")
    root = path if path.is_dir() else initial.path.parent
    paths = tuple(root / f"{match[1]}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1))
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Hy4 GGUF download is incomplete; missing {', '.join(missing)}")
    return (initial, *(scan_gguf(p) for p in paths[1:]))


@dataclass(frozen=True)
class Hy4Config:
    layers: int
    hidden: int
    vocab: int
    context: int
    hc: int
    eps: float
    hc_eps: float
    hc_magnitude: float
    q_rank: int
    kv_rank: int
    qk: int
    value: int
    rope: int
    rope_base: float
    swa_rope_base: float
    heads: tuple[int, ...]
    window: int
    sliding: tuple[bool, ...]
    indexed: tuple[bool, ...]
    index_heads: int
    index_key: int
    index_top_k: int
    pool: int
    dense_layers: int
    dense_ff: int
    shared: int
    experts: int
    top_k: int
    expert_ff: int
    latent: int
    expert_scale: float
    clamps: tuple[float, ...]
    engram: EngramLayout

    @classmethod
    def from_header(cls, info: GGUFModelInfo) -> Hy4Config:
        m = info.metadata
        prefix = f"{ARCHITECTURE}."

        def get(key):
            try:
                return m[prefix + key]
            except KeyError:
                raise GGUFFormatError(f"missing Hy4 metadata: {prefix + key}") from None

        def integer(key, minimum=1):
            v = get(key)
            if type(v) is not int or v < minimum:
                raise GGUFFormatError(f"invalid Hy4 metadata {key}: {v!r}")
            return v

        def real(key):
            v = get(key)
            if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
                raise GGUFFormatError(f"invalid Hy4 metadata {key}: {v!r}")
            return float(v)

        n = integer("block_count")

        def array(key, kind, check):
            v = get(key)
            if not isinstance(v, (tuple, list)):
                v = [v] * n
            if len(v) != n or any(type(x) not in kind or not check(x) for x in v):
                raise GGUFFormatError(f"invalid Hy4 layer metadata {key}")
            return tuple(v)

        cfg = cls(
            n, integer("embedding_length"), integer("vocab_size"), integer("context_length"),
            integer("hyper_connection.count"), real("attention.layer_norm_rms_epsilon"),
            real("hyper_connection.epsilon"), real("hyper_connection.magnitude"),
            integer("attention.q_lora_rank"), integer("attention.kv_lora_rank"),
            integer("attention.key_length_mla"), integer("attention.value_length_mla"),
            integer("rope.dimension_count"), real("rope.freq_base"), real("rope.freq_base_swa"),
            array("attention.head_count", (int,), lambda x: x > 0), integer("attention.sliding_window"),
            array("attention.sliding_window_pattern", (bool,), lambda _: True),
            array("attention.indexer.types", (bool,), lambda _: True),
            integer("attention.indexer.head_count"), integer("attention.indexer.key_length"),
            integer("attention.indexer.top_k"), integer("attention.indexer.kpool", 2),
            integer("leading_dense_block_count", 0), integer("feed_forward_length"),
            integer("expert_shared_count"), integer("expert_count"), integer("expert_used_count"),
            integer("expert_feed_forward_length"), integer("expert_latent_length"), real("expert_weights_scale"),
            array("swiglu_clamp_exp", (int, float), lambda x: math.isfinite(x) and x > 0),
            EngramLayout.from_metadata(m),
        )
        if (
            cfg.top_k > cfg.experts or cfg.dense_layers > n or cfg.rope % 2
            or cfg.rope >= min(cfg.qk, cfg.index_key) or cfg.index_top_k % cfg.pool
            or cfg.index_top_k < 2 * cfg.pool or not any(cfg.sliding) or not any(cfg.indexed)
            or any(a and b for a, b in zip(cfg.sliding, cfg.indexed, strict=True))
            or integer("attention.head_count_kv") != 1
            or integer("attention.key_length") != cfg.kv_rank + cfg.rope
            or integer("attention.value_length") != cfg.kv_rank
            or integer("expert_gating_func") != 2 or get("expert_weights_norm") is not True
            or get("attention.indexer.kpool_select_tail") is not True
            or m.get(prefix + "rope.scaling.type", "none") != "none"
        ):
            raise GGUFFormatError("unsupported Hy4 MLA, indexer, RoPE or routed expert geometry")
        return cfg

    def expected_shapes(self) -> dict[str, tuple[int, ...]]:
        d, h, r, l = self.hidden, self.hc, self.kv_rank, self.latent
        x, q, k, v = self.expert_ff, self.q_rank, self.qk - self.rope, self.value
        out = {
            "token_embd.weight": (self.vocab, d), "output.weight": (self.vocab, d),
            "output_norm.weight": (d,), "output_hc_base.weight": (h,),
            "output_hc_fn.weight": (h, h * d), "output_hc_scale.weight": (1,),
            ENGRAM_TABLE: (self.engram.row_count, self.engram.width),
        }
        for i, heads in enumerate(self.heads):
            layer = {
                "attn_gate": (heads * v, d), "attn_k_b": (heads, r, k),
                "attn_kv_a_mqa": (r + self.rope, d), "attn_kv_a_norm": (r,),
                "attn_norm": (d,), "attn_output": (d, heads * v), "attn_q_a": (q, d),
                "attn_q_a_norm": (q,), "attn_q_b": (heads * self.qk, q),
                "attn_sinks": (heads,), "attn_v_b": (heads, v, r),
                "post_attention_norm": (d,), "ffn_norm": (d,), "post_ffw_norm": (d,),
            }
            for site in ("hc_attn", "hc_ffn"):
                layer.update({f"{site}_fn": (2 * h, h * d), f"{site}_base": (2 * h,), f"{site}_scale": (2,)})
            if self.indexed[i]:
                ik, ih = self.index_key, self.index_heads
                layer.update({
                    "indexer.attn_k": (ik, d), "indexer.attn_q_b": (ik * ih, q),
                    "indexer.k_norm": (ik,), "indexer.proj": (ih, d),
                    "indexer_compressor_ape": (self.pool, ik), "indexer_compressor_gate": (ik, ik),
                    "indexer_compressor_norm": (ik,), "indexer_compressor_value": (ik, ik),
                })
            if i in self.engram.layers:
                layer.update({
                    "engram_gate": (h, d), "engram_hc_scale": (h, d),
                    "engram_kv": ((h + 1) * d, self.engram.columns * self.engram.width),
                    "engram_kv_b": (h + 1, d), "engram_lookup_norm": (self.engram.columns, self.engram.width),
                    "engram_pre_gamma": (d,),
                })
            if i < self.dense_layers:
                f = self.dense_ff
                layer.update(ffn_gate=(f, d), ffn_up=(f, d), ffn_down=(d, f))
            else:
                s, e = x * self.shared, self.experts
                layer.update({
                    "ffn_gate_inp": (e, d), "ffn_routed_down": (l, d), "ffn_routed_up": (d, l),
                    "ffn_gate_exps": (e, x, l), "ffn_up_exps": (e, x, l), "ffn_down_exps": (e, l, x),
                    "ffn_gate_shexp": (s, d), "ffn_up_shexp": (s, d), "ffn_down_shexp": (d, s),
                })
                # Some exports have no router selection bias. Validate it if present.
            out.update((f"blk.{i}.{key}.weight", shape) for key, shape in layer.items())
        return out


@dataclass(frozen=True)
class Hy4ModelMap:
    config: Hy4Config
    weights: Mapping[str, tuple[Path, GGUFTensorInfo]]


def build_hy4_map(parts: tuple[GGUFModelInfo, ...]) -> Hy4ModelMap:
    if not parts:
        raise GGUFFormatError("Hy4 needs at least one GGUF shard")
    first = parts[0]
    cfg = Hy4Config.from_header(first)
    count = _split_count(first)
    if len(parts) != count:
        raise GGUFFormatError(f"Hy4 needs {count} GGUF shards, found {len(parts)}")
    declared = first.metadata.get("split.tensors.count")
    if count > 1 and (type(declared) is not int or declared <= 0):
        raise GGUFFormatError("Hy4 split is missing a valid split.tensors.count")
    refs = {}
    for i, part in enumerate(parts):
        if (part.architecture not in (None, ARCHITECTURE)
                or part.metadata.get("split.no", 0) != i
                or _split_count(part) != count
                or part.metadata.get("split.tensors.count") != declared):
            raise GGUFFormatError(f"inconsistent Hy4 split metadata in {part.path}")
        for tensor in part.tensors:
            if tensor.name in refs:
                raise GGUFFormatError(f"duplicate Hy4 tensor {tensor.name}")
            refs[tensor.name] = part.path, tensor
    if declared is not None and declared != len(refs):
        raise GGUFFormatError("Hy4 tensor count does not match split.tensors.count")
    shapes = cfg.expected_shapes()
    for i in range(cfg.dense_layers, cfg.layers):
        name = f"blk.{i}.exp_probs_b.bias"
        if name in refs:
            shapes[name] = (cfg.experts,)
    weights = {}
    for name, shape in shapes.items():
        if name not in refs:
            raise GGUFFormatError(f"missing Hy4 tensor {name}")
        path, tensor = refs[name]
        if tensor.shape != shape:
            raise GGUFFormatError(f"{name}: expected Hy4 shape {shape}, got {tensor.shape}")
        qtype = Q(tensor.ggml_type)
        allowed = {Q.F32, Q.F16, Q.BF16} if len(shape) == 1 else {Q.F32, Q.F16, Q.BF16, Q.Q8_0}
        if name.endswith("_exps.weight"):
            allowed = {Q.Q4_K}
        elif name == ENGRAM_TABLE:
            allowed.add(Q.IQ4_NL)
        if qtype not in allowed:
            raise GGUFFormatError(f"{name}: unsupported Hy4 tensor codec {qtype.name}")
        weights[name] = path, tensor
    return Hy4ModelMap(cfg, MappingProxyType(weights))
