"""Strict GGUF contract for the Qwen4Exp MTP-only sidecar.

The target GGUF intentionally omits ``mtp.*``. The sidecar is one self-contained
draft artifact with shared embedding/head tensors, a final hyper-connection
mixer, the three NextN input tensors, and one full Qwen4Exp attention+MoE block
at ``blk.<block_count - 1>``. This module validates that artifact without
materializing tensor payloads.

Two declared layouts are supported:

* Qwen3.8-Flash-Next (49 blocks, block 48): the final mixer is stored as
  ``output_hc_{norm,down,up}`` and the hyper-connection down/inject rows are
  separate tensors.
* Qwen4-35B-A3B (41 blocks, block 40): the final mixer is stored under
  ``blk.40.nextn.hc_head_{norm,down,up}`` and the hyper-connection down/inject
  rows are merged into ``hc_{attn,ffn}_down_inject`` (low-rank rows first, then
  the inject rows). The map splits the merged rows into the separate slots the
  runtime already binds.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo
from hipengine.loading.qwen4_exp_gguf import (
    Qwen4ExpGGUFTensorRef,
    _row_range_ref,
)

MTP_BLOCK_ID = 48


class Qwen4ExpMTPGGUFError(ValueError):
    """Raised when an MTP-only Qwen4Exp GGUF drifts from the pinned contract."""


@dataclass(frozen=True)
class Qwen4ExpMTPLayout:
    """One declared MTP sidecar layout."""

    name: str
    block_id: int
    block_count: int
    context_length: int
    hidden_size: int
    residual_branch_count: int
    residual_low_rank: int
    attention_head_count: int
    attention_kv_head_count: int
    attention_key_length: int
    indexer_head_count: int
    indexer_key_length: int
    expert_count: int
    expert_used_count: int
    expert_feed_forward_length: int
    shared_expert_feed_forward_length: int
    vocab_size: int = 248_320
    rms_epsilon: float = 1.0e-6
    #: ``None`` stores the final mixer at the root (Flash-Next); a prefix such
    #: as ``blk.40.nextn.`` stores it inside the NextN block (Qwen4-35B).
    root_head_prefix: str | None = None
    #: True when the hyper-connection down and inject rows share one tensor.
    merged_hyper_connections: bool = False
    #: The MTP block's own attention compress ratio: 0 for the dense Flash-Next
    #: tail, 4 for the Qwen4-35B QSA block.
    mtp_compress_ratio: int = 0

    @property
    def residual_width(self) -> int:
        return self.hidden_size * self.residual_branch_count

    @property
    def block(self) -> str:
        return f"blk.{self.block_id}."

    def root_slots(self) -> dict[str, str]:
        prefix = self.root_head_prefix
        return {
            "root.token_embedding": "token_embd.weight",
            "root.lm_head": "output.weight",
            "root.head_hc_norm": (
                prefix + "hc_head_norm.weight"
                if prefix else "output_hc_norm.weight"
            ),
            "root.head_hc_down": (
                prefix + "hc_head_down.weight"
                if prefix else "output_hc_down.weight"
            ),
            "root.head_hc_up": (
                prefix + "hc_head_up.weight"
                if prefix else "output_hc_up.weight"
            ),
        }

    def input_slots(self) -> dict[str, str]:
        return {
            "nextn.eh_proj": self.block + "nextn.eh_proj.weight",
            "nextn.enorm": self.block + "nextn.enorm.weight",
            "nextn.hnorm": self.block + "nextn.hnorm.weight",
        }

    def layer_suffixes(self) -> dict[str, str]:
        """Direct on-disk suffixes for the MTP block's layer slots."""

        suffixes = {
            "hc_attn_norm": "hc_attn_norm.weight",
            "hc_attn_up": "hc_attn_up.weight",
            "hc_ffn_norm": "hc_ffn_norm.weight",
            "hc_ffn_up": "hc_ffn_up.weight",
            "attn_q": "attn_q.weight",
            "attn_q_norm": "attn_q_norm.weight",
            "attn_k": "attn_k.weight",
            "attn_k_norm": "attn_k_norm.weight",
            "attn_v": "attn_v.weight",
            "attn_output": "attn_output.weight",
            "index_q": "indexer.q_proj.weight",
            "index_k": "indexer.k_proj.weight",
            "index_q_norm": "indexer.q_norm.weight",
            "index_k_norm": "indexer.k_norm.weight",
            "router": "ffn_gate_inp.weight",
            "shared_expert_gate": "ffn_gate_inp_shexp.weight",
            "expert_gate": "ffn_gate_exps.weight",
            "expert_up": "ffn_up_exps.weight",
            "expert_down": "ffn_down_exps.weight",
            "shared_gate": "ffn_gate_shexp.weight",
            "shared_up": "ffn_up_shexp.weight",
            "shared_down": "ffn_down_shexp.weight",
        }
        if not self.merged_hyper_connections:
            suffixes.update({
                "hc_attn_down": "hc_attn_down.weight",
                "hc_attn_inject": "hc_attn_inject.weight",
                "hc_ffn_down": "hc_ffn_down.weight",
                "hc_ffn_inject": "hc_ffn_inject.weight",
            })
        return suffixes

    def separate_layer_suffixes(self) -> dict[str, str]:
        """Canonical names for the slots the runtime binds, merged or not."""

        suffixes = dict(self.layer_suffixes())
        suffixes.update({
            "hc_attn_down": "hc_attn_down.weight",
            "hc_attn_inject": "hc_attn_inject.weight",
            "hc_ffn_down": "hc_ffn_down.weight",
            "hc_ffn_inject": "hc_ffn_inject.weight",
        })
        return suffixes

    def merged_slots(self) -> dict[str, tuple[str, str]]:
        if not self.merged_hyper_connections:
            return {}
        return {
            "hc_attn_down_inject.weight": ("hc_attn_down", "hc_attn_inject"),
            "hc_ffn_down_inject.weight": ("hc_ffn_down", "hc_ffn_inject"),
        }

    def layer_slots(self) -> dict[str, str]:
        return {
            f"layers.0.{slot}": self.block + suffix
            for slot, suffix in self.layer_suffixes().items()
        }

    def direct_slot_names(self) -> dict[str, str]:
        return {
            **self.root_slots(),
            **self.input_slots(),
            **self.layer_slots(),
        }

    def required_tensor_names(self) -> tuple[str, ...]:
        names = list(self.root_slots().values())
        names.extend(self.input_slots().values())
        names.extend(self.block + suffix for suffix in self.layer_suffixes().values())
        names.extend(self.block + suffix for suffix in self.merged_slots())
        return tuple(names)

    def expected_shapes(self) -> dict[str, tuple[int, ...]]:
        hidden, residual, low_rank = (
            self.hidden_size, self.residual_width, self.residual_low_rank
        )
        block = self.block
        root = self.root_slots()
        shapes = {
            "token_embd.weight": (self.vocab_size, hidden),
            "output.weight": (self.vocab_size, hidden),
            root["root.head_hc_norm"]: (residual,),
            root["root.head_hc_down"]: (low_rank, residual),
            root["root.head_hc_up"]: (residual, low_rank),
            block + "nextn.eh_proj.weight": (hidden, 2 * hidden),
            block + "nextn.enorm.weight": (hidden,),
            block + "nextn.hnorm.weight": (residual,),
            block + "hc_attn_norm.weight": (residual,),
            block + "hc_attn_up.weight": (residual, low_rank),
            block + "hc_ffn_norm.weight": (residual,),
            block + "hc_ffn_up.weight": (residual, low_rank),
            block + "attn_q.weight": (
                2 * self.attention_head_count * self.attention_key_length, hidden,
            ),
            block + "attn_q_norm.weight": (self.attention_key_length,),
            block + "attn_k.weight": (
                self.attention_kv_head_count * self.attention_key_length, hidden,
            ),
            block + "attn_k_norm.weight": (self.attention_key_length,),
            block + "attn_v.weight": (
                self.attention_kv_head_count * self.attention_key_length, hidden,
            ),
            block + "attn_output.weight": (
                hidden, self.attention_head_count * self.attention_key_length,
            ),
            block + "indexer.q_proj.weight": (
                self.indexer_head_count * self.indexer_key_length, hidden,
            ),
            block + "indexer.k_proj.weight": (self.indexer_key_length, hidden),
            block + "indexer.q_norm.weight": (self.indexer_key_length,),
            block + "indexer.k_norm.weight": (self.indexer_key_length,),
            block + "ffn_gate_inp.weight": (self.expert_count, hidden),
            block + "ffn_gate_inp_shexp.weight": (hidden,),
            block + "ffn_gate_exps.weight": (
                self.expert_count, self.expert_feed_forward_length, hidden,
            ),
            block + "ffn_up_exps.weight": (
                self.expert_count, self.expert_feed_forward_length, hidden,
            ),
            block + "ffn_down_exps.weight": (
                self.expert_count, hidden, self.expert_feed_forward_length,
            ),
            block + "ffn_gate_shexp.weight": (
                self.shared_expert_feed_forward_length, hidden,
            ),
            block + "ffn_up_shexp.weight": (
                self.shared_expert_feed_forward_length, hidden,
            ),
            block + "ffn_down_shexp.weight": (
                hidden, self.shared_expert_feed_forward_length,
            ),
        }
        if self.merged_hyper_connections:
            shapes.update({
                block + "hc_attn_down_inject.weight": (
                    low_rank + self.residual_branch_count, residual,
                ),
                block + "hc_ffn_down_inject.weight": (
                    low_rank + self.residual_branch_count, residual,
                ),
            })
        else:
            shapes.update({
                block + "hc_attn_down.weight": (low_rank, residual),
                block + "hc_attn_inject.weight": (self.residual_branch_count, residual),
                block + "hc_ffn_down.weight": (low_rank, residual),
                block + "hc_ffn_inject.weight": (self.residual_branch_count, residual),
            })
        return shapes

    def expected_qtypes(self) -> dict[str, str]:
        names = set(self.required_tensor_names())
        result = {name: "Q8_0" for name in names}
        root = self.root_slots()
        block = self.block
        for name in (
            root["root.head_hc_norm"],
            block + "nextn.enorm.weight",
            block + "nextn.hnorm.weight",
            block + "hc_attn_norm.weight",
            block + "hc_ffn_norm.weight",
            block + "attn_q_norm.weight",
            block + "attn_k_norm.weight",
            block + "indexer.q_norm.weight",
            block + "indexer.k_norm.weight",
            block + "ffn_gate_inp.weight",
            block + "ffn_gate_inp_shexp.weight",
        ):
            result[name] = "F32"
        result[block + "indexer.q_proj.weight"] = "BF16"
        result[block + "indexer.k_proj.weight"] = "BF16"
        return result


FLASH_NEXT_MTP_LAYOUT = Qwen4ExpMTPLayout(
    name="qwen3_8_flash_next",
    block_id=48,
    block_count=49,
    context_length=262_144,
    hidden_size=2_560,
    residual_branch_count=4,
    residual_low_rank=320,
    attention_head_count=24,
    attention_kv_head_count=2,
    attention_key_length=256,
    indexer_head_count=4,
    indexer_key_length=128,
    expert_count=512,
    expert_used_count=10,
    expert_feed_forward_length=640,
    shared_expert_feed_forward_length=640,
)

QWEN4_35B_MTP_LAYOUT = Qwen4ExpMTPLayout(
    name="qwen4_35b_a3b",
    block_id=40,
    block_count=41,
    context_length=1_048_576,
    hidden_size=2_048,
    residual_branch_count=4,
    residual_low_rank=256,
    attention_head_count=16,
    attention_kv_head_count=2,
    attention_key_length=256,
    indexer_head_count=4,
    indexer_key_length=128,
    expert_count=256,
    expert_used_count=8,
    expert_feed_forward_length=512,
    shared_expert_feed_forward_length=512,
    root_head_prefix="blk.40.nextn.",
    merged_hyper_connections=True,
    mtp_compress_ratio=4,
)

MTP_LAYOUTS = (FLASH_NEXT_MTP_LAYOUT, QWEN4_35B_MTP_LAYOUT)


@dataclass(frozen=True)
class Qwen4ExpMTPGGUFConfig:
    architecture: str
    block_count: int
    nextn_predict_layers: int
    context_length: int
    hidden_size: int
    vocab_size: int
    residual_branch_count: int
    residual_low_rank: int
    attention_head_count: int
    attention_kv_head_count: int
    attention_key_length: int
    indexer_head_count: int
    indexer_key_length: int
    expert_count: int
    expert_used_count: int
    expert_feed_forward_length: int
    shared_expert_feed_forward_length: int
    rms_epsilon: float
    block_id: int = MTP_BLOCK_ID

    @property
    def residual_width(self) -> int:
        return self.hidden_size * self.residual_branch_count


@dataclass(frozen=True)
class Qwen4ExpMTPGGUFValidation:
    config: Qwen4ExpMTPGGUFConfig
    metadata_errors: tuple[str, ...]
    missing_tensor_names: tuple[str, ...]
    unexpected_tensor_names: tuple[str, ...]
    duplicate_tensor_names: tuple[str, ...]
    shape_errors: tuple[str, ...]
    qtype_errors: tuple[str, ...]
    layout: Qwen4ExpMTPLayout = FLASH_NEXT_MTP_LAYOUT

    @property
    def passed(self) -> bool:
        return not (
            self.metadata_errors
            or self.missing_tensor_names
            or self.unexpected_tensor_names
            or self.duplicate_tensor_names
            or self.shape_errors
            or self.qtype_errors
        )


@dataclass(frozen=True)
class Qwen4ExpMTPGGUFMap:
    config: Qwen4ExpMTPGGUFConfig
    weights: Mapping[str, Qwen4ExpGGUFTensorRef]
    tensor_refs: tuple[Qwen4ExpGGUFTensorRef, ...]
    validation: Qwen4ExpMTPGGUFValidation
    part_paths: tuple[Path, ...]
    layout: Qwen4ExpMTPLayout = FLASH_NEXT_MTP_LAYOUT

    def weight(self, slot_path: str) -> Qwen4ExpGGUFTensorRef:
        try:
            return self.weights[str(slot_path)]
        except KeyError as exc:
            raise KeyError(f"unknown Qwen4Exp MTP slot {slot_path!r}") from exc


def required_qwen4_exp_mtp_tensor_names(
    layout: Qwen4ExpMTPLayout | None = None,
) -> tuple[str, ...]:
    return (layout or FLASH_NEXT_MTP_LAYOUT).required_tensor_names()


def _expected_shapes(
    layout: Qwen4ExpMTPLayout | None = None,
) -> dict[str, tuple[int, ...]]:
    return (layout or FLASH_NEXT_MTP_LAYOUT).expected_shapes()


def _expected_qtypes(
    layout: Qwen4ExpMTPLayout | None = None,
) -> dict[str, str]:
    return (layout or FLASH_NEXT_MTP_LAYOUT).expected_qtypes()


def _parse_config(
    info: GGUFModelInfo,
    layout: Qwen4ExpMTPLayout,
) -> tuple[Qwen4ExpMTPGGUFConfig, list[str]]:
    metadata = info.metadata

    def integer(key: str, default: int = 0) -> int:
        value = metadata.get(key, default)
        return int(value)

    def floating(key: str, default: float = 0.0) -> float:
        return float(metadata.get(key, default))

    config = Qwen4ExpMTPGGUFConfig(
        architecture=str(metadata.get("general.architecture", "")),
        block_count=integer("qwen4exp.block_count"),
        nextn_predict_layers=integer("qwen4exp.nextn_predict_layers"),
        context_length=integer("qwen4exp.context_length"),
        hidden_size=integer("qwen4exp.embedding_length"),
        vocab_size=layout.vocab_size,
        residual_branch_count=integer("qwen4exp.hyper_connection.count"),
        residual_low_rank=integer("qwen4exp.hyper_connection.low_rank"),
        attention_head_count=integer("qwen4exp.attention.head_count"),
        attention_kv_head_count=integer("qwen4exp.attention.head_count_kv"),
        attention_key_length=integer("qwen4exp.attention.key_length"),
        indexer_head_count=integer("qwen4exp.attention.indexer.head_count"),
        indexer_key_length=integer("qwen4exp.attention.indexer.key_length"),
        expert_count=integer("qwen4exp.expert_count"),
        expert_used_count=integer("qwen4exp.expert_used_count"),
        expert_feed_forward_length=integer("qwen4exp.expert_feed_forward_length"),
        shared_expert_feed_forward_length=integer(
            "qwen4exp.expert_shared_feed_forward_length"
        ),
        rms_epsilon=floating("qwen4exp.attention.layer_norm_rms_epsilon"),
        block_id=layout.block_id,
    )
    expected = {
        "architecture": "qwen4exp",
        "block_count": layout.block_count,
        "nextn_predict_layers": 1,
        "context_length": layout.context_length,
        "hidden_size": layout.hidden_size,
        "residual_branch_count": layout.residual_branch_count,
        "residual_low_rank": layout.residual_low_rank,
        "attention_head_count": layout.attention_head_count,
        "attention_kv_head_count": layout.attention_kv_head_count,
        "attention_key_length": layout.attention_key_length,
        "indexer_head_count": layout.indexer_head_count,
        "indexer_key_length": layout.indexer_key_length,
        "expert_count": layout.expert_count,
        "expert_used_count": layout.expert_used_count,
        "expert_feed_forward_length": layout.expert_feed_forward_length,
        "shared_expert_feed_forward_length": layout.shared_expert_feed_forward_length,
    }
    errors = [
        f"{field}={getattr(config, field)!r}, expected {value!r}"
        for field, value in expected.items()
        if getattr(config, field) != value
    ]
    if not isclose(config.rms_epsilon, layout.rms_epsilon, rel_tol=0.0, abs_tol=1.0e-12):
        errors.append(
            f"rms_epsilon={config.rms_epsilon!r}, expected {layout.rms_epsilon!r}"
        )
    ratios = tuple(
        int(value)
        for value in metadata.get("qwen4exp.attention.compress_ratios", ())
    )
    if (
        len(ratios) != layout.block_count
        or ratios[-1:] != (layout.mtp_compress_ratio,)
    ):
        errors.append(
            "attention.compress_ratios must contain "
            f"{layout.block_count} rows with MTP tail {layout.mtp_compress_ratio}"
        )
    return config, errors


def _matching_layouts(info: GGUFModelInfo) -> tuple[Qwen4ExpMTPLayout, ...]:
    """Return the declared layouts whose metadata matches this sidecar."""

    metadata = info.metadata
    matches = []
    for layout in MTP_LAYOUTS:
        if (
            int(metadata.get("qwen4exp.block_count", 0)) == layout.block_count
            and int(metadata.get("qwen4exp.embedding_length", 0)) == layout.hidden_size
            and int(metadata.get("qwen4exp.expert_count", 0)) == layout.expert_count
        ):
            matches.append(layout)
    return tuple(matches)


def validate_qwen4_exp_mtp_gguf(
    infos: Sequence[GGUFModelInfo],
    *,
    layout: Qwen4ExpMTPLayout | None = None,
) -> Qwen4ExpMTPGGUFValidation:
    parts = tuple(infos)
    if not parts:
        raise Qwen4ExpMTPGGUFError("at least one Qwen4Exp MTP GGUF part is required")
    metadata_info = next(
        (info for info in parts if info.metadata.get("general.architecture") == "qwen4exp"),
        parts[0],
    )
    active = layout
    if active is None:
        candidates = _matching_layouts(metadata_info)
        active = candidates[0] if candidates else FLASH_NEXT_MTP_LAYOUT
    config, metadata_errors = _parse_config(metadata_info, active)
    counts = Counter(tensor.name for info in parts for tensor in info.tensors)
    actual = set(counts)
    required = set(active.required_tensor_names())
    unique = {
        tensor.name: tensor
        for info in parts
        for tensor in info.tensors
        if counts[tensor.name] == 1
    }
    shapes = active.expected_shapes()
    qtypes = active.expected_qtypes()
    shape_errors = tuple(
        f"{name} shape={unique[name].shape}, expected {shape}"
        for name, shape in shapes.items()
        if name in unique and tuple(unique[name].shape) != shape
    )
    qtype_errors = tuple(
        f"{name} qtype={unique[name].ggml_type_name}, expected {qtype}"
        for name, qtype in qtypes.items()
        if name in unique and unique[name].ggml_type_name != qtype
    )
    return Qwen4ExpMTPGGUFValidation(
        config=config,
        metadata_errors=tuple(metadata_errors),
        missing_tensor_names=tuple(sorted(required - actual)),
        unexpected_tensor_names=tuple(sorted(actual - required)),
        duplicate_tensor_names=tuple(
            sorted(name for name, count in counts.items() if count > 1)
        ),
        shape_errors=shape_errors,
        qtype_errors=qtype_errors,
        layout=active,
    )


def _build_weights(
    owners: Mapping[str, Qwen4ExpGGUFTensorRef],
    layout: Qwen4ExpMTPLayout,
) -> dict[str, Qwen4ExpGGUFTensorRef]:
    weights: dict[str, Qwen4ExpGGUFTensorRef] = {}
    for slot, name in layout.direct_slot_names().items():
        if name in owners:
            weights[slot] = owners[name]
    canonical = layout.separate_layer_suffixes()
    for merged_suffix, (first, rest) in layout.merged_slots().items():
        merged = owners.get(layout.block + merged_suffix)
        if merged is None:
            continue
        total_rows = int(merged.tensor.shape[0])
        first_rows = layout.residual_low_rank
        if not 0 < first_rows < total_rows:
            raise Qwen4ExpMTPGGUFError(
                f"{merged.tensor.name} has {total_rows} rows, expected more than "
                f"the {first_rows} rows of {first}"
            )
        for slot, start, count in (
            (first, 0, first_rows),
            (rest, first_rows, total_rows - first_rows),
        ):
            weights[f"layers.0.{slot}"] = _row_range_ref(
                merged,
                name=layout.block + canonical[slot],
                row_start=start,
                row_count=count,
            )
    return weights


def build_qwen4_exp_mtp_gguf_map(
    infos: Sequence[GGUFModelInfo],
    *,
    strict: bool = True,
    layout: Qwen4ExpMTPLayout | None = None,
) -> Qwen4ExpMTPGGUFMap:
    parts = tuple(infos)
    validation = validate_qwen4_exp_mtp_gguf(parts, layout=layout)
    if strict and not validation.passed:
        problems = (
            *validation.metadata_errors,
            *(f"missing {name}" for name in validation.missing_tensor_names[:4]),
            *(f"unexpected {name}" for name in validation.unexpected_tensor_names[:4]),
            *validation.shape_errors[:4],
            *validation.qtype_errors[:4],
        )
        raise Qwen4ExpMTPGGUFError(
            "invalid Qwen4Exp MTP GGUF: " + "; ".join(problems)
        )
    owners: dict[str, Qwen4ExpGGUFTensorRef] = {}
    for part_index, info in enumerate(parts):
        for tensor in info.tensors:
            owners.setdefault(
                tensor.name,
                Qwen4ExpGGUFTensorRef(part_index, info.path, tensor),
            )
    weights = _build_weights(owners, validation.layout)
    refs = tuple(weights[slot] for slot in weights)
    return Qwen4ExpMTPGGUFMap(
        config=validation.config,
        weights=weights,
        tensor_refs=refs,
        validation=validation,
        part_paths=tuple(info.path for info in parts),
        layout=validation.layout,
    )


def _is_mtp_head(info) -> bool:
    return any(validate_qwen4_exp_mtp_gguf((info,), layout=layout).passed for layout in MTP_LAYOUTS)


def is_qwen4_dflash2(info) -> bool:
    """Whether a GGUF header describes a DFlash2 block drafter."""

    meta = info.metadata
    return meta.get("general.architecture") == "dflash" and "dflash.selector_rank" in meta


def discover_qwen4_exp_mtp_sidecar(
    model_path: str | Path, *, accept: Callable[[Any], bool] = _is_mtp_head, folders: tuple[str, ...] = ("mtp",),
    largest: bool = False,
) -> Path | None:
    """Find the MTP head GGUF that ships beside a Qwen4Exp target artifact.

    ``accept`` decides from a file's header, so it can look for another kind of
    file in the same places. ``folders`` are what the names of nearby folders mention.
    ``largest`` takes the largest valid file of a directory, not the first: of the same
    weights in several formats the most precise one.

    The target GGUF omits the NextN block, so the head is a separate file.
    Candidates are searched nearest first: the target's own directory and its
    ``MTP/`` subdirectory, the parent directory and its ``MTP/``, then sibling
    directories of the target directory and of the parent whose names mention
    ``mtp``. A candidate is admitted only when its header passes one declared
    MTP GGUF contract, so a file name never decides what loads. A head whose
    width differs from the target's belongs to another model and is passed over.
    Within one tier the first valid file in sorted order wins. Returns ``None``
    when no valid head is found.
    """

    from hipengine.loading.gguf import discover_gguf_files, load_gguf_index

    try:
        targets = discover_gguf_files(model_path)
    except (FileNotFoundError, OSError):
        return None
    target_set = {path.resolve() for path in targets}
    artifact_dir = targets[0].resolve().parent
    parent = artifact_dir.parent

    def width(info: Any) -> Any:
        metadata = getattr(info, "metadata", None) or {}
        return metadata.get(f"{metadata.get('general.architecture')}.embedding_length")

    try:
        target_width = width(load_gguf_index(targets[0]))
    except Exception:
        target_width = None  # The target's own load says what is wrong with it.

    def mtp_children(root: Path) -> list[Path]:
        try:
            return sorted(
                child for child in root.iterdir()
                if child.is_dir() and any(part in child.name.lower() for part in folders)
            )
        except OSError:
            return []

    tiers = (
        [artifact_dir, artifact_dir / "MTP"],
        [parent, parent / "MTP"],
        mtp_children(artifact_dir) + mtp_children(parent) + mtp_children(parent.parent),
    )
    seen: set[Path] = set()
    for directories in tiers:
        for directory in directories:
            try:
                files = sorted(directory.glob("*.gguf")) if directory.is_dir() else []
                if largest:
                    files.sort(key=lambda path: -path.stat().st_size)
            except OSError:
                continue
            for candidate in files:
                resolved = candidate.resolve()
                if resolved in target_set or resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    info = load_gguf_index(resolved)
                    if None not in (target_width, width(info)) and width(info) != target_width:
                        continue
                    if accept(info):
                        return resolved
                except Exception:
                    continue
    return None


__all__ = [
    "FLASH_NEXT_MTP_LAYOUT",
    "MTP_BLOCK_ID",
    "MTP_LAYOUTS",
    "QWEN4_35B_MTP_LAYOUT",
    "Qwen4ExpMTPGGUFConfig",
    "Qwen4ExpMTPGGUFError",
    "Qwen4ExpMTPGGUFMap",
    "Qwen4ExpMTPGGUFValidation",
    "Qwen4ExpMTPLayout",
    "build_qwen4_exp_mtp_gguf_map",
    "discover_qwen4_exp_mtp_sidecar",
    "is_qwen4_dflash2",
    "required_qwen4_exp_mtp_tensor_names",
    "validate_qwen4_exp_mtp_gguf",
]
