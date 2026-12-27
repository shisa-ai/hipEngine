"""Strict qwen4exp GGUF metadata contract for the declared geometries.

Two shipped artifacts share the ``qwen4exp`` architecture: Qwen3.8-Flash-Next
and Qwen4-35B-A3B. They run one graph structure at different dimensions, so the
contract is a table of declared geometries. An artifact must match one of them
exactly; a header that matches none is rejected together with the nearest
geometry's differences.

A geometry describes trunk layers only. ``qwen4exp.block_count`` also counts
in-file MTP blocks (``qwen4exp.nextn_predict_layers``), whose tensors are
collected separately and never take part in trunk residency.

Qwen4-35B-A3B stores several same-input projections as one tensor. A merged
tensor is presented to every consumer as the canonical separate slots it
replaces: each slot is a row range of the on-disk tensor, contiguous because
every merged row width is a multiple of its storage block size.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import isclose, prod
from pathlib import Path
from typing import Any, Mapping, Sequence

from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo
from hipengine.quant.gguf import quant_layout

GDN = "gdn"
QSA = "qsa"

QWEN3_8_FLASH_NEXT = "qwen3_8_flash_next"
QWEN4_35B_A3B = "qwen4_35b_a3b"

_PLE_HEAD_VOCAB_SIZES = (
    20_000_003,
    20_000_023,
    20_000_033,
    20_000_047,
    20_000_059,
    20_000_063,
    20_000_069,
    20_000_077,
    20_000_081,
    20_000_093,
    20_000_107,
    20_000_147,
    20_000_153,
    20_000_159,
    20_000_161,
    20_000_171,
)
_PLE_HEAD_VOCAB_SIZES_QWEN4 = (
    10_000_019,
    10_000_079,
    10_000_103,
    10_000_121,
    10_000_139,
    10_000_141,
    10_000_169,
    10_000_189,
    10_000_223,
    10_000_229,
    10_000_247,
    10_000_253,
    10_000_261,
    10_000_271,
    10_000_303,
    10_000_339,
)
_PLE_LAYER_MULTIPLIERS = (
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
)


class Qwen4ExpGGUFConfigError(ValueError):
    """Raised when a qwen4exp artifact matches no declared geometry."""


#: What a K/V cache can hold: BF16 values, or INT8 codes with one FP32 scale per
#: token and head beside them.
KV_STORAGES = ("bf16", "int8_per_token_head")


def kv_token_bytes(storage: str, kv_heads: int, head_dim: int) -> int:
    """Bytes of one position in a key cache or a value cache."""

    if storage not in KV_STORAGES:
        raise ValueError(f"Qwen4Exp K/V storage must be one of {KV_STORAGES}, got {storage!r}")
    return kv_heads * (2 * head_dim if storage == "bf16" else head_dim + 4)


@dataclass(frozen=True)
class Qwen4ExpGeometry:
    """Every header value one declared qwen4exp geometry must carry."""

    name: str
    block_count: int
    context_length: int
    hidden_size: int
    residual_branch_count: int
    residual_low_rank: int
    full_attention_interval: int
    attention_compress_ratios: tuple[int, ...]
    attention_head_count: int
    attention_kv_head_count: int
    attention_key_length: int
    attention_value_length: int
    attention_rms_epsilon: float
    indexer_head_count: int
    indexer_key_length: int
    qsa_token_budget: int
    rope_dimension_count: int
    rope_dimension_sections: tuple[int, ...]
    rope_freq_base: float
    gdn_conv_kernel: int
    gdn_group_count: int
    gdn_inner_size: int
    gdn_state_size: int
    gdn_time_step_rank: int
    expert_count: int
    expert_used_count: int
    expert_feed_forward_length: int
    shared_expert_feed_forward_length: int
    ple_layers: tuple[int, ...]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_conv_kernel: int
    ple_eos_token_id: int
    ple_image_token_id: int
    ple_row_width: int
    ple_layer_multipliers: tuple[int, ...]
    ple_head_vocab_sizes: tuple[int, ...]
    vocab_size: int
    tokenizer_bos_token_id: int
    tokenizer_eos_token_id: int
    tokenizer_padding_token_id: int


def _geometry(name: str, **values: Any) -> Qwen4ExpGeometry:
    shared: dict[str, Any] = dict(
        residual_branch_count=4,
        full_attention_interval=4,
        attention_kv_head_count=2,
        attention_key_length=256,
        attention_value_length=256,
        attention_rms_epsilon=1e-6,
        indexer_head_count=4,
        indexer_key_length=128,
        qsa_token_budget=2_048,
        rope_dimension_count=64,
        rope_dimension_sections=(11, 11, 10, 0),
        rope_freq_base=10_000_000.0,
        gdn_conv_kernel=4,
        gdn_group_count=16,
        gdn_state_size=128,
        ple_layers=(1,),
        ple_ngram_size=3,
        ple_heads_per_ngram=8,
        ple_conv_kernel=4,
        ple_eos_token_id=248_044,
        ple_image_token_id=248_056,
        ple_layer_multipliers=_PLE_LAYER_MULTIPLIERS,
        vocab_size=248_320,
        tokenizer_bos_token_id=248_044,
        tokenizer_eos_token_id=248_046,
        tokenizer_padding_token_id=248_044,
    )
    return Qwen4ExpGeometry(name=name, **{**shared, **values})


QWEN3_8_FLASH_NEXT_GEOMETRY = _geometry(
    QWEN3_8_FLASH_NEXT,
    block_count=48,
    context_length=262_144,
    hidden_size=2_560,
    residual_low_rank=320,
    attention_compress_ratios=(0, 0, 0, 4) * 12,
    attention_head_count=24,
    gdn_inner_size=6_144,
    gdn_time_step_rank=48,
    expert_count=512,
    expert_used_count=10,
    expert_feed_forward_length=640,
    shared_expert_feed_forward_length=640,
    ple_row_width=160,
    ple_head_vocab_sizes=_PLE_HEAD_VOCAB_SIZES,
)
QWEN4_35B_A3B_GEOMETRY = _geometry(
    QWEN4_35B_A3B,
    block_count=40,
    context_length=1_048_576,
    hidden_size=2_048,
    residual_low_rank=256,
    attention_compress_ratios=(0, 0, 0, 4) * 10,
    attention_head_count=16,
    gdn_inner_size=4_096,
    gdn_time_step_rank=32,
    expert_count=256,
    expert_used_count=8,
    expert_feed_forward_length=512,
    shared_expert_feed_forward_length=512,
    ple_row_width=128,
    ple_head_vocab_sizes=_PLE_HEAD_VOCAB_SIZES_QWEN4,
)
QWEN4_EXP_GEOMETRIES = (QWEN3_8_FLASH_NEXT_GEOMETRY, QWEN4_35B_A3B_GEOMETRY)


@dataclass(frozen=True)
class Qwen4ExpGGUFConfig:
    #: Name of the declared geometry the header matched; empty for a directly
    #: constructed config.
    geometry: str = field(kw_only=True, default="")
    architecture: str
    #: Trunk decoder layers; excludes in-file MTP blocks.
    block_count: int
    #: The raw ``qwen4exp.block_count``: trunk layers plus MTP blocks. Defaults
    #: to ``block_count`` plus the MTP blocks.
    declared_block_count: int = field(kw_only=True, default=-1)
    nextn_predict_layers: int = field(kw_only=True, default=0)
    context_length: int
    hidden_size: int
    vocab_size: int
    residual_branch_count: int
    residual_low_rank: int
    full_attention_interval: int
    attention_compress_ratios: tuple[int, ...]
    layer_types: tuple[str, ...]
    attention_head_count: int
    attention_kv_head_count: int
    attention_key_length: int
    attention_value_length: int
    attention_rms_epsilon: float
    indexer_head_count: int
    indexer_key_length: int
    qsa_token_budget: int
    rope_dimension_count: int
    rope_dimension_sections: tuple[int, ...]
    rope_freq_base: float
    gdn_conv_kernel: int
    gdn_group_count: int
    gdn_inner_size: int
    gdn_state_size: int
    gdn_time_step_rank: int
    expert_count: int
    expert_used_count: int
    expert_feed_forward_length: int
    shared_expert_feed_forward_length: int
    ple_layers: tuple[int, ...]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_conv_kernel: int
    ple_eos_token_id: int
    ple_image_token_id: int
    ple_row_width: int
    ple_layer_multipliers: tuple[int, ...]
    ple_head_offsets: tuple[int, ...]
    ple_head_vocab_sizes: tuple[int, ...]
    tokenizer_bos_token_id: int
    tokenizer_eos_token_id: int
    tokenizer_padding_token_id: int
    output_gate_type: str = "sigmoid"
    output_gate_type_source: str = "family_default"

    def __post_init__(self) -> None:
        if self.declared_block_count < 0:
            object.__setattr__(
                self,
                "declared_block_count",
                self.block_count + self.nextn_predict_layers,
            )
        from hipengine.core.gdn_output_gate import normalize_gdn_output_gate_type

        object.__setattr__(
            self,
            "output_gate_type",
            normalize_gdn_output_gate_type(
                self.output_gate_type, field="Qwen4ExpGGUFConfig.output_gate_type"
            ),
        )

    @property
    def residual_width(self) -> int:
        return self.hidden_size * self.residual_branch_count

    @property
    def gdn_key_width(self) -> int:
        """Query and key projection rows: one row set per QK head and state."""

        return self.gdn_group_count * self.gdn_state_size

    @property
    def gdn_conv_channels(self) -> int:
        """Rows of the GDN convolution input, which is [query | key | value]."""

        return 2 * self.gdn_key_width + self.gdn_inner_size

    @property
    def qsa_compression_ratio(self) -> int:
        return max(self.attention_compress_ratios)

    @property
    def qsa_block_budget(self) -> int:
        return self.qsa_token_budget // self.qsa_compression_ratio

    @property
    def qsa_dense_equivalent_max_tokens(self) -> int:
        return self.qsa_token_budget + self.qsa_compression_ratio - 1

    @property
    def ple_row_count(self) -> int:
        return sum(self.ple_head_vocab_sizes)

    @property
    def qsa_layer_count(self) -> int:
        return self.layer_types.count(QSA)

    def kv_bytes_per_token(self, storage: str = "bf16") -> int:
        """Key and value bytes of one position across every QSA layer."""

        return 2 * self.qsa_layer_count * kv_token_bytes(
            storage, self.attention_kv_head_count, self.attention_key_length)

    @property
    def bf16_kv_bytes_per_token(self) -> int:
        return self.kv_bytes_per_token()

    @property
    def fp32_raw_index_bytes_per_token(self) -> int:
        """Current correctness-first raw index-key payload across QSA layers."""

        return self.qsa_layer_count * self.indexer_key_length * 4


def qwen4_exp_gguf_config_from_metadata(info: GGUFModelInfo) -> Qwen4ExpGGUFConfig:
    """Parse the qwen4exp GGUF header and match it against a declared geometry."""

    metadata = info.metadata
    tokens = _array(metadata, "tokenizer.ggml.tokens")
    declared_block_count = _integer(metadata, "qwen4exp.block_count")
    nextn_predict_layers = _optional_integer(metadata, "qwen4exp.nextn_predict_layers", 0)
    if not 0 <= nextn_predict_layers < declared_block_count:
        raise Qwen4ExpGGUFConfigError(
            "qwen4exp.nextn_predict_layers must be smaller than qwen4exp.block_count, "
            f"got {nextn_predict_layers} and {declared_block_count}"
        )
    block_count = declared_block_count - nextn_predict_layers
    ratios = _int_array(metadata, "qwen4exp.attention.compress_ratios")
    if len(ratios) != declared_block_count:
        raise Qwen4ExpGGUFConfigError(
            "qwen4exp.attention.compress_ratios has "
            f"{len(ratios)} entries, expected one per block ({declared_block_count})"
        )
    padding_token_id = _integer(metadata, "tokenizer.ggml.padding_token_id")
    # A header without a BOS id prepends nothing (add_bos_token is false); the
    # padding id is the value the shipped Qwen4 header implies.
    bos_token_id = _optional_integer(metadata, "tokenizer.ggml.bos_token_id", padding_token_id)
    from hipengine.core.gdn_output_gate import resolve_gdn_output_gate_from_metadata
    output_gate_type, output_gate_type_source = resolve_gdn_output_gate_from_metadata(
        metadata,
        keys=(
            "qwen4exp.ssm.output_gate_type",
            "qwen4exp.output_gate_type",
        ),
        family_default="sigmoid",
    )
    config = Qwen4ExpGGUFConfig(
        geometry="",
        architecture=str(_required(metadata, "general.architecture")),
        block_count=block_count,
        declared_block_count=declared_block_count,
        nextn_predict_layers=nextn_predict_layers,
        context_length=_integer(metadata, "qwen4exp.context_length"),
        hidden_size=_integer(metadata, "qwen4exp.embedding_length"),
        vocab_size=len(tokens),
        residual_branch_count=_integer(metadata, "qwen4exp.hyper_connection.count"),
        residual_low_rank=_integer(metadata, "qwen4exp.hyper_connection.low_rank"),
        full_attention_interval=_integer(metadata, "qwen4exp.full_attention_interval"),
        attention_compress_ratios=ratios[:block_count],
        layer_types=tuple(QSA if ratio else GDN for ratio in ratios[:block_count]),
        attention_head_count=_integer(metadata, "qwen4exp.attention.head_count"),
        attention_kv_head_count=_integer(metadata, "qwen4exp.attention.head_count_kv"),
        attention_key_length=_integer(metadata, "qwen4exp.attention.key_length"),
        attention_value_length=_integer(metadata, "qwen4exp.attention.value_length"),
        attention_rms_epsilon=_floating(
            metadata, "qwen4exp.attention.layer_norm_rms_epsilon"
        ),
        indexer_head_count=_integer(
            metadata, "qwen4exp.attention.indexer.head_count"
        ),
        indexer_key_length=_integer(
            metadata, "qwen4exp.attention.indexer.key_length"
        ),
        qsa_token_budget=_integer(metadata, "qwen4exp.attention.indexer.top_k"),
        rope_dimension_count=_integer(metadata, "qwen4exp.rope.dimension_count"),
        rope_dimension_sections=_int_array(
            metadata, "qwen4exp.rope.dimension_sections"
        ),
        rope_freq_base=_floating(metadata, "qwen4exp.rope.freq_base"),
        gdn_conv_kernel=_integer(metadata, "qwen4exp.ssm.conv_kernel"),
        gdn_group_count=_integer(metadata, "qwen4exp.ssm.group_count"),
        gdn_inner_size=_integer(metadata, "qwen4exp.ssm.inner_size"),
        gdn_state_size=_integer(metadata, "qwen4exp.ssm.state_size"),
        gdn_time_step_rank=_integer(metadata, "qwen4exp.ssm.time_step_rank"),
        expert_count=_integer(metadata, "qwen4exp.expert_count"),
        expert_used_count=_integer(metadata, "qwen4exp.expert_used_count"),
        expert_feed_forward_length=_integer(
            metadata, "qwen4exp.expert_feed_forward_length"
        ),
        shared_expert_feed_forward_length=_integer(
            metadata, "qwen4exp.expert_shared_feed_forward_length"
        ),
        ple_layers=_int_array(metadata, "qwen4exp.ple.layers"),
        ple_ngram_size=_integer(metadata, "qwen4exp.ple.ngram_size"),
        ple_heads_per_ngram=_integer(metadata, "qwen4exp.ple.heads_per_ngram"),
        ple_conv_kernel=_integer(metadata, "qwen4exp.ple.conv_kernel"),
        ple_eos_token_id=_integer(metadata, "qwen4exp.ple.eos_token_id"),
        ple_image_token_id=_integer(metadata, "qwen4exp.ple.image_token_id"),
        ple_row_width=_integer(
            metadata, "qwen4exp.embedding_length_per_layer_input"
        ),
        ple_layer_multipliers=_int_array(
            metadata, "qwen4exp.ple.layer_multipliers"
        ),
        ple_head_offsets=_int_array(metadata, "qwen4exp.ple.head_offsets"),
        ple_head_vocab_sizes=_int_array(
            metadata, "qwen4exp.ple.head_vocab_sizes"
        ),
        tokenizer_bos_token_id=bos_token_id,
        tokenizer_eos_token_id=_integer(metadata, "tokenizer.ggml.eos_token_id"),
        tokenizer_padding_token_id=padding_token_id,
        output_gate_type=output_gate_type,
        output_gate_type_source=output_gate_type_source,
    )
    geometry = _resolve_geometry(config, mtp_ratios=ratios[block_count:])
    return replace(config, geometry=geometry.name)


def _resolve_geometry(
    config: Qwen4ExpGGUFConfig, *, mtp_ratios: Sequence[int]
) -> Qwen4ExpGeometry:
    nearest: tuple[Qwen4ExpGeometry, list[str]] | None = None
    for geometry in QWEN4_EXP_GEOMETRIES:
        errors = _geometry_errors(config, geometry, mtp_ratios=mtp_ratios)
        if not errors:
            return geometry
        if nearest is None or len(errors) < len(nearest[1]):
            nearest = (geometry, errors)
    assert nearest is not None
    declared = ", ".join(item.name for item in QWEN4_EXP_GEOMETRIES)
    raise Qwen4ExpGGUFConfigError(
        f"qwen4exp header matches none of the declared geometries ({declared}); "
        f"nearest {nearest[0].name}: " + "; ".join(nearest[1])
    )


def _geometry_errors(
    config: Qwen4ExpGGUFConfig,
    geometry: Qwen4ExpGeometry,
    *,
    mtp_ratios: Sequence[int],
) -> list[str]:
    errors: list[str] = []
    expected: tuple[tuple[str, Any, Any], ...] = (
        ("general.architecture", config.architecture, "qwen4exp"),
        (
            "qwen4exp.block_count",
            config.declared_block_count,
            geometry.block_count + config.nextn_predict_layers,
        ),
        ("qwen4exp.context_length", config.context_length, geometry.context_length),
        ("qwen4exp.embedding_length", config.hidden_size, geometry.hidden_size),
        ("tokenizer.ggml.tokens", config.vocab_size, geometry.vocab_size),
        ("qwen4exp.hyper_connection.count", config.residual_branch_count, geometry.residual_branch_count),
        ("qwen4exp.hyper_connection.low_rank", config.residual_low_rank, geometry.residual_low_rank),
        ("qwen4exp.full_attention_interval", config.full_attention_interval, geometry.full_attention_interval),
        (
            "qwen4exp.attention.compress_ratios",
            config.attention_compress_ratios,
            geometry.attention_compress_ratios,
        ),
        ("qwen4exp.attention.head_count", config.attention_head_count, geometry.attention_head_count),
        ("qwen4exp.attention.head_count_kv", config.attention_kv_head_count, geometry.attention_kv_head_count),
        ("qwen4exp.attention.key_length", config.attention_key_length, geometry.attention_key_length),
        ("qwen4exp.attention.value_length", config.attention_value_length, geometry.attention_value_length),
        ("qwen4exp.attention.indexer.head_count", config.indexer_head_count, geometry.indexer_head_count),
        ("qwen4exp.attention.indexer.key_length", config.indexer_key_length, geometry.indexer_key_length),
        ("qwen4exp.attention.indexer.top_k", config.qsa_token_budget, geometry.qsa_token_budget),
        ("qwen4exp.rope.dimension_count", config.rope_dimension_count, geometry.rope_dimension_count),
        ("qwen4exp.rope.dimension_sections", config.rope_dimension_sections, geometry.rope_dimension_sections),
        ("qwen4exp.ssm.conv_kernel", config.gdn_conv_kernel, geometry.gdn_conv_kernel),
        ("qwen4exp.ssm.group_count", config.gdn_group_count, geometry.gdn_group_count),
        ("qwen4exp.ssm.inner_size", config.gdn_inner_size, geometry.gdn_inner_size),
        ("qwen4exp.ssm.state_size", config.gdn_state_size, geometry.gdn_state_size),
        ("qwen4exp.ssm.time_step_rank", config.gdn_time_step_rank, geometry.gdn_time_step_rank),
        ("qwen4exp.expert_count", config.expert_count, geometry.expert_count),
        ("qwen4exp.expert_used_count", config.expert_used_count, geometry.expert_used_count),
        (
            "qwen4exp.expert_feed_forward_length",
            config.expert_feed_forward_length,
            geometry.expert_feed_forward_length,
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            config.shared_expert_feed_forward_length,
            geometry.shared_expert_feed_forward_length,
        ),
        ("qwen4exp.ple.layers", config.ple_layers, geometry.ple_layers),
        ("qwen4exp.ple.ngram_size", config.ple_ngram_size, geometry.ple_ngram_size),
        ("qwen4exp.ple.heads_per_ngram", config.ple_heads_per_ngram, geometry.ple_heads_per_ngram),
        ("qwen4exp.ple.conv_kernel", config.ple_conv_kernel, geometry.ple_conv_kernel),
        ("qwen4exp.ple.eos_token_id", config.ple_eos_token_id, geometry.ple_eos_token_id),
        ("qwen4exp.ple.image_token_id", config.ple_image_token_id, geometry.ple_image_token_id),
        ("qwen4exp.embedding_length_per_layer_input", config.ple_row_width, geometry.ple_row_width),
        (
            "qwen4exp.ple.layer_multipliers",
            config.ple_layer_multipliers,
            geometry.ple_layer_multipliers,
        ),
        ("qwen4exp.ple.head_offsets", config.ple_head_offsets, _head_offsets(geometry)),
        (
            "qwen4exp.ple.head_vocab_sizes",
            config.ple_head_vocab_sizes,
            geometry.ple_head_vocab_sizes,
        ),
        ("tokenizer.ggml.bos_token_id", config.tokenizer_bos_token_id, geometry.tokenizer_bos_token_id),
        ("tokenizer.ggml.eos_token_id", config.tokenizer_eos_token_id, geometry.tokenizer_eos_token_id),
        (
            "tokenizer.ggml.padding_token_id",
            config.tokenizer_padding_token_id,
            geometry.tokenizer_padding_token_id,
        ),
    )
    for key, actual, wanted in expected:
        if actual != wanted:
            errors.append(f"{key} is {actual!r}, expected {wanted!r}")
    full_attention = max(config.attention_compress_ratios, default=0)
    # An in-file MTP block is a full-attention block of the trunk's compression.
    if mtp_ratios and any(ratio != full_attention or full_attention == 0 for ratio in mtp_ratios):
        errors.append(
            "qwen4exp.attention.compress_ratios MTP blocks are "
            f"{tuple(mtp_ratios)!r}, expected the trunk's full-attention "
            "ratio per block"
        )
    if not isclose(config.attention_rms_epsilon, geometry.attention_rms_epsilon, rel_tol=1e-6, abs_tol=0.0):
        errors.append(
            "qwen4exp.attention.layer_norm_rms_epsilon is "
            f"{config.attention_rms_epsilon!r}, expected {geometry.attention_rms_epsilon!r}"
        )
    if not isclose(config.rope_freq_base, geometry.rope_freq_base, rel_tol=0.0, abs_tol=0.0):
        errors.append(
            f"qwen4exp.rope.freq_base is {config.rope_freq_base!r}, expected {geometry.rope_freq_base!r}"
        )
    return errors


def _head_offsets(geometry: Qwen4ExpGeometry) -> tuple[int, ...]:
    """Return the head starts a geometry's head sizes imply."""

    offsets: list[int] = []
    offset = 0
    for size in geometry.ple_head_vocab_sizes:
        offsets.append(offset)
        offset += size
    return tuple(offsets)


class Qwen4ExpGGUFTensorMapError(ValueError):
    """Raised when qwen4exp tensor names, owners, or shapes are invalid."""


@dataclass(frozen=True)
class Qwen4ExpGGUFTensorRef:
    """One logical tensor and the on-disk bytes that store it.

    ``tensor`` is the logical tensor every consumer binds: its canonical name,
    shape, and storage type. For a row range of a merged on-disk tensor,
    ``source`` is that merged tensor and ``row_start`` / ``row_count`` locate
    the range; ``tensor`` then carries the range's own byte offset and size.
    Otherwise ``source`` is ``tensor`` itself and the range covers it all.
    """

    part_index: int
    part_path: Path
    tensor: GGUFTensorInfo
    source: GGUFTensorInfo | None = None
    row_start: int = 0
    row_count: int | None = None

    def __post_init__(self) -> None:
        if self.source is None:
            object.__setattr__(self, "source", self.tensor)

    @property
    def is_row_range(self) -> bool:
        return self.row_count is not None


@dataclass(frozen=True)
class Qwen4ExpGGUFLayerMap:
    layer_id: int
    layer_type: str
    slots: Mapping[str, Qwen4ExpGGUFTensorRef]

    def tensor(self, slot: str) -> Qwen4ExpGGUFTensorRef:
        try:
            return self.slots[slot]
        except KeyError as exc:
            raise KeyError(f"unknown qwen4exp layer slot {slot!r}") from exc


@dataclass(frozen=True)
class Qwen4ExpGGUFMappingValidation:
    config: Qwen4ExpGGUFConfig
    missing_tensor_names: tuple[str, ...]
    unexpected_tensor_names: tuple[str, ...]
    duplicate_tensor_names: tuple[str, ...]
    shape_errors: tuple[str, ...]
    split_errors: tuple[str, ...]
    layout_errors: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not (
            self.missing_tensor_names
            or self.unexpected_tensor_names
            or self.duplicate_tensor_names
            or self.shape_errors
            or self.split_errors
            or self.layout_errors
        )


@dataclass(frozen=True)
class Qwen4ExpGGUFModelMap:
    config: Qwen4ExpGGUFConfig
    roots: Mapping[str, Qwen4ExpGGUFTensorRef]
    layers: tuple[Qwen4ExpGGUFLayerMap, ...]
    ple_table: Qwen4ExpGGUFTensorRef | None
    tensor_refs: tuple[Qwen4ExpGGUFTensorRef, ...]
    validation: Qwen4ExpGGUFMappingValidation
    part_paths: tuple[Path, ...]
    ple_padding_rows: int
    #: Tensors of the in-file MTP blocks, by block then on-disk name.
    nextn_tensors: tuple[Qwen4ExpGGUFTensorRef, ...] = ()

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(ref.tensor.name for ref in self.tensor_refs)

    def root(self, slot: str) -> Qwen4ExpGGUFTensorRef:
        try:
            return self.roots[slot]
        except KeyError as exc:
            raise KeyError(f"unknown qwen4exp root slot {slot!r}") from exc

    def layer(self, layer_id: int) -> Qwen4ExpGGUFLayerMap:
        if not 0 <= layer_id < len(self.layers):
            raise IndexError(f"qwen4exp layer {layer_id} is out of range")
        return self.layers[layer_id]


_ROOT_SLOTS = {
    "token_embedding": "token_embd.weight",
    "lm_head": "output.weight",
    "head_hc_norm": "output_hc_norm.weight",
    "head_hc_down": "output_hc_down.weight",
    "head_hc_up": "output_hc_up.weight",
}
_COMMON_LAYER_SLOTS = {
    "hc_attn_norm": "hc_attn_norm.weight",
    "hc_attn_down": "hc_attn_down.weight",
    "hc_attn_up": "hc_attn_up.weight",
    "hc_attn_inject": "hc_attn_inject.weight",
    "hc_ffn_norm": "hc_ffn_norm.weight",
    "hc_ffn_down": "hc_ffn_down.weight",
    "hc_ffn_up": "hc_ffn_up.weight",
    "hc_ffn_inject": "hc_ffn_inject.weight",
    "router": "ffn_gate_inp.weight",
    "shared_expert_gate": "ffn_gate_inp_shexp.weight",
    "expert_gate": "ffn_gate_exps.weight",
    "expert_up": "ffn_up_exps.weight",
    "expert_down": "ffn_down_exps.weight",
    "shared_gate": "ffn_gate_shexp.weight",
    "shared_up": "ffn_up_shexp.weight",
    "shared_down": "ffn_down_shexp.weight",
}
_GDN_LAYER_SLOTS = {
    "attn_qkv": "attn_qkv.weight",
    "attn_gate": "attn_gate.weight",
    "ssm_a": "ssm_a",
    "ssm_alpha": "ssm_alpha.weight",
    "ssm_beta": "ssm_beta.weight",
    "ssm_conv1d": "ssm_conv1d.weight",
    "ssm_dt_bias": "ssm_dt.bias",
    "ssm_norm": "ssm_norm.weight",
    "ssm_out": "ssm_out.weight",
}
_QSA_LAYER_SLOTS = {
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
}
_PLE_LAYER_SLOTS = {
    "ple_key": "ple_key.weight",
    "ple_value": "ple_value.weight",
    "ple_norm_key": "ple_norm_key.weight",
    "ple_norm_query": "ple_norm_query.weight",
    "ple_norm_conv": "ple_norm_conv.weight",
    "ple_conv1d": "ple_conv1d.weight",
}
_PLE_TABLE_NAME = "per_layer_token_embd.weight"
#: Rows are added to the n-gram table so its row count is a multiple of this.
_PLE_TABLE_ROW_ALIGNMENT = 512

#: Merged on-disk suffix -> (slot stored in the first rows, slot stored in the
#: rest), per layer type. Row counts come from the geometry.
_COMMON_MERGED = {
    "hc_attn_down_inject.weight": ("hc_attn_down", "hc_attn_inject"),
    "hc_ffn_down_inject.weight": ("hc_ffn_down", "hc_ffn_inject"),
}
_GDN_MERGED = {
    "attn_qkv_gate.weight": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha.weight": ("ssm_beta", "ssm_alpha"),
}


def _layer_slot_suffixes(config: Qwen4ExpGGUFConfig, layer_id: int) -> dict[str, str]:
    suffixes = dict(_COMMON_LAYER_SLOTS)
    suffixes.update(_QSA_LAYER_SLOTS if config.layer_types[layer_id] == QSA else _GDN_LAYER_SLOTS)
    if layer_id in config.ple_layers:
        suffixes.update(_PLE_LAYER_SLOTS)
    return suffixes


def _merged_first_rows(config: Qwen4ExpGGUFConfig, merged_suffix: str) -> int:
    """Return how many leading rows of a merged tensor hold its first slot."""

    if merged_suffix == "attn_qkv_gate.weight":
        return config.gdn_conv_channels
    if merged_suffix == "ssm_beta_alpha.weight":
        return config.gdn_time_step_rank
    return config.residual_low_rank


def required_qwen4_exp_gguf_tensor_names(
    config: Qwen4ExpGGUFConfig,
) -> tuple[str, ...]:
    """Return every trunk role's name in the separate-tensor layout.

    An artifact may store a merged group as one tensor instead (see
    ``_COMMON_MERGED`` / ``_GDN_MERGED``); the resolved names then differ and
    each replaced slot is a row range of the merged tensor.
    """

    names = [*_ROOT_SLOTS.values(), _PLE_TABLE_NAME]
    for layer_id in range(config.block_count):
        suffixes = _layer_slot_suffixes(config, layer_id)
        names.extend(f"blk.{layer_id}.{suffix}" for suffix in suffixes.values())
    return tuple(names)


def validate_qwen4_exp_gguf_tensor_map(
    infos: Sequence[GGUFModelInfo],
) -> Qwen4ExpGGUFMappingValidation:
    parts = tuple(infos)
    if not parts:
        raise Qwen4ExpGGUFTensorMapError("at least one qwen4exp GGUF part is required")
    return _validate_parts(parts)


def build_qwen4_exp_gguf_tensor_map(
    infos: Sequence[GGUFModelInfo],
    *,
    strict: bool = True,
) -> Qwen4ExpGGUFModelMap:
    parts = tuple(infos)
    if not parts:
        raise Qwen4ExpGGUFTensorMapError("at least one qwen4exp GGUF part is required")
    layout = _resolve_layout(parts)
    validation = _validate_parts(parts, layout=layout)
    if strict and not validation.passed:
        raise Qwen4ExpGGUFTensorMapError(_mapping_error_message(validation))

    roots = dict(layout.roots)
    layers = tuple(
        Qwen4ExpGGUFLayerMap(layer_id, config_layer_type, dict(slots))
        for layer_id, (config_layer_type, slots) in enumerate(
            zip(layout.config.layer_types, layout.layers, strict=True)
        )
    )
    ple_ref = layout.ple_table
    if ple_ref is None:
        if strict:
            raise Qwen4ExpGGUFTensorMapError("missing PLE table")
        ple_padding = 0
        ple_ref = None
    else:
        ple_padding = ple_ref.tensor.shape[0] - layout.config.ple_row_count
    by_name = {ref.tensor.name: ref for ref in layout.slots}
    available = tuple(
        by_name[name]
        for name in required_qwen4_exp_gguf_tensor_names(layout.config)
        if name in by_name
    )
    return Qwen4ExpGGUFModelMap(
        config=layout.config,
        roots=roots,
        layers=layers,
        ple_table=ple_ref,
        tensor_refs=available,
        validation=validation,
        part_paths=tuple(info.path for info in parts),
        ple_padding_rows=ple_padding,
        nextn_tensors=layout.nextn_refs,
    )


@dataclass(frozen=True)
class _Layout:
    """The trunk roles an artifact resolves to under its own tensor layout."""

    config: Qwen4ExpGGUFConfig
    metadata_info: GGUFModelInfo
    refs: Mapping[str, Qwen4ExpGGUFTensorRef]
    #: Every resolved trunk slot, whole tensors and row ranges alike.
    slots: tuple[Qwen4ExpGGUFTensorRef, ...]
    roots: Mapping[str, Qwen4ExpGGUFTensorRef]
    layers: tuple[Mapping[str, Qwen4ExpGGUFTensorRef], ...]
    ple_table: Qwen4ExpGGUFTensorRef | None
    #: On-disk names the artifact must carry under this layout.
    required_names: frozenset[str]
    nextn_refs: tuple[Qwen4ExpGGUFTensorRef, ...]
    layout_errors: tuple[str, ...]


def _metadata_part(parts: Sequence[GGUFModelInfo]) -> GGUFModelInfo:
    return next(
        (
            info
            for info in parts
            if int(info.metadata.get("split.no", 0)) == 0
            and info.metadata.get("general.architecture") == "qwen4exp"
        ),
        parts[0],
    )


def _resolve_layout(parts: Sequence[GGUFModelInfo]) -> _Layout:
    config = qwen4_exp_gguf_config_from_metadata(_metadata_part(parts))
    refs: dict[str, Qwen4ExpGGUFTensorRef] = {}
    counts: Counter[str] = Counter()
    for part_index, info in enumerate(parts):
        for tensor in info.tensors:
            counts[tensor.name] += 1
            refs.setdefault(
                tensor.name, Qwen4ExpGGUFTensorRef(part_index, info.path, tensor)
            )
    # A duplicated name has no single owner; consumers must not bind one copy.
    unique = {
        name: ref for name, ref in refs.items() if counts[name] == 1
    }

    layout_errors: list[str] = []
    required: set[str] = set()
    slots: list[Qwen4ExpGGUFTensorRef] = []

    roots: dict[str, Qwen4ExpGGUFTensorRef] = {}
    for slot, suffix in _ROOT_SLOTS.items():
        required.add(suffix)
        if suffix in unique:
            roots[slot] = unique[suffix]
            slots.append(unique[suffix])

    layers: list[dict[str, Qwen4ExpGGUFTensorRef]] = []
    for layer_id, layer_type in enumerate(config.layer_types):
        prefix = f"blk.{layer_id}."
        wanted = _layer_slot_suffixes(config, layer_id)
        merged_groups = (
            {**_COMMON_MERGED, **_GDN_MERGED} if layer_type == GDN else _COMMON_MERGED
        )
        resolved: dict[str, Qwen4ExpGGUFTensorRef] = {}
        for merged_suffix, (first, rest) in merged_groups.items():
            merged_name = prefix + merged_suffix
            merged = unique.get(merged_name)
            if merged is None:
                continue
            required.add(merged_name)
            first_rows = _merged_first_rows(config, merged_suffix)
            total_rows = merged.tensor.shape[0]
            if not 0 < first_rows < total_rows:
                layout_errors.append(
                    f"{merged_name} has {total_rows} rows, expected more than "
                    f"the {first_rows} rows of {prefix}{wanted[first]}"
                )
                continue
            for slot, start, count in (
                (first, 0, first_rows),
                (rest, first_rows, total_rows - first_rows),
            ):
                separate_name = prefix + wanted[slot]
                if separate_name in unique:
                    layout_errors.append(
                        f"{separate_name} is also stored in merged {merged_name}"
                    )
                ref = _row_range_ref(
                    merged, name=separate_name, row_start=start, row_count=count
                )
                resolved[slot] = ref
                slots.append(ref)
        for slot, suffix in wanted.items():
            if slot in resolved:
                continue
            name = prefix + suffix
            required.add(name)
            if name in unique:
                resolved[slot] = unique[name]
                slots.append(unique[name])
        layers.append(resolved)

    nextn_refs: list[Qwen4ExpGGUFTensorRef] = []
    for layer_id in range(config.block_count, config.declared_block_count):
        prefix = f"blk.{layer_id}."
        nextn_refs.extend(
            ref for name, ref in refs.items() if name.startswith(prefix)
        )

    ple_table = unique.get(_PLE_TABLE_NAME)
    required.add(_PLE_TABLE_NAME)
    if ple_table is not None:
        slots.append(ple_table)

    return _Layout(
        config=config,
        metadata_info=_metadata_part(parts),
        refs=refs,
        slots=tuple(slots),
        roots=roots,
        layers=tuple(layers),
        ple_table=ple_table,
        required_names=frozenset(required),
        nextn_refs=tuple(nextn_refs),
        layout_errors=tuple(layout_errors),
    )


def _validate_parts(
    parts: Sequence[GGUFModelInfo],
    *,
    layout: _Layout | None = None,
) -> Qwen4ExpGGUFMappingValidation:
    resolved = layout or _resolve_layout(parts)
    config = resolved.config
    names = Counter(tensor.name for info in parts for tensor in info.tensors)
    actual_names = set(names)
    by_name = {
        tensor.name: tensor
        for info in parts
        for tensor in info.tensors
        if names[tensor.name] == 1
    }
    nextn_names = {ref.tensor.name for ref in resolved.nextn_refs}
    required_names = resolved.required_names
    expected_tensors = len(required_names) + len(nextn_names)
    split_errors = _qwen4_exp_split_errors(
        tuple(parts), expected_tensors=expected_tensors
    )
    return Qwen4ExpGGUFMappingValidation(
        config=config,
        missing_tensor_names=tuple(sorted(required_names - actual_names)),
        unexpected_tensor_names=tuple(sorted(actual_names - required_names - nextn_names)),
        duplicate_tensor_names=tuple(sorted(name for name, count in names.items() if count > 1)),
        shape_errors=tuple(_qwen4_exp_shape_errors(config, by_name)),
        split_errors=tuple(split_errors),
        layout_errors=resolved.layout_errors,
    )


def _row_range_ref(
    ref: Qwen4ExpGGUFTensorRef,
    *,
    name: str,
    row_start: int,
    row_count: int,
) -> Qwen4ExpGGUFTensorRef:
    tensor = ref.tensor
    total_rows = int(tensor.shape[0])
    if tensor.nbytes % total_rows:
        raise Qwen4ExpGGUFTensorMapError(
            f"{tensor.name} storage is not a whole number of rows"
        )
    row_bytes = tensor.nbytes // total_rows
    storage = quant_layout(tensor.ggml_type)
    if storage.is_block_quantized and row_bytes % storage.type_size:
        raise Qwen4ExpGGUFTensorMapError(
            f"{tensor.name} row width is not a whole number of "
            f"{storage.name} blocks, so its rows cannot be split"
        )
    shape = (row_count, *tensor.shape[1:])
    return Qwen4ExpGGUFTensorRef(
        part_index=ref.part_index,
        part_path=ref.part_path,
        tensor=replace(
            tensor,
            name=name,
            shape=shape,
            ggml_shape=tuple(reversed(shape)),
            n_elements=int(prod(shape)),
            nbytes=row_count * row_bytes,
            offset=tensor.offset + row_start * row_bytes,
            data_offset=tensor.data_offset + row_start * row_bytes,
            byte_shape=(row_count, *tensor.byte_shape[1:]),
        ),
        source=tensor,
        row_start=row_start,
        row_count=row_count,
    )


def _qwen4_exp_split_errors(
    infos: tuple[GGUFModelInfo, ...],
    *,
    expected_tensors: int,
) -> list[str]:
    counts = {int(info.metadata.get("split.count", 1)) for info in infos}
    declared = {
        int(info.metadata.get("split.tensors.count", expected_tensors)) for info in infos
    }
    numbers = sorted(
        int(info.metadata.get("split.no", index)) for index, info in enumerate(infos)
    )
    errors: list[str] = []
    if len(counts) != 1:
        errors.append(f"inconsistent split.count values: {sorted(counts)}")
    else:
        count = next(iter(counts))
        if numbers != list(range(count)):
            errors.append(f"split part numbers {numbers} do not cover {list(range(count))}")
    if len(declared) != 1:
        errors.append(f"inconsistent split.tensors.count values: {sorted(declared)}")
    elif next(iter(declared)) != expected_tensors:
        errors.append(
            f"split declares {next(iter(declared))} tensors, expected {expected_tensors}"
        )
    return errors


def _qwen4_exp_expected_shapes(
    config: Qwen4ExpGGUFConfig,
) -> dict[str, tuple[int, ...]]:
    """Return the expected shape of every on-disk name under either layout."""

    hidden = config.hidden_size
    residual = config.residual_width
    low_rank = config.residual_low_rank
    branches = config.residual_branch_count
    shapes: dict[str, tuple[int, ...]] = {
        "token_embd.weight": (config.vocab_size, hidden),
        "output.weight": (config.vocab_size, hidden),
        "output_hc_norm.weight": (residual,),
        "output_hc_down.weight": (low_rank, residual),
        "output_hc_up.weight": (residual, low_rank),
    }
    for layer_id, layer_type in enumerate(config.layer_types):
        prefix = f"blk.{layer_id}."
        layer_shapes = {
            "hc_attn_norm.weight": (residual,),
            "hc_attn_down.weight": (low_rank, residual),
            "hc_attn_up.weight": (residual, low_rank),
            "hc_attn_inject.weight": (branches, residual),
            "hc_attn_down_inject.weight": (low_rank + branches, residual),
            "hc_ffn_norm.weight": (residual,),
            "hc_ffn_down.weight": (low_rank, residual),
            "hc_ffn_up.weight": (residual, low_rank),
            "hc_ffn_inject.weight": (branches, residual),
            "hc_ffn_down_inject.weight": (low_rank + branches, residual),
            "ffn_gate_inp.weight": (config.expert_count, hidden),
            "ffn_gate_inp_shexp.weight": (hidden,),
            "ffn_gate_exps.weight": (
                config.expert_count,
                config.expert_feed_forward_length,
                hidden,
            ),
            "ffn_up_exps.weight": (
                config.expert_count,
                config.expert_feed_forward_length,
                hidden,
            ),
            "ffn_down_exps.weight": (
                config.expert_count,
                hidden,
                config.expert_feed_forward_length,
            ),
            "ffn_gate_shexp.weight": (config.shared_expert_feed_forward_length, hidden),
            "ffn_up_shexp.weight": (config.shared_expert_feed_forward_length, hidden),
            "ffn_down_shexp.weight": (hidden, config.shared_expert_feed_forward_length),
        }
        if layer_type == QSA:
            q_width = config.attention_head_count * config.attention_key_length * 2
            attention_width = config.attention_head_count * config.attention_value_length
            layer_shapes.update(
                {
                    "attn_q.weight": (q_width, hidden),
                    "attn_q_norm.weight": (config.attention_key_length,),
                    "attn_k.weight": (
                        config.attention_kv_head_count * config.attention_key_length,
                        hidden,
                    ),
                    "attn_k_norm.weight": (config.attention_key_length,),
                    "attn_v.weight": (
                        config.attention_kv_head_count * config.attention_value_length,
                        hidden,
                    ),
                    "attn_output.weight": (hidden, attention_width),
                    "indexer.q_proj.weight": (
                        config.indexer_head_count * config.indexer_key_length,
                        hidden,
                    ),
                    "indexer.k_proj.weight": (config.indexer_key_length, hidden),
                    "indexer.q_norm.weight": (config.indexer_key_length,),
                    "indexer.k_norm.weight": (config.indexer_key_length,),
                }
            )
        else:
            conv_channels = config.gdn_conv_channels
            layer_shapes.update(
                {
                    "attn_qkv.weight": (conv_channels, hidden),
                    "attn_gate.weight": (config.gdn_inner_size, hidden),
                    "attn_qkv_gate.weight": (conv_channels + config.gdn_inner_size, hidden),
                    "ssm_a": (config.gdn_time_step_rank,),
                    "ssm_alpha.weight": (config.gdn_time_step_rank, hidden),
                    "ssm_beta.weight": (config.gdn_time_step_rank, hidden),
                    "ssm_beta_alpha.weight": (2 * config.gdn_time_step_rank, hidden),
                    "ssm_conv1d.weight": (conv_channels, config.gdn_conv_kernel),
                    "ssm_dt.bias": (config.gdn_time_step_rank,),
                    "ssm_norm.weight": (config.gdn_state_size,),
                    "ssm_out.weight": (hidden, config.gdn_inner_size),
                }
            )
        if layer_id in config.ple_layers:
            layer_shapes.update(
                {
                    "ple_key.weight": (residual, hidden),
                    "ple_value.weight": (hidden, hidden),
                    "ple_norm_key.weight": (residual,),
                    "ple_norm_query.weight": (residual,),
                    "ple_norm_conv.weight": (residual,),
                    "ple_conv1d.weight": (residual, config.ple_conv_kernel),
                }
            )
        shapes.update({prefix + suffix: shape for suffix, shape in layer_shapes.items()})
    return shapes


def _qwen4_exp_shape_errors(
    config: Qwen4ExpGGUFConfig,
    actual: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    expected = _qwen4_exp_expected_shapes(config)
    for name in sorted(expected.keys() & actual.keys()):
        if actual[name].shape != expected[name]:
            errors.append(
                f"{name} shape {actual[name].shape}, expected {expected[name]}"
            )
    ple = actual.get(_PLE_TABLE_NAME)
    if ple is not None:
        rows, width = ple.shape if len(ple.shape) == 2 else (-1, -1)
        # Head ranges end at the semantic rows, so later rows are unreachable
        # padding. The shipped tables pad to a whole 512-row block: 90 rows for
        # Flash-Next (320001446 -> 320001536) and 498 for Qwen4
        # (160003086 -> 160003584).
        max_rows = _align_up(config.ple_row_count, _PLE_TABLE_ROW_ALIGNMENT)
        if width != config.ple_row_width or not config.ple_row_count <= rows <= max_rows:
            errors.append(
                f"{_PLE_TABLE_NAME} shape {ple.shape}, expected "
                f"[{config.ple_row_count}..{max_rows}, {config.ple_row_width}]"
            )
    return errors


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _mapping_error_message(validation: Qwen4ExpGGUFMappingValidation) -> str:
    problems: list[str] = []
    if validation.missing_tensor_names:
        problems.append("missing: " + ", ".join(validation.missing_tensor_names[:8]))
    if validation.unexpected_tensor_names:
        problems.append("unexpected: " + ", ".join(validation.unexpected_tensor_names[:8]))
    if validation.duplicate_tensor_names:
        problems.append("duplicate: " + ", ".join(validation.duplicate_tensor_names[:8]))
    if validation.layout_errors:
        problems.append("layout: " + ", ".join(validation.layout_errors[:8]))
    problems.extend(validation.shape_errors[:8])
    problems.extend(validation.split_errors[:8])
    return "invalid qwen4exp GGUF tensor map; " + "; ".join(problems)


def _required(metadata: Mapping[str, Any], key: str) -> Any:
    try:
        return metadata[key]
    except KeyError as exc:
        raise Qwen4ExpGGUFConfigError(f"missing required GGUF metadata: {key}") from exc


def _integer(metadata: Mapping[str, Any], key: str) -> int:
    value = _required(metadata, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise Qwen4ExpGGUFConfigError(f"{key} must be an integer, got {type(value).__name__}")
    return int(value)


def _optional_integer(metadata: Mapping[str, Any], key: str, default: int) -> int:
    if key not in metadata:
        return int(default)
    return _integer(metadata, key)


def _floating(metadata: Mapping[str, Any], key: str) -> float:
    value = _required(metadata, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Qwen4ExpGGUFConfigError(f"{key} must be numeric, got {type(value).__name__}")
    return float(value)


def _array(metadata: Mapping[str, Any], key: str) -> list[Any]:
    value = _required(metadata, key)
    if not isinstance(value, list):
        raise Qwen4ExpGGUFConfigError(f"{key} must be an array, got {type(value).__name__}")
    return value


def _int_array(metadata: Mapping[str, Any], key: str) -> tuple[int, ...]:
    values = _array(metadata, key)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise Qwen4ExpGGUFConfigError(f"{key} must contain only integers")
    return tuple(int(value) for value in values)


__all__ = [
    "GDN",
    "QSA",
    "QWEN3_8_FLASH_NEXT",
    "QWEN3_8_FLASH_NEXT_GEOMETRY",
    "QWEN4_35B_A3B",
    "QWEN4_35B_A3B_GEOMETRY",
    "QWEN4_EXP_GEOMETRIES",
    "Qwen4ExpGGUFConfig",
    "Qwen4ExpGGUFConfigError",
    "Qwen4ExpGGUFLayerMap",
    "Qwen4ExpGGUFMappingValidation",
    "Qwen4ExpGGUFModelMap",
    "Qwen4ExpGGUFTensorMapError",
    "Qwen4ExpGGUFTensorRef",
    "Qwen4ExpGeometry",
    "build_qwen4_exp_gguf_tensor_map",
    "qwen4_exp_gguf_config_from_metadata",
    "required_qwen4_exp_gguf_tensor_names",
    "validate_qwen4_exp_gguf_tensor_map",
]
