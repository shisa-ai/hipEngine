"""Qwen4-35B-A3B under the qwen4exp contract: declared geometry and merged tensors."""

from __future__ import annotations

from math import prod
from pathlib import Path

import pytest

from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo, scan_gguf
from hipengine.loading.qwen4_exp_gguf import (
    GDN,
    QSA,
    QWEN3_8_FLASH_NEXT,
    QWEN4_35B_A3B,
    QWEN4_EXP_GEOMETRIES,
    Qwen4ExpGGUFConfigError,
    Qwen4ExpGGUFTensorMapError,
    build_qwen4_exp_gguf_tensor_map,
    qwen4_exp_gguf_config_from_metadata,
    required_qwen4_exp_gguf_tensor_names,
    validate_qwen4_exp_gguf_tensor_map,
)
from hipengine.quant.gguf import (
    GGMLQuantizationType,
    ggml_type_name,
    nbytes_for_shape,
    quant_layout,
    quant_shape_to_byte_shape,
)
from tests._qwen4_exp_gguf_fixtures import (
    _info,
    _inventory_tensors,
    _metadata,
    _qwen4_infos,
    _qwen4_metadata,
)

QWEN4_SHARDS = Path("/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL")
QWEN4_TABLE = "per_layer_token_embd.weight"


def _tensor(
    name: str,
    shape: tuple[int, ...],
    type_id: int = int(GGMLQuantizationType.F32),
) -> GGUFTensorInfo:
    return GGUFTensorInfo(
        name=name,
        shape=shape,
        ggml_shape=tuple(reversed(shape)),
        ggml_type=int(type_id),
        ggml_type_name=ggml_type_name(type_id),
        n_elements=int(prod(shape)),
        nbytes=nbytes_for_shape(shape, type_id),
        offset=0,
        data_offset=0,
        byte_shape=quant_shape_to_byte_shape(shape, type_id),
    )


def _q8_0_row_bytes(width: int) -> int:
    storage = quant_layout(GGMLQuantizationType.Q8_0)
    return width // storage.block_size * storage.type_size


def test_qwen4_35b_a3b_header_resolves_its_declared_geometry() -> None:
    config = qwen4_exp_gguf_config_from_metadata(_info(_qwen4_metadata()))

    assert config.geometry == QWEN4_35B_A3B
    assert config.declared_block_count == 41
    assert config.nextn_predict_layers == 1
    assert config.block_count == 40
    assert config.layer_types == (GDN, GDN, GDN, QSA) * 10
    assert config.attention_compress_ratios == (0, 0, 0, 4) * 10
    assert config.hidden_size == 2_048
    assert config.residual_width == 8_192
    assert config.residual_low_rank == 256
    assert config.context_length == 1_048_576
    assert config.attention_head_count == 16
    assert config.gdn_key_width == 2_048
    assert config.gdn_conv_channels == 8_192
    assert (config.expert_count, config.expert_used_count) == (256, 8)
    assert config.expert_feed_forward_length == 512
    assert config.ple_row_width == 128
    # The head ranges end at the semantic rows; the shipped table pads 498 more.
    assert config.ple_row_count == 160_003_086
    assert config.ple_head_offsets[1] == 10_000_019
    assert config.ple_head_offsets[-1] == sum(config.ple_head_vocab_sizes[:-1])
    assert config.qsa_layer_count == 10
    assert config.qsa_block_budget == 512
    assert config.bf16_kv_bytes_per_token == 20_480
    assert config.fp32_raw_index_bytes_per_token == 5_120
    # The shipped header has no BOS id and prepends nothing.
    assert "tokenizer.ggml.bos_token_id" not in _qwen4_metadata()
    assert config.tokenizer_bos_token_id == config.tokenizer_padding_token_id == 248_044


def test_flash_next_header_still_resolves_its_own_geometry() -> None:
    config = qwen4_exp_gguf_config_from_metadata(_info())

    assert config.geometry == QWEN3_8_FLASH_NEXT
    assert config.nextn_predict_layers == 0
    assert config.block_count == config.declared_block_count == 48
    assert config.gdn_conv_channels == 10_240
    assert [geometry.name for geometry in QWEN4_EXP_GEOMETRIES] == [
        QWEN3_8_FLASH_NEXT,
        QWEN4_35B_A3B,
    ]


def test_qwen4_header_without_an_mtp_block_is_the_same_geometry() -> None:
    metadata = _qwen4_metadata()
    metadata.pop("qwen4exp.nextn_predict_layers")
    metadata["qwen4exp.block_count"] = 40
    metadata["qwen4exp.attention.compress_ratios"] = [0, 0, 0, 4] * 10

    config = qwen4_exp_gguf_config_from_metadata(_info(metadata))

    assert config.geometry == QWEN4_35B_A3B
    assert (config.block_count, config.nextn_predict_layers) == (40, 0)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    (
        # A value of the other declared geometry is still drift.
        ("qwen4exp.embedding_length", 2_560, "qwen4exp.embedding_length"),
        ("qwen4exp.expert_used_count", 10, "qwen4exp.expert_used_count"),
        ("qwen4exp.attention.head_count", 24, "qwen4exp.attention.head_count"),
        ("qwen4exp.attention.compress_ratios", [0, 0, 0, 4] * 12, "compress_ratios"),
        (
            "qwen4exp.ple.head_vocab_sizes",
            _metadata()["qwen4exp.ple.head_vocab_sizes"],
            "head_vocab_sizes",
        ),
        # Values no declared geometry carries.
        ("qwen4exp.embedding_length", 2_049, "qwen4exp.embedding_length"),
        ("qwen4exp.ssm.time_step_rank", 33, "qwen4exp.ssm.time_step_rank"),
        ("tokenizer.ggml.tokens", [None] * 248_319, "tokenizer.ggml.tokens"),
        ("tokenizer.ggml.padding_token_id", 248_045, "tokenizer.ggml.padding_token_id"),
        # The in-file MTP block must be a full-attention block.
        (
            "qwen4exp.attention.compress_ratios",
            [0, 0, 0, 4] * 10 + [0],
            "compress_ratios MTP blocks",
        ),
    ),
)
def test_qwen4_header_drift_matches_no_declared_geometry(
    key: str, value: object, message: str
) -> None:
    metadata = _qwen4_metadata()
    metadata[key] = value

    with pytest.raises(Qwen4ExpGGUFConfigError, match=message):
        qwen4_exp_gguf_config_from_metadata(_info(metadata))


def test_block_count_must_cover_exactly_the_trunk_and_its_mtp_blocks() -> None:
    metadata = _qwen4_metadata()
    metadata["qwen4exp.nextn_predict_layers"] = 2

    with pytest.raises(Qwen4ExpGGUFConfigError, match="qwen4exp.block_count"):
        qwen4_exp_gguf_config_from_metadata(_info(metadata))


def test_qwen4_tensor_map_resolves_merged_tensors_as_canonical_row_ranges() -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())

    assert model_map.validation.passed
    assert model_map.validation.layout_errors == ()
    assert len(required_qwen4_exp_gguf_tensor_names(model_map.config)) == 1_022
    # One logical owner per role; the 140 row ranges share 882 on-disk tensors.
    assert len(model_map.tensor_refs) == 1_022
    assert len({ref.source.name for ref in model_map.tensor_refs}) == 882
    assert model_map.ple_table.tensor.shape == (160_003_584, 128)
    assert model_map.ple_padding_rows == 498
    assert len(model_map.layers) == 40
    assert model_map.layer(1).tensor("ple_key").tensor.ggml_type_name == "BF16"
    assert model_map.layer(1).tensor("ple_conv1d").tensor.ggml_type_name == "F16"
    assert model_map.layer(3).layer_type == QSA
    assert model_map.layer(3).tensor("attn_q").tensor.shape == (8_192, 2_048)
    assert model_map.layer(39).layer_type == QSA
    assert model_map.root("token_embedding").tensor.ggml_type_name == "IQ4_NL"
    assert model_map.root("lm_head").tensor.ggml_type_name == "Q6_K"
    # Unsloth keeps early layers lighter: down experts Q5_K through layer 15,
    # Q6_K from 16; gate/up experts Q4_K through 23, Q5_K from 24.
    assert model_map.layer(0).tensor("expert_down").tensor.ggml_type_name == "Q5_K"
    assert model_map.layer(16).tensor("expert_down").tensor.ggml_type_name == "Q6_K"
    assert model_map.layer(23).tensor("expert_gate").tensor.ggml_type_name == "Q4_K"
    assert model_map.layer(24).tensor("expert_gate").tensor.ggml_type_name == "Q5_K"
    # 30 gated layers merge four pairs each and 10 attention layers two each:
    # 140 merged tensors, each read through two row ranges.
    merged_sources = {
        ref.source.name for ref in model_map.tensor_refs if ref.is_row_range
    }
    assert len(merged_sources) == 140
    assert sum(ref.is_row_range for ref in model_map.tensor_refs) == 280
    assert len(required_qwen4_exp_gguf_tensor_names(model_map.config)) - len(merged_sources) == 882


@pytest.mark.parametrize(
    ("slot", "suffix", "merged", "rows", "start", "count"),
    (
        ("attn_qkv", "attn_qkv.weight", "blk.0.attn_qkv_gate.weight", 12_288, 0, 8_192),
        ("attn_gate", "attn_gate.weight", "blk.0.attn_qkv_gate.weight", 12_288, 8_192, 4_096),
        ("ssm_beta", "ssm_beta.weight", "blk.0.ssm_beta_alpha.weight", 64, 0, 32),
        ("ssm_alpha", "ssm_alpha.weight", "blk.0.ssm_beta_alpha.weight", 64, 32, 32),
        ("hc_attn_down", "hc_attn_down.weight", "blk.0.hc_attn_down_inject.weight", 260, 0, 256),
        ("hc_attn_inject", "hc_attn_inject.weight", "blk.0.hc_attn_down_inject.weight", 260, 256, 4),
        ("hc_ffn_down", "hc_ffn_down.weight", "blk.3.hc_ffn_down_inject.weight", 260, 0, 256),
        ("hc_ffn_inject", "hc_ffn_inject.weight", "blk.3.hc_ffn_down_inject.weight", 260, 256, 4),
    ),
)
def test_merged_row_ranges_address_contiguous_whole_blocks(
    slot: str, suffix: str, merged: str, rows: int, start: int, count: int
) -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    layer_id = int(merged.split(".")[1])
    ref = model_map.layer(layer_id).tensor(slot)
    on_disk = next(t for t in _inventory_tensors() if t.name == merged)

    assert on_disk.shape[0] == rows
    width = on_disk.shape[1]
    row_bytes = _q8_0_row_bytes(width)
    assert ref.is_row_range
    assert ref.source is not None and ref.source.name == merged
    assert (ref.row_start, ref.row_count) == (start, count)
    # The logical slot keeps the merged tensor's storage and its own rows.
    assert ref.tensor.name == f"blk.{layer_id}.{suffix}"
    assert ref.tensor.name in required_qwen4_exp_gguf_tensor_names(model_map.config)
    assert ref.tensor.shape == (count, width)
    assert ref.tensor.ggml_shape == (width, count)
    assert ref.tensor.ggml_type == int(GGMLQuantizationType.Q8_0)
    assert ref.tensor.nbytes == count * row_bytes
    assert ref.tensor.byte_shape == (count, row_bytes)
    assert ref.tensor.n_elements == count * width
    # The slice begins exactly ``start`` whole rows into the merged tensor.
    assert ref.tensor.data_offset - on_disk.data_offset == start * row_bytes
    assert ref.tensor.offset - on_disk.offset == start * row_bytes
    assert ref.part_index == 0
    assert ref.part_path.name == "qwen4-35b-a3b-00001-of-00002.gguf"


def test_merged_tensor_row_ranges_partition_it_without_gap_or_overlap() -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    merged = next(t for t in _inventory_tensors() if t.name == "blk.2.attn_qkv_gate.weight")
    qkv = model_map.layer(2).tensor("attn_qkv")
    gate = model_map.layer(2).tensor("attn_gate")

    assert qkv.source is gate.source
    assert qkv.row_start == 0
    assert qkv.row_start + qkv.row_count == gate.row_start
    assert gate.row_start + gate.row_count == merged.shape[0]
    assert qkv.tensor.nbytes + gate.tensor.nbytes == merged.nbytes


def test_whole_tensors_are_not_row_ranges() -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    whole = model_map.layer(0).tensor("ssm_conv1d")

    assert whole.is_row_range is False
    assert whole.source is whole.tensor
    assert whole.row_start == 0 and whole.row_count is None
    assert whole.tensor.name == "blk.0.ssm_conv1d.weight"


def test_qwen4_tensor_map_collects_the_in_file_mtp_block_separately() -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    names = {ref.tensor.name for ref in model_map.nextn_tensors}

    assert len(names) == 30
    assert all(name.startswith("blk.40.") for name in names)
    assert "blk.40.nextn.eh_proj.weight" in names
    assert "blk.40.attn_q.weight" in names
    # MTP-block tensors never enter trunk residency.
    assert names.isdisjoint(model_map.tensor_names)
    assert all(not ref.is_row_range for ref in model_map.nextn_tensors)


def test_a_separate_tensor_layout_of_the_same_geometry_validates() -> None:
    merged_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    separate: list[GGUFTensorInfo] = []
    for on_disk in _inventory_tensors():
        if on_disk.name.startswith("blk.40."):
            continue
        parts = [
            ref
            for ref in merged_map.tensor_refs
            if ref.is_row_range and ref.source is not None
            and ref.source.name == on_disk.name
        ]
        if parts:
            separate.extend(
                _tensor(ref.tensor.name, ref.tensor.shape, ref.tensor.ggml_type)
                for ref in parts
            )
        else:
            separate.append(on_disk)
    assert len(separate) == 1_022

    def part(number: int, holds_table: bool) -> GGUFModelInfo:
        return GGUFModelInfo(
            path=Path(f"separate-{number}.gguf"),
            version=3,
            alignment=32,
            metadata={
                **(_qwen4_metadata() if number == 0 else {}),
                "split.count": 2,
                "split.no": number,
                "split.tensors.count": len(separate),
            },
            tensors=tuple(
                tensor for tensor in separate
                if (tensor.name == QWEN4_TABLE) == holds_table
            ),
            tensor_data_offset=0,
        )

    model_map = build_qwen4_exp_gguf_tensor_map((part(0, False), part(1, True)))

    assert model_map.validation.passed
    assert model_map.tensor_names == required_qwen4_exp_gguf_tensor_names(model_map.config)
    assert not any(ref.is_row_range for ref in model_map.tensor_refs)
    assert model_map.layer(0).tensor("attn_qkv").tensor.shape == (8_192, 2_048)
    assert model_map.layer(0).tensor("ssm_beta").tensor.ggml_type_name == "Q8_0"


def test_merged_and_separate_storage_of_one_role_is_rejected() -> None:
    model_map = build_qwen4_exp_gguf_tensor_map(_qwen4_infos())
    beta = model_map.layer(0).tensor("ssm_beta")
    infos = _qwen4_infos(
        extra=[_tensor("blk.0.ssm_beta.weight", beta.tensor.shape, beta.tensor.ggml_type)]
    )

    validation = validate_qwen4_exp_gguf_tensor_map(infos)

    assert validation.passed is False
    assert validation.missing_tensor_names == ()
    assert validation.unexpected_tensor_names == ("blk.0.ssm_beta.weight",)
    assert validation.layout_errors == (
        "blk.0.ssm_beta.weight is also stored in merged blk.0.ssm_beta_alpha.weight",
    )
    with pytest.raises(Qwen4ExpGGUFTensorMapError, match="also stored in merged"):
        build_qwen4_exp_gguf_tensor_map(infos)


def test_an_absent_merged_tensor_requires_its_two_separate_tensors() -> None:
    infos = _qwen4_infos(drop={"blk.5.attn_qkv_gate.weight"})

    validation = validate_qwen4_exp_gguf_tensor_map(infos)

    assert validation.missing_tensor_names == (
        "blk.5.attn_gate.weight",
        "blk.5.attn_qkv.weight",
    )
    assert validation.layout_errors == ()
    assert validation.passed is False


def test_qwen4_table_padding_must_complete_a_512_row_block() -> None:
    def table(rows: int) -> tuple[GGUFModelInfo, GGUFModelInfo]:
        return _qwen4_infos(
            drop={QWEN4_TABLE},
            extra=[_tensor(QWEN4_TABLE, (rows, 128), int(GGMLQuantizationType.IQ4_NL))],
        )

    exact = build_qwen4_exp_gguf_tensor_map(table(160_003_086))
    assert exact.ple_padding_rows == 0
    padded = build_qwen4_exp_gguf_tensor_map(table(160_003_584))
    assert padded.ple_padding_rows == 498

    short = validate_qwen4_exp_gguf_tensor_map(table(160_003_085))
    over = validate_qwen4_exp_gguf_tensor_map(table(160_003_585))
    assert short.passed is False and over.passed is False
    assert "per_layer_token_embd.weight" in short.shape_errors[0]
    assert "per_layer_token_embd.weight" in over.shape_errors[0]


def test_live_qwen4_35b_a3b_artifact_validates_from_disk() -> None:
    shards = tuple(sorted(QWEN4_SHARDS.glob("*.gguf")))
    if len(shards) != 2 or not (QWEN4_SHARDS.parent / "artifact-manifest.verified.json").exists():
        pytest.skip("local Qwen4-35B-A3B UD-Q4_K_XL artifact not downloaded and verified")

    model_map = build_qwen4_exp_gguf_tensor_map(tuple(scan_gguf(shard) for shard in shards))

    assert model_map.validation.passed
    assert model_map.config.geometry == QWEN4_35B_A3B
    assert len(model_map.tensor_refs) == 1_022
    assert len({ref.source.name for ref in model_map.tensor_refs}) == 882
    # On disk, the gate range begins exactly where the qkv range ends.
    qkv = model_map.layer(0).tensor("attn_qkv")
    gate = model_map.layer(0).tensor("attn_gate")
    row_bytes = qkv.tensor.byte_shape[1]
    assert qkv.source is gate.source
    assert qkv.tensor.data_offset == qkv.source.data_offset
    assert gate.tensor.data_offset - qkv.tensor.data_offset == qkv.row_count * row_bytes
    assert (gate.row_start, qkv.row_count, row_bytes) == (8192, 8192, 2176)
