"""Shared CPU-only fixture builders for the Qwen4-Exp GGUF config tests.

Kept out of ``test_*`` modules so ``test_unit_*`` files can import them without
depending on another test module (see docs/TESTING.md, "Test Naming and
Discovery": keep shared fixture builders in non-test helper modules).
"""

from __future__ import annotations

from pathlib import Path

from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo


def _metadata() -> dict[str, object]:
    head_sizes = (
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
    offsets: list[int] = []
    offset = 0
    for size in head_sizes:
        offsets.append(offset)
        offset += size
    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 48,
        "qwen4exp.context_length": 262_144,
        "qwen4exp.embedding_length": 2_560,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 320,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 12,
        "qwen4exp.attention.head_count": 24,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 2_048,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        "qwen4exp.rope.freq_base": 10_000_000.0,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.inner_size": 6_144,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.time_step_rank": 48,
        "qwen4exp.expert_count": 512,
        "qwen4exp.expert_used_count": 10,
        "qwen4exp.expert_feed_forward_length": 640,
        "qwen4exp.expert_shared_feed_forward_length": 640,
        "qwen4exp.ple.layers": [1],
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 8,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.eos_token_id": 248_044,
        "qwen4exp.ple.image_token_id": 248_056,
        "qwen4exp.embedding_length_per_layer_input": 160,
        "qwen4exp.ple.layer_multipliers": [
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        ],
        "qwen4exp.ple.head_offsets": offsets,
        "qwen4exp.ple.head_vocab_sizes": list(head_sizes),
        "tokenizer.ggml.tokens": [None] * 248_320,
        "tokenizer.ggml.bos_token_id": 248_044,
        "tokenizer.ggml.eos_token_id": 248_046,
        "tokenizer.ggml.padding_token_id": 248_044,
    }


def _info(metadata: dict[str, object] | None = None) -> GGUFModelInfo:
    return GGUFModelInfo(
        path=Path("synthetic-qwen4exp.gguf"),
        version=3,
        alignment=32,
        metadata=_metadata() if metadata is None else metadata,
        tensors=(),
        tensor_data_offset=0,
    )


def _qwen4_offsets() -> list[int]:
    offsets: list[int] = []
    offset = 0
    for size in _QWEN4_PLE_HEAD_VOCAB_SIZES:
        offsets.append(offset)
        offset += size
    return offsets


_QWEN4_PLE_HEAD_VOCAB_SIZES = (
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


def _qwen4_metadata() -> dict[str, object]:
    """The Qwen4-35B-A3B UD-Q4_K_XL header: 40 trunk layers, one in-file MTP block.

    Merged-tensor storage does not change the header. Qwen4 declares no
    ``tokenizer.ggml.bos_token_id``.
    """

    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 41,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.context_length": 1_048_576,
        "qwen4exp.embedding_length": 2_048,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 256,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 10 + [4],
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 2_048,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        "qwen4exp.rope.freq_base": 10_000_000.0,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.inner_size": 4_096,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.expert_feed_forward_length": 512,
        "qwen4exp.expert_shared_feed_forward_length": 512,
        "qwen4exp.ple.layers": [1],
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 8,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.eos_token_id": 248_044,
        "qwen4exp.ple.image_token_id": 248_056,
        "qwen4exp.embedding_length_per_layer_input": 128,
        "qwen4exp.ple.layer_multipliers": [
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        ],
        "qwen4exp.ple.head_offsets": _qwen4_offsets(),
        "qwen4exp.ple.head_vocab_sizes": list(_QWEN4_PLE_HEAD_VOCAB_SIZES),
        "tokenizer.ggml.tokens": [None] * 248_320,
        "tokenizer.ggml.eos_token_id": 248_046,
        "tokenizer.ggml.padding_token_id": 248_044,
    }


QWEN4_INVENTORY = Path(__file__).with_name("fixtures") / "qwen4_35b_a3b_ud_q4_k_xl_inventory.json"


def _inventory_tensors(path: Path = QWEN4_INVENTORY) -> list[GGUFTensorInfo]:
    """Build tensor infos (real names, storage types, shapes) from an inventory fixture."""

    import json
    from math import prod

    from hipengine.quant.gguf import ggml_type_name, nbytes_for_shape, quant_shape_to_byte_shape

    rows = json.loads(path.read_text())["tensors"]
    tensors: list[GGUFTensorInfo] = []
    for name, type_id, shape in rows:
        shape = tuple(int(dim) for dim in shape)
        tensors.append(
            GGUFTensorInfo(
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
        )
    return tensors


def _qwen4_infos(
    *,
    metadata: dict[str, object] | None = None,
    extra: list[GGUFTensorInfo] | None = None,
    drop: set[str] | None = None,
) -> tuple[GGUFModelInfo, GGUFModelInfo]:
    """The two Qwen4-35B-A3B UD-Q4_K_XL parts: shard 1 holds the model, shard 2 the n-gram table."""

    tensors = _inventory_tensors()
    if drop:
        tensors = [tensor for tensor in tensors if tensor.name not in drop]
    if extra:
        tensors.extend(extra)
    declared = len(tensors)
    head_metadata = {
        **(metadata if metadata is not None else _qwen4_metadata()),
        "split.count": 2,
        "split.no": 0,
        "split.tensors.count": declared,
    }
    trunk = tuple(tensor for tensor in tensors if tensor.name != "per_layer_token_embd.weight")
    table = tuple(tensor for tensor in tensors if tensor.name == "per_layer_token_embd.weight")
    head = GGUFModelInfo(
        path=Path("qwen4-35b-a3b-00001-of-00002.gguf"),
        version=3,
        alignment=32,
        metadata=head_metadata,
        tensors=trunk,
        tensor_data_offset=0,
    )
    data = GGUFModelInfo(
        path=Path("qwen4-35b-a3b-00002-of-00002.gguf"),
        version=3,
        alignment=32,
        metadata={
            "split.count": 2,
            "split.no": 1,
            "split.tensors.count": declared,
        },
        tensors=table,
        tensor_data_offset=0,
    )
    return head, data


class _FakeGGUFReader:
    """The one method the materializer uses of a GGUF reader, over in-memory arrays."""

    def __init__(self, arrays: dict[str, object]) -> None:
        self.arrays = arrays
        self.reads: list[str] = []

    def tensor_data(self, name: str):
        self.reads.append(name)
        return self.arrays[name]


def _q8_0_rows(rows: int, width: int) -> object:
    """Q8_0 storage whose every value in row ``r`` dequantizes to ``r + 1``."""

    import numpy as np

    block = np.ones((rows, width // 32, 34), dtype=np.uint8)
    # Each 32-value block is its fp16 scale, little-endian, then 32 int8 values.
    scale_bytes = np.arange(1, rows + 1, dtype=np.float16).view(np.uint8).reshape(rows, 1, 2)
    block[:, :, :2] = scale_bytes
    return np.ascontiguousarray(block).reshape(rows, width // 32 * 34)
