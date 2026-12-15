"""Qwen4-35B-A3B residency: merged row ranges and the slots presented as F32."""

from __future__ import annotations

import numpy as np

from hipengine.core.dtype import DType
from hipengine.loading.qwen4_exp_gguf import build_qwen4_exp_gguf_tensor_map
from hipengine.loading.qwen4_exp_materialize import (
    LAYOUT_DENSE_BF16,
    LAYOUT_DENSE_F32,
    LAYOUT_RAW_GGUF,
    plan_qwen4_exp_residency,
    qwen4_exp_host_payload,
)
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._qwen4_exp_gguf_fixtures import _FakeGGUFReader, _q8_0_rows, _qwen4_infos

_F32_READ_SLOTS = frozenset(
    {"ssm_alpha", "ssm_beta", "hc_attn_inject", "hc_ffn_inject", "ple_conv1d"}
)
_MERGED_HC = "blk.0.hc_attn_down_inject.weight"


def _plan():
    return plan_qwen4_exp_residency(build_qwen4_exp_gguf_tensor_map(_qwen4_infos()))


def test_slots_read_as_f32_are_presented_as_f32_and_other_slots_keep_their_storage() -> None:
    plan = _plan()

    presented = 0
    for spec in plan.specs:
        if spec is plan.ple_spec:
            continue
        slot = spec.slot_path.rsplit(".", 1)[-1]
        if slot in _F32_READ_SLOTS:
            presented += 1
            assert spec.dequantize_to_f32 is True
            assert (spec.quant_key, spec.layout) == ("f32", LAYOUT_DENSE_F32)
            assert spec.device_nbytes == spec.source.n_elements * 4
        else:
            assert spec.dequantize_to_f32 is False
            assert spec.device_nbytes == spec.source.nbytes
    # 30 gated layers carry beta and alpha, every layer carries two injects,
    # and the one PLE layer carries the convolution.
    assert presented == 30 * 2 + 40 * 2 + 1

    layer0 = plan.layer_specs[0]
    assert (layer0["hc_attn_down"].quant_key, layer0["hc_attn_down"].layout) == (
        "gguf_q8_0",
        LAYOUT_RAW_GGUF,
    )
    assert layer0["attn_qkv"].quant_key == layer0["attn_gate"].quant_key == "gguf_q8_0"
    assert layer0["ssm_beta"].source.ggml_type_name == "Q8_0"
    assert plan.layer_specs[1]["ple_conv1d"].source.ggml_type_name == "F16"
    assert plan.layer_specs[1]["ple_key"].layout == LAYOUT_DENSE_BF16
    assert plan.root_specs["token_embedding"].quant_key == "gguf_iq4_nl"
    assert plan.root_specs["lm_head"].quant_key == "gguf_q6_k"
    assert plan.layer_specs[15]["expert_down"].quant_key == "gguf_q5_k"
    assert plan.layer_specs[16]["expert_down"].quant_key == "gguf_q6_k"

    widened = sum(spec.device_nbytes - spec.source.nbytes for spec in plan.device_specs)
    assert plan.device_weight_bytes == (
        plan.raw_payload_bytes - plan.ple_mmap_bytes + widened
    )


def test_inject_and_down_read_disjoint_row_ranges_of_one_merged_tensor() -> None:
    plan = _plan()
    rows, width = 260, 8192
    reader = _FakeGGUFReader({_MERGED_HC: _q8_0_rows(rows, width)})

    inject = plan.layer_specs[0]["hc_attn_inject"]
    down = plan.layer_specs[0]["hc_attn_down"]
    values, dtype, source_dtype = qwen4_exp_host_payload(inject, reader)
    payload, payload_dtype, payload_source = qwen4_exp_host_payload(down, reader)

    assert (dtype, source_dtype) == (DType.FP32, "F32")
    assert values.shape == (4, width)
    assert np.array_equal(values[:, 0], np.array([257, 258, 259, 260], dtype=np.float32))
    assert np.array_equal(
        values,
        dequantize_gguf_data(reader.arrays[_MERGED_HC][256:], GGMLQuantizationType.Q8_0),
    )
    assert (payload_dtype, payload_source) == (DType.INT8, "I8")
    assert payload.shape == (256, width // 32 * 34)
    assert np.array_equal(np.asarray(payload), reader.arrays[_MERGED_HC][:256])
    # Both slots come from the merged tensor; neither name exists on disk.
    assert reader.reads == [_MERGED_HC, _MERGED_HC]


def test_f16_convolution_is_widened_to_f32_exactly() -> None:
    plan = _plan()
    weights = (np.arange(8192 * 4, dtype=np.float32).reshape(8192, 4) / 1024).astype(np.float16)
    reader = _FakeGGUFReader({"blk.1.ple_conv1d.weight": weights})

    values, dtype, source_dtype = qwen4_exp_host_payload(
        plan.layer_specs[1]["ple_conv1d"], reader
    )

    assert (dtype, source_dtype) == (DType.FP32, "F32")
    assert values.dtype == np.float32
    assert np.array_equal(values, weights.astype(np.float32))
