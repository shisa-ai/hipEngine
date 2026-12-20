from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hipengine.core.gdn_output_gate import (
    GDN_OUTPUT_GATE_SIGMOID,
    GDN_OUTPUT_GATE_SILU,
    normalize_gdn_output_gate_type,
    resolve_gdn_output_gate_from_config,
    resolve_gdn_output_gate_from_metadata,
    resolve_gdn_output_gate_type,
)
from hipengine.kernels.cpu_reference import gdn_gated_rmsnorm, gdn_output_gate_activation
from hipengine.kernels.cpu_reference.qwen4_exp import sigmoid_gated_rmsnorm
from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo
from hipengine.loading.qwen35_gguf import qwen35_gguf_config_from_metadata
from hipengine.loading.qwen4_exp_gguf import qwen4_exp_gguf_config_from_metadata
from tests._qwen4_exp_gguf_fixtures import _info as _qwen4_info
from tests._qwen4_exp_gguf_fixtures import _metadata as _qwen4_metadata


def _qwen35_info(metadata: dict[str, object]) -> GGUFModelInfo:
    return GGUFModelInfo(
        path=Path("synthetic-qwen35.gguf"),
        version=3,
        alignment=32,
        metadata=metadata,
        tensors=(
            GGUFTensorInfo(
                name="token_embd.weight",
                shape=(32, 256),
                ggml_shape=(256, 32),
                ggml_type=0,
                ggml_type_name="F32",
                n_elements=32 * 256,
                nbytes=32 * 256 * 4,
                offset=0,
                data_offset=0,
                byte_shape=(32, 256),
            ),
        ),
        tensor_data_offset=0,
    )


def _qwen35_metadata() -> dict[str, object]:
    return {
        "general.architecture": "qwen35",
        "qwen35.block_count": 0,
        "qwen35.context_length": 64,
        "qwen35.embedding_length": 256,
        "qwen35.feed_forward_length": 256,
        "qwen35.attention.head_count": 2,
        "qwen35.attention.head_count_kv": 1,
        "qwen35.attention.key_length": 4,
        "qwen35.attention.value_length": 4,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.rope.dimension_count": 4,
        "qwen35.rope.dimension_sections": [],
        "qwen35.rope.freq_base": 10000.0,
        "qwen35.ssm.inner_size": 256,
        "qwen35.ssm.group_count": 2,
        "qwen35.ssm.state_size": 4,
        "qwen35.ssm.conv_kernel": 2,
        "qwen35.ssm.time_step_rank": 16,
    }


def test_normalize_and_resolve_output_gate_contract() -> None:
    assert normalize_gdn_output_gate_type(" SILU ") == GDN_OUTPUT_GATE_SILU
    assert normalize_gdn_output_gate_type("swish") == GDN_OUTPUT_GATE_SILU
    assert normalize_gdn_output_gate_type("sigmoid") == GDN_OUTPUT_GATE_SIGMOID
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        normalize_gdn_output_gate_type("gelu")

    assert resolve_gdn_output_gate_type(
        None, family_default="silu"
    ) == ("silu", "family_default")
    assert resolve_gdn_output_gate_type(
        "sigmoid", family_default="silu"
    ) == ("sigmoid", "checkpoint_config")
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        resolve_gdn_output_gate_type("gelu", family_default="silu")


def test_config_and_metadata_conflicts_and_unknown_values_reject() -> None:
    config = {
        "text_config": {"output_gate_type": "silu"},
        "output_gate_type": "sigmoid",
    }
    with pytest.raises(ValueError, match="conflicting"):
        resolve_gdn_output_gate_from_config(config, family_default="silu")

    metadata = {
        "qwen35.ssm.output_gate_type": "silu",
        "qwen35.output_gate_type": "sigmoid",
    }
    with pytest.raises(ValueError, match="conflicting"):
        resolve_gdn_output_gate_from_metadata(
            metadata, keys=("qwen35.ssm.output_gate_type", "qwen35.output_gate_type"),
            family_default="silu",
        )
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        resolve_gdn_output_gate_from_metadata(
            {"qwen35.ssm.output_gate_type": "relu"},
            keys=("qwen35.ssm.output_gate_type",),
            family_default="silu",
        )


def test_qwen35_gguf_config_reads_output_gate_type() -> None:
    default = qwen35_gguf_config_from_metadata(_qwen35_info(_qwen35_metadata()))
    assert default.output_gate_type == "silu"
    assert default.output_gate_type_source == "family_default"

    metadata = _qwen35_metadata()
    metadata["qwen35.ssm.output_gate_type"] = "sigmoid"
    config = qwen35_gguf_config_from_metadata(_qwen35_info(metadata))
    assert config.output_gate_type == "sigmoid"
    assert config.output_gate_type_source == "gguf_metadata"

    metadata["qwen35.ssm.output_gate_type"] = "gelu"
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        qwen35_gguf_config_from_metadata(_qwen35_info(metadata))


def test_qwen4_exp_gguf_config_reads_output_gate_type() -> None:
    default = qwen4_exp_gguf_config_from_metadata(_qwen4_info())
    assert default.output_gate_type == "sigmoid"
    assert default.output_gate_type_source == "family_default"

    metadata = _qwen4_metadata()
    metadata["qwen4exp.ssm.output_gate_type"] = "silu"
    config = qwen4_exp_gguf_config_from_metadata(_qwen4_info(metadata))
    assert config.output_gate_type == "silu"
    assert config.output_gate_type_source == "gguf_metadata"

    metadata["qwen4exp.ssm.output_gate_type"] = "gelu"
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        qwen4_exp_gguf_config_from_metadata(_qwen4_info(metadata))


def test_qwen35_paro_hf_config_reads_output_gate_type() -> None:
    from hipengine.loading.qwen35_paro import qwen35_paro_config_from_hf

    base = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 8,
    }
    default = qwen35_paro_config_from_hf(base)
    assert default.output_gate_type == "silu"
    assert default.output_gate_type_source == "family_default"

    nested = qwen35_paro_config_from_hf(
        {**base, "text_config": {**base, "output_gate_type": "sigmoid"}}
    )
    assert nested.output_gate_type == "sigmoid"
    assert nested.output_gate_type_source == "checkpoint_config"

    top = qwen35_paro_config_from_hf({**base, "output_gate_type": "sigmoid"})
    assert top.output_gate_type == "sigmoid"

    with pytest.raises(ValueError, match="unknown GDN output gate"):
        qwen35_paro_config_from_hf({**base, "output_gate_type": "gelu"})
    with pytest.raises(ValueError, match="conflicting"):
        qwen35_paro_config_from_hf(
            {
                **base,
                "text_config": {**base, "output_gate_type": "silu"},
                "output_gate_type": "sigmoid",
            }
        )


def test_surya_and_evie_configs_carry_output_gate_type() -> None:
    from hipengine.models.evie import parse_evie_model_spec
    from hipengine.models.surya import parse_surya_model_spec
    from test_live_evie_model_contract import _evie_config
    from test_unit_surya_model_contract import _surya_config

    surya_default = parse_surya_model_spec(_surya_config())
    assert surya_default.output_gate_type == "silu"
    surya_config = _surya_config()
    surya_config["text_config"]["output_gate_type"] = "sigmoid"
    assert parse_surya_model_spec(surya_config).output_gate_type == "sigmoid"
    bad_surya = _surya_config()
    bad_surya["text_config"]["output_gate_type"] = "gelu"
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        parse_surya_model_spec(bad_surya)

    evie_default = parse_evie_model_spec(_evie_config())
    assert evie_default.output_gate_type == "silu"
    evie_config = _evie_config()
    evie_config["text_config"]["output_gate_type"] = "sigmoid"
    assert parse_evie_model_spec(evie_config).output_gate_type == "sigmoid"
    bad_evie = _evie_config()
    bad_evie["text_config"]["output_gate_type"] = "gelu"
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        parse_evie_model_spec(bad_evie)


def test_cpu_gate_reference_matches_both_activations() -> None:
    gate = np.array([[-2.0, -0.5, 0.0, 0.75, 3.0]], dtype=np.float32)
    sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate))
    np.testing.assert_allclose(
        gdn_output_gate_activation(gate, "sigmoid"), sigmoid, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        gdn_output_gate_activation(gate, "silu"), gate * sigmoid, rtol=0, atol=1e-7
    )
    assert not np.allclose(
        gdn_output_gate_activation(gate, "sigmoid"),
        gdn_output_gate_activation(gate, "silu"),
    )
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        gdn_output_gate_activation(gate, "gelu")


def test_cpu_gated_rmsnorm_selects_activation_and_keeps_sigmoid_wrapper() -> None:
    rng = np.random.default_rng(7)
    value = rng.normal(size=(2, 3, 4)).astype(np.float32)
    weight = rng.normal(1.0, 0.1, size=(4,)).astype(np.float32)
    gate = rng.normal(0.0, 1.0, size=value.shape).astype(np.float32)

    sigmoid = gdn_gated_rmsnorm(
        value, weight, gate, output_gate_type="sigmoid"
    )
    np.testing.assert_array_equal(sigmoid, sigmoid_gated_rmsnorm(value, weight, gate))
    silu = gdn_gated_rmsnorm(value, weight, gate, output_gate_type="silu")
    assert not np.allclose(sigmoid, silu)
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        gdn_gated_rmsnorm(value, weight, gate, output_gate_type="gelu")


def test_build_plans_cache_gate_activations_separately(tmp_path) -> None:
    from hipengine.kernels.hip_gfx1100.evie.evie_ops import plan_evie_ops_build
    from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
        plan_qwen35_linear_attn_gdn_build,
        plan_qwen35_linear_attn_gdn_grouped_heads_build,
    )
    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        plan_qwen4_exp_gdn_build,
    )

    qwen35 = plan_qwen35_linear_attn_gdn_build(
        cache_root=tmp_path, compiler_version="fixture", output_gate_type="sigmoid"
    )
    assert "-DHIPENGINE_GDN_OUTPUT_GATE_SIGMOID=1" in qwen35.flags
    assert qwen35.output_path.name == "qwen35_linear_attn_gdn_sigmoid.so"
    grouped = plan_qwen35_linear_attn_gdn_grouped_heads_build(
        cache_root=tmp_path, compiler_version="fixture", output_gate_type="sigmoid"
    )
    assert "-DHIPENGINE_GDN_GROUPED_HEADS=1" in grouped.flags
    assert "-DHIPENGINE_GDN_OUTPUT_GATE_SIGMOID=1" in grouped.flags
    assert grouped.output_path.name == "qwen35_linear_attn_gdn_grouped_heads_sigmoid.so"

    qwen4 = plan_qwen4_exp_gdn_build(
        cache_root=tmp_path, compiler_version="fixture", output_gate_type="silu"
    )
    assert "-DHIPENGINE_QWEN4_GDN_OUTPUT_GATE_SILU=1" in qwen4.flags
    assert qwen4.output_path.name == "qwen4_exp_gdn_silu.so"
    evie = plan_evie_ops_build(
        cache_root=tmp_path, compiler_version="fixture", output_gate_type="sigmoid"
    )
    assert "-DHIPENGINE_EVIE_GDN_OUTPUT_GATE_SIGMOID=1" in evie.flags
    assert evie.output_path.name == "evie_ops_sigmoid.so"

    with pytest.raises(ValueError, match="unknown GDN output gate"):
        plan_qwen35_linear_attn_gdn_build(output_gate_type="gelu")
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        plan_qwen4_exp_gdn_build(output_gate_type="gelu")
    with pytest.raises(ValueError, match="unknown GDN output gate"):
        plan_evie_ops_build(output_gate_type="gelu")


def test_qwen35_gguf_runner_binds_gate_variant_plan_only_when_non_default(
    monkeypatch,
) -> None:
    import contextlib
    from types import SimpleNamespace

    import hipengine.runtime.qwen35_gguf_runner as qgr

    seen: list[object] = []

    def fake_kernel(*args, **kwargs):
        seen.append(kwargs.get("library"))

    plan = qgr._GGUFGDNPrefillPlan(
        prepare=fake_kernel,
        recurrent=fake_kernel,
        recurrent_segments=fake_kernel,
        rmsnorm_gate=fake_kernel,
        fused_decode_order=fake_kernel,
    )
    built: list[dict[str, object]] = []
    sentinel = object()
    monkeypatch.setattr(
        qgr,
        "build_qwen35_linear_attn_gdn",
        lambda **kwargs: built.append(kwargs) or sentinel,
    )
    monkeypatch.setattr(
        qgr, "_resolve_gguf_gdn_prefill_plan", lambda backend: plan
    )
    monkeypatch.setattr(
        qgr,
        "hip_target_arch_environment",
        lambda arch: contextlib.nullcontext(),
    )

    default_runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    default_runner.backend = "hip_gfx1100"
    default_runner.target_arch = "gfx1151"
    default_runner.weights = SimpleNamespace(
        config=SimpleNamespace(output_gate_type="silu")
    )
    assert default_runner._gdn_prefill_plan() is plan
    assert built == []

    variant_runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    variant_runner.backend = "hip_gfx1100"
    variant_runner.target_arch = "gfx1151"
    variant_runner.weights = SimpleNamespace(
        config=SimpleNamespace(output_gate_type="sigmoid")
    )
    bound = variant_runner._gdn_prefill_plan()
    assert built and built[0]["output_gate_type"] == "sigmoid"
    assert bound is not plan
    bound.rmsnorm_gate(1, 2, stream=0)
    assert seen == [sentinel]
