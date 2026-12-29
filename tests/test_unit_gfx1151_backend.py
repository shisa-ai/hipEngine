from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import hipengine.kernels.hip_gfx1151 as gfx1151_backend
from hipengine.core.build import plan_hip_build
from hipengine.generation import register_builtin_generators, resolve_text_generator
from hipengine.kernels.backends import (
    CPU_BACKEND,
    backend_package_capability,
    configure_hip_process_environment,
    hip_target_arch_for_backend,
    resolve_backend,
    select_backend,
)
from hipengine.kernels.policy import (
    QWEN35_DENSE_H1024_GEOMETRY,
    QWEN35_DENSE_H5120_GEOMETRY,
    QWEN35_MOE_H2048_E256_GEOMETRY,
)
from hipengine.kernels.hip_gfx1100.attention.laguna_kv import (
    laguna_global_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
    laguna_swa_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
)
from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import (
    qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_parallel_reduce_spans,
)
from hipengine.kernels.hip_gfx1100.moe.router import (
    qwen35_router_logits_bf16_f32w,
)
from hipengine.kernels.hip_gfx1100.norm import (
    paro_rmsnorm_out_fp16,
    register_qwen35_rmsnorm_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_t16_selected_prefill import (
    gguf_q4_k_t16_physical_c1_rowtile_gfx1100_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out,
    gguf_q5_k_t16_selected_wmma_prefill_compact_bf16_bf16_out,
    register_gguf_k_t16_selected_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
    register_gguf_q6_k_t16_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
    gguf_q8_0_t16_dual_wmma_prefill_bf16_bf16_out,
    gguf_q8_0_t16_wmma_prefill_auto_2wave_bf16_bf16_out,
    gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out,
    gguf_q8_0_t16_wmma_prefill_auto_4wave_f16w_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1151 import (
    gguf_q5_k_wmma_prefill_gfx1151_bf16_bf16_out,
    gguf_q6_k_wmma_m256_gfx1151_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m256_gfx1151_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_prefill import (
    gguf_q4_k_pack8_wmma_prefill_bf16_bf16_out,
    gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out,
    gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out,
    gguf_q6_k_wmma_prefill_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100 import (
    GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS as GFX1100_GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS,
    GGUF_GDN_INDEXED_SINGLETON_DECODE as GFX1100_GGUF_GDN_INDEXED_SINGLETON_DECODE,
    GGUF_GDN_PREFILL_AUTO_MODE as GFX1100_GGUF_GDN_PREFILL_AUTO_MODE,
    GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE as GFX1100_GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE,
    GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS as GFX1100_GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS,
    GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS as GFX1100_GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS,
    GGUF_Q5_T16_SELECTED_QWEN_TILE8 as GFX1100_GGUF_Q5_T16_SELECTED_QWEN_TILE8,
    GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS as GFX1100_GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS,
    GGUF_Q6_LM_HEAD_MAX_CHUNK as GFX1100_GGUF_Q6_LM_HEAD_MAX_CHUNK,
    GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS as GFX1100_GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS,
    GGUF_Q8_T16_DECODE_ROWTILE_ALL as GFX1100_GGUF_Q8_T16_DECODE_ROWTILE_ALL,
    GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS as GFX1100_GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS,
    GGUF_GDN_PREFILL_EXACT_MODE as GFX1100_GGUF_GDN_PREFILL_EXACT_MODE,
    GGUF_PAGED_ATTN_PARALLEL_REDUCE as GFX1100_GGUF_PAGED_ATTN_PARALLEL_REDUCE,
    GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT as GFX1100_GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT,
    GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK as GFX1100_GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK,
    GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS as GFX1100_GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS,
    GGUF_PREFILL_ROUTER_SELECT_THREADS as GFX1100_GGUF_PREFILL_ROUTER_SELECT_THREADS,
    GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE as GFX1100_GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE,
    GGUF_Q8_T16_PREFILL_TWO_WAVE as GFX1100_GGUF_Q8_T16_PREFILL_TWO_WAVE,
    GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS as GFX1100_GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS,
    GGUF_ROUTER_F32_BF16_HIDDEN_THREADS as GFX1100_GGUF_ROUTER_F32_BF16_HIDDEN_THREADS,
    LAGUNA_SWA_PREFILL_VARIANT as GFX1100_LAGUNA_SWA_PREFILL_VARIANT,
)
from hipengine.kernels.hip_gfx1151 import (
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out,
    register_gfx1151_kernels,
)
from hipengine.kernels.registry import KernelKey, is_registered, resolve

def _capability(name: str):
    """Live gfx1151 policy read; a missing declaration fails the test."""

    missing = object()
    value = backend_package_capability("hip_gfx1151", name, missing)
    assert value is not missing, name
    return value



def test_rejected_unrouted_kernel_bodies_are_absent() -> None:
    root = Path(__file__).resolve().parents[1]
    q4_source = (
        root / "hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_prefill.hip"
    ).read_text()
    q4_wrapper = (
        root / "hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_prefill.py"
    ).read_text()
    laguna_source = (
        root / "hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip"
    ).read_text()

    assert "pack8_wmma64_prefill" not in q4_source
    assert "pack8_wmma64_prefill" not in q4_wrapper
    assert not is_registered(
        KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q4_k",
            "pack8_wmma64_prefill_bf16_bf16_out",
        )
    )
    assert (
        "laguna_global_attention_split_exact_gated_mixed32_vstage64_reduce_kernel"
        not in laguna_source
    )


def test_auto_backend_selects_supported_hip_arches() -> None:
    assert select_backend("auto", detected_arches=["gfx1100"]).backend == "hip_gfx1100"
    assert (
        select_backend("auto", detected_arches=["gfx1151:sramecc+:xnack-"]).backend == "hip_gfx1151"
    )


def test_auto_backend_honors_force_env_override() -> None:
    selection = select_backend(
        "auto",
        detected_arches=["gfx1151"],
        env={"HIPENGINE_BACKEND": "hip_gfx1100"},
    )

    assert selection.backend == "hip_gfx1100"
    assert selection.source == "HIPENGINE_BACKEND"


def test_auto_backend_warns_and_falls_back_for_unknown_arch() -> None:
    selection = select_backend("auto", detected_arches=["gfx1102"], env={})

    assert selection.backend == CPU_BACKEND
    assert selection.detected_arches == ("gfx1102",)
    assert selection.warning is not None
    assert "gfx1102" in selection.warning
    assert "HIPENGINE_BACKEND=hip_gfx1100" in selection.warning

    with pytest.warns(RuntimeWarning, match="gfx1102"):
        assert resolve_backend("auto", detected_arches=["gfx1102"], env={}) == CPU_BACKEND


def test_explicit_backend_is_not_autodetected() -> None:
    selection = select_backend("custom_backend", detected_arches=["gfx1151"], env={})

    assert selection.backend == "custom_backend"
    assert selection.source == "explicit"
    assert selection.detected_arches == ()


def test_gfx1151_hip_process_environment_defaults_to_two_hardware_queues() -> None:
    env: dict[str, str] = {}

    applied = configure_hip_process_environment(
        detected_arches=["gfx1151:sramecc+:xnack-"],
        env=env,
    )

    assert applied == {"GPU_MAX_HW_QUEUES": "2"}
    assert env["GPU_MAX_HW_QUEUES"] == "2"


def test_gfx1151_hip_process_environment_preserves_explicit_queue_override() -> None:
    env = {"GPU_MAX_HW_QUEUES": "4"}

    applied = configure_hip_process_environment(detected_arches=["gfx1151"], env=env)

    assert applied == {}
    assert env["GPU_MAX_HW_QUEUES"] == "4"


def test_gfx1151_retired_matrix_policy_cannot_suppress_queue2_default() -> None:
    env = {"HIPENGINE_GPU_MAX_HW_QUEUES_POLICY": "runtime_default"}

    applied = configure_hip_process_environment(detected_arches=["gfx1151"], env=env)

    assert applied == {"GPU_MAX_HW_QUEUES": "2"}
    assert env["GPU_MAX_HW_QUEUES"] == "2"


def test_gfx1100_hip_process_environment_caps_reclaimable_scratch() -> None:
    env: dict[str, str] = {}

    applied = configure_hip_process_environment(detected_arches=["gfx1100"], env=env)

    assert applied == {"HSA_SCRATCH_SINGLE_LIMIT": "16777216"}
    assert env["HSA_SCRATCH_SINGLE_LIMIT"] == "16777216"
    assert "GPU_MAX_HW_QUEUES" not in env


def test_gfx1100_hip_process_environment_preserves_explicit_scratch_override() -> None:
    env = {"HSA_SCRATCH_SINGLE_LIMIT": "67108864"}

    applied = configure_hip_process_environment(detected_arches=["gfx1100"], env=env)

    assert applied == {}
    assert env["HSA_SCRATCH_SINGLE_LIMIT"] == "67108864"


def test_explicit_gfx1100_arch_hint_applies_scratch_default() -> None:
    env = {"HIPENGINE_HIP_ARCH": "gfx1100"}

    applied = configure_hip_process_environment(env=env)

    assert applied == {"HSA_SCRATCH_SINGLE_LIMIT": "16777216"}


def test_mixed_hip_arches_do_not_receive_a_process_wide_queue_default() -> None:
    env: dict[str, str] = {}

    applied = configure_hip_process_environment(
        detected_arches=["gfx1151", "gfx1100"],
        env=env,
    )

    assert applied == {}
    assert "GPU_MAX_HW_QUEUES" not in env
    assert "HSA_SCRATCH_SINGLE_LIMIT" not in env


def test_explicit_gfx1151_backend_hint_applies_when_arch_detection_is_empty() -> None:
    env = {"HIPENGINE_BACKEND": "hip_gfx1151"}

    applied = configure_hip_process_environment(detected_arches=[], env=env)

    assert applied == {"GPU_MAX_HW_QUEUES": "2"}


def test_explicit_gfx1100_backend_hint_applies_when_arch_detection_is_empty() -> None:
    env = {"HIPENGINE_BACKEND": "hip_gfx1100"}

    applied = configure_hip_process_environment(detected_arches=[], env=env)

    assert applied == {"HSA_SCRATCH_SINGLE_LIMIT": "16777216"}


def test_rocm_host_reclaim_policy_is_off_by_default() -> None:
    env: dict[str, str] = {}

    applied = configure_hip_process_environment(detected_arches=["gfx1151"], env=env)

    assert applied == {"GPU_MAX_HW_QUEUES": "2"}
    assert "HSA_USERPTR_FOR_PAGED_MEM" not in env
    assert "GPU_PINNED_MIN_XFER_SIZE" not in env


def test_rocm_host_reclaim_policy_applies_paged_userptr_off() -> None:
    env = {"HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "paged_userptr_off"}

    applied = configure_hip_process_environment(detected_arches=["gfx1151"], env=env)

    assert applied == {"GPU_MAX_HW_QUEUES": "2", "HSA_USERPTR_FOR_PAGED_MEM": "0"}
    assert env["HSA_USERPTR_FOR_PAGED_MEM"] == "0"


def test_rocm_host_reclaim_policy_applies_pinned_min_xfer_on_gfx1100() -> None:
    env = {"HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "pinned_min_xfer_1m"}

    applied = configure_hip_process_environment(detected_arches=["gfx1100"], env=env)

    assert applied == {
        "HSA_SCRATCH_SINGLE_LIMIT": "16777216",
        "GPU_PINNED_MIN_XFER_SIZE": "1048576",
    }
    assert env["GPU_PINNED_MIN_XFER_SIZE"] == "1048576"


def test_rocm_host_reclaim_policy_preserves_explicit_rocm_override() -> None:
    env = {
        "HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "paged_userptr_off",
        "HSA_USERPTR_FOR_PAGED_MEM": "1",
    }

    applied = configure_hip_process_environment(detected_arches=["gfx1151"], env=env)

    assert applied == {"GPU_MAX_HW_QUEUES": "2"}
    assert env["HSA_USERPTR_FOR_PAGED_MEM"] == "1"


def test_rocm_host_reclaim_policy_preserves_explicit_pinned_override() -> None:
    env = {
        "HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "pinned_min_xfer_1m",
        "GPU_PINNED_MIN_XFER_SIZE": "2097152",
    }

    applied = configure_hip_process_environment(detected_arches=["gfx1100"], env=env)

    assert applied == {"HSA_SCRATCH_SINGLE_LIMIT": "16777216"}
    assert env["GPU_PINNED_MIN_XFER_SIZE"] == "2097152"


def test_rocm_host_reclaim_policy_applies_on_mixed_recognized_arches() -> None:
    env = {"HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "paged_userptr_off"}

    applied = configure_hip_process_environment(
        detected_arches=["gfx1151", "gfx1100"],
        env=env,
    )

    assert applied == {"HSA_USERPTR_FOR_PAGED_MEM": "0"}
    assert "GPU_MAX_HW_QUEUES" not in env
    assert "HSA_SCRATCH_SINGLE_LIMIT" not in env


def test_rocm_host_reclaim_policy_applies_with_explicit_backend_hint() -> None:
    env = {
        "HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "pinned_min_xfer_1m",
        "HIPENGINE_BACKEND": "hip_gfx1151",
    }

    applied = configure_hip_process_environment(detected_arches=[], env=env)

    assert applied == {
        "GPU_MAX_HW_QUEUES": "2",
        "GPU_PINNED_MIN_XFER_SIZE": "1048576",
    }


def test_rocm_host_reclaim_policy_requires_a_hip_context() -> None:
    env = {"HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "paged_userptr_off"}

    applied = configure_hip_process_environment(detected_arches=[], env=env)

    assert applied == {}
    assert "HSA_USERPTR_FOR_PAGED_MEM" not in env


def test_rocm_host_reclaim_policy_rejects_invalid_value() -> None:
    env = {"HIPENGINE_ROCM_HOST_RECLAIM_POLICY": "both"}

    with pytest.raises(ValueError, match="HIPENGINE_ROCM_HOST_RECLAIM_POLICY must be one of"):
        configure_hip_process_environment(detected_arches=["gfx1151"], env=env)


def test_gfx1151_backend_does_not_alias_unvalidated_native_spec_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hipengine.kernels.hip_gfx1151 as backend

    source_keys = (
        KernelKey(
            "hip_gfx1100",
            "speculative_cycle",
            "w4_gguf",
            "native_v1_b2_target_graph",
        ),
        KernelKey(
            "hip_gfx1100",
            "speculative_cycle",
            "w4_gguf",
            "native_v1_b2_proposal_graph",
        ),
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_gemv_decode_tile4_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_gemv_decode_k1024_wave4_signbit_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_resident_rowbatch8_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_iq4_xs",
            "selected_grouped_prefill_compact_k1024_wave32_bf16_bf16_out",
        ),
        *(
            KernelKey(
                "hip_gfx1100",
                "moe_linear",
                "gguf_iq3_xxs",
                "selected_grouped_prefill_compact_k1024_active_expert_p"
                f"{partition}_resident_rowbatch8_bf16_bf16_out",
            )
            for partition in (64,)
        ),
        KernelKey(
            "hip_gfx1100",
            "laguna_router_topk",
            "f32",
            "bf16_hidden_correction_bias_persistent_wave_top10",
        ),
    )
    registered: list[KernelKey] = []
    monkeypatch.setattr(backend, "import_module", lambda _name: None)
    monkeypatch.setattr(backend, "registered_keys", lambda: source_keys)
    monkeypatch.setattr(backend, "is_registered", lambda _key: False)
    monkeypatch.setattr(backend, "resolve", lambda **_kwargs: object())
    monkeypatch.setattr(
        backend,
        "register",
        lambda key, _kernel, *, replace=False: registered.append(key),
    )

    backend.register_gfx1151_kernels()

    registered = [key for key in registered if key.variant != backend.TILE256_VARIANT]
    assert registered == [
        KernelKey("hip_gfx1151", "full_attn_prefill", "w4_paro", "flash_bf16_token_major"),
        KernelKey("hip_gfx1151", "gdn_prefill_recurrent", "w4_paro", "fp16_rowsplit_segments"),
        KernelKey("hip_gfx1151", "router_logits", "f32", "f32_hidden_k2048_e256_vector_dpp_exact"),
        KernelKey("hip_gfx1151", "qsa_dense_prefill", "bf16_kv", "h256_head_pair_initial_spans_exact"),
        KernelKey("hip_gfx1151", "linear_pair", "f32", "gdn_coeff_pair_k2048_n32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q5_k", "wmma128_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q6_k", "wmma_m256_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0_t16_v1", "t16_wmma_m256_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "inkling2_router", "f32", "top8_128"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "group5_pack8_f32_f32_out"),
        KernelKey("hip_gfx1151", "dense_gemv", "bf16", "k2048_rowtile8_f32_hidden_f32_out"),
        KernelKey("hip_gfx1151", "dense_gemv", "bf16", "k2048_rowtile8_col2_f32_hidden_f32_out"),
        KernelKey("hip_gfx1151", "elementwise", "fp32", "mul"),
        KernelKey("hip_gfx1151", "linear", "gguf_q6_k", "vocab_pack8_k2048_pair_dpp_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "head_pairrows_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "head_fourrows_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "pack8_gemv_fixed_dpp_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0",
                  "coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0",
                  "coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0",
                  "coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "coltile8_rowbatch8_dpp_block_stage4_f32_f32_out"),
        KernelKey("hip_gfx1151", "gr_decode", "gguf_q8_0", "gr_down_k256_col2_dpp_decode"),
        KernelKey("hip_gfx1151", "gr_decode", "gguf_q8_0", "gr_up_mean_k256_dpp_decode"),
        KernelKey("hip_gfx1151", "gr_decode", "gguf_q8_0", "gr_down_inject_wmma_small_m"),
        KernelKey("hip_gfx1151", "gr_decode", "gguf_q8_0", "gr_up_mean_wmma_small_m"),
        KernelKey("hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
                  "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32_exact"),
        *(KernelKey("hip_gfx1151", "linear", quant, f"selected_grouped_k512_{tile}_gemv_bf16_bf16_out")
          for quant in ("gguf_q5_k", "gguf_q6_k") for tile in ("col4", "col4_dpp")),
        KernelKey("hip_gfx1151", "linear", "gguf_q5_k", "selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q6_k", "selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q6_k", "selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out"),
        *(KernelKey("hip_gfx1151", "linear", quant, "selected_k512_block_t32_decode_bf16_bf16_out")
          for quant in ("gguf_q5_k", "gguf_q6_k")),
        *(KernelKey("hip_gfx1151", "linear", quant, "selected_batch_pack8_bf16_bf16_out")
          for quant in ("gguf_q5_k", "gguf_q6_k")),
        KernelKey("hip_gfx1151", "linear", "gguf_q5_k", "selected_k2048_dpp_decode_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q5_k", "selected_k2048_block_t32_decode_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k",
                  "selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out"),
        KernelKey("hip_gfx1151", "moe_linear", "gguf_q4_k", "selected_dual_wmma_iu8_risk_token_packed_bf16"),
        KernelKey("hip_gfx1151", "moe_linear", "gguf_q4_k", "selected_dual_sparse_exact_repair_k2048_wave32_bf16"),
        KernelKey("hip_gfx1151", "moe_linear", "gguf_q5_k", "selected_dual_wmma_iu8_risk_token_packed_bf16"),
        KernelKey("hip_gfx1151", "moe_linear", "gguf_q5_k", "selected_dual_sparse_exact_repair_k2048_dpp_bf16"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "selected_wavecol_pairrows_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "selected_wavecol_aligned_gemv_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "selected_wavecol_uniform_gemv_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "selected_wavecol_uniform_fixed_gemv_f32_f32_out"),
        KernelKey("hip_gfx1151", "moe_weighted_sum", "fp32", "ordered"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "grouped_i8_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "grouped_superblock_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "moe_gate_up", "gguf_q4_k", "grouped_superblock_swiglu_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "single_part_superblock_f32"),
        KernelKey("hip_gfx1151", "moe_gate_up", "gguf_q4_k", "single_part_swiglu_f32"),
        *(KernelKey("hip_gfx1151", "linear", quant, variant)
          for quant in ("gguf_u27_1", "gguf_t3_2", "gguf_u9_2")
          for variant in ("selected_gemv_i8_f32", "dense_rows_i8_f32", "dense_i8_wmma_prefill_f32",
                          "grouped_i8_wmma_prefill_f32", "expand_bf16_panel")),
        KernelKey("hip_gfx1151", "linear", "int4_g128", "selected_gemv_f32_f32_out"),
        KernelKey("hip_gfx1151", "linear", "int4_g128", "selected_dot4_decode_f32"),
        KernelKey("hip_gfx1151", "linear", "int4_g128", "selected_dot4_shared_rows_f32"),
        KernelKey("hip_gfx1151", "linear", "int4_g128", "grouped_fp16_wmma_prefill_f32"),
        KernelKey("hip_gfx1151", "moe_gate_up", "int4_g128", "grouped_fp16_wmma_swiglu_f32"),
        KernelKey("hip_gfx1151", "attention_score", "fp32", "strided_fp32"),
        KernelKey("hip_gfx1151", "attention_score", "fp32", "strided_fp16_acc32"),
        KernelKey("hip_gfx1151", "attention_score", "fp32", "wmma_score_fp16_acc32"),
        KernelKey("hip_gfx1151", "attention_value", "fp32", "full_strided_solution"),
        KernelKey("hip_gfx1151", "attention_value", "fp32", "wmma_fp16_acc32"),
        KernelKey("hip_gfx1151", "attention_prefill", "fp32", "shared_history_fused_fp16_acc32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "panel_fp16_wmma_prefill_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "grouped_i8_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "selected_dot4_decode_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "dense_panel_dot4_group16_decode_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "dense_panel_dot4_rows_decode_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "head_panel_dot4_rows_decode_f32"),
        KernelKey("hip_gfx1151", "linear", "bf16", "dense_shared_rows_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "dense_panel_single_i8_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "dense_panel_i8_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "head_panel_i8_wmma_prefill_f32_f32"),
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "head_panel_single_i8_wmma_prefill_f32_f32"),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q8_0",
            "staged_f32_bm128_bn64_bk32",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q8_0",
            "selected_grouped_blockscale_prefill_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q8_0",
            "selected_grouped_blockscale_guarded_prefill_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q4_k",
            "selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q5_1",
            "selected_weighted_sum_warp256_fast_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
            "qwen4exp_sigmoid_prescale_prefill",
        ),
        KernelKey(
            "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
            "qwen4exp_gdn_rowsplit_prefill",
        ),
        KernelKey(
            "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
            "qwen4exp_gdn_rowsplit_decode",
        ),
        KernelKey("hip_gfx1151", "qsa_sparse_attention", "bf16_kv", "strict_h256_head_quad_single_exp_rows_spans"),
        KernelKey("hip_gfx1151", "qsa_sparse_attention", "bf16_kv", "strict_h256_ordered_c1_device_count_spans"),
        KernelKey("hip_gfx1151", "qsa_sparse_attention", "bf16_kv", "strict_h256_ordered_dense_c1_live_count_spans"),
        KernelKey("hip_gfx1151", "qsa_sparse_attention", "bf16_kv", "strict_ordered_three_pass_rows_spans"),
        KernelKey("hip_gfx1151", "qsa_sparse_attention", "bf16_kv", "split_sparse_h256_fp32_rows"),
        KernelKey(
            "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
            "qwen4exp_gdn_tiled16_dpp_prefill",
        ),
        KernelKey(
            "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
            "qwen4exp_gdn_tiled16_multi_prefill",
        ),
        KernelKey(
            "hip_gfx1151", "gr_grouped_rmsnorm", "bf16_f32",
            "f32_f16_publish",
        ),
        KernelKey(
            "hip_gfx1151", "paged_attn_decode", "w4_paro",
            "bf16_context_batch_threads1024_spans",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_q8_1_planar_integer_mmq64x64_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q4_k_t16_v1",
            "t16_wmma_prefill_single_wave_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q4_k_t16_v1",
            "t16_wmma_prefill_smallm_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q4_k_t16_v1",
            "t16_wmma_prefill_shared_b_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q4_k_t16_v1",
            "t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out",
        ),
        KernelKey("hip_gfx1151", "linear", "gguf_q4_k", "pack8_t128_bf16_bf16_out"),
        KernelKey(
            "hip_gfx1151", "linear_pair", "gguf_q4_k",
            "pack8_dual_decode_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear_pair_silu", "gguf_q4_k",
            "pack8_dual_decode_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear_pair_silu", "gguf_q4_k",
            "pack8_dual_decode_t128_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear_pair_silu", "gguf_q4_k",
            "t16_sidecar_dual_decode_bf16_bf16_out",
        ),
        KernelKey(
            "hip_gfx1151", "linear_pair_silu", "gguf_q4_k",
            "t16_dual_interleaved_sidecar_decode_bf16_bf16_out",
        ),
    ]


def test_gfx1151_backend_admits_no_source_f16_prefill() -> None:
    """The route made 512-row 27B prefill calls three times slower here."""

    for capability in (
        "GGUF_DENSE_T16_F16_ROCBLAS_PREFILL_POLICIES",
        "GGUF_Q4_T16_F16_ROCBLAS_PREFILL_POLICIES",
        "GGUF_Q5_T16_F16_ROCBLAS_PREFILL_POLICIES",
        "GGUF_Q6_T16_F16_ROCBLAS_PREFILL_POLICIES",
        "GGUF_T16_F16_ROCBLAS_VARIANT_POLICIES",
    ):
        assert backend_package_capability("hip_gfx1151", capability, {}) == {}


def test_gfx1151_whole_prompt_row_cap_covers_only_the_dense_geometry() -> None:
    # The 35B MoE prefills these prompts faster in one call.
    assert _capability("GGUF_WHOLE_PROMPT_PREFILL_MAX_ROWS") == {
        QWEN35_DENSE_H5120_GEOMETRY: 1_024,
    }


def test_gfx1151_backend_admits_dense_q6_qmicro_planar_exact_routes() -> None:
    register_gguf_q6_k_t16_gemv_kernels(replace=True)
    register_gguf_k_t16_selected_prefill_kernels(replace=True)
    register_gfx1151_kernels(replace=True)

    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q6_T16_QMICRO_PLANAR",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q6_T16_QMICRO_PLANAR_EXCLUDED_SLOTS",
        (),
    ) == ("attn_qkv",)
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED3R1_SHAPES") == frozenset(
        {(5_120, 10_240), (2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED4_MIN_ROWS") == 96
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED4_SHAPES") == frozenset(
        {(5_120, 10_240), (2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MIN_ROWS") == 65
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MAX_ROWS") == 96
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_SHAPES") == frozenset(
        {(2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM4X4_MAX_ROWS") == 64
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM4X4_SHAPES") == frozenset(
        {(5_120, 10_240), (2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_MIN_ROWS") == 97
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_MAX_ROWS") == 128
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_SHAPES") == frozenset(
        {(5_120, 10_240), (2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_MIN_ROWS") == 257
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_MAX_ROWS") == 384
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_SHAPES") == frozenset(
        {(5_120, 10_240)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_MIN_ROWS") == 193
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_MAX_ROWS") == 256
    assert _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_SHAPES") == frozenset(
        {(2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED8R2O4_MIN_ROWS") == 129
    assert _capability("GGUF_Q6_STANDARD_PREFILL_SHARED8R2O4_SHAPES") == frozenset(
        {(5_120, 10_240), (2_048, 8_192)}
    )
    assert _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_MIN_ROWS") == 256
    assert (
        _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_SHAPES")
        == _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q6_k_t16_v1",
            variant="t16_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q6_k_t16_qmicro_planar_v1",
            variant="t16_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    )
    for layer, variant in (
        ("linear", "t16_gemv_decode_bf16_bf16_out"),
        ("linear", "t16_gemv_decode_bf16_f32_out"),
        ("linear", "t16_gemv_rowtile_bf16_bf16_out"),
        ("linear", "t16_gemv_rowtile_col8_bf16_bf16_out"),
        ("linear", "t16_gemv_rowtile_bf16_f32_out"),
        ("linear", "t16_wmma_prefill_bf16_bf16_out"),
        ("linear+argmax", "t16_gemv_decode_bf16_f32_top1_stage1"),
        ("linear+argmax", "proposal_top1_exact_bf16"),
    ):
        assert is_registered(
            KernelKey(
                "hip_gfx1151",
                layer,
                "gguf_q6_k_t16_qmicro_planar_v1",
                variant,
            )
        )


def test_gfx1151_target_verifier_admits_scoped_rowtile_rows_and_shapes() -> None:
    assert _capability("GGUF_T16_TARGET_VERIFIER_ROWTILE_CHUNK_ROWS_BY_QUANT") == {
        "gguf_q5_k_t16_v1": frozenset(range(9, 16)),
        "gguf_q6_k_t16_v1": frozenset(range(9, 17)),
        "gguf_q6_k_t16_qmicro_planar_v1": frozenset(range(9, 17)),
    }
    assert _capability("GGUF_T16_TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_ROWS") == frozenset(range(2, 9))
    assert _capability("GGUF_T16_TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_SHAPES") == frozenset(
        {
            (5_120, 6_144),
            (5_120, 10_240),
            (5_120, 12_288),
            (5_120, 17_408),
            (6_144, 5_120),
            (17_408, 5_120),
        }
    )
    assert _capability("GGUF_T16_TARGET_VERIFIER_ROWTILE_SHAPES_BY_QUANT") == {
        "gguf_q5_k_t16_v1": frozenset({(6_144, 5_120)}),
        "gguf_q6_k_t16_v1": frozenset({(5_120, 10_240)}),
        "gguf_q6_k_t16_qmicro_planar_v1": frozenset(
            {(5_120, 1_024), (17_408, 5_120)}
        ),
    }
    assert _capability("GGUF_T16_TARGET_VERIFIER_TRUE_ROWTILE_VARIANTS")[
        ("gguf_q5_k_t16_v1", 16, 6_144, 5_120)
    ] == "t16_gemv_rowtile16_col8_bf16_bf16_out"
    assert _capability("GGUF_T16_NATIVE_ROWTILE_MAX_ROWS_BY_QUANT")["gguf_q6_k_t16_v1"] == 8
    assert (
        _capability("GGUF_T16_NATIVE_ROWTILE_MAX_ROWS_BY_QUANT")[
            "gguf_q6_k_t16_qmicro_planar_v1"
        ]
        == 8
    )


def test_gfx1151_q5_standard_prefill_shared8r3_is_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def retained(*args, **kwargs):
        calls.append(("retained", args, kwargs))

    def shared8r3(*args, **kwargs):
        calls.append(("shared8r3", args, kwargs))

    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_t16_wmma_prefill_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_t16_wmma_prefill_shared8r3_bf16_bf16_out",
        shared8r3,
    )
    fn = gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    fn(1, 2, 3, 288, 6_144, 5_120, stream=7)
    fn(1, 2, 3, 65, 6_144, 5_120, stream=13)
    fn(1, 2, 3, 96, 6_144, 5_120, stream=14)
    fn(1, 2, 3, 97, 6_144, 5_120, stream=15)
    fn(1, 2, 3, 256, 6_144, 5_120, stream=8)
    fn(1, 2, 3, 385, 6_144, 5_120, stream=9)
    fn(1, 2, 3, 1_024, 6_144, 5_120, stream=11)
    fn(1, 2, 3, 1_025, 6_144, 5_120, stream=12)
    fn(1, 2, 3, 288, 5_120, 10_240, stream=10)

    assert calls == [
        ("shared8r3", (1, 2, 3, 288, 6_144, 5_120), {"stream": 7}),
        ("retained", (1, 2, 3, 65, 6_144, 5_120), {"stream": 13}),
        ("retained", (1, 2, 3, 96, 6_144, 5_120), {"stream": 14}),
        ("retained", (1, 2, 3, 97, 6_144, 5_120), {"stream": 15}),
        ("shared8r3", (1, 2, 3, 256, 6_144, 5_120), {"stream": 8}),
        ("retained", (1, 2, 3, 385, 6_144, 5_120), {"stream": 9}),
        ("retained", (1, 2, 3, 1_024, 6_144, 5_120), {"stream": 11}),
        ("retained", (1, 2, 3, 1_025, 6_144, 5_120), {"stream": 12}),
        ("retained", (1, 2, 3, 288, 5_120, 10_240), {"stream": 10}),
    ]


@pytest.mark.parametrize(
    ("rows", "shape", "expected"),
    [
        (239, (17_408, 5_120), "shared8r1_pair_"),
        (240, (17_408, 5_120), "shared8r1_pair_"),
        (247, (5_120, 1_024), "shared8r1_pair_"),
        (255, (5_120, 6_144), "shared8r1_pair_"),
        (256, (5_120, 1_024), "shared8r1_pair_"),
        (256, (5_120, 6_144), "shared8r1_pair_"),
        (256, (5_120, 10_240), "shared8r1_pair_"),
        (256, (5_120, 12_288), "shared8r1_pair_"),
        (256, (5_120, 17_408), "shared8r1_pair_"),
        (256, (6_144, 5_120), "shared8r1_pair_"),
        (256, (17_408, 5_120), "shared8r1_pair_"),
        (257, (5_120, 10_240), "shared8r3_"),
        (263, (5_120, 12_288), "shared8r3_"),
        (272, (5_120, 17_408), "shared8r3_"),
        (273, (5_120, 17_408), ""),
        (351, (6_144, 5_120), "shared8r3_"),
        (256, (5_120, 4_096), ""),
    ],
)
def test_gfx1151_q5_f16_prefill_shared_weight_band(monkeypatch, rows, shape, expected):
    # The 256-tile owner has its own routing test; pin the ladder below it.
    monkeypatch.setattr(gfx1151_backend, "_tile256_owner", lambda *_args: None)
    calls = []
    for suffix in ("", "shared8r3_", "shared8r3_pair_", "shared8r1_pair_", "lowvgpr48_"):
        def launch(*args, stream, selected=suffix):
            calls.append((selected, args, stream))

        name = f"gguf_q5_k_t16_wmma_prefill_{suffix}fp16_in_bf16_out"
        monkeypatch.setattr(gfx1151_backend, name, launch)
        if suffix.strip("_") in gfx1151_backend._Q5_F16_OWNERS:
            monkeypatch.setitem(gfx1151_backend._Q5_F16_OWNERS, suffix.strip("_"), launch)
    args = (1, 2, 3, rows, *shape)
    gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out(*args, stream=7)
    assert calls == [(expected, args, 7)]


@pytest.mark.parametrize(
    ("rows", "shape", "expected"),
    [
        # One-row-tile pair from the 17-row floor on the 1,024-output shape.
        (17, (5_120, 1_024), "shared8r1_pair_"),
        (128, (5_120, 1_024), "shared8r1_pair_"),
        (255, (5_120, 1_024), "shared8r1_pair_"),
        # One-row-tile pair from 45 or 53 rows on the six large shapes.
        (45, (5_120, 17_408), "shared8r1_pair_"),
        (188, (5_120, 17_408), "shared8r1_pair_"),
        (53, (5_120, 6_144), "shared8r1_pair_"),
        (136, (5_120, 6_144), "shared8r1_pair_"),
        (53, (5_120, 10_240), "shared8r1_pair_"),
        (53, (5_120, 12_288), "shared8r1_pair_"),
        (53, (17_408, 5_120), "shared8r1_pair_"),
        (188, (17_408, 5_120), "shared8r1_pair_"),
        (53, (6_144, 5_120), "shared8r1_pair_"),
        (188, (6_144, 5_120), "shared8r1_pair_"),
        # 48-VGPR owner below the pair band on the two feed-forward shapes.
        (37, (5_120, 17_408), "lowvgpr48_"),
        (44, (5_120, 17_408), "lowvgpr48_"),
        (37, (17_408, 5_120), "lowvgpr48_"),
        (52, (17_408, 5_120), "lowvgpr48_"),
        # Outside the measured bands the ladder keeps its owner.
        (16, (5_120, 1_024), ""),
        (36, (5_120, 17_408), ""),
        (45, (5_120, 6_144), "lowvgpr48_"),
        (52, (6_144, 5_120), "lowvgpr_"),
        (256, (5_120, 17_408), "shared8r1_pair_"),
        (257, (5_120, 10_240), "shared8r3_"),
        (256, (5_120, 4_096), ""),
    ],
)
def test_gfx1151_q5_f16_prefill_measured_owner_bands(monkeypatch, rows, shape, expected):
    """Shapes with a measured faster owner take it inside the measured band.

    Below 240 rows the Q5 ladder reaches only the plain owner; the
    one-row-tile pair is bit-identical to it and 10-55% faster from 45 or 53
    rows, and 0.18-0.61x on the 1,024-output shape. At 256 rows and outside
    the bands the ladder's owner is unchanged.
    """

    # The 256-tile owner has its own routing test; pin the ladder below it.
    monkeypatch.setattr(gfx1151_backend, "_tile256_owner", lambda *_args: None)
    calls = []

    def recorder(selected):
        return lambda *args, **kwargs: calls.append((selected, args, kwargs))

    owners = {}
    for name in dir(gfx1151_backend):
        if (
            name.startswith("gguf_q5_k_t16_wmma_prefill_")
            and name.endswith("fp16_in_bf16_out")
            and name != "gguf_q5_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out"
        ):
            monkeypatch.setattr(gfx1151_backend, name, recorder(name))
            owners[name[len("gguf_q5_k_t16_wmma_prefill_"): -len("_fp16_in_bf16_out")]] = name
    for owner, name in owners.items():
        if owner in gfx1151_backend._Q5_F16_OWNERS:
            monkeypatch.setitem(gfx1151_backend._Q5_F16_OWNERS, owner, recorder(name))
    suffix = f"gguf_q5_k_t16_wmma_prefill_{expected}fp16_in_bf16_out"
    args = (1, 2, 3, rows, *shape)
    gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out(*args)
    assert calls == [(suffix, args, {})]


def test_gfx1151_q6_shared3r1_is_scoped_to_rows33_48(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def retained(*args, **kwargs):
        calls.append(("retained", args, kwargs))

    def shared3r1(*args, **kwargs):
        calls.append(("shared3r1", args, kwargs))

    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared_loom4x4_bf16_bf16_out",
        shared3r1,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared3r1_bf16_bf16_out",
        shared3r1,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out",
        retained,
    )
    standard = gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    planar = gfx1151_backend.gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    standard(1, 2, 3, 35, 5_120, 10_240, stream=7)
    standard(1, 2, 3, 32, 5_120, 10_240, stream=8)
    standard(1, 2, 3, 10, 5_120, 10_240, stream=12)
    planar(1, 2, 3, 48, 17_408, 5_120, stream=9)
    planar(1, 2, 3, 49, 17_408, 5_120, stream=10)
    planar(1, 2, 3, 35, 5_120, 1_024, stream=11)

    assert calls == [
        ("shared3r1", (1, 2, 3, 35, 5_120, 10_240), {"stream": 7}),
        ("shared3r1", (1, 2, 3, 32, 5_120, 10_240), {"stream": 8}),
        ("retained", (1, 2, 3, 10, 5_120, 10_240), {"stream": 12}),
        ("shared3r1", (1, 2, 3, 48, 17_408, 5_120), {"stream": 9}),
        ("retained", (1, 2, 3, 49, 17_408, 5_120), {"stream": 10}),
        ("shared3r1", (1, 2, 3, 35, 5_120, 1_024), {"stream": 11}),
    ]


def test_gfx1151_q6_planar_shared4r6_routes_high_rows_by_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared4r6"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared4r4"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_gfx1100_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared4_gfx1100"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("fallback"),
    )
    fn = gfx1151_backend.gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    fn(1, 2, 3, 1_024, 17_408, 5_120)
    fn(1, 2, 3, 536, 5_120, 1_024)
    fn(1, 2, 3, 1_024, 5_120, 1_024)
    fn(1, 2, 3, 4_096, 17_408, 5_120)
    fn(1, 2, 3, 4_096, 5_120, 1_024)
    assert calls == [
        "shared4r4",
        "shared4r6",
        "fallback",
        "shared4_gfx1100",
        "fallback",
    ]


def test_gfx1151_q6_standard_prefill_schedule_bands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def retained(*args, **kwargs):
        calls.append(("retained", args, kwargs))

    def shared6r1(*args, **kwargs):
        calls.append(("shared6r1", args, kwargs))

    def shared8r2o4(*args, **kwargs):
        calls.append(("shared8r2o4", args, kwargs))

    def loom4x4(*args, **kwargs):
        calls.append(("loom4x4", args, kwargs))

    def loom8x2(*args, **kwargs):
        calls.append(("loom8x2", args, kwargs))

    def loom16x2(*args, **kwargs):
        calls.append(("loom16x2", args, kwargs))

    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared6r1_bf16_bf16_out",
        shared6r1,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared8r2o4_bf16_bf16_out",
        shared8r2o4,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared_loom4x4_bf16_bf16_out",
        loom4x4,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared_loom8x2_bf16_bf16_out",
        loom8x2,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_wmma_prefill_shared_loom16x2_bf16_bf16_out",
        loom16x2,
    )
    fn = gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    cases = [
        (16, 5_120, 10_240, "retained"),
        (17, 5_120, 10_240, "loom4x4"),
        (64, 5_120, 10_240, "loom4x4"),
        (65, 5_120, 10_240, "shared6r1"),
        (96, 5_120, 10_240, "shared6r1"),
        (97, 5_120, 10_240, "loom8x2"),
        (128, 5_120, 10_240, "loom8x2"),
        (129, 5_120, 10_240, "shared8r2o4"),
        (256, 5_120, 10_240, "shared8r2o4"),
        (257, 5_120, 10_240, "loom8x2"),
        (384, 5_120, 10_240, "loom8x2"),
        (385, 5_120, 10_240, "shared8r2o4"),
        (1_024, 5_120, 10_240, "shared8r2o4"),
        (16, 2_048, 8_192, "retained"),
        (17, 2_048, 8_192, "loom4x4"),
        (64, 2_048, 8_192, "loom4x4"),
        (65, 2_048, 8_192, "shared6r1"),
        (96, 2_048, 8_192, "shared6r1"),
        (97, 2_048, 8_192, "loom8x2"),
        (128, 2_048, 8_192, "loom8x2"),
        (129, 2_048, 8_192, "shared6r1"),
        (192, 2_048, 8_192, "shared6r1"),
        (193, 2_048, 8_192, "loom16x2"),
        (256, 2_048, 8_192, "loom16x2"),
        (257, 2_048, 8_192, "shared6r1"),
        (384, 2_048, 8_192, "shared6r1"),
        (385, 2_048, 8_192, "shared8r2o4"),
        (512, 2_048, 8_192, "shared8r2o4"),
        (1_024, 2_048, 8_192, "shared8r2o4"),
        (1_024, 5_120, 5_120, "retained"),
    ]
    for index, (rows, in_features, out_features, _) in enumerate(cases):
        fn(
            1,
            2,
            3,
            rows,
            in_features,
            out_features,
            stream=index,
        )
    assert calls == [
        (expected, (1, 2, 3, rows, in_features, out_features), {"stream": index})
        for index, (rows, in_features, out_features, expected) in enumerate(cases)
    ]


def test_gfx1151_q6_planar_prefill_shared4_covers_physical_shapes_from_row256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def retained(*args, **kwargs):
        calls.append(("retained", args, kwargs))

    def shared4(*args, **kwargs):
        calls.append(("shared4", args, kwargs))

    def shared4r3(*args, **kwargs):
        calls.append(("shared4r3", args, kwargs))

    def shared4r4(*args, **kwargs):
        calls.append(("shared4r4", args, kwargs))

    def shared4r6(*args, **kwargs):
        calls.append(("shared4r6", args, kwargs))

    def shared4r9(*args, **kwargs):
        calls.append(("shared4r9", args, kwargs))

    def shared4_gfx1100(*args, **kwargs):
        calls.append(("shared4_gfx1100", args, kwargs))

    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_gfx1100_bf16_bf16_out",
        shared4_gfx1100,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out",
        retained,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out",
        shared4,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out",
        shared4r3,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out",
        shared4r4,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out",
        shared4r6,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r9_bf16_bf16_out",
        shared4r9,
    )
    fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    fn(1, 2, 3, 512, 17_408, 5_120, stream=7)
    fn(1, 2, 3, 256, 17_408, 5_120, stream=8)
    fn(1, 2, 3, 256, 5_120, 1_024, stream=13)
    fn(1, 2, 3, 256, 5_120, 6_144, stream=9)
    fn(1, 2, 3, 255, 5_120, 6_144, stream=10)
    fn(1, 2, 3, 200, 5_120, 17_408, stream=15)
    fn(1, 2, 3, 192, 6_144, 5_120, stream=16)
    fn(1, 2, 3, 257, 6_144, 5_120, stream=17)
    fn(1, 2, 3, 1_024, 5_120, 1_024, stream=11)
    fn(1, 2, 3, 512, 5_120, 248_320, stream=12)
    fn(1, 2, 3, 4_096, 17_408, 5_120, stream=14)

    assert calls == [
        ("shared4r4", (1, 2, 3, 512, 17_408, 5_120), {"stream": 7}),
        ("shared4r4", (1, 2, 3, 256, 17_408, 5_120), {"stream": 8}),
        ("shared4r3", (1, 2, 3, 256, 5_120, 1_024), {"stream": 13}),
        ("shared4", (1, 2, 3, 256, 5_120, 6_144), {"stream": 9}),
        ("retained", (1, 2, 3, 255, 5_120, 6_144), {"stream": 10}),
        # Serving-row bands: shared4r3 through 192 rows, shared4r4 to 256.
        ("shared4r4", (1, 2, 3, 200, 5_120, 17_408), {"stream": 15}),
        ("shared4r3", (1, 2, 3, 192, 6_144, 5_120), {"stream": 16}),
        ("shared4", (1, 2, 3, 257, 6_144, 5_120), {"stream": 17}),
        ("retained", (1, 2, 3, 1_024, 5_120, 1_024), {"stream": 11}),
        ("retained", (1, 2, 3, 512, 5_120, 248_320), {"stream": 12}),
        ("shared4_gfx1100", (1, 2, 3, 4_096, 17_408, 5_120), {"stream": 14}),
    ]


def test_gfx1151_q6_planar_prefill_lowvgpr_bands_route_by_rows_and_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    for name, tag in (
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out",
            "plain",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out",
            "lowvgpr",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out",
            "lowvgpr48",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out",
            "shared4",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out",
            "shared4r3",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out",
            "shared4r4",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out",
            "shared4r6",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r9_bf16_bf16_out",
            "shared4r9",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared3r1_bf16_bf16_out",
            "shared3r1",
        ),
    ):
        monkeypatch.setattr(
            gfx1151_backend,
            name,
            (lambda tag: lambda *a, **k: calls.append(tag))(tag),
        )

    fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    shapes = sorted(_capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES"))
    for rows in (17, 32):
        for in_f, out_f in shapes:
            fn(1, 2, 3, rows, in_f, out_f)
    for rows in (33, 48):
        fn(1, 2, 3, rows, 5_120, 17_408)
    others = [s for s in shapes if s != (5_120, 17_408)]
    # (17_408, 5_120) is a retained shared3r1 shape at rows 33-48; every
    # other low-M shape stays on the low-VGPR band there.
    def _rows33_48_tag(shape: tuple[int, int]) -> str:
        return "shared3r1" if shape == (17_408, 5_120) else "lowvgpr"

    for rows in (33, 48):
        for in_f, out_f in others:
            fn(1, 2, 3, rows, in_f, out_f)
    for rows in (49, 64):
        for in_f, out_f in shapes:
            fn(1, 2, 3, rows, in_f, out_f)
    lowvgpr80_shapes = _capability("GGUF_Q6_PLANAR_LOWVGPR80_SHAPES")
    for rows in (65, 80):
        for in_f, out_f in sorted(lowvgpr80_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
        for in_f, out_f in sorted(set(shapes) - lowvgpr80_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
    for rows, in_f, out_f in (
        (16, 5_120, 6_144),
        (145, 6_144, 5_120),
        (45, 5_120, 1_024),
        (512, 17_408, 5_120),
    ):
        fn(1, 2, 3, rows, in_f, out_f)

    expected = (
        ["lowvgpr"] * (2 * len(shapes))
        + ["lowvgpr48"] * 2
        + [_rows33_48_tag(s) for s in others] * 2
        + ["lowvgpr"] * (2 * len(shapes))
    )
    for _ in (65, 80):
        expected += ["lowvgpr"] * len(lowvgpr80_shapes)
        expected += ["lowvgpr48"] * len(set(shapes) - lowvgpr80_shapes)
    # rows145 (6_144, 5_120) opens the serving band on shared4r3, rows45
    # (5_120, 1_024) is the other retained shared3r1 shape and rows512
    # (17_408, 5_120) is the retained shared4r4 band; all must stay stubbed.
    expected += ["plain", "shared4r3", "shared3r1", "shared4r4"]
    assert calls == expected


def test_gfx1151_q5_prefill_lowvgpr_bands_and_registry_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The measured owners have a routing test of their own; this one covers the ladder below them.
    monkeypatch.setattr(
        gfx1151_backend, "GGUF_Q5_T16_BF16_MEASURED_OWNERS", frozenset(), raising=False)
    calls: list[str] = []
    for name, tag in (
        ("gguf_q5_k_t16_wmma_prefill_bf16_bf16_out", "plain"),
        (
            "gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out",
            "lowvgpr",
        ),
        (
            "gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out",
            "lowvgpr48",
        ),
    ):
        monkeypatch.setattr(
            gfx1151_backend,
            name,
            (lambda tag: lambda *a, **k: calls.append(tag))(tag),
        )

    fn = gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    shapes = sorted(_capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES"))
    for rows in (17, 32):
        for in_f, out_f in shapes:
            fn(1, 2, 3, rows, in_f, out_f)
    for rows in (33, 48):
        fn(1, 2, 3, rows, 17_408, 5_120)
    lowvgpr48_shapes = sorted(
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_SHAPES")
    )
    for rows in (33, 48):
        for in_f, out_f in lowvgpr48_shapes:
            fn(1, 2, 3, rows, in_f, out_f)
    for rows in (33, 48):
        fn(1, 2, 3, rows, 5_120, 17_408)
    lowvgpr64_shapes = _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_SHAPES")
    for rows in (49, 64):
        for in_f, out_f in sorted(lowvgpr64_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
        for in_f, out_f in sorted(set(shapes) - lowvgpr64_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
    lowvgpr80_shapes = _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_SHAPES")
    for rows in (65, 80):
        for in_f, out_f in sorted(lowvgpr80_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
        for in_f, out_f in sorted(set(shapes) - lowvgpr80_shapes):
            fn(1, 2, 3, rows, in_f, out_f)
    for rows, in_f, out_f in (
        (16, 5_120, 6_144),
        (145, 6_144, 5_120),
        (45, 5_120, 1_024),
    ):
        fn(1, 2, 3, rows, in_f, out_f)

    expected = (
        ["lowvgpr"] * (2 * len(shapes))
        + ["lowvgpr"] * 2
        + ["lowvgpr48"] * (2 * len(lowvgpr48_shapes))
        + ["plain"] * 2
    )
    for _ in (49, 64):
        expected += ["lowvgpr"] * len(lowvgpr64_shapes)
        expected += ["plain"] * len(set(shapes) - lowvgpr64_shapes)
    for _ in (65, 80):
        expected += ["lowvgpr"] * len(lowvgpr80_shapes)
        expected += ["lowvgpr48"] * len(set(shapes) - lowvgpr80_shapes)
    expected += ["plain"] * 3
    assert calls == expected

    register_gfx1151_kernels()
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q5_k_t16_v1",
            variant="t16_wmma_prefill_bf16_bf16_out",
        )
        is fn
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="moe_linear",
            quant="gguf_q5_k_t16_v1",
            variant="selected_wmma_prefill_compact_bf16_bf16_out",
        )
        is gguf_q5_k_t16_selected_wmma_prefill_compact_bf16_bf16_out
    )


def test_gfx1151_registers_y1_q4_single_sweep_variant() -> None:
    register_gfx1151_kernels(replace=True)
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q4_k_t16_v1",
            variant="t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out",
        )
        is gfx1151_backend.gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out
    )


def _q4_bf16_owner(monkeypatch, rows, shape):
    """Name of the kernel the BF16 Q4 router launches for one shape and row count."""

    calls = []
    prefix, suffix = "gguf_q4_k_t16_wmma_prefill_", "_bf16_bf16_out"
    for name in dir(gfx1151_backend):
        if name.startswith(prefix) and name.endswith(suffix) and "gfx1151" not in name:
            owner = name[len(prefix):-len(suffix)]
            record = (lambda owner: lambda *a, **k: calls.append(owner))(owner)
            monkeypatch.setattr(gfx1151_backend, name, record)
            if owner in gfx1151_backend._Q4_BF16_OWNERS:
                monkeypatch.setitem(gfx1151_backend._Q4_BF16_OWNERS, owner, record)
    gfx1151_backend.gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out(1, 2, 3, rows, *shape)
    (owner,) = calls
    return owner


@pytest.mark.parametrize(
    ("rows", "shape", "expected"),
    [
        (9, (17_408, 5_120), "shared_b1r1"),
        (16, (6_144, 5_120), "shared_b1r1"),
        (17, (5_120, 6_144), "shared_b2r1"),
        (20, (17_408, 5_120), "shared_b2r1"),
        (32, (17_408, 5_120), "shared_b2r1"),
        (33, (17_408, 5_120), "shared_b_row64"),
        (128, (17_408, 5_120), "shared_b_row64"),
        (24, (6_144, 5_120), "shared_b2r1"),
        (24, (5_120, 6_144), "shared_b2r1"),
        (96, (5_120, 1_024), "shared_b2r1"),
        (97, (5_120, 1_024), "shared_b_row64"),
        (17, (5_120, 10_240), "shared_b2r1"),
        (64, (5_120, 12_288), "shared_b_row64"),
        (64, (5_120, 17_408), "shared_b_row64"),
        # Outside the measured bands the ladder keeps its owner.
        (8, (17_408, 5_120), "shared_b2w2"),
        (129, (17_408, 5_120), "lowvgpr48"),
        (16, (5_120, 10_240), "lowvgpr"),
        (32, (5_120, 17_408), "lowvgpr"),
        (97, (5_120, 10_240), "lowvgpr"),
        (24, (4_096, 4_096), "shared_b"),
    ],
)
def test_gfx1151_q4_bf16_router_takes_the_measured_owner(monkeypatch, rows, shape, expected):
    assert _q4_bf16_owner(monkeypatch, rows, shape) == expected


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(16, "plain"), (17, "shared2r1n1"), (32, "shared2r1n1"), (33, "shared4r1"), (64, "shared4r1"),
     (65, "lowvgpr48")],
)
def test_gfx1151_q5_bf16_router_takes_the_measured_owner(monkeypatch, rows, expected):
    calls = []
    record = lambda owner: lambda *a, **k: calls.append(owner)
    for name in ("", "lowvgpr_", "lowvgpr48_"):
        monkeypatch.setattr(
            gfx1151_backend, f"gguf_q5_k_t16_wmma_prefill_{name}bf16_bf16_out",
            record(name.rstrip("_") or "plain"))
    monkeypatch.setattr(
        gfx1151_backend, "_Q5_BF16_OWNERS", {k: record(k) for k in gfx1151_backend._Q5_BF16_OWNERS})
    gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out(1, 2, 3, rows, 6_144, 5_120)
    assert calls == [expected]


@pytest.mark.parametrize(
    ("table", "owners"),
    [("GGUF_Q4_T16_BF16_MEASURED_OWNERS", "_Q4_BF16_OWNERS"),
     ("GGUF_Q5_T16_BF16_MEASURED_OWNERS", "_Q5_BF16_OWNERS")],
)
def test_gfx1151_bf16_measured_owner_bands_do_not_overlap(table, owners):
    bands: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for in_features, out_features, low, high, owner in _capability(table):
        assert low <= high and owner in getattr(gfx1151_backend, owners)
        bands.setdefault((in_features, out_features), []).append((low, high))
    for shape, rows in bands.items():
        rows.sort()
        assert all(a[1] < b[0] for a, b in zip(rows, rows[1:])), shape


def test_gfx1151_highrow_prefill_bands_route_by_family_and_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    symbols = {
        # Q4 owners
        "gguf_q4_k_t16_wmma_prefill_bf16_bf16_out": "q4_plain",
        "gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out": "q4_lv",
        "gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out": "q4_lv48",
        "gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out": "q4_shared",
        "gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out": "q4_shared2w2",
        "gguf_q4_k_t16_wmma_prefill_shared_b2w4_bf16_bf16_out": "q4_shared2w4",
        "gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out": "q4_shared3w8r3",
        # Q5 owners
        "gguf_q5_k_t16_wmma_prefill_bf16_bf16_out": "q5_plain",
        "gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out": "q5_lv",
        "gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out": "q5_lv48",
        # Q6 planar owners
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out": "q6_plain",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out": "q6_lv",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out": "q6_lv48",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out": "q6_shared4",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_gfx1100_bf16_bf16_out": (
            "q6_shared4_gfx1100"
        ),
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out": "q6_shared4r3",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out": "q6_shared4r4",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out": "q6_shared4r6",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r9_bf16_bf16_out": "q6_shared4r9",
        "gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared3r1_bf16_bf16_out": "q6_shared3r1",
    }
    for name, tag in symbols.items():
        monkeypatch.setattr(
            gfx1151_backend,
            name,
            (lambda tag: lambda *a, **k: calls.append(tag))(tag),
        )

    # The measured owners have a routing test of their own; this one covers the ladder below them.
    monkeypatch.setattr(
        gfx1151_backend, "GGUF_Q4_T16_BF16_MEASURED_OWNERS", frozenset(), raising=False)
    shapes = sorted(_capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES"))

    def assert_routes(fn, rows: tuple[int, ...], expected: dict[tuple[int, int], str]):
        for row_count in rows:
            for shape in shapes:
                fn(1, 2, 3, row_count, *shape)
                assert calls.pop() == expected[shape]
        assert not calls

    q4 = gfx1151_backend.gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    assert_routes(
        q4,
        (81, 96),
        {
            (5_120, 6_144): "q4_lv48",
            (5_120, 10_240): "q4_lv48",
            (5_120, 12_288): "q4_lv",
            (5_120, 17_408): "q4_lv48",
            (6_144, 5_120): "q4_lv48",
            (17_408, 5_120): "q4_lv",
        },
    )
    assert_routes(
        q4,
        (97, 128),
        {
            (5_120, 6_144): "q4_plain",
            (5_120, 10_240): "q4_lv",
            (5_120, 12_288): "q4_lv48",
            (5_120, 17_408): "q4_shared",
            (6_144, 5_120): "q4_lv48",
            (17_408, 5_120): "q4_lv",
        },
    )
    assert_routes(
        q4,
        (129, 144),
        {
            (5_120, 6_144): "q4_lv48",
            (5_120, 10_240): "q4_shared",
            (5_120, 12_288): "q4_lv48",
            (5_120, 17_408): "q4_shared",
            (6_144, 5_120): "q4_lv48",
            (17_408, 5_120): "q4_lv48",
        },
    )
    assert_routes(
        q4,
        (145, 192),
        {
            **{shape: "q4_shared" for shape in shapes},
            (17_408, 5_120): "q4_shared2w4",
            (6_144, 5_120): "q4_shared2w2",
        },
    )
    assert_routes(
        q4,
        (193, 256),
        {
            **{shape: "q4_shared" for shape in shapes},
            (17_408, 5_120): "q4_shared2w2",
            (6_144, 5_120): "q4_shared2w2",
        },
    )
    assert_routes(
        q4,
        (257, 287),
        {
            **{shape: "q4_shared2w2" for shape in shapes},
            (5_120, 12_288): "q4_shared",
        },
    )
    assert_routes(
        q4,
        (288, 384),
        {
            **{shape: "q4_shared2w2" for shape in shapes},
            (5_120, 12_288): "q4_shared3w8r3",
            (5_120, 17_408): "q4_shared3w8r3",
            (17_408, 5_120): "q4_shared3w8r3",
        },
    )
    assert_routes(q4, (385,), {shape: "q4_shared" for shape in shapes})

    q5 = gfx1151_backend.gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out
    assert_routes(
        q5,
        (81, 96),
        {
            (5_120, 6_144): "q5_lv48",
            (5_120, 10_240): "q5_lv48",
            (5_120, 12_288): "q5_lv",
            (5_120, 17_408): "q5_lv48",
            (6_144, 5_120): "q5_lv48",
            (17_408, 5_120): "q5_lv",
        },
    )
    assert_routes(
        q5,
        (97, 128),
        {
            (5_120, 6_144): "q5_plain",
            (5_120, 10_240): "q5_lv48",
            (5_120, 12_288): "q5_lv48",
            (5_120, 17_408): "q5_plain",
            (6_144, 5_120): "q5_lv48",
            (17_408, 5_120): "q5_lv48",
        },
    )
    assert_routes(q5, (129, 144), {shape: "q5_lv48" for shape in shapes})
    assert_routes(q5, (145,), {shape: "q5_plain" for shape in shapes})

    q6 = gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out
    assert_routes(
        q6,
        (81, 96),
        {
            (5_120, 6_144): "q6_lv48",
            (5_120, 10_240): "q6_lv48",
            (5_120, 12_288): "q6_lv",
            (5_120, 17_408): "q6_lv48",
            (6_144, 5_120): "q6_lv48",
            (17_408, 5_120): "q6_lv",
        },
    )
    assert_routes(
        q6,
        (97, 128),
        {
            (5_120, 6_144): "q6_plain",
            (5_120, 10_240): "q6_shared4",
            (5_120, 12_288): "q6_plain",
            (5_120, 17_408): "q6_shared4",
            (6_144, 5_120): "q6_lv48",
            (17_408, 5_120): "q6_lv",
        },
    )
    assert_routes(
        q6,
        (129, 144),
        {
            (5_120, 6_144): "q6_shared4",
            (5_120, 10_240): "q6_shared4",
            (5_120, 12_288): "q6_shared4",
            (5_120, 17_408): "q6_shared4",
            (6_144, 5_120): "q6_lv48",
            (17_408, 5_120): "q6_lv48",
        },
    )
    # Serving-row bands measured 2026-11-24 on the Radeon 8060S: the three
    # dense Qwen3.8 Q6 shapes take shared4r3 through 192 rows and shared4r4
    # from 193 through 256; every other shape keeps the plain owner there.
    assert_routes(
        q6,
        (145, 192),
        {
            **{shape: "q6_plain" for shape in shapes},
            (5_120, 17_408): "q6_shared4r3",
            (6_144, 5_120): "q6_shared4r3",
            (17_408, 5_120): "q6_shared4r3",
        },
    )
    assert_routes(
        q6,
        (193, 255),
        {
            **{shape: "q6_plain" for shape in shapes},
            (5_120, 17_408): "q6_shared4r4",
            (6_144, 5_120): "q6_shared4r4",
            (17_408, 5_120): "q6_shared4r4",
        },
    )
    # The retained Y2 high-row owners take (17_408, 5_120) at exact bands:
    # shared4r4 through row1024, shared4r9 at rows536, and the 48-column
    # four-wave owner from row1025 (2026-09-13 wide-down row screen). Every
    # other shape keeps shared4 from row256.
    assert_routes(
        q6,
        (256,),
        {
            **{shape: "q6_shared4" for shape in shapes},
            (5_120, 17_408): "q6_shared4r4",
            (6_144, 5_120): "q6_shared4r4",
            (17_408, 5_120): "q6_shared4r4",
        },
    )
    assert_routes(
        q6,
        (288, 512, 1_024),
        {
            **{shape: "q6_shared4" for shape in shapes},
            (17_408, 5_120): "q6_shared4r4",
        },
    )
    assert_routes(
        q6,
        (536,),
        {
            **{shape: "q6_shared4" for shape in shapes},
            (17_408, 5_120): "q6_shared4r9",
        },
    )
    assert_routes(
        q6,
        (1_025, 2_048, 4_096),
        {
            **{shape: "q6_shared4" for shape in shapes},
            (17_408, 5_120): "q6_shared4_gfx1100",
        },
    )


def test_gfx1151_backend_scopes_dense_down_residual_fusions() -> None:
    register_gfx1151_kernels()

    for quant, variant in (
        (
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_rowtile_bf16_residual_bf16_out",
        ),
    ):
        assert not is_registered(
            KernelKey(
                "hip_gfx1151",
                "linear+residual",
                quant,
                variant,
            )
        )
    # The dense-H5120 Q4 down+residual rowtile was admitted on 2026-09-12 once
    # an independent gfx1151 crossover and complete-model gate existed; the Q6
    # planar sibling above stays withheld.
    assert is_registered(
        KernelKey(
            "hip_gfx1151",
            "linear+residual",
            "gguf_q4_k_t16_v1",
            "dense_rowtile_bf16_residual_bf16_out",
        )
    )
    for quant, variant in (
        (
            "gguf_q4_k_t16_v1",
            "dense_single_local32_bf16_residual_bf16_out",
        ),
        (
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_decode_bf16_residual_bf16_out",
        ),
        (
            "gguf_q5_k_t16_v1",
            "t16_gemv_decode_bf16_residual_bf16_out",
        ),
    ):
        assert is_registered(
            KernelKey(
                "hip_gfx1151",
                "linear+residual",
                quant,
                variant,
            )
        )
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT",
        {},
    ) == {
        "gguf_q4_k_t16_v1": 4,
        "gguf_q5_k_t16_v1": 1,
        "gguf_q6_k_t16_qmicro_planar_v1": 3,
        # E6c-2: raw dense-IQ residual siblings are rows-1 composites only.
        "gguf_iq4_xs": 1,
        "gguf_iq4_nl": 1,
        "gguf_iq3_s": 1,
        "gguf_q3_k": 1,
        "gguf_iq3_xxs": 1,
        "gguf_iq2_s": 1,
        "gguf_iq2_xs": 1,
    }
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT",
        None,
    ) == {
        "gguf_q4_k_t16_v1": 4,
        "gguf_q5_k_t16_v1": 1,
        "gguf_q6_k_t16_qmicro_planar_v1": 3,
        "gguf_iq4_xs": 1,
        "gguf_iq4_nl": 1,
        "gguf_iq3_s": 1,
        "gguf_q3_k": 1,
        "gguf_iq3_xxs": 1,
        "gguf_iq2_s": 1,
        "gguf_iq2_xs": 1,
        "bf16": 512,
    }


def test_gfx1151_backend_scopes_08b_short_attention_split_policy() -> None:
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_SHORT_C1_SPLIT_ATTN_POLICIES",
        {},
    ) == {
        (1_024, 24, 8, 2, 256, 256, 256): (514, 641),
    }
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_SHORT_C1_SPLIT_ATTN_POLICIES",
        {},
    ) == {}


def test_gfx1151_backend_declares_q4_two_wave_shape_and_row_policy() -> None:
    policy = _capability("GGUF_T16_NATIVE_ROWTILE_VARIANTS_BY_QUANT")[
        "gguf_q4_k_t16_v1"
    ]
    shapes = policy["shapes"]
    assert shapes[(5_120, 1_024)] == "dense_rowtile16_w2_bf16_bf16_out"
    assert shapes[(5_120, 12_288)] == "dense_rowtile16_w2_bf16_bf16_out"
    assert shapes[(17_408, 5_120)] == "dense_rowtile16_w2_bf16_bf16_out"
    assert (1_024, 4_096) not in shapes
    assert policy["rows_by_shape"] == {
        (5_120, 10_240): (3, 4, 8),
        (5_120, 12_288): (2, 3, 4),
    }
    assert is_registered(
        KernelKey(
            "hip_gfx1151",
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_rowtile16_w2_bf16_bf16_out",
        )
    )


def test_gfx1151_backend_routes_admitted_physical_q4_shapes_to_smallm_wmma(
    monkeypatch,
) -> None:
    """Scaling-campaign M2j: rows<=16 physical cells supersede the one-row-tile
    smallm owner with the measured bit-exact siblings (low-VGPR everywhere,
    shared-B2W2 on the N5120 down-projection)."""
    selector = getattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out",
        None,
    )
    rows_policy = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_PHYSICAL_SMALLM_ROWS", None)
    shape_policy = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_PHYSICAL_SMALLM_SHAPES", None)
    assert callable(selector)
    assert rows_policy == frozenset({6, 8, 12, 16})
    assert shape_policy == frozenset(
        {
            (5_120, 6_144),
            (5_120, 10_240),
            (5_120, 12_288),
            (5_120, 17_408),
            (6_144, 5_120),
            (17_408, 5_120),
        }
    )
    # The measured owners have a routing test of their own; this one covers the ladder below them.
    monkeypatch.setattr(
        gfx1151_backend, "GGUF_Q4_T16_BF16_MEASURED_OWNERS", frozenset(), raising=False)
    calls: list[str] = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("smallm"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("single"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("lowvgpr"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared_b2w2"),
        raising=False,
    )

    expected: list[str] = []
    for rows in (2, 4, 6, 8, 12, 16):
        for in_features, out_features in sorted(shape_policy):
            expected.append(
                "shared_b2w2" if (in_features, out_features) == (17_408, 5_120)
                else "lowvgpr"
            )
            selector(1, 2, 3, rows, in_features, out_features)
    tail: list[str] = []
    for rows, in_features, out_features in (
        (16, 5_120, 1_024),
        (16, 5_120, 5_120),
        (16, 1_024, 4_096),
    ):
        tail.append("shared")
        selector(1, 2, 3, rows, in_features, out_features)

    assert calls == expected + tail


def test_gfx1151_backend_routes_admitted_lowm_rows_to_single_wave_wmma(
    monkeypatch,
) -> None:
    selector = getattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out",
        None,
    )
    lowm_max_rows = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS", None)
    lowm_shapes = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWM_SHAPES", None)
    lowvgpr_max_rows = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS", None)
    lowvgpr48_max_rows = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS", None)
    lowvgpr48_shapes = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWVGPR48_SHAPES", None)
    lowvgpr64_shapes = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWVGPR64_SHAPES", None)
    lowvgpr80_shapes = backend_package_capability("hip_gfx1151", "GGUF_Q4_T16_DENSE_LOWVGPR80_SHAPES", None)
    assert callable(selector)
    assert lowm_max_rows == 80
    assert lowvgpr_max_rows == 32
    assert lowvgpr48_max_rows == 48
    assert lowm_shapes == frozenset(
        {
            (5_120, 6_144),
            (5_120, 10_240),
            (5_120, 12_288),
            (5_120, 17_408),
            (6_144, 5_120),
            (17_408, 5_120),
        }
    )
    assert lowvgpr48_shapes == frozenset(
        {
            (5_120, 10_240),
            (5_120, 12_288),
            (5_120, 17_408),
        }
    )
    assert lowvgpr64_shapes == lowm_shapes - {(5_120, 17_408)}
    assert lowvgpr80_shapes == frozenset({(17_408, 5_120)})
    # The measured owners have a routing test of their own; this one covers the ladder below them.
    monkeypatch.setattr(
        gfx1151_backend, "GGUF_Q4_T16_BF16_MEASURED_OWNERS", frozenset(), raising=False)
    calls: list[str] = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("smallm"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("single"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("shared"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("lowvgpr"),
        raising=False,
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("lowvgpr48"),
        raising=False,
    )

    # rows 17-32: lowvgpr on every admitted shape
    for rows in (17, 24, 32):
        for in_features, out_features in sorted(lowm_shapes):
            selector(1, 2, 3, rows, in_features, out_features)
    # rows 33-48: lowvgpr48 on its three shapes, lowvgpr on the other three
    for rows in (33, 45, 48):
        for in_features, out_features in sorted(lowvgpr48_shapes):
            selector(1, 2, 3, rows, in_features, out_features)
    others = sorted(lowm_shapes - lowvgpr48_shapes)
    for rows in (33, 45, 48):
        for in_features, out_features in others:
            selector(1, 2, 3, rows, in_features, out_features)
    # rows 49-64: lowvgpr on five shapes; wide 5120->17408 keeps single.
    for rows in (49, 64):
        for in_features, out_features in sorted(lowvgpr64_shapes):
            selector(1, 2, 3, rows, in_features, out_features)
        selector(1, 2, 3, rows, 5_120, 17_408)
    # rows 65-80: 17408->5120 uses lowvgpr; the other five use lowvgpr48.
    for rows in (65, 80):
        for in_features, out_features in sorted(lowvgpr80_shapes):
            selector(1, 2, 3, rows, in_features, out_features)
        for in_features, out_features in sorted(lowm_shapes - lowvgpr80_shapes):
            selector(1, 2, 3, rows, in_features, out_features)
    for rows, in_features, out_features in (
        (145, 5_120, 17_408),
        (145, 5_120, 12_288),
        (45, 5_120, 1_024),
        (45, 4_096, 4_096),
    ):
        selector(1, 2, 3, rows, in_features, out_features)

    expected = (
        ["lowvgpr"] * (3 * len(lowm_shapes))
        + ["lowvgpr48"] * (3 * len(lowvgpr48_shapes))
        + ["lowvgpr"] * (3 * len(others))
    )
    for _ in (49, 64):
        expected += ["lowvgpr"] * len(lowvgpr64_shapes) + ["single"]
    for _ in (65, 80):
        expected += ["lowvgpr"] * len(lowvgpr80_shapes)
        expected += ["lowvgpr48"] * len(lowm_shapes - lowvgpr80_shapes)
    expected += ["shared"] * 4
    assert calls == expected


def test_gfx1151_backend_registers_q4_physical_route_and_explicit_fallbacks() -> None:
    gfx1151_backend.register_gfx1151_kernels(replace=True)

    selected = resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="t16_wmma_prefill_bf16_bf16_out",
    )
    single = resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="t16_wmma_prefill_single_wave_bf16_bf16_out",
    )
    smallm = resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="t16_wmma_prefill_smallm_bf16_bf16_out",
    )
    fallback = resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="t16_wmma_prefill_shared_b_bf16_bf16_out",
    )
    peer = resolve(
        backend="hip_gfx1100",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="t16_wmma_prefill_bf16_bf16_out",
    )

    assert selected is getattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out",
    )
    assert single is gguf_q4_k_t16_wmma_prefill_bf16_bf16_out
    assert smallm is getattr(
        gfx1151_backend,
        "gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out",
    )
    assert fallback is gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out
    assert peer is gguf_q4_k_t16_physical_c1_rowtile_gfx1100_bf16_bf16_out


def test_gfx1151_backend_overrides_q5_rowtile_with_scoped_col8_wrapper(
    monkeypatch,
) -> None:
    assert resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q5_k_t16_v1",
        variant="t16_gemv_rowtile_bf16_bf16_out",
    ) is gfx1151_backend._gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out
    assert is_registered(
        KernelKey(
            "hip_gfx1151",
            "linear",
            "gguf_q5_k_t16_v1",
            "t16_gemv_rowtile_col8_bf16_bf16_out",
        )
    )
    calls: list[str] = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_t16_gemv_rowtile_col8_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("col8"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_t16_gemv_rowtile_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("col4"),
    )
    wrapper = gfx1151_backend._gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out
    wrapper(1, 2, 3, 8, 6_144, 5_120)
    wrapper(1, 2, 3, 4, 2_048, 1_024)
    for rows in (2, 3, 4, 8):
        wrapper(1, 2, 3, rows, 5_120, 17_408)
        wrapper(1, 2, 3, rows, 5_120, 12_288)
    wrapper(1, 2, 3, 4, 5_120, 1_024)
    wrapper(1, 2, 3, 4, 5_120, 6_144)
    assert calls == ["col8", "col4"] + ["col8"] * 8 + ["col4", "col4"]


def test_q5_rowtile_uses_measured_loads_only_in_single_verifier(monkeypatch):
    from hipengine.core.specdec2_scope import single_native_verifier_session

    calls = []
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_col8_bf16_bf16_out",
                        lambda *a, **kw: calls.append("parent8"))
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_bf16_bf16_out",
                        lambda *a, **kw: calls.append("parent4"))
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_wave_metadata_bf16_bf16_out",
                        lambda *a, **kw: calls.append((kw["columns"], kw["packed"], kw["stream"])))
    launch = gfx1151_backend._gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out
    launch(1, 2, 3, 4, 5_120, 17_408)
    with single_native_verifier_session(True):
        launch(1, 2, 3, 4, 5_120, 17_408, stream=42)
        launch(1, 2, 3, 4, 17_408, 5_120, stream=7)
        launch(1, 2, 3, 2, 5_120, 1_024, stream=3)
        launch(1, 2, 3, 2, 5_120, 17_408)
        launch(1, 2, 3, 2, 17_408, 5_120)
        launch(1, 2, 3, 3, 5_120, 6_144)
        launch(1, 2, 3, 4, 2_048, 1_024)
        with single_native_verifier_session(False):
            launch(1, 2, 3, 4, 5_120, 17_408)
    launch(1, 2, 3, 4, 5_120, 17_408)
    assert calls == [
        "parent8", (8, True, 42), (8, False, 7), (4, False, 3),
        "parent8", "parent8", "parent4", "parent4", "parent8", "parent8",
    ]


def test_q5_parallel_epilogue_is_scoped_to_four_row_native_ssm_out(monkeypatch):
    from hipengine.core.specdec2_scope import single_native_verifier_session

    calls = []
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_parallel_epilogue_bf16_bf16_out",
                        lambda *a, **kw: calls.append(("parallel", a[3:], kw["stream"])), raising=False)
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_wave_metadata_bf16_bf16_out",
                        lambda *a, **kw: calls.append("metadata"))
    monkeypatch.setattr(gfx1151_backend, "gguf_q5_k_t16_gemv_rowtile_col8_bf16_bf16_out",
                        lambda *a, **kw: calls.append("parent"))
    launch = gfx1151_backend._gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out
    launch(1, 2, 3, 4, 6144, 5120)
    with single_native_verifier_session(True):
        launch(1, 2, 3, 4, 6144, 5120, stream=42)
        launch(1, 2, 3, 2, 6144, 5120)
        launch(1, 2, 3, 4, 17408, 5120)
    assert calls == ["parent", ("parallel", (4, 6144, 5120), 42), "metadata", "metadata"]


def test_iq4_xs_two_columns_only_for_four_row_native_ffn(monkeypatch):
    from hipengine.core.specdec2_scope import single_native_verifier_session

    calls = []
    monkeypatch.setattr(gfx1151_backend, "launch_local32_rows",
                        lambda *a, **kw: calls.append(kw))
    fn = resolve(backend="hip_gfx1151", layer="linear", quant="gguf_iq4_xs",
                 variant="local32_rows_gemv_bf16_bf16_out")
    fn(1, 2, 3, 4, 5120, 17408, stream=42)
    with single_native_verifier_session(True):
        for rows, k, n in ((4, 5120, 17408), (4, 17408, 5120),
                           (4, 6144, 5120), (3, 5120, 17408), (2, 17408, 5120)):
            fn(1, 2, 3, rows, k, n, stream=42)
    assert [c.get("prefer_col2", False) for c in calls] == [False, True, True, False, False, False]
    assert all(c["stream"] == 42 for c in calls)


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_pair_shares_weights_only_in_single_native_verifier(monkeypatch, reverse):
    from hipengine.core.specdec2_scope import single_native_verifier_session

    parent = "gguf_q4_iq4_pair_silu" if reverse else "gguf_iq4_q4_pair_silu"
    quant = "gguf_q4_k_t16_v1+gguf_iq4_xs" if reverse else "gguf_iq4_xs+gguf_q4_k_t16_v1"
    calls = []
    monkeypatch.setattr(gfx1151_backend, parent + "_bf16_bf16_out",
                        lambda *a, **kw: calls.append(("parent", a, kw)))
    monkeypatch.setattr(gfx1151_backend, "launch_mixed_pair_silu_shared_rows",
                        lambda *a, **kw: calls.append(("shared", a, kw)))
    fn = resolve(backend="hip_gfx1151", layer="linear_pair_silu", quant=quant,
                 variant=parent.removeprefix("gguf_") + "_bf16_bf16_out")
    opts = dict(stream=42, library=object(), runtime=object())
    fn(1, 2, 3, 4, 4, 5120, 17408, **opts)
    with single_native_verifier_session(True):
        for rows in (1, 2, 3, 4, 5):
            fn(1, 2, 3, 4, rows, 5120, 17408, **opts)
        fn(1, 2, 3, 4, 4, 5120, 17424, **opts)
    assert [c[0] for c in calls] == ["parent", "parent", "shared", "shared", "shared", "parent", "parent"]
    for _, args, kwargs in calls:
        assert args[:4] == (1, 2, 3, 4) and all(kwargs[k] is v for k, v in opts.items())
    assert all(kw["reverse"] is reverse for route, _, kw in calls if route == "shared")


def test_gfx1151_backend_declares_generation2_physical_widths() -> None:
    assert _capability("GGUF_SHARED_SLOT_AR_PHYSICAL_WIDTHS") == (1, 2, 3, 4, 5, 6, 7, 8)
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_SHARED_SLOT_AR_PHYSICAL_WIDTHS", (1,)
    ) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert _capability("GGUF_C2_PACKED_PREFILL_MAX_ROWS") == 8
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_C2_PACKED_PREFILL_MAX_ROWS", 1
    ) == 8
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_C2_PACKED_PREFILL_MAX_ROWS", 1
    ) == 8
    assert _capability("GGUF_DIRECT_RESIDENT_LINEAR_STATE") is True
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_DIRECT_RESIDENT_LINEAR_STATE", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_DIRECT_RESIDENT_LINEAR_STATE", False
    ) is False
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_DIRECT_RESIDENT_VERIFY_LINEAR_STATE_POLICY", {}
    ) == {
        "enabled_default": True,
    }
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_DIRECT_RESIDENT_VERIFY_LINEAR_STATE_POLICY", {}
    ) == {}
    assert _capability("GGUF_FUSED_LINEAR_STATE_TRANSFER") is True
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_FUSED_LINEAR_STATE_TRANSFER", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_FUSED_LINEAR_STATE_TRANSFER", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_FUSED_PACKED_VERIFY_INITIAL_STATE_TRANSFER", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_FUSED_PACKED_VERIFY_INITIAL_STATE_TRANSFER", False
    ) is False


def test_packed_prefill_final_output_mask_is_qualified_on_both_backends() -> None:
    """Both RDNA3 packages own the mask after independent qualification.

    gfx1151 qualified it first; gfx1100 qualified it on the physical W7900
    (audit packet F1). Intermediate bounded rounds skip output norm, the full
    LM head, and sampling on both.
    """

    assert _capability("GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK") is True
    assert GFX1100_GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK is True
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK", False
    ) is True


def test_gfx1151_backend_scopes_dense_grouped_gqa_split_policy() -> None:
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_PAGED_ATTN_GROUPED_GQA_MIN_CONTEXTS",
        {},
    ) == {
        (5_120, 64, 24, 4, 256, 256, 256): 4_096,
    }
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_PAGED_ATTN_GROUPED_GQA_MIN_CONTEXTS",
        {},
    ) == {}


def test_gfx1151_backend_admits_dense_h5120_sole_q4_t16() -> None:
    register_gfx1151_kernels()

    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q4_T16",
        False,
    )


def test_gfx1151_backend_admits_dense_q5_t16_ssm_out_and_08b_roles() -> None:
    register_gguf_k_t16_selected_prefill_kernels(replace=True)
    register_gfx1151_kernels(replace=True)

    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q5_T16_SSM_OUT",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q5_T16_SSM_OUT",
        False,
    )
    # Route-plan item F: the H5120 Q5 role coverage is ported to gfx1100
    # (UD-Q4 files on the W7900); the 0.8B-model roles below stay gfx1151-only
    # until independently gated.
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q5_T16_H5120",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q5_T16_H5120",
        False,
    )
    assert not backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q5_T16_QKV",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q5_T16_QKV",
        False,
    )
    assert not backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q5_T16_SSM_OUT_08B",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q5_T16_SSM_OUT_08B",
        False,
    )
    assert not backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q4_T16_ATTN_Q_08B",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q4_T16_ATTN_Q_08B",
        False,
    )
    assert not backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_Q4_QMICRO_T16_GATE_UP",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q4_QMICRO_T16_GATE_UP",
        False,
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_Q4_QMICRO_T16_GATE_UP_FILE_TYPES",
        (),
    ) == ("MOSTLY_Q4_K_S",)
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_PAIR_SILU_DECODE_POLICIES",
        {},
    ) == {
        (QWEN35_DENSE_H1024_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 1_024, 3_584): "pack8_dual_decode_t128_bf16_bf16_out",
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 5_120, 17_408): "dense_dual_local32_bf16_bf16_out",
        },
        # 2026-09-24, E2c: the bound UD preset extends the identity to a
        # 3-tuple, so the plain row above never applied to the UD artifact
        # and the rows==1 pair launcher was never entered for it.
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
            (1, 5_120, 17_408): "dense_dual_local32_bf16_bf16_out",
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S", "gguf_ud_q4_k_s"): {
            (1, 5_120, 17_408): "dense_dual_local32_bf16_bf16_out",
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
            (1, 5_120, 17_408): (
                "dense_dual_q8_1x2_split_weight_dp4a_bf16_bf16_out"
            ),
        },
    }
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_DENSE_PAIR_SILU_DECODE_POLICIES",
        {},
    ) == {
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 5_120, 17_408): "dense_dual_local32_bf16_bf16_out",
        },
        # The Q5 decode dual admitted in the UD campaign (8r2 lane): same-
        # launch gate+up SiLU GEMV for the Q5 FFN role, keyed by the stamp.
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
            (1, 5_120, 17_408): "q5_dense_dual_silu_gemv_decode_bf16_bf16_out",
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S", "gguf_ud_q4_k_s"): {
            (1, 5_120, 17_408): "q5_dense_dual_silu_gemv_decode_bf16_bf16_out",
        },
    }
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_PAIR_SILU_NATIVE_DECODE_POLICIES",
        {},
    ) == {
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 5_120, 17_408): "dense_dual_q8_1x2_dp4a_bf16_bf16_out",
        },
        # 2026-09-24, E2c: native-session mirror of the explicit UD row in
        # the serial table, so the UD stamp resolves the same qualified
        # owner regardless of which capability table is consulted first.
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
            (1, 5_120, 17_408): "dense_dual_q8_1x2_dp4a_bf16_bf16_out",
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
            (1, 5_120, 17_408): (
                "dense_dual_q8_1x2_split_weight_dp4a_bf16_bf16_out"
            ),
            **{
                (rows, 5_120, 17_408): (
                    "dense_dual_q8_1x2_rowtile8_interleaved_dp4a_bf16_bf16_out"
                    if rows == 4
                    else "dense_dual_q8_1x2_rowtile8_dp4a_bf16_bf16_out"
                )
                # rowtile8 chunks c>8 at the dispatch site; the decode regime
                # goes to rows 511 so no gate/up concurrency falls to WMMA.
                # c>=512 routes to the WMMA prefill owner before this policy.
                # Row 4 uses the interleaved Q8_1x2 activation layout.
                for rows in range(2, 512)
            },
        },
    }
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_T16_NATIVE_SPLIT_ROW_CHUNKS_BY_QUANT_SHAPE",
        {},
    ) == {"gguf_q4_k_t16_v1": {(8, 1_024, 4_096): 4}}
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_T16_NATIVE_DIRECT_SHAPES_BY_QUANT",
        {},
    ) == {"gguf_q5_k_t16_v1": frozenset({(2_048, 1_024)})}
    for variant in (
        "t16_gemv_decode_bf16_bf16_out",
        "t16_gemv_rowtile_bf16_bf16_out",
        "t16_wmma_prefill_bf16_bf16_out",
    ):
        assert is_registered(
            KernelKey(
                "hip_gfx1151",
                "linear",
                "gguf_q5_k_t16_v1",
                variant,
            )
        )
    assert is_registered(
        KernelKey(
            "hip_gfx1151",
            "gdn_recurrent_rmsnorm_gate+cast",
            "gguf_q5_k_t16_v1",
            "bf16_lowp_f32_bf16_out",
        )
    )
    assert not is_registered(
        KernelKey(
            "hip_gfx1151",
            "gdn_chain_recurrent_rmsnorm_gate+cast",
            "gguf_q5_k_t16_v1",
            "bf16_c1_exact_state_rows_tloop_f32_bf16_out",
        )
    )


def test_gfx1151_pair_silu_policy_reaches_the_ud_preset_identity() -> None:
    """The UD artifact's extended identity must enter the rows==1 pair route.

    ``_gguf_policy_identity`` extends the key with the bound admission preset
    so certified-plain rows never silently apply to a UD artifact that merely
    shares the stamp. Before the explicit UD rows existed, that extension made
    the lookup miss both pair-silu tables: the decode-variant resolver returned
    ``None``, the runner's ``rows == 1`` launcher gate short-circuited, and
    every gate/up pair ran as two projections plus the separate SiLU - so the
    registered IQ4_XS local32 dual owner could not fire (observed in the E2a
    route probe: zero ``local32_pair_silu`` resolves through
    ``LLM.generate()``).
    """
    from hipengine.runtime import qwen35_gguf_runner as gguf_runner

    config = SimpleNamespace(is_moe=False, architecture="qwen35")

    def _weights(preset):
        return SimpleNamespace(
            config=config,
            geometry=QWEN35_DENSE_H5120_GEOMETRY,
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key=preset,
            model_name="Qwen3.8-27B-UD-Q4_K_M",
        )

    ud_weights = _weights("gguf_ud_q4_k_m")
    assert gguf_runner._gguf_policy_identity(ud_weights) == (
        QWEN35_DENSE_H5120_GEOMETRY,
        "MOSTLY_Q4_K_M",
        "gguf_ud_q4_k_m",
    )
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        SimpleNamespace(backend="hip_gfx1151", weights=ud_weights),
        rows=1,
        in_features=5_120,
        out_features=17_408,
    ) == "dense_dual_local32_bf16_bf16_out"
    # The preset-less plain control keeps resolving its 2-tuple row.
    plain_weights = _weights(None)
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        SimpleNamespace(backend="hip_gfx1151", weights=plain_weights),
        rows=1,
        in_features=5_120,
        out_features=17_408,
    ) == "dense_dual_local32_bf16_bf16_out"
    # The native-session capability table carries the same explicit stamp.
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DENSE_PAIR_SILU_NATIVE_DECODE_POLICIES",
        {},
    )[(QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m")] == {
        (1, 5_120, 17_408): "dense_dual_q8_1x2_dp4a_bf16_bf16_out"
    }


def test_gfx1151_ud_q4_k_s_pair_silu_is_scalar_only() -> None:
    from hipengine.runtime import qwen35_gguf_runner as gguf_runner

    weights = SimpleNamespace(
        config=SimpleNamespace(is_moe=False, architecture="qwen35"),
        geometry=QWEN35_DENSE_H5120_GEOMETRY,
        file_type_name="MOSTLY_Q4_K_S",
        artifact_preset_key="gguf_ud_q4_k_s",
    )
    runner = SimpleNamespace(backend="hip_gfx1151", weights=weights)
    select = gguf_runner._gguf_dense_pair_silu_decode_variant
    assert select(runner, rows=1, in_features=5_120, out_features=17_408) == (
        "dense_dual_local32_bf16_bf16_out"
    )
    assert select(runner, rows=4, in_features=5_120, out_features=17_408) is None
    assert select(runner, rows=1, in_features=5_120, out_features=16_384) is None


def test_gfx1151_dense_pair_silu_t128_variant_binds_threads(monkeypatch) -> None:
    import hipengine.kernels.hip_gfx1151 as gfx1151

    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        gfx1151,
        "gguf_q4_k_pack8_dual_silu_bf16_bf16_out",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    register_gfx1151_kernels(replace=True)
    fn = resolve(
        backend="hip_gfx1151",
        layer="linear_pair_silu",
        quant="gguf_q4_k",
        variant="pack8_dual_decode_t128_bf16_bf16_out",
    )
    fn(1, 2, 3, 4, 5, 6, 7, 8, 1, 1_024, 3_584, stream=9, runtime="runtime")

    assert calls == [
        (
            (1, 2, 3, 4, 5, 6, 7, 8, 1, 1_024, 3_584),
            {"stream": 9, "runtime": "runtime", "threads": 128},
        )
    ]


def test_gfx1151_dense_down_residual_policies_are_exact() -> None:
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        register_dense_gemv_kernels,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
        register_gguf_q4_k_gemv_kernels,
    )

    register_dense_gemv_kernels()
    register_gguf_q4_k_gemv_kernels()
    register_gfx1151_kernels(replace=True)
    expected = {
        (QWEN35_DENSE_H1024_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 3_584, 1_024): True
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 17_408, 5_120): True
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
            (1, 17_408, 5_120): True
        },
        # E6c fold lanes: the unqualified-manifest lane plus the
        # certificate-bound UD preset the resident UD-Q4_K_M artifact
        # resolves to at runtime.
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_M",
            "gguf-unqualified-manifest",
        ): {(1, 17_408, 5_120): True},
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_M",
            "gguf_ud_q4_k_m",
        ): {(1, 17_408, 5_120): True},
    }
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_DENSE_DOWN_RESIDUAL_DECODE_POLICIES", {}
    ) == expected
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_DENSE_DOWN_RESIDUAL_DECODE_POLICIES", {}
    ) == {}
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT", {}
    )["bf16"] == 512
    for quant, variant in (
        ("gguf_q4_k", "pack8_bf16_residual_bf16_out"),
        ("bf16", "out_bf16_residual_bf16_out"),
        ("bf16", "prefill_wmma_out_bf16_residual_bf16_out"),
    ):
        assert is_registered(
            KernelKey("hip_gfx1151", "linear+residual", quant, variant)
        )
        assert is_registered(
            KernelKey("hip_gfx1100", "linear+residual", quant, variant)
        )


def test_gfx1151_fixed_norm_residual_policies_are_exact() -> None:
    register_gfx1151_kernels(replace=True)
    expected = {
        (QWEN35_DENSE_H1024_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 1_024): "bf16_out_fixed1024_wave256"
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
            (1, 5_120): "bf16_out_fixed5120_wave256"
        },
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
            (1, 5_120): "bf16_out_fixed5120_wave256"
        },
    }
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_NORM_RESIDUAL_DECODE_POLICIES", {}
    ) == expected
    # 2026-09-13: gfx1100 declares the same leaf for every verifier row count
    # and for both the plain and the UD-preset-extended policy keys.
    fixed5120_rows = {
        (rows, 5_120): "bf16_out_fixed5120_wave256" for rows in range(1, 9)
    }
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_NORM_RESIDUAL_DECODE_POLICIES", {}
    ) == {
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): fixed5120_rows,
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): fixed5120_rows,
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_M",
            "gguf_ud_q4_k_m",
        ): fixed5120_rows,
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_S",
            "gguf_ud_q4_k_s",
        ): fixed5120_rows,
    }
    # 2026-09-13: the rounded add+rmsnorm layer has its own shape table, because
    # it selects a different kernel for the same shape.
    rounded_rows = {
        (rows, 5_120): "rounded_bf16_out_fixed5120_wave256"
        for rows in range(2, 9)
    }
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_ROUNDED_NORM_RESIDUAL_DECODE_POLICIES", {}
    ) == {}
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_ROUNDED_NORM_RESIDUAL_DECODE_POLICIES", {}
    ) == {
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): rounded_rows,
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): rounded_rows,
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_M",
            "gguf_ud_q4_k_m",
        ): rounded_rows,
        (
            QWEN35_DENSE_H5120_GEOMETRY,
            "MOSTLY_Q4_K_S",
            "gguf_ud_q4_k_s",
        ): rounded_rows,
    }
    for layer in ("rmsnorm", "add_rmsnorm"):
        for variant in (
            "bf16_out_fixed1024_wave256",
            "bf16_out_fixed5120_wave256",
        ):
            assert is_registered(
                KernelKey(
                    "hip_gfx1151",
                    layer,
                    "gguf_f32_weight",
                    variant,
                )
            )


@pytest.mark.parametrize(
    ("backend", "k", "n", "expected"),
    [
        ("hip_gfx1151", 5120, 17408, "col4"),
        ("hip_gfx1151", 5120, 17416, "base"),
        ("hip_gfx1151", 5376, 17408, "base"),
        ("hip_gfx1100", 5120, 17408, "base"),
    ],
)
def test_iq4_xs_scalar_pair_selects_backend_tile(monkeypatch, backend, k, n, expected):
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_dense

    calls = []

    class Export:
        def __init__(self, name):
            self.name = name

        def __call__(self, x, a, b, out, rows, k, n, waves, stream):
            calls.append((self.name, rows, k, n, waves, stream.value))
            return 0

    monkeypatch.setattr(gguf_iq_dense, "_LOCAL32_DUAL_HANDLES", {})
    library = SimpleNamespace(
        hipengine_gguf_iq4_xs_local32_dual_silu=Export("base"),
        hipengine_gguf_iq4_xs_local32_dual_silu_col4=Export("col4"),
    )
    register_gfx1151_kernels()
    pair = resolve(backend=backend, layer="linear_pair_silu", quant="gguf_iq4_xs",
                   variant="local32_pair_silu_bf16_bf16_out")
    pair(20, 21, 22, 23, 1, k, n, stream=31, library=library)
    assert calls == [(expected, 1, k, n, 2, 31)]


def test_gfx1151_backend_aliases_gfx1100_kernel_keys() -> None:
    register_qwen35_rmsnorm_kernels()
    register_gfx1151_kernels()

    assert _capability("TARGET_ARCH") == "gfx1151"
    assert _capability("GGUF_DECODE_GRAPH_MIN_REPLAY_STEPS") == 128
    assert _capability("GGUF_PACKED_DECODE_GRAPH_MIN_REPLAY_STEPS_BY_POLICY") == {
        (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {2: 23},
    }
    assert _capability("LAGUNA_F16_PREFILL_STRATEGY") == "wmma_comp_swa"
    assert _capability("LAGUNA_F16_PREFILL_MIN_ROWS") == 16
    assert _capability("LAGUNA_F16_PREFILL_MODE") == "hipblaslt_range_direct"
    assert _capability("LAGUNA_F16_BOUNDARY_FUSION") is True
    assert _capability("LAGUNA_F16_ATTENTION_QUAD_DECODE") is True
    assert _capability("LAGUNA_F16_NONTEMPORAL_DECODE") is True
    assert _capability("LAGUNA_F16_OUTPUT_ADD_RMSNORM_DECODE") is True
    assert _capability("LAGUNA_F16_PROJECTION_HEAD_KV_DECODE") is True
    assert _capability("LAGUNA_F16_DECODE_FIXEDK") is True
    assert _capability("LAGUNA_F16_DECODE_ONEBARRIER") is True
    assert _capability("LAGUNA_Q4_PACK8_DUAL_SILU_DECODE") is True
    assert _capability("LAGUNA_SELECTED_NATURAL_DECODE") is True
    assert _capability("LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_DECODE") is True
    assert _capability("LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_WEIGHTED_DECODE") is True
    assert _capability("LAGUNA_SELECTED_DOWN_Q4_PAIRCOEFF_WEIGHTED_DECODE") is True
    assert _capability("LAGUNA_SELECTED_NATURAL_TILE8_DECODE") is True
    assert _capability("LAGUNA_SELECTED_NATURAL_TILE8_PARALLEL_DECODE") is True
    assert _capability("LAGUNA_SELECTED_NATURAL_TILE8_PARALLEL_SILU_DECODE") is True
    assert _capability("LAGUNA_SELECTED_HALFDOT_DECODE") is True
    assert _capability("LAGUNA_DENSE_Q4_PREFILL_MODE") == "wmma_pack8"
    assert _capability("LAGUNA_MOE_BRANCH_CONCURRENCY") is True
    assert _capability("LAGUNA_MOE_DECODE_BRANCH_CONCURRENCY") is True
    assert _capability("LAGUNA_MOE_SHARED_AFTER_ROUTER") is True
    assert _capability("LAGUNA_MOE_SHARED_LOW_PRIORITY") is True
    assert _capability("LAGUNA_MOE_DECODE_SHARED_NORMAL_PRIORITY") is True
    assert _capability("LAGUNA_PREFILL_ATTENTION_HIPBLASLT") is True
    assert _capability("LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_OUTPUT_GATE") is True
    assert _capability("LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERY_PRODUCER") is True
    assert _capability("LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERIES") is True
    assert _capability("LAGUNA_PREFILL_ATTENTION_HIPBLASLT_WAVE_ROWS_SOFTMAX") is True
    assert _capability("LAGUNA_PREFILL_BLOCK_ATTENTION_HIPBLASLT") is True
    assert _capability("LAGUNA_PREFILL_DENSE_CONTIGUOUS_CACHE") is True
    assert _capability("LAGUNA_PREFILL_GLOBAL_ATTENTION_ROWS") == 2_048
    assert _capability("LAGUNA_PREFILL_LONG_ATTENTION_HIPBLASLT") is True
    assert _capability("LAGUNA_PREFILL_SWA_ATTENTION_HIPBLASLT") is True
    assert _capability("LAGUNA_Q6_WMMA_PREFETCH_WEIGHT") is True
    assert _capability("LAGUNA_Q6_WMMA_PREFETCH_ACTIVATION") is True
    assert _capability("LAGUNA_MOE_GROUP_COMPACT_MODE") == "parallel"
    assert _capability("LAGUNA_ROUTER_LOGITS_MODE") == "token_tile_8"
    assert (
        _capability("LAGUNA_SELECTED_GATE_UP_MODE")
        == "mmq128x32_d8_f32_wavecols_direct_doublebuf_rawprefetch_ge512"
    )
    assert (
        _capability("LAGUNA_SELECTED_DOWN_MODE")
        == "mmq64x64_d4_f32_q6_wavecols_direct_rawprefetch_q4_ge512"
    )
    assert _capability("LAGUNA_PREFILL_MATRIX_ROWS") == 2048
    assert _capability("LAGUNA_PREFILL_CACHED_META") is True
    assert _capability("LAGUNA_PREFILL_GLOBAL_QROW6") is True
    assert _capability("LAGUNA_PREFILL_KV_PREAPPEND") is True
    assert (
        _capability("LAGUNA_GLOBAL_PREFILL_VARIANT")
        == "global_context_rows_qrow4_m128_online_spans"
    )
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_COMPENSATED_LAYER") == 28
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_COMPENSATED_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE_PREFETCH")
        == 16
    )
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_DIM_TILE") == 64
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_DEFERREDNORM") is True
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE_PREFETCH")
        == 4
    )
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_DENSE_PREFIX_SCORE") is True
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_MIN_LAYER") == 32
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_MIN_LIVE") == 98_304
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_CTX4096_TOKENLOOP4") is True
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE64") is True
    assert _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80") is True
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80_DENSE_PREFIX")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80_DENSE_PREFIX_NONTEMPORAL_MIN_LIVE")
        == 65_536
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80_PREFETCH8_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE80_PREFETCH16_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE128_PREFETCH16_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert (
        _capability("LAGUNA_GLOBAL_SPLIT_GQA6_TOKENLOOP4_DEFERREDNORM_DIM32_VSTAGE128_PROBABILITY_VEC4_PREFETCH16_DENSE_PREFIX_NONTEMPORAL_KEY_VALUE")
        is True
    )
    assert _capability("LAGUNA_SWA_PREFILL_VARIANT") == "swa_context_rows_qrow4_m128_online_spans"
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_PREFILL_STRATEGY"
        )
        == "wmma_comp_swa"
    )
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_PREFILL_MIN_ROWS"
        )
        == 16
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_PREFILL_STRATEGY", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_BOUNDARY_FUSION", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_BOUNDARY_FUSION", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_DECODE_FIXEDK", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_DECODE_FIXEDK", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_ATTENTION_QUAD_DECODE", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_ATTENTION_QUAD_DECODE", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_NONTEMPORAL_DECODE", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_NONTEMPORAL_DECODE", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_PROJECTION_HEAD_KV_DECODE", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_PROJECTION_HEAD_KV_DECODE", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_OUTPUT_ADD_RMSNORM_DECODE", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_OUTPUT_ADD_RMSNORM_DECODE", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_SELECTED_NATURAL_DECODE", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_SELECTED_NATURAL_DECODE", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_DECODE",
            None,
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_DECODE",
            None,
        )
        is None
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_WEIGHTED_DECODE",
            None,
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "LAGUNA_SELECTED_DOWN_NATURAL_PARALLEL_WEIGHTED_DECODE",
            None,
        )
        is None
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_SELECTED_DOWN_Q4_PAIRCOEFF_WEIGHTED_DECODE",
            None,
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "LAGUNA_SELECTED_DOWN_Q4_PAIRCOEFF_WEIGHTED_DECODE",
            None,
        )
        is None
    )
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_F16_DECODE_ONEBARRIER", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_F16_DECODE_ONEBARRIER", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_MOE_BRANCH_CONCURRENCY", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_MOE_BRANCH_CONCURRENCY", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_MOE_DECODE_BRANCH_CONCURRENCY",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_MOE_DECODE_BRANCH_CONCURRENCY",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_MOE_SHARED_AFTER_ROUTER", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_MOE_SHARED_AFTER_ROUTER", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_MOE_SHARED_LOW_PRIORITY", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_MOE_SHARED_LOW_PRIORITY", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_MOE_DECODE_SHARED_NORMAL_PRIORITY",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_MOE_DECODE_SHARED_NORMAL_PRIORITY",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_PREFILL_ATTENTION_HIPBLASLT", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_PREFILL_ATTENTION_HIPBLASLT", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_OUTPUT_GATE",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_OUTPUT_GATE",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERY_PRODUCER",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERY_PRODUCER",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERIES",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_PACKED_QUERIES",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_WAVE_ROWS_SOFTMAX",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_ATTENTION_HIPBLASLT_WAVE_ROWS_SOFTMAX",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_LONG_ATTENTION_HIPBLASLT",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_LONG_ATTENTION_HIPBLASLT",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_BLOCK_ATTENTION_HIPBLASLT",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_BLOCK_ATTENTION_HIPBLASLT",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_DENSE_CONTIGUOUS_CACHE",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_DENSE_CONTIGUOUS_CACHE",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_GLOBAL_ATTENTION_ROWS",
            None,
        )
        == 2_048
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_GLOBAL_ATTENTION_ROWS",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_PREFILL_SWA_ATTENTION_HIPBLASLT",
            None,
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "LAGUNA_PREFILL_SWA_ATTENTION_HIPBLASLT",
        None,
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_PREFILL_MATRIX_ROWS", None
        )
        == 2048
    )
    assert (
        backend_package_capability(
            "hip_gfx1100", "LAGUNA_PREFILL_MATRIX_ROWS", None
        )
        == 512
    )
    assert (
        backend_package_capability(
            "hip_gfx1100", "LAGUNA_SELECTED_GATE_UP_MODE", None
        )
        == "grouped_pair16"
    )
    assert (
        backend_package_capability(
            "hip_gfx1100", "LAGUNA_SELECTED_DOWN_MODE", None
        )
        == "grouped_exact"
    )
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_PREFILL_CACHED_META", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_PREFILL_CACHED_META", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_PREFILL_GLOBAL_QROW6", None
        )
        is True
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_PREFILL_GLOBAL_QROW6", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_PREFILL_KV_PREAPPEND", None
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100", "LAGUNA_PREFILL_KV_PREAPPEND", None
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_GLOBAL_PREFILL_VARIANT", None
        )
        == "global_context_rows_qrow4_m128_online_spans"
    )
    assert backend_package_capability(
        "hip_gfx1100", "LAGUNA_GLOBAL_PREFILL_VARIANT", None
    ) is None
    assert (
        backend_package_capability(
            "hip_gfx1151", "LAGUNA_SWA_PREFILL_VARIANT", None
        )
        == "swa_context_rows_qrow4_m128_online_spans"
    )
    assert (
        backend_package_capability(
            "hip_gfx1100", "LAGUNA_SWA_PREFILL_VARIANT", None
        )
        == "swa_context_rows_qrow4_m128_c256_exact_spans"
        == GFX1100_LAGUNA_SWA_PREFILL_VARIANT
    )
    assert _capability("GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS") == 4096
    assert GFX1100_GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS == 4096
    assert _capability("GGUF_PREFILL_ROUTER_SELECT_THREADS") == 128
    assert GFX1100_GGUF_PREFILL_ROUTER_SELECT_THREADS == 128
    assert _capability("GGUF_PREFILL_SCRATCH_ARENA_GROUPING") == "owner_slots"
    assert _capability("GGUF_PREFILL_SCRATCH_LIVENESS_ALIAS") is True
    assert _capability("GGUF_PREFILL_SCRATCH_LIVENESS_MIN_ROWS") == 768
    assert _capability("GGUF_Q8_T16_PREFILL_FOUR_WAVE") is True
    assert _capability("GGUF_Q8_T16_PREFILL_TWO_WAVE") is True
    assert _capability("GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS") == 65536
    assert _capability("GGUF_ROUTER_F32_BF16_HIDDEN_THREADS") == 256
    assert GFX1100_GGUF_ROUTER_F32_BF16_HIDDEN_THREADS == 256
    assert GFX1100_GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS == 4096
    assert _capability("GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS") == 4096
    assert GFX1100_GGUF_GDN_INDEXED_SINGLETON_DECODE is True
    assert _capability("GGUF_GDN_INDEXED_SINGLETON_DECODE") is True
    assert GFX1100_GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS == 8
    assert _capability("GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS") == 8
    # gfx1100 qualified the c8 selected pair-reuse dual owner on the W7900
    # (2026-09-05 audit packet D1); parity with the gfx1151 floor.
    assert GFX1100_GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS == 8
    assert _capability("GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS") == 8
    assert GFX1100_GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS == 0
    assert _capability("GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS") == 8
    assert GFX1100_GGUF_Q5_T16_SELECTED_QWEN_TILE8 is False
    assert _capability("GGUF_Q5_T16_SELECTED_QWEN_TILE8") is True
    # 2026-09-13: the Q5T16 single-wave verifier rowtile (43fdf9129) registered
    # its own c1 variant table on this backend, so the alias check is no longer
    # an empty-table equality.
    assert backend_package_capability(
        "hip_gfx1100", "GGUF_T16_C1_VARIANTS_BY_QUANT_SHAPE", None
    ) == {
        "gguf_q5_k_t16_v1": {
            shape: "dense_single_local32_bf16_bf16_out"
            for shape in (
                (1_024, 5_120),
                (5_120, 6_144),
                (5_120, 10_240),
                (5_120, 12_288),
                (5_120, 17_408),
                (6_144, 5_120),
                (17_408, 5_120),
            )
        }
    }
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_T16_C1_VARIANTS_BY_QUANT_SHAPE", None
    ) == {
        "gguf_q4_k_t16_v1": {
            (5_120, 1_024): "dense_single_col4_bf16_bf16_out",
        },
        # E4a (UD-GFX1151-OPTIMIZE2): every Q5_T16 decode shape whose rows=1
        # micro-screen shows tile8 bit-exact and faster routes to the tile8
        # owner. attn_v (5_120, 1_024) stays on the direct owner: 0.99x
        # (no win) in the same screen.
        "gguf_q5_k_t16_v1": {
            (5_120, 6_144): "t16_gemv_decode_tile8_bf16_bf16_out",
            (5_120, 10_240): "t16_gemv_decode_tile8_bf16_bf16_out",
            (5_120, 12_288): "t16_gemv_decode_tile8_bf16_bf16_out",
            (5_120, 17_408): "t16_gemv_decode_tile8_bf16_bf16_out",
            (6_144, 5_120): "t16_gemv_decode_tile8_bf16_bf16_out",
            (17_408, 5_120): "t16_gemv_decode_tile8_bf16_bf16_out",
        },
    }
    # Production-only chunk8 owners are declared by alignment capability, not
    # as exact-shape entries in the strict/exact c1 table.
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_T16_DENSE_C1_PRODUCTION_POLICIES", None
    ) == {
        "gguf_q6_k_t16_v1": {
            "variant": "t16_gemv_chunk8_decode_bf16_bf16_out",
            "in_features_align": 256,
            "out_features_align": 16,
        },
    }
    assert GFX1100_GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS == 0
    assert _capability("GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS") == 8
    assert GFX1100_GGUF_Q6_LM_HEAD_MAX_CHUNK == 8
    assert _capability("GGUF_Q6_LM_HEAD_MAX_CHUNK") == 8
    assert GFX1100_GGUF_Q8_T16_DECODE_ROWTILE_ALL is False
    assert _capability("GGUF_Q8_T16_DECODE_ROWTILE_ALL") is False
    assert GFX1100_GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS == 0
    assert _capability("GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS") == 4
    assert GFX1100_GGUF_GDN_PREFILL_AUTO_MODE == "chain_compact_peer_wave32"
    assert GFX1100_GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE == {}
    assert GFX1100_GGUF_GDN_PREFILL_EXACT_MODE == "chain_lds32_direct_nonvolatile"
    assert _capability("GGUF_GDN_PREFILL_AUTO_MODE") == "chain_rowsplit"
    assert _capability("GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE") == {
        ("MOSTLY_Q4_K_M", 16, 16, 128, 128): "chain_peer_cluster8",
        ("MOSTLY_Q4_K_M", 16, 48, 128, 128): "chain_peer_cluster8",
        ("MOSTLY_Q4_K_S", 16, 48, 128, 128): "chain_compact_peer_wave32",
        # D08-X2-K2: fresh five-block gate admitted Q8_0 after P2's 0.0108%
        # rejection was superseded by exact-core graph-decode evidence.
        ("MOSTLY_Q8_0", 16, 16, 128, 128): "chain_peer_cluster8",
    }
    assert _capability("GGUF_GDN_PREFILL_COMPACT_PEER_CHUNK_ROWS") == 1024
    assert _capability("GGUF_GDN_PREFILL_ROWSPLIT_MAX_ROWS") == 8192
    assert _capability("GGUF_GDN_PREFILL_EXACT_MODE") == "chain_lds32_direct_nonvolatile"
    assert GFX1100_GGUF_PAGED_ATTN_PARALLEL_REDUCE is True
    assert GFX1100_GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT == 32768
    assert _capability("GGUF_PAGED_ATTN_PARALLEL_REDUCE") is True
    assert _capability("GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT") == 32768
    assert GFX1100_GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE == "shared_x"
    assert _capability("GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE") == "tile64"
    assert GFX1100_GGUF_Q8_T16_PREFILL_TWO_WAVE is True
    assert GFX1100_GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS == 4096
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS",
        )
        == 4096
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_PREFILL_ROUTER_SELECT_THREADS",
        )
        == 128
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_PREFILL_FOUR_WAVE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_PREFILL_TWO_WAVE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS",
        )
        == 65536
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "LAGUNA_Q4_SHARED_DOWN_T16_DECODE",
        )
        is True
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer=(
                "attention_projection+head_rmsnorm+partial_rotary+kv_write"
            ),
            quant="fp16_weight+laguna_f32_weight",
            variant="global_fixedk_nontemporal_bf16_f32_spans",
        )
        is laguna_global_f16_projection_head_kv_nontemporal_tile2_bf16_spans
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer=(
                "attention_projection+head_rmsnorm+partial_rotary+kv_write"
            ),
            quant="fp16_weight+laguna_f32_weight",
            variant="swa_fixedk_nontemporal_bf16_f32_spans",
        )
        is laguna_swa_f16_projection_head_kv_nontemporal_tile2_bf16_spans
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q4_k",
            variant="pack8_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="linear",
            quant="gguf_q4_k",
            variant="pack8_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q4_k_pack8_wmma_prefill_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q8_0_t16_v1",
            variant="t16_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q8_0_t16_v1",
            variant="t16_wmma_m256_bf16_bf16_out",
        )
        is gguf_q8_0_t16_wmma_m256_gfx1151_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q6_k",
            variant="wmma_m256_bf16_bf16_out",
        )
        is gguf_q6_k_wmma_m256_gfx1151_bf16_bf16_out
    )
    # The explicit two-operand form must keep the four-wave schedule here; the
    # gfx1100 two-wave default would be a silent route change on this backend.
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q8_0_t16_v1",
            variant="t16_wmma_prefill_f16w_bf16_bf16_out",
        )
        is gguf_q8_0_t16_wmma_prefill_auto_4wave_f16w_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear_pair",
            quant="gguf_q8_0_t16_v1",
            variant="t16_dual_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q8_0_t16_dual_wmma_prefill_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="linear",
            quant="gguf_q8_0_t16_v1",
            variant="t16_wmma_prefill_bf16_bf16_out",
        )
        is gguf_q8_0_t16_wmma_prefill_auto_2wave_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="linear",
            quant="gguf_q6_k",
            variant="wmma_prefill_bf16_bf16_out",
        )
        is gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="linear",
            quant="gguf_q6_k",
            variant="wmma_prefill_bf16_bf16_out",
        )
        is gguf_q6_k_wmma_prefill_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="router_logits",
            quant="f32",
            variant="bf16_hidden",
        )
        is qwen35_router_logits_bf16_f32w
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="router_logits",
            quant="f32",
            variant="bf16_hidden",
        )
        is qwen35_router_logits_bf16_f32w
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_DECODE_GRAPH_MIN_REPLAY_STEPS",
        )
        == 128
    )
    assert backend_package_capability(
        "hip_gfx1151",
        "GGUF_DECODE_GRAPH_SUBMISSION_POLICIES",
    ) == {
        (QWEN35_MOE_H2048_E256_GEOMETRY, "MOSTLY_Q4_K_M"): {
            "transport": "pm4",
            "min_replay_steps_by_physical_rows": {1: 48},
        }
    }
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_GDN_INDEXED_SINGLETON_DECODE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_GDN_INDEXED_SINGLETON_DECODE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 0
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 0
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q6_LM_HEAD_MAX_CHUNK",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q6_LM_HEAD_MAX_CHUNK",
        )
        == 8
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q8_T16_DECODE_ROWTILE_ALL",
        )
        is False
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_DECODE_ROWTILE_ALL",
        )
        is False
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS",
        )
        == 0
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS",
        )
        == 4
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_GDN_PREFILL_AUTO_MODE",
        )
        == "chain_compact_peer_wave32"
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE",
        )
        == "shared_x"
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_PAGED_ATTN_PARALLEL_REDUCE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT",
        )
        == 32768
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_PAGED_ATTN_PARALLEL_REDUCE",
        )
        is True
    )
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="paged_attn_decode",
            quant="w4_paro",
            variant="bf16_split_k_gqa_gate_bf16_parallel_reduce_spans",
        )
        is qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_parallel_reduce_spans
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q8_T16_PREFILL_TWO_WAVE",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS",
        )
        == 4096
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_RAW_K_PREFILL_ROWBATCH",
        )
        == 32
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_RAW_K_PREFILL_VARIANT",
        )
        == "coltile"
    )
    assert backend_package_capability(
        "hip_gfx1100",
        "GGUF_RAW_K_PREFILL_COLTILE2_SHAPES",
    ) == frozenset(
        {
            ("gguf_q5_k", "bf16_bf16_out", 3072, 12288),
            ("gguf_q5_k", "bf16_f32_out", 3072, 6144),
            ("gguf_q5_k", "bf16_f32_out", 3072, 9216),
            ("gguf_q6_k", "bf16_f32_out", 3072, 9216),
        }
    )
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_RAW_K_PREFILL_COLTILE_SUPPORTED",
        )
        is True
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED",
        )
        is False
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_RAW_K_PREFILL_ROWBATCH",
        )
        == 0
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_RAW_K_PREFILL_VARIANT",
        )
        == "rowbatch"
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_RAW_K_PREFILL_COLTILE_SUPPORTED",
        )
        is False
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_RAW_K_PREFILL_COLTILE2_SHAPES",
        )
        == frozenset()
    )
    # The dense-H5120 narrow Q4T16 col4 rowtile was admitted on 2026-09-12
    # (rows 2-4, shape (5120, 1024)); the q5/q6 rowbatch variants below stay
    # withheld. The admission aliases the shared body rather than overriding it.
    assert is_registered(
        KernelKey(
            "hip_gfx1151",
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_rowtile_col4_bf16_bf16_out",
        )
    )
    assert resolve(
        backend="hip_gfx1151",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="dense_rowtile_col4_bf16_bf16_out",
    ) is resolve(
        backend="hip_gfx1100",
        layer="linear",
        quant="gguf_q4_k_t16_v1",
        variant="dense_rowtile_col4_bf16_bf16_out",
    )
    for quant in ("gguf_q5_k", "gguf_q6_k"):
        for row_batch in (4, 8, 16, 32):
            for output_dtype in ("bf16", "f32"):
                assert is_registered(
                    KernelKey(
                        "hip_gfx1151",
                        "linear",
                        quant,
                        f"rowbatch{row_batch}_bf16_{output_dtype}_out",
                    )
                ) == (row_batch in (8, 32))
    assert (
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS",
        )
        == 4096
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS",
        )
        == 4096
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_GDN_PREFILL_AUTO_MODE",
        )
        == "chain_rowsplit"
    )
    assert (
        backend_package_capability(
            "hip_gfx1151",
            "GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE",
        )
        == "tile64"
    )
    assert hip_target_arch_for_backend("hip_gfx1151") == "gfx1151"
    assert (
        resolve(
            backend="hip_gfx1151",
            layer="rmsnorm",
            quant="w4_paro",
            variant="paro_out_fp16",
        )
        is paro_rmsnorm_out_fp16
    )


def test_plan_hip_build_target_arch_is_in_flags_and_cache_key(tmp_path: Path) -> None:
    source = tmp_path / "smoke.hip"
    source.write_text('extern "C" __global__ void smoke() {}\n')

    gfx1100 = plan_hip_build(
        sources=[source],
        family="smoke",
        profile="baseline",
        cache_root=tmp_path / "cache",
        compiler_version="hipcc test version",
        target_arch="gfx1100",
    )
    gfx1151 = plan_hip_build(
        sources=[source],
        family="smoke",
        profile="baseline",
        cache_root=tmp_path / "cache",
        compiler_version="hipcc test version",
        target_arch="gfx1151",
    )

    assert gfx1100.cache_key != gfx1151.cache_key
    assert gfx1100.target_arch == "gfx1100"
    assert gfx1151.target_arch == "gfx1151"
    assert "--offload-arch=gfx1100" in gfx1100.flags
    assert "--offload-arch=gfx1151" in gfx1151.flags
    assert "--offload-arch=gfx1151" in gfx1151.command


def test_plan_hip_build_reads_target_arch_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "smoke.hip"
    source.write_text('extern "C" __global__ void smoke() {}\n')
    monkeypatch.setenv("HIPENGINE_HIP_ARCH", "gfx1151")

    artifact = plan_hip_build(
        sources=[source],
        family="smoke",
        profile="baseline",
        cache_root=tmp_path / "cache",
        compiler_version="hipcc test version",
    )

    assert artifact.target_arch == "gfx1151"
    assert "--offload-arch=gfx1151" in artifact.flags


def test_plan_hip_build_includes_device_lib_path_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "smoke.hip"
    source.write_text('extern "C" __global__ void smoke() {}\n')
    device_lib_path = tmp_path / "amdgcn" / "bitcode"
    monkeypatch.setenv("HIP_DEVICE_LIB_PATH", str(device_lib_path))

    artifact = plan_hip_build(
        sources=[source],
        family="smoke",
        profile="baseline",
        cache_root=tmp_path / "cache",
        compiler_version="hipcc test version",
        target_arch="gfx1151",
    )

    assert f"--rocm-device-lib-path={device_lib_path}" in artifact.flags
    assert f"--rocm-device-lib-path={device_lib_path}" in artifact.command


def test_qwen35_paro_gfx1151_generation_factory_sets_backend() -> None:
    register_builtin_generators()
    factory = resolve_text_generator(
        model="qwen3_5_moe_paro",
        backend="hip_gfx1151",
        quant="w4_paro",
    )

    generator = factory(model_path="/tmp/fake", weight_index=object(), model_plugin=object())

    assert getattr(generator, "backend") == "hip_gfx1151"


def test_qwen35_gguf_gfx1151_generation_factory_sets_backend(monkeypatch) -> None:
    import hipengine.generation.qwen35_gguf as qwen35_gguf

    monkeypatch.setattr(
        qwen35_gguf.Qwen35GGUFTokenizer,
        "from_gguf_info",
        classmethod(lambda cls, weight_index: object()),
    )
    register_builtin_generators()
    factory = resolve_text_generator(
        model="qwen3_5_moe_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    )

    generator = factory(
        model_path="/tmp/fake.gguf",
        weight_index=object(),
        model_plugin=object(),
    )

    assert getattr(generator, "backend") == "hip_gfx1151"
    assert generator.target_arch == "gfx1151"
    assert generator.engine_loop_config_defaults == {
        "prefill_decode_policy": "fair",
        "max_prefill_chunk_tokens": 256,
        "fair_prefill_burst_chunks": 2,
    }
    assert generator.single_request_max_prefill_chunk_tokens == 1024
    assert generator.server_plain_ar_max_active_requests == 8

    for quant in ("gguf_q4_k_s", "gguf_q8_0"):
        other_quant_factory = resolve_text_generator(
            model="qwen3_5_moe_gguf",
            backend="hip_gfx1151",
            quant=quant,
        )
        other_quant_generator = other_quant_factory(
            model_path=f"/tmp/fake-{quant}.gguf",
            weight_index=object(),
            model_plugin=object(),
        )
        assert other_quant_generator.engine_loop_config_defaults == {}
        assert other_quant_generator.server_plain_ar_max_active_requests is None


def test_raw_q5_prefill_row_reuse_and_owner_rollback(monkeypatch) -> None:
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv
    from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
    from hipengine.runtime import gguf_linear as linear

    calls = []
    monkeypatch.setattr(gguf_k_gemv, "_launch", lambda quant, symbol, *a, **kw: calls.append(symbol))
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_wmma_m256_vec_bf16_bf16_out",
        lambda *a, **kw: calls.append("hipengine_gguf_q5_k_wmma_m256_vec_bf16_bf16_out"),
    )
    raw = SimpleNamespace(tensor=SimpleNamespace(ptr=200))

    def selected(rows, k=4096, n=2048, quant="gguf_q5_k", output="bf16", *, wmma=False):
        weight = SimpleNamespace(
            backend="hip_gfx1151",
            spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key=quant),
            allocation=lambda name: raw,
        )
        linear.launch_gguf_linear(weight, 100, 300, rows, k, n, output_dtype=output,
                                  use_wmma_prefill=wmma, runtime="stub")
        return ("wmma" if wmma else "rowbatch8") in calls.pop()

    linear.clear_gguf_linear_dispatch_cache()
    with linear.raw_k_prefill_rowbatch_session(0):
        assert not selected(256)
    assert selected(256)
    assert selected(9)
    assert selected(223)
    with linear.pack8_moe_prefill_session(True):
        assert selected(256, wmma=True)
        assert selected(512, wmma=True)
        assert selected(1024, wmma=True)
        assert selected(256)
        for rows in (128, 129, 255, 257, 1025):
            assert selected(rows, wmma=True)
        for rows in (33, 127):
            assert not selected(rows, wmma=True)
        assert not selected(256, k=2048, wmma=True)
        assert not selected(256, n=1024, wmma=True)
        with linear.raw_k_prefill_rowbatch_session(0):
            assert not selected(256, wmma=True)
    assert not selected(256, wmma=True)
    assert not selected(8)
    assert not selected(256, k=2048)
    assert not selected(256, n=1024)
    assert not selected(256, quant="gguf_q6_k")
    assert not selected(256, output="f32")
    with linear.raw_k_prefill_rowbatch_session(0):
        assert not selected(256)


def test_large_prefill_dispatchers_route_by_measured_geometry(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_wmma_m256_vec_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("q5new", args[3], args[4], args[5])),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q5_k_wmma128_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("q5old", args[3], args[4], args[5])),
    )
    q5 = gfx1151_backend.gguf_q5_k_wmma_prefill_gfx1151_bf16_bf16_out
    for rows, in_features, out_features, expected in (
        (1023, 4096, 2048, "q5old"),
        (1024, 4096, 2048, "q5new"),
        (2048, 4096, 2048, "q5new"),
        (1024, 100, 2048, "q5old"),
        (1024, 4096, 64, "q5old"),
    ):
        calls.clear()
        q5(1, 2, 3, rows, in_features, out_features, threads=128)
        assert calls[-1][0] == expected


def test_large_prefill_m256_dispatch_is_production_scoped(monkeypatch) -> None:
    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_prefill as q6p
    from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_t16_prefill as q8p
    from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
    from hipengine.runtime import gguf_linear as linear

    calls = []
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_wmma_m256_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("q6m256"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q6_k_wmma_m256x64_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("q6m256x64"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q8_0_t16_wmma_m256_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("q8m256"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q8_0_t16_wmma_m256x64_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("q8m256x64"),
    )
    monkeypatch.setattr(
        gfx1151_backend,
        "gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("q8m128x64"),
    )
    monkeypatch.setattr(
        q6p,
        "_launch",
        lambda symbol, *args, **kwargs: calls.append("q6old"),
    )
    monkeypatch.setattr(
        q8p,
        "_launch",
        lambda symbol, *args, **kwargs: calls.append("q8old"),
    )
    raw = SimpleNamespace(tensor=SimpleNamespace(ptr=200))
    tiles = SimpleNamespace(tensor=SimpleNamespace(ptr=300))
    q6_weight = SimpleNamespace(
        backend="hip_gfx1151",
        spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key="gguf_q6_k"),
        allocation=lambda name: raw,
    )
    q8_weight = SimpleNamespace(
        backend="hip_gfx1151",
        spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key="gguf_q8_0"),
        has_allocation=lambda name: name == "tiles",
        allocation=lambda name: tiles if name == "tiles" else raw,
    )

    def launched(weight, rows, in_features, out_features, *, threads=0):
        calls.clear()
        linear.launch_gguf_linear(
            weight, 100, 400, rows, in_features, out_features,
            use_wmma_prefill=True, runtime="stub", threads=threads,
        )
        return calls[-1]

    linear.clear_gguf_linear_dispatch_cache()
    with linear.pack8_moe_prefill_session(False):
        assert launched(q6_weight, 1024, 2048, 8192) == "q6old"
        assert launched(q8_weight, 1024, 2048, 512) == "q8old"
    with linear.pack8_moe_prefill_session(True):
        assert launched(q6_weight, 511, 512, 2048) == "q6old"
        assert launched(q6_weight, 512, 512, 2048) == "q6m256"
        assert launched(q6_weight, 1024, 2048, 8192) == "q6m256"
        assert launched(q6_weight, 1024, 1024, 1024) == "q6m256"
        assert launched(q6_weight, 1024, 256, 64) == "q6m256x64"
        assert launched(q6_weight, 1024, 2048, 1000) == "q6m256"
        assert launched(q8_weight, 1023, 2048, 512) == "q8old"
        assert launched(q8_weight, 1024, 2048, 512) == "q8m128x64"
        assert launched(q8_weight, 1024, 2048, 1024) == "q8m128x64"
        assert launched(q8_weight, 1024, 2048, 64) == "q8m128x64"
    assert launched(q6_weight, 1024, 2048, 8192) == "q6old"
    assert launched(q8_weight, 1024, 2048, 512) == "q8old"


def test_narrow_m256x64_dispatch_requires_short_chunk(monkeypatch) -> None:
    calls = []
    for name, tag in (
        ("gguf_q6_k_wmma_m256_bf16_bf16_out", "q6m256"),
        ("gguf_q6_k_wmma_m256x64_bf16_bf16_out", "q6m256x64"),
        ("gguf_q8_0_t16_wmma_m256_bf16_bf16_out", "q8m256"),
        ("gguf_q8_0_t16_wmma_m256x64_bf16_bf16_out", "q8m256x64"),
        ("gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out", "q8m128x64"),
    ):
        monkeypatch.setattr(
            gfx1151_backend,
            name,
            lambda *args, _tag=tag, **kwargs: calls.append(_tag),
        )
    for wrapper, prefix in (
        (gfx1151_backend.gguf_q6_k_wmma_m256_gfx1151_bf16_bf16_out, "q6"),
        (gfx1151_backend.gguf_q8_0_t16_wmma_m256_gfx1151_bf16_bf16_out, "q8"),
    ):
        for rows, out_features, expected in (
            (1024, 512, f"{prefix}m256x64" if prefix == "q6" else "q8m128x64"),
            (1025, 512, f"{prefix}m256"),
            (2048, 512, f"{prefix}m256"),
            (1024, 513, f"{prefix}m256" if prefix == "q6" else "q8m128x64"),
        ):
            calls.clear()
            wrapper(1, 2, 3, rows, 2048, out_features)
            assert calls == [expected]


def test_gguf_weight_backend_drives_embedding_and_linear_dispatch() -> None:
    from hipengine.loading.qwen35_gguf_materialize import LAYOUT_DENSE_BF16
    from hipengine.runtime.gguf_embedding import resolve_gguf_embedding_dispatch
    from hipengine.runtime.gguf_linear import resolve_gguf_linear_dispatch

    weight = SimpleNamespace(
        backend="hip_gfx1151",
        spec=SimpleNamespace(layout=LAYOUT_DENSE_BF16, quant_key="bf16"),
    )

    assert resolve_gguf_embedding_dispatch(weight).key.backend == "hip_gfx1151"
    assert resolve_gguf_linear_dispatch(weight).key.backend == "hip_gfx1151"


def test_gguf_router_resolve_uses_weight_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    import hipengine.runtime.qwen35_gguf_runner as qwen35_gguf_runner

    resolved: list[str] = []

    def fake_resolve(*, backend, layer, quant, variant, **kwargs):
        del layer, quant, variant, kwargs
        resolved.append(backend)
        return lambda *args, **launch_kwargs: None

    monkeypatch.setattr(qwen35_gguf_runner, "resolve", fake_resolve)
    weight = SimpleNamespace(
        backend="hip_gfx1151",
        spec=SimpleNamespace(layout="dense_f32", quant_key="f32"),
        allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=22)),
    )

    qwen35_gguf_runner._launch_qwen35_router_logits_bf16_hidden(
        11,
        weight,
        33,
        1,
        2048,
        256,
    )

    assert resolved == ["hip_gfx1151"]


def test_gguf_gdn_plan_resolves_every_key_for_runner_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hipengine.runtime.qwen35_gguf_runner as qwen35_gguf_runner

    resolved: list[str] = []

    def fake_resolve(*, backend, layer, quant, variant, **kwargs):
        del layer, quant, variant, kwargs
        resolved.append(backend)
        return object()

    monkeypatch.setattr(qwen35_gguf_runner, "resolve", fake_resolve)
    runner = object.__new__(qwen35_gguf_runner.Qwen35GGUFFullStackRunner)
    runner.backend = "hip_gfx1151"

    plan = runner._gdn_prefill_plan()

    assert plan.has_chain
    assert plan.has_exact_chain
    assert plan.has_fused
    assert len(resolved) == 37
    assert set(resolved) == {"hip_gfx1151"}


def test_gguf_runner_loads_backend_aliases_and_tags_resident_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hipengine.runtime.qwen35_gguf_runner as qwen35_gguf_runner

    loaded: list[str] = []
    materialized: list[str] = []
    fake_weights = object()
    monkeypatch.setattr(
        qwen35_gguf_runner,
        "load_backend_kernel_package",
        lambda backend: loaded.append(backend),
    )

    def fake_materialize(model_path, *, runtime, backend, **kwargs):
        del model_path, runtime, kwargs
        materialized.append(backend)
        return fake_weights

    monkeypatch.setattr(
        qwen35_gguf_runner,
        "materialize_qwen35_gguf_weights",
        fake_materialize,
    )

    monkeypatch.setenv("HIPENGINE_GGUF_FP16_RECURRENT_STATE", "1")
    runner = qwen35_gguf_runner.Qwen35GGUFFullStackRunner(
        "/tmp/fake.gguf",
        runtime=object(),
        backend="hip_gfx1151",
    )
    monkeypatch.delenv("HIPENGINE_GGUF_FP16_RECURRENT_STATE")

    assert runner.fp16_recurrent_state is True
    assert runner.backend == "hip_gfx1151"
    assert runner.target_arch == "gfx1151"
    assert runner.weights is fake_weights
    assert loaded == ["hip_gfx1151"]
    assert materialized == ["hip_gfx1151"]


def test_gguf_fused_linear_matching_uses_resident_backend() -> None:
    from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
    from hipengine.runtime.gguf_linear import _resolve_gguf_linear_pair_kind

    def weight():
        return SimpleNamespace(
            backend="hip_gfx1151",
            spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key="gguf_q8_0"),
        )

    assert (
        _resolve_gguf_linear_pair_kind(
            weight(),
            weight(),
            rows=1,
            in_features=2048,
            out_features=4096,
            out_features_b=4096,
            activation_dtype="bf16",
            output_dtype="bf16",
            backend="hip_gfx1151",
            use_wmma=False,
            use_gemv=False,
            registered_decode_only=False,
        )
        == "q8_raw_dual"
    )


def test_gfx1151_capability_ledger_covers_gfx1100_only_live_reads() -> None:
    """Every gfx1100-only live-read capability name carries a written verdict.

    A name defined on gfx1100 and absent on gfx1151 resolves to the call-site
    default, so a gfx1151 regression from its absence is invisible in review.
    The transfer audit's section K ledger therefore gives each one a gfx1151
    verdict; this test keeps that ledger and the live-read set in step.

    The ledger lives in the audit document rather than as an inline comment in
    the gfx1151 package because pinned-source tests
    (``test_unit_laguna_h8a_source_default``, ``test_unit_laguna_h8b_source_default``,
    ``test_gpu_laguna_h7u_parallel_moe_compaction``)
    hash that package's bytes.
    """

    import hipengine

    def assigned_names(path: Path) -> set[str]:
        return set(
            re.findall(r"^([A-Z][A-Z0-9_]+)\s*=", path.read_text(), re.MULTILINE)
        )

    package_root = Path(hipengine.__file__).parent
    backend_dir = package_root / "kernels" / "hip_gfx1151"
    gfx1100_only = assigned_names(package_root / "kernels" / "hip_gfx1100" / "__init__.py")
    # Follow the package's own owner declaration instead of assuming every
    # capability is re-bound in the initializer. The expected set below is the
    # proof that the declared-owner union covers the same names the aliases did.
    declared_on_gfx1151 = assigned_names(backend_dir / "__init__.py")
    for owner in hipengine.kernels.hip_gfx1151.POLICY_MODULE_NAMES:
        declared_on_gfx1151 |= assigned_names(backend_dir / f"{owner}.py")
    gfx1100_only -= declared_on_gfx1151

    live_read: set[str] = set()
    for module_path in package_root.rglob("*.py"):
        try:
            tree = ast.parse(module_path.read_text())
        except SyntaxError:  # pragma: no cover - defensive
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name != "backend_package_capability":
                continue
            for argument in node.args[1:]:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    live_read.add(argument.value)
                    break

    expected = {
        name
        for name in gfx1100_only & live_read
        if name.startswith("GGUF_")
    }
    # The ledger covers the discovered set, not a pinned inventory size.
    assert expected

    ledger_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "archive"
        / "20260909-GFX1151-GFX1100-TRANSFER-AUDIT.md"
    )
    ledger_text = ledger_path.read_text()
    ledger_start = ledger_text.index("### gfx1100-only capability ledger")
    ledger_text = ledger_text[ledger_start:]
    ledger_text = ledger_text[: ledger_text.index("\n### ", 1)]
    ledger_names = set(
        re.findall(r"^\| `(GGUF_[A-Z0-9_]+)` ", ledger_text, re.MULTILINE)
    )
    # Ledger names gfx1151 has declared since.
    admitted = {
        "GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS",
        "GGUF_SPECDEC2_NATIVE_TARGET_CAPACITY_FFN_KINDS",
    }
    # R0220 retired these two gfx1100 solution-policy names: the source-F16 K16
    # consumer owns its FP32 accumulator and never loads or version-queries a
    # rocBLAS build, so neither name is a live read any more. The ledger keeps
    # its historical rows; only the live-read set moves.
    # R0132 replaces the identity policy with a structural FFN capability; the
    # original ledger row remains as history alongside its live replacement.
    # R0195 replaces the old prompt-streaming switch with a frozen geometry/
    # file-type/profile table; the archived capability row remains historical.
    retired = {
        "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_PROMPT_STREAMING",
        "GGUF_SPECDEC2_NATIVE_TARGET_CACHE_CAPACITY_POLICIES",
        "GGUF_T16_F16_ROCBLAS_SOLUTION_INDICES",
        "GGUF_T16_F16_ROCBLAS_SOLUTION_VERSION_PREFIX",
    }
    assert ledger_names == expected | admitted | retired
    assert backend_package_capability(
        "hip_gfx1151", "GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS"
    ) == 48


def test_gguf_runtime_has_no_literal_gfx1100_resolver_backend() -> None:
    import hipengine.runtime.gguf_embedding as gguf_embedding
    import hipengine.runtime.gguf_linear as gguf_linear
    import hipengine.runtime.qwen35_gguf_runner as qwen35_gguf_runner

    resolver_names = {
        "resolve",
        "resolve_gguf_embedding_dispatch",
        "resolve_gguf_linear_dispatch",
    }
    violations: list[str] = []
    for module in (gguf_embedding, gguf_linear, qwen35_gguf_runner):
        tree = ast.parse(inspect.getsource(module))
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if isinstance(call.func, ast.Name):
                name = call.func.id
            elif isinstance(call.func, ast.Attribute):
                name = call.func.attr
            else:
                continue
            if name not in resolver_names:
                continue
            for keyword in call.keywords:
                if (
                    keyword.arg == "backend"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value == "hip_gfx1100"
                ):
                    violations.append(f"{module.__name__}:{call.lineno}:{name}")

    assert violations == []


def test_gfx1151_gguf_lazy_registration_rebinds_source_kernels() -> None:
    from hipengine.kernels.registry import (
        KernelKey,
        clear_registry_for_tests,
        is_registered,
        register,
        resolve,
    )
    from hipengine.runtime.gguf_embedding import _ensure_embedding_kernel_registered
    from hipengine.runtime.gguf_linear import _ensure_linear_kernel_registered

    embedding_key = KernelKey(
        "hip_gfx1151",
        "embedding",
        "gguf_q6_k",
        "lookup_bf16_out",
    )
    linear_key = KernelKey(
        "hip_gfx1151",
        "linear",
        "gguf_q6_k_t16_v1",
        "t16_gemv_decode_bf16_f32_out",
    )
    clear_registry_for_tests()
    register(KernelKey("cpu_reference", "embedding", "fp16"), lambda *args: args)
    register(KernelKey("cpu_reference", "linear", "fp16"), lambda *args: args)

    _ensure_embedding_kernel_registered(embedding_key)
    _ensure_linear_kernel_registered(linear_key)

    assert is_registered(embedding_key)
    assert is_registered(linear_key)
    assert callable(
        resolve(
            backend=embedding_key.backend,
            layer=embedding_key.layer,
            quant=embedding_key.quant,
            variant=embedding_key.variant,
        )
    )
    assert callable(
        resolve(
            backend=linear_key.backend,
            layer=linear_key.layer,
            quant=linear_key.quant,
            variant=linear_key.variant,
        )
    )


def test_gfx1151_scopes_qwen4_exp_moe_graph_replay() -> None:
    assert backend_package_capability(
        "hip_gfx1151", "QWEN4_EXP_MOE_GRAPH", False
    ) is True
    assert backend_package_capability(
        "hip_gfx1100", "QWEN4_EXP_MOE_GRAPH", False
    ) is False


@pytest.mark.parametrize(
    "backend,quant,rows,in_features,out_features,excluded",
    [
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 17, 5_120, 17_408, True),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 256, 5_120, 17_408, True),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 256, 17_408, 5_120, True),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 200, 6_144, 5_120, True),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 129, 5_120, 1_024, True),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 16, 5_120, 17_408, False),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 257, 5_120, 17_408, False),
        ("hip_gfx1151", "gguf_q6_k_t16_qmicro_planar_v1", 256, 5_120, 10_240, False),
        ("hip_gfx1151", "gguf_q5_k_t16_v1", 256, 5_120, 17_408, False),
        ("hip_gfx1100", "gguf_q6_k_t16_qmicro_planar_v1", 256, 5_120, 17_408, False),
        (None, "gguf_q6_k_t16_qmicro_planar_v1", 256, 5_120, 17_408, False),
    ],
)
def test_gfx1151_planar_q6_prefill_skips_f16_staging_in_the_measured_band(
    backend, quant, rows, in_features, out_features, excluded
) -> None:
    """Planar-Q6 prefill keeps its BF16 owner where staging measured slower.

    The exclusion names one quant, one row band and four shapes. Every other
    quant, row count, shape and backend still stages.
    """

    from hipengine.runtime import gguf_linear as gl

    assert (
        gl._t16_f16_staging_excluded(
            backend,
            quant=quant,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        is excluded
    )
    table = _capability("GGUF_T16_F16_STAGING_EXCLUSIONS")
    assert set(table) == {"gguf_q6_k_t16_qmicro_planar_v1"}
    rule = table["gguf_q6_k_t16_qmicro_planar_v1"]
    assert rule["max_rows"] == 256
    assert rule["shapes"] == {
        (17_408, 5_120),
        (5_120, 17_408),
        (6_144, 5_120),
        (5_120, 1_024),
    }


@pytest.mark.parametrize(
    ("rows", "shape", "expected"),
    [
        # Muse Glimmer 1.5 Q4_K_XL shapes (6656/4096/19968 bands).
        (17, (6_656, 4_096), "lowvgpr_"),
        (32, (6_656, 4_096), "lowvgpr_"),
        (33, (6_656, 4_096), "lowvgpr48_"),
        (48, (6_656, 4_096), "lowvgpr48_"),
        (49, (6_656, 4_096), "shared_b4w8r1s_"),
        (128, (6_656, 4_096), "shared_b4w8r1s_"),
        (129, (6_656, 4_096), "shared_b5w8r1s_"),
        (256, (6_656, 4_096), "shared_b5w8r1s_"),
        (257, (6_656, 4_096), "shared_b5w8r2s_"),
        (768, (6_656, 4_096), "shared_b5w8r2s_"),
        (769, (6_656, 4_096), "shared_b6w8r2s_"),
        (1024, (6_656, 4_096), "shared_b6w8r2s_"),
        (17, (6_656, 256), "shared_b2r1_"),
        (448, (6_656, 256), "shared_b2r1_"),
        (449, (6_656, 256), "shared_b3w8r1s_"),
        (768, (6_656, 256), "shared_b3w8r1s_"),
        (769, (6_656, 256), "shared_b4w8r1s_"),
        (1024, (6_656, 256), "shared_b4w8r1s_"),
        (17, (4_096, 6_656), "shared_b2r1_"),
        (32, (4_096, 6_656), "shared_b2r1_"),
        (33, (4_096, 6_656), "lowvgpr48_"),
        (48, (4_096, 6_656), "lowvgpr48_"),
        (49, (4_096, 6_656), "shared_b3w8r1s_"),
        (128, (4_096, 6_656), "shared_b3w8r1s_"),
        (129, (4_096, 6_656), "shared_b6w8r2s_"),
        (1024, (4_096, 6_656), "shared_b6w8r2s_"),
        (17, (6_656, 19_968), "lowvgpr_"),
        (32, (6_656, 19_968), "lowvgpr_"),
        (33, (6_656, 19_968), "lowvgpr48_"),
        (48, (6_656, 19_968), "lowvgpr48_"),
        (49, (6_656, 19_968), "shared_b3w8r1s_"),
        (128, (6_656, 19_968), "shared_b3w8r1s_"),
        (129, (6_656, 19_968), "shared_b4w8r2s_"),
        (256, (6_656, 19_968), "shared_b4w8r2s_"),
        (257, (6_656, 19_968), "shared_b6w8r2s_"),
        (1024, (6_656, 19_968), "shared_b6w8r2s_"),
        (17, (19_968, 6_656), "shared_b2r1_"),
        (32, (19_968, 6_656), "shared_b2r1_"),
        (33, (19_968, 6_656), "shared_b3w8r1s_"),
        (128, (19_968, 6_656), "shared_b3w8r1s_"),
        (129, (19_968, 6_656), "shared_b6w8r2s_"),
        (1024, (19_968, 6_656), "shared_b6w8r2s_"),
        # Narrow 1,024-output shape: two column tiles, one row tile per wave.
        (17, (5_120, 1_024), "shared_b2r1_"),
        (56, (5_120, 1_024), "shared_b2r1_"),
        (100, (5_120, 1_024), "shared_b2r1_"),
        (101, (5_120, 1_024), "shared_b2t2_"),
        (256, (5_120, 1_024), "shared_b2t2_"),
        # 32-column-block twin.
        (129, (17_408, 5_120), "shared_b2t2_"),
        (256, (17_408, 5_120), "shared_b2t2_"),
        (129, (6_144, 5_120), "shared_b2t2_"),
        (256, (6_144, 5_120), "shared_b2t2_"),
        (256, (5_120, 10_240), "shared_b2t2_"),
        (200, (5_120, 17_408), "shared_b2t2_"),
        # Reduced-accumulator twin.
        (128, (5_120, 10_240), "shared_b2w2_"),
        (128, (5_120, 17_408), "shared_b2w2_"),
        (112, (5_120, 12_288), "shared_b2w2_"),
        (120, (5_120, 6_144), "shared_b2w2_"),
        # Plain shared-b and the 48-VGPR owner.
        (136, (5_120, 12_288), "shared_b_"),
        (144, (5_120, 6_144), "shared_b_"),
        (40, (5_120, 6_144), "lowvgpr48_"),
        (48, (6_144, 5_120), "lowvgpr48_"),
        (96, (5_120, 6_144), "shared_b2r1_"),
        (60, (5_120, 12_288), "shared_b2r1_"),
        (24, (17_408, 5_120), "lowvgpr_"),
        (80, (17_408, 5_120), "lowvgpr48_"),
        (56, (17_408, 5_120), "lowvgpr_"),
        (128, (6_144, 5_120), "lowvgpr48_"),
        # Outside the measured bands the ladder keeps its owner.
        (36, (17_408, 5_120), "lowvgpr_"),
        (257, (17_408, 5_120), "shared_b2w2_"),
        (56, (5_120, 6_144), "lowvgpr_"),
        (72, (5_120, 6_144), "lowvgpr48_"),
        (149, (5_120, 6_144), "shared_b_"),
        (16, (17_408, 5_120), "shared_b2w2_"),
        (16, (5_120, 1_024), "shared_b_"),
        (257, (5_120, 1_024), "shared_b_"),
        (257, (6_144, 5_120), "shared_b2w2_"),
        (237, (5_120, 17_408), "shared_b_"),
        (256, (5_120, 17_408), "shared_b_"),
        (149, (5_120, 12_288), "shared_b_"),
    ],
)
def test_gfx1151_q4_f16_prefill_serving_band_selects_measured_owners(monkeypatch, rows, shape, expected):
    """Shapes with a measured faster owner take it inside the measured band.

    Every owner in the measured table is bit-identical to the band ladder's
    owner and faster on every screened row count inside its band; other
    shapes and row counts keep the ladder's owner.
    """

    # The 256-tile owner has its own routing test; pin the ladder below it.
    monkeypatch.setattr(gfx1151_backend, "_tile256_owner", lambda *_args: None)
    calls = []

    def recorder(selected):
        return lambda *args, **kwargs: calls.append((selected, args, kwargs))

    owners = {}
    for name in dir(gfx1151_backend):
        if (
            name.startswith("gguf_q4_k_t16_wmma_prefill_")
            and name.endswith("fp16_in_bf16_out")
            and name != "gguf_q4_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out"
        ):
            monkeypatch.setattr(gfx1151_backend, name, recorder(name))
            owners[name[len("gguf_q4_k_t16_wmma_prefill_"): -len("_fp16_in_bf16_out")]] = name
    for owner, name in owners.items():
        if owner in gfx1151_backend._Q4_F16_OWNERS:
            monkeypatch.setitem(gfx1151_backend._Q4_F16_OWNERS, owner, recorder(name))
    suffix = f"gguf_q4_k_t16_wmma_prefill_{expected}fp16_in_bf16_out"
    args = (1, 2, 3, rows, *shape)
    gfx1151_backend.gguf_q4_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out(*args)
    assert calls == [(suffix, args, {})]
