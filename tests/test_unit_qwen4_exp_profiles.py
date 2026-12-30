from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

import pytest

from hipengine.execution_profiles import (
    ExecutionProfile,
    clear_runtime_profile_registry_for_tests,
    resolve_runtime_profile,
)
from hipengine.generation.qwen4_exp_profiles import (
    PRODUCTION_GDN_COLWARPS_PREFILL_LAYERS,
    PRODUCTION_QSA_FLASH_PREFILL_LAYERS,
    PRODUCTION_GDN_PEER_PREFILL_LAYERS,
    PRODUCTION_MOE_PREFILL_ENV,
    PRODUCTION_Q4_DP4A_DECODE_LAYERS,
    PRODUCTION_Q4_IU8_PREFILL_LAYERS,
    PRODUCTION_Q8_DENSE_WIDE_PREFILL_LAYERS,
    PRODUCTION_Q8_WMMA_PREFILL_LAYERS,
    QWEN4_EXP_BACKEND,
    QWEN4_EXP_MODEL,
    QWEN4_EXP_QUANTS,
    QWEN4_35B_A3B_QUANT,
    profile_ignored_overrides,
    qwen4_exp_gfx1151_profiles_registered,
    register_qwen4_exp_gfx1151_profiles,
)
NORM_F16_PUBLICATION_ENV = "HIPENGINE_QWEN4_EXP_GR_NORM_F16_PUBLISH"

from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
from hipengine.kernels.registry import KernelKey
from hipengine.runtime import gguf_linear as linear
from hipengine.runtime.qwen4_exp_runner import (
    _qwen4_exp_production_moe_prefill_enabled,
)

# DP-2's shared-cast loan is a request-local runner decision. The gfx1151 pair
# policy still owns which rows, layers and ordered pairs may use it.
DP2_PAIR_ENV = "HIPENGINE_QWEN4_EXP_DENSE_F16_PAIR"
# The ds4-MMQ MoE suffixes were superseded by the certified WMMA-MoE27 route and
# retired: no profile binds them and no runner reads them.
RETIRED_DS4_MMQ_ENV = (
    "HIPENGINE_QWEN4_EXP_Q5_1_MMQ_PREFILL",
    "HIPENGINE_QWEN4_EXP_Q5_1_MMQ_LAYERS",
    "HIPENGINE_QWEN4_EXP_Q4_K_MMQ_PREFILL",
    "HIPENGINE_QWEN4_EXP_Q4_K_MMQ_LAYERS",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    clear_runtime_profile_registry_for_tests()
    environment_names = (
        PRODUCTION_MOE_PREFILL_ENV,
        "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL",
        "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_DECODE_LAYERS",
        "HIPENGINE_QWEN4_EXP_Q4_DP4A64",
        "HIPENGINE_QWEN4_EXP_Q4_DP4A64_LAYERS",
        "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS",
        "HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE",
        "HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE_LAYERS",
        "HIPENGINE_QWEN4_EXP_GROUPED_ROW4_PREFILL",
        "HIPENGINE_QWEN4_EXP_QSA_H256_WAVE_PREFILL",
        "HIPENGINE_QWEN4_EXP_Q4_BUNDLE_PREFILL",
        "HIPENGINE_QWEN4_EXP_Q4_PAIR_PREFILL",
        "HIPENGINE_QWEN4_EXP_Q8_WAVE_SCALE",
        "HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE",
        "HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION",
        "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREPACK",
        "HIPENGINE_QWEN4_EXP_Q8_MAPPED_DOWN",
        "HIPENGINE_QWEN4_EXP_Q8_DOWN_REGISTER",
        "HIPENGINE_QWEN4_EXP_Q51_PAIR_PREFILL",
        "HIPENGINE_QWEN4_EXP_GDN_REGISTER_PREFILL",
        "HIPENGINE_EXECUTION_PROFILE_MANIFEST_SHA256",
        "HIPENGINE_QWEN4_EXP_ROUTED_F16",
        "HIPENGINE_QWEN4_EXP_GR_WIDE",
        "HIPENGINE_QWEN4_EXP_DENSE_F16_GEMM",
        "HIPENGINE_QWEN4_EXP_QSA_WMMA",
        NORM_F16_PUBLICATION_ENV,
        DP2_PAIR_ENV,
    )
    for name in environment_names:
        monkeypatch.delenv(name, raising=False)
    yield
    for name in environment_names:
        os.environ.pop(name, None)
    clear_runtime_profile_registry_for_tests()


@pytest.mark.parametrize('profile', ['strict', 'production', 'fast'])
@pytest.mark.parametrize('compiler', [None, '/tools/loom-compile'])
def test_qwen4_35b_gfx1100_public_registration(profile, monkeypatch, compiler):
    monkeypatch.setattr('hipengine.generation.qwen4_exp_profiles.find_loom_compiler', lambda: compiler)
    from hipengine.generation import register_builtin_generators
    from hipengine.generation.registry import resolve_text_generator

    register_builtin_generators()
    owner = dict(model=QWEN4_EXP_MODEL, backend='hip_gfx1100', quant=QWEN4_35B_A3B_QUANT)
    assert callable(resolve_text_generator(**owner))
    plan = resolve_runtime_profile(**owner, profile=profile)
    assert plan.source_profile == ExecutionProfile(profile)
    assert plan.manifest['backend'] == owner['backend']
    bound = SimpleNamespace(runner=SimpleNamespace())
    plan.binder(bound, plan)
    assert bound.runner.loom_q8_enabled == bound.loom_q8_enabled == (
        bool(compiler) and profile != 'strict')
    assert bound.runner.loom_gdn_enabled == bound.loom_gdn_enabled == (
        bool(compiler) and profile in ('fast', 'production'))
    assert bound.runner.qsa_wmma_enabled is (profile != 'strict')
    assert bound.runner.verify_gr_decode_rows is (profile == 'production')
    assert bound.mtp_adaptive_depth is (profile == 'production')
    assert bound.mtp_eh_prefill is (profile == 'production')
    from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16 import Q5K_VERIFY_GATE_VARIANT
    selection = _selection_map(plan).get(('moe_linear', 'verify_rows_2_4_q5k_gate_up'))
    assert (selection['selected_variant'] == Q5K_VERIFY_GATE_VARIANT) is (profile == 'production')
    assert selection['strict_fallback_variant'] == 'selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out'
    assert bound.runner.verify_q5k_gate is (profile == 'production')
    for key in (('qsa_sparse_attention', 'prefill_h256_page256_sparse_rows_ge16'),
                ('paged_attn_decode', 'qwen4exp_multirow_dense_qsa')):
        variant = _selection_map(plan)[key]['selected_variant']
        assert (variant == 'wmma_f16_masked_prefill_f32') is (profile != 'strict')
    from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa as qsa
    from hipengine.kernels.registry import KernelKey, is_registered

    split = _selection_map(plan)[('qsa_sparse_attention', 'sparse_h256_page256_rows_1_8')]
    assert (split['selected_variant'] == qsa.QSA_SPLIT_VARIANT) is (profile != 'strict')
    assert bound.runner.qsa_flash_prefill_policy.split_sparse is (profile != 'strict')
    assert not bound.ar_direct_c1
    for variant in (qsa.QSA_ORDERED_C1_VARIANT, qsa.QSA_ORDERED_DENSE_C1_VARIANT,
                    qsa.QSA_SPLIT_VARIANT):
        assert is_registered(KernelKey(owner['backend'], 'qsa_sparse_attention', 'bf16_kv', variant))


def _resolve(profile: ExecutionProfile, *, quant: str = QWEN4_EXP_QUANTS[0]):
    return resolve_runtime_profile(
        model=QWEN4_EXP_MODEL,
        backend=QWEN4_EXP_BACKEND,
        quant=quant,
        profile=profile,
    )


@pytest.mark.parametrize(
    "order",
    [(ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION),
     (ExecutionProfile.PRODUCTION, ExecutionProfile.STRICT)],
)
@pytest.mark.parametrize("ambient", [None, "unrelated-manifest"])
def test_manifest_identity_stays_on_each_generator(order, ambient, monkeypatch):
    name = "HIPENGINE_EXECUTION_PROFILE_MANIFEST_SHA256"
    if ambient is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, ambient)
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    owners = []
    for profile in order:
        resolved = _resolve(profile, quant="gguf_ud_q4_k_xl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            generator = resolved.construct_generator(SimpleNamespace)
        owners.append((generator, resolved))
        assert os.environ.get(name) == ambient
        assert name not in profile_ignored_overrides(generator)
        for owner, expected in reversed(owners):
            assert owner.execution_profile_manifest_sha256 == expected.manifest_sha256
            assert owner.execution_profile_manifest == expected.manifest
            assert owner.execution_profile == expected.profile.value


@pytest.mark.parametrize("profile", [ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION])
def test_removed_dense_split_env_has_no_profile_or_manifest_binding(profile, monkeypatch):
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant="gguf_ud_q4_k_xl")
    original_manifest = resolved.manifest_sha256
    name = "HIPENGINE_QWEN4_EXP_Q8_DENSE_SPLIT_LAYERS"
    monkeypatch.setenv(name, "0,1,2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generator = resolved.construct_generator(lambda: SimpleNamespace())
    assert not any("DENSE_SPLIT_LAYERS" in str(w.message) for w in caught)
    assert os.environ[name] == "0,1,2"  # inert legacy value; no runtime reader
    assert name not in profile_ignored_overrides(generator)
    assert _resolve(profile, quant="gguf_ud_q4_k_xl").manifest_sha256 == original_manifest


def test_retired_ds4_mmq_selectors_leave_no_runtime_reader() -> None:
    """The suffixes were superseded; their selectors, layer lists and scratch
    plumbing are gone rather than pinned off."""

    import inspect

    from hipengine.runtime import qwen4_exp_runner

    source = inspect.getsource(qwen4_exp_runner)
    for retired in RETIRED_DS4_MMQ_ENV:
        for line in source.splitlines():
            if retired in line:
                assert "environ" not in line and "getenv" not in line, line
    assert not hasattr(qwen4_exp_runner, "_configure_qwen4_exp_moe_mmq_scratch")
    assert not hasattr(qwen4_exp_runner, "_qwen4_exp_q5_1_mmq_layer_allowed")
    assert not hasattr(qwen4_exp_runner, "_qwen4_exp_q4_k_mmq_layer_allowed")


def _selection_map(resolved):
    return {
        (row["layer"], row["scope"]): row
        for row in resolved.manifest["selections"]
    }


def _enable_historical_q4km_plan_for_structure_test():
    """The Q4_K_M production plan resolves to its own binder."""
    from hipengine import execution_profiles as profiles

    key = profiles.RuntimeProfileKey(
        QWEN4_EXP_MODEL, QWEN4_EXP_BACKEND, "gguf_q4_k_m", ExecutionProfile.PRODUCTION
    )
    plan = profiles._RUNTIME_PROFILE_PLANS[key]
    # The plan is no longer withheld (its 2026-09-30 failure was a retired
    # strict-KL gate), so it resolves to its own production binder.
    assert plan.qualification_failure is None
    assert not _resolve(ExecutionProfile.PRODUCTION).fell_back_to_strict


def test_historical_q4km_manifest_structure_not_qualification() -> None:
    register_gfx1151_kernels(replace=True)
    assert register_qwen4_exp_gfx1151_profiles()
    assert qwen4_exp_gfx1151_profiles_registered()
    _enable_historical_q4km_plan_for_structure_test()

    strict = _resolve(ExecutionProfile.STRICT)
    production = _resolve(ExecutionProfile.PRODUCTION)
    strict_argmax = _selection_map(strict)[
        ("argmax", "qwen4exp_normal_greedy_output")
    ]
    assert strict_argmax["selected_variant"] == "top1_i64"
    assert strict_argmax["strict_fallback_variant"] == "top1_i64"
    strict_qsa = _selection_map(strict)[
        ("paged_attn_decode", "qwen4exp_multirow_dense_qsa")
    ]
    assert strict_qsa["selected_variant"] == "bf16_context_batch_paged_c1_exact_spans"
    assert strict_qsa["strict_fallback_variant"] == "bf16_context_batch_spans"
    strict_gr_up = _selection_map(strict)[
        ("linear+gr_gated_mean", "qwen4exp_rows_gt256_gr_up")
    ]
    assert strict_gr_up["selected_variant"] == "coltile2_branch4_rowbatch4_f32_exact"
    assert strict_gr_up["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    strict_router = _selection_map(strict)[
        ("router_logits", "qwen4exp_multirow_f32_router")
    ]
    assert strict_router["selected_variant"] == "f32_hidden_token_tile4_dense_exact"
    assert strict_router["strict_fallback_variant"] == "f32_hidden"
    strict_gr = _selection_map(strict)[
        ("gr_gated_mean_sigmoid", "all_gr_reads_rows_le256")
    ]
    assert strict_gr["selected_variant"] == "strict"
    assert strict_gr["strict_fallback_variant"] == "strict_unfused"
    strict_q5_m1 = _selection_map(strict)[
        ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q5_1_down")
    ]
    assert strict_q5_m1["selected_variant"].endswith(
        "expertgrid64_bf16_bf16_out"
    )
    assert strict_q5_m1["strict_fallback_variant"].endswith(
        "expertgrid64_bf16_bf16_out"
    )
    strict_q8_grouped = _selection_map(strict)[
        ("linear", "grouped_prefill_rows_lt512_q8_0_expert_down")
    ]
    assert strict_q8_grouped["selected_variant"] == (
        "selected_gemv_bf16_bf16_out"
    )
    assert strict_q8_grouped["strict_fallback_variant"] == (
        "selected_gemv_bf16_bf16_out"
    )
    assert strict.manifest_sha256 == strict.strict_manifest_sha256
    assert production.manifest_sha256 != production.strict_manifest_sha256
    assert not production.fell_back_to_strict
    assert production.manifest["kv_policy"] == "paged_bf16_qsa_index_f32"
    assert production.manifest["graph_policy"] == "request_owned_exact_moe_graph_c1"
    selections = _selection_map(production)
    packed = selections[("linear", "prefill_gdn_qkv_ssm_prepacked_mmq")]
    assert packed["selected_variant"] == "mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out"
    assert packed["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    argmax = selections[("argmax", "qwen4exp_normal_greedy_output")]
    assert argmax["selected_variant"] == "top1_i64"
    assert argmax["strict_fallback_variant"] == "top1_i64"
    assert argmax["evidence_artifact"].endswith("p5-device-argmax.json")
    qsa = selections[("paged_attn_decode", "qwen4exp_multirow_dense_qsa")]
    assert qsa["selected_variant"] == "bf16_context_batch_paged_c1_exact_spans"
    assert qsa["strict_fallback_variant"] == "bf16_context_batch_paged_c1_exact_spans"
    assert qsa["evidence_artifact"].endswith("p4-qsa-dense-fixed256.json")
    gr_up = selections[("linear+gr_gated_mean", "qwen4exp_rows_gt256_gr_up")]
    assert gr_up["selected_variant"] == "coltile2_branch4_rowbatch4_wave_scale_f32_exact"
    assert gr_up["strict_fallback_variant"] == "coltile2_branch4_rowbatch4_f32_exact"
    assert gr_up["evidence_artifact"].endswith("gr-wave-production.json")
    router = selections[("router_logits", "qwen4exp_multirow_f32_router")]
    assert router["selected_variant"] == "f32_hidden_token_tile4_dense_exact"
    assert router["strict_fallback_variant"] == "f32_hidden_token_tile4_dense_exact"
    assert router["evidence_artifact"].endswith("p3-router-f32-tile4.json")
    gr = selections[("gr_gated_mean_sigmoid", "all_gr_reads_rows_le256")]
    assert gr["selected_variant"] == "strict"
    assert gr["strict_fallback_variant"] == "strict"
    assert gr["evidence_artifact"].endswith("p3-gr-sigmoid-mean.json")
    gate = selections[("moe_linear", "prefill_rows_ge2_layers27_47_gate_up")]
    assert gate["selected_variant"] == (
        "selected_dual_wmma_prefill_compact_bf16_bf16_out"
    )
    assert gate["strict_fallback_variant"].startswith(
        "selected_dual_grouped_rowbatch8"
    )
    down = selections[("moe_linear", "prefill_rows_ge2_layers27_47_down")]
    assert down["selected_variant"] == (
        "selected_grouped_wmma_prefill_compact_bf16_bf16_out"
    )
    assert down["evidence_artifact"].endswith(
        "wmma-moe27-production.json"
    )
    q5_m1 = selections[
        ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q5_1_down")
    ]
    assert q5_m1["selected_variant"].endswith(
        "expertgrid64_m1_bf16_bf16_out"
    )
    assert q5_m1["strict_fallback_variant"].endswith(
        "expertgrid64_bf16_bf16_out"
    )
    assert q5_m1["evidence_artifact"].endswith(
        "halo-pf13-production-refresh.json"
    )
    q8_grouped = selections[("linear", "grouped_prefill_rows_lt512_q8_0_expert_down")]
    q8_row4 = selections[("linear", "grouped_prefill_rows_ge512_q8_0_expert_down")]
    assert q8_row4["selected_variant"] == "selected_grouped_row4_register_gemv_bf16_bf16_out"
    assert q8_row4["strict_fallback_variant"] == "selected_gemv_bf16_bf16_out"
    assert q8_grouped["selected_variant"] == (
        "selected_grouped_gemv_bf16_bf16_out"
    )
    assert q8_grouped["strict_fallback_variant"] == (
        "selected_gemv_bf16_bf16_out"
    )
    assert q8_grouped["evidence_artifact"].endswith(
        "halo-pf13-production-refresh.json"
    )
    q8 = selections[("linear", "prefill_policy_qwen4exp_raw_q8_shapes")]
    assert q8["selected_variant"] == (
        "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out"
    )
    assert q8["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    gdn = selections[
        ("gdn_recurrence_norm_gate", "prefill_rows_ge2_layers27_47_gdn")
    ]
    assert gdn["selected_variant"] == "qwen4exp_gdn_tiled16_multi_prefill"
    assert gdn["strict_fallback_variant"] == "qwen4exp_sigmoid_strict_prefill"
    assert gdn["evidence_artifact"].endswith(
        "2026-10-08-qwen4exp-gdn-multicolumn-admission/gate.json"
    )
    dp4a = selections[("linear", "decode_c1_calibrated_q4_dp4a_43_layers")]
    assert dp4a["selected_variant"] == (
        "selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out"
    )
    assert dp4a["strict_fallback_variant"] == (
        "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out"
    )
    assert dp4a["evidence_artifact"].endswith(
        "production-dp4a-safe43-decode.json"
    )


def test_ud_production_binds_the_promoted_gr_dpp_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(
        ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl"
    )
    generator = SimpleNamespace()
    production.binder(generator, production)
    gr_up = _selection_map(production)[
        ("linear+gr_gated_mean", "qwen4exp_rows_gt256_gr_up")
    ]
    assert gr_up["selected_variant"] == (
        "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
    )
    assert gr_up["strict_fallback_variant"] == (
        "coltile2_branch4_rowbatch4_f32_exact"
    )
    assert gr_up["evidence_artifact"].endswith(
        "qwen4exp-gr-dpp-reduction/README.md"
    )
    assert generator.gr_wave_scale is True
    assert "HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE" not in os.environ
    assert generator.gr_dpp_reduction is True
    assert "HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION" not in os.environ


def test_historical_q4km_binder_structure_not_qualification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    _enable_historical_q4km_plan_for_structure_test()
    production = _resolve(ExecutionProfile.PRODUCTION)
    assert production.binder is not None
    configure_calls: list[bool] = []
    fake_runner = SimpleNamespace(
        configure_mmq_prefill_resources=lambda: configure_calls.append(True)
    )
    production_generator = SimpleNamespace(runner=fake_runner)
    # A leftover value for the retired process switch may neither select the
    # leaf nor be overwritten by the binder.
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q51_ROW_PUBLISH", "0")
    # R0146: the grouped-MoE prefill switch is retired, so a leftover value is
    # inert and the binder must not own it any more.
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GROUPED_MOE_PREFILL", "1")
    # Same for the retired GDN peer gate: the owner is the runner's published
    # scope now, so a leftover process value is inert and stays untouched.
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GDN_PEER_PREFILL", "0")
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GROUPED_ROW4_PREFILL", "stale")
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_QSA_H256_WAVE_PREFILL", "stale")
    production.binder(production_generator, production)
    assert configure_calls == [True]
    assert production_generator.production_moe_prefill_enabled is True
    assert fake_runner.production_moe_prefill_enabled is True
    assert PRODUCTION_MOE_PREFILL_ENV not in os.environ
    assert production_generator.gguf_wmma_prefill_enabled is False
    assert fake_runner.gguf_wmma_prefill_enabled is False
    assert os.environ["HIPENGINE_QWEN4_EXP_GROUPED_MOE_PREFILL"] == "1"
    # The exact Q5_K layer-2 owner that replaced the rejected grouped candidate
    # stays production-bound.
    assert production_generator.q5k_iu8_exact_enabled is True
    assert fake_runner.q5k_iu8_exact_enabled is True
    assert "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS" not in os.environ
    assert production_generator.q8_wmma_layer_scope.to_env() == ""
    assert fake_runner.q8_wmma_layer_scope.to_env() == ""
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL" not in os.environ
    assert production_generator.q8_mmq_prefill_enabled is True
    assert fake_runner.q8_mmq_prefill_enabled is True
    assert not hasattr(production_generator, "q8_mmq_attn_gate_enabled")
    # The PF-1 fork-b and Q5_1 down M1 leaves are request-local runner state:
    # the binder selects them without writing a process-wide switch.
    assert fake_runner.q51_down_m1 is True
    assert fake_runner.forkb_grouped_down is True
    assert "HIPENGINE_QWEN4_EXP_PROFILE_Q5_1_DOWN_M1" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_FORKB_GROUPED_DOWN" not in os.environ
    assert production_generator.q5k_row4_prefill is True
    assert fake_runner.q5k_row4_prefill is True
    assert os.environ["HIPENGINE_QWEN4_EXP_GROUPED_ROW4_PREFILL"] == "stale"
    assert production_generator.q4_bundle_prefill is True
    assert fake_runner.q4_bundle_prefill is True
    assert production_generator.iq_grouped_prefill_enabled is True
    assert fake_runner.iq_grouped_prefill_enabled is True
    assert "HIPENGINE_QWEN4_EXP_Q4_BUNDLE_PREFILL" not in os.environ
    assert production_generator.q4_pair_prefill is True
    assert fake_runner.q4_pair_prefill is True
    assert "HIPENGINE_QWEN4_EXP_Q4_PAIR_PREFILL" not in os.environ
    assert production_generator.q8_wave_scale_prefill is True
    assert fake_runner.q8_wave_scale_prefill is True
    assert "HIPENGINE_QWEN4_EXP_Q8_WAVE_SCALE" not in os.environ
    assert production_generator.gr_wave_scale is True
    assert fake_runner.gr_wave_scale is True
    assert "HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE" not in os.environ
    assert production_generator.gr_dpp_reduction is False
    assert fake_runner.gr_dpp_reduction is False
    assert "HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION" not in os.environ
    assert production_generator.q8_mmq_prepack_enabled is True
    assert fake_runner.q8_mmq_prepack_enabled is True
    # The two vector children are request-local runner state: the production
    # binder selects them without writing a process-wide switch.
    assert fake_runner.dense_mmq_raw_vector_enabled is True
    assert fake_runner.dense_mmq_vec4_enabled is True
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_VEC4" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_RAW_VECTOR" not in os.environ
    wave = _selection_map(production)[("linear", "prefill_exact_q8_f32_coltile")]
    assert wave["selected_variant"] == (
        "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out"
    )
    assert wave["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    assert production_generator.q51_pair_prefill is True
    assert fake_runner.q51_pair_prefill is True
    assert "HIPENGINE_QWEN4_EXP_Q51_PAIR_PREFILL" not in os.environ
    assert production_generator.gdn_register_prefill is True
    assert fake_runner.gdn_register_prefill is True
    assert "HIPENGINE_QWEN4_EXP_GDN_REGISTER_PREFILL" not in os.environ
    # The GDN serial owner is request-local runner state published from the
    # plan's own selection, so the binder writes no process-wide switch for it.
    # This historical Q4_K_M production plan carries the non-recovery wide
    # serial scope, so it publishes the wide leaf (the shipped Q4_K_M plan fails
    # its envelope and resolves through the strict binder, which publishes the
    # parent instead).
    assert production_generator.gdn_prefill_variant == (
        "qwen4exp_sigmoid_wave_norm_prefill")
    assert fake_runner.gdn_prefill_variant == (
        "qwen4exp_sigmoid_wave_norm_prefill")
    assert "HIPENGINE_QWEN4_EXP_GDN_WAVE_NORM" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_GDN_PREFILL_VARIANT" not in os.environ
    assert fake_runner.dense_mmq_token64_enabled is True
    assert production_generator.qsa_prefill_head_mode == "quad"
    assert fake_runner.qsa_prefill_head_mode == "quad"
    assert "HIPENGINE_QWEN4_EXP_QSA_HEAD_PAIR" not in os.environ
    raw_q = _selection_map(production)[("linear","prefill_rows_ge512_k2560_n12288_raw_q")]
    assert raw_q["selected_variant"] == "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out"
    assert raw_q["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    gdn = _selection_map(production)[(
        "gdn_recurrence_norm_gate", "prefill_rows_ge2_serial_gdn_hk16_hv48_d128")]
    assert gdn["selected_variant"] == "qwen4exp_sigmoid_wave_norm_prefill"
    assert gdn["strict_fallback_variant"] == "qwen4exp_sigmoid_strict_prefill"
    pair = _selection_map(production)[("moe_linear", "prefill_rows_ge64_lt512_exact_grouped_q5_1_down")]
    assert pair["selected_variant"] == "selected_grouped_prefill_pair2_fold128_bf16_bf16_out"
    assert pair["strict_fallback_variant"] == (
        "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out")
    large_pair = _selection_map(production)[("moe_linear", "prefill_rows_ge512_k640_exact_grouped_q5_1_down")]
    assert large_pair["selected_variant"] == "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out"
    assert large_pair["strict_fallback_variant"] == pair["strict_fallback_variant"]
    assert production_generator.qsa_h256_prefill_mode == "page256"
    assert fake_runner.qsa_h256_prefill_mode == "page256"
    assert os.environ["HIPENGINE_QWEN4_EXP_QSA_H256_WAVE_PREFILL"] == "stale"
    # The Q8_0 down ladder rungs are request-local runner state published from
    # the binder's own fallback policy, so no process key carries them.
    assert production_generator.q8_down_row4_prefill is True
    assert fake_runner.q8_down_row4_prefill is True
    assert production_generator.q8_down_bundle_prefill is True
    assert fake_runner.q8_down_bundle_prefill is True
    # The token-major mapped Q8_0 down owner is request-local runner state
    # published from the binder's own fallback policy, so the binder writes no
    # process-wide switch for it.
    assert "HIPENGINE_QWEN4_EXP_Q8_MAPPED_DOWN" not in os.environ
    assert production_generator.q8_mapped_down is True
    assert fake_runner.q8_mapped_down is True
    # The Q8_0 down register selection is request-local runner state published
    # from the binder's own fallback policy, so the binder writes no
    # process-wide switch for it.
    assert "HIPENGINE_QWEN4_EXP_Q8_DOWN_REGISTER" not in os.environ
    assert production_generator.q8_down_register is True
    assert fake_runner.q8_down_register is True
    mapped = _selection_map(production)[("linear","prefill_rows_ge512_token_major_mapped_q8_down")]
    assert mapped["selected_variant"] == "selected_grouped_row4_register_gemv_bf16_bf16_out"
    assert mapped["strict_fallback_variant"] == "selected_gemv_bf16_bf16_out"
    # The Q5_1 fold ladder rungs are request-local runner state too.
    assert production_generator.q51_fold128_prefill is True
    assert fake_runner.q51_fold128_prefill is True
    assert production_generator.q51_fold_pair_prefill is True
    assert fake_runner.q51_fold_pair_prefill is True
    # The Q5_1 register-cache fallback is request-local runner state published
    # from the binder's own fallback policy, so the binder writes no
    # process-wide switch for it.
    assert "HIPENGINE_QWEN4_EXP_Q51_REGISTER_CACHE" not in os.environ
    assert production_generator.q51_register_cache is True
    assert fake_runner.q51_register_cache is True
    # The Q5_1 row-publish selection is request-local runner state published
    # from the plan's own rows>=512 K640 row, so the binder writes no
    # process-wide switch for it.
    assert production_generator.q51_row_publish is True
    assert fake_runner.q51_row_publish is True
    assert os.environ["HIPENGINE_QWEN4_EXP_Q51_ROW_PUBLISH"] == "0"
    selected = _selection_map(production)
    assert selected[("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q4_gate_up")]["selected_variant"] == (
        "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out")
    assert selected[("moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up")]["selected_variant"] == (
        "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out")
    assert selected[("moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up")]["strict_fallback_variant"] == (
        "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out")
    assert production_generator.q4_iu8_exact_enabled is True
    assert fake_runner.q4_iu8_exact_enabled is True
    assert 'HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT' not in os.environ
    assert selected[("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16")]["selected_variant"] == (
        "strict_h256_head_quad_rows_spans")
    row4 = _selection_map(production)[("linear", "ungrouped_prefill_rows_ge64_q5k_gate_up")]
    assert row4["selected_variant"] == "selected_grouped_row4_gemv_bf16_bf16_out"
    assert row4["strict_fallback_variant"] == "selected_gemv_bf16_bf16_out"
    # The ds4-MMQ MoE suffixes were superseded by the certified WMMA-MoE27
    # route and retired outright; no profile names them any more.
    for retired in RETIRED_DS4_MMQ_ENV:
        assert retired not in os.environ
    # The compact F16 Q4_K gate/up tile pair is request-local runner state, so
    # the binder publishes 16/16 on the carrier instead of a process key.
    assert "HIPENGINE_QWEN4_EXP_Q4_TILE_M" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q4_TILE_N" not in os.environ
    assert production_generator.q4_tile_m == 16
    assert production_generator.q4_tile_n == 16
    assert fake_runner.q4_tile_m == 16
    assert fake_runner.q4_tile_n == 16
    assert production_generator.q4_iu8_prefill_enabled is True
    assert fake_runner.q4_iu8_prefill_enabled is True
    assert 'HIPENGINE_QWEN4_EXP_Q4_IU8_PREFILL' not in os.environ
    assert tuple(map(int, production_generator.q4_iu8_layers.split(','))) == (
        PRODUCTION_Q4_IU8_PREFILL_LAYERS)
    assert fake_runner.q4_iu8_layers == production_generator.q4_iu8_layers
    assert 'HIPENGINE_QWEN4_EXP_Q4_IU8_LAYERS' not in os.environ
    assert production_generator.gdn_colwarps_prefill is True
    assert fake_runner.gdn_colwarps_prefill is True
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_PREFILL" not in os.environ
    assert tuple(map(int, production_generator.gdn_colwarps_layers.split(','))) == (
        PRODUCTION_GDN_COLWARPS_PREFILL_LAYERS)
    assert fake_runner.gdn_colwarps_layers == production_generator.gdn_colwarps_layers
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_LAYERS" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_DECODE_LAYERS" not in os.environ
    assert production_generator.qsa_flash_prefill_policy.enabled is True
    assert tuple(map(int, production_generator.qsa_flash_prefill_policy.layers.split(','))) == (
        PRODUCTION_QSA_FLASH_PREFILL_LAYERS)
    assert fake_runner.qsa_flash_prefill_policy == production_generator.qsa_flash_prefill_policy
    # The GDN peer owner's gate and layer scope are request-local runner state
    # published from the certified scope, so the binder writes no process-wide
    # switch for them and the leftover value above is neither read nor rewritten.
    assert os.environ["HIPENGINE_QWEN4_EXP_GDN_PEER_PREFILL"] == "0"
    assert "HIPENGINE_QWEN4_EXP_GDN_PEER_PREFILL_LAYERS" not in os.environ
    assert production_generator.gdn_peer_prefill_layers == ",".join(
        map(str, PRODUCTION_GDN_PEER_PREFILL_LAYERS)
    )
    assert fake_runner.gdn_peer_prefill_layers == (
        production_generator.gdn_peer_prefill_layers
    )
    # The Q8_0 dense WMMA prefill tile pair is execution-owned runner state
    # too: the plan publishes (64, 32) on the carrier and no process key.
    assert "HIPENGINE_GGUF_Q8_0_WMMA_TILE_M" not in os.environ
    assert "HIPENGINE_GGUF_Q8_0_WMMA_TILE_N" not in os.environ
    assert production_generator.q8_wmma_tiles == (64, 32)
    assert fake_runner.q8_wmma_tiles == (64, 32)
    assert production_generator.q4_dp4a_decode_enabled is True
    assert fake_runner.q4_dp4a_decode_enabled is True
    assert production_generator.q4_dp4a_decode_layers == frozenset(
        PRODUCTION_Q4_DP4A_DECODE_LAYERS)
    assert fake_runner.q4_dp4a_decode_layers == frozenset(
        PRODUCTION_Q4_DP4A_DECODE_LAYERS)
    assert "HIPENGINE_QWEN4_EXP_Q4_DP4A64" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q4_DP4A64_LAYERS" not in os.environ

    def weight(layer: int):
        return SimpleNamespace(
            backend="hip_gfx1151",
            spec=SimpleNamespace(slot_path=f"layers.{layer}.expert_gate"),
        )

    assert not _qwen4_exp_production_moe_prefill_enabled(
        weight(26), rows=256, enabled=True)
    assert _qwen4_exp_production_moe_prefill_enabled(
        weight(27), rows=256, enabled=True)
    assert _qwen4_exp_production_moe_prefill_enabled(
        weight(47), rows=16, enabled=True)
    assert not _qwen4_exp_production_moe_prefill_enabled(
        weight(47), rows=15, enabled=True)

    strict = _resolve(ExecutionProfile.STRICT)
    assert strict.binder is not None
    strict_generator = SimpleNamespace()
    strict.binder(strict_generator, strict)
    assert strict_generator.dense_mmq_token64_enabled is False
    assert strict_generator.dense_mmq_raw_vector_enabled is False
    assert strict_generator.dense_mmq_vec4_enabled is False
    assert strict_generator.production_moe_prefill_enabled is False
    assert PRODUCTION_MOE_PREFILL_ENV not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS" not in os.environ
    assert strict_generator.q8_wmma_layer_scope.to_env() == ""
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL" not in os.environ
    assert strict_generator.q8_mmq_prefill_enabled is False
    assert not hasattr(strict_generator, "q8_mmq_attn_gate_enabled")
    assert strict_generator.q51_down_m1 is False
    assert strict_generator.forkb_grouped_down is False
    assert "HIPENGINE_QWEN4_EXP_PROFILE_Q5_1_DOWN_M1" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_FORKB_GROUPED_DOWN" not in os.environ
    assert strict_generator.q5k_row4_prefill is False
    assert os.environ["HIPENGINE_QWEN4_EXP_GROUPED_ROW4_PREFILL"] == "stale"
    assert strict_generator.q4_bundle_prefill is False
    assert strict_generator.iq_grouped_prefill_enabled is False
    assert "HIPENGINE_QWEN4_EXP_Q4_BUNDLE_PREFILL" not in os.environ
    assert strict_generator.q4_pair_prefill is False
    assert "HIPENGINE_QWEN4_EXP_Q4_PAIR_PREFILL" not in os.environ
    assert strict_generator.q8_wave_scale_prefill is False
    assert "HIPENGINE_QWEN4_EXP_Q8_WAVE_SCALE" not in os.environ
    assert strict_generator.gr_wave_scale is False
    assert "HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE" not in os.environ
    assert strict_generator.q8_mmq_prepack_enabled is False
    assert strict_generator.q8_down_row4_prefill is False
    assert strict_generator.q8_down_bundle_prefill is False
    assert "HIPENGINE_QWEN4_EXP_Q8_MAPPED_DOWN" not in os.environ
    assert strict_generator.q8_mapped_down is False
    assert "HIPENGINE_QWEN4_EXP_Q8_DOWN_REGISTER" not in os.environ
    assert strict_generator.q8_down_register is False
    assert strict_generator.q51_fold128_prefill is False
    assert strict_generator.q51_fold_pair_prefill is False
    assert "HIPENGINE_QWEN4_EXP_Q51_REGISTER_CACHE" not in os.environ
    assert strict_generator.q51_register_cache is False
    assert strict_generator.q51_row_publish is False
    assert os.environ["HIPENGINE_QWEN4_EXP_Q51_ROW_PUBLISH"] == "0"
    assert strict_generator.q51_pair_prefill is False
    assert "HIPENGINE_QWEN4_EXP_Q51_PAIR_PREFILL" not in os.environ
    assert strict_generator.gdn_register_prefill is False
    assert "HIPENGINE_QWEN4_EXP_GDN_REGISTER_PREFILL" not in os.environ
    assert strict_generator.gdn_prefill_variant is None
    assert "HIPENGINE_QWEN4_EXP_GDN_WAVE_NORM" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_GDN_PREFILL_VARIANT" not in os.environ
    assert strict_generator.qsa_prefill_head_mode == "parent"
    assert "HIPENGINE_QWEN4_EXP_QSA_HEAD_PAIR" not in os.environ
    assert strict_generator.qsa_h256_prefill_mode == "parent"
    assert os.environ["HIPENGINE_QWEN4_EXP_QSA_H256_WAVE_PREFILL"] == "stale"
    for retired in RETIRED_DS4_MMQ_ENV:
        assert retired not in os.environ
    # The retired peer gate keeps the leftover value the production bind above
    # put in the environment; the strict binder neither reads nor rewrites it,
    # and the runner carries no scope.
    assert os.environ["HIPENGINE_QWEN4_EXP_GDN_PEER_PREFILL"] == "0"
    assert strict_generator.gdn_peer_prefill_layers is None
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_DECODE_LAYERS" not in os.environ
    assert strict_generator.q4_dp4a_decode_enabled is False
    assert strict_generator.q4_dp4a_decode_layers == frozenset()
    assert "HIPENGINE_QWEN4_EXP_Q4_DP4A64" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q4_DP4A64_LAYERS" not in os.environ
    assert not _qwen4_exp_production_moe_prefill_enabled(
        weight(47), rows=256,
        enabled=strict_generator.production_moe_prefill_enabled)


@pytest.mark.parametrize("profile", [ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION, ExecutionProfile.FAST])
def test_ud_q4_decode_binding_matches_the_manifest_after_numerical_repair(profile):
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant="gguf_ud_q4_k_xl")
    generator = resolved.construct_generator(lambda: SimpleNamespace())
    decode = _selection_map(resolved)[("linear", "decode_c1_calibrated_q4_dp4a_43_layers")]
    assert decode["selected_variant"] == "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out"
    assert generator.q4_dp4a_decode_enabled is False
    expected_layers = (
        frozenset()
        if profile == ExecutionProfile.STRICT
        else frozenset(PRODUCTION_Q4_DP4A_DECODE_LAYERS)
    )
    assert generator.q4_dp4a_decode_layers == expected_layers
    assert "HIPENGINE_QWEN4_EXP_Q4_DP4A64" not in os.environ
    if profile != ExecutionProfile.STRICT:
        # Repair the decode operation, not the complete production composition.
        assert generator.routed_f16_enabled is True
        assert generator.q8_dense_wide_policy.enabled is True
        assert generator.qsa_wmma_enabled is True
        # The Q5_1 row-publish publication is the fallback selection for its
        # scope, not the owner that runs: the routed F16 WMMA down owns it, the
        # exact iu8 down sits behind it, and the pair2 chain's own gate is on.
        # A diagnostic arm closes the first two for the counted leaf to launch.
        assert generator.q51_iu8_exact_enabled is True
        assert "HIPENGINE_QWEN4_EXP_Q51_IU8_EXACT" not in os.environ
        # The pair2 chain's own gate is runner state now, published by every
        # plan; no process key carries it.
        assert generator.q51_exact_grouped_down is True
        assert "HIPENGINE_QWEN4_EXP_EXACT_GROUPED_DOWN" not in os.environ


def test_shipped_ud_plan_publishes_the_production_row_publish_fallback() -> None:
    """The row-publish publication must not narrow to the manifest row.

    The shipped F16 plan replaced the Q5_1 row-publish row with the newer
    routed F16 owner, so the row no longer names the fallback. The retired
    switch was bound production-only, so the effective fallback publication
    stays True on a production plan; otherwise the pair2 chain's row-publish
    sibling is unreachable and the arm measures the register-cache parent.
    """

    from hipengine.kernels.registry import KernelKey
    from hipengine.runtime import qwen4_exp_runner as runner

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    generator = resolved.construct_generator(lambda: SimpleNamespace())
    row = next(
        selection for selection in resolved.manifest["selections"]
        if selection["layer"] == "moe_linear"
        and selection["scope"]
        == "prefill_rows_ge512_k640_exact_grouped_q5_1_down"
    )
    assert row["selected_variant"] == "selected_routed_f16_wmma_prefill_bf16_bf16_out"
    assert generator.q51_row_publish is True
    # Through the runtime pair2 selector that publication is the row-publish
    # sibling of the register-cache owner.
    parent = KernelKey(
        "hip_gfx1151", "moe_linear", "gguf_q5_1",
        "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out")
    assert runner._qwen4_exp_q51_row_publish_key(
        parent, rows=1024, in_features=640,
        published=generator.q51_row_publish,
    ).variant == "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out"
    # And a c1 runner cloned from that generator carries the same decision.
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    assert clone.q51_row_publish is True


def test_shipped_ud_plan_publishes_the_production_register_cache_fallback() -> None:
    """The register-cache fallback must survive the plan's routed-F16 row.

    The shipped plan replaced the pair2 down row with the newer routed F16
    owner, so the row no longer names the register-cache leaf. The retired
    switch was bound production-only, so the effective publication stays True
    on a production plan, where it is the parent the published row-publish
    sibling builds on; the strict binder publishes False.
    """

    from hipengine.kernels.registry import KernelKey
    from hipengine.runtime import qwen4_exp_runner as runner

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    generator = resolved.construct_generator(lambda: SimpleNamespace())
    row = next(
        selection for selection in resolved.manifest["selections"]
        if selection["layer"] == "moe_linear"
        and selection["scope"]
        == "prefill_rows_ge512_k640_exact_grouped_q5_1_down"
    )
    assert row["selected_variant"] == "selected_routed_f16_wmma_prefill_bf16_bf16_out"
    assert generator.q51_register_cache is True
    assert "HIPENGINE_QWEN4_EXP_Q51_REGISTER_CACHE" not in os.environ
    # Through the runtime selector that publication moves the folded-pair parent
    # to the register-cache leaf, which the row-publish sibling then builds on.
    parent = KernelKey(
        "hip_gfx1151", "moe_linear", "gguf_q5_1",
        "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out")
    leaf = runner._qwen4_exp_q51_register_cache_key(
        parent, rows=1024, in_features=640,
        published=generator.q51_register_cache,
    )
    assert leaf.variant == "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out"
    assert runner._qwen4_exp_q51_row_publish_key(
        leaf, rows=1024, in_features=640,
        published=generator.q51_row_publish,
    ).variant == "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out"
    # And a c1 runner cloned from that generator carries the same decision.
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    assert clone.q51_register_cache is True


def test_shipped_ud_plan_publishes_the_production_down_register_fallback() -> None:
    """The down-register publication must not narrow to either manifest row.

    The shipped plan replaced the sorted chain's row
    (``grouped_prefill_rows_ge512_q8_0_expert_down``) with the routed F16 owner
    while the mapped row still names the register leaf, so the manifest cannot
    carry one decision for both paths. The retired switch was bound
    production-only, so the effective fallback publication stays True on a
    production plan and both MoE paths select the register owner.
    """

    from hipengine.kernels.registry import KernelKey
    from hipengine.runtime import qwen4_exp_runner as runner

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    generator = resolved.construct_generator(lambda: SimpleNamespace())
    selections = _selection_map(resolved)
    sorted_row = selections[
        ("linear", "grouped_prefill_rows_ge512_q8_0_expert_down")]
    mapped_row = selections[
        ("linear", "prefill_rows_ge512_token_major_mapped_q8_down")]
    # The sorted chain's row now names its preemptor; the mapped row still names
    # the register leaf. One published value has to serve both.
    assert sorted_row["selected_variant"] == (
        "selected_routed_f16_wmma_prefill_bf16_bf16_out")
    assert mapped_row["selected_variant"] == (
        "selected_grouped_row4_register_gemv_bf16_bf16_out")
    assert generator.q8_down_register is True
    assert generator.q8_mapped_down is True
    assert "HIPENGINE_QWEN4_EXP_Q8_DOWN_REGISTER" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q8_MAPPED_DOWN" not in os.environ
    bundle = KernelKey(
        "hip_gfx1151", "linear", "gguf_q8_0",
        "selected_grouped_row4_bundle_gemv_bf16_bf16_out")
    assert runner._qwen4_exp_q8_down_register_key(
        bundle, rows=1024, in_features=640,
        published=generator.q8_down_register,
    ).variant == "selected_grouped_row4_register_gemv_bf16_bf16_out"
    # The token-major mapped path resolves the same bundle key from the map it
    # built on this call, so the one mapped publication admits it.
    assert runner._qwen4_exp_mapped_down_key(
        backend="hip_gfx1151", quant="gguf_q8_0", rows=1024, map_ready=True,
        published=generator.q8_mapped_down,
    ).variant == "selected_grouped_row4_bundle_gemv_bf16_bf16_out"
    # And a c1 runner cloned from that generator carries the same decisions.
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    assert clone.q8_down_register is True
    assert clone.q8_mapped_down is True


def test_qwen4_exp_profiles_cover_both_registered_quant_names() -> None:
    register_qwen4_exp_gfx1151_profiles()
    for quant in QWEN4_EXP_QUANTS:
        for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION):
            resolved = _resolve(profile, quant=quant)
            assert resolved.manifest["quant"] == quant


def test_qwen4_35b_strict_binds_exact_experts_and_sparse_decode() -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.STRICT, quant=QWEN4_35B_A3B_QUANT)
    owner = SimpleNamespace(runner=SimpleNamespace())
    resolved.binder(owner, resolved)
    assert owner.runner.q5k_row4_prefill
    assert owner.runner.qsa_ordered_decode and owner.runner.qsa_ordered_decode_v2
    assert not owner.runner.routed_f16_enabled
    rows = {(row['scope'], row['registry_quant']): row for row in resolved.manifest['selections']}
    fixed_router = rows['prefill_rows_33_4096_k2048_e256_vector_router', 'f32']
    assert fixed_router['selected_variant'] == 'f32_hidden_k2048_e256_vector_dpp_exact'
    assert fixed_router['strict_fallback_variant'] == owner.runner.router_producer_variant == 'f32_hidden_token_tile4_dense_exact'
    q4_gate = rows['qwen4exp_c1_q4k_fused_gate_up_k2048', 'gguf_q4_k']
    assert q4_gate['selected_variant'] == 'selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out'
    assert q4_gate['strict_fallback_variant'] == 'selected_dual_silu_logical128_t64_gemv_bf16_bf16_out'
    q5_gate = rows['qwen4exp_c1_q5k_gate_up_k2048', 'gguf_q5_k']
    assert q5_gate['selected_variant'] == 'selected_k2048_block_t32_decode_bf16_bf16_out'
    assert q5_gate['strict_fallback_variant'] == 'selected_k2048_dpp_decode_bf16_bf16_out'
    q5_down = rows['prefill_rows_ge64_exact_grouped_down_gguf_q5_k', 'gguf_q5_k']
    assert q5_down['selected_variant'] == 'selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out'
    assert q5_down['strict_fallback_variant'] == 'selected_grouped_k512_col4_gemv_bf16_bf16_out'
    q5_bulk = rows['prefill_sorted_compact_rows_ge8192_exact_grouped_down_q5_k', 'gguf_q5_k']
    assert q5_bulk['selected_variant'] == 'selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out'
    assert q5_bulk['strict_fallback_variant'] == q5_down['selected_variant']
    q6_down = rows['prefill_rows_ge64_exact_grouped_down_gguf_q6_k', 'gguf_q6_k']
    assert q6_down['selected_variant'] == 'selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out'
    assert q6_down['strict_fallback_variant'] == 'selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out'
    assert rows['qwen4exp_c1_h256_indexed_sparse_decode_v2', 'bf16_kv']['selected_variant'] == 'strict_ordered_three_pass_v2_spans'


def test_qwen4_35b_strict_binds_bf16_rowtile_to_runner_and_clone():
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.STRICT, quant=QWEN4_35B_A3B_QUANT)
    generator = SimpleNamespace(runner=SimpleNamespace())
    resolved.binder(generator, resolved)
    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    variant = "k2048_rowtile8_col2_f32_hidden_f32_out"
    for runner in (generator.runner, clone):
        assert dict(runner.dense_f16_gemm_variants) == {"bf16": variant}
    row = _selection_map(resolved)[("dense_gemv", "prefill_rows_512_4096_k2048_dense_bf16")]
    assert row["strict_fallback_variant"] == "k2048_rowtile8_f32_hidden_f32_out"


def test_qwen4_35b_strict_binds_page256_sparse_prefill_to_all_runners():
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.STRICT, quant=QWEN4_35B_A3B_QUANT)
    generator = SimpleNamespace(runner=SimpleNamespace())
    resolved.binder(generator, resolved)
    assert generator.runner.qsa_h256_prefill_mode == "page256"
    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    assert clone.qsa_h256_prefill_mode == "page256"
    assert generator.runner.qsa_prefill_head_mode == clone.qsa_prefill_head_mode == "quad16"
    assert not generator.qsa_wmma_enabled
    rows = _selection_map(resolved)
    base = rows[("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16")]
    assert base["selected_variant"] == "strict_h256_page256_wave_rows_spans"
    grouped = rows[("qsa_sparse_attention", "prefill_h256_page256_q16_kv2_quad")]
    assert grouped["selected_variant"] == "strict_h256_head_quad_rows_spans"
    assert grouped["strict_fallback_variant"] == base["selected_variant"]
    long_quad = rows[("qsa_sparse_attention", "prefill_h256_page256_q16_kv2_quad_stride2051_rows_ge1024")]
    assert long_quad["selected_variant"] == "strict_h256_head_quad_single_exp_rows_spans"
    assert long_quad["strict_fallback_variant"] == grouped["selected_variant"]


def test_qwen4_35b_strict_binds_exact_integer_and_wave_scale_prefill(monkeypatch):
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q5_K_IU8_EXACT", "0")
    resolved = _resolve(ExecutionProfile.STRICT, quant=QWEN4_35B_A3B_QUANT)
    generator = SimpleNamespace(runner=SimpleNamespace())
    resolved.binder(generator, resolved)
    clone = _inherit_lane_decisions(generator, SimpleNamespace())
    for owner in (generator, generator.runner, clone):
        assert owner.q5k_iu8_exact_enabled and owner.q8_wave_scale_prefill
        assert owner.raw_prefill_policy.variant == "coltile8_wave_scale_fixed_group4_stage"
        assert owner.gr_dpp_reduction
        assert owner.q5k_row4_prefill  # rollback keeps the exact row4 parent
        assert not owner.routed_f16_enabled
    assert os.environ["HIPENGINE_QWEN4_EXP_Q5_K_IU8_EXACT"] == "0"
    rows = _selection_map(resolved)
    assert rows["moe_linear", "prefill_rows_ge2_q5k_gate_up_exact_repair"]["selected_variant"] == (
        "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
    )
    assert rows["linear", "prefill_policy_qwen4exp_raw_q8_shapes"]["selected_variant"] == (
        "coltile8_rowbatch4_wave_scale_f32_f32_out"
    )
    assert rows["linear", "prefill_qwen4_35b_dense_q8_complete_tiles"]["selected_variant"] == (
        "coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
    )
    assert rows["linear+gr_gated_mean", "qwen4exp_rows_gt256_gr_up"]["selected_variant"] == (
        "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
    )
    assert rows["linear", "prefill_qwen4_35b_dense_q8_k512_or_k4096_n2048"]["selected_variant"] == (
        "coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out"
    )
    assert rows["linear", "prefill_qwen4_35b_large_dense_q8_k2048_n8192"]["selected_variant"] == (
        "coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out"
    )
    gr_prefill = rows["linear+gr_gated_mean", "prefill_qwen4_35b_gr_up_k256_full_rows"]
    assert gr_prefill["selected_variant"] == "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32_exact"
    assert gr_prefill["strict_fallback_variant"] == "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32_exact"
    stage = rows["linear", "prefill_qwen4_35b_dense_q8_k2048_complete_32_rows"]
    assert stage["selected_variant"] == "coltile8_rowbatch8_dpp_block_stage4_f32_f32_out"
    assert stage["strict_fallback_variant"] == rows["linear", "prefill_qwen4_35b_dense_q8_complete_tiles"]["selected_variant"]
    neighbor = _resolve(ExecutionProfile.STRICT, quant="gguf_q4_k_m")
    other = SimpleNamespace(runner=SimpleNamespace())
    neighbor.binder(other, neighbor)
    assert not other.runner.q5k_iu8_exact_enabled and not other.runner.q8_wave_scale_prefill
    assert other.runner.raw_prefill_policy.variant == "coltile8"
    assert not other.runner.gr_dpp_reduction


def test_qwen4_35b_vocab_head_uses_the_registered_single_row_variant(monkeypatch):
    from hipengine.generation.qwen4_exp_profiles import register_qwen4_exp_gfx1100_profiles
    from hipengine.runtime import qwen4_exp_runner as runner
    from hipengine.runtime.qwen4_exp_runner import qwen4_exp_lm_head_variant

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.STRICT, quant=QWEN4_35B_A3B_QUANT)
    row = _selection_map(resolved)[("linear", "qwen4exp_single_row_vocab_projection")]
    weight = SimpleNamespace(backend="hip_gfx1151", spec=SimpleNamespace(
        layout="raw_gguf", quant_key="gguf_q6_k",
    ))
    assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248320) == row["selected_variant"]
    assert row["selected_variant"] == "vocab_pack8_k2048_pair_dpp_f32_f32_out"
    assert row["strict_fallback_variant"] == "vocab_pack8_gemv_f32_f32_out"
    weight.backend = "hip_gfx1100"
    register_qwen4_exp_gfx1100_profiles()
    assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248320) == row["selected_variant"]
    # Exercise fallback independently of which backend packages ran earlier.
    registered = runner.is_registered
    with monkeypatch.context() as patch:
        patch.setattr(runner, "is_registered", lambda key: (
            key.variant != row["selected_variant"] and registered(key)
        ))
        assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248320) == row["strict_fallback_variant"]
    for count in range(2, 9):
        assert qwen4_exp_lm_head_variant(weight, count, 2048, 248320) == 'vocab_verify_pair_dpp_f32_f32_out'
    for count in (0, 9):
        assert qwen4_exp_lm_head_variant(weight, count, 2048, 248320) is None
    assert qwen4_exp_lm_head_variant(weight, 3, 2048, 248319) is None
    # Refresh aliases after the discrete keys exist, not only before them.
    register_gfx1151_kernels(replace=True)
    weight.backend = "hip_gfx1151"
    assert qwen4_exp_lm_head_variant(weight, 2, 2048, 248320) is None
    assert qwen4_exp_lm_head_variant(weight, 1, 2560, 248320) is None
    assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248319) is None
    weight.spec.layout = "dense_bf16"
    assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248320) is None
    weight.spec.layout = "raw_gguf"
    weight.backend = "unregistered_backend"
    assert qwen4_exp_lm_head_variant(weight, 1, 2048, 248320) is None


def test_binder_reports_a_pre_binder_value_it_discards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ignored ambient route values remain observable on their bound owner."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION)
    assert production.binder is not None
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS", "32,33,34")

    generator = SimpleNamespace(runner=None)
    production.binder(generator, production)

    # The ambient value is not a process-owned binding any more, so the binder
    # leaves it untouched and publishes the empty scope as owner state.
    assert os.environ["HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS"] == "32,33,34"
    assert generator.q8_wmma_layer_scope.to_env() == ""
    assert profile_ignored_overrides(generator)["HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS"] == (
        "32,33,34",
        "",
    )


def test_binder_ignores_retired_error_control_and_reports_on_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION)
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS", "0-47")
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_PREBINDER_CONFLICT", "error")
    owner = SimpleNamespace(runner=None)
    production.binder(owner, production)
    assert profile_ignored_overrides(owner)["HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS"] == (
        "0-47", "")


def test_binder_does_not_report_its_own_previous_bind_as_a_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict-then-production binding in one process is normal."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    strict = _resolve(ExecutionProfile.STRICT)
    production = _resolve(ExecutionProfile.PRODUCTION)
    assert strict.binder is not None and production.binder is not None

    strict.binder(SimpleNamespace(runner=None), strict)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        owner = SimpleNamespace(runner=None)
        production.binder(owner, production)
    assert profile_ignored_overrides(owner) == {}


def test_production_binds_the_certified_q8_dense_wide_prefill_scope() -> None:
    """UD-Q4_K_XL binds the dense-wide route at every layer.

    Layers 13-47 were certified on their own in
    benchmarks/results/2026-10-04-qwen4exp-dense-wide-13-47-frontier/; the
    complete F16 route composition, which extends the window to layer 0, is
    gated in benchmarks/results/2026-10-14-qwen4exp-fast-composition-gate-2/.
    The previous f16 WMMA scope stays disabled rather than competing with
    dense-wide on the same shapes.
    """

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    assert production.binder is not None

    generator = SimpleNamespace(runner=None)
    production.binder(generator, production)

    assert PRODUCTION_Q8_DENSE_WIDE_PREFILL_LAYERS == tuple(range(13, 48))
    assert generator.q8_dense_wide_policy.enabled is True
    assert generator.q8_dense_wide_policy.layers == frozenset(range(48))
    assert not hasattr(generator, "norm_f16_publication_enabled")
    # The f16 WMMA dense route is retired at this scope for this quant; the
    # selector and its env var stay available for explicit opt-in and gating.
    assert PRODUCTION_Q8_WMMA_PREFILL_LAYERS == tuple(range(16, 48))
    assert "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS" not in os.environ
    assert generator.q8_wmma_layer_scope.to_env() == ""


@pytest.mark.parametrize("profile,quant", [
    (ExecutionProfile.PRODUCTION, "gguf_ud_q4_k_xl"),
    (ExecutionProfile.STRICT, "gguf_ud_q4_k_xl"),
    (ExecutionProfile.PRODUCTION, "gguf_q4_k_m"),
])
def test_retired_norm_publication_has_no_manifest_or_binding(profile, quant, monkeypatch):
    monkeypatch.setenv(NORM_F16_PUBLICATION_ENV, "1")
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant=quant)
    assert not any(row["scope"] == "prefill_rows4096_branches4_h2560_hc_down_layers13_47"
                   for row in resolved.manifest["selections"])
    generator = SimpleNamespace(runner=None)
    resolved.binder(generator, resolved)
    assert not hasattr(generator, "norm_f16_publication_enabled")


def test_strict_leaves_the_q8_dense_prefill_scopes_empty() -> None:
    """Strict keeps the exact coltile chain on every layer."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    assert strict.binder is not None

    generator = SimpleNamespace(runner=None)
    strict.binder(generator, strict)

    assert "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS" not in os.environ
    assert generator.q8_wmma_layer_scope.to_env() == ""
    assert generator.q8_dense_wide_policy.enabled is False
    assert generator.q8_dense_wide_policy.layers is None
    assert not hasattr(generator, "norm_f16_publication_enabled")


# DP-2 loans one F16 staging plane to two immediate consumers of the wide route.
# Binding cannot widen the scope: admission still reads the backend policy.
_DP2_K, _DP2_NA, _DP2_NB = 2560, 10240, 6144
_DP2_KEY = KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "dense_wide256_f16in_f32_f32_out")


def _dp2_weight(role: str, ptr: int, n: int, *, layer: int = 24):
    return SimpleNamespace(
        backend=_DP2_KEY.backend,
        spec=SimpleNamespace(
            layout="raw_gguf",
            quant_key=_DP2_KEY.quant,
            slot_path=f"layers.{layer}.{role}",
            source=SimpleNamespace(shape=(n, _DP2_K)),
        ),
        allocation=lambda _: SimpleNamespace(
            tensor=SimpleNamespace(ptr=ptr),
            buffer=SimpleNamespace(nbytes=n * (_DP2_K // 32) * 34),
        ),
    )


def _dp2_pair_admitted(monkeypatch, decision: bool, *, layer: int = 24, rows: int = 4096,
                       pair=("attn_qkv", "attn_gate", _DP2_NA, _DP2_NB)) -> bool:
    """Open the scope the runner opens around one ordered projection pair."""

    monkeypatch.setattr(linear, "_wide_f16_consumer_key", lambda *a, **kw: _DP2_KEY)
    weight_a = _dp2_weight(pair[0], 5 << 32, pair[2], layer=layer)
    weight_b = _dp2_weight(pair[1], 6 << 32, pair[3], layer=layer)
    with linear.wide_f16_pair_session(decision), linear.wide_f16_activation_session(
        workspace_ptr=1 << 32, workspace_nbytes=4096 * _DP2_K * 2,
    ):
        with linear.wide_f16_activation_pair(
            weight_a, weight_b, 2 << 32, 3 << 32, 4 << 32,
            rows=rows, in_features=_DP2_K, out_features_a=pair[2],
            out_features_b=pair[3], stream=7, runtime=object(),
        ) as loan:
            return loan is not None


@pytest.mark.parametrize("profile,quant,enabled", [
    (ExecutionProfile.PRODUCTION, "gguf_ud_q4_k_xl", True),
    (ExecutionProfile.STRICT, "gguf_ud_q4_k_xl", False),
    (ExecutionProfile.PRODUCTION, "gguf_q4_k_m", False),
    (ExecutionProfile.FAST, "gguf_ud_q4_k_xl", False),
])
def test_dp2_pair_is_bound_only_for_ud_production(profile, quant, enabled):
    """The wide route's lane owns the loan; every other profile keeps parent."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant=quant)
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert runner.dense_f16_pair_enabled is enabled
    assert generator.dense_f16_pair_enabled is enabled
    # The decision is request-local: no process-wide switch may appear for it.
    assert DP2_PAIR_ENV not in os.environ


def test_dp2_pair_binding_reaches_a_runner_built_after_the_bind():
    """The generator carries the decision; late c1 runners inherit it."""

    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    generator = SimpleNamespace(runner=None)
    production.binder(generator, production)
    assert generator.dense_f16_pair_enabled is True
    assert generator.qsa_prefill_head_mode == "quad"
    late = _inherit_lane_decisions(generator, SimpleNamespace())
    assert late.dense_f16_pair_enabled is True
    assert late.dense_mmq_token64_enabled is True
    assert late.dense_mmq_raw_vector_enabled is True
    assert late.dense_mmq_vec4_enabled is True
    assert late.qsa_prefill_head_mode == "quad"

    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    strict.binder(generator, strict)
    assert generator.dense_f16_pair_enabled is False
    assert generator.qsa_prefill_head_mode == "parent"
    strict_late = _inherit_lane_decisions(generator, SimpleNamespace())
    assert strict_late.dense_f16_pair_enabled is False
    assert strict_late.dense_mmq_token64_enabled is False
    assert strict_late.dense_mmq_raw_vector_enabled is False
    assert strict_late.dense_mmq_vec4_enabled is False
    assert strict_late.qsa_prefill_head_mode == "parent"

    # An unbound generator keeps the parent route for anything cloned from it.
    unbound = _inherit_lane_decisions(SimpleNamespace(), SimpleNamespace())
    assert unbound.dense_f16_pair_enabled is False
    assert unbound.dense_mmq_token64_enabled is False
    assert unbound.dense_mmq_raw_vector_enabled is False
    assert unbound.dense_mmq_vec4_enabled is False
    assert unbound.qsa_prefill_head_mode == "parent"


@pytest.mark.parametrize("profile,quant,expected", [
    # Production lanes publish the four-head fallback grouping, and the fast
    # route shares this binder.
    (ExecutionProfile.PRODUCTION, "gguf_ud_q4_k_xl", "quad"),
    (ExecutionProfile.FAST, "gguf_ud_q4_k_xl", "quad"),
    # This plan falls back to the strict binder, whose selections keep the
    # single-head parent.
    (ExecutionProfile.PRODUCTION, "gguf_q4_k_m", "quad"),
    (ExecutionProfile.STRICT, "gguf_ud_q4_k_xl", "parent"),
])
def test_qsa_prefill_head_mode_follows_the_binder_scope(profile, quant, expected):
    """The binder publishes the retired switch's own scope, not a manifest row.

    The resolved manifest names the WMMA owner for this scope, so deriving the
    mode from it would publish ``parent`` on the lane that publishes ``quad``.
    """

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant=quant)
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert generator.qsa_prefill_head_mode == expected
    assert runner.qsa_prefill_head_mode == expected
    assert "HIPENGINE_QWEN4_EXP_QSA_HEAD_PAIR" not in os.environ


@pytest.mark.parametrize('profile', [ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION])
def test_raw_prefill_profile_policy_ignores_ambient_and_reaches_late_runner(monkeypatch, profile):
    from hipengine.runtime.qwen4_exp_runner import RawPrefillPolicy
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    monkeypatch.setenv('HIPENGINE_QWEN4_EXP_RAW_ROWBATCH', 'invalid')
    monkeypatch.setenv('HIPENGINE_QWEN4_EXP_RAW_VARIANT', 'invalid')
    resolved = _resolve(profile, quant='gguf_ud_q4_k_xl')
    generator = SimpleNamespace(runner=SimpleNamespace())
    resolved.binder(generator, resolved)
    assert generator.raw_prefill_policy == RawPrefillPolicy(32, 'coltile8')
    assert generator.runner.raw_prefill_policy is generator.raw_prefill_policy
    late = _inherit_lane_decisions(generator, SimpleNamespace())
    assert late.raw_prefill_policy is generator.raw_prefill_policy
    assert os.environ['HIPENGINE_QWEN4_EXP_RAW_ROWBATCH'] == 'invalid'
    assert os.environ['HIPENGINE_QWEN4_EXP_RAW_VARIANT'] == 'invalid'


@pytest.mark.parametrize(
    "profile,enabled",
    [
        (ExecutionProfile.STRICT, False),
        (ExecutionProfile.PRODUCTION, True),
        (ExecutionProfile.FAST, False),
    ],
)
def test_gfx1151_profile_publishes_verify_decode_rows(profile, enabled):
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant="gguf_ud_q4_k_xl")
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert generator.verify_gr_decode_rows is enabled
    assert runner.verify_gr_decode_rows is enabled



@pytest.mark.parametrize(
    ("profile", "enabled"),
    (
        (ExecutionProfile.STRICT, False),
        (ExecutionProfile.PRODUCTION, True),
        (ExecutionProfile.FAST, False),
    ),
)
def test_gfx1151_profile_publishes_routed_f16_work_queue(profile, enabled):
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant="gguf_ud_q4_k_xl")
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert generator.routed_f16_work_queue is enabled
    assert runner.routed_f16_work_queue is enabled


def test_non_ud_production_bind_keeps_the_original_publication():
    """The retired switch published quad for every production bind.

    The arithmetic-recovery sweep that clears the flag is guarded by the UD
    quant and the restoration pass republishes the same value for it, so a
    production bind whose plan names another quant also published quad. Pinning
    the non-UD production scope here keeps a future narrowing to "UD only" a
    deliberate decision instead of a silent widening or regression.
    """

    import dataclasses

    from hipengine.generation.qwen4_exp_profiles import _production_binder

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    assert resolved.manifest["quant"] == "gguf_ud_q4_k_xl"
    non_ud = dataclasses.replace(
        resolved, manifest={**resolved.manifest, "quant": "gguf_q4_k_m"})
    for plan in (resolved, non_ud):
        runner = SimpleNamespace()
        generator = SimpleNamespace(runner=runner)
        _production_binder(generator, plan)
        assert generator.qsa_prefill_head_mode == "quad"
        assert runner.qsa_prefill_head_mode == "quad"
        assert "HIPENGINE_QWEN4_EXP_QSA_HEAD_PAIR" not in os.environ


def test_no_plan_declares_the_diagnostic_pair_leaf():
    """The four-head leaf is declared; ``pair`` is diagnostic-only.

    The UD lane's resolved manifest names the WMMA owner for the same scope, so
    this checks the selection sets rather than the resolved row. ``pair`` must
    stay undeclared: publishing it would silently change what production
    measures.
    """

    from hipengine.generation.qwen4_exp_profiles import (
        _production_selections,
        _strict_selections,
    )

    declared = {
        selection.selected_variant
        for selections in (
            _production_selections(),
            _production_selections(recovery=True),
            _strict_selections(),
            _strict_selections(recovery=True),
        )
        for selection in selections
    }
    assert "strict_h256_head_quad_rows_spans" in declared
    assert "strict_h256_head_pair_rows_spans" not in declared


@pytest.mark.parametrize("profile,quant,enabled", [
    (ExecutionProfile.PRODUCTION, "gguf_ud_q4_k_xl", True),
    # The Q4_K_M production plan rides the same Q8 raw-MMQ lane.
    (ExecutionProfile.PRODUCTION, "gguf_q4_k_m", True),
    (ExecutionProfile.FAST, "gguf_ud_q4_k_xl", True),
    (ExecutionProfile.STRICT, "gguf_ud_q4_k_xl", False),
])
def test_token64_dense_leg_follows_the_q8_mmq_prefill_lane(profile, quant, enabled):
    """The leg rides the profile's Q8 raw-MMQ lane, not a process-wide switch."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant=quant)
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert runner.dense_mmq_token64_enabled is enabled
    assert generator.dense_mmq_token64_enabled is enabled
    assert "HIPENGINE_QWEN4_EXP_MMQ_TOKEN64" not in os.environ


@pytest.mark.parametrize("profile,quant,enabled", [
    (ExecutionProfile.PRODUCTION, "gguf_ud_q4_k_xl", True),
    # The Q4_K_M production plan rides the same Q8 MMQ lane.
    (ExecutionProfile.PRODUCTION, "gguf_q4_k_m", True),
    (ExecutionProfile.FAST, "gguf_ud_q4_k_xl", True),
    (ExecutionProfile.STRICT, "gguf_ud_q4_k_xl", False),
])
def test_mmq_vector_children_follow_the_q8_mmq_lane(profile, quant, enabled):
    """Both children ride the profile's lane, not a process-wide switch."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(profile, quant=quant)
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert runner.dense_mmq_raw_vector_enabled is enabled
    assert runner.dense_mmq_vec4_enabled is enabled
    assert generator.dense_mmq_raw_vector_enabled is enabled
    assert generator.dense_mmq_vec4_enabled is enabled
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_VEC4" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_RAW_VECTOR" not in os.environ


def test_ud_production_publishes_the_vector_children_while_the_parent_is_off():
    """The supported diagnostic re-enables the parent owner after the bind.

    The UD recovery publishes ``q8_mmq_prefill_enabled=False`` after the
    profile table, so the parent stays off on the shipped lane. A diagnostic
    that binds the owner true and provisions its resources must still get the
    vectorized children the production plan selected; publishing the children
    only when the parent is on would silently measure the scalar owners
    instead.
    """

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    resolved = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    runner = SimpleNamespace()
    generator = SimpleNamespace(runner=runner)
    resolved.binder(generator, resolved)
    assert "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL" not in os.environ
    assert generator.q8_mmq_prefill_enabled is False
    assert runner.q8_mmq_prefill_enabled is False
    assert runner.dense_mmq_raw_vector_enabled is True
    assert runner.dense_mmq_vec4_enabled is True
    assert runner.dense_mmq_token64_enabled is True


def test_dp2_pair_decision_is_owned_by_the_runner_it_was_bound_to():
    """Interleaved binds must not overwrite another runner's decision."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    first, second = SimpleNamespace(), SimpleNamespace()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    production.binder(SimpleNamespace(runner=first), production)
    strict.binder(SimpleNamespace(runner=second), strict)
    assert first.dense_f16_pair_enabled is True
    assert second.dense_f16_pair_enabled is False
    # A later bind on the same runner retracts it; the other runner is untouched.
    strict.binder(SimpleNamespace(runner=first), strict)
    assert first.dense_f16_pair_enabled is False
    assert second.dense_f16_pair_enabled is False
    production.binder(SimpleNamespace(runner=second), production)
    assert second.dense_f16_pair_enabled is True
    assert DP2_PAIR_ENV not in os.environ


def test_dp2_pair_binding_reaches_the_route_only_for_eligible_pairs(monkeypatch):
    """Binding opens the loan for the measured pair and nothing else."""

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    runner = SimpleNamespace()
    production.binder(SimpleNamespace(runner=runner), production)

    assert _dp2_pair_admitted(monkeypatch, runner.dense_f16_pair_enabled)
    assert _dp2_pair_admitted(monkeypatch, runner.dense_f16_pair_enabled, layer=13)
    assert _dp2_pair_admitted(
        monkeypatch, runner.dense_f16_pair_enabled,
        pair=("shared_gate", "shared_up", 640, 640))
    assert not _dp2_pair_admitted(monkeypatch, runner.dense_f16_pair_enabled, layer=12)
    assert not _dp2_pair_admitted(monkeypatch, runner.dense_f16_pair_enabled, rows=1024)
    assert not _dp2_pair_admitted(
        monkeypatch, runner.dense_f16_pair_enabled,
        pair=("shared_gate", "shared_down", 640, 2560))

    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    strict_runner = SimpleNamespace()
    strict.binder(SimpleNamespace(runner=strict_runner), strict)
    assert not _dp2_pair_admitted(monkeypatch, strict_runner.dense_f16_pair_enabled)


def test_the_shipped_default_routes_the_certified_window_to_the_wide_kernel() -> None:
    """A caller that names no profile must still get the wide kernel at 0-47.

    Promotion is only real if the shipped default reaches the route, and that
    guarantee is split across three places: the default profile resolution, the
    production binder, and the selector's own precedence. Each was pinned
    separately, so this test joins them. Removing any one link -- the registered
    production plan, the binding, or the route's claim on the f16 parent --
    fails here rather than silently reverting prefill to the exact chain.

    The scope the default must leave alone is checked in the same place:
    every row count the sub-256-row owner covers.
    """

    from hipengine.execution_profiles import resolve_default_execution_profile
    from hipengine.kernels.registry import KernelKey, register
    from hipengine.runtime.gguf_linear import (
        GGUFLinearDispatch,
        _q8_dense_wide_dispatch,
    )

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()

    # Unbound: this is the migration path, which keeps the exact chain.
    assert os.environ.get("HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE") is None

    requested = resolve_default_execution_profile(
        model=QWEN4_EXP_MODEL,
        backend=QWEN4_EXP_BACKEND,
        quant="gguf_ud_q4_k_xl",
    )
    assert requested is ExecutionProfile.PRODUCTION

    resolved = resolve_runtime_profile(
        model=QWEN4_EXP_MODEL,
        backend=QWEN4_EXP_BACKEND,
        quant="gguf_ud_q4_k_xl",
        profile=requested,
    )
    assert resolved.binder is not None
    generator = SimpleNamespace(runner=None)
    resolved.binder(generator, resolved)
    assert generator.q8_dense_wide_policy.enabled is True

    candidate = KernelKey(
        QWEN4_EXP_BACKEND, "linear", "gguf_q8_0", "dense_wide256_f32_f32_out"
    )
    register(candidate, lambda *args, **kwargs: None, replace=True)
    parent = GGUFLinearDispatch(
        KernelKey(
            QWEN4_EXP_BACKEND,
            "linear",
            "gguf_q8_0",
            "coltile8_rowbatch4_wave_scale_f32_f32_out",
        ),
        "raw",
    )

    def weight(layer: int):
        # ffn_up_shexp on this pack is 2560 -> 640 in Q8_0, the shape the route
        # was certified on.
        return SimpleNamespace(
            spec=SimpleNamespace(
                slot_path=f"layers.{layer}.ffn_up_shexp", quant_key="gguf_q8_0"
            )
        )

    from hipengine.runtime.gguf_linear import q8_dense_wide_policy_session
    with q8_dense_wide_policy_session(generator.q8_dense_wide_policy):
        for layer in (0, 12, 13, 16, 47):
            assert _q8_dense_wide_dispatch(
                parent, rows=1024, in_features=2560, out_features=640, weight=weight(layer)
            ) == GGUFLinearDispatch(candidate, "raw"), layer

    for rows in (1, 256):
        assert (
            _q8_dense_wide_dispatch(
                parent,
                rows=rows,
                in_features=2560,
                out_features=640,
                weight=weight(16),
            )
            == parent
        ), rows


_ROUTED_F16_ENV = "HIPENGINE_QWEN4_EXP_ROUTED_F16"
_ROUTED_GATE_UP = "selected_routed_f16_dual_silu_wmma_prefill_bf16_bf16_out"
_ROUTED_LINEAR = "selected_routed_f16_wmma_prefill_bf16_bf16_out"
_ROUTED_SCOPES = {
    ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q4_gate_up"): _ROUTED_GATE_UP,
    ("moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up"): _ROUTED_GATE_UP,
    ("linear", "ungrouped_prefill_rows_ge64_q5k_gate_up"): _ROUTED_GATE_UP,
    ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q5_1_down"): _ROUTED_LINEAR,
    ("moe_linear", "prefill_rows_ge64_lt512_exact_grouped_q5_1_down"): _ROUTED_LINEAR,
    ("moe_linear", "prefill_rows_ge512_k640_exact_grouped_q5_1_down"): _ROUTED_LINEAR,
    ("linear", "grouped_prefill_rows_lt512_q8_0_expert_down"): _ROUTED_LINEAR,
    ("linear", "grouped_prefill_rows_ge512_q8_0_expert_down"): _ROUTED_LINEAR,
    ("router_logits", "qwen4exp_multirow_f32_router"): "f32_hidden_f16_wmma_gemm",
    ("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16"):
        "wmma_f16_masked_prefill_f32",
    ("paged_attn_decode", "qwen4exp_multirow_dense_qsa"): "wmma_f16_masked_prefill_f32",
}


def test_production_plan_carries_the_f16_route_composition() -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    strict = _selection_map(_resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl"))
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    assert not production.fell_back_to_strict

    rows = _selection_map(production)
    assert set(rows) == set(strict)
    for key, variant in _ROUTED_SCOPES.items():
        assert rows[key]["selected_variant"] == variant
        assert rows[key]["strict_fallback_variant"] == strict[key]["selected_variant"]
        assert rows[key]["selected_variant"] != strict[key]["selected_variant"]

    # The composition is certified for this quant only.
    other = _selection_map(_resolve(ExecutionProfile.PRODUCTION, quant="gguf_q4_k_m"))
    assert not {row["selected_variant"] for row in other.values()} & set(
        _ROUTED_SCOPES.values()
    )


def test_fast_carries_the_production_plan_until_a_route_lands_in_it() -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    fast = _resolve(ExecutionProfile.FAST, quant="gguf_ud_q4_k_xl")

    assert fast.profile is ExecutionProfile.FAST
    assert fast.source_profile is ExecutionProfile.FAST
    assert fast.manifest["execution_profile"] == "fast"
    assert fast.strict_manifest_sha256 == production.strict_manifest_sha256
    assert _selection_map(fast) == _selection_map(production)


def test_fast_is_opt_in_and_registered_only_for_the_ud_lane_quants() -> None:
    from hipengine.execution_profiles import (
        MissingRuntimeProfilePlanError,
        resolve_default_execution_profile,
    )

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    for quant in (*QWEN4_EXP_QUANTS, QWEN4_35B_A3B_QUANT):
        assert (
            resolve_default_execution_profile(
                model=QWEN4_EXP_MODEL, backend=QWEN4_EXP_BACKEND, quant=quant
            )
            is ExecutionProfile.PRODUCTION
        )
    assert _resolve(ExecutionProfile.FAST, quant=QWEN4_35B_A3B_QUANT).source_profile is (
        ExecutionProfile.FAST)
    with pytest.raises(MissingRuntimeProfilePlanError, match="no fast execution-profile plan"):
        _resolve(ExecutionProfile.FAST, quant="gguf_q4_k_m")


@pytest.mark.parametrize('backend', ['hip_gfx1151', 'hip_gfx1100'])
def test_qwen4_35b_default_inherits_fast_routes(backend):
    from hipengine.execution_profiles import resolve_default_execution_profile
    from hipengine.generation import register_builtin_generators

    register_builtin_generators()
    owner = dict(model=QWEN4_EXP_MODEL, backend=backend, quant=QWEN4_35B_A3B_QUANT)
    default = resolve_default_execution_profile(**owner)
    assert default is ExecutionProfile.PRODUCTION
    production = _selection_map(resolve_runtime_profile(**owner, profile=default))
    fast = _selection_map(resolve_runtime_profile(**owner, profile=ExecutionProfile.FAST))
    if backend == 'hip_gfx1100':
        # The discrete production verifier has its own Q5_K gate (tested above).
        key = ('moe_linear', 'verify_rows_2_4_q5k_gate_up')
        production.pop(key)
        fast.pop(key)
    assert production == fast


@pytest.mark.parametrize('profile', ['strict', 'production', 'fast'])
def test_gfx1100_replays_single_slot_decode_from_the_first_step(profile):
    from hipengine.generation.qwen4_exp_profiles import register_qwen4_exp_gfx1100_profiles

    register_qwen4_exp_gfx1100_profiles()
    plan = resolve_runtime_profile(
        model=QWEN4_EXP_MODEL, backend='hip_gfx1100', quant=QWEN4_35B_A3B_QUANT,
        profile=ExecutionProfile(profile))
    owner = SimpleNamespace(_resident=object(), backend='hip_gfx1100',
                            runner=SimpleNamespace(max_sequence_length=4096))
    plan.binder(owner, plan)
    # Zero, not None: None leaves every kernel an individual launch.
    assert owner.ar_step_capture_steps == (None if profile == 'strict' else 0)


@pytest.mark.parametrize('profile', ['strict', 'production', 'fast'])
@pytest.mark.parametrize('quant', ['gguf_ud_q4_k_xl', QWEN4_35B_A3B_QUANT])
def test_gfx1151_ar_graph_policy_keeps_ordered_attention(monkeypatch, profile, quant):
    from hipengine.generation.qwen4_exp_ar_batch import make_qwen4_exp_ar_batch_runner
    from hipengine.runtime import qwen4_exp_batch_runner as batches

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    plan = _resolve(ExecutionProfile(profile), quant=quant)
    enabled = profile != 'strict' and quant == QWEN4_35B_A3B_QUANT
    direct = profile != 'strict' and quant == 'gguf_ud_q4_k_xl'
    assert ('step_replay' in plan.manifest['graph_policy']) is enabled
    assert (plan.manifest['graph_policy'] == 'direct_ar_c1') is direct
    owner = SimpleNamespace(_resident=object(), backend=QWEN4_EXP_BACKEND,
                            runner=SimpleNamespace(max_sequence_length=4096))
    plan.binder(owner, plan)
    assert owner.qsa_flash_prefill_policy.split_sparse is (profile != 'strict')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)

    def build(resident, **kw):
        return SimpleNamespace(**kw, _step_replay=None, gdn_bindings={}, qsa_bindings={},
                               selection=SimpleNamespace(ordered_c1_workspace=object(), split_sparse=False))

    monkeypatch.setattr(batches, 'Qwen4ExpGGUFBatchRunner', build)
    batch = make_qwen4_exp_ar_batch_runner(owner, state_slots=1)
    assert batch.selection.split_sparse is (profile != 'strict')
    assert batch.graph_segments is not direct
    assert (batch._step_replay is not None) is enabled
    if enabled:
        assert batch._step_replay.min_capture_steps == 96
        assert batch._step_replay.options['transport'] == 'pm4'
    for slots in (2, 8):
        wider = make_qwen4_exp_ar_batch_runner(owner, state_slots=slots)
        assert wider.graph_segments and (wider._step_replay is not None) is enabled
    monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', 'hipgraph')
    assert make_qwen4_exp_ar_batch_runner(owner, state_slots=1)._step_replay is None


def test_qwen4_35b_wmma_attention_is_enabled_outside_strict():
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION, ExecutionProfile.FAST):
        plan = _resolve(profile, quant=QWEN4_35B_A3B_QUANT)
        owner = SimpleNamespace(runner=SimpleNamespace())
        plan.binder(owner, plan)
        expected = profile is not ExecutionProfile.STRICT
        for runner in (owner.runner, _inherit_lane_decisions(owner, SimpleNamespace())):
            assert runner.qsa_wmma_enabled is expected
        for key in (("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16"),
                    ("paged_attn_decode", "qwen4exp_multirow_dense_qsa")):
            variant = _selection_map(plan)[key]["selected_variant"]
            assert (variant == "wmma_f16_masked_prefill_f32") is expected


def test_bf16_wmma_covers_prefill_from_64_rows():
    from hipengine.runtime import gguf_linear as gl

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION, ExecutionProfile.FAST):
        plan = _resolve(profile, quant=QWEN4_35B_A3B_QUANT)
        owner = SimpleNamespace(runner=SimpleNamespace())
        plan.binder(owner, plan)
        base = gl.GGUFLinearDispatch(
            gl.KernelKey('hip_gfx1151', 'dense_gemv', 'bf16', 'f32_hidden_f32_out'), 'dense_bf16')
        with gl.dense_f16_gemm_session(owner.runner.dense_f16_gemm_variants):
            for rows in (1, 63, 64, 511, 512, 1027, 4096, 4097):
                for cols in (128, 512, 2048, 8192):
                    chosen = gl._dense_f16_gemm_dispatch(
                        base, rows=rows, in_features=2048, out_features=cols)
                    expected = 'f32_hidden_f32_out'
                    if 512 <= rows <= 4096:
                        expected = 'k2048_rowtile8_col2_f32_hidden_f32_out'
                    if rows >= 64 and profile is not ExecutionProfile.STRICT:
                        expected = 'f16_wmma_f32_hidden_f32_out'
                    assert chosen.key.variant == expected


def test_dense_f16_projection_binding_is_runner_owned() -> None:
    from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    first = SimpleNamespace(runner=SimpleNamespace())
    second = SimpleNamespace(runner=SimpleNamespace())
    production.binder(first, production)
    strict.binder(second, strict)
    expected = (("bf16", "f16_wmma_f32_hidden_f32_out"),
                ("f32", "f16_wmma_f32_hidden_f32_out"))
    assert first.dense_f16_gemm_variants == expected
    assert first.runner.dense_f16_gemm_variants == expected
    # Strict selects the scalar parent, which reroutes nothing.
    assert second.runner.dense_f16_gemm_variants == ()
    clone = SimpleNamespace()
    _inherit_lane_decisions(first, clone)
    assert clone.dense_f16_gemm_variants == expected


def test_ud_gr_wide_projection_binding_matches_manifest() -> None:
    from dataclasses import replace

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    scope = "prefill_rows_ge257_branch4_k_multiple64_gr_up_projection"
    row = next(row for row in production.manifest["selections"] if row["scope"] == scope)
    assert row["layer"] == "linear"
    assert row["selected_variant"] == "dense_wide256_f32_f32_out"
    assert row["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    # The route is request-local owner state, not a process key.
    owner = SimpleNamespace(runner=SimpleNamespace())
    production.binder(owner, production)
    assert owner.gr_wide is True
    assert owner.runner.gr_wide is True
    assert "HIPENGINE_QWEN4_EXP_GR_WIDE" not in os.environ
    manifest = dict(production.manifest)
    changed = dict(row, selected_variant=row["strict_fallback_variant"])
    manifest["selections"] = [changed if item is row else item for item in manifest["selections"]]
    modified = replace(production, manifest=manifest)
    modified_owner = SimpleNamespace(runner=SimpleNamespace())
    modified.binder(modified_owner, modified)
    assert modified_owner.gr_wide is False
    assert modified_owner.runner.gr_wide is False
    # A later bind publishes its own route; the earlier owner keeps its own.
    assert owner.gr_wide is True
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    strict_row = next(item for item in strict.manifest["selections"] if item["scope"] == scope)
    assert strict_row["selected_variant"] == row["strict_fallback_variant"]
    strict_owner = SimpleNamespace(runner=SimpleNamespace())
    strict.binder(strict_owner, strict)
    assert strict_owner.gr_wide is False
    assert strict_owner.runner.gr_wide is False


def test_ud_dense_wide_composition_binding_matches_manifest() -> None:
    from dataclasses import replace

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    scope = "prefill_rows_ge257_k_multiple64_dense_wide_layers0_47"
    row = next(row for row in production.manifest["selections"] if row["scope"] == scope)
    assert row["selected_variant"] == "dense_wide256_f32_f32_out"
    assert row["strict_fallback_variant"] == "coltile8_rowbatch4_f32_f32_out"
    owner = SimpleNamespace(runner=None)
    production.binder(owner, production)
    assert owner.q8_dense_wide_policy.enabled is True
    assert owner.q8_dense_wide_policy.layers == frozenset(range(48))
    manifest = dict(production.manifest)
    changed = dict(row, scope="prefill_rows_ge257_k_multiple64_dense_wide_layers7_31")
    manifest["selections"] = [changed if item is row else item for item in manifest["selections"]]
    modified = replace(production, manifest=manifest)
    modified.binder(owner, modified)
    assert owner.q8_dense_wide_policy.layers == frozenset(range(7, 32))
    changed["selected_variant"] = row["strict_fallback_variant"]
    modified.binder(owner, modified)
    assert owner.q8_dense_wide_policy.enabled is False
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    strict_row = next(item for item in strict.manifest["selections"] if item["scope"] == scope)
    assert strict_row["selected_variant"] == row["strict_fallback_variant"]
    strict.binder(owner, strict)
    assert owner.q8_dense_wide_policy.enabled is False
    assert owner.q8_dense_wide_policy.layers is None


def test_ud_gdn_composition_binding_matches_manifest() -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    rows = [row for row in production.manifest["selections"]
            if row["scope"] == "prefill_rows_ge2_d128_tiled_gdn_layers0_47"]
    assert len(rows) == 1
    assert rows[0]["selected_variant"] == "qwen4exp_gdn_rowsplit_prefill"
    assert rows[0]["strict_fallback_variant"] == "qwen4exp_sigmoid_strict_prefill"
    owner = SimpleNamespace(runner=None)
    production.binder(owner, production)
    assert owner.gdn_tile16_variant == rows[0]["selected_variant"]
    assert "HIPENGINE_QWEN4_EXP_GDN_TILE16_VARIANT" not in os.environ
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    strict_rows = [row for row in strict.manifest["selections"] if row["scope"] == rows[0]["scope"]]
    assert strict_rows[0]["selected_variant"] == rows[0]["strict_fallback_variant"]

    # Binding consumes the selected leaf and layer window, not a second table.
    from dataclasses import replace
    manifest = dict(production.manifest)
    changed = dict(rows[0], scope="prefill_rows_ge2_d128_tiled_gdn_layers7_31",
                   selected_variant="qwen4exp_gdn_tiled16_multi_prefill")
    manifest["selections"] = [changed if row is rows[0] else row
                              for row in production.manifest["selections"]]
    modified = replace(production, manifest=manifest)
    modified_owner = SimpleNamespace(runner=None)
    modified.binder(modified_owner, modified)
    assert modified_owner.gdn_tile16_variant == changed["selected_variant"]
    assert modified_owner.gdn_colwarps_layers == ",".join(map(str, range(7, 32)))


def test_qsa_wmma_binding_follows_manifest_not_environment(monkeypatch):
    from dataclasses import replace
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    owner = SimpleNamespace(runner=SimpleNamespace())
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_QSA_WMMA", "0")
    production.binder(owner, production)
    assert owner.runner.qsa_wmma_enabled is True
    manifest = dict(production.manifest)
    manifest["selections"] = [
        dict(row, selected_variant=row["strict_fallback_variant"])
        if row["selected_variant"] == "wmma_f16_masked_prefill_f32" else row
        for row in manifest["selections"]]
    modified = replace(production, manifest=manifest)
    other = SimpleNamespace(runner=SimpleNamespace())
    modified.binder(other, modified)
    assert other.runner.qsa_wmma_enabled is False
    assert owner.runner.qsa_wmma_enabled is True


def test_production_binder_publishes_the_f16_routes_and_strict_retracts_them() -> None:
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    production = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_ud_q4_k_xl")
    other = _resolve(ExecutionProfile.PRODUCTION, quant="gguf_q4_k_m")
    strict = _resolve(ExecutionProfile.STRICT, quant="gguf_ud_q4_k_xl")
    all_layers = ",".join(map(str, range(48)))

    owner = SimpleNamespace(runner=SimpleNamespace())
    production.binder(owner, production)
    assert owner.qsa_wmma_enabled is True
    assert owner.runner.qsa_wmma_enabled is True
    # The GR-up wide tile is request-local owner state too.
    assert owner.gr_wide is True
    assert owner.runner.gr_wide is True
    assert "HIPENGINE_QWEN4_EXP_GR_WIDE" not in os.environ
    assert owner.q8_dense_wide_policy.layers == frozenset(range(48))
    assert owner.gdn_colwarps_layers == owner.runner.gdn_colwarps_layers == all_layers
    # The router producer is request-local owner state, not a process key.
    assert owner.router_producer_variant == "f32_hidden_f16_wmma_gemm"
    assert owner.runner.router_producer_variant == "f32_hidden_f16_wmma_gemm"
    assert "HIPENGINE_QWEN4_EXP_ROUTER_VARIANT" not in os.environ

    # A later bind without the composition restores its own routes.
    other_owner = SimpleNamespace(runner=SimpleNamespace())
    other.binder(other_owner, other)
    assert other_owner.gr_wide is False
    assert other_owner.runner.gr_wide is False
    assert not other.fell_back_to_strict
    q4km_layers = ",".join(map(str, range(27, 48)))
    assert other_owner.gdn_colwarps_layers == other_owner.runner.gdn_colwarps_layers == q4km_layers
    assert owner.gdn_colwarps_layers == all_layers

    production.binder(owner, production)
    strict.binder(owner, strict)
    assert owner.gdn_colwarps_layers == owner.runner.gdn_colwarps_layers == ""
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_LAYERS" not in os.environ


@pytest.mark.parametrize("quant,requested", [
    ("gguf_ud_q4_k_xl", ExecutionProfile.STRICT),
    ("gguf_q4_k_m", ExecutionProfile.PRODUCTION),
])
def test_strict_binder_clears_caller_set_composition_selectors(
    monkeypatch: pytest.MonkeyPatch, quant, requested,
) -> None:
    from hipengine.generation import qwen4_exp_profiles as profiles

    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    strict = _resolve(requested, quant=quant)
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_QSA_WMMA", "1")
    owner = SimpleNamespace(runner=SimpleNamespace(qsa_wmma_enabled=True))
    strict.binder(owner, strict)
    assert owner.qsa_wmma_enabled is False
    assert owner.runner.qsa_wmma_enabled is False
    assert os.environ["HIPENGINE_QWEN4_EXP_QSA_WMMA"] == "1"

def test_iq_grouped_gate_up_key_is_registry_driven_and_production_only() -> None:
    from hipengine.runtime.qwen4_exp_runner import _qwen4_exp_iq_grouped_gate_up_key

    register_gfx1151_kernels(replace=True)
    key = _qwen4_exp_iq_grouped_gate_up_key(
        backend="hip_gfx1151",
        gate_quant="gguf_iq4_xs",
        up_quant="gguf_iq4_xs",
        rows=16,
        in_features=2048,
        out_features=512,
        experts=256,
        published=True,
    )
    assert key is not None
    assert (key.backend, key.layer, key.quant, key.variant) == (
        "hip_gfx1151",
        "moe_linear",
        "gguf_iq4_xs",
        "selected_dual_grouped_prefill_compact_bf16_bf16_out",
    )
    assert _qwen4_exp_iq_grouped_gate_up_key(
        backend="hip_gfx1151",
        gate_quant="gguf_iq4_xs",
        up_quant="gguf_iq4_xs",
        rows=16,
        in_features=2048,
        out_features=512,
        experts=256,
        published=False,
    ) is None
    assert _qwen4_exp_iq_grouped_gate_up_key(
        backend="hip_gfx1151",
        gate_quant="gguf_q4_k",
        up_quant="gguf_q4_k",
        rows=16,
        in_features=2048,
        out_features=512,
        experts=256,
        published=True,
    ) is None
    assert _qwen4_exp_iq_grouped_gate_up_key(
        backend="hip_gfx1151",
        gate_quant="gguf_iq4_xs",
        up_quant="gguf_iq4_xs",
        rows=15,
        in_features=2048,
        out_features=512,
        experts=256,
        published=True,
    ) is None
