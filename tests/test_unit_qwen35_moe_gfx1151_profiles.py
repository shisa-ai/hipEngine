"""RED/GREEN tests for the Qwen3.5 MoE GGUF gfx1151 execution-profile plans.

These cover PN1 registration semantics of
``hipengine/generation/qwen35_moe_gfx1151_profiles.py``:

- idempotent registration of strict + production plans;
- strict resolution produces the exact/unfused manifest;
- production resolution produces the incumbent package manifest with a strict
  rollback key for every scope and the fused-router evidence binding;
- batch_invariant is left unregistered and fails closed to strict;
- duplicate and missing-plan resolution errors;
- stable manifest hashes; and
- the cold-path policy binder binds explicit owner values without rewriting
  the process environment.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from hipengine.execution_profiles import (
    DuplicateRuntimeProfilePlanError,
    ExecutionProfile,
    MissingRuntimeProfilePlanError,
    RuntimeProfilePlan,
    VariantSelection,
    clear_runtime_profile_registry_for_tests,
    manifest_sha256,
    register_runtime_profile_plan,
    resolve_runtime_profile,
)
from hipengine.generation.qwen35_dense_gfx1151_profiles import (
    FP16_RECURRENT_STATE_ENV,
)
from hipengine.generation.qwen35_moe_gfx1151_profiles import (
    QWEN36_GGUF_BACKEND,
    QWEN36_GGUF_MODEL,
    QWEN36_GGUF_QUANT,
    ROUTER_COOP_ENV,
    ROUTER_PERSISTENT_ENV,
    ROWTILE_ALL_ENV,
    qwen36_gguf_gfx1151_plans_registered,
    register_qwen36_gguf_gfx1151_profiles,
)

# Register the gfx1151 kernel package at import (collection) time so the shared
# ``tests/conftest.py`` teardown baseline snapshot includes its variants; the
# profile-resolution ``_verify_registered_variants`` gate needs them registered
# in every test.
from hipengine.kernels.backends import load_backend_kernel_package  # noqa: E402

load_backend_kernel_package(QWEN36_GGUF_BACKEND)

_POLICY_ENV = (ROUTER_COOP_ENV, ROUTER_PERSISTENT_ENV, ROWTILE_ALL_ENV)


@pytest.fixture(autouse=True)
def _isolate_profile_registry():
    clear_runtime_profile_registry_for_tests()
    yield
    clear_runtime_profile_registry_for_tests()


@pytest.fixture(autouse=True)
def _isolate_process_env():
    saved = {key: os.environ.get(key) for key in _POLICY_ENV}
    yield
    for key, prior in saved.items():
        if prior is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prior


def _register():
    assert register_qwen36_gguf_gfx1151_profiles() is True


def _resolution(profile: ExecutionProfile | str):
    return resolve_runtime_profile(
        model=QWEN36_GGUF_MODEL,
        backend=QWEN36_GGUF_BACKEND,
        quant=QWEN36_GGUF_QUANT,
        profile=profile,
    )


def _scope_map(manifest):
    return {(item["layer"], item["scope"]): item for item in manifest["selections"]}


def test_registration_is_idempotent() -> None:
    _register()
    assert register_qwen36_gguf_gfx1151_profiles() is False
    assert qwen36_gguf_gfx1151_plans_registered() is True


def test_strict_resolution_exact_unfused_manifest() -> None:
    _register()
    resolved = _resolution(ExecutionProfile.STRICT)
    assert resolved.profile is ExecutionProfile.STRICT
    assert resolved.fell_back_to_strict is False
    assert resolved.source_profile is ExecutionProfile.STRICT
    manifest = resolved.manifest
    assert manifest["execution_profile"] == "strict"
    assert manifest["backend"] == QWEN36_GGUF_BACKEND
    assert manifest["model"] == QWEN36_GGUF_MODEL
    assert manifest["quant"] == QWEN36_GGUF_QUANT
    by_scope = _scope_map(manifest)
    router = by_scope[("router_logits", "c1_router")]
    assert router["selected_variant"] == "f32_hidden"
    assert router["registry_quant"] == "f32"
    linear = by_scope[("linear", "decode")]
    assert linear["selected_variant"] == "pack8_full_k_grid_y_native_exact_bf16_bf16_out"
    assert linear["registry_quant"] == QWEN36_GGUF_QUANT
    # Every strict selection is its own rollback key.
    for item in manifest["selections"]:
        assert item["strict_fallback_variant"] == item["selected_variant"]


def test_production_resolution_incumbent_route_with_strict_fallbacks() -> None:
    _register()
    resolved = _resolution(ExecutionProfile.PRODUCTION)
    assert resolved.profile is ExecutionProfile.PRODUCTION
    assert resolved.fell_back_to_strict is False
    manifest = resolved.manifest
    assert manifest["execution_profile"] == "production"
    by_scope = _scope_map(manifest)
    router = by_scope[("router_logits", "c1_router")]
    # The fused cooperative route is bound through evidence; the strict rollback
    # key is the base F32 router variant.
    assert router["selected_variant"] == "f32_hidden"
    assert router["strict_fallback_variant"] == "f32_hidden"
    assert router["evidence_artifact"].endswith("c1-router-retained.json")
    linear = by_scope[("linear", "decode")]
    assert linear["strict_fallback_variant"]
    assert linear["evidence_artifact"].endswith("q8t16-batch-route-retained.json")
    # Every production scope carries a strict fallback key.
    for item in manifest["selections"]:
        assert item["strict_fallback_variant"]


def test_dense_q8_0_products_name_the_shared_kernels_and_their_exact_fallbacks() -> None:
    from hipengine.kernels.registry import KernelKey, is_registered

    _register()
    strict = _scope_map(_resolution('strict').manifest)
    production = _scope_map(_resolution('production').manifest)
    for scope, shared, exact in (
            ('q8_0_rows_1_to_8', 'wave_rows_bf16_bf16', 'pack8_gemv_bf16_bf16_out'),
            ('q8_0_rows_from_40', 'f16_register_tiles_f32_out', 'prefill_bf16_bf16_out')):
        key = 'linear', scope
        assert strict[key]['selected_variant'] == production[key]['strict_fallback_variant'] == exact
        assert production[key]['registry_quant'] == 'gguf_q8_0' and production[key]['selected_variant'] == shared
        for variant in (shared, exact):
            assert is_registered(KernelKey(QWEN36_GGUF_BACKEND, 'linear', 'gguf_q8_0', variant)), variant


def test_batch_invariant_is_refused_until_its_plan_is_registered() -> None:
    from hipengine.execution_profiles import MissingRuntimeProfilePlanError

    _register()
    with pytest.raises(MissingRuntimeProfilePlanError, match="no batch_invariant execution-profile plan"):
        _resolution(ExecutionProfile.BATCH_INVARIANT)


def test_manifest_hash_is_stable_across_resolutions() -> None:
    _register()
    first = _resolution(ExecutionProfile.PRODUCTION).manifest_sha256
    second = _resolution(ExecutionProfile.PRODUCTION).manifest_sha256
    third = _resolution(ExecutionProfile.PRODUCTION).manifest_sha256
    assert first == second == third
    assert len(first) == 64


def test_duplicate_registration_raises() -> None:
    _register()
    with pytest.raises(DuplicateRuntimeProfilePlanError):
        register_runtime_profile_plan(
            model=QWEN36_GGUF_MODEL,
            backend=QWEN36_GGUF_BACKEND,
            quant=QWEN36_GGUF_QUANT,
            profile=ExecutionProfile.STRICT,
            plan=RuntimeProfilePlan(
                selections=(
                    VariantSelection(
                        layer="router_logits",
                        scope="c1_router",
                        selected_variant="f32_hidden",
                        strict_fallback_variant="f32_hidden",
                    ),
                ),
                kv_policy="paged_bf16",
                graph_policy="serial_c1",
                binder=lambda generator, resolved: None,
            ),
        )


def test_missing_strict_plan_raises_for_unregistered_model() -> None:
    with pytest.raises(MissingRuntimeProfilePlanError):
        resolve_runtime_profile(
            model="no_such_model",
            backend=QWEN36_GGUF_BACKEND,
            quant=QWEN36_GGUF_QUANT,
            profile=ExecutionProfile.STRICT,
        )


def test_missing_profile_plan_raises_when_registry_cleared() -> None:
    clear_runtime_profile_registry_for_tests()
    with pytest.raises(MissingRuntimeProfilePlanError):
        _resolution(ExecutionProfile.STRICT)


def test_strict_plan_requires_a_factory_or_binder() -> None:
    with pytest.raises(ValueError, match="factory or binder"):
        RuntimeProfilePlan(
            selections=(
                VariantSelection(
                    layer="router_logits",
                    scope="c1_router",
                    selected_variant="f32_hidden",
                    strict_fallback_variant="f32_hidden",
                ),
            ),
            kv_policy="paged_bf16",
            graph_policy="serial_c1",
        )


def test_production_binder_binds_cooperative_policy_on_the_owner(monkeypatch) -> None:
    for key in _POLICY_ENV:
        monkeypatch.setenv(key, "caller")
    _register()
    resolved = _resolution(ExecutionProfile.PRODUCTION)
    generator = resolved.construct_generator(
        lambda **kwargs: SimpleNamespace(kwargs=kwargs),
        model_path="/tmp/fake.gguf",
        weight_index=None,
        model_plugin=None,
    )
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan
    assert generator.physical_target_arithmetic == PhysicalTargetArithmeticPlan(True, True, True)
    assert generator.target_router_f32w_coop is True
    assert generator.target_router_f32w_persistent_counter is True
    assert generator.target_q8_t16_rowtile_all is True
    assert {key: os.environ.get(key) for key in _POLICY_ENV} == {
        key: "caller" for key in _POLICY_ENV
    }
    assert generator.execution_profile == "production"
    assert generator.launch_decision_owner.production is True
    assert generator.execution_profile_manifest_sha256 == resolved.manifest_sha256
    assert generator.execution_profile_strict_manifest_sha256 == (
        resolved.strict_manifest_sha256
    )
    assert generator.execution_profile_strict_manifest_sha256 != resolved.manifest_sha256
    # The strict manifest hash is the hash of the independently resolved strict plan.
    strict_resolved = _resolution(ExecutionProfile.STRICT)
    assert resolved.strict_manifest_sha256 == strict_resolved.manifest_sha256


def test_strict_binder_binds_exact_policy_on_the_owner(monkeypatch) -> None:
    for key in _POLICY_ENV:
        monkeypatch.setenv(key, "caller")
    _register()
    resolved = _resolution(ExecutionProfile.STRICT)
    generator = resolved.construct_generator(
        lambda **kwargs: SimpleNamespace(kwargs=kwargs),
        model_path="/tmp/fake.gguf",
        weight_index=None,
        model_plugin=None,
    )
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan
    assert generator.physical_target_arithmetic == PhysicalTargetArithmeticPlan(True, True, True)
    assert generator.target_router_f32w_coop is False
    assert generator.target_router_f32w_persistent_counter is False
    assert generator.target_q8_t16_rowtile_all is False
    assert {key: os.environ.get(key) for key in _POLICY_ENV} == {
        key: "caller" for key in _POLICY_ENV
    }
    assert generator.execution_profile == "strict"
    assert generator.launch_decision_owner.production is False


def test_binder_leaves_fp16_unbound_for_backend_default(monkeypatch) -> None:
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator

    monkeypatch.setenv(FP16_RECURRENT_STATE_ENV, "1")
    _register()
    for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION):
        generator = _resolution(profile).construct_generator(
            lambda **kwargs: object.__new__(Qwen35GGUFBringupGenerator),
            model_path="/tmp/fake.gguf",
            weight_index=None,
            model_plugin=None,
        )
        assert generator.target_fp16_recurrent_state is None
        assert os.environ[FP16_RECURRENT_STATE_ENV] == "1"


@pytest.mark.parametrize("profile", [ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION])
@pytest.mark.parametrize("inherited", [None, "0", "1"])
def test_binder_owns_broad_rowtile_policy_without_rewriting_any_env(
    monkeypatch, profile, inherited
) -> None:
    pair = "HIPENGINE_GGUF_Q8_T16_PAIR_ROWTILE"
    col8 = "HIPENGINE_GGUF_Q8_T16_PAIR_COL8"
    if inherited is None:
        monkeypatch.delenv(ROWTILE_ALL_ENV, raising=False)
    else:
        monkeypatch.setenv(ROWTILE_ALL_ENV, inherited)
    monkeypatch.setenv(pair, "caller-pair")
    monkeypatch.setenv(col8, "caller-column")
    _register()
    resolved = _resolution(profile)
    generator = resolved.construct_generator(
        lambda **kwargs: SimpleNamespace(kwargs=kwargs),
        model_path="/tmp/fake.gguf", weight_index=None, model_plugin=None,
    )
    expected = profile is ExecutionProfile.PRODUCTION
    assert generator.launch_decision_owner.production is expected
    assert generator.target_q8_t16_rowtile_all is expected
    assert generator.use_pack8_moe_prefill is expected
    q4 = _scope_map(resolved.manifest)[("linear", "q4_pack8_c1")]
    assert q4["strict_fallback_variant"] == "pack8_bf16_bf16_out"
    assert q4["selected_variant"] == (
        "pack8_t128_bf16_bf16_out" if expected else "pack8_bf16_bf16_out"
    )
    from hipengine.runtime.gguf_launch_policy import (
        launch_decision_session,
        pack8_c1_variant,
        selected_moe_down_variant,
    )
    from hipengine.runtime.qwen35_gguf_runner import _gguf_t16_selected_c1_variant

    with launch_decision_session(generator.launch_decision_owner):
        for k in (768, 1024, 4096):
            variant = pack8_c1_variant(QWEN36_GGUF_BACKEND, 1, k)
            assert variant == (q4["selected_variant"] if expected and k >= 1024 else None)
        assert pack8_c1_variant("hip_gfx1100", 1, 2048) is None
        assert pack8_c1_variant(QWEN36_GGUF_BACKEND, 2, 2048) is None
        expected_down = (
            "selected_chunk8_gemv_bf16_bf16_out" if expected else None
        )
        for in_features, out_features in ((256, 16), (512, 2048), (1024, 64)):
            assert selected_moe_down_variant(
                QWEN36_GGUF_BACKEND,
                "gguf_q4_k_t16_v1",
                in_features=in_features,
                out_features=out_features,
            ) == expected_down
        assert selected_moe_down_variant(
            QWEN36_GGUF_BACKEND,
            "gguf_q4_k_t16_v1",
            in_features=255,
            out_features=2048,
        ) is None
        assert selected_moe_down_variant(
            QWEN36_GGUF_BACKEND,
            "gguf_q4_k_t16_v1",
            in_features=512,
            out_features=2040,
        ) is None
        for in_features, out_features in ((512, 2048), (1024, 64)):
            assert _gguf_t16_selected_c1_variant(
                QWEN36_GGUF_BACKEND,
                "gguf_q6_k_t16_v1",
                x_rows=1,
                rows=8,
                in_features=in_features,
                out_features=out_features,
            ) == ("selected_chunk8_gemv_bf16_bf16_out" if expected else None)
        assert _gguf_t16_selected_c1_variant(
            QWEN36_GGUF_BACKEND,
            "gguf_q6_k_t16_v1",
            x_rows=1,
            rows=8,
            in_features=512,
            out_features=2040,
        ) is None
        assert selected_moe_down_variant(
            "hip_gfx1100",
            "gguf_q4_k_t16_v1",
            in_features=512,
            out_features=2048,
        ) is None
    assert pack8_c1_variant(QWEN36_GGUF_BACKEND, 1, 2048) is None
    assert selected_moe_down_variant(
        QWEN36_GGUF_BACKEND,
        "gguf_q4_k_t16_v1",
        in_features=512,
        out_features=2048,
    ) is None
    assert _gguf_t16_selected_c1_variant(
        QWEN36_GGUF_BACKEND,
        "gguf_q6_k_t16_v1",
        x_rows=1,
        rows=8,
        in_features=512,
        out_features=2048,
    ) is None
    assert os.environ.get(ROWTILE_ALL_ENV) == inherited
    assert os.environ[pair] == "caller-pair"
    assert os.environ[col8] == "caller-column"
    assert generator.execution_profile == profile.value


def test_manifest_hash_matches_canonical_build() -> None:
    """The resolved production manifest hash equals the canonical builder hash."""

    from hipengine.execution_profiles import build_variant_manifest

    _register()
    resolved = _resolution(ExecutionProfile.PRODUCTION)
    rebuilt = build_variant_manifest(
        profile=ExecutionProfile.PRODUCTION,
        backend=resolved.manifest["backend"],
        model=resolved.manifest["model"],
        quant=resolved.manifest["quant"],
        kv_policy=resolved.manifest["kv_policy"],
        graph_policy=resolved.manifest["graph_policy"],
        selections=resolved.manifest["selections"],
    )
    assert manifest_sha256(rebuilt) == resolved.manifest_sha256
