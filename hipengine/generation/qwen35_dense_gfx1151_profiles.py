"""Qwen3.5 dense GGUF gfx1151 strict and production profile plans.

Both plans own FP32 recurrent state. The FP16 storage candidate failed the
long-horizon C1 and packed production envelopes; short verifier evidence cannot
authorize its allocation for arbitrary AR requests. Production keeps its
independently selected Q4 rowtiles and every registered strict fallback.
"""

from __future__ import annotations

from typing import Any

from hipengine.execution_profiles import (
    ExecutionProfile,
    ResolvedRuntimeProfile,
    RuntimeProfileKey,
    RuntimeProfilePlan,
    VariantSelection,
    register_runtime_profile_plan,
    registered_runtime_profile_keys,
)

QWEN38_GGUF_MODEL = "qwen3_5_gguf"
QWEN38_GGUF_BACKEND = "hip_gfx1151"
QWEN38_GGUF_QUANT = "gguf_q4_k_m"
FP16_RECURRENT_STATE_ENV = "HIPENGINE_GGUF_FP16_RECURRENT_STATE"
VERIFY_CAPTURE_PREFILL_GDN_ENV = "HIPENGINE_GGUF_VERIFY_CAPTURE_PREFILL_GDN"
PRODUCTION_Q4_VERIFIER_ROWTILE_ENV = (
    "HIPENGINE_GGUF_VERIFY_PRODUCTION_Q4_ROWTILE"
)

_GDN_REGISTRY_QUANT = "gguf_qwen35"
_Q4_REGISTRY_QUANT = "gguf_q4_k_t16_v1"
_STRICT_CHAIN_VARIANT = "bf16_c1_exact_state_rows_tloop"
_STRICT_SHORT_ATTN = "bf16_context_batch_c1_exact_spans"
_PRODUCTION_SHORT_ATTN = "bf16_context_batch_threads1024_spans"
_Q4_ROWTILE_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-28-gfx1151-qwen38-c2-production-q4-rowtile-retained.json"
)
_C3_ROWTILE_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-28-gfx1151-qwen38-c3-production-rowtiles-retained.json"
)


def _binder(
    generator: Any,
    resolved: ResolvedRuntimeProfile,
    *,
    fp16_state: bool,
    q4_verifier_rowtile: bool,
    short_attn_variant: str,
) -> None:
    from hipengine.runtime.gguf_launch_policy import LaunchDecisionOwner
    from hipengine.generation.physical_target_rows import bind_physical_target_plan
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan

    bind_physical_target_plan(
        generator, str(resolved.manifest["backend"]), resolved.profile.value,
        arithmetic=PhysicalTargetArithmeticPlan(),
    )
    production = (
        getattr(resolved.profile, "value", resolved.profile) == "production"
        and not bool(getattr(resolved, "fell_back_to_strict", False))
    )
    generator.launch_decision_owner = LaunchDecisionOwner(production=production)
    # Rowtile and recurrent-state decisions are frozen on the generator before
    # any resident session exists. The environment remains the unbound/direct
    # diagnostic input, but it is no longer the carrier between profile owners.
    generator.target_verifier_production_q4_rowtile = bool(q4_verifier_rowtile)
    generator.target_fp16_recurrent_state = bool(fp16_state)
    generator.target_verifier_prefill_gdn_capture = True
    generator.target_short_c1_attn_variant = short_attn_variant


def _strict_binder(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    _binder(
        generator,
        resolved,
        fp16_state=False,
        q4_verifier_rowtile=False,
        short_attn_variant=_STRICT_SHORT_ATTN,
    )


def _production_binder(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    _binder(
        generator,
        resolved,
        fp16_state=False,
        q4_verifier_rowtile=True,
        short_attn_variant=_PRODUCTION_SHORT_ATTN,
    )


def _key(profile: ExecutionProfile) -> RuntimeProfileKey:
    return RuntimeProfileKey(
        model=QWEN38_GGUF_MODEL,
        backend=QWEN38_GGUF_BACKEND,
        quant=QWEN38_GGUF_QUANT,
        profile=profile,
    )


def _selection(
    *,
    layer: str,
    scope: str,
    selected: str,
    fallback: str,
    quant: str,
    evidence: str | None = None,
) -> VariantSelection:
    return VariantSelection(
        layer=layer,
        scope=scope,
        selected_variant=selected,
        strict_fallback_variant=fallback,
        registry_quant=quant,
        evidence_artifact=evidence,
    )


def _c3_q4_selections(*, production: bool) -> tuple[VariantSelection, ...]:
    selections: list[VariantSelection] = []
    for budget, physical_rows in ((1, 6), (2, 9), (3, 12)):
        selections.extend(
            (
                _selection(
                    layer="linear",
                    scope=(
                        f"specdec2_mtp2_c3_k{budget}_r{physical_rows}_q4_single"
                    ),
                    selected=(
                        "dense_rowtile_bf16_bf16_out"
                        if production
                        else "t16_wmma_prefill_smallm_bf16_bf16_out"
                    ),
                    fallback="t16_wmma_prefill_smallm_bf16_bf16_out",
                    quant=_Q4_REGISTRY_QUANT,
                    evidence=_C3_ROWTILE_EVIDENCE if production else None,
                ),
                _selection(
                    layer="linear_pair_silu",
                    scope=(
                        f"specdec2_mtp2_c3_k{budget}_r{physical_rows}_q4_gate_up"
                    ),
                    selected=(
                        "dense_dual_rowtile_bf16_bf16_out"
                        if production
                        else "dense_dual_wmma_prefill_bf16_bf16_out"
                    ),
                    fallback="dense_dual_wmma_prefill_bf16_bf16_out",
                    quant=_Q4_REGISTRY_QUANT,
                    evidence=_C3_ROWTILE_EVIDENCE if production else None,
                ),
            )
        )
    return tuple(selections)


def _strict_selections() -> tuple[VariantSelection, ...]:
    return (
        _selection(
            layer="paged_attn_decode", scope="short_c1_attention",
            selected=_STRICT_SHORT_ATTN, fallback=_STRICT_SHORT_ATTN,
            quant="w4_paro",
        ),
        _selection(
            layer="linear",
            scope="specdec2_mtp2_c2_k3_r8_q4_single",
            selected="t16_wmma_prefill_smallm_bf16_bf16_out",
            fallback="t16_wmma_prefill_smallm_bf16_bf16_out",
            quant=_Q4_REGISTRY_QUANT,
        ),
        _selection(
            layer="linear_pair_silu",
            scope="specdec2_mtp2_c2_k3_r8_q4_gate_up",
            selected="dense_dual_wmma_prefill_bf16_bf16_out",
            fallback="dense_dual_wmma_prefill_bf16_bf16_out",
            quant=_Q4_REGISTRY_QUANT,
        ),
        *_c3_q4_selections(production=False),
        _selection(
            layer="linear_attn_chain_conv_decode",
            scope="specdec2_mtp2_c1",
            selected=_STRICT_CHAIN_VARIANT,
            fallback=_STRICT_CHAIN_VARIANT,
            quant=_GDN_REGISTRY_QUANT,
        ),
        _selection(
            layer="gdn_chain_recurrent_rmsnorm_gate",
            scope="specdec2_mtp2_target_state_rows",
            selected=_STRICT_CHAIN_VARIANT,
            fallback=_STRICT_CHAIN_VARIANT,
            quant=_GDN_REGISTRY_QUANT,
        ),
    )


def _production_selections() -> tuple[VariantSelection, ...]:
    return (
        _selection(
            layer="paged_attn_decode", scope="short_c1_attention",
            selected=_PRODUCTION_SHORT_ATTN, fallback=_STRICT_SHORT_ATTN,
            quant="w4_paro",
            evidence="benchmarks/results/2026-08-20-gfx1151-qwen36-35b-c1-short_c1_attn_1024_threads.json",
        ),
        _selection(
            layer="linear",
            scope="specdec2_mtp2_c2_k3_r8_q4_single",
            selected="dense_rowtile_bf16_bf16_out",
            fallback="t16_wmma_prefill_smallm_bf16_bf16_out",
            quant=_Q4_REGISTRY_QUANT,
            evidence=_Q4_ROWTILE_EVIDENCE,
        ),
        _selection(
            layer="linear_pair_silu",
            scope="specdec2_mtp2_c2_k3_r8_q4_gate_up",
            selected="dense_dual_rowtile_bf16_bf16_out",
            fallback="dense_dual_wmma_prefill_bf16_bf16_out",
            quant=_Q4_REGISTRY_QUANT,
            evidence=_Q4_ROWTILE_EVIDENCE,
        ),
        *_c3_q4_selections(production=True),
        _selection(
            layer="linear_attn_chain_conv_decode",
            scope="specdec2_mtp2_c1",
            selected=_STRICT_CHAIN_VARIANT,
            fallback=_STRICT_CHAIN_VARIANT,
            quant=_GDN_REGISTRY_QUANT,
        ),
        _selection(
            layer="gdn_chain_recurrent_rmsnorm_gate",
            scope="specdec2_mtp2_target_state_rows",
            selected=_STRICT_CHAIN_VARIANT,
            fallback=_STRICT_CHAIN_VARIANT,
            quant=_GDN_REGISTRY_QUANT,
        ),
    )


def register_qwen38_gguf_gfx1151_profiles() -> bool:
    """Register strict and production-rowtile plans with FP32 state once."""

    wanted = {_key(ExecutionProfile.STRICT), _key(ExecutionProfile.PRODUCTION)}
    existing = set(registered_runtime_profile_keys())
    if wanted <= existing:
        return False
    if existing & wanted:
        raise RuntimeError("Qwen3.5 dense gfx1151 profile registry is partially populated")
    register_runtime_profile_plan(
        model=QWEN38_GGUF_MODEL,
        backend=QWEN38_GGUF_BACKEND,
        quant=QWEN38_GGUF_QUANT,
        profile=ExecutionProfile.STRICT,
        plan=RuntimeProfilePlan(
            selections=_strict_selections(),
            kv_policy="paged_bf16",
            graph_policy="specdec2_eager_c1",
            binder=_strict_binder,
        ),
    )
    register_runtime_profile_plan(
        model=QWEN38_GGUF_MODEL,
        backend=QWEN38_GGUF_BACKEND,
        quant=QWEN38_GGUF_QUANT,
        profile=ExecutionProfile.PRODUCTION,
        plan=RuntimeProfilePlan(
            selections=_production_selections(),
            kv_policy="paged_bf16",
            graph_policy="specdec2_eager_c1",
            binder=_production_binder,
        ),
    )
    return True


def qwen38_gguf_gfx1151_plans_registered() -> bool:
    wanted = {_key(ExecutionProfile.STRICT), _key(ExecutionProfile.PRODUCTION)}
    return wanted <= set(registered_runtime_profile_keys())


def qwen38_gguf_gfx1151_strict_registered() -> bool:
    """Compatibility alias for older strict-only callers."""

    return _key(ExecutionProfile.STRICT) in registered_runtime_profile_keys()


__all__ = [
    "FP16_RECURRENT_STATE_ENV",
    "PRODUCTION_Q4_VERIFIER_ROWTILE_ENV",
    "QWEN38_GGUF_BACKEND",
    "QWEN38_GGUF_MODEL",
    "QWEN38_GGUF_QUANT",
    "VERIFY_CAPTURE_PREFILL_GDN_ENV",
    "qwen38_gguf_gfx1151_plans_registered",
    "qwen38_gguf_gfx1151_strict_registered",
    "register_qwen38_gguf_gfx1151_profiles",
]
