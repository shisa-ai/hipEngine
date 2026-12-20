"""Qwen3.5 MoE GGUF gfx1100 execution-profile plans.

Registers the architecture-scoped ``qwen3_5_moe_gguf`` plugin key for
``hip_gfx1100``. Both profiles use decode precision for target verification.
Changing residual and post-norm precision at depth two can change the target's
greedy choice even when it rejects every draft token.
"""

from __future__ import annotations

from hipengine.execution_profiles import (
    ExecutionProfile,
    registered_runtime_profile_keys,
)
from hipengine.generation.qwen35_dense_gfx1100_profiles import (
    FP16_RECURRENT_STATE_ENV,
    Q4_FUSED_R28_ENV,
    Q6_DP4A_GROUPED_ENV,
    QWEN36_DENSE_GGUF_BACKEND,
    QWEN36_DENSE_GGUF_QUANT,
    VERIFY_CAPTURE_PREFILL_GDN_ENV,
    VERIFY_F32_POST_NORM_ENV,
    VERIFY_F32_RESIDUAL_ENV,
    _key,
    _register_profile,
    _strict_binder,
)

QWEN36_MOE_GGUF_MODEL = "qwen3_5_moe_gguf"

_MOE_STRICT_EVIDENCE = (
    "benchmarks/results/2026-08-27-w7900-dual-concurrency2-mtp-current-state-audit.json"
)


def _production_binder(generator, resolved) -> None:
    _strict_binder(generator, resolved)
    # FP16 activation staging exceeded the MoE gold-text loss bound on W7900.
    # Keep the BF16 prefill input path independently of the verifier schedule.
    generator.allow_prefill_f16_staging = False


def register_qwen36_moe_gguf_gfx1100_profiles() -> bool:
    """Register the strict and production MoE plans."""

    strict = _register_profile(
        model=QWEN36_MOE_GGUF_MODEL,
        profile=ExecutionProfile.STRICT,
        evidence=_MOE_STRICT_EVIDENCE,
        graph_policy="specdec2_eager_c1",
    )
    production = _register_profile(
        model=QWEN36_MOE_GGUF_MODEL,
        profile=ExecutionProfile.PRODUCTION,
        evidence=_MOE_STRICT_EVIDENCE,
        graph_policy="specdec2_moe_bf16_prefill_decode_precision_all_depths",
        binder=_production_binder,
    )
    return bool(strict or production)


def qwen36_moe_gguf_gfx1100_strict_registered() -> bool:
    return _key(
        ExecutionProfile.STRICT,
        model=QWEN36_MOE_GGUF_MODEL,
    ) in registered_runtime_profile_keys()


__all__ = [
    "FP16_RECURRENT_STATE_ENV",
    "QWEN36_DENSE_GGUF_BACKEND",
    "QWEN36_DENSE_GGUF_QUANT",
    "Q4_FUSED_R28_ENV",
    "Q6_DP4A_GROUPED_ENV",
    "QWEN36_MOE_GGUF_MODEL",
    "VERIFY_CAPTURE_PREFILL_GDN_ENV",
    "VERIFY_F32_POST_NORM_ENV",
    "VERIFY_F32_RESIDUAL_ENV",
    "qwen36_moe_gguf_gfx1100_strict_registered",
    "register_qwen36_moe_gguf_gfx1100_profiles",
]
