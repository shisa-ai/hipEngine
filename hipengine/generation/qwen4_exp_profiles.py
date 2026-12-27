"""Qwen4Exp gfx11 prefill and decode plans."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

from hipengine.core.loom import find_loom_compiler
from hipengine.execution_profiles import (
    ExecutionProfile,
    ResolvedRuntimeProfile,
    RuntimeProfileKey,
    RuntimeProfilePlan,
    VariantSelection,
    register_runtime_profile_plan,
    registered_runtime_profile_keys,
    resolve_runtime_profile,
)
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
    QSA_HEAD_QUAD_SINGLE_EXP_VARIANT, QSA_ORDERED_ROWS_VARIANT, QSA_SPLIT_VARIANT,
)
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
    DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT,
    DENSE_BF16_K2048_ROWTILE8_VARIANT,
)
from hipengine.kernels.hip_gfx1100.moe.router import QWEN4_ROUTER_FIXED_VARIANT
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import IQ_EXPERT_GEMV_VARIANT
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    DOWN_K512_DECODE_BLOCK_VARIANT,
    GR_UP_K256_PARALLEL_PREFILL_VARIANT,
    Q5_GATE_DECODE_BLOCK_VARIANT,
    Q5_GROUPED_K512_PINGPONG_VARIANT,
    Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
    Q6_GROUPED_K512_COL8_DPP_VARIANT,
    Q6_VOCAB_FIXED_DECODE_VARIANT,
    Q8_BLOCK_STAGE_PREFILL_VARIANT,
    Q8_FIXED_PREFILL_VARIANT,
    Q8_GROUP4_PREFILL_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import Q4_GATE_DECODE_NATIVE_VARIANT
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16 import Q5K_VERIFY_GATE_VARIANT
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_selected_prefill import (
    Q4K_REPAIR_WAVE32_VARIANT,
    Q4K_RISK_TOKEN_PACKED_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
    Q5K_RISK_TOKEN_PACKED_VARIANT,
)
from hipengine.models.qwen4_exp import QWEN4_35B_A3B_UD_Q4_K_XL
from hipengine.loading.qwen4_exp_gguf import QWEN3_8_FLASH_NEXT, QWEN4_35B_A3B

QWEN4_EXP_MODEL = "qwen4_exp_gguf"
QWEN4_EXP_BACKEND = "hip_gfx1151"
QWEN4_EXP_QUANTS = ("gguf_q4_k_m", "gguf_ud_q4_k_xl")
_SEGMENTED = 'request_owned_exact_moe_graph_c1'
_DIRECT_C1 = 'direct_ar_c1'
# gfx1151 cold capture costs about 74 decode steps. Budget each attention
# mode separately; an already resident graph pays no capture cost.
_STEP_CAPTURE_STEPS = 96
_STEP_REPLAY = f'{_SEGMENTED}_step_replay_pm4_min{_STEP_CAPTURE_STEPS}'
# Discrete gfx1100 replays from the first eligible step.
_STEP_REPLAY_ALWAYS = f'{_SEGMENTED}_step_replay_pm4'
_STEP_CAPTURE_MINIMUM = {_STEP_REPLAY: _STEP_CAPTURE_STEPS, _STEP_REPLAY_ALWAYS: 0}
#: Plan key for the Qwen4-35B-A3B geometry. Its plans are the Flash-Next UD
#: plans re-expressed on its own scopes: the strict plan adds its exact
#: shape-specific routes, and production takes the UD production lane.
QWEN4_35B_A3B_QUANT = QWEN4_35B_A3B_UD_Q4_K_XL
#: Quants the binder runs on the UD production lane (arithmetic recovery plus
#: the F16-operand route composition) rather than the integer Q4_K_M lane.
UD_LANE_QUANTS = ("gguf_ud_q4_k_xl", QWEN4_35B_A3B_QUANT)
PRODUCTION_MOE_PREFILL_ENV = "HIPENGINE_QWEN4_EXP_PRODUCTION_MOE_PREFILL"
Q8_MMQ_PREFILL_ENV = "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL"
Q8_WMMA_LAYERS_ENV = "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS"


# Quants whose production plan runs the F16-operand route composition: F16
# operands with F32 accumulation and no exact repair, layered on the
# arithmetic-recovery plan. The complete composition passes the calibrated
# production envelope against strict, and every route keeps its strict
# fallback.
F16_ROUTE_QUANTS = ("gguf_ud_q4_k_xl", QWEN4_35B_A3B_QUANT)
# The opt-in fast profile is where a reduced-precision route lands before its
# production gate. It carries no route beyond the production plan at present.
FAST_QUANTS = F16_ROUTE_QUANTS
_ROUTED_F16_GATE_UP = "selected_routed_f16_dual_silu_wmma_prefill_bf16_bf16_out"
_ROUTED_F16_LINEAR = "selected_routed_f16_wmma_prefill_bf16_bf16_out"
_QSA_WMMA_VARIANT = "wmma_f16_masked_prefill_f32"
# Routed-expert scopes the plan moves to the wide-tile F16 GEMMs that
# read the raw expert weights: (layer, scope, registry quant) -> variant.
# Layers whose gate/up is Q5_K route from 64 rows; the rest from 2.
_MOE_DECODE_WARP_SCOPES = {
    "GATE_UP": ("decode_c1_compact_le12_q4_dp4a_enabled_gate_up", "gguf_q4_k",
                "selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out",
                "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out"),
    "DOWN": ("decode_c1_compact_le12_q51_down", "gguf_q5_1",
             "selected_weighted_sum_warp256_fast_bf16_bf16_out",
             "selected_weighted_sum_logical256_t64_bf16_bf16_out"),
}
_F16_ROUTE_SCOPES = {
    **{("linear", scope, quant): variant
       for scope, quant, variant, _ in _MOE_DECODE_WARP_SCOPES.values()},
    ("gdn_recurrence_norm_gate", "decode_c1_d128", "f32_state"):
        "qwen4exp_gdn_rowsplit_decode",
    ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q4_gate_up", "gguf_q4_k"):
        _ROUTED_F16_GATE_UP,
    ("moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up", "gguf_q4_k"):
        _ROUTED_F16_GATE_UP,
    ("linear", "ungrouped_prefill_rows_ge64_q5k_gate_up", "gguf_q5_k"):
        _ROUTED_F16_GATE_UP,
    ("moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q5_1_down", "gguf_q5_1"):
        _ROUTED_F16_LINEAR,
    ("moe_linear", "prefill_rows_ge64_lt512_exact_grouped_q5_1_down", "gguf_q5_1"):
        _ROUTED_F16_LINEAR,
    ("moe_linear", "prefill_rows_ge512_k640_exact_grouped_q5_1_down", "gguf_q5_1"):
        _ROUTED_F16_LINEAR,
    ("linear", "grouped_prefill_rows_lt512_q8_0_expert_down", "gguf_q8_0"):
        _ROUTED_F16_LINEAR,
    ("linear", "grouped_prefill_rows_ge512_q8_0_expert_down", "gguf_q8_0"):
        _ROUTED_F16_LINEAR,
    # QSA prefill attention, masked sparse window and dense causal window, on
    # the WMMA kernel over F16 K/V rows gathered from the paged BF16 cache.
    ("qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16", "bf16_kv"):
        _QSA_WMMA_VARIANT,
    ("paged_attn_decode", "qwen4exp_multirow_dense_qsa", "w4_paro"):
        _QSA_WMMA_VARIANT,
}
# The composition window is declared by _DENSE_WIDE_COMPOSITION_SCOPE.
F16_ROUTE_Q8_DENSE_WIDE_PREFILL_LAYERS = tuple(range(48))
_F16_ROUTE_EVIDENCE = (
    "benchmarks/results/2026-10-14-qwen4exp-fast-composition-gate-2/README.md"
)
PRODUCTION_GDN_PEER_PREFILL_LAYERS = tuple(range(35, 48))
PRODUCTION_GDN_COLWARPS_PREFILL_LAYERS = tuple(range(27, 48))
PRODUCTION_QSA_FLASH_PREFILL_LAYERS = tuple(range(35, 48))
PRODUCTION_WMMA_MOE_PREFILL_LAYERS = tuple(range(27, 48))
# Deepest scope certified against the calibrated production envelope for the
# f16 WMMA dense Q8_0 prefill route: mean KL 3.796e-4 against the 1e-3 limit,
# p95 1.762e-3, top-1 1538/1548, 3/3 deterministic, no scope failures.
# 12-47 and 8-47 screen inconclusive and are not certified.
#
# Retired as the production default at this scope on 2026-09-17: the wide-row
# route below holds the identical envelope (byte-identical strict and candidate
# logits digests) and is 5.4% faster at 1K/4K. The selector and its env var stay
# registered for explicit opt-in and for re-gating.
PRODUCTION_Q8_WMMA_PREFILL_LAYERS = tuple(range(16, 48))
# Deepest scope certified for the wide-row f16 dense Q8_0 prefill route:
# the same envelope as the WMMA route at 16-47 (mean KL 3.80e-4, p95 1.76e-3,
# p99 5.42e-3, max 1.53e-2, top-1 1538/1548, 3/3 deterministic, no scope
# failures), with `strict_logits_sha256` and `candidate_logits_sha256` equal to
# that route's gate artifact byte for byte.
PRODUCTION_Q8_DENSE_WIDE_PREFILL_LAYERS = tuple(range(13, 48))
PRODUCTION_Q4_IU8_PREFILL_LAYERS = tuple(range(35, 48))
PRODUCTION_Q4_DP4A_DECODE_LAYERS = (
    0, 2, 5, 6, 8, 9, 10, 11
) + tuple(range(13, 48))
PRODUCTION_ARITHMETIC_RECOVERY_FLAGS = (
    "PRODUCTION_MOE_PREFILL", "Q4_IU8_PREFILL", "Q8_0_SELECTED_WMMA_DOWN",
    "Q8_MMQ_PREFILL", "GR_IU8", "GR_IU8_DOWN",
    "Q4_DP4A64",
    "QSA_FLASH_PREFILL",
    "GR_WIDE",
)
# The QSA prefill head grouping, the ordered sparse-decode prerequisite and the
# ordered-v2 sparse decode leaf are request-local runner state published from
# the plan's own selection below, so they are not environment flags the
# arithmetic-recovery or restoration passes can rewrite.
_ARITHMETIC_RECOVERY_EVIDENCE = (
    "benchmarks/results/2026-09-14-q8-prefill-numerics/artifact.json"
)
_Q4_DECODE_RECOVERY_EVIDENCE = "benchmarks/results/20261022-qwen38fn-q4-decode-repair.json"
# Do not restore Q4_DP4A64: the October 20 long-context capture isolates a
# decode error to that operation. Keep the strict variant already named in
# the recovery manifest. The UD-Q4_K_XL recovery families are permanent; their
# repair campaigns were closed on 2026-11-07.
PRODUCTION_Q8_QSA_RESTORED_FLAGS = {
    "Q8_0_SELECTED_WMMA_DOWN": "1",
    "Q8_DOWN_VARIANT": "selected_grouped_blockscale_guarded_prefill_bf16_bf16_out",
}
# Restoration decisions publish directly on generator/runner owners.
_Q8_DOWN_VARIANT_ENV = "HIPENGINE_QWEN4_EXP_Q8_DOWN_VARIANT"
_Q8_DOWN_WMMA_VARIANT = "selected_grouped_wmma_prefill_bf16_bf16_out"
# The GDN columnwarp enablement gate is request-local generator/runner state too
# (``gdn_colwarps_prefill``), so the arithmetic-recovery sweep publishes it
# instead of writing the retired process key. Its layer scope is owner state too.
_GDN_COLWARPS_PREFILL_ENV = "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_PREFILL"
_GDN_COLWARPS_PREFILL_FLAG = "GDN_COLWARPS_PREFILL"
# The ordered sparse-decode prerequisite is owner state too
# (``qsa_ordered_decode``): production runs the ordered route and every plan
# that keeps the non-ordered sparse owner publishes False. The retired process
# key is named here only so a caller-set value is recorded as discarded.
_QSA_ORDERED_DECODE_ENV = "HIPENGINE_QWEN4_EXP_QSA_ORDERED_DECODE"
_Q8_QSA_RESTORATION_EVIDENCE = (
    "benchmarks/results/2026-09-15-q8-blockscale-restoration/artifact.json"
)
_MOE_WMMA_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-29-gfx1151-qwen38-flash-next-wmma-moe27-production.json"
)
_STACK_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-29-gfx1151-qwen38-flash-next-production-mmq-prefill-dp4a43-stack.json"
)
_DECODE_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-29-gfx1151-qwen38-flash-next-production-dp4a-safe43-decode.json"
)
_GDN_PEER_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-29-gfx1151-qwen38-flash-next-production-gdn-peer35.json"
)
_GDN_COLWARPS_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-30-gfx1151-qwen38-flash-next-gdn-colwarps27-production.json"
)
_GR_SIGMOID_MEAN_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-31-gfx1151-qwen38-flash-next-p3-gr-sigmoid-mean.json"
)
_ROUTER_F32_TILE4_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-31-gfx1151-qwen38-flash-next-p3-router-f32-tile4.json"
)
_ROUTER_WARP_REDUCE_EVIDENCE = (
    "benchmarks/results/2026-09-27-router-warp-reduce/"
)
_ROUTER_DPP_EVIDENCE = (
    "benchmarks/results/2026-10-05-qwen4exp-router-dpp/README.md"
)
# Named router producers. Strict/Q4_K_M keep tile4; the UD production plan
# selects the F16-operand GEMM below, and ordered DPP is the
# arithmetic-recovery default and a named gate choice. The retired
# ``HIPENGINE_QWEN4_EXP_ROUTER_VARIANT`` key is recorded only so a caller value
# the owner publication makes inert is still reported.
_ROUTER_VARIANT_ENV = "HIPENGINE_QWEN4_EXP_ROUTER_VARIANT"
_ROUTER_TILE4_VARIANT = "f32_hidden_token_tile4_dense_exact"
_ROUTER_PRODUCER_SCOPE = "qwen4exp_multirow_f32_router"
_ROUTER_WARP_REDUCE_VARIANT = "f32_hidden_warp_reduce_dense_exact"
_ROUTER_DPP_VARIANT = "f32_hidden_token_tile4_dpp_exact"
# One-barrier ordered DPP passed the natural-input/full-state canonical gate
# and improves prefill in the same-residency twelve-case model-wall campaign.
# Keep the exact tile4 parent as the strict fallback and temporary rollback.
# The F16-operand WMMA GEMM is the UD production plan's router producer; see
# _f16_route_selections for the replacement it performs.
_ROUTER_F16_GEMM_VARIANT = "f32_hidden_f16_wmma_gemm"


def _selected_router_producer_variant(*, recovery: bool = False) -> str:
    """Return the plan's router producer before the manifest is resolved.

    The plan default is ordered DPP for the arithmetic-recovery plan and the
    exact tile4 parent otherwise, so strict and Q4_K_M production keep tile4.
    The UD production plan then replaces the DPP default with the F16-operand
    GEMM in the manifest. The binder publishes the resolved manifest selection
    as request-local runner state; a gate arm names a different producer on the
    runner it measures, so no process key selects this leaf.
    """

    return _ROUTER_DPP_VARIANT if recovery else _ROUTER_TILE4_VARIANT


_GDN_WIDE_VARIANT = "qwen4exp_sigmoid_wave_norm_prefill"
_GDN_NARROW_VARIANT = "qwen4exp_sigmoid_wave_norm_narrow_prefill"
_GDN_NARROW_SCOPE = "prefill_rows_2_4096_serial_gdn_hk16_hv48_d128"
_GDN_PRESCALE_VARIANT = "qwen4exp_sigmoid_prescale_prefill"
_QWEN4_GDN_NARROW_SCOPE = "prefill_rows_2_4096_serial_gdn_hk16_hv32_d128"
# The tile-16 GDN prefill leaf is request-local generator/runner state
# (``gdn_tile16_variant``), published from the plan's own tiled-GDN selection.
# ``None`` keeps the directly imported tile-16 parent, which is what the strict
# binder publishes; the multi-column owner is the value for every production
# quant that keeps the columnwarp gate open. The retired process key below is
# kept only so a stale export is reported as a discarded pre-binder value.
_GDN_TILE16_VARIANT_ENV = "HIPENGINE_QWEN4_EXP_GDN_TILE16_VARIANT"
_GDN_TILE16_MULTI_VARIANT = "qwen4exp_gdn_tiled16_multi_prefill"
_GDN_NARROW_EVIDENCE = (
    "benchmarks/results/2026-10-06-qwen4exp-gdn-narrow-index/README.md"
)


def _selected_gdn_prefill_variant(requested: str | None = None) -> str:
    """Resolve the UD production plan's serial owner, including an explicit rollback.

    ``requested`` is a named, scoped plan-construction argument: the plan is
    registered with it and the binder republishes the resulting manifest row as
    request-local runner state. No process-wide switch selects this leaf.
    """

    value = str(requested or "").strip() or _GDN_NARROW_VARIANT
    if value not in (_GDN_WIDE_VARIANT, _GDN_NARROW_VARIANT):
        raise ValueError(
            "gdn_prefill_variant must name the wide or narrow wave-norm "
            f"variant; got {value!r}"
        )
    return value


_DENSE_WIDE_TAIL_PARENT = "dense_wide256_f16in_f32_f32_out"
_DENSE_WIDE_TAIL_PADDED = "dense_wide256_padded_f16in_f32_f32_out"
_DENSE_WIDE_TAIL_SCOPE = "prefill_rows_512_4096_k10240_n320_dense_wide_layers13_47"
_DENSE_WIDE_TAIL_EVIDENCE = (
    "benchmarks/results/2026-10-06-qwen4exp-dense-wide-padded-gate/README.md"
)


_DENSE_F16_GEMM_SCOPE = "prefill_rows_ge64_n_ge16_k_multiple32_dense_projection"
_PLE_WIDE_SCOPE = "prefill_rows_512_4096_k2048_n2048_or_8192_dense_bf16"
_INDEXER_SCOPE = "prefill_rows_512_4096_k2048_n128_or_512_dense_bf16"
_BF16_PROJECTION_SCOPES = {_PLE_WIDE_SCOPE: "bf16_wide", _INDEXER_SCOPE: "bf16_indexer"}
_DENSE_BF16_K2048_ROWTILE8_SCOPE = "prefill_rows_512_4096_k2048_dense_bf16"
_DENSE_F16_GEMM_PARENT = "f32_hidden_f32_out"


def _dense_f16_gemm_selections(*, production: bool) -> tuple[VariantSelection, ...]:
    return tuple(_selection(
        "dense_gemv", f"{_DENSE_F16_GEMM_SCOPE}_{quant}",
        "f16_wmma_f32_hidden_f32_out" if production else "f32_hidden_f32_out",
        "f32_hidden_f32_out", quant,
        evidence=_F16_ROUTE_EVIDENCE if production else None,
    ) for quant in ("bf16", "f32"))


_GR_WIDE_PROJECTION_SCOPE = "prefill_rows_ge257_branch4_k_multiple64_gr_up_projection"
# The GR-up wide tile is the plan's own decision, published as request-local
# runner state rather than the retired ``HIPENGINE_QWEN4_EXP_GR_WIDE`` key. The
# retired name is recorded only so a caller value the owner publication makes
# inert is still reported.
_GR_WIDE_ENV = "HIPENGINE_QWEN4_EXP_GR_WIDE"
_GR_WIDE_VARIANT = "dense_wide256_f32_f32_out"


def _gr_wide_projection_selection(*, production: bool) -> VariantSelection:
    # Describe the projection arithmetic shared by the fused and unfused wide
    # epilogues, not a composite leaf: the runner also handles residual/scales
    # and F16 mirrors, which are not arguments to this linear registry ABI.
    return _selection(
        "linear", _GR_WIDE_PROJECTION_SCOPE,
        "dense_wide256_f32_f32_out" if production else "coltile8_rowbatch4_f32_f32_out",
        "coltile8_rowbatch4_f32_f32_out", "gguf_q8_0",
        evidence=_F16_ROUTE_EVIDENCE if production else None,
    )


_DENSE_WIDE_COMPOSITION_SCOPE = "prefill_rows_ge257_k_multiple64_dense_wide_layers0_47"


def _dense_wide_composition_selection(*, production: bool) -> VariantSelection:
    return _selection(
        "linear", _DENSE_WIDE_COMPOSITION_SCOPE,
        "dense_wide256_f32_f32_out" if production else "coltile8_rowbatch4_f32_f32_out",
        "coltile8_rowbatch4_f32_f32_out", "gguf_q8_0",
        evidence=_F16_ROUTE_EVIDENCE if production else None,
    )


_GDN_COMPOSITION_SCOPE = "prefill_rows_ge2_d128_tiled_gdn_layers0_47"


def _gdn_composition_selection(*, production: bool) -> VariantSelection:
    return _selection(
        "gdn_recurrence_norm_gate", _GDN_COMPOSITION_SCOPE,
        "qwen4exp_gdn_rowsplit_prefill" if production else "qwen4exp_sigmoid_strict_prefill",
        "qwen4exp_sigmoid_strict_prefill", "f32_state",
        evidence=_F16_ROUTE_EVIDENCE if production else None,
    )


def _dense_wide_tail_selection(*, production: bool) -> VariantSelection:
    selected = "coltile8_rowbatch4_f32_f32_out"
    if production:
        selected = _DENSE_WIDE_TAIL_PADDED
    return _selection(
        "linear", _DENSE_WIDE_TAIL_SCOPE, selected,
        "coltile8_rowbatch4_f32_f32_out", "gguf_q8_0",
        evidence=_DENSE_WIDE_TAIL_EVIDENCE if production else None,
    )


_ROUTER_LOGITS_SELECTED_VARIANT = _selected_router_producer_variant()
_ROUTER_UD_LOGITS_SELECTED_VARIANT = _selected_router_producer_variant(recovery=True)
_ROUTER_VARIANT_EVIDENCE = {
    _ROUTER_TILE4_VARIANT: _ROUTER_F32_TILE4_EVIDENCE,
    _ROUTER_WARP_REDUCE_VARIANT: _ROUTER_WARP_REDUCE_EVIDENCE,
    _ROUTER_DPP_VARIANT: _ROUTER_DPP_EVIDENCE,
    _ROUTER_F16_GEMM_VARIANT: _F16_ROUTE_EVIDENCE,
}
_ROUTER_LOGITS_EVIDENCE = _ROUTER_VARIANT_EVIDENCE[_ROUTER_LOGITS_SELECTED_VARIANT]
_GR_UP_SIGMOID_MEAN_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-31-gfx1151-qwen38-flash-next-p3-gr-up-sigmoid-mean.json"
)
_QSA_DENSE_FIXED256_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-31-gfx1151-qwen38-flash-next-p4-qsa-dense-fixed256.json"
)
_DEVICE_ARGMAX_EVIDENCE = (
    "benchmarks/results/"
    "2026-08-31-gfx1151-qwen38-flash-next-p5-device-argmax.json"
)
_QSA_ORDERED_DECODE_EVIDENCE = (
    "benchmarks/results/"
    "2026-09-02-gfx1151-qwen38-flash-next-p6-qsa-ordered-decode.json"
)
_QSA_ORDERED_DECODE_V2_EVIDENCE = (
    "benchmarks/results/"
    "2026-09-08-framework-qwen4exp-qsa-ordered-v2-production.json"
)
_HALO_PF13_EVIDENCE = (
    "benchmarks/results/"
    "2026-09-04-gfx1151-qwen38-flash-next-halo-pf13-production-refresh.json"
)
_GR_UP_DPP_ENGINE_EVIDENCE = (
    "benchmarks/results/2026-10-05-qwen4exp-gr-dpp-reduction/README.md"
)


def _selection(
    layer: str,
    scope: str,
    selected: str,
    fallback: str,
    quant: str,
    *,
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


def _moe_decode_selections() -> tuple[VariantSelection, ...]:
    # Gate/up only applies inside the separate DP4A prerequisite. Declaring
    # its conditional owner does not enable DP4A in the recovery composition.
    return tuple(_selection("linear", scope, parent, parent, quant)
                 for scope, quant, _, parent in _MOE_DECODE_WARP_SCOPES.values())


def _strict_selections(*, recovery: bool = False) -> tuple[VariantSelection, ...]:
    selections = (
        *_moe_decode_selections(),
        _selection("gdn_recurrence_norm_gate", "decode_c1_d128",
                   "qwen4exp_sigmoid_strict", "qwen4exp_sigmoid_strict", "f32_state"),
        _selection(
            "gdn_recurrence_norm_gate", "prefill_rows_ge16_hk16_hv32_48_d128_layers27_47",
            "qwen4exp_sigmoid_strict_prefill", "qwen4exp_sigmoid_strict_prefill", "f32_state",
        ),
        _selection("linear","prefill_rows_ge512_k2560_n12288_raw_q",
                   "coltile8_rowbatch4_f32_f32_out","coltile8_rowbatch4_f32_f32_out","gguf_q8_0"),
        _selection(
            "linear","prefill_rows_ge512_token_major_mapped_q8_down",
            "selected_gemv_bf16_bf16_out","selected_gemv_bf16_bf16_out","gguf_q8_0",
        ),
        _selection(
            "linear", "prefill_gdn_qkv_ssm_prepacked_mmq",
            "coltile8_rowbatch4_f32_f32_out", "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
        ),
        _selection(
            "linear", "prefill_exact_q8_f32_coltile",
            "coltile8_rowbatch4_f32_f32_out", "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
        ),
        _selection(
            "gdn_recurrence_norm_gate", "prefill_rows_ge2_serial_gdn_hk16_hv48_d128",
            "qwen4exp_sigmoid_strict_prefill", "qwen4exp_sigmoid_strict_prefill",
            "f32_state",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge64_lt512_exact_grouped_q5_1_down",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge512_k640_exact_grouped_q5_1_down",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q4_gate_up",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
        ),
        _selection(
            "qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16",
            "strict_rows_spans", "strict_rows_spans", "bf16_kv",
        ),
        _selection(
            "linear",
            "ungrouped_prefill_rows_ge64_q5k_gate_up",
            "selected_gemv_bf16_bf16_out",
            "selected_gemv_bf16_bf16_out",
            "gguf_q5_k",
        ),
        _selection(
            "argmax",
            "qwen4exp_normal_greedy_output",
            "top1_i64",
            "top1_i64",
            "f32",
            evidence=_DEVICE_ARGMAX_EVIDENCE,
        ),
        _selection(
            "paged_attn_decode",
            "qwen4exp_multirow_dense_qsa",
            "bf16_context_batch_paged_c1_exact_spans",
            "bf16_context_batch_spans",
            "w4_paro",
            evidence=_QSA_DENSE_FIXED256_EVIDENCE,
        ),
        _selection(
            "qsa_sparse_attention",
            "qwen4exp_c1_h256_indexed_sparse_decode",
            "strict_spans",
            "strict_spans",
            "bf16_kv",
        ),
        _selection(
            "qsa_sparse_attention",
            "qwen4exp_c1_h256_indexed_sparse_decode_v2",
            "strict_spans",
            "strict_spans",
            "bf16_kv",
        ),
        _selection(
            "qsa_sparse_attention",
            "sparse_h256_page256_rows_1_8",
            QSA_ORDERED_ROWS_VARIANT,
            QSA_ORDERED_ROWS_VARIANT,
            "bf16_kv",
        ),
        _selection(
            "linear+gr_gated_mean",
            "qwen4exp_rows_gt256_gr_up",
            "coltile2_branch4_rowbatch4_f32_exact",
            "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
            evidence=_GR_UP_SIGMOID_MEAN_EVIDENCE,
        ),
        _selection(
            "router_logits",
            _ROUTER_PRODUCER_SCOPE,
            _ROUTER_TILE4_VARIANT,
            "f32_hidden",
            "f32",
            evidence=_ROUTER_F32_TILE4_EVIDENCE,
        ),
        _selection(
            "gr_gated_mean_sigmoid",
            "all_gr_reads_rows_le256",
            "strict",
            "strict_unfused",
            "f32",
            evidence=_GR_SIGMOID_MEAN_EVIDENCE,
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_layers27_47_gate_up",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_layers27_47_down",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_lt64_exact_grouped_q5_1_down",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
        ),
        _selection(
            "linear",
            "grouped_prefill_rows_lt512_q8_0_expert_down",
            "selected_gemv_bf16_bf16_out",
            "selected_gemv_bf16_bf16_out",
            "gguf_q8_0",
        ),
        _selection(
            "linear", "grouped_prefill_rows_ge512_q8_0_expert_down",
            "selected_gemv_bf16_bf16_out", "selected_gemv_bf16_bf16_out",
            "gguf_q8_0",
        ),
        _selection(
            "linear",
            "prefill_policy_qwen4exp_raw_q8_shapes",
            "coltile8_rowbatch4_f32_f32_out",
            "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
        ),
        _selection(
            "gdn_recurrence_norm_gate",
            "prefill_rows_ge2_layers27_47_gdn",
            "qwen4exp_sigmoid_strict_prefill",
            "qwen4exp_sigmoid_strict_prefill",
            "f32_state",
        ),
        _selection(
            "linear",
            "decode_c1_calibrated_q4_dp4a_43_layers",
            "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out",
            "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out",
            "gguf_q4_k",
        ),
    )
    if recovery:
        return _recovery_gdn_scopes(
            selections, variant="qwen4exp_sigmoid_strict_prefill", evidence=None,
        ) + (_dense_wide_tail_selection(production=False),
             _gdn_composition_selection(production=False),
             _dense_wide_composition_selection(production=False),
             _gr_wide_projection_selection(production=False),
             *_dense_f16_gemm_selections(production=False))
    return selections


_QWEN4_35B_EXACT_EVIDENCE = "benchmarks/results/2026-12-04-gfx1151-qwen4-exact-routes.json"
_GROUPED_ROW4 = "selected_grouped_row4_gemv_bf16_bf16_out"
_SELECTED_DOWN_DECODE_SCOPE = "qwen4exp_c1_routed_down_pack8"
_SELECTED_DOWN_DECODE_PACK8 = "selected_pack8_gemv_bf16_bf16_out"
_WINDOW_EXPERT_QUANTS = ("gguf_iq4_xs", "gguf_iq3_s", "gguf_iq3_xxs", "gguf_q4_k")
_QSA_PREFILL_SCOPE = "prefill_h256_page256_sparse_rows_ge16"
_QSA_PREFILL_PAGE256 = "strict_h256_page256_wave_rows_spans"
_QSA_PREFILL_QUAD16_SCOPE = "prefill_h256_page256_q16_kv2_quad"
_QSA_PREFILL_QUAD = "strict_h256_head_quad_rows_spans"
_QWEN4_35B_QSA_PREFILL_EVIDENCE = "benchmarks/results/2026-12-04-gfx1151-qwen4-qsa-prefill.json"
_QWEN4_35B_REPAIR_EVIDENCE = "benchmarks/results/2026-12-04-gfx1151-qwen4-exact-integer-prefill.json"
_Q4K_REPAIR_SCOPE = "prefill_qwen4_q4k_gate_up_exact_repair"
_Q4K_IU8 = "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
_Q4K_REPAIR_FALLBACK = "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out"
_QWEN4_35B_Q4_REPAIR_EVIDENCE = "benchmarks/results/2026-12-04-gfx1151-qwen4-q4-repair.json"
_Q5K_REPAIR_SCOPE = "prefill_rows_ge2_q5k_gate_up_exact_repair"
_Q5K_IU8 = "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
_Q8_RAW_PREFILL_SCOPE = "prefill_policy_qwen4exp_raw_q8_shapes"
_Q8_WAVE_SCALE = "coltile8_rowbatch4_wave_scale_f32_f32_out"
_Q8_CHECKED_SCOPE = "prefill_qwen4_35b_dense_q8_complete_tiles"
_Q8_FIXED_SCOPE = "prefill_qwen4_35b_dense_q8_k512_or_k4096_n2048"
_Q8_GROUP4_SCOPE = "prefill_qwen4_35b_large_dense_q8_k2048_n8192"
_Q8_BLOCK_STAGE_SCOPE = "prefill_qwen4_35b_dense_q8_k2048_complete_32_rows"
_Q8_CHECKED_VARIANT = "coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
_QWEN4_35B_Q8_SCHEDULE_EVIDENCE = "benchmarks/results/2026-12-04-gfx1151-qwen4-q8-schedule.json"
_ORDERED_SCOPE = "qwen4exp_c1_h256_indexed_sparse_decode"
_ORDERED_V1 = "strict_ordered_three_pass_spans"
_ORDERED_V2 = "strict_ordered_three_pass_v2_spans"


def _qwen4_35b_exact_selections() -> tuple[VariantSelection, ...]:
    replacements = {
        "ungrouped_prefill_rows_ge64_q5k_gate_up": _GROUPED_ROW4,
        _ORDERED_SCOPE: _ORDERED_V1,
        _ORDERED_SCOPE + "_v2": _ORDERED_V2,
        _QSA_PREFILL_SCOPE: _QSA_PREFILL_PAGE256,
        _Q8_RAW_PREFILL_SCOPE: _Q8_WAVE_SCALE,
        _GR_DPP_SCOPE: _GR_DPP_VARIANT,
    }
    evidence_by_scope = {
        _QSA_PREFILL_SCOPE: _QWEN4_35B_QSA_PREFILL_EVIDENCE,
        _Q8_RAW_PREFILL_SCOPE: _QWEN4_35B_REPAIR_EVIDENCE,
        _GR_DPP_SCOPE: _QWEN4_35B_Q8_SCHEDULE_EVIDENCE,
    }
    return tuple(
        replace(row, selected_variant=replacements[row.scope], evidence_artifact=(
            evidence_by_scope.get(row.scope, _QWEN4_35B_EXACT_EVIDENCE)
        ))
        if row.scope in replacements else row
        for row in _strict_selections()
    ) + (
        _selection("router_logits", "prefill_rows_33_4096_k2048_e256_vector_router",
                   QWEN4_ROUTER_FIXED_VARIANT, _ROUTER_TILE4_VARIANT, "f32",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-router-fixed.json"),
        _selection("linear", "prefill_rows_ge64_exact_grouped_down_gguf_q5_k",
                   "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out",
                   "selected_grouped_k512_col4_gemv_bf16_bf16_out", "gguf_q5_k",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-expert-down-dpp.json"),
        _selection("linear", "prefill_sorted_compact_rows_ge8192_exact_grouped_down_q5_k",
                   Q5_GROUPED_K512_PINGPONG_VARIANT,
                   "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out", "gguf_q5_k",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-q5-down-pingpong.json"),
        _selection("linear", "prefill_rows_ge64_exact_grouped_down_gguf_q6_k",
                   Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
                   Q6_GROUPED_K512_COL8_DPP_VARIANT, "gguf_q6_k",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-q6-down-coalesced.json"),
    ) + tuple(
        _selection("linear", f"{_SELECTED_DOWN_DECODE_SCOPE}_{quant}", DOWN_K512_DECODE_BLOCK_VARIANT,
                   _SELECTED_DOWN_DECODE_PACK8, quant,
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-down-k512-block.json")
        for quant in ("gguf_q5_k", "gguf_q6_k")
    ) + (
        _selection("qsa_sparse_attention", _QSA_PREFILL_QUAD16_SCOPE,
                   _QSA_PREFILL_QUAD, _QSA_PREFILL_PAGE256, "bf16_kv",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-qsa-quad16.json"),
        _selection("qsa_sparse_attention", "prefill_h256_page256_q16_kv2_quad_stride2051_rows_ge1024",
                   QSA_HEAD_QUAD_SINGLE_EXP_VARIANT, _QSA_PREFILL_QUAD, "bf16_kv",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-qsa-single-exp.json"),
        *(_selection("dense_gemv", scope, DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT,
                     DENSE_BF16_K2048_ROWTILE8_VARIANT, "bf16")
          for scope in _BF16_PROJECTION_SCOPES),
        _selection("dense_gemv", _DENSE_BF16_K2048_ROWTILE8_SCOPE,
                   DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT, DENSE_BF16_K2048_ROWTILE8_VARIANT, "bf16",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-bf16-coltile.json"),
        _selection("linear", "qwen4exp_c1_q4k_fused_gate_up_k2048", Q4_GATE_DECODE_NATIVE_VARIANT,
                   "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out", "gguf_q4_k",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q4k-gate-decode.json"),
        _selection("linear", "qwen4exp_c1_q5k_gate_up_k2048",
                   Q5_GATE_DECODE_BLOCK_VARIANT, "selected_k2048_dpp_decode_bf16_bf16_out",
                   "gguf_q5_k", evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q5k-gate-block.json"),
        _selection("gdn_recurrence_norm_gate", _QWEN4_GDN_NARROW_SCOPE, _GDN_PRESCALE_VARIANT,
                   _GDN_NARROW_VARIANT, "f32_state",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-gdn-prescale.json"),
        _selection("linear+gr_gated_mean", "prefill_qwen4_35b_gr_up_k256_full_rows",
                   GR_UP_K256_PARALLEL_PREFILL_VARIANT,
                   "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32_exact", "gguf_q8_0",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-gr-parallel-gate.json"),
        _selection("linear", _Q8_CHECKED_SCOPE, _Q8_CHECKED_VARIANT,
                   "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out", "gguf_q8_0",
                   evidence=_QWEN4_35B_Q8_SCHEDULE_EVIDENCE),
        _selection("linear", _Q8_FIXED_SCOPE, Q8_FIXED_PREFILL_VARIANT, _Q8_CHECKED_VARIANT,
                   "gguf_q8_0", evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q8-fixed.json"),
        _selection("linear", _Q8_GROUP4_SCOPE, Q8_GROUP4_PREFILL_VARIANT, _Q8_CHECKED_VARIANT,
                   "gguf_q8_0", evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q8-group4.json"),
        _selection("linear", _Q8_BLOCK_STAGE_SCOPE, Q8_BLOCK_STAGE_PREFILL_VARIANT, _Q8_CHECKED_VARIANT,
                   "gguf_q8_0", evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-q8-block-stage.json"),
        _selection("moe_linear", _Q4K_REPAIR_SCOPE, _Q4K_IU8, _Q4K_REPAIR_FALLBACK,
                   "gguf_q4_k", evidence=_QWEN4_35B_Q4_REPAIR_EVIDENCE),
        _selection("moe_linear", _Q4K_REPAIR_SCOPE + "_token_packed_2048_512_top8",
                   Q4K_RISK_TOKEN_PACKED_VARIANT, _Q4K_IU8, "gguf_q4_k",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q4-token-pack.json"),
        _selection("moe_linear", _Q4K_REPAIR_SCOPE + "_epilogue",
                   "selected_dual_sparse_exact_repair_bf16", _Q4K_REPAIR_FALLBACK,
                   "gguf_q4_k", evidence=_QWEN4_35B_Q4_REPAIR_EVIDENCE),
        _selection("moe_linear", _Q4K_REPAIR_SCOPE + "_epilogue_k2048_wave32",
                   Q4K_REPAIR_WAVE32_VARIANT, "selected_dual_sparse_exact_repair_bf16",
                   "gguf_q4_k", evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-q4-wave32-repair.json"),
        _selection("moe_linear", _Q5K_REPAIR_SCOPE, _Q5K_IU8, _GROUPED_ROW4,
                   "gguf_q5_k", evidence=_QWEN4_35B_REPAIR_EVIDENCE),
        _selection("moe_linear", _Q5K_REPAIR_SCOPE + "_token_packed_2048_512_top8",
                   Q5K_RISK_TOKEN_PACKED_VARIANT, _Q5K_IU8, "gguf_q5_k",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q5-token-pack.json"),
        _selection("moe_linear", _Q5K_REPAIR_SCOPE + "_epilogue",
                   "selected_dual_sparse_exact_repair_k2048_dpp_bf16",
                   "selected_dual_sparse_exact_repair_bf16", "gguf_q5_k",
                   evidence="benchmarks/results/2026-12-04-gfx1151-qwen4-q5k-repair-native.json"),
        _selection("linear", "qwen4exp_single_row_vocab_projection",
                   Q6_VOCAB_FIXED_DECODE_VARIANT, "vocab_pack8_gemv_f32_f32_out", "gguf_q6_k",
                   evidence="benchmarks/results/2026-12-05-gfx1151-qwen4-q6-head-fixed.json"),
    )


#: Flash-Next UD production scopes that name Flash-Next's own GDN head
#: geometry (hv48). Qwen4-35B-A3B selects its serial GDN owner on its own hv32
#: scope, so these rows would only shadow that choice.
_FLASH_NEXT_ONLY_PRODUCTION_SCOPES = frozenset({
    _GDN_NARROW_SCOPE,
    "prefill_rows_gt4096_serial_gdn_hk16_hv48_d128",
})


def _ud_production_overrides(
    *, gdn_prefill_variant: str | None = None,
) -> dict[tuple[str, str], VariantSelection]:
    """The UD production plan's choices that differ from its strict plan."""

    strict = {(row.layer, row.scope): row for row in _strict_selections(recovery=True)}
    return {
        (row.layer, row.scope): row
        for row in _f16_route_selections(gdn_prefill_variant=gdn_prefill_variant)
        if row.scope not in _FLASH_NEXT_ONLY_PRODUCTION_SCOPES
        and row.selected_variant != strict[(row.layer, row.scope)].selected_variant
    }


def _qwen4_35b_strict_selections() -> tuple[VariantSelection, ...]:
    """Qwen4-35B-A3B exact routes plus the strict rows of every UD production scope.

    The production plan may only select scopes the strict plan declares, so a
    UD production scope that the exact plan does not name enters here with the
    UD strict plan's own selection.
    """

    exact = _qwen4_35b_exact_selections()
    named = {(row.layer, row.scope) for row in exact}
    ud_strict = {(row.layer, row.scope): row for row in _strict_selections(recovery=True)}
    return exact + tuple(
        ud_strict[key] for key in _ud_production_overrides() if key not in named
    )


def _qwen4_35b_production_selections(
    *, gdn_prefill_variant: str | None = None,
) -> tuple[VariantSelection, ...]:
    """The UD production lane on Qwen4-35B-A3B's own strict plan.

    Every scope the UD production plan changes relative to its strict plan
    takes the production choice; every other scope keeps the Qwen4-35B exact
    route. A new model in the family inherits the family's production plan:
    the routes' dispatch-time guards decide which shapes they cover.
    """

    overrides = _ud_production_overrides(gdn_prefill_variant=gdn_prefill_variant)
    # The 35B production plan keeps the strict dense projection. The F16 WMMA
    # dense projection is inside the operator gate, but the model-quality gate
    # measured mixed_ja_en +0.0129 with the strict projection; the fast route
    # measured +0.0282. The GDN rowsplit prefill stays: rolling it back costs
    # about 62% of prefill. See
    # benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-dense-f16.json.
    for quant in ("bf16", "f32"):
        key = ("dense_gemv", f"{_DENSE_F16_GEMM_SCOPE}_{quant}")
        if key in overrides:
            row = overrides[key]
            overrides[key] = replace(
                row, selected_variant=row.strict_fallback_variant
            )
    # Every production row falls back to this plan's own strict selection.
    return tuple(
        replace(overrides.get((row.layer, row.scope), row),
                strict_fallback_variant=row.selected_variant)
        for row in _qwen4_35b_strict_selections()
    )


def _recovery_gdn_scopes(
    selections: tuple[VariantSelection, ...], *, variant: str,
    evidence: str | None,
) -> tuple[VariantSelection, ...]:
    """Split UD's serial scope equally in strict and production plans."""

    result = []
    for selection in selections:
        if (selection.layer != "gdn_recurrence_norm_gate"
                or selection.scope == "decode_c1_d128"):
            result.append(selection)
        elif selection.scope == "prefill_rows_ge2_serial_gdn_hk16_hv48_d128":
            result.append(replace(
                selection, scope=_GDN_NARROW_SCOPE, selected_variant=variant,
                evidence_artifact=evidence or selection.evidence_artifact,
            ))
            result.append(replace(
                selection, scope="prefill_rows_gt4096_serial_gdn_hk16_hv48_d128",
            ))
        # UD disables all peer/tiled routes. Their historical layer scopes
        # overlap this serial scope and do not describe actual dispatch.
    return tuple(result)


def _production_selections(
    *, recovery: bool = False, gdn_prefill_variant: str | None = None,
) -> tuple[VariantSelection, ...]:
    selections = (
        *_moe_decode_selections(),
        _selection("gdn_recurrence_norm_gate", "decode_c1_d128",
                   "qwen4exp_sigmoid_strict", "qwen4exp_sigmoid_strict", "f32_state"),
        _selection(
            "gdn_recurrence_norm_gate", "prefill_rows_ge16_hk16_hv32_48_d128_layers27_47",
            # Multi-column supersedes the DPP route: same kernel template with an 8-wide
            # per-warp column tile instead of 1, so one k-load feeds eight columns. Measured
            # 1.34x-1.68x faster than the DPP incumbent across 512/1024/2048/4096 tokens at
            # Hk16/Hv48/Dk=Dv=128 on gfx1151, at NMSE ~1.8e-14 (fp32 round-off). Production
            # numerical gates pass (mean KL 8.92e-05, max 4.45e-03, top-1 777/780); the one
            # task finding is shared with the strict arm, not a regression. The DPP route
            # stays registered as the strict fallback.
            #
            # Unconditional on purpose: the declaration has to name the route the binder
            # dispatches. The owning generator/runner carries that name now
            # (``gdn_tile16_variant``), and the binding names the multi-column route for
            # every profile that keeps the column-warp gate open. The recovery profile
            # closes that gate and deactivates tiled variants BY NAME below, so its own
            # declaration is replaced with its exact owner before the manifest is built -
            # an unconditional row therefore leaves the recovery manifest byte-identical
            # while fixing the profile that dispatches it.
            # A conditional row is what let the q4_k_m manifest declare the tiled16 route
            # while 1350 dispatches of the multi-column route ran underneath it.
            "qwen4exp_gdn_tiled16_multi_prefill",
            "qwen4exp_sigmoid_strict_prefill", "f32_state",
            evidence="benchmarks/results/2026-09-30-qwen4exp-gdn-multicolumn-ab/artifact.json",
        ),
        _selection("linear","prefill_rows_ge512_k2560_n12288_raw_q",
                   "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out",
                   "coltile8_rowbatch4_f32_f32_out","gguf_q8_0",
                   evidence="benchmarks/results/2026-09-07-framework-qwen4exp-mmq-token64-production.json"),
        _selection(
            "linear","prefill_rows_ge512_token_major_mapped_q8_down",
            "selected_grouped_row4_register_gemv_bf16_bf16_out",
            "selected_gemv_bf16_bf16_out","gguf_q8_0",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-q8-down-register-production.json",
        ),
        _selection(
            "linear", "prefill_exact_q8_f32_coltile",
            "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out",
            "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
            evidence="benchmarks/results/2026-09-29-qwen4exp-q8-coltile-pipeline/artifact.json",
        ),
        _selection(
            "gdn_recurrence_norm_gate", "prefill_rows_ge2_serial_gdn_hk16_hv48_d128",
            "qwen4exp_sigmoid_wave_norm_prefill", "qwen4exp_sigmoid_strict_prefill",
            "f32_state",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-gdn-wave-norm-owner.json",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge64_lt512_exact_grouped_q5_1_down",
            "selected_grouped_prefill_pair2_fold128_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
            evidence="benchmarks/results/2026-09-06-framework-qwen4exp-q51-fold128-production.json",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge512_k640_exact_grouped_q5_1_down",
            "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-q51-row-publish-production.json",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge2_lt64_exact_grouped_q4_gate_up",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
            evidence="benchmarks/results/2026-09-05-framework-qwen4exp-prefill-promotion.json",
        ),
        _selection(
            "moe_linear", "prefill_rows_ge64_exact_grouped_q4_gate_up",
            "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-q4-iu8-exact-production.json",
        ),
        _selection(
            "qsa_sparse_attention", "prefill_h256_page256_sparse_rows_ge16",
            "strict_h256_head_quad_rows_spans", "strict_rows_spans", "bf16_kv",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-qsa-head-quad-production.json",
        ),
        _selection(
            "linear",
            "ungrouped_prefill_rows_ge64_q5k_gate_up",
            "selected_grouped_row4_gemv_bf16_bf16_out",
            "selected_gemv_bf16_bf16_out",
            "gguf_q5_k",
            evidence="benchmarks/results/2026-09-05-framework-qwen4exp-row4-production.json",
        ),
        _selection(
            "argmax",
            "qwen4exp_normal_greedy_output",
            "top1_i64",
            "top1_i64",
            "f32",
            evidence=_DEVICE_ARGMAX_EVIDENCE,
        ),
        _selection(
            "paged_attn_decode",
            "qwen4exp_multirow_dense_qsa",
            "bf16_context_batch_paged_c1_exact_spans",
            "bf16_context_batch_paged_c1_exact_spans",
            "w4_paro",
            evidence=_QSA_DENSE_FIXED256_EVIDENCE,
        ),
        _selection(
            "qsa_sparse_attention",
            "qwen4exp_c1_h256_indexed_sparse_decode",
            "strict_ordered_three_pass_spans",
            "strict_spans",
            "bf16_kv",
            evidence=_QSA_ORDERED_DECODE_EVIDENCE,
        ),
        _selection(
            "qsa_sparse_attention",
            "qwen4exp_c1_h256_indexed_sparse_decode_v2",
            "strict_ordered_three_pass_v2_spans",
            "strict_spans",
            "bf16_kv",
            evidence=_QSA_ORDERED_DECODE_V2_EVIDENCE,
        ),
        _selection(
            "qsa_sparse_attention",
            "sparse_h256_page256_rows_1_8",
            QSA_SPLIT_VARIANT,
            QSA_ORDERED_ROWS_VARIANT,
            "bf16_kv",
        ),
        _selection(
            "linear+gr_gated_mean",
            "qwen4exp_rows_gt256_gr_up",
            (
                "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
                if recovery
                else "coltile2_branch4_rowbatch4_wave_scale_f32_exact"
            ),
            "coltile2_branch4_rowbatch4_f32_exact",
            "gguf_q8_0",
            evidence=(
                _GR_UP_DPP_ENGINE_EVIDENCE
                if recovery
                else "benchmarks/results/2026-09-06-framework-qwen4exp-gr-wave-production.json"
            ),
        ),
        _selection(
            "router_logits",
            _ROUTER_PRODUCER_SCOPE,
            _ROUTER_UD_LOGITS_SELECTED_VARIANT if recovery else _ROUTER_LOGITS_SELECTED_VARIANT,
            "f32_hidden_token_tile4_dense_exact",
            "f32",
            evidence=(
                _ROUTER_VARIANT_EVIDENCE[_ROUTER_UD_LOGITS_SELECTED_VARIANT]
                if recovery else _ROUTER_LOGITS_EVIDENCE
            ),
        ),
        _selection(
            "gr_gated_mean_sigmoid",
            "all_gr_reads_rows_le256",
            "strict",
            "strict",
            "f32",
            evidence=_GR_SIGMOID_MEAN_EVIDENCE,
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_layers27_47_gate_up",
            "selected_dual_wmma_prefill_compact_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "gguf_q4_k",
            evidence=_MOE_WMMA_EVIDENCE,
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_layers27_47_down",
            "selected_grouped_wmma_prefill_compact_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
            evidence=_MOE_WMMA_EVIDENCE,
        ),
        _selection(
            "moe_linear",
            "prefill_rows_ge2_lt64_exact_grouped_q5_1_down",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_m1_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "gguf_q5_1",
            evidence=_HALO_PF13_EVIDENCE,
        ),
        _selection(
            "linear",
            "grouped_prefill_rows_lt512_q8_0_expert_down",
            "selected_grouped_gemv_bf16_bf16_out",
            "selected_gemv_bf16_bf16_out",
            "gguf_q8_0",
            evidence=_HALO_PF13_EVIDENCE,
        ),
        _selection(
            "linear", "grouped_prefill_rows_ge512_q8_0_expert_down",
            "selected_grouped_row4_register_gemv_bf16_bf16_out", "selected_gemv_bf16_bf16_out",
            "gguf_q8_0",
            evidence="benchmarks/results/2026-09-07-framework-qwen4exp-q8-down-register-production.json",
        ),
        _selection(
            "linear",
            "prefill_policy_qwen4exp_raw_q8_shapes",
            "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out",
            "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
            evidence="benchmarks/results/2026-09-06-framework-qwen4exp-mmq-raw-vector-production.json",
        ),
        _selection(
            "linear",
            "prefill_gdn_qkv_ssm_prepacked_mmq",
            "mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out",
            "coltile8_rowbatch4_f32_f32_out",
            "gguf_q8_0",
            evidence="benchmarks/results/2026-09-06-framework-qwen4exp-mmq-vec4-production.json",
        ),
        _selection(
            "gdn_recurrence_norm_gate",
            "prefill_rows_ge2_layers27_47_gdn",
            # tiled16_multi supersedes the columnwarps owner on the 27-47 window
            # after the full layer2 production-envelope admission on the UD lane
            # (2026-10-08: all aggregates and scopes, prefill_to_c1 top-1 18/18,
            # eligible for automatic admission; engine A/B +0.68% prefill with
            # 12/12 cases positive). The columnwarps/wave_norm chain stays
            # registered as the runtime fallback, and a diagnostic arm pins the
            # columnwarp parent on the runner it measures
            # (``gdn_tile16_prefill(runner, False)``); no process switch carries
            # the arm. The 2026-10-15 five-pair same-thermal 12-case
            # leave-one-out found no non-regressive win for removing the owner.
            "qwen4exp_gdn_tiled16_multi_prefill",
            "qwen4exp_sigmoid_strict_prefill",
            "f32_state",
            evidence="benchmarks/results/2026-10-08-qwen4exp-gdn-multicolumn-admission/gate.json",
        ),
        _selection(
            "linear",
            "decode_c1_calibrated_q4_dp4a_43_layers",
            "selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out",
            "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out",
            "gguf_q4_k",
            evidence=_DECODE_EVIDENCE,
        ),
    )
    if not recovery:
        return selections
    # Scope identifiers are shared with strict and remain stable. Select the
    # recovered owners while preserving the registered rollback contracts.
    inactive = {
        "qwen4exp_gdn_tiled16_dpp_prefill",
        "qwen4exp_gdn_tiled16_prefill",
        "qwen4exp_gdn_columnwarps_prefill",
        "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out",
        "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out",
        "mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out",
        "selected_dual_wmma_prefill_compact_bf16_bf16_out",
        "selected_grouped_wmma_prefill_compact_bf16_bf16_out",
    }
    replacements = {
        "selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out":
            "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out",
    }
    for selection in selections:
        if selection.selected_variant not in inactive:
            continue
        if selection.layer == "gdn_recurrence_norm_gate":
            replacements[selection.selected_variant] = "qwen4exp_sigmoid_wave_norm_prefill"
        elif selection.selected_variant.startswith("mmq128_"):
            replacements[selection.selected_variant] = "coltile8_rowbatch4_wave_scale_f32_f32_out"
        else:
            replacements[selection.selected_variant] = selection.strict_fallback_variant
    restored_q8_scopes = {
        "grouped_prefill_rows_lt512_q8_0_expert_down",
        "grouped_prefill_rows_ge512_q8_0_expert_down",
    }
    restored_qsa = {
        "strict_h256_head_quad_rows_spans", "strict_ordered_three_pass_spans",
        "strict_ordered_three_pass_v2_spans",
    }
    gdn_variant = _selected_gdn_prefill_variant(gdn_prefill_variant)
    selections = _recovery_gdn_scopes(
        selections, variant=gdn_variant,
        evidence=_GDN_NARROW_EVIDENCE if gdn_variant == _GDN_NARROW_VARIANT else None,
    )
    result = []
    for selection in selections:
        if selection.layer == "gdn_recurrence_norm_gate":
            result.append(selection)
            continue
        variant = replacements.get(selection.selected_variant, selection.selected_variant)
        restored = selection.selected_variant in restored_qsa
        if selection.scope in restored_q8_scopes:
            variant = "selected_grouped_blockscale_guarded_prefill_bf16_bf16_out"
            restored = True
        result.append(replace(
            selection,
            selected_variant=variant,
            evidence_artifact=(
                _Q4_DECODE_RECOVERY_EVIDENCE
                if selection.scope == "decode_c1_calibrated_q4_dp4a_43_layers"
                else _GR_UP_DPP_ENGINE_EVIDENCE
                if (
                    selection.layer == "linear+gr_gated_mean"
                    and selection.scope == "qwen4exp_rows_gt256_gr_up"
                )
                else selection.evidence_artifact
                if selection.layer == "router_logits"
                else _Q8_QSA_RESTORATION_EVIDENCE
                if restored
                else _ARITHMETIC_RECOVERY_EVIDENCE
            ),
        ))
    return tuple(result) + (_dense_wide_tail_selection(production=True),)


def selected_prefill_routes(owner: Any) -> dict[str, Any]:
    """Snapshot the effective owner choices used by the Q8 prefill layer gate."""
    from hipengine.runtime.gguf_linear import (
        resolve_q8_dense_wide_policy, resolve_q8_wmma_layers,
    )
    return {
        'q8_wmma_layers': resolve_q8_wmma_layers(owner).to_report(),
        'q8_dense_wide_policy': resolve_q8_dense_wide_policy(owner).to_report(),
        **({'loom_q8_enabled': True} if getattr(owner, 'loom_q8_enabled', False) else {}),
    }


def profile_ignored_overrides(owner: Any) -> dict[str, tuple[str, str]]:
    """Snapshot ambient values ignored by this owner's profile binding.

    Each entry maps a variable to ``(ambient_value, bound_value)``. Matching or
    absent ambient values are omitted. A rebind replaces only that owner's
    report; diagnostic owner scopes do not change this binding-time snapshot.
    """
    return dict(getattr(owner, '_profile_ignored_overrides', {}))


def _f16_route_selections(
    *, gdn_prefill_variant: str | None = None,
) -> tuple[VariantSelection, ...]:
    """The arithmetic-recovery plan with the F16-operand route overrides."""

    result = []
    replaced = set()
    for selection in _production_selections(
        recovery=True, gdn_prefill_variant=gdn_prefill_variant,
    ):
        key = (selection.layer, selection.scope, selection.registry_quant)
        variant = _F16_ROUTE_SCOPES.get(key)
        if (
            selection.layer == "router_logits"
            and selection.selected_variant == _ROUTER_DPP_VARIANT
        ):
            # The F16-operand WMMA GEMM producer: about 295 ms per 4096-token
            # prefill on the fastest FP32 producer against about 15 ms.
            selection = replace(
                selection,
                selected_variant=_ROUTER_F16_GEMM_VARIANT,
                evidence_artifact=_F16_ROUTE_EVIDENCE,
            )
        if variant is not None:
            replaced.add(key)
            selection = replace(
                selection,
                selected_variant=variant,
                evidence_artifact=_F16_ROUTE_EVIDENCE,
            )
        result.append(selection)
    missing = set(_F16_ROUTE_SCOPES) - replaced
    if missing:
        raise RuntimeError(
            f"Qwen4Exp F16 route plan lost scopes: {sorted(missing)!r}"
        )
    return tuple(result) + (_gdn_composition_selection(production=True),
                            _dense_wide_composition_selection(production=True),
                            _gr_wide_projection_selection(production=True),
                            *_dense_f16_gemm_selections(production=True))


def _record_owner_transport(generator: Any, env: str, value: str) -> None:
    """Record an ignored ambient value against the final owner selection."""
    report = profile_ignored_overrides(generator)
    previous = os.environ.get(env)
    if previous is not None and previous != value:
        report[env] = (previous, value)
    else:
        report.pop(env, None)
    generator._profile_ignored_overrides = report
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner._profile_ignored_overrides = dict(report)


def _publish_dense_wide_policy(generator: Any, manifest: Any) -> None:
    """Publish the plan's dense-wide variant and layer scope without process writes."""
    from hipengine.runtime.gguf_linear import Q8DenseWidePolicy

    enabled, layers = False, None
    for row in manifest['selections']:
        if row['scope'].startswith('prefill_rows_ge257_k_multiple64_dense_wide_layers'):
            if row['selected_variant'] == 'dense_wide256_f32_f32_out':
                first, last = map(int, row['scope'].rsplit('layers', 1)[1].split('_'))
                enabled, layers = True, frozenset(range(first, last + 1))
            break
    policy = Q8DenseWidePolicy(enabled, layers)
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE', '1' if enabled else '0')
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE_LAYERS',
                            ','.join(map(str, sorted(layers))) if layers else '')
    generator.q8_dense_wide_policy = policy
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q8_dense_wide_policy = policy


def _publish_production_moe_prefill(generator: Any, enabled: bool) -> None:
    """Publish the grouped-MoE prefill gate as owner state, not a process key."""

    _record_owner_transport(
        generator, PRODUCTION_MOE_PREFILL_ENV, "1" if enabled else "0")
    generator.production_moe_prefill_enabled = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.production_moe_prefill_enabled = bool(enabled)


def _gr_wide_projection_selected(manifest: Any) -> bool:
    """Whether the resolved plan selects the GR-up wide tile.

    Only the F16 route composition carries the wide variant; strict and every
    other production plan publish the exact ``coltile8_rowbatch4`` parent, and
    a plan without the row at all publishes the parent too. The dispatch keeps
    the rows>256 and low_rank%64==0 guards.
    """

    return any(
        row["scope"] == _GR_WIDE_PROJECTION_SCOPE
        and row["selected_variant"] == _GR_WIDE_VARIANT
        for row in manifest["selections"]
    )


def _publish_gr_wide(generator: Any, enabled: bool) -> None:
    """Publish the GR-up wide tile as owner state, not a process key."""

    _record_owner_transport(generator, _GR_WIDE_ENV, "1" if enabled else "0")
    generator.gr_wide = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.gr_wide = bool(enabled)


# GR-up DPP reduction is the plan's own decision on the same row that selects
# the wave-scale owner: the UD production plan names the exact DPP sibling there
# and every other plan keeps the wave-scale owner. It is published as
# request-local runner state, so the retired
# ``HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION`` key is recorded only to report a
# caller value the owner publication makes inert.
_GR_DPP_LAYER = "linear+gr_gated_mean"
_GR_DPP_SCOPE = "qwen4exp_rows_gt256_gr_up"
_GR_DPP_ENV = "HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION"
_GR_DPP_VARIANT = "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"


def _gr_dpp_reduction_selected(manifest: Any) -> bool:
    """Whether the resolved plan selects the exact GR-up DPP reduction.

    The decision is read from the plan's own ``qwen4exp_rows_gt256_gr_up`` row:
    the UD production plan names the DPP sibling there and every other plan
    names the wave-scale owner, so the same row that selects the wave-scale
    route decides whether the DPP sibling preempts it. The dispatch keeps the
    rows>256/branch==4 guards and the DPP-to-wave-scale-to-parent fallback.
    """

    return any(
        row["layer"] == _GR_DPP_LAYER
        and row["scope"] == _GR_DPP_SCOPE
        and row["selected_variant"] == _GR_DPP_VARIANT
        for row in manifest["selections"]
    )


def _publish_gr_dpp_reduction(generator: Any, enabled: bool) -> None:
    """Publish the GR-up DPP decision as owner state, not a process key."""

    _record_owner_transport(generator, _GR_DPP_ENV, "1" if enabled else "0")
    generator.gr_dpp_reduction = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.gr_dpp_reduction = bool(enabled)


def _publish_gguf_wmma_prefill(generator: Any) -> None:
    """Bind the existing generic WMMA-off choice without process mutation."""
    _record_owner_transport(generator, "HIPENGINE_GGUF_WMMA_PREFILL", "0")
    generator.gguf_wmma_prefill_enabled = False
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.gguf_wmma_prefill_enabled = False


def _publish_q8_mmq_f32_planes(generator: Any) -> None:
    """Publish the unchanged three-plane profile choice without process writes."""
    _record_owner_transport(generator, "HIPENGINE_QWEN4_EXP_Q8_MMQ_PLANES", "3")
    generator.q8_mmq_f32_planes = 3
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q8_mmq_f32_planes = 3


def _publish_q8_mmq_prepack(generator: Any, enabled: bool) -> None:
    """Publish weight-prepack ownership without changing ambient input."""
    _record_owner_transport(generator, "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREPACK", "1" if enabled else "0")
    generator.q8_mmq_prepack_enabled = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q8_mmq_prepack_enabled = bool(enabled)


def _publish_q8_mmq_prefill(generator: Any, enabled: bool) -> None:
    """Publish the Q8 MMQ prefill workspace gate as owner state."""

    _record_owner_transport(
        generator, Q8_MMQ_PREFILL_ENV, "1" if enabled else "0")
    generator.q8_mmq_prefill_enabled = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q8_mmq_prefill_enabled = bool(enabled)


def _publish_q8_wmma_layer_scope(generator: Any, scope: Any) -> None:
    """Publish the f16 WMMA layer scope as owner state, not a process key."""

    _record_owner_transport(generator, Q8_WMMA_LAYERS_ENV, scope.to_env())
    generator.q8_wmma_layer_scope = scope
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q8_wmma_layer_scope = scope


def _publish_q8_down_variant(generator: Any, variant: str) -> None:
    """Publish the grouped Q8_0 expert-down owner as owner state."""

    _record_owner_transport(generator, _Q8_DOWN_VARIANT_ENV, variant)
    generator.q8_down_variant = variant
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q8_down_variant = variant


def _publish_gdn_tile16_variant(generator: Any, variant: str | None) -> None:
    """Publish the tile-16 GDN prefill owner as owner state.

    ``None`` is the unbound parent, so an empty selector and an absent one are
    the same decision and the dispatch keeps the directly imported tile-16
    leaf. The generator carries it so a runner built later (a serving clone)
    inherits the plan's value instead of a diagnostic binding.
    """

    _record_owner_transport(
        generator, _GDN_TILE16_VARIANT_ENV, "" if variant is None else variant)
    generator.gdn_tile16_variant = variant
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.gdn_tile16_variant = variant


def _gdn_colwarps_prefill_enabled(
    *, production: bool, quant: str | None, recovery_flags: Any,
) -> bool:
    """The GDN columnwarp gate this plan publishes.

    Production opens the gate. The arithmetic-recovery pass that closed the
    retired key ran only on the UD lane, so the recovery tuple can close this
    branch only there: a production plan for any other quant keeps the branch
    open even when a recovery entry names the flag. Strict and every plan that
    falls back to the strict binder close it.
    """

    if not production:
        return False
    if quant in UD_LANE_QUANTS and _GDN_COLWARPS_PREFILL_FLAG in recovery_flags:
        return False
    return True


def _publish_q4_planes(generator: Any, *, fixed: int | None = None) -> None:
    """Publish the qualified plane count, or keep the historical binding."""
    from hipengine.runtime.qwen4_exp_runner import _qwen4_exp_q4_iu8_planes
    env = 'HIPENGINE_QWEN4_EXP_Q4_IU8_PLANES'
    if fixed is not None:
        _record_owner_transport(generator, env, str(fixed))
    planes = _qwen4_exp_q4_iu8_planes(fixed if fixed is not None else os.environ.get(env, '3'))
    generator.q4_iu8_planes = planes
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q4_iu8_planes = planes


def _publish_q4_risk_mult(generator: Any, multiplier: float = 1.0) -> None:
    """Publish the repair multiplier without changing ambient input."""
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q4_IU8_RISK_MULT', str(multiplier))
    generator.q4_iu8_risk_mult = multiplier
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q4_iu8_risk_mult = multiplier


def _publish_q4_layers(generator: Any, *, production: bool) -> None:
    """Publish the existing plain-Q4 suffix without changing ambient input."""
    layers = ','.join(map(str, PRODUCTION_Q4_IU8_PREFILL_LAYERS)) if production else ''
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q4_IU8_LAYERS', layers)
    generator.q4_iu8_layers = layers
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q4_iu8_layers = layers


def _publish_q4_prefill(generator: Any, *, production: bool, quant: str | None) -> None:
    """Publish the plain-Q4 prefill choice after the existing UD recovery."""
    enabled = production and not (
        quant in UD_LANE_QUANTS and 'Q4_IU8_PREFILL' in PRODUCTION_ARITHMETIC_RECOVERY_FLAGS)
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q4_IU8_PREFILL', '1' if enabled else '0')
    generator.q4_iu8_prefill_enabled = enabled
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q4_iu8_prefill_enabled = enabled


def _publish_q4_iu8(generator: Any, enabled: bool) -> None:
    """Publish the existing exact-Q4 profile choice without process writes."""
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT', '1' if enabled else '0')
    generator.q4_iu8_exact_enabled = enabled
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q4_iu8_exact_enabled = enabled


def _publish_q51_iu8(generator: Any, enabled: bool) -> None:
    """Publish the existing exact-Q5_1 profile choice without process writes."""
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q51_IU8_EXACT', '1' if enabled else '0')
    generator.q51_iu8_exact_enabled = enabled
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q51_iu8_exact_enabled = enabled


def _publish_q5k_iu8(generator: Any, enabled: bool) -> None:
    """Publish the existing exact-Q5_K profile choice without process writes."""
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q5_K_IU8_EXACT', '1' if enabled else '0')
    generator.q5k_iu8_exact_enabled = enabled
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q5k_iu8_exact_enabled = enabled


def _publish_gr_iu8(generator: Any, *, production: bool, quant: str | None) -> None:
    """Publish each projection's existing UD recovery decision on its owner."""
    from hipengine.runtime.qwen4_exp_runner import GRIU8Policy
    def enabled(flag):
        return production and not (
            quant in UD_LANE_QUANTS and flag in PRODUCTION_ARITHMETIC_RECOVERY_FLAGS)
    policy = GRIU8Policy(enabled('GR_IU8'), enabled('GR_IU8_DOWN'))
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_GR_IU8', '1' if policy.up else '0')
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_GR_IU8_DOWN', '1' if policy.down else '0')
    generator.gr_iu8_policy = policy
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.gr_iu8_policy = policy


def _publish_selected_q8_down(generator: Any, *, production: bool, quant: str | None) -> None:
    """Publish the gate after the UD recovery and restoration decisions."""
    enabled = production
    if production and quant in UD_LANE_QUANTS:
        flag = 'Q8_0_SELECTED_WMMA_DOWN'
        if flag in PRODUCTION_ARITHMETIC_RECOVERY_FLAGS:
            enabled = False
        if flag in PRODUCTION_Q8_QSA_RESTORED_FLAGS:
            enabled = PRODUCTION_Q8_QSA_RESTORED_FLAGS[flag] not in {'', '0', 'false', 'False'}
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_Q8_0_SELECTED_WMMA_DOWN', '1' if enabled else '0')
    generator.q8_selected_down_enabled = enabled
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.q8_selected_down_enabled = enabled


def _publish_flash_prefill(generator: Any, *, production: bool, quant: str | None,
                           split_sparse: bool = False) -> None:
    """Publish the effective pair after the UD arithmetic-recovery decision."""
    from hipengine.runtime.qwen4_exp_runner import QSAFlashPrefillPolicy
    enabled = production and not (
        quant in UD_LANE_QUANTS and 'QSA_FLASH_PREFILL' in PRODUCTION_ARITHMETIC_RECOVERY_FLAGS)
    layers = ','.join(map(str, PRODUCTION_QSA_FLASH_PREFILL_LAYERS)) if production else ''
    policy = QSAFlashPrefillPolicy(enabled, layers, split_sparse=split_sparse)
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_QSA_FLASH_PREFILL', '1' if enabled else '0')
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_QSA_FLASH_LAYERS', layers)
    generator.qsa_flash_prefill_policy = policy
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.qsa_flash_prefill_policy = policy


def _publish_gdn_colwarps_layers(generator: Any, layers: str) -> None:
    """Publish the plan's layer scope without changing a peer's diagnostics."""
    _record_owner_transport(generator, 'HIPENGINE_QWEN4_EXP_GDN_COLWARPS_LAYERS', layers)
    generator.gdn_colwarps_layers = layers
    runner = getattr(generator, 'runner', None)
    if runner is not None:
        runner.gdn_colwarps_layers = layers


def _publish_gdn_colwarps_prefill(generator: Any, enabled: bool) -> None:
    """Publish the GDN columnwarp enablement gate as owner state.

    The layer allowlist stays a process key: this decision says whether the
    tiled branch runs, the list says which layers it serves. The value comes
    from :func:`_gdn_colwarps_prefill_enabled`, so a recovery entry for this
    flag closes the UD lane and nothing else, and the sweep cannot rewrite a
    process key the dispatch no longer reads.
    """

    _record_owner_transport(
        generator, _GDN_COLWARPS_PREFILL_ENV, "1" if enabled else "0")
    generator.gdn_colwarps_prefill = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.gdn_colwarps_prefill = bool(enabled)


def _publish_qsa_ordered_decode(generator: Any, enabled: bool) -> None:
    """Publish the ordered sparse-decode prerequisite as owner state.

    The retired ``HIPENGINE_QWEN4_EXP_QSA_ORDERED_DECODE`` key was the process
    transport for this decision. Every production plan published it on and the
    UD recovery pass closed then restored it inside the same bind, so the net
    published value is the plan's own. The ordered-v2 leaf keeps its own field
    and the dispatch keeps the H256 guard.
    """

    _record_owner_transport(
        generator, _QSA_ORDERED_DECODE_ENV, "1" if enabled else "0")
    generator.qsa_ordered_decode = bool(enabled)
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.qsa_ordered_decode = bool(enabled)


def _publish_q4_dp4a_decode(
    generator: Any,
    enabled: bool,
    layers: frozenset[int],
) -> None:
    """Publish the Q4 DP4A decode pair as owner state, not process keys."""

    pair = (bool(enabled), frozenset(layers))
    generator.q4_dp4a_decode_enabled, generator.q4_dp4a_decode_layers = pair
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.q4_dp4a_decode_enabled, runner.q4_dp4a_decode_layers = pair


#: The geometry each artifact quant's storage layout belongs to. A plan is
#: certified on that geometry's shapes and tensor types.
_LAYOUT_GEOMETRIES = {
    "gguf_q4_k_m": QWEN3_8_FLASH_NEXT,
    "gguf_ud_q4_k_xl": QWEN3_8_FLASH_NEXT,
    QWEN4_35B_A3B_QUANT: QWEN4_35B_A3B,
}
_LAYOUT_QUANT_SUGGESTION = {
    QWEN3_8_FLASH_NEXT: "gguf_ud_q4_k_xl",
    QWEN4_35B_A3B: QWEN4_35B_A3B_QUANT,
}


def _check_layout_geometry(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    """Refuse a plan that belongs to another geometry's storage layout.

    An explicit quant is not checked against the artifact's tensor inventory, so
    naming the Flash-Next layout for a Qwen4 file would otherwise bind routes
    certified on other shapes. Omitting the quant resolves it from the header.
    """

    quant = str(resolved.manifest.get("quant"))
    layout_geometry = _LAYOUT_GEOMETRIES.get(quant)
    config = getattr(getattr(getattr(generator, "_resident", None), "plan", None), "config", None)
    artifact_geometry = getattr(config, "geometry", None)
    if layout_geometry is None or not artifact_geometry or artifact_geometry == layout_geometry:
        return
    raise ValueError(
        f"quant {quant!r} is the {layout_geometry} storage layout, but this artifact is "
        f"{artifact_geometry!r}: pass quant={_LAYOUT_QUANT_SUGGESTION.get(artifact_geometry, '<its layout>')!r} "
        "or omit quant so it resolves from the artifact"
    )


def _bind(
    generator: Any,
    resolved: ResolvedRuntimeProfile,
    *,
    production: bool,
    verify_gr_decode_rows: bool = False,
    mtp_adaptive_depth: bool = False,
    mtp_eh_prefill: bool = False,
) -> None:
    _check_layout_geometry(generator, resolved)
    generator.loom_q8_enabled = production and find_loom_compiler() is not None
    generator.loom_gdn_enabled = generator.loom_q8_enabled and resolved.profile in (
        ExecutionProfile.PRODUCTION, ExecutionProfile.FAST)
    generator._profile_ignored_overrides = {}
    if getattr(generator, 'runner', None) is not None:
        generator.runner._profile_ignored_overrides = {}
    # The prefill chunk is not a profile decision: the generator's constructor
    # sizes the PLE staging ring, the residency plan and the resident session
    # from one value (the explicit argument, or the capacity guard's admitted
    # rung when the caller left it unset) and hands that same value to the
    # runner. Nothing here restates it, so a caller-supplied runner keeps its
    # own chunk.
    table = getattr(getattr(generator, "_resident", None), "ple_table", None)
    if table is not None:
        # Sparse PLE mmap reads must not trigger sequential readahead. The
        # mapping owns the hint across remaps; explicit full-table warming
        # temporarily restores sequential access.
        qualified = production and resolved.manifest.get("quant") in UD_LANE_QUANTS
        mode = "random" if qualified else "normal"
        table.configure_mapping_access(mode)
    _publish_production_moe_prefill(generator, production)
    _publish_q8_mmq_prefill(generator, production)
    _publish_q8_mmq_prepack(generator, production)
    _publish_q8_mmq_f32_planes(generator)
    _publish_gguf_wmma_prefill(generator)
    from hipengine.runtime.gguf_linear import Q8WMMALayerScope

    _publish_q8_wmma_layer_scope(generator, Q8WMMALayerScope.empty())
    q4_dp4a_decode_layers = (
        frozenset(PRODUCTION_Q4_DP4A_DECODE_LAYERS)
        if production
        else frozenset()
    )
    _publish_q4_dp4a_decode(
        generator, production, q4_dp4a_decode_layers)
    # Preserve the existing Q4_K_M plan and freeze neighboring experiments.
    # UD-Q4_K_XL overrides its unqualified arithmetic below, before allocating
    # profile resources; the exact optimized owners remain enabled.
    # The WMMA route covers MoE layers 27-47 via the backend capability
    # constant; the ds4-MMQ envs stay off so they cannot preempt it, and the
    # exact-grouped guards (`not production_grouped_moe`) keep layers 0-26 on
    # their separately manifested exact grouped owners.
    # DP-2 loans one F16 staging plane to two immediate consumers of the wide
    # route. It selects no variant, so the manifest needs no new row: the wide
    # route and its F16-input sibling are already dispatch-time owners of the
    # lane this profile binds, and only the cast ownership between two launches
    # changes. The decision therefore follows that lane - UD production, no
    # strict fallback - while the gfx1151 `GGUF_DENSE_WIDE_F16_PAIR_POLICIES`
    # entry keeps owning which rows, layers and ordered pairs may use it.
    # Strict, fast, batch-invariant and Q4_K_M publish False and keep the parent.
    # It is request-local state on the runner, never a process-wide switch, and
    # every bind publishes its own value so a later one cannot inherit a lane.
    dp2_pair_enabled = (
        production
        and resolved.profile is ExecutionProfile.PRODUCTION
        and not resolved.fell_back_to_strict
        and resolved.manifest.get("quant") in UD_LANE_QUANTS
    )
    # The token64 dense leg follows the Q8 raw-MMQ prefill lane the profile
    # already binds: production (and the fast route that shares this binder)
    # may remap the raw-vec4 parent, strict and batch-invariant may not. It is
    # request-local state on the owning runner, never a process-wide switch.
    dense_mmq_token64_enabled = bool(production)
    # The two Q8 MMQ vector children ride the same lane: production (and the
    # fast route that shares this binder) selects them, strict and
    # batch-invariant keep the scalar parents. Request-local on the owning
    # runner, never a process-wide switch. Publication is deliberately
    # independent of the Q8 MMQ prefill owner: the UD recovery binds that parent
    # off after this table is published, and the supported diagnostic - bind
    # the parent owner on after the binder, then
    # configure_mmq_prefill_resources() - must still get the vectorized children
    # the production plan selected. The dispatch-time selectors keep the
    # rows>=64, parent-variant and registration guards, the prepacked child stays
    # reachable only where a prepared sidecar is published, and the token64 leg
    # stays behind the raw-vec4 parent it builds on.
    dense_mmq_raw_vector_enabled = bool(production)
    dense_mmq_vec4_enabled = bool(production)
    # H256 prefill head grouping for the scalar sparse-prefill rows owner, as
    # request-local state on the owning runner rather than a process-wide
    # switch. Same condition the retired switch published: the production
    # binder's lanes group four heads, and every plan that falls back to the
    # strict binder - Q4_K_M, strict and batch-invariant - keeps the parent.
    # The dispatch selector guards the page256 variant and head geometry.
    # On legacy production profiles this is the fallback selection, not the owner
    # that runs: the production profiles also bind
    # qsa_wmma_enabled=True, and the mixer launches the head-grouped
    # rows owner only when WMMA attention does not own the chunk. The resolved
    # manifest names that WMMA owner for the same scope, which is why this value
    # follows the binder rather than the manifest row.
    qsa_prefill_head_mode = "quad" if production else "parent"
    if any(row["scope"] == _QSA_PREFILL_QUAD16_SCOPE and row["selected_variant"] == _QSA_PREFILL_QUAD
           for row in resolved.manifest["selections"]):
        qsa_prefill_head_mode = "quad16"
    # Scalar H256 sparse prefill; WMMA still owns eligible production chunks.
    qsa_h256_prefill_mode = "page256" if production or any(
        row["scope"] == _QSA_PREFILL_SCOPE and row["selected_variant"] == _QSA_PREFILL_PAGE256
        for row in resolved.manifest["selections"]
    ) else "parent"
    # QSA ordered sparse decode prerequisite, published as request-local state
    # on the owning runner rather than a process-wide switch. It is the route
    # selector for the c1 H256 indexed sparse decode scope: the dispatch-time
    # selector still guards it on head_dim 256, and the ordered-v2 leaf below it
    # keeps its own decision. The Qwen4-35B strict plan also names the ordered
    # route after a bit-exact comparison with its single-pass fallback.
    qsa_ordered_decode = any(
        row["scope"] == _ORDERED_SCOPE and row["selected_variant"] == _ORDERED_V1
        for row in resolved.manifest["selections"]
    )
    # QSA ordered-v2 sparse decode, published as request-local state on the
    # owning runner rather than a process-wide switch. It is the c1 H256
    # indexed sparse decode leaf of the ordered route: the ordered prerequisite
    # above it stays the prerequisite that decides whether any ordered decode
    # runs, the fused coefficients+values sibling stays a separate diagnostic,
    # and the dispatch-time selector still guards the leaf on head_dim 256 and a
    # selection of 1..4096 positions with the registered v1 parent as fallback.
    qsa_ordered_decode_v2 = any(
        row["scope"] == _ORDERED_SCOPE + "_v2" and row["selected_variant"] == _ORDERED_V2
        for row in resolved.manifest["selections"]
    )
    # Q5_1 down M1 sibling of the expertgrid64 exact grouped down owner,
    # published as request-local state on the owning runner rather than a
    # process-wide switch. It is the parent rung of the pair2/fold ladder that
    # preempts it at rows>=64, so it publishes the value the retired switch
    # bound, production-only, for every production plan. The dispatch-time
    # selector still guards it on the exact expert-grid gate and the chain that
    # reaches it, and the strict binder (which every plan that falls back to it
    # runs) publishes False.
    q51_down_m1 = bool(production)
    # Q5_1 fold128 sibling of the grouped pair2 prefill owner, published as
    # request-local state on the owning runner rather than a process-wide
    # switch. It is the parent of the folded-pair, register-cache and
    # row-publish siblings, so it publishes the value the retired switch bound,
    # production-only, for every production plan. The dispatch-time selector
    # still guards the leaf on rows, the pair2 parent variant and the registry
    # carrying it, and the strict binder (which every plan that falls back to it
    # runs) publishes False.
    q51_fold128_prefill = bool(production)
    # Q5_1 folded-pair sibling of the fold128 prefill owner, published as
    # request-local state on the owning runner rather than a process-wide
    # switch. The fold128 rung it replaces publishes alongside it, so a plan
    # that publishes folded-pair also publishes its parent. The dispatch-time
    # selector still guards the leaf on rows, the fold128 parent variant and the
    # registry carrying it, and the strict binder publishes False.
    q51_fold_pair_prefill = bool(production)
    # Q5_1 register-cache fallback sibling of the folded-pair grouped prefill
    # owner, published as request-local state on the owning runner rather than a
    # process-wide switch. It is the fallback selection for its scope, not the
    # owner that runs: the row-publish sibling below replaces it wherever a plan
    # publishes that decision, and the routed F16 WMMA down, the exact
    # iu8-risk+repair down and the grouped-WMMA/MoE/MMQ/T16 owners preempt the
    # pair2 chain that contains it. The manifest row therefore cannot carry this
    # decision, so the binder publishes the value the retired switch bound,
    # production-only, for every production plan. The dispatch-time selector
    # still guards the leaf on rows, K640, the folded-pair parent variant and the
    # registry carrying it, and the strict binder (which every plan that falls
    # back to it runs) publishes False.
    q51_register_cache = bool(production)
    # Q5_1 row-publish sibling of the register-cache grouped prefill owner,
    # published as request-local state on the owning runner rather than a
    # process-wide switch. It is the fallback selection for its scope, not the
    # owner that runs: the shipped F16 plan replaced that manifest row with the
    # routed F16 WMMA owner, and the routed F16 down, the exact iu8-risk+repair
    # down and the grouped-WMMA/MoE/MMQ/T16 owners all preempt the pair2 chain
    # that contains it. The manifest row therefore cannot carry this decision -
    # it now names the preemptor - so the binder publishes the value the retired
    # switch bound, production-only, for every production plan. Narrowing it to
    # the row's selected variant would make the pair2 chain's row-publish
    # sibling unreachable. The dispatch-time selector still guards the leaf on
    # rows, K640, the register-cache parent variant and the registry carrying
    # it, and the strict binder (which every plan that falls back to it runs)
    # publishes False.
    q51_row_publish = bool(production)
    # PF-1 fork-b grouped Q8_0 down owner, published as request-local state on
    # the owning runner rather than a process-wide switch. It publishes the
    # value the retired switch bound, production-only, for every production
    # plan; a plan that binds the Q8_0 WMMA down owner preempts it, and the
    # strict binder (which every plan that falls back to it runs) publishes
    # False so the strict per-expert selected gemv stays the fallback.
    forkb_grouped_down = bool(production)
    # Q8_0 down row4 sibling of the sorted grouped expert-down owner, published
    # as request-local state on the owning runner rather than a process-wide
    # switch. It is the parent of the bundle and register siblings, so it
    # publishes the value the retired switch bound, production-only, for every
    # production plan. The dispatch-time selector still guards the leaf on rows,
    # the sorted parent variant and the registry carrying it, and the strict
    # binder publishes False.
    q8_down_row4_prefill = bool(production)
    # Token-major Q5_K gate/up row4 retains its row/registry guards and the
    # grouped-chain preemptors; only its selection moves off process state.
    q5k_row4_prefill = production or any(
        row["scope"] == "ungrouped_prefill_rows_ge64_q5k_gate_up"
        and row["selected_variant"] == _GROUPED_ROW4
        for row in resolved.manifest["selections"]
    )
    # Q8_0 down bundle sibling of the row4 expert-down owner, published as
    # request-local state on the owning runner rather than a process-wide
    # switch. The row4 rung it replaces publishes alongside it. The dispatch-time
    # selector still guards the leaf on rows, the row4 parent variant and the
    # registry carrying it, and the strict binder publishes False.
    q8_down_bundle_prefill = bool(production)
    # Q8_0 down register sibling of the row4 bundle expert-down owner, published
    # as request-local state on the owning runner rather than a process-wide
    # switch. It is the fallback selection for its scope, not the owner that
    # runs: the shipped plan replaced the sorted chain's manifest row
    # (``grouped_prefill_rows_ge512_q8_0_expert_down``) with the routed F16 WMMA
    # owner, while the token-major mapped row still names the register leaf, and
    # the routed F16 down plus the Q8_0 WMMA down preempt both chains that
    # contain it. One row therefore cannot carry this decision for both paths, so
    # the binder publishes the value the retired switch bound, production-only,
    # for every production plan. The dispatch-time selector still guards the leaf
    # on rows, K640, the bundle parent variant and the registry carrying it, and
    # the strict binder (which every plan that falls back to it runs) publishes
    # False.
    q8_down_register = bool(production)
    # Q8_0 token-major mapped expert-down owner, published as request-local
    # state on the owning runner rather than a process-wide switch. It reuses
    # the row4 bundle leaf only when this invocation built the Q5_K row4 map and
    # rows>=512; the dispatch-time selector still guards the current call's map,
    # rows and the registry carrying the leaf. The mapped manifest row names the
    # register selection's leaf rather than this admission, so the binder
    # publishes the value the retired switch bound, production-only, and the
    # strict binder (which every plan that falls back to it runs) publishes
    # False.
    q8_mapped_down = bool(production)
    # GDN serial-prefill owner, published as request-local state on the owning
    # runner rather than a process-wide switch. Qwen4 declares its own
    # 32-value-head scope; Flash-Next keeps the existing production fallback.
    gdn_prefill_variant = next(
        (row["selected_variant"] for row in resolved.manifest["selections"]
         if row["layer"] == "gdn_recurrence_norm_gate"
         and (row["scope"] == _QWEN4_GDN_NARROW_SCOPE
              or (production and row["scope"] == _GDN_NARROW_SCOPE))),
        _GDN_WIDE_VARIANT if production else None,
    )
    # The router-logit producer is the plan's own decision, published as
    # request-local runner state rather than the retired
    # ``HIPENGINE_QWEN4_EXP_ROUTER_VARIANT`` key. The manifest always declares
    # the base producer. Shape-specific exact variants refine that choice
    # at launch; a gate arm can name a different producer on its runner.
    router_producer_variant = next(
        row["selected_variant"] for row in resolved.manifest["selections"]
        if row["layer"] == "router_logits" and row["scope"] == _ROUTER_PRODUCER_SCOPE
    )
    # GDN peer prefill owner's layer scope, published as request-local state on
    # the owning runner rather than the retired
    # ``HIPENGINE_QWEN4_EXP_GDN_PEER_PREFILL{,_LAYERS}`` pair. The production
    # binder publishes the certified global layers 35-47 for every production
    # plan except the UD lane, which the arithmetic-recovery sweep below keeps on
    # the serial owners; the strict binder (which every plan that falls back to
    # it runs) publishes no scope. The dispatch-time selector still guards the
    # owner on head_dim 128 and on the layer's own slot path, and the columnwarp
    # parent stays ahead of it inside its own gate.
    gdn_peer_prefill_layers = (
        ",".join(map(str, PRODUCTION_GDN_PEER_PREFILL_LAYERS))
        if production and resolved.manifest.get("quant") not in UD_LANE_QUANTS
        else None
    )
    # Profile choices publish directly on generator/runner owners.
    # Publish on the generator as the durable carrier and on the runner it has
    # already built. A generator that builds its runner later still receives the
    # decision, and any c1 runner it clones inherits it; an unbound one keeps the
    # parent route.
    generator.dense_wide_tail_variant = (
        next(row["selected_variant"] for row in resolved.manifest["selections"]
             if row["scope"] == _DENSE_WIDE_TAIL_SCOPE)
        if production and resolved.manifest.get("quant") in UD_LANE_QUANTS
        else _DENSE_WIDE_TAIL_PARENT
    )
    # Keep wide and indexer K2048 overrides separate from the general route.
    # One general reroute per registry quant; the dispatcher reads the last. A row
    # that selects the scalar parent reroutes nothing, so it is not published:
    # it cannot shadow another scope's route for the same quant.
    generator.dense_small_n_enabled = bool(production)
    generator.dense_unpack_enabled = bool(production)
    generator.dense_f16_gemm_variants = tuple(
        (row["registry_quant"], row["selected_variant"])
        for row in resolved.manifest["selections"]
        if (row["scope"].startswith(_DENSE_F16_GEMM_SCOPE + "_")
            or row["scope"] == _DENSE_BF16_K2048_ROWTILE8_SCOPE)
        and row["selected_variant"] != _DENSE_F16_GEMM_PARENT
    ) + tuple(
        (_BF16_PROJECTION_SCOPES[row["scope"]], row["selected_variant"])
        for row in resolved.manifest["selections"]
        if row["scope"] in _BF16_PROJECTION_SCOPES
        and row["selected_variant"] == "f16_wmma_f32_hidden_f32_out"
    )
    generator.dense_f16_pair_enabled = dp2_pair_enabled
    generator.dense_mmq_token64_enabled = dense_mmq_token64_enabled
    generator.dense_mmq_raw_vector_enabled = dense_mmq_raw_vector_enabled
    generator.dense_mmq_vec4_enabled = dense_mmq_vec4_enabled
    generator.qsa_wmma_enabled = any(
        row["scope"] == "prefill_h256_page256_sparse_rows_ge16"
        and row["selected_variant"] == _QSA_WMMA_VARIANT
        for row in resolved.manifest["selections"]
    )
    generator.qsa_prefill_head_mode = qsa_prefill_head_mode
    generator.qsa_h256_prefill_mode = qsa_h256_prefill_mode
    generator.qsa_ordered_decode_v2 = qsa_ordered_decode_v2
    generator.moe_decode_warp = frozenset(
        leg for leg, (scope, quant, variant, _) in _MOE_DECODE_WARP_SCOPES.items()
        if any(row["scope"] == scope and row["selected_variant"] == variant
               for row in resolved.manifest["selections"])
    )
    generator.gdn_decode_rowsplit = any(
        row["scope"] == "decode_c1_d128"
        and row["selected_variant"] == "qwen4exp_gdn_rowsplit_decode"
        for row in resolved.manifest["selections"]
    )
    generator.gdn_prefill_variant = gdn_prefill_variant
    _record_owner_transport(generator, _ROUTER_VARIANT_ENV, router_producer_variant)
    generator.router_producer_variant = router_producer_variant
    generator.gdn_register_prefill = production or gdn_prefill_variant in (
        _GDN_NARROW_VARIANT, _GDN_PRESCALE_VARIANT,
    )
    generator.gdn_peer_prefill_layers = gdn_peer_prefill_layers
    generator.q51_down_m1 = q51_down_m1
    generator.q51_pair_prefill = production
    generator.q51_fold128_prefill = q51_fold128_prefill
    generator.q51_fold_pair_prefill = q51_fold_pair_prefill
    generator.q51_register_cache = q51_register_cache
    generator.q51_row_publish = q51_row_publish
    # The exact grouped Q5_1 down chain's own gate: every plan runs it, and
    # a diagnostic arm closes it on the runner it measures.
    generator.q51_exact_grouped_down = True
    # The F16 WMMA down owner below that chain: every plan publishes it off,
    # because the production grouped MoE route admits it on the Q5K gate/up
    # window by itself and the owner is otherwise a down-only diagnostic. A
    # diagnostic arm admits it on the runner it measures.
    generator.q51_wmma_down = False
    # Only the manifest selects this route; stale process keys cannot override it.
    generator.routed_f16_enabled = any(
        row["selected_variant"] == _ROUTED_F16_GATE_UP
        for row in resolved.manifest["selections"]
    )
    # Production runs the routed F16 down owner through the ordered tile map
    # and persistent atomic work queue; strict and fast keep the static grid.
    generator.routed_f16_work_queue = (
        production and resolved.profile == ExecutionProfile.PRODUCTION
    )
    # The chain's non-expertgrid fallback rung: every plan keeps the out8
    # owner, and a diagnostic arm pins the output1 base on its own runner.
    generator.q51_out8 = True
    # The Q4 gate/up chain's own gate and its `_ALL` joint term: every plan runs
    # the chain on every Q4_K multi-row chunk, and a diagnostic arm closes or
    # narrows it on its own runner.
    generator.q4_exact_grouped_gate = True
    generator.q4_exact_grouped_all = True
    # The Q4 gate/up ladder's non-expertgrid fallback rung: every plan keeps the
    # out4 owner, and a diagnostic arm pins the strict base on its own runner.
    generator.q4_out4 = True
    generator.q4_bundle_prefill = production
    generator.iq_grouped_prefill_enabled = production
    generator.q4_pair_prefill = production
    from hipengine.runtime.qwen4_exp_runner import ExpertGridPolicy, RawPrefillPolicy
    checked_q8 = any(
        row["scope"] == _Q8_CHECKED_SCOPE and row["selected_variant"] == _Q8_CHECKED_VARIANT
        for row in resolved.manifest["selections"]
    )
    fixed_q8 = any(
        row["scope"] == _Q8_FIXED_SCOPE and row["selected_variant"] == Q8_FIXED_PREFILL_VARIANT
        for row in resolved.manifest["selections"]
    )
    group4_q8 = any(
        row["scope"] == _Q8_GROUP4_SCOPE and row["selected_variant"] == Q8_GROUP4_PREFILL_VARIANT
        for row in resolved.manifest["selections"]
    )
    if checked_q8:
        variant = "coltile8_wave_scale_checked"
        if fixed_q8:
            variant = "coltile8_wave_scale_fixed_group4" if group4_q8 else "coltile8_wave_scale_fixed"
            if group4_q8 and any(
                row["scope"] == _Q8_BLOCK_STAGE_SCOPE and row["selected_variant"] == Q8_BLOCK_STAGE_PREFILL_VARIANT
                for row in resolved.manifest["selections"]
            ):
                variant = "coltile8_wave_scale_fixed_group4_stage"
        generator.raw_prefill_policy = RawPrefillPolicy(variant=variant)
    else:
        generator.raw_prefill_policy = RawPrefillPolicy()
    generator.expert_grid_policy = ExpertGridPolicy()
    generator.q8_dpp_reduction_enabled = True
    generator.q8_wave_scale_prefill = production or any(
        row["scope"] == _Q8_RAW_PREFILL_SCOPE and row["selected_variant"] == _Q8_WAVE_SCALE
        for row in resolved.manifest["selections"]
    )
    generator.verify_q5k_gate = any(
        row['selected_variant'] == Q5K_VERIFY_GATE_VARIANT for row in resolved.manifest['selections']
    )
    generator.verify_gr_decode_rows = verify_gr_decode_rows
    generator.mtp_adaptive_depth = mtp_adaptive_depth
    generator.mtp_eh_prefill = mtp_eh_prefill
    generator.gr_wave_scale = production
    # The compact F16 Q4_K dual gate/up tile pair: every plan publishes 16/16,
    # which is what the retired process keys were pinned to. ``None`` on either
    # side is the unbound heuristic, so a runner built without this bind keeps
    # it; a diagnostic arm binds a pair on the runner it measures.
    generator.q4_tile_m = 16
    generator.q4_tile_n = 16
    # The Q8_0 dense WMMA prefill tile pair for this plan. It is execution-owned
    # runner state, not a process key: the runner binds it around the scopes
    # that can launch that family, so a co-resident model keeps the arch
    # heuristic. ``None`` is the unbound heuristic; a diagnostic arm binds a
    # pair on the runner it measures (see ``q8_wmma_tiles`` in the runner).
    generator.q8_wmma_tiles = (64, 32)
    generator.forkb_grouped_down = forkb_grouped_down
    generator.q5k_row4_prefill = q5k_row4_prefill
    generator.selected_down_decode_pack8 = frozenset(
        row["registry_quant"] for row in resolved.manifest["selections"]
        if row["scope"].startswith(_SELECTED_DOWN_DECODE_SCOPE + "_")
        and row["selected_variant"] in (
            _SELECTED_DOWN_DECODE_PACK8, DOWN_K512_DECODE_BLOCK_VARIANT, IQ_EXPERT_GEMV_VARIANT)
    )
    generator.q8_down_row4_prefill = q8_down_row4_prefill
    generator.q8_down_bundle_prefill = q8_down_bundle_prefill
    generator.q8_down_register = q8_down_register
    generator.q8_mapped_down = q8_mapped_down
    runner = getattr(generator, "runner", None)
    if runner is not None:
        runner.dense_f16_gemm_variants = generator.dense_f16_gemm_variants
        runner.dense_small_n_enabled = generator.dense_small_n_enabled
        runner.dense_unpack_enabled = generator.dense_unpack_enabled
        runner.dense_wide_tail_variant = generator.dense_wide_tail_variant
        runner.dense_f16_pair_enabled = dp2_pair_enabled
        runner.dense_mmq_token64_enabled = dense_mmq_token64_enabled
        runner.dense_mmq_raw_vector_enabled = dense_mmq_raw_vector_enabled
        runner.dense_mmq_vec4_enabled = dense_mmq_vec4_enabled
        runner.qsa_prefill_head_mode = qsa_prefill_head_mode
        runner.qsa_wmma_enabled = generator.qsa_wmma_enabled
        runner.qsa_h256_prefill_mode = qsa_h256_prefill_mode
        runner.qsa_ordered_decode_v2 = qsa_ordered_decode_v2
        runner.moe_decode_warp = generator.moe_decode_warp
        runner.gdn_decode_rowsplit = generator.gdn_decode_rowsplit
        runner.gdn_prefill_variant = gdn_prefill_variant
        runner.router_producer_variant = router_producer_variant
        runner.gdn_register_prefill = generator.gdn_register_prefill
        runner.gdn_peer_prefill_layers = gdn_peer_prefill_layers
        runner.q51_down_m1 = q51_down_m1
        runner.q51_pair_prefill = production
        runner.q51_fold128_prefill = q51_fold128_prefill
        runner.q51_fold_pair_prefill = q51_fold_pair_prefill
        runner.q51_register_cache = q51_register_cache
        runner.q51_row_publish = q51_row_publish
        runner.q51_exact_grouped_down = True
        runner.loom_q8_enabled = generator.loom_q8_enabled
        runner.loom_gdn_enabled = generator.loom_gdn_enabled
        runner.routed_f16_enabled = generator.routed_f16_enabled
        runner.routed_f16_work_queue = generator.routed_f16_work_queue
        runner.q51_wmma_down = False
        runner.q51_out8 = True
        runner.q4_exact_grouped_gate = True
        runner.q4_exact_grouped_all = True
        runner.q4_out4 = True
        runner.q4_bundle_prefill = production
        runner.iq_grouped_prefill_enabled = production
        runner.q4_pair_prefill = production
        runner.raw_prefill_policy = generator.raw_prefill_policy
        runner.expert_grid_policy = generator.expert_grid_policy
        runner.q8_dpp_reduction_enabled = generator.q8_dpp_reduction_enabled
        runner.q8_wave_scale_prefill = generator.q8_wave_scale_prefill
        runner.verify_gr_decode_rows = verify_gr_decode_rows
        runner.verify_q5k_gate = generator.verify_q5k_gate
        runner.gr_wave_scale = production
        runner.q4_tile_m = 16
        runner.q4_tile_n = 16
        runner.q8_wmma_tiles = (64, 32)
        runner.forkb_grouped_down = forkb_grouped_down
        runner.q5k_row4_prefill = q5k_row4_prefill
        runner.selected_down_decode_pack8 = generator.selected_down_decode_pack8
        runner.q8_down_row4_prefill = q8_down_row4_prefill
        runner.q8_down_bundle_prefill = q8_down_bundle_prefill
        runner.q8_down_register = q8_down_register
        runner.q8_mapped_down = q8_mapped_down
    if production and resolved.manifest.get("quant") in UD_LANE_QUANTS:
        _publish_q4_dp4a_decode(
            generator, False, q4_dp4a_decode_layers)
        _publish_production_moe_prefill(generator, False)
        _publish_q8_mmq_prefill(generator, False)
    qwen4_q4_repair = any(
        row["scope"] == _Q4K_REPAIR_SCOPE and row["selected_variant"] == _Q4K_IU8
        for row in resolved.manifest["selections"]
    )
    _publish_q4_planes(generator, fixed=3 if qwen4_q4_repair else None)
    _publish_q4_risk_mult(generator, 4.0 if qwen4_q4_repair else 1.0)
    _publish_q4_layers(generator, production=production)
    _publish_q4_prefill(generator, production=production, quant=resolved.manifest.get('quant'))
    _publish_q4_iu8(generator, production or qwen4_q4_repair)
    _publish_q51_iu8(generator, production)
    _publish_q5k_iu8(generator, production or any(
        row["scope"] == _Q5K_REPAIR_SCOPE and row["selected_variant"] == _Q5K_IU8
        for row in resolved.manifest["selections"]
    ))
    _publish_gr_iu8(generator, production=production, quant=resolved.manifest.get('quant'))
    _publish_selected_q8_down(generator, production=production, quant=resolved.manifest.get('quant'))
    graph_policy = resolved.manifest.get('graph_policy')
    generator.ar_direct_c1 = production and graph_policy == _DIRECT_C1
    generator.ar_step_capture_steps = (
        _STEP_CAPTURE_MINIMUM.get(graph_policy) if production else None
    )
    _publish_flash_prefill(
        generator, production=production, quant=resolved.manifest.get('quant'),
        split_sparse=any(row['selected_variant'] == QSA_SPLIT_VARIANT
                         for row in resolved.manifest['selections']),
    )
    # The GDN columnwarp enablement gate is the plan's decision, published on
    # the owning generator/runner instead of the retired
    # ``HIPENGINE_QWEN4_EXP_GDN_COLWARPS_PREFILL`` key. Production opens it; the
    # arithmetic-recovery pass that closed the key applies only to the UD lane,
    # so a recovery entry for this flag closes UD and leaves a production plan
    # for any other quant open. Its layer scope publishes on the same owner
    # below, independently of enablement.
    _publish_gdn_colwarps_prefill(
        generator,
        _gdn_colwarps_prefill_enabled(
            production=production,
            quant=resolved.manifest.get("quant"),
            recovery_flags=PRODUCTION_ARITHMETIC_RECOVERY_FLAGS,
        ),
    )
    # The ordered sparse-decode prerequisite is the plan's decision, published
    # on the owning generator/runner instead of the retired
    # ``HIPENGINE_QWEN4_EXP_QSA_ORDERED_DECODE`` key. Production runs the
    # ordered route; the UD recovery pass closed the retired key and then
    # restored it inside the same bind, so the net published value is the plan's
    # own: on for a production plan, off for every plan that keeps the
    # non-ordered sparse decode owner. The ordered-v2 leaf rides this
    # prerequisite and keeps its own field.
    _publish_qsa_ordered_decode(generator, qsa_ordered_decode)
    f16_routes = production and resolved.manifest.get("quant") in F16_ROUTE_QUANTS
    # The tile-16 GDN prefill leaf is the plan's own decision, published on the
    # owning generator/runner instead of the retired
    # ``HIPENGINE_QWEN4_EXP_GDN_TILE16_VARIANT`` key. The multi-column owner is
    # the value for every production quant that keeps the columnwarp gate open,
    # and the f16-route composition below names the UD lane's own tiled-GDN
    # selection instead (the row-split recurrence). Every other plan, and
    # every plan that falls back to the strict binder, publishes None so the
    # dispatch keeps the directly imported tile-16 parent. Every bind publishes
    # its own value, so a later bind in the same process cannot inherit this
    # one.
    gdn_tile16_variant = (
        _GDN_TILE16_MULTI_VARIANT if production else None)
    # The GR-up wide tile is the plan's own decision, published on the owning
    # runner instead of the retired ``HIPENGINE_QWEN4_EXP_GR_WIDE`` key. Every
    # bind writes it, so a later bind without the composition in the same
    # process publishes its own route rather than inheriting this one.
    _publish_gr_wide(
        generator, _gr_wide_projection_selected(resolved.manifest))
    # The GR-up DPP reduction is the same row's decision, published on the
    # owning runner instead of the retired
    # ``HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION`` key. Every bind writes it, so a
    # later bind in the same process publishes its own route rather than
    # inheriting this one.
    _publish_gr_dpp_reduction(
        generator, _gr_dpp_reduction_selected(resolved.manifest))
    _publish_dense_wide_policy(generator, resolved.manifest)
    gdn_layers = (','.join(map(str, PRODUCTION_GDN_COLWARPS_PREFILL_LAYERS))
                  if production else '')
    if f16_routes:
        # Consume the selected composition's own layer window.
        gdn = next(row for row in resolved.manifest["selections"]
                   if row["scope"].startswith("prefill_rows_ge2_d128_tiled_gdn_layers"))
        first, last = map(int, gdn["scope"].rsplit("layers", 1)[1].split("_"))
        gdn_layers = ','.join(map(str, range(first, last + 1)))
        gdn_tile16_variant = gdn["selected_variant"]
    _publish_gdn_colwarps_layers(generator, gdn_layers)
    _publish_gdn_tile16_variant(generator, gdn_tile16_variant)
    # The grouped Q8_0 expert-down owner is the plan's own decision, published
    # on the owning generator/runner instead of the retired
    # ``HIPENGINE_QWEN4_EXP_Q8_DOWN_VARIANT`` key: the restoration pass above
    # names the guarded block-scale leaf for the UD production plan, and every
    # other plan keeps the unguarded WMMA parent. Every bind publishes its own
    # value, so a later bind in the same process cannot inherit this one.
    _publish_q8_down_variant(
        generator,
        PRODUCTION_Q8_QSA_RESTORED_FLAGS["Q8_DOWN_VARIANT"]
        if production and resolved.manifest.get("quant") in UD_LANE_QUANTS
        else _Q8_DOWN_WMMA_VARIANT,
    )
    if production:
        configure = getattr(
            getattr(generator, "runner", None),
            "configure_mmq_prefill_resources",
            None,
        )
        if callable(configure):
            configure()


#: Production plans withheld on a model-quality gate failure
#: (EXECUTION-PROFILES section 4.2). A withheld plan is never the default and a
#: named request for it is refused; its routes stay available as ``fast``.
_WITHHELD_PRODUCTION: dict[str, str] = {}


def _strict_binder(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    _bind(generator, resolved, production=False)


def _production_binder(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    # Production verification uses the decode-shaped small-M GR route for
    # rows 2..8; the opt-in fast plan keeps the prefill-shaped fallback.
    _bind(
        generator,
        resolved,
        production=True,
        verify_gr_decode_rows=resolved.profile == ExecutionProfile.PRODUCTION,
    )


def _discrete_production_binder(generator: Any, resolved: ResolvedRuntimeProfile) -> None:
    _bind(generator, resolved, production=True, verify_gr_decode_rows=True,
          mtp_adaptive_depth=True, mtp_eh_prefill=True)


def _window_expert_selections(selected: str) -> tuple[VariantSelection, ...]:
    """Expert decode for mixed IQ files, whose remaining layers are Q4_K."""

    parent = "selected_gemv_bf16_bf16_out"
    return tuple(
        _selection("linear", f"{_SELECTED_DOWN_DECODE_SCOPE}_{quant}", selected, parent, quant)
        for quant in _WINDOW_EXPERT_QUANTS
    )


def _plan_selections(
    quant: str, *, gdn_prefill_variant: str | None = None, fast: bool = False,
    discrete: bool = False,
) -> tuple[VariantSelection, ...]:
    if quant == QWEN4_35B_A3B_QUANT:
        rows = _qwen4_35b_production_selections(gdn_prefill_variant=gdn_prefill_variant)
        if discrete:
            rows += (_selection(
                'moe_linear', 'verify_rows_2_4_q5k_gate_up',
                _Q5K_IU8 if fast else Q5K_VERIFY_GATE_VARIANT, _Q5K_IU8, 'gguf_q5_k',
            ),)
            rows += _window_expert_selections(IQ_EXPERT_GEMV_VARIANT)
        # Both profiles use wide attention and the shape-guarded PLE and
        # indexer projections. Keep the generic dense projection unchanged.
        return tuple(
            replace(row, selected_variant="f16_wmma_f32_hidden_f32_out")
            if row.scope in _BF16_PROJECTION_SCOPES else row for row in rows
        )
    if quant in F16_ROUTE_QUANTS:
        return _f16_route_selections(gdn_prefill_variant=gdn_prefill_variant)
    return _production_selections(
        recovery=quant == "gguf_ud_q4_k_xl",
        gdn_prefill_variant=gdn_prefill_variant,
    )


def _wanted_keys() -> set[RuntimeProfileKey]:
    return {
        _key(quant, profile)
        for quant in QWEN4_EXP_QUANTS
        for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION)
    } | {_key(quant, ExecutionProfile.FAST) for quant in FAST_QUANTS} | {
        _key(QWEN4_35B_A3B_QUANT, profile)
        for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION)
    }


def _key(quant: str, profile: ExecutionProfile) -> RuntimeProfileKey:
    return RuntimeProfileKey(QWEN4_EXP_MODEL, QWEN4_EXP_BACKEND, quant, profile)


def _registered_gdn_prefill_variant() -> str | None:
    """The serial owner the registered UD production plan declares."""

    resolved = resolve_runtime_profile(
        model=QWEN4_EXP_MODEL, backend=QWEN4_EXP_BACKEND,
        quant="gguf_ud_q4_k_xl", profile=ExecutionProfile.PRODUCTION,
    )
    return next(
        (row["selected_variant"] for row in resolved.manifest["selections"]
         if row["layer"] == "gdn_recurrence_norm_gate"
         and row["scope"] == _GDN_NARROW_SCOPE),
        None,
    )


def register_qwen4_exp_gfx1151_profiles(
    *, gdn_prefill_variant: str | None = None,
) -> bool:
    """Register the Qwen4Exp gfx1151 plans.

    ``gdn_prefill_variant`` is the named plan-construction control for the UD
    serial GDN owner: ``None`` keeps the qualified narrow selection and an
    explicit wide name registers the parent-rollback plan. It is registry
    configuration, not a request-scoped override: the plan is fixed when it is
    registered, the binder republishes that plan's row as request-local runner
    state, and a later conflicting explicit request fails instead of silently
    reusing the registered plan. A no-argument call stays idempotent.
    """

    # Validate an explicit request before the idempotent return, so a caller
    # cannot get ``False`` back for a value that names no leaf, or a plan that
    # contradicts the one it asked for.
    requested = (
        None if gdn_prefill_variant is None
        else _selected_gdn_prefill_variant(gdn_prefill_variant)
    )
    wanted = _wanted_keys()
    existing = set(registered_runtime_profile_keys())
    if wanted <= existing:
        if requested is not None:
            registered = _registered_gdn_prefill_variant()
            if registered != requested:
                raise RuntimeError(
                    "the registered Qwen4Exp UD production plan selects "
                    f"{registered!r}, not the requested {requested!r}; the plan "
                    "is fixed at registration, so clear the registry (tests) "
                    "or register in a new process"
                )
        return False
    if existing & wanted:
        raise RuntimeError("Qwen4Exp gfx1151 profile registry is partially populated")
    strict_plans = {
        quant: _strict_selections(recovery=quant == "gguf_ud_q4_k_xl")
        for quant in QWEN4_EXP_QUANTS
    }
    strict_plans[QWEN4_35B_A3B_QUANT] = _qwen4_35b_strict_selections()
    # The 24-head UD layout cannot use ordered whole-step replay. Its 97
    # separate graph launches cost more than direct single-slot decode.
    _register_plans(QWEN4_EXP_BACKEND, strict_plans, gdn_prefill_variant,
                    graph_policies={QWEN4_35B_A3B_QUANT: _STEP_REPLAY,
                                    'gguf_ud_q4_k_xl': _DIRECT_C1})
    return True


def register_qwen4_exp_gfx1100_profiles() -> bool:
    """Register the 35B geometry on the discrete RDNA3 backend."""
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels

    register_qwen4_exp_kernels()
    backend = "hip_gfx1100"
    wanted = {RuntimeProfileKey(QWEN4_EXP_MODEL, backend, QWEN4_35B_A3B_QUANT, profile)
              for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION, ExecutionProfile.FAST)}
    existing = set(registered_runtime_profile_keys())
    if wanted <= existing:
        return False
    if existing & wanted:
        raise RuntimeError("Qwen4Exp gfx1100 profile registry is partially populated")
    strict = _qwen4_35b_strict_selections() + (_selection(
        'moe_linear', 'verify_rows_2_4_q5k_gate_up', _Q5K_IU8, _Q5K_IU8, 'gguf_q5_k',
    ),) + _window_expert_selections("selected_gemv_bf16_bf16_out")
    _register_plans(backend, {QWEN4_35B_A3B_QUANT: strict}, None,
                    discrete=True, production_binder=_discrete_production_binder,
                    graph_policies={QWEN4_35B_A3B_QUANT: _STEP_REPLAY_ALWAYS})
    return True


def _register_plans(
    backend: str, strict_plans: dict[str, tuple[VariantSelection, ...]],
    gdn_prefill_variant: str | None, *, discrete: bool = False,
    production_binder=_production_binder, graph_policies: dict[str, str] | None = None,
) -> None:
    graphs = graph_policies or {}
    for quant, strict_selections in strict_plans.items():
        register_runtime_profile_plan(
            model=QWEN4_EXP_MODEL,
            backend=backend,
            quant=quant,
            profile=ExecutionProfile.STRICT,
            plan=RuntimeProfilePlan(
                selections=strict_selections,
                kv_policy="paged_bf16_qsa_index_f32",
                graph_policy=_SEGMENTED,
                binder=_strict_binder,
            ),
        )
        register_runtime_profile_plan(
            model=QWEN4_EXP_MODEL,
            backend=backend,
            quant=quant,
            profile=ExecutionProfile.PRODUCTION,
            plan=RuntimeProfilePlan(
                selections=_plan_selections(
                    quant, gdn_prefill_variant=gdn_prefill_variant, discrete=discrete,
                ),
                kv_policy="paged_bf16_qsa_index_f32",
                graph_policy=graphs.get(quant, _SEGMENTED),
                binder=production_binder,
                qualification_failure=_WITHHELD_PRODUCTION.get(quant),
            ),
        )
    for quant in FAST_QUANTS:
        if quant not in strict_plans:
            continue
        register_runtime_profile_plan(
            model=QWEN4_EXP_MODEL,
            backend=backend,
            quant=quant,
            profile=ExecutionProfile.FAST,
            plan=RuntimeProfilePlan(
                selections=_plan_selections(
                    quant, gdn_prefill_variant=gdn_prefill_variant, fast=True, discrete=discrete,
                ),
                kv_policy="paged_bf16_qsa_index_f32",
                graph_policy=graphs.get(quant, _SEGMENTED),
                binder=_production_binder,
            ),
        )


def qwen4_exp_gfx1151_profiles_registered() -> bool:
    wanted = _wanted_keys()
    return wanted <= set(registered_runtime_profile_keys())


__all__ = [
    "F16_ROUTE_Q8_DENSE_WIDE_PREFILL_LAYERS",
    "F16_ROUTE_QUANTS",
    "FAST_QUANTS",
    "PRODUCTION_GDN_PEER_PREFILL_LAYERS",
    "PRODUCTION_MOE_PREFILL_ENV",
    "PRODUCTION_Q4_DP4A_DECODE_LAYERS",
    "Q8_MMQ_PREFILL_ENV",
    "QWEN4_EXP_BACKEND",
    "QWEN4_EXP_MODEL",
    "QWEN4_EXP_QUANTS",
    "QWEN4_35B_A3B_QUANT",
    "UD_LANE_QUANTS",
    "qwen4_exp_gfx1151_profiles_registered",
    "register_qwen4_exp_gfx1100_profiles",
    "register_qwen4_exp_gfx1151_profiles",
]
