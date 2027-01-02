"""Registry-driven GGUF linear dispatch helpers."""

from __future__ import annotations

import contextlib
import ctypes
import os
import warnings
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping

from hipengine.runtime.gguf_q8_raw import launch_raw_q8_0, takes_raw_q8_0
from hipengine.runtime.gguf_launch_policy import (
    capability_allows_dense_f32_pair,
    capability_variant,
    own_launch_decision,
    pack8_c1_variant,
    production_or_unprofiled_enabled,
    production_profile_enabled,
)
from hipengine.core.dtype import DType
from hipengine.core.hip import get_hip_runtime
from hipengine.core.specdec2_scope import (
    physical_exact_rowtiles_enabled,
    q4_t16_physical_extra_rowtiles_enabled,
)
from hipengine.kernels.backends import (
    backend_package_capability,
    load_backend_kernel_package,
)
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import lookup_f16_mirror, lookup_f16_rows
from hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm import (
    register_dense_f16_gemm_kernels,
)
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
    DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT,
    DENSE_BF16_K2048_ROWTILE8_VARIANT,
    dense_bf16_k2048_rowtile8_admissible,
    register_dense_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    Q8_BLOCK_STAGE_PREFILL_VARIANT,
    Q8_FIXED_DECODE_THREADS,
    Q8_FIXED_DECODE_VARIANT,
    Q8_FIXED_PREFILL_VARIANT,
    Q8_GROUP4_PREFILL_VARIANT,
    gguf_q8_0_dual_gemv_bf16_bf16_out,
    q8_0_block_stage_prefill_admissible,
    q8_0_coltile_checked_int32_admissible,
    q8_0_coltile_dpp_checked_full_rows_qualified,
    q8_0_fixed_prefill_admissible,
    q8_0_group4_prefill_admissible,
    register_gguf_k_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_pack8_dual_prefill_bf16_bf16_out,
    gguf_q4_k_pack8_rowtile_bf16_bf16_out,
    gguf_q4_k_quantize_bf16_q8_1,
    gguf_q4_k_quantize_bf16_q8_1x2,
    gguf_q4_k_quantize_bf16_q8_1x2_interleaved,
    register_gguf_q4_k_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_prefill import (
    gguf_q4_k_wmma_prefill_dual_bf16_bf16_out,
    register_gguf_q4_k_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_t16_selected_prefill import (
    register_gguf_q4_k_t16_selected_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_pack8_gemv import (
    register_gguf_q4_k_pack8_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_f32_rocblas_prefill import (
    q5_k_f32_activation_tile_k_row_nbytes,
    q5_k_f32_ordered_workspace_nbytes,
    register_gguf_q5_k_f32_rocblas_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_f16_rocblas_prefill import (
    q6_k_f16_input_nbytes,
    q6_k_f16_weight_nbytes,
    register_gguf_q6_k_f16_rocblas_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_pack8_gemv import (
    register_gguf_q6_k_pack8_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
    register_gguf_q6_k_t16_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_q8_1_selected_prefill import (
    q6_dense_integer_mmq_workspace,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
    iq_dense_decode_strict_slots,
    iq_dense_mmq_has_workspace,
    iq_dense_mmq_strict_slots,
    iq_dense_mmq_workspace,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_t16_selected_prefill import (
    register_gguf_k_t16_selected_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_qmicro_planar_gemv import (
    gguf_q5_k_qmicro_planar_q8_1_dp4a_grouped_bf16_bf16_out,
    register_gguf_q5_k_qmicro_planar_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_mmq_prefill import (
    gguf_q8_1_d4s4_f32_quantize_bf16,
    gguf_q8_1_d4s4_f32_quantize_bf16_kmajor,
    q8_1_d4s4_f32_kmajor_nbytes,
    q8_1_d4s4_f32_nbytes,
    register_gguf_k_mmq_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_mmq_prefill import (
    Q8MMQPrefillPolicy,
    gguf_q8_0_mmq128_quantize_bf16_d4x3,
    gguf_q8_0_mmq128_quantize_f32_d4x2,
    gguf_q8_0_mmq128_quantize_f32_d4x3,
    gguf_q8_0_mmq128_sparse_exact_correct_bf16,
    gguf_q8_0_mmq128_sparse_exact_correct_f32,
    q8_mmq_d4x3_nbytes,
    register_gguf_q8_0_mmq_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_pack8_gemv import (
    register_gguf_q8_0_pack8_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_dense_unpack import (
    DENSE_UNPACK_MIN_OUTPUTS,
    DENSE_UNPACK_VARIANT,
    dense_unpack_supported,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import (
    WINDOW_DENSE_MAX_ROWS,
    WINDOW_DENSE_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import (
    register_gguf_q8_0_dense_wide_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_prefill import (
    gguf_q8_0_wmma_prefill_dual_gate_up_bf16_bf16_out,
    register_gguf_q8_0_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_gemv import (
    gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out,
    gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out,
    gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out,
    gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out,
    gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out,
    gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out,
    gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out,
    register_gguf_q8_0_t16_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_small_batch import (
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out,
    register_gguf_q8_0_t16_small_batch_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
    register_gguf_q8_0_t16_prefill_kernels,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_t16_selected_gemv import (
    register_gguf_t16_selected_gemv_kernels,
)
from hipengine.kernels.hip_gfx1100.runtime.laguna_launch_batch import (
    register_laguna_launch_batch_kernels,
)
from hipengine.kernels.policy import tile_rows_admitted
from hipengine.kernels.registry import (
    _KERNELS as _REGISTRY_KERNELS,
    KernelKey,
    MissingKernelError,
    generation,
    is_registered,
    register,
    registered_keys,
    resolve,
)
from hipengine.loading.qwen35_gguf_materialize import (
    LAYOUT_DENSE_BF16,
    LAYOUT_DENSE_F32,
    LAYOUT_GGUF_Q4_K_QMICRO_T16,
    LAYOUT_GGUF_Q4_K_T16,
    LAYOUT_GGUF_Q5_K_T16,
    LAYOUT_GGUF_Q6_K_T16,
    LAYOUT_GGUF_Q6_K_T16_QMICRO_PLANAR,
    LAYOUT_GGUF_Q8_0_T16,
    LAYOUT_Q4_K_PACK8,
    LAYOUT_RAW_GGUF,
    Q4_T16_DECODE_TILES,
    Q4_T16_DECODE_TILES_R3PLUS,
)
from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA
from hipengine.quant.gguf_t16 import (
    GGUF_Q8_0_QK,
    GGUF_Q8_0_T16_BLOCK_BYTES,
    GGUF_T16_COLS,
)
from hipengine.runtime.gguf_weight import GGUFDeviceWeight

GGUF_ACTIVATION_BF16 = "bf16"
GGUF_ACTIVATION_F32 = "f32"
GGUF_OUTPUT_BF16 = "bf16"
GGUF_OUTPUT_FP16 = "fp16"
GGUF_OUTPUT_F32 = "f32"

# Opt-in env var for the GGUF WMMA batched prefill family (P8). See
# docs/GGUF.md "P8: real batched prefill GEMM" for the wider plan.
_WMMA_PREFILL_ENV = "HIPENGINE_GGUF_WMMA_PREFILL"

# Session-scoped override; runners can flip this on entry to their bulk
# prefill paths (e.g. from ``PrefillConfig.use_wmma_prefill``). Stays
# ``None`` until set, so the env var still controls the default for plain
# bench/diagnostic invocations.
_wmma_prefill_session_enabled: bool | None = None
_WMMA_PREFILL_SESSION_UNSET = object()
_wmma_prefill_execution_enabled: ContextVar[bool | None | object] = ContextVar(
    "gguf_wmma_prefill_execution_enabled", default=_WMMA_PREFILL_SESSION_UNSET,
)

# Strict-exact scopes for a caller whose contract is bit-equality with the
# parent launcher. The narrow-projection thread lever below reassociates the
# one-row reduction, so a strict caller (Gemma 4's ``verify_dense_exact``
# contract) must not inherit it: a 4-row verify block runs the parent kernel
# while the one-row forward it is compared against would have run the wide one.
_pack8_gemv_exact_threads: ContextVar[bool] = ContextVar(
    "gguf_pack8_gemv_exact_threads", default=False
)
# Engagement recorder for the f16 WMMA prefill route. ``None`` by default, so the
# hot path pays one ``ContextVar.get`` and nothing else.
#
# This exists because a numerical gate cannot tell "the route ran and moved the
# output" from "the route never ran and something else moved the output" - both
# produce a nonzero KL. Four times in one packet that ambiguity produced a
# measurement attributed to a route that had not engaged: two bit-identical
# false passes, a qualification claim asserted on a failing run, and a gate named
# ``wmma`` whose post-prefill output is identical to f32 precision (5.8e-12)
# while its entire drift sits on the decode path. The last one is only visible
# because the row was isolated; nothing in the artifact said which variant ran.
#
# So record the decision at the dispatch: the incoming variant, the outgoing
# variant, and, when it declines, which condition declined it.
_wmma_prefill_dispatch_records: ContextVar[
    list[dict[str, object]] | None
] = ContextVar("gguf_wmma_prefill_dispatch_records", default=None)


@contextlib.contextmanager
def wmma_prefill_dispatch_recorder(records: list[dict[str, object]]):
    """Collect per-launch WMMA prefill dispatch decisions into ``records``."""

    token = _wmma_prefill_dispatch_records.set(records)
    try:
        yield records
    finally:
        _wmma_prefill_dispatch_records.reset(token)


def _record_wmma_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    variant_out: str | None,
    reason: str,
) -> None:
    records = _wmma_prefill_dispatch_records.get()
    if records is None:
        return
    records.append(
        {
            "selector": "wmma_prefill",
            "variant_in": dispatch.key.variant,
            "abi_in": dispatch.abi,
            "rows": int(rows),
            "variant_out": variant_out,
            "engaged": variant_out is not None,
            "reason": reason,
        }
    )


def _record_selector(
    selector: str,
    *,
    rows: int,
    active: bool,
    detail: object = None,
) -> None:
    """Record a selector that ``use_wmma`` moves but that is not the route.

    ``use_wmma`` is not a WMMA-route flag. It also forces ``f_rowtile`` off,
    which drags ``use_rowtile`` with it, flips ``enabled`` on one path, and
    disables the rows-2-8 native batch-decode session. Those are *decode*
    decisions, and they move at row counts the WMMA route itself refuses - which
    is why a gate named ``wmma`` can report real drift that the WMMA route did
    not cause. Recording them is what turns "not this route" into a name.
    """

    records = _wmma_prefill_dispatch_records.get()
    if records is None:
        return
    records.append(
        {
            "selector": selector,
            "rows": int(rows),
            "engaged": bool(active),
            "reason": "active" if active else "inactive",
            "detail": detail,
        }
    )


def _record_route_engagement(
    selector: str,
    *,
    rows: int,
    engaged: bool,
    reason: str,
    detail: object = None,
) -> None:
    """Record whether a *route* selector claimed a dispatch.

    ``_record_selector`` covers the selectors ``use_wmma`` moves that are not a
    route; this covers the routes themselves. Both write the same record shape,
    so a gate's engagement summary sees them in one ``selector_states`` map and
    compares them by rate across arms.

    Recording in **both** arms matters as much as recording at all: a selector
    that only ever records when it fires appears in one arm, lands in
    ``selectors_observed_in_one_arm_only``, and is reported as *unobserved*
    rather than as engaged. The declined paths therefore record too, with the
    reason they declined.

    ``dense_wide`` needs this. It had no dispatch recorder of its own, so a
    ``--route dense_wide`` gate reported ``candidate_route_engaged: False``
    whether or not the route ran, and the detector added in 056e6fbd8 - the one
    that caught the WMMA false pass - could not see the route that is the live
    production default at 16-47. See ``docs/REFACTOR.md``.
    """

    records = _wmma_prefill_dispatch_records.get()
    if records is None:
        return
    records.append(
        {
            "selector": selector,
            "rows": int(rows),
            "engaged": bool(engaged),
            "reason": reason,
            "detail": detail,
        }
    )


_wmma_prefill_weight_filter: ContextVar[
    Callable[[GGUFDeviceWeight], bool] | None
] = ContextVar("gguf_wmma_prefill_weight_filter", default=None)

# Opt-in env var for the GGUF pack8 GEMV decode family (P9.B). See
# docs/GGUF.md "P9: closing the qwen35moe gap to PARO" for the wider
# plan. This toggles the ``rows == 1`` decode rewrite that routes single-
# token projections through the new ``pack8_gemv_decode_*`` kernels
# (P9.B1-P9.B4b) instead of the legacy ``pack8_gemv_*`` decoders.
_GEMV_DECODE_ENV = "HIPENGINE_GGUF_GEMV_DECODE"
_gemv_decode_session_enabled: bool | None = None
_native_batch_decode_session_enabled = False
_long_verifier_scalar_pair_grid_scope: ContextVar[str | None] = ContextVar(
    "gguf_long_verifier_scalar_pair_grid_scope", default=None
)
_target_verifier_rowtile_session_enabled: ContextVar[bool] = ContextVar(
    "gguf_target_verifier_rowtile_session_enabled",
    default=False,
)
_target_verifier_production_q4_rowtile_session_enabled: ContextVar[bool] = (
    ContextVar(
        "gguf_target_verifier_production_q4_rowtile_session_enabled",
        default=False,
    )
)
_target_verifier_rowtile_chunk_child_enabled: ContextVar[bool] = ContextVar(
    "gguf_target_verifier_rowtile_chunk_child_enabled",
    default=False,
)
TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_ENV = (
    "HIPENGINE_GGUF_VERIFY_PRODUCTION_Q4_ROWTILE"
)

# Profile-selected F16 staging uses a bounded caller-owned activation buffer.
# Strict keeps the registered BF16 parent; no ambient selector overrides it.
_prefill_f16_staging_session_enabled: ContextVar[bool | None] = ContextVar(
    "gguf_prefill_f16_staging_session_enabled", default=None
)
_PREFILL_F16_STAGING_MIN_ROWS = 17
PREFILL_F16_STAGING_MAX_ROWS = 1024
_PREFILL_F16_STAGING_QUANTS = frozenset(
    {"gguf_q4_k_t16_v1", UNIFORM_WMMA, "gguf_q5_k_t16_v1", "gguf_q6_k_t16_qmicro_planar_v1"}
)
_PREFILL_F16_STAGING_SOURCE_VARIANT = "t16_wmma_prefill_bf16_bf16_out"
PREFILL_F16_STAGING_VARIANT = "t16_wmma_prefill_fp16_in_bf16_out"

# gfx1151 planar-Q6 integer MMQ requires a caller-owned workspace and the
# backend package's row/shape policy. Strict keeps the registered parent.


def q6_integer_mmq_for(
    profile: object = None,
    *,
    profile_fell_back_to_strict: bool = False,
) -> bool:
    """Select planar-Q6 integer MMQ for production without strict fallback."""

    profile_value = getattr(profile, "value", profile)
    if profile_value is None or str(profile_value) == "":
        return False
    return str(profile_value) == "production" and not bool(
        profile_fell_back_to_strict
    )


@dataclass(frozen=True)
class PrefillF16StagingWorkspace:
    """Bounded device workspace owned by the active resident session."""

    ptr: int
    nbytes: int
    workspace_owner: object | None = None
    cast_library: ctypes.CDLL | None = None
    multiple_sequences: bool = False

    def __post_init__(self) -> None:
        if int(self.ptr) <= 0 or int(self.nbytes) <= 0:
            raise ValueError("prefill F16 staging workspace must be non-empty")


_prefill_f16_staging_workspace: ContextVar[
    PrefillF16StagingWorkspace | None
] = ContextVar("gguf_prefill_f16_staging_workspace", default=None)
_prefill_f16_staged_group_cache: ContextVar[
    dict[tuple[int, int, int], int] | None
] = ContextVar("gguf_prefill_f16_staged_group_cache", default=None)


@contextlib.contextmanager
def prefill_f16_staging_session(
    enabled: bool = True,
    *,
    workspace_ptr: int = 0,
    workspace_nbytes: int = 0,
    workspace_owner: object | None = None,
    cast_library: ctypes.CDLL | None = None,
    enable_t16: bool = True,
    multiple_sequences: bool = False,
) -> Iterator[None]:
    """Bind bounded prefill scratch; T16 staging is independently scoped."""

    workspace = None
    if enabled and (int(workspace_ptr) or int(workspace_nbytes)):
        workspace = PrefillF16StagingWorkspace(
            ptr=int(workspace_ptr),
            nbytes=int(workspace_nbytes),
            workspace_owner=workspace_owner,
            cast_library=cast_library,
            multiple_sequences=multiple_sequences,
        )
    enabled_token = _prefill_f16_staging_session_enabled.set(bool(enabled and enable_t16))
    workspace_token = _prefill_f16_staging_workspace.set(workspace)
    try:
        yield
    finally:
        _prefill_f16_staging_workspace.reset(workspace_token)
        _prefill_f16_staging_session_enabled.reset(enabled_token)


@contextlib.contextmanager
def prefill_f16_staged_group() -> Iterator[dict[tuple[int, int, int], int]]:
    """Reuse one BF16->F16 cast across calls sharing the same activation.

    The caller must not overwrite the shared activation while the group is
    active. A call with a different pointer, row count, or input width casts
    its own activation and leaves the shared entry untouched.
    """

    cache: dict[tuple[int, int, int], int] = {}
    token = _prefill_f16_staged_group_cache.set(cache)
    try:
        yield cache
    finally:
        _prefill_f16_staged_group_cache.reset(token)


def _t16_f16_staging_excluded(
    backend: str | None,
    *,
    quant: str,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """True when the backend keeps this launch on its BF16 T16 owner.

    A backend lists a quant here when the staged sibling measured slower than
    the direct owner for a row band and projection shapes; the exclusion never
    reaches a row count or shape it does not name. An unresolved backend and a
    backend without a table exclude nothing.
    """

    try:
        table = backend_package_capability(
            backend, "GGUF_T16_F16_STAGING_EXCLUSIONS", {}
        )
    except ValueError:
        return False
    rule = table.get(quant) if isinstance(table, Mapping) else None
    if not isinstance(rule, Mapping):
        return False
    shapes = {
        (int(pair[0]), int(pair[1]))
        for pair in rule.get("shapes", ())
        if len(pair) == 2
    }
    return (
        _PREFILL_F16_STAGING_MIN_ROWS
        <= int(rows)
        <= int(rule.get("max_rows", _PREFILL_F16_STAGING_MIN_ROWS))
        and (int(in_features), int(out_features)) in shapes
    )


def prefill_f16_staging_enabled(default: bool = False) -> bool:
    """Whether the prefill F16-staging route is active for this launch."""

    selected = _prefill_f16_staging_session_enabled.get()
    return bool(default) if selected is None else bool(selected)


def prefill_f16_staging_for(
    profile: object = None,
    *,
    profile_fell_back_to_strict: bool = False,
) -> bool:
    """Select F16 staging for production without strict fallback."""

    profile_value = getattr(profile, "value", profile)
    if profile_value is None or str(profile_value) == "":
        return False
    return str(profile_value) == "production" and not bool(
        profile_fell_back_to_strict
    )


def prefill_f16_staging_workspace() -> PrefillF16StagingWorkspace | None:
    """Return the active caller-owned workspace, if one was supplied."""

    return _prefill_f16_staging_workspace.get()


def _prefill_f16_stage_ptr(count: int) -> int:
    """Return the bounded owner pointer, or zero to keep the strict fallback."""

    workspace = prefill_f16_staging_workspace()
    required_nbytes = int(count) * 2
    if workspace is None or int(workspace.nbytes) < required_nbytes:
        return 0
    return int(workspace.ptr)


def _iq_prefill_f16_staged_variant(
    backend: str, layer: str, quant: str, variant: str,
    rows: int, in_features: int, out_features: int,
) -> str | None:
    """Replace an admitted inline IQ owner only with bounded prefill scratch."""

    if iq_dense_mmq_workspace() is None or not _prefill_f16_stage_ptr(rows * in_features):
        return None
    policy = backend_package_capability(backend, "GGUF_IQ_DENSE_PREFILL_POLICY", {})
    entry = policy.get(quant) if isinstance(policy, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    cooperative = entry.get("cooperative")
    inline = {entry.get("variant")} | (
        {cooperative.get("variant")} if isinstance(cooperative, Mapping) else set()
    )
    if variant not in inline:
        return None
    tiles = backend_package_capability(backend, "GGUF_TILE256_PREFILL_MIN_ROWS", {})
    min_rows = tiles.get(quant, {}).get((in_features, out_features))
    if tile_rows_admitted(rows, 256, min_rows):
        sibling = "dense_tile256_prefill_fp16_in_bf16_out"
        if is_registered(KernelKey(backend, layer, quant, sibling)):
            return sibling
    if variant != entry.get("variant"):
        return None
    staging = entry.get("f16_staging")
    if not isinstance(staging, Mapping):
        return None
    if not (
        int(staging["min_rows"]) <= rows <= int(staging["max_rows"])
        and (in_features, out_features) in staging["shapes"]
    ):
        return None
    sibling = str(staging["variant"])
    return sibling if is_registered(KernelKey(backend, layer, quant, sibling)) else None


def _launch_prefill_f16_staged(
    fn,
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    kwargs,
    *,
    backend: str,
    quant: str,
    layer: str,
    runtime,
) -> bool:
    """Stage x as IEEE half and dispatch the fp16-in sibling; False = skip."""

    from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
        gguf_cast_bf16_to_f16,
    )

    key = KernelKey(
        backend, layer, quant, PREFILL_F16_STAGING_VARIANT
    )
    if not is_registered(key):
        return False
    sibling = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    workspace = prefill_f16_staging_workspace()
    if (
        workspace is not None
        and workspace.multiple_sequences
        and getattr(sibling, "requires_single_prefill_sequence", False)
    ):
        return False
    count = int(rows) * int(in_features)
    stage_ptr = _prefill_f16_stage_ptr(count)
    if stage_ptr <= 0:
        return False
    cache = _prefill_f16_staged_group_cache.get()
    cache_key = (int(x_ptr), int(rows), int(in_features))
    if cache is None or cache.get(cache_key) != stage_ptr:
        gguf_cast_bf16_to_f16(
            x_ptr,
            stage_ptr,
            count,
            stream=kwargs.get("stream", 0),
            runtime=runtime,
        )
        if cache is not None:
            cache[cache_key] = stage_ptr
    stage_kwargs = dict(kwargs)
    stage_kwargs.pop("library", None)
    owner_type = getattr(sibling, "workspace_owner_type", None)
    if (
        workspace is not None
        and owner_type is not None
        and isinstance(workspace.workspace_owner, owner_type)
    ):
        stage_kwargs["workspace_owner"] = workspace.workspace_owner
    _LAUNCH_ABI["t16"](
        sibling,
        weight,
        stage_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        stage_kwargs,
    )
    return True


# Wide-row Q8_0 dense prefill activation hoist.
#
# The wide route converts its activation from f32 to f16 during LDS staging,
# once per column block, and re-reads the f32 activation the same number of
# times. Hoisting that conversion into one bounded pass per launch and
# dispatching the ``*_f16in_*`` sibling was measured at 1384.7 -> 794.1 ms over
# the route's 1056 launches in a 4096-token prefill (590.6 ms, 42.6%) with
# bit-identical output: both ABIs put the same f16 bytes in LDS, so this is the
# same arithmetic, not a close approximation
# (benchmarks/results/2026-09-17-q8-dense-f16-activation/).
#
# The workspace is a caller-owned bounded device buffer, the same shape as the
# B2 prefill F16-staging workspace: a launch whose activation does not fit runs
# the f32-input owner instead, which costs the saving and never correctness.
# The execution profile and the session own whether the hoist runs; there is no
# process-wide override. The pair loan is a request-local decision: the profile
# publishes it to the runner that owns the prefill, that runner binds it for its
# own launches, and only an explicit diagnostic scope can outrank it.
_WIDE_F16_ACTIVATION_SOURCE_SUFFIX = "_f32_f32_out"
_WIDE_F16_ACTIVATION_TARGET_SUFFIX = "_f16in_f32_f32_out"
_dense_wide_tail_variant: ContextVar[str | None] = ContextVar(
    "dense_wide_tail_variant", default=None,
)


@contextlib.contextmanager
def dense_wide_tail_session(variant: str | None):
    """Bind the manifest-selected tail to this execution scope."""
    token = _dense_wide_tail_variant.set(variant)
    try:
        yield
    finally:
        _dense_wide_tail_variant.reset(token)


def _dense_wide_f16_tail_key(
    key: KernelKey, *, rows: int, in_features: int, out_features: int,
) -> KernelKey:
    """Select only a bound, backend-qualified F16 tail; otherwise keep parent."""

    requested = _dense_wide_tail_variant.get()
    if not requested or requested == key.variant:
        return key
    policies = backend_package_capability(
        key.backend, "GGUF_DENSE_WIDE_F16_TAIL_POLICIES", {},
    )
    policy = policies.get((key.layer, key.quant, key.variant))
    if (
        policy is None
        or requested != policy["variant"]
        or not policy["rows"][0] <= int(rows) <= policy["rows"][1]
        or (int(in_features), int(out_features)) != policy["shape"]
    ):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant, requested)
    if not is_registered(candidate):
        _ensure_linear_kernel_registered(candidate)
    return candidate if is_registered(candidate) else key


_DENSE_WIDE_LONG_K_PARENT = "dense_wide256_f16in_f32_f32_out"
_DENSE_WIDE_LONG_K_VARIANT = "dense_wide128x128_wgp_f16in_f32_f32_out"
_DENSE_WIDE_LONG_K_MIN_IN_FEATURES = 4096
_DENSE_WIDE_LONG_K_MIN_OUT_FEATURES = 1024
# K=6144, N=2560: 1.03 against 1.19 ms at 1024 rows and 3.47 against 4.14 at
# 4096, but 0.60 against 0.39 at 512.
_DENSE_WIDE_LONG_K_MIN_ROWS = 1024


def _dense_wide_f16_long_k_key(
    key: KernelKey, *, rows: int, in_features: int, out_features: int,
) -> KernelKey:
    """Long-K F16 wide launches take the 128x128 tile built without CU mode.

    Same arithmetic as the parent tile, so the output bits are unchanged.
    Measured at 4096 rows, K=6144, N=2560 on gfx1151: 3.47 ms against 4.14.
    """

    if (
        key.variant != _DENSE_WIDE_LONG_K_PARENT
        or int(in_features) < _DENSE_WIDE_LONG_K_MIN_IN_FEATURES
        or int(out_features) < _DENSE_WIDE_LONG_K_MIN_OUT_FEATURES
        or int(rows) < _DENSE_WIDE_LONG_K_MIN_ROWS
    ):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant, _DENSE_WIDE_LONG_K_VARIANT)
    if not is_registered(candidate):
        _ensure_linear_kernel_registered(candidate)
    return candidate if is_registered(candidate) else key


def _wide_f16_activation_target_variant(variant: str) -> str | None:
    """Return the fp16-in sibling of a wide-route variant, or None."""

    if (
        not variant.startswith("dense_wide")
        or "_f16in_" in variant
        or not variant.endswith(_WIDE_F16_ACTIVATION_SOURCE_SUFFIX)
    ):
        return None
    return variant[: -len(_WIDE_F16_ACTIVATION_SOURCE_SUFFIX)] + (
        _WIDE_F16_ACTIVATION_TARGET_SUFFIX
    )


@dataclass(frozen=True)
class WideF16ActivationWorkspace:
    """Bounded device workspace owned by the active resident session."""

    ptr: int
    nbytes: int
    pack_nbytes: int = 0
    streamk_ptr: int = 0
    streamk_nbytes: int = 0

    def __post_init__(self) -> None:
        if self.pack_nbytes < 0 or (self.pack_nbytes and (self.ptr + self.nbytes) % 16):
            raise ValueError('invalid wide Q8 packing workspace')
        if self.streamk_nbytes < 0 or (
                self.streamk_nbytes and (
                    self.streamk_ptr <= 0 or self.streamk_ptr % 16
                    or self.streamk_ptr != self.ptr + self.nbytes + self.pack_nbytes)):
            raise ValueError('invalid wide Q8 stream-K workspace')
        if int(self.ptr) <= 0 or int(self.nbytes) <= 0:
            raise ValueError("wide F16 activation workspace must be non-empty")


_wide_f16_activation_workspace: ContextVar[
    WideF16ActivationWorkspace | None
] = ContextVar("gguf_wide_f16_activation_workspace", default=None)


@dataclass(frozen=True)
class WideF16PairConsumer:
    weight: object
    raw_ptr: int
    key: KernelKey
    out_ptr: int
    rows: int
    in_features: int
    out_features: int


@dataclass
class WideF16ActivationPair:
    """Metadata for two ordered launches; bytes live in the session workspace."""

    source_ptr: int
    count: int
    stream: int
    runtime: object
    workspace: WideF16ActivationWorkspace
    consumers: tuple[WideF16PairConsumer, WideF16PairConsumer]
    accepted: int = 0
    valid: bool = True
    context_token: Token | None = None


_wide_f16_activation_pair: ContextVar[WideF16ActivationPair | None] = ContextVar(
    "gguf_wide_f16_activation_pair", default=None,
)
_wide_f16_pair_context = ContextVar("gguf_wide_f16_pair_context", default=None)


def _owns_wide_f16_pair(pair) -> bool:
    if pair.context_token is None:
        return False
    try:
        _wide_f16_pair_context.reset(pair.context_token)
    except ValueError:
        return False
    pair.context_token = _wide_f16_pair_context.set(pair)
    return True


def _invalidate_wide_f16_pair() -> None:
    pair = _wide_f16_activation_pair.get()
    if pair is not None and _owns_wide_f16_pair(pair):
        pair.valid = False


def _match_wide_f16_pair(
    weight, source_ptr, out_ptr, rows, in_features, out_features, *, key, stream, runtime,
) -> WideF16ActivationPair | None:
    pair = _wide_f16_activation_pair.get()
    if pair is None or not pair.valid or not _owns_wide_f16_pair(pair):
        return None
    if pair.accepted >= 2:
        pair.valid = False
        return None
    expected = pair.consumers[pair.accepted]
    if (
        int(source_ptr) != pair.source_ptr
        or int(rows) * int(in_features) != pair.count
        or int(stream) != pair.stream or runtime is not pair.runtime
        or wide_f16_activation_workspace() is not pair.workspace
        or weight is not expected.weight
        or int(weight.allocation("raw").tensor.ptr) != expected.raw_ptr
        or key != expected.key or int(out_ptr) != expected.out_ptr
        or (int(rows), int(in_features), int(out_features)) != (
            expected.rows, expected.in_features, expected.out_features,
        )
    ):
        pair.valid = False
        return None
    return pair


@contextlib.contextmanager
def wide_f16_activation_pair(
    weight_a, weight_b, source_ptr, out_a_ptr, out_b_ptr, *, rows, in_features,
    out_features_a, out_features_b, stream=0, runtime=None,
) -> Iterator[WideF16ActivationPair | None]:
    """Loan staging to one immediate ordered pair, with parent on scope misses.

    No conversion happens at entry. The first exact launch casts and commits
    ownership only on success; the second consumes those bytes once. Outputs,
    weights and source may not overlap staging. Callers must enqueue no writes
    between these launches. This scope introduces no device allocation or wait.
    """
    prior = _wide_f16_activation_pair.get()
    if prior is not None and not _owns_wide_f16_pair(prior):
        raise ValueError("pair requires the workspace's owning context")
    _invalidate_wide_f16_pair()
    workspace = wide_f16_activation_workspace()
    count = int(rows) * int(in_features)
    # A live producer image for exactly this source already supplies the F16
    # operand to both consumers, so the loan would share no conversion. Decline
    # it here instead of opening a scope that stages nothing; the pair still
    # serves every source that carries no image.
    if (not wide_f16_pair_enabled()
            or workspace is None or not wide_f16_activation_enabled()
            or workspace.nbytes < count * 2
            or lookup_f16_rows(source_ptr, rows, in_features)[0]):
        yield None
        return
    consumers = []
    for weight, output, n in ((weight_a, out_a_ptr, out_features_a),
                              (weight_b, out_b_ptr, out_features_b)):
        key = _wide_f16_consumer_key(weight, rows=rows, in_features=in_features, out_features=n)
        if key is None:
            yield None
            return
        consumers.append(WideF16PairConsumer(weight, int(weight.allocation("raw").tensor.ptr),
            key, int(output), int(rows), int(in_features), int(n)))
    source_key = (consumers[0].key.layer, consumers[0].key.quant,
                  consumers[0].key.variant.replace(_WIDE_F16_ACTIVATION_TARGET_SUFFIX,
                                                   _WIDE_F16_ACTIVATION_SOURCE_SUFFIX))
    policies = backend_package_capability(consumers[0].key.backend,
                                         "GGUF_DENSE_WIDE_F16_PAIR_POLICIES", {})
    policy = policies.get(source_key)
    slots = [str(weight.spec.slot_path).split(".") for weight in (weight_a, weight_b)]
    if (policy is None or int(rows) not in policy["rows"]
            or any(len(slot) != 3 or slot[0] != "layers" or not slot[1].isdigit() for slot in slots)
            or slots[0][1] != slots[1][1] or int(slots[0][1]) not in policy["layers"]
            or policy["pairs"].get((slots[0][-1], slots[1][-1])) != (
                int(in_features), int(out_features_a), int(out_features_b))
            or consumers[0].key != consumers[1].key):
        yield None
        return
    ranges = [(int(source_ptr), count * 4), (int(out_a_ptr), int(rows) * int(out_features_a) * 4),
              (int(out_b_ptr), int(rows) * int(out_features_b) * 4)]
    for weight in (weight_a, weight_b):
        raw = weight.allocation("raw")
        ranges.append((int(raw.tensor.ptr), int(raw.buffer.nbytes)))
    end = int(workspace.ptr) + count * 2
    unsafe = (count <= 0 or end > (1 << 64) - 1
        or any(ptr <= 0 or size <= 0 or ptr + size > (1 << 64) - 1
               or workspace.ptr < ptr + size and ptr < end for ptr, size in ranges)
        or any(ptr < other + size2 and other < ptr + size
               for i, (ptr, size) in enumerate(ranges[:3]) for other, size2 in ranges[i + 1:3]))
    if unsafe:
        # Normal staging must not overwrite an operand rejected by admission.
        with wide_f16_activation_session(False):
            yield None
        return
    pair = WideF16ActivationPair(int(source_ptr), count, int(stream), runtime, workspace,
                                 tuple(consumers))
    pair.context_token = _wide_f16_pair_context.set(pair)
    token = _wide_f16_activation_pair.set(pair)
    try:
        yield pair
    finally:
        pair.valid = False
        _wide_f16_pair_context.reset(pair.context_token)
        pair.context_token = None
        _wide_f16_activation_pair.reset(token)


@contextlib.contextmanager
def wide_f16_activation_session(
    enabled: bool = True,
    *,
    workspace_ptr: int = 0,
    workspace_nbytes: int = 0,
    pack_nbytes: int = 0,
    streamk_nbytes: int = 0,
) -> Iterator[None]:
    """Reserve the optional packing and stream-K tails outside the activation span."""

    pair = _wide_f16_activation_pair.get()
    if pair is not None and not _owns_wide_f16_pair(pair):
        raise ValueError("session requires the workspace's owning context")
    workspace = None
    if enabled and (int(workspace_ptr) or int(workspace_nbytes)):
        total = int(workspace_nbytes)
        pack = int(pack_nbytes)
        streamk = int(streamk_nbytes)
        if pack < 0 or streamk < 0 or total <= pack + streamk:
            raise ValueError('invalid wide F16 workspace tail layout')
        activation = total - pack - streamk
        workspace = WideF16ActivationWorkspace(
            ptr=int(workspace_ptr),
            nbytes=activation,
            pack_nbytes=pack,
            streamk_ptr=(int(workspace_ptr) + activation + pack) if streamk else 0,
            streamk_nbytes=streamk,
        )
    _invalidate_wide_f16_pair()
    token = _wide_f16_activation_workspace.set(workspace)
    try:
        yield
    finally:
        _invalidate_wide_f16_pair()
        _wide_f16_activation_workspace.reset(token)


def wide_f16_activation_workspace() -> WideF16ActivationWorkspace | None:
    """Return the active caller-owned workspace, if one was supplied."""

    return _wide_f16_activation_workspace.get()


_wide_f16_pair_session: ContextVar[bool] = ContextVar(
    "gguf_wide_f16_pair_session", default=False,
)
_wide_f16_pair_control: ContextVar[bool | None] = ContextVar(
    "gguf_wide_f16_pair_control", default=None,
)


def wide_f16_pair_enabled() -> bool:
    """Whether this launch may loan its staging to the ordered pair.

    The execution profile publishes the lane decision to the request that owns
    the prefill, and that request binds it with :func:`wide_f16_pair_session`.
    An unbound context is the parent route; a diagnostic scope may outrank the
    decision so an A/B can still run both arms.
    """

    control = _wide_f16_pair_control.get()
    return _wide_f16_pair_session.get() if control is None else bool(control)


@contextlib.contextmanager
def wide_f16_pair_session(enabled: bool = True) -> Iterator[None]:
    """Bind the request's lane decision for the enclosed launches.

    A nested scope replaces the enclosing one and restores it on exit, so an
    explicit ``False`` keeps the parent route inside an enabled request.
    """

    token = _wide_f16_pair_session.set(bool(enabled))
    try:
        yield
    finally:
        _wide_f16_pair_session.reset(token)


@contextlib.contextmanager
def wide_f16_pair_diagnostic(enabled: bool | None) -> Iterator[None]:
    """Explicit scoped control for A/B harnesses; it outranks the lane decision.

    A harness runs outside the request that binds its own decision inside, so
    its control has to win there; nesting still restores the enclosing value.
    ``None`` leaves the request's own decision in force.
    """

    if enabled is None:
        yield
        return
    token = _wide_f16_pair_control.set(bool(enabled))
    try:
        yield
    finally:
        _wide_f16_pair_control.reset(token)


def wide_f16_activation_for(
    profile: object = None,
    *,
    profile_fell_back_to_strict: bool = False,
) -> bool:
    """Resolve the profile default for the wide route's activation hoist.

    The hoist is arithmetic-preserving (bit-identical output), so the profile
    scope here is the shipped lane's, not a numerical contract: the production
    profile without strict fallback gets it, and everything else keeps the
    f32-input owner. A session may still decline it per launch.
    """

    profile_value = getattr(profile, "value", profile)
    if profile_value is None or str(profile_value) == "":
        return False
    return str(profile_value) == "production" and not bool(
        profile_fell_back_to_strict
    )


def wide_f16_activation_enabled(default: bool = True) -> bool:
    """Whether the wide route's activation hoist may run for this launch.

    The caller's ``default`` is the profile-derived decision; a session that
    binds no workspace already keeps the f32-input owner, so this switch only
    reports that decision. There is no process-wide override.
    """

    return bool(default)


def _wide_f16_activation_stage_ptr(count: int) -> int:
    """Return the bounded owner pointer, or zero to keep the f32-input owner."""

    workspace = wide_f16_activation_workspace()
    required_nbytes = int(count) * 2
    if workspace is None or int(workspace.nbytes) < required_nbytes:
        return 0
    return int(workspace.ptr)


def _wide_packed_key(key, rows, k, n, kwargs):
    """Keep short prompts and unsupported tiles on the raw-weight sibling."""
    workspace = wide_f16_activation_workspace()
    if (workspace is None or not workspace.pack_nbytes or not 2048 <= rows <= 4096
            or k % 128 or n % 128 or k * n // 32 * 34 > workspace.pack_nbytes
            or kwargs.get('library') is not None):
        return key
    variant = ('dense_wide128x128_f16in_f32_f32_out'
               if key.variant == _DENSE_WIDE_LONG_K_VARIANT else key.variant)
    packed = KernelKey(key.backend, key.layer, key.quant, variant + '_packed')
    if variant in (_DENSE_WIDE_LONG_K_PARENT, 'dense_wide128x128_f16in_f32_f32_out'):
        wgp = KernelKey(key.backend, key.layer, key.quant, _DENSE_WIDE_LONG_K_VARIANT + '_packed')
        if is_registered(wgp):
            packed = wgp
    if not is_registered(packed):
        return key
    kwargs.update(scratch_ptr=workspace.ptr + workspace.nbytes,
                  scratch_nbytes=workspace.pack_nbytes)
    return packed


def _launch_dense_wide_f16_staged(
    fn,
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    kwargs: dict,
    *,
    backend: str,
    quant: str,
    layer: str,
    variant: str,
    runtime,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
) -> bool:
    """Stage x as IEEE half and dispatch the fp16-in sibling; False = skip."""

    pair = _wide_f16_activation_pair.get()
    if pair is not None and not _owns_wide_f16_pair(pair):
        return False  # copied Contexts cannot overwrite the pair's workspace
    if not wide_f16_activation_enabled():
        _invalidate_wide_f16_pair()
        return False
    target = _wide_f16_activation_target_variant(variant)
    if target is None:
        _invalidate_wide_f16_pair()
        return False
    key = KernelKey(backend, layer, quant, target)
    if not is_registered(key):
        # The dispatch path populates the backend package before deciding, and
        # the launch-time sibling lookup needs the same population: without it
        # the swap silently declines on the first launch of a process, which is
        # exactly the failure this route already had once when nothing could
        # select it.
        _ensure_linear_kernel_registered(key)
    if not is_registered(key):
        _invalidate_wide_f16_pair()
        return False
    count = int(rows) * int(in_features)
    stage_ptr = _wide_f16_activation_stage_ptr(count)
    if stage_ptr <= 0:
        _invalidate_wide_f16_pair()
        return False
    key = _dense_wide_f16_tail_key(
        key, rows=rows, in_features=in_features, out_features=out_features,
    )
    key = _dense_wide_f16_long_k_key(
        key, rows=rows, in_features=in_features, out_features=out_features,
    )
    stage_kwargs = dict(kwargs)
    library = stage_kwargs.get("library")
    if libraries is not None:
        library = _variant_scoped_library(libraries, key)
        if library is not None:
            stage_kwargs["library"] = library
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import (
        f32_to_f16,
    )

    # Pair ownership compares the activation key. Packing changes only the
    # weight reader and cannot overwrite a staged or mirrored activation.
    reader = _wide_packed_key(key, rows, in_features, out_features, stage_kwargs)
    sibling = resolve(backend=reader.backend, layer=reader.layer,
                      quant=reader.quant, variant=reader.variant)
    mirror_ptr = lookup_f16_mirror(x_ptr, count)
    if mirror_ptr:
        # A producer already wrote half(x) for this exact buffer; read it in
        # place of the conversion. Nothing is staged, so any loan opened for
        # this launch is retired rather than left half-consumed: its second
        # consumer must convert its own bytes, never reuse this read.
        _invalidate_wide_f16_pair()
        _LAUNCH_ABI["raw"](
            sibling, weight, mirror_ptr, out_ptr, rows, in_features, out_features,
            stage_kwargs,
        )
        return True
    pair = _match_wide_f16_pair(weight, x_ptr, out_ptr, rows, in_features, out_features,
        key=key, stream=stage_kwargs.get("stream", 0), runtime=runtime)
    try:
        if not (pair is not None and pair.accepted == 1):
            f32_to_f16(
                x_ptr, stage_ptr, count, stream=stage_kwargs.get("stream", 0),
                library=library, runtime=runtime,
            )
        _LAUNCH_ABI["raw"](
            sibling, weight, stage_ptr, out_ptr, rows, in_features, out_features, stage_kwargs,
        )
    except BaseException:
        _invalidate_wide_f16_pair()
        raise
    if pair is not None:
        pair.accepted += 1
        if pair.accepted == 2:
            pair.valid = False
    return True


def _wide_f16_consumer_key(
    weight: GGUFDeviceWeight, *, rows: int, in_features: int, out_features: int,
) -> KernelKey | None:
    """Cold pair-admission probe; the live launcher rechecks the resolved key.

    The result must be the key the launch will compare against, so it carries
    every rewrite the staged launcher applies -- the bounded tail leaf and the
    long-K leaf -- or a policy-qualified pair would predict the parent and
    silently never engage.
    """
    dispatch = resolve_gguf_linear_dispatch(weight, activation_dtype=GGUF_ACTIVATION_F32,
        output_dtype=GGUF_OUTPUT_F32, rows=rows)
    dispatch = _q8_mmq_prefill_dispatch(dispatch, rows=rows, in_features=in_features,
                                         out_features=out_features)
    dispatch = _raw_k_prefill_rowbatch_dispatch(dispatch, rows=rows, in_features=in_features,
        out_features=out_features, row_batch=raw_k_prefill_rowbatch(),
        variant=_raw_k_base_geometry(raw_k_prefill_variant()))
    dispatch = _q8_dense_wide_dispatch(dispatch, rows=rows, in_features=in_features,
                                        out_features=out_features, weight=weight)
    dispatch = _raw_k_staged_f32_dispatch(dispatch, weight=weight)
    target = _wide_f16_activation_target_variant(dispatch.key.variant)
    if dispatch.abi != "raw" or target is None:
        return None
    key = KernelKey(dispatch.key.backend, dispatch.key.layer, dispatch.key.quant, target)
    if not is_registered(key):
        _ensure_linear_kernel_registered(key)
    if not is_registered(key):
        return None
    key = _dense_wide_f16_tail_key(key, rows=rows, in_features=in_features, out_features=out_features)
    return _dense_wide_f16_long_k_key(
        key, rows=rows, in_features=in_features, out_features=out_features,
    )


def mtp_serving_target_use_wmma_prefill(
    profile: object = None,
    *,
    profile_fell_back_to_strict: bool = False,
) -> bool:
    """Whether MTP serving target verify passes use the prefill band owners.

    ``profile`` accepts the generator's execution-profile value (or its
    string). Production without strict fallback uses the transferred owners.
    Strict, absent profile context and fallback keep GEMV owners.
    """

    profile_value = getattr(profile, "value", profile)
    if profile_value is None or str(profile_value) == "":
        return False
    return str(profile_value) == "production" and not bool(
        profile_fell_back_to_strict
    )

# Small-B weight-amortized row-tile GEMV for raw K-quants and resident-pack8
# Q4_K verifier continuation blocks. Every specialization preserves the
# corresponding per-row arithmetic. Scoped overrides retain comparison access;
# ambient environment values cannot disable the production default.
_q4k_rowtile_session_enabled: ContextVar[bool | None] = ContextVar(
    "gguf_q4k_rowtile_session_enabled", default=None,
)
_ROWTILE_MIN_ROWS = 2
_ROWTILE_MAX_ROWS = 8
# Decode-regime upper bound for native rowtile chunking: any native-session
# concurrency below this is decomposed into <=8-row rowtile8 groups so no
# single Q4/Q5 projection silently falls back to WMMA prefill. rows >= 512 is
# the bulk-prefill regime and stays on WMMA.
_NATIVE_ROWTILE_CHUNK_MAX_ROWS = 512
_DENSE_BF16_ROWTILE_MIN_ROWS = 2
_DENSE_BF16_ROWTILE_MAX_ROWS = 4
# The exact local128 virtual-partition schedule wins through K=10,240 on
# gfx1100, then loses to the retained local256 block from K=12,288 onward.
_DENSE_BF16_VIRTUAL256_MAX_IN_FEATURES = 10_240
# The small-row local128 screen is positive at every row only for the exact
# Qwen3.6 linear-attention output projection shape.
_DENSE_BF16_VIRTUAL256_ROWTILE_IN_FEATURES = 6_144
_DENSE_BF16_VIRTUAL256_ROWTILE_OUT_FEATURES = 5_120
_PACK8_ROWTILE_MIN_ROWS = 2
_PACK8_ROWTILE_MAX_ROWS = 4
_PACK8_DUAL_ROWTILE_SILU_IN_FEATURES = 5_120
_PACK8_DUAL_ROWTILE_SILU_OUT_FEATURES = 17_408
# Fused dual+SiLU gate/up owner floor. 512 was a perf-qualification floor, not a
# correctness boundary: the fused kernel is bit-identical to the
# two-singleton+silu_mul chain at the only shape this predicate admits
# (5120 -> 17408) for rows 45/96/192/511/512 and on the fixture down to rows 2
# (tests/test_gpu_gguf_q4_k_t16_dense.py). W7900 Qwen3.8-27B-Q4_K_M measured +4.2%
# (45 rows), +4.2% (96), +4.9% (192) prefill and unchanged 512, so the floor came
# down to 33 - one above the largest row count measured SLOWER for this owner.
# Target verification runs the same shared FFN stage inside captured physical
# groups of 16/32 rows (C4-C8 at K3), where the fused owner measured 8.2% slower
# per cycle across three replications even though the identical-shape prefill A/B
# is faster. Bulk-prefill and verifier roles now resolve separate floors (both
# remain 33); this ownership split does not retune either path. The floors stay
# clear of the dedicated small-B rowtile/GEMV domain (rows<=8).
_Q4_T16_DUAL_WMMA_SILU_MIN_ROWS = 33
_Q4_T16_VERIFY_DUAL_WMMA_SILU_MIN_ROWS = 33
_bulk_prefill_ffn_enabled: ContextVar[bool] = ContextVar(
    "gguf_bulk_prefill_ffn_enabled", default=False,
)


@contextlib.contextmanager
def bulk_prefill_ffn_session(enabled: bool = True):
    """Bind bulk prompt FFN policy without changing verifier policy."""

    token = _bulk_prefill_ffn_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _bulk_prefill_ffn_enabled.reset(token)


_rowtile_variant_policy_env_cache: dict[tuple[str, bool], bool] = {}
_Q4_QMICRO_T16_EXPANDED_META_MIN_ROWS = 4_096
_Q4_T16_DENSE_QUANTS = frozenset(
    {"gguf_q4_k_t16_v1", "gguf_q4_k_qmicro_t16_v1"}
)
_Q4_T16_DENSE_ROWTILE_MAX_ROWS_BY_QUANT = MappingProxyType(
    {
        "gguf_q4_k_t16_v1": 8,
        "gguf_q4_k_qmicro_t16_v1": 4,
    }
)
# Unequal dual-WMMA prefill owner floor (QKV shape 5120 -> 10240/6144). Unlike the
# shared linear_pair_silu gate, this route is ContextVar-scoped to the resident
# prefill entry (q4_t16_unequal_pair_prefill_session, opened only by
# Qwen35GGUFResidentSession.prefill), so the floor does not have to hold back
# captured target verification. 512 was a perf-qualification floor: outputs are
# bit-identical to the two singletons at the dispatched shape for rows 16/24/32/
# 45/96/512, and the W7900 Qwen3.8-27B-Q4_K_M shipping route measured +1.7/+1.9/
# +1.8/+2.1/+1.8/+1.7% prefill at rows 16/24/32/45/96/192 with identical generated
# ids in every cell. The floor stays above the rows<=8 GEMV/rowtile decode owners.
# The constant is global, but the route is additionally capability-gated by
# GGUF_Q4_T16_UNEQUAL_PAIR_PREFILL_POLICIES (currently only the gfx1100 dense
# H5120 MOSTLY_Q4_K_M identity), so other backends keep the legacy singletons.
_Q4_T16_UNEQUAL_DUAL_WMMA_MIN_ROWS = 16
_Q4_T16_UNEQUAL_DUAL_WMMA_SHAPE = (5_120, 10_240, 6_144)
_Q4_T16_COL4_ALL_ROWS_SHAPES = frozenset({(5_120, 1_024)})
_Q4_T16_DENSE_PAIR_SILU_Q8_1X2_VARIANT = (
    "dense_dual_q8_1x2_dp4a_bf16_bf16_out"
)
_Q4_T16_DENSE_PAIR_SILU_SPLIT_WEIGHT_VARIANT = (
    "dense_dual_q8_1x2_split_weight_dp4a_bf16_bf16_out"
)
_Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_VARIANT = (
    "dense_dual_q8_1x2_rowtile8_dp4a_bf16_bf16_out"
)
_Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT = (
    "dense_dual_q8_1x2_rowtile8_interleaved_dp4a_bf16_bf16_out"
)
_Q4_T16_DENSE_PAIR_SILU_Q8_1X2_VARIANTS = frozenset(
    {
        _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_VARIANT,
        _Q4_T16_DENSE_PAIR_SILU_SPLIT_WEIGHT_VARIANT,
        _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_VARIANT,
        _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT,
    }
)


def dense_pair_silu_q8_1_layout_rows(
    rows: int,
    variant: str | None,
) -> int:
    """Return the q8_1 activation workspace row count for a pair variant.

    The interleaved rowtile layout packs four rows per block for rows 2..4 and
    eight rows per block for rows 5..8; every other Q8_1x2 owner uses the
    row-major layout with exactly ``rows`` rows.
    """

    if (
        variant
        == _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT
        and rows > 4
    ):
        return 8
    return int(rows)
_PACK8_EXACT_PREFILL_MIN_ROWS = 512
_ROWTILE_SUPPORTED_PREFILL_VARIANTS = frozenset(
    {"prefill_bf16_bf16_out", "prefill_bf16_f32_out", "prefill_f32_f32_out"}
)
# Raw-layout quants that ship a ``rowtile_*`` family, with their K-block
# alignment (Q8_0 is 32-wide; the K-quants are 256-wide). Q8_0 is the dense
# projection quant for qwen35moe (attn_qkv/gate, ssm_out); the K-quants cover
# other GGUF dense weights.
_ROWTILE_QUANT_BLOCKS: Mapping[str, int] = {
    "gguf_q4_k": 256,
    "gguf_q5_k": 256,
    "gguf_q6_k": 256,
    "gguf_q8_0": 32,
}

# Large-prefill exact row reuse for raw Q5_K/Q6_K. Execution owners select a
# fixed 4/8/16/32-row slab through the context-local policy below; zero is
# the scalar fallback. Keeping the policy context-local avoids backend/quant
# branches in model code and remains safe for concurrent request owners.
_RAW_K_PREFILL_ROWBATCHES = frozenset({0, 4, 8, 16, 32})
_RAW_K_PREFILL_ROWBATCH_QUANTS = frozenset(
    {"gguf_q8_0", "gguf_q5_k", "gguf_q6_k"}
)
_RAW_K_PREFILL_ROWBATCH_VARIANTS = frozenset(
    {
        "gemv_f32_f32_out",
        "prefill_f32_f32_out",
        "prefill_bf16_bf16_out",
        "prefill_bf16_f32_out",
    }
)
_RAW_K_PREFILL_VARIANTS = frozenset(
    {
        "rowbatch",
        "coltile",
        "coltile8",
        "coltile8_wave_scale",
        "coltile8_wave_scale_checked",
        "coltile8_wave_scale_fixed",
        "coltile8_wave_scale_fixed_group4",
        "coltile8_wave_scale_fixed_group4_stage",
        "coltile8x8",
        "coltile16",
        "coltile16x4",
        "coltile32",
    }
)
_RAW_K_GROUP4_VARIANTS = frozenset({"coltile8_wave_scale_fixed_group4", "coltile8_wave_scale_fixed_group4_stage"})
_RAW_K_FIXED_VARIANTS = _RAW_K_GROUP4_VARIANTS | {"coltile8_wave_scale_fixed"}
_RAW_K_CHECKED_VARIANTS = _RAW_K_FIXED_VARIANTS | {"coltile8_wave_scale_checked"}
_RAW_K_WAVE_SCALE_VARIANTS = _RAW_K_CHECKED_VARIANTS | {"coltile8_wave_scale"}
_QWEN4_CHECKED_Q8_SHAPES = frozenset({
    (2048, 8192), (2048, 4096), (4096, 2048),
    (2048, 512), (512, 2048), (8192, 256),
})


def _raw_k_base_geometry(variant: str) -> str:
    return "coltile8" if variant in _RAW_K_WAVE_SCALE_VARIANTS else variant


# Default None means no execution owner selected a slab yet; owners that
# explicitly disable row reuse set 0 and keep it.
_raw_k_prefill_rowbatch: ContextVar[int | None] = ContextVar(
    "raw_k_prefill_rowbatch",
    default=None,
)
# Default None means no execution owner selected a geometry yet; the
# accessor keeps the historical "rowbatch" for unset owners.
_raw_k_prefill_variant: ContextVar[str | None] = ContextVar(
    "raw_k_prefill_variant",
    default=None,
)

# Quants currently shipping a batched ``wmma_prefill_*`` family. Values are
# the raw GGUF K-block alignment constraints enforced before dispatching to
# the WMMA wrappers. Q4_K is raw-layout only for now: dense 2D Q4_K resident
# weights are still materialized as the lossless pack8 fallback layout, so
# they never reach the raw WMMA ABI unless a caller explicitly has raw bytes.
_WMMA_PREFILL_QUANT_BLOCKS: Mapping[str, int] = {
    "gguf_q8_0": 32,
    "gguf_q4_k": 256,
    "gguf_q6_k": 256,
    # Dense T16 WMMA consumers keep the source quant's K-block alignment.
    "gguf_q5_k_t16_v1": 256,
    "gguf_q6_k_t16_v1": 256,
    "gguf_q6_k_t16_qmicro_planar_v1": 256,
    "gguf_q8_0_t16_v1": 32,
}

# Q8_0 T16 decode scheduling. Backend packages select defaults; explicit launch
# arguments remain available to diagnostics. Thread width stays separate from
# selected-MoE T16 dp4a scheduling.
_Q8_T16_ALLOWED_THREADS = frozenset({64, 128})
# Match the production Q8T16 per-output reduction partition. The earlier
# 64-thread rowtile rounded synthetic fixtures identically but diverged by one
# BF16 ULP on real packed-AR activations.
_Q8_T16_ROWTILE_THREADS = 128
_Q8_T16_PAIR_ROWTILE_ENV = "HIPENGINE_GGUF_Q8_T16_PAIR_ROWTILE"
_Q8_T16_PAIR_COL8_ENV = "HIPENGINE_GGUF_Q8_T16_PAIR_COL8"
_Q8_T16_ROWTILE_ALL_ENV = "HIPENGINE_GGUF_Q8_T16_ROWTILE_ALL"
_q8_t16_pair_rowtile_min_rows_session: ContextVar[int | None] = ContextVar(
    "gguf_q8_t16_pair_rowtile_min_rows", default=None,
)
_q8_t16_rowtile_all_session_enabled: ContextVar[bool | None] = ContextVar(
    "gguf_q8_t16_rowtile_all", default=None,
)
_q8_t16_verifier_decode: ContextVar[bool] = ContextVar(
    "gguf_q8_t16_verifier_decode", default=False,
)
_Q8_T16_QWEN35_ATTN_QKV_OUT = 8192
_Q8_T16_QWEN35_ATTN_GATE_OUT = 4096
_Q8_T16_QWEN35_ATTN_IN = 2048


@dataclass(frozen=True)
class GGUFLinearDispatch:
    """Resolved kernel key and ABI family for one GGUF linear launch."""

    key: KernelKey
    abi: str


GGUF_TRIPLE_OPERATION_EXACT = "q8_t16_triple_exact"
GGUF_TRIPLE_OPERATION_ROWTILE4 = "q8_t16_triple_rowtile4"
GGUF_TRIPLE_OPERATION_ROWTILE8 = "q8_t16_triple_rowtile8"
GGUF_TRIPLE_OPERATION_SMALL_BATCH = "q8_t16_triple_small_batch"
GGUF_TRIPLE_FALLBACK_WMMA_PREFILL_DECLINED = "wmma_prefill_declined"
GGUF_TRIPLE_FALLBACK_UNSUPPORTED_OPERANDS = "unsupported_operands"
GGUF_TRIPLE_FALLBACK_TRIPLE_OWNER_UNREGISTERED = "triple_owner_unregistered"
_GGUF_TRIPLE_OPERATIONS = frozenset(
    {
        GGUF_TRIPLE_OPERATION_EXACT,
        GGUF_TRIPLE_OPERATION_ROWTILE4,
        GGUF_TRIPLE_OPERATION_ROWTILE8,
        GGUF_TRIPLE_OPERATION_SMALL_BATCH,
    }
)
_GGUF_TRIPLE_FALLBACK_REASONS = frozenset(
    {
        GGUF_TRIPLE_FALLBACK_WMMA_PREFILL_DECLINED,
        GGUF_TRIPLE_FALLBACK_UNSUPPORTED_OPERANDS,
        GGUF_TRIPLE_FALLBACK_TRIPLE_OWNER_UNREGISTERED,
    }
)


@dataclass(frozen=True)
class _GGUFTripleOperand:
    """One immutable operand contract bound to an execution-time allocation."""

    layout: str
    quant_key: str
    out_features: int
    dispatch: GGUFLinearDispatch
    owner_slot: str | None = None

    def __post_init__(self) -> None:
        if not str(self.layout).strip():
            raise ValueError("GGUF triple operand layout must be non-empty")
        if not str(self.quant_key).strip():
            raise ValueError("GGUF triple operand quant_key must be non-empty")
        if int(self.out_features) <= 0:
            raise ValueError("GGUF triple operand out_features must be positive")
        if not isinstance(self.dispatch, GGUFLinearDispatch):
            raise TypeError("GGUF triple operand dispatch must be GGUFLinearDispatch")
        owner_slot = self.owner_slot
        if owner_slot is not None:
            owner_slot = str(owner_slot)
            if not owner_slot.strip():
                raise ValueError("GGUF triple operand owner_slot must be non-empty")
        object.__setattr__(self, "layout", str(self.layout))
        object.__setattr__(self, "quant_key", str(self.quant_key))
        object.__setattr__(self, "out_features", int(self.out_features))
        object.__setattr__(self, "owner_slot", owner_slot)


@dataclass(frozen=True)
class _GGUFTripleDecision:
    """Immutable triple selection; owner slots are bound for each launch."""

    backend: str
    rows: int
    in_features: int
    operands: tuple[_GGUFTripleOperand, _GGUFTripleOperand, _GGUFTripleOperand]
    operation: str | None
    owner_key: KernelKey | None
    threads: int
    use_wmma_prefill: bool
    fallback_reason: str | None
    registry_generation: int

    def __post_init__(self) -> None:
        if not str(self.backend).strip():
            raise ValueError("GGUF triple plan backend must be non-empty")
        if int(self.rows) <= 0:
            raise ValueError("GGUF triple plan rows must be positive")
        if int(self.in_features) <= 0:
            raise ValueError("GGUF triple plan in_features must be positive")
        operands = tuple(self.operands)
        if len(operands) != 3 or not all(
            isinstance(operand, _GGUFTripleOperand) for operand in operands
        ):
            raise TypeError("GGUF triple plan needs exactly three operands")
        operation = self.operation
        if operation is not None and operation not in _GGUF_TRIPLE_OPERATIONS:
            raise ValueError(f"unsupported GGUF triple operation {operation!r}")
        threads = int(self.threads)
        if threads not in {0, 64, 128}:
            raise ValueError("GGUF triple plan threads must be 0, 64 or 128")
        fallback = self.fallback_reason
        owner_key = self.owner_key
        if operation is None:
            if owner_key is not None:
                raise ValueError("GGUF triple plan fallback cannot name an owner key")
            if fallback not in _GGUF_TRIPLE_FALLBACK_REASONS:
                raise ValueError(
                    "GGUF triple plan without an operation needs a declared fallback reason"
                )
            if threads != 0:
                raise ValueError("GGUF triple plan fallback must not bind threads")
        else:
            if not isinstance(owner_key, KernelKey):
                raise TypeError("GGUF triple plan with an operation needs an owner key")
            if fallback is not None:
                raise ValueError("GGUF triple plan with an operation cannot have a fallback")
            if (
                operation in (GGUF_TRIPLE_OPERATION_ROWTILE4, GGUF_TRIPLE_OPERATION_ROWTILE8)
                and threads != _Q8_T16_ROWTILE_THREADS
            ):
                raise ValueError("GGUF triple rowtile plan must bind the rowtile thread width")
            if operation == GGUF_TRIPLE_OPERATION_SMALL_BATCH and threads != 0:
                raise ValueError("GGUF triple small-batch plan must leave threads at 0")
        registry_generation = int(self.registry_generation)
        if registry_generation < 0:
            raise ValueError("GGUF triple plan registry_generation must be non-negative")
        object.__setattr__(self, "rows", int(self.rows))
        object.__setattr__(self, "in_features", int(self.in_features))
        object.__setattr__(self, "operands", operands)
        object.__setattr__(self, "threads", threads)
        object.__setattr__(self, "registry_generation", registry_generation)

    def bind(
        self, owner_slots: tuple[str | None, str | None, str | None],
    ) -> _GGUFTripleLaunchPlan:
        if len(owner_slots) != 3:
            raise ValueError("GGUF triple binding needs exactly three owner slots")
        return _GGUFTripleLaunchPlan(
            **{name: getattr(self, name)
               for name in _GGUFTripleDecision.__dataclass_fields__
               if name != 'operands'},
            operands=tuple(replace(operand, owner_slot=slot)
                           for operand, slot in zip(self.operands, owner_slots, strict=True)),
        )

    @property
    def fused(self) -> bool:
        return self.operation is not None

    @property
    def out_features_a(self) -> int:
        return self.operands[0].out_features

    @property
    def out_features_b(self) -> int:
        return self.operands[1].out_features

    @property
    def out_features_c(self) -> int:
        return self.operands[2].out_features


@dataclass(frozen=True)
class _GGUFTripleLaunchPlan(_GGUFTripleDecision):
    """Launch-local triple decision with ordered owner-slot contracts."""

    @property
    def decision(self) -> _GGUFTripleDecision:
        return _GGUFTripleDecision(
            **{name: getattr(self, name)
               for name in _GGUFTripleDecision.__dataclass_fields__
               if name != 'operands'},
            operands=tuple(replace(operand, owner_slot=None) for operand in self.operands),
        )


@dataclass(frozen=True)
class _Q8MMQPrefillSession:
    workspace_ptr: int
    workspace_nbytes: int
    risk_count_ptr: int
    risk_count_nbytes: int
    risk_indices_ptr: int
    risk_indices_nbytes: int
    library: ctypes.CDLL | None
    policy: Q8MMQPrefillPolicy
    prepacked_weights: Mapping[tuple[int, int, int], tuple[int, int]] | None = None
    # The dispatch memo outlives this session. Retain a resource-free identity
    # there instead of an integer id that a later session can reuse.
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)


_q8_mmq_prefill_session: ContextVar[_Q8MMQPrefillSession | None] = ContextVar(
    "q8_mmq_prefill_session",
    default=None,
)


@dataclass(frozen=True)
class _Q5RawMMQTargetSession:
    workspace_ptr: int
    workspace_nbytes: int
    library: ctypes.CDLL | None
    quant_library: ctypes.CDLL | None
    source_layout: bool
    planar_dp4a: bool = False
    planar_library: ctypes.CDLL | None = None
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)


_q5_raw_mmq_target_session: ContextVar[_Q5RawMMQTargetSession | None] = (
    ContextVar("q5_raw_mmq_target_session", default=None)
)


@dataclass(frozen=True)
class Q5F32ResidentPlane:
    """Immutable exact F32 plane selected by its resident raw-Q5 pointer."""

    raw_weight_ptr: int
    weight_f32_ptr: int
    weight_f32_nbytes: int
    in_features: int
    out_features: int
    output_dtype: str
    weight_layout: str
    col_tile: int
    row_batch: int

    def __post_init__(self) -> None:
        raw_ptr = int(self.raw_weight_ptr)
        plane_ptr = int(self.weight_f32_ptr)
        hidden = int(self.in_features)
        outputs = int(self.out_features)
        col_tile = int(self.col_tile)
        row_batch = int(self.row_batch)
        if raw_ptr <= 0:
            raise ValueError("resident Q5 raw-weight pointer must be positive")
        if plane_ptr <= 0 or plane_ptr % 16:
            raise ValueError(
                "resident Q5 F32 plane must be a positive 16-byte-aligned pointer"
            )
        if hidden <= 0 or hidden % 256:
            raise ValueError("resident Q5 in_features must be a positive multiple of 256")
        if outputs <= 0 or col_tile <= 0 or outputs % col_tile:
            raise ValueError("resident Q5 out_features must fit its positive col tile")
        if row_batch <= 0:
            raise ValueError("resident Q5 row batch must be positive")
        if self.output_dtype not in {GGUF_OUTPUT_BF16, GGUF_OUTPUT_F32}:
            raise ValueError("resident Q5 output dtype must be bf16 or f32")
        if self.weight_layout != "tile_k_col":
            raise ValueError("resident Q5 weight layout must be tile_k_col")
        expected_nbytes = hidden * outputs * DType.FP32.itemsize
        if int(self.weight_f32_nbytes) != expected_nbytes:
            raise ValueError(
                "resident Q5 F32 plane extent must exactly match K*N*4 bytes"
            )

    @property
    def ordered_geometry(self) -> str:
        return (
            f"weight_major_{self.weight_layout}_activation_tile_k_row_"
            f"padded_compute_coltile{self.col_tile}_rowbatch{self.row_batch}"
        )

    def matches(
        self,
        *,
        raw_weight_ptr: int,
        in_features: int,
        out_features: int,
        output_dtype: str,
        ordered_geometry: str,
    ) -> bool:
        return (
            int(self.raw_weight_ptr) == int(raw_weight_ptr)
            and int(self.in_features) == int(in_features)
            and int(self.out_features) == int(out_features)
            and self.output_dtype == str(output_dtype)
            and self.ordered_geometry == str(ordered_geometry)
        )


@dataclass(frozen=True)
class F32OrderedPrefillSession:
    """Caller-owned F32 weight plane plus optional bounded side planes.

    The weight plane is shared by every quant in
    ``GGUF_F32_ORDERED_PREFILL_QUANTS``. The optional BF16 activation plane is
    admitted by the ``use_q5_activation_tile_k_row`` flag, and
    ``resident_weight_f32_planes`` belongs to the Q5 resident cache.
    """

    max_rows: int
    weight_f32_ptr: int
    weight_f32_nbytes: int
    library: object
    min_rows: int = 512
    activation_bf16_ptr: int = 0
    activation_bf16_nbytes: int = 0
    resident_weight_f32_planes: Mapping[int, Q5F32ResidentPlane] | None = None
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < int(self.min_rows) <= int(self.max_rows):
            raise ValueError(
                "F32 ordered min_rows must be positive and fit max_rows"
            )
        if int(self.weight_f32_ptr) <= 0 or int(self.weight_f32_nbytes) <= 0:
            raise ValueError(
                "F32 ordered weight plane must be a non-empty device buffer"
            )
        has_activation_ptr = int(self.activation_bf16_ptr) > 0
        has_activation_nbytes = int(self.activation_bf16_nbytes) > 0
        if has_activation_ptr != has_activation_nbytes:
            raise ValueError(
                "F32 ordered activation plane pointer/bytes must be both set or zero"
            )
        normalized: dict[int, Q5F32ResidentPlane] = {}
        for raw_ptr, plane in (self.resident_weight_f32_planes or {}).items():
            key = int(raw_ptr)
            if not isinstance(plane, Q5F32ResidentPlane):
                raise TypeError("resident Q5 plane map values must be Q5F32ResidentPlane")
            if key != int(plane.raw_weight_ptr):
                raise ValueError("resident Q5 plane map key must equal raw-weight pointer")
            if key in normalized:
                raise ValueError("resident Q5 plane map contains a duplicate raw pointer")
            normalized[key] = plane
        object.__setattr__(
            self,
            "resident_weight_f32_planes",
            MappingProxyType(normalized),
        )

    def resident_plane(
        self,
        raw_weight_ptr: int,
        *,
        in_features: int,
        out_features: int,
        output_dtype: str,
        ordered_geometry: str,
    ) -> Q5F32ResidentPlane | None:
        planes = self.resident_weight_f32_planes
        assert planes is not None
        plane = planes.get(int(raw_weight_ptr))
        if plane is None or not plane.matches(
            raw_weight_ptr=raw_weight_ptr,
            in_features=in_features,
            out_features=out_features,
            output_dtype=output_dtype,
            ordered_geometry=ordered_geometry,
        ):
            return None
        return plane


_f32_ordered_prefill_session: ContextVar[
    F32OrderedPrefillSession | None
] = ContextVar("f32_ordered_prefill_session", default=None)


@dataclass(frozen=True)
class T16F16RocblasPrefillSession:
    """Caller-owned transient planes for changed-arithmetic T16 prefill.

    This context never changes resident weight ownership: admitted candidates
    read canonical Q4T16/Q5T16 or planar Q6T16 allocations and dequantize one
    bounded output tile immediately before the K16 consumer publishes BF16.
    It carries no F16 output plane, because the consumer writes BF16 into the
    destination, and no rocBLAS handle or solution policy: the K16 consumer's
    own FP32 accumulator owns the arithmetic, so building an owner never loads
    or version-queries a rocBLAS build.
    """

    min_rows: int
    max_rows: int
    x_f16_ptr: int
    x_f16_nbytes: int
    weight_f16_ptr: int
    weight_f16_nbytes: int
    tile_out_features_by_shape: Mapping[tuple[int, ...], int]
    dequant_library: object
    cast_library: object
    q4_tile_out_features_by_shape: Mapping[tuple[int, ...], int] | None = None
    q5_tile_out_features_by_shape: Mapping[tuple[int, ...], int] | None = None
    q4_x_inplace_shapes: frozenset[tuple[int, ...]] = frozenset()
    q5_x_inplace_shapes: frozenset[tuple[int, ...]] = frozenset()
    x_inplace_shapes: frozenset[tuple[int, ...]] = frozenset()
    max_rows_by_quant_shape: Mapping[
        str, Mapping[tuple[int, int], int]
    ] | None = None
    linear_variant_intervals_by_quant: Mapping[
        str, Mapping[tuple[int, int], Mapping[tuple[int, int], str]]
    ] | None = None
    pair_only_second_operand_policies: Mapping[
        tuple[str, int, int, str, int],
        Mapping[tuple[int, int], tuple[int, str, bool]],
    ] | None = None
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 < int(self.min_rows) <= int(self.max_rows):
            raise ValueError(
                "T16 F16/rocBLAS min_rows must exceed one and fit max_rows"
            )
        for label, ptr, nbytes in (
            ("activation", self.x_f16_ptr, self.x_f16_nbytes),
            ("weight", self.weight_f16_ptr, self.weight_f16_nbytes),
        ):
            if int(ptr) <= 0 or int(nbytes) <= 0:
                raise ValueError(f"T16 F16/rocBLAS {label} plane must be non-empty")

        def normalize_policy(
            raw_policy: Mapping[tuple[int, ...], int], *, required: bool
        ) -> Mapping[tuple[int, ...], int]:
            normalized: dict[tuple[int, ...], int] = {}
            for raw_shape, raw_tile in raw_policy.items():
                if len(raw_shape) not in {2, 3}:
                    raise ValueError(
                        "T16 F16/rocBLAS policies require (K, N) or (M, K, N) shapes"
                    )
                shape = tuple(int(value) for value in raw_shape)
                rows, hidden, outputs = (
                    (None, shape[0], shape[1])
                    if len(shape) == 2
                    else (shape[0], shape[1], shape[2])
                )
                tile = int(raw_tile)
                if (
                    (rows is not None and rows <= 0)
                    or hidden <= 0
                    or hidden % 256
                    or outputs <= 0
                ):
                    raise ValueError("T16 F16/rocBLAS policy shapes must be valid")
                if tile <= 0 or tile % 16 or tile > outputs or outputs % tile:
                    raise ValueError(
                        "T16 F16/rocBLAS output tiles must positively divide N"
                    )
                normalized[shape] = tile
            if required and not normalized:
                raise ValueError("T16 F16/rocBLAS requires at least one shape policy")
            return MappingProxyType(normalized)

        normalized = normalize_policy(self.tile_out_features_by_shape, required=False)
        q4_normalized = normalize_policy(
            self.q4_tile_out_features_by_shape or {}, required=False
        )
        q5_normalized = normalize_policy(
            self.q5_tile_out_features_by_shape or {}, required=False
        )
        if not (normalized or q4_normalized or q5_normalized):
            raise ValueError("T16 F16/rocBLAS requires at least one shape policy")
        object.__setattr__(self, "tile_out_features_by_shape", normalized)
        object.__setattr__(self, "q4_tile_out_features_by_shape", q4_normalized)
        object.__setattr__(self, "q5_tile_out_features_by_shape", q5_normalized)
        def normalize_inplace(
            raw_shapes: frozenset[tuple[int, ...]],
            policy: Mapping[tuple[int, ...], int],
        ) -> frozenset[tuple[int, ...]]:
            inplace = frozenset(
                tuple(int(value) for value in shape) for shape in raw_shapes
            )
            if any(len(shape) not in {2, 3} for shape in inplace):
                raise ValueError(
                    "T16 F16/rocBLAS in-place policies require "
                    "(K, N) or (M, K, N) shapes"
                )
            if not inplace.issubset(policy):
                raise ValueError(
                    "T16 F16/rocBLAS in-place shapes must have tile policies"
                )
            return inplace

        object.__setattr__(
            self,
            "x_inplace_shapes",
            normalize_inplace(self.x_inplace_shapes, normalized),
        )
        object.__setattr__(
            self,
            "q4_x_inplace_shapes",
            normalize_inplace(self.q4_x_inplace_shapes, q4_normalized),
        )
        object.__setattr__(
            self,
            "q5_x_inplace_shapes",
            normalize_inplace(self.q5_x_inplace_shapes, q5_normalized),
        )

        quant_policies = {
            "gguf_q4_k_t16_v1": q4_normalized,
            "gguf_q5_k_t16_v1": q5_normalized,
            "gguf_q6_k_t16_qmicro_planar_v1": normalized,
        }
        normalized_max_rows: dict[str, Mapping[tuple[int, int], int]] = {}
        for raw_quant, raw_shapes in (self.max_rows_by_quant_shape or {}).items():
            quant = str(raw_quant)
            quant_policy = quant_policies.get(quant)
            if quant_policy is None or not isinstance(raw_shapes, Mapping):
                raise ValueError(
                    "T16 F16/rocBLAS max-row policies require a known quant"
                )
            shape_limits: dict[tuple[int, int], int] = {}
            for raw_shape, raw_maximum in raw_shapes.items():
                if len(raw_shape) != 2:
                    raise ValueError(
                        "T16 F16/rocBLAS max-row policies require (K, N) shapes"
                    )
                shape = (int(raw_shape[0]), int(raw_shape[1]))
                maximum = int(raw_maximum)
                matching_anchors = tuple(
                    policy_shape[0]
                    for policy_shape in quant_policy
                    if len(policy_shape) == 3 and policy_shape[1:] == shape
                )
                if not any(
                    policy_shape[-2:] == shape for policy_shape in quant_policy
                ):
                    raise ValueError(
                        "T16 F16/rocBLAS max-row shapes require a tile policy"
                    )
                if maximum <= 0 or (
                    matching_anchors and max(matching_anchors) > maximum
                ):
                    raise ValueError(
                        "T16 F16/rocBLAS max rows must include every row anchor"
                    )
                shape_limits[shape] = maximum
            normalized_max_rows[quant] = MappingProxyType(shape_limits)
        object.__setattr__(
            self,
            "max_rows_by_quant_shape",
            MappingProxyType(normalized_max_rows),
        )

        normalized_variants: dict[
            str,
            Mapping[tuple[int, int], Mapping[tuple[int, int], str]],
        ] = {}
        for raw_quant, raw_shapes in (
            self.linear_variant_intervals_by_quant or {}
        ).items():
            quant = str(raw_quant)
            quant_policy = quant_policies.get(quant)
            if quant_policy is None or not isinstance(raw_shapes, Mapping):
                raise ValueError(
                    "T16 F16/rocBLAS variant policies require a known quant"
                )
            shape_variants: dict[
                tuple[int, int], Mapping[tuple[int, int], str]
            ] = {}
            for raw_shape, raw_intervals in raw_shapes.items():
                if len(raw_shape) != 2 or not isinstance(raw_intervals, Mapping):
                    raise ValueError(
                        "T16 F16/rocBLAS variant policies require (K, N) shapes"
                    )
                shape = (int(raw_shape[0]), int(raw_shape[1]))
                if not any(
                    policy_shape[-2:] == shape for policy_shape in quant_policy
                ):
                    raise ValueError(
                        "T16 F16/rocBLAS variant shapes require a tile policy"
                    )
                intervals: dict[tuple[int, int], str] = {}
                for raw_interval, raw_variant in raw_intervals.items():
                    if len(raw_interval) != 2:
                        raise ValueError(
                            "T16 F16/rocBLAS variant intervals require "
                            "inclusive (min_rows, max_rows) bounds"
                        )
                    interval = (int(raw_interval[0]), int(raw_interval[1]))
                    variant = str(raw_variant).strip()
                    if interval[0] <= 0 or interval[1] < interval[0] or not variant:
                        raise ValueError(
                            "T16 F16/rocBLAS variant intervals must be valid"
                        )
                    if any(
                        max(interval[0], prior[0])
                        <= min(interval[1], prior[1])
                        for prior in intervals
                    ):
                        raise ValueError(
                            "T16 F16/rocBLAS variant intervals must not overlap"
                        )
                    intervals[interval] = variant
                shape_variants[shape] = MappingProxyType(intervals)
            normalized_variants[quant] = MappingProxyType(shape_variants)
        object.__setattr__(
            self,
            "linear_variant_intervals_by_quant",
            MappingProxyType(normalized_variants),
        )

        normalized_pair_only: dict[
            tuple[str, int, int, str, int],
            Mapping[tuple[int, int], tuple[int, str, bool]],
        ] = {}
        for raw_key, raw_intervals in (
            self.pair_only_second_operand_policies or {}
        ).items():
            if len(raw_key) != 5 or not isinstance(raw_intervals, Mapping):
                raise ValueError(
                    "T16 F16/rocBLAS pair-only policies require "
                    "(first_quant, K, first_N, second_quant, second_N) keys"
                )
            key = (
                str(raw_key[0]),
                int(raw_key[1]),
                int(raw_key[2]),
                str(raw_key[3]),
                int(raw_key[4]),
            )
            first_policy = quant_policies.get(key[0])
            if (
                first_policy is None
                or key[3] not in quant_policies
                or key[1] <= 0
                or key[1] % 256
                or key[2] <= 0
                or key[4] <= 0
                or not any(
                    shape[-2:] == (key[1], key[2]) for shape in first_policy
                )
            ):
                raise ValueError(
                    "T16 F16/rocBLAS pair-only policies require an admitted "
                    "first operand and known quant/shape axes"
                )
            intervals: dict[tuple[int, int], tuple[int, str, bool]] = {}
            for raw_interval, raw_spec in raw_intervals.items():
                if len(raw_interval) != 2 or len(raw_spec) != 3:
                    raise ValueError(
                        "T16 F16/rocBLAS pair-only entries require inclusive "
                        "row bounds and (tile, variant, in_place) values"
                    )
                interval = (int(raw_interval[0]), int(raw_interval[1]))
                tile = int(raw_spec[0])
                variant = str(raw_spec[1]).strip()
                in_place = raw_spec[2]
                if (
                    interval[0] <= 0
                    or interval[1] < interval[0]
                    or tile <= 0
                    or tile % 16
                    or tile > key[4]
                    or key[4] % tile
                    or not variant
                    or not isinstance(in_place, bool)
                ):
                    raise ValueError(
                        "T16 F16/rocBLAS pair-only entries must be valid"
                    )
                if any(
                    max(interval[0], prior[0]) <= min(interval[1], prior[1])
                    for prior in intervals
                ):
                    raise ValueError(
                        "T16 F16/rocBLAS pair-only intervals must not overlap"
                    )
                intervals[interval] = (tile, variant, in_place)
            normalized_pair_only[key] = MappingProxyType(intervals)
        object.__setattr__(
            self,
            "pair_only_second_operand_policies",
            MappingProxyType(normalized_pair_only),
        )

    def linear_variant(
        self,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        quant: str,
        default: str,
    ) -> str:
        """Resolve an admitted registered composite variant or its fallback."""

        by_quant = self.linear_variant_intervals_by_quant
        assert by_quant is not None
        intervals = by_quant.get(str(quant), {}).get(
            (int(in_features), int(out_features)), {}
        )
        row_count = int(rows)
        return next(
            (
                variant
                for (minimum, maximum), variant in intervals.items()
                if minimum <= row_count <= maximum
            ),
            str(default),
        )

    def pair_only_second_operand(
        self,
        rows: int,
        in_features: int,
        first_out_features: int,
        second_out_features: int,
        *,
        first_quant: str,
        second_quant: str,
    ) -> tuple[int, str, bool] | None:
        """Resolve an ordered pair-only second operand or fail closed."""

        policies = self.pair_only_second_operand_policies
        assert policies is not None
        intervals = policies.get(
            (
                str(first_quant),
                int(in_features),
                int(first_out_features),
                str(second_quant),
                int(second_out_features),
            ),
            {},
        )
        row_count = int(rows)
        return next(
            (
                spec
                for (minimum, maximum), spec in intervals.items()
                if minimum <= row_count <= maximum
            ),
            None,
        )

    def tile_out_features(
        self,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        quant: str = "gguf_q6_k_t16_qmicro_planar_v1",
    ) -> int | None:
        exact = (int(rows), int(in_features), int(out_features))
        policy = {
            "gguf_q4_k_t16_v1": self.q4_tile_out_features_by_shape,
            "gguf_q5_k_t16_v1": self.q5_tile_out_features_by_shape,
            "gguf_q6_k_t16_qmicro_planar_v1": self.tile_out_features_by_shape,
        }.get(quant, {})
        assert policy is not None
        max_rows = self.max_rows_by_quant_shape
        assert max_rows is not None
        shape_maximum = max_rows.get(quant, {}).get(exact[1:])
        if shape_maximum is not None and exact[0] > shape_maximum:
            return None
        direct = policy.get(exact, policy.get(exact[1:]))
        if direct is not None:
            return direct
        # Three-axis policy rows are measured lower-bound anchors. Use the
        # nearest admitted anchor so ordinary prompt lengths between benchmark
        # powers of two do not silently fall back to a different arithmetic
        # path. ``max_rows`` remains the hard upper admission bound.
        anchored = (
            (shape[0], tile)
            for shape, tile in policy.items()
            if len(shape) == 3
            and shape[0] <= exact[0]
            and shape[1:] == exact[1:]
        )
        return max(anchored, default=(0, None), key=lambda item: item[0])[1]

    def activation_is_inplace(
        self,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        quant: str = "gguf_q6_k_t16_qmicro_planar_v1",
    ) -> bool:
        exact = (int(rows), int(in_features), int(out_features))
        policy = {
            "gguf_q4_k_t16_v1": self.q4_x_inplace_shapes,
            "gguf_q5_k_t16_v1": self.q5_x_inplace_shapes,
            "gguf_q6_k_t16_qmicro_planar_v1": self.x_inplace_shapes,
        }.get(quant, ())
        assert policy is not None
        return exact in policy or exact[1:] in policy or any(
            len(shape) == 3
            and shape[0] <= exact[0]
            and shape[1:] == exact[1:]
            for shape in policy
        )


_t16_f16_rocblas_prefill_session: ContextVar[
    T16F16RocblasPrefillSession | None
] = ContextVar("t16_f16_rocblas_prefill_session", default=None)
_q4_t16_unequal_pair_prefill_enabled: ContextVar[bool] = ContextVar(
    "q4_t16_unequal_pair_prefill_enabled", default=False
)
_q4_pack8_dual_wmma_silu_prefill_enabled: ContextVar[bool] = ContextVar(
    "q4_pack8_dual_wmma_silu_prefill_enabled", default=False
)
_q8_t16_dual_wmma_prefill_enabled: ContextVar[bool] = ContextVar(
    "q8_t16_dual_wmma_prefill_enabled", default=False
)


_pack8_moe_prefill = ContextVar("pack8_moe_prefill", default=False)


@contextlib.contextmanager
def pack8_moe_prefill_session(enabled: bool) -> Iterator[None]:
    """Keep production MoE chunk arithmetic local to the owning prefill."""
    token = _pack8_moe_prefill.set(enabled)
    try:
        yield
    finally:
        _pack8_moe_prefill.reset(token)


_cumulative_prefill_override: ContextVar[tuple[bool | None, ...]] = ContextVar(
    "cumulative_prefill_override", default=(None, None, None, None, None)
)


@contextlib.contextmanager
def cumulative_prefill_diagnostic(
    *, dense_bulk: bool | None = None, dense_residual: bool | None = None,
    q8_pair: bool | None = None, pack8_bulk: bool | None = None,
    pack8_pair: bool | None = None,
) -> Iterator[None]:
    """Replace named comparison controls for this context and restore on exit."""
    enclosing = _cumulative_prefill_override.get()
    token = _cumulative_prefill_override.set(tuple(
        old if new is None else bool(new)
        for old, new in zip(enclosing, (dense_bulk, dense_residual, q8_pair, pack8_bulk, pack8_pair))
    ))
    try:
        yield
    finally:
        _cumulative_prefill_override.reset(token)


def _cumulative_prefill_enabled(index: int) -> bool:
    override = _cumulative_prefill_override.get()[index]
    return override is None or override


@contextlib.contextmanager
def q4_pack8_dual_wmma_silu_prefill_session(enabled: bool) -> Iterator[None]:
    """Admit the model-qualified operation-complete pack8 owner for one request."""

    token = _q4_pack8_dual_wmma_silu_prefill_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _q4_pack8_dual_wmma_silu_prefill_enabled.reset(token)


@contextlib.contextmanager
def q8_t16_dual_wmma_prefill_session(enabled: bool) -> Iterator[None]:
    """Admit the model-qualified narrow Q8T16 pair for one request."""

    token = _q8_t16_dual_wmma_prefill_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _q8_t16_dual_wmma_prefill_enabled.reset(token)


@contextlib.contextmanager
def q4_t16_unequal_pair_prefill_session(enabled: bool) -> Iterator[None]:
    """Admit the model-qualified unequal Q4T16 bulk pair for one request."""

    token = _q4_t16_unequal_pair_prefill_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _q4_t16_unequal_pair_prefill_enabled.reset(token)


@contextlib.contextmanager
def t16_f16_rocblas_prefill_session(
    session: T16F16RocblasPrefillSession | None,
) -> Iterator[None]:
    """Expose bounded Q4/Q5/Q6 source-F16 planes for one owner-controlled pass."""

    token = _t16_f16_rocblas_prefill_session.set(session)
    try:
        yield
    finally:
        _t16_f16_rocblas_prefill_session.reset(token)


# The source-F16 pair operations are the only fused shapes that consume a
# request-local owner. They are named here so span segmentation can recognise
# them without re-deriving the pair plan.
_SOURCE_F16_PAIR_OPERATIONS = frozenset(
    {
        "t16_f16_rocblas_shared_activation",
        "t16_f16_rocblas_pair_only_second",
    }
)


@dataclass(frozen=True)
class SourceF16RowSpan:
    """One request's contiguous physical rows inside a packed prefill slab.

    ``rows`` is the physical row count the changed-arithmetic GEMM launches
    with; ``request_rows`` is the complete logical request length that filtered
    ``owner``. They differ whenever an outer scheduler feeds one request over
    several calls, and a span never inherits another request's rows or its
    pair-only interval.
    """

    row_start: int
    rows: int
    request_rows: int
    owner: T16F16RocblasPrefillSession | None

    def __post_init__(self) -> None:
        if int(self.row_start) < 0:
            raise ValueError("source-F16 span row_start must be non-negative")
        if int(self.rows) <= 0:
            raise ValueError("source-F16 span rows must be positive")
        if int(self.request_rows) <= 0:
            raise ValueError("source-F16 span request_rows must be positive")


@dataclass(frozen=True)
class SourceF16SlabSpans:
    """Slot-major request spans covering one packed prefill slab exactly."""

    slab_rows: int
    spans: tuple[SourceF16RowSpan, ...]

    def __post_init__(self) -> None:
        if int(self.slab_rows) <= 0:
            raise ValueError("source-F16 slab rows must be positive")
        if not self.spans:
            raise ValueError("source-F16 slab spans must not be empty")
        cursor = 0
        for span in self.spans:
            if int(span.row_start) != cursor:
                raise ValueError(
                    "source-F16 slab spans must tile the slab in row order"
                )
            cursor += int(span.rows)
        if cursor != int(self.slab_rows):
            raise ValueError(
                "source-F16 slab spans must cover every slab row exactly once"
            )


_source_f16_slab_spans: ContextVar[SourceF16SlabSpans | None] = ContextVar(
    "source_f16_slab_spans", default=None
)
# Probe list appended by the real source-F16 launch leaf. A span launch that
# does not reach it did not run the changed arithmetic, so it fails loudly
# instead of silently leaving an exact projection in place of an admitted one.
_source_f16_launch_probe: ContextVar[list[tuple[str, int, int, int]] | None] = (
    ContextVar("source_f16_launch_probe", default=None)
)


@contextlib.contextmanager
def source_f16_slab_spans_session(spans: SourceF16SlabSpans | None) -> Iterator[None]:
    """Bind one packed slab's request spans for the enclosing prompt layers."""

    token = _source_f16_slab_spans.set(spans)
    try:
        yield
    finally:
        _source_f16_slab_spans.reset(token)


def current_source_f16_slab_spans() -> SourceF16SlabSpans | None:
    """Return the spans bound for the current packed prompt projection."""

    return _source_f16_slab_spans.get()


def _source_f16_span_owner_admits(
    owner: T16F16RocblasPrefillSession | None,
    *,
    weight: GGUFDeviceWeight,
    backend: str | None,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """Whether this span's own launch would actually take source-F16.

    The verdict is the launch's own decision, not a quant/shape/row mirror: the
    parent dispatch is the same base resolution the launch starts from, and
    :func:`_source_f16_prefill_decision` applies the single source-F16
    admission rule to it. An unavailable or incompatible source-F16 variant
    therefore leaves the span on the ordinary exact route instead of admitting
    it and failing its launch probe. Nothing here reads the slab's aggregate
    rows.
    """

    if owner is None:
        return False
    # ``_source_f16_span_launch_supported`` already restricted this launch to
    # the BF16 activation/output pair the decision assumes.
    parent = resolve_gguf_linear_dispatch(
        weight,
        activation_dtype=GGUF_ACTIVATION_BF16,
        output_dtype=GGUF_OUTPUT_BF16,
        backend=_weight_backend(weight, backend=backend),
        rows=int(rows),
    )
    return (
        _source_f16_prefill_decision(
            session=owner,
            backend=parent.key.backend,
            quant=parent.key.quant,
            abi=parent.abi,
            variant=parent.key.variant,
            rows=int(rows),
            in_features=int(in_features),
            out_features=int(out_features),
        )
        is not None
    )


@contextlib.contextmanager
def f32_ordered_prefill_session(
    session: F32OrderedPrefillSession | None,
) -> Iterator[None]:
    """Expose one bounded exact-value raw-K plane during an owner row pass."""

    token = _f32_ordered_prefill_session.set(session)
    try:
        yield
    finally:
        _f32_ordered_prefill_session.reset(token)


@contextlib.contextmanager
def q5_raw_mmq_target_session(
    *,
    workspace_ptr: int = 0,
    workspace_nbytes: int = 0,
    library: ctypes.CDLL | None = None,
    quant_library: ctypes.CDLL | None = None,
    enabled: bool = True,
    source_layout: bool = False,
    planar_dp4a: bool = False,
    planar_library: ctypes.CDLL | None = None,
) -> Iterator[None]:
    """Expose bounded Q8_1 storage for the C8 recurrent-Q5 owner."""

    selected = None
    if enabled:
        if int(workspace_ptr) <= 0 or int(workspace_nbytes) <= 0:
            raise ValueError("Q5 raw MMQ target session requires a device workspace")
        if planar_dp4a and planar_library is None:
            raise ValueError(
                "Q5 planar dp4a target session requires the planar library"
            )
        selected = _Q5RawMMQTargetSession(
            workspace_ptr=int(workspace_ptr),
            workspace_nbytes=int(workspace_nbytes),
            library=library,
            quant_library=quant_library,
            source_layout=bool(source_layout),
            planar_dp4a=bool(planar_dp4a),
            planar_library=planar_library,
        )
    token = _q5_raw_mmq_target_session.set(selected)
    try:
        yield
    finally:
        _q5_raw_mmq_target_session.reset(token)


@contextlib.contextmanager
def q8_mmq_prefill_session(
    *,
    workspace_ptr: int,
    workspace_nbytes: int,
    risk_count_ptr: int = 0,
    risk_count_nbytes: int = 0,
    risk_indices_ptr: int = 0,
    risk_indices_nbytes: int = 0,
    policy: Q8MMQPrefillPolicy | None,
    library: ctypes.CDLL | None = None,
    prepacked_weights: Mapping[tuple[int, int, int], tuple[int, int]] | None = None,
) -> Iterator[None]:
    """Expose a bounded D4 workspace only while a plugin-selected prefill runs."""

    if policy is None:
        selected = None
    else:
        if int(workspace_ptr) <= 0 or int(workspace_nbytes) <= 0:
            raise ValueError("Q8 MMQ prefill requires a non-empty device workspace")
        if int(risk_count_ptr) <= 0 or int(risk_count_nbytes) < ctypes.sizeof(ctypes.c_int32):
            raise ValueError("Q8 MMQ prefill requires a bounded risk counter")
        if int(risk_indices_ptr) <= 0 or int(risk_indices_nbytes) <= 0:
            raise ValueError("Q8 MMQ prefill requires a bounded risk-index queue")
        selected = _Q8MMQPrefillSession(
            workspace_ptr=int(workspace_ptr),
            workspace_nbytes=int(workspace_nbytes),
            risk_count_ptr=int(risk_count_ptr),
            risk_count_nbytes=int(risk_count_nbytes),
            risk_indices_ptr=int(risk_indices_ptr),
            risk_indices_nbytes=int(risk_indices_nbytes),
            library=library,
            policy=policy,
            prepacked_weights=dict(prepacked_weights) if prepacked_weights else None,
        )
    token = _q8_mmq_prefill_session.set(selected)
    try:
        yield
    finally:
        _q8_mmq_prefill_session.reset(token)


# The Q8 MMQ variant selections are properties of the prefill that owns this
# workspace, not process-wide switches: the execution profile publishes the
# decisions to the runner, and the runner binds them around its own chunked
# prefill. One context carries all three because they are one selection over the
# same lane - the token64 leg only exists on the raw-vec4 parent, and the
# prepacked child only exists where a prepared sidecar is published. The scalar
# parent set is the unbound default.
@dataclass(frozen=True)
class Q8MMQLaneSelection:
    """Which Q8 MMQ variant siblings the enclosing prefill may select."""

    token64: bool = False
    raw_vector: bool = False
    vec4: bool = False


_PARENT_Q8_MMQ_LANE = Q8MMQLaneSelection()

_q8_mmq_lane_session: ContextVar[Q8MMQLaneSelection] = ContextVar(
    "gguf_q8_mmq_lane_session", default=_PARENT_Q8_MMQ_LANE,
)


@dataclass(frozen=True)
class _Q8MMQLaneOverride:
    """A diagnostic arm's per-field replacement; ``None`` keeps the request."""

    token64: bool | None = None
    raw_vector: bool | None = None
    vec4: bool | None = None

    def is_empty(self) -> bool:
        return (self.token64 is None and self.raw_vector is None
                and self.vec4 is None)

    def applied_to(self, lane: Q8MMQLaneSelection) -> Q8MMQLaneSelection:
        return Q8MMQLaneSelection(
            token64=lane.token64 if self.token64 is None else bool(self.token64),
            raw_vector=(
                lane.raw_vector if self.raw_vector is None
                else bool(self.raw_vector)),
            vec4=lane.vec4 if self.vec4 is None else bool(self.vec4),
        )

    def merged_with(self, inner: "_Q8MMQLaneOverride") -> "_Q8MMQLaneOverride":
        """This override with ``inner``'s named fields replacing it."""

        return _Q8MMQLaneOverride(
            token64=self.token64 if inner.token64 is None else inner.token64,
            raw_vector=(
                self.raw_vector if inner.raw_vector is None
                else inner.raw_vector),
            vec4=self.vec4 if inner.vec4 is None else inner.vec4,
        )


_q8_mmq_lane_control: ContextVar[_Q8MMQLaneOverride | None] = ContextVar(
    "gguf_q8_mmq_lane_control", default=None,
)


def q8_mmq_lane_selection() -> Q8MMQLaneSelection:
    """The lane this prefill may use, with any diagnostic override applied."""

    lane = _q8_mmq_lane_session.get()
    control = _q8_mmq_lane_control.get()
    return lane if control is None else control.applied_to(lane)


def q8_mmq_token64_enabled() -> bool:
    """Whether this prefill may remap the raw MMQ dense leg to token64."""

    return q8_mmq_lane_selection().token64


def q8_mmq_raw_vector_enabled() -> bool:
    """Whether this prefill may use the raw-vec4 MMQ sibling."""

    return q8_mmq_lane_selection().raw_vector


def q8_mmq_vec4_enabled() -> bool:
    """Whether this prefill may use the prepacked-vec4 MMQ sibling."""

    return q8_mmq_lane_selection().vec4


@contextlib.contextmanager
def q8_mmq_lane_session(
    *,
    token64: bool = False,
    raw_vector: bool = False,
    vec4: bool = False,
) -> Iterator[None]:
    """Bind the owning prefill's lane decisions for the enclosed launches.

    A nested scope replaces the enclosing one and restores it on exit, so an
    explicit ``False`` keeps the parent route inside an enabled prefill.
    """

    token = _q8_mmq_lane_session.set(Q8MMQLaneSelection(
        token64=bool(token64),
        raw_vector=bool(raw_vector),
        vec4=bool(vec4),
    ))
    try:
        yield
    finally:
        _q8_mmq_lane_session.reset(token)


@contextlib.contextmanager
def q8_mmq_lane_diagnostic(
    *,
    token64: bool | None = None,
    raw_vector: bool | None = None,
    vec4: bool | None = None,
) -> Iterator[None]:
    """Explicit scoped control for A/B harnesses; it outranks the lane decision.

    ``None`` leaves that field's request decision in force, and a nested scope
    keeps the fields it does not name.
    """

    override = _Q8MMQLaneOverride(
        token64=token64, raw_vector=raw_vector, vec4=vec4)
    if override.is_empty():
        yield
        return
    enclosing = _q8_mmq_lane_control.get()
    token = _q8_mmq_lane_control.set(
        override if enclosing is None else enclosing.merged_with(override))
    try:
        yield
    finally:
        _q8_mmq_lane_control.reset(token)


def resolve_q8_mmq_prefill_policy(
    quant: str,
    *,
    backend: str = "hip_gfx1100",
) -> Q8MMQPrefillPolicy | None:
    """Resolve the registered raw-Q8 policy; owner sessions select F32 planes.

    BF16-output MMQ keeps its guarded three-plane chain. The registered F32
    parent uses three planes; explicit session policy can select two.
    """

    register_gguf_q8_0_mmq_prefill_kernels()
    policy = resolve(
        backend=backend,
        layer="linear_prefill_policy",
        quant=str(quant),
        variant="raw_q8_mmq128",
        missing="none",
    )
    return policy


# Resolution uses the shared CPU-safe owner.
from hipengine.loading.qwen35_gguf_consumer_surface import (
    resolve_linear_consumer_contract,
    linear_variant_for_rows,
    linear_weight_pointers,
)

def _weight_backend(
    *weights: GGUFDeviceWeight,
    backend: str | None = None,
) -> str:
    """Return one explicit or resident-weight backend for a dispatch group."""

    resident_backends = {
        str(value)
        for weight in weights
        if (value := getattr(weight, "backend", None)) is not None
    }
    if len(resident_backends) > 1:
        raise ValueError(
            "GGUF fused dispatch requires weights from one backend; got "
            + ", ".join(sorted(resident_backends))
        )
    if backend is not None:
        if resident_backends and backend not in resident_backends:
            resident = next(iter(resident_backends))
            raise ValueError(
                f"GGUF dispatch backend {backend!r} does not match resident weight backend {resident!r}"
            )
        return backend
    if resident_backends:
        return next(iter(resident_backends))
    # Compatibility for lightweight dispatch fixtures that predate backend-tagged
    # resident weights. Production materialization always supplies the backend.
    return "hip_gfx1100"


def set_gemv_decode_enabled(enabled: bool | None) -> None:
    """Set the session-scoped opt-in for the GGUF pack8 GEMV decode family.

    Pass ``True`` / ``False`` to override env + per-call kwargs for this
    process. Pass ``None`` to clear the override and fall back to the env
    var (``HIPENGINE_GGUF_GEMV_DECODE``). Intended to be called once by a
    runner that drives ``Qwen35GGUFResidentSession.use_gemv_decode`` from
    its public API. The kwarg path remains available for ad-hoc bisects.
    """

    global _gemv_decode_session_enabled
    _gemv_decode_session_enabled = None if enabled is None else bool(enabled)


@contextlib.contextmanager
def gemv_decode_session(enabled: bool | None) -> Iterator[None]:
    """Context manager wrapper around :func:`set_gemv_decode_enabled`."""

    previous = _gemv_decode_session_enabled
    set_gemv_decode_enabled(enabled)
    try:
        yield
    finally:
        set_gemv_decode_enabled(previous)


@contextlib.contextmanager
def native_batch_decode_session(enabled: bool = True) -> Iterator[None]:
    """Select exact small-row native projection families for c=2/4/8."""

    global _native_batch_decode_session_enabled
    previous = _native_batch_decode_session_enabled
    _native_batch_decode_session_enabled = bool(enabled)
    try:
        yield
    finally:
        _native_batch_decode_session_enabled = previous


def gguf_native_batch_decode_enabled() -> bool:
    """Return whether the current execution context owns native batch decode."""

    return _native_batch_decode_session_enabled


@contextlib.contextmanager
def long_verifier_scalar_pair_grid_session(layer_type: str | None) -> Iterator[None]:
    """Allow backend-declared scalar pair grids in this verifier FFN."""
    token = _long_verifier_scalar_pair_grid_scope.set(layer_type)
    try:
        yield
    finally:
        _long_verifier_scalar_pair_grid_scope.reset(token)


def moe_verifier_decode_order() -> bool:
    """Whether this verifier block must follow decode's reduction order."""
    return _q8_t16_verifier_decode.get()


@contextlib.contextmanager
def q8_t16_verifier_decode_session(enabled: bool) -> Iterator[None]:
    """Keep projections, attention and experts on decode reductions for one block."""
    token = _q8_t16_verifier_decode.set(enabled)
    try:
        yield
    finally:
        _q8_t16_verifier_decode.reset(token)


@contextlib.contextmanager
def target_verifier_rowtile_session(enabled: bool = True) -> Iterator[None]:
    """Allow backend-admitted T16 rowtiles inside a packed target verifier.

    This scope is intentionally narrower than :func:`native_batch_decode_session`:
    the backend capability names the eligible quant plugins, and every unrelated
    projection keeps its verifier owner.
    """

    token = _target_verifier_rowtile_session_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _target_verifier_rowtile_session_enabled.reset(token)


@contextlib.contextmanager
def target_verifier_production_q4_rowtile_session(
    enabled: bool = True,
) -> Iterator[None]:
    """Enable a production-numerics Q4 verifier candidate in one context."""

    token = _target_verifier_production_q4_rowtile_session_enabled.set(
        bool(enabled)
    )
    try:
        yield
    finally:
        _target_verifier_production_q4_rowtile_session_enabled.reset(token)


def _env_gemv_decode_enabled() -> bool:
    raw = os.environ.get(_GEMV_DECODE_ENV, "")
    if not raw:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def gguf_gemv_decode_enabled(use_gemv_decode: bool | None = None) -> bool:
    """Return the resolved GGUF pack8 GEMV decode opt-in state.

    Precedence (highest first): explicit kwarg, session toggle, env var.
    Mirrors :func:`gguf_wmma_prefill_enabled` for the decode-side rewrite.
    """

    return _resolve_use_gemv_decode(use_gemv_decode)


def _resolve_use_gemv_decode(kwarg: bool | None) -> bool:
    if kwarg is not None:
        return bool(kwarg)
    if _gemv_decode_session_enabled is not None:
        return _gemv_decode_session_enabled
    return _env_gemv_decode_enabled()


def _resolve_q8_t16_threads(threads: int = 0) -> int:
    """Resolve an explicit Q8_0 T16 launch width; zero keeps backend policy."""

    value = int(threads)
    if value == 0:
        return 0
    if value not in _Q8_T16_ALLOWED_THREADS:
        raise ValueError("Q8 T16 threads must be one of 64 or 128")
    return value


def _q8_t16_threads_override_active(threads: int = 0) -> bool:
    return int(threads) != 0


def _resolve_q8_t16_dual_split_threads(
    backend: str, rows: int, in_features: int,
    out_features_a: int, out_features_b: int, threads: int,
) -> int:
    override = _resolve_q8_t16_threads(threads)
    if override:
        return override
    policy = backend_package_capability(
        backend, "GGUF_Q8_T16_DUAL_SPLIT_THREADS_BY_SHAPE", {}
    )
    value = int(policy.get(
        (int(rows), int(in_features), int(out_features_a), int(out_features_b)), 0
    ))
    if value not in {0, 64, 128, 256, 512, 1024}:
        raise ValueError("invalid Q8 T16 dual-split thread policy")
    return value


def set_q8_t16_pair_rowtile_min_rows(min_rows: int | None) -> None:
    """Set the owner-scoped minimum width for exact Q8T16 pair rowtiling."""

    if min_rows is not None and int(min_rows) < 0:
        raise ValueError("Q8T16 pair rowtile minimum rows must be non-negative")
    _q8_t16_pair_rowtile_min_rows_session.set(None if min_rows is None else int(min_rows))


@contextlib.contextmanager
def q8_t16_pair_rowtile_min_rows_session(min_rows: int | None) -> Iterator[None]:
    """Temporarily apply a backend-certified Q8T16 pair-rowtile width floor."""

    if min_rows is not None and int(min_rows) < 0:
        raise ValueError("Q8T16 pair rowtile minimum rows must be non-negative")
    token = _q8_t16_pair_rowtile_min_rows_session.set(
        None if min_rows is None else int(min_rows)
    )
    try:
        yield
    finally:
        _q8_t16_pair_rowtile_min_rows_session.reset(token)


def set_q8_t16_rowtile_all_enabled(enabled: bool | None) -> None:
    """Set the packed-AR scoped Q8T16 row-amortized decode policy."""

    _q8_t16_rowtile_all_session_enabled.set(None if enabled is None else bool(enabled))


@contextlib.contextmanager
def q8_t16_rowtile_all_session(enabled: bool | None) -> Iterator[None]:
    """Temporarily select Q8T16 row amortization for one execution owner."""

    token = _q8_t16_rowtile_all_session_enabled.set(
        None if enabled is None else bool(enabled)
    )
    try:
        yield
    finally:
        _q8_t16_rowtile_all_session_enabled.reset(token)


def _resolve_use_q8_t16_all_rowtile() -> bool:
    raw = os.environ.get(_Q8_T16_ROWTILE_ALL_ENV, "")
    if raw:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    local = _q8_t16_rowtile_all_session_enabled.get()
    if local is not None:
        return local
    return False


def _resolve_use_q8_t16_pair_rowtile(
    *, rows: int, rowtile_all: bool | None = None
) -> bool:
    if _q8_t16_verifier_decode.get() and not production_or_unprofiled_enabled():
        return False
    raw = os.environ.get(_Q8_T16_PAIR_ROWTILE_ENV, "")
    if raw:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if _q8_t16_verifier_decode.get():
        return True
    min_rows = _q8_t16_pair_rowtile_min_rows_session.get()
    if min_rows is not None and min_rows > 0 and rows >= min_rows:
        return True
    if rowtile_all is not None:
        return bool(rowtile_all)
    return _resolve_use_q8_t16_all_rowtile()


def _resolve_use_q8_t16_pair_col8(*, rows: int) -> bool:
    raw = os.environ.get(_Q8_T16_PAIR_COL8_ENV, "")
    if raw:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    min_rows = _q8_t16_pair_rowtile_min_rows_session.get()
    return min_rows is not None and min_rows > 0 and rows >= min_rows


def _use_q8_t16_all_rowtile(
    *,
    rows: int,
    in_features: int,
    out_features: int | None = None,
    threads: int = 0,
    rowtile_all: bool | None = None,
) -> bool:
    if rows <= 1 or _q8_t16_threads_override_active(threads):
        return False
    if in_features == _Q8_T16_QWEN35_ATTN_IN:
        if _q8_t16_verifier_decode.get():
            # Strict uses the same decode arithmetic, but one row at a time.
            return production_or_unprofiled_enabled()
        if rowtile_all is not None:
            return bool(rowtile_all)
        return _resolve_use_q8_t16_all_rowtile()
    return False


def _q8_t16_shape_rowtile_variant(
    backend: str, *, rows: int, in_features: int, out_features: int, threads: int,
) -> str | None:
    if rows <= 1 or _q8_t16_threads_override_active(threads):
        return None
    policies = backend_package_capability(
        backend, "GGUF_Q8_T16_SINGLE_ROWTILE_VARIANTS_BY_SHAPE", {},
    )
    return policies.get((in_features, out_features))


def _q8_t16_verifier_rowtile8_key(
    backend: str, rows: int, in_features: int, outputs: tuple[int, ...],
) -> KernelKey | None:
    """Select an exact full-tile projection only for an admitted verifier."""
    if rows != 8 or not _q8_t16_verifier_decode.get():
        return None
    variants = backend_package_capability(backend, "GGUF_Q8_T16_VERIFY_ROWTILE8", {})
    variant = variants.get((in_features, *outputs))
    if variant is None:
        return None
    key = KernelKey(backend, "linear", _Q8_T16_TILES_QUANT, variant)
    return key if is_registered(key) else None


def _use_q8_t16_pair_rowtile(
    *,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    threads: int = 0,
    rowtile_all: bool | None = None,
) -> bool:
    return (
        rows > 1
        and in_features == _Q8_T16_QWEN35_ATTN_IN
        and out_features_a == _Q8_T16_QWEN35_ATTN_QKV_OUT
        and out_features_b == _Q8_T16_QWEN35_ATTN_GATE_OUT
        and not _q8_t16_threads_override_active(threads)
        and _resolve_use_q8_t16_pair_rowtile(
            rows=rows, rowtile_all=rowtile_all
        )
    )


def set_wmma_prefill_enabled(enabled: bool | None) -> None:
    """Set the session-scoped opt-in for the GGUF WMMA prefill family.

    Pass ``True`` / ``False`` to override env + per-call kwargs for this
    process. Pass ``None`` to clear the override and fall back to the env
    var (``HIPENGINE_GGUF_WMMA_PREFILL``). Intended to be called once by a
    runner that drives ``PrefillConfig.use_wmma_prefill`` from its public
    API. The kwarg path remains available for ad-hoc bisects.
    """

    global _wmma_prefill_session_enabled
    _wmma_prefill_session_enabled = None if enabled is None else bool(enabled)


@contextlib.contextmanager
def wmma_prefill_session(enabled: bool | None) -> Iterator[None]:
    """Override WMMA enablement in the current execution context."""

    token = _wmma_prefill_execution_enabled.set(
        None if enabled is None else bool(enabled)
    )
    try:
        yield
    finally:
        _wmma_prefill_execution_enabled.reset(token)


@contextlib.contextmanager
def pack8_gemv_exact_threads_session(enabled: bool = True) -> Iterator[None]:
    """Keep the pack8 GEMV launcher's parent block size for this scope.

    A caller that promises bit-equality with one-row forwards (Gemma 4's
    ``verify_dense_exact``) enters this scope around its verify block so the
    narrow-projection thread lever cannot reassociate one side of the
    comparison. The lever is a launcher parameter rather than a registered
    variant, so this scope is how a strict caller opts out of it; see
    ``docs/REFACTOR.md``.
    """

    token = _pack8_gemv_exact_threads.set(bool(enabled))
    try:
        yield
    finally:
        _pack8_gemv_exact_threads.reset(token)


@contextlib.contextmanager
def wmma_prefill_weight_filter_session(
    selector: Callable[[GGUFDeviceWeight], bool] | None,
) -> Iterator[None]:
    """Restrict an enabled WMMA session through a plugin-owned weight filter."""

    token = _wmma_prefill_weight_filter.set(selector)
    try:
        yield
    finally:
        _wmma_prefill_weight_filter.reset(token)


_ENV_FLAG_CACHE: dict[tuple[str, str], bool] = {}


def _env_flag_enabled(name: str, default: str = "") -> bool:
    """Resolve a boolean environment flag, memoized on the raw string.

    ``launch_gguf_linear`` resolves several flags once per dense launch - 545
    times in one `code-p4096` decode step, measured by the canonical bench's
    ``--host-profile`` - and each resolution allocated two strings through
    ``.strip().lower()``. The memo is keyed on the raw value the caller read, so
    it is exact and a changed variable selects a different key rather than a
    stale entry.
    """

    raw = os.environ.get(name, default)
    key = (name, raw)
    cached = _ENV_FLAG_CACHE.get(key)
    if cached is not None:
        return cached
    enabled = bool(raw) and raw.strip().lower() in {"1", "true", "yes", "on"}
    _ENV_FLAG_CACHE[key] = enabled
    return enabled


def _env_wmma_prefill_enabled() -> bool:
    return _env_flag_enabled(_WMMA_PREFILL_ENV)


def gguf_wmma_prefill_enabled(use_wmma_prefill: bool | None = None) -> bool:
    """Return the resolved GGUF WMMA prefill opt-in state.

    This exposes the same precedence used by :func:`launch_gguf_linear` so
    higher-level runners can route composite GGUF prefill paths without
    duplicating env-var or session-toggle checks.
    """

    return _resolve_use_wmma_prefill(use_wmma_prefill)


def _resolve_use_wmma_prefill(kwarg: bool | None) -> bool:
    """Combine explicit kwargs, execution scope, legacy toggle and environment.

    An explicit ``None`` execution scope bypasses the legacy toggle and uses
    the environment, matching the former context manager's reset behavior.
    """

    if kwarg is not None:
        return bool(kwarg)
    local = _wmma_prefill_execution_enabled.get()
    if local is not _WMMA_PREFILL_SESSION_UNSET:
        return _env_wmma_prefill_enabled() if local is None else bool(local)
    if _wmma_prefill_session_enabled is not None:
        return _wmma_prefill_session_enabled
    return _env_wmma_prefill_enabled()


def set_q4k_rowtile_enabled(enabled: bool | None) -> None:
    """Set the scoped comparison control for exact small-B row-tile GEMVs.

    Pass ``False`` to force the legacy per-row prefill alias for comparison;
    ``None`` clears the override and restores the production default, ON.
    """

    _q4k_rowtile_session_enabled.set(None if enabled is None else bool(enabled))


@contextlib.contextmanager
def q4k_rowtile_session(enabled: bool | None) -> Iterator[None]:
    """Temporarily select the rowtile comparison for this execution context."""

    token = _q4k_rowtile_session_enabled.set(
        None if enabled is None else bool(enabled),
    )
    try:
        yield
    finally:
        _q4k_rowtile_session_enabled.reset(token)


def _resolve_use_q4k_rowtile(kwarg: bool | None) -> bool:
    if kwarg is not None:
        return bool(kwarg)
    local = _q4k_rowtile_session_enabled.get()
    return True if local is None else local


def raw_k_prefill_rowbatch() -> int:
    """Return the execution owner's exact raw-Q5/Q6 prefill row slab."""

    value = _raw_k_prefill_rowbatch.get()
    return 0 if value is None else int(value)


@contextlib.contextmanager
def raw_k_prefill_rowbatch_session(row_batch: int) -> Iterator[None]:
    """Temporarily select fixed row reuse for one bulk-prefill execution owner."""

    selected = int(row_batch)
    if selected not in _RAW_K_PREFILL_ROWBATCHES:
        raise ValueError(
            "raw-K prefill row batch must be one of 0, 4, 8, 16, or 32"
        )
    token = _raw_k_prefill_rowbatch.set(selected)
    try:
        yield
    finally:
        _raw_k_prefill_rowbatch.reset(token)


def raw_k_prefill_variant() -> str:
    """Return the execution owner's exact raw-Q5/Q6 prefill geometry."""

    value = _raw_k_prefill_variant.get()
    return "rowbatch" if value is None else str(value)


@contextlib.contextmanager
def raw_k_prefill_variant_session(variant: str) -> Iterator[None]:
    """Temporarily select output tiling or the explicit rowbatch rollback."""

    selected = str(variant).strip().lower()
    if selected not in _RAW_K_PREFILL_VARIANTS:
        raise ValueError(
            "raw-K prefill variant must be rowbatch or a supported coltile geometry"
        )
    token = _raw_k_prefill_variant.set(selected)
    try:
        yield
    finally:
        _raw_k_prefill_variant.reset(token)


def _backend_prefill_shape_is_qualified(
    backend: str,
    capability: str,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """Admit a backend optimization only for its measured shape contracts."""

    shapes = backend_package_capability(backend, capability, frozenset())
    return (int(rows), int(in_features), int(out_features)) in shapes


def _backend_prefill_shape_range_is_qualified(
    backend: str,
    capability: str,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """Admit a shape from an (in_features, out_features) -> min_rows table."""

    floors = backend_package_capability(backend, capability, {})
    minimum = floors.get((int(in_features), int(out_features)))
    return minimum is not None and int(rows) >= int(minimum)


def _dense_bf16_wmma_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    enabled: bool,
) -> GGUFLinearDispatch:
    """Prefer the D08-X2-K5 LDS-staged WMMA dense-BF16 bulk consumer."""

    if (
        not enabled
        or rows < 16
        or in_features <= 0
        or in_features % 32
        or out_features <= 0
        or out_features % 128
        or dispatch.abi != "dense_bf16"
        or dispatch.key.variant != "prefill_out"
        or dispatch.key.layer != "dense_gemv"
    ):
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        "prefill_wmma_out",
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


_dense_f16_gemm_variants: ContextVar[tuple[tuple[str, str], ...]] = ContextVar(
    "dense_f16_gemm_variants", default=(),
)


@contextlib.contextmanager
def dense_f16_gemm_session(variants: tuple[tuple[str, str], ...]):
    """Bind dense projection variants from the owning runner's manifest."""
    token = _dense_f16_gemm_variants.set(variants)
    try:
        yield
    finally:
        _dense_f16_gemm_variants.reset(token)

_dense_small_n_session_enabled: ContextVar[bool | None] = ContextVar(
    "dense_small_n_session_enabled", default=None,
)


@contextlib.contextmanager
def dense_small_n_session(enabled: bool | None):
    """Bind the owning profile's small-N BF16 WMMA admission decision."""
    token = _dense_small_n_session_enabled.set(enabled)
    try:
        yield
    finally:
        _dense_small_n_session_enabled.reset(token)

_dense_unpack_workspace: ContextVar[tuple[int, int] | None] = ContextVar(
    "dense_unpack_workspace", default=None,
)


@contextlib.contextmanager
def dense_unpack_session(ptr: int, nbytes: int):
    """Lend storage for one FP16 weight; zero bytes keep the per-row kernels.

    Launches on one stream may share it: each unpacks its weight and multiplies
    before the next launch overwrites the storage.
    """

    token = _dense_unpack_workspace.set((int(ptr), int(nbytes)) if ptr and nbytes else None)
    try:
        yield
    finally:
        _dense_unpack_workspace.reset(token)


def _dense_unpack_kernel(key: KernelKey, *, rows: int, in_features: int, out_features: int):
    """The unpacking kernel for a projection that would otherwise run row by row."""

    workspace = _dense_unpack_workspace.get()
    if (workspace is None or key.layer != "linear" or key.variant != "prefill_f32_f32_out"
            or rows < 2 or rows * out_features < DENSE_UNPACK_MIN_OUTPUTS
            or not dense_unpack_supported(in_features, out_features, workspace[1])):
        return None
    unpack = replace(key, variant=DENSE_UNPACK_VARIANT)
    if not is_registered(unpack):
        return None
    return resolve(backend=unpack.backend, layer=unpack.layer, quant=unpack.quant,
                   variant=unpack.variant), workspace


_DENSE_F16_GEMM_MIN_ROWS = 64
# A 4-column matrix stays on the scalar GEMV: its cost is the activation
# read, which the F32-input tile does not reduce (4096 rows, K=10240: 1.95 ms
# against 0.72). At 48 columns the staged tile measures 0.41 ms against 1.9
# for the scalar GEMV at 4096 rows and 0.11 against 0.24 at 513.
_DENSE_F16_GEMM_MIN_OUT_FEATURES = 16
_DENSE_F16_GEMM_VARIANT = "f16_wmma_f32_hidden_f32_out"


def _dense_f16_gemm_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int | None = None,
) -> GGUFLinearDispatch:
    """Route FP32 projections over dense weights per the owning manifest."""
    if (dispatch.abi != "dense_bf16" or dispatch.key.layer != "dense_gemv"
            or dispatch.key.variant != "f32_hidden_f32_out"):
        return dispatch
    variants = dict(_dense_f16_gemm_variants.get())
    variant = variants.get(dispatch.key.quant)
    if (variant == DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT
            and threads in (None, 0, 256)
            and dense_bf16_k2048_rowtile8_admissible(rows, in_features, out_features)):
        scope = "bf16_wide" if out_features >= 2048 else "bf16_indexer"
        variant = variants.get(scope, variant)
    if variant in (DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT, DENSE_BF16_K2048_ROWTILE8_VARIANT):
        if threads not in (None, 0, 256) or not dense_bf16_k2048_rowtile8_admissible(rows, in_features, out_features):
            return dispatch
        if variant == DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT and not is_registered(
            KernelKey(dispatch.key.backend, dispatch.key.layer, dispatch.key.quant, variant)
        ):
            variant = DENSE_BF16_K2048_ROWTILE8_VARIANT
    elif variant == _DENSE_F16_GEMM_VARIANT:
        if (rows < _DENSE_F16_GEMM_MIN_ROWS or out_features < _DENSE_F16_GEMM_MIN_OUT_FEATURES
                or in_features <= 0 or in_features % 32):
            return dispatch
    else:
        return dispatch
    key = KernelKey(dispatch.key.backend, dispatch.key.layer, dispatch.key.quant, variant)
    if variant == _DENSE_F16_GEMM_VARIANT and not is_registered(key):
        _ensure_linear_kernel_registered(key)
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _dense_small_n_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int | None = None,
) -> GGUFLinearDispatch:
    """Route 2-8 row BF16 projections through the small-N WMMA tile.

    Measured on gfx1151, the 8-warp K-split tile wins on output tiles of at
    least 128 columns once rows reach three, and on 256+ columns at two rows
    for K <= 4096 (plus 512-column tiles at any K). Smaller 32-column
    projections and the 2-row 128-column tile stay on the scalar GEMV.

    FP32 rows can be more, eight per launch, until the tile for bulk rows is
    faster. For 24 rows of 2,048 and 8,192 columns that takes 466 us, one row
    at a time 1,403 and the bulk tile 729.
    """

    small_n_enabled = _dense_small_n_session_enabled.get()
    if small_n_enabled is None:
        small_n_enabled = production_or_unprofiled_enabled()
    if (
        not small_n_enabled
        or dispatch.abi != "dense_bf16"
        or dispatch.key.layer != "dense_gemv"
        or dispatch.key.quant != "bf16"
    ):
        return dispatch
    from hipengine.kernels.hip_gfx1100.linear.dense_small_n import (
        SMALL_N_VARIANT_BF16_BF16,
        SMALL_N_VARIANT_BF16_F32,
        SMALL_N_VARIANT_F32_BF16W_F32,
        small_n_eligible,
    )

    variant = {
        "out": SMALL_N_VARIANT_BF16_BF16,
        "f32_out": SMALL_N_VARIANT_BF16_F32,
        "f32_hidden_f32_out": SMALL_N_VARIANT_F32_BF16W_F32,
    }.get(dispatch.key.variant)
    if rows > 8 and (variant != SMALL_N_VARIANT_F32_BF16W_F32 or rows >= _DENSE_F16_GEMM_MIN_ROWS
                     or out_features < 512):
        return dispatch
    if variant is None or not small_n_eligible(
        rows=min(rows, 8),
        in_features=in_features,
        out_features=out_features,
        threads=threads,
    ):
        return dispatch
    if rows < 3:
        if out_features < 256 or (in_features > 4096 and out_features < 512):
            return dispatch
    elif out_features < 128:
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _dense_bf16_rowtile_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    enabled: bool,
    native_batch: bool,
) -> GGUFLinearDispatch:
    """Select exact dense-BF16 native-c1 or small-row arithmetic reuse."""

    if not enabled or dispatch.abi != "dense_bf16":
        return dispatch
    if rows == 1:
        if (
            not native_batch
            or in_features > _DENSE_BF16_VIRTUAL256_MAX_IN_FEATURES
            or dispatch.key.variant != "out"
        ):
            return dispatch
        variant = "virtual256_out"
    elif (
        _DENSE_BF16_ROWTILE_MIN_ROWS <= rows <= _DENSE_BF16_ROWTILE_MAX_ROWS
        and dispatch.key.variant == "prefill_out"
    ):
        if (
            native_batch
            and in_features == _DENSE_BF16_VIRTUAL256_ROWTILE_IN_FEATURES
            and out_features == _DENSE_BF16_VIRTUAL256_ROWTILE_OUT_FEATURES
        ):
            candidate_key = KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                "virtual256_rowtile_out",
            )
            if is_registered(candidate_key):
                return GGUFLinearDispatch(candidate_key, dispatch.abi)
        variant = "rowtile_out"
    else:
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _pack8_exact_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    enabled: bool,
    shape: tuple[int, int] | None = None,
) -> GGUFLinearDispatch:
    """Select exact resident-pack8 row reuse for populated prefill chunks."""

    if (
        not enabled
        or dispatch.abi != "pack8"
        or dispatch.key.variant != "pack8_prefill_bf16_bf16_out"
    ):
        return dispatch
    if rows < _PACK8_EXACT_PREFILL_MIN_ROWS:
        # Pair planning keeps the existing cutoff; only singleton launches
        # can opt into shorter chunks based on their projection dimensions.
        if shape is None:
            return dispatch
        cutoffs = backend_package_capability(
            dispatch.key.backend, "GGUF_PACK8_EXACT_PREFILL_MIN_ROWS_BY_SHAPE", {}
        )
        if rows < cutoffs.get(shape, _PACK8_EXACT_PREFILL_MIN_ROWS):
            return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        "pack8_exact_prefill_tile8x8_bf16_bf16_out",
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _pack8_rowtile_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    use_rowtile: bool,
    native_batch: bool,
) -> GGUFLinearDispatch:
    """Select exact resident-pack8 weight reuse for native B1-B3 rows."""

    if (
        not use_rowtile
        or not native_batch
        or rows < _PACK8_ROWTILE_MIN_ROWS
        or rows > _PACK8_ROWTILE_MAX_ROWS
        or dispatch.abi != "pack8"
        or dispatch.key.quant != "gguf_q4_k"
        or dispatch.key.variant != "pack8_prefill_bf16_bf16_out"
    ):
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        "pack8_rowtile_bf16_bf16_out",
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _pack8_dual_rowtile_silu_dispatch(
    dispatch_a: GGUFLinearDispatch,
    dispatch_b: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    use_rowtile: bool,
    native_batch: bool,
) -> KernelKey | None:
    """Resolve the exact dense-FFN pair fusion or fail closed."""

    if (
        in_features != _PACK8_DUAL_ROWTILE_SILU_IN_FEATURES
        or out_features != _PACK8_DUAL_ROWTILE_SILU_OUT_FEATURES
    ):
        return None
    rowtile_a = _pack8_rowtile_dispatch(
        dispatch_a,
        rows=rows,
        use_rowtile=use_rowtile,
        native_batch=native_batch,
    )
    rowtile_b = _pack8_rowtile_dispatch(
        dispatch_b,
        rows=rows,
        use_rowtile=use_rowtile,
        native_batch=native_batch,
    )
    expected = KernelKey(
        dispatch_a.key.backend,
        "linear",
        "gguf_q4_k",
        "pack8_rowtile_bf16_bf16_out",
    )
    if (
        rowtile_a.abi != "pack8"
        or rowtile_b.abi != "pack8"
        or rowtile_a.key != expected
        or rowtile_b.key != expected
    ):
        return None
    candidate = KernelKey(
        dispatch_a.key.backend,
        "linear_pair_silu",
        "gguf_q4_k",
        "pack8_dual_rowtile_bf16_bf16_out",
    )
    return candidate if is_registered(candidate) else None


def _pack8_dual_wmma_silu_dispatch(
    dispatch_a: GGUFLinearDispatch,
    dispatch_b: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    use_wmma: bool,
) -> KernelKey | None:
    """Resolve the shape-qualified operation-complete pack8 bulk FFN owner."""

    expected = KernelKey(
        dispatch_a.key.backend,
        "linear",
        "gguf_q4_k",
        "pack8_prefill_bf16_bf16_out",
    )
    if (
        not use_wmma
        or not _q4_pack8_dual_wmma_silu_prefill_enabled.get()
        or not _cumulative_prefill_enabled(4)
        or dispatch_a.abi != "pack8"
        or dispatch_b.abi != "pack8"
        or dispatch_a.key != expected
        or dispatch_b.key != expected
        or not backend_package_capability(
            dispatch_a.key.backend,
            "GGUF_Q4_PACK8_DUAL_WMMA_SILU_PREFILL",
            False,
        )
        or not _backend_prefill_shape_is_qualified(
            dispatch_a.key.backend,
            "GGUF_Q4_PACK8_DUAL_WMMA_SILU_PREFILL_SHAPES",
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
    ):
        return None
    candidate = KernelKey(
        dispatch_a.key.backend,
        "linear_pair_silu",
        "gguf_q4_k",
        "pack8_dual_wmma_prefill_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(candidate)
    return candidate if is_registered(candidate) else None


def _q4_t16_dual_silu_retile_enabled() -> bool:
    """Select bounded retiles; diagnostic parent comparisons may replace this hook."""

    return True


def _q4_t16_physical_dual_silu_variant(
    backend: str,
    rows: int,
    *,
    layer_id: int | None = None,
    r28_enabled: bool | None = None,
) -> str | None:
    """Return a backend-qualified physical fused-FFN retile, if enabled.

    ``r28_enabled`` is the owner-bound R28 decision for this launch. ``None``
    keeps the unbound/direct environment and its shared policy cache.
    """

    if not q4_t16_physical_extra_rowtiles_enabled():
        return None
    for capability in (
        "GGUF_SPECDEC2_Q4_DUAL_SILU_ROWTILE_POLICY",
        "GGUF_SPECDEC2_Q4_DUAL_SILU_PRODUCTION_R28_POLICY",
    ):
        policy = backend_package_capability(backend, capability, {})
        if not isinstance(policy, Mapping):
            continue
        rows_to_variant = policy.get("rows_to_variant", {})
        if not isinstance(rows_to_variant, Mapping):
            continue
        variant = rows_to_variant.get(int(rows))
        if not isinstance(variant, str) or not variant:
            continue
        strict_layer_modulus = policy.get("strict_layer_modulus")
        if strict_layer_modulus is not None:
            modulus = int(strict_layer_modulus)
            remainder = int(policy.get("strict_layer_remainder", 0))
            if modulus <= 0 or remainder < 0 or remainder >= modulus:
                raise ValueError(
                    f"{capability} has an invalid strict-layer schedule"
                )
            if layer_id is None or int(layer_id) % modulus == remainder:
                continue
        enabled_env = policy.get("enabled_env")
        enabled_default = bool(policy.get("enabled_default", False))
        if (
            capability == "GGUF_SPECDEC2_Q4_DUAL_SILU_PRODUCTION_R28_POLICY"
            and r28_enabled is not None
        ):
            # A bound owner never reads or populates the shared ambient cache.
            if bool(r28_enabled):
                return variant
            continue
        if enabled_env is None:
            if enabled_default:
                return variant
            continue
        if not isinstance(enabled_env, str) or not enabled_env:
            continue
        cache_key = (enabled_env, enabled_default)
        enabled = _rowtile_variant_policy_env_cache.get(cache_key)
        if enabled is None:
            raw = os.environ.get(
                enabled_env,
                "1" if enabled_default else "0",
            ).strip().lower()
            if raw in {"1", "true", "yes", "on"}:
                enabled = True
            elif raw in {"0", "false", "no", "off"}:
                enabled = False
            else:
                raise ValueError(f"{enabled_env} must be a boolean value")
            _rowtile_variant_policy_env_cache[cache_key] = enabled
        if enabled:
            return variant
    return None


def _iq4_xs_admitted_prefill_variant(backend: str) -> str | None:
    """Return the admitted IQ4_XS prefill owner variant for the backend.

    Declared by the backend package as an explicit contract
    (GGUF_IQ4_XS_ADMITTED_PREFILL_PAIR_VARIANT), not derived from the
    live policy: reading the live policy would let a pinned policy (an
    admission-gate incumbent arm) move both sides of the comparison and
    re-engage the dual in an arm that declares one-wave singles.
    """

    variant = backend_package_capability(
        backend, "GGUF_IQ4_XS_ADMITTED_PREFILL_PAIR_VARIANT", None)
    return variant if isinstance(variant, str) else None


def _q4_t16_grouped_pair_rows6_variant(
    backend: str,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> str | None:
    """Return the backend-qualified grouped physical-pair sibling."""

    if int(rows) < 12 or int(rows) % 6:
        return None
    policy = backend_package_capability(
        backend,
        "GGUF_Q4_T16_GROUPED_PAIR_ROWS6_POLICY",
        {},
    )
    if not isinstance(policy, Mapping):
        return None
    shapes = policy.get("shapes", ())
    try:
        if (int(in_features), int(out_features)) not in shapes:
            return None
    except TypeError:
        return None
    variant = policy.get("variant")
    if not isinstance(variant, str) or not variant:
        return None
    if not bool(policy.get("enabled_default", False)):
        return None
    key = KernelKey(backend, "linear", "gguf_q4_k_t16_v1", variant)
    _ensure_linear_kernel_registered(key)
    return variant if is_registered(key) else None


def _q4_t16_dual_wmma_silu_dispatch(
    dispatch_a: GGUFLinearDispatch,
    dispatch_b: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    layer_id: int | None = None,
    expanded_metadata: bool = False,
    r28_enabled: bool | None = None,
) -> KernelKey | None:
    """Resolve the operation-complete dense Q4T16 bulk FFN owner."""

    physical_variant = None
    if (
        not expanded_metadata
        and dispatch_a.key.quant == dispatch_b.key.quant
        == "gguf_q4_k_t16_v1"
        and physical_exact_rowtiles_enabled()
    ):
        physical_variant = _q4_t16_physical_dual_silu_variant(
            dispatch_a.key.backend,
            rows,
            layer_id=layer_id,
            r28_enabled=r28_enabled,
        )
    min_rows = (
        _Q4_T16_DUAL_WMMA_SILU_MIN_ROWS
        if _bulk_prefill_ffn_enabled.get()
        else _Q4_T16_VERIFY_DUAL_WMMA_SILU_MIN_ROWS
    )
    if (
        (rows < min_rows and physical_variant is None)
        or in_features != _PACK8_DUAL_ROWTILE_SILU_IN_FEATURES
        or out_features != _PACK8_DUAL_ROWTILE_SILU_OUT_FEATURES
        or dispatch_a.abi != "t16"
        or dispatch_b.abi != "t16"
        or dispatch_a.key.quant not in _Q4_T16_DENSE_QUANTS
        or dispatch_a.key.quant != dispatch_b.key.quant
        or (expanded_metadata and dispatch_a.key.quant != "gguf_q4_k_qmicro_t16_v1")
    ):
        return None
    parent_variant = (
        "dense_dual_wmma_prefill_expanded_meta_bf16_bf16_out"
        if expanded_metadata
        else "dense_dual_wmma_prefill_bf16_bf16_out"
    )
    variants = []
    if (
        not expanded_metadata
        and dispatch_a.key.quant == "gguf_q4_k_t16_v1"
        and _q4_t16_dual_silu_retile_enabled()
    ):
        if physical_variant is None:
            physical_variant = _q4_t16_physical_dual_silu_variant(
                dispatch_a.key.backend,
                rows,
                layer_id=layer_id,
                r28_enabled=r28_enabled,
            )
        if physical_variant is not None:
            variants.append(physical_variant)
        # Measured packet4 row screen (2026-09-06, bit-exact at every screened
        # row): rows 33-48 run row48 1.9x faster than row64; 49-64 keep row64
        # and 65-128 keep row128.
        row48_max = int(backend_package_capability(
            dispatch_a.key.backend, "GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS", 0,
        ))
        if rows <= row48_max:
            variants.append("dense_dual_wmma_prefill_row48_bf16_bf16_out")
        elif rows <= 64:
            variants.append("dense_dual_wmma_prefill_row64_bf16_bf16_out")
        elif rows <= 128:
            variants.append("dense_dual_wmma_prefill_row128_bf16_bf16_out")
    variants.append(parent_variant)
    for variant in variants:
        candidate = KernelKey(
            dispatch_a.key.backend,
            "linear_pair_silu",
            dispatch_a.key.quant,
            variant,
        )
        _ensure_linear_kernel_registered(candidate)
        if is_registered(candidate):
            return candidate
    return None


def _q4_t16_dual_rowtile_silu_dispatch(
    dispatch_a: GGUFLinearDispatch,
    dispatch_b: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    use_sidecar: bool,
    native_batch: bool,
) -> KernelKey | None:
    """Resolve the exact compact-T16 dense-FFN owner or fail closed."""

    sole_t16 = (
        dispatch_a.abi == "t16"
        and dispatch_b.abi == "t16"
        and dispatch_a.key.quant in _Q4_T16_DENSE_QUANTS
        and dispatch_a.key.quant == dispatch_b.key.quant
    )
    pack8_sidecars = (
        use_sidecar
        and dispatch_a.abi == "pack8"
        and dispatch_b.abi == "pack8"
        and dispatch_a.key.quant == "gguf_q4_k"
        and dispatch_b.key.quant == "gguf_q4_k"
    )
    sole_t16_max_rows = int(
        _Q4_T16_DENSE_ROWTILE_MAX_ROWS_BY_QUANT.get(
            dispatch_a.key.quant,
            0,
        )
    )
    if (
        not native_batch
        or rows < _PACK8_ROWTILE_MIN_ROWS
        or (
            rows > _PACK8_ROWTILE_MAX_ROWS
            and not (sole_t16 and rows <= sole_t16_max_rows)
        )
        or in_features != _PACK8_DUAL_ROWTILE_SILU_IN_FEATURES
        or out_features != _PACK8_DUAL_ROWTILE_SILU_OUT_FEATURES
        or not (sole_t16 or pack8_sidecars)
    ):
        return None
    candidate = KernelKey(
        dispatch_a.key.backend,
        "linear_pair_silu",
        dispatch_a.key.quant if sole_t16 else "gguf_q4_k_t16_v1",
        "dense_dual_rowtile_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(candidate)
    return candidate if is_registered(candidate) else None


_batch_rowtile_width: ContextVar[int] = ContextVar("batch_rowtile_width", default=0)
_batch_wide_rows: ContextVar[bool] = ContextVar("batch_wide_rows", default=False)

# One launch of the prompts' FP16 matrix kernel reads the weights once for 9 to 16 rows, where two launches of
# the row kernel read them twice. For 16 rows of Q8_0 on a Radeon 8060S, in x out, us: 2,048 x 8,192 180 -> 97,
# 2,048 x 4,096 90 -> 49, 4,096 x 2,048 98 -> 73, but 2,048 x 512 22 -> 30.
BATCH_WIDE_VARIANT = "dense_wide64x128_f32_f32_out"
_BATCH_WIDE_LEAST_FEATURES = 2048


@contextlib.contextmanager
def batch_rowtile_session(rows: int, *, wide: bool = False) -> Iterator[None]:
    """Bind the physical decode width, not an expert or prefill row count.

    ``wide`` admits FP16 weights for more than 8 rows, as prompts have them. Without it every row keeps the
    bits of the kernels for up to 8.
    """
    tokens = _batch_rowtile_width.set(rows), _batch_wide_rows.set(wide)
    try:
        yield
    finally:
        _batch_wide_rows.reset(tokens[1])
        _batch_rowtile_width.reset(tokens[0])


def _batch_wide_kernel(parent: KernelKey, in_features: int, out_features: int) -> KernelKey | None:
    """The kernel that takes 9 to 16 rows of this projection at once, where that is faster."""

    if not _batch_wide_rows.get() or min(in_features, out_features) < _BATCH_WIDE_LEAST_FEATURES or in_features % 256:
        return None
    key = KernelKey(parent.backend, parent.layer, parent.quant, BATCH_WIDE_VARIANT)
    _ensure_linear_kernel_registered(key)
    return key if is_registered(key) else None


def _batch_rowtile_groups(rows: int) -> list[tuple[int, int]] | None:
    if _ROWTILE_MAX_ROWS < rows <= 2 * _ROWTILE_MAX_ROWS and rows == _batch_rowtile_width.get():
        return _rowtile8_row_chunks(rows)
    return None


def _rowtile_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    use_rowtile: bool,
) -> GGUFLinearDispatch:
    """Rewrite the per-row raw quantized prefill alias -> weight-amortized rowtile.

    No-op unless ``use_rowtile`` and: ``rows`` in [2, 8], ``dispatch.abi`` is
    ``"raw"`` for a quant in ``_ROWTILE_QUANT_BLOCKS`` (Q4_K/Q5_K/Q6_K/Q8_0),
    the variant is one of the supported rows>1 ``prefill_*`` aliases, and
    ``in_features`` is K-block aligned for that quant. The
    rowtile wrapper shares the ``"raw"`` launch ABI, so only the variant name
    changes. Takes priority over ``_wmma_prefill_dispatch`` for small B.
    """

    if not use_rowtile or rows < _ROWTILE_MIN_ROWS or rows > _ROWTILE_MAX_ROWS:
        return dispatch
    block = _ROWTILE_QUANT_BLOCKS.get(dispatch.key.quant)
    if dispatch.abi != "raw" or block is None:
        return dispatch
    variant = dispatch.key.variant
    if variant not in _ROWTILE_SUPPORTED_PREFILL_VARIANTS:
        return dispatch
    if in_features % block != 0:
        return dispatch
    rowtile_variant = "rowtile_" + variant[len("prefill_") :]
    return GGUFLinearDispatch(
        KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            rowtile_variant,
        ),
        "raw",
    )


def _raw_k_f32_ordered_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    weight: GGUFDeviceWeight | None = None,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select an exact ordered raw-K route only inside its bounded owner."""

    session = _f32_ordered_prefill_session.get()
    if (
        session is None
        or int(rows) < int(session.min_rows)
        or int(rows) > int(session.max_rows)
    ):
        return dispatch
    output_variants = {
        "prefill_bf16_bf16_out": "bf16",
        "prefill_bf16_f32_out": "f32",
    }
    output_dtype = output_variants.get(dispatch.key.variant)
    if output_dtype is None or dispatch.abi != "raw":
        return dispatch
    enabled_quants = backend_package_capability(
        dispatch.key.backend,
        "GGUF_F32_ORDERED_PREFILL_QUANTS",
        frozenset(),
    )
    if not isinstance(enabled_quants, (set, frozenset, tuple, list)):
        return dispatch
    if dispatch.key.quant not in enabled_quants:
        return dispatch
    policies = backend_package_capability(
        dispatch.key.backend,
        "GGUF_F32_ORDERED_PREFILL_POLICIES",
        {},
    )
    if not isinstance(policies, Mapping):
        return dispatch
    policy = policies.get(dispatch.key.quant, {})
    if not isinstance(policy, Mapping):
        return dispatch
    geometry = policy.get((output_dtype, int(in_features), int(out_features)))
    if geometry is None:
        return dispatch
    try:
        required = q5_k_f32_ordered_workspace_nbytes(
            in_features,
            out_features,
        )
    except ValueError:
        return dispatch
    if required > int(session.weight_f32_nbytes):
        return dispatch
    activation_marker = "_activation_tile_k_row_"
    uses_activation_tile_k_row = activation_marker in geometry
    if uses_activation_tile_k_row:
        try:
            row_batch = int(geometry.rsplit("rowbatch", 1)[1])
            activation_required = q5_k_f32_activation_tile_k_row_nbytes(
                rows,
                in_features,
                row_batch,
            )
        except (IndexError, ValueError):
            return dispatch
        if (
            int(session.activation_bf16_ptr) <= 0
            or activation_required > int(session.activation_bf16_nbytes)
        ):
            return dispatch
    raw_weight_ptr = (
        int(weight.allocation("raw").tensor.ptr)
        if weight is not None
        else 0
    )
    resident_plane = (
        session.resident_plane(
            raw_weight_ptr,
            in_features=in_features,
            out_features=out_features,
            output_dtype=output_dtype,
            ordered_geometry=geometry,
        )
        if raw_weight_ptr > 0
        else None
    )
    if resident_plane is not None:
        resident_key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            f"f32_resident_ordered_{geometry}_bf16_{output_dtype}_out",
        )
        if is_registered(resident_key):
            return GGUFLinearDispatch(
                resident_key,
                "raw_k_f32_resident_activation_tile_k_row",
            )
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        f"f32_ordered_{geometry}_bf16_{output_dtype}_out",
    )
    if not is_registered(key):
        return dispatch
    abi = (
        "raw_k_f32_ordered_activation_tile_k_row"
        if uses_activation_tile_k_row
        else "raw_k_f32_ordered"
    )
    return GGUFLinearDispatch(key, abi)


_RAW_K_FAMILY_PRESENCE: dict[tuple[str, str, str, str], tuple[int, bool]] = {}


def _raw_k_family_is_registered(key: KernelKey, prefix: str) -> bool:
    """Whether this family registers any kernel for the given variant prefix.

    The answer is cached against the registry generation: an unchanged key
    space reuses it, and any registration invalidates it.
    """

    current = generation()
    cache_key = (key.backend, key.layer, key.quant, prefix)
    cached = _RAW_K_FAMILY_PRESENCE.get(cache_key)
    if cached is not None and cached[0] == current:
        return cached[1]
    present = any(
        registered.backend == key.backend
        and registered.layer == key.layer
        and registered.quant == key.quant
        and registered.variant.startswith(prefix)
        for registered in registered_keys()
    )
    _RAW_K_FAMILY_PRESENCE[cache_key] = (current, present)
    return present


def _require_raw_k_rowbatch_family(
    key: KernelKey, variant: str, prefix: str
) -> None:
    """Refuse a row slab that no kernel in this family implements.

    The selector derives ``rowbatch<N>_<output>`` from the requested slab, so a
    retired width has no key at any output dtype. The registry is the capability
    source, and the family is registered on demand first so a cold process
    answers from its registrations rather than from import order.

    The predicate is the family prefix, not the exact key, because the slab can
    exist while the requested output dtype does not: ``gguf_q8_0`` registers
    ``rowbatch<N>_f32_f32_out`` and nothing else, so an exact test would refuse
    a Q8 dtype this retirement never asked about. The retired unit is the slab.

    Placement matters for the same reason. The row slab is an intermediate name:
    ``_raw_k_wave_scale_dispatch``, ``_raw_k_coltile_pipelined_dispatch`` and
    ``_q8_dense_wide_dispatch`` rewrite the leaf after this selector, and the
    coltile and role branches inside it replace the variant before the return.
    Validating the intermediate would refuse a supported final key. Nothing
    downstream rewrites a ``rowbatch<N>_*`` leaf, so raising here cannot
    preempt one.
    """

    candidate = KernelKey(key.backend, key.layer, key.quant, variant)
    if is_registered(candidate) or _raw_k_family_is_registered(key, prefix):
        return
    # Nothing in the family matched. That is either the retirement case or a
    # cold registry, and only a registration sweep can tell them apart; the
    # sweep bumps the generation, so the cached presence recomputes below.
    _ensure_linear_kernel_registered(candidate)
    if is_registered(candidate) or _raw_k_family_is_registered(key, prefix):
        return
    raise MissingKernelError(candidate, (candidate,))


def _raw_k_prefill_default(
    dispatch: GGUFLinearDispatch, *, rows: int, in_features: int, out_features: int,
    use_wmma: bool,
) -> GGUFLinearDispatch:
    """Apply the production tile or exact fallback for an unbound slab."""
    if rows <= _ROWTILE_MAX_ROWS or dispatch.abi != "raw":
        return dispatch
    key = dispatch.key
    if use_wmma and _pack8_moe_prefill.get():
        tiles = backend_package_capability(key.backend, "GGUF_RAW_K_MOE_WMMA_VARIANTS", {})
        tile = tiles.get((key.layer, key.quant, key.variant, rows, in_features, out_features))
        if tile is None:
            shape_tiles = backend_package_capability(
                key.backend, "GGUF_RAW_K_MOE_WMMA_SHAPE_VARIANTS", {}
            )
            candidate = shape_tiles.get(
                (key.layer, key.quant, key.variant, in_features, out_features)
            )
            min_rows = int(
                backend_package_capability(key.backend, "GGUF_RAW_K_MOE_WMMA_MIN_ROWS", 0) or 0
            )
            if candidate is not None and rows >= min_rows:
                tile = candidate
        if tile is not None:
            return GGUFLinearDispatch(KernelKey(key.backend, key.layer, key.quant, tile), "raw")
    overrides = backend_package_capability(key.backend, "GGUF_RAW_K_EXACT_PREFILL_VARIANTS", {})
    leaf = overrides.get((key.layer, key.quant, key.variant, in_features, out_features))
    if leaf is None:
        return dispatch
    return GGUFLinearDispatch(KernelKey(key.backend, key.layer, key.quant, leaf), "raw")


def _raw_k_prefill_rowbatch_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    row_batch: int,
    variant: str,
) -> GGUFLinearDispatch:
    """Select exact fixed-grid-Y Q8/Q5/Q6 row/output reuse above small-B."""

    selected = int(row_batch)
    geometry = str(variant)
    if (
        selected not in (_RAW_K_PREFILL_ROWBATCHES - {0})
        or geometry not in _RAW_K_PREFILL_VARIANTS
        or rows <= _ROWTILE_MAX_ROWS
    ):
        return dispatch
    rowbatch_supported = bool(
        backend_package_capability(
            dispatch.key.backend,
            "GGUF_RAW_Q8_F32_PREFILL_ROWBATCH_SUPPORTED",
            False,
        )
        if dispatch.key.quant == "gguf_q8_0"
        else backend_package_capability(
            dispatch.key.backend,
            "GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED",
            False,
        )
    )
    if (
        not rowbatch_supported
        or dispatch.abi != "raw"
        or dispatch.key.quant not in _RAW_K_PREFILL_ROWBATCH_QUANTS
        or dispatch.key.variant not in _RAW_K_PREFILL_ROWBATCH_VARIANTS
        or (
            in_features
            % (32 if dispatch.key.quant == "gguf_q8_0" else 256)
            != 0
        )
    ):
        return dispatch
    output_variant = (
        dispatch.key.variant[len("prefill_") :]
        if dispatch.key.variant.startswith("prefill_")
        else dispatch.key.variant[len("gemv_") :]
    )
    selected_variant = f"rowbatch{selected}_{output_variant}"
    coltile_geometry = {
        "coltile": (4, 8),
        "coltile8": (8, 4),
        "coltile8x8": (8, 8),
        "coltile16": (16, 2),
        "coltile16x4": (16, 4),
        "coltile32": (32, 1),
    }.get(geometry)
    if (
        coltile_geometry is not None
        and selected == 32
        and out_features % coltile_geometry[0] == 0
        and (
            backend_package_capability(
                dispatch.key.backend,
                "GGUF_RAW_K_PREFILL_COLTILE_SUPPORTED",
                False,
            )
            or (
                dispatch.key.quant == "gguf_q8_0"
                and backend_package_capability(
                    dispatch.key.backend,
                    "GGUF_RAW_Q8_F32_PREFILL_COLTILE_SUPPORTED",
                    False,
                )
            )
        )
    ):
        shape_key = (
            dispatch.key.quant,
            output_variant,
            int(in_features),
            int(out_features),
        )
        coltile2_shapes = backend_package_capability(
            dispatch.key.backend,
            "GGUF_RAW_K_PREFILL_COLTILE2_SHAPES",
            frozenset(),
        )
        if geometry == "coltile":
            geometry = (
                "coltile2_rowbatch16"
                if shape_key in coltile2_shapes
                else "coltile4_rowbatch8"
            )
        else:
            coltile_width, coltile_rows = coltile_geometry
            geometry = f"coltile{coltile_width}_rowbatch{coltile_rows}"
        selected_variant = f"{geometry}_{output_variant}"
        role_variants = backend_package_capability(
            dispatch.key.backend,
            "GGUF_RAW_K_PREFILL_ROLE_VARIANTS",
            {},
        )
        role_key = (
            dispatch.key.quant,
            output_variant,
            int(rows),
            int(in_features),
            int(out_features),
        )
        if isinstance(role_variants, Mapping):
            role_variant = role_variants.get(role_key)
            if isinstance(role_variant, str) and role_variant:
                role_dispatch_key = KernelKey(
                    dispatch.key.backend,
                    dispatch.key.layer,
                    dispatch.key.quant,
                    role_variant,
                )
                if is_registered(role_dispatch_key):
                    selected_variant = role_variant
        # The session names one tile for every raw weight, but a quant may not
        # implement it at this output dtype (Q8_0 owns ``coltile8`` F32 output;
        # Q5_K/Q6_K do not). Keep that weight's own prefill kernel.
        tile_key = KernelKey(
            dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
            selected_variant,
        )
        if not is_registered(tile_key):
            _ensure_linear_kernel_registered(tile_key)
            if not is_registered(tile_key):
                return dispatch
    # Retirement is a row-slab question and this is the only point that knows
    # the final variant. A coltile or role override has replaced the row slab
    # with its own geometry, which this retirement does not cover, so only a
    # selection still carrying the plain row slab can be a retired width.
    if selected_variant.startswith(f"rowbatch{selected}_"):
        _require_raw_k_rowbatch_family(
            dispatch.key, selected_variant, f"rowbatch{selected}_"
        )
    return GGUFLinearDispatch(
        KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            selected_variant,
        ),
        "raw",
    )


# The wide kernel stages BK = 64 K-elements per LDS tile, so ``_launch`` raises
# on any other K. Keep the constant next to the selector that has to honour it.
def _variant_scoped_library(
    libraries: Mapping[str, ctypes.CDLL] | None, key: KernelKey,
    *, fallback_keys: tuple[str, ...] | None = None,
) -> ctypes.CDLL | None:
    """Resolve a caller-supplied library for a dispatch key.

    A variant with its own shared object must not be handed the quant's default
    library: ``dense_wide256`` is exported from ``gguf_q8_0_dense_wide.so``
    while the coltile family lives in the q8_0 gemv library, so a map keyed only
    by quant would resolve a library that does not export the symbol. The
    variant-scoped key wins, and the quant key remains the fallback. Composite
    callers can supply their existing ordered fallback keys explicitly; that
    preserves mixed-quant and companion-library lookup without guessing an ABI.
    """

    if libraries is None:
        return None
    variant_key = f"{key.quant}:{key.variant}"
    if variant_key in libraries:
        return libraries[variant_key]
    for fallback in (key.quant,) if fallback_keys is None else fallback_keys:
        if fallback in libraries:
            return libraries[fallback]
    return None


# The wide kernel stages BK = 64 K-elements per LDS tile, so ``_launch`` raises
# on any other K. Keep the constant next to the selector that has to honour it.
_Q8_DENSE_WIDE_K_TILE = 64
_Q8_DENSE_WIDE_ENV = "HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE"
_Q8_DENSE_WIDE_LAYERS_ENV = "HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE_LAYERS"
# Qwen4Exp's short-prompt production gate admits rows 9-256 to the same
# existing wide implementation. It is a profile-owned selector, not a global
# threshold change: other GGUF packs retain their exact small-row owners.
# A wide tile reads the weights once for all of its rows, and the kernel for a few rows once for every four. On a
# Radeon 8060S that is slower from 9 rows on. For 2,048 -> 8,192, us for 9 / 32 / 96 rows: 184 / 422 / 1,147, the small
# tile 97 / 108 / 196. The large one is better from 128 rows, where projections also share a converted activation, and
# for the long projections of the residual mixers, which it can split among more waves.
DENSE_WIDE_LEAST_ROWS = 9
_DENSE_WIDE_SMALL_TILE_ROWS = 127
_DENSE_WIDE_LONG_PROJECTION = 8192


_LAYER_SCOPE_PARSE_CACHE: dict[str, frozenset[int] | None] = {}


def _parse_layer_scope(raw: str) -> frozenset[int] | None:
    """Parse a comma-separated layer scope, memoized on the raw string.

    Three routes resolve a layer scope from an environment variable, and
    ``launch_gguf_linear`` resolves them **once per dense launch** - 545 times in
    a single `code-p4096` decode step, measured by the canonical bench's
    ``--host-profile``. Re-parsing the same string on every one of those calls
    cost 5.5% of the loop's profiled host time plus most of its 19,973
    ``str.strip`` calls per step, for a value that cannot have changed.

    The memo is exact because this is a pure function of ``raw``, and it stays
    live because the *caller* still reads the environment on every call - the
    cache is keyed on what it read, so a changed variable selects a different
    key rather than a stale entry. Unset, empty and separator-only all parse to
    ``None``; whether ``None`` means "every layer" or "off" is the caller's
    policy, not this function's.
    """

    if raw in _LAYER_SCOPE_PARSE_CACHE:
        return _LAYER_SCOPE_PARSE_CACHE[raw]
    values = {int(part) for part in raw.split(",") if part.strip()}
    scope = frozenset(values) if values else None
    _LAYER_SCOPE_PARSE_CACHE[raw] = scope
    return scope


@dataclass(frozen=True)
class Q8DenseWidePolicy:
    """One owner's wide-route enablement and logical layer scope.

    ``layers=None`` means every layer; disabling the route is independent.
    """

    enabled: bool
    layers: frozenset[int] | None

    def to_report(self) -> dict[str, Any]:
        return {'enabled': self.enabled,
                'layers': None if self.layers is None else sorted(self.layers)}

    def __post_init__(self) -> None:
        object.__setattr__(self, 'enabled', bool(self.enabled))
        if self.layers is not None:
            object.__setattr__(self, 'layers', frozenset(int(x) for x in self.layers))


_q8_dense_wide_policy_bound: ContextVar[Q8DenseWidePolicy | None] = ContextVar(
    'gguf_q8_dense_wide_policy_bound', default=None)
_Q8_DENSE_WIDE_POLICY_MISSING = object()


def resolve_q8_dense_wide_policy(owner: Any) -> Q8DenseWidePolicy:
    """Resolve owner/session state; unbound calls keep the exact parent."""
    policy = getattr(owner, 'q8_dense_wide_policy', None)
    if policy is not None:
        if not isinstance(policy, Q8DenseWidePolicy):
            raise TypeError('q8_dense_wide_policy must be a Q8DenseWidePolicy or None')
        return policy
    bound = _q8_dense_wide_policy_bound.get()
    if bound is not None:
        return bound
    return Q8DenseWidePolicy(False, None)


@contextlib.contextmanager
def q8_dense_wide_policy_session(policy: Q8DenseWidePolicy):
    if not isinstance(policy, Q8DenseWidePolicy):
        raise TypeError('q8_dense_wide_policy_session requires a Q8DenseWidePolicy')
    token = _q8_dense_wide_policy_bound.set(policy)
    try:
        yield
    finally:
        _q8_dense_wide_policy_bound.reset(token)


@contextlib.contextmanager
def q8_dense_wide_policy(owner: Any, policy: Q8DenseWidePolicy | None):
    """Temporarily replace generator/runner policy, restoring missing fields."""
    if policy is not None and not isinstance(policy, Q8DenseWidePolicy):
        raise TypeError('q8_dense_wide_policy must be a Q8DenseWidePolicy or None')
    targets = [owner]
    runner = getattr(owner, 'runner', None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    prior = [(target, getattr(target, 'q8_dense_wide_policy',
                              _Q8_DENSE_WIDE_POLICY_MISSING)) for target in targets]
    try:
        for target in targets:
            target.q8_dense_wide_policy = policy
        yield resolve_q8_dense_wide_policy(owner)
    finally:
        for target, previous in reversed(prior):
            if previous is _Q8_DENSE_WIDE_POLICY_MISSING:
                delattr(target, 'q8_dense_wide_policy')
            else:
                target.q8_dense_wide_policy = previous


def _q8_dense_wide_layers() -> frozenset[int] | None:
    """Return the session's explicit layer scope, or all layers when unbound."""
    bound = _q8_dense_wide_policy_bound.get()
    return None if bound is None else bound.layers


def _weight_layer_index(weight: object | None) -> int | None:
    """Return the transformer-block index owning a weight, if it has one."""

    spec = getattr(weight, "spec", None)
    slot_path = getattr(spec, "slot_path", None)
    if not isinstance(slot_path, str):
        return None
    parts = slot_path.split(".")
    if len(parts) < 3 or parts[0] != "layers" or not parts[1].isdigit():
        return None
    return int(parts[1])
_Q8_DENSE_WIDE_EXACT_PARENTS = frozenset({
    "prefill_f32_f32_out",
    "coltile8_rowbatch4_f32_f32_out",
    "coltile8_rowbatch4_wave_scale_f32_f32_out",
})
# ``_wmma_prefill_dispatch`` sits earlier in the launch chain than this selector
# and rewrites a claimable parent to ``wmma_<parent>`` under this ABI.
_Q8_DENSE_WIDE_WMMA_ABI = "wmma_raw"
_Q8_DENSE_WIDE_WMMA_PREFIX = "wmma_"


def _q8_dense_wide_enabled() -> bool:
    """Return session enablement; unbound calls keep the exact parent."""
    bound = _q8_dense_wide_policy_bound.get()
    return False if bound is None else bound.enabled


def _q8_dense_wide_claims_parent(dispatch: GGUFLinearDispatch) -> bool:
    """Whether the wide route may replace this dispatch's family.

    The f16 WMMA prefill rewrite runs earlier in the launch chain, so a weight
    the WMMA route claims arrives here as ``wmma_<parent>`` under ABI
    ``wmma_raw`` rather than as the exact coltile parent. The production
    default binds that route to layers 16-47 for ``gguf_ud_q4_k_xl``, which is
    the window this route is scoped to, so requiring the exact parent made the
    two scopes disjoint: the selector returned before its own gates, its layer
    scope or its registration were consulted, and the registered kernel stayed
    unreachable.

    Both families are f16-operand WMMA, so the rewritten parent is inside the
    wide kernel's arithmetic class. The layer scope, not the parent family,
    decides where this route may run.
    """

    if dispatch.abi == "raw":
        return dispatch.key.variant in _Q8_DENSE_WIDE_EXACT_PARENTS
    if dispatch.abi == _Q8_DENSE_WIDE_WMMA_ABI:
        variant = dispatch.key.variant
        return (
            variant.startswith(_Q8_DENSE_WIDE_WMMA_PREFIX)
            and variant[len(_Q8_DENSE_WIDE_WMMA_PREFIX) :]
            in _Q8_DENSE_WIDE_EXACT_PARENTS
        )
    return False


def _q8_dense_wide_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    weight: object | None = None,
) -> GGUFLinearDispatch:
    """Select wide-row Q8_0 F32/F32 prefill from explicit session policy.

    Profiles and restoring diagnostic scopes own enablement and layer scope.
    Unbound calls and fewer than ``DENSE_WIDE_LEAST_ROWS`` rows keep the exact parent.
    Eligible scoped weights must have a known layer index in the scope. The
    wide route takes precedence over the F16 WMMA family it replaces.
    """

    if not _q8_dense_wide_enabled():
        _record_route_engagement(
            "dense_wide", rows=rows, engaged=False, reason="selector off",
            detail=dispatch.key.variant,
        )
        return dispatch
    if (
        dispatch.abi == "raw"
        and dispatch.key.variant.startswith("dense_wide")
        and dispatch.key.quant == "gguf_q8_0"
    ):
        # An early short-row admission may already have selected this route;
        # keep the later pipeline stages from treating the selected leaf as an
        # unclaimable parent.
        _record_route_engagement(
            "dense_wide", rows=rows, engaged=True, reason="already selected",
            detail=dispatch.key.variant,
        )
        return dispatch
    if (
        dispatch.key.quant != "gguf_q8_0"
        or rows < DENSE_WIDE_LEAST_ROWS
        or in_features <= 0
        or in_features % _Q8_DENSE_WIDE_K_TILE != 0
        or out_features <= 0
    ):
        _record_route_engagement(
            "dense_wide", rows=rows, engaged=False, reason="ineligible shape",
            detail=dispatch.key.variant,
        )
        return dispatch
    if not _q8_dense_wide_claims_parent(dispatch):
        # Enabled, eligible shape, and still declining: another route owns the
        # parent. Name it. Returning the parent quietly is how this kernel sat
        # unreachable while a measurement was attributed to it.
        warnings.warn(
            "q8_dense_wide_policy is enabled and this shape is eligible, but "
            f"{dispatch.key.variant!r} ({dispatch.abi}) is not a family this "
            "route may replace; the route did not run for this weight.",
            RuntimeWarning,
            stacklevel=2,
        )
        _record_route_engagement(
            "dense_wide", rows=rows, engaged=False, reason="parent not claimable",
            detail=f"{dispatch.key.variant}|{dispatch.abi}",
        )
        return dispatch
    scope = _q8_dense_wide_layers()
    if scope is not None:
        layer_index = _weight_layer_index(weight)
        # A scoped route must not silently cover a weight it cannot place.
        if layer_index is None or layer_index not in scope:
            _record_route_engagement(
                "dense_wide", rows=rows, engaged=False,
                reason="outside layer scope",
                detail=f"layer={layer_index}",
            )
            return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        "dense_wide64x128_f32_f32_out"
        if rows <= _DENSE_WIDE_SMALL_TILE_ROWS and in_features < _DENSE_WIDE_LONG_PROJECTION
        else "dense_wide256_f32_f32_out",
    )
    if not is_registered(key):
        # Populate the raw families before deciding so the very first launch of
        # a process cannot silently fall back past this route.
        _ensure_linear_kernel_registered(key)
    if not is_registered(key):
        # The route was asked for and the shape is eligible, so falling back here
        # is a registration bug, not a routing decision. Returning the parent
        # quietly is how this kernel sat unreachable while a measurement was
        # attributed to it.
        warnings.warn(
            "q8_dense_wide_policy is enabled and the shape is eligible, but "
            f"{key.variant} is not registered for {key.backend}; falling back "
            "to the exact parent. The route did not run.",
            RuntimeWarning,
            stacklevel=2,
        )
        _record_route_engagement(
            "dense_wide", rows=rows, engaged=False, reason="kernel not registered",
            detail=key.variant,
        )
        return dispatch
    _record_route_engagement(
        "dense_wide", rows=rows, engaged=True, reason="claimed", detail=key.variant,
    )
    return GGUFLinearDispatch(key, "raw")


def _raw_k_wave_scale_dispatch(dispatch: GGUFLinearDispatch, *, enabled: bool) -> GGUFLinearDispatch:
    if not enabled or dispatch.abi != "raw" or dispatch.key.variant != "coltile8_rowbatch4_f32_f32_out":
        return dispatch
    key = KernelKey(dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
                    "coltile8_rowbatch4_wave_scale_f32_f32_out")
    return GGUFLinearDispatch(key, "raw") if is_registered(key) else dispatch


def _raw_k_coltile_pipelined_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Prefer the software-pipelined exact coltile chain when it is registered.

    The pipelined kernel is a scheduling-only sibling of
    ``coltile8_rowbatch4_wave_scale_f32_f32_out``: same Q8_0 dequantization, same
    per-output FMA order, same wave shuffle tree and four-wave publication, with
    the next K iteration's loads issued before the current FMAs retire. It is
    bit-identical to the wave-scale parent on every measured shape and 6.7-7.1%
    faster on the production ``attn_qkv`` shape, so it is the preferred leaf.
    The parent stays selected whenever the pipelined key is absent, which keeps
    the registered strict fallback chain intact.

    ``coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out`` is preferred over
    the shuffle-tree pipelined leaf unless the execution owner explicitly disables
    ``q8_dpp_reduction_enabled`` (default on). It replaces the five ``__shfl_down`` levels of the
    wave reduction with the VALU-only DPP sequence the q6_k prefill kernels use
    (``v_permlanex16``, then ``v_mov_dpp`` row shifts 8/4/2 and
    ``v_add_f32_dpp row_shl:1``). Those DPP steps pair lanes in exactly the same
    order the shuffle tree does - 16, 8, 4, 2, 1 - so the arithmetic is unchanged
    and the variant is bit-identical to the pipelined leaf, verified on the raw
    ``uint32`` bits at eight shapes and against the wave-scale grandparent. It
    removes every LDS round trip from the epilogue: 378 -> 309 static instructions
    at identical VGPR (76) and occupancy (25 waves/CU), and 1.5-1.7% faster on the
    production shape. Evidence:
    ``benchmarks/results/2026-10-04-qwen4exp-q8-prefill-dpp-reduction/``.

    ``coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out``
    is preferred over the plain DPP leaf when the launch shape passes
    ``q8_0_coltile_dpp_checked_full_rows_qualified``: the six declared dense
    Q8_0 geometries of the qualified lane between 512 and 4096 complete rows. It
    is the checked-int32/full-four-row narrowing of the DPP leaf - same ordered
    FMA/DPP arithmetic, bit-identical outputs - and it measured +4.50% prefill
    and +1.22% decode on the 12-case canonical engine A/B with exact,
    deterministic trajectories
    (``benchmarks/results/2026-10-07-qwen4exp-dense-dpp-checked-full-rows-engine-ab/``).
    Every other shape keeps the plain DPP leaf, which stays the owner of decode
    rows, prefill tails and all unqualified Q8_0 dense geometry.

    The Qwen4-35B policy tries the fixed-K/N or grouped-order eight-row leaf
    on their respective supported shapes, then the same checked full-row
    fallback. All rewrites are ``is_registered``-guarded.
    """
    if dispatch.abi != "raw" or dispatch.key.variant != "coltile8_rowbatch4_wave_scale_f32_f32_out":
        return dispatch
    preferred: list[str] = []
    if _q8_dpp_reduction_raw() != "0":
        # The owner can disable the whole DPP family, including checked tiles.
        policy = raw_k_prefill_variant()
        if (policy in _RAW_K_CHECKED_VARIANTS and 512 <= rows <= 4096
                and (in_features, out_features) in _QWEN4_CHECKED_Q8_SHAPES):
            if (policy == "coltile8_wave_scale_fixed_group4_stage"
                    and q8_0_block_stage_prefill_admissible(rows, in_features, out_features)):
                preferred.append(Q8_BLOCK_STAGE_PREFILL_VARIANT)
            if (policy in _RAW_K_GROUP4_VARIANTS
                    and q8_0_group4_prefill_admissible(rows, in_features, out_features)):
                preferred.append(Q8_GROUP4_PREFILL_VARIANT)
            if (policy in _RAW_K_FIXED_VARIANTS
                    and q8_0_fixed_prefill_admissible(rows, in_features, out_features)):
                preferred.append(Q8_FIXED_PREFILL_VARIANT)
            for batch in (8, 4):
                if q8_0_coltile_checked_int32_admissible(rows, in_features, out_features, 8, batch):
                    preferred.append(
                        f"coltile8_rowbatch{batch}_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
                    )
        elif q8_0_coltile_dpp_checked_full_rows_qualified(rows, in_features, out_features):
            preferred.append(
                "coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
            )
        preferred.append("coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out")
    preferred.append("coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out")
    for variant in preferred:
        key = KernelKey(dispatch.key.backend, dispatch.key.layer, dispatch.key.quant, variant)
        if is_registered(key):
            return GGUFLinearDispatch(key, "raw")
    return dispatch


_Q8_STAGED_F32_LAYERS_ENV = "HIPENGINE_QWEN4_EXP_Q8_STAGED_F32_LAYERS"

# Historical diagnostic spelling; not read from the process environment.
_Q8_DPP_REDUCTION_ENV = "HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION"


_q8_dpp_reduction_execution: ContextVar[bool | None] = ContextVar(
    'gguf_q8_dpp_reduction_execution', default=None)


@contextlib.contextmanager
def q8_dpp_reduction_session(enabled: bool | None):
    """Bind one execution's DPP family without changing process input."""
    if enabled is not None and type(enabled) is not bool:
        raise TypeError('q8_dpp_reduction_enabled must be a boolean or None')
    token = _q8_dpp_reduction_execution.set(enabled)
    try:
        yield
    finally:
        _q8_dpp_reduction_execution.reset(token)


def _q8_dpp_reduction_raw() -> str:
    """Canonical owner/session choice shared by selector and cache identity."""

    return '0' if _q8_dpp_reduction_execution.get() is False else '1'


def _q4_pack8_wmma_bulk_raw() -> str:
    """Canonical pack8 choice shared by diagnostic selection and cache identity."""

    return "1" if _cumulative_prefill_enabled(3) else "0"


_RAW_ENV_CACHE: dict[tuple[str, str], str] = {}


def _raw_env_value(name: str, default: str = "") -> str:
    """Read an environment variable, memoized on its own current value.

    A dict lookup keyed on what ``os.environ.get`` just returned, so the read
    still happens on every call and a change is observed on the next one; the
    saving is only the repeated tuple construction for a value that has not
    moved. Returns the raw string, not a parsed flag, so a caller that needs the
    raw value for a cache key can use it directly.
    """

    raw = os.environ.get(name, default)
    key = (name, raw)
    if key not in _RAW_ENV_CACHE:
        _RAW_ENV_CACHE[key] = raw
    return _RAW_ENV_CACHE[key]

# Kept as a literal rather than imported from the backend package, which
# ``hipengine.runtime`` must not import eagerly. The registration site is
# ``hipengine.kernels.hip_gfx1151.STAGED_F32_VARIANT``; the two must agree, and
# a test pins that they do.
_Q8_STAGED_F32_VARIANT = "staged_f32_bm128_bn64_bk32"


_Q8_WMMA_LAYERS_ENV = "HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS"


@dataclass(frozen=True)
class Q8WMMALayerScope:
    """The logical f16 WMMA prefill layer scope.

    ``layers is None`` is the empty scope: every layer, no filter. A non-empty
    frozenset is a real layer selection, including ``frozenset({0})``. The
    object is the dispatch memo dimension, so equal scopes share a key without
    depending on a callable, an object identity, or the ambient string.
    """

    layers: frozenset[int] | None

    @classmethod
    def parse(cls, raw: str) -> Q8WMMALayerScope:
        return cls(_parse_layer_scope(raw))

    @classmethod
    def empty(cls) -> Q8WMMALayerScope:
        return cls(None)

    @property
    def is_empty(self) -> bool:
        return self.layers is None

    def to_env(self) -> str:
        return "" if self.layers is None else ",".join(
            str(layer) for layer in sorted(self.layers))

    def to_report(self) -> dict[str, Any]:
        if self.layers is None:
            mode = "empty"
        elif self.layers == frozenset({0}):
            mode = "layer0"
        else:
            mode = "layers"
        return {
            "mode": mode,
            "layers": None if self.layers is None else sorted(self.layers),
        }


_q8_wmma_layer_scope_bound: ContextVar[Q8WMMALayerScope | None] = ContextVar(
    "gguf_q8_wmma_layer_scope_bound", default=None)
_Q8_WMMA_LAYER_SCOPE_UNSET = object()
_Q8_WMMA_LAYER_SCOPE_MISSING = object()


def _q8_wmma_layers_bound_scope() -> Q8WMMALayerScope:
    bound = _q8_wmma_layer_scope_bound.get()
    if bound is not None:
        return bound
    return Q8WMMALayerScope.empty()


def _q8_wmma_layers_scope() -> frozenset[int] | None:
    """Return the f16 WMMA route's logical layers, or ``None`` for every layer.

    Read here purely so the dispatch memoization key can see the scope. The
    runner binds a typed scope for the chunk it measures, so the key and the
    weight filter derive from the same decision. Empty means **every layer**
    here, matching the runner's own reading: an empty scope removes the filter
    rather than disabling the route, and enablement is governed separately by
    ``_WMMA_PREFILL_ENV``. That is the opposite of
    :func:`_q8_staged_f32_layers`, where empty means off.
    """

    return _q8_wmma_layers_bound_scope().layers


def resolve_q8_wmma_layers(owner: Any) -> Q8WMMALayerScope:
    """Return the scope a generator or runner would use.

    A bound owner is authoritative. ``None`` uses the current explicit session
    scope, or the empty all-layer scope when no session is active.
    """

    bound = getattr(owner, "q8_wmma_layer_scope", None)
    if bound is not None:
        if not isinstance(bound, Q8WMMALayerScope):
            raise TypeError(
                "q8_wmma_layer_scope must be a Q8WMMALayerScope or None")
        return bound
    return _q8_wmma_layers_bound_scope()


def _q8_wmma_layer_scope_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def q8_wmma_layer_scope(
    owner: Any,
    scope: Q8WMMALayerScope | None | object = _Q8_WMMA_LAYER_SCOPE_UNSET,
):
    """Override the WMMA layer scope on one owner and its current runner.

    Omitted preserves the current owner value, ``None`` uses the explicit
    session or unbound all-layer scope, and a :class:`Q8WMMALayerScope` binds that logical
    scope. The previous state is restored on exit, including after an
    exception. This changes no process key and allocates nothing.
    """

    targets = _q8_wmma_layer_scope_targets(owner)
    prior = [
        (target, getattr(
            target, "q8_wmma_layer_scope", _Q8_WMMA_LAYER_SCOPE_MISSING))
        for target in targets
    ]
    try:
        if scope is not _Q8_WMMA_LAYER_SCOPE_UNSET:
            if scope is not None and not isinstance(scope, Q8WMMALayerScope):
                raise TypeError(
                    "q8_wmma_layer_scope must be a Q8WMMALayerScope or None")
            for target in targets:
                target.q8_wmma_layer_scope = scope
        yield prior
    finally:
        for target, previous in prior:
            if previous is _Q8_WMMA_LAYER_SCOPE_MISSING:
                if hasattr(target, "q8_wmma_layer_scope"):
                    delattr(target, "q8_wmma_layer_scope")
            else:
                target.q8_wmma_layer_scope = previous


@contextlib.contextmanager
def q8_wmma_layer_scope_session(scope: Q8WMMALayerScope) -> Iterator[None]:
    """Bind the scope and its enablement without changing the global toggle."""

    if not isinstance(scope, Q8WMMALayerScope):
        raise TypeError("q8_wmma_layer_scope_session requires a scope")
    token = _q8_wmma_layer_scope_bound.set(scope)
    try:
        with wmma_prefill_session(None if scope.is_empty else True):
            yield
    finally:
        _q8_wmma_layer_scope_bound.reset(token)


def _q8_staged_f32_layers() -> frozenset[int] | None:
    """Parse the layer scope for the staged f32 tile, or ``None`` for none.

    Unset or empty means **off**, not every layer. That is the opposite of
    :func:`_q8_dense_wide_layers`, and deliberately so: this route is a
    production-gate candidate whose arithmetic is not bit-identical to the exact
    leaf, so an unset environment must leave the exact chain in place.

    Footgun worth knowing: ``=0`` selects **layer 0**, it does not mean off. Layer
    0 is a real index and a single-layer scope is a legitimate thing to ask for,
    so there is no in-band way to spell both. To turn the route off, unset the
    variable or set it to the empty string.
    """

    raw = os.environ.get(_Q8_STAGED_F32_LAYERS_ENV, "")
    return _parse_layer_scope(raw)


def _raw_k_staged_f32_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight: object | None = None,
) -> GGUFLinearDispatch:
    """Opt-in replacement of the exact Q8/F32 coltile leaf by the staged f32 tile.

    The LDS-staged f32 tile keeps the promoted ``dense_wide256`` tiling
    (BM=128 x BN=64 x BK=32, LDS-staged weight and activation tiles) and does the
    multiply in f32 FMA on f32 operands, so the only arithmetic difference from
    the exact leaf is the summation order. It is measured 1.23x to 2.22x faster
    than the exact coltile leaf across all six Q8_0 dense projections of a layer
    step, with relative L2 4.6e-07 to 9.1e-07 (4-8 f32 ulp). See
    ``benchmarks/results/2026-09-29-dp8-staged-f32-dense-family/``.

    **Off by default, and it must stay off until the production gate passes.**
    The output is not bit-identical to the leaf it replaces, so this is a T1/T2
    arithmetic change under ``docs/EXECUTION-PROFILES.md`` and needs the
    calibrated mean/tail/max KL, top-1 by category, determinism, isolation and
    task gates - not strict parity. The exact leaf remains registered and
    selected whenever this dispatch is a no-op, which is the strict fallback.

    Layer-scoped because that is the only shape a gate can express: the sibling
    f16 wide route fails the envelope at 0-47 and passes at 16-47, so a boolean
    with no scope can only describe a configuration already known to fail.
    """

    layers = _q8_staged_f32_layers()
    if layers is None or dispatch.abi != "raw":
        return dispatch
    if dispatch.key.variant not in _Q8_DENSE_WIDE_EXACT_PARENTS | {
        "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out",
    }:
        return dispatch
    layer = _weight_layer_index(weight)
    if layer is None or layer not in layers:
        return dispatch
    key = KernelKey(
        dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
        _Q8_STAGED_F32_VARIANT,
    )
    return GGUFLinearDispatch(key, "raw") if is_registered(key) else dispatch


def resolve_gguf_linear_dispatch(
    weight: GGUFDeviceWeight,
    *,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    rows: int = 1,
) -> GGUFLinearDispatch:
    """Resolve a GGUF linear launch without model/engine quant branches."""

    resolved_backend = _weight_backend(weight, backend=backend)
    contract = resolve_linear_consumer_contract(
        weight.spec.layout, activation_dtype, output_dtype,
        quant_key=weight.spec.quant_key, rows=rows,
    )
    return GGUFLinearDispatch(contract.key(resolved_backend), contract.abi)


# Memoized launch_gguf_linear dispatch resolution. The resolved (abi, fn) is a
# pure function of the cache key below plus the registry contents; the registry
# generation is part of the key, so any register/unregister invalidates stale
# entries automatically. In production the registry is stable after import, so
# this collapses the ~18us-per-launch dispatch-resolve chain to a dict lookup.
_DISPATCH_RESOLVE_CACHE: dict[tuple, tuple] = {}
_PAIR_DISPATCH_RESOLVE_CACHE: dict[tuple, str] = {}
_Q8_1_DISPATCH_RESOLVE_CACHE: dict[tuple, tuple | bool] = {}


def _iq_dense_dispatch_cache_state() -> tuple | None:
    """Return the semantic dense-IQ owner state used by dispatch resolution.

    This is the *dynamic* half of the dense-IQ routing input: whether a
    session is bound, whether it carries an activation plane, and which slots
    it pinned to the strict owner. The three policy tables
    (``GGUF_IQ_DENSE_{PREFILL,DECODE,VERIFY}_POLICY``) are deliberately not
    part of the key because they are import-time constants - the registry
    generation covers a registry swap, and these cover a session swap.

    A caller that *reassigns* a policy table mid-process therefore changes a
    resolution input the memo does not see, and every already-memoized
    (weight, shape, rows, slot) keeps its old owner. Such a caller must call
    ``clear_gguf_linear_dispatch_cache()`` when it flips the table - the
    policy A/B gates do, and they additionally assert at the real launch site
    that the two arms resolved different kernels, because a silent cache hit
    is indistinguishable from a bit-exact route.
    """

    if iq_dense_mmq_workspace() is None:
        return None
    return (
        bool(iq_dense_mmq_has_workspace()),
        iq_dense_mmq_strict_slots(),
        iq_dense_decode_strict_slots(),
    )


def clear_gguf_linear_dispatch_cache() -> None:
    """Drop all memoized GGUF linear dispatch resolutions.

    Not normally needed (the registry generation in the cache key invalidates
    stale entries automatically); exposed for tests and defensive callers.
    """

    _DISPATCH_RESOLVE_CACHE.clear()
    _PAIR_DISPATCH_RESOLVE_CACHE.clear()
    _Q8_1_DISPATCH_RESOLVE_CACHE.clear()


def _native_split_row_chunk(
    weight: GGUFDeviceWeight,
    *,
    backend: str,
    rows: int,
    in_features: int,
    out_features: int,
) -> int | None:
    """Resolve one backend-qualified exact-row split or fail closed."""

    if not _native_batch_decode_session_enabled:
        return None
    policies = backend_package_capability(
        backend,
        "GGUF_T16_NATIVE_SPLIT_ROW_CHUNKS_BY_QUANT_SHAPE",
        {},
    )
    quant_policy = (
        policies.get(weight.spec.quant_key, {})
        if isinstance(policies, Mapping)
        else {}
    )
    if not isinstance(quant_policy, Mapping):
        return None
    raw_chunk = quant_policy.get((int(rows), int(in_features), int(out_features)))
    try:
        chunk = int(raw_chunk)
    except (TypeError, ValueError):
        return None
    if chunk <= 1 or rows <= chunk or rows % chunk:
        return None
    return chunk


def _target_verifier_true_rowtile_variant(
    weight: GGUFDeviceWeight,
    *,
    backend: str,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch | None:
    """Resolve one package-qualified operation-complete verifier rowtile."""

    if not (
        _target_verifier_rowtile_session_enabled.get()
        and _target_verifier_production_q4_rowtile_session_enabled.get()
    ):
        return None
    policies = backend_package_capability(
        backend,
        "GGUF_T16_TARGET_VERIFIER_TRUE_ROWTILE_VARIANTS",
        {},
    )
    if not isinstance(policies, Mapping):
        raise RuntimeError("target verifier true-rowtile policies must be a mapping")
    variant = policies.get(
        (
            str(weight.spec.quant_key),
            int(rows),
            int(in_features),
            int(out_features),
        )
    )
    if variant is None:
        return None
    variant = str(variant)
    parent = resolve_gguf_linear_dispatch(weight, backend=backend, rows=rows)
    if parent.abi != "t16":
        return None
    key = KernelKey(backend, parent.key.layer, str(weight.spec.quant_key), variant)
    _ensure_linear_kernel_registered(key)
    return GGUFLinearDispatch(key, parent.abi) if is_registered(key) else None


def _native_rowtile_chunk_groups(
    weight: GGUFDeviceWeight,
    *,
    backend: str,
    rows: int,
    in_features: int,
    out_features: int,
) -> list[tuple[int, int]] | None:
    """Chunk qualified decode/verifier rows 9..511 into rowtile8 groups.

    Native batch decode keeps its prior rule: only projections that would
    otherwise resolve to WMMA are chunked. Packed target verification has a
    narrower production-profile, shape-qualified rule: exact Q5/Q6 verifier
    rowtiles and an explicitly admitted production-Q4 physical row may reuse
    the same row-independent leaves. The original physical row count owns admission;
    child R8/R4 chunks cannot independently broaden production scope.
    """

    rows = int(rows)
    if _q5_raw_mmq_target_eligible(
        weight,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    ):
        return None
    if not _ROWTILE_MAX_ROWS < rows < _NATIVE_ROWTILE_CHUNK_MAX_ROWS:
        return None
    resolved = resolve_gguf_linear_dispatch(weight, backend=backend, rows=rows)
    native_scope = bool(_native_batch_decode_session_enabled)
    if native_scope and not resolved.key.variant.startswith("t16_wmma_prefill"):
        native_scope = False

    verifier_rowtile_shapes = backend_package_capability(
        backend,
        "GGUF_T16_TARGET_VERIFIER_ROWTILE_SHAPES_BY_QUANT",
        {},
    )
    quant_shapes = (
        verifier_rowtile_shapes.get(weight.spec.quant_key, ())
        if isinstance(verifier_rowtile_shapes, Mapping)
        else ()
    )
    verifier_chunk_rows = backend_package_capability(
        backend,
        "GGUF_T16_TARGET_VERIFIER_ROWTILE_CHUNK_ROWS_BY_QUANT",
        {},
    )
    quant_chunk_rows = (
        verifier_chunk_rows.get(weight.spec.quant_key, ())
        if isinstance(verifier_chunk_rows, Mapping)
        else ()
    )
    verifier_scope = bool(
        _target_verifier_rowtile_session_enabled.get()
        and _target_verifier_production_q4_rowtile_session_enabled.get()
        and rows in quant_chunk_rows
        and (int(in_features), int(out_features)) in quant_shapes
    )
    production_q4_scope = _target_verifier_production_q4_rowtile_scope_enabled(
        resolved,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    if not (native_scope or verifier_scope or production_q4_scope):
        return None

    candidates = (
        "dense_rowtile_bf16_bf16_out",
        "dense_rowtile_col4_bf16_bf16_out",
        "t16_gemv_rowtile_bf16_bf16_out",
    )
    quant = weight.spec.quant_key
    if not any(
        is_registered(KernelKey(backend, "linear", quant, variant))
        for variant in candidates
    ):
        return None
    return _rowtile8_row_chunks(rows)


#: Optional context-local recorder for the final dispatch chosen by
#: :func:`launch_gguf_linear`. It is off by default so the hot path pays only a
#: context-variable read per launch. The batch numerical candidate enables it
#: around decode steps to bind the row-dependent projection variants it actually
#: ran instead of inferring them from a static policy.
_GGUF_LINEAR_DISPATCH_RECORDER: ContextVar[list[dict[str, Any]] | None] = (
    ContextVar("gguf_linear_dispatch_recorder", default=None)
)


@contextlib.contextmanager
def record_gguf_linear_dispatch(
    records: list[dict[str, Any]] | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Record the final registry dispatch selected by ``launch_gguf_linear``.

    The recorder is context-local and records every launch that reaches the
    shared dispatch path while the context is active. It deliberately does not
    infer a dispatch from an environment flag or a static policy: the recorded
    key is the one the launch used. BF16-only early returns in
    ``launch_gguf_linear`` are outside this recorder; the batch candidate uses
    F32 activation and output dtypes, so its projections reach the shared path.
    """

    target = [] if records is None else records
    token = _GGUF_LINEAR_DISPATCH_RECORDER.set(target)
    try:
        yield target
    finally:
        _GGUF_LINEAR_DISPATCH_RECORDER.reset(token)


def _record_gguf_linear_dispatch(
    *,
    backend: str,
    layer: str,
    quant: str,
    variant: str,
    abi: str,
    rows: int,
    in_features: int,
    out_features: int,
    activation_dtype: str,
    output_dtype: str,
) -> None:
    # Final keys are observed after cache lookup, unlike selector decisions.
    # Record inactive parents too so the teacher is observed rather than absent.
    if _wmma_prefill_dispatch_records.get() is not None:
        _record_route_engagement(
            "staged_f32", rows=rows,
            engaged=variant == _Q8_STAGED_F32_VARIANT,
            reason="final dispatch", detail=variant,
        )
    records = _GGUF_LINEAR_DISPATCH_RECORDER.get()
    if records is None:
        return
    records.append(
        {
            "key": {
                "backend": str(backend),
                "layer": str(layer),
                "quant": str(quant),
                "variant": str(variant),
            },
            "abi": str(abi),
            "rows": int(rows),
            "in_features": int(in_features),
            "out_features": int(out_features),
            "activation_dtype": str(activation_dtype),
            "output_dtype": str(output_dtype),
        }
    )


def launch_gguf_linear_decode_rows(
    weight: GGUFDeviceWeight, x_ptr: int, out_ptr: int, rows: int,
    in_features: int, out_features: int, *,
    activation_dtype: str = GGUF_ACTIVATION_F32,
    output_dtype: str = GGUF_OUTPUT_F32,
    reference_rows: int = 1,
    stream: int = 0, runtime=None,
    q8_t16_rowtile_all: bool | None = None,
) -> None:
    """Batch row-independent decode kernels without bypassing parent policy.

    Execute the first reference group through the normal dispatcher. Reuse its
    registered GEMV reduction for the remaining rows, with its original thread
    count. Other variants (including WMMA) keep the scalar group shape: they
    do not declare this independent-row contract. No model identity is used.
    """
    if reference_rows <= 0 or rows <= 0 or rows % reference_rows:
        raise ValueError("independent decode rows must contain whole reference groups")
    input_stride = in_features * (4 if activation_dtype == GGUF_ACTIVATION_F32 else 2)
    output_stride = out_features * (4 if output_dtype == GGUF_OUTPUT_F32 else 2)
    parent_records = _GGUF_LINEAR_DISPATCH_RECORDER.get()
    with record_gguf_linear_dispatch() as records:
        launch_gguf_linear(weight, x_ptr, out_ptr, reference_rows, in_features, out_features,
            activation_dtype=activation_dtype, output_dtype=output_dtype, stream=stream, runtime=runtime,
            q8_t16_rowtile_all=q8_t16_rowtile_all)
    if parent_records is not None:
        parent_records.extend(records)
    remaining = rows - reference_rows
    if not remaining:
        return
    # These existing kernels use one independent row per grid dimension;
    # their reduction and rounding do not depend on the grid's row count.
    independent = {"pack8_gemv_bf16_bf16_out", "pack8_gemv_f32_f32_out",
                   "gemv_bf16_bf16_out", "gemv_f32_f32_out", "f32_hidden_f32_out"}
    record = records[0] if len(records) == 1 else None
    key = record["key"] if record is not None else None
    # The fixed DPP specialization only accepts a single row. Its pack8
    # parent has the same reduction at the specialization's thread count.
    # Keep the first launch (and its trace) intact, batch only the tail.
    if key is not None and key["variant"] == Q8_FIXED_DECODE_VARIANT:
        key = {**key, "variant": "pack8_gemv_f32_f32_out"}
    if (record is None or record["abi"] not in {"raw", "pack8", "dense_bf16"}
            or key["variant"] not in independent):
        for offset in range(reference_rows, rows, reference_rows):
            launch_gguf_linear(weight, x_ptr + offset * input_stride, out_ptr + offset * output_stride,
                reference_rows, in_features, out_features, activation_dtype=activation_dtype,
                output_dtype=output_dtype, stream=stream, runtime=runtime,
                q8_t16_rowtile_all=q8_t16_rowtile_all)
        return
    fn = resolve(**key)
    kwargs = {"stream": stream, "runtime": runtime}
    if record["key"]["variant"] == Q8_FIXED_DECODE_VARIANT:
        threads = Q8_FIXED_DECODE_THREADS[in_features, out_features]
    else:
        threads = _pack8_gemv_decode_threads(rows=reference_rows, out_features=out_features,
            variant=key["variant"], threads=0)
    if threads:
        kwargs["threads"] = threads
    _record_gguf_linear_dispatch(**key, abi=record["abi"], rows=remaining,
        in_features=in_features, out_features=out_features,
        activation_dtype=activation_dtype, output_dtype=output_dtype)
    _LAUNCH_ABI[record["abi"]](fn, weight, x_ptr + reference_rows * input_stride,
        out_ptr + reference_rows * output_stride, remaining, in_features, out_features, kwargs)


# Exact row-independent multi-row owners for speculative block verify. Each
# entry preserves the parent rows=1 decode GEMV reduction bit-for-bit per row:
# either a registered weight-amortized rowtile sibling (rows 2..max) computes
# every row with the identical reduction, or the parent kernel is itself
# row-independent (one independent row per grid slot, reduction unchanged by
# the row count). Verified bit-identical to per-row decode on gfx1151 for Q4_K
# T16 (dense_rowtile) and Q5_K/Q6_K T16 (t16_gemv_decode). Keyed by the parent
# rows=1 registry variant, never by model identity.
_EXACT_VERIFY_ROWTILE_SIBLING = {
    "dense_single_local32_bf16_bf16_out": ("dense_rowtile_gemv_bf16_bf16_out", 8),
    # Raw dense IQ local32 decode parent -> its rows 2-6 sibling, which keeps
    # each row's accumulation bit-identical to the rows=1 owner.
    "local32_gemv_bf16_bf16_out": ("local32_rows_gemv_bf16_bf16_out", 6),
    # Q5_K / Q6_K T16 decode parent -> parent-parity rowtile (bit-identical,
    # weight-amortized). The parent re-reads the weight per row at rows>1
    # (Q5 head 37ms -> 10ms at rows=8 on gfx1151); the rowtile reads once.
    "t16_gemv_decode_bf16_bf16_out": ("t16_gemv_rowtile_bf16_bf16_out", 8),
    "t16_gemv_decode_bf16_f32_out": ("t16_gemv_rowtile_bf16_f32_out", 8),
}
_EXACT_VERIFY_ROW_INDEPENDENT = {
    "t16_gemv_decode_bf16_bf16_out": 64,
    "t16_gemv_decode_bf16_f32_out": 64,
}


def launch_gguf_linear_exact_rows(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    stream: int = 0,
    runtime=None,
) -> None:
    """Batch a verify block with bit-identical per-row decode arithmetic.

    Resolves the rows=1 decode owner, then runs the block through its exact
    row-independent multi-row form: a registered weight-amortized rowtile
    sibling (rows 2..8, chunked) or the same row-independent kernel. Any owner
    without a declared exact multi-row form falls back to sequential rows=1
    launches, so the result is always bit-identical to AR decode -- never a
    silently changed arithmetic. This is the projection primitive for the
    batched-invariant speculative block verify (campaign MUSE-GLIMMER.md P3).
    """
    if rows <= 0:
        raise ValueError("exact verify rows must be positive")
    common = dict(activation_dtype=activation_dtype, output_dtype=output_dtype,
                  backend=backend, stream=stream, runtime=runtime)
    if rows == 1:
        launch_gguf_linear(weight, x_ptr, out_ptr, 1, in_features, out_features, **common)
        return
    parent = resolve_gguf_linear_dispatch(
        weight, activation_dtype=activation_dtype, output_dtype=output_dtype,
        backend=backend, rows=1,
    )
    # A dual-resident weight resolves to the raw contract, but decode reads
    # its tiles. Follow the one-row rewrites, including a caller's explicit
    # pack8 decode override, before looking up the row-independent kernel.
    if parent.abi == "raw":
        parent = _pack8_decode_dispatch(parent, rows=1, out_features=out_features)
        parent = _gemv_decode_dispatch(
            parent, rows=1, use_gemv_decode=_resolve_use_gemv_decode(None),
        )
        parent = _q8_t16_tiles_decode_dispatch(
            parent, weight=weight, rows=1, in_features=in_features, out_features=out_features,
        )
    in_stride = in_features * (4 if activation_dtype == GGUF_ACTIVATION_F32 else 2)
    out_stride = out_features * (4 if output_dtype == GGUF_OUTPUT_F32 else 2)
    kwargs = {"stream": stream, "runtime": runtime}
    sibling = _EXACT_VERIFY_ROWTILE_SIBLING.get(parent.key.variant)
    if sibling is not None:
        rowtile_variant, max_rows = sibling
        key = KernelKey(parent.key.backend, parent.key.layer, parent.key.quant, rowtile_variant)
        if is_registered(key):
            fn = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
            offset = 0
            while offset < rows:
                chunk = min(max_rows, rows - offset)
                if chunk == 1:
                    launch_gguf_linear(
                        weight, x_ptr + offset * in_stride, out_ptr + offset * out_stride,
                        1, in_features, out_features, **common)
                else:
                    _LAUNCH_ABI[parent.abi](
                        fn, weight, x_ptr + offset * in_stride, out_ptr + offset * out_stride,
                        chunk, in_features, out_features, kwargs)
                offset += chunk
            return
    row_independent_max = _EXACT_VERIFY_ROW_INDEPENDENT.get(parent.key.variant)
    if row_independent_max is not None:
        fn = resolve(backend=parent.key.backend, layer=parent.key.layer,
                     quant=parent.key.quant, variant=parent.key.variant)
        offset = 0
        while offset < rows:
            chunk = min(row_independent_max, rows - offset)
            _LAUNCH_ABI[parent.abi](
                fn, weight, x_ptr + offset * in_stride, out_ptr + offset * out_stride,
                chunk, in_features, out_features, kwargs)
            offset += chunk
        return
    for offset in range(rows):
        launch_gguf_linear(
            weight, x_ptr + offset * in_stride, out_ptr + offset * out_stride,
            1, in_features, out_features, **common)


def _source_f16_span_launch_supported(
    *,
    activation_dtype: str,
    output_dtype: str,
    threads: int,
    registered_variant: str | None,
    use_q4_pack8_wmma: bool,
) -> bool:
    """Whether a launch keeps the shape this span owner was resolved for."""

    return (
        activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and int(threads) == 0
        and registered_variant is None
        and not use_q4_pack8_wmma
    )


def _launch_gguf_linear_source_f16_spans(
    spans: SourceF16SlabSpans | None,
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: str,
    output_dtype: str,
    backend: str | None,
    threads: int,
    stream: int,
    libraries: Mapping[str, ctypes.CDLL] | None,
    runtime,
    use_wmma_prefill: bool | None,
    use_gemv_decode: bool | None,
    use_q4_pack8_wmma: bool,
    registered_variant: str | None,
    q8_t16_rowtile_all: bool | None,
) -> bool:
    """Run one packed projection as per-request source-F16 row spans.

    Returns ``False`` when the call is not span-owned, or when no request in
    the slab admits source-F16, so the caller keeps its ordinary launch. On
    ``True`` every row has been completed: either every request ran its own
    changed-arithmetic span, or the unchanged whole-slab strict launch ran
    first and the admitted requests overwrote their own rows.
    """

    if spans is None:
        return False
    if not _source_f16_span_launch_supported(
        activation_dtype=activation_dtype,
        output_dtype=output_dtype,
        threads=threads,
        registered_variant=registered_variant,
        use_q4_pack8_wmma=use_q4_pack8_wmma,
    ):
        return False
    if _t16_f16_rocblas_prefill_session.get() is not None:
        raise ValueError(
            "source-F16 slab spans cannot nest inside a request-local owner scope"
        )
    if int(spans.slab_rows) != int(rows):
        # A projection launched at a row count the span map does not describe
        # (an internal row split, or a below-anchor chunk) keeps today's
        # launch. Substituting the aggregate rows here is exactly the
        # substitution this owner exists to prevent.
        return False
    eligible = tuple(
        span
        for span in spans.spans
        if _source_f16_span_owner_admits(
            span.owner,
            weight=weight,
            backend=backend,
            rows=span.rows,
            in_features=in_features,
            out_features=out_features,
        )
    )
    if not eligible:
        return False

    row_nbytes_x = int(in_features) * DType.BF16.itemsize
    row_nbytes_out = int(out_features) * DType.BF16.itemsize

    def _launch_span(span: SourceF16RowSpan) -> None:
        probe: list[tuple[str, int, int, int]] = []
        probe_token = _source_f16_launch_probe.set(probe)
        try:
            with t16_f16_rocblas_prefill_session(span.owner):
                launch_gguf_linear(
                    weight,
                    int(x_ptr) + int(span.row_start) * row_nbytes_x,
                    int(out_ptr) + int(span.row_start) * row_nbytes_out,
                    int(span.rows),
                    in_features,
                    out_features,
                    activation_dtype=activation_dtype,
                    output_dtype=output_dtype,
                    backend=backend,
                    threads=threads,
                    stream=stream,
                    libraries=libraries,
                    runtime=runtime,
                    use_wmma_prefill=use_wmma_prefill,
                    use_gemv_decode=use_gemv_decode,
                    use_q4_pack8_wmma=use_q4_pack8_wmma,
                    registered_variant=registered_variant,
                    q8_t16_rowtile_all=q8_t16_rowtile_all,
                )
        finally:
            _source_f16_launch_probe.reset(probe_token)
        if not probe:
            raise RuntimeError(
                "source-F16 span launch did not select the request-local owner"
            )

    if len(eligible) != len(spans.spans):
        # Mixed slab: run the unchanged whole-slab strict plan before any
        # changed-arithmetic span overwrites rows, so a request whose own
        # length is out of band keeps exactly today's launch instead of
        # disabling its admitted neighbours.
        _launch_gguf_linear_impl(
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            threads=threads,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            use_q4_pack8_wmma=use_q4_pack8_wmma,
            registered_variant=registered_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
    for span in eligible:
        _launch_span(span)
    return True


def launch_gguf_linear(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    threads: int = 0,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    use_q4_pack8_wmma: bool = False,
    registered_variant: str | None = None,
    q8_t16_rowtile_all: bool | None = None,
) -> None:
    """Launch a GGUF resident linear projection through the kernel registry.

    When a packed prefill slab has bound request spans, each admitted request
    runs its own source-F16 span at its own physical rows and pointer offsets.
    Spans are cleared for the launch body so they cannot leak into the strict
    slab plan or into a nested row-chunk projection.
    """

    spans = _source_f16_slab_spans.get()
    if (spans is None and threads == 0 and registered_variant is None
            and launch_raw_q8_0(((weight, out_ptr, out_features),), x_ptr, rows=rows, width=in_features,
                                activation=activation_dtype, output=output_dtype, backend=backend, stream=stream,
                                runtime=runtime, record=_record_gguf_linear_dispatch)):
        return
    if spans is None:
        _launch_gguf_linear_impl(
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            threads=threads,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            use_q4_pack8_wmma=use_q4_pack8_wmma,
            registered_variant=registered_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
        return
    # Clear the span map for the whole body, including the strict slab plan and
    # any nested row-chunk projection, and restore it afterwards.
    spans_token = _source_f16_slab_spans.set(None)
    try:
        if _launch_gguf_linear_source_f16_spans(
            spans,
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            threads=threads,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            use_q4_pack8_wmma=use_q4_pack8_wmma,
            registered_variant=registered_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        ):
            return
        _launch_gguf_linear_impl(
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            threads=threads,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            use_q4_pack8_wmma=use_q4_pack8_wmma,
            registered_variant=registered_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
    finally:
        _source_f16_slab_spans.reset(spans_token)


def _launch_gguf_linear_impl(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    threads: int = 0,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    use_q4_pack8_wmma: bool = False,
    registered_variant: str | None = None,
    q8_t16_rowtile_all: bool | None = None,
) -> None:
    """Launch one GGUF resident linear projection without span segmentation.

    Hidden projections use ``output_dtype='bf16'``. The tied Q6_K lm-head path
    uses ``output_dtype='f32'`` to produce logits.

    When ``rows > 1`` and the raw-layout quant has a WMMA prefill kernel
    registered (currently ``gguf_q8_0`` and raw ``gguf_q4_k``), the dispatch
    rewrites to the ``wmma_prefill_*`` family if any of these is true. The same
    opt-in selects the registered arithmetic-preserving resident-pack8 tile8x8
    leaf for populated Q4_K chunks (rows >= 512):

    * ``use_wmma_prefill=True`` is passed explicitly,
    * a runner has called :func:`set_wmma_prefill_enabled` with ``True``,
    * the env var ``HIPENGINE_GGUF_WMMA_PREFILL`` is set.

    Otherwise aligned raw-Q8 BF16 projections use the exact pack8/row-tiled
    schedule selected for their row and output shape; other inputs retain the
    existing decode-shaped ``prefill_*`` aliases.
    """

    resolved_backend = _weight_backend(weight, backend=backend)
    pair = _wide_f16_activation_pair.get()
    if pair is not None and pair.valid and _owns_wide_f16_pair(pair):
        if activation_dtype != GGUF_ACTIVATION_F32 or output_dtype != GGUF_OUTPUT_F32:
            _invalidate_wide_f16_pair()
        else:
            expected = pair.consumers[min(pair.accepted, 1)]
            _match_wide_f16_pair(weight, x_ptr, out_ptr, rows, in_features, out_features,
                key=expected.key, stream=stream, runtime=runtime)
    split_row_chunk = (
        _native_split_row_chunk(
            weight,
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        if activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and threads == 0
        and not use_q4_pack8_wmma
        and registered_variant is None
        else None
    )
    if split_row_chunk is not None:
        element_nbytes = DType.BF16.itemsize
        for row_start in range(0, rows, split_row_chunk):
            launch_gguf_linear(
                weight,
                x_ptr + row_start * in_features * element_nbytes,
                out_ptr + row_start * out_features * element_nbytes,
                split_row_chunk,
                in_features,
                out_features,
                activation_dtype=activation_dtype,
                output_dtype=output_dtype,
                backend=resolved_backend,
                stream=stream,
                libraries=libraries,
                runtime=runtime,
                use_wmma_prefill=use_wmma_prefill,
                use_gemv_decode=use_gemv_decode,
            )
        return
    true_rowtile_dispatch = (
        _target_verifier_true_rowtile_variant(
            weight,
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        if activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and threads == 0
        and not use_q4_pack8_wmma
        and registered_variant is None
        else None
    )
    if true_rowtile_dispatch is not None:
        fn = resolve(
            backend=true_rowtile_dispatch.key.backend,
            layer=true_rowtile_dispatch.key.layer,
            quant=true_rowtile_dispatch.key.quant,
            variant=true_rowtile_dispatch.key.variant,
        )
        library = None
        if libraries is not None:
            library = libraries.get(
                f"{true_rowtile_dispatch.key.quant}:"
                f"{true_rowtile_dispatch.key.variant}",
                libraries.get(true_rowtile_dispatch.key.quant),
            )
        kwargs = {"stream": stream, "runtime": runtime}
        if library is not None:
            kwargs["library"] = library
        _LAUNCH_ABI[true_rowtile_dispatch.abi](
            fn,
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            kwargs,
        )
        return
    native_rowtile_groups = (
        _native_rowtile_chunk_groups(
            weight,
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        if activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and threads == 0
        and not use_q4_pack8_wmma
        and registered_variant is None
        else None
    )
    if native_rowtile_groups is not None:
        element_nbytes = DType.BF16.itemsize
        token = _target_verifier_rowtile_chunk_child_enabled.set(True)
        try:
            for chunk_rows, row_base in native_rowtile_groups:
                launch_gguf_linear(
                    weight,
                    x_ptr + row_base * in_features * element_nbytes,
                    out_ptr + row_base * out_features * element_nbytes,
                    chunk_rows,
                    in_features,
                    out_features,
                    activation_dtype=activation_dtype,
                    output_dtype=output_dtype,
                    backend=resolved_backend,
                    stream=stream,
                    libraries=libraries,
                    runtime=runtime,
                    use_wmma_prefill=use_wmma_prefill,
                    use_gemv_decode=use_gemv_decode,
                )
        finally:
            _target_verifier_rowtile_chunk_child_enabled.reset(token)
        return
    f_gemv = _resolve_use_gemv_decode(use_gemv_decode)
    use_wmma = _resolve_use_wmma_prefill(use_wmma_prefill)
    wmma_filter = _wmma_prefill_weight_filter.get()
    if use_wmma and wmma_filter is not None:
        use_wmma = bool(wmma_filter(weight))
    f_rowtile = (not use_wmma) and _resolve_use_q4k_rowtile(None)
    _record_selector(
        "q4k_rowtile",
        rows=rows,
        active=bool(f_rowtile),
        detail={"use_wmma": bool(use_wmma)},
    )
    # ``use_wmma`` appears in this guard, and this is a *decode* path: it is
    # reached at rows 2-8, which the WMMA prefill route refuses. So binding the
    # WMMA route silently turns this session off, and a gate measuring the WMMA
    # env surface reports the resulting drift as the route's. Record the decision
    # and name ``use_wmma`` as the blocker when it is the one that blocked it.
    _record_selector(
        "native_batch_decode_session",
        rows=rows,
        active=bool(
            _native_batch_decode_session_enabled
            and (2 <= rows <= 8)
            and not use_q4_pack8_wmma
            and registered_variant is None
            and threads == 0
            and activation_dtype == GGUF_ACTIVATION_BF16
            and output_dtype == GGUF_OUTPUT_BF16
        ),
        detail={
            "use_wmma_blocked": bool(use_wmma),
            "in_row_window": bool(2 <= rows <= 8),
            "session_enabled": bool(_native_batch_decode_session_enabled),
        },
    )
    if (
        _native_batch_decode_session_enabled
        and (2 <= rows <= 8)
        and not use_wmma
        and not use_q4_pack8_wmma
        and registered_variant is None
        and threads == 0
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and launch_gguf_q4_t16_sidecar_decode(
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            backend=resolved_backend,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
        )
    ):
        return
    raw_k_rowbatch = _raw_k_prefill_rowbatch.get()
    if raw_k_rowbatch is None:
        # No execution owner selected a raw-Q5/Q6 prefill slab. Fall back to
        # the backend package's qualified default when it declares one, so
        # raw-resident Q5/Q6 prefill routes through the fixed row-reuse
        # kernels instead of the per-row generic prefill path. An owner that
        # explicitly selected 0 keeps its disabled choice.
        if backend_package_capability(
            resolved_backend, "GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED", False
        ):
            package_rowbatch = backend_package_capability(
                resolved_backend, "GGUF_RAW_K_PREFILL_ROWBATCH", 0
            )
            if int(package_rowbatch) in _RAW_K_PREFILL_ROWBATCHES - {0}:
                raw_k_rowbatch = int(package_rowbatch)
    raw_k_variant = raw_k_prefill_variant()
    if _raw_k_prefill_variant.get() is None:
        # Same fallback as the row-slab size: when no execution owner picked a
        # raw-Q5/Q6 prefill geometry, use the backend package's declared
        # variant (gfx1100-family declares "coltile") instead of the plain
        # rowbatch default, so non-Laguna owners reach the same qualified
        # coltile4_rowbatch8 route.
        package_variant = backend_package_capability(
            resolved_backend, "GGUF_RAW_K_PREFILL_VARIANT", None
        )
        if str(package_variant) in _RAW_K_PREFILL_VARIANTS:
            raw_k_variant = str(package_variant)
    mmq_session = _q8_mmq_prefill_session.get()
    q5_raw_mmq_session = _q5_raw_mmq_target_session.get()
    f32_ordered_session = _f32_ordered_prefill_session.get()
    # Capture the raw sidecar pointer itself, not a declared-allocation proxy.
    # The raw-pointer-keyed resident Q5 plane lookup and the raw-K dispatch
    # family read this exact pointer, so the memo key below must vary with it.
    # Gating on ``spec.allocation_names`` (declared on five concrete spec types
    # and no common base) made the key constant ``None`` for any spec that does
    # not declare the attribute, so a resident plane selected for one raw
    # pointer was reused for a second pointer that has no plane -- the dispatch
    # then launched the resident wrapper and failed closed on the missing plane.
    # An absent ``raw`` allocation still means no raw pointer, as before.
    try:
        raw_weight_ptr: int | None = int(weight.allocation("raw").tensor.ptr)
    except KeyError:
        raw_weight_ptr = None
    has_raw_weight_sidecar = raw_weight_ptr is not None and raw_weight_ptr > 0
    # The pre-converted f16 prefill operand is a second weight allocation, and
    # the rewrite that consumes it is selected by its presence *and* its shape.
    # Both belong in the key for the same reason the raw sidecar pointer does:
    # the memo is process-global and keyed on the launch shape, so without them
    # a second weight -- or a second runner whose owner skipped the operand, a
    # supported outcome -- would replay a dispatch that reads an allocation it
    # does not have.
    f16w_sidecar = _weight_f16w_sidecar(weight)
    # The wide route's decision depends on an enable flag, a layer scope, and
    # which layer owns this weight. All three must be in the memoization key or
    # the first resolution for a shape is replayed for every layer and the
    # scope becomes an artifact of cache-fill order rather than a contract.
    _dense_wide_enabled = _q8_dense_wide_enabled()
    _dense_wide_scope = _q8_dense_wide_layers() if _dense_wide_enabled else None
    _dense_wide_key = (
        _dense_wide_enabled,
        _dense_wide_scope,
        _weight_layer_index(weight) if _dense_wide_scope is not None else None,
    )
    # Same contract for the staged-f32 route, and it is load-bearing for a
    # different reason: its two arms are the same shapes with the same weight
    # pointers and differ only in this selector, so a key that omits it lets the
    # teacher arm's exact-chain dispatch be replayed for the candidate arm. The
    # measured symptom is not a wrong answer but a *silent* one - bit-identical
    # candidate/teacher logits and a KL of exactly zero, which reads as a
    # flawless pass. The layer index is in the key for the reason above: without
    # it the scope becomes an artifact of cache-fill order.
    _staged_f32_scope = _q8_staged_f32_layers()
    _staged_f32_key = (
        _staged_f32_scope,
        _weight_layer_index(weight) if _staged_f32_scope is not None else None,
    )
    # WMMA's layer filter is a separate decision input from use_wmma. Include
    # its scope and owning layer so a cached dispatch cannot cross scopes.
    # This omission was a latent defect, not the cause of the historical WMMA
    # false pass: dense-wide overrode both comparison arms. The gate now clears
    # the competing route separately. See WMMA-ROUTE-FALSE-PASS.md under
    # benchmarks/results/2026-09-29-q8-staged-f32-dense-prefill-layers-gate/.
    _wmma_scope = _q8_wmma_layers_bound_scope()
    _wmma_scope_key = (
        _wmma_scope,
        _weight_layer_index(weight) if not _wmma_scope.is_empty else None,
    )
    fixed_q8_decode = False
    if rows == 1 and registered_variant is None and activation_dtype == output_dtype == "f32":
        fixed_threads = Q8_FIXED_DECODE_THREADS.get((in_features, out_features))
        if fixed_threads is not None:
            effective_threads = threads or _pack8_gemv_decode_threads(
                rows=rows, out_features=out_features, variant="pack8_gemv_f32_f32_out",
            ) or 128
            fixed_q8_decode = effective_threads == fixed_threads
    c1_variant = (
        pack8_c1_variant(resolved_backend, rows, in_features)
        if not threads and registered_variant is None and not _pack8_gemv_exact_threads.get()
        else None
    )
    cache_key = (
        generation(),
        c1_variant,
        fixed_q8_decode,
        _dense_wide_key,
        _staged_f32_key,
        _wmma_scope_key,
        weight.spec.layout,
        weight.spec.quant_key,
        rows,
        in_features,
        out_features,
        activation_dtype,
        output_dtype,
        resolved_backend,
        f_gemv,
        use_wmma,
        f_rowtile,
        raw_k_rowbatch,
        raw_k_variant,
        # Read by ``_raw_k_coltile_pipelined_dispatch``; without it in the key a
        # flag flip inside one process would replay the other arm's leaf.
        _q8_dpp_reduction_raw(),
        bool(use_q4_pack8_wmma),
        _q4_pack8_wmma_bulk_raw() != "0",
        _pack8_moe_prefill.get(),
        registered_variant,
        bool(_native_batch_decode_session_enabled),
        None if mmq_session is None else mmq_session.cache_token,
        None if q5_raw_mmq_session is None else q5_raw_mmq_session.cache_token,
        None if f32_ordered_session is None else f32_ordered_session.cache_token,
        (
            None
            if (t16_f16_session := _t16_f16_rocblas_prefill_session.get())
            is None
            else t16_f16_session.cache_token
        ),
        (
            None
            if (q6_integer_workspace := q6_dense_integer_mmq_workspace())
            is None
            else id(q6_integer_workspace)
        ),
        _iq_dense_dispatch_cache_state(),
        raw_weight_ptr,
        has_raw_weight_sidecar,
        f16w_sidecar,
        _dense_f16_gemm_variants.get(),
        threads not in (None, 0, 256),
        production_profile_enabled(),
        production_or_unprofiled_enabled(),
        _target_verifier_rowtile_session_enabled.get(),
        _target_verifier_production_q4_rowtile_session_enabled.get(),
        _target_verifier_rowtile_chunk_child_enabled.get(),
        _q8_t16_verifier_decode.get(),
        _dense_small_n_session_enabled.get(),
        _window_decode_enabled.get(),
        threads is None or int(threads) in (0, 32),
    )
    cached = _DISPATCH_RESOLVE_CACHE.get(cache_key)
    if cached is None:
        dispatch = resolve_gguf_linear_dispatch(
            weight,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=resolved_backend,
            rows=rows,
        )
        # This must precede MMQ, pack8, and raw-rowbatch rewrites. Those
        # selectors legitimately consume the exact parent for other shapes,
        # but they otherwise make the wide route unreachable for short pieces of a prompt.
        if rows <= 256 and _q8_dense_wide_enabled():
            dispatch = _q8_dense_wide_dispatch(
                dispatch,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                weight=weight,
            )
        dispatch = _pack8_decode_dispatch(dispatch, rows=rows, out_features=out_features)
        dispatch = _gemv_decode_dispatch(
            dispatch,
            rows=rows,
            use_gemv_decode=f_gemv,
            threads=threads,
        )
        dispatch = _window_decode_dispatch(
            dispatch, rows=rows, in_features=in_features, out_features=out_features)
        dispatch = _registered_variant_dispatch(
            dispatch,
            rows=rows,
            variant=registered_variant,
        )
        dispatch = _q8_t16_tiles_decode_dispatch(
            dispatch,
            weight=weight,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _q4_t16_dense_native_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _t16_c1_variant_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _native_batch_decode_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _q6_planar_rowtile_dispatch(
            dispatch,
            rows=rows,
            use_wmma=use_wmma,
        )
        # The small-B row-tile path is the weight-amortized replacement for the
        # per-row (non-WMMA) prefill alias. It does not override an explicit WMMA
        # opt-in: only fires when WMMA is off (e.g. the small-B target verifier).
        dispatch = _wmma_prefill_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            use_wmma=use_wmma,
        )
        dispatch = _q8_t16_tiles_prefill_dispatch(
            dispatch, weight=weight, rows=rows,
            in_features=in_features, out_features=out_features,
        )
        dispatch = _q8_t16_tiles_small_rows_dispatch(
            dispatch, weight=weight, rows=rows,
            in_features=in_features, out_features=out_features,
        )
        # After the small-row GEMV, so only a launch that stayed on the
        # wide-wave WMMA variant can take the weight's owned f16 operand.
        dispatch = _q8_t16_f16w_prefill_dispatch(
            dispatch, weight=weight, rows=rows,
            in_features=in_features, out_features=out_features,
        )
        dispatch = _large_prefill_m256_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            threads=threads,
            enabled=_pack8_moe_prefill.get(),
        )
        dispatch = _q6_t16_f16_rocblas_prefill_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _q6_integer_mmq_prefill_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _pack8_exact_prefill_dispatch(
            dispatch,
            rows=rows,
            enabled=use_wmma and not use_q4_pack8_wmma,
            shape=(in_features, out_features),
        )
        dispatch = _dense_bf16_rowtile_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            enabled=not use_wmma,
            native_batch=_native_batch_decode_session_enabled,
        )
        dispatch = _dense_f16_gemm_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            threads=threads,
        )
        dispatch = _dense_small_n_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            threads=threads,
        )
        dispatch = _dense_bf16_wmma_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            enabled=(
                use_wmma
                and _cumulative_prefill_enabled(0)
                and bool(
                    backend_package_capability(
                        resolved_backend,
                        "GGUF_DENSE_BF16_WMMA_BULK_PREFILL",
                        False,
                    )
                )
                and _backend_prefill_shape_is_qualified(
                    resolved_backend,
                    "GGUF_DENSE_BF16_WMMA_BULK_PREFILL_SHAPES",
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                )
            ),
        )
        dispatch = _pack8_rowtile_dispatch(
            dispatch,
            rows=rows,
            use_rowtile=f_rowtile and not use_q4_pack8_wmma,
            native_batch=_native_batch_decode_session_enabled,
        )
        dispatch = _q8_mmq_prefill_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        dispatch = _exact_q8_prefill_dispatch(
            dispatch,
            rows=rows,
            out_features=out_features,
        )
        dispatch = _rowtile_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            use_rowtile=f_rowtile,
        )
        dispatch = _raw_k_f32_ordered_prefill_dispatch(
            dispatch,
            rows=rows,
            weight=weight,
            in_features=in_features,
            out_features=out_features,
        )
        # None is unbound; an explicit zero keeps the scalar rollback and
        # occupies a separate dispatch-cache entry.
        if raw_k_rowbatch is None and raw_k_variant == "rowbatch":
            dispatch = _raw_k_prefill_default(
                dispatch, rows=rows, in_features=in_features, out_features=out_features,
                use_wmma=use_wmma,
            )
        else:
            dispatch = _raw_k_prefill_rowbatch_dispatch(
                dispatch,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                row_batch=raw_k_rowbatch or 0,
                variant=_raw_k_base_geometry(raw_k_variant),
            )
        dispatch = _raw_k_wave_scale_dispatch(
            dispatch, enabled=raw_k_variant in _RAW_K_WAVE_SCALE_VARIANTS)
        dispatch = _q8_dense_wide_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            weight=weight,
        )
        dispatch = _iq_dense_prefill_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            slot_path=getattr(getattr(weight, "spec", None), "slot_path", None),
        )
        dispatch = _iq_dense_decode_dispatch(
            dispatch,
            rows=rows,
            out_features=out_features,
            slot_path=getattr(getattr(weight, "spec", None), "slot_path", None),
        )
        dispatch = _q4_pack8_wmma_dispatch(
            dispatch,
            rows=rows,
            enabled=(
                use_q4_pack8_wmma
                or (
                    use_wmma
                    and bool(
                        backend_package_capability(
                            resolved_backend,
                            "GGUF_Q4_PACK8_WMMA_BULK_PREFILL",
                            False,
                        )
                    )
                    and _cumulative_prefill_enabled(3)
                    and (
                        _backend_prefill_shape_is_qualified(
                            resolved_backend, "GGUF_Q4_PACK8_WMMA_BULK_PREFILL_SHAPES",
                            rows=rows, in_features=in_features, out_features=out_features,
                        )
                        or (_pack8_moe_prefill.get() and (
                            _backend_prefill_shape_is_qualified(
                                resolved_backend, "GGUF_Q4_PACK8_MOE_WMMA_SHAPES",
                                rows=rows, in_features=in_features, out_features=out_features,
                            )
                            or _backend_prefill_shape_range_is_qualified(
                                resolved_backend, "GGUF_Q4_PACK8_MOE_WMMA_MIN_ROWS_BY_SHAPE",
                                rows=rows, in_features=in_features, out_features=out_features,
                            )
                        ))
                    )
                )
            ),
        )
        dispatch = _q5_raw_mmq_target_dispatch(
            dispatch,
            weight=weight,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        # Last, so every route keeps the parent it already matches on: only the
        # leaf kernel of the exact Q8/F32 coltile scope is replaced.
        dispatch = _raw_k_coltile_pipelined_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        # After the pipelined leaf, so an opt-in staged-f32 scope replaces it.
        # Off unless explicitly bound, and it never claims a dispatch the exact
        # chain would otherwise own. See the docstring for the gate it owes.
        dispatch = _raw_k_staged_f32_dispatch(dispatch, weight=weight)
        if c1_variant and dispatch.key == KernelKey(
            resolved_backend, "linear", "gguf_q4_k", "pack8_bf16_bf16_out"
        ):
            dispatch = GGUFLinearDispatch(replace(dispatch.key, variant=c1_variant), dispatch.abi)
        if fixed_q8_decode and dispatch.abi == "raw" and (
            dispatch.key.layer, dispatch.key.quant, dispatch.key.variant
        ) == ("linear", "gguf_q8_0", "pack8_gemv_f32_f32_out"):
            candidate = replace(dispatch.key, variant=Q8_FIXED_DECODE_VARIANT)
            if is_registered(candidate):
                dispatch = GGUFLinearDispatch(candidate, dispatch.abi)
        _ensure_linear_kernel_registered(dispatch.key)
        fn = resolve(
            backend=dispatch.key.backend,
            layer=dispatch.key.layer,
            quant=dispatch.key.quant,
            variant=dispatch.key.variant,
        )
        cached = (
            dispatch.abi,
            fn,
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            dispatch.key.variant,
        )
        _DISPATCH_RESOLVE_CACHE[cache_key] = cached
    abi, fn, dispatch_backend, layer, quant, variant = cached
    if abi == "raw" and registered_variant is None and not threads:
        unpack = _dense_unpack_kernel(
            KernelKey(dispatch_backend, layer, quant, variant),
            rows=rows, in_features=in_features, out_features=out_features,
        )
        if unpack is not None:
            kernel, (work_ptr, work_nbytes) = unpack
            _invalidate_wide_f16_pair()
            _record_gguf_linear_dispatch(
                backend=dispatch_backend, layer=layer, quant=quant, variant=DENSE_UNPACK_VARIANT,
                abi=abi, rows=rows, in_features=in_features, out_features=out_features,
                activation_dtype=activation_dtype, output_dtype=output_dtype,
            )
            _LAUNCH_ABI[abi](
                kernel, weight, x_ptr, out_ptr, rows, in_features, out_features,
                {"stream": stream, "runtime": runtime, "workspace_ptr": work_ptr,
                 "workspace_nbytes": work_nbytes},
            )
            return
    # Only split the scalar F32 fallback. Keep specialized projections and
    # explicit variants intact. Resolve children normally so telemetry and
    # variant-scoped libraries describe the kernels that actually launch.
    if (
        f_rowtile and abi == "raw" and variant == "prefill_f32_f32_out"
        and registered_variant is None and not threads and out_features % 8 == 0
    ):
        groups = _batch_rowtile_groups(rows)
        if groups is not None:
            parent = GGUFLinearDispatch(KernelKey(dispatch_backend, layer, quant, variant), abi)
            child = _rowtile_dispatch(
                parent, rows=groups[0][0], in_features=in_features, use_rowtile=True,
            )
            wide = _batch_wide_kernel(parent.key, in_features, out_features)
            if wide is not None:
                child, groups = GGUFLinearDispatch(wide, abi), [(rows, 0)]
            if child != parent and is_registered(child.key):
                tile = resolve(
                    backend=dispatch_backend, layer=layer, quant=quant, variant=child.key.variant,
                )
                tile_kwargs = {"stream": stream, "runtime": runtime}
                tile_library = _variant_scoped_library(libraries, child.key)
                if tile_library is not None:
                    tile_kwargs["library"] = tile_library
                _invalidate_wide_f16_pair()
                for count, base in groups:
                    _record_gguf_linear_dispatch(
                        backend=dispatch_backend, layer=layer, quant=quant, variant=child.key.variant,
                        abi=abi, rows=count, in_features=in_features, out_features=out_features,
                        activation_dtype=activation_dtype, output_dtype=output_dtype,
                    )
                    _LAUNCH_ABI[abi](
                        tile, weight, x_ptr + base * in_features * 4, out_ptr + base * out_features * 4,
                        count, in_features, out_features, tile_kwargs,
                    )
                return
    iq_staged_variant = None
    if (
        abi == "raw"
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and prefill_f16_staging_workspace() is not None
    ):
        iq_staged_variant = _iq_prefill_f16_staged_variant(
            dispatch_backend, layer, quant, variant, rows, in_features, out_features,
        )
    _record_gguf_linear_dispatch(
        backend=dispatch_backend,
        layer=layer,
        quant=quant,
        variant=iq_staged_variant or variant,
        abi=abi,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        activation_dtype=activation_dtype,
        output_dtype=output_dtype,
    )
    if abi != "raw":
        _invalidate_wide_f16_pair()
    library = None
    if libraries is not None:
        library = _variant_scoped_library(
            libraries, KernelKey(resolved_backend, "linear", quant, variant)
        )
    kwargs = {"stream": stream, "runtime": runtime}
    if abi == "t16" and quant == "gguf_q8_0_t16_v1":
        q8_t16_threads = _resolve_q8_t16_threads(threads)
        if q8_t16_threads:
            kwargs["threads"] = q8_t16_threads
    elif threads:
        kwargs["threads"] = threads
    else:
        wide_threads = _pack8_gemv_decode_threads(
            rows=rows,
            out_features=out_features,
            variant=variant,
            threads=threads,
        )
        if wide_threads and abi != "wmma_raw":
            kwargs["threads"] = wide_threads
    if library is not None:
        kwargs["library"] = library
    shape_rowtile_variant = (
        _q8_t16_shape_rowtile_variant(
            resolved_backend, rows=rows, in_features=in_features,
            out_features=out_features, threads=threads,
        )
        if abi == "t16" and quant == "gguf_q8_0_t16_v1"
        and variant != _Q8_T16_SMALL_BATCH_VARIANT
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        else None
    )
    if shape_rowtile_variant is not None:
        shape_key = KernelKey(resolved_backend, "linear", quant, shape_rowtile_variant)
        _ensure_linear_kernel_registered(shape_key)
        shape_fn = resolve(
            backend=shape_key.backend, layer=shape_key.layer,
            quant=shape_key.quant, variant=shape_key.variant,
        )
        if libraries is not None:
            shape_library = _variant_scoped_library(libraries, shape_key)
            kwargs.pop("library", None)
            if shape_library is not None:
                kwargs["library"] = shape_library
        shape_fn(
            x_ptr, weight.allocation("tiles").tensor.ptr, out_ptr,
            rows, in_features, out_features,
            threads=_Q8_T16_ROWTILE_THREADS, **kwargs,
        )
        return
    if (
        abi == "t16"
        and quant == "gguf_q8_0_t16_v1"
        and variant != _Q8_T16_SMALL_BATCH_VARIANT
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and _use_q8_t16_all_rowtile(
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            threads=threads,
            rowtile_all=q8_t16_rowtile_all,
        )
    ):
        gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out(
            x_ptr,
            weight.allocation("tiles").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            threads=_Q8_T16_ROWTILE_THREADS,
            **kwargs,
        )
        return
    if (
        prefill_f16_staging_enabled()
        and abi == "t16"
        and quant in _PREFILL_F16_STAGING_QUANTS
        and variant == _PREFILL_F16_STAGING_SOURCE_VARIANT
        and not _t16_f16_staging_excluded(
            resolved_backend,
            quant=quant,
            rows=int(rows),
            in_features=int(in_features),
            out_features=int(out_features),
        )
        and _PREFILL_F16_STAGING_MIN_ROWS <= int(rows)
        <= PREFILL_F16_STAGING_MAX_ROWS
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
    ):
        if _launch_prefill_f16_staged(
            fn,
            weight,
            x_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            kwargs,
            backend=resolved_backend,
            quant=quant,
            layer=layer,
            runtime=runtime,
        ):
            return
    if iq_staged_variant is not None:
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_fp16

        workspace = prefill_f16_staging_workspace()
        key = KernelKey(dispatch_backend, layer, quant, iq_staged_variant)
        sibling = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
        stage_ptr = int(workspace.ptr)
        _invalidate_wide_f16_pair()
        bf16_to_fp16(
            x_ptr, stage_ptr, rows * in_features, stream=stream, runtime=runtime,
            library=workspace.cast_library,
        )
        _LAUNCH_ABI[abi](
            sibling, weight, stage_ptr, out_ptr, rows, in_features, out_features,
            {"stream": stream, "runtime": runtime,
             "library": _variant_scoped_library(libraries, key, fallback_keys=())},
        )
        return
    if abi == "raw" and _launch_dense_wide_f16_staged(
        fn,
        weight,
        x_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        kwargs,
        backend=resolved_backend,
        quant=quant,
        layer=layer,
        variant=variant,
        runtime=runtime,
        libraries=libraries,
    ):
        return
    _invalidate_wide_f16_pair()
    _LAUNCH_ABI[abi](fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs)


def _q4_t16_sidecar_allocation(
    weight: GGUFDeviceWeight,
    *,
    rows: int,
    allow_r3plus_at_row2: bool = False,
):
    """Resolve canonical Q4T16 tiles or a legacy sidecar at its row floor."""

    if weight.spec.quant_key == "gguf_q4_k_t16_v1":
        try:
            return weight.allocation("tiles")
        except KeyError:
            return None
    for allocation_name, min_rows in (
        (Q4_T16_DECODE_TILES, 1),
        (Q4_T16_DECODE_TILES_R3PLUS, 3),
    ):
        if (
            rows < min_rows
            and not (
                allow_r3plus_at_row2
                and rows == 2
                and allocation_name == Q4_T16_DECODE_TILES_R3PLUS
            )
        ):
            continue
        try:
            return weight.allocation(allocation_name)
        except KeyError:
            pass
    return None


def _q4_t16_sidecar_decode_variants(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    backend: str | None = None,
    canonical: bool = False,
) -> tuple[str, ...]:
    """Rank exact rowtile variants by measured backend shape policy."""

    if rows == 1:
        return ("dense_single_local32_bf16_bf16_out",)
    if not 2 <= rows <= 8:
        return ()
    shape = (in_features, out_features)
    if rows <= 4 and shape in _Q4_T16_COL4_ALL_ROWS_SHAPES:
        variants = (
            "dense_rowtile_col4_bf16_bf16_out",
            "dense_rowtile_bf16_bf16_out",
        )
    else:
        variants = ("dense_rowtile_bf16_bf16_out",)
    if backend is None:
        return variants
    rowtile_variants = backend_package_capability(
        backend,
        "GGUF_T16_NATIVE_ROWTILE_VARIANTS_BY_QUANT",
        {},
    )
    variant_policy = (
        rowtile_variants.get("gguf_q4_k_t16_v1")
        if isinstance(rowtile_variants, Mapping)
        else None
    )
    if canonical and not (
        isinstance(variant_policy, Mapping)
        and bool(variant_policy.get("canonical", False))
    ):
        return variants
    if isinstance(variant_policy, Mapping):
        enabled_env = variant_policy.get("enabled_env")
        if isinstance(enabled_env, str) and enabled_env:
            enabled_default = bool(variant_policy.get("enabled_default", False))
            cache_key = (enabled_env, enabled_default)
            enabled = _rowtile_variant_policy_env_cache.get(cache_key)
            if enabled is None:
                raw = os.environ.get(
                    enabled_env,
                    "1" if enabled_default else "0",
                ).strip().lower()
                if raw in {"1", "true", "yes", "on"}:
                    enabled = True
                elif raw in {"0", "false", "no", "off"}:
                    enabled = False
                else:
                    raise ValueError(f"{enabled_env} must be a boolean value")
                _rowtile_variant_policy_env_cache[cache_key] = enabled
            if not enabled:
                return variants
    shapes = (
        variant_policy.get("shapes", {})
        if isinstance(variant_policy, Mapping)
        else {}
    )
    rows_by_shape = (
        variant_policy.get("rows_by_shape", {})
        if isinstance(variant_policy, Mapping)
        else {}
    )
    preferred = shapes.get(shape) if isinstance(shapes, Mapping) else None
    allowed_rows = (
        rows_by_shape.get(shape, (8,))
        if isinstance(rows_by_shape, Mapping)
        else (8,)
    )
    if isinstance(preferred, str) and preferred and int(rows) in allowed_rows:
        return (preferred, *variants)
    return variants


def _target_verifier_production_q4_rowtile_scope_enabled(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    if (
        not _target_verifier_production_q4_rowtile_session_enabled.get()
        or dispatch.abi != "t16"
        or dispatch.key.quant != "gguf_q4_k_t16_v1"
    ):
        return False
    admitted_rows = backend_package_capability(
        dispatch.key.backend,
        "GGUF_T16_TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_ROWS",
        (),
    )
    shapes = backend_package_capability(
        dispatch.key.backend,
        "GGUF_T16_TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_SHAPES",
        (),
    )
    try:
        row_admitted = int(rows) in admitted_rows or bool(
            _target_verifier_rowtile_chunk_child_enabled.get()
            and 2 <= int(rows) <= _ROWTILE_MAX_ROWS
        )
        return row_admitted and (
            int(in_features),
            int(out_features),
        ) in shapes
    except TypeError:
        return False


_Q5_T16_DENSE_DUAL_SILU_ROW_VARIANTS = (
    (257, "dense_dual_wmma_prefill_bf16_bf16_out"),
    (129, "dense_dual_wmma_prefill_row128_bf16_bf16_out"),
    (65, "dense_dual_wmma_prefill_row64_bf16_bf16_out"),
    (33, "dense_dual_wmma_prefill_row48_bf16_bf16_out"),
    (2, "dense_dual_wmma_prefill_row32_bf16_bf16_out"),
)
# Every variant above is a WMMA *prefill* owner whose block owns a fixed
# 32/48/64/128/256-row tile, so its cost is the tile, not the caller's rows.
# The table is built so each entry's tile matches its own minimum rows - except
# the last one, whose tile is 32 rows while its minimum is 2. At the verifier
# row band (2-4) that entry runs a 32-row WMMA tile to produce 3 rows, which
# measured 193 GB/s against 410 GB/s for the t16 rowtile owner the two singles
# already use for every other Q5_K tensor on the same model and the same step.
# The pair path therefore declines below a full tile and lets the two singles
# take their normal verifier-row owner.
_Q5_T16_DENSE_DUAL_SILU_MIN_TILE_ROWS = 32


def _q5_t16_dense_pair_silu_variant(
    rows: int,
    *,
    backend: str | None = None,
    in_features: int = 0,
    out_features: int = 0,
) -> str | None:
    """Row-qualified Q5T16 gate/up dual fused-SiLU owner, if any.

    Below one full row tile, keep the two-singles verifier path.
    """

    if int(rows) < _Q5_T16_DENSE_DUAL_SILU_MIN_TILE_ROWS:
        return None
    if backend is not None:
        row_band = backend_package_capability(
            backend, "GGUF_Q5_T16_DENSE_DUAL_SILU_ROW256_BANDS", {}
        ).get((in_features, out_features))
        if row_band is not None and row_band[0] <= rows <= row_band[1]:
            return "dense_dual_wmma_prefill_bf16_bf16_out"
    for min_rows, variant in _Q5_T16_DENSE_DUAL_SILU_ROW_VARIANTS:
        if rows >= min_rows:
            return variant
    return None


def _q4_t16_dense_native_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select the quant-qualified small-row leaf for a Q4T16 owner."""

    max_rows = int(
        _Q4_T16_DENSE_ROWTILE_MAX_ROWS_BY_QUANT.get(
            dispatch.key.quant,
            0,
        )
    )
    verifier_candidate = _target_verifier_production_q4_rowtile_scope_enabled(
        dispatch,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    if (
        not (_native_batch_decode_session_enabled or verifier_candidate)
        or dispatch.abi != "t16"
        or not 2 <= rows <= max_rows
    ):
        return dispatch
    for variant in _q4_t16_sidecar_decode_variants(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        backend=dispatch.key.backend,
        canonical=True,
    ):
        key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            variant,
        )
        _ensure_linear_kernel_registered(key)
        if is_registered(key):
            return GGUFLinearDispatch(key, dispatch.abi)
    return dispatch


def launch_gguf_q4_t16_sidecar_decode(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    enabled: bool = True,
) -> bool:
    """Launch an exact Q4T16 c1 or measured rows-2-4 resident owner."""

    if not enabled or weight.spec.quant_key not in {
        "gguf_q4_k",
        "gguf_q4_k_t16_v1",
    }:
        return False
    resolved_backend = _weight_backend(weight, backend=backend)
    variants = _q4_t16_sidecar_decode_variants(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        backend=resolved_backend,
    )
    if not variants:
        return False
    for variant in variants:
        key = KernelKey(
            resolved_backend,
            "linear",
            "gguf_q4_k_t16_v1",
            variant,
        )
        _ensure_linear_kernel_registered(key)
        if not is_registered(key):
            continue
        sidecar = _q4_t16_sidecar_allocation(
            weight,
            rows=rows,
            allow_r3plus_at_row2=(
                variant == "dense_rowtile_col4_bf16_bf16_out"
            ),
        )
        if sidecar is None:
            continue
        fn = resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        kwargs = {"stream": stream, "runtime": runtime}
        if libraries is not None:
            library = libraries.get(
                f"{key.quant}:{key.variant}",
                libraries.get(key.quant),
            )
            if library is not None:
                kwargs["library"] = library
        fn(
            x_ptr,
            sidecar.tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
        return True
    return False


_GGUF_RESIDUAL_OPERATION_DENSE_WMMA_BULK = "dense_wmma_bulk"
_GGUF_RESIDUAL_OPERATION_REGISTERED_ROWS1 = "registered_rows1"
_GGUF_RESIDUAL_OPERATION_SIDECAR = "sidecar"
_GGUF_RESIDUAL_OPERATION_REGISTERED_SMALL = "registered_small"
_GGUF_RESIDUAL_FALLBACK_INVALID_ROWS = "invalid_rows"
_GGUF_RESIDUAL_FALLBACK_UNSUPPORTED_BULK_LAYOUT = "unsupported_bulk_layout"
_GGUF_RESIDUAL_FALLBACK_WMMA_PREFILL_DECLINED = "wmma_prefill_declined"
_GGUF_RESIDUAL_FALLBACK_BULK_DISABLED = "bulk_residual_disabled"
_GGUF_RESIDUAL_FALLBACK_REGISTERED_DECODE_REQUIRED = "registered_decode_required"
_GGUF_RESIDUAL_FALLBACK_NATIVE_DECODE_DISABLED = "native_decode_disabled"
_GGUF_RESIDUAL_FALLBACK_UNSUPPORTED_DISPATCH_ABI = "unsupported_dispatch_abi"
_GGUF_RESIDUAL_FALLBACK_WORKSPACE_MISSING = "workspace_missing"
_GGUF_RESIDUAL_FALLBACK_OWNER_UNAVAILABLE = "owner_unavailable"


@dataclass(frozen=True)
class _GGUFResidualDecision:
    """Immutable residual operation selection without resident ownership."""

    backend: str
    rows: int
    in_features: int
    out_features: int
    layout: str
    quant_key: str
    operation: str | None
    normal_key: KernelKey | None
    fused_key: KernelKey | None
    abi: str | None
    allocation_name: str | None
    sidecar_variant: str | None
    fallback_reason: str | None
    registry_generation: int

    def __post_init__(self) -> None:
        backend = str(self.backend)
        if not backend.strip():
            raise ValueError("GGUF residual plan backend must be non-empty")
        if self.operation is None:
            if self.fallback_reason is None:
                raise ValueError("GGUF residual plan fallback needs a reason")
        elif self.normal_key is None or self.fused_key is None:
            raise ValueError("GGUF residual plan operation needs owner keys")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "rows", int(self.rows))
        object.__setattr__(self, "in_features", int(self.in_features))
        object.__setattr__(self, "out_features", int(self.out_features))
        object.__setattr__(self, "layout", str(self.layout))
        object.__setattr__(self, "quant_key", str(self.quant_key))
        object.__setattr__(self, "registry_generation", int(self.registry_generation))

    def bind(self, weight: GGUFDeviceWeight) -> _GGUFResidualLaunchPlan:
        return _GGUFResidualLaunchPlan(
            **{name: getattr(self, name)
               for name in _GGUFResidualDecision.__dataclass_fields__},
            owner_slot=getattr(weight.spec, 'slot_path', None),
            owner_weight=weight,
        )


@dataclass(frozen=True)
class _GGUFResidualLaunchPlan(_GGUFResidualDecision):
    """Launch-local residual decision bound to one exact resident weight."""

    owner_slot: str | None
    owner_weight: GGUFDeviceWeight

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.owner_slot is not None:
            object.__setattr__(self, "owner_slot", str(self.owner_slot))

    @property
    def decision(self) -> _GGUFResidualDecision:
        return _GGUFResidualDecision(**{
            name: getattr(self, name)
            for name in _GGUFResidualDecision.__dataclass_fields__
        })


def _linear_residual_variant(variant: str) -> str | None:
    """Return the same-ABI rounded-BF16 residual sibling name."""

    if variant == "out":
        return "out_bf16_residual_bf16_out"
    if variant == "prefill_wmma_out":
        return "prefill_wmma_out_bf16_residual_bf16_out"
    suffix = "_bf16_bf16_out"
    if not variant.endswith(suffix):
        return None
    return f"{variant[: -len(suffix)]}_bf16_residual_bf16_out"


def _residual_rows1_decode_dispatch(dispatch, weight, *, out_features):
    """Replay the production rows-1 raw decode-owner decision (E6c-2).

    ``launch_gguf_linear``'s dispatch chain applies
    ``_iq_dense_decode_dispatch`` before resolving the kernel, so with the
    dense-IQ session bound an unpinned raw slot runs the policy's local32
    owner while a pinned slot or a policy-less quant keeps the strict GEMV.
    The rows-1 residual composite resolves from the contract key alone and
    would therefore pick the wrong parent (and change arithmetic) on every
    redirected layer. Replaying that one dynamic decision here keeps the
    composite's parent identical to the unfused chain's owner; the helper
    self-guards to ``raw`` and leaves every other ABI untouched.
    """

    if dispatch.abi != "raw":
        return dispatch
    return _iq_dense_decode_dispatch(
        dispatch,
        rows=1,
        out_features=out_features,
        slot_path=getattr(getattr(weight, "spec", None), "slot_path", None),
    )


def _resolve_registered_linear_residual(
    normal_key: KernelKey,
    *,
    rows: int,
):
    """Resolve one composite only when its exact primitive sibling exists."""

    fused_variant = _linear_residual_variant(normal_key.variant)
    if fused_variant is None:
        return None
    residual_max_rows = 4
    residual_limits = backend_package_capability(
        normal_key.backend,
        "GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT",
        {},
    )
    if isinstance(residual_limits, Mapping):
        try:
            residual_max_rows = int(
                residual_limits.get(normal_key.quant, residual_max_rows)
            )
        except (TypeError, ValueError):
            residual_max_rows = 0
    if rows > residual_max_rows:
        return None
    _ensure_linear_kernel_registered(normal_key)
    if not is_registered(normal_key):
        return None
    fused_key = KernelKey(
        normal_key.backend,
        "linear+residual",
        normal_key.quant,
        fused_variant,
    )
    # Ensuring the primitive restores its whole owning module after registry
    # tests clear global state, including any supported composite siblings.
    # Do not bootstrap again for an unsupported composite: dense models with a
    # different quant must fail closed without re-registering every kernel.
    if not is_registered(fused_key):
        return None
    fn = resolve(
        backend=fused_key.backend,
        layer=fused_key.layer,
        quant=fused_key.quant,
        variant=fused_key.variant,
    )
    return fused_key, fn


def _residual_launch_kwargs(
    fused_key: KernelKey,
    normal_key: KernelKey,
    *,
    stream: int,
    libraries: Mapping[str, ctypes.CDLL] | None,
    runtime,
) -> dict[str, Any]:
    """Build the composite launch kwargs without caching a library choice."""

    kwargs = {"stream": stream, "runtime": runtime}
    if libraries is not None:
        library = libraries.get(
            f"{fused_key.quant}:{fused_key.variant}",
            libraries.get(
                f"{normal_key.quant}:{normal_key.variant}",
                libraries.get(fused_key.quant),
            ),
        )
        if library is not None:
            kwargs["library"] = library
    return kwargs


def _resolve_gguf_linear_residual_plan(
    weight: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    backend: str | None = None,
    registered_decode: bool = False,
) -> _GGUFResidualLaunchPlan:
    """Resolve one private, pointer-free residual launch plan.

    Resolution owns the shape/resource decision: the bulk dense-BF16 WMMA
    gate, the explicit rows-1 admission, sidecar priority, and the registered
    small-row fallback. It reads weight metadata and allocation presence only;
    pointers, allocations, and resolved callables stay with execution.
    """

    rows = int(rows)
    in_features = int(in_features)
    out_features = int(out_features)
    if rows < 1:
        plan_backend = (
            str(backend)
            if backend is not None
            else str(getattr(weight, "backend", None) or "hip_gfx1100")
        )
        return _GGUFResidualLaunchPlan(
            backend=plan_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            layout="",
            quant_key="",
            owner_slot=None,
            owner_weight=weight,
            operation=None,
            normal_key=None,
            fused_key=None,
            abi=None,
            allocation_name=None,
            sidecar_variant=None,
            fallback_reason=_GGUF_RESIDUAL_FALLBACK_INVALID_ROWS,
            registry_generation=generation(),
        )

    layout = str(weight.spec.layout)
    quant_key = str(weight.spec.quant_key)
    resolved_backend = _weight_backend(weight, backend=backend)

    def _plan(
        *,
        operation: str | None = None,
        normal_key: KernelKey | None = None,
        fused_key: KernelKey | None = None,
        abi: str | None = None,
        allocation_name: str | None = None,
        sidecar_variant: str | None = None,
        fallback_reason: str | None = None,
    ) -> _GGUFResidualLaunchPlan:
        return own_launch_decision(_GGUFResidualDecision(
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            layout=layout,
            quant_key=quant_key,
            operation=operation,
            normal_key=normal_key,
            fused_key=fused_key,
            abi=abi,
            allocation_name=allocation_name,
            sidecar_variant=sidecar_variant,
            fallback_reason=fallback_reason,
            registry_generation=generation(),
        )).bind(weight)

    if rows > 4:
        # Bulk residual fusion is currently a dense-BF16 WMMA composite. Fail
        # closed before registry/capability work for pack8/raw/T16 owners; their
        # primitive chain remains the route and pays no candidate dispatch tax.
        if layout != LAYOUT_DENSE_BF16:
            return _plan(
                fallback_reason=_GGUF_RESIDUAL_FALLBACK_UNSUPPORTED_BULK_LAYOUT
            )
        if not _resolve_use_wmma_prefill(None):
            return _plan(
                fallback_reason=_GGUF_RESIDUAL_FALLBACK_WMMA_PREFILL_DECLINED
            )
        if not _cumulative_prefill_enabled(1):
            return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_BULK_DISABLED)
        dispatch = resolve_gguf_linear_dispatch(
            weight,
            backend=resolved_backend,
            rows=rows,
        )
        dispatch = _dense_bf16_wmma_dispatch(
            dispatch,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            enabled=(
                _cumulative_prefill_enabled(0)
                and bool(
                    backend_package_capability(
                        resolved_backend,
                        "GGUF_DENSE_BF16_WMMA_BULK_PREFILL",
                        False,
                    )
                )
                and _backend_prefill_shape_is_qualified(
                    resolved_backend,
                    "GGUF_DENSE_BF16_WMMA_BULK_PREFILL_SHAPES",
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                )
            ),
        )
        resolved = _resolve_registered_linear_residual(
            dispatch.key,
            rows=rows,
        )
        launcher = _LAUNCH_RESIDUAL_ABI.get(dispatch.abi)
        if resolved is None or launcher is None:
            return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_OWNER_UNAVAILABLE)
        fused_key, _ = resolved
        return _plan(
            operation=_GGUF_RESIDUAL_OPERATION_DENSE_WMMA_BULK,
            normal_key=dispatch.key,
            fused_key=fused_key,
            abi=dispatch.abi,
        )

    if rows == 1:
        # ``registered_decode`` is an explicit model/backend/shape admission.
        # A session's independent WMMA-prefill axis must not suppress that
        # rows-1 GEMV composite in mixed prefill+decode workloads.
        if not registered_decode:
            return _plan(
                fallback_reason=_GGUF_RESIDUAL_FALLBACK_REGISTERED_DECODE_REQUIRED
            )
        dispatch = resolve_gguf_linear_dispatch(
            weight,
            backend=resolved_backend,
            rows=rows,
        )
        # E6c-2: raw slots must composite under the parent production runs
        # (session-redirected local32 vs pinned/no-policy strict), never the
        # bare contract key.
        dispatch = _residual_rows1_decode_dispatch(
            dispatch, weight, out_features=out_features
        )
        resolved = _resolve_registered_linear_residual(
            dispatch.key,
            rows=rows,
        )
        launcher = _LAUNCH_RESIDUAL_ABI.get(dispatch.abi)
        if resolved is None or launcher is None:
            return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_OWNER_UNAVAILABLE)
        fused_key, _ = resolved
        return _plan(
            operation=_GGUF_RESIDUAL_OPERATION_REGISTERED_ROWS1,
            normal_key=dispatch.key,
            fused_key=fused_key,
            abi=dispatch.abi,
        )

    if _resolve_use_wmma_prefill(None):
        return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_WMMA_PREFILL_DECLINED)
    if not _native_batch_decode_session_enabled:
        return _plan(
            fallback_reason=_GGUF_RESIDUAL_FALLBACK_NATIVE_DECODE_DISABLED
        )

    # Legacy compact-Q4 weights expose T16 as a sidecar. Try those registered
    # sibling keys first; sole-T16 owners continue through the canonical route.
    for variant in _q4_t16_sidecar_decode_variants(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    ):
        sidecar = _q4_t16_sidecar_allocation(
            weight,
            rows=rows,
            allow_r3plus_at_row2=(
                variant == "dense_rowtile_col4_bf16_bf16_out"
            ),
        )
        if sidecar is None:
            continue
        normal_key = KernelKey(
            resolved_backend,
            "linear",
            "gguf_q4_k_t16_v1",
            variant,
        )
        resolved = _resolve_registered_linear_residual(normal_key, rows=rows)
        if resolved is None:
            continue
        fused_key, _ = resolved
        return _plan(
            operation=_GGUF_RESIDUAL_OPERATION_SIDECAR,
            normal_key=normal_key,
            fused_key=fused_key,
            sidecar_variant=variant,
        )

    # Sole-resident T16 owners derive the composite from the same registry key
    # selected by native small-row linear dispatch.
    dispatch = resolve_gguf_linear_dispatch(
        weight,
        backend=resolved_backend,
        rows=rows,
    )
    dispatch = _q4_t16_dense_native_dispatch(
        dispatch,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    dispatch = _native_batch_decode_dispatch(
        dispatch,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    allocation_name = {"t16": "tiles"}.get(dispatch.abi)
    if allocation_name is None:
        return _plan(
            fallback_reason=_GGUF_RESIDUAL_FALLBACK_UNSUPPORTED_DISPATCH_ABI
        )
    try:
        weight.allocation(allocation_name)
    except KeyError:
        return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_WORKSPACE_MISSING)
    resolved = _resolve_registered_linear_residual(dispatch.key, rows=rows)
    if resolved is None:
        return _plan(fallback_reason=_GGUF_RESIDUAL_FALLBACK_OWNER_UNAVAILABLE)
    fused_key, _ = resolved
    return _plan(
        operation=_GGUF_RESIDUAL_OPERATION_REGISTERED_SMALL,
        normal_key=dispatch.key,
        fused_key=fused_key,
        abi=dispatch.abi,
        allocation_name=allocation_name,
    )


def _bind_residual_plan_owner(
    plan: _GGUFResidualLaunchPlan,
    weight: GGUFDeviceWeight,
) -> None:
    """Reject a plan reused with a different weight object or identity."""

    if plan.owner_weight is not weight:
        raise ValueError(
            "GGUF residual launch plan owner weight is different; the plan is "
            "bound to one weight and must be re-resolved for this weight"
        )
    layout = str(weight.spec.layout)
    quant_key = str(weight.spec.quant_key)
    if layout != plan.layout or quant_key != plan.quant_key:
        raise ValueError(
            "GGUF residual launch plan is incompatible: expected "
            f"layout={plan.layout!r} quant={plan.quant_key!r}, got "
            f"layout={layout!r} quant={quant_key!r}"
        )
    weight_backend = getattr(weight, "backend", None)
    if weight_backend is not None and str(weight_backend) != plan.backend:
        raise ValueError(
            f"GGUF residual launch plan backend {plan.backend!r} does not match "
            f"resident weight backend {str(weight_backend)!r}"
        )
    if plan.owner_slot is not None:
        current_slot = getattr(getattr(weight, "spec", None), "slot_path", None)
        if current_slot is None or str(current_slot) != plan.owner_slot:
            raise ValueError(
                f"GGUF residual launch plan owner slot {current_slot!r} does not "
                f"match plan owner {plan.owner_slot!r}"
            )


def _resolve_residual_plan_owner(
    plan: _GGUFResidualLaunchPlan,
) -> tuple[KernelKey, Callable[..., Any]]:
    """Resolve the plan's current composite owner without caching it in the plan."""

    if plan.normal_key is None or plan.fused_key is None:
        raise ValueError("GGUF residual launch plan operation has no owner keys")
    if not is_registered(plan.normal_key):
        raise ValueError(
            f"GGUF residual launch plan owner {plan.normal_key!r} is no longer "
            "registered; re-resolve the plan"
        )
    if not is_registered(plan.fused_key):
        raise ValueError(
            f"GGUF residual launch plan composite {plan.fused_key!r} is no longer "
            "registered; re-resolve the plan"
        )
    fn = resolve(
        backend=plan.fused_key.backend,
        layer=plan.fused_key.layer,
        quant=plan.fused_key.quant,
        variant=plan.fused_key.variant,
    )
    return plan.fused_key, fn


def _execute_gguf_linear_residual_plan(
    plan: _GGUFResidualLaunchPlan,
    weight: GGUFDeviceWeight,
    x_ptr: int,
    residual_ptr: int,
    out_ptr: int,
    *,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
) -> bool:
    """Bind pointers and allocations for one private residual plan.

    The plan retains its weight owner, but does not copy pointers, allocations
    or resolved callables from it. Execution checks the registry generation and
    owner slot before fetching the current allocation and binding pointers.
    """

    if plan.operation is None:
        return False
    current_generation = generation()
    if int(plan.registry_generation) != current_generation:
        raise ValueError(
            "GGUF residual launch plan is stale: registry generation changed "
            f"from {plan.registry_generation} to {current_generation}; "
            "re-resolve the plan"
        )
    _bind_residual_plan_owner(plan, weight)

    if plan.operation in {
        _GGUF_RESIDUAL_OPERATION_DENSE_WMMA_BULK,
        _GGUF_RESIDUAL_OPERATION_REGISTERED_ROWS1,
    }:
        fused_key, fn = _resolve_residual_plan_owner(plan)
        launcher = _LAUNCH_RESIDUAL_ABI.get(plan.abi)
        if launcher is None:
            return False
        kwargs = _residual_launch_kwargs(
            fused_key,
            plan.normal_key,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
        )
        launcher(
            fn,
            weight,
            x_ptr,
            residual_ptr,
            out_ptr,
            plan.rows,
            plan.in_features,
            plan.out_features,
            kwargs,
        )
        return True

    if plan.operation == _GGUF_RESIDUAL_OPERATION_SIDECAR:
        allocation = _q4_t16_sidecar_allocation(
            weight,
            rows=plan.rows,
            allow_r3plus_at_row2=(
                plan.sidecar_variant == "dense_rowtile_col4_bf16_bf16_out"
            ),
        )
        if allocation is None:
            return False
    elif plan.operation == _GGUF_RESIDUAL_OPERATION_REGISTERED_SMALL:
        if plan.allocation_name is None:
            raise ValueError(
                "GGUF residual launch plan small operation has no allocation name"
            )
        try:
            allocation = weight.allocation(plan.allocation_name)
        except KeyError:
            return False
    else:
        raise ValueError(f"unsupported GGUF residual operation {plan.operation!r}")

    fused_key, fn = _resolve_residual_plan_owner(plan)
    kwargs = _residual_launch_kwargs(
        fused_key,
        plan.normal_key,
        stream=stream,
        libraries=libraries,
        runtime=runtime,
    )
    fn(
        x_ptr,
        int(allocation.tensor.ptr),
        residual_ptr,
        out_ptr,
        plan.rows,
        plan.in_features,
        plan.out_features,
        **kwargs,
    )
    return True


def launch_gguf_linear_q8_1(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    q8_1_workspace_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    residual_ptr: int | None = None,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    enabled: bool = True,
) -> bool:
    """Launch a registered BF16->Q8_1 plus compressed linear alternative.

    The caller supplies reusable workspace and retains the ordinary registered
    BF16 linear (plus BF16 add, when requested) as the fail-closed fallback.
    No quant or backend identity is selected here: the weight's four-axis key
    must independently register the q8-input primitive.
    """

    if (
        not enabled
        or not q8_1_workspace_ptr
        or rows < 1
        or rows > 4
        or (residual_ptr is not None and rows < 2)
    ):
        return False
    resolved_backend = _weight_backend(weight, backend=backend)
    has_residual = residual_ptr is not None
    cache_key = (
        generation(),
        weight.spec.layout,
        weight.spec.quant_key,
        resolved_backend,
        has_residual,
        rows,
        in_features,
        out_features,
    )
    cached = _Q8_1_DISPATCH_RESOLVE_CACHE.get(cache_key)
    if cached is None:
        layer = "linear_q8_1+residual" if has_residual else "linear_q8_1"
        variant = (
            "t16_q8_1_dp4a_gemv_bf16_residual_bf16_out"
            if has_residual
            else "t16_q8_1_dp4a_gemv_bf16_bf16_out"
        )
        key = KernelKey(
            resolved_backend,
            layer,
            weight.spec.quant_key,
            variant,
        )
        if not is_registered(key):
            _Q8_1_DISPATCH_RESOLVE_CACHE[cache_key] = False
            return False
        dispatch = resolve_gguf_linear_dispatch(
            weight,
            backend=resolved_backend,
            rows=1,
        )
        allocation_name = {"t16": "tiles"}.get(dispatch.abi)
        if allocation_name is None:
            _Q8_1_DISPATCH_RESOLVE_CACHE[cache_key] = False
            return False
        fn = resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        supports = getattr(fn, "_hipengine_supports", None)
        if callable(supports) and not bool(
            supports(rows, in_features, out_features)
        ):
            _Q8_1_DISPATCH_RESOLVE_CACHE[cache_key] = False
            return False
        cached = (fn, allocation_name, key.quant, key.variant)
        _Q8_1_DISPATCH_RESOLVE_CACHE[cache_key] = cached
    if cached is False:
        return False
    fn, allocation_name, quant, variant = cached
    try:
        allocation = weight.allocation(allocation_name)
    except KeyError:
        return False
    gguf_q4_k_quantize_bf16_q8_1(
        x_ptr,
        q8_1_workspace_ptr,
        rows,
        in_features,
        stream=stream,
        runtime=runtime,
    )
    kwargs = {"stream": stream, "runtime": runtime}
    if libraries is not None:
        library = libraries.get(
            f"{quant}:{variant}",
            libraries.get(quant),
        )
        if library is not None:
            kwargs["library"] = library
    if residual_ptr is None:
        fn(
            q8_1_workspace_ptr,
            allocation.tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
    else:
        fn(
            q8_1_workspace_ptr,
            allocation.tensor.ptr,
            residual_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
    return True


def launch_gguf_linear_residual(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    residual_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    registered_decode: bool = False,
) -> bool:
    """Launch an exact projection plus rounded-BF16 residual composite.

    Registry-qualified native rows 2-4 use their existing session policy. A
    caller may independently admit one model/shape-qualified c1 owner through
    ``registered_decode``. Qualified bulk dense-BF16 WMMA shapes may own the
    same rounded boundary; every ABI, shape, registry, and policy miss fails
    closed to the ordinary projection plus ``gguf_bf16_add`` chain.
    """

    plan = _resolve_gguf_linear_residual_plan(
        weight,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        backend=backend,
        registered_decode=registered_decode,
    )
    return _execute_gguf_linear_residual_plan(
        plan,
        weight,
        x_ptr,
        residual_ptr,
        out_ptr,
        stream=stream,
        libraries=libraries,
        runtime=runtime,
    )


def launch_gguf_linear_moe_tail_host_batch(
    weight: GGUFDeviceWeight,
    x_ptr: int,
    shared_out_ptr: int,
    routed_ptr: int,
    post_attention_ptr: int,
    norm_weight_ptr: int,
    norm_out_ptr: int,
    hidden_out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    eps: float,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_gemv_decode: bool | None = None,
    use_q4_t16_sidecar: bool = False,
) -> bool:
    """Enqueue existing shared-down and D9 kernels through one native host call."""

    if rows != 1 or libraries is None:
        return False
    resolved_backend = _weight_backend(weight, backend=backend)
    if (
        use_q4_t16_sidecar
        and weight.spec.quant_key == "gguf_q4_k"
        and "decode_tiles" in weight.allocations
    ):
        t16_key = KernelKey(
            resolved_backend,
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_single_local32_bf16_bf16_out",
        )
        _ensure_linear_kernel_registered(t16_key)
        batch_key = KernelKey(
            resolved_backend,
            "linear+moe_tail+next_rmsnorm_host_batch",
            t16_key.quant,
            t16_key.variant,
        )
        if not is_registered(batch_key):
            return False
        batch_fn = resolve(
            backend=batch_key.backend,
            layer=batch_key.layer,
            quant=batch_key.quant,
            variant=batch_key.variant,
        )
        linear_library = libraries.get(
            f"{t16_key.quant}:{t16_key.variant}",
            libraries.get(t16_key.quant),
        )
        batch_library = libraries.get("launch_batch")
        tail_library = libraries.get("moe_tail")
        if (
            linear_library is None
            or batch_library is None
            or tail_library is None
        ):
            return False
        batch_fn(
            getattr(linear_library, batch_fn.projection_symbol),
            getattr(tail_library, batch_fn.tail_symbol),
            x_ptr,
            weight.allocation("decode_tiles").tensor.ptr,
            shared_out_ptr,
            routed_ptr,
            post_attention_ptr,
            norm_weight_ptr,
            norm_out_ptr,
            hidden_out_ptr,
            rows,
            in_features,
            out_features,
            eps=eps,
            stream=stream,
            library=batch_library,
            runtime=runtime,
        )
        return True
    dispatch = resolve_gguf_linear_dispatch(
        weight,
        backend=resolved_backend,
        rows=rows,
    )
    dispatch = _pack8_decode_dispatch(
        dispatch,
        rows=rows,
        out_features=out_features,
    )
    dispatch = _gemv_decode_dispatch(
        dispatch,
        rows=rows,
        use_gemv_decode=_resolve_use_gemv_decode(use_gemv_decode),
        threads=0,
    )
    _ensure_linear_kernel_registered(dispatch.key)
    batch_key = KernelKey(
        dispatch.key.backend,
        "linear+moe_tail+next_rmsnorm_host_batch",
        dispatch.key.quant,
        dispatch.key.variant,
    )
    if not is_registered(batch_key):
        return False
    batch_fn = resolve(
        backend=batch_key.backend,
        layer=batch_key.layer,
        quant=batch_key.quant,
        variant=batch_key.variant,
    )
    linear_library = libraries.get(
        f"{dispatch.key.quant}:{dispatch.key.variant}",
        libraries.get(dispatch.key.quant),
    )
    batch_library = libraries.get("launch_batch")
    tail_library = libraries.get("moe_tail")
    if linear_library is None or batch_library is None or tail_library is None:
        return False
    projection_function = getattr(
        linear_library,
        batch_fn.projection_symbol,
    )
    tail_function = getattr(tail_library, batch_fn.tail_symbol)
    common = (
        projection_function,
        tail_function,
        x_ptr,
    )
    tail = (
        shared_out_ptr,
        routed_ptr,
        post_attention_ptr,
        norm_weight_ptr,
        norm_out_ptr,
        hidden_out_ptr,
        rows,
        in_features,
        out_features,
    )
    kwargs = {
        "eps": eps,
        "stream": stream,
        "library": batch_library,
        "runtime": runtime,
    }
    if dispatch.abi == "pack8":
        batch_fn(
            *common,
            weight.allocation("qweight").tensor.ptr,
            weight.allocation("scales").tensor.ptr,
            weight.allocation("mins").tensor.ptr,
            *tail,
            **kwargs,
        )
        return True
    if dispatch.abi == "raw":
        batch_fn(
            *common,
            weight.allocation("raw").tensor.ptr,
            *tail,
            **kwargs,
        )
        return True
    return False


def launch_gguf_linear_raw_ptr(
    weight: GGUFDeviceWeight,
    qweight_ptr: int,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    threads: int = 0,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_wmma_prefill: bool | None = None,
) -> None:
    """Launch a raw GGUF linear using an already offset qweight pointer.

    Rank-3 MoE expert tensors are materialized as one contiguous raw GGUF
    allocation.  The caller selects an expert by offsetting into that allocation,
    while dispatch still resolves from the original logical weight spec.
    """

    resolved_backend = _weight_backend(weight, backend=backend)
    dispatch = resolve_gguf_linear_dispatch(
        weight,
        activation_dtype=activation_dtype,
        output_dtype=output_dtype,
        backend=resolved_backend,
        rows=rows,
    )
    if dispatch.abi != "raw":
        raise ValueError(f"raw-pointer GGUF launch requires raw layout, got {weight.spec.layout!r}")
    dispatch = _wmma_prefill_dispatch(
        dispatch,
        rows=rows,
        in_features=in_features,
        use_wmma=_resolve_use_wmma_prefill(use_wmma_prefill),
    )
    _ensure_linear_kernel_registered(dispatch.key)
    fn = resolve(
        backend=dispatch.key.backend,
        layer=dispatch.key.layer,
        quant=dispatch.key.quant,
        variant=dispatch.key.variant,
    )
    library = _variant_scoped_library(libraries, dispatch.key)
    kwargs = {"stream": stream, "runtime": runtime}
    if threads and dispatch.abi != "wmma_raw":
        # The WMMA wrapper takes (tile_m, tile_n) instead of (threads); the
        # caller-supplied ``threads`` value applies to the decode-shaped path
        # only and is silently dropped on the WMMA path.
        kwargs["threads"] = threads
    else:
        wide_threads = _pack8_gemv_decode_threads(
            rows=rows,
            out_features=out_features,
            variant=dispatch.key.variant,
            threads=threads,
        )
        if wide_threads and dispatch.abi != "wmma_raw":
            kwargs["threads"] = wide_threads
    if library is not None:
        kwargs["library"] = library
    fn(x_ptr, int(qweight_ptr), out_ptr, rows, in_features, out_features, **kwargs)


@dataclass(frozen=True)
class _GGUFPairedOperand:
    """One exact pair operand and its logical geometry."""

    weight: GGUFDeviceWeight
    out_features: int


@dataclass(frozen=True)
class _GGUFT16PairOperand:
    """One resolved T16 F16/rocBLAS pair side."""

    key: KernelKey
    quant: str
    tile_override: int | None
    activation_inplace: bool | None
    cast_activation: bool


@dataclass(frozen=True)
class _GGUFPairOperandContract:
    """Weight metadata needed to bind a pair decision without owning storage."""

    layout: str
    quant_key: str
    out_features: int


@dataclass(frozen=True)
class _GGUFLinearPairDecision:
    """Immutable operation selection without resident weights or device pointers."""

    backend: str
    rows: int
    in_features: int
    out_features: int
    out_features_b: int
    activation_dtype: str
    output_dtype: str
    operand_contracts: tuple[_GGUFPairOperandContract, _GGUFPairOperandContract]
    operation: str | None
    pair_key: KernelKey | None
    t16_operands: tuple[_GGUFT16PairOperand, ...]
    q4_prefill_mode: str | None
    q8_split_mode: str | None
    threads: int
    library_keys: tuple[str, ...]
    library_always: bool
    fallback_reason: str | None
    registry_generation: int

    def bind(
        self, operands: tuple[_GGUFPairedOperand, _GGUFPairedOperand],
    ) -> _GGUFLinearPairPlan:
        if len(operands) != 2:
            raise ValueError("GGUF pair binding needs exactly two operands")
        for index, (operand, contract) in enumerate(
            zip(operands, self.operand_contracts, strict=True)
        ):
            if _pair_operand_contract(operand) != contract:
                raise ValueError(f"GGUF pair binding operand {index} contract changed")
            resident_backend = getattr(operand.weight, "backend", None)
            if resident_backend is not None and str(resident_backend) != self.backend:
                raise ValueError(f"GGUF pair binding operand {index} backend changed")
        return _GGUFLinearPairPlan(
            **{name: getattr(self, name)
               for name in _GGUFLinearPairDecision.__dataclass_fields__},
            operands=operands,
        )


@dataclass(frozen=True)
class _GGUFLinearPairPlan(_GGUFLinearPairDecision):
    """Launch-local binding of a pair decision to exact resident operands."""

    operands: tuple[_GGUFPairedOperand, _GGUFPairedOperand]

    @property
    def decision(self) -> _GGUFLinearPairDecision:
        return _GGUFLinearPairDecision(**{
            name: getattr(self, name)
            for name in _GGUFLinearPairDecision.__dataclass_fields__
        })


def _launch_gguf_linear_pair_source_f16_spans(
    spans: SourceF16SlabSpans | None,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    out_features_b: int,
    activation_dtype: str,
    output_dtype: str,
    backend: str | None,
    stream: int,
    libraries: Mapping[str, ctypes.CDLL] | None,
    runtime,
    use_wmma_prefill: bool | None,
    use_gemv_decode: bool | None,
    threads: int,
    registered_decode_only: bool,
    registered_decode_variant: str | None,
    q8_t16_rowtile_all: bool | None,
) -> bool | None:
    """Run one packed pair as per-request source-F16 row spans.

    ``None`` means the call is not span-owned and the caller runs its ordinary
    pair resolution. ``False`` means every row was left to the caller's
    fallback because no admitted span could complete the slab. ``True`` means
    every row is written.
    """

    if spans is None:
        return None
    if registered_decode_only or registered_decode_variant is not None:
        return None
    if not _source_f16_span_launch_supported(
        activation_dtype=activation_dtype,
        output_dtype=output_dtype,
        threads=threads,
        registered_variant=None,
        use_q4_pack8_wmma=False,
    ):
        return None
    if _t16_f16_rocblas_prefill_session.get() is not None:
        raise ValueError(
            "source-F16 slab spans cannot nest inside a request-local owner scope"
        )
    if int(spans.slab_rows) != int(rows):
        # See the singleton launcher: an undescribed row count keeps today's
        # pair resolution instead of borrowing aggregate rows.
        return None

    def _resolve_span_plan(span: SourceF16RowSpan) -> _GGUFLinearPairPlan:
        with t16_f16_rocblas_prefill_session(span.owner):
            return _resolve_gguf_linear_pair_plan(
                weight_a,
                weight_b,
                rows=int(span.rows),
                in_features=in_features,
                out_features=out_features,
                out_features_b=out_features_b,
                activation_dtype=activation_dtype,
                output_dtype=output_dtype,
                backend=backend,
                use_wmma_prefill=use_wmma_prefill,
                use_gemv_decode=use_gemv_decode,
                threads=threads,
                registered_decode_only=registered_decode_only,
                registered_decode_variant=registered_decode_variant,
                q8_t16_rowtile_all=q8_t16_rowtile_all,
            )

    span_plans: list[tuple[SourceF16RowSpan, _GGUFLinearPairPlan]] = []
    for span in spans.spans:
        plan = _resolve_span_plan(span)
        if plan.operation in _SOURCE_F16_PAIR_OPERATIONS:
            span_plans.append((span, plan))
    if not span_plans:
        return None

    row_nbytes_x = int(in_features) * DType.BF16.itemsize
    row_nbytes_a = int(out_features) * DType.BF16.itemsize
    row_nbytes_b = int(out_features_b) * DType.BF16.itemsize

    if len(span_plans) != len(spans.spans):
        # Mixed slab: the unchanged whole-slab pair plan completes every row
        # first, then admitted requests overwrite their own rows. When it
        # declines, nothing is launched here and the caller's ordinary
        # singleton fallback covers the slab exactly.
        if not _launch_gguf_linear_pair_impl(
            weight_a,
            weight_b,
            x_ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b=out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            threads=threads,
            registered_decode_only=registered_decode_only,
            registered_decode_variant=registered_decode_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        ):
            return False
        # The strict launch may have completed a registration sweep, which
        # advances the registry generation a plan is resolved against. Re-resolve
        # (a cached kind plus a plan construction) so no span plan is stale.
        span_plans = [(span, _resolve_span_plan(span)) for span, _plan in span_plans]
        if any(
            plan.operation not in _SOURCE_F16_PAIR_OPERATIONS
            for _span, plan in span_plans
        ):
            raise RuntimeError(
                "source-F16 pair span changed owner after the strict slab plan"
            )

    for span, plan in span_plans:
        probe: list[tuple[str, int, int, int]] = []
        probe_token = _source_f16_launch_probe.set(probe)
        try:
            with t16_f16_rocblas_prefill_session(span.owner):
                launched = _execute_gguf_linear_pair_plan(
                    plan,
                    weight_a,
                    weight_b,
                    int(x_ptr) + int(span.row_start) * row_nbytes_x,
                    int(out_a_ptr) + int(span.row_start) * row_nbytes_a,
                    int(out_b_ptr) + int(span.row_start) * row_nbytes_b,
                    stream=stream,
                    libraries=libraries,
                    runtime=runtime,
                )
        finally:
            _source_f16_launch_probe.reset(probe_token)
        if not launched or not probe:
            raise RuntimeError(
                "source-F16 pair span did not complete its request-local rows"
            )
    return True


def launch_gguf_linear_pair(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    out_features_b: int | None = None,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    threads: int = 0,
    registered_decode_only: bool = False,
    registered_decode_variant: str | None = None,
    q8_t16_rowtile_all: bool | None = None,
) -> bool:
    """Launch a supported pair of GGUF projections, returning True when fused.

    When a packed prefill slab has bound request spans, each admitted request
    resolves and executes its own ordered source-F16 pair at its own physical
    rows and pointer offsets. Spans are cleared before the strict slab plan
    and before every nested projection.
    """

    resolved_out_features_b = (
        int(out_features) if out_features_b is None else int(out_features_b)
    )
    spans = _source_f16_slab_spans.get()
    if (spans is None and threads == 0
            and launch_raw_q8_0(((weight_a, out_a_ptr, out_features), (weight_b, out_b_ptr, resolved_out_features_b)), x_ptr,
                                rows=rows, width=in_features, activation=activation_dtype, output=output_dtype,
                                backend=backend, stream=stream, runtime=runtime, record=_record_gguf_linear_dispatch)):
        return True
    if spans is None:
        return _launch_gguf_linear_pair_impl(
            weight_a,
            weight_b,
            x_ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b=resolved_out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            threads=threads,
            registered_decode_only=registered_decode_only,
            registered_decode_variant=registered_decode_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
    # Clear the span map for the whole body, including the strict slab plan and
    # every nested projection, and restore it afterwards.
    spans_token = _source_f16_slab_spans.set(None)
    try:
        outcome = _launch_gguf_linear_pair_source_f16_spans(
            spans,
            weight_a,
            weight_b,
            x_ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b=resolved_out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            threads=threads,
            registered_decode_only=registered_decode_only,
            registered_decode_variant=registered_decode_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
        if outcome is not None:
            return bool(outcome)
        return _launch_gguf_linear_pair_impl(
            weight_a,
            weight_b,
            x_ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b=resolved_out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            stream=stream,
            libraries=libraries,
            runtime=runtime,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            threads=threads,
            registered_decode_only=registered_decode_only,
            registered_decode_variant=registered_decode_variant,
            q8_t16_rowtile_all=q8_t16_rowtile_all,
        )
    finally:
        _source_f16_slab_spans.reset(spans_token)


def _launch_gguf_linear_pair_impl(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    out_features_b: int | None = None,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    threads: int = 0,
    registered_decode_only: bool = False,
    registered_decode_variant: str | None = None,
    q8_t16_rowtile_all: bool | None = None,
) -> bool:
    """Launch a supported pair of GGUF projections, returning True when fused.

    The pair fast paths cover registered exact raw decode pairs (including
    unequal-width F32 output), architecture-qualified dense-F32 alpha/beta,
    narrow compact K/V and heterogeneous recurrent pairs, Q8_0 dual decode
    GEMV, Q4_K pack8 dual prefill, and raw-Q4/Q8T16 dual WMMA prefill.
    Populated resident-pack8 pairs decline
    the legacy dual owner when the exact tile8x8 singleton is registered.
    Q8T16 WMMA pairing is architecture/shape-qualified; every miss falls back
    to two singleton WMMA projections via :func:`launch_gguf_linear`.

    When ``use_gemv_decode`` is enabled (kwarg / session / env opt-in) and
    ``rows == 1`` with a registered Q8_0 dual gate+up GEMV decode kernel,
    the pair is fused through :func:`gguf_q8_0_pack8_dual_gate_up_gemv_decode_bf16_bf16_out`
    (P9.B3); the output layout matches the legacy ``gguf_q8_0_dual_gemv``
    concatenated layout that ``silu_mul_dual_out_*`` consumes downstream.
    ``registered_decode_only`` restricts resolution to the four-axis
    ``linear_pair`` key and otherwise returns ``False`` for explicit singleton
    fallback.
    """


    resolved_backend = _weight_backend(weight_a, weight_b, backend=backend)
    use_wmma = _resolve_use_wmma_prefill(use_wmma_prefill)
    use_gemv = _resolve_use_gemv_decode(use_gemv_decode)
    out_features_b = out_features if out_features_b is None else int(out_features_b)

    # The gfx1100 physical verifier qualifies the dense Q4T16 projection at
    # exactly rows6. A padded 12/18/24-row group therefore preserves that
    # owner by decomposing the normal unfused gate/up fallback into rows6
    # groups. Per-chunk pair misses intentionally fall through to two single
    # projections; the caller keeps the existing full-row SiLU stage.
    if (
        not registered_decode_only
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and int(out_features_b) == int(out_features)
        and weight_a.spec.quant_key == weight_b.spec.quant_key
        == "gguf_q4_k_t16_v1"
        and int(rows) >= 12
        and q4_t16_physical_extra_rowtiles_enabled()
    ):
        wide_exact_rows: set[int] = set()
        for capability in (
            "GGUF_SPECDEC2_EXACT_C7_TARGET_ROWS_POLICY",
            "GGUF_SPECDEC2_EXACT_C8_TARGET_ROWS_POLICY",
        ):
            wide_exact_policy = backend_package_capability(
                resolved_backend, capability, {}
            )
            wide_exact_rows.update(
                int(value) for value in wide_exact_policy.get("rows", ())
            )
        if physical_exact_rowtiles_enabled() and int(rows) in wide_exact_rows:
            for weight, output in (
                (weight_a, out_a_ptr),
                (weight_b, out_b_ptr),
            ):
                launch_gguf_linear(
                    weight,
                    x_ptr,
                    output,
                    rows,
                    in_features,
                    out_features,
                    backend=resolved_backend,
                    stream=stream,
                    libraries=libraries,
                    runtime=runtime,
                    use_wmma_prefill=use_wmma_prefill,
                    use_gemv_decode=use_gemv_decode,
                    threads=threads,
                    q8_t16_rowtile_all=q8_t16_rowtile_all,
                )
            return True
        physical_pad_counts = backend_package_capability(
            resolved_backend,
            "GGUF_SPECDEC2_TARGET_VERIFY_PAD_ROW_COUNTS",
            (),
        )
        if physical_pad_counts:
            chunk = min(int(value) for value in physical_pad_counts)
            if chunk > 0 and int(rows) % chunk == 0:
                grouped_variant = (
                    _q4_t16_grouped_pair_rows6_variant(
                        resolved_backend,
                        rows=rows,
                        in_features=in_features,
                        out_features=out_features,
                    )
                    if chunk == 6
                    else None
                )
                if grouped_variant is not None:
                    grouped_key = KernelKey(
                        resolved_backend,
                        "linear",
                        "gguf_q4_k_t16_v1",
                        grouped_variant,
                    )
                    grouped_fn = resolve(
                        backend=grouped_key.backend,
                        layer=grouped_key.layer,
                        quant=grouped_key.quant,
                        variant=grouped_key.variant,
                    )
                    library = None
                    if libraries is not None:
                        library = libraries.get(
                            f"{grouped_key.quant}:{grouped_key.variant}",
                            libraries.get(grouped_key.quant),
                        )
                    grouped_kwargs = {"stream": stream, "runtime": runtime}
                    if library is not None:
                        grouped_kwargs["library"] = library
                    for weight, output in (
                        (weight_a, out_a_ptr),
                        (weight_b, out_b_ptr),
                    ):
                        _LAUNCH_ABI["t16"](
                            grouped_fn,
                            weight,
                            x_ptr,
                            output,
                            rows,
                            in_features,
                            out_features,
                            grouped_kwargs,
                        )
                    return True
                element = DType.BF16.itemsize
                for row_base in range(0, int(rows), chunk):
                    x_chunk = int(x_ptr) + row_base * int(in_features) * element
                    out_a_chunk = (
                        int(out_a_ptr) + row_base * int(out_features) * element
                    )
                    out_b_chunk = (
                        int(out_b_ptr) + row_base * int(out_features_b) * element
                    )
                    paired = launch_gguf_linear_pair(
                        weight_a,
                        weight_b,
                        x_chunk,
                        out_a_chunk,
                        out_b_chunk,
                        chunk,
                        in_features,
                        out_features,
                        out_features_b=out_features_b,
                        activation_dtype=activation_dtype,
                        output_dtype=output_dtype,
                        backend=resolved_backend,
                        stream=stream,
                        libraries=libraries,
                        runtime=runtime,
                        use_wmma_prefill=use_wmma_prefill,
                        use_gemv_decode=use_gemv_decode,
                        threads=threads,
                        registered_decode_variant=registered_decode_variant,
                    )
                    if paired:
                        continue
                    for weight, out_chunk, features in (
                        (weight_a, out_a_chunk, out_features),
                        (weight_b, out_b_chunk, out_features_b),
                    ):
                        launch_gguf_linear(
                            weight,
                            x_chunk,
                            out_chunk,
                            chunk,
                            in_features,
                            features,
                            activation_dtype=activation_dtype,
                            output_dtype=output_dtype,
                            backend=resolved_backend,
                            threads=threads,
                            stream=stream,
                            libraries=libraries,
                            runtime=runtime,
                            use_wmma_prefill=use_wmma_prefill,
                            use_gemv_decode=use_gemv_decode,
                            q8_t16_rowtile_all=q8_t16_rowtile_all,
                        )
                return True

    plan = _resolve_gguf_linear_pair_plan(
        weight_a,
        weight_b,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        out_features_b=out_features_b,
        activation_dtype=activation_dtype,
        output_dtype=output_dtype,
        backend=resolved_backend,
        use_wmma_prefill=use_wmma,
        use_gemv_decode=use_gemv,
        threads=threads,
        registered_decode_only=registered_decode_only,
        registered_decode_variant=registered_decode_variant,
        q8_t16_rowtile_all=q8_t16_rowtile_all,
    )
    return _execute_gguf_linear_pair_plan(
        plan,
        weight_a,
        weight_b,
        x_ptr,
        out_a_ptr,
        out_b_ptr,
        stream=stream,
        libraries=libraries,
        runtime=runtime,
    )


def _rowtile8_row_chunks(rows: int) -> list[tuple[int, int]]:
    """Split a decode batch into <=8-row rowtile8 groups, all groups >= 2.

    The qmicro Q8_1x2 rowtile8 owner instantiates ROW_TILE 2..8, so any
    concurrency c>8 is decomposed into contiguous groups of 2..8 rows. The
    tail-1 case is folded into the prior group (e.g. c=9 -> (7, 2)) so no
    single-row group is ever produced. Returns ``(group_rows, row_base)`` pairs.
    """
    rows = int(rows)
    if rows < 2:
        raise ValueError("rowtile8 chunking requires rows >= 2")
    chunks: list[tuple[int, int]] = []
    remaining = rows
    row_base = 0
    while remaining > 0:
        take = min(8, remaining)
        if remaining - take == 1:
            take -= 1
        chunks.append((take, row_base))
        row_base += take
        remaining -= take
    return chunks


@dataclass(frozen=True)
class _GGUFPairSiluOperand:
    """One exact operand bound to a fused pair-SiLU launch plan."""

    weight: GGUFDeviceWeight


@dataclass(frozen=True)
class _GGUFPairSiluDecision:
    """Immutable fused-pair policy without resident weight ownership."""

    backend: str
    rows: int
    in_features: int
    out_features: int
    operand_contracts: tuple[_GGUFPairOperandContract, _GGUFPairOperandContract]
    operation: str | None
    pair_key: KernelKey | None
    operand_mode: str | None
    library_key: str | None
    q8_1_quantize: bool
    q8_1_library_key: str | None
    expanded_metadata: bool
    metadata_nbytes: int
    chunks: tuple[tuple[int, int], ...]
    use_gemv_decode: bool | None
    use_q4_t16_sidecar: bool
    use_q4_t16_dual_interleaved: bool
    registered_decode_variant: str | None
    layer_id: int | None
    r28_enabled: bool | None
    fallback_reason: str | None
    registry_generation: int

    def bind(
        self, operands: tuple[_GGUFPairSiluOperand, _GGUFPairSiluOperand],
    ) -> _GGUFPairSiluPlan:
        if len(operands) != 2:
            raise ValueError("GGUF pair-SiLU binding needs exactly two operands")
        for index, (operand, contract) in enumerate(
            zip(operands, self.operand_contracts, strict=True)
        ):
            current = _GGUFPairOperandContract(
                layout=str(operand.weight.spec.layout),
                quant_key=str(operand.weight.spec.quant_key),
                out_features=self.out_features,
            )
            if current != contract:
                raise ValueError(f"GGUF pair-SiLU binding operand {index} contract changed")
            resident_backend = getattr(operand.weight, "backend", None)
            if resident_backend is not None and str(resident_backend) != self.backend:
                raise ValueError(f"GGUF pair-SiLU binding operand {index} backend changed")
        return _GGUFPairSiluPlan(
            **{name: getattr(self, name)
               for name in _GGUFPairSiluDecision.__dataclass_fields__},
            operands=operands,
        )


@dataclass(frozen=True)
class _GGUFPairSiluPlan(_GGUFPairSiluDecision):
    """Launch-local decision bound to exact resident operands."""

    operands: tuple[_GGUFPairSiluOperand, _GGUFPairSiluOperand]

    @property
    def decision(self) -> _GGUFPairSiluDecision:
        return _GGUFPairSiluDecision(
            **{name: getattr(self, name)
               for name in _GGUFPairSiluDecision.__dataclass_fields__}
        )


def _resolve_gguf_linear_pair_silu_plan(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    backend: str | None = None,
    use_gemv_decode: bool | None = None,
    use_q4_t16_sidecar: bool = True,
    use_q4_t16_dual_interleaved: bool = True,
    registered_decode_variant: str | None = None,
    layer_id: int | None = None,
    q8_1_workspace_ptr: int | None = None,
    pair_workspace_ptr: int | None = None,
    pair_workspace_nbytes: int = 0,
    r28_enabled: bool | None = None,
) -> _GGUFPairSiluPlan:
    """Resolve one private, launch-local pair-SiLU plan.

    Resolution owns dispatch, shape and workspace-resource selection. Device
    pointers, allocation handles and registry callables stay with execution.
    The plan binds the exact resident weights. The public launcher resolves and
    executes immediately; reuse after resource or policy changes is unsupported.
    """

    resolved_backend = _weight_backend(weight_a, weight_b, backend=backend)
    use_gemv = _resolve_use_gemv_decode(use_gemv_decode)
    operands = (
        _GGUFPairSiluOperand(weight_a),
        _GGUFPairSiluOperand(weight_b),
    )

    def _plan(
        operation: str | None,
        *,
        pair_key: KernelKey | None = None,
        operand_mode: str | None = None,
        library_key: str | None = None,
        q8_1_quantize: bool = False,
        q8_1_library_key: str | None = None,
        expanded_metadata: bool = False,
        metadata_nbytes: int = 0,
        chunks: tuple[tuple[int, int], ...] = (),
        fallback_reason: str | None = None,
    ) -> _GGUFPairSiluPlan:
        return own_launch_decision(_GGUFPairSiluDecision(
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            operand_contracts=tuple(
                _GGUFPairOperandContract(
                    layout=str(operand.weight.spec.layout),
                    quant_key=str(operand.weight.spec.quant_key),
                    out_features=out_features,
                ) for operand in operands
            ),
            operation=operation,
            pair_key=pair_key,
            operand_mode=operand_mode,
            library_key=library_key,
            q8_1_quantize=q8_1_quantize,
            q8_1_library_key=q8_1_library_key,
            expanded_metadata=expanded_metadata,
            metadata_nbytes=metadata_nbytes,
            chunks=chunks,
            use_gemv_decode=use_gemv_decode,
            use_q4_t16_sidecar=use_q4_t16_sidecar,
            use_q4_t16_dual_interleaved=use_q4_t16_dual_interleaved,
            registered_decode_variant=registered_decode_variant,
            layer_id=layer_id,
            r28_enabled=r28_enabled,
            fallback_reason=fallback_reason,
            registry_generation=generation(),
        )).bind(operands)

    dispatch_a = resolve_gguf_linear_dispatch(
        weight_a,
        backend=resolved_backend,
        rows=rows,
    )
    dispatch_b = resolve_gguf_linear_dispatch(
        weight_b,
        backend=resolved_backend,
        rows=rows,
    )
    if rows != 1:
        pair_quants = (dispatch_a.key.quant, dispatch_b.key.quant)
        grid_scope = _long_verifier_scalar_pair_grid_scope.get()
        scalar_pair_grid = grid_scope is not None and (
            (*pair_quants, rows, in_features, out_features)
            in backend_package_capability(
                resolved_backend, "GGUF_LONG_VERIFIER_SCALAR_PAIR_GRID_SHAPES", {}
            ).get(grid_scope, ())
        )
        if scalar_pair_grid or (
            _native_batch_decode_session_enabled
            and set(pair_quants) == {"gguf_iq4_xs", "gguf_q4_k_t16_v1"}
        ):
            # Share a launch across verifier rows without changing the scalar
            # fused activation arithmetic.
            with native_batch_decode_session(False):
                scalar_plan = _resolve_gguf_linear_pair_silu_plan(
                    weight_a, weight_b, rows=1,
                    in_features=in_features, out_features=out_features,
                    backend=resolved_backend, use_gemv_decode=True,
                    use_q4_t16_sidecar=use_q4_t16_sidecar,
                    use_q4_t16_dual_interleaved=use_q4_t16_dual_interleaved,
                    registered_decode_variant=None, layer_id=layer_id,
                    q8_1_workspace_ptr=q8_1_workspace_ptr,
                    pair_workspace_ptr=pair_workspace_ptr,
                    pair_workspace_nbytes=pair_workspace_nbytes,
                    r28_enabled=r28_enabled,
                )
            if scalar_plan.operation == "registered_pair":
                return replace(scalar_plan, rows=rows)
        dense_pair_quant = (
            dispatch_a.key.quant
            if dispatch_a.key.quant == dispatch_b.key.quant
            and dispatch_a.key.quant
            in _Q4_T16_DENSE_QUANTS | {"gguf_q5_k_t16_v1"}
            else None
        )
        # Apply the same prefill-owner rewrite the two singles would get
        # (the raw resolve above does not consult the dense-IQ session or
        # the prefill policy), then gate the fusion on both operands
        # actually taking the admitted cooperative owner: the fused pair
        # is only bit-exact with (and only authorized by) that path.
        # Without a dense-IQ session, or under a pinned incumbent policy,
        # the singles keep the strict/one-wave owner and the pair must
        # fall through to two singles.
        dispatch_a_prefill = _iq_dense_prefill_dispatch(
            dispatch_a,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            slot_path=getattr(getattr(weight_a, "spec", None), "slot_path", None),
        )
        dispatch_b_prefill = _iq_dense_prefill_dispatch(
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            slot_path=getattr(getattr(weight_b, "spec", None), "slot_path", None),
        )
        iq4_xs_dual = (
            dispatch_a.key.quant == dispatch_b.key.quant == "gguf_iq4_xs"
            and int(rows) >= 129
            and in_features % 256 == 0
            and out_features % 16 == 0
            and dispatch_a_prefill.key.variant == dispatch_b_prefill.key.variant
            and dispatch_a_prefill.key.variant
            == _iq4_xs_admitted_prefill_variant(resolved_backend)
        )
        if iq4_xs_dual:
            # Fused IQ4_XS gate/up dual on the cooperative WMMA structure
            # (2026-09-10): bit-exact with the two-singles path (both
            # accumulators are bf16-rounded before the SiLU, exactly like
            # the unfused pair) and measured 1.06x the two 64-column
            # cooperative singles at the 512-row shapes on the XTX.
            iq4_pair_key = KernelKey(
                resolved_backend,
                "linear_pair_silu",
                "gguf_iq4_xs",
                "dense_iq_wmma_prefill_dual_silu_bf16_bf16_out",
            )
            _ensure_linear_kernel_registered(iq4_pair_key)
            if is_registered(iq4_pair_key):
                return _plan(
                    "registered_pair",
                    pair_key=iq4_pair_key,
                    operand_mode="raw_raw",
                    library_key="gguf_iq4_xs",
                )
        q5_pair_variant = (
            _q5_t16_dense_pair_silu_variant(
                int(rows),
                backend=resolved_backend,
                in_features=in_features,
                out_features=out_features,
            )
            if dense_pair_quant == "gguf_q5_k_t16_v1"
            else None
        )
        if q5_pair_variant is not None:
            q5_pair_key = KernelKey(
                resolved_backend,
                "linear_pair_silu",
                dense_pair_quant,
                q5_pair_variant,
            )
            _ensure_linear_kernel_registered(q5_pair_key)
            if is_registered(q5_pair_key):
                return _plan(
                    "registered_pair",
                    pair_key=q5_pair_key,
                    operand_mode="tiles_tiles",
                    library_key=dense_pair_quant,
                )
        production_q4_chunk_groups = (
            _rowtile8_row_chunks(rows)
            if rows > _ROWTILE_MAX_ROWS
            and dense_pair_quant == "gguf_q4_k_t16_v1"
            and _target_verifier_production_q4_rowtile_scope_enabled(
                dispatch_a,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
            )
            and _target_verifier_production_q4_rowtile_scope_enabled(
                dispatch_b,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
            )
            else None
        )
        if production_q4_chunk_groups is not None:
            return _plan(
                "production_q4_chunk_groups",
                chunks=tuple(production_q4_chunk_groups),
            )
        qmicro_q8x2_rowbatch = (
            _native_batch_decode_session_enabled
            and use_gemv
            and dense_pair_quant == "gguf_q4_k_qmicro_t16_v1"
            and registered_decode_variant
            in {
                _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_VARIANT,
                _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT,
            }
        )
        if qmicro_q8x2_rowbatch:
            if (
                registered_decode_variant
                == _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT
                and rows > 8
            ):
                return _plan(
                    None,
                    fallback_reason="qmicro_interleaved_rows_out_of_range",
                )
            fused_key = KernelKey(
                resolved_backend,
                "linear_pair_silu",
                dense_pair_quant,
                registered_decode_variant,
            )
            _ensure_linear_kernel_registered(fused_key)
            if not is_registered(fused_key):
                return _plan(None, fallback_reason="qmicro_q8x2_unregistered")
            if q8_1_workspace_ptr is None or int(q8_1_workspace_ptr) <= 0:
                return _plan(None, fallback_reason="q8_1_workspace_missing")
            return _plan(
                "qmicro_q8x2_rowbatch",
                pair_key=fused_key,
                operand_mode="tiles_tiles",
                library_key=fused_key.quant,
                q8_1_quantize=True,
                q8_1_library_key="gguf_q4_k",
                chunks=tuple(_rowtile8_row_chunks(rows)),
            )
        pack8_wmma_key = _pack8_dual_wmma_silu_dispatch(
            dispatch_a,
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            use_wmma=_resolve_use_wmma_prefill(None),
        )
        if pack8_wmma_key is not None:
            return _plan(
                "registered_pair",
                pair_key=pack8_wmma_key,
                operand_mode="pack8_pack8",
                library_key=pack8_wmma_key.quant,
            )
        qmicro_metadata_nbytes = (
            (out_features // 16) * (in_features // 256) * 256
        )
        use_expanded_qmicro_metadata = (
            rows >= _Q4_QMICRO_T16_EXPANDED_META_MIN_ROWS
            and dispatch_a.key.quant == dispatch_b.key.quant
            == "gguf_q4_k_qmicro_t16_v1"
            and pair_workspace_ptr is not None
            and int(pair_workspace_ptr) > 0
            and int(pair_workspace_nbytes) >= 2 * qmicro_metadata_nbytes
        )
        t16_wmma_key = _q4_t16_dual_wmma_silu_dispatch(
            dispatch_a,
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            layer_id=layer_id,
            expanded_metadata=use_expanded_qmicro_metadata,
            r28_enabled=r28_enabled,
        )
        if t16_wmma_key is not None:
            return _plan(
                (
                    "t16_wmma_expanded"
                    if use_expanded_qmicro_metadata
                    else "registered_pair"
                ),
                pair_key=t16_wmma_key,
                operand_mode="tiles_tiles",
                library_key=t16_wmma_key.quant,
                expanded_metadata=use_expanded_qmicro_metadata,
                metadata_nbytes=qmicro_metadata_nbytes,
            )
        t16_rowtile_key = _q4_t16_dual_rowtile_silu_dispatch(
            dispatch_a,
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            use_sidecar=use_q4_t16_sidecar,
            native_batch=(
                _native_batch_decode_session_enabled
                or _target_verifier_production_q4_rowtile_scope_enabled(
                    dispatch_a,
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                )
            ),
        )
        decode_tiles_a = None
        decode_tiles_b = None
        allocation_name = (
            "tiles"
            if dispatch_a.key.quant == dispatch_b.key.quant
            and dispatch_a.key.quant in _Q4_T16_DENSE_QUANTS
            else "decode_tiles"
        )
        try:
            decode_tiles_a = weight_a.allocation(allocation_name)
            decode_tiles_b = weight_b.allocation(allocation_name)
        except KeyError:
            pass
        if (
            t16_rowtile_key is not None
            and decode_tiles_a is not None
            and decode_tiles_b is not None
        ):
            return _plan(
                "registered_pair",
                pair_key=t16_rowtile_key,
                operand_mode=(
                    "tiles_tiles"
                    if allocation_name == "tiles"
                    else "decode_tiles_pair"
                ),
                library_key=t16_rowtile_key.quant,
            )
        fused_rowtile_key = _pack8_dual_rowtile_silu_dispatch(
            dispatch_a,
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            use_rowtile=_resolve_use_q4k_rowtile(None),
            native_batch=_native_batch_decode_session_enabled,
        )
        if fused_rowtile_key is None:
            return _plan(None, fallback_reason="unsupported_prefill_pair")
        return _plan(
            "registered_pair",
            pair_key=fused_rowtile_key,
            operand_mode="pack8_pack8",
            library_key=fused_rowtile_key.quant,
        )

    if not use_gemv:
        return _plan(None, fallback_reason="gemv_decode_disabled")
    dense_pair_quant = (
        dispatch_a.key.quant
        if dispatch_a.key.quant == dispatch_b.key.quant
        and dispatch_a.key.quant in _Q4_T16_DENSE_QUANTS
        else None
    )
    q4_t16_decode = (
        None
        if dense_pair_quant is None
        else KernelKey(
            resolved_backend,
            "linear",
            dense_pair_quant,
            "dense_single_local32_bf16_bf16_out",
        )
    )
    q4_t16_pair_variant = (
        registered_decode_variant or "dense_dual_local32_bf16_bf16_out"
    )
    if (
        _native_batch_decode_session_enabled
        and dense_pair_quant == "gguf_q4_k_t16_v1"
        and q4_t16_pair_variant
        == _Q4_T16_DENSE_PAIR_SILU_SPLIT_WEIGHT_VARIANT
    ):
        q4_t16_pair_variant = _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_VARIANT
    q4_t16_pair_silu = (
        None
        if dense_pair_quant is None
        else KernelKey(
            resolved_backend,
            "linear_pair_silu",
            dense_pair_quant,
            q4_t16_pair_variant,
        )
    )
    if q4_t16_pair_silu is not None:
        _ensure_linear_kernel_registered(q4_t16_pair_silu)
    if (
        q4_t16_decode is not None
        and q4_t16_pair_silu is not None
        and dispatch_a.key == q4_t16_decode
        and dispatch_b.key == q4_t16_decode
        and is_registered(q4_t16_pair_silu)
    ):
        needs_q8_1 = (
            q4_t16_pair_silu.variant in _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_VARIANTS
        )
        if needs_q8_1 and (
            q8_1_workspace_ptr is None or int(q8_1_workspace_ptr) <= 0
        ):
            return _plan(None, fallback_reason="q8_1_workspace_missing")
        return _plan(
            "q4_t16_q8_1x2" if needs_q8_1 else "q4_t16_pair",
            pair_key=q4_t16_pair_silu,
            operand_mode="tiles_tiles",
            library_key=q4_t16_pair_silu.quant,
            q8_1_quantize=needs_q8_1,
            q8_1_library_key="gguf_q4_k" if needs_q8_1 else None,
        )
    # IQ4_XS local32 gate/up decode dual (2026-09-11): fires only when both
    # sides dispatch to the local32 decode owner at rows == 1 (the same
    # execution-owner gate as the single route). The fused owner is
    # bit-exact with single/single/silu_mul (per-column accumulation is
    # the single's; both accumulators bf16-round before the SiLU exactly
    # where the elementwise kernel would read them), so it needs no new
    # accuracy evidence beyond the already-gated local32 route: the gate
    # compares identical arithmetic, not an approximation class.
    # Apply the same decode-owner rewrite the singles would get (the raw
    # resolve above does not consult the dense-IQ session or the decode
    # policy), then gate the fusion on both operands actually taking the
    # local32 owner: the fused dual is only authorized on that path.
    dispatch_a_decode = _iq_dense_decode_dispatch(
        dispatch_a,
        rows=rows,
        out_features=out_features,
    )
    dispatch_b_decode = _iq_dense_decode_dispatch(
        dispatch_b,
        rows=rows,
        out_features=out_features,
    )
    iq4_xs_local32_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_iq4_xs",
        "local32_gemv_bf16_bf16_out",
    )
    iq4_xs_local32_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_iq4_xs",
        "local32_pair_silu_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(iq4_xs_local32_pair)
    if (
        rows == 1
        and dispatch_a_decode.key == iq4_xs_local32_decode
        and dispatch_b_decode.key == iq4_xs_local32_decode
        and in_features % 256 == 0
        and out_features % 8 == 0
        and is_registered(iq4_xs_local32_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=iq4_xs_local32_pair,
            operand_mode="raw_raw",
            library_key="gguf_iq4_xs",
        )
    q4_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q4_k",
        "pack8_bf16_bf16_out",
    )
    # E6b-1: (IQ4_XS gate, Q4_K up) mixed pair + SiLU (2026-09-25): the
    # ordered (23, 12) family - 7 gate/up layers in the UD artifact. Side
    # A takes the session-qualified local32 decode owner (the same
    # execution-owner gate as the IQ4 same-quant dual); side B takes the
    # Q4_K dense decode owner - the same side-B contract plain's q6_q4
    # mixed route uses. The fused owner is bit-exact with
    # single/single/silu_mul (side A is the local32 dual's split-K chain,
    # side B the dense Q4T16 single's single-wave chain, both bf16-rounded
    # exactly where silu_mul_separate_out would read them), so it owes no
    # new accuracy evidence beyond the already-gated singles. The reversed
    # order (12, 23) and the other mixed families are separate units.
    iq4_q4_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_iq4_xs+gguf_q4_k_t16_v1",
        "iq4_q4_pair_silu_bf16_bf16_out",
    )
    q4_t16_dense_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q4_k_t16_v1",
        "dense_single_local32_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(iq4_q4_pair)
    if (
        rows == 1
        and dispatch_a_decode.key == iq4_xs_local32_decode
        and dispatch_b.key == q4_t16_dense_decode
        and in_features % 256 == 0
        and out_features % 8 == 0
        and is_registered(iq4_q4_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=iq4_q4_pair,
            operand_mode="raw_tiles",
            library_key=iq4_q4_pair.quant,
        )
    # E6b-2 mirror: (Q4_K gate, IQ4_XS up) mixed pair + SiLU (2026-09-25):
    # the ordered (12, 23) family - 6 gate/up layers. Side A takes the
    # Q4_K dense decode owner (tiles), side B the session-qualified
    # local32 owner (raw), and the fused epilogue applies SiLU to the Q4
    # chain - the geometry-order swap the mirror wrapper handles. Same
    # exactness contract as E6b-1 with the gate/up roles exchanged; the
    # other mixed families remain separate units.
    q4_iq4_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q4_k_t16_v1+gguf_iq4_xs",
        "q4_iq4_pair_silu_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(q4_iq4_pair)
    if (
        rows == 1
        and dispatch_a.key == q4_t16_dense_decode
        and dispatch_b_decode.key == iq4_xs_local32_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(q4_iq4_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=q4_iq4_pair,
            operand_mode="tiles_raw",
            library_key=q4_iq4_pair.quant,
        )
    # E6b-3: (IQ4_XS gate, Q5_K up) mixed pair + SiLU (2026-09-25): the
    # ordered (23, 4) family - 3 gate/up layers, the largest remaining
    # mixed combo after 2a/2b. Side A is the session-qualified local32
    # decode owner (raw), exactly like E6b-1; side B is the Q5_T16 decode
    # owner the E4a policy table routes to the exact tile8 chain at this
    # shape (t16 abi, resolved before this route runs). The fused owner
    # is bit-exact with single/single/silu_mul - side A unchanged, side B
    # the tile8 single's 4-group chain emulated in wave 0 - so it owes no
    # new accuracy evidence beyond the already-gated singles. Other
    # remaining mixed combos are separate units.
    iq4_q5_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_iq4_xs+gguf_q5_k_t16_v1",
        "iq4_q5_pair_silu_bf16_bf16_out",
    )
    q5_t16_tile8_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q5_k_t16_v1",
        "t16_gemv_decode_tile8_bf16_bf16_out",
    )
    # The raw resolve above does not consult the shape policy the singles
    # get for their decode sibling; apply the same rewrite here so the
    # route gates on the owner production actually selects (the E4a tile8
    # entry for this (K, N)) rather than the direct parent.
    dispatch_b_c1 = _t16_c1_variant_dispatch(
        dispatch_b,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    _ensure_linear_kernel_registered(iq4_q5_pair)
    if (
        rows == 1
        and dispatch_a_decode.key == iq4_xs_local32_decode
        and dispatch_b_c1.key == q5_t16_tile8_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(iq4_q5_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=iq4_q5_pair,
            operand_mode="raw_tiles",
            library_key=iq4_q5_pair.quant,
        )
    # E6b-4: (Q4_K gate, Q5_K up) mixed pair + SiLU (2026-09-25): the
    # ordered (12, 4) family - 3 gate/up layers, tied for largest
    # remaining (census-share tie-break over Q3_K->IQ4_XS). Neither
    # side is IQ4: gate side A is the Q4_K T16 decode owner (dense
    # single, raw-resolved like E6b-2), up side B the Q5_T16 tile8 c1
    # owner the E4a policy selects at this shape (dispatch_b_c1 from the
    # E6b-3 block above). Both sides read T16 tiles. Bit-exact with
    # q4 single + q5 tile8 single + silu_mul; no new accuracy evidence
    # beyond the already-gated singles. Other remaining mixed combos
    # are separate units.
    q4_q5_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q4_k_t16_v1+gguf_q5_k_t16_v1",
        "q4_q5_pair_silu_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(q4_q5_pair)
    if (
        rows == 1
        and dispatch_a.key == q4_t16_dense_decode
        and dispatch_b_c1.key == q5_t16_tile8_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(q4_q5_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=q4_q5_pair,
            operand_mode="tiles_tiles",
            library_key=q4_q5_pair.quant,
        )
    # E6b-6: (Q5_K gate, Q4_K up) mixed pair + SiLU (2026-09-25): the
    # ordered (4, 12) family - 2 gate/up layers (blocks 24, 26), the
    # largest remaining mixed combo after 2a-2d (fresh census). Exact
    # role-swap of the E6b-4 block above: gate side A is the Q5_T16
    # tile8 c1 owner the E4a policy selects at this shape (dispatch_a_c1
    # below applies the same single-policy rewrite the gate's own route
    # gets), up side B the raw-resolved Q4_K dense decode owner. Both
    # sides read T16 tiles; the wrapper reorders to C geometry order so
    # side A runs the Q4 chain (up) and GATE_IS_Q4=true takes the gate
    # from side B's tile8 chain. Bit-exact with q5 tile8 single + q4
    # single + silu_mul; no new accuracy evidence beyond the gated
    # singles. Other remaining mixed combos are separate units.
    dispatch_a_c1 = _t16_c1_variant_dispatch(
        dispatch_a,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    q5_q4_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q5_k_t16_v1+gguf_q4_k_t16_v1",
        "q5_q4_pair_silu_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(q5_q4_pair)
    if (
        rows == 1
        and dispatch_a_c1.key == q5_t16_tile8_decode
        and dispatch_b.key == q4_t16_dense_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(q5_q4_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=q5_q4_pair,
            operand_mode="tiles_tiles",
            library_key=q5_q4_pair.quant,
        )
    # E6 closeout (2026-09-25): the three remaining one-layer mixed
    # families from the fresh per-block decode recount - (IQ3_S gate,
    # IQ4_XS up) at layer 11, (IQ4_NL gate, Q5_K up) at layer 50, and
    # (Q5_K gate, Q6_K qmicro-planar up) at layer 63. All three gate on
    # the exact owners production selects (the dense-IQ session rewrite
    # with the spec's slot_path for the raw-IQ sides - both sides of
    # layer 11 take the session's local32 decode owner, no ffn_gate pin
    # - and the E4a tile8 c1 rewrite for Q5) and passed the same
    # allocations the singles read; all three are bit-exact with
    # single/single/silu_mul. Screens (4 runs each, 2026-09-25) closed
    # two negative: (IQ3_S, IQ4_XS) 0.97-0.99x and (Q5_K, Q6 planar)
    # 0.60-0.61x, both below the pre-registered >=1.00 gate, so their
    # routes do not fire here (dormant kernels + REFACTOR entries,
    # E6b-5 pattern). Only (IQ4_NL gate, Q5_K up) shipped at 1.03-1.04x.
    dispatch_a_slot = _iq_dense_decode_dispatch(
        dispatch_a,
        rows=rows,
        out_features=out_features,
        slot_path=getattr(getattr(weight_a, "spec", None), "slot_path", None),
    )
    dispatch_b_slot = _iq_dense_decode_dispatch(
        dispatch_b,
        rows=rows,
        out_features=out_features,
        slot_path=getattr(getattr(weight_b, "spec", None), "slot_path", None),
    )
    iq4nl_q5_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_iq4_nl+gguf_q5_k_t16_v1",
        "iq4nl_q5_pair_silu_bf16_bf16_out",
    )
    iq4_nl_local32_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_iq4_nl",
        "local32_gemv_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(iq4nl_q5_pair)
    if (
        rows == 1
        and dispatch_a_slot.key == iq4_nl_local32_decode
        and dispatch_b_c1.key == q5_t16_tile8_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(iq4nl_q5_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=iq4nl_q5_pair,
            operand_mode="raw_tiles",
            library_key=iq4nl_q5_pair.quant,
        )
    # E6 same-quant closeout (2026-09-25): (IQ4_NL gate, IQ4_NL up) -
    # the only remaining same-quant combo without a fused owner (fresh
    # production probe + census adjudication: Q4_K/Q4_K's 5 layers
    # already run the pre-existing dense-dual route at 4.84
    # launches/token, Q5_K/Q5_K closed negative 0.93x in E6a, and
    # Q3_K/Q3_K's single layer has no A-side strict-Q3 kind - the
    # strict-emulation class screened 0.60-0.61x in the E6 closeout
    # unit, so it stays a recorded capability gap with a clearing
    # command). Both sides take the dense-IQ session's local32 decode
    # owner (raw layout, slot_path per side) - the same session keys
    # the E6 closeout IQ4_NL gate routes on - and gate-first order
    # matches the C geometry: side A = A_KIND=2 (the NL single's
    # split-K verbatim), side B = B_KIND=4 (the same body mirrored
    # into side B, staging only). The scalar fused arithmetic can differ from
    # separate projections plus SiLU; qualified verifier grids use this same
    # plan so they do not change the scalar result.
    iq4nl_nl_pair = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_iq4_nl+gguf_iq4_nl",
        "iq4nl_nl_pair_silu_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(iq4nl_nl_pair)
    if (
        rows == 1
        and dispatch_a_slot.key == iq4_nl_local32_decode
        and dispatch_b_slot.key == iq4_nl_local32_decode
        and in_features % 256 == 0
        and out_features % 16 == 0
        and is_registered(iq4nl_nl_pair)
    ):
        return _plan(
            "registered_pair",
            pair_key=iq4nl_nl_pair,
            operand_mode="raw_raw",
            library_key=iq4nl_nl_pair.quant,
        )
    # Q5 T16 gate/up decode dual: requires the direct-GEMV singles at rows == 1.
    # Tile8 singles do not enter this route. The inherited policy variant must
    # also be registered under Q5; a Q4 policy variant does not satisfy that key.
    # Re-screen against the two-single + SiLU chain before changing this
    # dispatch condition (docs/PLAN.md, Deferred Engineering Backlog).
    q5_t16_decode = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q5_k_t16_v1",
        "t16_gemv_decode_bf16_bf16_out",
    )
    q5_t16_pair_variant = (
        registered_decode_variant or "q5_dense_dual_silu_gemv_decode_bf16_bf16_out"
    )
    q5_t16_pair_silu = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q5_k_t16_v1",
        q5_t16_pair_variant,
    )
    _ensure_linear_kernel_registered(q5_t16_pair_silu)
    if (
        rows == 1
        and dispatch_a.key == q5_t16_decode
        and dispatch_b.key == q5_t16_decode
        and is_registered(q5_t16_pair_silu)
    ):
        return _plan(
            "registered_pair",
            pair_key=q5_t16_pair_silu,
            operand_mode="tiles_tiles",
            library_key=q5_t16_pair_silu.quant,
        )
    fused_key = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q4_k",
        registered_decode_variant or "pack8_dual_decode_bf16_bf16_out",
    )
    t16_sidecar_key = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q4_k",
        "t16_sidecar_dual_decode_bf16_bf16_out",
    )
    t16_dual_interleaved_key = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        "gguf_q4_k",
        "t16_dual_interleaved_sidecar_decode_bf16_bf16_out",
    )
    _ensure_linear_kernel_registered(fused_key)
    decode_tiles_dual = None
    try:
        decode_tiles_dual = weight_a.allocation("decode_tiles_dual")
    except KeyError:
        pass
    if (
        dispatch_a.key == q4_decode
        and dispatch_b.key == q4_decode
        and use_q4_t16_sidecar
        and use_q4_t16_dual_interleaved
        and decode_tiles_dual is not None
        and is_registered(t16_dual_interleaved_key)
    ):
        return _plan(
            "registered_pair",
            pair_key=t16_dual_interleaved_key,
            operand_mode="decode_tiles_dual",
            library_key="gguf_q4_k_t16_v1",
        )
    decode_tiles_a = None
    decode_tiles_b = None
    try:
        decode_tiles_a = weight_a.allocation("decode_tiles")
        decode_tiles_b = weight_b.allocation("decode_tiles")
    except KeyError:
        pass
    if (
        dispatch_a.key == q4_decode
        and dispatch_b.key == q4_decode
        and use_q4_t16_sidecar
        and decode_tiles_a is not None
        and decode_tiles_b is not None
        and is_registered(t16_sidecar_key)
    ):
        return _plan(
            "registered_pair",
            pair_key=t16_sidecar_key,
            operand_mode="decode_tiles_pair",
            library_key="gguf_q4_k_t16_v1",
        )
    if (
        dispatch_a.key != q4_decode
        or dispatch_b.key != q4_decode
        or not is_registered(fused_key)
    ):
        return _plan(None, fallback_reason="unsupported_decode_pair")
    return _plan(
        "registered_pair",
        pair_key=fused_key,
        operand_mode="pack8_pack8",
        library_key=fused_key.quant,
    )


def _pair_silu_operand_pointers(
    mode: str,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
) -> tuple[int, ...]:
    """Read one plan's late device operands from its exact weight owners."""

    if mode == "tiles_tiles":
        return (
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
        )
    if mode == "raw_raw":
        return (
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
        )
    if mode == "raw_tiles":
        return (
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
        )
    if mode == "tiles_raw":
        return (
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
        )
    if mode == "decode_tiles_pair":
        return (
            weight_a.allocation("decode_tiles").tensor.ptr,
            weight_b.allocation("decode_tiles").tensor.ptr,
        )
    if mode == "decode_tiles_dual":
        return (weight_a.allocation("decode_tiles_dual").tensor.ptr,)
    if mode == "pack8_pack8":
        return (
            weight_a.allocation("qweight").tensor.ptr,
            weight_a.allocation("scales").tensor.ptr,
            weight_a.allocation("mins").tensor.ptr,
            weight_b.allocation("qweight").tensor.ptr,
            weight_b.allocation("scales").tensor.ptr,
            weight_b.allocation("mins").tensor.ptr,
        )
    raise ValueError(f"unknown GGUF pair-SiLU operand mode {mode!r}")


def _execute_gguf_linear_pair_silu_plan(
    plan: _GGUFPairSiluPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    *,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    q8_1_workspace_ptr: int | None = None,
    pair_workspace_ptr: int | None = None,
    pair_workspace_nbytes: int = 0,
) -> bool:
    """Execute one private pair-SiLU plan, resolving pointers and callables now."""

    operation = plan.operation
    if operation is None:
        return False
    if generation() != plan.registry_generation:
        raise ValueError("GGUF pair-SiLU plan registry changed since resolution")
    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b), plan.operands)
    ):
        if operand.weight is not weight:
            raise ValueError(f"GGUF pair-SiLU operand {index} owner changed")

    rows = plan.rows
    in_features = plan.in_features
    out_features = plan.out_features

    if operation == "production_q4_chunk_groups":
        token = _target_verifier_rowtile_chunk_child_enabled.set(True)
        try:
            for chunk_rows, row_base in plan.chunks:
                launched = launch_gguf_linear_pair_silu(
                    weight_a,
                    weight_b,
                    int(x_ptr) + row_base * in_features * DType.BF16.itemsize,
                    int(out_ptr)
                    + row_base * out_features * DType.BF16.itemsize,
                    chunk_rows,
                    in_features,
                    out_features,
                    backend=plan.backend,
                    stream=stream,
                    libraries=libraries,
                    runtime=runtime,
                    use_gemv_decode=plan.use_gemv_decode,
                    use_q4_t16_sidecar=plan.use_q4_t16_sidecar,
                    use_q4_t16_dual_interleaved=plan.use_q4_t16_dual_interleaved,
                    registered_decode_variant=plan.registered_decode_variant,
                    layer_id=plan.layer_id,
                    q8_1_workspace_ptr=q8_1_workspace_ptr,
                    pair_workspace_ptr=pair_workspace_ptr,
                    pair_workspace_nbytes=pair_workspace_nbytes,
                    r28_enabled=plan.r28_enabled,
                )
                if not launched:
                    raise RuntimeError(
                        "admitted production Q4 verifier chunk lost its "
                        "rowtile owner"
                    )
        finally:
            _target_verifier_rowtile_chunk_child_enabled.reset(token)
        return True

    pair_key = plan.pair_key
    if pair_key is None:
        raise ValueError(f"GGUF pair-SiLU plan {operation!r} has no kernel key")
    fn = resolve(
        backend=pair_key.backend,
        layer=pair_key.layer,
        quant=pair_key.quant,
        variant=pair_key.variant,
    )
    kwargs = {"stream": stream, "runtime": runtime}
    library = _variant_scoped_library(
        libraries, pair_key,
        fallback_keys=() if plan.library_key is None else (plan.library_key,),
    )
    if library is not None:
        kwargs["library"] = library

    if operation == "qmicro_q8x2_rowbatch":
        if q8_1_workspace_ptr is None or int(q8_1_workspace_ptr) <= 0:
            return False
        tiles_a_ptr = weight_a.allocation("tiles").tensor.ptr
        tiles_b_ptr = weight_b.allocation("tiles").tensor.ptr
        q4_library = (
            None
            if libraries is None or plan.q8_1_library_key is None
            else libraries.get(plan.q8_1_library_key)
        )
        interleaved_activations = (
            pair_key.variant
            == _Q4_T16_DENSE_PAIR_SILU_Q8_1X2_ROWTILE8_INTERLEAVED_VARIANT
        )
        for chunk_rows, row_base in plan.chunks:
            x_chunk = int(x_ptr) + row_base * in_features * 2
            if interleaved_activations:
                gguf_q4_k_quantize_bf16_q8_1x2_interleaved(
                    x_chunk,
                    int(q8_1_workspace_ptr),
                    chunk_rows,
                    4 if chunk_rows <= 4 else 8,
                    in_features,
                    stream=stream,
                    library=q4_library,
                    runtime=runtime,
                )
            else:
                gguf_q4_k_quantize_bf16_q8_1x2(
                    x_chunk,
                    int(q8_1_workspace_ptr),
                    chunk_rows,
                    in_features,
                    stream=stream,
                    library=q4_library,
                    runtime=runtime,
                )
            fn(
                int(q8_1_workspace_ptr),
                tiles_a_ptr,
                tiles_b_ptr,
                int(out_ptr) + row_base * out_features * 2,
                chunk_rows,
                in_features,
                out_features,
                **kwargs,
            )
        return True

    if operation == "q4_t16_pair":
        fn(
            int(x_ptr),
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
        return True

    if operation == "q4_t16_q8_1x2":
        if q8_1_workspace_ptr is None or int(q8_1_workspace_ptr) <= 0:
            return False
        q4_library = (
            None
            if libraries is None or plan.q8_1_library_key is None
            else libraries.get(plan.q8_1_library_key)
        )
        gguf_q4_k_quantize_bf16_q8_1x2(
            x_ptr,
            int(q8_1_workspace_ptr),
            rows,
            in_features,
            stream=stream,
            library=q4_library,
            runtime=runtime,
        )
        fn(
            int(q8_1_workspace_ptr),
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
        return True

    if operation == "t16_wmma_expanded":
        if plan.expanded_metadata and (
            pair_workspace_ptr is None
            or int(pair_workspace_ptr) <= 0
            or int(pair_workspace_nbytes) < 2 * plan.metadata_nbytes
        ):
            return False
        common = (
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
        )
        if plan.expanded_metadata:
            assert pair_workspace_ptr is not None
            fn(
                *common,
                int(pair_workspace_ptr),
                int(pair_workspace_ptr) + plan.metadata_nbytes,
                out_ptr,
                rows,
                in_features,
                out_features,
                **kwargs,
            )
        else:
            fn(
                *common,
                out_ptr,
                rows,
                in_features,
                out_features,
                **kwargs,
            )
        return True

    if operation != "registered_pair" or plan.operand_mode is None:
        raise ValueError(f"unknown GGUF pair-SiLU plan operation {operation!r}")
    operands = _pair_silu_operand_pointers(
        plan.operand_mode,
        weight_a,
        weight_b,
    )
    fn(
        x_ptr,
        *operands,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )
    return True


def _launch_tile256_pair_silu(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    backend: str | None,
    stream: int,
    runtime,
) -> bool:
    """Run a bulk-prefill gate/up pair through the backend's 256-tile owner.

    T16 and raw-IQ operands may be mixed. Each side keeps the admission its
    single projection has: FP16 staging for T16, an open dense-IQ prefill
    session without a strict slot pin for raw IQ.
    """

    workspace = prefill_f16_staging_workspace()
    if workspace is None:
        return False
    resolved_backend = _weight_backend(weight_a, backend=backend)
    min_rows = backend_package_capability(
        resolved_backend, "GGUF_TILE256_PREFILL_PAIR_MIN_ROWS", {}
    ).get((int(in_features), int(out_features)))
    stage_ptr = _prefill_f16_stage_ptr(int(rows) * int(in_features))
    if not tile_rows_admitted(int(rows), 256, min_rows) or stage_ptr <= 0:
        return False
    operands = []
    for weight in (weight_a, weight_b):
        spec = getattr(weight, "spec", None)
        if weight.has_allocation("tiles"):
            admitted = prefill_f16_staging_enabled()
            operand = weight.allocation("tiles").tensor.ptr
        elif weight.has_allocation("raw"):
            admitted = (
                iq_dense_mmq_workspace() is not None
                and getattr(spec, "slot_path", None) not in iq_dense_mmq_strict_slots()
            )
            operand = weight.allocation("raw").tensor.ptr
        else:
            return False
        if not admitted:
            return False
        operands.append(operand)
    key = KernelKey(
        resolved_backend,
        "linear_pair_silu",
        f"{weight_a.spec.quant_key}+{weight_b.spec.quant_key}",
        "dense_tile256_prefill_fp16_in_bf16_out",
    )
    if not is_registered(key):
        return False
    from hipengine.kernels.hip_gfx1100.fused.gguf_ops import gguf_cast_bf16_to_f16

    fn = resolve(
        backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant
    )
    _invalidate_wide_f16_pair()
    gguf_cast_bf16_to_f16(
        x_ptr,
        stage_ptr,
        int(rows) * int(in_features),
        stream=stream,
        runtime=runtime,
    )
    fn(
        stage_ptr,
        operands[0],
        operands[1],
        out_ptr,
        rows,
        in_features,
        out_features,
        stream=stream,
        runtime=runtime,
    )
    return True


def launch_gguf_linear_pair_silu(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    backend: str | None = None,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
    use_gemv_decode: bool | None = None,
    use_q4_t16_sidecar: bool = True,
    use_q4_t16_dual_interleaved: bool = True,
    registered_decode_variant: str | None = None,
    layer_id: int | None = None,
    q8_1_workspace_ptr: int | None = None,
    pair_workspace_ptr: int | None = None,
    pair_workspace_nbytes: int = 0,
    r28_enabled: bool | None = None,
) -> bool:
    """Launch a registered gate/up pair plus SiLU, or return False."""

    if _launch_tile256_pair_silu(
        weight_a,
        weight_b,
        x_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        backend=backend,
        stream=stream,
        runtime=runtime,
    ):
        return True
    plan = _resolve_gguf_linear_pair_silu_plan(
        weight_a,
        weight_b,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        backend=backend,
        use_gemv_decode=use_gemv_decode,
        use_q4_t16_sidecar=use_q4_t16_sidecar,
        use_q4_t16_dual_interleaved=use_q4_t16_dual_interleaved,
        registered_decode_variant=registered_decode_variant,
        layer_id=layer_id,
        q8_1_workspace_ptr=q8_1_workspace_ptr,
        pair_workspace_ptr=pair_workspace_ptr,
        pair_workspace_nbytes=pair_workspace_nbytes,
        r28_enabled=r28_enabled,
    )
    return _execute_gguf_linear_pair_silu_plan(
        plan,
        weight_a,
        weight_b,
        x_ptr,
        out_ptr,
        stream=stream,
        libraries=libraries,
        runtime=runtime,
        q8_1_workspace_ptr=q8_1_workspace_ptr,
        pair_workspace_ptr=pair_workspace_ptr,
        pair_workspace_nbytes=pair_workspace_nbytes,
    )


def _resolve_gguf_linear_pair_kind(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int,
    activation_dtype: str,
    output_dtype: str,
    backend: str,
    use_wmma: bool,
    use_gemv: bool,
    registered_decode_only: bool,
    registered_decode_variant: str | None = None,
) -> str:
    dispatch_a = _pack8_decode_dispatch(
        resolve_gguf_linear_dispatch(
            weight_a,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            rows=rows,
        ),
        rows=rows,
        out_features=out_features,
    )
    dispatch_b = _pack8_decode_dispatch(
        resolve_gguf_linear_dispatch(
            weight_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=backend,
            rows=rows,
        ),
        rows=rows,
        out_features=out_features_b,
    )
    if _t16_f16_rocblas_prefill_session.get() is not None:
        rewritten = tuple(
            _q6_t16_f16_rocblas_prefill_dispatch(
                dispatch,
                rows=rows,
                in_features=in_features,
                out_features=outputs,
            )
            for dispatch, outputs in (
                (dispatch_a, out_features),
                (dispatch_b, out_features_b),
            )
        )
        rewritten_count = sum(
            candidate is not original
            for candidate, original in zip(rewritten, (dispatch_a, dispatch_b))
        )
        if rewritten_count == 2:
            session = _t16_f16_rocblas_prefill_session.get()
            assert session is not None
            inplace = tuple(
                session.activation_is_inplace(
                    rows,
                    in_features,
                    outputs,
                    quant=dispatch.key.quant,
                )
                for dispatch, outputs in (
                    (dispatch_a, out_features),
                    (dispatch_b, out_features_b),
                )
            )
            if inplace[0] == inplace[1]:
                return "t16_f16_rocblas_shared_activation"
            return "none"
        if (
            rewritten_count == 1
            and rewritten[0] is not dispatch_a
            and rewritten[1] is dispatch_b
        ):
            session = _t16_f16_rocblas_prefill_session.get()
            assert session is not None
            pair_only_spec = session.pair_only_second_operand(
                rows,
                in_features,
                out_features,
                out_features_b,
                first_quant=dispatch_a.key.quant,
                second_quant=dispatch_b.key.quant,
            )
            if pair_only_spec is not None:
                _tile, variant, second_inplace = pair_only_spec
                first_inplace = session.activation_is_inplace(
                    rows,
                    in_features,
                    out_features,
                    quant=dispatch_a.key.quant,
                )
                pair_key = KernelKey(
                    dispatch_b.key.backend,
                    "linear",
                    dispatch_b.key.quant,
                    variant,
                )
                if first_inplace == second_inplace and is_registered(pair_key):
                    return "t16_f16_rocblas_pair_only_second"
        if rewritten_count:
            # A mixed candidate/exact pair has no ordinary shared-activation
            # ABI. Decline unless an explicit ordered pair-only policy matched.
            return "none"
    q6_q4_pair_key = KernelKey(
        backend,
        "linear_pair",
        "gguf_q6_k_t16_v1+gguf_q4_k_t16_v1",
        "mixed_grid_bf16_bf16_out",
    )
    q6_q4_shapes = backend_package_capability(
        backend,
        "GGUF_Q6_Q4_T16_MIXED_GRID_DECODE_SHAPES",
        (),
    )
    if (
        not _native_batch_decode_session_enabled
        and (rows, in_features, out_features, out_features_b) in q6_q4_shapes
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and dispatch_a.abi == dispatch_b.abi == "t16"
        and dispatch_a.key.quant == "gguf_q6_k_t16_v1"
        and dispatch_a.key.variant == "t16_gemv_decode_bf16_bf16_out"
        and dispatch_b.key.quant == "gguf_q4_k_t16_v1"
        and dispatch_b.key.variant == "dense_single_local32_bf16_bf16_out"
        and is_registered(q6_q4_pair_key)
    ):
        return "q6_q4_t16_mixed_grid"

    narrow_shapes = backend_package_capability(
        backend,
        "GGUF_NARROW_KV_PAIR_DECODE_SHAPES",
        (),
    )
    if (
        not _native_batch_decode_session_enabled
        and (rows, in_features, out_features, out_features_b) in narrow_shapes
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and dispatch_a.abi == dispatch_b.abi == "t16"
    ):
        narrow_a = _t16_c1_variant_dispatch(
            dispatch_a,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
        narrow_b = _t16_c1_variant_dispatch(
            dispatch_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features_b,
        )
        q4_key = KernelKey(
            backend,
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_single_col4_bf16_bf16_out",
        )
        q6_key = KernelKey(
            backend,
            "linear",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_decode_bf16_bf16_out",
        )
        q4_q4_pair_key = KernelKey(
            backend,
            "linear_pair",
            "gguf_q4_k_t16_v1",
            "narrow_col4_pair_bf16_bf16_out",
        )
        q4_q6_pair_key = KernelKey(
            backend,
            "linear_pair",
            "gguf_q4_k_t16_v1+gguf_q6_k_t16_qmicro_planar_v1",
            "narrow_col4_planar_pair_bf16_bf16_out",
        )
        if (
            narrow_a.key == q4_key
            and narrow_b.key == q4_key
            and is_registered(q4_q4_pair_key)
        ):
            return "q4_q4_t16_narrow_col4"
        if (
            narrow_a.key == q4_key
            and narrow_b.key == q6_key
            and is_registered(q4_q6_pair_key)
        ):
            return "q4_q6_t16_narrow_col4_planar"

    dense_f32_pair_key = KernelKey(
        backend,
        "linear_pair",
        "f32",
        "bf16_hidden_bf16_out",
    )
    dense_f32_pair_capability = backend_package_capability(
        backend,
        "GGUF_DENSE_F32_ALPHA_BETA_PAIR_DECODE_CAPABILITY",
        {},
    )
    dense_f32_single_key = KernelKey(
        backend,
        "dense_gemv",
        "f32",
        "bf16_hidden_bf16_out",
    )
    if (
        production_or_unprofiled_enabled()
        and capability_allows_dense_f32_pair(
            dense_f32_pair_capability,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            out_features_b=out_features_b,
        )
        and activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and dispatch_a.abi == dispatch_b.abi == "dense_bf16"
        and dispatch_a.key == dispatch_b.key == dense_f32_single_key
        and is_registered(dense_f32_pair_key)
    ):
        return "dense_f32_alpha_beta"

    if use_wmma and rows > 1:
        q8_t16_dual_wmma = KernelKey(
            backend,
            "linear_pair",
            "gguf_q8_0_t16_v1",
            "t16_dual_wmma_prefill_bf16_bf16_out",
        )
        q8_t16_shapes = backend_package_capability(
            backend,
            "GGUF_Q8_T16_DUAL_WMMA_PREFILL_SHAPES",
            (),
        )
        if (
            _cumulative_prefill_enabled(2)
            and _q8_t16_dual_wmma_prefill_enabled.get()
            and bool(
                backend_package_capability(
                    backend,
                    "GGUF_Q8_T16_DUAL_WMMA_PREFILL",
                    False,
                )
            )
            and (rows, in_features, out_features, out_features_b)
            in q8_t16_shapes
            and activation_dtype == GGUF_ACTIVATION_BF16
            and output_dtype == GGUF_OUTPUT_BF16
            and dispatch_a.abi == dispatch_b.abi == "t16"
            and dispatch_a.key.quant == dispatch_b.key.quant == "gguf_q8_0_t16_v1"
            and is_registered(q8_t16_dual_wmma)
        ):
            return "q8_t16_dual_wmma"

        q4_t16_unequal_dual = KernelKey(
            backend,
            "linear_pair",
            "gguf_q4_k_t16_v1",
            "dense_unequal_dual_wmma_prefill_bf16_bf16_out",
        )
        if (
            _q4_t16_unequal_pair_prefill_enabled.get()
            and rows >= _Q4_T16_UNEQUAL_DUAL_WMMA_MIN_ROWS
            and (in_features, out_features, out_features_b)
            == _Q4_T16_UNEQUAL_DUAL_WMMA_SHAPE
            and dispatch_a.abi == "t16"
            and dispatch_b.abi == "t16"
            and dispatch_a.key.quant == "gguf_q4_k_t16_v1"
            and dispatch_b.key.quant == "gguf_q4_k_t16_v1"
        ):
            _ensure_linear_kernel_registered(q4_t16_unequal_dual)
            if is_registered(q4_t16_unequal_dual):
                return "q4_t16_unequal_dual_wmma"

        # A populated resident-pack8 pair has no exact fused tile owner. Decline
        # only when the registered singleton rewrite is available; callers then
        # issue two tile8x8 leaves. Missing keys retain the legacy dual owner.
        if any(
            _pack8_exact_prefill_dispatch(d, rows=rows, enabled=True) is not d
            for d in (dispatch_a, dispatch_b)
        ):
            return "none"

        q4_prefill_raw = KernelKey(
            backend, "linear", "gguf_q4_k", "prefill_bf16_bf16_out"
        )
        if (
            out_features_b == out_features
            and dispatch_a.abi == "raw"
            and dispatch_b.abi == "raw"
            and dispatch_a.key == q4_prefill_raw
            and dispatch_b.key == q4_prefill_raw
            and _wmma_prefill_shape_supported("gguf_q4_k", in_features)
        ):
            return "q4_raw_dual_wmma"

        # If either side would be routed to a WMMA prefill singleton that does
        # not have a dual pair path here (currently Q8_0), decline the pair
        # fusion so the caller falls back to two singletons (each picks up the
        # WMMA family via launch_gguf_linear).
        for d in (dispatch_a, dispatch_b):
            if _dispatch_can_use_wmma_prefill(d, rows=rows, in_features=in_features):
                return "none"
    q8_t16_dual = KernelKey(
        backend,
        "linear",
        "gguf_q8_0_t16_v1",
        "t16_dual_gemv_decode_bf16_bf16_out",
    )
    if (
        activation_dtype == GGUF_ACTIVATION_BF16
        and output_dtype == GGUF_OUTPUT_BF16
        and dispatch_a.abi == "t16"
        and dispatch_b.abi == "t16"
        and dispatch_a.key.quant == "gguf_q8_0_t16_v1"
        and dispatch_b.key.quant == "gguf_q8_0_t16_v1"
        and is_registered(q8_t16_dual)
    ):
        # P10.B4: decline the Q8T16 dual GEMV fusion at rows>1 when WMMA
        # prefill is opted in, so the caller falls back to two singletons
        # that each take the dense Q8T16 WMMA prefill path.
        if use_wmma and rows > 1 and (
            _dispatch_can_use_t16_wmma_prefill(dispatch_a, rows=rows, in_features=in_features)
            or _dispatch_can_use_t16_wmma_prefill(dispatch_b, rows=rows, in_features=in_features)
        ):
            return "none"
        return "q8_t16_dual_split"

    custom_pair_key = KernelKey(
        backend,
        "linear_pair",
        dispatch_a.key.quant,
        registered_decode_variant or "",
    )
    if (
        registered_decode_variant is not None
        and output_dtype in {GGUF_OUTPUT_BF16, GGUF_OUTPUT_F32}
        and use_gemv
        and rows == 1
        and dispatch_a.abi == "raw"
        and dispatch_b.abi == "raw"
        and dispatch_a.key == dispatch_b.key
        and is_registered(custom_pair_key)
    ):
        return "registered_raw_decode_pair_custom"

    registered_pair_key = KernelKey(
        backend,
        "linear_pair",
        dispatch_a.key.quant,
        f"pack8_gemv_decode_{activation_dtype}_{output_dtype}_out",
    )
    pack8_decode_variant = f"pack8_gemv_{activation_dtype}_{output_dtype}_out"
    if (
        use_gemv
        and rows == 1
        and dispatch_a.abi == "raw"
        and dispatch_b.abi == "raw"
        and dispatch_a.key == dispatch_b.key
        and dispatch_a.key.variant == pack8_decode_variant
        and is_registered(registered_pair_key)
    ):
        if output_dtype == GGUF_OUTPUT_F32:
            return "registered_raw_decode_pair_unequal"
        if out_features_b == out_features:
            return "registered_raw_decode_pair_equal"

    q4_decode = KernelKey(backend, "linear", "gguf_q4_k", "pack8_bf16_bf16_out")
    q4_decode_pair = KernelKey(
        backend,
        "linear_pair",
        "gguf_q4_k",
        "pack8_dual_decode_bf16_bf16_out",
    )
    if (
        rows == 1
        and out_features_b == out_features
        and dispatch_a.key == q4_decode
        and dispatch_b.key == q4_decode
        and is_registered(q4_decode_pair)
    ):
        return "q4_pack8_dual_decode"

    if registered_decode_only:
        return "none"

    q8_decode = KernelKey(backend, "linear", "gguf_q8_0", "pack8_gemv_bf16_bf16_out")
    if rows == 1 and out_features_b == out_features and dispatch_a.key == q8_decode and dispatch_b.key == q8_decode:
        return "q8_raw_dual"

    q4_prefill = KernelKey(backend, "linear", "gguf_q4_k", "pack8_prefill_bf16_bf16_out")
    if rows > 1 and out_features_b == out_features and dispatch_a.key == q4_prefill and dispatch_b.key == q4_prefill:
        return "q4_pack8_dual_prefill"
    return "none"


def _pair_plan_operand(
    weight: GGUFDeviceWeight,
    *,
    out_features: int,
) -> _GGUFPairedOperand:
    return _GGUFPairedOperand(weight=weight, out_features=int(out_features))


def _pair_operand_contract(operand: _GGUFPairedOperand) -> _GGUFPairOperandContract:
    return _GGUFPairOperandContract(
        layout=str(operand.weight.spec.layout),
        quant_key=str(operand.weight.spec.quant_key),
        out_features=operand.out_features,
    )


def _pair_plan_library(
    plan: _GGUFLinearPairPlan,
    libraries: Mapping[str, ctypes.CDLL] | None,
):
    if plan.pair_key is not None:
        return _variant_scoped_library(
            libraries, plan.pair_key, fallback_keys=plan.library_keys,
        )
    if libraries is None:
        return None
    for key in plan.library_keys:
        if key in libraries:
            return libraries[key]
    return None


def _pair_plan_kwargs(
    plan: _GGUFLinearPairPlan,
    *,
    stream: int,
    libraries: Mapping[str, ctypes.CDLL] | None,
    runtime,
) -> dict:
    kwargs = {"stream": stream, "runtime": runtime}
    library = _pair_plan_library(plan, libraries)
    if library is not None or plan.library_always:
        kwargs["library"] = library
    return kwargs


def _pair_plan_resolve_key(plan: _GGUFLinearPairPlan):
    key = plan.pair_key
    if key is None:
        raise ValueError("GGUF pair plan operation has no registry key")
    if not is_registered(key):
        raise ValueError(f"GGUF pair plan owner {key} is no longer registered")
    return resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )


def _bind_pair_plan_owners(
    plan: _GGUFLinearPairPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
) -> None:
    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b), plan.operands)
    ):
        if operand.weight is not weight:
            raise ValueError(f"GGUF pair plan operand {index} owner changed")


def _resolve_gguf_linear_pair_plan(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int | None = None,
    activation_dtype: str = GGUF_ACTIVATION_BF16,
    output_dtype: str = GGUF_OUTPUT_BF16,
    backend: str | None = None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    threads: int = 0,
    registered_decode_only: bool = False,
    registered_decode_variant: str | None = None,
    q8_t16_rowtile_all: bool | None = None,
) -> _GGUFLinearPairPlan:
    """Resolve one private, pointer-free, launch-local GGUF pair plan.

    Resolution owns the shape/resource decision and the selected operation.
    Allocations, output pointers and registry callables stay with execution.
    The plan binds the exact resident weight objects and is single-use: the
    public launcher resolves and executes immediately, and there is no
    exported reuse surface or profile token.
    """

    resolved_backend = _weight_backend(weight_a, weight_b, backend=backend)
    use_wmma = _resolve_use_wmma_prefill(use_wmma_prefill)
    use_gemv = _resolve_use_gemv_decode(use_gemv_decode)
    out_features_b = out_features if out_features_b is None else int(out_features_b)
    operands = (
        _pair_plan_operand(weight_a, out_features=out_features),
        _pair_plan_operand(weight_b, out_features=out_features_b),
    )

    cache_key = (
        generation(),
        weight_a.spec.layout,
        weight_a.spec.quant_key,
        weight_b.spec.layout,
        weight_b.spec.quant_key,
        rows,
        in_features,
        out_features,
        out_features_b,
        activation_dtype,
        output_dtype,
        resolved_backend,
        use_wmma,
        use_gemv,
        _cumulative_prefill_enabled(2),
        _q8_t16_dual_wmma_prefill_enabled.get(),
        _q4_t16_unequal_pair_prefill_enabled.get(),
        (
            None
            if (source_f16_session := _t16_f16_rocblas_prefill_session.get())
            is None
            else source_f16_session.cache_token
        ),
        bool(_native_batch_decode_session_enabled),
        bool(registered_decode_only),
        registered_decode_variant,
        production_or_unprofiled_enabled(),
    )
    pair_kind = _PAIR_DISPATCH_RESOLVE_CACHE.get(cache_key)
    if pair_kind is None:
        pair_kind = _resolve_gguf_linear_pair_kind(
            weight_a,
            weight_b,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            out_features_b=out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            backend=resolved_backend,
            use_wmma=use_wmma,
            use_gemv=use_gemv,
            registered_decode_only=bool(registered_decode_only),
            registered_decode_variant=registered_decode_variant,
        )
        _PAIR_DISPATCH_RESOLVE_CACHE[cache_key] = pair_kind

    def _plan(
        operation: str | None,
        *,
        pair_key: KernelKey | None = None,
        t16_operands: tuple[_GGUFT16PairOperand, ...] = (),
        q4_prefill_mode: str | None = None,
        q8_split_mode: str | None = None,
        resolved_threads: int = 0,
        library_keys: tuple[str, ...] = (),
        library_always: bool = False,
        fallback_reason: str | None = None,
    ) -> _GGUFLinearPairPlan:
        return own_launch_decision(_GGUFLinearPairDecision(
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            out_features_b=out_features_b,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            operand_contracts=tuple(_pair_operand_contract(operand) for operand in operands),
            operation=operation,
            pair_key=pair_key,
            t16_operands=t16_operands,
            q4_prefill_mode=q4_prefill_mode,
            q8_split_mode=q8_split_mode,
            threads=resolved_threads,
            library_keys=library_keys,
            library_always=library_always,
            fallback_reason=fallback_reason,
            registry_generation=generation(),
        )).bind(operands)

    if pair_kind == "none":
        return _plan(
            None,
            fallback_reason=(
                "registered_decode_only_declined"
                if registered_decode_only
                else "pair_dispatch_declined"
            ),
        )

    if pair_kind == "q6_q4_t16_mixed_grid":
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            "gguf_q6_k_t16_v1+gguf_q4_k_t16_v1",
            "mixed_grid_bf16_bf16_out",
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind in {
        "q4_q4_t16_narrow_col4",
        "q4_q6_t16_narrow_col4_planar",
    }:
        if pair_kind == "q4_q4_t16_narrow_col4":
            pair_quant = "gguf_q4_k_t16_v1"
            pair_variant = "narrow_col4_pair_bf16_bf16_out"
        else:
            pair_quant = "gguf_q4_k_t16_v1+gguf_q6_k_t16_qmicro_planar_v1"
            pair_variant = "narrow_col4_planar_pair_bf16_bf16_out"
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            pair_quant,
            pair_variant,
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind == "dense_f32_alpha_beta":
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            "f32",
            "bf16_hidden_bf16_out",
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind == "q8_t16_dual_wmma":
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            "gguf_q8_0_t16_v1",
            "t16_dual_wmma_prefill_bf16_bf16_out",
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind == "q4_t16_unequal_dual_wmma":
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            "gguf_q4_k_t16_v1",
            "dense_unequal_dual_wmma_prefill_bf16_bf16_out",
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind in {
        "t16_f16_rocblas_shared_activation",
        "t16_f16_rocblas_pair_only_second",
    }:
        session = _t16_f16_rocblas_prefill_session.get()
        if session is None:
            return _plan(None, fallback_reason="pair_dispatch_declined")
        pair_only_spec = (
            session.pair_only_second_operand(
                rows,
                in_features,
                out_features,
                out_features_b,
                first_quant=weight_a.spec.quant_key,
                second_quant=weight_b.spec.quant_key,
            )
            if pair_kind == "t16_f16_rocblas_pair_only_second"
            else None
        )
        t16_operands: list[_GGUFT16PairOperand] = []
        for index, (weight, outputs) in enumerate(
            (
                (weight_a, out_features),
                (weight_b, out_features_b),
            )
        ):
            dispatch = _pack8_decode_dispatch(
                resolve_gguf_linear_dispatch(
                    weight,
                    activation_dtype=activation_dtype,
                    output_dtype=output_dtype,
                    backend=resolved_backend,
                    rows=rows,
                ),
                rows=rows,
                out_features=outputs,
            )
            tile_override = None
            activation_inplace_override = None
            if index == 1 and pair_only_spec is not None:
                tile_override, variant, activation_inplace_override = pair_only_spec
                dispatch = GGUFLinearDispatch(
                    KernelKey(
                        dispatch.key.backend,
                        "linear",
                        dispatch.key.quant,
                        variant,
                    ),
                    _T16_F16_ROCBLAS_ROUTE_BY_QUANT[dispatch.key.quant][1],
                )
            else:
                dispatch = _q6_t16_f16_rocblas_prefill_dispatch(
                    dispatch,
                    rows=rows,
                    in_features=in_features,
                    out_features=outputs,
                )
            _ensure_linear_kernel_registered(dispatch.key)
            t16_operands.append(
                _GGUFT16PairOperand(
                    key=dispatch.key,
                    quant=dispatch.key.quant,
                    tile_override=tile_override,
                    activation_inplace=activation_inplace_override,
                    cast_activation=index == 0,
                )
            )
        return _plan(pair_kind, t16_operands=tuple(t16_operands))

    if pair_kind == "q4_raw_dual_wmma":
        return _plan(pair_kind)

    if pair_kind == "q8_t16_dual_split":
        if (
            activation_dtype == GGUF_ACTIVATION_BF16
            and output_dtype == GGUF_OUTPUT_BF16
            and _q8_t16_small_batch_eligible(
                resolved_backend,
                rows=rows,
                in_features=in_features,
                out_features=(out_features, out_features_b),
                variant=_Q8_T16_SMALL_BATCH_DUAL_VARIANT,
                threads=threads,
            )
        ):
            return _plan(pair_kind, q8_split_mode="small_batch")
        if _use_q8_t16_pair_rowtile(
            rows=rows,
            in_features=in_features,
            out_features_a=out_features,
            out_features_b=out_features_b,
            threads=threads,
            rowtile_all=q8_t16_rowtile_all,
        ):
            col8 = _resolve_use_q8_t16_pair_col8(rows=rows)
            if not col8:
                key = _q8_t16_verifier_rowtile8_key(
                    resolved_backend, rows, in_features, (out_features, out_features_b),
                )
                if key is not None:
                    return _plan(pair_kind, pair_key=key, q8_split_mode="rowtile8",
                                 resolved_threads=_Q8_T16_ROWTILE_THREADS)
            mode = "rowtile_col8" if col8 else "rowtile"
            return _plan(
                pair_kind,
                q8_split_mode=mode,
                resolved_threads=_Q8_T16_ROWTILE_THREADS,
            )
        return _plan(
            pair_kind,
            q8_split_mode="exact",
            resolved_threads=_resolve_q8_t16_dual_split_threads(
                resolved_backend,
                rows,
                in_features,
                out_features,
                out_features_b,
                threads,
            ),
        )

    if pair_kind in {
        "registered_raw_decode_pair_equal",
        "registered_raw_decode_pair_unequal",
        "registered_raw_decode_pair_custom",
    }:
        pair_variant = (
            registered_decode_variant
            if pair_kind == "registered_raw_decode_pair_custom"
            else f"pack8_gemv_decode_{activation_dtype}_{output_dtype}_out"
        )
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            weight_a.spec.quant_key,
            pair_variant,
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    if pair_kind == "q8_raw_dual":
        return _plan(pair_kind)

    if pair_kind == "q4_pack8_dual_prefill":
        if (
            _native_batch_decode_session_enabled
            and not use_wmma
            and _resolve_use_q4k_rowtile(None)
            and _PACK8_ROWTILE_MIN_ROWS <= rows <= _PACK8_ROWTILE_MAX_ROWS
        ):
            return _plan(
                pair_kind,
                q4_prefill_mode="rowtile",
                library_keys=("gguf_q4_k",),
                library_always=True,
            )
        wmma_key = KernelKey(
            resolved_backend,
            "linear",
            "gguf_q4_k",
            "pack8_wmma_prefill_bf16_bf16_out",
        )
        if (
            use_wmma
            and rows >= 16
            and _cumulative_prefill_enabled(3)
            and backend_package_capability(
                resolved_backend,
                "GGUF_Q4_PACK8_WMMA_BULK_PREFILL",
                False,
            )
            and _backend_prefill_shape_is_qualified(
                resolved_backend,
                "GGUF_Q4_PACK8_WMMA_BULK_PREFILL_SHAPES",
                rows=rows,
                in_features=in_features,
                out_features=out_features,
            )
            and is_registered(wmma_key)
        ):
            return _plan(
                pair_kind,
                pair_key=wmma_key,
                q4_prefill_mode="wmma_bulk",
                library_keys=(
                    f"{wmma_key.quant}:{wmma_key.variant}",
                    wmma_key.quant,
                ),
                library_always=True,
            )
        return _plan(pair_kind, q4_prefill_mode="base")

    if pair_kind == "q4_pack8_dual_decode":
        pair_key = KernelKey(
            resolved_backend,
            "linear_pair",
            "gguf_q4_k",
            "pack8_dual_decode_bf16_bf16_out",
        )
        return _plan(pair_kind, pair_key=pair_key, library_keys=(pair_key.quant,))

    return _plan(None, fallback_reason="pair_dispatch_declined")


def _execute_gguf_linear_pair_plan(
    plan: _GGUFLinearPairPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    *,
    stream: int = 0,
    libraries: Mapping[str, ctypes.CDLL] | None = None,
    runtime=None,
) -> bool:
    """Execute one private GGUF pair plan, resolving pointers and callables now."""

    operation = plan.operation
    if operation is None:
        return False
    if generation() != plan.registry_generation:
        raise ValueError("GGUF pair plan registry changed since resolution")
    _bind_pair_plan_owners(plan, weight_a, weight_b)

    rows = plan.rows
    in_features = plan.in_features
    out_features = plan.out_features
    out_features_b = plan.out_features_b

    if operation == "q6_q4_t16_mixed_grid":
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b,
            **pair_kwargs,
        )
        return True

    if operation in {
        "q4_q4_t16_narrow_col4",
        "q4_q6_t16_narrow_col4_planar",
    }:
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b,
            **pair_kwargs,
        )
        return True

    if operation == "dense_f32_alpha_beta":
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            **pair_kwargs,
        )
        return True

    if operation == "q8_t16_dual_wmma":
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            **pair_kwargs,
        )
        return True

    if operation == "q4_t16_unequal_dual_wmma":
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b,
            **pair_kwargs,
        )
        return True

    if operation in {
        "t16_f16_rocblas_shared_activation",
        "t16_f16_rocblas_pair_only_second",
    }:
        if len(plan.t16_operands) != 2:
            raise ValueError("GGUF pair plan T16 operation needs two operands")
        for index, (weight, out_ptr, outputs) in enumerate(
            (
                (weight_a, out_a_ptr, out_features),
                (weight_b, out_b_ptr, out_features_b),
            )
        ):
            operand = plan.t16_operands[index]
            if not is_registered(operand.key):
                raise ValueError(
                    f"GGUF pair plan T16 owner {operand.key} is no longer registered"
                )
            fn = resolve(
                backend=operand.key.backend,
                layer=operand.key.layer,
                quant=operand.key.quant,
                variant=operand.key.variant,
            )
            _launch_t16_f16_rocblas(
                operand.quant,
                fn,
                weight,
                x_ptr,
                out_ptr,
                rows,
                in_features,
                outputs,
                {"stream": stream, "runtime": runtime},
                cast_activation=operand.cast_activation,
                tile_override=operand.tile_override,
                activation_inplace_override=operand.activation_inplace,
            )
        return True

    if operation == "q4_raw_dual_wmma":
        gguf_q4_k_wmma_prefill_dual_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q8_t16_dual_split":
        if plan.q8_split_mode == "small_batch":
            gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out(
                x_ptr,
                weight_a.allocation("tiles").tensor.ptr,
                weight_b.allocation("tiles").tensor.ptr,
                out_a_ptr,
                out_b_ptr,
                rows,
                in_features,
                out_features,
                out_features_b,
                stream=stream,
                runtime=runtime,
            )
            return True
        if plan.q8_split_mode == "rowtile8":
            pair_fn = _pair_plan_resolve_key(plan)
        elif plan.q8_split_mode == "rowtile_col8":
            pair_fn = gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out
        elif plan.q8_split_mode == "rowtile":
            pair_fn = gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out
        else:
            pair_fn = gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out
        pair_fn(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            out_features_b,
            threads=plan.threads,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation in {
        "registered_raw_decode_pair_equal",
        "registered_raw_decode_pair_unequal",
        "registered_raw_decode_pair_custom",
    }:
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_args = (
            x_ptr,
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
        )
        if operation in {
            "registered_raw_decode_pair_unequal",
            "registered_raw_decode_pair_custom",
        }:
            pair_args = (*pair_args, out_features_b)
        pair_fn(*pair_args, **pair_kwargs)
        return True

    if operation == "q8_raw_dual":
        gguf_q8_0_dual_gemv_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q4_pack8_dual_prefill":
        if plan.q4_prefill_mode == "rowtile":
            pair_library = _pair_plan_library(plan, libraries)
            common_kwargs = {
                "stream": stream,
                "runtime": runtime,
                "library": pair_library,
            }
            gguf_q4_k_pack8_rowtile_bf16_bf16_out(
                x_ptr,
                weight_a.allocation("qweight").tensor.ptr,
                weight_a.allocation("scales").tensor.ptr,
                weight_a.allocation("mins").tensor.ptr,
                out_a_ptr,
                rows,
                in_features,
                out_features,
                **common_kwargs,
            )
            gguf_q4_k_pack8_rowtile_bf16_bf16_out(
                x_ptr,
                weight_b.allocation("qweight").tensor.ptr,
                weight_b.allocation("scales").tensor.ptr,
                weight_b.allocation("mins").tensor.ptr,
                out_b_ptr,
                rows,
                in_features,
                out_features,
                **common_kwargs,
            )
            return True
        if plan.q4_prefill_mode == "wmma_bulk":
            wmma_fn = _pair_plan_resolve_key(plan)
            pair_library = _pair_plan_library(plan, libraries)
            common_kwargs = {
                "stream": stream,
                "runtime": runtime,
                "library": pair_library,
            }
            for weight, out_ptr in ((weight_a, out_a_ptr), (weight_b, out_b_ptr)):
                wmma_fn(
                    x_ptr,
                    weight.allocation("qweight").tensor.ptr,
                    weight.allocation("scales").tensor.ptr,
                    weight.allocation("mins").tensor.ptr,
                    out_ptr,
                    rows,
                    in_features,
                    out_features,
                    **common_kwargs,
                )
            return True
        gguf_q4_k_pack8_dual_prefill_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("qweight").tensor.ptr,
            weight_a.allocation("scales").tensor.ptr,
            weight_a.allocation("mins").tensor.ptr,
            weight_b.allocation("qweight").tensor.ptr,
            weight_b.allocation("scales").tensor.ptr,
            weight_b.allocation("mins").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q4_pack8_dual_decode":
        pair_fn = _pair_plan_resolve_key(plan)
        pair_kwargs = _pair_plan_kwargs(
            plan, stream=stream, libraries=libraries, runtime=runtime
        )
        pair_fn(
            x_ptr,
            weight_a.allocation("qweight").tensor.ptr,
            weight_a.allocation("scales").tensor.ptr,
            weight_a.allocation("mins").tensor.ptr,
            weight_b.allocation("qweight").tensor.ptr,
            weight_b.allocation("scales").tensor.ptr,
            weight_b.allocation("mins").tensor.ptr,
            out_a_ptr,
            out_b_ptr,
            rows,
            in_features,
            out_features,
            **pair_kwargs,
        )
        return True

    raise ValueError(f"unknown GGUF pair plan operation {operation!r}")


def _triple_plan_operand(
    weight: GGUFDeviceWeight,
    *,
    out_features: int,
    dispatch: GGUFLinearDispatch,
) -> _GGUFTripleOperand:
    owner_slot = getattr(getattr(weight, "spec", None), "slot_path", None)
    if owner_slot is not None:
        owner_slot = str(owner_slot)
    return _GGUFTripleOperand(
        layout=str(weight.spec.layout),
        quant_key=str(weight.spec.quant_key),
        out_features=int(out_features),
        dispatch=dispatch,
        owner_slot=owner_slot,
    )


def _triple_source_shape(weight: GGUFDeviceWeight) -> tuple[int, ...] | None:
    source = getattr(getattr(weight, "spec", None), "source", None)
    shape = getattr(source, "shape", None)
    if shape is None:
        return None
    return tuple(int(dim) for dim in shape)


def _validate_triple_plan_source_geometry(
    index: int,
    weight: GGUFDeviceWeight,
    operand: _GGUFTripleOperand,
    in_features: int,
) -> None:
    source_shape = _triple_source_shape(weight)
    if source_shape is None:
        return
    expected = (operand.out_features, int(in_features))
    if source_shape != expected:
        raise ValueError(
            f"GGUF triple launch plan operand {index} source shape "
            f"{source_shape} does not match plan geometry {expected}"
        )


def _q8_t16_tiles_shape(out_features: int, in_features: int) -> tuple[int, int, int]:
    out_features = int(out_features)
    in_features = int(in_features)
    if out_features <= 0 or in_features <= 0:
        raise ValueError("GGUF triple Q8T16 geometry must be positive")
    if out_features % GGUF_T16_COLS or in_features % GGUF_Q8_0_QK:
        raise ValueError(
            f"GGUF triple Q8T16 geometry ({out_features}, {in_features}) "
            "is not tile-aligned"
        )
    return (
        out_features // GGUF_T16_COLS,
        in_features // GGUF_Q8_0_QK,
        GGUF_Q8_0_T16_BLOCK_BYTES,
    )


def _validate_triple_plan_allocation(
    index: int,
    weight: GGUFDeviceWeight,
    operand: _GGUFTripleOperand,
    in_features: int,
) -> None:
    source_shape = _triple_source_shape(weight)
    expected_source = (operand.out_features, int(in_features))
    if source_shape is not None and source_shape != expected_source:
        raise ValueError(
            f"GGUF triple launch plan operand {index} source shape "
            f"{source_shape} does not match plan geometry {expected_source}"
        )

    allocation = weight.allocation("tiles")
    tensor = getattr(allocation, "tensor", None)
    if tensor is None:
        raise ValueError(
            f"GGUF triple launch plan operand {index} has no tiles tensor"
        )
    buffer = getattr(allocation, "buffer", None)
    nbytes = getattr(buffer, "nbytes", None)
    if nbytes is None:
        raise ValueError(
            f"GGUF triple launch plan operand {index} has no tiles buffer size"
        )

    expected_tiles = _q8_t16_tiles_shape(operand.out_features, in_features)
    expected_nbytes = expected_tiles[0] * expected_tiles[1] * expected_tiles[2]
    if int(nbytes) != expected_nbytes:
        raise ValueError(
            f"GGUF triple launch plan operand {index} tiles buffer has "
            f"{int(nbytes)} bytes; plan geometry {expected_source} requires "
            f"{expected_nbytes}"
        )

    tensor_shape = getattr(tensor, "shape", None)
    actual_tensor_shape = (
        tuple(int(dim) for dim in tensor_shape) if tensor_shape is not None else None
    )
    if actual_tensor_shape is not None and len(actual_tensor_shape) == 3:
        if actual_tensor_shape != expected_tiles:
            raise ValueError(
                f"GGUF triple launch plan operand {index} tiles shape "
                f"{actual_tensor_shape} does not match plan geometry {expected_tiles}"
            )
    if source_shape is None and (
        actual_tensor_shape is None or len(actual_tensor_shape) != 3
    ):
        raise ValueError(
            f"GGUF triple launch plan operand {index} has no source or resident "
            "tensor shape; refusing to launch without a checked geometry contract"
        )


def _resolve_gguf_linear_triple_plan(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    weight_c: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int | None = None,
    out_features_c: int | None = None,
    backend: str | None = None,
    threads: int = 0,
    use_wmma_prefill: bool | None = None,
    rowtile_all: bool | None = None,
) -> _GGUFTripleLaunchPlan:
    """Resolve one private, pointer-free, launch-local GGUF triple plan.

    Resolution owns the shape/resource decision: operand dispatches, the WMMA
    decline, the Q8T16 owner check and the exact-versus-rowtile choice. It reads
    weight metadata only; allocations and output pointers stay with the
    execution call. ``rowtile_all`` is an explicit policy input for a caller
    that has already resolved its owner; ``None`` preserves the ambient
    session/env resolver used by the public launcher.

    This plan is intentionally not a reusable cross-owner API. It carries no
    execution-profile selector or owner token, so callers must re-resolve after
    a profile or registry change. Execution revalidates the current owner slot,
    registry generation, geometry and ``tiles`` allocation before launching.
    """

    resolved_registry_generation = generation()
    rows = int(rows)
    in_features = int(in_features)
    out_features = int(out_features)
    out_features_b = out_features if out_features_b is None else int(out_features_b)
    out_features_c = out_features if out_features_c is None else int(out_features_c)
    if rows <= 0:
        raise ValueError("GGUF triple plan rows must be positive")
    if in_features <= 0:
        raise ValueError("GGUF triple plan in_features must be positive")
    if out_features <= 0 or out_features_b <= 0 or out_features_c <= 0:
        raise ValueError("GGUF triple plan out_features must be positive")

    resolved_backend = _weight_backend(weight_a, weight_b, weight_c, backend=backend)
    dispatch_a = _pack8_decode_dispatch(
        resolve_gguf_linear_dispatch(weight_a, backend=resolved_backend, rows=rows),
        rows=rows,
        out_features=out_features,
    )
    dispatch_b = _pack8_decode_dispatch(
        resolve_gguf_linear_dispatch(weight_b, backend=resolved_backend, rows=rows),
        rows=rows,
        out_features=out_features_b,
    )
    dispatch_c = _pack8_decode_dispatch(
        resolve_gguf_linear_dispatch(weight_c, backend=resolved_backend, rows=rows),
        rows=rows,
        out_features=out_features_c,
    )
    operands = (
        _triple_plan_operand(weight_a, out_features=out_features, dispatch=dispatch_a),
        _triple_plan_operand(weight_b, out_features=out_features_b, dispatch=dispatch_b),
        _triple_plan_operand(weight_c, out_features=out_features_c, dispatch=dispatch_c),
    )
    use_wmma = _resolve_use_wmma_prefill(use_wmma_prefill)

    def _plan(
        operation: str | None,
        owner_key: KernelKey | None,
        resolved_threads: int,
        fallback_reason: str | None,
    ) -> _GGUFTripleLaunchPlan:
        return own_launch_decision(_GGUFTripleDecision(
            backend=resolved_backend,
            rows=rows,
            in_features=in_features,
            operands=tuple(replace(operand, owner_slot=None) for operand in operands),
            operation=operation,
            owner_key=owner_key,
            threads=resolved_threads,
            use_wmma_prefill=use_wmma,
            fallback_reason=fallback_reason,
            registry_generation=resolved_registry_generation,
        )).bind(tuple(operand.owner_slot for operand in operands))

    if use_wmma and rows > 1 and (
        _dispatch_can_use_t16_wmma_prefill(dispatch_a, rows=rows, in_features=in_features)
        or _dispatch_can_use_t16_wmma_prefill(dispatch_b, rows=rows, in_features=in_features)
        or _dispatch_can_use_t16_wmma_prefill(dispatch_c, rows=rows, in_features=in_features)
    ):
        # P10.B4: decline Q8T16 triple GEMV fusion at rows>1 when WMMA
        # prefill is opted in, so the caller falls back to singletons that
        # each take the dense Q8T16 WMMA prefill path.
        return _plan(
            None,
            None,
            0,
            GGUF_TRIPLE_FALLBACK_WMMA_PREFILL_DECLINED,
        )

    if not (
        dispatch_a.abi == "t16"
        and dispatch_b.abi == "t16"
        and dispatch_c.abi == "t16"
        and dispatch_a.key.quant == "gguf_q8_0_t16_v1"
        and dispatch_b.key.quant == "gguf_q8_0_t16_v1"
        and dispatch_c.key.quant == "gguf_q8_0_t16_v1"
    ):
        return _plan(
            None,
            None,
            0,
            GGUF_TRIPLE_FALLBACK_UNSUPPORTED_OPERANDS,
        )

    q8_t16_triple = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q8_0_t16_v1",
        "t16_triple_gemv_decode_bf16_bf16_out",
    )
    if not is_registered(q8_t16_triple):
        return _plan(
            None,
            None,
            0,
            GGUF_TRIPLE_FALLBACK_TRIPLE_OWNER_UNREGISTERED,
        )

    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b, weight_c), operands, strict=True)
    ):
        if operand.owner_slot is None:
            raise ValueError(
                f"GGUF triple launch plan operand {index} requires spec.slot_path "
                "for owner-bound planning"
            )
        _validate_triple_plan_source_geometry(index, weight, operand, in_features)

    if (
        _q8_t16_small_batch_eligible(
            resolved_backend,
            rows=rows,
            in_features=in_features,
            out_features=(out_features, out_features_b, out_features_c),
            variant=_Q8_T16_SMALL_BATCH_TRIPLE_VARIANT,
            threads=threads,
        )
    ):
        small_batch_key = KernelKey(
            resolved_backend,
            "linear",
            _Q8_T16_TILES_QUANT,
            _Q8_T16_SMALL_BATCH_TRIPLE_VARIANT,
        )
        return _plan(
            GGUF_TRIPLE_OPERATION_SMALL_BATCH,
            small_batch_key,
            0,
            None,
        )

    if _use_q8_t16_all_rowtile(
        rows=rows, in_features=in_features, threads=threads, rowtile_all=rowtile_all,
    ):
        key = _q8_t16_verifier_rowtile8_key(
            resolved_backend, rows, in_features, (out_features, out_features_b, out_features_c),
        )
        if key is not None:
            return _plan(GGUF_TRIPLE_OPERATION_ROWTILE8, key, _Q8_T16_ROWTILE_THREADS, None)
        return _plan(
            GGUF_TRIPLE_OPERATION_ROWTILE4,
            q8_t16_triple,
            _Q8_T16_ROWTILE_THREADS,
            None,
        )
    return _plan(
        GGUF_TRIPLE_OPERATION_EXACT,
        q8_t16_triple,
        _resolve_q8_t16_threads(threads),
        None,
    )


def _bind_triple_plan_operands(
    plan: _GGUFTripleLaunchPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    weight_c: GGUFDeviceWeight,
) -> None:
    """Reject a plan reused with incompatible operand metadata or owner."""

    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b, weight_c), plan.operands, strict=True)
    ):
        layout = str(weight.spec.layout)
        quant_key = str(weight.spec.quant_key)
        if layout != operand.layout or quant_key != operand.quant_key:
            raise ValueError(
                f"GGUF triple launch plan operand {index} is incompatible: "
                f"expected layout={operand.layout!r} quant={operand.quant_key!r}, "
                f"got layout={layout!r} quant={quant_key!r}"
            )
        weight_backend = getattr(weight, "backend", None)
        if weight_backend is not None and str(weight_backend) != plan.backend:
            raise ValueError(
                f"GGUF triple launch plan operand {index} backend "
                f"{str(weight_backend)!r} does not match plan backend {plan.backend!r}"
            )
        if operand.owner_slot is None:
            raise ValueError(
                f"GGUF triple launch plan operand {index} has no owner slot"
            )
        current_slot = getattr(getattr(weight, "spec", None), "slot_path", None)
        if current_slot is None or str(current_slot) != operand.owner_slot:
            raise ValueError(
                f"GGUF triple launch plan operand {index} owner slot "
                f"{current_slot!r} does not match plan owner {operand.owner_slot!r}"
            )


def _execute_gguf_linear_triple_plan(
    plan: _GGUFTripleLaunchPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    weight_c: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    *,
    stream: int = 0,
    runtime=None,
) -> bool:
    """Bind allocations and pointers for one private, resolved triple plan.

    The plan never carries a device pointer or tile allocation. Each execution
    rechecks the registry generation, owner slots, logical geometry and current
    ``tiles`` allocation before binding pointers, so a resident reallocation is
    picked up only when its shape and byte count still match the plan.
    """

    if plan.operation is None:
        return False
    current_generation = generation()
    if int(plan.registry_generation) != current_generation:
        raise ValueError(
            "GGUF triple launch plan is stale: registry generation changed "
            f"from {plan.registry_generation} to {current_generation}; re-resolve the plan"
        )
    if plan.owner_key is None or not is_registered(plan.owner_key):
        raise ValueError(
            f"GGUF triple launch plan owner {plan.owner_key!r} is no longer "
            "registered; re-resolve the plan"
        )
    _bind_triple_plan_operands(plan, weight_a, weight_b, weight_c)
    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b, weight_c), plan.operands, strict=True)
    ):
        _validate_triple_plan_allocation(index, weight, operand, plan.in_features)
    launch_args = (
        x_ptr,
        weight_a.allocation("tiles").tensor.ptr,
        weight_b.allocation("tiles").tensor.ptr,
        weight_c.allocation("tiles").tensor.ptr,
        out_a_ptr,
        out_b_ptr,
        out_c_ptr,
        plan.rows,
        plan.in_features,
        plan.out_features_a,
        plan.out_features_b,
        plan.out_features_c,
    )
    launch_kwargs = {
        "threads": plan.threads,
        "stream": stream,
        "runtime": runtime,
    }
    if plan.operation == GGUF_TRIPLE_OPERATION_ROWTILE8:
        key = plan.owner_key
        fn = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
        fn(*launch_args, **launch_kwargs)
    elif plan.operation == GGUF_TRIPLE_OPERATION_ROWTILE4:
        gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out(
            *launch_args, **launch_kwargs
        )
    elif plan.operation == GGUF_TRIPLE_OPERATION_SMALL_BATCH:
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out(
            *launch_args, stream=stream, runtime=runtime
        )
    else:
        gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out(
            *launch_args, **launch_kwargs
        )
    return True


def launch_gguf_linear_triple(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    weight_c: GGUFDeviceWeight,
    x_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    out_features_b: int | None = None,
    out_features_c: int | None = None,
    backend: str | None = None,
    stream: int = 0,
    runtime=None,
    threads: int = 0,
    rowtile_all: bool | None = None,
) -> bool:
    """Launch a supported same-input triple of GGUF projections."""

    if threads == 0 and launch_raw_q8_0(
            ((weight_a, out_a_ptr, out_features),
             (weight_b, out_b_ptr, out_features if out_features_b is None else out_features_b),
             (weight_c, out_c_ptr, out_features if out_features_c is None else out_features_c)), x_ptr, rows=rows,
            width=in_features, activation=GGUF_ACTIVATION_BF16, output=GGUF_OUTPUT_BF16, backend=backend, stream=stream,
            runtime=runtime, record=_record_gguf_linear_dispatch):
        return True
    plan = _resolve_gguf_linear_triple_plan(
        weight_a,
        weight_b,
        weight_c,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        out_features_b=out_features_b,
        out_features_c=out_features_c,
        backend=backend,
        threads=threads,
        rowtile_all=rowtile_all,
    )
    return _execute_gguf_linear_triple_plan(
        plan,
        weight_a,
        weight_b,
        weight_c,
        x_ptr,
        out_a_ptr,
        out_b_ptr,
        out_c_ptr,
        stream=stream,
        runtime=runtime,
    )


@dataclass(frozen=True)
class _GGUFConcatPairOperand:
    """One exact operand for the concatenated pair launcher."""

    weight: GGUFDeviceWeight


@dataclass(frozen=True)
class _GGUFConcatPairPlan:
    """Private, pointer-free, single-use plan for one concatenated pair."""

    rows: int
    in_features: int
    out_features: int
    operands: tuple[_GGUFConcatPairOperand, _GGUFConcatPairOperand]
    operation: str | None
    threads: int
    fallback_reason: str | None


def _resolve_gguf_linear_pair_concat_plan(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    backend: str | None = None,
    use_wmma_prefill: bool | None = None,
    threads: int = 0,
) -> _GGUFConcatPairPlan:
    """Resolve one private, pointer-free, launch-local concat plan."""

    resolved_backend = _weight_backend(weight_a, weight_b, backend=backend)
    use_wmma = _resolve_use_wmma_prefill(use_wmma_prefill)
    dispatch_a = resolve_gguf_linear_dispatch(
        weight_a, backend=resolved_backend, rows=rows
    )
    dispatch_b = resolve_gguf_linear_dispatch(
        weight_b, backend=resolved_backend, rows=rows
    )
    operands = (
        _GGUFConcatPairOperand(weight_a),
        _GGUFConcatPairOperand(weight_b),
    )

    def _plan(
        operation: str | None,
        *,
        resolved_threads: int = 0,
        fallback_reason: str | None = None,
    ) -> _GGUFConcatPairPlan:
        return _GGUFConcatPairPlan(
            rows=int(rows),
            in_features=int(in_features),
            out_features=int(out_features),
            operands=operands,
            operation=operation,
            threads=int(resolved_threads),
            fallback_reason=fallback_reason,
        )

    q8_t16_dual = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q8_0_t16_v1",
        "t16_dual_gate_up_gemv_decode_bf16_bf16_out",
    )
    if (
        dispatch_a.abi == "t16"
        and dispatch_b.abi == "t16"
        and dispatch_a.key.quant == "gguf_q8_0_t16_v1"
        and dispatch_b.key.quant == "gguf_q8_0_t16_v1"
        and is_registered(q8_t16_dual)
    ):
        if use_wmma and rows > 1 and (
            _dispatch_can_use_t16_wmma_prefill(
                dispatch_a, rows=rows, in_features=in_features
            )
            or _dispatch_can_use_t16_wmma_prefill(
                dispatch_b, rows=rows, in_features=in_features
            )
        ):
            return _plan(None, fallback_reason="wmma_prefill_declined")
        if (
            _q8_t16_small_batch_eligible(
                resolved_backend,
                rows=rows,
                in_features=in_features,
                out_features=(out_features, out_features),
                variant=_Q8_T16_SMALL_BATCH_DUAL_CONCAT_VARIANT,
                threads=threads,
            )
        ):
            return _plan(
                "q8_t16_dual_concat_small_batch",
                resolved_threads=0,
            )
        resolved_threads = _resolve_q8_t16_threads(threads)
        if rows == 1:
            return _plan(
                "q8_t16_dual_split_rows1",
                resolved_threads=resolved_threads,
            )
        return _plan(
            "q8_t16_dual_concat_rows_gt1",
            resolved_threads=resolved_threads,
        )

    if not use_wmma or rows <= 1:
        return _plan(None, fallback_reason="unsupported_concat_dispatch")

    q8_prefill_raw = KernelKey(
        resolved_backend, "linear", "gguf_q8_0", "prefill_bf16_bf16_out"
    )
    q8_dual = KernelKey(
        resolved_backend,
        "linear",
        "gguf_q8_0",
        "wmma_prefill_dual_gate_up_bf16_bf16_out",
    )
    if (
        dispatch_a.abi == "raw"
        and dispatch_b.abi == "raw"
        and dispatch_a.key == q8_prefill_raw
        and dispatch_b.key == q8_prefill_raw
        and _wmma_prefill_shape_supported("gguf_q8_0", in_features)
        and is_registered(q8_dual)
    ):
        return _plan("q8_wmma_prefill_dual_gate_up")
    return _plan(None, fallback_reason="unsupported_concat_dispatch")


def _execute_gguf_linear_pair_concat_plan(
    plan: _GGUFConcatPairPlan,
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    *,
    stream: int = 0,
    runtime=None,
) -> bool:
    """Execute one private concat plan, resolving pointers and callables now."""

    operation = plan.operation
    if operation is None:
        return False
    for index, (weight, operand) in enumerate(
        zip((weight_a, weight_b), plan.operands)
    ):
        if operand.weight is not weight:
            raise ValueError(f"GGUF concat pair operand {index} owner changed")

    rows = plan.rows
    in_features = plan.in_features
    out_features = plan.out_features

    if operation == "q8_t16_dual_split_rows1":
        gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_ptr,
            out_ptr + out_features * DType.BF16.itemsize,
            rows,
            in_features,
            out_features,
            out_features,
            threads=plan.threads,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q8_t16_dual_concat_small_batch":
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            out_features,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q8_t16_dual_concat_rows_gt1":
        gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("tiles").tensor.ptr,
            weight_b.allocation("tiles").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            out_features,
            threads=plan.threads,
            stream=stream,
            runtime=runtime,
        )
        return True

    if operation == "q8_wmma_prefill_dual_gate_up":
        gguf_q8_0_wmma_prefill_dual_gate_up_bf16_bf16_out(
            x_ptr,
            weight_a.allocation("raw").tensor.ptr,
            weight_b.allocation("raw").tensor.ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            out_features,
            tile_m=16,
            tile_n=32,
            stream=stream,
            runtime=runtime,
        )
        return True

    raise ValueError(f"unknown GGUF concat pair plan operation {operation!r}")


def launch_gguf_linear_pair_concat(
    weight_a: GGUFDeviceWeight,
    weight_b: GGUFDeviceWeight,
    x_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    backend: str | None = None,
    stream: int = 0,
    runtime=None,
    use_wmma_prefill: bool | None = None,
    use_gemv_decode: bool | None = None,
    threads: int = 0,
) -> bool:
    """Launch a supported projection pair into one concatenated output buffer.

    This is the prefill-side companion to :func:`launch_gguf_linear_pair` for
    kernels whose natural ABI is ``[rows, out_a + out_b]``. P9.C1 uses it for
    the Q8_0 shared-expert gate+up WMMA prefill path so the downstream
    ``silu_mul_dual_out_*`` kernel can consume the same layout as the selected
    MoE gate+up path. P9.H3 also uses it for resident Q8T16 shared gate/up
    decode so the two Q8_0 projections share one T16 kernel launch family.
    """

    if threads == 0 and takes_raw_q8_0((weight_a, weight_b), rows=rows, width=in_features, backend=backend):
        # One row of both outputs is one piece. Of several rows each output is, so the caller asks for the pair instead.
        half = int(out_features)
        return rows == 1 and launch_raw_q8_0(
            ((weight_a, out_ptr, half), (weight_b, out_ptr + half * DType.BF16.itemsize, half)), x_ptr, rows=rows,
            width=in_features, activation=GGUF_ACTIVATION_BF16, output=GGUF_OUTPUT_BF16, backend=backend, stream=stream,
            runtime=runtime, record=_record_gguf_linear_dispatch)
    plan = _resolve_gguf_linear_pair_concat_plan(
        weight_a,
        weight_b,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        backend=backend,
        use_wmma_prefill=use_wmma_prefill,
        threads=threads,
    )
    return _execute_gguf_linear_pair_concat_plan(
        plan,
        weight_a,
        weight_b,
        x_ptr,
        out_ptr,
        stream=stream,
        runtime=runtime,
    )


def _launch_pack8(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    fn(
        x_ptr,
        *linear_weight_pointers("pack8", weight),
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_t16_residual(
    fn,
    weight,
    x_ptr,
    residual_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    fn(
        x_ptr,
        weight.allocation("tiles").tensor.ptr,
        residual_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_pack8_residual(
    fn,
    weight,
    x_ptr,
    residual_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    fn(
        x_ptr,
        weight.allocation("qweight").tensor.ptr,
        weight.allocation("scales").tensor.ptr,
        weight.allocation("mins").tensor.ptr,
        residual_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_dense_bf16_residual(
    fn,
    weight,
    x_ptr,
    residual_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    fn(
        x_ptr,
        weight.allocation("raw").tensor.ptr,
        residual_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_raw(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    fn(
        x_ptr,
        *linear_weight_pointers("raw", weight),
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_raw_residual(
    fn,
    weight,
    x_ptr,
    residual_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    """Raw-ABI composite launch: parent arg list with the residual inserted.

    E6c-2: the raw consumer contract (``_launch_raw``) plus the same
    ``residual`` slot every rounded-BF16 residual sibling takes before the
    output pointer.
    """

    fn(
        x_ptr,
        *linear_weight_pointers("raw", weight),
        residual_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_dense_bf16(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    fn(
        x_ptr,
        *linear_weight_pointers("dense_bf16", weight),
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_t16(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    fn(
        x_ptr,
        *linear_weight_pointers("t16", weight),
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _launch_t16_f16w(
    fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs
) -> None:
    """Explicit two-operand T16 launch: resident tiles plus the owned f16 operand."""

    fn(
        x_ptr,
        *linear_weight_pointers("t16_f16w", weight),
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def _device_ranges_overlap(
    left_ptr: int,
    left_nbytes: int,
    right_ptr: int,
    right_nbytes: int,
) -> bool:
    return int(left_ptr) < int(right_ptr) + int(right_nbytes) and int(
        right_ptr
    ) < int(left_ptr) + int(left_nbytes)


def _launch_t16_f16_rocblas(
    quant,
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
    *,
    cast_activation: bool = True,
    tile_override: int | None = None,
    activation_inplace_override: bool | None = None,
) -> None:
    session = _t16_f16_rocblas_prefill_session.get()
    if session is None:
        raise RuntimeError("T16 F16/rocBLAS launch escaped its owner session")
    probe = _source_f16_launch_probe.get()
    if probe is not None:
        probe.append((str(quant), int(rows), int(x_ptr), int(out_ptr)))
    tile = (
        int(tile_override)
        if tile_override is not None
        else session.tile_out_features(rows, in_features, out_features, quant=quant)
    )
    if tile is None:
        raise RuntimeError("T16 F16/rocBLAS dispatch escaped its shape policy")
    activation_inplace = (
        bool(activation_inplace_override)
        if activation_inplace_override is not None
        else session.activation_is_inplace(
            rows, in_features, out_features, quant=quant
        )
    )
    required = {
        "activation": q6_k_f16_input_nbytes(rows, in_features),
        "weight": q6_k_f16_weight_nbytes(in_features, tile),
    }
    available = {
        "activation": (
            int(rows) * int(in_features) * 2
            if activation_inplace
            else int(session.x_f16_nbytes)
        ),
        "weight": int(session.weight_f16_nbytes),
    }
    for name, nbytes in required.items():
        if nbytes > available[name]:
            raise ValueError(
                f"T16 F16/rocBLAS {name} plane is too small: "
                f"required={nbytes}, available={available[name]}"
            )
    tiles_ptr = int(weight.allocation("tiles").tensor.ptr)
    block_bytes_per_output = {
        "gguf_q4_k_t16_v1": 148,
        "gguf_q5_k_t16_v1": 180,
        "gguf_q6_k_t16_qmicro_planar_v1": 210,
    }[quant]
    live_regions = {
        "activation input": (int(x_ptr), int(rows) * int(in_features) * 2),
        "resident tiles": (
            tiles_ptr,
            int(out_features)
            * (int(in_features) // 256)
            * block_bytes_per_output,
        ),
        "output": (int(out_ptr), int(rows) * int(out_features) * 2),
        "weight workspace": (
            int(session.weight_f16_ptr),
            required["weight"],
        ),
    }
    if not activation_inplace:
        live_regions["activation workspace"] = (
            int(session.x_f16_ptr),
            required["activation"],
        )
    names = tuple(live_regions)
    for index, left_name in enumerate(names):
        left_ptr, left_nbytes = live_regions[left_name]
        for right_name in names[index + 1 :]:
            right_ptr, right_nbytes = live_regions[right_name]
            if _device_ranges_overlap(
                left_ptr,
                left_nbytes,
                right_ptr,
                right_nbytes,
            ):
                raise ValueError(
                    "T16 F16/rocBLAS live regions overlap: "
                    f"{left_name} and {right_name}"
                )
    fn(
        int(x_ptr),
        tiles_ptr,
        int(out_ptr),
        int(x_ptr) if activation_inplace else int(session.x_f16_ptr),
        int(session.weight_f16_ptr),
        # The K16 consumer publishes BF16 from its own FP32 accumulator, so the
        # output-tile argument is unread. Keep the wrapper's positional ABI and
        # pass zero rather than naming scratch nothing consumes.
        0,
        int(rows),
        int(in_features),
        int(out_features),
        tile_out_features=tile,
        stream=int(kwargs.get("stream", 0)),
        dequant_library=session.dequant_library,
        cast_library=session.cast_library,
        cast_activation=cast_activation,
        runtime=kwargs.get("runtime"),
    )


def _launch_t16_q5_raw_mmq(
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    session = _q5_raw_mmq_target_session.get()
    if session is None:
        raise RuntimeError("Q5 raw MMQ launch escaped its target session")
    source_layout = bool(session.source_layout and rows == 32)
    required = (
        q8_1_d4s4_f32_kmajor_nbytes(rows, in_features)
        if source_layout
        else q8_1_d4s4_f32_nbytes(rows, in_features)
    )
    if required > session.workspace_nbytes:
        raise ValueError(
            "Q5 raw MMQ workspace is too small: "
            f"required={required}, available={session.workspace_nbytes}"
        )
    raw_weight_ptr = int(weight.allocation("raw").tensor.ptr)
    runtime = kwargs.get("runtime") or get_hip_runtime()
    stream = int(kwargs.get("stream", 0))
    mmq_kwargs = {
        "stream": stream,
        "runtime": runtime,
        "library": (
            session.library
            if source_layout
            else session.quant_library or session.library
        ),
    }
    quantize_kwargs = {
        **mmq_kwargs,
        "library": session.quant_library or session.library,
    }
    quantize = (
        gguf_q8_1_d4s4_f32_quantize_bf16_kmajor
        if source_layout
        else gguf_q8_1_d4s4_f32_quantize_bf16
    )
    quantize(
        x_ptr,
        session.workspace_ptr,
        rows,
        in_features,
        **quantize_kwargs,
    )
    fn(
        session.workspace_ptr,
        raw_weight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )


def _launch_t16_q5_planar_dp4a(
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    """Shared d4s4 producer + grouped integer-dp4a planar-Q5 decode (R24)."""

    del fn
    session = _q5_raw_mmq_target_session.get()
    if session is None:
        raise RuntimeError("Q5 planar dp4a launch escaped its target session")
    if session.planar_library is None:
        raise RuntimeError("Q5 planar dp4a session is missing its library")
    required = q8_1_d4s4_f32_nbytes(rows, in_features)
    if required > session.workspace_nbytes:
        raise ValueError(
            "Q5 planar dp4a workspace is too small: "
            f"required={required}, available={session.workspace_nbytes}"
        )
    planar_ptr = int(weight.allocation("qmicro_planar").tensor.ptr)
    runtime = kwargs.get("runtime") or get_hip_runtime()
    stream = int(kwargs.get("stream", 0))
    quant_kwargs = {
        "stream": stream,
        "runtime": runtime,
        "library": session.quant_library or session.library,
    }
    gguf_q8_1_d4s4_f32_quantize_bf16(
        x_ptr,
        session.workspace_ptr,
        rows,
        in_features,
        **quant_kwargs,
    )
    gguf_q5_k_qmicro_planar_q8_1_dp4a_grouped_bf16_bf16_out(
        session.workspace_ptr,
        planar_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        stream=stream,
        runtime=runtime,
        library=session.planar_library,
    )


def _launch_raw_mmq_d4x3(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    session = _q8_mmq_prefill_session.get()
    if session is None:
        raise RuntimeError("Q8 MMQ launch escaped its prefill workspace session")

    max_risks = int(rows) * int(out_features)
    required_risk_bytes = max_risks * ctypes.sizeof(ctypes.c_int32)
    if required_risk_bytes > session.risk_indices_nbytes:
        raise ValueError(
            "Q8 MMQ risk-index queue is too small: "
            f"required={required_risk_bytes}, available={session.risk_indices_nbytes}"
        )

    regions = {
        "workspace": (session.workspace_ptr, session.workspace_nbytes),
        "risk counter": (session.risk_count_ptr, session.risk_count_nbytes),
        "risk-index queue": (session.risk_indices_ptr, session.risk_indices_nbytes),
        "BF16 activation input": (int(x_ptr), int(rows) * int(in_features) * 2),
        "BF16 output": (int(out_ptr), int(rows) * int(out_features) * 2),
    }
    names = tuple(regions)
    for index, left_name in enumerate(names):
        left_ptr, left_nbytes = regions[left_name]
        for right_name in names[index + 1 :]:
            if {left_name, right_name} == {"BF16 activation input", "BF16 output"}:
                continue
            right_ptr, right_nbytes = regions[right_name]
            if max(left_ptr, right_ptr) < min(
                left_ptr + left_nbytes,
                right_ptr + right_nbytes,
            ):
                raise ValueError(f"Q8 MMQ {left_name} overlaps {right_name}")

    runtime = kwargs.get("runtime") or get_hip_runtime()
    stream = int(kwargs.get("stream", 0))
    runtime.memset_async(
        session.risk_count_ptr,
        0,
        ctypes.sizeof(ctypes.c_int32),
        stream,
    )
    mmq_kwargs = {
        "stream": stream,
        "runtime": runtime,
        "library": session.library,
    }
    qweight_ptr = weight.allocation("raw").tensor.ptr
    gguf_q8_0_mmq128_quantize_bf16_d4x3(
        x_ptr,
        session.workspace_ptr,
        rows,
        in_features,
        **mmq_kwargs,
    )
    fn(
        session.workspace_ptr,
        qweight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        session.policy.risk_threshold,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )
    gguf_q8_0_mmq128_sparse_exact_correct_bf16(
        x_ptr,
        qweight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )


def _q8_mmq_token64_key(key: KernelKey, *, rows: int, hidden: int, outputs: int) -> KernelKey:
    if (rows < 512 or (hidden, outputs) != (2560, 12288)
            or key.variant != "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out"
            or not q8_mmq_token64_enabled()):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out")
    return candidate if is_registered(candidate) else key


def _q8_mmq_raw_vector_key(key: KernelKey, *, rows: int) -> KernelKey:
    if (rows < 64 or key.variant != "mmq128_prefill_q8_1_d4x3_guarded_f32_f32_out"
            or not q8_mmq_raw_vector_enabled()):
        return key
    candidate = KernelKey(key.backend,key.layer,key.quant,
                          "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out")
    return candidate if is_registered(candidate) else key


def _q8_mmq_vec4_key(key: KernelKey, *, rows: int) -> KernelKey:
    if (rows < 64
            or key.variant != "mmq128_prepacked_q8_1_d4x3_guarded_f32_f32_out"
            or not q8_mmq_vec4_enabled()):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out")
    return candidate if is_registered(candidate) else key


def _launch_raw_mmq_d4x3_f32(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    """Guarded D4x3 MMQ over F32 activations with exact F32 repair."""

    session = _q8_mmq_prefill_session.get()
    if session is None:
        raise RuntimeError("Q8 MMQ launch escaped its prefill workspace session")

    max_risks = int(rows) * int(out_features)
    required_risk_bytes = max_risks * ctypes.sizeof(ctypes.c_int32)
    if required_risk_bytes > session.risk_indices_nbytes:
        raise ValueError(
            "Q8 MMQ risk-index queue is too small: "
            f"required={required_risk_bytes}, available={session.risk_indices_nbytes}"
        )

    regions = {
        "workspace": (session.workspace_ptr, session.workspace_nbytes),
        "risk counter": (session.risk_count_ptr, session.risk_count_nbytes),
        "risk-index queue": (session.risk_indices_ptr, session.risk_indices_nbytes),
        "F32 activation input": (int(x_ptr), int(rows) * int(in_features) * 4),
        "F32 output": (int(out_ptr), int(rows) * int(out_features) * 4),
    }
    names = tuple(regions)
    for index, left_name in enumerate(names):
        left_ptr, left_nbytes = regions[left_name]
        for right_name in names[index + 1:]:
            if {left_name, right_name} == {"F32 activation input", "F32 output"}:
                continue
            right_ptr, right_nbytes = regions[right_name]
            if max(left_ptr, right_ptr) < min(
                left_ptr + left_nbytes,
                right_ptr + right_nbytes,
            ):
                raise ValueError(f"Q8 MMQ {left_name} overlaps {right_name}")

    runtime = kwargs.get("runtime") or get_hip_runtime()
    stream = int(kwargs.get("stream", 0))
    runtime.memset_async(
        session.risk_count_ptr,
        0,
        ctypes.sizeof(ctypes.c_int32),
        stream,
    )
    mmq_kwargs = {
        "stream": stream,
        "runtime": runtime,
        "library": session.library,
    }
    qweight_ptr = weight.allocation("raw").tensor.ptr
    matmul_weight_ptr = qweight_ptr
    packed = (session.prepacked_weights or {}).get((int(qweight_ptr),int(in_features),int(out_features)))
    if packed is not None:
        from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_mmq_prefill import q8_mmq_prepacked_weight_nbytes
        required = q8_mmq_prepacked_weight_nbytes(in_features,out_features)
        if packed[0] <= 0 or packed[1] < required:
            raise ValueError("Q8 MMQ prepacked weight buffer is invalid or undersized")
        for name,(ptr,size) in regions.items():
            if max(packed[0],ptr) < min(packed[0]+packed[1],ptr+size):
                raise ValueError(f"Q8 MMQ prepacked weight overlaps {name}")
        key = _q8_mmq_vec4_key(KernelKey(
            weight.backend, "linear", weight.spec.quant_key,
            "mmq128_prepacked_q8_1_d4x3_guarded_f32_f32_out"), rows=rows)
        fn = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
        matmul_weight_ptr = packed[0]
    else:
        key = KernelKey(weight.backend,"linear",weight.spec.quant_key,
                        "mmq128_prefill_q8_1_d4x3_guarded_f32_f32_out")
        candidate = _q8_mmq_raw_vector_key(key,rows=rows)
        candidate = _q8_mmq_token64_key(candidate,rows=rows,hidden=in_features,outputs=out_features)
        if candidate != key:
            fn = resolve(backend=candidate.backend,layer=candidate.layer,
                         quant=candidate.quant,variant=candidate.variant)
    gguf_q8_0_mmq128_quantize_f32_d4x3(
        x_ptr,
        session.workspace_ptr,
        rows,
        in_features,
        **mmq_kwargs,
    )
    fn(
        session.workspace_ptr,
        matmul_weight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        session.policy.risk_threshold,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )
    gguf_q8_0_mmq128_sparse_exact_correct_f32(
        x_ptr,
        qweight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )


def _launch_raw_mmq_d4x2_f32(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    """Guarded two-plane D4x2 MMQ over F32 activations (PF-1d candidate)."""

    session = _q8_mmq_prefill_session.get()
    if session is None:
        raise RuntimeError("Q8 MMQ launch escaped its prefill workspace session")

    max_risks = int(rows) * int(out_features)
    required_risk_bytes = max_risks * ctypes.sizeof(ctypes.c_int32)
    if required_risk_bytes > session.risk_indices_nbytes:
        raise ValueError(
            "Q8 MMQ risk-index queue is too small: "
            f"required={required_risk_bytes}, available={session.risk_indices_nbytes}"
        )

    regions = {
        "workspace": (session.workspace_ptr, session.workspace_nbytes),
        "risk counter": (session.risk_count_ptr, session.risk_count_nbytes),
        "risk-index queue": (session.risk_indices_ptr, session.risk_indices_nbytes),
        "F32 activation input": (int(x_ptr), int(rows) * int(in_features) * 4),
        "F32 output": (int(out_ptr), int(rows) * int(out_features) * 4),
    }
    names = tuple(regions)
    for index, left_name in enumerate(names):
        left_ptr, left_nbytes = regions[left_name]
        for right_name in names[index + 1:]:
            if {left_name, right_name} == {"F32 activation input", "F32 output"}:
                continue
            right_ptr, right_nbytes = regions[right_name]
            if max(left_ptr, right_ptr) < min(
                left_ptr + left_nbytes,
                right_ptr + right_nbytes,
            ):
                raise ValueError(f"Q8 MMQ {left_name} overlaps {right_name}")

    runtime = kwargs.get("runtime") or get_hip_runtime()
    stream = int(kwargs.get("stream", 0))
    runtime.memset_async(
        session.risk_count_ptr,
        0,
        ctypes.sizeof(ctypes.c_int32),
        stream,
    )
    mmq_kwargs = {
        "stream": stream,
        "runtime": runtime,
        "library": session.library,
    }
    qweight_ptr = weight.allocation("raw").tensor.ptr
    gguf_q8_0_mmq128_quantize_f32_d4x2(
        x_ptr,
        session.workspace_ptr,
        rows,
        in_features,
        **mmq_kwargs,
    )
    fn(
        session.workspace_ptr,
        qweight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        session.policy.risk_threshold,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )
    gguf_q8_0_mmq128_sparse_exact_correct_f32(
        x_ptr,
        qweight_ptr,
        out_ptr,
        session.risk_count_ptr,
        session.risk_indices_ptr,
        max_risks,
        rows,
        in_features,
        out_features,
        **mmq_kwargs,
    )


_window_decode_enabled: ContextVar[bool] = ContextVar("window_decode_enabled", default=False)


@contextlib.contextmanager
def window_decode_session(enabled: bool):
    """Bind the owning profile's choice of whole-word one-row K-quant reads."""

    token = _window_decode_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _window_decode_enabled.reset(token)


def _window_decode_dispatch(
    dispatch: GGUFLinearDispatch, *, rows: int, in_features: int, out_features: int,
) -> GGUFLinearDispatch:
    """Read a K-quant projection of a few rows in whole words under a production profile."""

    if (dispatch.abi != "raw" or not 1 <= rows <= WINDOW_DENSE_MAX_ROWS
            or dispatch.key.variant not in ("gemv_f32_f32_out", "prefill_f32_f32_out")
            or in_features % 256 or out_features % 8
            or not (_window_decode_enabled.get() or production_profile_enabled())):
        return dispatch
    window = replace(dispatch.key, variant=WINDOW_DENSE_VARIANT)
    return GGUFLinearDispatch(window, dispatch.abi) if is_registered(window) else dispatch


def _pack8_decode_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    out_features: int,
) -> GGUFLinearDispatch:
    if (
        dispatch.abi == "raw"
        and rows == 1
        and out_features % 8 == 0
        and dispatch.key.quant in {"gguf_q8_0", "gguf_q5_k", "gguf_q6_k"}
        and dispatch.key.variant
        in {"gemv_bf16_bf16_out", "gemv_bf16_f32_out", "gemv_f32_f32_out"}
    ):
        candidate = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            f"pack8_{dispatch.key.variant}",
        )
        if is_registered(candidate):
            return GGUFLinearDispatch(candidate, dispatch.abi)
    return dispatch


_PACK8_GEMV_WIDE_ENV = "HIPENGINE_GGUF_PACK8_GEMV_WIDE"
_PACK8_GEMV_WIDE_THREADS = 256
# The pack8 GEMV grid is (out_features / 8, rows), so this is the largest
# out_features whose decode grid still sits below the ~320-workgroup knee where
# the measured bandwidth curve saturates.
_PACK8_GEMV_WIDE_MAX_OUT = 640


def _pack8_gemv_wide_threads_enabled() -> bool:
    """Whether the narrow-projection block-size lever is active.

    Default-on. The original comparison on the 18-prompt / 450-row suite
    recorded these diagnostics under retired limits: ``kl_mean`` 0.000287 against 0.001,
    ``kl_p99`` 0.004831 against 0.02, ``kl_max`` 0.018131 against 0.05, top-1
    0.9978 against 0.99, all four categories passing their 0.97 per-scope floor,
    three repeat runs bit-identical, and a clean lifecycle.  The one top-1
    mismatch was a near-tie (strict margin 0.0248, the candidate ranked the
    strict winner second, top-5 overlap 1.0, KL 0.000626) and the one free-output
    divergence was a cosmetic import-list difference.

    Set ``HIPENGINE_GGUF_PACK8_GEMV_WIDE=0`` to force the 128-wide launcher
    default for rollback or bisection.
    """

    raw = os.environ.get(_PACK8_GEMV_WIDE_ENV, "")
    if not raw:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _pack8_gemv_decode_threads(
    *,
    rows: int,
    out_features: int,
    variant: str,
    threads: int = 0,
) -> int:
    """Raise the block size where the decode grid is too small to fill the device.

    A narrow single-token projection launches ``out_features / 8`` workgroups, so
    it cannot saturate DRAM no matter how well the kernel itself is written.  The
    measured curve on gfx1100 (``benchmarks/results/2026-09-30-qwen4exp-de3-
    threads-lever/``) is monotonic in grid size and flat above roughly 320
    workgroups: out=320 runs 40 workgroups at 92.4 GB/s (42% of the 221 GB/s
    roof) with a 128-wide block and 136.8 GB/s (62%) with 256, and out=640 runs
    80 workgroups at 121.5 and 150.8 GB/s, while every shape at 2560 or more
    output features is unchanged within 2% and mixed in sign.

    The rule is therefore gated on the grid, not on the quantization scheme: the
    reason is occupancy, and the same argument holds for any narrow projection in
    the decode-shaped pack8 family.  Only ``gguf_q8_0`` was measured; the other
    quants in the family inherit the rule by the same reasoning and are reported
    as measured-for-q8_0-only.

    Active by default since the T2 profile gate passed; ``HIPENGINE_GGUF_PACK8_
    GEMV_WIDE=0`` restores the 128-wide launcher default.

    Returns 0 when the caller supplied its own block size or the shape is not a
    narrow decode-shaped pack8 GEMV, leaving the launcher default in place.
    """

    if threads or rows != 1 or not _pack8_gemv_wide_threads_enabled():
        return 0
    if _pack8_gemv_exact_threads.get():
        return 0
    if not variant.startswith("pack8_gemv_") or variant.startswith("pack8_gemv_decode_"):
        return 0
    if out_features > _PACK8_GEMV_WIDE_MAX_OUT:
        return 0
    return _PACK8_GEMV_WIDE_THREADS


_Q8_T16_TILES_QUANT = "gguf_q8_0_t16_v1"
# The explicit two-operand prefill variant: the same wide-wave launch over the
# weight's own pre-converted f16 operand instead of decoding its tiles.
_Q8_T16_F16W_VARIANT = "t16_wmma_prefill_f16w_bf16_bf16_out"
# Above this many rows of an output wider than the second bound, a call that
# asked for WMMA prefill keeps it instead of the per-row T16 GEMV.
_Q8_T16_SMALL_ROWS_WIDE_MAX_ROWS = 4
_Q8_T16_SMALL_ROWS_WIDE_OUT_FEATURES = 4608
_Q8_T16_SMALL_BATCH_VARIANT = "small_batch_iu8_wmma_w8_bf16_bf16_out"
_Q8_T16_SMALL_BATCH_DUAL_VARIANT = "small_batch_iu8_wmma_w8_dual_bf16_bf16_out"
_Q8_T16_SMALL_BATCH_TRIPLE_VARIANT = "small_batch_iu8_wmma_w8_triple_bf16_bf16_out"
_Q8_T16_SMALL_BATCH_DUAL_CONCAT_VARIANT = "small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out"
_Q8_T16_SMALL_BATCH_MIN_ROWS = 4
_Q8_T16_SMALL_BATCH_MAX_ROWS = 8


def _q8_t16_small_batch_eligible(
    backend: str,
    *,
    rows: int,
    in_features: int,
    out_features: int | tuple[int, ...],
    variant: str,
    threads: int = 0,
) -> bool:
    if (
        not _Q8_T16_SMALL_BATCH_MIN_ROWS <= rows <= _Q8_T16_SMALL_BATCH_MAX_ROWS
        or _q8_t16_verifier_decode.get()
        or threads != 0
        or in_features % 32 != 0
    ):
        return False
    outputs = (out_features,) if isinstance(out_features, int) else tuple(out_features)
    if any(out <= 0 or out % 16 != 0 for out in outputs):
        return False
    return is_registered(KernelKey(backend, "linear", _Q8_T16_TILES_QUANT, variant))


def _weight_has_tiles_allocation(weight) -> bool:
    """Whether the weight ships the Q8T16 tiles side allocation.

    ``has_allocation`` is not part of the ``GGUFDeviceWeight`` protocol, so
    weight owners that predate side allocations cannot express tiles and
    answer no -- their raw Q8_0 keeps the pack8 decoder it has today. The
    answer is deliberately *not* inferred from ``allocation("tiles")``
    succeeding: a t16-layout weight resolves that name too, and treating a
    mere name match as capability would route weights whose dispatch already
    lives elsewhere.
    """

    checker = getattr(weight, "has_allocation", None)
    if not callable(checker):
        return False
    try:
        return bool(checker("tiles"))
    except Exception:
        return False


def _weight_f16w_sidecar(weight) -> tuple[int, tuple[int, ...]] | None:
    """The weight's pre-converted f16 prefill operand, as ``(ptr, shape)``.

    ``None`` when the weight does not own one -- the common case, and the
    supported one: an owner that could not fit the copy keeps the decoding
    launch. Same capability shape as ``_weight_has_tiles_allocation``: ask the
    weight, never infer the operand from a layout or a quant name. The shape is
    returned with the pointer because the rewrite that consumes it admits only
    an exact ``(out_features, in_features)`` match, and a launch must not read
    an operand sized for a different projection.
    """

    checker = getattr(weight, "has_allocation", None)
    if not callable(checker):
        return None
    try:
        if not checker("f16w"):
            return None
        tensor = weight.allocation("f16w").tensor
    except Exception:
        return None
    try:
        ptr = int(tensor.ptr)
        # ``tuple`` returns the stored tuple itself when it already is one, so
        # this stays allocation-free on the per-launch path.
        shape = tuple(tensor.shape)
    except (AttributeError, TypeError, ValueError):
        return None
    return (ptr, shape) if ptr > 0 else None


def _q8_t16_tiles_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Preserve repaired T16 WMMA prefill for dual-resident Q8 projections."""
    # Raw WMMA stages activations in FP16 and can overflow on finite GeGLU
    # outputs; the registered T16 consumer repairs that range in FP32.
    if (
        rows > 1
        and dispatch.abi == "wmma_raw"
        and dispatch.key.quant == "gguf_q8_0"
        and dispatch.key.variant == "wmma_prefill_bf16_bf16_out"
        and not in_features % 16
        and not out_features % 16
        and _weight_has_tiles_allocation(weight)
    ):
        candidate = KernelKey(
            dispatch.key.backend, dispatch.key.layer, _Q8_T16_TILES_QUANT,
            f"t16_{dispatch.key.variant}",
        )
        _ensure_linear_kernel_registered(candidate)
        if is_registered(candidate):
            return GGUFLinearDispatch(candidate, "t16")
    return dispatch


def _q8_t16_tiles_small_rows_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Run 2-8 rows of a dual-resident Q8_0 projection on the T16 GEMV.

    A speculative verify block, or the short tail of a chunked prefill, is a
    handful of rows. The one-row T16 decode kernel launched with one grid row
    per input row serves it faster than either multi-row owner it replaces,
    and each row is bit-identical to a one-row step. Gemma 4 26B-A4B dense
    shapes on W7900, five rows, cold over all layers: the 4096x2816 output
    projection 40.6 us against 103.4 us on the T16 WMMA prefill and 66.6 us on
    the exact pack8 prefill; the 2816x4224 gate/up 44.9 against 76.1; the
    2112x2816 down 23.2 against 53.5. The GEMV's cost grows with each row
    while the WMMA tile's does not, so a call that asked for WMMA keeps it above
    four rows of a wide output: the 2816x8192 QKV at five rows runs in 95.2 us
    on the GEMV against 82.6 on WMMA. Without WMMA (the exact verify) the GEMV
    is faster than the pack8 prefill at every measured shape. Only raw
    ``gguf_q8_0`` weights that ship the tiles allocation are routed.
    """

    spec_quant = getattr(getattr(weight, "spec", None), "quant_key", None)
    if (
        not 2 <= rows <= _ROWTILE_MAX_ROWS
        or in_features % 16
        or out_features % 16
        or not _weight_has_tiles_allocation(weight)
        or (spec_quant != "gguf_q8_0" and spec_quant != _Q8_T16_TILES_QUANT)
    ):
        return dispatch
    from_wmma = (
        dispatch.abi == "t16" and dispatch.key.quant == _Q8_T16_TILES_QUANT
        and dispatch.key.variant == "t16_wmma_prefill_bf16_bf16_out"
    )
    from_decode = (
        dispatch.abi == "t16" and dispatch.key.quant == _Q8_T16_TILES_QUANT
        and dispatch.key.variant == "t16_gemv_decode_bf16_bf16_out"
    )
    if not from_wmma and not from_decode and not (
        dispatch.abi == "raw" and dispatch.key.quant == "gguf_q8_0"
        and dispatch.key.variant == "prefill_bf16_bf16_out"
    ):
        return dispatch
    if _q8_t16_small_batch_eligible(
        dispatch.key.backend,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        variant=_Q8_T16_SMALL_BATCH_VARIANT,
    ):
        candidate = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            _Q8_T16_TILES_QUANT,
            _Q8_T16_SMALL_BATCH_VARIANT,
        )
        return GGUFLinearDispatch(candidate, "t16")
    if (
        from_wmma
        and not _q8_t16_verifier_decode.get()
        and rows > _Q8_T16_SMALL_ROWS_WIDE_MAX_ROWS
        and out_features > _Q8_T16_SMALL_ROWS_WIDE_OUT_FEATURES
    ):
        return dispatch
    candidate = KernelKey(
        dispatch.key.backend, dispatch.key.layer, _Q8_T16_TILES_QUANT,
        "t16_gemv_decode_bf16_bf16_out",
    )
    if not is_registered(candidate):
        return dispatch
    return GGUFLinearDispatch(candidate, "t16")


def _q8_t16_f16w_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Route a dual-resident Q8_0 T16 prefill over the weight's owned f16 operand.

    The wide-wave prefill spends about half its time converting int8 weights
    into the half operand WMMA consumes. An owner that could spare the memory
    holds that operand already converted as an ``f16w`` sidecar of the weight
    it was built from, and this step turns that capability into the registered
    two-operand variant, whose abi (``t16_f16w``) carries the extra pointer.

    Runs after :func:`_q8_t16_tiles_small_rows_dispatch` so the 2-8 row GEMV
    route keeps the calls it already owns; only a launch that stayed on the
    wide-wave WMMA variant can be rewritten here. The shape test is exact
    because the operand is one projection's operand: a mismatched sidecar is a
    decline, never a guess. A weight without one -- including an owner whose
    reserve check failed, a supported outcome -- keeps the decoding launch, so
    this rewrite never keys on a model name, a path, or a quant family.

    The candidate keeps the dispatch's own quant: this step supplies an
    operand, it does not change which quant family the launch belongs to. A
    quant whose two-operand variant nobody registered is not registered here
    either, and the call keeps the variant it resolved.
    """

    if (
        dispatch.abi != "t16"
        or dispatch.key.variant != "t16_wmma_prefill_bf16_bf16_out"
    ):
        return dispatch
    sidecar = _weight_f16w_sidecar(weight)
    if sidecar is None or sidecar[1] != (int(out_features), int(in_features)):
        return dispatch
    candidate = KernelKey(
        dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
        _Q8_T16_F16W_VARIANT,
    )
    _ensure_linear_kernel_registered(candidate)
    if not is_registered(candidate):
        return dispatch
    return GGUFLinearDispatch(candidate, "t16_f16w")


def _large_prefill_m256_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
    enabled: bool,
) -> GGUFLinearDispatch:
    """Select production-only 256x128 dense prefill owners from backend policy.

    Strict and partial prefill chunks keep the incumbent WMMA routes; only the
    production prefill session binds the larger owner. The backend policy owns
    the measured shape contract, and the registry owns whether the candidate is
    actually built for this backend.
    """

    if not enabled:
        return dispatch
    policies = backend_package_capability(
        dispatch.key.backend, "GGUF_LARGE_PREFILL_M256_POLICIES", {}
    )
    if not isinstance(policies, Mapping):
        return dispatch
    policy = policies.get(
        (dispatch.key.layer, dispatch.key.quant, dispatch.key.variant)
    )
    if not isinstance(policy, Mapping):
        return dispatch
    if bool(policy.get("threads_must_be_zero", False)) and int(threads) != 0:
        return dispatch
    min_rows_by_shape = policy.get("min_rows_by_shape")
    if isinstance(min_rows_by_shape, Mapping):
        minimum = min_rows_by_shape.get((int(in_features), int(out_features)))
        if minimum is None or int(rows) < int(minimum):
            return dispatch
    else:
        minimum = int(policy.get("min_rows", 0) or 0)
        if int(rows) < minimum:
            return dispatch
        in_align = int(policy.get("in_features_align", 0) or 0)
        if in_align and int(in_features) % in_align:
            return dispatch
        out_align = int(policy.get("out_features_align", 0) or 0)
        if out_align and int(out_features) % out_align:
            return dispatch
        bounds = policy.get("out_features_range")
        if bounds is not None:
            low, high = bounds
            if not int(low) <= int(out_features) <= int(high):
                return dispatch
    variant = policy.get("variant")
    if not isinstance(variant, str) or not variant:
        return dispatch
    candidate = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    _ensure_linear_kernel_registered(candidate)
    if not is_registered(candidate):
        return dispatch
    return GGUFLinearDispatch(candidate, dispatch.abi)


def _q8_t16_tiles_decode_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Route rows==1 Q8_0 to the t16 sibling when the weight ships tiles.

    A Gemma-4 Q8_0 projection ships a second, byte-neutral ``tiles``
    allocation beside its raw blocks (``gemma4_gguf_device`` plans it). At
    ``rows == 1`` the registered Q8T16 GEMV decode sibling beats the legacy
    pack8 decoder at every production shape in the D9 screen (1.25x-2.09x,
    0/844800 association-bit divergence vs a 9e-5..1.2e-4 control rate at
    7.1e-6 bounds), so the presence of the tiles *is* the capability signal:
    an artifact that ships tiles gets the sibling, one that does not keeps
    the decoder it always had. Nothing here keys on a model name or path.

    Explicit decisions preserved: a pack8 ``gemv_decode`` opt-in (the P9.B3
    rejected-candidate route) is left alone -- it is an active user choice,
    not the default legacy alias this replaces -- and any shape whose
    ``in``/``out`` is not a tile-16 multiple stays raw, because the t16
    repack contract would not have admitted it at plan time either.
    """
    if (
        dispatch.abi != "raw"
        or rows != 1
        or in_features % 16
        or out_features % 16
        or dispatch.key.quant != "gguf_q8_0"
        or not _weight_has_tiles_allocation(weight)
        or not dispatch.key.variant.startswith("pack8_gemv")
        or dispatch.key.variant.startswith("pack8_gemv_decode")
    ):
        return dispatch
    suffix = dispatch.key.variant[len("pack8_gemv_") :]
    candidate = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        _Q8_T16_TILES_QUANT,
        f"t16_gemv_decode_{suffix}",
    )
    if not is_registered(candidate):
        return dispatch
    return GGUFLinearDispatch(candidate, "t16")


_Q5_PLANAR_DP4A_VARIANT = "q8_1_dp4a_grouped_bf16_bf16_out"


def _q5_raw_mmq_target_eligible(
    weight: GGUFDeviceWeight,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    if _q5_raw_mmq_target_session.get() is None or not (
        weight.spec.layout == LAYOUT_GGUF_Q5_K_T16
        and weight.spec.quant_key == "gguf_q5_k_t16_v1"
        and int(rows) in {24, 32}
        and (int(in_features), int(out_features)) == (6_144, 5_120)
    ):
        return False
    try:
        weight.allocation("raw")
    except KeyError:
        return False
    return True


def _q5_raw_mmq_target_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    weight: GGUFDeviceWeight,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select the operation-complete raw-Q5 MMQ target owner."""

    session = _q5_raw_mmq_target_session.get()
    if session is None or not (
        dispatch.abi == "t16"
        and dispatch.key.quant == "gguf_q5_k_t16_v1"
        and _q5_raw_mmq_target_eligible(
            weight,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
        )
    ):
        return dispatch
    source_layout = bool(session.source_layout and rows == 32)
    if session.planar_dp4a and rows == 24:
        # The caller already resolved policy before lending this workspace.
        # The planar branch is R24-only by shape; the source-layout owner
        # keeps R32 because this branch never matches rows == 32
        # (source_layout only applies at rows == 32 downstream).
        try:
            planar_allocation = weight.allocation("qmicro_planar")
        except KeyError:
            planar_allocation = None
        if planar_allocation is not None:
            key = KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                "gguf_q5_k",
                _Q5_PLANAR_DP4A_VARIANT,
            )
            if is_registered(key):
                return GGUFLinearDispatch(key, "t16_q5_planar_dp4a")
    required = (
        q8_1_d4s4_f32_kmajor_nbytes(rows, in_features)
        if source_layout
        else q8_1_d4s4_f32_nbytes(rows, in_features)
    )
    if required > session.workspace_nbytes:
        raise ValueError(
            "Q5 raw MMQ workspace is too small: "
            f"required={required}, available={session.workspace_nbytes}"
        )
    variant = (
        "mmq_i64_j16_j32_k256_q8_1_d4s4_f32_kmajor_bf16_bf16_out"
        if source_layout
        else "mmq32_q8_1_d4s4_f32_bf16_bf16_out"
    )
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        "gguf_q5_k",
        variant,
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, "t16_q5_raw_mmq")


def _q8_mmq_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select D4-Q8_1 MMQ only inside a model-plugin workspace session."""

    session = _q8_mmq_prefill_session.get()
    if session is None or not session.policy(rows, in_features, out_features):
        return dispatch
    if not (
        dispatch.abi == "raw"
        and dispatch.key.quant == "gguf_q8_0"
        and in_features % 256 == 0
        and out_features % 16 == 0
    ):
        return dispatch
    required = q8_mmq_d4x3_nbytes(rows, in_features)
    if required > session.workspace_nbytes:
        raise ValueError(
            "Q8 MMQ D4 workspace is too small: "
            f"required={required}, available={session.workspace_nbytes}"
        )
    if (
        dispatch.key.variant == "prefill_bf16_bf16_out"
    ):
        return GGUFLinearDispatch(
            KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                "mmq128_prefill_q8_1_d4x3_guarded_bf16_bf16_out",
            ),
            "raw_mmq_d4x3",
        )
    if dispatch.key.variant in ("gemv_f32_f32_out", "prefill_f32_f32_out"):
        if getattr(session.policy, "f32_planes", 3) == 2:
            return GGUFLinearDispatch(
                KernelKey(
                    dispatch.key.backend,
                    dispatch.key.layer,
                    dispatch.key.quant,
                    "mmq128_raw_vec4_q8_1_d4x2_guarded_f32_f32_out",
                ),
                "raw_mmq_d4x2_f32",
            )
        return GGUFLinearDispatch(
            KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                "mmq128_prefill_q8_1_d4x3_guarded_f32_f32_out",
            ),
            "raw_mmq_d4x3_f32",
        )
    return dispatch


def _exact_q8_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Reuse activations and raw-Q8 weights without changing dot association."""

    if (
        dispatch.abi == "raw"
        and rows > 1
        and out_features % 8 == 0
        and dispatch.key.quant == "gguf_q8_0"
        and dispatch.key.variant == "prefill_bf16_bf16_out"
    ):
        variant = "pack8_gemv_bf16_bf16_out"
        if rows >= 8:
            # Keep enough column blocks to fill the device at short/narrow
            # shapes. Once the measured grid is large enough, 4x16 reuses each
            # block's weight bytes across sixteen rows instead of four, which is
            # worth 1.27-1.37x at the route's own geometries and is bit-exact
            # because every shape in this family keeps the same dot association.
            tile16_row_threshold = (
                512 if out_features <= 512 else 64 if out_features <= 2048 else 32
            )
            if out_features % 16 == 0 and rows >= tile16_row_threshold:
                variant = "exact_prefill_tile4x16_bf16_bf16_out"
            else:
                variant = (
                    "exact_prefill_tile8x2_bf16_bf16_out"
                    if rows < 32 and out_features <= 512
                    else "exact_prefill_tile8x4_bf16_bf16_out"
                )
        return GGUFLinearDispatch(
            KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                variant,
            ),
            dispatch.abi,
        )
    return dispatch


def _gemv_decode_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    use_gemv_decode: bool,
    threads: int = 0,
) -> GGUFLinearDispatch:
    """Rewrite ``pack8_gemv_*`` -> ``pack8_gemv_decode_*`` for supported quants.

    A no-op unless all of the following hold:

    * ``use_gemv_decode`` is ``True`` (kwarg / session / env opt-in resolved).
    * ``rows == 1`` (prefill / bulk paths are not affected).
    * ``dispatch.abi == "raw"`` (the new GEMV decode kernel reads raw GGUF
      bytes via the same single ``raw`` allocation as the legacy decoder).
    * ``dispatch.key.quant`` ships a registered ``pack8_gemv_decode_*`` family
      (currently P9.B3 ``gguf_q8_0``; the Q5_K/Q6_K dense decode variants
      added in P9.B4b cover the lm-head case via separate runner wiring).
    * ``dispatch.key.variant`` is one of the ``pack8_gemv_*`` aliases
      (i.e. ``_pack8_decode_dispatch`` already rewrote the raw decoder).
    * The rewritten registry key is actually registered. If not, the
      function returns the original ``dispatch`` unchanged so the runtime
      transparently falls back to the legacy decoder.

    Backend fixed-meta siblings only accept the default/32-thread launch;
    explicit 64/128/256-thread callers keep the pack8 decode owner instead.
    """

    if not use_gemv_decode or rows != 1:
        return dispatch
    if dispatch.abi != "raw":
        return dispatch
    variant = dispatch.key.variant
    if variant.startswith("pack8_gemv_") and not variant.startswith("pack8_gemv_decode_"):
        suffix = variant[len("pack8_gemv_") :]
    elif dispatch.key.quant == "gguf_q4_k" and variant.startswith("gemv_"):
        # Raw Q4_K has no generic raw-pack8 registry key: jump directly from
        # its scalar fallback to the separately registered decode family.
        suffix = variant[len("gemv_") :]
    else:
        return dispatch
    rewritten_variant = f"pack8_gemv_decode_{suffix}"
    rewritten_key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        rewritten_variant,
    )
    if not is_registered(rewritten_key):
        # Registry miss: fall back to the legacy decoder without raising.
        # ``is_registered`` is an exact-key check so the cpu_reference fp16
        # ``linear`` catch-all does not silently route to a kernel whose
        # ABI does not match the GGUF launcher.
        return dispatch
    overrides = backend_package_capability(
        dispatch.key.backend,
        "GGUF_RAW_GEMV_DECODE_VARIANT_OVERRIDES",
        {},
    )
    override = (
        overrides.get((dispatch.key.quant, rewritten_variant))
        if isinstance(overrides, Mapping)
        else None
    )
    if isinstance(override, str) and override and (
        threads is None or int(threads) in (0, 32)
    ):
        override_key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            override,
        )
        if is_registered(override_key):
            return GGUFLinearDispatch(override_key, dispatch.abi)
    return GGUFLinearDispatch(rewritten_key, dispatch.abi)


def _registered_variant_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    variant: str | None,
) -> GGUFLinearDispatch:
    """Resolve an explicit same-ABI four-axis sibling or retain the default."""

    if variant is None or rows != 1 or dispatch.abi != "raw":
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _t16_c1_variant_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select an architecture-qualified BF16 serial-c1 sibling by capability.

    The policy tables name BF16-input/BF16-output c1 owners.  Preserve the
    dispatch output dtype so a BF16->F32 request cannot be rewritten to a
    BF16-only kernel whose store would write half-width elements into the F32
    buffer.  Production-only chunk8 owners are additionally gated by the active
    profile owner and their backend alignment capability; strict keeps the
    exact direct owner.
    """

    if (
        rows != 1
        or dispatch.abi != "t16"
        or not dispatch.key.variant.endswith("_bf16_bf16_out")
        or _native_batch_decode_session_enabled
    ):
        return dispatch
    if production_profile_enabled():
        production_policies = backend_package_capability(
            dispatch.key.backend,
            "GGUF_T16_DENSE_C1_PRODUCTION_POLICIES",
            {},
        )
        production_variant = capability_variant(
            production_policies,
            dispatch.key.quant,
            in_features=in_features,
            out_features=out_features,
        )
        if production_variant is not None and production_variant.endswith(
            "_bf16_bf16_out"
        ):
            key = KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                production_variant,
            )
            _ensure_linear_kernel_registered(key)
            if is_registered(key):
                return GGUFLinearDispatch(key, dispatch.abi)
    policies = backend_package_capability(
        dispatch.key.backend,
        "GGUF_T16_C1_VARIANTS_BY_QUANT_SHAPE",
        {},
    )
    quant_policies = (
        policies.get(dispatch.key.quant, {})
        if isinstance(policies, Mapping)
        else {}
    )
    if not isinstance(quant_policies, Mapping):
        return dispatch
    variant = quant_policies.get((int(in_features), int(out_features)))
    if (
        not isinstance(variant, str)
        or not variant
        or not variant.endswith("_bf16_bf16_out")
    ):
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    _ensure_linear_kernel_registered(key)
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _q6_planar_rowtile_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    use_wmma: bool,
) -> GGUFLinearDispatch:
    """Weight-amortized small-B rowtile leaf for the planar-Q6 t16 quant.

    The per-row decode kernel re-reads the full tile set once per row
    (grid_y = rows); the registered planar rowtile reads each tile once for all
    rows and is bit-identical to it
    (tests/test_gpu_gguf_q6_planar_rowtile_dispatch_route.py). Fires only for rows
    2-8 on the decode leaves and never overrides an explicit WMMA opt-in —
    ``_wmma_prefill_dispatch`` runs after this step for that precedence.
    """

    if use_wmma or not 2 <= int(rows) <= 8:
        return dispatch
    if (
        dispatch.abi != "t16"
        or dispatch.key.quant != "gguf_q6_k_t16_qmicro_planar_v1"
    ):
        return dispatch
    rowtile_variant = {
        "t16_gemv_decode_bf16_f32_out": "t16_gemv_rowtile_bf16_f32_out",
        "t16_gemv_decode_bf16_bf16_out": "t16_gemv_rowtile_bf16_bf16_out",
    }.get(dispatch.key.variant)
    if rowtile_variant is None:
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        rowtile_variant,
    )
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, dispatch.abi)


def _t16_native_rowtile_variant(quant: str, *, backend: str) -> str:
    """Name the native rows 2-8 rowtile owner for a T16 quant.

    ``t16_gemv_rowtile_bf16_bf16_out`` is the four-wave WG128 parent-parity
    owner. A backend may declare a measured single-wave replacement for a
    quant through ``GGUF_T16_NATIVE_ROWTILE_SINGLE_WAVE_BY_QUANT``; the four-
    wave owner stays separately registered as the grouped-owner parity reference;
    selecting a production owner does not rebind that reference.
    """

    default = "t16_gemv_rowtile_bf16_bf16_out"
    table = backend_package_capability(
        backend,
        "GGUF_T16_NATIVE_ROWTILE_SINGLE_WAVE_BY_QUANT",
        {},
    )
    entry = table.get(quant) if isinstance(table, Mapping) else None
    if not isinstance(entry, Mapping):
        return default
    variant = entry.get("variant")
    if not isinstance(variant, str) or not variant:
        return default
    if not is_registered(
        KernelKey(backend, "linear", quant, variant)
    ):
        return default
    return variant


def _native_batch_decode_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select registered compact c=2..8 native projection families."""

    verifier_rowtile_shapes = backend_package_capability(
        dispatch.key.backend,
        "GGUF_T16_TARGET_VERIFIER_ROWTILE_SHAPES_BY_QUANT",
        {},
    )
    quant_verifier_shapes = (
        verifier_rowtile_shapes.get(dispatch.key.quant, ())
        if isinstance(verifier_rowtile_shapes, Mapping)
        else ()
    )
    verifier_rowtile_enabled = bool(
        _target_verifier_rowtile_session_enabled.get()
        and (int(in_features), int(out_features)) in quant_verifier_shapes
    )
    if (
        not _native_batch_decode_session_enabled
        and not verifier_rowtile_enabled
    ) or rows <= 1 or rows > 8:
        return dispatch
    t16_rowtile_max_rows = 6
    t16_rowtile_limits = backend_package_capability(
        dispatch.key.backend,
        "GGUF_T16_NATIVE_ROWTILE_MAX_ROWS_BY_QUANT",
        {},
    )
    if isinstance(t16_rowtile_limits, Mapping):
        raw = t16_rowtile_limits.get(dispatch.key.quant, 6)
        if isinstance(raw, Mapping):
            # Per-shape caps: {"default": N, "shapes": {(in_features,
            # out_features): N}}. Used when a backend measures different
            # rowtile bounds for different shapes of the same quant (e.g.
            # Q5 27B ssm_out/ffn_down/qkv rowtile to c8 while the narrow
            # 0.8B shape keeps the direct leaf above c4).
            try:
                t16_rowtile_max_rows = int(raw.get("default", 6))
            except (TypeError, ValueError):
                t16_rowtile_max_rows = 0
            shape_caps = raw.get("shapes", {})
            if isinstance(shape_caps, Mapping):
                try:
                    t16_rowtile_max_rows = max(
                        t16_rowtile_max_rows,
                        int(
                            shape_caps.get(
                                (int(in_features), int(out_features)),
                                0,
                            )
                        ),
                    )
                except (TypeError, ValueError):
                    pass
        else:
            try:
                t16_rowtile_max_rows = int(raw)
            except (TypeError, ValueError):
                t16_rowtile_max_rows = 0
    if (
        dispatch.abi == "t16"
        and dispatch.key.variant == "t16_gemv_decode_bf16_bf16_out"
    ):
        if rows <= t16_rowtile_max_rows:
            rewritten_key = KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                _t16_native_rowtile_variant(dispatch.key.quant, backend=dispatch.key.backend),
            )
            if is_registered(rewritten_key):
                return GGUFLinearDispatch(rewritten_key, dispatch.abi)
        direct_shapes = backend_package_capability(
            dispatch.key.backend,
            "GGUF_T16_NATIVE_DIRECT_SHAPES_BY_QUANT",
            {},
        )
        quant_direct_shapes = (
            direct_shapes.get(dispatch.key.quant, ())
            if isinstance(direct_shapes, Mapping)
            else ()
        )
        try:
            use_direct = (
                int(in_features),
                int(out_features),
            ) in quant_direct_shapes
        except TypeError:
            use_direct = False
        if use_direct:
            return dispatch
        # Native widths above a backend's measured rowtile bound normally use
        # the same-ABI WMMA sibling. Backends can retain the direct leaf for
        # independently measured exact shapes through the policy above.
        rewritten_key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            "t16_wmma_prefill_bf16_bf16_out",
        )
        if is_registered(rewritten_key):
            return GGUFLinearDispatch(rewritten_key, dispatch.abi)
        return dispatch
    if dispatch.abi != "raw" or dispatch.key.quant != "gguf_q6_k":
        return dispatch
    variant = dispatch.key.variant
    if not variant.startswith("prefill_"):
        return dispatch
    rewritten_key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        f"pack8_gemv_{variant[len('prefill_') :]}",
    )
    return GGUFLinearDispatch(rewritten_key, dispatch.abi)


_IQ_DENSE_MMQ_K_ALIGN = 256
_IQ_DENSE_MMQ_N_ALIGN = 128
_IQ_DENSE_MMQ_OUTPUT_VARIANTS = frozenset({"prefill_bf16_bf16_out"})


# The integer-MMQ route consumes a caller-owned Q8_1 activation plane; the
# W4A16 route reads activations straight from the caller's buffer and needs
# none. So the workspace is required per route, not for the family.
_IQ_DENSE_INTEGER_MMQ_VARIANT = (
    "dense_mmq_i128_j128_k256_q8_1_ds4_prefill_bf16_bf16_out"
)


def _iq_dense_decode_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    out_features: int,
    slot_path: str | None = None,
) -> GGUFLinearDispatch:
    """Select the backend-declared dense raw-IQ owner for the caller's rows.

    ``rows == 1`` is the decode owner (``GGUF_IQ_DENSE_DECODE_POLICY``) and
    arrives under the ``gemv_bf16_bf16_out`` parent; the rows its
    policy declares (2-6) go to its verifier sibling
    (``GGUF_IQ_DENSE_VERIFY_POLICY``) and arrives under the
    ``prefill_bf16_bf16_out`` alias, because above one row the strict per-row
    GEMV is reached through the prefill name until a prefill policy claims it
    (that policy starts at 8 rows, so at verifier row counts the alias still
    means the strict GEMV). Both owners trade the strict GEMV's pinned
    accumulation contract for lane-grouped contiguous k, a wave32 shuffle
    tree and a fixed-order cross-wave sum, so both are approximate: both
    require an opened dense-IQ session (the execution-owner gate) and a
    backend policy entry, and any route admitting either owes the
    production-referenced accuracy gate. Without a policy entry, or for an
    unregistered variant, the strict GEMV keeps the call.
    """

    if dispatch.abi != "raw":
        return dispatch
    if rows == 1:
        if dispatch.key.variant != "gemv_bf16_bf16_out":
            return dispatch
        policy_name = "GGUF_IQ_DENSE_DECODE_POLICY"
    else:
        if dispatch.key.variant != "prefill_bf16_bf16_out":
            return dispatch
        policy_name = "GGUF_IQ_DENSE_VERIFY_POLICY"
    if iq_dense_mmq_workspace() is None:
        return dispatch
    # Per-slot quality admission (the decode sibling of the prefill pin):
    # an owning session may pin specific slots to the strict per-row GEMV
    # for its artifact when the local32 family's accumulation-order tail
    # compounds past the gate ceiling (UD-Q4_K_M's IQ3_S ffn_down slots,
    # 2026-09-11). The pin covers the verifier rows too, so a slot that keeps
    # the strict decode owner keeps the strict verify owner.
    if slot_path is not None and slot_path in iq_dense_decode_strict_slots():
        return dispatch
    if out_features % 8:  # the local32 grid is N/8 blocks
        return dispatch
    policy = backend_package_capability(
        dispatch.key.backend,
        policy_name,
        {},
    )
    if not isinstance(policy, Mapping):
        return dispatch
    entry = policy.get(dispatch.key.quant)
    if not isinstance(entry, Mapping):
        return dispatch
    if rows > 1 and not entry["min_rows"] <= rows <= entry["max_rows"]:
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        str(entry.get("variant", "")),
    )
    return GGUFLinearDispatch(key, dispatch.abi) if is_registered(key) else dispatch


def _iq_dense_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    slot_path: str | None = None,
) -> GGUFLinearDispatch:
    """Select the backend-declared dense raw-IQ prefill owner.

    Inert unless the backend declares a route for this quant and the shape meets
    the K256/N128 alignment both routes require. The integer-MMQ variant
    additionally needs an execution owner to have bound its activation
    workspace; W4A16 does not. The strict per-row GEMV remains the registered
    owner everywhere else, so rows=1 decode is untouched.
    """

    # Both routes are approximate relative to the strict GEMV, so both require
    # an execution owner to have opened a dense-IQ prefill session. Without
    # one, an ad-hoc launch_gguf_linear caller keeps the strict owner.
    if iq_dense_mmq_workspace() is None or dispatch.abi != "raw":
        return dispatch
    if dispatch.key.variant not in _IQ_DENSE_MMQ_OUTPUT_VARIANTS:
        return dispatch
    # Per-slot quality admission: an owning session may pin specific slots
    # to the strict per-row GEMV for its artifact (the tokenized category
    # gate showed the early-layer Q3_K tensor amplifies the route's 1-ULP
    # accumulation-order class past the max-row ceiling on UD-Q4_K_M).
    if slot_path is not None and slot_path in iq_dense_mmq_strict_slots():
        return dispatch
    if int(in_features) % _IQ_DENSE_MMQ_K_ALIGN or int(out_features) % _IQ_DENSE_MMQ_N_ALIGN:
        return dispatch
    policy = backend_package_capability(
        dispatch.key.backend,
        "GGUF_IQ_DENSE_PREFILL_POLICY",
        {},
    )
    if not isinstance(policy, Mapping):
        return dispatch
    entry = policy.get(dispatch.key.quant)
    if not isinstance(entry, Mapping):
        return dispatch
    try:
        admitted = int(entry["min_rows"]) <= int(rows) <= int(entry["max_rows"])
        variant = str(entry["variant"])
    except (KeyError, TypeError, ValueError):
        return dispatch
    # Optional (in_features, out_features) allowlist, matching the shape of the
    # planar-Q6 integer policy. Absent means every aligned shape is admitted;
    # present, it restricts the route to the measured shapes.
    shapes = entry.get("shapes")
    if shapes is not None and (int(in_features), int(out_features)) not in shapes:
        return dispatch
    if not admitted:
        return dispatch
    # A backend may select another geometry for a row band and projection
    # shapes while keeping its base W4A16 owner everywhere else.
    for band_name in ("cooperative", "low_rows"):
        band = entry.get(band_name)
        if isinstance(band, Mapping):
            try:
                use_band = (
                    int(band["min_rows"]) <= int(rows) <= int(band["max_rows"])
                    and (int(in_features), int(out_features)) in band["shapes"]
                )
                band_variant = str(band["variant"])
            except (KeyError, TypeError, ValueError):
                use_band = False
            if use_band:
                key = KernelKey(
                    dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
                    band_variant,
                )
                if is_registered(key):
                    return GGUFLinearDispatch(key, dispatch.abi)
    if variant == _IQ_DENSE_INTEGER_MMQ_VARIANT and not iq_dense_mmq_has_workspace():
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    return GGUFLinearDispatch(key, dispatch.abi) if is_registered(key) else dispatch


def _q6_integer_mmq_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select the backend-declared dense integer route inside its owner context."""

    if q6_dense_integer_mmq_workspace() is None or dispatch.abi != "t16":
        return dispatch
    policy = backend_package_capability(
        dispatch.key.backend,
        "GGUF_Q6_DENSE_INTEGER_MMQ_PREFILL_POLICY",
        {},
    )
    if not isinstance(policy, Mapping):
        return dispatch
    entry = policy.get(dispatch.key.quant)
    if not isinstance(entry, Mapping):
        return dispatch
    try:
        admitted = (
            int(entry["min_rows"]) <= int(rows) <= int(entry["max_rows"])
            and (int(in_features), int(out_features)) in entry["shapes"]
        )
        variant = str(entry["variant"])
    except (KeyError, TypeError, ValueError):
        return dispatch
    if not admitted:
        return dispatch
    key = KernelKey(
        dispatch.key.backend,
        dispatch.key.layer,
        dispatch.key.quant,
        variant,
    )
    return GGUFLinearDispatch(key, dispatch.abi) if is_registered(key) else dispatch


_T16_F16_ROCBLAS_ROUTE_BY_QUANT = MappingProxyType(
    {
        "gguf_q4_k_t16_v1": (
            "f16_rocblas_t16_bf16_bf16_out",
            "t16_q4_f16_rocblas",
        ),
        "gguf_q5_k_t16_v1": (
            "f16_rocblas_t16_bf16_bf16_out",
            "t16_q5_f16_rocblas",
        ),
        "gguf_q6_k_t16_qmicro_planar_v1": (
            "f16_rocblas_t16_qmicro_planar_bf16_bf16_out",
            "t16_q6_f16_rocblas",
        ),
    }
)


def _source_f16_prefill_decision(
    *,
    session: T16F16RocblasPrefillSession | None,
    backend: str,
    quant: str,
    abi: str,
    variant: str,
    rows: int,
    in_features: int,
    out_features: int,
) -> tuple[KernelKey, str] | None:
    """The single source-F16 admission decision for one parent dispatch.

    Returns the registered changed-arithmetic owner, or ``None`` when the
    launch must keep its exact parent. ``None`` is the ordinary route, not a
    failure: a quant outside the declared T16 source-F16 family, a row count
    outside the owner's band, a shape without a declared tile, a parent that is
    not the T16 ABI, a variant outside the BF16-output family, and a shape
    whose selected *and* default variants are both unregistered all mean "run
    the exact launch". The launch rewrite and the packed-span precheck both
    call this function, so neither can drift from the other.
    """

    route = _T16_F16_ROCBLAS_ROUTE_BY_QUANT.get(str(quant))
    if (
        session is None
        or int(rows) < int(session.min_rows)
        or int(rows) > int(session.max_rows)
        or abi != "t16"
        or route is None
        or not str(variant).endswith("_bf16_bf16_out")
        or session.tile_out_features(
            int(rows),
            int(in_features),
            int(out_features),
            quant=str(quant),
        )
        is None
    ):
        return None
    assert route is not None
    default_variant, launch_abi = route
    selected = session.linear_variant(
        int(rows),
        int(in_features),
        int(out_features),
        quant=str(quant),
        default=default_variant,
    )
    key = KernelKey(str(backend), "linear", str(quant), selected)
    if not is_registered(key) and selected != default_variant:
        key = KernelKey(str(backend), "linear", str(quant), default_variant)
    if not is_registered(key):
        return None
    return key, launch_abi


def _q6_t16_f16_rocblas_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    out_features: int,
) -> GGUFLinearDispatch:
    """Select source-F16 arithmetic only inside its bounded owner context."""

    decision = _source_f16_prefill_decision(
        session=_t16_f16_rocblas_prefill_session.get(),
        backend=dispatch.key.backend,
        quant=dispatch.key.quant,
        abi=dispatch.abi,
        variant=dispatch.key.variant,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
    )
    if decision is None:
        return dispatch
    key, launch_abi = decision
    return GGUFLinearDispatch(key, launch_abi)


def _wmma_prefill_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
    use_wmma: bool,
) -> GGUFLinearDispatch:
    """Rewrite decode-shape variants -> ``wmma_prefill_*`` for supported quants.

    A no-op unless all of the following hold:

    * ``use_wmma`` is ``True`` (kwarg / session / env opt-in resolved).
    * ``rows > 1`` (decode is not affected).
    * ``dispatch.abi`` is one of the supported source ABIs:
      - ``"raw"`` -> ``"wmma_raw"`` (the legacy raw-GGUF WMMA prefill
        family for ``gguf_q8_0`` and raw-layout ``gguf_q4_k``).
      - ``"t16"`` -> ``"t16"`` (P10.B4: ``gguf_q8_0_t16_v1`` rewrites the
        ``t16_gemv_decode_*`` variant to ``t16_wmma_prefill_*`` and keeps
        the same allocation name + launch signature, so the existing
        ``_launch_t16`` ABI helper is reused).
    * ``dispatch.key.quant`` ships a registered WMMA prefill family.
    * ``dispatch.key.variant`` is the rows>1 alias produced by
      ``_variant_for_rows``.
    * ``in_features`` satisfies the quant's K-block alignment constraint.
    """

    if not use_wmma or rows <= 1:
        _record_wmma_prefill_dispatch(
            dispatch, rows=rows, variant_out=None,
            reason="use_wmma_false" if not use_wmma else "rows_le_1",
        )
        return dispatch
    if dispatch.abi == "raw":
        if not _dispatch_can_use_wmma_prefill(dispatch, rows=rows, in_features=in_features):
            # The commonest decline in practice, and the one that was invisible:
            # the predicate requires a ``prefill_`` variant, and the exact
            # coltile leaf never has one.
            _record_wmma_prefill_dispatch(
                dispatch, rows=rows, variant_out=None,
                reason="raw_abi_not_eligible",
            )
            return dispatch
        variant = dispatch.key.variant
        candidate = KernelKey(
            dispatch.key.backend, dispatch.key.layer, dispatch.key.quant,
            f"wmma_{variant}",
        )
        _ensure_linear_kernel_registered(candidate)
        if not is_registered(candidate):
            _record_wmma_prefill_dispatch(
                dispatch, rows=rows, variant_out=None,
                reason="raw_wmma_kernel_unregistered",
            )
            return dispatch
        _record_wmma_prefill_dispatch(
            dispatch, rows=rows, variant_out=candidate.variant, reason="engaged",
        )
        return GGUFLinearDispatch(candidate, "wmma_raw")
    if dispatch.abi == "t16":
        if not _dispatch_can_use_t16_wmma_prefill(dispatch, rows=rows, in_features=in_features):
            _record_wmma_prefill_dispatch(
                dispatch, rows=rows, variant_out=None,
                reason="t16_abi_not_eligible",
            )
            return dispatch
        # The T16 decode variant is named ``t16_gemv_decode_<in>_<out>_out``;
        # the rewrite swaps that for ``t16_wmma_prefill_<in>_<out>_out`` while
        # keeping the ``t16`` ABI (same (x, tiles, out, rows, in_f, out_f)
        # signature, additional (tile_m, tile_n) kwargs).
        variant = dispatch.key.variant
        if not variant.startswith("t16_gemv_decode_"):
            _record_wmma_prefill_dispatch(
                dispatch, rows=rows, variant_out=None,
                reason="t16_variant_not_gemv_decode",
            )
            return dispatch
        suffix = variant[len("t16_gemv_decode_") :]
        _record_wmma_prefill_dispatch(
            dispatch, rows=rows,
            variant_out=f"t16_wmma_prefill_{suffix}", reason="engaged",
        )
        return GGUFLinearDispatch(
            KernelKey(
                dispatch.key.backend,
                dispatch.key.layer,
                dispatch.key.quant,
                f"t16_wmma_prefill_{suffix}",
            ),
            "t16",
        )
    _record_wmma_prefill_dispatch(
        dispatch, rows=rows, variant_out=None, reason=f"unsupported_abi:{dispatch.abi}",
    )
    return dispatch


def _dispatch_can_use_t16_wmma_prefill(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
) -> bool:
    """P10.B4 gate: T16 dense rows>1 only rewrites when the kernel is wired."""

    return (
        rows > 1
        and dispatch.abi == "t16"
        and dispatch.key.variant.startswith("t16_gemv_decode_")
        and dispatch.key.quant in _WMMA_PREFILL_QUANT_BLOCKS
        and _wmma_prefill_shape_supported(dispatch.key.quant, in_features)
    )


def _wmma_prefill_shape_supported(quant: str, in_features: int) -> bool:
    block = _WMMA_PREFILL_QUANT_BLOCKS.get(quant)
    return block is not None and in_features % block == 0


def _dispatch_can_use_wmma_prefill(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    in_features: int,
) -> bool:
    return (
        rows > 1
        and dispatch.abi == "raw"
        and dispatch.key.variant.startswith("prefill_")
        and _wmma_prefill_shape_supported(dispatch.key.quant, in_features)
    )


def _variant_for_rows(variant: str, *, rows: int) -> str:
    return linear_variant_for_rows(variant, rows=rows)


def _q4_pack8_wmma_dispatch(
    dispatch: GGUFLinearDispatch,
    *,
    rows: int,
    enabled: bool,
) -> GGUFLinearDispatch:
    """Select Laguna's wide dense/shared K-quant WMMA prefill leaves."""

    if not enabled or rows < 16:
        return dispatch
    if (
        dispatch.abi == "pack8"
        and dispatch.key.quant == "gguf_q4_k"
        and dispatch.key.variant
        in (
            "pack8_prefill_bf16_bf16_out",
            "pack8_exact_prefill_tile8x8_bf16_bf16_out",
        )
    ):
        key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            "pack8_wmma_prefill_bf16_bf16_out",
        )
        abi = dispatch.abi
    elif (
        dispatch.abi == "raw"
        and dispatch.key.quant == "gguf_q6_k"
        and dispatch.key.variant == "prefill_bf16_bf16_out"
    ):
        key = KernelKey(
            dispatch.key.backend,
            dispatch.key.layer,
            dispatch.key.quant,
            "wmma_prefill_bf16_bf16_out",
        )
        abi = "wmma_raw"
    else:
        return dispatch
    if not is_registered(key):
        return dispatch
    return GGUFLinearDispatch(key, abi)


def _launch_raw_k_f32_ordered(
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    session = _f32_ordered_prefill_session.get()
    if session is None:
        raise RuntimeError("raw-K F32 ordered dispatch escaped its owner session")
    fn(
        x_ptr,
        weight.allocation("raw").tensor.ptr,
        out_ptr,
        session.weight_f32_ptr,
        rows,
        in_features,
        out_features,
        stream=kwargs.get("stream", 0),
        library=session.library,
        runtime=kwargs.get("runtime"),
    )


def _launch_raw_k_f32_ordered_activation_tile_k_row(
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    session = _f32_ordered_prefill_session.get()
    if session is None or int(session.activation_bf16_ptr) <= 0:
        raise RuntimeError(
            "raw-K F32 ordered activation-tile-K-row dispatch escaped its owner session"
        )
    fn(
        x_ptr,
        weight.allocation("raw").tensor.ptr,
        out_ptr,
        session.weight_f32_ptr,
        session.activation_bf16_ptr,
        rows,
        in_features,
        out_features,
        stream=kwargs.get("stream", 0),
        library=session.library,
        runtime=kwargs.get("runtime"),
    )


def _launch_raw_k_f32_resident_activation_tile_k_row(
    fn,
    weight,
    x_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    kwargs,
) -> None:
    session = _f32_ordered_prefill_session.get()
    if session is None or int(session.activation_bf16_ptr) <= 0:
        raise RuntimeError(
            "resident Q5 activation-tile-K-row dispatch escaped its owner session"
        )
    raw_weight_ptr = int(weight.allocation("raw").tensor.ptr)
    planes = session.resident_weight_f32_planes
    assert planes is not None
    plane = planes.get(raw_weight_ptr)
    if (
        plane is None
        or int(plane.in_features) != int(in_features)
        or int(plane.out_features) != int(out_features)
    ):
        raise RuntimeError("resident Q5 dispatch has no exact raw-pointer plane")
    fn(
        x_ptr,
        plane.weight_f32_ptr,
        out_ptr,
        session.activation_bf16_ptr,
        rows,
        in_features,
        out_features,
        stream=kwargs.get("stream", 0),
        library=session.library,
        runtime=kwargs.get("runtime"),
    )


def _launch_wmma_raw(fn, weight, x_ptr, out_ptr, rows, in_features, out_features, kwargs) -> None:
    # The WMMA prefill wrapper has the same (x, qweight, out, rows, in_f, out_f)
    # raw-pointer signature as _launch_raw, but accepts (tile_m, tile_n, stream)
    # in place of (threads, stream). Strip ``threads`` if the caller set it.
    wmma_kwargs = {k: v for k, v in kwargs.items() if k != "threads"}
    fn(
        x_ptr,
        weight.allocation("raw").tensor.ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **wmma_kwargs,
    )


# Generation at which the full repair sweep below last ran. Production registers
# every family at import, so a key that is missing at dispatch time is normally
# an unregistered *optional* candidate - the Gemma 4 grouped route probes a
# variant preference list and falls through when a variant is not built - rather
# than evidence that the registry is incomplete. Re-running the sweep for each
# such probe costs ~650 registrations; a 29-layer MoE prefill probed one per
# layer, which cProfile showed as 0.70 s of host CPU. Wall time did not move:
# the prefill is GPU-bound, so this is waste removal, not a measured speedup.
# Memoizing on the registry generation keeps the repair semantics - any
# mutation, including the test-only clear/restore, re-arms the sweep - while
# making a missing key cost one dict lookup.
_REGISTRATION_SWEEP_GENERATION: int = -1


def _ensure_linear_kernel_registered(key: KernelKey) -> None:
    # Registry plan tests clear global registrations; keep GGUF runtime dispatch
    # independent of previous test/import order without overwriting tests that
    # deliberately replace one dispatch key with a fixture kernel.
    if is_registered(key):
        return
    global _REGISTRATION_SWEEP_GENERATION
    if _REGISTRATION_SWEEP_GENERATION == generation():
        return
    # The families below register with replace=True, so the sweep would overwrite
    # any entry a caller had deliberately replaced - the fixture kernels the
    # comment above promises to keep. Snapshot first and put those entries back
    # afterwards; the sweep still adds everything that was missing.
    preserved = dict(_REGISTRY_KERNELS)
    register_dense_gemv_kernels()
    register_dense_f16_gemm_kernels()
    register_gguf_k_gemv_kernels()
    register_gguf_k_t16_selected_prefill_kernels()
    register_gguf_k_mmq_prefill_kernels()
    register_gguf_q4_k_gemv_kernels()
    register_gguf_q4_k_prefill_kernels()
    register_gguf_q4_k_t16_selected_prefill_kernels()
    register_gguf_q4_k_pack8_gemv_kernels()
    register_gguf_q5_k_f32_rocblas_prefill_kernels()
    register_gguf_q5_k_qmicro_planar_gemv_kernels()
    register_gguf_q6_k_f16_rocblas_prefill_kernels()
    register_gguf_q6_k_pack8_gemv_kernels()
    register_gguf_q6_k_t16_gemv_kernels()
    register_gguf_q8_0_mmq_prefill_kernels()
    register_gguf_q8_0_pack8_gemv_kernels()
    register_gguf_q8_0_dense_wide_kernels()
    register_gguf_q8_0_prefill_kernels()
    register_gguf_q8_0_t16_gemv_kernels()
    register_gguf_q8_0_t16_small_batch_kernels()
    register_gguf_q8_0_t16_prefill_kernels()
    register_gguf_t16_selected_gemv_kernels()
    register_laguna_launch_batch_kernels()
    load_backend_kernel_package(key.backend)
    for existing_key, existing_kernel in preserved.items():
        if _REGISTRY_KERNELS.get(existing_key) is not existing_kernel:
            # register() rather than a raw dict write: it invalidates the
            # resolver memo, which is otherwise keyed on the kernel identity the
            # sweep just replaced.
            register(existing_key, existing_kernel, replace=True)
    # Registered families bump the generation, so record it after the sweep:
    # the next missing key in this generation returns at the check above.
    _REGISTRATION_SWEEP_GENERATION = generation()


_LAUNCH_RESIDUAL_ABI = {
    "dense_bf16": _launch_dense_bf16_residual,
    "pack8": _launch_pack8_residual,
    "raw": _launch_raw_residual,
    "t16": _launch_t16_residual,
}


_LAUNCH_ABI = {
    "dense_bf16": _launch_dense_bf16,
    "pack8": _launch_pack8,
    "raw": _launch_raw,
    "raw_mmq_d4x3": _launch_raw_mmq_d4x3,
    "t16_q5_raw_mmq": _launch_t16_q5_raw_mmq,
    "t16_q5_planar_dp4a": _launch_t16_q5_planar_dp4a,
    "raw_mmq_d4x3_f32": _launch_raw_mmq_d4x3_f32,
    "raw_mmq_d4x2_f32": _launch_raw_mmq_d4x2_f32,
    "raw_k_f32_ordered": _launch_raw_k_f32_ordered,
    "raw_k_f32_ordered_activation_tile_k_row": (
        _launch_raw_k_f32_ordered_activation_tile_k_row
    ),
    "raw_k_f32_resident_activation_tile_k_row": (
        _launch_raw_k_f32_resident_activation_tile_k_row
    ),
    "t16": _launch_t16,
    "t16_f16w": _launch_t16_f16w,
    "t16_q4_f16_rocblas": lambda *args: _launch_t16_f16_rocblas(
        "gguf_q4_k_t16_v1", *args
    ),
    "t16_q5_f16_rocblas": lambda *args: _launch_t16_f16_rocblas(
        "gguf_q5_k_t16_v1", *args
    ),
    "t16_q6_f16_rocblas": lambda *args: _launch_t16_f16_rocblas(
        "gguf_q6_k_t16_qmicro_planar_v1", *args
    ),
    "wmma_raw": _launch_wmma_raw,
}


__all__ = [
    "GGUF_ACTIVATION_BF16",
    "GGUF_ACTIVATION_F32",
    "GGUF_OUTPUT_BF16",
    "GGUF_OUTPUT_FP16",
    "GGUF_OUTPUT_F32",
    "PREFILL_F16_STAGING_MAX_ROWS",
    "PREFILL_F16_STAGING_VARIANT",
    "PrefillF16StagingWorkspace",
    "launch_gguf_q4_t16_sidecar_decode",
    "F32OrderedPrefillSession",
    "GGUFLinearDispatch",
    "GGUF_TRIPLE_OPERATION_EXACT",
    "GGUF_TRIPLE_OPERATION_ROWTILE4",
    "GGUF_TRIPLE_OPERATION_ROWTILE8",
    "GGUF_TRIPLE_FALLBACK_WMMA_PREFILL_DECLINED",
    "GGUF_TRIPLE_FALLBACK_UNSUPPORTED_OPERANDS",
    "GGUF_TRIPLE_FALLBACK_TRIPLE_OWNER_UNREGISTERED",
    "Q5F32ResidentPlane",
    "T16F16RocblasPrefillSession",
    "gguf_wmma_prefill_enabled",
    "launch_gguf_linear",
    "launch_gguf_linear_q8_1",
    "launch_gguf_linear_residual",
    "launch_gguf_linear_moe_tail_host_batch",
    "launch_gguf_linear_pair",
    "bulk_prefill_ffn_session",
    "launch_gguf_linear_pair_silu",
    "launch_gguf_linear_pair_concat",
    "launch_gguf_linear_raw_ptr",
    "launch_gguf_linear_triple",
    "gguf_native_batch_decode_enabled",
    "native_batch_decode_session",
    "prefill_f16_staging_enabled",
    "prefill_f16_staging_for",
    "prefill_f16_staged_group",
    "prefill_f16_staging_session",
    "prefill_f16_staging_workspace",
    "q6_integer_mmq_for",
    "long_verifier_scalar_pair_grid_session",
    "q8_t16_verifier_decode_session",
    "target_verifier_rowtile_session",
    "target_verifier_production_q4_rowtile_session",
    "TARGET_VERIFIER_PRODUCTION_Q4_ROWTILE_ENV",
    "pack8_moe_prefill_session",
    "q4_pack8_dual_wmma_silu_prefill_session",
    "q4_t16_unequal_pair_prefill_session",
    "f32_ordered_prefill_session",
    "q5_raw_mmq_target_session",
    "t16_f16_rocblas_prefill_session",
    "q8_mmq_prefill_session",
    "q8_t16_dual_wmma_prefill_session",
    "raw_k_prefill_rowbatch",
    "raw_k_prefill_rowbatch_session",
    "raw_k_prefill_variant",
    "raw_k_prefill_variant_session",
    "resolve_gguf_linear_dispatch",
    "resolve_q8_mmq_prefill_policy",
    "set_wmma_prefill_enabled",
    "wmma_prefill_session",
    "wmma_prefill_weight_filter_session",
    "wmma_prefill_dispatch_recorder",
]
