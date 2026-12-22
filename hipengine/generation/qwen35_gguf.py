"""Qwen3.5 GGUF generation path."""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import dataclasses
import os
import socket
import sys
import threading
import time
import uuid
import weakref
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from functools import partial, wraps
from pathlib import Path
from typing import Any, ClassVar, Iterator, Mapping, Sequence

import numpy as np

from hipengine.benchmark.provenance import collect_model_identity, detect_device_name
from hipengine.speculative.candidate_budget import resolve_explicit_candidate_budget_env
from hipengine.speculative.delegation import StagedAdapterDelegation
import hipengine.generation.qwen35_gguf_mtp2 as _qwen35_gguf_mtp2_module
from hipengine.core.dtype import DType
from hipengine.core.hip import HipError
from hipengine.core.memory import free, malloc, memory_stats
from hipengine.dispatch import (
    RequestState,
    SlotMove,
    WorkItem,
    WorkKind,
    plan_physical_batch_groups,
)
from hipengine.dispatch.d2_resolver import d2_partition
from hipengine.generation.batch_scheduler import (
    CompletedRequest,
    GeneratedToken,
    GeneratedTokenEvent,
    ResidentBatchScheduler,
)
from hipengine.generation.gguf_native_batch_diagnostic import (
    GGUFNativeBatchRun as _GGUFNativeBatchRun,
    generate_native_greedy_batch,
)
from hipengine.generation.packed_decode_ownership import (
    flush_packed_decode_owners,
    flush_packed_decode_owners_if_chunk_changed,
)
from hipengine.generation.prefix_cohort import (
    MIN_COHORT_PREFIX_TOKENS,
    cohort_prefix_target,
    longest_common_prefix,
)

# A short-prefix cohort clones the representative's recurrent/conv state into
# each peer.  Keep the clone cost below a conservative one MiB per avoided
# prefill token; otherwise the packed full-prompt route is cheaper.  Page-
# aligned prefixes share KV pages and skip this short-prefix estimate.
_COHORT_CLONE_BYTES_PER_REUSED_TOKEN = 1 << 20
from hipengine.generation.constraints import token_sequence_state_for_tokens
from hipengine.generation.deadline import (
    GenerationCancelled,
    GenerationDeadlineExceeded,
    raise_if_generation_deadline_expired,
    raise_if_generation_stop_requested,
)
from hipengine.speculative.weight_uploads import WeightUploadCache
from hipengine.generation.engine_loop import (
    ExecutionFailure,
    GenerationAdmissionRejected,
)
from hipengine.generation.finish import finish_details_with_sampling_state
from hipengine.generation.registry import (
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    PromptInput,
    TokenLogprob,
    register_text_generator,
)
from hipengine.generation.sampling import (
    RowSamplingState,
    SamplingMode,
    plan_sampler,
    row_seed_for_index,
    select_token,
    supports_native_gpu_sampling,
    thinking_budget_state_from_params,
)
from hipengine.loading.gguf import GGUFModelInfo, GGUFReader
from hipengine.loading.qwen35_gguf import (
    FULL_ATTENTION,
    Qwen35GGUFConfig,
    qwen35_gguf_config_from_metadata,
)
from hipengine.loading.qwen35_gguf_nextn import required_qwen35_gguf_nextn_tensor_names
from hipengine.models.kv_capabilities import (
    KVCapabilityKey,
    KVCapabilityResolution,
    ModelArtifactIdentity,
    model_artifact_identity,
    resolve_kv_capability,
)
from hipengine.kvcache.pool import DeviceKVContiguityError
from hipengine.kvcache import (
    FixedPagedKVPolicy,
    RadixCache,
    resolve_kv_policy,
    resolve_prefix_cache_mode,
)
from hipengine.kernels.backends import (
    backend_package_capability,
    hip_target_arch_environment,
    hip_target_arch_for_backend,
    resolve_backend,
)
from hipengine.kernels.policy import GGUFModelGeometry
from hipengine.quant.gguf import dequantize_gguf_data
from hipengine.speculative.accounting import (
    record_provider_readiness,
    record_speculative_plan,
    speculative_output_accounting,
)
from hipengine.runtime.prefill import PrefillConfig, resolve_prefill_config_for_sequence
from hipengine.runtime.memory_admission import MemoryAdmissionRefused
from hipengine.runtime.qwen35_gguf_graph_lifetime import graph_lifetime_of
from hipengine.runtime.qwen35_gguf_planning import estimate_qwen35_gguf_kv_capacity
from hipengine.runtime.qwen35_gguf_runner import (
    PACKED_AR_PREFILL_CONTEXT_LIMIT,
    Qwen35GGUFFullStackRunner,
    Qwen35GGUFResidentSession,
    _GGUF_PACKED_WORKSPACE_LEASE_KEY,
    _GGUFResumablePrefillState,
    _PACKED_VERIFY_DEFAULT_SLOT_CAPACITY,
    _gguf_device_kv_contiguous_base_row,
    _gguf_gapped_slot_local_fast_route_available,
    _gguf_int8_bf16_full_attention_layer_indices,
    _gguf_packed_layer_outer_enabled,
    _admitted_no_mirror_int8_capability,
    _rope_tables as _gguf_rope_tables,
    packed_verify_workspace_lease_pages,
)
from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

_LOGGER = logging.getLogger(__name__)


def _new_gguf_timing_batch_id(kind: str) -> str:
    return f"gguf-{str(kind)}-{uuid.uuid4().hex}"


_RESUMABLE_PREFILL_DONE = object()
"""Row marker: the resumable prefill produced its first token already."""


def _gguf_resumable_layer_count(session: Any) -> int:
    """Model layer count for scheduling a resumable prefill's layer budget."""

    config = getattr(
        getattr(getattr(session, "runner", None), "weights", None),
        "config",
        None,
    )
    layer_types = getattr(config, "layer_types", None)
    return 0 if layer_types is None else len(layer_types)


def packed_workspace_owner_inventory(
    sessions: Sequence[Any],
) -> tuple[int, int]:
    """Return (unique owner bytes, contributing session count).

    Resident slot views share one physical packed workspace through the batch
    owner: every view's ``packed_workspace_nbytes()`` reports the same buffers,
    so summing per session inflates the total by the view count (F6 in the
    server/direct parity roadmap: two views of one 1,024-byte allocation
    summed to 2,048). This helper deduplicates by buffer pointer across every
    session first, then sums. Growth owners (``full_attn_split_growth_buffers``)
    are included by the per-session helper.
    """

    unique: dict[int, int] = {}
    contributing = 0
    for session in sessions:
        size = getattr(session, "packed_workspace_nbytes", None)
        if not callable(size):
            continue
        contributing += 1
        for workspace in (
            getattr(session, "_packed_ar_attention_workspace", None),
            getattr(session, "_packed_verify_scratch", None),
            getattr(session, "_packed_verify_state", None),
        ):
            if workspace is None:
                continue
            for buffer in (
                *workspace.buffers,
                *(
                    getattr(workspace, "full_attn_split_growth_buffers", ())
                    if workspace is getattr(session, "_packed_verify_scratch", None)
                    else ()
                ),
            ):
                if buffer is None or int(buffer.ptr) == 0:
                    continue
                unique[int(buffer.ptr)] = int(buffer.nbytes)
    return sum(unique.values()), contributing


def prefill_transient_owner_inventory(sessions: Sequence[Any]) -> dict[str, Any]:
    """Owner-deduplicated prefill transient state for observability.

    Distinct accounting domains (F3/F4 in the server/direct parity roadmap):
    the per-layer/shared BF16 oracle owners, the bulk-prefill hidden/scratch
    owner, and the *actual* executor's last packed route - reported separately
    from the legacy INT8 lifetime plan mode, which the packed executor can
    override at the point of use (per-layer oracle keying) without the plan
    knowing.
    """

    oracle_buffers: dict[int, int] = {}
    hidden_buffers: dict[int, int] = {}
    oracle_owner_counts: list[int] = []
    oracle_capacity_positions: list[int] = []
    lifetime_modes: list[str] = []
    executor_routes: list[str] = []
    executor_modes: list[str] = []
    per_layer_flags: list[bool] = []
    kv_attention_sources: list[str | None] = []
    for session in sessions:
        # The session's own KV layout, read here because it gates whether the
        # resumable executor is even attempted (qwen35_gguf.py:8084). The last
        # execution manifest cannot answer this: by scrape time it is a decode
        # manifest, whose builder does not populate kv_attention_source.
        # ``kv_attention_source`` is a live-session property that raises for a
        # closed or partially constructed session; a telemetry scrape must
        # report that honestly as unknown rather than propagate the error.
        try:
            kv_attention_sources.append(session.kv_attention_source)
        except (RuntimeError, AttributeError):
            kv_attention_sources.append(None)
        oracle_buffers_by_session = getattr(
            session, "_int8_prefill_oracle_buffers", None
        )
        if isinstance(oracle_buffers_by_session, dict):
            oracle_owner_counts.append(len(oracle_buffers_by_session))
            for pair in oracle_buffers_by_session.values():
                try:
                    key_cache, value_cache = pair
                except (TypeError, ValueError):
                    continue
                for buffer in (key_cache, value_cache):
                    if buffer is not None and int(getattr(buffer, "ptr", 0)):
                        oracle_buffers[int(buffer.ptr)] = int(buffer.nbytes)
            capacity = getattr(session, "_int8_prefill_oracle_capacity_positions", None)
            if callable(capacity):
                try:
                    oracle_capacity_positions.append(int(capacity()))
                except (RuntimeError, AttributeError, ValueError):
                    pass
        plan = getattr(session, "_int8_prefill_lifetime_plan", None)
        lifetime_modes.append(str(getattr(plan, "mode", None)))
        last_plan = getattr(session, "last_packed_prefill_plan", None)
        executor_routes.append(
            str(last_plan.get("route")) if isinstance(last_plan, dict) else None
        )
        # The layer-outer executor records its distinction in executor_mode;
        # route alone cannot distinguish it from the chunk-outer fallback
        # (reviewer finding 4, 2026-09-10).
        executor_modes.append(
            str(last_plan.get("executor_mode")) if isinstance(last_plan, dict) else None
        )
        per_layer_flags.append(
            bool(getattr(session, "_int8_prefill_oracle_per_layer", False))
        )
        for buffer in (
            getattr(session, "_prefill_hidden_a", None),
            getattr(session, "_prefill_hidden_b", None),
            getattr(session, "_prefill_token_buf", None),
        ):
            if buffer is not None and int(getattr(buffer, "ptr", 0)):
                hidden_buffers[int(buffer.ptr)] = int(buffer.nbytes)
        bulk_scratch = getattr(session, "_bulk_prefill_scratch", None)
        if bulk_scratch is not None:
            for buffer in getattr(bulk_scratch, "buffers", ()):
                if buffer is not None and int(getattr(buffer, "ptr", 0)):
                    hidden_buffers[int(buffer.ptr)] = int(buffer.nbytes)
        # P6b: a suspended resumable prefill holds a dedicated copy of its live
        # hidden planes and linear state so interleaved packed decode cannot
        # overwrite it. That owner is real resident memory and must be counted
        # alongside the other prefill transients.
        suspended = getattr(session, "_resumable_prefill_scratch", None)
        if suspended is not None:
            for buffer in getattr(suspended, "buffers", ()):
                if buffer is not None and int(getattr(buffer, "ptr", 0)):
                    hidden_buffers[int(buffer.ptr)] = int(buffer.nbytes)
    return {
        "oracle_owner_bytes": sum(oracle_buffers.values()),
        "oracle_owner_counts": oracle_owner_counts,
        "oracle_owner_count_total": sum(oracle_owner_counts),
        "oracle_observed_peak_bytes": max(
            (
                int(getattr(session, "_int8_prefill_oracle_observed_peak_bytes", 0))
                for session in sessions
            ),
            default=0,
        ),
        "oracle_observed_peak_owners": max(
            (
                int(getattr(session, "_int8_prefill_oracle_observed_peak_owners", 0))
                for session in sessions
            ),
            default=0,
        ),
        "oracle_capacity_positions": oracle_capacity_positions,
        "hidden_and_bulk_owner_bytes": sum(hidden_buffers.values()),
        "int8_prefill_lifetime_plan_modes": lifetime_modes,
        "last_packed_executor_routes": executor_routes,
        "last_packed_executor_modes": executor_modes,
        "kv_attention_sources": kv_attention_sources,
        "oracle_per_layer_flags": per_layer_flags,
        "note": (
            "oracle_owner_bytes is the live per-layer/shared BF16 oracle pair"
            " total (unique buffers); oracle_capacity_positions is per-session"
            " pool-backed sizing, not prompt length; lifetime_plan_modes is the"
            " legacy plan while last_packed_executor_routes + oracle_per_layer"
            " report what actually ran"
        ),
    }


def _encode_prompt_timed(
    tokenizer: Any,
    prompt: PromptInput,
) -> tuple[list[int], float]:
    if not isinstance(prompt, str):
        return [int(token) for token in prompt], max(
            0.0,
            float(getattr(prompt, "tokenize_ms", 0.0)),
        )
    tokenize_started = time.perf_counter()
    token_ids = [int(token) for token in tokenizer.encode(prompt)]
    return token_ids, _timing_ms_since(tokenize_started)


def _encode_prompt(tokenizer: Any, prompt: PromptInput) -> list[int]:
    return _encode_prompt_timed(tokenizer, prompt)[0]


_LLAMA_COMPAT_MTP_ENV = {
    "HIPENGINE_GGUF_DECODE_REPACK": "1",
    "HIPENGINE_GGUF_Q4K_SELECTED_DUAL_DP4A": "1",
    "HIPENGINE_GGUF_T16_SELECTED_DP4A": "1",
    "HIPENGINE_GGUF_RAW_SELECTED_DP4A": "1",
    "HIPENGINE_GGUF_SELECTED_X8_REPACK": "q6",
    "HIPENGINE_RESIDENT_MTP_DRAFT_Q6_TOP1_DP4A": "1",
    "HIPENGINE_GGUF_Q6_TOP1_STAGE1_SHAPE": "x8",
    "HIPENGINE_RESIDENT_MTP_DRAFT_ROUTER_ROW_PARALLEL": "1",
}
_GGUF_MTP_CONTEXT_REPLAY_MIN_PROMPT_TOKENS = 4
# Independent bounded policies: verifier tuning must not change prompt admission.
_MTP_SERVING_PREFILL_MAX_SLOTS = 4
_MTP_SERVING_VERIFY_MAX_SLOTS = 4
# Warmup exercises paired prefill/verify batches, not serving admission.
_MTP_WARMUP_BATCH_MAX_SLOTS = 4
_GGUF_AR_NATIVE_MAX_SLOTS = 8
# Resident request concurrency for the dense GGUF route when the caller does
# not set --max-active-requests. This is scheduler admission, not a KV-memory
# multiplier: the shared pool grows against its independent device budget.
# Pass --max-active-requests to change how many requests may be in flight.
_GGUF_RESIDENT_MODEL_LOOP_DEFAULT_CAPACITY = 4
# The raw recurrent-output Q5 sidecar is read only by the eight-request MTP
# verify owner (R24/R32 rows); narrower servers keep the exact T16 route and
# never touch it, so it is not loaded for them.
_GGUF_C8_Q5_RAW_SIDECAR_MIN_REQUESTS = 8


def _capacity_prefill_rows_resolver(runner):
    """Use the session's resolved chunk policy for each candidate context."""
    from hipengine.runtime.qwen35_gguf_runner import _gguf_prefill_chunk_sizes_for

    total_memory_bytes = 0
    runtime = getattr(runner, "runtime", None)
    if runtime is not None:
        try:
            _free_bytes, total_memory_bytes = runtime.mem_get_info()
        except Exception:
            total_memory_bytes = 0
    geometry_chunks = _gguf_prefill_chunk_sizes_for(runner.backend, runner.weights)
    probe = object.__new__(Qwen35GGUFResidentSession)
    probe.__dict__.update(runner=runner, prefill_chunk_size=0)

    def rows(max_positions: int) -> int:
        probe.prefill_config, _tuning = resolve_prefill_config_for_sequence(
            PrefillConfig(),
            max_sequence_length=int(max_positions),
            total_memory_bytes=int(total_memory_bytes),
            target_arch=getattr(runner, "target_arch", None),
            backend=runner.backend,
            geometry_chunk_sizes=geometry_chunks,
        )
        return int(probe._prefill_scratch_rows(int(max_positions)))

    return rows


def _dms_exact_budget_retained_rows(tokens: int, *, window: int, ratio: int) -> int:
    """Rows per head an exact-budget DMS store keeps for ``tokens`` positions.

    The newest ``window`` + 1 positions stay; older ones keep one in ``ratio``
    (``build_dms_exact_budget_eviction``).
    """

    tokens = max(0, int(tokens))
    eligible = max(0, tokens - int(window) - 1)
    return tokens - eligible + -(-eligible // max(1, int(ratio)))


def _gguf_serving_width_dense_flag_overrides(capacity_bound: int | None) -> dict[str, bool]:
    if capacity_bound is None or int(capacity_bound) >= _GGUF_C8_Q5_RAW_SIDECAR_MIN_REQUESTS:
        return {}
    return {"dense_q5_raw_mmq_ssm_out": False, "dense_q5_qmicro_planar_ssm_out": False}

# A retained prefix snapshot holds one full hybrid Conv/GDN state clone (~64 MiB
# for a 35B-A3B checkpoint) plus its KV pages. Retained boundaries are the
# cross-request working set: a conversation's next turn can only match a boundary
# that survived every intervening request's captures. The default count budget is
# max(1, capacity), limiting both state clones and pinned KV residency. A wider
# working set is explicitly selectable. The state-byte budget may further limit
# its entry count; it does not include the retained KV pages.
_PREFIX_RETAINED_STATE_BYTES_LIMIT = 1 << 30
# DMS extension snapshots also own cold dense prompt KV, predictor planes and
# trunk hidden rows. Give that host working set a separate, bounded budget;
# allocations remain lazy and the existing explicit byte limit overrides both.
_DMS_PREFIX_RETAINED_STATE_BYTES_LIMIT = 4 << 30
_PREFIX_RETAINED_SNAPSHOTS_WIDE = 16
_GGUF_PREFIX_RETAINED_SNAPSHOTS_ENV = "HIPENGINE_GGUF_PREFIX_RETAINED_SNAPSHOTS"
_GGUF_PREFIX_RETAINED_STATE_BYTES_ENV = "HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES"


def _gguf_prefix_retained_snapshot_limit(capacity: int) -> int:
    """Retained-snapshot count budget: pre-fix effective default, opt-in wider."""

    default = max(1, int(capacity))
    return _gguf_auto_context_int_env(
        _GGUF_PREFIX_RETAINED_SNAPSHOTS_ENV, default, minimum=default
    )


def _gguf_prefix_retained_state_bytes_limit(*, dms: bool = False) -> int:
    """Retention ceiling; DMS includes cold host prompt planes and recurrence."""

    return _gguf_auto_context_int_env(
        _GGUF_PREFIX_RETAINED_STATE_BYTES_ENV,
        _DMS_PREFIX_RETAINED_STATE_BYTES_LIMIT if dms else _PREFIX_RETAINED_STATE_BYTES_LIMIT,
        minimum=1 << 20,
    )


_GGUF_PREFIX_GAPPED_SUFFIX_MAX_ENV = "HIPENGINE_GGUF_PREFIX_GAPPED_SUFFIX_MAX"
_GGUF_PREFIX_GAPPED_SUFFIX_MAX_DEFAULT = 512


def _gguf_prefix_gapped_suffix_max_tokens() -> int:
    """Largest suffix worth prefilling through a gapped hit on the slow route.

    Placement decides the route. A contiguous shared allocation keeps the
    slot-local prefill; a gapped one used to drop to the packed paged route,
    which was far slower per token and got worse as context grows (measured
    on Qwen3.5-0.8B against the full prefill the hit replaces: 2048+768 cost
    1.07x the miss, 4096+768 1.22x, while 2048+512 cost 0.63x and 4096+512
    0.87x). Past that the cheaper answer was to decline the hit and let the
    request take the fast private prefill.

    The gapped gather route changed the cost side: a gapped BF16 slot whose
    head-major KV buffers are admitted gathers into the same dense buffers
    the contiguous route uses and pays the same AOTriton attention cost, so
    the guard no longer applies to it (any suffix length wins). The budget
    below only binds when that fast gapped route is unavailable for the
    lease's backend/config: the gather kill-switch or a backend without the
    registered head-major copy. Allocation checks the common memory budget and
    retains the native paged fallback if the gather pair does not fit.

    A contiguous hit is never subject to this: it uses the same route the miss
    would have used, so it wins at any suffix length.
    """

    return _gguf_auto_context_int_env(
        _GGUF_PREFIX_GAPPED_SUFFIX_MAX_ENV,
        _GGUF_PREFIX_GAPPED_SUFFIX_MAX_DEFAULT,
        minimum=0,
    )


def _gguf_prefix_gapped_fast_route_available(lease: Any, context_tokens: int) -> bool:
    """Whether a gapped hit on this lease gathers onto the fast slot-local route."""

    session = getattr(lease, "session", None)
    runner = getattr(session, "runner", None)
    if runner is None:
        return False
    if not _gguf_gapped_slot_local_fast_route_available(
        backend=str(getattr(runner, "backend", "")),
        context_tokens=int(context_tokens),
        kv_width=int(getattr(runner, "kv_width", 0)),
    ):
        return False
    from hipengine.runtime.qwen35_gguf_runner import (
        _gguf_gapped_head_major_capacity,
        _gguf_head_major_pair_fits_memory,
    )

    scratch = getattr(session, "_bulk_prefill_scratch", None)
    if (
        getattr(scratch, "head_major_key_cache", None) is not None
        and getattr(scratch, "head_major_value_cache", None) is not None
        and int(getattr(scratch, "head_major_kv_capacity", 0)) >= int(context_tokens)
    ):
        return True
    capacity = _gguf_gapped_head_major_capacity(
        context_tokens=int(context_tokens), kv_width=int(runner.kv_width),
    )
    cached = getattr(session, "_gapped_head_major_cache", None)
    if cached is not None and int(cached[0]) >= capacity:
        return True
    return _gguf_head_major_pair_fits_memory(
        runtime=getattr(session, "runtime", None),
        nbytes=capacity * int(runner.kv_width) * 4,
    )


def _gguf_prefix_batched_suffix_chunk_eligible(chunk: tuple[int, ...]) -> bool:
    """Batch a reused suffix only when it is at least two rows wide.

    A one-row prefill does not take the bulk schedule: MoE has no rows==1 bulk
    path at all (``_run_post_attention_moe_rows`` refuses it) and the dense
    projections fall to their registered GEMV decode variants. Running a single
    suffix token through the batched route would therefore give a hit whose
    arithmetic differs from the wider chunk the same token sits in on a miss,
    for no speedup worth having - one token costs one step either way. The
    serial route handles it, which is also what this shape did before the
    batched route existed.
    """

    return len(chunk) >= 2


def _gguf_whole_prompt_segments(
    session: Any, tokens: tuple[int, ...]
) -> tuple[tuple[int, ...], ...]:
    """Cut a whole-prompt prefill to the backend's row cap for this geometry.

    Logprobs, structured-output and sampled requests prefill the uncached prompt
    at once. Geometries without a cap keep the single call.
    """

    runner = getattr(session, "runner", None)
    backend = getattr(runner, "backend", None)
    geometry = getattr(getattr(runner, "weights", None), "geometry", None)
    if not isinstance(backend, str) or geometry is None:
        return (tokens,)
    caps = backend_package_capability(
        backend, "GGUF_WHOLE_PROMPT_PREFILL_MAX_ROWS", {}
    )
    width = int(caps.get(geometry, 0)) or max(1, len(tokens))
    starts = list(range(0, len(tokens), width)) or [0]
    if len(starts) > 1 and len(tokens) - starts[-1] == 1:
        starts[-1] -= 1  # packed prefill needs two rows
    return tuple(
        tokens[at:end] for at, end in zip(starts, [*starts[1:], len(tokens)])
    )


def _gguf_prefix_suffix_segments(
    session_position: int,
    prompt_length: int,
    chunk: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Split one reused-suffix chunk at the deepest prompt-aligned boundary.

    A boundary snapshot is only capturable while the session sits exactly on
    it, so a batched suffix prefill that would cross the deepest 256-aligned
    prompt boundary in one call runs as two batched segments with the capture
    in between.
    """

    boundary = (int(prompt_length) // 256) * 256
    start = int(session_position)
    end = start + len(chunk)
    if start < boundary < end:
        cut = boundary - start
        # A one-row segment would leave the bulk prefill schedule (see the
        # single-token-suffix decline in the admission path), so a split that
        # would strand a single token is not worth the mid-prefill snapshot.
        if cut >= 1 and len(chunk) - cut >= 2:
            return (chunk[:cut], chunk[cut:])
    return (chunk,)
# The standard non-resident path implements widths 1..8. Resident owners use
# their backend's declared set; process environment cannot replace it.
_GGUF_AR_PHYSICAL_BUCKET_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)
_GGUF_AR_DEFAULT_PHYSICAL_WIDTHS = _GGUF_AR_PHYSICAL_BUCKET_WIDTHS


def _gguf_ar_physical_widths(
    backend: str | None = None,
    *,
    use_capability: bool = False,
) -> tuple[int, ...]:
    """Resolve the active shared-slot AR physical width set.

    Resident owners use the registered backend capability; other callers use
    the standard non-resident set. The declaration must be a sorted, strictly
    increasing subset of ``_GGUF_AR_PHYSICAL_BUCKET_WIDTHS`` starting at c1.
    """
    if use_capability and backend is not None:
        widths = tuple(
            int(width)
            for width in backend_package_capability(
                backend, "GGUF_SHARED_SLOT_AR_PHYSICAL_WIDTHS", (1,)
            )
        )
    else:
        widths = _GGUF_AR_DEFAULT_PHYSICAL_WIDTHS
    if (
        not widths
        or widths[0] != 1
        or tuple(sorted(set(widths))) != widths
        or any(width not in _GGUF_AR_PHYSICAL_BUCKET_WIDTHS for width in widths)
    ):
        raise RuntimeError(
            "GGUF shared-slot physical widths must be sorted registered AR widths starting at c1"
        )
    return widths
_GGUFSessionPoolKey = tuple[
    str,
    bool | None,
    bool | None,
    int | None,
    int,
    tuple[str, str, str, str],
]
_GGUF_AR_D2_COST_ARTIFACT_ENV = "HIPENGINE_GGUF_AR_D2_COST_ARTIFACT"
_GGUF_INT8_KV_DIAGNOSTIC_OVERRIDE_ENVS = (
    "HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED",
    "HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG",
)
_GGUF_DECODE_GRAPH_ENV = "HIPENGINE_GGUF_DECODE_GRAPH"
_GGUF_MTP_SERVER_VERIFY_MODE_ENV = "HIPENGINE_GGUF_MTP_VERIFY_MODE"
# Provider prefix checkpoints: one entry per captured prefix, each holding a
# copy of that prefix's provider KV and recurrent state. Bounded capture keeps
# MTP usable after a target radix hit; zero remains the memory/bisection rollback.
_GGUF_MTP2_PREFIX_CHECKPOINT_ENTRIES_ENV = "HIPENGINE_MTP2_PREFIX_CHECKPOINT_ENTRIES"
# The prefix cache's block granularity. The trie stores whole blocks and the
# snapshot path already keys on this same multiple, so the capture boundary is
# the last full block rather than the prompt's end.
_GGUF_PREFIX_CACHE_BLOCK_TOKENS = 256
_GGUF_MTP_SERVER_DEFAULT_VERIFY_MODE = "native"
_GGUF_MTP_SERVER_DEFAULT_CANDIDATE_BUDGET = 3

# Automatic resident context sizing.
#
# When the caller does not pin a context, the resident GGUF session prices the
# footprint against free HIP memory after weights load and takes the largest
# block-aligned context that fits with a safety reserve. Set
# HIPENGINE_GGUF_AUTO_CONTEXT=0 to keep the historical fixed default instead.
_GGUF_AUTO_CONTEXT_ENV = "HIPENGINE_GGUF_AUTO_CONTEXT"
_GGUF_AUTO_CONTEXT_RESERVE_MIB_ENV = "HIPENGINE_GGUF_KV_CAPACITY_RESERVE_MIB"
_GGUF_AUTO_CONTEXT_TRANSIENT_KIB_ENV = "HIPENGINE_GGUF_KV_TRANSIENT_KIB_PER_TOKEN"
_GGUF_AUTO_CONTEXT_TRANSIENT_FIXED_MIB_ENV = "HIPENGINE_GGUF_KV_TRANSIENT_FIXED_MIB"
_GGUF_AUTO_CONTEXT_ATTEMPTS_ENV = "HIPENGINE_GGUF_AUTO_CONTEXT_ATTEMPTS"
_GGUF_AUTO_CONTEXT_BLOCK_SIZE = 256
_GGUF_AUTO_CONTEXT_MAX_ATTEMPTS = 4
_GGUF_AUTO_CONTEXT_FALLBACK_NUMERATOR = 3
_GGUF_AUTO_CONTEXT_FALLBACK_DENOMINATOR = 4

# The reserve covers device memory the capacity model does not price: HIP
# context growth, JIT-compiled kernel modules, graph captures and allocator
# granularity that materialize after the free-memory reading.
#
# The earlier 3 GiB default was calibrated against "tracked allocations" on the
# W7900, which leave out the VMM-committed KV pool, and it compensated for a
# model that priced neither the prefill scratch nor the MTP draft. With those
# terms priced from their allocators, a 97%-of-context prompt on the 24 GB RX
# 7900 XTX (27B Q4_K_M, BF16/INT8 KV, MTP on/off, 2026-10-20) bottomed out
# 0.2-1.0 GiB above a 256 MiB reserve, so 768 MiB keeps margin for decode-time
# captures and concurrency without giving away a quarter of a 24 GB card.
_GGUF_AUTO_CONTEXT_RESERVE_MIB_DEFAULT = 768


# Untracked session-construction memory (small buffers, allocator padding)
# measured at 30-80 MiB on the 24 GB RX 7900 XTX between the capacity estimate
# and KV pool creation; this share of the reserve is already spent when the
# pool sizes its budget.
_GGUF_PRE_POOL_UNTRACKED_BYTES = 256 * 1024**2
# Smallest context automatic serving capacity keeps before trading
# concurrency for it (see ``automatic_serving_capacity``).
_GGUF_AUTO_CAPACITY_MIN_CONTEXT_TOKENS = 32_768


def _gguf_auto_context_enabled() -> bool:
    return os.environ.get(_GGUF_AUTO_CONTEXT_ENV, "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _gguf_auto_context_int_env(name: str, default: int, *, minimum: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return int(default)
    try:
        return max(int(minimum), int(raw))
    except ValueError:
        return int(default)


def _gguf_auto_context_attempts() -> int:
    return _gguf_auto_context_int_env(
        _GGUF_AUTO_CONTEXT_ATTEMPTS_ENV,
        _GGUF_AUTO_CONTEXT_MAX_ATTEMPTS,
        minimum=1,
    )


def _gguf_auto_context_reserve_bytes() -> int:
    return _gguf_auto_context_int_env(
        _GGUF_AUTO_CONTEXT_RESERVE_MIB_ENV,
        _GGUF_AUTO_CONTEXT_RESERVE_MIB_DEFAULT,
        minimum=0,
    ) * 1024**2


def _gguf_auto_context_transient_bytes_per_token() -> int:
    return _gguf_auto_context_int_env(
        _GGUF_AUTO_CONTEXT_TRANSIENT_KIB_ENV,
        74,
        minimum=0,
    ) * 1024


def _gguf_auto_context_transient_fixed_bytes() -> int:
    return _gguf_auto_context_int_env(
        _GGUF_AUTO_CONTEXT_TRANSIENT_FIXED_MIB_ENV,
        1024,
        minimum=0,
    ) * 1024**2


def _gguf_allocation_failure(exc: BaseException) -> bool:
    """Return whether an exception is a device-allocation failure.

    HIP reports out-of-memory as ``HipError``; the host-side and pool paths
    raise ``MemoryError``. Both mean the same thing to the auto-context
    fallback, and neither should be swallowed for any other failure.
    """

    if isinstance(exc, MemoryError):
        return True
    message = str(exc).lower()
    return "out of memory" in message or "oom" in message

_GGUF_PUBLIC_USE_GEMV_DECODE = True
from hipengine.runtime.gguf_linear import (
    mtp_serving_target_use_wmma_prefill as _mtp_serving_target_use_wmma_prefill,
    prefill_f16_staging_for as _prefill_f16_staging_for_profile,
    q6_integer_mmq_for as _q6_integer_mmq_for_profile,
    wide_f16_activation_for as _wide_f16_activation_for_profile,
)


def _prefill_f16_staging_for(generator: object) -> bool:
    """Profile-scoped B2 prefill activation staging for one generator."""

    if not getattr(generator, "allow_prefill_f16_staging", True):
        return False
    return _prefill_f16_staging_for_profile(
        getattr(generator, "execution_profile", None),
        profile_fell_back_to_strict=bool(
            getattr(generator, "execution_profile_fell_back_to_strict", True)
        ),
    )


def _wide_f16_activation_for(generator: object) -> bool:
    """Profile-scoped wide-row Q8_0 dense prefill activation hoist."""

    return _wide_f16_activation_for_profile(
        getattr(generator, "execution_profile", None),
        profile_fell_back_to_strict=bool(
            getattr(generator, "execution_profile_fell_back_to_strict", True)
        ),
    )


def _q6_integer_mmq_for(generator: object) -> bool:
    """Profile-scoped B5 integer-MMQ resolution for one generator."""

    return _q6_integer_mmq_for_profile(
        getattr(generator, "execution_profile", None),
        profile_fell_back_to_strict=bool(
            getattr(generator, "execution_profile_fell_back_to_strict", True)
        ),
    )


def _mtp_serving_target_wmma_for(generator: object) -> bool:
    """Profile-scoped B1 transfer resolution for one generator."""

    return _mtp_serving_target_use_wmma_prefill(
        getattr(generator, "execution_profile", None),
        profile_fell_back_to_strict=bool(
            getattr(generator, "execution_profile_fell_back_to_strict", True)
        ),
    )

# Resolve the resident prefill diagnostic at session acquisition, before pool
# lookup, so a changed choice cannot reuse a session with the other route.
# Unset keeps the shipping WMMA route; an explicit malformed value raises.
_GGUF_DIAGNOSTIC_WMMA_PREFILL_ENV = "HIPENGINE_GGUF_DIAGNOSTIC_WMMA_PREFILL"
_WMMA_PREFILL_FALSY = frozenset({"0", "false", "no", "off"})
_WMMA_PREFILL_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _resident_session_wmma_prefill_default() -> bool:
    """Return the prefill route for the resident AR / MTP-target sessions, default shipped True.

    Raises on an unrecognised value rather than falling back: a typo silently reading as "route
    unchanged" is how a route A/B becomes a null result with no clue why (measured the hard way on
    2026-08-30 with HIPENGINE_GGUF_Q4K_ROWTILE, whose value the server session overrode).
    """
    value = os.environ.get(_GGUF_DIAGNOSTIC_WMMA_PREFILL_ENV)
    if value is None:
        return True
    raw = value.strip().lower()
    if raw in _WMMA_PREFILL_TRUTHY:
        return True
    if raw in _WMMA_PREFILL_FALSY:
        return False
    raise ValueError(
        f"invalid {_GGUF_DIAGNOSTIC_WMMA_PREFILL_ENV}={raw!r}; expected a boolean in "
        f"{sorted(_WMMA_PREFILL_TRUTHY)} or {sorted(_WMMA_PREFILL_FALSY)}"
    )


def _target_arch_scoped(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with hip_target_arch_environment(self.target_arch):
            return method(self, *args, **kwargs)

    return wrapper


def _target_arch_scoped_stream(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with hip_target_arch_environment(self.target_arch):
            yield from method(self, *args, **kwargs)

    return wrapper


_GGUF_AR_D2_COST_CACHE: dict[tuple[object, ...], object] = {}


def _gguf_ar_resolve_cost_table(
    backend: str,
    *,
    target_arch: str,
    model_path: str | Path,
    quant: str,
    kv_dtype: str,
    physical_widths: Sequence[int],
) -> object | None:
    """Resolve an explicitly configured clean, exact-identity D2 cost map.

    D2 remains opt-in until the actual server passes the c1-c32 route,
    goodput/TTFT/ITL, dynamic lifecycle, memory, and final-drain gate. An absent
    setting returns ``None`` so the production owner uses the ceiling planner;
    an explicit invalid artifact raises.
    """

    raw_path = os.environ.get(_GGUF_AR_D2_COST_ARTIFACT_ENV, "").strip()
    if not raw_path:
        return None
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"D2 cost artifact does not exist: {path}")
    stat = path.stat()
    fingerprint = collect_model_identity(model_path)["fingerprint"]
    if not isinstance(fingerprint, Mapping) or fingerprint.get("exists") is not True:
        raise ValueError("D2 cost resolution requires a readable model fingerprint")
    device_name = detect_device_name()
    if not device_name:
        raise ValueError("D2 cost resolution requires the current HIP device identity")
    expected = {
        "backend": str(backend),
        "target_arch": str(target_arch),
        "host_name": socket.gethostname(),
        "device_name": device_name,
        "model_fingerprint": str(fingerprint["value"]),
        "quant": str(quant),
        "kv_dtype": str(kv_dtype),
        "execution_profile": "strict",
        "graph_mode": "captured_replay",
        "physical_widths": [int(width) for width in physical_widths],
    }
    cache_key = (
        str(path),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        tuple(
            (key, tuple(value) if isinstance(value, list) else value)
            for key, value in expected.items()
        ),
    )
    if cache_key in _GGUF_AR_D2_COST_CACHE:
        return _GGUF_AR_D2_COST_CACHE[cache_key]
    from hipengine.dispatch.d2_resolver import cost_table_from_artifact

    cost_table = cost_table_from_artifact(path, expected=expected)
    _GGUF_AR_D2_COST_CACHE.clear()
    _GGUF_AR_D2_COST_CACHE[cache_key] = cost_table
    return cost_table


def _gguf_single_row_block_table_prefill_required(session: object) -> bool:
    """Use one prefill route for direct INT8 and all shifted KV allocations."""

    return bool(
        getattr(session, "kv_attention_source", None) == "int8_direct"
        or _gguf_device_kv_contiguous_base_row(session) != 0
    )


def _gguf_decode_graph_enabled() -> bool:
    return os.environ.get(_GGUF_DECODE_GRAPH_ENV, "1").strip().lower() in {"1", "true", "yes", "on"}


def _gguf_mtp_hot_vocab_setting(
    execution_profile: str, setting: str | None = None,
) -> str | None:
    """Resolve packaged production default, explicit map, or full-head rollback."""

    raw = setting
    if raw is None:
        return "auto" if str(execution_profile) == "production" else None
    value = raw.strip()
    if value.lower() in {"", "0", "false", "off", "none"}:
        return None
    return value


def _gguf_mtp_server_target_verify_mode() -> str:
    """Return the dense MTP target verify mode for server serving.

    Defaults to ``native``: the fast llama.cpp-style native row-attention / GPU
    accept path validated on the dense MTP suites (``all_gpu_accept_match_cpu``
    with rare sub-token-level argmax differences vs AR).  ``serial_exact`` is
    the conservative rollback control that re-runs exact c=1 AR per candidate
    row; it is token-exact against AR but cannot beat AR decode speed.
    """

    raw = os.environ.get(_GGUF_MTP_SERVER_VERIFY_MODE_ENV, _GGUF_MTP_SERVER_DEFAULT_VERIFY_MODE)
    mode = str(raw).strip().lower().replace("-", "_")
    if mode not in {"serial_exact", "native"}:
        return _GGUF_MTP_SERVER_DEFAULT_VERIFY_MODE
    return mode


def _trace_mtp2_resolution(reason: str) -> None:
    """Echo why the MTP2 adapter did not resolve, under an opt-in env flag."""

    if os.environ.get("HIPENGINE_MTP2_TRACE_DECLINE", "").strip() not in {"", "0"}:
        print(f"[mtp2-resolve] {reason}", file=sys.stderr, flush=True)


def _gguf_mtp_explicit_candidate_budget() -> int | None:
    """Return an explicit dense MTP depth from the shared setting or its alias."""

    budget = resolve_explicit_candidate_budget_env()
    if budget is None:
        return None
    maximum = int(_qwen35_gguf_mtp2_module.MTP2_MAX_CANDIDATE_DEPTH)
    if budget > maximum:
        raise ValueError(
            "explicit speculative candidate budget must be at most "
            f"{maximum}, got {budget}"
        )
    return int(budget)


def _gguf_mtp_server_candidate_budget() -> int:
    """Return the configured dense MTP depth (default 3).

    The loaded owner's published candidate budget is authoritative. This value
    only seeds ``speculative_candidate_budget_default`` when no evidence row
    describes the resident cell, or when a generator runs without an owner.
    An explicit setting is returned unchanged rather than clamped to the
    adapter's offered depth, so a direct caller's request is preserved.
    """

    explicit = _gguf_mtp_explicit_candidate_budget()
    if explicit is None:
        return _GGUF_MTP_SERVER_DEFAULT_CANDIDATE_BUDGET
    return explicit


def _gguf_mtp2_prefix_checkpoint_entries() -> int | None:
    """Optional rollback entry cap; owner byte budgets bound default capture."""

    raw = os.environ.get(_GGUF_MTP2_PREFIX_CHECKPOINT_ENTRIES_ENV, "")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        entries = int(str(raw).strip())
    except ValueError:
        return None
    if entries < 0:
        return None
    return entries


@dataclass(frozen=True)
class _GGUFMTPServingAssets:
    weights: dict[str, tuple[np.ndarray, int, tuple[int, ...]]]
    token_embd_f32: np.ndarray
    rope_cos: np.ndarray
    rope_sin: np.ndarray
    config: Qwen35GGUFConfig | None = None
    nextn_block_id: int = 40
    upload_cache: WeightUploadCache = field(default_factory=WeightUploadCache)


@dataclass(frozen=True)
class _GGUFMTPServingRun:
    generated_ids: list[int]
    cycles: list[dict[str, Any]]
    timing: dict[str, float] = field(default_factory=dict)


@dataclass
class _GGUFMTPServingSlot:
    request_id: int
    prompt_ids: list[int]
    session: Qwen35GGUFResidentSession
    resident_draft: Any
    resident_context: Any
    mtp_key_cache: Any
    mtp_value_cache: Any
    mtp_buffers: list[Any]
    hidden_size: int
    prev_token: int
    seq_position: int
    generated_ids: list[int]
    cycles: list[dict[str, Any]] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)
    session_pool_key: _GGUFSessionPoolKey | None = None
    draft_pool_key: Any | None = None
    mtp_device_kv_len: int = 0
    draft_stream: int = 0
    verify_stream: int = 0
    worker_pool: Any | None = None
    done: bool = False


@dataclass
class _GGUFARServingSlot:
    request_id: int
    prompt_ids: list[int]
    session: Qwen35GGUFResidentSession
    prev_token: int
    seq_position: int
    generated_ids: list[int]
    timing: dict[str, float] = field(default_factory=dict)
    session_pool_key: _GGUFSessionPoolKey | None = None
    done: bool = False
    native_compact_prefill: bool = False
    native_decode_steps: int = 0
    native_c1_decode_steps: int = 0
    serial_decode_steps: int = 0
    decode_stream: int = 0
    c1_decode_graph: Any | None = None
    packed_decode_graph: Any | None = None
    packed_decode_graph_unavailable: bool = False
    packed_decode_owner: Any | None = None


@dataclass
class _GGUFMTPDraftedCycle:
    slot: _GGUFMTPServingSlot
    advance_start: float
    cycle_mtp_kv_base_len: int
    draft_tokens: list[int]
    block_inputs: list[int]
    block_start: int
    direct_commit_exact: bool
    snapshot: Any | None = None


@dataclass
class _GGUFMTPVerifiedCycle:
    drafted: _GGUFMTPDraftedCycle
    block_result: Any
    block_target_tokens: list[int]
    acceptance: dict[str, Any]


@contextmanager
def _temporary_env(updates: dict[str, str]):
    previous = {name: os.environ.get(name) for name in updates}
    try:
        for name, value in updates.items():
            os.environ[name] = value
        yield previous
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _exact_env(values: dict[str, str | None]):
    previous = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _gguf_mtp_required_tensor_names(
    info: GGUFModelInfo,
) -> tuple[Qwen35GGUFConfig, int, tuple[str, ...]]:
    """Resolve the one trailing NextN block from the GGUF architecture."""

    config = qwen35_gguf_config_from_metadata(info)
    if len(config.ignored_block_ids) != 1:
        raise ValueError("GGUF speculative MTP requires exactly one trailing NextN block")
    block_id = int(config.ignored_block_ids[0])
    required = required_qwen35_gguf_nextn_tensor_names(block_id, config=config)
    root_names = ("token_embd.weight", config.lm_head_tensor_name)
    return config, block_id, tuple(dict.fromkeys((*root_names, *required)))


def _gguf_info_has_mtp_tensors(info: Any) -> bool:
    try:
        _config, _block_id, required = _gguf_mtp_required_tensor_names(info)
        by_name = {tensor.name for tensor in info.tensors}
    except Exception:
        return False
    return all(name in by_name for name in required)


def _timing_ms_since(start: float) -> float:
    return round(max(0.0, time.perf_counter() - start) * 1000.0, 3)


def _timing_add(timing: dict[str, float], key: str, start: float) -> None:
    timing[key] = round(float(timing.get(key, 0.0)) + _timing_ms_since(start), 3)


def _timing_add_ms(timing: dict[str, float], key: str, ms: float) -> None:
    timing[key] = round(float(timing.get(key, 0.0)) + max(0.0, float(ms)), 3)


def _timing_set(timing: dict[str, float], key: str, start: float) -> None:
    timing[key] = _timing_ms_since(start)


_LLAMA_COMPAT_DIRECT_CYCLE_MODES = frozenset(
    {
        "llama_compat_direct_commit",
        "llama_compat_native_complete_cycle",
    }
)


def _mtp_cycle_summary(cycles: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> dict[str, Any]:
    direct_cycles = [
        cycle
        for cycle in cycles
        if str(cycle.get("mode", "")) in _LLAMA_COMPAT_DIRECT_CYCLE_MODES
    ]
    accept_hist: dict[str, int] = {}
    shape_hist: dict[str, int] = {}
    full_accept_cycles = 0
    partial_accept_cycles = 0
    reject_cycles = 0
    target_rows = 0
    linear_state_commit_rows = 0
    hidden_seed_rows_needed = 0
    for cycle in direct_cycles:
        generated = max(0, int(cycle.get("generated_draft_tokens", 0)))
        accepted = max(0, int(cycle.get("accepted_draft_tokens", 0)))
        rows = generated + 1
        target_rows += rows
        linear_state_commit_rows += 1
        hidden_seed_rows_needed += min(accepted + 1, rows)
        accept_key = str(accepted)
        accept_hist[accept_key] = accept_hist.get(accept_key, 0) + 1
        shape_key = f"draft{generated}_accept{accepted}"
        shape_hist[shape_key] = shape_hist.get(shape_key, 0) + 1
        if accepted <= 0:
            reject_cycles += 1
        elif accepted >= generated:
            full_accept_cycles += 1
        else:
            partial_accept_cycles += 1
    direct_count = len(direct_cycles)
    return {
        "direct_cycles": direct_count,
        "full_accept_cycles": full_accept_cycles,
        "partial_accept_cycles": partial_accept_cycles,
        "reject_cycles": reject_cycles,
        "full_accept_rate": (
            float(full_accept_cycles) / float(direct_count)
            if direct_count > 0
            else 0.0
        ),
        "accepted_draft_tokens_histogram": dict(sorted(accept_hist.items())),
        "cycle_shape_histogram": dict(sorted(shape_hist.items())),
        "linear_state_captured_rows": target_rows,
        "linear_state_commit_rows": linear_state_commit_rows,
        "linear_state_extra_rows": max(0, target_rows - linear_state_commit_rows),
        "hidden_seed_captured_rows": target_rows,
        "hidden_seed_needed_rows": hidden_seed_rows_needed,
        "hidden_seed_extra_rows": max(0, target_rows - hidden_seed_rows_needed),
    }


def _add_mtp_cycle_timing_metrics(
    timing: dict[str, float],
    cycles: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> None:
    cycle_rows = list(cycles)
    draft_tokens = sum(int(cycle.get("generated_draft_tokens", 0)) for cycle in cycle_rows)
    accepted_tokens = sum(int(cycle.get("accepted_draft_tokens", 0)) for cycle in cycle_rows)
    visible_tokens = sum(int(cycle.get("visible_output_tokens", 0)) for cycle in cycle_rows)
    target_rows = sum(
        int(cycle.get("generated_draft_tokens", 0)) + 1
        for cycle in cycle_rows
        if str(cycle.get("mode", "")) in _LLAMA_COMPAT_DIRECT_CYCLE_MODES
    )
    timing["mtp_cycles_count"] = float(len(cycle_rows))
    timing["mtp_generated_draft_tokens"] = float(draft_tokens)
    timing["mtp_accepted_draft_tokens"] = float(accepted_tokens)
    timing["mtp_visible_output_tokens"] = float(visible_tokens)
    timing["mtp_target_verify_rows"] = float(target_rows)
    timing["mtp_accept_per_draft"] = (
        float(accepted_tokens) / float(draft_tokens)
        if draft_tokens > 0
        else 0.0
    )
    summary = _mtp_cycle_summary(cycle_rows)
    timing["mtp_direct_cycles_count"] = float(summary["direct_cycles"])
    timing["mtp_full_accept_cycles"] = float(summary["full_accept_cycles"])
    timing["mtp_partial_accept_cycles"] = float(summary["partial_accept_cycles"])
    timing["mtp_reject_cycles"] = float(summary["reject_cycles"])
    timing["mtp_full_accept_rate"] = float(summary["full_accept_rate"])
    timing["mtp_linear_state_captured_rows"] = float(summary["linear_state_captured_rows"])
    timing["mtp_linear_state_commit_rows"] = float(summary["linear_state_commit_rows"])
    timing["mtp_linear_state_extra_rows"] = float(summary["linear_state_extra_rows"])
    timing["mtp_hidden_seed_captured_rows"] = float(summary["hidden_seed_captured_rows"])
    timing["mtp_hidden_seed_needed_rows"] = float(summary["hidden_seed_needed_rows"])
    timing["mtp_hidden_seed_extra_rows"] = float(summary["hidden_seed_extra_rows"])


def _llama_cpp_mtp_catchup_rows(
    prompt_tokens: list[int] | tuple[int, ...],
    prompt_hidden_seeds: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    tokens = [int(token) for token in prompt_tokens]
    hidden = np.ascontiguousarray(prompt_hidden_seeds, dtype=np.float32)
    if hidden.ndim != 2:
        raise ValueError("prompt_hidden_seeds must have shape [prompt_tokens, hidden_size]")
    if len(tokens) != int(hidden.shape[0]):
        raise ValueError("prompt_tokens and prompt_hidden_seeds must have the same length")
    if not tokens:
        raise ValueError("prompt_tokens must be non-empty")
    zero = np.zeros((1, hidden.shape[1]), dtype=np.float32)
    shifted = zero if hidden.shape[0] == 1 else np.concatenate([zero, hidden[:-1]], axis=0)
    return tokens, np.ascontiguousarray(shifted, dtype=np.float32)


def _llama_cpp_acceptance_from_target_samples(
    draft_tokens: list[int],
    target_samples: list[int],
) -> dict[str, object]:
    if not draft_tokens:
        raise ValueError("draft_tokens must be non-empty")
    if not target_samples:
        raise ValueError("target_samples must be non-empty")

    drafts = [int(token) for token in draft_tokens]
    targets = [int(token) for token in target_samples]
    accepted = 0
    for draft_token, target_token in zip(drafts, targets, strict=False):
        if draft_token != target_token:
            break
        accepted += 1
        if accepted == len(drafts):
            break
    if len(targets) <= accepted:
        raise ValueError("target_samples must include the corrective target token")
    output_tokens = targets[:accepted] + [targets[accepted]]
    return {
        "accepted_draft_tokens": accepted,
        "visible_output_tokens": len(output_tokens),
        "output_tokens": output_tokens,
        "pending_hidden_row_index": accepted,
    }


def _new_mtp_context(target_session: Any, *, token_id: int, position: int, mtp_block: Any):
    from hipengine.speculative.gguf_mtp import Qwen35GGUFMTPContext

    return Qwen35GGUFMTPContext.from_target_seed(
        target_session,
        token_id=int(token_id),
        position=int(position),
        mtp_block=mtp_block,
    )


def _new_mtp_seed_row(
    *,
    token_id: int,
    position: int,
    hidden_ptr: int,
    hidden_size: int,
    source: str,
):
    from hipengine.speculative.gguf_mtp import Qwen35GGUFMTPSeedRow

    return Qwen35GGUFMTPSeedRow(
        token_id=int(token_id),
        position=int(position),
        hidden_ptr=int(hidden_ptr),
        hidden_size=int(hidden_size),
        source=str(source),
    )


def _new_mtp_draft_runner(
    assets: _GGUFMTPServingAssets,
    *,
    runtime: Any,
    require_cached_build: bool = False,
):
    from hipengine.speculative.mtp_resident_draft import Qwen35GGUFResidentMTPDraftRunner

    return Qwen35GGUFResidentMTPDraftRunner(
        assets.weights,
        assets.token_embd_f32,
        runtime=runtime,
        vocab_cap=int(assets.weights["output.weight"][0].shape[0]),
        device_chain_enabled=True,
        prewarm_device_chain=True,
        require_cached_build=bool(require_cached_build),
        upload_cache=assets.upload_cache,
    )


def _mtp_dense_kv_nbytes(*, capacity: int, qk_head_dim: int, kv_heads: int = 2) -> int:
    """Bytes ``_allocate_mtp_dense_kv`` will allocate for this geometry.

    Exposed so an admission budget can price the draft KV slab before the
    allocation happens, instead of the limit being discovered as a HIP OOM.
    """

    rows = int(capacity)
    return 2 * rows * int(kv_heads) * int(qk_head_dim) * 4


def _allocate_mtp_dense_kv(
    *,
    runtime: Any,
    capacity: int,
    qk_head_dim: int,
    kv_heads: int = 2,
) -> tuple[Any, Any, list[Any]]:
    from hipengine.core.memory import malloc

    rows = int(capacity)
    key_nbytes = _mtp_dense_kv_nbytes(
        capacity=rows, qk_head_dim=qk_head_dim, kv_heads=kv_heads
    ) // 2
    value_nbytes = key_nbytes
    key_cache = malloc(key_nbytes, runtime=runtime)
    try:
        value_cache = malloc(value_nbytes, runtime=runtime)
    except BaseException:
        from hipengine.core.memory import free

        free(key_cache, runtime=runtime)
        raise
    return key_cache, value_cache, [key_cache, value_cache]


def _free_mtp_buffers(buffers: list[Any], *, runtime: Any) -> None:
    from hipengine.core.memory import free

    for buffer in reversed(buffers):
        free(buffer, runtime=runtime)


def declared_int8_scale_dtype(
    declarations: Sequence[Any],
    *,
    backend: str,
    target_arch: str,
    weight_quant: str | None,
    kv_storage: str,
    storage_layout: str,
    scale_granularity: str,
    requested_scale_dtype: str,
) -> str | None:
    """The scale dtype the kernels declare for this INT8 KV contract.

    Every INT8 KV declaration names the scale dtype its decode leaf reads, and
    the request default (fp16) is not it. A key carrying an undeclared dtype
    matches no declaration at all, so the capability resolves as a contract miss
    instead of admitting -- or refusing -- the contract that exists, and
    ``max_direct_rows`` comes back zero even where a declaration covers the
    artifact. Binding the declared dtype keeps the capability, the prepared
    policy and the allocation on one contract.

    Returns ``None`` when the request already carries a declared dtype, when no
    declaration covers the other axes, or when none names a dtype.
    """

    declared: list[str] = []
    for row in declarations:
        if getattr(row, "backend", None) != backend:
            continue
        if getattr(row, "target_arch", None) != target_arch:
            continue
        row_quant = getattr(row, "weight_quant", None)
        if row_quant is not None and weight_quant is not None:
            if row_quant != weight_quant:
                continue
        if getattr(row, "kv_storage", None) != kv_storage:
            continue
        if getattr(row, "storage_layout", None) != storage_layout:
            continue
        if getattr(row, "scale_granularity", None) != scale_granularity:
            continue
        dtype = str(getattr(row, "scale_dtype", "") or "")
        if dtype and dtype not in declared:
            declared.append(dtype)
    requested = str(requested_scale_dtype)
    if requested in declared or not declared:
        return None
    return declared[0]


@dataclass
class Qwen35GGUFBringupGenerator:
    """Public API GGUF greedy generator over a persistent resident session."""

    model_path: str | Path
    weight_index: GGUFModelInfo
    model_plugin: Any
    backend: str = "auto"
    bulk_prefill_attention_mode: str = "bulk"
    prefill_quant: str | None = None
    prefill_attn_aotriton_min_tokens: int | None = None
    native_batch_decode: bool = False
    native_batch_capacity: int = 8
    # Independent of model execution_profile: explicit strict debugging opt-out.
    native_sampler_algorithm: str = "sorted"
    # None selects the profile default; an empty string disables the cache.
    mtp_hot_vocab: str | None = None
    engine_loop_config_defaults: Mapping[str, Any] = field(default_factory=dict, repr=False)
    # Optional single-request chunk override; concurrent serving keeps the
    # engine-loop defaults above.
    single_request_max_prefill_chunk_tokens: int | None = None
    server_plain_ar_max_active_requests: int | None = None
    server_plain_ar_max_active_requests_by_max_sequence_length: Mapping[int, int] = field(
        default_factory=dict,
        repr=False,
    )
    # Profile-owned production verifier-Q4 rowtile decision. ``None`` keeps the
    # unbound/direct diagnostic environment input at session construction.
    target_verifier_production_q4_rowtile: bool | None = None
    # Profile-owned recurrent-state allocation decision. ``None`` keeps the
    # unbound/direct diagnostic environment and backend-package default.
    target_fp16_recurrent_state: bool | None = None
    # Profile-owned short attention leaf; None keeps unbound diagnostic controls.
    target_short_c1_attn_variant: str | None = None
    # Profile-owned verifier capture mode. ``None`` keeps the unbound/direct
    # diagnostic environment input, resolved once at session construction.
    target_verifier_prefill_gdn_capture: bool | None = None
    # Explicit packed-decode selection; None uses the enabled package default.
    ar_packed_decode: bool | None = None
    # Explicit stream selection; None uses the enabled compatibility default.
    ar_stream_decode: bool | None = None
    # Explicit packed-prefill selection; None uses the enabled package default.
    ar_packed_prefill: bool | None = None
    # Recorded-failure override only; does not select the resident KV layout.
    # None preserves legacy diagnostic callers during their migration.
    int8_kv_failure_override: bool | None = None
    # Profile-owned cooperative F32 router policy. ``None`` selects the
    # runner's construction defaults.
    target_router_f32w_coop: bool | None = None
    target_router_f32w_persistent_counter: bool | None = None
    # Profile-owned broad Q8T16 rowtile admission. ``True`` admits the backend
    # package floor, ``False`` forces the exact route, and ``None`` keeps the
    # unbound/direct diagnostic input and packed-decode session resolution.
    target_q8_t16_rowtile_all: bool | None = None
    use_pack8_moe_prefill: bool = False
    # Profile-owned verifier arithmetic diagnostics. ``None`` keeps the
    # unbound/direct diagnostic environment input for that call.
    target_verify_f32_residual: bool | None = None
    target_verify_f32_post_norm: bool | None = None
    # Profile-owned R28 physical dual-SiLU selector. ``None`` keeps the
    # unbound/direct diagnostic environment and shared policy cache.
    target_q4_t16_dual_silu_r28: bool | None = None
    _tokenizer_value: Any | None = field(default=None, init=False, repr=False, compare=False)
    _tokenizer_thread: threading.Thread | None = field(default=None, init=False, repr=False, compare=False)
    _tokenizer_done: threading.Event | None = field(default=None, init=False, repr=False, compare=False)
    _tokenizer_lock: Any | None = field(default=None, init=False, repr=False, compare=False)
    _tokenizer_error: BaseException | None = field(default=None, init=False, repr=False, compare=False)
    _tokenizer_override: bool = field(default=False, init=False, repr=False, compare=False)
    last_batch_generation: dict[str, Any] | None = field(default=None, init=False, repr=False)
    last_generation_outputs: tuple[GenerationOutput, ...] = field(default=(), init=False, repr=False)
    _mtp_serving_assets: _GGUFMTPServingAssets | None = field(default=None, init=False, repr=False)
    _mtp_serving_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)
    _shared_runner: Qwen35GGUFFullStackRunner | None = field(default=None, init=False, repr=False)
    _shared_runner_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)
    # Largest resident request width this generator can serve, when the owner
    # declared one before the weights loaded (``declare_serving_capacity``).
    _serving_capacity_bound: int | None = field(default=None, init=False, repr=False)
    # Sized NextN hot-vocabulary choice, wrapped so ``(None,)`` (head dropped)
    # differs from ``None`` (not decided yet).
    _mtp_hot_vocab_choice: tuple[str | None] | None = field(default=None, init=False, repr=False)
    _prepared_max_sequence_length: int | None = field(default=None, init=False, repr=False)
    _prepared_kv_policy: FixedPagedKVPolicy | None = field(default=None, init=False, repr=False)
    _prepared_kv_scale_dtype: str = field(default="fp16", init=False, repr=False)
    _prepared_kv_signature: tuple[str, str, str, str] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _kv_capability_resolution: KVCapabilityResolution | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _auto_resolved_max_sequence_length: int | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _auto_resolved_max_sequence_lengths: dict[tuple[int, bool], int] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _auto_context_estimate: Any | None = field(default=None, init=False, repr=False)
    _resident_model_runner: Any | None = field(default=None, init=False, repr=False)
    _kv_artifact_identity: ModelArtifactIdentity | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _shared_session_pool: dict[
        _GGUFSessionPoolKey,
        list[Qwen35GGUFResidentSession],
    ] = field(default_factory=dict, init=False, repr=False)
    _shared_session_pool_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)
    _shared_mtp_draft_pool: dict[Any, list[Any]] = field(default_factory=dict, init=False, repr=False)
    _shared_mtp_draft_pool_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)
    # One NextN draft block per (runtime, hot-vocabulary) shared by every
    # provider shape (singleton and batch), instead of a copy per provider.
    _shared_mtp_nextn_weights: dict[Any, Any] = field(default_factory=dict, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    supports_stream_logprobs: ClassVar[bool] = True
    chat_template_reasoning_effort = True

    @property
    def chat_reasoning_parser(self):
        # The embedded template opens <think> in the prompt; the completion
        # starts inside the block.
        from hipengine.chat.reasoning import ChatMLThinkReasoningParser

        tokenizer = getattr(self, "tokenizer", None)
        decode = getattr(tokenizer, "decode", None)
        return ChatMLThinkReasoningParser(
            None if not callable(decode) else (lambda ids: decode(ids, skip_special=False))
        )

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import (
            ReasoningControlSpec,
            template_reasoning_spec,
        )
        spec = template_reasoning_spec(
            getattr(getattr(self, "tokenizer", None), "chat_template", "")
        )
        return spec or ReasoningControlSpec(
            native_levels=(), supports_off=True, default_enabled=True
        )

    def render_chat_prompt(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        add_generation_prompt=True,
        reasoning_effort=None,
    ):
        from hipengine.chat.embedded_template import render_embedded_chat_template

        template = getattr(getattr(self, "tokenizer", None), "chat_template", "")
        if not template:
            raise NotImplementedError(
                "this Qwen3.5/Qwen3.8 artifact has no embedded chat template"
            )
        return render_embedded_chat_template(
            template,
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
        )

    def __post_init__(self) -> None:
        if self.bulk_prefill_attention_mode not in {"bulk", "native"}:
            raise ValueError("bulk_prefill_attention_mode must be 'bulk' or 'native'")
        if (
            self.prefill_attn_aotriton_min_tokens is not None
            and int(self.prefill_attn_aotriton_min_tokens) < 0
        ):
            raise ValueError("prefill_attn_aotriton_min_tokens must be non-negative")
        if int(self.native_batch_capacity) < 2 or int(self.native_batch_capacity) > 8:
            raise ValueError("native_batch_capacity must be within [2, 8]")
        self.backend = resolve_backend(self.backend)
        self._tokenizer_value = None
        self._tokenizer_error = None
        self._tokenizer_override = False
        self._tokenizer_lock = threading.Lock()
        self._tokenizer_done = threading.Event()
        thread = threading.Thread(
            target=self._build_tokenizer_background,
            name="hipengine-gguf-tokenizer",
            daemon=True,
        )
        self._tokenizer_thread = thread
        thread.start()
        self._defer_resident_session_policy_resolution = True

    def _build_tokenizer_background(self) -> None:
        try:
            built = Qwen35GGUFTokenizer.from_gguf_info(self.weight_index)
        except BaseException as exc:  # publish startup failures to the joining owner
            with self._tokenizer_lock:
                self._tokenizer_error = exc
                if self._tokenizer_done is not None:
                    self._tokenizer_done.set()
            return
        with self._tokenizer_lock:
            if not self._tokenizer_override:
                self._tokenizer_value = built
            if self._tokenizer_done is not None:
                self._tokenizer_done.set()

    def _join_tokenizer_build(self) -> Qwen35GGUFTokenizer:
        done = getattr(self, "_tokenizer_done", None)
        if done is not None:
            done.wait()
        thread = getattr(self, "_tokenizer_thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        lock = getattr(self, "_tokenizer_lock", None)
        if lock is not None:
            with lock:
                value = getattr(self, "_tokenizer_value", None)
                error = getattr(self, "_tokenizer_error", None)
                if value is not None:
                    return value
                if error is not None:
                    raise error
        raise RuntimeError("GGUF tokenizer construction did not produce a tokenizer")

    @property
    def tokenizer(self) -> Qwen35GGUFTokenizer:
        lock = getattr(self, "_tokenizer_lock", None)
        if lock is None:
            raise AttributeError("tokenizer")
        with lock:
            value = getattr(self, "_tokenizer_value", None)
            if value is not None:
                return value
        return self._join_tokenizer_build()

    @tokenizer.setter
    def tokenizer(self, value: Qwen35GGUFTokenizer) -> None:
        lock = getattr(self, "_tokenizer_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._tokenizer_lock = lock
        with lock:
            self._tokenizer_value = value
            self._tokenizer_override = True
            self._tokenizer_error = None
            done = getattr(self, "_tokenizer_done", None)
            if done is not None:
                done.set()

    @property
    def target_arch(self) -> str:
        backend = self.__dict__.get("backend")
        if backend is None:
            # Lightweight scheduling tests intentionally bypass the dataclass
            # initializer with ``__new__``. Keep that non-runtime fixture on
            # the historical source target; every real generator resolves and
            # stores a concrete backend in ``__post_init__``.
            backend = "hip_gfx1100"
            self.backend = backend
        return hip_target_arch_for_backend(backend)

    def _int8_kv_diagnostic_override_enabled(self) -> bool:
        requested = self.int8_kv_failure_override
        if requested is not None:
            return bool(requested)
        return any(
            str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}
            for name in _GGUF_INT8_KV_DIAGNOSTIC_OVERRIDE_ENVS
        )

    def _kv_weight_quant_key(self) -> str:
        file_type_name = str(
            getattr(self.weight_index, "file_type_name", "") or ""
        ).strip()
        if file_type_name:
            normalized = file_type_name.lower()
            if normalized.startswith("mostly_"):
                normalized = normalized[len("mostly_") :]
            return f"gguf_{normalized}"
        return str(getattr(self.model_plugin, "default_quant", "unknown") or "unknown")

    def _kv_model_artifact_identity(self) -> ModelArtifactIdentity:
        cached = getattr(self, "_kv_artifact_identity", None)
        if cached is not None:
            return cached
        path = getattr(self.weight_index, "path", None) or self.model_path
        identity = model_artifact_identity(path)
        self._kv_artifact_identity = identity
        return identity

    def _resolve_int8_kv_capability(self, resolved: Any) -> KVCapabilityResolution:
        artifact = self._kv_model_artifact_identity()
        key = KVCapabilityKey(
            artifact_sha256=artifact.sha256,
            artifact_size_bytes=artifact.size_bytes,
            artifact_execution_fingerprint=self._artifact_execution_fingerprint(),
            backend=str(self.backend),
            target_arch=str(self.target_arch),
            weight_quant=self._kv_weight_quant_key(),
            kv_storage=resolved.storage_dtype.value,
            storage_layout=str(resolved.storage_layout),
            scale_dtype=resolved.scale_dtype.value,
            scale_granularity=str(resolved.scale_granularity),
        )
        plugin_resolver = getattr(self.model_plugin, "resolve_kv_capability", None)
        if callable(plugin_resolver):
            return plugin_resolver(key=key, artifact=artifact)
        return resolve_kv_capability(
            (),
            key=key,
            artifact=artifact,
            declarations=getattr(
                self.model_plugin, "kv_capability_declarations", ()
            ),
        )

    @property
    def kv_capability_provenance(self) -> dict[str, object]:
        resolution = getattr(self, "_kv_capability_resolution", None)
        if resolution is not None:
            payload = resolution.as_dict()
            payload["max_packed_rows"] = self._effective_packed_decode_rows()
            return payload
        dms = getattr(self, "dms_metadata_path", None) is not None
        signature = getattr(self, "_prepared_kv_signature", None)
        return {
            "schema_version": 1,
            "status": "not_applicable",
            "runtime_action": "not_applicable",
            "promotion_eligible": False,
            "diagnostic_override": False,
            "requested": None,
            "effective_kv_storage": (None if signature is None else signature[0]) if dms else "bf16",
            **({"scope": "compact_dms_configuration"} if dms else {}),
            "max_packed_rows": self._effective_packed_decode_rows(),
            "artifact": {
                "path": str(getattr(self.weight_index, "path", self.model_path)),
                "size_bytes": None,
                "sha256": None,
                "content_verified": False,
                "error": None,
            },
            "evidence": None,
            "reason": (
                "Dense approximate-KV capability evidence does not describe compact DMS; "
                "this is prepared configuration, not live storage or demonstrated capacity"
                if dms else "BF16/default KV does not require approximate-KV capability evidence"
            ),
        }

    def _effective_packed_decode_rows(self) -> int | None:
        """Return the resident session's effective packed decode width.

        The declared ``max_direct_rows`` states what the direct INT8 batch leaf
        implements. The effective width can be lower, and on a long-context INT8
        session it usually is: the layout keeps a BF16 prefix of full-attention
        layers, a BF16 layer has no retained INT8 planes, and one packed batch
        cannot run the retained leaf and the standard leaf together. The session
        therefore caps the width at one row and serializes.

        Reporting this keeps the effective width distinguishable from the
        declared one; they differ silently otherwise. Returns ``None`` when no
        resident session is available to report.
        """

        widths: list[int] = []
        for holder in (self, getattr(self, "_resident_model_runner", None)):
            accessor = getattr(holder, "_resident_sessions", None)
            if not callable(accessor):
                continue
            widths.extend(
                int(getattr(session, "packed_decode_max_rows", 0) or 0)
                for session in accessor()
                if getattr(session, "packed_decode_max_rows", None) is not None
            )
        if not widths:
            return None
        return min(widths)
    def _resolve_request_kv_policy(
        self,
        params: Any | None,
    ) -> tuple[FixedPagedKVPolicy, str, tuple[str, str, str, str]]:
        requested = resolve_kv_policy(
            getattr(params, "kv_storage", "auto") or "auto",
            scale_dtype=getattr(params, "kv_scale_dtype", "fp16") or "fp16",
            scale_granularity=(
                getattr(params, "kv_scale_granularity", "per_token_head")
                or "per_token_head"
            ),
        )
        resolved = requested
        if getattr(self, "dms_metadata_path", None) is not None:
            # Compact retention has its own codec and transactions. Dense KV
            # evidence and dense retained-decode leaves do not describe it.
            if requested.storage_layout != "uniform":
                raise NotImplementedError("DMS supports uniform per-token/head codec scales only")
            if requested.storage_dtype.value == "int8_per_token_head":
                requested = replace(requested, scale_dtype=DType.FP32)
            self._kv_capability_resolution = None
            return requested.create_policy(), requested.scale_dtype.value, (
                requested.storage_dtype.value, requested.storage_layout,
                requested.scale_dtype.value, requested.scale_granularity,
            )
        if requested.storage_dtype.value == "int8_per_token_head":
            requested_dtype = str(requested.scale_dtype.value)
            declared_dtype = declared_int8_scale_dtype(
                getattr(self.model_plugin, "kv_capability_declarations", ()),
                backend=str(self.backend),
                target_arch=str(self.target_arch),
                weight_quant=self._kv_weight_quant_key(),
                kv_storage=requested.storage_dtype.value,
                storage_layout=str(requested.storage_layout),
                scale_granularity=str(requested.scale_granularity),
                requested_scale_dtype=requested_dtype,
            )
            if declared_dtype is not None:
                requested = replace(
                    requested,
                    scale_dtype=DType.parse(declared_dtype),
                )
                resolved = requested
            capability = self._resolve_int8_kv_capability(requested)
            if declared_dtype is not None:
                capability = capability.with_runtime_outcome(
                    effective_kv_storage=capability.effective_kv_storage,
                    runtime_action=capability.runtime_action,
                    reason=(
                        f"{capability.reason}; bound the declared "
                        f"{declared_dtype} scale dtype, not the requested "
                        f"{requested_dtype}"
                    ),
                )
            if capability.runtime_action != "admit":
                if (
                    capability.status == "rejected"
                    and self._int8_kv_diagnostic_override_enabled()
                ):
                    capability = capability.with_runtime_outcome(
                        effective_kv_storage=requested.storage_dtype.value,
                        runtime_action="diagnostic_override",
                        reason=(
                            f"{capability.reason}; explicit unverified INT8 KV "
                            "diagnostic override is enabled"
                        ),
                    )
                else:
                    self._kv_capability_resolution = capability
                    raise ValueError(
                        "explicit kv_storage='int8_per_token_head' cannot run: "
                        f"{capability.reason}; refusing to silently substitute BF16"
                    )
            self._kv_capability_resolution = capability
        else:
            self._kv_capability_resolution = None
        signature = (
            resolved.storage_dtype.value,
            resolved.storage_layout,
            resolved.scale_dtype.value,
            resolved.scale_granularity,
        )
        return resolved.create_policy(), resolved.scale_dtype.value, signature

    def _prepare_kv_policy(self, params: Any | None) -> None:
        current = getattr(self, "_prepared_kv_signature", None)
        requested_storage = getattr(params, "kv_storage", "auto") or "auto"
        if current is not None and str(requested_storage) == "auto":
            return
        if params is None or str(requested_storage) == "auto":
            hint = getattr(self, "request_kv_policy_hint", None)
            if hint is not None:
                # The eager model-load prepare passes no request. A
                # server-configured policy hint locks the real policy instead
                # of auto-resolving BF16, which would later reject the
                # explicit policy as "cannot change after preparation".
                hint_storage, hint_scale_dtype, hint_granularity = (
                    str(hint[0]),
                    str(hint[1]),
                    str(hint[2]),
                )
                params = SimpleNamespace(
                    kv_storage=hint_storage,
                    kv_scale_dtype=hint_scale_dtype,
                    kv_scale_granularity=hint_granularity,
                )
        policy, scale_dtype, signature = self._resolve_request_kv_policy(params)
        if current is not None and current != signature:
            raise ValueError(
                "GGUF resident session KV policy cannot change after preparation: "
                f"prepared={current!r} requested={signature!r}"
            )
        self._prepared_kv_policy = policy
        self._prepared_kv_scale_dtype = scale_dtype
        self._prepared_kv_signature = signature

    def _target_verifier_rowtile_session_kwargs(self) -> dict[str, Any]:
        """Carry the owner-bound rowtile decision into every session constructor."""

        requested = getattr(
            self,
            "target_verifier_production_q4_rowtile",
            None,
        )
        if requested is None:
            return {}
        return {"target_verifier_production_q4_rowtile": bool(requested)}

    def _target_fp16_recurrent_state_session_kwargs(self) -> dict[str, Any]:
        """Carry the owner-bound recurrent-state ABI into every session."""

        requested = getattr(self, "target_fp16_recurrent_state", None)
        if requested is None:
            return {}
        return {"target_fp16_recurrent_state": bool(requested)}

    def _target_short_attention_session_kwargs(self) -> dict[str, Any]:
        requested = getattr(self, "target_short_c1_attn_variant", None)
        return {} if requested is None else {"target_short_c1_attn_variant": requested}

    def _target_verifier_prefill_gdn_capture_session_kwargs(self) -> dict[str, Any]:
        """Carry the owner-bound verifier capture mode into every session."""

        requested = getattr(self, "target_verifier_prefill_gdn_capture", None)
        if requested is None:
            return {}
        return {"target_verifier_prefill_gdn_capture": bool(requested)}

    def _ar_packed_prefill_enabled(self) -> bool:
        return self.ar_packed_prefill is not False

    def _ar_stream_decode_enabled(self) -> bool:
        return self.ar_stream_decode is not False

    def _ar_packed_decode_enabled(self) -> bool:
        selected = self.ar_packed_decode
        return True if selected is None else bool(selected)

    def _target_router_policy_session_kwargs(self) -> dict[str, Any]:
        """Carry the owner-bound cooperative F32 router policy into every owner."""

        kwargs: dict[str, Any] = {}
        coop = getattr(self, "target_router_f32w_coop", None)
        if coop is not None:
            kwargs["target_router_f32w_coop"] = bool(coop)
        persistent = getattr(self, "target_router_f32w_persistent_counter", None)
        if persistent is not None:
            kwargs["target_router_f32w_persistent_counter"] = bool(persistent)
        return kwargs

    def _target_q8_t16_rowtile_all_session_kwargs(self) -> dict[str, Any]:
        """Carry broad Q8T16 policy and the launch-decision owner into sessions."""

        requested = getattr(self, "target_q8_t16_rowtile_all", None)
        kwargs = {}
        owner = getattr(self, "launch_decision_owner", None)
        if owner is not None:
            kwargs["launch_decision_owner"] = owner
        if requested is not None:
            kwargs["target_q8_t16_rowtile_all"] = bool(requested)
        return kwargs

    def _target_verify_f32_session_kwargs(self) -> dict[str, Any]:
        """Carry owner-bound verifier F32 diagnostics into every session."""

        kwargs: dict[str, Any] = {}
        residual = getattr(self, "target_verify_f32_residual", None)
        if residual is not None:
            kwargs["target_verify_f32_residual"] = bool(residual)
        post_norm = getattr(self, "target_verify_f32_post_norm", None)
        if post_norm is not None:
            kwargs["target_verify_f32_post_norm"] = bool(post_norm)
        return kwargs

    def _target_q4_t16_dual_silu_r28_session_kwargs(self) -> dict[str, Any]:
        """Carry the owner-bound R28 selector into every session."""

        requested = getattr(self, "target_q4_t16_dual_silu_r28", None)
        if requested is None:
            return {}
        return {"target_q4_t16_dual_silu_r28": bool(requested)}

    def _prepared_session_kv_kwargs(self) -> dict[str, Any]:
        signature = getattr(self, "_prepared_kv_signature", None)
        if getattr(self, "dms_metadata_path", None) is not None:
            from hipengine.kvcache.dms import create_dms_bf16_backend, create_dms_int8_backend

            factories = {"bf16": create_dms_bf16_backend, "int8_per_token_head": create_dms_int8_backend}
            storage = "bf16" if signature is None else signature[0]
            if storage not in factories:
                raise NotImplementedError(f"DMS has no compact codec for {storage}")
            # Reuse one layer's BF16 prefill pair instead of allocating the
            # full dense source. The second pass also streams NextN hidden
            # rows, so this preserves the MTP-capable serving adapter.
            typed = getattr(self, "dms_config", None)
            return {"dms_metadata_path": self.dms_metadata_path,
                    "dms_backend_factory": factories[storage],
                    "dms_prefill_mode": "layer_outer" if typed is None else typed.prefill_mode,
                    **({} if typed is None else {"dms_decision_mode": typed.decision_mode})}
        if signature in {None, ("bf16", "uniform", "fp16", "per_token_head")}:
            return {}
        return {
            "kv_policy": self._prepared_kv_policy,
            "kv_scale_dtype": self._prepared_kv_scale_dtype,
            "kv_scale_granularity": signature[3],
            "kv_capability": copy.deepcopy(self.kv_capability_provenance),
        }

    @property
    def resident_context_tokens(self) -> int | None:
        """The context resident sizing will use, or ``None`` if nothing decided yet.

        A caller's declaration wins over automatic selection, so this reports the
        declaration when there is one and the auto-selected context otherwise.
        ``None`` means no session has been sized yet and no context was declared.
        """

        pinned = getattr(self, "_prepared_max_sequence_length", None)
        if pinned is not None:
            return int(pinned)
        resolved = getattr(self, "_auto_resolved_max_sequence_length", None)
        return None if resolved is None else int(resolved)

    @_target_arch_scoped
    def declare_max_sequence_length(self, max_sequence_length: int) -> int:
        """Record a serving context the caller declared, before any allocation.

        Resident sizing reads ``_prepared_max_sequence_length`` and only
        ``prepare`` used to set it, so a caller that declared its context at
        construction time (``LLM(model, max_sequence_length=N)``) and never
        called ``prepare`` had that declaration ignored: the session was sized by
        automatic selection instead, which picks the largest context that fits
        and can be far larger than the caller asked for. On this APU the KV pool
        is host memory, so that substitution is a machine-level allocation, not a
        local one.

        Unlike ``prepare`` this allocates nothing: it records the pin that the
        next session acquisition reads. The pin never shrinks, matching
        ``prepare``.
        """

        requested = int(max_sequence_length)
        if requested <= 0:
            raise ValueError("max_sequence_length must be positive")
        current = getattr(self, "_prepared_max_sequence_length", None)
        self._prepared_max_sequence_length = max(
            requested,
            0 if current is None else int(current),
        )
        return self._prepared_max_sequence_length

    @_target_arch_scoped
    def prepare(
        self,
        *,
        max_sequence_length: int | None = None,
        sampling_params: Any | None = None,
    ) -> int | None:
        """Materialize shared GGUF weights for server resident-session reuse."""

        if max_sequence_length is not None and int(max_sequence_length) <= 0:
            raise ValueError("max_sequence_length must be positive")
        if max_sequence_length is not None:
            self.declare_max_sequence_length(max_sequence_length)
        self._prepare_kv_policy(sampling_params)
        self._get_shared_runner()
        self._join_tokenizer_build()
        return None if max_sequence_length is None else int(max_sequence_length)

    @_target_arch_scoped
    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        """Warm server request shapes that are lazy in the GGUF resident path."""

        del max_new_tokens
        self._prepare_kv_policy(sampling_params)
        max_batch = max(1, int(max_batch_size))
        prompt_len = max(1, min(128, int(max_prompt_tokens)))
        # Probe-only sessions share immutable weights, not full-context KV.
        # Leave room for verifier rows and keep request/session policy unchanged.
        probe_context = max(256, prompt_len + 3) if release_after_probe else None
        result: dict[str, Any] = {
            "max_prompt_tokens": int(max_prompt_tokens),
            "max_batch_size": max_batch,
            "release_after_probe": bool(release_after_probe),
            "probe_context_tokens": probe_context,
            "full_context_capacity_checked": False,
            "graph_context_buckets_warmed": [],
            "packed_ar_prefill_widths": [],
            "packed_ar_prefill_prompt_lengths": [],
            "packed_ar_prefill_skipped": False,
            "packed_mtp_prefill_widths": [],
            "packed_mtp_prefill_prompt_lengths": [],
            "packed_mtp_prefill_skipped": False,
            "packed_mtp_verify_widths": [],
            "packed_mtp_verify_prompt_lengths": [],
            "packed_mtp_verify_skipped": False,
        }

        shared_runner = self._get_shared_runner()
        vocab_size = int(getattr(shared_runner, "vocab_size", 32000) or 32000)
        max_token = max(0, vocab_size - 1)

        def warm_prompt_for(slot_index: int, target_len: int) -> tuple[int, ...]:
            length = int(target_len)
            if length >= 32:
                spread = min(8, max(1, length // 5))
                length = max(1, min(prompt_len, length + ((int(slot_index) * 5) % (2 * spread + 1)) - spread))
            return tuple(min(((pos + int(slot_index)) % max(1, max_token)) + 1, max_token) for pos in range(length)) or (0,)

        def warm_verify_tokens_for(slot_index: int) -> tuple[int, int]:
            first = min((int(slot_index) % max(1, max_token)) + 1, max_token)
            second = min(((int(slot_index) + 1) % max(1, max_token)) + 1, max_token)
            return (first, second)

        def finish_probe_sessions(sessions, keys, *, discard: bool) -> None:
            failures: list[BaseException] = []
            while sessions:
                session = sessions.pop()
                key = keys.pop()
                try:
                    if discard:
                        session.close()
                    else:
                        self._release_shared_session(key, session)
                except BaseException as exc:
                    failures.append(exc)
            if failures:
                raise BaseExceptionGroup("scratch probe cleanup failed", failures)

        warm_prompt_lengths = sorted({min(prompt_len, 40), prompt_len})
        prefill_batch_available = callable(getattr(Qwen35GGUFResidentSession, "prefill_batch_native", None))

        if max_batch <= 1 or not self._ar_packed_prefill_enabled():
            result["packed_ar_prefill_skipped"] = True
            result["packed_ar_prefill_reason"] = "batch_width_le_1_or_disabled"
            result["reason"] = "batch_width_le_1_or_disabled"
        elif not prefill_batch_available:
            result["packed_ar_prefill_skipped"] = True
            result["packed_ar_prefill_reason"] = "backend_hook_unavailable"
            result["reason"] = "backend_hook_unavailable"
        else:
            plain_ar_limit = self.server_plain_ar_max_active_requests
            ar_max_batch = (
                max_batch
                if plain_ar_limit is None
                else min(max_batch, max(1, int(plain_ar_limit)))
            )
            ar_widths = [width for width in (2, 4, 8) if width <= ar_max_batch]
            for width in sorted(set(ar_widths)):
                for target_len in warm_prompt_lengths:
                    sessions: list[Qwen35GGUFResidentSession] = []
                    keys: list[_GGUFSessionPoolKey | None] = []
                    unsupported = False
                    try:
                        for _slot in range(width):
                            session, key, _reused = self._acquire_shared_session(
                                shared_runner,
                                pool_name="scratch_probe_ar" if release_after_probe else "ar_batch",
                                max_sequence_length=probe_context,
                                use_wmma_prefill=_resident_session_wmma_prefill_default(),
                                use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                            )
                            sessions.append(session)
                            keys.append(key)
                        prefill_batch = getattr(sessions[0], "prefill_batch_native")
                        prefill_batch(
                            [warm_prompt_for(slot_index, target_len) for slot_index in range(width)],
                            sessions=sessions,
                            return_logits=False,
                        )
                    except NotImplementedError:
                        result["packed_ar_prefill_skipped"] = True
                        result["packed_ar_prefill_reason"] = f"packed_prefill_unsupported_width_{width}"
                        result["reason"] = f"packed_prefill_unsupported_width_{width}"
                        unsupported = True
                    except BaseException:
                        finish_probe_sessions(sessions, keys, discard=True)
                        raise
                    finally:
                        finish_probe_sessions(sessions, keys, discard=release_after_probe)
                    if unsupported:
                        break
                    result["packed_ar_prefill_prompt_lengths"].append(int(target_len))
                if result["packed_ar_prefill_skipped"]:
                    break
                result["packed_ar_prefill_widths"].append(width)
        result["packed_ar_prefill_prompt_lengths"] = sorted(set(result["packed_ar_prefill_prompt_lengths"]))

        if not bool(getattr(sampling_params, "speculative_mtp", False)):
            result["packed_mtp_prefill_skipped"] = True
            result["packed_mtp_prefill_reason"] = "startup_warmup_disabled"
            result["packed_mtp_verify_skipped"] = True
            result["packed_mtp_verify_reason"] = "startup_warmup_disabled"
        elif max_batch <= 1:
            result["packed_mtp_prefill_skipped"] = True
            result["packed_mtp_prefill_reason"] = "batch_width_le_1"
            result["packed_mtp_verify_skipped"] = True
            result["packed_mtp_verify_reason"] = "batch_width_le_1"
        elif not self.supports_speculative_mtp:
            result["packed_mtp_prefill_skipped"] = True
            result["packed_mtp_prefill_reason"] = "mtp_tensors_unavailable"
            result["packed_mtp_verify_skipped"] = True
            result["packed_mtp_verify_reason"] = "mtp_tensors_unavailable"
        elif not prefill_batch_available:
            result["packed_mtp_prefill_skipped"] = True
            result["packed_mtp_prefill_reason"] = "backend_hook_unavailable"
            result["packed_mtp_verify_skipped"] = True
            result["packed_mtp_verify_reason"] = "backend_hook_unavailable"
        else:
            mtp_width_cap = max_batch
            mtp_widths = [width for width in (2, 4) if width <= mtp_width_cap]
            if mtp_width_cap > 1 and mtp_width_cap not in mtp_widths:
                mtp_widths.append(mtp_width_cap)
            for width in sorted(set(mtp_widths)):
                for target_len in warm_prompt_lengths:
                    sessions: list[Qwen35GGUFResidentSession] = []
                    session_keys: list[_GGUFSessionPoolKey | None] = []
                    unsupported = False
                    try:
                        for _slot in range(width):
                            session, session_key, _session_reused = self._acquire_shared_session(
                                shared_runner,
                                pool_name="scratch_probe_mtp" if release_after_probe else "mtp_target",
                                max_sequence_length=probe_context,
                                use_wmma_prefill=_resident_session_wmma_prefill_default(),
                                use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                            )
                            sessions.append(session)
                            session_keys.append(session_key)
                        with _temporary_env(_LLAMA_COMPAT_MTP_ENV):
                            chunk_start_index = 0
                            while chunk_start_index < width:
                                remaining = width - chunk_start_index
                                take = min(_MTP_WARMUP_BATCH_MAX_SLOTS, remaining)
                                if remaining > _MTP_WARMUP_BATCH_MAX_SLOTS and remaining - take == 1:
                                    take -= 1
                                chunk_sessions = sessions[chunk_start_index:chunk_start_index + take]
                                chunk_owner = chunk_sessions[0]
                                prefill_batch = getattr(chunk_owner, "prefill_batch_native")
                                warm_results = prefill_batch(
                                    [
                                        warm_prompt_for(slot_index, target_len)
                                        for slot_index in range(chunk_start_index, chunk_start_index + take)
                                    ],
                                    sessions=chunk_sessions,
                                    return_logits=False,
                                    return_hidden_seeds=True,
                                )
                                if warm_results is None:
                                    raise NotImplementedError("packed MTP prefill warmup returned no results")
                                if len(list(warm_results)) != take:
                                    raise RuntimeError("packed MTP prefill warmup returned the wrong result count")
                                verify_batch = getattr(chunk_owner, "verify_target_blocks_batch", None)
                                if callable(verify_batch) and not result["packed_mtp_verify_skipped"]:
                                    try:
                                        verify_results = verify_batch(
                                            [
                                                {
                                                    "session": session,
                                                    "input_token_ids": warm_verify_tokens_for(slot_index),
                                                    "bulk_attention_mode": "bulk",
                                                    "use_wmma_prefill": _mtp_serving_target_wmma_for(self),
                                                    "capture_linear_state_rows": True,
                                                    "defer_linear_state_commit": True,
                                                    "defer_state_scatter": True,
                                                }
                                                for slot_index, session in zip(
                                                    range(chunk_start_index, chunk_start_index + take),
                                                    chunk_sessions,
                                                    strict=True,
                                                )
                                            ],
                                            capture_prefill_gdn=True,
                                        )
                                        if verify_results is None:
                                            raise NotImplementedError("packed MTP verifier warmup returned no results")
                                        if len(list(verify_results)) != take:
                                            raise RuntimeError("packed MTP verifier warmup returned the wrong result count")
                                    except NotImplementedError:
                                        result["packed_mtp_verify_skipped"] = True
                                        result["packed_mtp_verify_reason"] = f"packed_verify_unsupported_width_{take}"
                                elif not callable(verify_batch):
                                    result["packed_mtp_verify_skipped"] = True
                                    result["packed_mtp_verify_reason"] = "backend_hook_unavailable"
                                chunk_start_index += take
                    except NotImplementedError:
                        result["packed_mtp_prefill_skipped"] = True
                        result["packed_mtp_prefill_reason"] = f"packed_prefill_unsupported_width_{width}"
                        unsupported = True
                    except BaseException:
                        finish_probe_sessions(sessions, session_keys, discard=True)
                        raise
                    finally:
                        finish_probe_sessions(sessions, session_keys, discard=release_after_probe)
                    if unsupported:
                        break
                    result["packed_mtp_prefill_prompt_lengths"].append(int(target_len))
                    if not result["packed_mtp_verify_skipped"]:
                        result["packed_mtp_verify_prompt_lengths"].append(int(target_len))
                if result["packed_mtp_prefill_skipped"]:
                    break
                result["packed_mtp_prefill_widths"].append(width)
                if not result["packed_mtp_verify_skipped"]:
                    result["packed_mtp_verify_widths"].append(width)
        result["packed_mtp_prefill_prompt_lengths"] = sorted(set(result["packed_mtp_prefill_prompt_lengths"]))
        result["packed_mtp_verify_prompt_lengths"] = sorted(set(result["packed_mtp_verify_prompt_lengths"]))
        return result

    def configure_dms(self, config) -> None:
        """Bind either a compact DMS config or a sidecar metadata path."""
        if getattr(self, "_prepared_kv_signature", None) is not None:
            raise RuntimeError("DMS must be configured before resident preparation")
        if isinstance(config, str):
            self.dms_metadata_path = config
            self.dms_config = None
        else:
            self.dms_metadata_path = config.metadata_path
            self.dms_config = config

    @_target_arch_scoped
    def create_resident_model_runner(
        self,
        *,
        capacity: int | None = None,
    ) -> "Qwen35GGUFResidentModelRunner":
        """Create the single scheduler-facing GGUF model owner for this generator."""

        if self.ar_stream_decode is True and not self._ar_packed_decode_enabled():
            raise NotImplementedError(
                "resident scalar stream decode requires disjoint execution and sample buffers; "
                "resident slot views share these buffers. Use ar_stream_decode=False for "
                "serial decode or enable ar_packed_decode for packed decode"
            )
        if getattr(self, "dms_config", None) is not None:
            if capacity not in (None, 1):
                raise ValueError("DMS compact serving requires max_active_requests=1")
            from hipengine.generation.qwen35_gguf_dms import Qwen35GGUFDMSModelRunner
            runner = Qwen35GGUFDMSModelRunner(self, capacity=1)
            self._resident_model_runner = runner
            return runner
        runner = Qwen35GGUFResidentModelRunner(
            self,
            capacity=(
                _GGUF_RESIDENT_MODEL_LOOP_DEFAULT_CAPACITY
                if capacity is None
                else int(capacity)
            ),
        )
        # The server's resident-session lookups (context reporting, KVCache
        # summary, /ready payloads) resolve the owner from the generator. Keep
        # the newest owner reachable rather than requiring the caller to thread
        # it back through.
        self._resident_model_runner = runner
        return runner

    def _get_shared_runner(self) -> Qwen35GGUFFullStackRunner:
        runner = getattr(self, "_shared_runner", None)
        if runner is not None:
            return runner
        lock = getattr(self, "_shared_runner_lock", None)
        if lock is None:
            self._shared_runner_lock = threading.Lock()
            lock = self._shared_runner_lock
        with lock:
            runner = getattr(self, "_shared_runner", None)
            if runner is None:
                runner = Qwen35GGUFFullStackRunner(
                    self.model_path, backend=self.backend,
                    execution_routes=(("eager", "native_rows", "native_graph")
                                      if getattr(self, "native_batch_decode", False) else ("eager",)),
                    dense_flag_overrides=_gguf_serving_width_dense_flag_overrides(
                        getattr(self, "_serving_capacity_bound", None)
                    ),
                    token_embedding_placement="auto",
                    **self._target_short_attention_session_kwargs(),
                    target_fp16_recurrent_state=getattr(
                        self,
                        "target_fp16_recurrent_state",
                        None,
                    ),
                    target_verifier_prefill_gdn_capture=getattr(
                        self,
                        "target_verifier_prefill_gdn_capture",
                        None,
                    ),
                    target_router_f32w_coop=getattr(
                        self,
                        "target_router_f32w_coop",
                        None,
                    ),
                    target_router_f32w_persistent_counter=getattr(
                        self,
                        "target_router_f32w_persistent_counter",
                        None,
                    ),
                    target_q8_t16_rowtile_all=getattr(
                        self,
                        "target_q8_t16_rowtile_all",
                        None,
                    ),
                    target_verify_f32_residual=getattr(
                        self,
                        "target_verify_f32_residual",
                        None,
                    ),
                    target_verify_f32_post_norm=getattr(
                        self,
                        "target_verify_f32_post_norm",
                        None,
                    ),
                    target_q4_t16_dual_silu_r28=getattr(
                        self,
                        "target_q4_t16_dual_silu_r28",
                        None,
                    ),
                )
                self._shared_runner = runner
            return runner

    def declare_serving_capacity(self, max_active_requests: int | None) -> None:
        """Bound the resident request width before the shared weights load.

        An unpinned capacity is chosen by ``automatic_serving_capacity``,
        which never exceeds the resident loop default.
        """

        if getattr(self, "_shared_runner", None) is not None:
            return
        self._serving_capacity_bound = (
            int(_GGUF_RESIDENT_MODEL_LOOP_DEFAULT_CAPACITY)
            if max_active_requests is None
            else int(max_active_requests)
        )

    def _prepared_shared_runner(self) -> Qwen35GGUFFullStackRunner | None:
        return getattr(self, "_shared_runner", None)

    def _ensure_shared_pools(self) -> None:
        if not hasattr(self, "_shared_session_pool"):
            self._shared_session_pool = {}
        if not hasattr(self, "_shared_session_pool_lock"):
            self._shared_session_pool_lock = threading.Lock()
        if not hasattr(self, "_shared_mtp_draft_pool"):
            self._shared_mtp_draft_pool = {}
        if not hasattr(self, "_shared_mtp_draft_pool_lock"):
            self._shared_mtp_draft_pool_lock = threading.Lock()
        if not hasattr(self, "_shared_mtp_nextn_weights"):
            self._shared_mtp_nextn_weights = {}

    def _packed_workspace_lease_needed(self, *, max_batch_size: int) -> bool:
        """Mirror ``configure_engine_loop``'s packed-KV lease decision.

        The lease is an execution workspace floor, separate from request
        concurrency. The capacity estimate has to know about it before the pool exists, so the
        decision is reproduced here from the same inputs. The policy lives on the
        resident model runner, not on the generator, so it is read from there.
        While that runner has not resolved its engine-loop policy yet the lease
        is assumed: promising context the pool will later need is the failure
        that costs an OOM.
        """

        if int(max_batch_size) > 1:
            return True
        if os.environ.get("HIPENGINE_GGUF_PACKED_KV_LEASE", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return True
        config = self._sizing_loop_config()
        if config is None:
            return True
        if self._sizing_prefix_cache_mode() != "off":
            return True
        policy = (
            str(getattr(config, "speculative_mtp_serving", "auto") or "auto")
            .strip()
            .lower()
            .replace("-", "_")
        )
        return policy != "off"

    def scratch_probe_capacity_estimate(self, *, max_prompt_tokens: int) -> Any | None:
        """Price a release-only scratch probe session, not a request session."""
        prompt_len = max(1, min(128, int(max_prompt_tokens)))
        return self.resident_capacity_estimate(
            max_batch_size=1, requested_context_tokens=max(256, prompt_len + 3),
        )

    def resident_capacity_estimate(
        self,
        *,
        max_batch_size: int = 1,
        requested_context_tokens: int | None = None,
    ) -> Any | None:
        """Price one resident session against current free HIP memory.

        This is the per-session price a caller multiplies by the number of sessions it
        holds at once. The startup scratch probe is that caller: it acquires one session
        per probe slot, and each of those sessions preallocates its own KV pages and
        packed workspace lease.

        Returns ``None`` when the route cannot be priced (no HIP runtime, fake runner).
        """

        try:
            shared_runner = self._get_shared_runner()
        except Exception as exc:  # noqa: BLE001 - best-effort sizing read
            _LOGGER.debug("GGUF resident capacity estimate unavailable: %s", exc)
            return None
        return self._resident_capacity_estimate(
            shared_runner,
            max_batch_size=max(1, int(max_batch_size)),
            defer_kv_allocation=False,
            requested_context_tokens=requested_context_tokens,
        )

    def _resident_capacity_estimate(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        max_batch_size: int,
        defer_kv_allocation: bool,
        requested_context_tokens: int | None,
    ) -> Any | None:
        """Price the resident GGUF footprint against current free HIP memory.

        Returns ``None`` when the inputs a real session needs are unavailable
        (fake runners in unit tests, no HIP runtime). Auto-sizing is best-effort
        and must never turn a working fixed-context path into a failure.
        """

        weights = getattr(shared_runner, "weights", None)
        cfg = getattr(weights, "config", None)
        runtime = getattr(shared_runner, "runtime", None)
        mem_get_info = getattr(runtime, "mem_get_info", None)
        if cfg is None or not callable(mem_get_info):
            return None
        dms_requested = getattr(self, "dms_metadata_path", None) is not None
        # DMS serving runs singleton NextN MTP too, so it pays for the draft.
        mtp_sized = (
            (bool(defer_kv_allocation) or dms_requested)
            and self._mtp_serving_enabled_for_sizing()
        )
        if mtp_sized:
            # The draft block is context-independent: load it before reading
            # free memory so it is measured, not modelled, and every provider
            # shape borrows this one copy.
            try:
                self._shared_dense_mtp_nextn_weights(
                    shared_runner,
                    runtime=runtime,
                    hot_vocab_path=self._mtp_hot_vocab_path(),
                )
            except Exception as exc:  # noqa: BLE001 - MTP reports its own failure later
                _LOGGER.warning("GGUF MTP draft weights unavailable for sizing: %s", exc)
                mtp_sized = False
        try:
            free_bytes, _total_bytes = mem_get_info()
            hidden_size = int(shared_runner.hidden_size)
            ffn_size = int(shared_runner.ffn_size)
            q_width = int(shared_runner.q_width)
            kv_width = int(shared_runner.kv_width)
            linear_qkv_width = int(shared_runner.linear_qkv_width)
        except Exception as exc:  # noqa: BLE001 - best-effort sizing probe
            _LOGGER.debug("GGUF automatic context sizing unavailable: %s", exc)
            return None
        signature = (
            getattr(self, "_prepared_kv_signature", None)
            or getattr(self, "_pending_sizing_kv_signature", None)
            or ("bf16", "uniform", "fp16", "per_token_head")
        )
        storage, storage_layout, scale_dtype, granularity = (str(part) for part in signature)
        configured_budget_mib = getattr(self, "_kv_pool_memory_budget_mib", None)
        if configured_budget_mib is not None:
            free_bytes = min(
                int(free_bytes),
                int(configured_budget_mib) * 1024**2
                + _gguf_auto_context_reserve_bytes(),
            )
        model_max = int(getattr(cfg, "context_length", 0) or 0)
        requested = int(requested_context_tokens or 0) or model_max or _GGUF_AUTO_CONTEXT_BLOCK_SIZE
        qualified = _admitted_no_mirror_int8_capability(
            getattr(self, "kv_capability_provenance", None)
        )
        full_attention_layers = sum(
            1 for layer_type in getattr(cfg, "layer_types", ()) if layer_type == FULL_ATTENTION
        )

        def _layer_indices(max_positions: int) -> tuple[int, ...]:
            if qualified:
                return ()
            return _gguf_int8_bf16_full_attention_layer_indices(
                kv_storage_dtype=DType.parse(storage),
                max_positions=int(max_positions),
                full_attention_layers=int(full_attention_layers),
            )

        try:
            route_terms = self._capacity_route_terms(
                shared_runner,
                storage=storage,
                qualified=qualified,
                serving_capacity=int(max_batch_size),
                server_pool=bool(defer_kv_allocation) and not dms_requested,
                mtp_sized=mtp_sized,
            )
            if dms_requested:
                route_terms = self._dms_layer_outer_capacity_terms(
                    shared_runner, route_terms, mtp_sized=mtp_sized,
                )
            # Probe once so a runner the dry run cannot size degrades here.
            for key in ("prefill_workspace_bytes_resolver", "speculative_bytes_resolver"):
                resolver = route_terms.get(key)
                if resolver is not None:
                    resolver(_GGUF_AUTO_CONTEXT_BLOCK_SIZE * 4)
        except Exception as exc:  # noqa: BLE001 - keep the flat model as the floor
            _LOGGER.warning(
                "GGUF capacity route terms unavailable (%s); using flat transient pricing",
                exc,
            )
            route_terms = {
                "transient_bytes_per_token": _gguf_auto_context_transient_bytes_per_token(),
                "transient_fixed_bytes": _gguf_auto_context_transient_fixed_bytes(),
            }
        try:
            estimate = estimate_qwen35_gguf_kv_capacity(
                cfg,
                available_bytes=int(free_bytes),
                requested_context_tokens=int(requested),
                hidden_size=hidden_size,
                ffn_size=ffn_size,
                q_width=q_width,
                kv_width=kv_width,
                linear_qkv_width=linear_qkv_width,
                fp16_recurrent_state=bool(getattr(shared_runner, "fp16_recurrent_state", False)),
                # Elastic request KV is priced per request; the eager workspace
                # and the resident scratch's per-slot recurrent state are held
                # for the entire serving capacity.
                max_batch_size=int(max_batch_size) if defer_kv_allocation else 1,
                # Compact DMS owns its store outside target scratch; neither
                # a dense source nor a global request pool is allocated.
                kv_request_slots=0 if dms_requested else 1,
                workspace_lease_slots=int(max_batch_size),
                kv_storage_dtype=storage,
                kv_storage_layout=storage_layout,
                kv_scale_dtype=scale_dtype,
                kv_scale_granularity=granularity,
                int8_kv_no_mirror_qualified=qualified,
                int8_bf16_layer_indices_resolver=_layer_indices,
                allocate_kv_cache=not dms_requested and not bool(defer_kv_allocation),
                workspace_lease_needed=not dms_requested and self._packed_workspace_lease_needed(
                    max_batch_size=int(max_batch_size)
                ),
                reserve_bytes=_gguf_auto_context_reserve_bytes(),
                **{key: value for key, value in route_terms.items() if not key.startswith("_")},
            )
        except Exception as exc:  # noqa: BLE001 - best-effort sizing probe
            _LOGGER.debug("GGUF automatic context sizing unavailable: %s", exc)
            return None
        if (
            mtp_sized
            and hasattr(estimate, "allocatable_context_tokens")
            and self._mtp_hot_vocab_choice_pending()
        ):
            fits = int(estimate.allocatable_context_tokens) >= int(requested)
            if fits or not self._drop_mtp_hot_vocab(
                shared_runner,
                runtime=runtime,
                context_tokens=int(estimate.allocatable_context_tokens),
                target_tokens=int(requested),
            ):
                self._mtp_hot_vocab_choice = (self._mtp_hot_vocab_path(),)
                return estimate
            return self._resident_capacity_estimate(
                shared_runner,
                max_batch_size=max_batch_size,
                defer_kv_allocation=defer_kv_allocation,
                requested_context_tokens=requested_context_tokens,
            )
        return estimate

    def _mtp_hot_vocab_path(self) -> str | None:
        """Hot-vocabulary selection the NextN draft uses on this generator."""

        choice = getattr(self, "_mtp_hot_vocab_choice", None)
        if choice is not None:
            return choice[0]
        return _gguf_mtp_hot_vocab_setting(
            str(getattr(self, "execution_profile", "strict")),
            getattr(self, "mtp_hot_vocab", None),
        )

    def _mtp_hot_vocab_choice_pending(self) -> bool:
        """The packaged default is undecided: no env choice and not yet sized."""

        return (
            getattr(self, "_mtp_hot_vocab_choice", None) is None
            and getattr(self, "mtp_hot_vocab", None) is None
            and self._mtp_hot_vocab_path() == "auto"
        )

    def _drop_mtp_hot_vocab(
        self,
        runner: Any,
        *,
        runtime: Any,
        context_tokens: int,
        target_tokens: int,
    ) -> bool:
        """Trade the draft's hot-vocabulary head for context on a full GPU.

        The head is a decode-speed cache (the draft can score the full output
        head instead); when the context it would cost is needed, free it and
        keep the draft block. Returns False when there is no head to free.
        """

        self._ensure_shared_pools()
        key = (int(id(runtime)), "auto")
        with self._shared_mtp_draft_pool_lock:
            weights = self._shared_mtp_nextn_weights.get(key)
            if weights is None or getattr(weights, "hot_vocab", None) is None:
                return False
            if any(pool_key[-1] == "auto" for pool_key in self._shared_mtp_draft_pool):
                # A provider already borrows the head; keep it.
                return False
            hot_vocab = weights.hot_vocab
            freed = int(
                getattr(getattr(hot_vocab.lm_head.allocation("tiles"), "buffer", None), "nbytes", 0)
                or 0
            )
            hot_vocab.free(runtime=runtime)
            del self._shared_mtp_nextn_weights[key]
            self._shared_mtp_nextn_weights[(int(id(runtime)), None)] = dataclasses.replace(
                weights, hot_vocab=None
            )
        self._mtp_hot_vocab_choice = (None,)
        _LOGGER.info(
            "MTP draft vocabulary cache off: the %d-token context is below the "
            "%d-token target, so its %.2f GiB goes to context "
            "(mtp_hot_vocab='auto' keeps it)",
            int(context_tokens),
            int(target_tokens),
            freed / 1024**3,
        )
        return True

    def _dms_layer_outer_capacity_terms(self, runner, terms, *, mtp_sized):
        """Price compact serving, including the uncompressed decode allowance.

        Use a full-retention slot bound: a short prompt may request almost the
        whole context as output, even when prompt compression is exact-budget.
        Do not assume a typical output length or threshold-mode compression.
        """
        from hipengine.runtime.qwen35_gguf_runner import (
            _gguf_aotriton_head_major_kv_scratch_nbytes,
            _gguf_bulk_prefill_hidden_plane_count,
            _gguf_prefill_hidden_buffer_count,
            _gguf_prefill_scratch_nbytes,
        )

        cfg = runner.weights.config
        layers = sum(kind == FULL_ATTENTION for kind in cfg.layer_types)
        heads, queries = int(cfg.head_count_kv), int(cfg.head_count)
        dim, hidden = int(cfg.key_length), int(runner.hidden_size)
        signature = (getattr(self, "_prepared_kv_signature", None)
                     or getattr(self, "_pending_sizing_kv_signature", None) or ("bf16",))
        slot_bytes = 2 * dim + 13 if signature[0] == "int8_per_token_head" else 4 * dim + 5
        budget = self._mtp_candidate_budget() if mtp_sized else 0
        prefill_rows = _capacity_prefill_rows_resolver(runner)
        retention = self._dms_exact_budget_retention()

        def workspace(positions):
            n = int(positions)
            rows = prefill_rows(n)
            planes = _gguf_bulk_prefill_hidden_plane_count(
                plan_mode=None, dms_prefill_mode="layer_outer",
                geometry_plane_count=_gguf_prefill_hidden_buffer_count(runner, rows=rows),
            )
            # Compact slots hold the context's retained rows plus the serving
            # verifier's extra allowance; outputs are clamped to fit that store
            # (``scheduler_max_new_tokens_for_prompt``). Without an exact-budget
            # bound every position may be retained. Positions/eviction/scales
            # are payload.
            retained = (
                n if retention is None
                else _dms_exact_budget_retained_rows(n, window=retention[0], ratio=retention[1])
            )
            per_head = retained + max(1, budget) + 1
            compact = layers * (heads * per_head * slot_bytes + 12 * heads)
            pack_rows = min(n, 4096)
            staging = (pack_rows + 1) * heads * (4 * dim + 1) + 12 + 16 * heads + 8 * queries * dim
            projectors = 4 * layers * heads * (hidden + 1)
            decisions = 5 * layers * n * heads + layers * heads + 4 * heads
            oracle = 4 * n * heads * dim
            # DMS verification uses the serial exact route: one split row,
            # shared across layers, not candidate-width scratch per layer.
            split = 4 * queries * ((per_head + 255) // 256) * (dim + 2)
            norm = 2 * min(n, 4096) * hidden if mtp_sized else 0
            head_major_bytes = _gguf_aotriton_head_major_kv_scratch_nbytes(
                backend=runner.backend, capacity_tokens=n,
                kv_width=int(runner.kv_width),
            )
            bulk = (int(_gguf_prefill_scratch_nbytes(runner, rows=rows, capacity=n))
                    + n * (planes * hidden * 2 + 8) + oracle + head_major_bytes)
            # Each completed compact layer is host-staged during pass two.
            # The complete device store is restored only after bulk/oracle
            # release, so these are separate peaks, not additive lifetimes.
            pack_peak = bulk + compact // max(1, layers)
            restored_peak = compact + split
            return (max(pack_peak, restored_peak) + staging
                    + projectors + decisions + norm)

        return {**terms, "prefill_workspace_bytes_resolver": workspace,
                "transient_bytes_resolver": (
                    None if os.environ.get(_GGUF_AUTO_CONTEXT_TRANSIENT_KIB_ENV)
                    else lambda positions: 0
                )}

    def _dms_exact_budget_retention(self) -> tuple[int, int] | None:
        """``(window, ratio)`` when the DMS sidecar bounds retention exactly."""

        cached = self.__dict__.get("_dms_retention_cache")
        if cached is not None:
            return cached[0]
        retention = None
        path = getattr(self, "dms_metadata_path", None)
        if path is not None:
            try:
                from hipengine.kvcache.dms import load_dms_retrofit_config

                config = load_dms_retrofit_config(self.model_path, metadata_path=path)
                if str(config.prefill_selection_mode) == "exact_budget":
                    retention = (int(config.window_size), int(config.target_compression_ratio))
            except Exception as exc:  # noqa: BLE001 - full retention is the safe bound
                _LOGGER.warning("DMS retention bound unavailable (%s); sizing full retention", exc)
        self.__dict__["_dms_retention_cache"] = (retention,)
        return retention

    def dms_output_token_cap(self, prompt_tokens: int) -> int | None:
        """Most output tokens a DMS request with this prompt can keep.

        The compact store is sized for the served context's retained rows, so
        a short prompt cannot also retain a near-context-length output.
        ``None`` when retention is unbounded or the context is unresolved.
        """

        retention = self._dms_exact_budget_retention()
        context = (
            getattr(self, "_prepared_max_sequence_length", None)
            or getattr(self, "_auto_resolved_max_sequence_length", None)
        )
        if retention is None or not context:
            return None
        window, ratio = retention
        store = _dms_exact_budget_retained_rows(int(context), window=window, ratio=ratio)
        held = _dms_exact_budget_retained_rows(int(prompt_tokens), window=window, ratio=ratio)
        return max(1, store - held)

    def kv_pool_execution_reserve_bytes(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        max_positions: int,
        serving_capacity: int,
    ) -> int | None:
        """Plain allocations the server makes after its KV pool exists.

        The pool fixes its admission budget from free memory when it is
        created, so it must leave room for what the capacity model priced
        outside the pool: packed execution scratch, the prefill transient, the
        speculative draft footprint, and the untracked-memory reserve. ``None``
        when the route cannot be priced (the pool keeps its fixed reserve).
        """

        signature = getattr(self, "_prepared_kv_signature", None) or ("bf16",)
        try:
            terms = self._capacity_route_terms(
                shared_runner,
                storage=str(signature[0]),
                qualified=_admitted_no_mirror_int8_capability(
                    getattr(self, "kv_capability_provenance", None)
                ),
                serving_capacity=int(serving_capacity),
                server_pool=True,
                mtp_sized=self._mtp_serving_enabled_for_sizing(),
            )
            positions = int(max_positions)
            # Part of the untracked reserve materializes while the session is
            # built (sub-4 MiB buffers, allocator padding), before the pool
            # reads free memory; leave only the rest for after it.
            reserve = max(
                0,
                _gguf_auto_context_reserve_bytes() - _GGUF_PRE_POOL_UNTRACKED_BYTES,
            )
            for key in (
                "_packed_scratch_bytes_resolver",
                "transient_bytes_resolver",
                "speculative_bytes_resolver",
            ):
                resolver = terms.get(key)
                if resolver is not None:
                    reserve += int(resolver(positions))
            if terms.get("transient_bytes_resolver") is None:
                reserve += int(terms["transient_bytes_per_token"]) * positions
            return reserve + int(terms.get("transient_fixed_bytes", 0) or 0)
        except Exception as exc:  # noqa: BLE001 - the pool keeps its fixed reserve
            _LOGGER.warning("GGUF KV pool execution reserve unavailable: %s", exc)
            return None

    def _sizing_loop_config(self) -> Any | None:
        """The engine-loop policy sizing should assume: pending, then bound."""

        pending = getattr(self, "_pending_sizing_loop_config", None)
        if pending is not None:
            return pending
        owner = getattr(self, "_resident_model_runner", None)
        return getattr(owner, "_engine_loop_config", None)

    def _sizing_prefix_cache_mode(self) -> str:
        if getattr(self, "_pending_sizing_loop_config", None) is None:
            owner = getattr(self, "_resident_model_runner", None)
            bound = getattr(owner, "_prefix_cache_mode", None)
            if bound is not None:
                return str(bound)
        config = self._sizing_loop_config()
        return resolve_prefix_cache_mode(getattr(config, "prefix_cache", "radix"))

    def automatic_serving_capacity(
        self,
        engine_loop_config: Any,
        *,
        max_sequence_length: int | None = None,
    ) -> int | None:
        """Serving capacity for an unpinned ``max_active_requests``.

        Each resident slot pins its own recurrent state, packed execution
        state, prefix snapshots and, with MTP, verify rows, so on a small card
        capacity competes directly with context. Pick the largest capacity in
        (default, 2, 1) whose priced footprint still serves a usable context:
        the pinned context when there is one, otherwise
        ``_GGUF_AUTO_CAPACITY_MIN_CONTEXT_TOKENS`` (or the model maximum when
        that is shorter). ``None`` when the route cannot be priced.
        """

        try:
            shared_runner = self._get_shared_runner()
        except Exception as exc:  # noqa: BLE001 - sizing is best-effort
            _LOGGER.debug("GGUF automatic serving capacity unavailable: %s", exc)
            return None
        hint = getattr(self, "request_kv_policy_hint", None)
        pending_signature = None
        if getattr(self, "_prepared_kv_signature", None) is None and hint:
            # Size against the KV policy the server published without locking it.
            # ``kv_storage`` names a layout as well as a dtype, so resolve it
            # through the policy resolver that produces the locked signature
            # instead of parsing the raw name as a storage dtype.
            storage, scale_dtype, granularity = (str(part) for part in tuple(hint)[:3])
            resolved = resolve_kv_policy(
                storage,
                scale_dtype=scale_dtype,
                scale_granularity=granularity,
            )
            pending_signature = (
                resolved.storage_dtype.value,
                resolved.storage_layout,
                resolved.scale_dtype.value,
                resolved.scale_granularity,
            )
        cfg = shared_runner.weights.config
        model_max = int(getattr(cfg, "context_length", 0) or 0) or None
        floor = (
            int(max_sequence_length)
            if max_sequence_length is not None
            else min(_GGUF_AUTO_CAPACITY_MIN_CONTEXT_TOKENS, model_max or _GGUF_AUTO_CAPACITY_MIN_CONTEXT_TOKENS)
        )
        default = int(_GGUF_RESIDENT_MODEL_LOOP_DEFAULT_CAPACITY)
        candidates = [default] + [value for value in (2, 1) if value < default]
        self._pending_sizing_loop_config = engine_loop_config
        self._pending_sizing_kv_signature = pending_signature
        try:
            for capacity in candidates:
                estimate = self._resident_capacity_estimate(
                    shared_runner,
                    max_batch_size=capacity,
                    defer_kv_allocation=True,
                    requested_context_tokens=None,
                )
                if estimate is None:
                    return None
                if int(estimate.allocatable_context_tokens) >= floor:
                    break
        finally:
            self._pending_sizing_loop_config = None
            self._pending_sizing_kv_signature = None
        if capacity != default:
            _LOGGER.info(
                "GGUF serving capacity: %d request(s) in flight keeps a %d-token "
                "context on this GPU (capacity %d would not); pass "
                "--max-active-requests to choose explicitly",
                capacity,
                int(estimate.allocatable_context_tokens),
                default,
            )
        return capacity

    def _mtp_serving_enabled_for_sizing(self) -> bool:
        """Whether the server will build MTP draft providers for this model."""

        if not bool(getattr(self, "supports_speculative_mtp", False)):
            return False
        config = self._sizing_loop_config()
        policy = (
            str(getattr(config, "speculative_mtp_serving", "auto") or "auto")
            .strip()
            .lower()
            .replace("-", "_")
        )
        return policy != "off"

    def _capacity_route_terms(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        storage: str,
        qualified: bool,
        serving_capacity: int,
        server_pool: bool,
        mtp_sized: bool,
    ) -> dict[str, Any]:
        """Price what the serving route allocates after the free-memory reading.

        Every term is computed from the allocators' own arithmetic: the bulk
        and packed prefill scratch from their shared allocation plan, the packed
        linear state and verify state rows from geometry, the INT8 prefill
        transient from the lifetime planner, and the draft sessions from the
        resident scratch plan. Explicit transient env overrides keep their
        flat per-token meaning.
        """

        from hipengine.runtime.qwen35_gguf_planning import (
            _GGUF_INT8_SHORT_BF16_MIRROR_MAX_POSITIONS,
            _full_stack_scratch_plan,
        )
        from hipengine.runtime.qwen35_gguf_runner import (
            _gguf_aotriton_head_major_kv_scratch_nbytes,
            _gguf_gapped_head_major_capacity,
            _gguf_gapped_slot_local_fast_route_available,
            _gguf_packed_state_linear_bytes,
            _gguf_prefill_hidden_buffer_count,
            _gguf_prefill_scratch_nbytes,
            _int8_layer_outer_hidden_alias_enabled,
            _plan_gguf_int8_prefill_lifetime,
        )

        cfg = shared_runner.weights.config
        kv_storage = DType.parse(storage)
        capacity = max(1, int(serving_capacity))
        bulk_rows = _capacity_prefill_rows_resolver(shared_runner)

        def packed_scratch(max_positions: int) -> int:
            # Packed execution scratch; its position capacity follows the
            # longest live request.
            if not server_pool:
                return 0
            return _gguf_prefill_scratch_nbytes(
                shared_runner,
                rows=max(bulk_rows(max_positions), 128),
                capacity=max_positions,
                segments=capacity,
            )

        full_layers = sum(1 for kind in cfg.layer_types if kind == FULL_ATTENTION)

        def lifetime_plan(max_positions: int):
            if kv_storage != DType.INT8_PER_TOKEN_HEAD:
                return None
            rows = bulk_rows(max_positions)
            return _plan_gguf_int8_prefill_lifetime(
                kv_storage_dtype=kv_storage,
                max_positions=int(max_positions),
                scratch_rows=rows,
                hidden_size=int(shared_runner.hidden_size),
                head_count_kv=int(cfg.head_count_kv),
                key_length=int(cfg.key_length),
                full_attention_layers=full_layers,
                bf16_full_attention_layers=0,
                has_bf16_mirror=(
                    not qualified
                    and int(max_positions) <= _GGUF_INT8_SHORT_BF16_MIRROR_MAX_POSITIONS
                ),
                hidden_buffer_count=_gguf_prefill_hidden_buffer_count(shared_runner, rows=rows),
            )

        prefix_mode = self._sizing_prefix_cache_mode()
        snapshot_bytes = 0
        if server_pool and prefix_mode != "off":
            # Prefix snapshots clone one slot's hybrid state: up to ``capacity``
            # transient captures plus the retained set within its byte budget,
            # and one more while a new capture exists before the trim runs.
            per_snapshot = _gguf_packed_state_linear_bytes(shared_runner, slot_count=1)
            retained = min(
                _gguf_prefix_retained_snapshot_limit(capacity) * per_snapshot,
                _gguf_prefix_retained_state_bytes_limit(),
            )
            snapshot_bytes = (capacity + 1) * per_snapshot + retained

        def checkpoint_bytes(max_positions: int) -> int:
            plan = lifetime_plan(max_positions)
            if (
                not server_pool or plan is None
                or plan.mode != "layer_outer_shared_oracle"
            ):
                return 0
            # A single-slot server suspends in place: nothing else can run on
            # the batch owner, so no checkpoint is allocated.
            if int(capacity) <= 1:
                return 0
            # Long prompts resume one session at a time. Each suspended
            # request saves its live hidden plane and one slot's state.
            slots = 1 if int(max_positions) > 1024 else capacity
            return capacity * (
                int(max_positions) * int(shared_runner.hidden_size) * 2
                + _gguf_packed_state_linear_bytes(shared_runner, slot_count=slots)
            )

        def gapped_scratch(max_positions: int) -> int:
            if (
                not server_pool or kv_storage != DType.BF16
                or not _gguf_gapped_slot_local_fast_route_available(
                    backend=shared_runner.backend, context_tokens=max_positions,
                    kv_width=int(shared_runner.kv_width),
                )
            ):
                return 0
            # Each slot may retain its own demand-grown pair. Price the new
            # rounded pair as well as a previous bucket during replacement.
            rounded = _gguf_gapped_head_major_capacity(
                context_tokens=max_positions, kv_width=int(shared_runner.kv_width),
            )
            return 2 * capacity * rounded * int(shared_runner.kv_width) * 4

        def post_pool_workspace(max_positions: int) -> int:
            return (
                packed_scratch(max_positions) + snapshot_bytes
                + checkpoint_bytes(max_positions) + gapped_scratch(max_positions)
            )

        # The packed verify linear state is charged against the KV pool's own
        # budget (``reserve_resident_bytes``), so it is priced here but kept
        # out of the pool's execution reserve, which would charge it twice.
        packed_linear_state = (
            _gguf_packed_state_linear_bytes(shared_runner, slot_count=capacity)
            if server_pool else 0
        )

        def prefill_workspace(max_positions: int) -> int:
            total = _gguf_prefill_scratch_nbytes(
                shared_runner, rows=bulk_rows(max_positions), capacity=max_positions
            )
            total += _gguf_aotriton_head_major_kv_scratch_nbytes(
                backend=shared_runner.backend, capacity_tokens=max_positions,
                kv_width=int(shared_runner.kv_width),
            )
            plan = lifetime_plan(max_positions)
            if plan is not None and plan.mode == "layer_outer_shared_oracle":
                # The bulk workspace allocates the layer-outer hidden owner at
                # session construction, at full capacity.
                # Preserve the planner's execution choice, but price physical
                # storage: the allocator can alias its two logical planes.
                hidden_bytes = int(plan.layer_outer_hidden_bytes)
                if _int8_layer_outer_hidden_alias_enabled():
                    hidden_bytes = int(max_positions) * int(shared_runner.hidden_size) * 2
                total += hidden_bytes + int(plan.layer_outer_token_bytes)
            return total + post_pool_workspace(max_positions) + packed_linear_state

        def prefill_transient(max_positions: int) -> int:
            # BF16 prefill writes request KV directly; its hidden planes are
            # chunk-sized and already in the bulk workspace.
            plan = lifetime_plan(max_positions)
            if plan is None or plan.mode == "bf16_mirror":
                return 0
            if plan.mode == "chunk_outer_layer_local_oracles":
                return int(plan.layer_local_oracle_bytes)
            # Streamed MTP prompts run layer-outer too: the executor publishes
            # each round's final rows to the draft provider's sink.
            # Layer-outer: the shared pair plus the packed slab's pairs.
            return int(3 * plan.oracle_pair_bytes)

        speculative = None
        if mtp_sized:
            per_verify_row = _gguf_packed_state_linear_bytes(shared_runner, slot_count=1)
            budget = self._mtp_candidate_budget()
            width = 1
            for physical in (2, 8):
                if physical <= capacity:
                    width = physical
            draft_fields = {
                "block_count": 1,
                "declared_block_count": 1,
                "ignored_block_ids": (),
                "layer_types": (FULL_ATTENTION,),
            }
            draft_cfg = (
                replace(cfg, **draft_fields)
                if dataclasses.is_dataclass(cfg)
                else SimpleNamespace(**{**vars(cfg), **draft_fields})
            )
            from hipengine.runtime.qwen35_gguf_nextn import _NEXTN_BATCH_PREFILL_SCRATCH_ROWS

            draft_runner = SimpleNamespace(
                weights=SimpleNamespace(
                    config=draft_cfg,
                    geometry=None,
                    file_type_name=None,
                ),
                backend=shared_runner.backend,
                hidden_size=shared_runner.hidden_size,
                ffn_size=shared_runner.ffn_size,
                q_width=shared_runner.q_width,
                kv_width=shared_runner.kv_width,
                linear_qkv_width=shared_runner.linear_qkv_width,
                ssm_value_dim=shared_runner.ssm_value_dim,
                fp16_recurrent_state=bool(
                    getattr(shared_runner, "fp16_recurrent_state", False)
                ),
            )
            provider_shapes = sorted({1, width})

            def speculative(max_positions: int) -> int:
                total = width * (budget + 1) * per_verify_row
                for requests in provider_shapes:
                    draft_plan = _full_stack_scratch_plan(
                        draft_cfg,
                        hidden_size=int(shared_runner.hidden_size),
                        ffn_size=int(shared_runner.ffn_size),
                        q_width=int(shared_runner.q_width),
                        kv_width=int(shared_runner.kv_width),
                        linear_qkv_width=int(shared_runner.linear_qkv_width),
                        max_sequence_length=int(max_positions),
                        max_batch_size=int(requests),
                        allocate_kv_cache=True,
                        materialize=False,
                    )
                    total += int(draft_plan.dedicated_bytes)
                    # Bulk and packed-verify scratch at the draft row ceiling.
                    total += 2 * _gguf_prefill_scratch_nbytes(
                        draft_runner,
                        rows=_NEXTN_BATCH_PREFILL_SCRATCH_ROWS,
                        capacity=max_positions,
                    )
                return total

        transient_env = os.environ.get(_GGUF_AUTO_CONTEXT_TRANSIENT_KIB_ENV)
        fixed_env = os.environ.get(_GGUF_AUTO_CONTEXT_TRANSIENT_FIXED_MIB_ENV)
        return {
            "transient_bytes_per_token": _gguf_auto_context_transient_bytes_per_token(),
            "transient_bytes_resolver": None if transient_env else prefill_transient,
            "transient_fixed_bytes": (
                _gguf_auto_context_transient_fixed_bytes() if fixed_env else 0
            ),
            "prefill_workspace_bytes_resolver": prefill_workspace,
            "speculative_bytes_resolver": speculative,
            # Internal: the plain (non-pool) allocations that follow pool
            # creation, for the pool's execution reserve.
            "_gapped_scratch_bytes_resolver": gapped_scratch,
            "_packed_scratch_bytes_resolver": post_pool_workspace,
            # ``configure_engine_loop`` caps the pool's idle floor at one
            # full-context request, which the KV term already prices.
            "kv_pool_floor_pages": 0,
            # No served single-request route grows full-context packed planes:
            # long prompts prefill slot-local, c1 MTP verifies through the
            # native target cycle, and a short continuation on a cached prefix
            # stays within the eager lease (measured on BF16 and INT8, MTP on
            # and off). Wider packed geometry leases idle pool pages first.
            "private_workspace_slots": 0,
        }

    def _auto_context_cache_key(
        self, *, max_batch_size: int, defer_kv_allocation: bool
    ) -> tuple[int, bool]:
        return (max(1, int(max_batch_size)), bool(defer_kv_allocation))

    def _record_auto_context_selection(
        self,
        *,
        max_batch_size: int,
        defer_kv_allocation: bool,
        context_tokens: int,
        estimate: Any | None = None,
    ) -> None:
        """Remember a resolved context and keep the reported value conservative.

        The cache includes serving capacity because its eager workspace lease
        is pinned even when request KV pages come from the elastic pool.
        """

        key = self._auto_context_cache_key(
            max_batch_size=max_batch_size,
            defer_kv_allocation=defer_kv_allocation,
        )
        self._auto_resolved_max_sequence_lengths[key] = int(context_tokens)
        current = self._auto_resolved_max_sequence_length
        self._auto_resolved_max_sequence_length = (
            int(context_tokens)
            if current is None
            else min(int(current), int(context_tokens))
        )
        if estimate is not None:
            self._auto_context_estimate = estimate

    def _resolve_auto_context(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        max_batch_size: int,
        defer_kv_allocation: bool,
    ) -> int | None:
        """Choose the resident context when the caller did not pin one.

        The selection is cached per serving capacity and allocation mode.
        Requests within one serving configuration share the same ceiling.
        """

        cached = self._auto_resolved_max_sequence_lengths.get(
            self._auto_context_cache_key(
                max_batch_size=max_batch_size,
                defer_kv_allocation=defer_kv_allocation,
            )
        )
        if cached is not None:
            return int(cached)
        if not _gguf_auto_context_enabled():
            return None
        estimate = self._resident_capacity_estimate(
            shared_runner,
            max_batch_size=max_batch_size,
            defer_kv_allocation=defer_kv_allocation,
            requested_context_tokens=None,
        )
        if estimate is None:
            return None
        selected = int(estimate.allocatable_context_tokens)
        if selected <= 0:
            raise MemoryError(
                "automatic GGUF resident context sizing found no allocatable context tokens; "
                "free GPU memory, use --kv-storage int8_per_token_head, or pin a smaller "
                "--max-context-tokens"
            )
        # Re-price at the selected context so the attached estimate describes the
        # decision that was taken (and its ``requested_context_tokens`` matches
        # the session) instead of the model-max probe used to find it. Nothing
        # has been allocated in between, so free memory is unchanged.
        settled = self._resident_capacity_estimate(
            shared_runner,
            max_batch_size=max_batch_size,
            defer_kv_allocation=defer_kv_allocation,
            requested_context_tokens=selected,
        )
        self._record_auto_context_selection(
            max_batch_size=max_batch_size,
            defer_kv_allocation=defer_kv_allocation,
            context_tokens=selected,
            estimate=estimate if settled is None else settled,
        )
        _LOGGER.info(
            "GGUF auto context: selected %d tokens (model max %s, allocatable %d, "
            "usable %.2f GiB after %.2f GiB reserve, ~%d B/token)",
            selected,
            "unknown" if estimate.model_max_context_tokens <= 0 else str(estimate.model_max_context_tokens),
            int(estimate.allocatable_context_tokens),
            int(estimate.usable_bytes) / 1024**3,
            int(estimate.reserve_bytes) / 1024**3,
            int(estimate.marginal_bytes_per_token),
        )
        return selected

    def _recalibrated_auto_context(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        failed_context: int,
        max_batch_size: int,
        defer_kv_allocation: bool,
    ) -> int:
        """Re-price after an allocation failure and give back extra headroom.

        The failed attempt is a hard upper bound, and the session constructor
        rolls its partial allocations back, so free memory here is real. Two
        cases are worth separating:

        * The re-priced model now claims less than what just failed. The model
          is tracking this machine, so trim its answer by a quarter and keep the
          context that is left.
        * The re-priced model still claims more than the allocator refused. Its
          transient term is not describing this machine, so halve instead of
          trimming, which converges inside the attempt budget.
        """

        block = _GGUF_AUTO_CONTEXT_BLOCK_SIZE
        candidate = int(failed_context)
        estimate = self._resident_capacity_estimate(
            shared_runner,
            max_batch_size=max_batch_size,
            defer_kv_allocation=defer_kv_allocation,
            requested_context_tokens=int(failed_context),
        )
        model_binds = False
        if estimate is not None:
            allocatable = int(estimate.allocatable_context_tokens)
            if 0 < allocatable < candidate:
                candidate = allocatable
                model_binds = True
        if model_binds:
            reduced = candidate * _GGUF_AUTO_CONTEXT_FALLBACK_NUMERATOR // _GGUF_AUTO_CONTEXT_FALLBACK_DENOMINATOR
        else:
            reduced = candidate // 2
        # The largest block-aligned context strictly below the one that just
        # failed. A failed context at or below one block has no smaller valid
        # context, so return it unchanged: the callers' ``next_context >=
        # context`` guard then terminates the retry. Flooring to a fixed block
        # here drove a real server through 256 -> 0 -> -2560; promoting a
        # sub-block pin to a full block would instead silently raise the user's
        # requested context.
        ceiling = ((int(failed_context) - 1) // block) * block
        if ceiling < block:
            return int(failed_context)
        reduced = max(block, (reduced // block) * block)
        return min(reduced, ceiling)

    def _construct_shared_session(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        max_sequence_length: int | None,
        max_batch_size: int,
        defer_kv_allocation: bool,
        use_wmma_prefill: bool | None,
        use_gemv_decode: bool | None,
    ) -> Qwen35GGUFResidentSession:
        """Construct a resident session, backing the context off if it OOMs.

        The capacity model is conservative but not exact. A failed allocation is
        rolled back by the session constructor, so the honest response is to
        recompute from the memory that is actually free and retry smaller rather
        than surface a bare HIP error during startup.
        """

        context = None if max_sequence_length is None else int(max_sequence_length)
        # ``HIPENGINE_GGUF_AUTO_CONTEXT=0`` is the full rollback: no automatic
        # sizing and no backoff, so an allocation failure stays fatal exactly as
        # it was before automatic sizing existed.
        attempts = _gguf_auto_context_attempts() if _gguf_auto_context_enabled() else 1
        for attempt in range(attempts):
            session_kwargs = {} if context is None else {"max_sequence_length": int(context)}
            try:
                session = Qwen35GGUFResidentSession(
                    self.model_path,
                    backend=self.backend,
                    runtime=shared_runner.runtime,
                    shared_runner=shared_runner,
                    use_wmma_prefill=use_wmma_prefill,
                    use_gemv_decode=use_gemv_decode,
                    defer_kv_allocation=bool(defer_kv_allocation),
                    max_batch_size=int(max_batch_size),
                    execution_routes=(
                        ("eager", "native_rows")
                        if int(max_batch_size) > 1 and self.native_batch_decode
                        else ("eager",)
                    ),
                    **self._prepared_session_kv_kwargs(),
                    **self._target_short_attention_session_kwargs(),
                    **self._target_verifier_rowtile_session_kwargs(),
                    **self._target_fp16_recurrent_state_session_kwargs(),
                    **self._target_verifier_prefill_gdn_capture_session_kwargs(),
                    **self._target_router_policy_session_kwargs(),
                    **self._target_q8_t16_rowtile_all_session_kwargs(),
                    **self._target_verify_f32_session_kwargs(),
                    **self._target_q4_t16_dual_silu_r28_session_kwargs(),
                    **session_kwargs,
                )
            except (HipError, MemoryError) as exc:
                if context is None or not _gguf_allocation_failure(exc):
                    raise
                if attempt + 1 >= attempts:
                    raise MemoryError(
                        "GGUF resident context sizing could not allocate a "
                        f"resident session at {context} tokens after {attempts} attempts "
                        f"(last error: {exc}); free GPU memory, use "
                        "--kv-storage int8_per_token_head, or pin a smaller --max-context-tokens"
                    ) from exc
                next_context = self._recalibrated_auto_context(
                    shared_runner,
                    failed_context=int(context),
                    max_batch_size=int(max_batch_size),
                    defer_kv_allocation=bool(defer_kv_allocation),
                )
                if next_context >= int(context):
                    raise
                _LOGGER.warning(
                    "GGUF context request: requested %d tokens failed to allocate (%s); "
                    "retrying at %d tokens",
                    int(context),
                    exc,
                    next_context,
                )
                context = next_context
            else:
                self._record_dms_serving_policy(session)
                self._attach_capacity_estimate(
                    session,
                    shared_runner,
                    max_batch_size=int(max_batch_size),
                    defer_kv_allocation=bool(defer_kv_allocation),
                )
                return session
        raise MemoryError(
            "GGUF resident context sizing exhausted its attempts"
        )  # pragma: no cover - the loop always returns or raises

    def _record_dms_serving_policy(self, session) -> None:
        """Publish prepared session configuration, not an observed KV allocation."""
        source = getattr(session, "_dms_source", None)
        if source is None:
            return
        config = source.config
        signature = self._prepared_kv_signature
        storage = None if signature is None else signature[0]
        self._dms_serving_policy = {
            "route": "compact_dms",
            "source": "prepared_session_configuration",
            "metadata_path": self.dms_metadata_path,
            "decision_source": config.decision_source,
            "decision_mode": session.dms_decision_mode,
            "window_size": config.window_size,
            "target_compression_ratio": config.target_compression_ratio,
            "prefill_selection_mode": config.prefill_selection_mode,
            "storage": storage,
            "scale_dtype": "fp32" if storage == "int8_per_token_head" else None,
            "scale_granularity": "per_token_head" if storage == "int8_per_token_head" else None,
            "prefill_mode": session.dms_prefill_mode,
            "max_active_requests": 1,
            "prefix_cache": "off",
        }

    def _attach_capacity_estimate(
        self,
        session: Qwen35GGUFResidentSession,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        max_batch_size: int,
        defer_kv_allocation: bool,
    ) -> None:
        """Publish a capacity estimate on the session for server reporting.

        The server's KVCache summary and /ready payload read
        ``session.kv_capacity_estimate``; attaching it here is what makes the
        GGUF route report the same shape the PARO route already does.
        """

        context = getattr(session, "max_sequence_length", None)
        if context is None:
            return
        estimate = getattr(self, "_auto_context_estimate", None)
        if estimate is not None and int(estimate.requested_context_tokens) == int(context):
            session.kv_capacity_estimate = estimate
            return
        repriced = self._resident_capacity_estimate(
            shared_runner,
            max_batch_size=int(max_batch_size),
            defer_kv_allocation=bool(defer_kv_allocation),
            requested_context_tokens=int(context),
        )
        if repriced is not None:
            session.kv_capacity_estimate = repriced

    def _acquire_shared_session(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        *,
        pool_name: str,
        use_wmma_prefill: bool | None = None,
        use_gemv_decode: bool | None = None,
        defer_kv_allocation: bool = False,
        max_batch_size: int = 1,
        max_sequence_length: int | None = None,
    ) -> tuple[Qwen35GGUFResidentSession, _GGUFSessionPoolKey, bool]:
        self._ensure_shared_pools()
        # An explicit context wins so a retry can acquire at the size it just
        # selected. Falling back to the prepared policy keeps the pinned value
        # authoritative for callers that do not override it.
        if max_sequence_length is None:
            max_sequence_length = getattr(self, "_prepared_max_sequence_length", None)
        if getattr(self, "_prepared_kv_signature", None) is None:
            self._prepare_kv_policy(None)
        assert self._prepared_kv_signature is not None
        if max_sequence_length is None:
            max_sequence_length = self._resolve_auto_context(
                shared_runner,
                max_batch_size=int(max_batch_size),
                defer_kv_allocation=bool(defer_kv_allocation),
            )
        key = (
            str(pool_name),
            use_wmma_prefill,
            use_gemv_decode,
            max_sequence_length,
            int(max_batch_size),
            self._prepared_kv_signature,
        )
        with self._shared_session_pool_lock:
            pool = self._shared_session_pool.get(key)
            session = pool.pop() if pool else None
        if session is not None:
            reset = getattr(session, "reset", None)
            if callable(reset):
                reset()
            self._configure_session(session)
            return session, key, True
        session = self._construct_shared_session(
            shared_runner,
            max_sequence_length=max_sequence_length,
            max_batch_size=int(max_batch_size),
            defer_kv_allocation=bool(defer_kv_allocation),
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
        )
        effective = getattr(session, "max_sequence_length", None)
        if effective is not None and int(effective) != (
            None if max_sequence_length is None else int(max_sequence_length)
        ):
            # The session backed off to a smaller context than the pool key was
            # built from. Keep the key describing what the session actually owns,
            # or a later acquire would hand out a mismatched session under the
            # original key.
            max_sequence_length = int(effective)
            self._record_auto_context_selection(
                max_batch_size=int(max_batch_size),
                defer_kv_allocation=bool(defer_kv_allocation),
                context_tokens=int(effective),
            )
            key = (
                str(pool_name),
                use_wmma_prefill,
                use_gemv_decode,
                max_sequence_length,
                int(max_batch_size),
                self._prepared_kv_signature,
            )
        self._configure_session(session)
        return session, key, False

    def _release_shared_session(
        self,
        key: _GGUFSessionPoolKey | None,
        session: Qwen35GGUFResidentSession,
    ) -> None:
        self._ensure_shared_pools()
        if key is None:
            session.close()
            return
        try:
            reset = getattr(session, "reset", None)
            if callable(reset):
                reset()
        except Exception:
            session.close()
            raise
        with self._shared_session_pool_lock:
            self._shared_session_pool.setdefault(key, []).append(session)

    @contextmanager
    def _resident_session_scope(
        self,
        *,
        shared_runner: Qwen35GGUFFullStackRunner | None,
        pool_name: str,
        use_wmma_prefill: bool | None = None,
        use_gemv_decode: bool | None = _GGUF_PUBLIC_USE_GEMV_DECODE,
        max_sequence_length: int | None = None,
    ):
        if use_wmma_prefill is None:
            use_wmma_prefill = _resident_session_wmma_prefill_default()
        if shared_runner is None:
            session_kwargs: dict[str, Any] = {
                "backend": self.backend,
                **self._prepared_session_kv_kwargs(),
                **self._target_short_attention_session_kwargs(),
                **self._target_verifier_rowtile_session_kwargs(),
                **self._target_fp16_recurrent_state_session_kwargs(),
                **self._target_verifier_prefill_gdn_capture_session_kwargs(),
                **self._target_router_policy_session_kwargs(),
                **self._target_q8_t16_rowtile_all_session_kwargs(),
                **self._target_verify_f32_session_kwargs(),
                **self._target_q4_t16_dual_silu_r28_session_kwargs(),
            }
            if max_sequence_length is not None:
                session_kwargs["max_sequence_length"] = int(max_sequence_length)
            if use_wmma_prefill is not None:
                session_kwargs["use_wmma_prefill"] = bool(use_wmma_prefill)
            if use_gemv_decode is not None:
                session_kwargs["use_gemv_decode"] = bool(use_gemv_decode)
            with Qwen35GGUFResidentSession(self.model_path, **session_kwargs) as session:
                self._configure_session(session)
                yield session, False
            return
        session, key, reused = self._acquire_shared_session(
            shared_runner,
            pool_name=pool_name,
            use_wmma_prefill=use_wmma_prefill,
            use_gemv_decode=use_gemv_decode,
            **({"max_sequence_length": int(max_sequence_length)}
               if max_sequence_length is not None else {}),
        )
        try:
            self._configure_session(session)
            yield session, reused
        except BaseException:
            session.close()
            raise
        else:
            self._release_shared_session(key, session)

    def _acquire_mtp_draft_runner(
        self,
        assets: _GGUFMTPServingAssets,
        *,
        runtime: Any,
        pool_enabled: bool,
    ) -> tuple[Any, int | None, bool]:
        self._ensure_shared_pools()
        if not pool_enabled:
            return _new_mtp_draft_runner(assets, runtime=runtime), None, False
        key = int(id(runtime))
        with self._shared_mtp_draft_pool_lock:
            pool = self._shared_mtp_draft_pool.get(key)
            draft = pool.pop() if pool else None
        if draft is not None:
            return draft, key, True
        return _new_mtp_draft_runner(assets, runtime=runtime), key, False

    def _release_mtp_draft_runner(self, key: Any | None, draft: Any) -> None:
        self._ensure_shared_pools()
        if key is None:
            close = getattr(draft, "close", None)
            if callable(close):
                close()
            return
        with self._shared_mtp_draft_pool_lock:
            self._shared_mtp_draft_pool.setdefault(key, []).append(draft)

    def _acquire_dense_mtp_draft_provider(
        self,
        target: Qwen35GGUFResidentSession,
        *,
        max_positions: int,
        pool_enabled: bool,
        max_requests: int = 1,
    ) -> tuple[Any, Any | None, bool]:
        """Open or reuse the architecture-shaped dense NextN provider."""

        from hipengine.runtime.qwen35_gguf_nextn import (
            Qwen35GGUFNextNDraftProvider,
            borrow_qwen35_gguf_nextn_fallback_weights,
        )

        self._ensure_shared_pools()
        hot_vocab_path = self._mtp_hot_vocab_path()
        key = (
            int(id(target.runtime)),
            "dense_nextn",
            int(max_positions),
            int(max_requests),
            hot_vocab_path,
        )
        if pool_enabled:
            with self._shared_mtp_draft_pool_lock:
                pool = self._shared_mtp_draft_pool.get(key)
                provider = pool.pop() if pool else None
            if provider is not None:
                return provider, key, True
        provider = Qwen35GGUFNextNDraftProvider.from_model(
            self.model_path,
            max_positions=int(max_positions),
            max_requests=int(max_requests),
            runtime=target.runtime,
            require_cached_build=bool(target.require_cached_build),
            resident_weights=self._shared_dense_mtp_nextn_weights(
                target.runner,
                runtime=target.runtime,
                hot_vocab_path=hot_vocab_path,
            ),
            hot_vocab_path=hot_vocab_path,
            target_verifier_production_q4_rowtile=getattr(
                self,
                "target_verifier_production_q4_rowtile",
                None,
            ),
            target_fp16_recurrent_state=getattr(
                self,
                "target_fp16_recurrent_state",
                None,
            ),
            target_verifier_prefill_gdn_capture=getattr(
                self,
                "target_verifier_prefill_gdn_capture",
                None,
            ),
            target_router_f32w_coop=getattr(
                self,
                "target_router_f32w_coop",
                None,
            ),
            target_router_f32w_persistent_counter=getattr(
                self,
                "target_router_f32w_persistent_counter",
                None,
            ),
            target_q8_t16_rowtile_all=getattr(
                self,
                "target_q8_t16_rowtile_all",
                None,
            ),
            target_verify_f32_residual=getattr(
                self,
                "target_verify_f32_residual",
                None,
            ),
            target_verify_f32_post_norm=getattr(
                self,
                "target_verify_f32_post_norm",
                None,
            ),
            target_q4_t16_dual_silu_r28=getattr(
                self,
                "target_q4_t16_dual_silu_r28",
                None,
            ),
        )
        return provider, key if pool_enabled else None, False

    def _shared_dense_mtp_nextn_weights(
        self,
        runner: Any,
        *,
        runtime: Any,
        hot_vocab_path: str | None,
    ) -> Any:
        """Materialize the NextN draft block once and lend it to every provider."""

        from hipengine.loading.qwen35_gguf_nextn_materialize import (
            materialize_qwen35_gguf_nextn_weights,
        )
        from hipengine.runtime.qwen35_gguf_nextn import (
            borrow_qwen35_gguf_nextn_fallback_weights_from_runner,
        )

        self._ensure_shared_pools()
        key = (int(id(runtime)), hot_vocab_path)
        with self._shared_mtp_draft_pool_lock:
            cached = self._shared_mtp_nextn_weights.get(key)
        if cached is not None:
            return cached
        borrowed = borrow_qwen35_gguf_nextn_fallback_weights_from_runner(
            runner, runtime=runtime
        )
        backend = next(iter({str(weight.backend) for weight in borrowed.values()}))
        weights = materialize_qwen35_gguf_nextn_weights(
            self.model_path,
            borrowed_fallback_weights=borrowed,
            hot_vocab_path=hot_vocab_path,
            runtime=runtime,
            backend=backend,
        )
        with self._shared_mtp_draft_pool_lock:
            self._shared_mtp_nextn_weights[key] = weights
        return weights

    @_target_arch_scoped
    def close(self) -> None:
        """Close pooled sessions/drafts before releasing shared model weights."""

        if bool(getattr(self, "_closed", False)):
            return
        thread = getattr(self, "_tokenizer_thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        quiesce = getattr(getattr(self, "_shared_runner", None), "_quiesce_failed_prefill_sessions", None)
        if callable(quiesce):
            quiesce()
        self._closed = True
        self._ensure_shared_pools()
        with self._shared_session_pool_lock:
            sessions = [
                session
                for pool in self._shared_session_pool.values()
                for session in pool
            ]
            self._shared_session_pool.clear()
        with self._shared_mtp_draft_pool_lock:
            drafts = [
                draft
                for pool in self._shared_mtp_draft_pool.values()
                for draft in pool
            ]
            self._shared_mtp_draft_pool.clear()
            nextn_weights = list(self._shared_mtp_nextn_weights.items())
            self._shared_mtp_nextn_weights.clear()
        lock = getattr(self, "_shared_runner_lock", None)
        if lock is None:
            self._shared_runner_lock = threading.Lock()
            lock = self._shared_runner_lock
        with lock:
            shared_runner = getattr(self, "_shared_runner", None)
            self._shared_runner = None
        assets = getattr(self, "_mtp_serving_assets", None)
        self._mtp_serving_assets = None
        provider = getattr(self, "_speculative_provider", None)
        self._speculative_provider = None
        # Draft providers borrow the shared NextN block, so it is freed after
        # them and before the target runner whose roots it borrows.
        runtime = getattr(shared_runner, "runtime", None)
        weight_closers = [
            (lambda weights=weights: weights.free(runtime=runtime))
            for _key, weights in nextn_weights
        ]
        if assets is not None:
            weight_closers.append(assets.upload_cache.close)

        error: BaseException | None = None
        for resource in (provider, *reversed(sessions), *reversed(drafts), *weight_closers, shared_runner):
            if resource is None:
                continue
            closer = resource if callable(resource) and not hasattr(resource, "close") else getattr(resource, "close", None)
            if not callable(closer):
                continue
            try:
                closer()
            except BaseException as exc:  # pragma: no cover - defensive cleanup
                if error is None:
                    error = exc
        if error is not None:
            raise error

    @property
    def native_sampler_provenance(self) -> dict[str, Any]:
        from hipengine.runtime.native_sampler import native_sampler_provenance

        return {
            **native_sampler_provenance(self.native_sampler_algorithm),
            "model_execution_profile": getattr(self, "execution_profile", None),
            "backend": self.backend,
        }

    def _configure_native_sampler(self, session: Qwen35GGUFResidentSession) -> None:
        # Sampling is an independently declared arithmetic axis (§3). Do not
        # infer strict sampler parity from a model-only execution-profile label.
        provenance = self.native_sampler_provenance
        workspace = getattr(session, "_native_sampler_workspace", None)
        if workspace is not None and not workspace.closed:
            if workspace.full_vocab_algorithm != self.native_sampler_algorithm:
                raise RuntimeError("cannot change live native sampler selection")
        session.native_sampler_algorithm = provenance["full_vocab_algorithm"]

    def _configure_session(self, session: Qwen35GGUFResidentSession) -> None:
        requested_fp16 = getattr(self, "target_fp16_recurrent_state", None)
        if requested_fp16 is not None:
            live_fp16 = getattr(getattr(session, "runner", None), "fp16_recurrent_state", None)
            if live_fp16 is not None and bool(live_fp16) is not bool(requested_fp16):
                raise RuntimeError(
                    "cannot change live recurrent-state allocation"
                )
        requested_capture = getattr(
            self,
            "target_verifier_prefill_gdn_capture",
            None,
        )
        if requested_capture is not None:
            live_capture = getattr(session, "verifier_prefill_gdn_capture", None)
            if live_capture is not None and bool(live_capture) is not bool(
                requested_capture
            ):
                raise RuntimeError("cannot change a live verifier capture mode")
        requested_router = getattr(self, "target_router_f32w_coop", None)
        if requested_router is not None:
            live_router = getattr(
                getattr(session, "runner", None), "router_f32w_coop", None
            )
            if live_router is None or bool(live_router) is not bool(
                requested_router
            ):
                raise RuntimeError("cannot change a live router policy")
        requested_persistent = getattr(
            self, "target_router_f32w_persistent_counter", None
        )
        if requested_persistent is not None:
            live_persistent = getattr(
                getattr(session, "runner", None),
                "router_f32w_persistent_counter",
                None,
            )
            if live_persistent is None or bool(live_persistent) is not bool(
                requested_persistent
            ):
                raise RuntimeError("cannot change a live router counter policy")
        requested_rowtile_all = getattr(self, "target_q8_t16_rowtile_all", None)
        if requested_rowtile_all is not None:
            live_rowtile_all = getattr(
                getattr(session, "runner", None), "q8_t16_rowtile_all", None
            )
            if live_rowtile_all is None or bool(live_rowtile_all) is not bool(
                requested_rowtile_all
            ):
                raise RuntimeError("cannot change a live Q8T16 rowtile policy")
        for requested_name, live_name, message in (
            (
                "target_verify_f32_residual",
                "verify_f32_residual",
                "cannot change a live verifier F32 residual policy",
            ),
            (
                "target_verify_f32_post_norm",
                "verify_f32_post_norm",
                "cannot change a live verifier F32 post-norm policy",
            ),
            (
                "target_q4_t16_dual_silu_r28",
                "q4_t16_dual_silu_r28",
                "cannot change a live R28 policy",
            ),
        ):
            requested = getattr(self, requested_name, None)
            if requested is None:
                continue
            live = getattr(getattr(session, "runner", None), live_name, None)
            if live is None or bool(live) is not bool(requested):
                raise RuntimeError(message)
        self._configure_native_sampler(session)
        requested_rowtile = getattr(
            self,
            "target_verifier_production_q4_rowtile",
            None,
        )
        if requested_rowtile is not None:
            session.target_verifier_production_q4_rowtile = bool(requested_rowtile)
        # Prefill correctness policy is selected by the generator registry
        # factory, not by a quant branch in runtime dispatch.
        session.default_bulk_attention_mode = getattr(
            self,
            "bulk_prefill_attention_mode",
            "bulk",
        )
        session.use_prefill_f16_staging = _prefill_f16_staging_for(self)
        session.use_wide_f16_activation = _wide_f16_activation_for(self)
        session.use_q6_integer_mmq = _q6_integer_mmq_for(self)
        session.use_pack8_moe_prefill = getattr(self, "use_pack8_moe_prefill", False)
        session.use_q6_dp4a_grouped = getattr(self, "use_q6_dp4a_grouped", None)
        prefill_quant = getattr(self, "prefill_quant", None)
        if prefill_quant is not None:
            session.select_prefill_quant(prefill_quant)
        aotriton_min_tokens = getattr(self, "prefill_attn_aotriton_min_tokens", None)
        if aotriton_min_tokens is not None:
            session.prefill_config = replace(
                session.prefill_config or PrefillConfig(),
                attn_aotriton_min_tokens=int(aotriton_min_tokens),
            )

    # Tokenizer construction finishes in __post_init__; encode/decode read only
    # CPU vocabulary/BPE state and may run while the device driver is occupied.
    supports_thread_safe_tokenization = True

    def tokenize(self, text: str) -> tuple[int, ...]:
        return tuple(int(token) for token in self.tokenizer.encode(str(text)))

    def detokenize(
        self,
        token_ids: Sequence[int],
        *,
        skip_special: bool = False,
    ) -> str:
        return self.tokenizer.decode(
            tuple(int(token) for token in token_ids),
            skip_special=bool(skip_special),
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    # -- independent speculative provider attachment (e.g. DSpine) ----------
    @property
    def supports_speculative(self) -> bool:
        return getattr(self, "_speculative_provider", None) is not None

    def attach_speculative_provider(self, provider: Any) -> None:
        """Attach one registry-resolved independent provider (bring-up scope)."""
        if provider is None:
            raise TypeError("speculative provider must not be None")
        for name in ("generate_detailed", "stream_detailed", "capabilities", "close"):
            if not callable(getattr(provider, name, None)):
                raise TypeError(f"speculative provider must implement {name}()")
        if getattr(self, "_speculative_provider", None) is not None:
            raise RuntimeError("a speculative provider is already attached")
        self._speculative_provider = provider

    def speculative_capabilities(self) -> dict:
        provider = getattr(self, "_speculative_provider", None)
        return {} if provider is None else dict(provider.capabilities())

    def generate_speculative_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        provider = getattr(self, "_speculative_provider", None)
        if provider is None:
            raise NotImplementedError("no independent speculative provider is configured")
        return list(provider.generate_detailed(request))

    def stream_speculative_detailed(self, request: GenerationRequest):
        provider = getattr(self, "_speculative_provider", None)
        if provider is None:
            raise NotImplementedError("no independent speculative provider is configured")
        yield from provider.stream_detailed(request)

    def create_generic_speculative_child(self, request: GenerationRequest):
        """Admit one independent-provider child (admission runs no model work)."""
        provider = getattr(self, "_speculative_provider", None)
        if provider is None:
            raise NotImplementedError("no independent speculative provider is configured")
        factory = getattr(provider, "create_child", None)
        if not callable(factory):
            raise NotImplementedError("independent provider has no bounded request lifecycle")
        return factory(request)

    def speculative_provider_capabilities(self):
        """Declare the model-attached NextN provider without engine branching."""
        from hipengine.benchmark.provenance import collect_model_identity
        from hipengine.speculative.registry import SpeculativeProviderCapabilities

        identity = collect_model_identity(Path(self.model_path).expanduser().resolve())
        return SpeculativeProviderCapabilities(
            provider_name="nextn",
            artifact_fingerprint=str(identity["fingerprint"]["value"]),
            attachment_mode="model_attached",
            supported_modes=("verify_chain",),
            max_verifier_rows=8,
            transaction_mode="journal",
            provider_state_key="shared_target_hidden",
            provider_kv_key="shared_target_kv",
            strict_fallback="target_ar",
        )

    @property
    def supports_speculative_mtp(self) -> bool:
        """Whether this GGUF inventory has the NextN tensors required for MTP."""

        # An attached independent provider (e.g. DSpine) owns speculative
        # decoding; route through the bounded generic child path, not the MTP
        # staged adapter.
        if getattr(self, "_speculative_provider", None) is not None:
            return False
        if getattr(self, "dms_config", None) is not None:
            return False
        return _gguf_info_has_mtp_tensors(self.weight_index)

    def _speculative_mtp_serving_key(
        self,
        *,
        realized_group_rows: int,
        resident_capacity: int,
        candidate_budget: int,
        sampling_mode: str,
        kv_storage: str,
        memory_fit: bool,
    ):
        """Build the resident artifact's model-plugin serving scope.

        Returns ``(evidence, key)``, or ``(evidence, None)`` when this model
        plugin owns unrelated artifacts (for example Q4_K_S) whose explicit
        compatibility route is independent of the typed serving evidence.
        """

        from hipengine.speculative.serving import SpeculativeMTPServingKey

        requested_kv = str(kv_storage or "auto")
        prepared_kv = getattr(self, "_prepared_kv_signature", None)
        effective_kv = (
            str(prepared_kv[0]) if prepared_kv is not None
            else "bf16" if requested_kv == "auto" else requested_kv
        )
        evidence = tuple(
            getattr(
                self.model_plugin,
                "speculative_mtp_serving_evidence",
                (),
            )
            or ()
        )
        artifact_path = Path(
            getattr(self.weight_index, "path", None) or self.model_path
        ).expanduser()
        try:
            artifact_size = int(artifact_path.stat().st_size)
        except OSError:
            artifact_size = None
        weight_quant = self._kv_weight_quant_key()
        implemented_storage = any(
            implementation.kv_storage == effective_kv
            for implementation in getattr(
                self.model_plugin, "speculative_mtp_serving_implementations", (),
            )
        )
        execution_fingerprint = self._artifact_execution_fingerprint()
        # The artifact axis is execution identity, so a revision whose bytes
        # differ but whose layouts match still resolves here.  Only the quant
        # family is a cheap pre-filter: a row for another quant cannot cover
        # this artifact on any axis.
        if not implemented_storage and not any(
            row.weight_quant == weight_quant for row in evidence
        ):
            return evidence, None
        key = SpeculativeMTPServingKey(
            # Provenance only: the resident file's SHA-256 is not an admission
            # axis, so it is not computed here.  Computing it would read the
            # whole artifact to compare a value no row reads.
            artifact_sha256=None,
            artifact_size_bytes=artifact_size,
            content_verified=execution_fingerprint is not None,
            backend=str(self.backend),
            target_arch=str(self.target_arch),
            weight_quant=weight_quant,
            kv_storage=effective_kv,
            kv_layout=str(prepared_kv[1]) if prepared_kv is not None else "uniform",
            realized_group_rows=int(realized_group_rows),
            resident_capacity=int(resident_capacity),
            candidate_budget=int(candidate_budget),
            sampling_mode=str(sampling_mode),
            memory_fit=bool(memory_fit),
            kv_scale_dtype=str(prepared_kv[2]) if prepared_kv is not None else None,
            kv_scale_granularity=str(prepared_kv[3]) if prepared_kv is not None else None,
            artifact_execution_fingerprint=execution_fingerprint,
        )
        return evidence, key

    def _artifact_execution_fingerprint(self) -> str | None:
        """Execution identity of the resident artifact, when it is computable.

        ``None`` leaves the key without an artifact identity, and admission then
        fails closed as ``artifact_identity_unverified``.
        """

        from hipengine.loading.gguf import gguf_execution_fingerprint

        try:
            return gguf_execution_fingerprint(self.weight_index)
        except Exception:
            return None

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        realized_group_rows: int,
        resident_capacity: int,
        candidate_budget: int,
        sampling_mode: str,
        kv_storage: str,
        memory_fit: bool,
        request_mode: str = "automatic",
    ):
        """Resolve the model-plugin-owned exact serving plan before mutation.

        ``request_mode`` is ``explicit`` for a request that asked for
        speculation and ``automatic`` otherwise.  Only the explicit mode may
        admit on implementation capability when no evidence row covers the
        cell; automatic policy stays with the retained evidence.
        """

        from hipengine.speculative.serving import resolve_speculative_mtp_serving_plan

        evidence, key = self._speculative_mtp_serving_key(
            realized_group_rows=realized_group_rows,
            resident_capacity=resident_capacity,
            candidate_budget=candidate_budget,
            sampling_mode=sampling_mode,
            kv_storage=kv_storage,
            memory_fit=memory_fit,
        )
        if key is None:
            # No typed plan applies; preserve the independent explicit
            # compatibility route without implying default evidence.
            return None
        resolver = getattr(
            self.model_plugin,
            "resolve_speculative_mtp_serving_plan",
            None,
        )
        if callable(resolver):
            try:
                return resolver(key=key, request_mode=str(request_mode))
            except TypeError:
                # Model plugins that predate the request-mode parameter keep
                # their evidence-only behaviour.
                return resolver(key=key)
        return resolve_speculative_mtp_serving_plan((), key=key)

    def max_qualified_speculative_candidate_budget(
        self,
        *,
        realized_group_rows: int,
        resident_capacity: int,
        sampling_mode: str,
        kv_storage: str = "auto",
        memory_fit: bool = True,
    ) -> int | None:
        """Deepest depth the resident artifact's evidence qualifies for this cell.

        The requested-depth axis is deliberately ignored: the answer describes
        what the retained evidence authorizes, which is how an omitted server
        budget resolves without a global constant.
        """

        evidence, key = self._speculative_mtp_serving_key(
            realized_group_rows=realized_group_rows,
            resident_capacity=resident_capacity,
            # Placeholder: the capability resolver drops the depth axis.
            candidate_budget=1,
            sampling_mode=sampling_mode,
            kv_storage=kv_storage,
            memory_fit=memory_fit,
        )
        if key is None or not evidence:
            return None
        resolver = getattr(self.model_plugin, "max_qualified_candidate_budget", None)
        if not callable(resolver):
            return None
        return resolver(key=key)

    def speculative_candidate_budget_default(self) -> int:
        """Fallback depth when no loaded owner publishes a candidate budget."""

        explicit = _gguf_mtp_explicit_candidate_budget()
        if explicit is not None:
            # An operator-pinned depth is not a capability default. Keep it
            # intact so the serving admission or the decoder reports whether
            # this cell can execute it, rather than silently lowering it.
            return explicit
        budget = int(_GGUF_MTP_SERVER_DEFAULT_CANDIDATE_BUDGET)
        declarations = tuple(
            getattr(self.model_plugin, "speculative_mtp_serving_implementations", ())
            or ()
        )
        # Default depth describes what the adapter can execute, including when
        # MTP is explicit-only. Automatic eligibility must not raise that depth.
        offered = [
            int(declaration.max_candidate_count)
            for declaration in declarations
            if (self.backend, self.target_arch) in declaration.backends
            and declaration.kv_storage == "bf16"
        ]
        return min(budget, max(offered, default=budget))

    def _mtp_candidate_budget(self) -> int:
        """Depth this resident owner serves MTP with.

        ``LLM`` publishes the resolved depth on the loaded owner. A generator
        driven without that owner falls back to its own capability-bounded
        default. Reading the environment here instead would let the fallback
        replace an explicit or evidence-resolved depth.
        """

        budget = getattr(self, "speculative_candidate_budget", None)
        if budget is None:
            budget = self.speculative_candidate_budget_default()
        return int(budget)

    def generate(self, request: GenerationRequest) -> list[str]:
        outputs = self.generate_detailed(request)
        return [output.text for output in outputs]

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        for chunk in self.stream_detailed(request):
            yield chunk.text

    @_target_arch_scoped_stream
    def stream_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        self.last_batch_generation = None
        self._prepare_kv_policy(request)
        if len(request.prompts) != 1:
            raise ValueError("streaming currently supports exactly one prompt")
        if request.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        raise_if_generation_deadline_expired(request)
        if request.max_tokens == 0:
            return
        prompt_ids, tokenize_ms = _encode_prompt_timed(
            self.tokenizer,
            request.prompts[0],
        )
        raise_if_generation_deadline_expired(request)
        if not prompt_ids:
            raise ValueError("GGUF prompt tokenization produced no token IDs")
        plan = _gguf_sampler_plan(request)
        shared_runner = self._prepared_shared_runner()
        session_kwargs = {
            "backend": self.backend,
            "use_wmma_prefill": _resident_session_wmma_prefill_default(),
            "use_gemv_decode": _GGUF_PUBLIC_USE_GEMV_DECODE,
            **self._prepared_session_kv_kwargs(),
            **self._target_short_attention_session_kwargs(),
            **self._target_verifier_rowtile_session_kwargs(),
            **self._target_fp16_recurrent_state_session_kwargs(),
            **self._target_verifier_prefill_gdn_capture_session_kwargs(),
            **self._target_router_policy_session_kwargs(),
            **self._target_q8_t16_rowtile_all_session_kwargs(),
            **self._target_verify_f32_session_kwargs(),
            **self._target_q4_t16_dual_silu_r28_session_kwargs(),
        }
        if shared_runner is not None:
            session_kwargs.update(runtime=shared_runner.runtime, shared_runner=shared_runner)
        with Qwen35GGUFResidentSession(self.model_path, **session_kwargs) as session:
            self._configure_native_sampler(session)
            if plan.mode is SamplingMode.GREEDY_FAST:
                yield from self._stream_greedy(
                    session,
                    prompt_ids,
                    request,
                    tokenize_ms=tokenize_ms,
                )
                return
            yield from self._stream_sampled(
                session,
                prompt_ids,
                request,
                row_index=0,
                tokenize_ms=tokenize_ms,
            )

    @_target_arch_scoped
    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        self._prepare_kv_policy(request)
        if request.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        raise_if_generation_deadline_expired(request)
        plan = _gguf_sampler_plan(request)
        if request.max_tokens == 0:
            encoded_prompts = {
                index: _encode_prompt_timed(self.tokenizer, prompt)
                for index, prompt in enumerate(request.prompts)
            }
            prompt_rows_by_request = {
                index: encoded[0]
                for index, encoded in encoded_prompts.items()
            }
            self.last_generation_outputs = tuple(
                GenerationOutput(
                    text="",
                    generated_token_ids=(),
                    finish_details=_gguf_finish_details((), self.tokenizer, request),
                    telemetry=_gguf_telemetry(
                        prompt_rows_by_request[index],
                        (),
                        request,
                        row_index=index,
                        timing={"tokenize_ms": encoded_prompts[index][1]},
                    ),
                )
                for index, prompt in enumerate(request.prompts)
            )
            self.last_batch_generation = _gguf_last_batch_generation(
                self.tokenizer,
                request,
                plan,
                prompt_rows_by_request,
                {index: [] for index in prompt_rows_by_request},
                {index: [] for index in prompt_rows_by_request},
                outputs=self.last_generation_outputs,
            )
            return list(self.last_generation_outputs)
        outputs: list[GenerationOutput] = []
        prompt_rows_by_request: dict[int, list[int]] = {}
        generated_ids_by_request: dict[int, list[int]] = {}
        token_logprobs_by_request: dict[int, list[TokenLogprob]] = {}
        shared_runner = self._prepared_shared_runner()
        if (
            plan.mode is SamplingMode.GREEDY_FAST
            and len(request.prompts) > 1
            and shared_runner is not None
            and (self._ar_packed_decode_enabled() or self._ar_stream_decode_enabled())
        ):
            return self._generate_ar_serving_slots(shared_runner, request, plan=plan)
        if (
            plan.mode is SamplingMode.GREEDY_FAST
            and len(request.prompts) > 1
            and bool(getattr(self, "native_batch_decode", False))
        ):
            encoded_prompts = {
                row_index: _encode_prompt_timed(self.tokenizer, prompt)
                for row_index, prompt in enumerate(request.prompts)
            }
            prompt_rows_by_request = {
                row_index: encoded[0]
                for row_index, encoded in encoded_prompts.items()
            }
            if any(not prompt_ids for prompt_ids in prompt_rows_by_request.values()):
                raise ValueError("GGUF prompt tokenization produced no token IDs")
            max_sequence_length = max(
                256,
                max(len(prompt_ids) for prompt_ids in prompt_rows_by_request.values())
                + int(request.max_tokens),
            )
            native_capacity = min(
                int(getattr(self, "native_batch_capacity", 8)),
                len(prompt_rows_by_request),
            )
            with Qwen35GGUFResidentSession(
                self.model_path,
                max_sequence_length=max_sequence_length,
                max_batch_size=native_capacity,
                backend=self.backend,
                execution_routes=("eager", "native_rows", "native_graph"),
                **self._target_short_attention_session_kwargs(),
                **self._target_verifier_rowtile_session_kwargs(),
                **self._target_fp16_recurrent_state_session_kwargs(),
                **self._target_verifier_prefill_gdn_capture_session_kwargs(),
                **self._target_router_policy_session_kwargs(),
                **self._target_q8_t16_rowtile_all_session_kwargs(),
                **self._target_verify_f32_session_kwargs(),
                **self._target_q4_t16_dual_silu_r28_session_kwargs(),
            ) as session:
                self._configure_session(session)
                native_run = self._generate_greedy_batch(
                    session,
                    prompt_rows_by_request,
                    request,
                    capacity=native_capacity,
                )
                generated_ids_by_request = native_run.generated_ids
            outputs = [
                GenerationOutput(
                    text=self.tokenizer.decode(generated_ids_by_request[row_index]),
                    generated_token_ids=tuple(generated_ids_by_request[row_index]),
                    finish_details=_gguf_finish_details(
                        generated_ids_by_request[row_index],
                        self.tokenizer,
                        request,
                    ),
                    telemetry=_gguf_telemetry(
                        prompt_rows_by_request[row_index],
                        generated_ids_by_request[row_index],
                        request,
                        row_index=row_index,
                        request_id=str(row_index),
                        phase="answer",
                        execution_path="gguf_native_continuous_decode",
                        native_compact_prefill=False,
                        native_caware_decode=True,
                        serial_decode_fallback=False,
                        native_sampler_rows=True,
                        timing={"tokenize_ms": encoded_prompts[row_index][1]},
                    ),
                )
                for row_index in range(len(prompt_rows_by_request))
            ]
            self.last_generation_outputs = tuple(outputs)
            self.last_batch_generation = _gguf_last_batch_generation(
                self.tokenizer,
                request,
                plan,
                prompt_rows_by_request,
                generated_ids_by_request,
                token_logprobs_by_request,
                outputs=self.last_generation_outputs,
                native_batch=True,
                native_decode_steps=native_run.native_decode_steps,
                execution_paths=native_run.execution_paths,
                scheduling=native_run.scheduling,
            )
            return outputs
        session_open_start = time.perf_counter()
        with self._resident_session_scope(
            shared_runner=shared_runner,
            pool_name="ar",
        ) as (session, _session_reused):
            session_open_ms = _timing_ms_since(session_open_start)
            for row_index, prompt in enumerate(request.prompts):
                row_start = time.perf_counter()
                row_timing: dict[str, float] = {"session_open_ms": session_open_ms}
                raise_if_generation_deadline_expired(request)
                prompt_ids, row_timing["tokenize_ms"] = _encode_prompt_timed(
                    self.tokenizer,
                    prompt,
                )
                prompt_rows_by_request[row_index] = prompt_ids
                raise_if_generation_deadline_expired(request)
                if not prompt_ids:
                    raise ValueError("GGUF prompt tokenization produced no token IDs")
                if plan.mode is SamplingMode.GREEDY_FAST:
                    generated_ids = self._generate_greedy(
                        session,
                        prompt_ids,
                        request,
                        timing=row_timing,
                    )
                    generated_ids_by_request[row_index] = list(generated_ids)
                    finish_details = _gguf_finish_details(generated_ids, self.tokenizer, request)
                    decode_text_start = time.perf_counter()
                    text = self.tokenizer.decode(generated_ids)
                    _timing_set(row_timing, "decode_text_ms", decode_text_start)
                    _timing_set(row_timing, "request_total_ms", row_start)
                    outputs.append(
                        GenerationOutput(
                            text=text,
                            generated_token_ids=generated_ids,
                            finish_details=finish_details,
                            telemetry=_gguf_telemetry(
                                prompt_ids,
                                generated_ids,
                                request,
                                row_index=row_index,
                                timing=row_timing,
                            ),
                        )
                    )
                else:
                    output = self._generate_sampled(
                        session,
                        prompt_ids,
                        request,
                        row_index=row_index,
                        timing=row_timing,
                    )
                    outputs.append(output)
                    token_logprobs_by_request[row_index] = list(output.token_logprobs)
                    if output.generated_token_ids is None:
                        raise RuntimeError("sampled GGUF generation did not expose generated token ids")
                    generated_ids_by_request[row_index] = list(output.generated_token_ids)
        self.last_generation_outputs = tuple(outputs)
        self.last_batch_generation = _gguf_last_batch_generation(
            self.tokenizer,
            request,
            plan,
            prompt_rows_by_request,
            generated_ids_by_request,
            token_logprobs_by_request,
            outputs=self.last_generation_outputs,
        )
        return outputs

    def _generate_ar_serving_slots(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        request: GenerationRequest,
        *,
        plan: Any,
    ) -> list[GenerationOutput]:
        from hipengine.generation.gguf_ar_batch_diagnostic import generate_ar_serving_slots

        return generate_ar_serving_slots(self, shared_runner, request, plan=plan)

    def _open_ar_serving_slots(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        encoded_prompts: dict[int, list[int]],
        tokenize_ms_by_request: dict[int, float],
        request: GenerationRequest,
    ) -> list[_GGUFARServingSlot]:
        from hipengine.generation.gguf_ar_batch_diagnostic import open_ar_serving_slots

        return open_ar_serving_slots(
            self, shared_runner, encoded_prompts, tokenize_ms_by_request, request,
        )

    def _try_prefill_ar_serving_slots_batch(
        self,
        slots: list[_GGUFARServingSlot],
        request: GenerationRequest,
    ) -> bool:
        from hipengine.generation.gguf_ar_batch_diagnostic import try_prefill_ar_serving_slots_batch

        return try_prefill_ar_serving_slots_batch(self, slots, request)

    def _finish_ar_serving_slot_prefill(
        self,
        slot: _GGUFARServingSlot,
        token_id: int,
        request: GenerationRequest,
    ) -> None:
        from hipengine.generation.gguf_ar_batch_diagnostic import finish_ar_serving_slot_prefill

        finish_ar_serving_slot_prefill(self, slot, token_id, request)

    def _run_ar_serving_slots(
        self,
        slots: list[_GGUFARServingSlot],
        request: GenerationRequest,
    ) -> None:
        from hipengine.generation.gguf_ar_batch_diagnostic import run_ar_serving_slots

        run_ar_serving_slots(self, slots, request)

    def _try_step_ar_serving_slots_streams(
        self,
        live_slots: list[_GGUFARServingSlot],
        request: GenerationRequest,
    ) -> bool:
        from hipengine.generation.gguf_ar_batch_diagnostic import try_step_ar_serving_slots_streams

        return try_step_ar_serving_slots_streams(self, live_slots, request)

    def _try_step_ar_serving_slots_batch(
        self,
        live_slots: list[_GGUFARServingSlot],
        request: GenerationRequest,
    ) -> bool:
        from hipengine.generation.gguf_ar_batch_diagnostic import try_step_ar_serving_slots_batch

        return try_step_ar_serving_slots_batch(self, live_slots, request)

    def _ar_serving_slot_chunks(
        self,
        live_slots: list[_GGUFARServingSlot],
    ) -> list[list[_GGUFARServingSlot]]:
        from hipengine.generation.gguf_ar_batch_diagnostic import ar_serving_slot_chunks

        return ar_serving_slot_chunks(live_slots)

    def _try_step_ar_serving_slot_chunks_streams(
        self,
        chunks: list[list[_GGUFARServingSlot]],
        request: GenerationRequest,
    ) -> bool:
        from hipengine.generation.gguf_ar_batch_diagnostic import try_step_ar_serving_slot_chunks_streams

        return try_step_ar_serving_slot_chunks_streams(self, chunks, request)

    def _step_ar_serving_slot_chunk_packed(
        self,
        chunk: list[_GGUFARServingSlot],
        request: GenerationRequest,
        *,
        stream: int = 0,
        record_tokens: bool = True,
    ) -> list[Any] | None:
        from hipengine.generation.gguf_ar_batch_diagnostic import step_ar_serving_slot_chunk_packed

        return step_ar_serving_slot_chunk_packed(
            self, chunk, request, stream=stream, record_tokens=record_tokens,
        )

    def _flush_ar_packed_decode_owners_if_chunk_changed(self, chunk: list[_GGUFARServingSlot]) -> None:
        flush_packed_decode_owners_if_chunk_changed(chunk)

    def _flush_ar_packed_decode_owners(self, slots: list[_GGUFARServingSlot]) -> None:
        flush_packed_decode_owners(slots)

    def _step_ar_serving_slot_serial(
        self,
        slot: _GGUFARServingSlot,
        request: GenerationRequest,
    ) -> None:
        from hipengine.generation.gguf_ar_batch_diagnostic import step_ar_serving_slot_serial

        step_ar_serving_slot_serial(self, slot, request)

    def _record_ar_serving_token(
        self,
        slot: _GGUFARServingSlot,
        token_id: int,
        request: GenerationRequest,
    ) -> None:
        from hipengine.generation.gguf_ar_batch_diagnostic import record_ar_serving_token

        record_ar_serving_token(self, slot, token_id, request)

    def _close_ar_serving_slots(self, slots: list[_GGUFARServingSlot], *, reuse: bool = True) -> None:
        from hipengine.generation.gguf_ar_batch_diagnostic import close_ar_serving_slots

        close_ar_serving_slots(self, slots, reuse=reuse)

    @_target_arch_scoped
    def _generate_dense_speculative_mtp_detailed(
        self,
        request: GenerationRequest,
        *,
        config: Qwen35GGUFConfig,
    ) -> list[GenerationOutput]:
        """Generate dense Qwen3.6 MTP through the shared transactional ABI."""

        from hipengine.runtime.qwen35_gguf_mtp import Qwen35GGUFMTPDecodeSession

        shared_runner = self._prepared_shared_runner()
        outputs: list[GenerationOutput] = []
        prompt_rows_by_request: dict[int, list[int]] = {}
        generated_ids_by_request: dict[int, list[int]] = {}
        cycles_by_request: dict[int, list[dict[str, Any]]] = {}
        request_started = time.perf_counter()
        encoded_prompts: dict[int, tuple[list[int], float]] = {
            row_index: _encode_prompt_timed(self.tokenizer, prompt)
            for row_index, prompt in enumerate(request.prompts)
        }
        requested_max_positions = max(
            int(getattr(self, "_prepared_max_sequence_length", 0) or 0),
            max(len(tokens) for tokens, _tokenize_ms in encoded_prompts.values())
            + int(request.max_tokens)
            + 4,
        )
        stop_request = _request_with_tokenizer_eos(request, self.tokenizer)
        eos_token_id = getattr(stop_request, "eos_token_id", None)
        stop_token_ids = tuple(getattr(stop_request, "stop_token_ids", ()) or ())
        candidate_budget = self._mtp_candidate_budget()
        target_verify_mode = _gguf_mtp_server_target_verify_mode()
        with self._resident_session_scope(
            shared_runner=shared_runner,
            pool_name="mtp_target_dense",
            use_wmma_prefill=True,
            use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
        ) as (target, _session_reused):
            max_positions = max(
                requested_max_positions,
                int(target.target_layout.max_sequence_length),
            )
            provider, provider_pool_key, _provider_reused = self._acquire_dense_mtp_draft_provider(
                target,
                max_positions=max_positions,
                pool_enabled=shared_runner is not None,
            )
            release_provider_to_pool = False
            try:
                for row_index, _prompt in enumerate(request.prompts):
                    raise_if_generation_deadline_expired(request)
                    prompt_ids, tokenize_ms = encoded_prompts[row_index]
                    if not prompt_ids:
                        raise ValueError("GGUF prompt tokenization produced no token IDs")
                    decoder = Qwen35GGUFMTPDecodeSession(
                        target,
                        provider,
                        candidate_budget=candidate_budget,
                        quant="gguf_q4_k_m",
                        target_verify_mode=target_verify_mode,
                    )
                    try:
                        result = decoder.generate(
                            prompt_ids,
                            max_new_tokens=int(request.max_tokens),
                            request_id=row_index,
                            eos_token_id=eos_token_id,
                            stop_token_ids=stop_token_ids,
                            # RF3: poll the request cancellation token and
                            # deadline at every MTP cycle boundary so a
                            # timed-out/cancelled request stops before the next
                            # proposal/target mutation instead of letting GPU
                            # work continue after the HTTP client left.
                            checkpoint=lambda: raise_if_generation_deadline_expired(request),
                        )
                    finally:
                        decoder.close()
                    raise_if_generation_deadline_expired(request)
                    generated_ids = list(result.token_ids)
                    cycle_rows = [
                        {
                            "mode": "llama_compat_direct_commit",
                            "generated_draft_tokens": len(record.get("draft_tokens", ())),
                            "accepted_draft_tokens": int(record.get("accepted", 0)),
                            "visible_output_tokens": int(record.get("accepted", 0)) + 1,
                            "device_proposal_fallback_reason": record.get(
                                "device_proposal_fallback_reason"
                            ),
                            "target_native_graph_fallback_reason": record.get(
                                "target_native_graph_fallback_reason"
                            ),
                        }
                        for record in result.cycle_records
                    ]
                    timing = {
                        "tokenize_ms": tokenize_ms,
                        "prefill_ms": float(result.prefill_seconds) * 1000.0,
                        "decode_ms": float(result.decode_seconds) * 1000.0,
                        "draft_propose_ms": float(result.proposal_seconds) * 1000.0,
                        "target_verify_ms": float(result.verify_seconds) * 1000.0,
                    }
                    _add_mtp_cycle_timing_metrics(timing, cycle_rows)
                    _timing_set(timing, "request_total_ms", request_started)
                    prompt_rows_by_request[row_index] = prompt_ids
                    generated_ids_by_request[row_index] = generated_ids
                    cycles_by_request[row_index] = cycle_rows
                    outputs.append(
                        self._mtp_generation_output(
                            prompt_ids,
                            generated_ids,
                            request,
                            row_index=row_index,
                            resident_slot_count=1,
                            timing=timing,
                        )
                    )
                    provider.release_request(row_index)
                release_provider_to_pool = True
            finally:
                self._release_mtp_draft_runner(
                    provider_pool_key if release_provider_to_pool else None,
                    provider,
                )
        self.last_generation_outputs = tuple(outputs)
        self.last_batch_generation = _gguf_mtp_last_batch_generation(
            self.tokenizer,
            request,
            _gguf_sampler_plan(request),
            prompt_rows_by_request,
            generated_ids_by_request,
            {},
            outputs=self.last_generation_outputs,
            cycles_by_request=cycles_by_request,
            resident_slot_count=1,
            target_verify_batching=f"single_slot_transactional_{target_verify_mode}",
        )
        self.last_batch_generation["speculative_mtp"].update(
            {
                "draft_model": "architecture_shaped_nextn",
                "draft_n_max": candidate_budget,
                "nextn_block_id": int(config.ignored_block_ids[0]),
                "target_verify": f"transactional_{target_verify_mode}",
            }
        )
        return outputs

    @_target_arch_scoped
    def generate_speculative_mtp_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        """Run the direct greedy compatibility/diagnostic MTP route.

        Public LLM MTP requests use EngineService child ownership when the
        resident adapter supports it. This entry remains for direct comparison
        callers (including specdec2_perf_bridge) and non-staged compatibility;
        sampled acceptance belongs to the staged adapter, not this method.
        """

        if request.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        raise_if_generation_deadline_expired(request)
        if not self.supports_speculative_mtp:
            raise NotImplementedError("GGUF speculative MTP requires Qwen NextN tensors")
        config, _block_id, _required = _gguf_mtp_required_tensor_names(self.weight_index)
        plan = _gguf_sampler_plan(request)
        if plan.mode is not SamplingMode.GREEDY_FAST:
            raise NotImplementedError("GGUF speculative MTP currently supports only greedy-fast sampling")
        if request.max_tokens == 0:
            return self.generate_detailed(request)
        if not config.is_moe:
            return self._generate_dense_speculative_mtp_detailed(request, config=config)

        request_start = time.perf_counter()
        encoded_prompts: dict[int, list[int]] = {}
        tokenize_ms_by_request: dict[int, float] = {}
        for row_index, prompt in enumerate(request.prompts):
            (
                encoded_prompts[row_index],
                tokenize_ms_by_request[row_index],
            ) = _encode_prompt_timed(self.tokenizer, prompt)
        if any(
            len(prompt_ids) < _GGUF_MTP_CONTEXT_REPLAY_MIN_PROMPT_TOKENS
            for prompt_ids in encoded_prompts.values()
        ):
            with _temporary_env({"HIPENGINE_GGUF_DECODE_REPACK": "1"}):
                return self.generate_detailed(request)

        outputs: list[GenerationOutput] = []
        prompt_rows_by_request: dict[int, list[int]] = {}
        generated_ids_by_request: dict[int, list[int]] = {}
        token_logprobs_by_request: dict[int, list[TokenLogprob]] = {}
        mtp_cycles_by_request: dict[int, list[dict[str, Any]]] = {}

        with self._mtp_serving_lock, _temporary_env(_LLAMA_COMPAT_MTP_ENV) as base_env:
            assets_load_start = time.perf_counter()
            assets = self._load_mtp_serving_assets()
            assets_load_ms = _timing_ms_since(assets_load_start)
            if len(request.prompts) == 1:
                shared_runner = self._prepared_shared_runner()
                session_open_start = time.perf_counter()
                with self._resident_session_scope(
                    shared_runner=shared_runner,
                    pool_name="mtp_target",
                    use_wmma_prefill=_resident_session_wmma_prefill_default(),
                    use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                ) as (session, _session_reused):
                    session_open_ms = _timing_ms_since(session_open_start)
                    runtime = session.runtime
                    draft_open_start = time.perf_counter()
                    resident_draft, draft_pool_key, _draft_reused = self._acquire_mtp_draft_runner(
                        assets,
                        runtime=runtime,
                        pool_enabled=shared_runner is not None,
                    )
                    draft_open_ms = _timing_ms_since(draft_open_start)
                    release_draft_to_pool = False
                    try:
                        for row_index, prompt in enumerate(request.prompts):
                            raise_if_generation_deadline_expired(request)
                            prompt_ids = encoded_prompts[row_index]
                            prompt_rows_by_request[row_index] = prompt_ids
                            if not prompt_ids:
                                raise ValueError("GGUF prompt tokenization produced no token IDs")
                            run = self._generate_speculative_mtp_llama_compat(
                                session,
                                resident_draft,
                                assets,
                                prompt_ids,
                                request,
                                base_env=base_env,
                            )
                            generated_ids = list(run.generated_ids)
                            generated_ids_by_request[row_index] = generated_ids
                            mtp_cycles_by_request[row_index] = list(run.cycles)
                            timing = dict(run.timing)
                            timing["session_open_ms"] = session_open_ms
                            timing["draft_open_ms"] = draft_open_ms
                            timing["assets_load_ms"] = assets_load_ms
                            timing["tokenize_ms"] = tokenize_ms_by_request.get(row_index, 0.0)
                            _add_mtp_cycle_timing_metrics(timing, run.cycles)
                            _timing_set(timing, "request_total_ms", request_start)
                            outputs.append(
                                self._mtp_generation_output(
                                    prompt_ids,
                                    generated_ids,
                                    request,
                                    row_index=row_index,
                                    resident_slot_count=1,
                                    timing=timing,
                                )
                            )
                        release_draft_to_pool = True
                    finally:
                        self._release_mtp_draft_runner(
                            draft_pool_key if release_draft_to_pool else None,
                            resident_draft,
                        )
                resident_slot_count = 1
                target_verify_batching = "single_slot"
            else:
                shared_runner = self._prepared_shared_runner()
                if shared_runner is None:
                    with Qwen35GGUFFullStackRunner(
                        self.model_path,
                        **self._target_short_attention_session_kwargs(),
                        target_fp16_recurrent_state=getattr(
                            self,
                            "target_fp16_recurrent_state",
                            None,
                        ),
                        target_verifier_prefill_gdn_capture=getattr(
                            self,
                            "target_verifier_prefill_gdn_capture",
                            None,
                        ),
                        target_router_f32w_coop=getattr(
                            self,
                            "target_router_f32w_coop",
                            None,
                        ),
                        target_router_f32w_persistent_counter=getattr(
                            self,
                            "target_router_f32w_persistent_counter",
                            None,
                        ),
                        target_q8_t16_rowtile_all=getattr(
                            self,
                            "target_q8_t16_rowtile_all",
                            None,
                        ),
                        target_verify_f32_residual=getattr(
                            self,
                            "target_verify_f32_residual",
                            None,
                        ),
                        target_verify_f32_post_norm=getattr(
                            self,
                            "target_verify_f32_post_norm",
                            None,
                        ),
                        target_q4_t16_dual_silu_r28=getattr(
                            self,
                            "target_q4_t16_dual_silu_r28",
                            None,
                        ),
                    ) as local_runner:
                        resident_slot_count, target_verify_batching = self._generate_prepared_mtp_serving_slots(
                            local_runner,
                            assets,
                            encoded_prompts,
                            request,
                            base_env=base_env,
                            prompt_rows_by_request=prompt_rows_by_request,
                            generated_ids_by_request=generated_ids_by_request,
                            mtp_cycles_by_request=mtp_cycles_by_request,
                            tokenize_ms_by_request=tokenize_ms_by_request,
                            assets_load_ms=assets_load_ms,
                            pool_sessions=False,
                            outputs=outputs,
                        )
                else:
                    resident_slot_count, target_verify_batching = self._generate_prepared_mtp_serving_slots(
                        shared_runner,
                        assets,
                        encoded_prompts,
                        request,
                        base_env=base_env,
                        prompt_rows_by_request=prompt_rows_by_request,
                        generated_ids_by_request=generated_ids_by_request,
                        mtp_cycles_by_request=mtp_cycles_by_request,
                        tokenize_ms_by_request=tokenize_ms_by_request,
                        assets_load_ms=assets_load_ms,
                        pool_sessions=True,
                        outputs=outputs,
                    )

        timing_batch_id: str | None = None
        if len(outputs) > 1:
            timing_batch_id = _new_gguf_timing_batch_id("mtp")
            outputs = _with_batch_timing_ownership(outputs, batch_id=timing_batch_id)
        self.last_generation_outputs = tuple(outputs)
        self.last_batch_generation = _gguf_mtp_last_batch_generation(
            self.tokenizer,
            request,
            plan,
            prompt_rows_by_request,
            generated_ids_by_request,
            token_logprobs_by_request,
            outputs=self.last_generation_outputs,
            cycles_by_request=mtp_cycles_by_request,
            resident_slot_count=resident_slot_count,
            target_verify_batching=target_verify_batching,
        )
        if timing_batch_id is not None:
            self.last_batch_generation.update(
                {
                    "batch_id": timing_batch_id,
                    "group_rows": len(outputs),
                    "timing_scope": "batch",
                    "timing_owner": True,
                }
            )
        return outputs

    def _generate_prepared_mtp_serving_slots(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        assets: _GGUFMTPServingAssets,
        encoded_prompts: dict[int, list[int]],
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
        prompt_rows_by_request: dict[int, list[int]],
        generated_ids_by_request: dict[int, list[int]],
        mtp_cycles_by_request: dict[int, list[dict[str, Any]]],
        tokenize_ms_by_request: dict[int, float],
        assets_load_ms: float,
        pool_sessions: bool,
        outputs: list[GenerationOutput],
    ) -> tuple[int, str]:
        slots_open_start = time.perf_counter()
        slots = self._open_mtp_serving_slots(
            shared_runner,
            assets,
            encoded_prompts,
            request,
            pool_sessions=pool_sessions,
        )
        slots_open_ms = _timing_ms_since(slots_open_start)
        resident_slot_count = len(slots)
        target_verify_batching = "per_slot_serial" if resident_slot_count > 1 else "single_slot"
        release_slots_to_pool = False
        try:
            slots_run_start = time.perf_counter()
            self._run_mtp_serving_slots(slots, assets, request, base_env=base_env)
            slots_run_ms = _timing_ms_since(slots_run_start)
            if resident_slot_count > 1 and any("target_verify_batch_ms" in slot.timing for slot in slots):
                target_verify_batching = "packed_slot_batch"
            for slot in slots:
                prompt_rows_by_request[slot.request_id] = list(slot.prompt_ids)
                generated_ids = list(slot.generated_ids)
                generated_ids_by_request[slot.request_id] = generated_ids
                mtp_cycles_by_request[slot.request_id] = list(slot.cycles)
                timing = dict(slot.timing)
                timing["tokenize_ms"] = tokenize_ms_by_request.get(slot.request_id, 0.0)
                timing["assets_load_ms"] = assets_load_ms
                timing["slots_open_ms"] = slots_open_ms
                timing["slots_run_ms"] = slots_run_ms
                _add_mtp_cycle_timing_metrics(timing, slot.cycles)
                outputs.append(
                    self._mtp_generation_output(
                        slot.prompt_ids,
                        generated_ids,
                        request,
                        row_index=slot.request_id,
                        resident_slot_count=resident_slot_count,
                        timing=timing,
                    )
                )
            release_slots_to_pool = True
        finally:
            self._close_mtp_serving_slots(slots, reuse=release_slots_to_pool)
        return resident_slot_count, target_verify_batching

    def _mtp_generation_output(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        request: GenerationRequest,
        *,
        row_index: int,
        resident_slot_count: int,
        timing: dict[str, float] | None = None,
    ) -> GenerationOutput:
        return GenerationOutput(
            text=self.tokenizer.decode(generated_ids),
            generated_token_ids=generated_ids,
            finish_details=_gguf_finish_details(generated_ids, self.tokenizer, request),
            telemetry=_gguf_telemetry(
                prompt_ids,
                generated_ids,
                request,
                row_index=row_index,
                execution_path="gguf_llama_compat_mtp_server",
                native_compact_prefill=False,
                native_caware_decode=False,
                serial_decode_fallback=False,
                native_sampler_rows=False,
                timing=timing,
            ),
        )

    def _load_mtp_serving_assets(self) -> _GGUFMTPServingAssets:
        cached = self._mtp_serving_assets
        if cached is not None:
            return cached
        reader = GGUFReader(self.model_path)
        try:
            config, block_id, required_names = _gguf_mtp_required_tensor_names(reader.info)
        except ValueError as exc:
            raise NotImplementedError(str(exc)) from exc
        weights: dict[str, tuple[np.ndarray, int, tuple[int, ...]]] = {}
        required = set(required_names)
        for tensor in reader.info.tensors:
            if tensor.name in required:
                weights[tensor.name] = (
                    reader.tensor_data(tensor.name),
                    int(tensor.ggml_type),
                    tuple(tensor.shape),
                )
        missing = sorted(required.difference(weights))
        if missing:
            raise NotImplementedError(
                "GGUF speculative MTP requires missing tensor(s): " + ", ".join(missing[:8])
            )
        token_embd_f32 = dequantize_gguf_data(
            weights["token_embd.weight"][0],
            weights["token_embd.weight"][1],
        ).astype(np.float32, copy=False)
        rope_cos, rope_sin = _gguf_rope_tables(
            max_positions=262144,
            rotary_dim=int(config.rope_dimension_count),
            base=float(config.rope_freq_base),
        )
        assets = _GGUFMTPServingAssets(
            weights=weights,
            token_embd_f32=np.ascontiguousarray(token_embd_f32, dtype=np.float32),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            config=config,
            nextn_block_id=block_id,
        )
        self._mtp_serving_assets = assets
        return assets

    def _open_mtp_serving_slots(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        assets: _GGUFMTPServingAssets,
        encoded_prompts: dict[int, list[int]],
        request: GenerationRequest,
        *,
        pool_sessions: bool,
    ) -> list[_GGUFMTPServingSlot]:
        packed_slots = self._try_open_mtp_serving_slots_batch_prefill(
            shared_runner,
            assets,
            encoded_prompts,
            request,
            pool_sessions=pool_sessions,
        )
        if packed_slots is not None:
            return packed_slots
        slots: list[_GGUFMTPServingSlot] = []
        try:
            for row_index in range(len(request.prompts)):
                raise_if_generation_deadline_expired(request)
                prompt_ids = encoded_prompts[row_index]
                if not prompt_ids:
                    raise ValueError("GGUF prompt tokenization produced no token IDs")
                slots.append(
                    self._open_mtp_serving_slot(
                        shared_runner,
                        assets,
                        prompt_ids,
                        request,
                        request_id=row_index,
                        pool_sessions=pool_sessions,
                    )
                )
        except Exception:
            self._close_mtp_serving_slots(slots, reuse=False)
            raise
        return slots

    def _try_open_mtp_serving_slots_batch_prefill(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        assets: _GGUFMTPServingAssets,
        encoded_prompts: dict[int, list[int]],
        request: GenerationRequest,
        *,
        pool_sessions: bool,
    ) -> list[_GGUFMTPServingSlot] | None:
        if len(request.prompts) <= 1:
            return None
        if len(request.prompts) > _MTP_SERVING_PREFILL_MAX_SLOTS:
            return None
        if not callable(getattr(Qwen35GGUFResidentSession, "prefill_batch_native", None)):
            return None

        acquired: list[dict[str, Any]] = []

        def close_acquired() -> None:
            for entry in reversed(acquired):
                slot = entry.get("slot")
                if isinstance(slot, _GGUFMTPServingSlot):
                    _free_mtp_buffers(slot.mtp_buffers, runtime=slot.session.runtime)
                    self._release_mtp_draft_runner(None, slot.resident_draft)
                    slot.session.close()
                    continue
                draft = entry.get("resident_draft")
                if draft is not None:
                    self._release_mtp_draft_runner(None, draft)
                session = entry.get("session")
                if isinstance(session, Qwen35GGUFResidentSession):
                    session.close()

        try:
            for row_index in range(len(request.prompts)):
                raise_if_generation_deadline_expired(request)
                prompt_ids = encoded_prompts[row_index]
                if not prompt_ids:
                    raise ValueError("GGUF prompt tokenization produced no token IDs")
                slot_open_start = time.perf_counter()
                timing: dict[str, float] = {}
                session_open_start = time.perf_counter()
                session, session_pool_key, _session_reused = self._acquire_shared_session(
                    shared_runner,
                    pool_name="mtp_target",
                    use_wmma_prefill=_resident_session_wmma_prefill_default(),
                    use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                ) if pool_sessions else (
                    Qwen35GGUFResidentSession(
                        self.model_path,
                        runtime=shared_runner.runtime,
                        shared_runner=shared_runner,
                        use_wmma_prefill=_resident_session_wmma_prefill_default(),
                        use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                        **self._target_short_attention_session_kwargs(),
                        **self._target_verifier_rowtile_session_kwargs(),
                        **self._target_fp16_recurrent_state_session_kwargs(),
                        **self._target_verifier_prefill_gdn_capture_session_kwargs(),
                        **self._target_router_policy_session_kwargs(),
                        **self._target_q8_t16_rowtile_all_session_kwargs(),
                        **self._target_verify_f32_session_kwargs(),
                        **self._target_q4_t16_dual_silu_r28_session_kwargs(),
                    ),
                    None,
                    False,
                )
                _timing_set(timing, "session_open_ms", session_open_start)
                runtime = session.runtime
                draft_open_start = time.perf_counter()
                resident_draft, draft_pool_key, _draft_reused = self._acquire_mtp_draft_runner(
                    assets,
                    runtime=runtime,
                    pool_enabled=pool_sessions,
                )
                _timing_set(timing, "draft_open_ms", draft_open_start)
                acquired.append(
                    {
                        "request_id": int(row_index),
                        "prompt_ids": list(prompt_ids),
                        "slot_open_start": slot_open_start,
                        "timing": timing,
                        "session": session,
                        "session_pool_key": session_pool_key,
                        "resident_draft": resident_draft,
                        "draft_pool_key": draft_pool_key,
                    }
                )

            # The packed route can refuse an unsupported slab or resource
            # shape. That is a route decision, not a failure of the request: release
            # what was acquired and decline so the per-request slot path serves it.
            try:
                owner_session = acquired[0]["session"]
                prefill_batch = getattr(owner_session, "prefill_batch_native", None)
                if not callable(prefill_batch):
                    raise NotImplementedError("resident session has no packed prefill entry point")
                prefill_results_by_slot: list[Any | None] = [None] * len(acquired)
                prefill_ms_by_slot = [0.0] * len(acquired)
                chunk_start_index = 0
                while chunk_start_index < len(acquired):
                    remaining = len(acquired) - chunk_start_index
                    take = min(_MTP_SERVING_PREFILL_MAX_SLOTS, remaining)
                    if remaining > _MTP_SERVING_PREFILL_MAX_SLOTS and remaining - take == 1:
                        take -= 1
                    chunk_entries = acquired[chunk_start_index:chunk_start_index + take]
                    chunk_owner = chunk_entries[0]["session"]
                    chunk_prefill_batch = getattr(chunk_owner, "prefill_batch_native", None)
                    if not callable(chunk_prefill_batch):
                        raise NotImplementedError("resident session has no packed prefill entry point")
                    prompt_batch = [tuple(entry["prompt_ids"]) for entry in chunk_entries]
                    session_batch = [entry["session"] for entry in chunk_entries]
                    prefill_start = time.perf_counter()
                    chunk_results = chunk_prefill_batch(
                        prompt_batch,
                        sessions=session_batch,
                        return_logits=False,
                        return_hidden_seeds=True,
                    )
                    prefill_ms = _timing_ms_since(prefill_start)
                    if chunk_results is None:
                        raise NotImplementedError("packed MTP prefill returned no results")
                    chunk_results = list(chunk_results)
                    if len(chunk_results) != len(chunk_entries):
                        raise RuntimeError(
                            f"packed MTP prefill returned {len(chunk_results)} result(s) "
                            f"for {len(chunk_entries)} slot(s)"
                        )
                    for offset, result in enumerate(chunk_results):
                        slot_index = chunk_start_index + offset
                        prefill_results_by_slot[slot_index] = result
                        prefill_ms_by_slot[slot_index] = prefill_ms
                    chunk_start_index += take
            except NotImplementedError:
                close_acquired()
                return None

            slots: list[_GGUFMTPServingSlot] = []
            hidden_size = int(assets.token_embd_f32.shape[1])
            qk_head_dim = int(
                np.asarray(
                    assets.weights[f"blk.{assets.nextn_block_id}.attn_q_norm.weight"][0]
                ).shape[0]
            )
            max_cycles = max(1, int(request.max_tokens))
            for entry, prefill_result, prefill_ms in zip(
                acquired,
                prefill_results_by_slot,
                prefill_ms_by_slot,
                strict=True,
            ):
                if prefill_result is None:
                    raise RuntimeError("packed MTP prefill did not populate every slot result")
                session = entry["session"]
                resident_draft = entry["resident_draft"]
                timing = entry["timing"]
                prompt_ids = entry["prompt_ids"]
                prompt_hidden_rows = np.ascontiguousarray(
                    getattr(prefill_result, "hidden_seeds"),
                    dtype=np.float32,
                )
                if prompt_hidden_rows.shape != (len(prompt_ids), hidden_size):
                    raise RuntimeError(
                        "packed MTP prefill returned hidden rows with shape "
                        f"{prompt_hidden_rows.shape}, expected {(len(prompt_ids), hidden_size)}"
                    )
                _timing_add_ms(timing, "prefill_ms", prefill_ms)
                _timing_add_ms(timing, "prefill_batch_ms", prefill_ms)
                mtp_context_tokens, mtp_context_hidden_rows = _llama_cpp_mtp_catchup_rows(
                    prompt_ids,
                    prompt_hidden_rows,
                )
                prev_token = int(getattr(prefill_result, "token_id"))
                generated_ids = [prev_token]
                seq_position = int(session.position)
                resident_context = _new_mtp_context(
                    session,
                    token_id=prev_token,
                    position=int(session.position) - 1,
                    mtp_block=resident_draft,
                )
                mtp_device_kv_capacity = max(
                    1,
                    len(mtp_context_tokens) + max_cycles * (2 * 2 + 2) + 4,
                )
                mtp_kv_alloc_start = time.perf_counter()
                mtp_key_cache, mtp_value_cache, mtp_buffers = _allocate_mtp_dense_kv(
                    runtime=session.runtime,
                    capacity=mtp_device_kv_capacity,
                    qk_head_dim=qk_head_dim,
                    kv_heads=2,
                )
                _timing_set(timing, "mtp_kv_alloc_ms", mtp_kv_alloc_start)
                slot = _GGUFMTPServingSlot(
                    request_id=int(entry["request_id"]),
                    prompt_ids=list(prompt_ids),
                    session=session,
                    resident_draft=resident_draft,
                    resident_context=resident_context,
                    mtp_key_cache=mtp_key_cache,
                    mtp_value_cache=mtp_value_cache,
                    mtp_buffers=mtp_buffers,
                    hidden_size=hidden_size,
                    prev_token=prev_token,
                    seq_position=seq_position,
                    generated_ids=generated_ids,
                    timing=timing,
                    session_pool_key=entry["session_pool_key"],
                    draft_pool_key=entry["draft_pool_key"],
                    done=(
                        len(generated_ids) >= int(request.max_tokens)
                        or _gguf_finished(generated_ids, self.tokenizer, request)
                    ),
                )
                if mtp_context_tokens:
                    context_positions = np.asarray(range(len(mtp_context_tokens)), dtype=np.int64)
                    context_tokens = np.asarray(mtp_context_tokens, dtype=np.int64)
                    context_write_start = time.perf_counter()
                    slot.mtp_device_kv_len = resident_draft.write_kv_rows(
                        mtp_context_hidden_rows,
                        context_tokens,
                        positions=context_positions,
                        rope_cos=assets.rope_cos,
                        rope_sin=assets.rope_sin,
                        dense_key_cache=mtp_key_cache,
                        dense_value_cache=mtp_value_cache,
                        dense_cache_len=0,
                    )
                    _timing_add(slot.timing, "mtp_context_write_ms", context_write_start)
                _timing_set(slot.timing, "slot_open_total_ms", float(entry["slot_open_start"]))
                entry["slot"] = slot
                slots.append(slot)
            return slots
        except NotImplementedError:
            close_acquired()
            return None
        except Exception:
            close_acquired()
            raise

    def _open_mtp_serving_slot(
        self,
        shared_runner: Qwen35GGUFFullStackRunner,
        assets: _GGUFMTPServingAssets,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        request_id: int,
        pool_sessions: bool,
    ) -> _GGUFMTPServingSlot:
        from hipengine.core.hip import HipMemcpyKind

        slot_open_start = time.perf_counter()
        timing: dict[str, float] = {}
        session: Qwen35GGUFResidentSession | None = None
        resident_draft: Any | None = None
        mtp_buffers: list[Any] = []
        try:
            session_open_start = time.perf_counter()
            session, session_pool_key, _session_reused = self._acquire_shared_session(
                shared_runner,
                pool_name="mtp_target",
                use_wmma_prefill=_resident_session_wmma_prefill_default(),
                use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
            ) if pool_sessions else (
                Qwen35GGUFResidentSession(
                    self.model_path,
                    runtime=shared_runner.runtime,
                    shared_runner=shared_runner,
                    use_wmma_prefill=_resident_session_wmma_prefill_default(),
                    use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                    **self._target_short_attention_session_kwargs(),
                    **self._target_verifier_rowtile_session_kwargs(),
                    **self._target_fp16_recurrent_state_session_kwargs(),
                    **self._target_verifier_prefill_gdn_capture_session_kwargs(),
                    **self._target_router_policy_session_kwargs(),
                    **self._target_q8_t16_rowtile_all_session_kwargs(),
                    **self._target_verify_f32_session_kwargs(),
                    **self._target_q4_t16_dual_silu_r28_session_kwargs(),
                ),
                None,
                False,
            )
            _timing_set(timing, "session_open_ms", session_open_start)
            runtime = session.runtime
            draft_open_start = time.perf_counter()
            resident_draft, draft_pool_key, _draft_reused = self._acquire_mtp_draft_runner(
                assets,
                runtime=runtime,
                pool_enabled=pool_sessions,
            )
            _timing_set(timing, "draft_open_ms", draft_open_start)
            hidden_size = int(assets.token_embd_f32.shape[1])
            min_bulk_tokens = int(getattr(session.runner.weights.config, "ssm_conv_kernel", 4))
            if len(prompt_ids) >= min_bulk_tokens:
                prefill_start = time.perf_counter()
                prefill_result = session.prefill(
                    prompt_ids,
                    use_bulk=True,
                    bulk_attention_mode="bulk",
                    return_logits=False,
                    capture_hidden_seed_fp32=True,
                )
                _timing_add(timing, "prefill_ms", prefill_start)
                prompt_hidden_rows = np.empty((len(prompt_ids), hidden_size), dtype=np.float32)
                hidden_d2h_start = time.perf_counter()
                runtime.memcpy(
                    prompt_hidden_rows.ctypes.data,
                    session.fp32_verify_hidden_seed_ptr(0),
                    prompt_hidden_rows.nbytes,
                    HipMemcpyKind.DEVICE_TO_HOST,
                )
                _timing_add(timing, "prompt_hidden_d2h_ms", hidden_d2h_start)
                mtp_context_tokens, mtp_context_hidden_rows = _llama_cpp_mtp_catchup_rows(
                    prompt_ids,
                    prompt_hidden_rows,
                )
            else:
                prefill_start = time.perf_counter()
                prefill_result = session.prefill(
                    prompt_ids,
                    return_logits=False,
                    capture_hidden_seed_fp32=True,
                )
                _timing_add(timing, "prefill_ms", prefill_start)
                mtp_context_tokens = []
                mtp_context_hidden_rows = np.empty((0, hidden_size), dtype=np.float32)

            prev_token = int(prefill_result.token_id)
            generated_ids = [prev_token]
            seq_position = int(session.position)
            resident_context = _new_mtp_context(
                session,
                token_id=prev_token,
                position=int(session.position) - 1,
                mtp_block=resident_draft,
            )
            qk_head_dim = int(
                np.asarray(
                    assets.weights[f"blk.{assets.nextn_block_id}.attn_q_norm.weight"][0]
                ).shape[0]
            )
            max_cycles = max(1, int(request.max_tokens))
            mtp_device_kv_capacity = max(
                1,
                len(mtp_context_tokens) + max_cycles * (2 * 2 + 2) + 4,
            )
            mtp_kv_alloc_start = time.perf_counter()
            mtp_key_cache, mtp_value_cache, mtp_buffers = _allocate_mtp_dense_kv(
                runtime=runtime,
                capacity=mtp_device_kv_capacity,
                qk_head_dim=qk_head_dim,
                kv_heads=2,
            )
            _timing_set(timing, "mtp_kv_alloc_ms", mtp_kv_alloc_start)
            slot = _GGUFMTPServingSlot(
                request_id=int(request_id),
                prompt_ids=list(prompt_ids),
                session=session,
                resident_draft=resident_draft,
                resident_context=resident_context,
                mtp_key_cache=mtp_key_cache,
                mtp_value_cache=mtp_value_cache,
                mtp_buffers=mtp_buffers,
                hidden_size=hidden_size,
                prev_token=prev_token,
                seq_position=seq_position,
                generated_ids=generated_ids,
                timing=timing,
                session_pool_key=session_pool_key,
                draft_pool_key=draft_pool_key,
                done=(
                    len(generated_ids) >= int(request.max_tokens)
                    or _gguf_finished(generated_ids, self.tokenizer, request)
                ),
            )
            if mtp_context_tokens:
                context_positions = np.asarray(range(len(mtp_context_tokens)), dtype=np.int64)
                context_tokens = np.asarray(mtp_context_tokens, dtype=np.int64)
                context_write_start = time.perf_counter()
                slot.mtp_device_kv_len = resident_draft.write_kv_rows(
                    mtp_context_hidden_rows,
                    context_tokens,
                    positions=context_positions,
                    rope_cos=assets.rope_cos,
                    rope_sin=assets.rope_sin,
                    dense_key_cache=mtp_key_cache,
                    dense_value_cache=mtp_value_cache,
                    dense_cache_len=0,
                )
                _timing_add(slot.timing, "mtp_context_write_ms", context_write_start)
            _timing_set(slot.timing, "slot_open_total_ms", slot_open_start)
            return slot
        except Exception:
            if mtp_buffers and session is not None:
                _free_mtp_buffers(mtp_buffers, runtime=session.runtime)
            if resident_draft is not None:
                close = getattr(resident_draft, "close", None)
                if callable(close):
                    close()
            if session is not None:
                session.close()
            raise

    def _run_mtp_serving_slots(
        self,
        slots: list[_GGUFMTPServingSlot],
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
    ) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(slots))) as pool:
            for slot in slots:
                slot.worker_pool = pool
            try:
                while any(not slot.done for slot in slots):
                    self._run_mtp_serving_slots_cycle(slots, assets, request, base_env=base_env)
            finally:
                for slot in slots:
                    slot.worker_pool = None

    def _run_mtp_serving_slots_cycle(
        self,
        slots: list[_GGUFMTPServingSlot],
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
        verify_owner_session: Qwen35GGUFResidentSession | None = None,
    ) -> None:
        live_slots = [slot for slot in slots if not slot.done]
        if not live_slots:
            return
        cycle_start = time.perf_counter()
        drafted_cycles: list[_GGUFMTPDraftedCycle] = []

        draft_phase_start = time.perf_counter()
        stream_drafted = self._try_draft_mtp_serving_slots_streams(
            live_slots,
            assets,
            request,
            base_env=base_env,
        )
        if stream_drafted is None:
            for slot in live_slots:
                if slot.done:
                    continue
                raise_if_generation_deadline_expired(request)
                drafted = self._draft_mtp_serving_slot(slot, assets, request, base_env=base_env)
                if drafted is not None:
                    drafted_cycles.append(drafted)
        else:
            drafted_cycles.extend(stream_drafted)
        draft_phase_ms = _timing_ms_since(draft_phase_start)
        for slot in live_slots:
            _timing_add_ms(slot.timing, "slots_draft_phase_ms", draft_phase_ms)

        verify_phase_start = time.perf_counter()
        verified_cycles = self._verify_mtp_serving_cycles(
            drafted_cycles,
            request,
            verify_owner_session=verify_owner_session,
        )
        verify_phase_ms = _timing_ms_since(verify_phase_start)
        for slot in live_slots:
            _timing_add_ms(slot.timing, "slots_verify_phase_ms", verify_phase_ms)

        commit_phase_start = time.perf_counter()
        commit_index = 0
        try:
            for commit_index, verified in enumerate(verified_cycles):
                self._commit_mtp_serving_cycle(verified, assets, request)
        except Exception:
            for verified in verified_cycles[commit_index + 1:]:
                self._free_mtp_serving_cycle_snapshot(verified.drafted)
            raise
        commit_phase_ms = _timing_ms_since(commit_phase_start)
        for slot in live_slots:
            _timing_add_ms(slot.timing, "slots_commit_phase_ms", commit_phase_ms)
            _timing_add(slot.timing, "slots_cycle_wall_ms", cycle_start)

    def _advance_mtp_serving_slot(
        self,
        slot: _GGUFMTPServingSlot,
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
    ) -> None:
        drafted = self._draft_mtp_serving_slot(slot, assets, request, base_env=base_env)
        if drafted is None:
            return
        verified = self._verify_mtp_serving_cycle(drafted, request)
        self._commit_mtp_serving_cycle(verified, assets, request)

    def _try_draft_mtp_serving_slots_streams(
        self,
        live_slots: list[_GGUFMTPServingSlot],
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
    ) -> list[_GGUFMTPDraftedCycle] | None:
        if len(live_slots) <= 1:
            return None
        for slot in live_slots:
            remaining = int(request.max_tokens) - len(slot.generated_ids)
            if remaining <= 1 or slot.resident_context.pending_seed is None:
                return None
            if not callable(getattr(slot.session.runtime, "stream_create", None)):
                return None
            if not callable(getattr(slot.session.runtime, "stream_synchronize", None)):
                return None
            if not callable(getattr(slot.session.runtime, "stream_destroy", None)):
                return None
        for slot in live_slots:
            if slot.draft_stream == 0:
                slot.draft_stream = int(slot.session.runtime.stream_create(nonblocking=True))

        def _draft(slot: _GGUFMTPServingSlot) -> _GGUFMTPDraftedCycle | None:
            raise_if_generation_deadline_expired(request)
            return self._draft_mtp_serving_slot(
                slot,
                assets,
                request,
                base_env=base_env,
                draft_stream=int(slot.draft_stream),
            )

        batch_start = time.perf_counter()
        drafted: list[_GGUFMTPDraftedCycle] = []
        failure: BaseException | None = None
        request_pool = getattr(live_slots[0], "worker_pool", None)
        pool_context = (
            nullcontext(request_pool) if request_pool is not None
            else concurrent.futures.ThreadPoolExecutor(max_workers=len(live_slots))
        )
        with pool_context as pool:
            futures = []
            try:
                for slot in live_slots:
                    futures.append(pool.submit(_draft, slot))
            except BaseException as exc:
                failure = exc
            for future in futures:
                try:
                    result = future.result()
                    if result is not None:
                        drafted.append(result)
                except BaseException as exc:
                    if failure is None:
                        failure = exc
        if failure is not None:
            for result in drafted:
                try:
                    self._free_mtp_serving_cycle_snapshot(result)
                except BaseException as exc:
                    failure.add_note(f"draft snapshot cleanup failed: {exc}")
            raise failure
        batch_ms = _timing_ms_since(batch_start)
        for slot in live_slots:
            _timing_add_ms(slot.timing, "draft_stream_batch_ms", batch_ms)
        return drafted

    def _draft_mtp_serving_slot(
        self,
        slot: _GGUFMTPServingSlot,
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
        draft_stream: int = 0,
    ) -> _GGUFMTPDraftedCycle | None:
        advance_start = time.perf_counter()
        remaining = int(request.max_tokens) - len(slot.generated_ids)
        if remaining <= 0:
            slot.done = True
            _timing_add(slot.timing, "slot_advance_total_ms", advance_start)
            return None
        if remaining <= 1:
            ar_tail_start = time.perf_counter()
            with _exact_env(base_env):
                step = slot.session.step(
                    slot.prev_token,
                    return_logits=False,
                    capture_hidden_seed_fp32=True,
                )
            _timing_add(slot.timing, "ar_tail_ms", ar_tail_start)
            token = int(step.token_id)
            slot.generated_ids.append(token)
            slot.prev_token = token
            slot.seq_position += 1
            slot.cycles.append(
                {
                    "mode": "ar_tail",
                    "generated_draft_tokens": 0,
                    "accepted_draft_tokens": 0,
                    "visible_output_tokens": 1,
                }
            )
            slot.done = True
            _timing_add(slot.timing, "slot_advance_total_ms", advance_start)
            return None

        draft_n_max = min(2, remaining - 1)
        if slot.resident_context.pending_seed is None:
            raise RuntimeError("resident MTP context has no pending seed")
        cycle_mtp_kv_base_len = int(slot.mtp_device_kv_len)
        draft_start = time.perf_counter()
        draft_tokens, _draft_topk, slot.mtp_device_kv_len = slot.resident_draft.propose_chain_from_device_seed(
            int(slot.resident_context.pending_seed.hidden_ptr),
            start_token=slot.prev_token,
            start_position=slot.seq_position,
            draft_n_max=draft_n_max,
            top_k=1,
            rope_cos=assets.rope_cos,
            rope_sin=assets.rope_sin,
            dense_key_cache=slot.mtp_key_cache,
            dense_value_cache=slot.mtp_value_cache,
            dense_cache_len=slot.mtp_device_kv_len,
            draft_p_min=0.0,
            stream=draft_stream,
        )
        _timing_add(slot.timing, "draft_propose_ms", draft_start)
        draft_tokens = [int(token) for token in draft_tokens]
        if not draft_tokens:
            ar_tail_start = time.perf_counter()
            with _exact_env(base_env):
                step = slot.session.step(
                    slot.prev_token,
                    return_logits=False,
                    capture_hidden_seed_fp32=True,
                )
            _timing_add(slot.timing, "ar_tail_ms", ar_tail_start)
            token = int(step.token_id)
            slot.generated_ids.append(token)
            slot.prev_token = token
            slot.seq_position += 1
            slot.done = (
                len(slot.generated_ids) >= int(request.max_tokens)
                or _gguf_finished(slot.generated_ids, self.tokenizer, request)
            )
            _timing_add(slot.timing, "slot_advance_total_ms", advance_start)
            return None

        block_inputs = [int(slot.prev_token)] + draft_tokens
        block_start = int(slot.seq_position)
        direct_commit_exact = block_start + len(block_inputs) < 1024
        return _GGUFMTPDraftedCycle(
            slot=slot,
            advance_start=advance_start,
            cycle_mtp_kv_base_len=cycle_mtp_kv_base_len,
            draft_tokens=draft_tokens,
            block_inputs=block_inputs,
            block_start=block_start,
            direct_commit_exact=direct_commit_exact,
        )

    def _verify_mtp_serving_cycle(
        self,
        drafted: _GGUFMTPDraftedCycle,
        request: GenerationRequest,
    ) -> _GGUFMTPVerifiedCycle:
        return self._verify_mtp_serving_cycles([drafted], request)[0]

    def _verify_mtp_serving_cycles(
        self,
        drafted_cycles: list[_GGUFMTPDraftedCycle],
        request: GenerationRequest,
        *,
        verify_owner_session: Qwen35GGUFResidentSession | None = None,
    ) -> list[_GGUFMTPVerifiedCycle]:
        _ = request
        if not drafted_cycles:
            return []
        try:
            for drafted in drafted_cycles:
                slot = drafted.slot
                snapshot_start = time.perf_counter()
                snapshot = (
                    slot.session._linear_state_snapshot()
                    if not drafted.direct_commit_exact
                    else None
                )
                drafted.snapshot = snapshot
                if snapshot is not None:
                    _timing_add(slot.timing, "linear_state_snapshot_ms", snapshot_start)
            block_results = self._try_verify_mtp_serving_cycles_batch(
                drafted_cycles,
                verify_owner_session=verify_owner_session,
            )
            if block_results is None:
                block_results = []
                for drafted in drafted_cycles:
                    slot = drafted.slot
                    verify_start = time.perf_counter()
                    block_result = slot.session.verify_target_block(
                        drafted.block_inputs,
                        bulk_attention_mode="bulk",
                        use_wmma_prefill=_mtp_serving_target_wmma_for(self),
                        capture_linear_state_rows=True,
                        capture_prefill_gdn=True,
                        defer_linear_state_commit=True,
                    )
                    _timing_add(slot.timing, "target_verify_ms", verify_start)
                    block_results.append(block_result)
            if len(block_results) != len(drafted_cycles):
                raise RuntimeError(
                    f"MTP target batch verifier returned {len(block_results)} result(s) "
                    f"for {len(drafted_cycles)} drafted cycle(s)"
                )
            verified: list[_GGUFMTPVerifiedCycle] = []
            for drafted, block_result in zip(drafted_cycles, block_results, strict=True):
                block_target_tokens = [int(token) for token in block_result.token_ids]
                acceptance = _llama_cpp_acceptance_from_target_samples(
                    drafted.draft_tokens,
                    block_target_tokens,
                )
                verified.append(
                    _GGUFMTPVerifiedCycle(
                        drafted=drafted,
                        block_result=block_result,
                        block_target_tokens=block_target_tokens,
                        acceptance=acceptance,
                    )
                )
            return verified
        except BaseException as failure:
            for drafted in drafted_cycles:
                try:
                    self._free_mtp_serving_cycle_snapshot(drafted)
                except BaseException as exc:
                    failure.add_note(f"verifier snapshot cleanup failed: {exc}")
            raise

    def _try_verify_mtp_serving_cycles_batch(
        self,
        drafted_cycles: list[_GGUFMTPDraftedCycle],
        *,
        verify_owner_session: Qwen35GGUFResidentSession | None = None,
    ) -> list[Any] | None:
        if len(drafted_cycles) <= 1:
            return None
        chunks: list[list[_GGUFMTPDraftedCycle]] = []
        index = 0
        while index < len(drafted_cycles):
            remaining = len(drafted_cycles) - index
            take = min(_MTP_SERVING_VERIFY_MAX_SLOTS, remaining)
            if remaining > _MTP_SERVING_VERIFY_MAX_SLOTS and remaining - take == 1:
                take -= 1
            chunks.append(drafted_cycles[index:index + take])
            index += take
        if len(chunks) > 1:
            streamed_results = self._try_verify_mtp_serving_cycle_chunks_streams(chunks)
            if streamed_results is not None:
                return streamed_results
        block_results: list[Any] = []
        for chunk in chunks:
            chunk_results = self._verify_mtp_serving_cycle_chunk(
                chunk,
                verify_owner_session=verify_owner_session,
            )
            if chunk_results is None:
                if block_results:
                    raise RuntimeError("packed target verifier chunk failed after a prior chunk advanced state")
                return None
            block_results.extend(chunk_results)
        return block_results

    def _try_verify_mtp_serving_cycle_chunks_streams(
        self,
        chunks: list[list[_GGUFMTPDraftedCycle]],
    ) -> list[Any] | None:
        if len(chunks) <= 1:
            return None
        for chunk in chunks:
            if not chunk:
                return None
            owner_slot = chunk[0].slot
            runtime = getattr(owner_slot.session, "runtime", None)
            if not callable(getattr(runtime, "stream_create", None)):
                return None
            if not callable(getattr(runtime, "stream_synchronize", None)):
                return None
            if not callable(getattr(runtime, "stream_destroy", None)):
                return None
            if not callable(getattr(owner_slot.session, "verify_target_blocks_batch", None)):
                return None
        for chunk in chunks:
            owner_slot = chunk[0].slot
            if owner_slot.verify_stream == 0:
                owner_slot.verify_stream = int(owner_slot.session.runtime.stream_create(nonblocking=True))

        def verify_chunk(chunk: list[_GGUFMTPDraftedCycle]) -> list[Any] | None:
            return self._verify_mtp_serving_cycle_chunk(
                chunk,
                stream=int(chunk[0].slot.verify_stream),
            )

        stream_start = time.perf_counter()
        failure: BaseException | None = None
        request_pool = getattr(chunks[0][0].slot, "worker_pool", None)
        pool_context = (
            nullcontext(request_pool) if request_pool is not None
            else concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks))
        )
        with pool_context as pool:
            futures = []
            try:
                for chunk in chunks:
                    futures.append((chunk, pool.submit(verify_chunk, chunk)))
            except BaseException as exc:
                failure = exc
            chunk_results: list[tuple[list[_GGUFMTPDraftedCycle], list[Any]]] = []
            for chunk, future in futures:
                try:
                    result = future.result()
                    if result is None:
                        raise RuntimeError("streamed packed target verifier chunk failed after launch")
                    chunk_results.append((chunk, result))
                except BaseException as exc:
                    if failure is None:
                        failure = exc
                    else:
                        failure.add_note(f"additional verifier worker failure: {exc}")
        if failure is not None:
            raise failure
        stream_ms = _timing_ms_since(stream_start)
        block_results: list[Any] = []
        for chunk, result in chunk_results:
            for drafted in chunk:
                _timing_add_ms(drafted.slot.timing, "target_verify_stream_chunks_ms", stream_ms)
            block_results.extend(result)
        return block_results

    def _verify_mtp_serving_cycle_chunk(
        self,
        chunk: list[_GGUFMTPDraftedCycle],
        *,
        stream: int = 0,
        verify_owner_session: Qwen35GGUFResidentSession | None = None,
    ) -> list[Any] | None:
        first_session = verify_owner_session or chunk[0].slot.session
        verify_batch = getattr(first_session, "verify_target_blocks_batch", None)
        if not callable(verify_batch):
            return None
        jobs = [
            {
                "session": drafted.slot.session,
                "input_token_ids": tuple(int(token) for token in drafted.block_inputs),
                "bulk_attention_mode": "bulk",
                "use_wmma_prefill": _mtp_serving_target_wmma_for(self),
                "capture_linear_state_rows": True,
                "defer_linear_state_commit": True,
                "defer_state_scatter": True,
            }
            for drafted in chunk
        ]
        verify_start = time.perf_counter()
        try:
            if stream:
                batch_result = verify_batch(
                    jobs, stream=int(stream), capture_prefill_gdn=True
                )
            else:
                batch_result = verify_batch(jobs, capture_prefill_gdn=True)
        except NotImplementedError:
            return None
        if batch_result is None:
            return None
        chunk_results = list(batch_result)
        verify_ms = _timing_ms_since(verify_start)
        packed_stage_timings = getattr(first_session, "last_packed_verify_stage_timings_ms", {})
        for drafted in chunk:
            _timing_add_ms(drafted.slot.timing, "target_verify_ms", verify_ms)
            _timing_add_ms(drafted.slot.timing, "target_verify_batch_ms", verify_ms)
            if isinstance(packed_stage_timings, dict):
                for stage_name, stage_ms in packed_stage_timings.items():
                    _timing_add_ms(drafted.slot.timing, f"target_{stage_name}_ms", float(stage_ms))
        return chunk_results

    def _commit_mtp_serving_cycle(
        self,
        verified: _GGUFMTPVerifiedCycle,
        assets: _GGUFMTPServingAssets,
        request: GenerationRequest,
    ) -> None:
        drafted = verified.drafted
        slot = drafted.slot
        snapshot = drafted.snapshot
        block_inputs = drafted.block_inputs
        block_start = drafted.block_start
        block_target_tokens = verified.block_target_tokens
        acceptance = verified.acceptance
        accepted_draft_tokens = int(acceptance["accepted_draft_tokens"])
        consumed_rows = accepted_draft_tokens + 1
        try:
            state_commit_start = time.perf_counter()
            captured_rows = bool(
                getattr(verified.block_result, "linear_state_rows_captured", False)
            )
            deferred_packed_state = getattr(
                verified.block_result,
                "deferred_packed_state",
                None,
            )
            seed_row_count = (
                consumed_rows
                if deferred_packed_state is not None
                else len(block_target_tokens)
            )
            if consumed_rows < len(block_inputs) or drafted.direct_commit_exact:
                if not captured_rows:
                    raise RuntimeError(
                        "direct MTP commit requested without captured linear-state rows"
                    )
                if deferred_packed_state is not None:
                    owner = getattr(deferred_packed_state, "owner", None)
                    commit_deferred = getattr(
                        owner,
                        "_commit_deferred_packed_verify_state",
                        None,
                    )
                    if not callable(commit_deferred):
                        raise RuntimeError(
                            "deferred packed verifier state owner cannot commit rows"
                        )
                    commit_deferred(
                        deferred_packed_state,
                        slot.session,
                        commit_row_index=consumed_rows - 1,
                        position=block_start + consumed_rows,
                        hidden_rows=seed_row_count,
                    )
                else:
                    slot.session._commit_verify_linear_state_row(
                        consumed_rows - 1,
                        position=block_start + consumed_rows,
                    )
            else:
                if snapshot is None:
                    raise RuntimeError(
                        "MTP full-block replay requested without a linear-state snapshot"
                    )
                slot.session._restore_linear_state_snapshot(
                    snapshot,
                    position=block_start,
                )
                replay_result = slot.session.verify_target_block_serial_exact(block_inputs)
                replay_tokens = [int(token) for token in replay_result.token_ids]
                if replay_tokens != block_target_tokens:
                    raise RuntimeError(
                        "MTP serial-exact replay diverged from block verifier rows"
                    )
            _timing_add(slot.timing, "target_state_commit_ms", state_commit_start)
            target_verify_seed_rows = [
                _new_mtp_seed_row(
                    token_id=block_target_tokens[row],
                    position=block_start + row,
                    hidden_ptr=slot.session.fp32_verify_hidden_seed_ptr(row),
                    hidden_size=slot.hidden_size,
                    source=f"verify[{row}]",
                )
                for row in range(seed_row_count)
            ]
        finally:
            self._free_mtp_serving_cycle_snapshot(drafted)

        output_tokens = [int(token) for token in acceptance["output_tokens"]]
        slot.resident_context.record_verify_seeds(target_verify_seed_rows)
        slot.resident_context.accept(accepted_draft_tokens)
        slot.mtp_device_kv_len = min(slot.mtp_device_kv_len, drafted.cycle_mtp_kv_base_len + 1)
        if accepted_draft_tokens > 0:
            commit_tokens = np.asarray(output_tokens[:accepted_draft_tokens], dtype=np.int64)
            commit_positions = np.arange(
                slot.seq_position + 1,
                slot.seq_position + 1 + accepted_draft_tokens,
                dtype=np.int64,
            )
            kv_commit_start = time.perf_counter()
            slot.mtp_device_kv_len = slot.resident_draft.write_kv_rows_from_device_seed_base(
                int(target_verify_seed_rows[0].hidden_ptr),
                commit_tokens,
                positions=commit_positions,
                rope_cos=assets.rope_cos,
                rope_sin=assets.rope_sin,
                dense_key_cache=slot.mtp_key_cache,
                dense_value_cache=slot.mtp_value_cache,
                dense_cache_len=slot.mtp_device_kv_len,
            )
            _timing_add(slot.timing, "mtp_kv_commit_ms", kv_commit_start)

        slot.cycles.append(
            {
                "mode": "llama_compat_direct_commit",
                "generated_draft_tokens": len(drafted.draft_tokens),
                "accepted_draft_tokens": accepted_draft_tokens,
                "visible_output_tokens": len(output_tokens),
            }
        )
        slot.prev_token = int(output_tokens[-1])
        slot.seq_position += len(output_tokens)
        stop = False
        for token in output_tokens:
            if len(slot.generated_ids) >= int(request.max_tokens):
                break
            slot.generated_ids.append(int(token))
            if _gguf_finished(slot.generated_ids, self.tokenizer, request):
                stop = True
                break
        slot.done = stop or len(slot.generated_ids) >= int(request.max_tokens)
        _timing_add(slot.timing, "slot_advance_total_ms", drafted.advance_start)

    def _free_mtp_serving_cycle_snapshot(self, drafted: _GGUFMTPDraftedCycle) -> None:
        snapshot = drafted.snapshot
        if snapshot is None:
            return
        slot = drafted.slot
        snapshot_free_start = time.perf_counter()
        slot.session._free_linear_state_snapshot(snapshot)
        drafted.snapshot = None
        _timing_add(slot.timing, "linear_state_snapshot_free_ms", snapshot_free_start)

    def _close_mtp_serving_slots(self, slots: list[_GGUFMTPServingSlot], *, reuse: bool = True) -> None:
        for slot in reversed(slots):
            if slot.verify_stream:
                slot.session.runtime.stream_destroy(int(slot.verify_stream))
                slot.verify_stream = 0
            if slot.draft_stream:
                slot.session.runtime.stream_destroy(int(slot.draft_stream))
                slot.draft_stream = 0
            _free_mtp_buffers(slot.mtp_buffers, runtime=slot.session.runtime)
            self._release_mtp_draft_runner(
                slot.draft_pool_key if reuse else None,
                slot.resident_draft,
            )
            if reuse:
                self._release_shared_session(slot.session_pool_key, slot.session)
            else:
                slot.session.close()

    def _generate_speculative_mtp_llama_compat(
        self,
        session: Qwen35GGUFResidentSession,
        resident_draft: Any,
        assets: _GGUFMTPServingAssets,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        base_env: dict[str, str | None],
    ) -> "_GGUFMTPServingRun":
        from hipengine.core.hip import HipMemcpyKind

        run_start = time.perf_counter()
        timing: dict[str, float] = {}
        runtime = session.runtime
        hidden_size = int(assets.token_embd_f32.shape[1])
        min_bulk_tokens = int(getattr(session.runner.weights.config, "ssm_conv_kernel", 4))
        if len(prompt_ids) >= min_bulk_tokens:
            prefill_start = time.perf_counter()
            prefill_result = session.prefill(
                prompt_ids,
                use_bulk=True,
                bulk_attention_mode="bulk",
                return_logits=False,
                capture_hidden_seed_fp32=True,
            )
            _timing_add(timing, "prefill_ms", prefill_start)
            prompt_hidden_rows = np.empty((len(prompt_ids), hidden_size), dtype=np.float32)
            hidden_d2h_start = time.perf_counter()
            runtime.memcpy(
                prompt_hidden_rows.ctypes.data,
                session.fp32_verify_hidden_seed_ptr(0),
                prompt_hidden_rows.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            _timing_add(timing, "prompt_hidden_d2h_ms", hidden_d2h_start)
            mtp_context_tokens, mtp_context_hidden_rows = _llama_cpp_mtp_catchup_rows(
                prompt_ids,
                prompt_hidden_rows,
            )
        else:
            prefill_start = time.perf_counter()
            prefill_result = session.prefill(
                prompt_ids,
                return_logits=False,
                capture_hidden_seed_fp32=True,
            )
            _timing_add(timing, "prefill_ms", prefill_start)
            mtp_context_tokens = []
            mtp_context_hidden_rows = np.empty((0, hidden_size), dtype=np.float32)

        prev_token = int(prefill_result.token_id)
        generated_ids = [prev_token]
        if _gguf_finished(generated_ids, self.tokenizer, request):
            _timing_set(timing, "mtp_run_total_ms", run_start)
            return _GGUFMTPServingRun(generated_ids=generated_ids, cycles=[], timing=timing)

        seq_position = int(session.position)
        resident_context = _new_mtp_context(
            session,
            token_id=prev_token,
            position=int(session.position) - 1,
            mtp_block=resident_draft,
        )
        qk_head_dim = int(
            np.asarray(
                assets.weights[f"blk.{assets.nextn_block_id}.attn_q_norm.weight"][0]
            ).shape[0]
        )
        max_cycles = max(1, int(request.max_tokens))
        mtp_device_kv_capacity = max(
            1,
            len(mtp_context_tokens) + max_cycles * (2 * 2 + 2) + 4,
        )
        mtp_kv_alloc_start = time.perf_counter()
        mtp_key_cache, mtp_value_cache, mtp_buffers = _allocate_mtp_dense_kv(
            runtime=runtime,
            capacity=mtp_device_kv_capacity,
            qk_head_dim=qk_head_dim,
            kv_heads=2,
        )
        _timing_set(timing, "mtp_kv_alloc_ms", mtp_kv_alloc_start)
        cycles: list[dict[str, Any]] = []
        mtp_device_kv_len = 0
        try:
            if mtp_context_tokens:
                context_positions = np.asarray(range(len(mtp_context_tokens)), dtype=np.int64)
                context_tokens = np.asarray(mtp_context_tokens, dtype=np.int64)
                context_write_start = time.perf_counter()
                mtp_device_kv_len = resident_draft.write_kv_rows(
                    mtp_context_hidden_rows,
                    context_tokens,
                    positions=context_positions,
                    rope_cos=assets.rope_cos,
                    rope_sin=assets.rope_sin,
                    dense_key_cache=mtp_key_cache,
                    dense_value_cache=mtp_value_cache,
                    dense_cache_len=0,
                )
                _timing_add(timing, "mtp_context_write_ms", context_write_start)

            while len(generated_ids) < int(request.max_tokens):
                raise_if_generation_deadline_expired(request)
                remaining = int(request.max_tokens) - len(generated_ids)
                if remaining <= 1:
                    ar_tail_start = time.perf_counter()
                    with _exact_env(base_env):
                        step = session.step(
                            prev_token,
                            return_logits=False,
                            capture_hidden_seed_fp32=True,
                        )
                    _timing_add(timing, "ar_tail_ms", ar_tail_start)
                    token = int(step.token_id)
                    generated_ids.append(token)
                    cycles.append(
                        {
                            "mode": "ar_tail",
                            "generated_draft_tokens": 0,
                            "accepted_draft_tokens": 0,
                            "visible_output_tokens": 1,
                        }
                    )
                    break

                draft_n_max = min(2, remaining - 1)
                if resident_context.pending_seed is None:
                    raise RuntimeError("resident MTP context has no pending seed")
                cycle_mtp_kv_base_len = int(mtp_device_kv_len)

                # N3 is the public c=1 adapter boundary: one call owns proposal,
                # target accept/commit, GGUF reseed, MTP-KV repair, and cursors.
                # Backends/shapes without the registered N2 target graph preserve
                # the established exact loop below.
                native_cycle = getattr(session, "run_native_spec_mtp_cycle", None)
                native_result = None
                if callable(native_cycle):
                    from hipengine.runtime.gguf_native_spec_cycle import (
                        NativeSpecTargetGraphUnsupportedError,
                    )

                    try:
                        native_result = native_cycle(
                            resident_draft,
                            resident_context,
                            root_token=prev_token,
                            root_position=seq_position,
                            candidate_budget=draft_n_max,
                            remaining_decode=remaining,
                            rope_cos=assets.rope_cos,
                            rope_sin=assets.rope_sin,
                            draft_key_cache=mtp_key_cache,
                            draft_value_cache=mtp_value_cache,
                            draft_cache_len=mtp_device_kv_len,
                            cycle_id=len(cycles),
                            transaction_id=len(cycles),
                            capture_prefill_gdn=True,
                        )
                    except NativeSpecTargetGraphUnsupportedError:
                        native_result = None
                    raise_if_generation_deadline_expired(request)
                if native_result is not None:
                    mtp_device_kv_len = int(native_result.draft_cache_len_after)
                    output_tokens = [int(token) for token in native_result.output_token_ids]
                    accepted_draft_tokens = int(native_result.accepted_draft_tokens)
                    _timing_add_ms(timing, "draft_propose_ms", native_result.proposal_wall_ms)
                    _timing_add_ms(timing, "target_verify_ms", native_result.target_wall_ms)
                    _timing_add_ms(
                        timing,
                        "mtp_kv_commit_ms",
                        native_result.mtp_kv_commit_wall_ms,
                    )
                    _timing_add_ms(timing, "native_complete_cycle_ms", native_result.call_wall_ms)
                    cycles.append(
                        {
                            "mode": "llama_compat_native_complete_cycle",
                            "generated_draft_tokens": len(native_result.draft_token_ids),
                            "accepted_draft_tokens": accepted_draft_tokens,
                            "visible_output_tokens": len(output_tokens),
                        }
                    )
                    prev_token = int(output_tokens[-1])
                    seq_position = int(native_result.end_position)
                    stop = False
                    for token in output_tokens:
                        if len(generated_ids) >= int(request.max_tokens):
                            break
                        generated_ids.append(int(token))
                        if _gguf_finished(generated_ids, self.tokenizer, request):
                            stop = True
                            break
                    if stop:
                        break
                    continue

                draft_start = time.perf_counter()
                draft_tokens, _draft_topk, mtp_device_kv_len = resident_draft.propose_chain_from_device_seed(
                    int(resident_context.pending_seed.hidden_ptr),
                    start_token=prev_token,
                    start_position=seq_position,
                    draft_n_max=draft_n_max,
                    top_k=1,
                    rope_cos=assets.rope_cos,
                    rope_sin=assets.rope_sin,
                    dense_key_cache=mtp_key_cache,
                    dense_value_cache=mtp_value_cache,
                    dense_cache_len=mtp_device_kv_len,
                    draft_p_min=0.0,
                )
                _timing_add(timing, "draft_propose_ms", draft_start)
                raise_if_generation_deadline_expired(request)
                draft_tokens = [int(token) for token in draft_tokens]
                if not draft_tokens:
                    ar_tail_start = time.perf_counter()
                    step = session.step(
                        prev_token,
                        return_logits=False,
                        capture_hidden_seed_fp32=True,
                    )
                    _timing_add(timing, "ar_tail_ms", ar_tail_start)
                    token = int(step.token_id)
                    generated_ids.append(token)
                    prev_token = token
                    seq_position += 1
                    continue

                block_inputs = [int(prev_token)] + draft_tokens
                block_start = int(seq_position)
                direct_commit_exact = block_start + len(block_inputs) < 1024
                snapshot_start = time.perf_counter()
                snapshot = None if direct_commit_exact else session._linear_state_snapshot()
                if snapshot is not None:
                    _timing_add(timing, "linear_state_snapshot_ms", snapshot_start)
                try:
                    verify_start = time.perf_counter()
                    block_result = session.verify_target_block(
                        block_inputs,
                        bulk_attention_mode="bulk",
                        use_wmma_prefill=_mtp_serving_target_wmma_for(self),
                        capture_linear_state_rows=True,
                        capture_prefill_gdn=True,
                        defer_linear_state_commit=True,
                    )
                    _timing_add(timing, "target_verify_ms", verify_start)
                    block_target_tokens = [int(token) for token in block_result.token_ids]
                    acceptance = _llama_cpp_acceptance_from_target_samples(
                        draft_tokens,
                        block_target_tokens,
                    )
                    accepted_draft_tokens = int(acceptance["accepted_draft_tokens"])
                    consumed_rows = accepted_draft_tokens + 1
                    state_commit_start = time.perf_counter()
                    captured_rows = bool(
                        getattr(block_result, "linear_state_rows_captured", False)
                    )
                    if consumed_rows < len(block_inputs) or direct_commit_exact:
                        if not captured_rows:
                            raise RuntimeError(
                                "direct MTP commit requested without captured linear-state rows"
                            )
                        session._commit_verify_linear_state_row(
                            consumed_rows - 1,
                            position=block_start + consumed_rows,
                        )
                    else:
                        if snapshot is None:
                            raise RuntimeError(
                                "MTP full-block replay requested without a linear-state snapshot"
                            )
                        session._restore_linear_state_snapshot(
                            snapshot,
                            position=block_start,
                        )
                        replay_result = session.verify_target_block_serial_exact(block_inputs)
                        replay_tokens = [int(token) for token in replay_result.token_ids]
                        if replay_tokens != block_target_tokens:
                            raise RuntimeError(
                                "MTP serial-exact replay diverged from block verifier rows"
                            )
                    _timing_add(timing, "target_state_commit_ms", state_commit_start)
                    seed_row_count = len(block_target_tokens)
                    target_verify_seed_rows = [
                        _new_mtp_seed_row(
                            token_id=block_target_tokens[row],
                            position=block_start + row,
                            hidden_ptr=session.fp32_verify_hidden_seed_ptr(row),
                            hidden_size=hidden_size,
                            source=f"verify[{row}]",
                        )
                        for row in range(seed_row_count)
                    ]
                finally:
                    if snapshot is not None:
                        snapshot_free_start = time.perf_counter()
                        session._free_linear_state_snapshot(snapshot)
                        _timing_add(timing, "linear_state_snapshot_free_ms", snapshot_free_start)

                output_tokens = [int(token) for token in acceptance["output_tokens"]]
                resident_context.record_verify_seeds(target_verify_seed_rows)
                resident_context.accept(accepted_draft_tokens)
                mtp_device_kv_len = min(mtp_device_kv_len, cycle_mtp_kv_base_len + 1)
                if accepted_draft_tokens > 0:
                    commit_tokens = np.asarray(output_tokens[:accepted_draft_tokens], dtype=np.int64)
                    commit_positions = np.arange(
                        seq_position + 1,
                        seq_position + 1 + accepted_draft_tokens,
                        dtype=np.int64,
                    )
                    kv_commit_start = time.perf_counter()
                    mtp_device_kv_len = resident_draft.write_kv_rows_from_device_seed_base(
                        int(target_verify_seed_rows[0].hidden_ptr),
                        commit_tokens,
                        positions=commit_positions,
                        rope_cos=assets.rope_cos,
                        rope_sin=assets.rope_sin,
                        dense_key_cache=mtp_key_cache,
                        dense_value_cache=mtp_value_cache,
                        dense_cache_len=mtp_device_kv_len,
                    )
                    _timing_add(timing, "mtp_kv_commit_ms", kv_commit_start)

                cycles.append(
                    {
                        "mode": "llama_compat_direct_commit",
                        "generated_draft_tokens": len(draft_tokens),
                        "accepted_draft_tokens": accepted_draft_tokens,
                        "visible_output_tokens": len(output_tokens),
                    }
                )
                prev_token = int(output_tokens[-1])
                seq_position += len(output_tokens)
                stop = False
                for token in output_tokens:
                    if len(generated_ids) >= int(request.max_tokens):
                        break
                    generated_ids.append(int(token))
                    if _gguf_finished(generated_ids, self.tokenizer, request):
                        stop = True
                        break
                if stop:
                    break
        finally:
            _free_mtp_buffers(mtp_buffers, runtime=runtime)

        _timing_set(timing, "mtp_run_total_ms", run_start)
        return _GGUFMTPServingRun(generated_ids=generated_ids, cycles=cycles, timing=timing)

    def _generate_greedy(
        self,
        session: Qwen35GGUFResidentSession,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        timing: dict[str, float] | None = None,
    ) -> list[int]:
        generated_ids: list[int] = []
        raise_if_generation_deadline_expired(request)
        prefill_start = time.perf_counter()
        result = session.prefill(prompt_ids, return_logits=False)
        if timing is not None:
            _timing_add(timing, "prefill_ms", prefill_start)
        raise_if_generation_deadline_expired(request)
        generated_ids.append(int(result.token_id))
        if request.ignore_eos or int(result.token_id) != self.tokenizer.eos_token_id:
            remaining = request.max_tokens - 1
            if remaining > 0:
                decode_start = time.perf_counter()
                minimum_fn = getattr(session, "decode_graph_min_replay_steps", None)
                minimum = minimum_fn() if callable(minimum_fn) else None
                use_graph = bool(
                    _gguf_decode_graph_enabled()
                    and minimum is not None
                    and remaining >= int(minimum)
                    and callable(getattr(session, "capture_decode_graph", None))
                )
                if use_graph:
                    graph = session.capture_decode_graph(
                        position=int(session.position),
                        steps_per_replay=1,
                        max_replay_steps=remaining,
                        attention_max_context_len=int(session.position) + remaining,
                    )
                    try:
                        for _ in range(remaining):
                            raise_if_generation_deadline_expired(request)
                            graph.replay(1)
                            step = graph.read_sample(return_logits=False)
                            raise_if_generation_deadline_expired(request)
                            generated_ids.append(int(step.token_id))
                            if (
                                not request.ignore_eos
                                and int(step.token_id) == self.tokenizer.eos_token_id
                            ):
                                break
                    finally:
                        graph.close()
                else:
                    for _ in range(remaining):
                        raise_if_generation_deadline_expired(request)
                        step = session.step(generated_ids[-1], return_logits=False)
                        raise_if_generation_deadline_expired(request)
                        generated_ids.append(int(step.token_id))
                        if (
                            not request.ignore_eos
                            and int(step.token_id) == self.tokenizer.eos_token_id
                        ):
                            break
                if timing is not None:
                    _timing_add(timing, "decode_ms", decode_start)
        return generated_ids

    def _generate_greedy_batch(
        self,
        session: Qwen35GGUFResidentSession,
        prompt_rows_by_request: dict[int, list[int]],
        request: GenerationRequest,
        *,
        capacity: int,
    ) -> _GGUFNativeBatchRun:
        return generate_native_greedy_batch(
            session, prompt_rows_by_request, request,
            capacity=capacity, tokenizer=self.tokenizer,
        )

    def _generate_sampled(
        self,
        session: Qwen35GGUFResidentSession,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        row_index: int,
        timing: dict[str, float] | None = None,
    ) -> GenerationOutput:
        sampling_request = _request_with_tokenizer_eos(request, self.tokenizer)
        state = _gguf_row_sampling_state(sampling_request, prompt_ids, row_index=row_index)
        samples = []
        raise_if_generation_deadline_expired(request)
        result = session.prefill(prompt_ids, return_logits=True)
        raise_if_generation_deadline_expired(request)
        full_vocab_logits_d2h, logits_d2h_bytes = _gguf_logits_d2h_metadata(result)
        sample = _select_from_gguf_logits(result, sampling_request, state, self.tokenizer)
        samples.append(sample)
        generated_ids = [int(sample.token_id)]
        _gguf_queue_json_object_close_if_needed(
            state,
            self.tokenizer,
            _gguf_token_text(self.tokenizer, sample),
            remaining_tokens=request.max_tokens - len(generated_ids),
        )
        if _gguf_finished(generated_ids, self.tokenizer, request):
            return _gguf_generation_output(
                self.tokenizer,
                samples,
                finish_details=_gguf_finish_details(generated_ids, self.tokenizer, request, state),
                telemetry=_gguf_telemetry(
                    prompt_ids,
                    generated_ids,
                    request,
                    row_index=row_index,
                    sampling_state=state,
                    forced_sample=sample,
                    full_vocab_logits_d2h=full_vocab_logits_d2h,
                    logits_d2h_bytes=logits_d2h_bytes,
                    timing=timing,
                ),
            )
        for _ in range(request.max_tokens - 1):
            raise_if_generation_deadline_expired(request)
            step = session.step(generated_ids[-1], return_logits=True)
            raise_if_generation_deadline_expired(request)
            step_full_vocab_logits_d2h, step_logits_d2h_bytes = _gguf_logits_d2h_metadata(step)
            if step_full_vocab_logits_d2h is not None:
                full_vocab_logits_d2h = step_full_vocab_logits_d2h
                logits_d2h_bytes = step_logits_d2h_bytes
            sample = _select_from_gguf_logits(step, sampling_request, state, self.tokenizer)
            samples.append(sample)
            generated_ids.append(int(sample.token_id))
            _gguf_queue_json_object_close_if_needed(
                state,
                self.tokenizer,
                _gguf_token_text(self.tokenizer, sample),
                remaining_tokens=request.max_tokens - len(generated_ids),
            )
            if _gguf_finished(generated_ids, self.tokenizer, request):
                break
        return _gguf_generation_output(
            self.tokenizer,
            samples,
            finish_details=_gguf_finish_details(generated_ids, self.tokenizer, request, state),
            telemetry=_gguf_telemetry(
                prompt_ids,
                generated_ids,
                request,
                row_index=row_index,
                sampling_state=state,
                forced_sample=samples[-1] if samples else None,
                full_vocab_logits_d2h=full_vocab_logits_d2h,
                logits_d2h_bytes=logits_d2h_bytes,
                timing=timing,
            ),
        )

    def _stream_greedy(
        self,
        session: Qwen35GGUFResidentSession,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        tokenize_ms: float,
    ) -> Iterator[GenerationStreamChunk]:
        generated_ids: list[int] = []
        decoder = _GGUFStreamDecoder(self.tokenizer)
        telemetry_timing = {"tokenize_ms": max(0.0, float(tokenize_ms))}
        raise_if_generation_deadline_expired(request)
        result = session.prefill(prompt_ids, return_logits=False)
        raise_if_generation_deadline_expired(request)
        generated_ids.append(int(result.token_id))
        finished = _gguf_finished(generated_ids, self.tokenizer, request)
        yield GenerationStreamChunk(
            decoder.feed(generated_ids[-1], final=finished or len(generated_ids) >= request.max_tokens),
            finish_details=(
                _gguf_finish_details(generated_ids, self.tokenizer, request)
                if finished or len(generated_ids) >= request.max_tokens
                else None
            ),
            telemetry=_gguf_telemetry(
                prompt_ids,
                generated_ids,
                request,
                row_index=0,
                phase="answer",
                timing=telemetry_timing,
            ),
            generated_token_ids=(
                tuple(generated_ids)
                if finished or len(generated_ids) >= request.max_tokens
                else None
            ),
        )
        if finished:
            return
        for _ in range(request.max_tokens - 1):
            raise_if_generation_deadline_expired(request)
            step = session.step(generated_ids[-1], return_logits=False)
            raise_if_generation_deadline_expired(request)
            generated_ids.append(int(step.token_id))
            finished = _gguf_finished(generated_ids, self.tokenizer, request)
            yield GenerationStreamChunk(
                decoder.feed(generated_ids[-1], final=finished or len(generated_ids) >= request.max_tokens),
                finish_details=(
                    _gguf_finish_details(generated_ids, self.tokenizer, request)
                    if finished or len(generated_ids) >= request.max_tokens
                    else None
                ),
                telemetry=_gguf_telemetry(
                    prompt_ids,
                    generated_ids,
                    request,
                    row_index=0,
                    phase="answer",
                    timing=telemetry_timing,
                ),
                generated_token_ids=(
                    tuple(generated_ids)
                    if finished or len(generated_ids) >= request.max_tokens
                    else None
                ),
            )
            if finished:
                return

    def _stream_sampled(
        self,
        session: Qwen35GGUFResidentSession,
        prompt_ids: list[int],
        request: GenerationRequest,
        *,
        row_index: int,
        tokenize_ms: float,
    ) -> Iterator[GenerationStreamChunk]:
        sampling_request = _request_with_tokenizer_eos(request, self.tokenizer)
        telemetry_timing = {"tokenize_ms": max(0.0, float(tokenize_ms))}
        state = _gguf_row_sampling_state(sampling_request, prompt_ids, row_index=row_index)
        generated_ids: list[int] = []
        live_phase = None if state.thinking_budget is not None else "answer"
        decoder = _GGUFStreamDecoder(self.tokenizer)
        raise_if_generation_deadline_expired(request)
        result = session.prefill(prompt_ids, return_logits=True)
        raise_if_generation_deadline_expired(request)
        full_vocab_logits_d2h, logits_d2h_bytes = _gguf_logits_d2h_metadata(result)
        sample = _select_from_gguf_logits(result, sampling_request, state, self.tokenizer)
        generated_ids.append(int(sample.token_id))
        _gguf_queue_json_object_close_if_needed(
            state,
            self.tokenizer,
            _gguf_token_text(self.tokenizer, sample),
            remaining_tokens=request.max_tokens - len(generated_ids),
        )
        finished = _gguf_finished(generated_ids, self.tokenizer, sampling_request)
        yield GenerationStreamChunk(
            decoder.feed(generated_ids[-1], final=finished or len(generated_ids) >= sampling_request.max_tokens),
            token_logprobs=_gguf_stream_token_logprobs(self.tokenizer, sample, sampling_request),
            finish_details=(
                _gguf_finish_details(generated_ids, self.tokenizer, sampling_request, state)
                if finished or len(generated_ids) >= sampling_request.max_tokens
                else None
            ),
            telemetry=_gguf_telemetry(
                prompt_ids,
                generated_ids,
                sampling_request,
                row_index=row_index,
                sampling_state=state,
                phase=live_phase,
                forced_sample=sample,
                full_vocab_logits_d2h=full_vocab_logits_d2h,
                logits_d2h_bytes=logits_d2h_bytes,
                timing=telemetry_timing,
            ),
            generated_token_ids=(
                tuple(generated_ids)
                if finished or len(generated_ids) >= sampling_request.max_tokens
                else None
            ),
        )
        if finished:
            return
        for _ in range(request.max_tokens - 1):
            raise_if_generation_deadline_expired(request)
            step = session.step(generated_ids[-1], return_logits=True)
            raise_if_generation_deadline_expired(request)
            full_vocab_logits_d2h, logits_d2h_bytes = _gguf_logits_d2h_metadata(step)
            sample = _select_from_gguf_logits(step, sampling_request, state, self.tokenizer)
            generated_ids.append(int(sample.token_id))
            _gguf_queue_json_object_close_if_needed(
                state,
                self.tokenizer,
                _gguf_token_text(self.tokenizer, sample),
                remaining_tokens=request.max_tokens - len(generated_ids),
            )
            finished = _gguf_finished(generated_ids, self.tokenizer, sampling_request)
            yield GenerationStreamChunk(
                decoder.feed(generated_ids[-1], final=finished or len(generated_ids) >= sampling_request.max_tokens),
                token_logprobs=_gguf_stream_token_logprobs(self.tokenizer, sample, sampling_request),
                finish_details=(
                    _gguf_finish_details(generated_ids, self.tokenizer, sampling_request, state)
                    if finished or len(generated_ids) >= sampling_request.max_tokens
                    else None
                ),
                telemetry=_gguf_telemetry(
                    prompt_ids,
                    generated_ids,
                    sampling_request,
                    row_index=row_index,
                    sampling_state=state,
                    phase=live_phase,
                    forced_sample=sample,
                    full_vocab_logits_d2h=full_vocab_logits_d2h,
                    logits_d2h_bytes=logits_d2h_bytes,
                    timing=telemetry_timing,
                ),
                generated_token_ids=(
                    tuple(generated_ids)
                    if finished or len(generated_ids) >= sampling_request.max_tokens
                    else None
                ),
            )
            if finished:
                return


class _GGUFStreamDecoder:
    """One request's text state, shared by AR and speculative publication."""

    def __init__(
        self, tokenizer: Any, *, suppress_after_special: bool = False, ignore_eos: bool = False
    ) -> None:
        self.tokenizer = tokenizer
        self.suppress_after_special = suppress_after_special
        self.ignore_eos = ignore_eos
        self.suppressed = False
        factory = getattr(tokenizer, "incremental_decoder", None)
        self.decoder = factory(skip_special=suppress_after_special) if callable(factory) else None

    def feed(self, token_id: int, *, final: bool) -> str:
        if self.suppressed:
            return ""
        ids = (int(token_id),)
        ignored_eos = self.ignore_eos and token_id == getattr(self.tokenizer, "eos_token_id", None)
        if self.suppress_after_special and not ignored_eos:
            visible = self.tokenizer.decode(ids, skip_special=True)
            if not visible and self.tokenizer.decode(ids):
                self.suppressed = True
                return self.decoder.feed((), final=True) if self.decoder is not None else ""
        if self.decoder is not None:
            return self.decoder.feed(ids, final=final)
        return self.tokenizer.decode(ids, skip_special=self.suppress_after_special)


@dataclass(frozen=True, slots=True)
class _GGUFResidentSessionLease:
    session: Qwen35GGUFResidentSession
    pool_key: _GGUFSessionPoolKey


@dataclass(slots=True)
class _GGUFPrefixSnapshotEntry:
    tokens: tuple[int, ...]
    block_ids: tuple[int, ...]
    snapshot: Any
    owner_request_id: int | None
    retained: bool = False
    # True for the deepest 256-aligned boundary at or before the request's own
    # prompt end. Every following turn reaches it -- a resend matches it and a
    # cumulative turn passes through it first -- so it outranks a decode-time
    # boundary, which only a client resending this request's generated text
    # verbatim can reach.
    prompt_boundary: bool = False


@dataclass(frozen=True, slots=True)
class _GGUFPrefixReuseSource:
    matched_tokens: tuple[int, ...]
    block_ids: tuple[int, ...]
    source_row: _GGUFResidentLoopRow | None = None
    snapshot: Any | None = None


@dataclass(slots=True)
class _GGUFResidentLoopRow:
    request_id: int
    batch_id: int
    row_index: int
    request: GenerationRequest
    prompt_ids: tuple[int, ...]
    native_greedy: bool
    native_sampled: bool
    submitted_at: float
    tokenize_ms: float = 0.0
    prompt_encode_ms: float = 0.0
    render_ms: float = 0.0
    admission_prepare_ms: float = 0.0
    native_sampler: bool = False
    prefill_tokens_seen: int = 0
    incremental_prefill: bool | None = None
    resumable_prefill: Any | None = None
    prefill_chunk_count: int = 0
    prefill_ms: float = 0.0
    lease: _GGUFResidentSessionLease | None = None
    slot: _GGUFARServingSlot | None = None
    first_token_emitted: bool = False
    fallback_output: GenerationOutput | None = None
    kv_allocation: Any | None = None
    sampling_request: GenerationRequest | None = None
    sampler_plan: Any | None = None
    sampling_state: RowSamplingState | None = None
    samples: list[Any] = field(default_factory=list)
    full_vocab_logits_d2h: bool | None = None
    logits_d2h_bytes: int | None = None
    prefix_eligible: bool = False
    prefix_lookup: bool = False
    prefix_matched_tokens: int = 0
    prefix_reused_tokens: int = 0
    prefix_source_request_id: int | None = None
    prefix_source_kind: str | None = None
    prefix_state_clone_bytes: int = 0
    prefix_snapshot_hit: bool = False
    prefix_admission_fallback: bool = False
    prefix_fallback_reason: str | None = None
    cohort_prefix_target: int = 0
    mtp2_candidate_budget: int = 0
    mtp2_requested_budget: int = 0
    mtp2_prompt_streaming: bool = False
    mtp2_prompt_prime_rows: int = 0
    mtp2_prompt_carried_bytes: int = 0
    mtp2_prompt_fallback_reason: str | None = None
    # The four separately-published refusal facts. Declared on the row (a slots
    # dataclass) because the shared accounting helper cannot attach a new
    # attribute at runtime: why the row's provider was not ready, how wide the
    # group it was planned in was, and whether that group ran autoregressively.
    mtp2_provider_readiness: str | None = None
    mtp2_provider_decline_reason: str | None = None
    # Declared here because this row is a slotted dataclass: the accounting
    # layer writes these attributes, and an undeclared one raises inside the
    # engine loop rather than reporting a missing fact.
    mtp2_provider_state_present: bool | None = None
    mtp2_plan_group_rows: int | None = None
    mtp2_plan_ar_only: bool | None = None
    mtp2_plan_reason: str | None = None
    mtp2_mtp_output_tokens: int = 0
    mtp2_ar_step_output_tokens: int = 0
    mtp2_first_fallback_position: int | None = None
    mtp2_ar_step_reasons: dict[str, int] = field(default_factory=dict)
    mtp2_cycles: int = 0
    mtp2_candidate_counts: list[int] = field(default_factory=list)
    mtp2_accepted_counts: list[int] = field(default_factory=list)
    # Committed output spans (mode, reason, position, tokens), recorded only
    # while HIPENGINE_MTP2_OUTPUT_SPANS is enabled. Declared here because the
    # row is a slots dataclass: the shared accounting helper cannot attach a new
    # attribute at runtime.
    mtp2_output_spans: list[dict[str, Any]] = field(default_factory=list)
    mtp2_proposal_ms: float = 0.0
    mtp2_target_ms: float = 0.0
    mtp2_provider_update_ms: float = 0.0
    mtp2_accept_ms: float = 0.0
    mtp2_selected_commit_ms: float = 0.0
    mtp2_candidate_readback_ms: float = 0.0
    mtp2_target_readback_ms: float = 0.0
    mtp2_accept_upload_ms: float = 0.0
    mtp2_accept_tail_ms: float = 0.0
    mtp2_accept_enqueue_ms: float = 0.0
    mtp2_k0_catchups: int = 0
    mtp2_ngram_lookup_calls: int = 0
    mtp2_ngram_lookup_hits: int = 0
    mtp2_ngram_cycles: int = 0
    mtp2_ngram_probed_tokens: int = 0
    mtp2_ngram_accepted_tokens: int = 0
    mtp2_proposal_batch_calls: int = 0
    mtp2_proposal_physical_rows: list[int] = field(default_factory=list)
    mtp2_target_batch_calls: int = 0
    mtp2_target_physical_rows: list[int] = field(default_factory=list)
    mtp2_target_shape_reasons: dict[str, int] = field(default_factory=dict)
    mtp2_target_pass_ms: list[float] = field(default_factory=list)
    mtp2_target_pass_start_ns: list[int] = field(default_factory=list)
    mtp2_target_pass_end_ns: list[int] = field(default_factory=list)
    mtp2_cycle_profile_start_ns: list[int] = field(default_factory=list)
    mtp2_cycle_profile_end_ns: list[int] = field(default_factory=list)
    mtp2_accept_pass_ms: list[float] = field(default_factory=list)
    mtp2_provider_update_pass_ms: list[float] = field(default_factory=list)
    mtp2_candidate_device_handoffs: int = 0
    mtp2_candidate_d2h_after_target: int = 0
    mtp2_device_chain_oracle_trace: list[dict[str, Any]] = field(default_factory=list)
    mtp2_device_accept_calls: int = 0
    mtp2_selected_commit_batch_calls: int = 0
    mtp2_execution_routes: list[str] = field(default_factory=list)
    mtp2_recoverable_failures: int = 0
    mtp2_failure_reasons: list[str] = field(default_factory=list)


def _compact_live_execution_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Copy live route proof without PM4's per-dispatch diagnostic records."""

    compact = {
        key: copy.deepcopy(value)
        for key, value in manifest.items()
        if key != "graph"
    }
    graph_source = manifest.get("graph")
    if not isinstance(graph_source, Mapping):
        if graph_source is not None:
            compact["graph"] = copy.deepcopy(graph_source)
        return compact
    graph = {
        key: copy.deepcopy(value)
        for key, value in graph_source.items()
        if key != "transport"
    }
    compact["graph"] = graph
    transport_source = graph_source.get("transport")
    if not isinstance(transport_source, Mapping):
        if transport_source is not None:
            graph["transport"] = copy.deepcopy(transport_source)
        return compact
    transport = {
        key: copy.deepcopy(value)
        for key, value in transport_source.items()
        if key != "executable"
    }
    graph["transport"] = transport
    executable_source = transport_source.get("executable")
    if not isinstance(executable_source, Mapping):
        if executable_source is not None:
            transport["executable"] = copy.deepcopy(executable_source)
        return compact
    executable = {
        key: copy.deepcopy(value)
        for key, value in executable_source.items()
        if key not in {"module_records", "dispatch_records"}
    }
    records_omitted = False
    for records_key, count_key in (
        ("module_records", "module_record_count"),
        ("dispatch_records", "dispatch_record_count"),
    ):
        records = executable_source.get(records_key)
        if isinstance(records, (list, tuple)):
            executable[count_key] = len(records)
            records_omitted = True
        elif records is not None:
            executable[records_key] = copy.deepcopy(records)
    if records_omitted:
        executable["records_omitted"] = True
    transport["executable"] = executable
    return compact


class Qwen35GGUFResidentModelRunner(StagedAdapterDelegation):
    """Long-lived scheduler-facing owner of GGUF model and session state.

    The owner reserves a fixed session pool once, keeps stable request identity
    separate from scheduler physical slots, and exposes one committed prefill or
    decode transition per engine-loop hook.  Greedy and host-sampled c>1 decode
    use the retained packed session primitive; host sampling remains explicit
    in telemetry without being mislabeled as a serial model-step fallback.
    """

    # The Generation-2 batch owner serializes its shared temporary workspaces
    # and keeps prefill/decode canonical state in independent target slots, so
    # one scheduler round may safely execute a prefill quantum followed by each
    # due decode row. Multiple prefill quanta stay disabled until independently
    # qualified; this capability alone prevents long-prefill ITL starvation.
    supports_prefill_decode_same_round = True
    supports_multiple_prefill_quanta_per_round = False

    def __init__(
        self,
        generator: Qwen35GGUFBringupGenerator,
        *,
        capacity: int = _GGUF_RESIDENT_MODEL_LOOP_DEFAULT_CAPACITY,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.generator = generator
        self.capacity = int(capacity)
        self.packed_prefill_max_rows = int(
            backend_package_capability(
                generator.backend,
                "GGUF_C2_PACKED_PREFILL_MAX_ROWS",
                1,
            )
        )
        if self.packed_prefill_max_rows <= 0:
            raise ValueError("GGUF_C2_PACKED_PREFILL_MAX_ROWS must be positive")
        self._shared_runner = generator._get_shared_runner()
        self._max_sequence_length = getattr(generator, "_prepared_max_sequence_length", None)
        self._available: list[_GGUFResidentSessionLease] = []
        self._resident_batch_owner: Qwen35GGUFResidentSession | None = None
        self._resident_batch_owner_pool_key: _GGUFSessionPoolKey | None = None
        self._rows: dict[int, _GGUFResidentLoopRow] = {}
        self._outputs: dict[int, GenerationOutput] = {}
        # Per-published-token metadata from committed speculative cycles, keyed
        # by request. A cycle publishes several tokens at once and its stream
        # events are decorated after the commit, by which point a cycle that
        # finishes the request has already reclaimed the row. The blocking
        # output reads the row's own sample list during reclaim; these events
        # need a record that outlives the row.
        self._cycle_token_samples: dict[int, list[Any]] = {}
        self._stream_decoders: dict[int, _GGUFStreamDecoder] = {}
        self._completed_metadata: dict[int, dict[str, Any]] = {}
        self._next_batch_id = 0
        self._kv_pool: Any | None = None
        self._kv_pool_generation = 0
        self._engine_loop_config: Any | None = None
        self._prefix_cache_mode = "off"
        self._prefix_cache: RadixCache | None = None
        self._prefix_state_snapshots: dict[tuple[int, ...], _GGUFPrefixSnapshotEntry] = {}
        self._prefix_snapshot_limit = max(1, int(capacity))
        # Retained snapshots are the durable, cross-request working set; transient
        # ones are the current request's captures. They are trimmed separately so
        # a request's own capture can never evict the boundary that served it.
        # The retained count limits pinned residency; users can select a wider
        # working set within the independent state-byte budget.
        self._prefix_retained_limit = _gguf_prefix_retained_snapshot_limit(capacity)
        self._prefix_retained_state_bytes_limit = (
            _gguf_prefix_retained_state_bytes_limit(
                dms=getattr(generator, "dms_metadata_path", None) is not None,
            )
        )
        self._prefix_retained_evictions_by_reason: dict[str, int] = {}
        self._prefix_snapshot_promotions = 0
        self._prefix_snapshot_hits = 0
        self._prefix_snapshot_evictions = 0
        self._prefix_snapshot_captures = 0
        self._prefix_snapshot_capture_bytes = 0
        self._cohort_prefix_sources = 0
        self._cohort_prefix_reuses = 0
        self._cohort_prefix_reused_tokens = 0
        self._prefix_usable_hits = 0
        self._prefix_unusable_hits = 0
        self._prefix_contiguous_admissions = 0
        self._prefix_gapped_admissions = 0
        self._prefix_admission_fallbacks = 0
        self._prefix_fallback_reasons: dict[str, int] = {}
        self._prefix_reused_tokens = 0
        self._prefix_state_clone_bytes = 0
        self._prefix_phase_ms: dict[str, float] = {}
        self._prefix_phase_calls: dict[str, int] = {}
        self._kv_hip_used_peak_sampled_bytes = 0
        self._kv_graph_invalidation_count = 0
        self._packed_workspace_release_events = 0
        self._packed_workspace_released_bytes = 0
        self._c1_shadow_resource_bundles: dict[int, dict[str, Any]] = {}
        self._route_counts: Counter[str] = Counter()
        self._fallback_reasons: Counter[str] = Counter()
        self._last_execution_manifest: dict[str, Any] = {}
        self._last_physical_group_plan: dict[str, Any] = {}
        self._recent_completed_routes: deque[dict[str, Any]] = deque(maxlen=1024)
        self._mtp2_adapter: Any | None = None
        self._mtp2_adapter_resolved = False
        self._closed = False
        # How much of the step currently executing could already have reached
        # device state.  ``"none"`` is set by a step's own pre-device
        # validation and cleared at its first device call; the conservative
        # default keeps a failure in any other phase fatal.
        self._execution_mutation_window = "unknown"
        self._execution_step_request_id: int | None = None
        # Rows whose device state may already have advanced inside the step or
        # speculative cycle currently executing, and rows whose canonical
        # commit this runner recorded inside it.  Containment reads both to
        # bound a post-device claim: a row is left unnamed only when the runner
        # can prove it never entered the device phase, and the mutation class
        # is ``committed`` exactly when a canonical commit was recorded before
        # the failure.
        self._execution_stepped_request_ids: set[int] = set()
        self._execution_committed_request_ids: set[int] = set()
        # Buffered chunks may complete without device work; never replay them.
        self._execution_completed_prefill_request_ids: set[int] = set()
        # The plan of the speculative cycle currently executing, so a failed
        # cycle can name the rows it owned.
        self._execution_speculative_plan: Any | None = None
        # True once the current step's device phase has completed without any
        # enumerated device work, so a failure after it is still pre-device for
        # every row.  A phase that raised before completing leaves it False, so
        # an unenumerated device path stays refused instead of contained.
        self._execution_device_phase_empty = False
        self._graph_handle_refs: dict[int, weakref.ReferenceType[Any]] = {}
        self._graph_handle_buckets: dict[int, str] = {}
        self._graph_handle_replays: dict[int, int] = {}
        self._graph_buckets: dict[str, dict[str, Any]] = {}
        # Real generators resolve the server/request KV policy in ``prepare``
        # before sessions exist. Lightweight fake owners used by host tests do
        # not expose that contract and retain eager reservation.
        if not bool(
            getattr(generator, "_defer_resident_session_policy_resolution", False)
        ):
            self._reserve_sessions()

    @property
    def active_request_ids(self) -> tuple[int, ...]:
        return tuple(self._rows)

    @property
    def available_session_count(self) -> int:
        return len(self._available)

    @property
    def kv_pool(self):
        return self._kv_pool

    @property
    def kv_pool_stats(self):
        pool = self._kv_pool
        return None if pool is None else pool.stats

    def _resident_sessions(self) -> tuple[Any, ...]:
        sessions = [lease.session for lease in self._available]
        sessions.extend(
            row.lease.session
            for row in self._rows.values()
            if row.lease is not None
        )
        unique: dict[int, Any] = {}
        for session in sessions:
            unique[id(session)] = session
        return tuple(unique.values())

    def _graph_handles_for_sessions(self, sessions: Sequence[Any]) -> tuple[Any, ...]:
        handles: dict[int, Any] = {}
        for session in sessions:
            lifetime = graph_lifetime_of(session)
            for handle in lifetime.decode_graphs():
                handles[id(handle)] = handle
            for handle in lifetime.pinned_graphs():
                handles[id(handle)] = handle
        return tuple(handles.values())

    def _graph_bucket_label(self, handle: Any) -> str:
        handle_id = id(handle)
        previous_ref = self._graph_handle_refs.get(handle_id)
        if previous_ref is not None and previous_ref() is not handle:
            self._graph_handle_buckets.pop(handle_id, None)
            self._graph_handle_replays.pop(handle_id, None)
        known = self._graph_handle_buckets.get(handle_id)
        if known is not None:
            return known
        key = getattr(handle, "bucket_key", None)
        as_dict = getattr(key, "as_dict", None)
        if callable(as_dict):
            payload = as_dict()
        elif isinstance(key, Mapping):
            payload = copy.deepcopy(dict(key))
        else:
            payload = {}
        label = str(
            payload.get("key_sha256")
            or getattr(key, "key_sha256", None)
            or "unkeyed"
        )
        self._graph_handle_buckets[handle_id] = label
        self._graph_buckets.setdefault(
            label,
            {
                "bucket_key": payload,
                "entries": 0,
                "captures": 0,
                "hits": 0,
                "replays": 0,
                "invalidations": 0,
            },
        )
        return label

    def _observe_graph_handles(self, sessions: Sequence[Any]) -> None:
        for handle in self._graph_handles_for_sessions(sessions):
            handle_id = id(handle)
            label = self._graph_bucket_label(handle)
            bucket = self._graph_buckets[label]
            previous_ref = self._graph_handle_refs.get(handle_id)
            is_new_handle = previous_ref is None or previous_ref() is not handle
            if is_new_handle:
                try:
                    self._graph_handle_refs[handle_id] = weakref.ref(handle)
                except TypeError:
                    # Runtime graph handles are weak-referenceable; retain a
                    # strong closure only for minimal third-party test doubles.
                    self._graph_handle_refs[handle_id] = lambda handle=handle: handle
                bucket["captures"] += 1
                self._graph_handle_replays[handle_id] = 0
            raw_replay_count = getattr(handle, "replay_count", None)
            if raw_replay_count is None:
                replayed_steps = max(0, int(getattr(handle, "replayed_steps", 0)))
                steps_per_replay = max(1, int(getattr(handle, "steps_per_replay", 1)))
                replay_count = replayed_steps // steps_per_replay
            else:
                replay_count = max(0, int(raw_replay_count))
            previous = self._graph_handle_replays.get(handle_id, 0)
            if replay_count > previous:
                delta = replay_count - previous
                bucket["hits"] += delta
                bucket["replays"] += delta
            self._graph_handle_replays[handle_id] = replay_count

    def _record_graph_invalidations(self, handles: Sequence[Any], count: int) -> None:
        remaining = max(0, int(count))
        for handle in handles:
            if remaining <= 0:
                break
            label = self._graph_bucket_label(handle)
            self._graph_buckets[label]["invalidations"] += 1
            remaining -= 1

    @staticmethod
    def _dms_store_snapshot(session) -> dict[str, Any] | None:
        backend = getattr(session, "_dms_backend", None)
        if backend is None:
            return None
        storage = backend.codec
        return {
            "source": "observed_backend",
            "topology": "dms_compact",
            "storage": storage,
            "scale_dtype": "fp32" if storage == "int8_per_token_head" else None,
            "scale_granularity": "per_token_head" if storage == "int8_per_token_head" else None,
            "device_payloads": bool(backend.device_payloads_enabled),
            "no_dense_shadow": True,
        }

    def _remember_dms_store(self, session) -> None:
        snapshot = self._dms_store_snapshot(session)
        if snapshot is not None:
            self._last_dms_store = snapshot

    def _dms_retention_snapshot(self, sessions) -> dict[str, Any] | None:
        policy = getattr(self.generator, "_dms_serving_policy", None)
        if policy is None:
            return None
        return {
            "policy": "dms",
            "storage": policy.get("storage"),
            "prefill_mode": policy.get("prefill_mode"),
            "compact": next((session._dms_backend.observability_snapshot()
                             for session in sessions
                             if getattr(session, "_dms_backend", None) is not None
                             and callable(getattr(session._dms_backend, "observability_snapshot", None))), None),
            "configuration": copy.deepcopy(policy),
            "active_stores": [snapshot for session in sessions
                              if (snapshot := self._dms_store_snapshot(session)) is not None],
            "last_observed_store": copy.deepcopy(getattr(self, "_last_dms_store", None)),
        }

    def observability_snapshot(self) -> dict[str, Any]:
        """Return real GGUF resource, graph, and route/fallback evidence."""

        sessions = self._resident_sessions()
        self._observe_graph_handles(sessions)
        pool = self._kv_pool
        workspace_pages_fn = getattr(pool, "workspace_pages", None)
        workspace_lease = (
            workspace_pages_fn(_GGUF_PACKED_WORKSPACE_LEASE_KEY)
            if callable(workspace_pages_fn) else None
        )
        pool_stats = None if pool is None else pool.stats.to_json_dict()
        if pool_stats is not None:
            pool_stats["max_pages"] = getattr(pool, "max_pages", None)
            pool_stats["budget_bytes"] = getattr(pool, "budget_bytes", None)
            pool_stats["private_workspace_bytes"] = int(getattr(pool, "private_workspace_bytes", 0))
            pool_stats["accounted_bytes"] = int(getattr(pool, "accounted_bytes", pool_stats["current_bytes"]))
        active_entries: Counter[str] = Counter()
        for handle in self._graph_handles_for_sessions(sessions):
            if bool(getattr(handle, "closed", False)):
                continue
            label = self._graph_bucket_label(handle)
            active_entries[label] += 1
        buckets = copy.deepcopy(self._graph_buckets)
        for label, row in buckets.items():
            row["entries"] = int(active_entries.get(label, 0))
        prefix_observability = self._prefix_cache_observability()
        workspace_owner_bytes, workspace_sessions = packed_workspace_owner_inventory(
            sessions
        )
        prefill_transients = prefill_transient_owner_inventory(sessions)
        pool_page_bytes = (
            0
            if pool_stats is None or not pool_stats.get("current_pages")
            else int(pool_stats["current_bytes"]) // int(pool_stats["current_pages"])
        )
        kv_layout_audits = [
            copy.deepcopy(audit())
            for session in sessions
            for audit in (getattr(session, "device_kv_layout_audit", None),)
            if callable(audit)
            and getattr(session, "device_kv_allocation", None) is not None
        ]
        dms_policy = copy.deepcopy(getattr(self.generator, "_dms_serving_policy", None))
        if dms_policy is not None:
            dms_policy["prefix_cache"] = self._prefix_cache_mode
        return {
            "model_runner": {
                "dms": dms_policy,
                "capacity": int(self.capacity),
                "max_active_requests": int(self.capacity),
                "max_context_tokens": getattr(
                    self._available[-1].session,
                    "max_sequence_length",
                    None,
                )
                if self._available
                else None,
                "active_request_ids": list(self.active_request_ids),
                "active_requests": len(self._rows),
                "available_sessions": len(self._available),
                "packed_workspace_current_bytes": workspace_owner_bytes,
                "packed_workspace_owner_sessions": workspace_sessions,
                "packed_workspace_leased_pool_bytes": (
                    len(workspace_lease or ()) * pool_page_bytes
                ),
                "packed_kv_workspace_lease_skipped": bool(
                    getattr(self, "_packed_kv_workspace_lease_skipped", False)
                ),
                "packed_workspace_note": (
                    "current_bytes is owner-deduplicated unique allocation bytes"
                    " (shared slot views report their workspace once, split-growth"
                    " owners included); leased_pool_bytes counts the pool-plane"
                    " pages pinned by workspace leases - a different accounting"
                    " domain, never a substitute for either"
                ),
                "prefill_transients": prefill_transients,
                "packed_workspace_release_events": int(
                    getattr(self, "_packed_workspace_release_events", 0)
                ),
                "packed_workspace_released_bytes": int(
                    getattr(self, "_packed_workspace_released_bytes", 0)
                ),
                "kv_layout_audits": kv_layout_audits,
                "persistent_int8_payload_bytes": sum(
                    int(audit.get("persistent_int8_payload_bytes", 0))
                    for audit in kv_layout_audits
                ),
                "persistent_bf16_payload_bytes": sum(
                    int(audit.get("persistent_bf16_payload_bytes", 0))
                    for audit in kv_layout_audits
                ),
                "persistent_scale_bytes": sum(
                    int(audit.get("persistent_scale_bytes", 0))
                    for audit in kv_layout_audits
                ),
                "persistent_bf16_mirror_bytes": sum(
                    int(audit.get("persistent_bf16_mirror_bytes", 0))
                    for audit in kv_layout_audits
                ),
                "persistent_kv_total_bytes": sum(
                    int(audit.get("persistent_total_bytes", 0))
                    for audit in kv_layout_audits
                ),
            },
            "retention": self._dms_retention_snapshot(sessions),
            "kv_pool": pool_stats,
            "prefix_cache": prefix_observability,
            "graph_buckets": {
                "entries": int(sum(active_entries.values())),
                "captures_total": int(sum(row["captures"] for row in buckets.values())),
                "hits_total": int(sum(row["hits"] for row in buckets.values())),
                "replays_total": int(sum(row["replays"] for row in buckets.values())),
                "invalidations_total": int(self._kv_graph_invalidation_count),
                "buckets": buckets,
            },
            "routes": {
                "counts": {
                    "native_full_prefill_rows": int(self._route_counts["native_full_prefill_rows"]),
                    "native_full_prefill_groups": int(
                        self._route_counts["native_full_prefill_groups"]
                    ),
                    "native_incremental_prefill_chunks": int(
                        self._route_counts["native_incremental_prefill_chunks"]
                    ),
                    "native_incremental_prefill_unsampled_chunks": int(
                        self._route_counts[
                            "native_incremental_prefill_unsampled_chunks"
                        ]
                    ),
                    "native_packed_decode_steps": int(
                        self._route_counts["native_packed_decode_steps"]
                    ),
                    "flat_token_steps": int(self._route_counts["flat_token_steps"]),
                    "flat_token_prefill_rows": int(
                        self._route_counts["flat_token_prefill_rows"]
                    ),
                    "flat_token_decode_rows": int(
                        self._route_counts["flat_token_decode_rows"]
                    ),
                    "native_packed_graph_captures": int(
                        self._route_counts["native_packed_graph_captures"]
                    ),
                    "native_packed_graph_replays": int(
                        self._route_counts["native_packed_graph_replays"]
                    ),
                    "native_c1_decode_steps": int(self._route_counts["native_c1_decode_steps"]),
                    "native_sampled_prefill_rows": int(
                        self._route_counts["native_sampled_prefill_rows"]
                    ),
                    "native_sampler_requests": int(
                        self._route_counts["native_sampler_requests"]
                    ),
                    "native_sampler_batch_launches": int(
                        self._route_counts["native_sampler_batch_launches"]
                    ),
                    "native_sampler_row_launches": int(
                        self._route_counts["native_sampler_row_launches"]
                    ),
                    "host_sampler_requests": int(
                        self._route_counts["host_sampler_requests"]
                    ),
                    "serial_decode_fallback_steps": int(
                        self._route_counts["serial_decode_fallback_steps"]
                    ),
                    "serial_c1_row_steps": int(
                        self._route_counts["serial_c1_row_steps"]
                    ),
                    "resident_fallback_requests": int(
                        self._route_counts["resident_fallback_requests"]
                    ),
                },
                "physical_width_decode_steps": {
                    str(width): int(
                        self._route_counts[
                            "native_c1_decode_steps"
                            if width == 1
                            else f"native_c{width}_decode_steps"
                        ]
                    )
                    for width in _gguf_ar_physical_widths(
                        str(getattr(getattr(self, "_shared_runner", None), "backend", "hip_gfx1100")),
                        use_capability=getattr(self, "_resident_batch_owner", None) is not None,
                    )
                },
                "fallback_reasons": {
                    str(key): int(value)
                    for key, value in sorted(self._fallback_reasons.items())
                },
                "last_execution_manifest": copy.deepcopy(self._last_execution_manifest),
                "last_physical_group_plan": copy.deepcopy(
                    self._last_physical_group_plan
                ),
                "recent_completed": list(copy.deepcopy(self._recent_completed_routes)),
            },
        }

    def kv_pool_memory_snapshot(self) -> dict[str, Any]:
        """Return pool, tracked allocator, and sampled HIP current/peak evidence."""

        self._sample_kv_hip_memory()
        pool = self._kv_pool
        pool_stats = None if pool is None else pool.stats.to_json_dict()
        storage_view_fn = getattr(pool, "storage_view", None)
        storage_view = storage_view_fn() if callable(storage_view_fn) else None
        tracked = memory_stats()
        owner = self._resident_batch_owner
        workspace_backing = (
            None
            if owner is None
            else getattr(owner, "packed_workspace_backing", None)
        )
        workspace_pages_fn = getattr(pool, "workspace_pages", None)
        workspace_lease = (
            workspace_pages_fn(_GGUF_PACKED_WORKSPACE_LEASE_KEY)
            if callable(workspace_pages_fn)
            else None
        )
        return {
            "pool_contract": (
                None
                if pool is None
                else (
                    "global_generation2"
                    if bool(getattr(pool, "generation2_compatible", False))
                    else "legacy_single_backing"
                )
            ),
            "storage_view": (
                None
                if storage_view is None
                else {
                    "layout_key": str(storage_view.layout_key),
                    "generation": int(storage_view.generation),
                    "plane_count": len(storage_view.planes),
                    "metadata_descriptor_bytes": int(
                        storage_view.metadata_descriptor_bytes
                    ),
                }
            ),
            "dynamic_pool": pool_stats,
            "packed_workspace_backing": workspace_backing,
            "private_workspace_kv_bytes": (
                0 if pool is None else int(getattr(pool, "private_workspace_bytes", 0))
            ),
            "accounted_kv_bytes": (
                0 if pool is None else int(getattr(pool, "accounted_bytes", pool_stats["current_bytes"]))
            ),
            "kv_budget_bytes": None if pool is None else getattr(pool, "budget_bytes", None),
            "packed_workspace_lease_pages": (
                0 if workspace_lease is None else len(workspace_lease)
            ),
            "tracked_allocator": tracked,
            "hip_used_current_bytes": self._current_hip_used_bytes(),
            "hip_used_peak_sampled_bytes": int(self._kv_hip_used_peak_sampled_bytes),
            "graph_invalidation_count": int(self._kv_graph_invalidation_count),
        }

    def _teardown_kv_pool(self, *, release_workspace_state: bool) -> None:
        """Release the packed workspace lease, then close the KV pool.

        The workspace lease pins arena pages, so it must be released before
        ``close()`` (which rejects pinned pages). When the owner-shared packed
        workspace borrows arena planes it must also be freed first; the
        guarded release fails closed on unflushed state or live graphs.
        """

        pool = self._kv_pool
        if pool is None:
            return
        owner = self._resident_batch_owner
        if release_workspace_state and owner is not None:
            release = getattr(owner, "release_idle_packed_workspace", None)
            if callable(release):
                release()
        workspace_pages = getattr(pool, "workspace_pages", None)
        release_workspace = getattr(pool, "release_workspace", None)
        if callable(workspace_pages) and callable(release_workspace):
            if workspace_pages(_GGUF_PACKED_WORKSPACE_LEASE_KEY) is not None:
                release_workspace(_GGUF_PACKED_WORKSPACE_LEASE_KEY)
        pool.close()
        self._kv_pool = None
        if owner is not None:
            bind = getattr(owner, "bind_workspace_kv_pool", None)
            if callable(bind):
                bind(None)

    def configure_engine_loop(self, config: Any) -> None:
        """Bind engine-loop KV policy knobs to the real deferred session pool."""

        if self._rows:
            raise RuntimeError("cannot configure GGUF device KV pool while requests are active")
        self._clear_prefix_snapshots()
        if config != getattr(self, "_engine_loop_config", None):
            self._dms_prefix_cache = None
        self._engine_loop_config = config
        self._prefix_cache_mode = resolve_prefix_cache_mode(
            getattr(config, "prefix_cache", "off")
        )
        self._prefix_cache = (
            RadixCache(block_size=256)
            if self._prefix_cache_mode == "radix"
            else None
        )
        if getattr(self.generator, "dms_metadata_path", None) is not None:
            if self.capacity != 1:
                raise NotImplementedError("DMS requires singleton ownership")
            # The session owns its transient prefill pool and compact backend.
            # Binding a dense global allocation here would replace that owner.
            return
        factory_session = self._available[-1].session if self._available else None
        create_global_pool = getattr(
            factory_session,
            "create_global_device_kv_pool",
            None,
        )
        create_legacy_pool = getattr(factory_session, "create_device_kv_pool", None)
        if not callable(create_global_pool) and not callable(create_legacy_pool):
            # Lightweight fake-session tests retain the D2 fixed-session path.
            return
        if self._kv_pool is not None:
            self._teardown_kv_pool(release_workspace_state=True)
        scratch = getattr(factory_session, "scratch", None)
        if scratch is None:
            raise RuntimeError("GGUF deferred session has no scratch capacity")
        setattr(
            factory_session,
            "kv_pool_memory_budget_mib",
            getattr(config, "kv_pool_memory_budget_mib", None),
        )
        # Pool pressure reclaims this runner's retained prefix snapshots, so the
        # pool-owning session is handed the handler explicitly. The session's own
        # `_resident_batch_owner` names the session that owns shared session-level
        # resources and has no prefix cache to reclaim from.
        setattr(factory_session, "_kv_pool_pressure_owner", self)
        execution_reserve = None
        reserve_fn = getattr(self.generator, "kv_pool_execution_reserve_bytes", None)
        if callable(reserve_fn) and getattr(factory_session, "runner", None) is not None:
            execution_reserve = reserve_fn(
                factory_session.runner,
                max_positions=int(scratch.max_positions),
                serving_capacity=int(self.capacity),
            )
        setattr(factory_session, "kv_pool_execution_reserve_bytes", execution_reserve)
        # The global pool releases a fully idle grown tail after the same grace
        # period the legacy chunk pool uses; without it an idle barrier would
        # retract storage a busy pool immediately needs again.
        setattr(
            factory_session,
            "kv_pool_idle_grace_seconds",
            float(config.kv_pool_idle_grace_seconds),
        )
        initial_pages = int(config.kv_pool_initial_pages)
        self._kv_pool_memory_budget_mib = getattr(
            config, "kv_pool_memory_budget_mib", None
        )
        low_water_pages = min(int(config.kv_pool_low_water_pages), initial_pages)
        requested_high = getattr(config, "kv_pool_high_water_pages", None)
        high_water_pages = None if requested_high is None else int(requested_high)
        chunk_pages = max(1, int(config.kv_pool_chunk_pages))
        if callable(create_global_pool):
            # The initial device backing is a pool floor, not a
            # max_active_requests * max_context reservation.  The pool grows
            # on demand up to the runtime-derived memory budget.
            global_capacity = initial_pages
            # The idle floor never needs to exceed one full-context request: the
            # pool grows on demand, and a 128-page floor under a short context
            # pinned 2 GiB of BF16 pages a 24 GB card needed for execution.
            session_pages = max(1, (int(scratch.max_positions) + 255) // 256)
            global_capacity = min(global_capacity, session_pages)
            if high_water_pages is not None:
                global_capacity = min(global_capacity, high_water_pages)
            if global_capacity <= 0:
                raise ValueError("GGUF global KV capacity must be positive")
            # Eager packed-execution workspace lease. This is an execution
            # scratch budget, not a full-context KV reservation per admitted
            # request: multi-row execution grows or falls back to
            # request-owned storage when this shared floor is insufficient.
            #
            # Use the same serving capacity and context floor as the packed
            # batch owner. Physical verifier slots may exceed serving capacity;
            # private fallback KV is charged against the same pool budget in
            # addition to this arena reservation.
            # Eagerly reserve only the short-context workspace floor.
            # Longer execution uses the budgeted private fallback instead of
            # pinning full-context planes for every idle resident slot.
            workspace_pages = packed_verify_workspace_lease_pages(
                int(self.capacity),
                1024,
            )
            # P4 (roadmap F2): the packed KV plane lease exists only for
            # plane consumers - non-slot-local packed prefill (prefix-cache
            # COW scatter), packed batch decode above one resident slot, and
            # the MTP verifier. A C1 server with prefix cache and MTP both
            # off has no such consumer: slot-local prefill reads request-
            # owned KV and singleton decode uses the request's direct
            # session. Creating the pool without the workspace share and
            # without the lease removes the second full-context KV
            # reservation outright instead of pinning pages nobody reads.
            # A plane consumer that appears anyway (misconfiguration, page
            # fragmentation forcing the non-slot-local fallback) fails safe:
            # _GGUFPackedTargetState.allocate falls back to a private KV
            # chunk allocation. HIPENGINE_GGUF_PACKED_KV_LEASE=1 forces the
            # eager lease for debugging or rollback.
            mtp_serving_policy = str(
                getattr(config, "speculative_mtp_serving", "auto")
            ).strip().lower().replace("-", "_")
            workspace_lease_needed = (
                int(self.capacity) > 1
                or self._prefix_cache_mode != "off"
                or mtp_serving_policy != "off"
                or os.environ.get("HIPENGINE_GGUF_PACKED_KV_LEASE", "0")
                .strip()
                .lower()
                in {"1", "true", "yes", "on"}
            )
            self._kv_pool_generation += 1
            if workspace_lease_needed:
                self._kv_pool = create_global_pool(
                    page_capacity=global_capacity + workspace_pages,
                    generation=self._kv_pool_generation,
                )
                self._kv_pool.lease_workspace(
                    _GGUF_PACKED_WORKSPACE_LEASE_KEY,
                    workspace_pages,
                )
            else:
                self._packed_kv_workspace_lease_skipped = True
                self._kv_pool = create_global_pool(
                    page_capacity=global_capacity,
                    generation=self._kv_pool_generation,
                )
            owner = self._resident_batch_owner
            if owner is not None:
                bind = getattr(owner, "bind_workspace_kv_pool", None)
                if callable(bind):
                    bind(self._kv_pool)
        else:
            assert callable(create_legacy_pool)
            self._kv_pool = create_legacy_pool(
                initial_pages=initial_pages,
                low_water_pages=low_water_pages,
                high_water_pages=high_water_pages,
                chunk_pages=chunk_pages,
                idle_grace_seconds=float(config.kv_pool_idle_grace_seconds),
            )
        self._sample_kv_hip_memory()

    def acquire_c1_shadow_resources(
        self,
        *,
        request_id: int,
        shadow_request_id: int,
        real_slot: int,
        shadow_slot: int,
    ) -> Mapping[str, Any]:
        """Reserve one unselected physical-C2 shadow resource bundle.

        This is an ownership-only ABI for B3. It borrows one available resident
        session, binds an independently keyed KV allocation, and owns one hidden
        row. It does not clone state or select physical target execution.
        """

        rid = int(request_id)
        shadow_id = int(shadow_request_id)
        if rid < 0 or shadow_id != -(rid + 1):
            raise ValueError("C1 shadow request ID does not match real ownership")
        if int(real_slot) < 0 or int(shadow_slot) < 0 or int(real_slot) == int(shadow_slot):
            raise ValueError("C1 shadow physical slots must be distinct and non-negative")
        bundles = getattr(self, "_c1_shadow_resource_bundles", None)
        if bundles is None:
            bundles = {}
            self._c1_shadow_resource_bundles = bundles
        if rid in bundles:
            raise RuntimeError(f"request_id {rid} already owns C1 shadow resources")
        pool = self._kv_pool
        if pool is None:
            raise RuntimeError("C1 shadow requires the dynamic KV pool")
        row = self._row(rid)
        if row.lease is None or row.kv_allocation is None:
            raise RuntimeError("C1 shadow requires admitted real target resources")
        lease = self._available[-1] if self._available else None
        if lease is None or lease is row.lease:
            raise RuntimeError("C1 shadow requires one additional resident session")
        shadow_target = lease.session
        scratch = getattr(shadow_target, "scratch", None)
        if scratch is None:
            raise RuntimeError("C1 shadow target has no recurrent-state owner")
        real_blocks = tuple(int(value) for value in row.kv_allocation.block_ids)
        if not real_blocks:
            raise RuntimeError("C1 shadow real KV allocation has no pages")
        allocation = None
        hidden_row = None
        bound = False
        try:
            allocation = pool.allocate(
                shadow_id,
                len(real_blocks),
                now_seconds=time.monotonic(),
            )
            shadow_target.bind_device_kv_allocation(pool, allocation)
            bound = True
            hidden_size = int(getattr(self._shared_runner, "hidden_size", 0))
            if hidden_size <= 0:
                raise RuntimeError("C1 shadow shared runner has no hidden size")
            hidden_row = malloc(
                hidden_size * DType.BF16.itemsize,
                runtime=shadow_target.runtime,
            )
            if not self._available or self._available[-1] is not lease:
                raise RuntimeError(
                    "GGUF available-session order changed during C1 shadow acquisition"
                )
            self._available.pop()
            bundle: dict[str, Any] = {
                "request_id": rid,
                "shadow_request_id": shadow_id,
                "real_slot": int(real_slot),
                "shadow_slot": int(shadow_slot),
                "lease": lease,
                "target_session": shadow_target,
                "hidden_row": hidden_row,
                "kv_owner": allocation,
                "recurrent_owner": scratch,
                "pool": pool,
                "reclaimed": set(),
                "finalized": False,
            }
            bundles[rid] = bundle
            return bundle
        except Exception:
            if hidden_row is not None:
                free(hidden_row, runtime=shadow_target.runtime)
            if bound:
                shadow_target.invalidate_device_kv_graphs()
                shadow_target.unbind_device_kv_allocation()
            if allocation is not None:
                pool.release(shadow_id, now_seconds=time.monotonic())
            raise

    @staticmethod
    def _c1_shadow_expected_reclaims() -> set[tuple[str, str]]:
        return {
            (surface, lane)
            for surface in (
                "target_session",
                "hidden_row",
                "kv_owner",
                "recurrent_owner",
            )
            for lane in ("real", "shadow")
        }

    def _finalize_c1_shadow_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        reason: str,
    ) -> None:
        mutable = bundle if isinstance(bundle, dict) else None
        if mutable is None:
            raise TypeError("C1 shadow resource bundle must be mutable")
        if bool(mutable.get("finalized", False)):
            return
        shadow_target = mutable["target_session"]
        allocation = mutable["kv_owner"]
        hidden_row = mutable["hidden_row"]
        pool = mutable["pool"]
        shadow_id = int(mutable["shadow_request_id"])
        lease = mutable["lease"]
        if hidden_row is not None:
            free(hidden_row, runtime=shadow_target.runtime)
            mutable["hidden_row"] = None
        if allocation is not None:
            shadow_target.invalidate_device_kv_graphs()
            shadow_target.unbind_device_kv_allocation()
            pool.release(shadow_id, now_seconds=time.monotonic())
            mutable["kv_owner"] = None
        reset = getattr(shadow_target, "reset", None)
        if callable(reset):
            reset()
        if lease in self._available:
            raise RuntimeError("C1 shadow session lease was already returned")
        self._available.append(lease)
        mutable["finalized"] = True
        mutable["finalize_reason"] = str(reason)
        self._c1_shadow_resource_bundles.pop(int(mutable["request_id"]), None)

    def reclaim_c1_shadow_resource(
        self,
        bundle: Mapping[str, Any],
        *,
        surface: str,
        lane: str,
        resource: Any,
        reason: str,
    ) -> None:
        """Return one lifecycle claim; finalize after all eight claims return."""

        del resource
        key = (str(surface), str(lane))
        expected = self._c1_shadow_expected_reclaims()
        if key not in expected:
            raise ValueError(f"unsupported C1 shadow reclaim surface: {key!r}")
        mutable = bundle if isinstance(bundle, dict) else None
        if mutable is None:
            raise TypeError("C1 shadow resource bundle must be mutable")
        reclaimed = mutable["reclaimed"]
        reclaimed.add(key)
        if reclaimed == expected:
            self._finalize_c1_shadow_bundle(mutable, reason=str(reason))

    def abort_c1_shadow_resources(
        self,
        bundle: Mapping[str, Any],
        *,
        reason: str,
    ) -> None:
        """Abort a partial adapter acquisition and return the whole bundle."""

        self._finalize_c1_shadow_bundle(bundle, reason=str(reason))

    def plan_admission(self, pending, *, max_items: int):
        """Admit one representative per shared-prefix pending cohort first.

        A cache-only path misses a simultaneous empty-cache burst because every
        row is admitted before any checkpoint exists. Keep the later rows of a
        cohort pending while one representative prefills to the shared target;
        the next admission tick can then clone that state into the peers.
        Unrelated requests continue to fill the remaining admission budget.
        """

        pending_rows = tuple(pending)
        limit = max(0, int(max_items))
        if limit <= 0 or not pending_rows:
            return ()
        if self._kv_pool is None or getattr(self, "_prefix_cache", None) is None:
            return tuple(int(request.request_id) for request in pending_rows[:limit])
        selected: list[int] = []
        held: set[int] = set()
        for request in pending_rows:
            if len(selected) >= limit:
                break
            rid = int(request.request_id)
            if rid in held:
                continue
            row = self._rows.get(rid)
            if (
                row is None
                or int(row.request.max_tokens) <= 0
                or row.lease is not None
                or row.kv_allocation is not None
                or not self._prefix_reuse_supported(row)
            ):
                selected.append(rid)
                continue
            if self._active_cohort_prefix_source(row) is not None:
                selected.append(rid)
                continue
            if self._cohort_source_pending_for(row):
                held.add(rid)
                continue
            peer_plan = self._cohort_peer_targets(row, pending_rows, held)
            if peer_plan is not None:
                target, peer_ids = peer_plan
                row.cohort_prefix_target = int(target)
                self._cohort_prefix_sources += 1
                selected.append(rid)
                held.update(peer_ids)
                continue
            selected.append(rid)
        return tuple(selected)

    def prefill_quantum(self, request: RequestState, cap: int) -> int:
        """Stop a cohort representative exactly on its shared-prefix target."""

        row = self._rows.get(int(request.request_id))
        if row is None:
            return int(cap)
        target = int(getattr(row, "cohort_prefix_target", 0))
        if target > 0 and not row.prefix_reused_tokens:
            seen = int(row.prefill_tokens_seen)
            if seen < target:
                return min(int(cap), target - seen)
        return int(cap)

    @staticmethod
    def _cohort_state_clone_estimate(session: Any) -> int:
        scratch = getattr(session, "scratch", None)
        if scratch is None:
            return 0
        total = 0
        for name in ("layer_conv_states", "layer_recurrent_states"):
            for buffer in getattr(scratch, name, ()) or ():
                if buffer is not None:
                    total += int(getattr(buffer, "nbytes", 0))
        return total

    def _cohort_peer_targets(
        self,
        row: _GGUFResidentLoopRow,
        pending,
        held: set[int],
    ) -> tuple[int, set[int]] | None:
        prompt = row.prompt_ids
        if len(prompt) <= MIN_COHORT_PREFIX_TOKENS:
            return None
        best_target = 0
        candidates: list[_GGUFResidentLoopRow] = []
        for request in pending:
            oid = int(request.request_id)
            if oid == int(row.request_id) or oid in held:
                continue
            other = self._rows.get(oid)
            if (
                other is None
                or int(other.request.max_tokens) <= 0
                or other.lease is not None
                or other.kv_allocation is not None
                or not self._prefix_reuse_supported(other)
            ):
                continue
            candidates.append(other)
            shared = longest_common_prefix(prompt, other.prompt_ids)
            target = cohort_prefix_target(
                shared,
                min_prompt_length=min(len(prompt), len(other.prompt_ids)),
            )
            if target > best_target:
                best_target = target
        if best_target <= 0:
            return None
        if best_target % 256 != 0:
            probe = self._available[-1].session if self._available else None
            estimate = 0 if probe is None else self._cohort_state_clone_estimate(probe)
            if estimate > best_target * _COHORT_CLONE_BYTES_PER_REUSED_TOKEN:
                return None
        peers = {
            int(other.request_id)
            for other in candidates
            if len(other.prompt_ids) > best_target
            and tuple(other.prompt_ids[:best_target]) == tuple(prompt[:best_target])
        }
        if not peers:
            return None
        return int(best_target), peers

    def _cohort_source_pending_for(self, row: _GGUFResidentLoopRow) -> bool:
        prompt = row.prompt_ids
        for source in tuple(self._rows.values()):
            if source.request_id == row.request_id:
                continue
            target = int(getattr(source, "cohort_prefix_target", 0))
            if target < MIN_COHORT_PREFIX_TOKENS or target >= len(prompt):
                continue
            if len(source.prompt_ids) <= target:
                continue
            if tuple(prompt[:target]) != tuple(source.prompt_ids[:target]):
                continue
            if source.lease is None or source.kv_allocation is None:
                continue
            position = int(getattr(source.lease.session, "position", -1))
            if 0 <= position < target:
                return True
        return False

    def _active_cohort_prefix_source(
        self,
        row: _GGUFResidentLoopRow,
    ) -> _GGUFPrefixReuseSource | None:
        if getattr(self, "_prefix_cache", None) is None:
            return None
        if not self._prefix_reuse_supported(row):
            return None
        prompt = row.prompt_ids
        if len(prompt) <= MIN_COHORT_PREFIX_TOKENS:
            return None
        for source in tuple(self._rows.values()):
            if source.request_id == row.request_id:
                continue
            target = int(getattr(source, "cohort_prefix_target", 0))
            if target < MIN_COHORT_PREFIX_TOKENS or target >= len(prompt):
                continue
            if len(source.prompt_ids) <= target:
                continue
            if tuple(prompt[:target]) != tuple(source.prompt_ids[:target]):
                continue
            if source.lease is None or source.kv_allocation is None:
                continue
            session = source.lease.session
            if int(getattr(session, "position", -1)) != target:
                continue
            if self._processed_tokens(source) != tuple(source.prompt_ids[:target]):
                continue
            if target % 256 == 0:
                prefix_pages = target // 256
                block_ids = tuple(
                    int(block_id)
                    for block_id in source.kv_allocation.block_ids[:prefix_pages]
                )
                if len(block_ids) != prefix_pages:
                    continue
            else:
                block_ids = ()
            return _GGUFPrefixReuseSource(
                matched_tokens=tuple(source.prompt_ids[:target]),
                block_ids=block_ids,
                source_row=source,
            )
        return None

    def reserve_admission(self, request: RequestState) -> None:
        """Reserve and bind real device KV before scheduler slot publication."""

        pool = self._kv_pool
        if pool is None:
            if getattr(self.generator, "dms_metadata_path", None) is not None:
                row = self._row(request.request_id)
                if row.lease is not None or row.kv_allocation is not None:
                    raise RuntimeError(f"request_id {row.request_id} already has admission resources")
                if int(row.request.max_tokens) <= 0:
                    return
                if not self._available:
                    with hip_target_arch_environment(self.generator.target_arch):
                        self._reserve_sessions()
                session = self._available[-1].session
                positions = len(row.prompt_ids) + max(0, int(row.request.max_tokens) - 1)
                if positions > int(session.scratch.max_positions):
                    raise ValueError(
                        f"GGUF request requires {positions} KV positions but resident capacity is {session.scratch.max_positions}"
                    )
                session.dms_max_new_tokens = max(1, int(row.request.max_tokens))
                row.lease = self._acquire_lease()
            return
        row = self._row(request.request_id)
        if row.lease is not None or row.kv_allocation is not None:
            raise RuntimeError(f"request_id {row.request_id} already has admission resources")
        if int(row.request.max_tokens) <= 0:
            return
        positions = len(row.prompt_ids) + max(0, int(row.request.max_tokens) - 1)
        if positions <= 0:
            return
        self._prioritize_native_row_leases()
        lease = self._available[-1] if self._available else None
        if lease is None:
            raise RuntimeError("GGUF resident model runner has no free session at admission")
        scratch = getattr(lease.session, "scratch", None)
        if scratch is None or positions > int(scratch.max_positions):
            capacity = 0 if scratch is None else int(scratch.max_positions)
            raise ValueError(
                f"GGUF request requires {positions} KV positions but resident capacity is {capacity}"
            )
        pages = (positions + 255) // 256
        start = time.perf_counter()
        prefix_source = self._prefix_source_for(row)
        self._prefix_phase_add("admission_lookup", start)
        if prefix_source is not None and len(prefix_source.matched_tokens) % 256 != 0:
            matched_tokens = prefix_source.matched_tokens
            source_row = prefix_source.source_row
            if source_row is None or source_row.lease is None:
                prefix_source = None
            else:
                start = time.perf_counter()
                try:
                    allocation = pool.allocate(
                        row.request_id,
                        pages,
                        now_seconds=time.monotonic(),
                        require_contiguous=False,
                    )
                except MemoryError as exc:
                    stats = pool.stats
                    raise GenerationAdmissionRejected(
                        str(exc),
                        resource="device_kv_pool",
                        request_id=int(row.request_id),
                        requested_units=pages,
                        current_units=int(stats.current_pages),
                        capacity_units=(
                            int(pool.high_water_pages)
                            if pool.high_water_pages is not None
                            else None
                        ),
                    ) from exc
                try:
                    lease.session.bind_device_kv_allocation(pool, allocation)
                except Exception:
                    pool.release(row.request_id, now_seconds=time.monotonic())
                    raise
                self._prefix_phase_add("admission_pool", start)
                try:
                    restore_start = time.perf_counter()
                    cloned_bytes = int(
                        lease.session.clone_current_state_from(
                            source_row.lease.session,
                            position=len(matched_tokens),
                        )
                    )
                    self._prefix_phase_add("admission_restore_state", restore_start)
                except Exception:
                    if getattr(lease.session, "device_kv_allocation", None) is not None or getattr(
                        lease.session, "allocation", None
                    ) is not None:
                        lease.session.unbind_device_kv_allocation()
                    pool.release(row.request_id, now_seconds=time.monotonic())
                    raise
                if not self._available or self._available[-1] is not lease:
                    lease.session.invalidate_device_kv_graphs()
                    lease.session.unbind_device_kv_allocation()
                    pool.release(row.request_id, now_seconds=time.monotonic())
                    raise RuntimeError("GGUF available-session order changed during cohort admission")
                self._available.pop()
                row.lease = lease
                row.kv_allocation = allocation
                row.prefix_matched_tokens = len(matched_tokens)
                row.prefix_reused_tokens = len(matched_tokens)
                row.prefix_source_request_id = int(source_row.request_id)
                row.prefix_source_kind = "active_current"
                row.prefix_state_clone_bytes = cloned_bytes
                row.prefix_snapshot_hit = False
                row.prefix_fallback_reason = None
                self._prefix_usable_hits += 1
                self._prefix_reused_tokens += len(matched_tokens)
                self._prefix_state_clone_bytes += cloned_bytes
                self._cohort_prefix_reuses += 1
                self._cohort_prefix_reused_tokens += len(matched_tokens)
                refresh_start = time.perf_counter()
                self._refresh_prefix_cache(row)
                self._prefix_phase_add("admission_refresh", refresh_start)
                self._sample_kv_hip_memory()
                return
        if prefix_source is not None:
            matched_tokens = prefix_source.matched_tokens
            prefix_pages = len(matched_tokens) // 256
            # Placement decides which prefill route the hit gets, and the two
            # are not close. A gapped block table has no contiguous base row, so
            # `prefill_batch_native` drops to the packed paged route and imports
            # the session's history into the packed planes; a contiguous run
            # keeps the slot-local AOTriton route. Measured on Qwen3.5-0.8B, the
            # paged route does the same attention work about 2.5x slower, which
            # is what pushes a hit's break-even down to a suffix of roughly 12%
            # of the prompt.
            #
            # So ask for contiguity first and accept a gapped placement rather
            # than refusing: a slower hit still beats re-prefilling the whole
            # prompt. Requiring contiguity outright (the earlier policy) turned
            # fragmented placements into full-prefill misses, and never asking
            # (the policy this replaces) put every hit on the slow route.
            start = time.perf_counter()
            allocation = None
            try:
                allocation = pool.admit_with_shared_prefix(
                    row.request_id,
                    prefix_source.block_ids,
                    suffix_pages=pages - prefix_pages,
                    now_seconds=time.monotonic(),
                    require_contiguous=True,
                )
                self._prefix_contiguous_admissions += 1
            except (DeviceKVContiguityError, MemoryError):
                suffix_tokens = len(row.prompt_ids) - len(matched_tokens)
                if (
                    suffix_tokens > _gguf_prefix_gapped_suffix_max_tokens()
                    and not _gguf_prefix_gapped_fast_route_available(lease, positions)
                ):
                    # Only a gapped placement is available and the suffix is
                    # long enough that the slow paged route costs more than
                    # the full prefill it would replace. The fast gapped
                    # gather route is unavailable for this lease, so declining
                    # the hit is still the cheaper answer.
                    self._note_prefix_admission_fallback(
                        row, "gapped_suffix_exceeds_paged_budget"
                    )
                else:
                    try:
                        allocation = pool.admit_with_shared_prefix(
                            row.request_id,
                            prefix_source.block_ids,
                            suffix_pages=pages - prefix_pages,
                            now_seconds=time.monotonic(),
                            require_contiguous=False,
                        )
                        self._prefix_gapped_admissions += 1
                    except MemoryError:
                        self._note_prefix_admission_fallback(
                            row, "shared_admission_capacity"
                        )
            if allocation is not None:
                self._prefix_phase_add("admission_pool", start)
                try:
                    lease.session.bind_device_kv_allocation(pool, allocation)
                    restore_start = time.perf_counter()
                    if prefix_source.source_row is not None:
                        source_row = prefix_source.source_row
                        assert source_row.lease is not None
                        cloned_bytes = int(
                            lease.session.clone_prefix_state_from(
                                source_row.lease.session,
                                position=len(matched_tokens),
                            )
                        )
                    else:
                        cloned_bytes = int(
                            lease.session.clone_prefix_state_from_snapshot(
                                prefix_source.snapshot,
                            )
                        )
                    self._prefix_phase_add("admission_restore_state", restore_start)
                except Exception:
                    if getattr(lease.session, "device_kv_allocation", None) is not None or getattr(
                        lease.session, "allocation", None
                    ) is not None:
                        lease.session.unbind_device_kv_allocation()
                    pool.release(row.request_id, now_seconds=time.monotonic())
                    raise
                if not self._available or self._available[-1] is not lease:
                    lease.session.invalidate_device_kv_graphs()
                    lease.session.unbind_device_kv_allocation()
                    pool.release(row.request_id, now_seconds=time.monotonic())
                    raise RuntimeError("GGUF available-session order changed during shared admission")
                self._available.pop()
                row.lease = lease
                row.kv_allocation = allocation
                row.prefix_matched_tokens = len(matched_tokens)
                row.prefix_reused_tokens = len(matched_tokens)
                row.prefix_source_request_id = (
                    None
                    if prefix_source.source_row is None
                    else int(prefix_source.source_row.request_id)
                )
                row.prefix_source_kind = (
                    "completed_snapshot"
                    if prefix_source.snapshot is not None
                    else "active_current"
                )
                if row.prefix_source_kind == "active_current":
                    self._cohort_prefix_reuses += 1
                    self._cohort_prefix_reused_tokens += len(matched_tokens)
                row.prefix_state_clone_bytes = cloned_bytes
                row.prefix_snapshot_hit = prefix_source.snapshot is not None
                row.prefix_fallback_reason = None
                if row.prefix_snapshot_hit:
                    self._prefix_snapshot_hits += 1
                self._prefix_usable_hits += 1
                self._prefix_reused_tokens += len(matched_tokens)
                self._prefix_state_clone_bytes += cloned_bytes
                refresh_start = time.perf_counter()
                self._refresh_prefix_cache(row)
                self._prefix_phase_add("admission_refresh", refresh_start)
                self._sample_kv_hip_memory()
                return

        try:
            start = time.perf_counter()
            allocation = pool.allocate(
                row.request_id,
                pages,
                now_seconds=time.monotonic(),
                require_contiguous=(
                    len(row.prompt_ids) >= PACKED_AR_PREFILL_CONTEXT_LIMIT
                ),
            )
        except MemoryError as exc:
            stats = pool.stats
            raise GenerationAdmissionRejected(
                str(exc),
                resource="device_kv_pool",
                request_id=int(row.request_id),
                requested_units=pages,
                current_units=int(stats.current_pages),
                capacity_units=(
                    int(pool.high_water_pages)
                    if pool.high_water_pages is not None
                    else None
                ),
            ) from exc
        try:
            lease.session.bind_device_kv_allocation(pool, allocation)
        except Exception:
            pool.release(row.request_id, now_seconds=time.monotonic())
            raise
        self._prefix_phase_add("admission_pool", start)
        if not self._available or self._available[-1] is not lease:
            lease.session.invalidate_device_kv_graphs()
            lease.session.unbind_device_kv_allocation()
            pool.release(row.request_id, now_seconds=time.monotonic())
            raise RuntimeError("GGUF available-session order changed during atomic admission")
        self._available.pop()
        row.lease = lease
        row.kv_allocation = allocation
        self._sample_kv_hip_memory()

    @staticmethod
    def _prefix_reuse_supported(row: _GGUFResidentLoopRow) -> bool:
        if row.native_greedy:
            return True
        plan = row.sampler_plan
        return bool(
            row.native_sampled
            and plan is not None
            and plan.mode is SamplingMode.PROCESSED_ARGMAX
        )

    def _prefix_phase_add(self, name: str, start: float) -> None:
        """Accumulate one named prefix-cache phase for serving diagnostics.

        The serving path pays for prefix reuse in several distinct places
        (admission lookup, trie maintenance, snapshot capture, state restore,
        suffix prefill). Wall-clock per phase is the only way to rank them,
        because the device work is asynchronous and the host work is not.
        """

        phases = self._prefix_phase_ms
        phases[name] = round(float(phases.get(name, 0.0)) + _timing_ms_since(start), 3)
        calls = self._prefix_phase_calls
        calls[name] = int(calls.get(name, 0)) + 1

    def _prefix_source_for(
        self,
        row: _GGUFResidentLoopRow,
    ) -> _GGUFPrefixReuseSource | None:
        cache = getattr(self, "_prefix_cache", None)
        if cache is None:
            self._note_prefix_fallback(row, "cache_off")
            return None
        if not self._prefix_reuse_supported(row):
            self._note_prefix_fallback(row, "sampling_unsupported")
            return None
        cohort_source = self._active_cohort_prefix_source(row)
        if cohort_source is not None:
            row.prefix_eligible = True
            row.prefix_lookup = True
            return cohort_source
        if len(row.prompt_ids) <= 256:
            self._note_prefix_fallback(row, "prompt_too_short")
            return None
        row.prefix_eligible = True
        start = time.perf_counter()
        self._flush_all_packed_owners()
        self._prefix_phase_add("lookup_flush_packed", start)
        start = time.perf_counter()
        for candidate in tuple(self._rows.values()):
            if candidate.request_id != row.request_id:
                self._refresh_prefix_cache(candidate)
        self._prefix_phase_add("lookup_refresh_others", start)
        row.prefix_lookup = True
        start = time.perf_counter()
        match = cache.match(row.prompt_ids)
        self._prefix_phase_add("lookup_match", start)
        row.prefix_matched_tokens = int(match.matched_token_count)
        if not match.hit:
            self._note_prefix_fallback(row, "miss")
            return None
        if match.matched_token_count >= len(row.prompt_ids):
            self._prefix_unusable_hits += 1
            self._note_prefix_fallback(row, "full_prompt_boundary_requires_suffix")
            return None
        if int(getattr(row, "mtp2_candidate_budget", 0)) > 0:
            provider_has_prefix = getattr(
                getattr(self, "_mtp2_adapter", None), "has_prefix_checkpoint", None,
            )
            if not callable(provider_has_prefix) or not provider_has_prefix(
                match.matched_tokens, match.block_ids,
            ):
                self._prefix_unusable_hits += 1
                self._note_prefix_fallback(row, "provider_checkpoint_unavailable")
                return None
        start = time.perf_counter()
        state = cache.entry_state(match.matched_tokens)
        for request_id in state.owner_request_ids:
            source = self._rows.get(int(request_id))
            if source is None or source.request_id == row.request_id:
                continue
            if source.lease is None or source.kv_allocation is None:
                continue
            processed_start = time.perf_counter()
            source_tokens = tuple(self._processed_tokens(source))
            self._prefix_phase_add("processed_tokens", processed_start)
            if source_tokens != match.matched_tokens:
                continue
            session = source.lease.session
            if int(getattr(session, "position", -1)) != match.matched_token_count:
                continue
            if tuple(source.kv_allocation.block_ids[: match.matched_block_count]) != match.block_ids:
                continue
            self._prefix_phase_add("lookup_resolve", start)
            return _GGUFPrefixReuseSource(
                matched_tokens=match.matched_tokens,
                block_ids=match.block_ids,
                source_row=source,
            )
        snapshot_entry = self._prefix_state_snapshots.get(match.matched_tokens)
        if snapshot_entry is not None:
            snapshot = snapshot_entry.snapshot
            valid = (
                not bool(getattr(snapshot, "closed", False))
                and snapshot_entry.block_ids == match.block_ids
                and int(getattr(snapshot, "position", -1)) == match.matched_token_count
            )
            if valid and snapshot_entry.retained:
                valid = (
                    self._kv_pool is not None
                    and all(
                        self._kv_pool.refcount(block_id) > 0
                        for block_id in snapshot_entry.block_ids
                    )
                )
            elif valid:
                owner = self._rows.get(int(snapshot_entry.owner_request_id or -1))
                valid = (
                    owner is not None
                    and owner.kv_allocation is not None
                    and tuple(
                        int(block_id)
                        for block_id in owner.kv_allocation.block_ids[: len(snapshot_entry.block_ids)]
                    )
                    == snapshot_entry.block_ids
                )
            if valid:
                self._prefix_state_snapshots.pop(match.matched_tokens)
                self._prefix_state_snapshots[match.matched_tokens] = snapshot_entry
                self._prefix_phase_add("lookup_resolve", start)
                return _GGUFPrefixReuseSource(
                    matched_tokens=match.matched_tokens,
                    block_ids=match.block_ids,
                    snapshot=snapshot,
                )
        self._prefix_phase_add("lookup_resolve", start)
        self._prefix_unusable_hits += 1
        self._note_prefix_fallback(row, "state_source_unavailable")
        return None

    @staticmethod
    def _processed_tokens(row: _GGUFResidentLoopRow) -> tuple[int, ...]:
        lease = row.lease
        if lease is None:
            return ()
        position = int(getattr(lease.session, "position", -1))
        if position < 0:
            return ()
        generated = () if row.slot is None else tuple(int(token) for token in row.slot.generated_ids)
        known = (*tuple(int(token) for token in row.prompt_ids), *generated)
        if position > len(known):
            return ()
        return tuple(known[:position])

    def _prefix_prompt_boundary(self, row: _GGUFResidentLoopRow) -> int:
        """Deepest 256-token boundary at or before the end of this row's prompt.

        This is the one boundary a following turn can reach: a cumulative
        client resends the whole transcript, and a client that rebuilds the
        transcript from its own normalized assistant/tool text still starts
        with the previous prompt verbatim.  Boundaries below it are superseded
        by it for both styles.
        """

        if self._prefix_cache is None:
            return 0
        return (len(row.prompt_ids) // 256) * 256

    def _int8_boundary_split_boundary(self, row: _GGUFResidentLoopRow) -> int:
        """Deepest reusable boundary for a prefix-eligible compact-INT8 miss.

        Returns 0 unless the row is a direct-INT8 request whose radix lookup
        missed and whose prompt has an interior 256-token boundary. Such a row
        is prefilled as aligned prefix plus tail (see
        :meth:`_prefill_int8_boundary_split`) so the boundary becomes a real
        session cursor position and its Conv/GDN state is captured.
        """

        if row.prefix_reused_tokens:
            return 0
        if self._prefix_cache is None or not row.prefix_eligible:
            return 0
        lease = row.lease
        if lease is None or row.kv_allocation is None:
            return 0
        if getattr(lease.session, "kv_attention_source", None) != "int8_direct":
            return 0
        boundary = self._prefix_prompt_boundary(row)
        if boundary <= 0 or boundary >= len(row.prompt_ids):
            return 0
        return boundary

    def _prefill_int8_boundary_split(self, row: _GGUFResidentLoopRow) -> None:
        """Prefill a prefix-eligible compact-INT8 miss as aligned prefix + tail.

        The compact-INT8 executors commit the session cursor only at the
        (usually unaligned) prompt end -- the fallback full-prompt route in one
        call, the resumable layer-outer route when the last layer completes --
        so ``_refresh_prefix_cache`` never observes a 256-token boundary and
        the radix cache stays empty. Prefilling the aligned prefix and the tail
        as two block-table-aware calls, the same shape the reused-suffix path
        uses, makes the deepest boundary a real cursor position; the state
        captured there is the true Conv/GDN state at that boundary, not the
        prompt-end state relabelled.
        """

        lease = row.lease
        if lease is None:
            raise RuntimeError("GGUF INT8 boundary split requires a session lease")
        session = lease.session
        prompt = tuple(int(token) for token in row.prompt_ids)
        boundary = self._int8_boundary_split_boundary(row)
        if boundary <= 0:
            raise RuntimeError("GGUF INT8 boundary split requires an interior boundary")
        prefill_batch = getattr(
            self._packed_execution_owner(session),
            "prefill_batch_native",
            None,
        )
        if not callable(prefill_batch):
            raise RuntimeError(
                "GGUF INT8 boundary split requires block-table-aware prefill"
            )
        prefix = prompt[:boundary]
        tail = prompt[boundary:]
        start = time.perf_counter()
        sink = None
        if int(getattr(row, "mtp2_candidate_budget", 0)) > 0:
            streaming_sinks = self._begin_mtp2_prompt_streaming((row,))
            sink = streaming_sinks[0] if streaming_sinks else None

        def _stream_kwargs(chunk_start: int, finish: bool) -> dict[str, Any]:
            if sink is None:
                return {}
            return {
                "target_hidden_chunk_sinks": (sink,),
                "target_hidden_request_ids": (row.request_id,),
                "target_hidden_chunk_starts": (int(chunk_start),),
                "finish_target_hidden_sinks": bool(finish),
            }

        try:
            prefill_batch(
                [prefix],
                sessions=[session],
                full_prompt_lengths=[len(prompt)],
                return_logits=False,
                return_hidden_seeds=False,
                sample_output=False,
                **_stream_kwargs(0, False),
            )
            # The prefix call ends exactly on the deepest 256-aligned boundary,
            # so this captures that boundary's real Conv/GDN state.
            position = int(getattr(session, "position", -1))
            if position != boundary:
                raise RuntimeError(
                    "GGUF INT8 boundary split prefix prefill ended at position "
                    f"{position}, expected {boundary}"
                )
            self._refresh_prefix_cache(row)
            results = prefill_batch(
                [tail],
                sessions=[session],
                full_prompt_lengths=[len(prompt)],
                return_logits=False,
                return_hidden_seeds=False,
                sample_output=True,
                **_stream_kwargs(boundary, True),
            )
        except Exception:
            if sink is not None:
                self._finish_mtp2_prompt_streaming((row,), (sink,), success=False)
            raise
        if sink is not None:
            self._finish_mtp2_prompt_streaming((row,), (sink,), success=True)
        result_list = [] if results is None else list(results)
        if len(result_list) != 1 or result_list[0] is None:
            raise RuntimeError(
                "GGUF INT8 boundary split prefill returned no result"
            )
        row.prefill_ms += _timing_ms_since(start)
        row.prefill_chunk_count += 2
        self._route_counts["int8_boundary_split_rows"] += 1
        self._route_counts["int8_boundary_split_prefill_calls"] += 2
        self._prefix_phase_add("int8_boundary_split", start)
        self._finish_native_prefill(
            row,
            result_list[0],
            native_compact_prefill=True,
        )
        # The whole prompt is done. The scheduler may still hold chunks for it,
        # so mark the prefill complete to short-circuit them the way the
        # resumable path does.
        row.resumable_prefill = _RESUMABLE_PREFILL_DONE

    def _refresh_prefix_cache(self, row: _GGUFResidentLoopRow) -> bool:
        cache = getattr(self, "_prefix_cache", None)
        if cache is None:
            return False
        if row.lease is None or row.kv_allocation is None:
            return False
        phase_start = time.perf_counter()
        processed_start = time.perf_counter()
        tokens = self._processed_tokens(row)
        self._prefix_phase_add("processed_tokens", processed_start)
        if not tokens or len(tokens) % 256 != 0:
            # Keep the latest exact aligned boundary live while the request
            # advances through a partial page. Normal completion can then
            # promote that historical snapshot before request ownership drops.
            self._prefix_phase_add("refresh_unaligned", phase_start)
            return False
        trie_start = time.perf_counter()
        cache.cancel(row.request_id)
        block_count = len(tokens) // 256
        block_ids = tuple(int(block_id) for block_id in row.kv_allocation.block_ids[:block_count])
        if len(block_ids) != block_count:
            self._prefix_phase_add("refresh_trie", trie_start)
            self._prefix_phase_add("refresh_unaligned", phase_start)
            return False
        try:
            cache.insert(row.request_id, tokens, block_ids)
        except ValueError as exc:
            self._prefix_phase_add("refresh_trie", trie_start)
            if "conflicting block ids" not in str(exc):
                raise
            self._prefix_unusable_hits += 1
            self._prefix_phase_add("refresh_conflict", phase_start)
            return False
        self._prefix_phase_add("refresh_trie", trie_start)
        self._capture_prefix_snapshot(row, tokens=tokens, block_ids=block_ids)
        self._prefix_phase_add("refresh_total", phase_start)
        return True

    def _prefix_cache_observability(self) -> dict[str, Any]:
        cache = getattr(self, "_prefix_cache", None)
        pool = getattr(self, "_kv_pool", None)
        entries = tuple(getattr(self, "_prefix_state_snapshots", {}).values())
        retained_entries = tuple(entry for entry in entries if entry.retained)
        retained_blocks = {
            int(block_id)
            for entry in retained_entries
            for block_id in entry.block_ids
        }
        page_bytes = 0 if pool is None else int(pool.page_bytes)
        snapshot_bytes = sum(
            int(getattr(entry.snapshot, "nbytes", 0)) for entry in entries
        )
        max_snapshot_bytes = max(
            (int(getattr(entry.snapshot, "nbytes", 0)) for entry in entries),
            default=0,
        )
        retained_kv_bytes = len(retained_blocks) * page_bytes
        provider_store = getattr(getattr(self, "_mtp2_adapter", None),
                                 "_prefix_checkpoint_store_instance", None)
        provider_device_bytes = 0 if provider_store is None else provider_store.nbytes
        provider_host_bytes = 0 if provider_store is None else provider_store.host_nbytes
        retained_keys = tuple(key for key, entry in
                              getattr(self, "_prefix_state_snapshots", {}).items()
                              if entry.retained)
        retained_owner_bytes = self._retained_prefix_device_bytes(retained_keys)
        pool_capacity_bytes = 0
        if pool is not None:
            capacity_pages = (
                int(pool.high_water_pages)
                if pool.high_water_pages is not None
                else int(pool.current_pages)
            )
            pool_capacity_bytes = capacity_pages * page_bytes
        return {
            "mode": getattr(self, "_prefix_cache_mode", "off"),
            "block_size_tokens": 256,
            "stats": None if cache is None else cache.stats.to_json_dict(),
            "usable_hits": int(getattr(self, "_prefix_usable_hits", 0)),
            "unusable_hits": int(getattr(self, "_prefix_unusable_hits", 0)),
            # Which prefill route the hits got: a contiguous run keeps the
            # slot-local AOTriton route, a gapped one falls to packed paged.
            "contiguous_admissions": int(
                getattr(self, "_prefix_contiguous_admissions", 0)
            ),
            "gapped_admissions": int(getattr(self, "_prefix_gapped_admissions", 0)),
            "admission_fallbacks": int(
                getattr(self, "_prefix_admission_fallbacks", 0)
            ),
            "fallback_reasons": dict(
                getattr(self, "_prefix_fallback_reasons", {})
            ),
            "reused_tokens": int(getattr(self, "_prefix_reused_tokens", 0)),
            "state_clone_bytes": int(
                getattr(self, "_prefix_state_clone_bytes", 0)
            ),
            "snapshot_entries": len(entries),
            "snapshot_limit": int(
                getattr(self, "_prefix_snapshot_limit", getattr(self, "capacity", 0))
            ),
            "retained_snapshot_limit": int(
                getattr(
                    self,
                    "_prefix_retained_limit",
                    getattr(self, "_prefix_snapshot_limit", 0),
                )
            ),
            "retained_snapshot_state_limit_bytes": int(
                getattr(
                    self,
                    "_prefix_retained_state_bytes_limit",
                    _PREFIX_RETAINED_STATE_BYTES_LIMIT,
                )
            ),
            "retained_snapshot_state_bytes": int(
                sum(
                    int(getattr(entry.snapshot, "nbytes", 0))
                    for entry in retained_entries
                )
            ),
            "retained_snapshot_evictions_by_reason": dict(
                getattr(self, "_prefix_retained_evictions_by_reason", {})
            ),
            "snapshot_promotions": int(
                getattr(self, "_prefix_snapshot_promotions", 0)
            ),
            "retained_snapshot_entries": len(retained_entries),
            "snapshot_hits": int(getattr(self, "_prefix_snapshot_hits", 0)),
            "snapshot_evictions": int(
                getattr(self, "_prefix_snapshot_evictions", 0)
            ),
            "snapshot_captures": int(
                getattr(self, "_prefix_snapshot_captures", 0)
            ),
            "snapshot_capture_bytes": int(
                getattr(self, "_prefix_snapshot_capture_bytes", 0)
            ),
            "phase_ms": dict(getattr(self, "_prefix_phase_ms", {})),
            "phase_calls": dict(getattr(self, "_prefix_phase_calls", {})),
            "snapshot_bytes": snapshot_bytes,
            "cohort_prefix_sources": int(getattr(self, "_cohort_prefix_sources", 0)),
            "cohort_prefix_reuses": int(getattr(self, "_cohort_prefix_reuses", 0)),
            "cohort_prefix_reused_tokens": int(
                getattr(self, "_cohort_prefix_reused_tokens", 0)
            ),
            "provider_checkpoint_device_bytes": provider_device_bytes,
            "provider_checkpoint_host_bytes": provider_host_bytes,
            "retained_checkpoint_owner_device_bytes": retained_owner_bytes,
            "retained_kv_pages": len(retained_blocks),
            "retained_kv_bytes": retained_kv_bytes,
            "resident_bytes": snapshot_bytes + retained_kv_bytes,
            "resident_limit_bytes": (
                int(
                    getattr(
                        self,
                        "_prefix_snapshot_limit",
                        getattr(self, "capacity", 0),
                    )
                )
                * max_snapshot_bytes
                + pool_capacity_bytes
            ),
        }

    def _prefix_request_telemetry(
        self,
        row: _GGUFResidentLoopRow,
    ) -> dict[str, Any]:
        pool = getattr(self, "_kv_pool", None)
        page_bytes = 0 if pool is None else int(pool.page_bytes)
        reused_pages = (
            0
            if row.kv_allocation is None
            else len(row.kv_allocation.reused_block_ids)
        )
        residency = self._prefix_cache_observability()
        dms_cache = getattr(self, "_dms_prefix_cache", None)
        is_dms = getattr(self.generator, "dms_metadata_path", None) is not None
        provider_store = getattr(getattr(self, "_mtp2_adapter", None),
                                 "_prefix_checkpoint_store_instance", None)
        provider_bytes = 0 if provider_store is None else provider_store.nbytes
        if is_dms:
            residency = {**residency, "snapshot_entries": 0 if dms_cache is None else len(dms_cache.entries),
                         "retained_kv_pages": 0,
                         "resident_bytes": (0 if dms_cache is None else dms_cache.nbytes) + provider_bytes}
        mode = getattr(self, "_prefix_cache_mode", "off")
        fallback_reason = row.prefix_fallback_reason
        if fallback_reason is None and mode == "off":
            fallback_reason = "cache_off"
        return {
            "mode": mode,
            "block_size_tokens": 1 if is_dms else 256,
            **({"reuse_scope": "prompt_prefix",
                "cache_host_bytes": 0 if dms_cache is None else dms_cache.nbytes,
                "cache_provider_device_bytes": provider_bytes} if is_dms else {}),
            "eligible": bool(row.prefix_eligible),
            "lookup": bool(row.prefix_lookup),
            "hit": bool(row.prefix_reused_tokens),
            "source": row.prefix_source_kind,
            "matched_tokens": int(row.prefix_matched_tokens),
            "reused_tokens": int(row.prefix_reused_tokens),
            "avoided_prefill_tokens": int(row.prefix_reused_tokens),
            "executed_prefill_tokens": max(
                0, len(row.prompt_ids) - int(row.prefix_reused_tokens)
            ),
            "reused_pages": int(reused_pages),
            "reused_page_bytes": int(reused_pages) * page_bytes,
            "state_clone_bytes": int(row.prefix_state_clone_bytes),
            "snapshot_hit": bool(row.prefix_snapshot_hit),
            "admission_fallback": bool(row.prefix_admission_fallback),
            "fallback_reason": fallback_reason,
            "cache_resident_entries": int(residency["snapshot_entries"]),
            "cache_resident_pages": int(residency["retained_kv_pages"]),
            "cache_resident_bytes": int(residency["resident_bytes"]),
        }

    def _request_diagnostics(
        self,
        row: _GGUFResidentLoopRow,
        *,
        include_kv_layout: bool = True,
    ) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "prefix_cache": self._prefix_request_telemetry(row)
        }
        accounting = speculative_output_accounting(row)
        if accounting is not None:
            diagnostics["specdec2_mtp2"] = accounting
        slot = row.slot
        dms_backend = None if slot is None else getattr(slot.session, "_dms_backend", None)
        if dms_backend is not None:
            diagnostics["dms"] = dms_backend.observability_snapshot()
            diagnostics["dms"]["backend"]["prefix_mode"] = (
                "owned_prompt_prefix" if self._prefix_cache_mode != "off" else "off"
            )
        audit = (
            None
            if slot is None
            else getattr(slot.session, "device_kv_layout_audit", None)
        )
        if include_kv_layout and dms_backend is not None:
            snapshot = diagnostics["dms"]
            diagnostics["kv_layout"] = {
                "topology": "dms_compact", "storage_dtype": dms_backend.codec,
                "storage_layout": "per_head_compact", "scale_dtype": "fp32" if dms_backend.codec == "int8_per_token_head" else None,
                "kv_attention_source": "dms_compact",
                "persistent_total_bytes": snapshot["capacity"]["device_resident_bytes"],
                "persistent_bf16_mirror_bytes": 0,
            }
        elif include_kv_layout and callable(audit):
            payload = audit()
            if isinstance(payload, Mapping):
                diagnostics["kv_layout"] = copy.deepcopy(dict(payload))
        return diagnostics

    def _refresh_prefix_cache_at_prompt_boundary(
        self,
        row: _GGUFResidentLoopRow,
        lease: _GGUFResidentSessionLease,
    ) -> bool:
        """Capture the single reusable boundary of this request.

        Each captured boundary clones the full hybrid Conv/GDN state and
        synchronizes the device.  Capturing every 256-token prefill chunk
        therefore costs one full state clone per chunk while only the deepest
        prompt-aligned boundary is reachable by the next turn, so the chunked
        greedy prefill path captures exactly that one.
        """

        boundary = self._prefix_prompt_boundary(row)
        if boundary <= 0:
            return False
        if boundary != int(getattr(lease.session, "position", -1)):
            return False
        return self._refresh_prefix_cache(row)

    def _capture_prefix_snapshot(
        self,
        row: _GGUFResidentLoopRow,
        *,
        tokens: tuple[int, ...],
        block_ids: tuple[int, ...],
        snapshot=None,
    ) -> None:
        def _close_snapshot() -> None:
            if snapshot is not None:
                close = getattr(snapshot, "close", None)
                if callable(close):
                    close()

        if not self._prefix_reuse_supported(row) or tokens in self._prefix_state_snapshots:
            _close_snapshot()
            return
        lease = row.lease
        if lease is None:
            _close_snapshot()
            return
        session = lease.session
        scratch = getattr(session, "scratch", None)
        if scratch is None or len(tokens) >= int(getattr(scratch, "max_positions", 0)):
            _close_snapshot()
            return
        phase_start = time.perf_counter()
        if snapshot is None:
            capture = getattr(session, "capture_prefix_state_snapshot", None)
            if not callable(capture):
                return
            clone_start = time.perf_counter()
            snapshot = capture(position=len(tokens))
            self._prefix_phase_add("capture_clone_state", clone_start)
        if int(getattr(snapshot, "position", -1)) != len(tokens):
            _close_snapshot()
            raise RuntimeError("GGUF prefix snapshot returned the wrong position")
        if tuple(int(block_id) for block_id in getattr(snapshot, "block_ids", ())) != block_ids:
            _close_snapshot()
            raise RuntimeError("GGUF prefix snapshot returned the wrong block ids")
        for prior_tokens, entry in tuple(self._prefix_state_snapshots.items()):
            if not entry.retained and entry.owner_request_id == row.request_id:
                if entry.prompt_boundary:
                    # The prompt-aligned boundary is the one every following turn
                    # reaches. A decode-time capture -- the decode path refreshes
                    # the cache after every token, so any reply long enough to
                    # cross the next 256-token boundary makes one -- is reachable
                    # only by a client that resends this request's generated text
                    # verbatim, so it may not evict the boundary entry: doing that
                    # left the next turn with no live prefix at all and made it
                    # re-prefill the whole prompt.
                    continue
                self._evict_prefix_snapshot(prior_tokens, reason="superseded_by_row")
        self._prefix_state_snapshots[tokens] = _GGUFPrefixSnapshotEntry(
            tokens=tokens,
            block_ids=block_ids,
            snapshot=snapshot,
            owner_request_id=int(row.request_id),
            prompt_boundary=len(tokens) == self._prefix_prompt_boundary(row),
        )
        self._prefix_snapshot_captures += 1
        self._prefix_snapshot_capture_bytes += int(
            getattr(snapshot, "nbytes", 0)
        )
        evict_start = time.perf_counter()
        self._trim_prefix_snapshots()
        self._prefix_phase_add("capture_evict", evict_start)
        self._prefix_phase_add("capture_total", phase_start)

    def _begin_in_kernel_prefix_snapshot(
        self,
        row: _GGUFResidentLoopRow,
        *,
        chunk_abs_start: int,
        chunk: tuple[int, ...],
    ):
        lease = row.lease
        if lease is None:
            return None, 0
        session = lease.session
        boundary = (len(row.prompt_ids) // 256) * 256
        chunk_abs_start = int(chunk_abs_start)
        if boundary <= chunk_abs_start or boundary > chunk_abs_start + len(chunk):
            return None, 0
        if not _gguf_prefix_batched_suffix_chunk_eligible(chunk):
            return None, 0
        if not self._prefix_reuse_supported(row):
            return None, 0
        begin = getattr(session, "begin_prefix_state_snapshot_in_kernel", None)
        if not callable(begin):
            return None, 0
        target = begin(
            boundary=boundary,
            chunk_start=chunk_abs_start,
            chunk_rows=len(chunk),
        )
        if target is None:
            return None, 0
        return target, boundary

    def _register_in_kernel_prefix_snapshot(
        self,
        row: _GGUFResidentLoopRow,
        *,
        boundary: int,
        snapshot,
    ) -> None:
        try:
            cache = getattr(self, "_prefix_cache", None)
            lease = row.lease
            if cache is None or lease is None or row.kv_allocation is None:
                raise RuntimeError(
                    "in-kernel prefix snapshot requires a live prefix cache and allocation"
                )
            if not self._prefix_reuse_supported(row):
                snapshot.close()
                return
            boundary = int(boundary)
            processed = self._processed_tokens(row)
            if len(processed) < boundary:
                raise RuntimeError(
                    "in-kernel prefix snapshot boundary exceeds processed tokens"
                )
            tokens = tuple(processed[:boundary])
            if tokens != tuple(int(token) for token in row.prompt_ids[:boundary]):
                raise RuntimeError(
                    "in-kernel prefix snapshot boundary does not match prompt prefix"
                )
            block_count = boundary // 256
            block_ids = tuple(
                int(block_id) for block_id in row.kv_allocation.block_ids[:block_count]
            )
            if len(block_ids) != block_count:
                raise RuntimeError(
                    "in-kernel prefix snapshot allocation does not cover its boundary"
                )
            cache.cancel(row.request_id)
            try:
                cache.insert(row.request_id, tokens, block_ids)
            except ValueError as exc:
                if "conflicting block ids" not in str(exc):
                    raise
                self._prefix_unusable_hits += 1
                snapshot.close()
                return
            self._capture_prefix_snapshot(
                row,
                tokens=tokens,
                block_ids=block_ids,
                snapshot=snapshot,
            )
        except BaseException:
            close = getattr(snapshot, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException:
                    pass
            raise

    def _retained_prefix_device_bytes(
        self, tokens: Sequence[tuple[int, ...]], *, all_provider: bool = False,
    ) -> int:
        """Union target/provider owning allocations for retained boundaries.

        Legacy payloads without inventories retain their reported byte charge,
        deduplicated by payload identity. Idle arena-pool owners are separate
        resources, not live retained checkpoints.
        """
        allocations: dict[int, int] = {}
        legacy: dict[int, int] = {}
        store = getattr(getattr(self, "_mtp2_adapter", None),
                        "_prefix_checkpoint_store_instance", None)
        for key in tokens:
            snapshot = self._prefix_state_snapshots[key].snapshot
            inventory = getattr(snapshot, "device_allocations", None)
            if inventory is None:
                legacy[id(snapshot)] = int(getattr(snapshot, "nbytes", 0))
            else:
                for ptr, size in inventory:
                    allocations[int(ptr)] = max(allocations.get(int(ptr), 0), int(size))
            if store is not None:
                for (kind, identity), size in store.device_owner_charges_for(key):
                    charges = allocations if kind == "device" else legacy
                    charges[identity] = max(charges.get(identity, 0), size)
        if all_provider and store is not None:
            for key in store.token_keys():
                for (kind, identity), size in store.device_owner_charges_for(key):
                    charges = allocations if kind == "device" else legacy
                    charges[identity] = max(charges.get(identity, 0), size)
        return sum(allocations.values()) + sum(legacy.values())

    def _trim_prefix_snapshots(self) -> None:
        """Bound transient and retained snapshots independently.

        A transient snapshot belongs to the request that captured it and can be
        dropped freely. A retained one is the durable boundary another request
        may still match, so the transient trim must never take it: doing so made
        a request's own second capture evict the entry that had just served it
        and limited reuse to one hand-off per conversation.
        """

        provider_store = getattr(getattr(self, "_mtp2_adapter", None),
                                 "_prefix_checkpoint_store_instance", None)
        if provider_store is not None:
            # Host storage is separate from device residency. DMS target
            # snapshots already consume part of this host allowance.
            dms_cache = getattr(self, "_dms_prefix_cache", None)
            host_remaining = max(
                0, self._prefix_retained_state_bytes_limit
                - (0 if dms_cache is None else int(dms_cache.nbytes)),
            )
            provider_store.trim_host_bytes(host_remaining)
        pools: dict[int, Any] = {}
        for entry in self._prefix_state_snapshots.values():
            pool = getattr(entry.snapshot, "arena_pool", None)
            if pool is not None:
                pools[id(pool)] = pool
        sessions = [lease.session for lease in getattr(self, "_available", ())]
        sessions.extend(row.lease.session for row in getattr(self, "_rows", {}).values()
                        if row.lease is not None)
        for session in sessions:
            pool = getattr(session, "_gguf_prefix_snapshot_arena_pool", None)
            if pool is not None:
                pools[id(pool)] = pool
        transient = [
            tokens
            for tokens, entry in self._prefix_state_snapshots.items()
            if not entry.retained and not entry.prompt_boundary
        ]
        while len(transient) > self._prefix_snapshot_limit:
            self._evict_prefix_snapshot(transient.pop(0), reason="trim_transient")
        retained = [
            tokens
            for tokens, entry in self._prefix_state_snapshots.items()
            if entry.retained
        ]
        # Unpaired provider records cannot be evicted by target-boundary trim.
        # Drop their LRU owners first rather than sacrificing reusable targets.
        if provider_store is not None:
            for key in reversed(provider_store.token_keys()):
                if self._retained_prefix_device_bytes(
                    retained, all_provider=True,
                ) <= self._prefix_retained_state_bytes_limit:
                    break
                if key not in retained:
                    provider_store.drop(key)
        while retained and (
            len(retained) > self._prefix_retained_limit
            or self._retained_prefix_device_bytes(retained, all_provider=True) > self._prefix_retained_state_bytes_limit
        ):
            tokens = retained.pop(0)
            self._evict_prefix_snapshot(tokens, reason="trim_retained")
        remaining = max(0, self._prefix_retained_state_bytes_limit
                        - self._retained_prefix_device_bytes(retained, all_provider=True))
        for pool in pools.values():
            pool.trim_idle(remaining)
            # Quarantine remains charged but is never freed before retirement.
            remaining = max(0, remaining - sum(size for _ptr, size in
                                              getattr(pool, "device_allocations", ())))

    def _promote_prefix_snapshots(self, row: _GGUFResidentLoopRow) -> None:
        cache = self._prefix_cache
        pool = self._kv_pool
        allocation = row.kv_allocation
        if cache is None or pool is None or allocation is None:
            self._drop_prefix_snapshots_for_row(row.request_id)
            return
        for tokens, entry in tuple(self._prefix_state_snapshots.items()):
            if entry.retained or entry.owner_request_id != row.request_id:
                continue
            prefix = tuple(
                int(block_id)
                for block_id in allocation.block_ids[: len(entry.block_ids)]
            )
            if prefix != entry.block_ids:
                self._evict_prefix_snapshot(tokens, reason="promote_mismatch")
                continue
            pool.retain_blocks(entry.block_ids)
            try:
                cache.retain_entry(tokens, entry.block_ids)
            except Exception:
                pool.release_blocks(entry.block_ids)
                self._evict_prefix_snapshot(tokens, reason="promote_failed")
                raise
            entry.owner_request_id = None
            entry.retained = True
            self._prefix_snapshot_promotions += 1
        # Retained entries are trimmed oldest-first, and a decode-time boundary
        # is inserted after the prompt-aligned one it must never outlive: move
        # the boundary entry last so a budget squeeze drops the boundary only a
        # verbatim continuation could reach first.
        for tokens, entry in tuple(self._prefix_state_snapshots.items()):
            if entry.retained and entry.prompt_boundary:
                self._prefix_state_snapshots.pop(tokens)
                self._prefix_state_snapshots[tokens] = entry
        self._trim_prefix_snapshots()

    def _drop_prefix_snapshots_for_row(self, request_id: int) -> None:
        rid = int(request_id)
        for tokens, entry in tuple(self._prefix_state_snapshots.items()):
            if not entry.retained and entry.owner_request_id == rid:
                self._evict_prefix_snapshot(tokens, reason="row_released")

    def _note_prefix_fallback(
        self, row: _GGUFResidentLoopRow, reason: str | None
    ) -> None:
        """Record why one row could not reuse a prefix, per reason.

        The served harness only sees process-wide counters, so a fallback that
        is not counted here is invisible in a serving artifact.
        """

        row.prefix_fallback_reason = reason
        if reason:
            counts = self._prefix_fallback_reasons
            counts[reason] = int(counts.get(reason, 0)) + 1

    def _note_prefix_admission_fallback(
        self, row: _GGUFResidentLoopRow, reason: str
    ) -> None:
        self._prefix_admission_fallbacks += 1
        row.prefix_admission_fallback = True
        self._note_prefix_fallback(row, reason)

    def _evict_prefix_snapshot(
        self,
        tokens: Sequence[int],
        *,
        reason: str = "unspecified",
    ) -> bool:
        token_tuple = tuple(int(token) for token in tokens)
        entry = self._prefix_state_snapshots.pop(token_tuple, None)
        if entry is None:
            return False
        discard_provider = getattr(
            getattr(self, "_mtp2_adapter", None), "discard_prefix_checkpoint", None,
        )
        failures: list[BaseException] = []

        def release(action, *args) -> None:
            try:
                action(*args)
            except BaseException as exc:
                failures.append(exc)

        if callable(discard_provider):
            release(discard_provider, token_tuple)
        if entry.retained:
            cache = self._prefix_cache
            pool = self._kv_pool
            if cache is None or pool is None:
                failures.append(RuntimeError("GGUF retained prefix snapshot outlived cache ownership"))
            if cache is not None:
                release(cache.evict_entry, token_tuple)
            if pool is not None:
                release(pool.release_blocks, entry.block_ids)
        close = getattr(entry.snapshot, "close", None)
        if callable(close):
            release(close)
        self._prefix_snapshot_evictions += 1
        if entry.retained:
            by_reason = self._prefix_retained_evictions_by_reason
            by_reason[reason] = int(by_reason.get(reason, 0)) + 1
        if failures:
            for extra in failures[1:]:
                failures[0].add_note(f"additional prefix release failure: {extra!r}")
            raise failures[0]
        return True

    def _clear_prefix_snapshots(self) -> None:
        failures: list[BaseException] = []
        for tokens in tuple(self._prefix_state_snapshots):
            try:
                self._evict_prefix_snapshot(tokens, reason="clear")
            except BaseException as exc:
                failures.append(exc)
        if failures:
            for extra in failures[1:]:
                failures[0].add_note(f"additional prefix eviction failure: {extra!r}")
            raise failures[0]

    def evict_prefix_cache_for_pressure(self, required_pages: int) -> int:
        """Release reclaimable prefix pages before device-pool growth.

        A retained entry whose pages are still actively leased cannot be
        reclaimed: dropping its cache references frees no page until the live
        lease releases, and it destroys a boundary the admission may be about
        to reuse. That includes the transient guard a shared-prefix admission
        holds, which is exactly the prefix being admitted. Evicting it there
        freed the prefix pages between the contiguous and gapped placement
        attempts, so the fallback then refused to share them and surfaced a
        400 instead of a clean private allocation. Skip those entries and let
        the caller decline the hit or grow.
        """

        needed = max(1, int(required_pages))
        released = 0
        pool = self._kv_pool
        actively_leased = getattr(pool, "actively_leased", None)
        # Retained boundaries first, then transient captures of finished
        # prompts: a long prompt's transient capture otherwise pins its pages
        # after the request ends, and packed decode for the next requests
        # could not grow (24 GB card, BF16, radix on).
        for retained_pass in (True, False):
            for tokens, entry in tuple(self._prefix_state_snapshots.items()):
                if bool(entry.retained) != retained_pass:
                    continue
                if callable(actively_leased) and any(
                    actively_leased(int(block_id)) for block_id in entry.block_ids
                ):
                    continue
                pages = len(tuple(entry.block_ids))
                if self._evict_prefix_snapshot(tokens, reason="pool_pressure"):
                    released += pages
                if released >= needed:
                    return released
        return released

    def rollback_admission(self, request: RequestState) -> None:
        """Undo a bound KV/session lease that was never published active."""

        row = self._row(request.request_id)
        self._release_row_resources(row)

    def loop_barrier(self, *, active_count: int, pending_count: int) -> None:
        """Run allocator maintenance only between complete model transitions."""

        del active_count, pending_count
        pool = self._kv_pool
        if pool is None:
            return
        pool.shrink_idle(now_seconds=time.monotonic())
        self._sample_kv_hip_memory()

    def prompt_tokens(self, prompt: PromptInput) -> tuple[int, ...]:
        tokens = tuple(_encode_prompt(self.generator.tokenizer, prompt))
        if not tokens:
            raise ValueError("GGUF prompt tokenization produced no token IDs")
        return tokens

    def record_prompt_tokenize_ms(
        self,
        request_ids: Sequence[int],
        tokenize_ms: Sequence[float],
    ) -> None:
        ids = tuple(int(request_id) for request_id in request_ids)
        values = tuple(max(0.0, float(value)) for value in tokenize_ms)
        if len(ids) != len(values):
            raise ValueError("request_ids and tokenize_ms must have the same length")
        for request_id, value in zip(ids, values, strict=True):
            row = self._row(request_id)
            row.tokenize_ms = value
            row.prompt_encode_ms = value

    def scheduler_max_new_tokens(self, request: GenerationRequest) -> int:
        if int(request.max_tokens) > 0:
            return int(request.max_tokens)
        # Zero-token requests execute as one declared resident compatibility
        # transition so the scheduler can publish an empty completed output.
        return 1

    def scheduler_max_new_tokens_for_prompt(
        self, request: GenerationRequest, prompt_tokens: Sequence[int]
    ) -> int:
        """Clamp a DMS request's output to what its compact store can hold."""

        limit = self.scheduler_max_new_tokens(request)
        if getattr(self.generator, "dms_metadata_path", None) is None:
            return limit
        cap = self.generator.dms_output_token_cap(len(prompt_tokens))
        return limit if cap is None else min(limit, cap)

    def _resolved_mtp2_adapter(self):
        if self._mtp2_adapter is not None:
            return self._mtp2_adapter
        if self._mtp2_adapter_resolved:
            return None
        self._mtp2_adapter_resolved = True
        capability_name = (
            "GGUF_SPECDEC2_MTP2_C1"
            if int(self.capacity) == 1
            else "GGUF_SPECDEC2_MTP2_PHYSICAL"
        )
        enabled = bool(
            backend_package_capability(
                self.generator.backend,
                capability_name,
                False,
            )
        )
        if not enabled or not self.generator.supports_speculative_mtp:
            _trace_mtp2_resolution(
                f"adapter unresolved: capability {capability_name}={enabled}, "
                f"supports_speculative_mtp="
                f"{bool(self.generator.supports_speculative_mtp)}"
            )
            return None
        adapter_key = str(
            getattr(self.generator.model_plugin, "speculative_mtp2_adapter", "")
            or ""
        ).strip()
        if not adapter_key:
            _trace_mtp2_resolution("adapter unresolved: model plugin has no adapter key")
            return None
        from hipengine.generation.qwen35_gguf_mtp2_registry import (
            register_builtin_gguf_mtp2_adapters,
            resolve_gguf_mtp2_adapter,
        )

        register_builtin_gguf_mtp2_adapters()
        try:
            factory = resolve_gguf_mtp2_adapter(adapter_key)
        except KeyError:
            return None
        # A configuration or construction failure is not a cached capability
        # miss. A later request must retry validation rather than silently
        # falling back after the first error.
        self._mtp2_adapter_resolved = False
        quant_resolver = getattr(self.generator, "_kv_weight_quant_key", None)
        quant = (
            str(quant_resolver())
            if callable(quant_resolver)
            else str(getattr(self.generator.model_plugin, "default_quant", ""))
        )
        # The adapter may be built before LLM publishes a resident-cell budget.
        # Use the generator's capability-bounded default, not the dense global
        # default: a K3 adapter serving K2 rows disables graph verification.
        budget = getattr(self.generator, "speculative_candidate_budget", None)
        if budget is None:
            resolve_budget = getattr(
                self.generator, "speculative_candidate_budget_default",
                _gguf_mtp_server_candidate_budget,
            )
            budget = resolve_budget()
        budget = int(budget)
        maximum = int(_qwen35_gguf_mtp2_module.MTP2_MAX_CANDIDATE_DEPTH)
        if not 1 <= budget <= maximum:
            # An explicit depth outside the implementation's hard bound is a
            # configuration error, not a reason to silently lower the request.
            raise ValueError(
                "speculative candidate budget must be between 1 and "
                f"{maximum}, got {budget}"
            )
        self._mtp2_adapter = factory(
            self,
            enabled=True,
            target_verify_mode=_gguf_mtp_server_target_verify_mode(),
            candidate_budget=budget,
            quant=quant,
        )
        self._configure_mtp2_prefix_checkpoint_capture(self._mtp2_adapter)
        self._mtp2_adapter_resolved = True
        return self._mtp2_adapter

    def _configure_mtp2_prefix_checkpoint_capture(self, adapter: Any) -> None:
        """Publish the prefix-capture key to the adapter.

        The provider's checkpoint describes a prefix the target's cache holds,
        so both halves of its key are the runner's: the block size that decides
        which boundary is worth taking, and the block ids a later lookup
        validates against. With target prefix caching off there is nothing to
        restore, so provider checkpoints are disabled as well.
        """

        capacity = (
            _gguf_mtp2_prefix_checkpoint_entries()
            if getattr(self, "_prefix_cache_mode", "off") != "off" else 0
        )
        adapter.prefix_checkpoint_capacity = capacity
        adapter.prefix_checkpoint_block_size = (
            1 if getattr(getattr(self, "generator", None), "dms_metadata_path", None) is not None
            else int(_GGUF_PREFIX_CACHE_BLOCK_TOKENS)
        )
        adapter.prefix_checkpoint_key = (
            self._prefix_checkpoint_block_ids if capacity is None or capacity > 0 else None
        )
        try:
            if os.environ.get("HIPENGINE_MTP2_TRACE_DECLINE", "").strip() not in {"", "0"}:
                print(
                    "[mtp2-prefix-checkpoint] configured "
                    f"entries={capacity} block={int(_GGUF_PREFIX_CACHE_BLOCK_TOKENS)}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass

    def _prefix_checkpoint_block_ids(
        self, request_id: int, prefix_len: int
    ) -> tuple[int, ...] | None:
        """Return the target's block ids covering ``prefix_len`` tokens.

        The store validates a lookup against exactly these ids, so this must
        answer for the prefix in question rather than for the row's whole
        allocation: a later turn matches a shorter prefix than the row it
        arrived on, and ids past the match would fail a validation that should
        have succeeded.
        """

        row = self._row(int(request_id))
        if row is None:
            return None
        if getattr(getattr(self, "generator", None), "dms_metadata_path", None) is not None:
            if row.lease is None:
                return None
            session = row.lease.session
            cached = getattr(session, "_dms_prefill_reuse", None)
            if cached is not None and len(cached.tokens) == int(prefix_len):
                return cached.checkpoint_key
            return (getattr(session, "_dms_cache_identity", id(session)), int(prefix_len))
        allocation = getattr(row, "kv_allocation", None)
        block_ids = getattr(allocation, "block_ids", None)
        if not block_ids:
            return None
        block_count = int(prefix_len) // int(_GGUF_PREFIX_CACHE_BLOCK_TOKENS)
        if block_count <= 0:
            return None
        available = tuple(int(block_id) for block_id in block_ids)
        if len(available) < block_count:
            return None
        cache = getattr(self, "_prefix_cache", None)
        if cache is not None:
            # An earlier request may already hold these tokens under its own
            # pages. The cache keeps that entry, and a later lookup matches its
            # pages, so a checkpoint keyed by this row's pages is never found.
            # Provider state depends on the tokens only, not on the pages.
            try:
                return cache.entry_state(row.prompt_ids[: int(prefix_len)]).block_ids
            except KeyError:
                pass
        return available[:block_count]

    def register_speculative_request(
        self,
        request_id: int,
        candidate_budget: int,
        *,
        static_eligibility=None,
    ) -> None:
        row = self._row(request_id)
        adapter = self._resolved_mtp2_adapter()
        adapter_budget = int(getattr(adapter, "candidate_budget", candidate_budget))
        evidence_budget = int(
            getattr(static_eligibility, "max_candidate_count", candidate_budget)
        )
        effective_budget = min(
            max(1, int(candidate_budget)),
            max(1, adapter_budget),
            max(1, evidence_budget),
        )
        row.mtp2_candidate_budget = effective_budget
        # Admission intent is never zeroed by a transient refusal: a prompt
        # activation that was refused while another was in flight keeps its
        # requested depth, because whether the row can speculate is decided by
        # its priming source rather than by that refusal. An *unsupported*
        # priming source is a property of the row on this route -- a reused
        # prefix, an unsupported target profile, a prompt past the context
        # window, an operator-disabled streaming path -- so those refusals do
        # zero the budget, and the response reports intent separately from
        # realized execution via ``mtp2_requested_budget``.
        row.mtp2_requested_budget = max(
            int(getattr(row, "mtp2_requested_budget", 0) or 0), effective_budget
        )
        if adapter is not None:
            adapter.register_request(
                request_id,
                effective_budget,
                static_eligibility=static_eligibility,
            )

    def speculative_desired_candidate_count(self, request: GenerationRequest) -> int:
        adapter = self._resolved_mtp2_adapter()
        max_budget = int(
            getattr(
                adapter,
                "candidate_budget",
                _qwen35_gguf_mtp2_module.MTP2_MAX_CANDIDATE_DEPTH,
            )
        )
        return min(max_budget, max(1, int(request.max_tokens)))

    def speculative_eos_supported(self, request_id: int) -> bool:
        """Whether the adapter owns EOS-aware state selection for this row."""

        adapter = self._resolved_mtp2_adapter()
        if adapter is None or not adapter.enabled:
            return False
        supports = getattr(adapter, "eos_finish_supported", None)
        if not callable(supports):
            return False
        return bool(supports(int(request_id)))

    # StagedAdapterDelegation hooks: this runner resolves the dense/MoE MTP2
    # adapter lazily and runs every device-touching stage under the loaded
    # target's arch environment; cold plan/claim queries stay unwrapped.
    def _staged_adapter(self):
        return self._resolved_mtp2_adapter()

    def _staged_adapter_missing_error(self) -> str:
        return "GGUF MTP2 adapter is unavailable"

    @contextmanager
    def _staged_adapter_arch_environment(self):
        with hip_target_arch_environment(self.generator.target_arch):
            yield

    def _begin_staged_adapter_cycle(self, plan) -> None:
        self._begin_speculative_cycle(plan)

    def speculative_graph_available(self, work) -> bool:
        del work
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return False
        # The plan is constructed after this cold hook, so use the current c1
        # intent and session graph cache directly in the adapter's later
        # telemetry. Uncaptured S3 shapes conservatively plan eager.
        return False

    def speculative_partition_max_requests(self, work) -> int:
        adapter = self._resolved_mtp2_adapter()
        resolve = None if adapter is None else getattr(adapter, "partition_max_requests", None)
        return 0 if not callable(resolve) else int(resolve(work.request_ids))

    @property
    def server_mtp_batch_max_active_requests(self) -> int | None:
        """Explicit-MTP batch-route width owned by the resolved adapter."""

        adapter = self._resolved_mtp2_adapter()
        return None if adapter is None else int(adapter.physical_request_bound)

    def execute_speculative_cycle(self, plan, *, commit: bool):
        self._begin_speculative_cycle(plan)
        adapter = self._resolved_mtp2_adapter()
        execute = None if adapter is None else getattr(adapter, "execute_cycle", None)
        if not callable(execute):
            raise NotImplementedError("GGUF MTP2 adapter has no bounded complete cycle")
        with hip_target_arch_environment(self.generator.target_arch):
            return execute(plan, commit=bool(commit))

    def note_speculative_plan(self, plan) -> None:
        """Publish the group-level plan decision on every row it planned.

        The loop owns the plan; the row owns the per-request reporting. Without
        this the served response could only report the route's intent
        (``k0_class``) and a serving-key width, so a row that decoded
        autoregressively for its whole life still read as ``not_k0`` with no way
        to see the group it was actually planned in.
        """

        request_ids = tuple(int(value) for value in plan.request_ids)
        reasons = tuple(getattr(plan, "reasons", ()) or ())
        ar_only = bool(getattr(plan, "is_ar_only", False))
        for index, request_id in enumerate(request_ids):
            row = self._row(request_id)
            if row is None:
                continue
            reason = reasons[index] if index < len(reasons) else None
            record_speculative_plan(
                row,
                group_rows=len(request_ids),
                ar_only=ar_only,
                plan_reason=getattr(reason, "value", reason),
            )

    def note_provider_readiness(
        self, request_id, readiness, reason=None, state_present=None
    ) -> None:
        """Publish the row's own draft-provider readiness and decline reason."""

        row = self._row(int(request_id))
        if row is None:
            return
        record_provider_readiness(
            row,
            readiness=readiness,
            decline_reason=reason,
            state_present=state_present,
        )

    def speculative_kv_live_spans_owner(self, plan) -> str:
        return f"gguf-resident:{id(self)}:{plan.operation_id}"

    def restore_speculative_target_rows(self, plan) -> bool:
        """Rebuild canonical target state after an uncertain selected commit."""

        return self.restore_speculative_target_request_ids(
            plan.speculative_request_ids
        )

    def _target_replay_snapshot(self, row, tokens):
        """Find a matching boundary beyond every page another lease can read."""
        session = row.lease.session
        allocation = getattr(session, "device_kv_allocation", None)
        if allocation is None and getattr(row, "kv_allocation", None) is None:
            return None
        if allocation is not row.kv_allocation or self._kv_pool is None:
            raise _qwen35_gguf_mtp2_module.TargetReplayOwnershipError(
                "SPECDEC2 target replay lost its KV lease"
            )
        # A live refcount only shows that someone holds the page.
        if self._kv_pool.allocations.get(int(row.request_id)) is not allocation:
            raise _qwen35_gguf_mtp2_module.TargetReplayOwnershipError(
                "SPECDEC2 target replay lease is not the pool's allocation"
            )
        blocks = allocation.block_ids
        if len(tokens) > len(blocks) * 256:
            raise _qwen35_gguf_mtp2_module.TargetReplayOwnershipError(
                "SPECDEC2 target replay exceeds its KV lease"
            )
        boundary = 0
        for index, block in enumerate(blocks):
            refs = self._kv_pool.refcount(block)
            if refs < 1:
                raise _qwen35_gguf_mtp2_module.TargetReplayOwnershipError(
                    "SPECDEC2 target replay found an unowned page"
                )
            if refs > 1:
                boundary = (index + 1) * 256
        if not boundary:
            return None
        entry = self._prefix_state_snapshots.get(tokens[:boundary])
        if (
            boundary >= len(tokens)
            or entry is None
            or entry.snapshot.closed
            or entry.snapshot.position != boundary
            or entry.snapshot.block_ids != blocks[:boundary // 256]
        ):
            raise _qwen35_gguf_mtp2_module.SharedPrefixReplayUnavailable(
                "no exact target snapshot before the private suffix"
            )
        return entry.snapshot

    def restore_speculative_target_request_ids(
        self,
        request_ids: Sequence[int],
    ) -> bool:
        """Rebuild named target rows from scheduler-authoritative token history."""

        request_ids = tuple(int(value) for value in request_ids)
        rows = tuple(self._rows.get(request_id) for request_id in request_ids)
        if not rows or any(row is None for row in rows):
            return False
        concrete = tuple(row for row in rows if row is not None)
        if any(row.slot is None or row.lease is None for row in concrete):
            return False
        token_rows = tuple(
            (
                *tuple(int(token) for token in row.prompt_ids),
                *tuple(int(token) for token in row.slot.generated_ids[:-1]),
            )
            for row in concrete
        )
        if any(
            not row.slot.generated_ids
            or len(tokens) != int(row.slot.seq_position)
            for row, tokens in zip(concrete, token_rows, strict=True)
        ):
            return False
        # Plan the entire group before resetting any row. An original owner
        # can lend pages long after admission, so reuse counters are insufficient.
        snapshots = tuple(
            self._target_replay_snapshot(row, tokens)
            for row, tokens in zip(concrete, token_rows, strict=True)
        )
        self._flush_rows(concrete)
        sessions = tuple(row.lease.session for row in concrete)
        replay = []
        for session, tokens, snapshot in zip(sessions, token_rows, snapshots, strict=True):
            if snapshot is not None:
                session.invalidate_device_kv_graphs()
            session.reset()
            if snapshot is not None:
                session.restore_replay_prefix(snapshot)
                tokens = tokens[snapshot.position:]
            replay.append(tokens)
        owner = self._packed_execution_owner(sessions[0])
        prefill_batch = getattr(owner, "prefill_batch_native", None)
        if not callable(prefill_batch):
            return False
        try:
            results = prefill_batch(
                tuple(replay),
                sessions=sessions,
                full_prompt_lengths=[len(tokens) for tokens in token_rows],
                return_logits=False,
                return_hidden_seeds=False,
            )
        except NotImplementedError:
            if any(snapshot is not None for snapshot in snapshots):
                # Scalar prefill resets to zero and cannot preserve shared pages.
                raise _qwen35_gguf_mtp2_module.SharedPrefixReplayUnavailable(
                    "packed target replay refused the private suffix"
                )
            # This rebuild runs after the cycle already published committed
            # tokens, so a shape refusal from the packed route must not end a
            # live stream with unsupported_parameter. Rebuild every row on the
            # registered strict per-session route (the same tokens, the same
            # cursors the caller asserts below) and keep sessions that only the
            # block-table-aware route can represent fail-closed.
            if any(
                _gguf_single_row_block_table_prefill_required(session)
                for session in sessions
            ):
                return False
            results = [
                session.prefill(tokens, return_logits=False)
                for session, tokens in zip(sessions, token_rows, strict=True)
            ]
        result_rows = () if results is None else tuple(results)
        if len(result_rows) != len(concrete):
            raise RuntimeError(
                "SPECDEC2 postcommit target rebuild returned the wrong row count"
            )
        # The scheduler owns canonical token history. A replay can sample a
        # different token on a near tie, but it must not overwrite the committed
        # token or stop a live stream. Record it: a bad restore looks the same.
        for row, session, result in zip(concrete, sessions, result_rows, strict=True):
            if int(session.position) != int(row.slot.seq_position):
                raise RuntimeError(
                    "SPECDEC2 postcommit target rebuild changed the canonical cursor"
                )
            if (
                not bool(getattr(row, "native_sampled", False))
                and int(result.token_id) != int(row.slot.prev_token)
            ):
                row.mtp2_failure_reasons.extend((
                    "postcommit_replay_token_mismatch",
                    f"replayed={int(result.token_id)} kept={int(row.slot.prev_token)}",
                ))
        return True

    def register_batch(
        self,
        request_ids: Sequence[int],
        request: GenerationRequest,
        *,
        prompt_rows: Sequence[Sequence[int]],
    ) -> None:
        prepare_kv_policy = getattr(self.generator, "_prepare_kv_policy", None)
        if callable(prepare_kv_policy):
            prepare_kv_policy(request)
        if not self._available and not self._rows:
            with hip_target_arch_environment(self.generator.target_arch):
                self._reserve_sessions()
                if self._engine_loop_config is not None:
                    self.configure_engine_loop(self._engine_loop_config)
        ids = tuple(int(request_id) for request_id in request_ids)
        prompts = tuple(tuple(int(token) for token in row) for row in prompt_rows)
        if len(ids) != len(request.prompts) or len(prompts) != len(ids):
            raise ValueError("request_ids, prompts, and prompt_rows must have the same length")
        if request.row_seeds and len(request.row_seeds) != len(request.prompts):
            raise ValueError("row_seeds must have one entry per prompt")
        # Invalid request shapes belong to submission, not the driver's tick.
        # Validate the whole cohort before publishing any row. Busy leases still
        # declare the same physical context bound when no slot is available.
        compact_dms = getattr(self.generator, "dms_metadata_path", None) is not None
        if compact_dms and int(request.max_tokens) > 0:
            # Compact prefill captures layer decisions through the bulk route;
            # its convolution implementation requires a full kernel-width prompt.
            cfg = getattr(getattr(self._shared_runner, "weights", None), "config", None)
            minimum = int(getattr(cfg, "ssm_conv_kernel", 1))
            if any(len(prompt) < minimum for prompt in prompts):
                raise ValueError(f"DMS bulk prefill requires at least {minimum} tokens")
        if int(request.max_tokens) > 0 and (self._kv_pool is not None or compact_dms):
            leases = [*self._available, *(
                row.lease for row in self._rows.values() if row.lease is not None
            )]
            if leases:
                capacity = min(
                    int(getattr(getattr(lease.session, "scratch", None), "max_positions", 0))
                    for lease in leases
                )
                for prompt_ids in prompts:
                    limit = self.scheduler_max_new_tokens_for_prompt(request, prompt_ids)
                    effective_limit = (
                        int(limit) if 0 < limit < int(request.max_tokens) else int(request.max_tokens)
                    )
                    positions = len(prompt_ids) + max(0, effective_limit - 1)
                    if positions > capacity:
                        raise ValueError(
                            f"GGUF request requires {positions} KV positions but resident capacity is {capacity}"
                        )
        batch_id = self._next_batch_id
        self._next_batch_id += 1
        plan = _gguf_sampler_plan(
            request,
            native_gpu_available=_native_gpu_sampler_requested(),
        )
        native_greedy = (
            plan.mode is SamplingMode.GREEDY_FAST
            and int(request.max_tokens) > 0
        )
        native_sampled = (
            plan.mode is not SamplingMode.GREEDY_FAST
            and int(request.max_tokens) > 0
        )
        native_sampler = (
            native_sampled
            and _gguf_native_sampler_plan_enabled(request, plan)
        )
        now = time.perf_counter()
        for row_index, (request_id, prompt_ids) in enumerate(zip(ids, prompts, strict=True)):
            if request_id in self._rows or request_id in self._outputs:
                raise ValueError(f"request_id {request_id} is already registered")
            if not prompt_ids:
                raise ValueError("GGUF prompt tokenization produced no token IDs")
            source_prompt = request.prompts[row_index]
            prompt_encode_ms = max(
                0.0,
                float(getattr(source_prompt, "tokenize_ms", 0.0)),
            )
            # A clamped DMS output limit is the row's own max_tokens, so its
            # finish reports "length" when the store bound ends it.
            row_limit = self.scheduler_max_new_tokens_for_prompt(request, prompt_ids)
            row_request = (
                replace(request, max_tokens=row_limit)
                if 0 < row_limit < int(request.max_tokens)
                else request
            )
            self._rows[request_id] = _GGUFResidentLoopRow(
                request_id=request_id,
                batch_id=batch_id,
                row_index=row_index,
                request=row_request,
                prompt_ids=prompt_ids,
                native_greedy=native_greedy,
                native_sampled=native_sampled,
                submitted_at=now,
                tokenize_ms=prompt_encode_ms,
                prompt_encode_ms=prompt_encode_ms,
                render_ms=max(0.0, float(getattr(source_prompt, "render_ms", 0.0))),
                admission_prepare_ms=max(
                    0.0,
                    float(getattr(source_prompt, "admission_prepare_ms", 0.0)),
                ),
                native_sampler=native_sampler,
                sampler_plan=plan,
            )

    def prepare(self, *, max_sequence_length: int | None = None) -> None:
        requested = getattr(self.generator, "_prepared_max_sequence_length", None)
        if requested is None and max_sequence_length is not None:
            requested = int(max_sequence_length)
        if requested == self._max_sequence_length and (self._available or self._rows):
            return
        if self._rows:
            raise RuntimeError("cannot resize resident GGUF sessions while requests are active")
        with hip_target_arch_environment(self.generator.target_arch):
            config = self._engine_loop_config
            # The session scratch and the device KV pool are separate
            # allocations, and the pool is the larger one. The session-level
            # fallback in ``_acquire_shared_session`` cannot see a pool
            # failure, so the retry lives here where both are in scope. A pinned
            # context backs off too, and the warning names the size that was
            # asked for, so the substitution is never silent.
            # ``HIPENGINE_GGUF_AUTO_CONTEXT=0`` is the full rollback: it turns
            # off both the automatic sizing and the backoff, restoring the
            # historical hard failure.
            fallback_active = _gguf_auto_context_enabled()
            attempts = _gguf_auto_context_attempts() if fallback_active else 1
            for attempt in range(attempts):
                self._clear_prefix_snapshots()
                if self._kv_pool is not None:
                    self._teardown_kv_pool(release_workspace_state=True)
                self._release_available_sessions()
                self._max_sequence_length = requested
                try:
                    self._reserve_sessions(max_sequence_length=requested)
                    if config is not None:
                        self.configure_engine_loop(config)
                except (HipError, MemoryError) as exc:
                    if (
                        not fallback_active
                        or not _gguf_allocation_failure(exc)
                        or attempt + 1 >= attempts
                    ):
                        raise
                    current = requested
                    if current is None:
                        current = getattr(
                            self.generator, "_auto_resolved_max_sequence_length", None
                        )
                    if current is None:
                        raise
                    next_context = self.generator._recalibrated_auto_context(
                        self._shared_runner,
                        failed_context=int(current),
                        max_batch_size=int(self.capacity),
                        defer_kv_allocation=True,
                    )
                    if next_context >= int(current):
                        raise
                    _LOGGER.warning(
                        "GGUF context request: requested %d tokens failed to allocate "
                        "(%s); retrying at %d tokens",
                        int(current),
                        exc,
                        next_context,
                    )
                    if requested is None:
                        # Automatic sizing owns the selection, so keep the
                        # generator's cache in step for the next attempt.
                        self.generator._record_auto_context_selection(
                            max_batch_size=int(self.capacity),
                            defer_kv_allocation=True,
                            context_tokens=int(next_context),
                        )
                    else:
                        requested = int(next_context)
                    continue
                return
            raise MemoryError(
                "GGUF resident context sizing exhausted its attempts"
            )  # pragma: no cover - the loop always returns or raises

    def _try_prefill_native_work_batch(self, work: WorkItem) -> frozenset[int]:
        """Run one full-prompt scheduler work item as native cN.

        Returns the request ids the grouped call actually consumed; callers must fall
        back per request for everything else, so the return type is a container and
        never a bool - an earlier `False` on the no-native-owner path made the caller's
        `request_id in handled` raise TypeError instead of prefilling serially.

        Prompt lengths may differ across rows: the call forwards ``full_prompt_lengths``
        per row, which is how the serving route already drives this entry point. The
        earlier equal-length requirement was stricter than that ABI and kept the C1-C8
        matrix on one-request-at-a-time prefill, because no realistic 8-wide wave has
        uniform prompt lengths.
        """

        if (
            len(work.request_ids) <= 1
            or len(work.request_ids) > self.packed_prefill_max_rows
            or not self.generator._ar_packed_prefill_enabled()
        ):
            return frozenset()
        rows = [self._row(request_id) for request_id in work.request_ids]
        chunks = [tuple(int(token) for token in token_row) for token_row in work.token_rows]
        # Group the compatible subset instead of refusing the whole item: one lane
        # whose chunk is truncated by the prefill chunk cap, or that reuses a prefix,
        # must not cost every other lane its grouped prefill. The caller prefills
        # whatever this returns-unhandled through the serial path.
        eligible = [
            (row, chunk)
            for row, chunk in zip(rows, chunks, strict=True)
            if chunk
            and row.native_greedy
            and row.slot is None
            and row.prefill_tokens_seen == 0
            and not row.prefix_reused_tokens
            and chunk == row.prompt_ids
        ]
        if len(eligible) <= 1:
            return frozenset()
        rows, chunks = [row for row, _ in eligible], [chunk for _, chunk in eligible]
        for row in rows:
            self._execution_step_request_id = int(row.request_id)
            raise_if_generation_deadline_expired(row.request)
        self._execution_step_request_id = None
        # From here the grouped call may reach device work for any of these
        # rows, so all of them join the containment scope of a failure.
        self._mark_execution_stepped(row.request_id for row in rows)
        leases: list[_GGUFResidentSessionLease] = []
        for row in rows:
            lease = row.lease or self._acquire_lease()
            row.lease = lease
            leases.append(lease)
        owner = self._packed_execution_owner(leases[0].session)
        prefill_batch = getattr(owner, "prefill_batch_native", None)
        if not callable(prefill_batch):
            return frozenset()
        started = time.perf_counter()
        streaming_sinks = self._begin_mtp2_prompt_streaming(rows)
        streaming = any(sink is not None for sink in streaming_sinks)
        capture_mtp2_hidden = bool(
            not streaming and any(row.mtp2_candidate_budget > 0 for row in rows)
        )
        streaming_kwargs = (
            {
                "target_hidden_chunk_sinks": streaming_sinks,
                "target_hidden_request_ids": tuple(row.request_id for row in rows),
                "target_hidden_chunk_starts": (0,) * len(rows),
            }
            if streaming
            else {}
        )
        try:
            results = prefill_batch(
                chunks,
                sessions=[lease.session for lease in leases],
                full_prompt_lengths=[len(chunk) for chunk in chunks],
                return_logits=False,
                return_hidden_seeds=capture_mtp2_hidden,
                **streaming_kwargs,
            )
        except NotImplementedError:
            # The packed route refuses this slab's operation or resource shape.
            # That is a route decision about this group, not a failure of the
            # request: report no rows as handled so the caller prefills them
            # through the serial path, which is the same contract this method
            # already uses for an ineligible lane or a missing packed owner.
            # Raising here instead retired every row of the item with an
            # ``execution_failed`` 500 for a prompt well inside the configured
            # context.
            self._finish_mtp2_prompt_streaming(
                rows,
                streaming_sinks,
                success=False,
            )
            for row, sink in zip(rows, streaming_sinks, strict=True):
                if sink is not None:
                    # The adapter already closed this row's streaming sink as
                    # failed; keep the budget consistent with that so the
                    # serial path does not open a second stream for the row.
                    row.mtp2_candidate_budget = 0
                    row.mtp2_prompt_fallback_reason = "packed_prefill_unsupported_k0"
            self._fallback_reasons["packed_prefill_unsupported_k0"] += 1
            return frozenset()
        except Exception:
            self._finish_mtp2_prompt_streaming(
                rows,
                streaming_sinks,
                success=False,
            )
            raise
        self._finish_mtp2_prompt_streaming(
            rows,
            streaming_sinks,
            success=True,
        )
        result_rows = [] if results is None else list(results)
        if len(result_rows) != len(rows):
            raise RuntimeError(
                "packed scheduler prefill must return one result per request"
            )
        elapsed_ms = _timing_ms_since(started)
        self._route_counts["native_full_prefill_rows"] += len(rows)
        # Distinct from the row counter: rows is also bumped by single-request prefill,
        # so without this a packet cannot prove a wave actually grouped.
        self._route_counts["native_full_prefill_groups"] += 1
        for row, chunk, result in zip(rows, chunks, result_rows, strict=True):
            row.prefill_tokens_seen = len(chunk)
            row.incremental_prefill = False
            row.prefill_ms += elapsed_ms
            row.prefill_chunk_count += 1
            self._refresh_prefix_cache(row)
            self._finish_native_prefill(
                row,
                result,
                native_compact_prefill=True,
            )
            raise_if_generation_deadline_expired(row.request)
        return frozenset(int(row.request_id) for row in rows)

    def contain_execution_failure(
        self,
        error: BaseException,
        *,
        phase: str,
        request_ids: tuple[int, ...],
        work_kind: str,
    ) -> ExecutionFailure | None:
        """Contain one GGUF step the runner can prove is safe to retire.

        Two claims are available for a prefill or decode step.  ``none`` means
        the step raised before any device call, so the failing row's scheduler
        bookkeeping is the whole blast radius.  ``partial`` means the step
        entered its device phase without claiming a canonical commit: the
        runner marks every row immediately before its first device call, so the
        claim names exactly the rows whose device state may have advanced, and
        the loop retires them through the same request-owned release path a
        single-row claim uses.  Every row the step never reached stays canonical
        and is left unnamed.

        A speculative cycle instead asks its resolved adapter for the mutation
        class and the rows it cannot prove canonical (a cycle that recorded a
        canonical commit is ``committed``; a cycle whose device cursors moved
        without one is ``partial``).

        Everything else stays fatal: a ``HipError`` (the device itself reported
        a fault, so shared device state is unproven), a quiesce that cannot be
        established, a phase that does not mark its device window, a device
        phase with no attributed row, and an adapter that cannot narrow the
        mutation window.  Those are ``unknown``, which is never a successful
        containment claim.
        """

        rows = tuple(int(request_id) for request_id in request_ids)
        if not rows:
            return None
        if str(phase) not in {"prefill", "decode"}:
            return self._contain_speculative_execution_failure(
                error,
                phase=phase,
                request_ids=rows,
                work_kind=work_kind,
            )
        if isinstance(error, HipError):
            return None
        stepped = {
            request_id
            for request_id in rows
            if request_id in self._execution_stepped_request_ids
        }
        step_request_id = self._execution_step_request_id
        trigger = (
            int(step_request_id)
            if step_request_id is not None and int(step_request_id) in rows
            else None
        )
        if stepped:
            # Device work is attributed to these rows; the row that raised is
            # part of the scope even when it never reached its own device call,
            # because its failure still has to be reported.
            affected = tuple(
                sorted(stepped | ({trigger} if trigger is not None else set()))
            )
            mutation = "partial"
        elif (
            trigger is not None
            or self._execution_mutation_window == "none"
            or self._execution_device_phase_empty
        ):
            # No row reached device work in this step, so the failure is
            # pre-device for everything the claim names.
            affected = (trigger,) if trigger is not None else rows
            mutation = "none"
        else:
            # The step entered its device phase without attributing device work
            # to any row: the window stays unresolved and the failure is fatal.
            return None
        if not self._quiesce_after_execution_failure(affected):
            return None
        return ExecutionFailure(
            request_ids=affected,
            phase=str(phase),
            work_kind=str(work_kind),
            mutation=mutation,
            reason=f"{type(error).__name__}: {error}",
            error=error,
            unexecuted_prefill_request_ids=(
                tuple(
                    request_id for request_id in rows
                    if request_id not in affected
                    and request_id not in getattr(self, "_execution_completed_prefill_request_ids", ())
                )
                if str(phase) == "prefill" else ()
            ),
        )

    def _contain_speculative_execution_failure(
        self,
        error: BaseException,
        *,
        phase: str,
        request_ids: tuple[int, ...],
        work_kind: str,
    ) -> ExecutionFailure | None:
        """Claim a failed speculative cycle the resolved adapter can scope."""

        if str(phase) not in {"speculative_prepare", "speculative_cycle"}:
            return None
        if isinstance(error, HipError):
            return None
        plan = self._execution_speculative_plan
        if plan is None:
            return None
        adapter = self._resolved_mtp2_adapter()
        evidence = (
            None if adapter is None else getattr(adapter, "containment_evidence", None)
        )
        if not callable(evidence):
            return None
        verdict = evidence(plan, error)
        if verdict is None:
            return None
        mutation, affected = verdict
        affected = tuple(int(request_id) for request_id in affected)
        if not affected:
            return None
        if any(request_id not in request_ids for request_id in affected):
            # A scope outside the failed work item is a runner bug, not a
            # containment: refuse it here so the loop never has to reject it.
            return None
        if not self._quiesce_after_execution_failure(affected):
            return None
        return ExecutionFailure(
            request_ids=affected,
            phase=str(phase),
            work_kind=str(work_kind),
            mutation=str(mutation),
            reason=f"{type(error).__name__}: {error}",
            error=error,
        )

    def _begin_execution_step(self) -> None:
        """Reset the per-step containment accounting."""

        self._execution_mutation_window = "none"
        self._execution_step_request_id = None
        self._execution_stepped_request_ids.clear()
        self._execution_committed_request_ids.clear()
        self._execution_completed_prefill_request_ids = set()
        self._execution_device_phase_empty = False

    def _begin_speculative_cycle(self, plan) -> None:
        """Enter a speculative cycle: remember its plan and clear its commits."""

        self._execution_speculative_plan = plan
        self._execution_committed_request_ids.clear()

    def _execution_stepped(self) -> set[int]:
        """Return the stepped-row set, materializing it for lightweight runners."""

        stepped = getattr(self, "_execution_stepped_request_ids", None)
        if stepped is None:
            # Scheduling tests build runners with ``__new__`` and never run the
            # dataclass initializer, so the containment sets are absent until
            # the first step marks a row.
            stepped = set()
            self._execution_stepped_request_ids = stepped
        return stepped

    def _mark_execution_stepped(self, request_ids) -> None:
        """Record that these rows' device state may already have advanced."""

        self._execution_stepped().update(
            int(request_id) for request_id in request_ids
        )

    def note_execution_commit(self, request_id: int) -> None:
        """Record one canonical commit made inside the current cycle.

        A resolved adapter calls this when it publishes a cycle's committed
        tokens for a row.  Containment reads the set to distinguish a
        ``committed`` failure, where the row's device state is ahead of the
        outer scheduler and cannot fall back to autoregressive decoding, from a
        ``partial`` one where no commit was claimed.
        """

        self._execution_committed_request_ids.add(int(request_id))

    def execution_committed_request_ids(self) -> frozenset[int]:
        """Rows whose canonical commit this runner recorded in the current step."""

        return frozenset(self._execution_committed_request_ids)

    def _quiesce_after_execution_failure(self, request_ids: tuple[int, ...]) -> bool:
        """Establish device completion after a failed step, or report that it failed."""

        runtimes: list[Any] = []
        seen: set[int] = set()

        def remember(candidate: Any) -> None:
            if candidate is None or id(candidate) in seen:
                return
            seen.add(id(candidate))
            runtimes.append(candidate)

        for request_id in request_ids:
            row = self._rows.get(int(request_id))
            if row is None:
                continue
            slot = getattr(row, "slot", None)
            session = getattr(slot, "session", None)
            remember(getattr(session, "runtime", None))
            lease = getattr(row, "lease", None)
            remember(getattr(getattr(lease, "session", None), "runtime", None))
        remember(getattr(self._shared_runner, "_runtime", None))
        if not runtimes:
            # No reachable device runtime means no proof that the device is idle.
            return False
        for runtime in runtimes:
            synchronize = getattr(runtime, "device_synchronize", None)
            if not callable(synchronize):
                return False
            try:
                synchronize()
            except BaseException:
                return False
        return True

    def flat_token_batch(
        self,
        prefill_work: WorkItem,
        decode_work: WorkItem,
        *,
        commit: bool,
    ) -> tuple[GeneratedToken, ...] | None:
        """Run one prompt chunk and due decode rows through one packed pass.

        The packed prefill executor accepts sessions at an existing position
        and one-token continuation segments, so a native-greedy decode row's
        next token can share the prompt chunk's weight pass.  Returns ``None``
        before touching device state when any row is outside the qualified
        native-greedy shape; the caller then runs the ordinary separate
        prefill and decode forwards.  Decode rows that have not emitted their
        first token yet only need the existing first-token publication path
        and do not enter the packed forward.
        """

        if not commit:
            raise ValueError("GGUF flat token batch requires commit=True")
        prefill_ids = tuple(int(request_id) for request_id in prefill_work.request_ids)
        decode_ids = tuple(int(request_id) for request_id in decode_work.request_ids)
        if len(prefill_ids) != 1 or not decode_ids:
            return None
        if set(prefill_ids) & set(decode_ids):
            return None
        # Packed prefill changes decode rows from GEMV to GEMM arithmetic.
        # Strict (and profile-fell-back-strict) runs keep the separate path as
        # the exact/batch-invariant oracle.
        profile = str(
            getattr(self.generator, "execution_profile", "strict") or "strict"
        )
        if profile != "production" or bool(
            getattr(self.generator, "execution_profile_fell_back_to_strict", False)
        ):
            return None
        if len(prefill_work.token_rows) != 1:
            return None
        with hip_target_arch_environment(self.generator.target_arch):
            prefill_row = self._row(prefill_ids[0])
            decode_rows = [self._row(request_id) for request_id in decode_ids]
            if (
                not prefill_row.native_greedy
                or prefill_row.native_sampled
                or prefill_row.native_sampler
                or prefill_row.slot is not None
                or prefill_row.prefix_reused_tokens
                or prefill_row.mtp2_candidate_budget > 0
                or prefill_row.resumable_prefill is not None
            ):
                return None
            if getattr(self.generator, "dms_metadata_path", None) is not None:
                return None
            chunk = tuple(int(token) for token in prefill_work.token_rows[0])
            start = int(prefill_row.prefill_tokens_seen)
            expected = prefill_row.prompt_ids[start : start + len(chunk)]
            if not chunk or chunk != expected:
                return None
            final_chunk = start + len(chunk) == len(prefill_row.prompt_ids)
            if start + len(chunk) > len(prefill_row.prompt_ids):
                return None
            step_decode_rows: list[_GGUFResidentLoopRow] = []
            for row in decode_rows:
                if (
                    not row.native_greedy
                    or row.native_sampled
                    or row.native_sampler
                    or row.mtp2_candidate_budget > 0
                    or row.slot is None
                    or not row.slot.generated_ids
                ):
                    return None
                slot = row.slot
                if row.first_token_emitted:
                    session_position = int(
                        getattr(slot.session, "position", slot.seq_position)
                    )
                    if session_position != int(slot.seq_position):
                        return None
                    step_decode_rows.append(row)
            lease = prefill_row.lease
            if lease is None:
                try:
                    lease = self._acquire_lease()
                except Exception:
                    return None
                prefill_row.lease = lease
            owner = self._packed_execution_owner(lease.session)
            prefill_batch = getattr(owner, "prefill_batch_native", None)
            if not callable(prefill_batch):
                return None
            if getattr(lease.session, "kv_attention_source", None) == "int8_direct":
                return None
            for row in step_decode_rows:
                if self._packed_execution_owner(row.slot.session) is not owner:
                    return None
                if getattr(row.slot.session, "kv_attention_source", None) == "int8_direct":
                    return None
            self._begin_execution_step()
            self._execution_mutation_window = "none"
            try:
                for row in (prefill_row, *decode_rows):
                    self._execution_step_request_id = int(row.request_id)
                    raise_if_generation_deadline_expired(row.request)
            except (GenerationCancelled, GenerationDeadlineExceeded):
                self._execution_step_request_id = None
                return None
            self._execution_step_request_id = None
            prompts: list[tuple[int, ...]] = [chunk]
            sessions: list[Any] = [lease.session]
            full_lengths: list[int] = [len(prefill_row.prompt_ids)]
            decode_positions: list[int] = []
            for row in step_decode_rows:
                slot = row.slot
                position = int(slot.seq_position)
                prompts.append((int(slot.prev_token),))
                sessions.append(slot.session)
                full_lengths.append(position + 1)
                decode_positions.append(position)
            self._execution_mutation_window = "unknown"
            stepped_ids = [
                int(prefill_row.request_id),
                *(int(row.request_id) for row in step_decode_rows),
            ]
            self._mark_execution_stepped(stepped_ids)
            self._execution_step_request_id = int(prefill_row.request_id)
            started = time.perf_counter()
            try:
                results = prefill_batch(
                    prompts,
                    sessions=sessions,
                    full_prompt_lengths=full_lengths,
                    return_logits=False,
                    return_hidden_seeds=False,
                    sample_output=True,
                )
            except NotImplementedError:
                # Packed route refusal is a capability miss, not a request
                # failure; the ordinary separate prefill and decode forwards
                # still own these rows.
                self._execution_step_request_id = None
                return None
            result_list = [] if results is None else list(results)
            if len(result_list) != len(prompts):
                raise RuntimeError(
                    "GGUF flat token batch returned "
                    f"{len(result_list)} result(s) for {len(prompts)} row(s)"
                )
            prefill_row.prefill_tokens_seen = start + len(chunk)
            prefill_row.prefill_ms += _timing_ms_since(started)
            prefill_row.prefill_chunk_count += 1
            self._route_counts["flat_token_prefill_rows"] += 1
            self._refresh_prefix_cache_at_prompt_boundary(prefill_row, lease)
            if final_chunk:
                self._finish_native_prefill(
                    prefill_row,
                    result_list[0],
                    native_compact_prefill=True,
                )
            self._route_counts["flat_token_decode_rows"] += len(step_decode_rows)
            for row, result in zip(step_decode_rows, result_list[1:], strict=True):
                self._record_native_token(row, int(getattr(result, "token_id")))
                slot = row.slot
                slot.packed_decode_owner = owner
                slot.native_decode_steps += 1
            self._route_counts["flat_token_steps"] += 1
            elapsed_ms = _timing_ms_since(started)
            self._last_flat_token_plan = {
                "prefill_request_id": int(prefill_row.request_id),
                "prefill_tokens": len(chunk),
                "prefill_final": bool(final_chunk),
                "decode_request_ids": [int(row.request_id) for row in decode_rows],
                "stepped_decode_request_ids": [
                    int(row.request_id) for row in step_decode_rows
                ],
                "decode_positions": decode_positions,
                "total_rows": len(prompts),
                "elapsed_ms": elapsed_ms,
            }
            self._execution_completed_prefill_request_ids.add(int(prefill_row.request_id))
            self._execution_step_request_id = None
            generated: list[GeneratedToken] = []
            for row in decode_rows:
                slot = row.slot
                if slot is None or not slot.generated_ids:
                    raise RuntimeError("GGUF flat token decode row is missing its token")
                if not row.first_token_emitted:
                    row.first_token_emitted = True
                generated.append(
                    GeneratedToken(
                        row.request_id,
                        int(slot.generated_ids[-1]),
                        finished=_gguf_finished(
                            slot.generated_ids,
                            self.generator.tokenizer,
                            row.sampling_request or row.request,
                        ),
                        stream_chunk=self._native_stream_chunk(row),
                    )
                )
            return tuple(generated)

    def prefill_batch(self, work: WorkItem, *, commit: bool) -> None:
        self._begin_execution_step()
        if not commit:
            raise ValueError("GGUF resident prefill requires commit=True")
        with hip_target_arch_environment(self.generator.target_arch):
            if getattr(self.generator, "dms_metadata_path", None) is not None:
                # Compact capture owns a complete prompt. Scheduler chunks still
                # advance their normal accounting; compute runs at the last one.
                for request_id, token_row in zip(work.request_ids, work.token_rows, strict=True):
                    row = self._row(request_id)
                    self._execution_step_request_id = int(request_id)
                    start = row.prefill_tokens_seen
                    chunk = tuple(int(token) for token in token_row)
                    if chunk != row.prompt_ids[start:start + len(chunk)]:
                        raise RuntimeError("DMS prefill chunk does not match the registered prompt")
                    row.prefill_tokens_seen += len(chunk)
                    if row.prefill_tokens_seen == len(row.prompt_ids):
                        self._mark_execution_stepped((request_id,))
                        self._prefill_dms_row(row)
                    self._execution_completed_prefill_request_ids.add(int(request_id))
                return
            handled = self._try_prefill_native_work_batch(work)
            self._execution_completed_prefill_request_ids.update(handled)
            self._execution_mutation_window = "unknown"
            for request_id, token_row in zip(work.request_ids, work.token_rows, strict=True):
                if int(request_id) in handled:
                    continue
                row = self._row(request_id)
                self._execution_step_request_id = int(request_id)
                start = int(row.prefill_tokens_seen)
                chunk = tuple(int(token) for token in token_row)
                expected = row.prompt_ids[start:start + len(chunk)]
                if chunk != expected:
                    raise RuntimeError(
                        f"GGUF prefill chunk drift for request_id {request_id}: "
                        f"expected {expected!r}, got {chunk!r}"
                    )
                row.prefill_tokens_seen += len(chunk)
                if row.prefill_tokens_seen > len(row.prompt_ids):
                    raise RuntimeError("GGUF prefill consumed beyond the registered prompt")
                final_chunk = row.prefill_tokens_seen == len(row.prompt_ids)
                reused_in_chunk = max(
                    0,
                    min(len(chunk), int(row.prefix_reused_tokens) - start),
                )
                model_chunk = chunk[reused_in_chunk:]
                # From here the row may reach a device call, so it joins the
                # containment scope of a failure later in this step.
                self._mark_execution_stepped((request_id,))
                if row.native_greedy:
                    if row.incremental_prefill is None:
                        row.incremental_prefill = bool(row.prefix_reused_tokens) or not (
                            start == 0 and final_chunk
                        )
                    raise_if_generation_deadline_expired(row.request)
                    if not model_chunk:
                        if final_chunk:
                            raise RuntimeError("GGUF prefix reuse requires an unmatched prompt suffix")
                    elif row.incremental_prefill:
                        self._prefill_native_chunk(row, model_chunk, final_chunk=final_chunk)
                    elif final_chunk:
                        self._prefill_native_row(row)
                    raise_if_generation_deadline_expired(row.request)
                elif (
                    row.native_sampled
                    and row.prefix_eligible
                    and self._prefix_reuse_supported(row)
                ):
                    raise_if_generation_deadline_expired(row.request)
                    if row.prefix_reused_tokens:
                        if not model_chunk:
                            if final_chunk:
                                raise RuntimeError(
                                    "GGUF prefix reuse requires an unmatched prompt suffix"
                                )
                        else:
                            self._prefill_processed_argmax_chunk(
                                row,
                                model_chunk,
                                final_chunk=final_chunk,
                            )
                    elif final_chunk:
                        self._prefill_processed_argmax_chunk(
                            row,
                            row.prompt_ids,
                            final_chunk=True,
                        )
                    raise_if_generation_deadline_expired(row.request)
                elif final_chunk:
                    raise_if_generation_deadline_expired(row.request)
                    if row.native_sampled:
                        self._prefill_sampled_row(row)
                    else:
                        self._run_resident_fallback(row)
                    raise_if_generation_deadline_expired(row.request)
                self._execution_completed_prefill_request_ids.add(int(request_id))

    def decode_batch(self, work: WorkItem, *, commit: bool) -> tuple[GeneratedToken, ...]:
        self._begin_execution_step()
        if not commit:
            raise ValueError("GGUF resident decode requires commit=True")
        request_ids = tuple(int(request_id) for request_id in work.request_ids)
        with hip_target_arch_environment(self.generator.target_arch):
            rows = []
            for request_id in request_ids:
                self._execution_step_request_id = int(request_id)
                rows.append(self._row(request_id))
            for row in rows:
                self._execution_step_request_id = int(row.request_id)
                raise_if_generation_deadline_expired(row.request)
            self._execution_step_request_id = None
            self._execution_mutation_window = "unknown"
            step_rows = [
                row
                for row in rows
                if (row.native_greedy or row.native_sampled) and row.first_token_emitted
            ]
            if step_rows:
                step_request_ids = tuple(row.request_id for row in step_rows)
                if work.slot_ids and work.active_mask:
                    slot_by_request = dict(zip(request_ids, work.slot_ids, strict=True))
                    step_slot_ids = tuple(
                        slot_by_request[request_id] for request_id in step_request_ids
                    )
                    step_slot_set = set(step_slot_ids)
                    step_active_mask = tuple(
                        slot in step_slot_set for slot in range(len(work.active_mask))
                    )
                    step_work = WorkItem(
                        kind=work.kind,
                        request_ids=step_request_ids,
                        row_to_request=step_request_ids,
                        slot_ids=step_slot_ids,
                        active_mask=step_active_mask,
                    )
                else:
                    step_work = WorkItem(
                        kind=work.kind,
                        request_ids=step_request_ids,
                        row_to_request=step_request_ids,
                    )
                self._mark_execution_stepped(step_request_ids)
                self._step_native_rows(step_rows, work=step_work)
            else:
                # This tick's device phase has no packed work: every row's first
                # token came from prefill, so nothing here can have advanced a
                # row's device state.
                self._execution_device_phase_empty = True
            for row in rows:
                self._execution_step_request_id = int(row.request_id)
                raise_if_generation_deadline_expired(row.request)
            self._execution_step_request_id = None

            generated: list[GeneratedToken] = []
            for request_id, row in zip(request_ids, rows, strict=True):
                if not (row.native_greedy or row.native_sampled):
                    output = row.fallback_output
                    if output is None:
                        raise RuntimeError("GGUF resident fallback output is not ready")
                    token_ids = output.generated_token_ids or ()
                    token_id = int(token_ids[-1]) if token_ids else 0
                    generated.append(
                        GeneratedToken(
                            request_id,
                            token_id,
                            finished=True,
                            stream_chunk=GenerationStreamChunk(
                                text=output.text,
                                token_logprobs=output.token_logprobs,
                                finish_details=output.finish_details,
                                telemetry=output.telemetry,
                                generated_token_ids=output.generated_token_ids,
                            ),
                        )
                    )
                    continue
                slot = row.slot
                if slot is None or not slot.generated_ids:
                    raise RuntimeError("GGUF resident model row is not prefilled")
                if not row.first_token_emitted:
                    row.first_token_emitted = True
                generated.append(
                    GeneratedToken(
                        request_id,
                        int(slot.generated_ids[-1]),
                        finished=_gguf_finished(
                            slot.generated_ids,
                            self.generator.tokenizer,
                            row.sampling_request or row.request,
                        ),
                        stream_chunk=self._native_stream_chunk(row),
                    )
                )
            return tuple(generated)

    def compact_batch(self, moves: Sequence[SlotMove]) -> None:
        move_tuple = tuple(moves)
        moved = tuple(move for move in move_tuple if move.old_slot != move.new_slot)
        if moved:
            with hip_target_arch_environment(self.generator.target_arch):
                self._flush_all_packed_owners()
                sessions: list[Any] = []
                seen_sessions: set[int] = set()
                for move in moved:
                    row = self._row(move.request_id)
                    lease = row.lease
                    if lease is None or id(lease.session) in seen_sessions:
                        continue
                    seen_sessions.add(id(lease.session))
                    sessions.append(lease.session)
                session_tuple = tuple(sessions)
                self._observe_graph_handles(session_tuple)
                graph_handles = self._graph_handles_for_sessions(session_tuple)
                invalidated = 0
                if graph_handles:
                    for session in session_tuple:
                        invalidate = getattr(session, "invalidate_device_kv_graphs", None)
                        if callable(invalidate):
                            invalidated += int(invalidate())
                if invalidated:
                    self._record_graph_invalidations(graph_handles, invalidated)
                    self._kv_graph_invalidation_count += invalidated
        # Session state is request-owned, not physical-row-owned.  Compaction
        # changes only the scheduler slot map; state/KV pointers remain attached
        # to the request session after dirty state and slot-bound graphs retire.
        for move in move_tuple:
            self._row(move.request_id)

    def reclaim(self, completed: CompletedRequest) -> None:
        request_id = int(completed.request_id)
        row = self._rows.get(request_id)
        if row is None:
            return
        with hip_target_arch_environment(self.generator.target_arch):
            adapter = self._mtp2_adapter
            if adapter is not None:
                adapter.release_request(request_id)
            if row.native_greedy or row.native_sampled:
                self._flush_row_owner(row)
                output = self._native_output(row, completed)
            else:
                output = row.fallback_output or self._empty_output(row, completed)
            self._outputs[request_id] = output
            metadata = self._execution_metadata(row)
            self._completed_metadata[request_id] = metadata
            self._recent_completed_routes.append(
                {"request_id": request_id, **copy.deepcopy(metadata)}
            )
            self._release_row_resources(row, retain_prefix_snapshots=True)
            self._rows.pop(request_id, None)

    def has_outputs(self, request_ids: Sequence[int]) -> bool:
        return all(int(request_id) in self._outputs for request_id in request_ids)

    def missing_outputs(self, request_ids: Sequence[int]) -> list[int]:
        return [int(request_id) for request_id in request_ids if int(request_id) not in self._outputs]

    def take_outputs(self, request_ids: Sequence[int]) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        for request_id in request_ids:
            rid = int(request_id)
            # The blocking output is the last reader of a cycle's recorded
            # metadata; stream events were decorated while the cycle published.
            self._cycle_token_samples.pop(rid, None)
            getattr(self, "_stream_decoders", {}).pop(rid, None)
            outputs.append(self._outputs.pop(rid))
        return outputs

    def discard(self, request_ids: Sequence[int]) -> None:
        for request_id in request_ids:
            rid = int(request_id)
            self._cycle_token_samples.pop(rid, None)
            getattr(self, "_stream_decoders", {}).pop(rid, None)
            row = self._rows.pop(rid, None)
            if row is not None:
                adapter = self._mtp2_adapter
                if adapter is not None:
                    adapter.release_request(rid)
                self._release_row_resources(row)
            self._outputs.pop(rid, None)
            self._completed_metadata.pop(rid, None)

    def finalize_batch(
        self,
        request: GenerationRequest,
        request_ids: Sequence[int],
        outputs: Sequence[GenerationOutput],
    ) -> None:
        ids = tuple(int(request_id) for request_id in request_ids)
        output_tuple = tuple(outputs)
        prompt_rows = {
            index: _encode_prompt(self.generator.tokenizer, prompt)
            for index, prompt in enumerate(request.prompts)
        }
        generated_rows = {
            index: list(output.generated_token_ids or ())
            for index, output in enumerate(output_tuple)
        }
        metadata = [self._completed_metadata.pop(request_id, {}) for request_id in ids]
        native_steps = max((int(item.get("native_decode_steps", 0)) for item in metadata), default=0)
        native_c1_steps = max(
            (int(item.get("native_c1_decode_steps", 0)) for item in metadata),
            default=0,
        )
        native_prefill = bool(metadata) and all(bool(item.get("native_compact_prefill", False)) for item in metadata)
        all_native_model = bool(metadata) and all(
            bool(item.get("native_greedy", False) or item.get("native_sampled", False))
            for item in metadata
        )
        any_native_sampled = any(
            bool(item.get("native_sampled", False)) for item in metadata
        )
        any_native_sampler = any(
            bool(item.get("native_sampler", False)) for item in metadata
        )
        serial_fallback = any(bool(item.get("serial_decode_fallback", False)) for item in metadata)
        self.generator.last_generation_outputs = output_tuple
        self.generator.last_batch_generation = _gguf_last_batch_generation(
            self.generator.tokenizer,
            request,
            _gguf_sampler_plan(
                request,
                native_gpu_available=any_native_sampler,
            ),
            prompt_rows,
            generated_rows,
            {index: list(output.token_logprobs) for index, output in enumerate(output_tuple)},
            outputs=output_tuple,
            execution_path=(
                (
                    (
                        "gguf_packed_ar_native_sampler_decode"
                        if any_native_sampler
                        else "gguf_packed_ar_host_sampler_decode"
                    )
                    if any_native_sampled
                    else "gguf_packed_ar_server_decode"
                )
                if all_native_model
                else "gguf_resident_model_loop"
            ),
            native_compact_prefill=native_prefill,
            native_decode_steps=native_steps,
            native_c1_decode_steps=native_c1_steps,
            native_caware_decode=native_steps > 0,
            serial_decode_fallback=serial_fallback,
            native_sampler_rows=any_native_sampler,
        )

    def close(self) -> None:
        if self._closed:
            return
        quiesce = getattr(getattr(self, "_shared_runner", None), "_quiesce_failed_prefill_sessions", None)
        if callable(quiesce):
            quiesce()
        self._closed = True
        error: BaseException | None = None
        with hip_target_arch_environment(self.generator.target_arch):
            try:
                self._flush_all_packed_owners()
                if self._mtp2_adapter is not None:
                    self._mtp2_adapter.close()
                for row in tuple(self._rows.values()):
                    self._release_row_resources(row)
                self._rows.clear()
                getattr(self, "_stream_decoders", {}).clear()
                self._outputs.clear()
                self._completed_metadata.clear()
                self._clear_prefix_snapshots()
                self._dms_prefix_cache = None
                if self._kv_pool is not None:
                    # The owner's packed workspace holds a private-workspace
                    # reservation in the pool, and `close()` rejects one that
                    # is still held. Releasing the idle workspace first is what
                    # frees it, so this path matches reconfigure/resize rather
                    # than skipping the release and failing the pool close.
                    self._teardown_kv_pool(release_workspace_state=True)
                self._release_available_sessions()
            except BaseException as exc:  # pragma: no cover - defensive cleanup
                error = exc
            generator_close = getattr(self.generator, "close", None)
            if callable(generator_close):
                try:
                    generator_close()
                except BaseException as exc:  # pragma: no cover - defensive cleanup
                    if error is None:
                        error = exc
        if error is not None:
            raise error

    def _reserve_sessions(self, *, max_sequence_length: int | None = None) -> None:
        if not bool(
            getattr(self.generator, "_defer_resident_session_policy_resolution", False)
        ):
            self._reserve_legacy_test_sessions(max_sequence_length=max_sequence_length)
            return
        acquired: list[_GGUFResidentSessionLease] = []
        batch_owner: Qwen35GGUFResidentSession | None = None
        try:
            batch_owner, pool_key, _reused = self.generator._acquire_shared_session(
                self._shared_runner,
                pool_name="continuous_ar_dynamic_kv",
                use_wmma_prefill=_resident_session_wmma_prefill_default(),
                use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                defer_kv_allocation=True,
                max_batch_size=self.capacity,
                max_sequence_length=max_sequence_length,
            )
            batch_owner._reset_current_slot_only = True
            acquired.append(_GGUFResidentSessionLease(batch_owner, pool_key))
            slot_view = getattr(batch_owner, "resident_slot_view", None)
            if self.capacity > 1 and not callable(slot_view):
                raise RuntimeError("GGUF resident batch owner has no slot-view ABI")
            for slot_index in range(1, self.capacity):
                assert callable(slot_view)
                acquired.append(
                    _GGUFResidentSessionLease(slot_view(slot_index), pool_key)
                )
            sessions = tuple(lease.session for lease in acquired)
            validate_layout = getattr(
                batch_owner,
                "_resident_ar_kv_layout_for_sessions",
                None,
            )
            if callable(validate_layout):
                validate_layout(sessions)
        except Exception:
            if batch_owner is not None:
                batch_owner.close()
            raise
        self._resident_batch_owner = batch_owner
        self._resident_batch_owner_pool_key = pool_key
        self._available.extend(acquired)

    def _reserve_legacy_test_sessions(self, *, max_sequence_length: int | None = None) -> None:
        acquired: list[_GGUFResidentSessionLease] = []
        try:
            for _ in range(self.capacity):
                session, pool_key, _reused = self.generator._acquire_shared_session(
                    self._shared_runner,
                    pool_name="continuous_ar_dynamic_kv",
                    use_wmma_prefill=_resident_session_wmma_prefill_default(),
                    use_gemv_decode=_GGUF_PUBLIC_USE_GEMV_DECODE,
                    defer_kv_allocation=True,
                    max_sequence_length=max_sequence_length,
                )
                acquired.append(_GGUFResidentSessionLease(session, pool_key))
        except Exception:
            for lease in reversed(acquired):
                lease.session.close()
            raise
        self._available.extend(acquired)

    def _release_available_sessions(self) -> None:
        owner = self._resident_batch_owner
        if owner is None:
            while self._available:
                lease = self._available.pop()
                self.generator._release_shared_session(lease.pool_key, lease.session)
            return
        self._available.clear()
        self._resident_batch_owner = None
        self._resident_batch_owner_pool_key = None
        owner.close()

    def _release_row_resources(
        self,
        row: _GGUFResidentLoopRow,
        *,
        retain_prefix_snapshots: bool = False,
    ) -> None:
        prefix_cache = getattr(self, "_prefix_cache", None)
        # A row cancelled or reclaimed mid-prefill owns suspended-state buffers
        # (P6b); they must not outlive the row. release() is idempotent.
        suspended = row.resumable_prefill
        if suspended is not None and suspended is not _RESUMABLE_PREFILL_DONE:
            scratch = getattr(suspended, "scratch", None)
            if scratch is not None:
                scratch.release()
                suspended.scratch = None
        row.resumable_prefill = None
        if retain_prefix_snapshots:
            self._promote_prefix_snapshots(row)
        else:
            self._drop_prefix_snapshots_for_row(row.request_id)
        if prefix_cache is not None:
            prefix_cache.cancel(row.request_id)
        lease = row.lease
        if lease is None:
            if row.kv_allocation is not None:
                raise RuntimeError("GGUF row retained KV without a session lease")
            return
        session = lease.session
        self._remember_dms_store(session)
        self._close_c1_decode_graph(row)
        self._retire_request_session(row)

    def _close_request_session(self, row: _GGUFResidentLoopRow) -> None:
        """Retire request-private storage; reset cannot restore compact state."""

        lease = row.lease
        if lease is None:
            return
        if row.kv_allocation is not None:
            raise RuntimeError("request-private session cannot own a dense pool allocation")
        lease.session.close()
        if self._resident_batch_owner is lease.session:
            self._resident_batch_owner = None
            self._resident_batch_owner_pool_key = None
        row.lease = None

    def _retire_request_session(self, row: _GGUFResidentLoopRow) -> None:
        """Return a reusable dense lease or close a request-private DMS owner."""

        session = row.lease.session
        if getattr(getattr(self, "generator", None), "dms_metadata_path", None) is not None:
            # Dense prefill planes were freed by compaction. A reset cannot
            # recreate those planes or erase the compact allocator's history.
            self._close_request_session(row)
            return
        graph_handles = tuple(
            handle
            for handle in self._graph_handles_for_sessions((session,))
            if not bool(getattr(handle, "closed", False))
        )
        self._observe_graph_handles((session,))
        invalidate = getattr(session, "invalidate_device_kv_graphs", None)
        if callable(invalidate):
            invalidated = int(invalidate())
            self._record_graph_invalidations(graph_handles, invalidated)
            self._kv_graph_invalidation_count += invalidated
        # Retain the owner-shared packed workspace across reclaim. The slab is
        # union-geometry and shared by all resident views; freeing it here
        # forces a same-size hot-path reallocation on the next packed step
        # (canonical C2-6 packet: 246 releases / 242.39 GiB cumulative churn),
        # violating the CONCURRENCY2 workspace-reuse / no-hot-path-allocation
        # invariants. Release remains a close-path operation via
        # session.close() / release_idle_packed_workspace().
        reset = getattr(session, "reset", None)
        if callable(reset):
            reset()
        if row.kv_allocation is not None:
            pool = self._kv_pool
            if pool is None:
                raise RuntimeError("GGUF row has dynamic KV but the pool is unavailable")
            detached = session.unbind_device_kv_allocation()
            if detached is not row.kv_allocation:
                raise RuntimeError("GGUF session detached a different KV allocation")
            released = pool.release(row.request_id, now_seconds=time.monotonic())
            if released is not row.kv_allocation:
                raise RuntimeError("GGUF pool released a different request allocation")
            row.kv_allocation = None
        self._available.append(row.lease)
        row.lease = None
        self._sample_kv_hip_memory()

    def _current_hip_used_bytes(self) -> int:
        runtime = getattr(self._shared_runner, "runtime", None)
        if runtime is None:
            return 0
        try:
            free_bytes, total_bytes = runtime.mem_get_info()
        except Exception:
            return 0
        return max(0, int(total_bytes) - int(free_bytes))

    def _sample_kv_hip_memory(self) -> None:
        self._kv_hip_used_peak_sampled_bytes = max(
            int(self._kv_hip_used_peak_sampled_bytes),
            self._current_hip_used_bytes(),
        )

    @property
    def _session(self) -> Any | None:
        """Representative resident session, for server reporting lookups.

        The server resolves resident sessions through the generator
        (``api._resident_session_for_engine``) to report the effective context,
        the KVCache summary, and /ready memory samples. The batch owner is the
        canonical session: every slot view shares its declared context.
        """

        owner = self._resident_batch_owner
        if owner is not None:
            return owner
        if self._available:
            return self._available[0].session
        for row in self._rows.values():
            session = getattr(getattr(row, "lease", None), "session", None)
            if session is not None:
                return session
        return None

    def _prioritize_native_row_leases(self) -> None:
        if getattr(self, "_resident_batch_owner", None) is not None and getattr(
            self.generator, "native_batch_decode", False
        ):
            self._available.sort(
                key=lambda lease: int(getattr(lease.session, "_resident_slot_index", 0)),
                reverse=True,
            )

    def _acquire_lease(self) -> _GGUFResidentSessionLease:
        if not self._available:
            raise RuntimeError("GGUF resident model runner has no free session")
        Qwen35GGUFResidentModelRunner._prioritize_native_row_leases(self)
        return self._available.pop()

    def _packed_execution_owner(
        self,
        fallback: Qwen35GGUFResidentSession,
    ) -> Qwen35GGUFResidentSession:
        return getattr(self, "_resident_batch_owner", None) or fallback

    def _row(self, request_id: int) -> _GGUFResidentLoopRow:
        rid = int(request_id)
        if rid not in self._rows:
            raise KeyError(f"request_id {rid} is not registered with the GGUF resident runner")
        return self._rows[rid]

    def prefill_activation_ready(self, request_id: int) -> bool:
        """Whether this row's next prefill chunk may run now.

        A speculative row whose prompt has not started prefill needs the MTP
        prompt-activation claim before its first chunk, because the sink
        captures hidden states from prompt position zero. While another row
        holds that claim (a chunked prefill holds it across ticks), running
        this row's first chunk would permanently forfeit its draft provider.
        The scheduler defers the row instead, so a concurrent arrival keeps its
        MTP eligibility at the cost of a bounded prefill start delay.
        """

        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return True
        probe = getattr(adapter, "prompt_activation_available", None)
        if not callable(probe) or bool(probe()):
            return True
        row = self._row(int(request_id))
        if row.prefill_tokens_seen > 0 or row.mtp2_candidate_budget <= 0:
            return True
        # A prefix-reused row that has no usable checkpoint never primes a
        # provider (K0), so it can start whenever the scheduler picks it. One
        # that does prime streams its suffix like any other row and needs the
        # claim for the same reason: its first chunk would otherwise forfeit a
        # provider that is about to be restored.
        if not row.prefix_reused_tokens:
            return False
        return int(row.request_id) not in self._restorable_prefix_rows((row,))

    def prefill_needs_activation(self, request_id: int) -> bool:
        """Whether prefill must reserve an exclusive activation position.

        GGUF prompt sinks own independent request slots, so multiple first
        chunks may share an item; provider admission owns their slot capacity.
        """

        return False

    def _restorable_prefix_rows(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
    ) -> set[int]:
        """Request ids whose reused prefix has a usable checkpoint.

        Empty when no adapter is resolved, so a row that cannot be restored
        keeps the pre-checkpoint behavior of never priming a provider.
        """

        if not hasattr(self, "_mtp2_adapter"):
            # A runner double that never initialized adapter state has none.
            return set()
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return set()
        probe = getattr(adapter, "restorable_prefix_rows", None)
        if not callable(probe):
            return set()
        return set(probe(rows))

    def _begin_mtp2_prompt_streaming(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
    ) -> tuple[Any | None, ...]:
        resolver = getattr(self, "_resolved_mtp2_adapter", None)
        adapter = resolver() if callable(resolver) else None
        restorable: set[int] = set()
        # A runner double without adapter state has no restorable rows.
        probe = getattr(self, "_restorable_prefix_rows", None)
        if adapter is not None and callable(probe):
            restorable = set(probe(rows))
        selected = tuple(
            row
            for row in rows
            if row.mtp2_candidate_budget > 0
            and (
                not row.prefix_reused_tokens
                or int(row.request_id) in restorable
            )
        )
        # A reused prefix is never prefilled, so the prompt hidden rows a draft
        # provider is primed from cannot exist for such a row, and it is filtered
        # out above before any adapter gate sees it. Record that refusal here --
        # the adapter's own reuse gate is never reached for these rows -- because
        # a row refused without a reason is indistinguishable from a row whose
        # provider was merely still priming, and both used to publish only the
        # planner's ``no_provider``.
        for row in rows:
            if (
                row.mtp2_candidate_budget > 0
                and int(row.prefix_reused_tokens) > 0
                and int(row.request_id) not in restorable
                and row.mtp2_prompt_fallback_reason is None
            ):
                row.mtp2_prompt_fallback_reason = "prefix_reuse_k0"
        if not selected:
            return (None,) * len(tuple(rows))
        if adapter is None:
            return (None,) * len(tuple(rows))
        checkpoints = {
            int(row.request_id): (
                lambda row=row: raise_if_generation_deadline_expired(row.request)
            )
            for row in selected
        }
        sinks = adapter.begin_prompt_streaming(
            tuple(row.request_id for row in selected),
            checkpoints=checkpoints,
        )
        if sinks is None:
            return (None,) * len(tuple(rows))
        by_id = {
            int(row.request_id): sink
            for row, sink in zip(selected, sinks, strict=True)
        }
        return tuple(by_id.get(int(row.request_id)) for row in rows)

    def _finish_mtp2_prompt_streaming(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        sinks: Sequence[Any | None],
        *,
        success: bool,
        stream: int = 0,
    ) -> None:
        ids = tuple(
            int(row.request_id)
            for row, sink in zip(rows, sinks, strict=True)
            if sink is not None
        )
        if not ids:
            return
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            raise RuntimeError("GGUF MTP2 streaming prompt adapter disappeared")
        adapter.finish_prompt_streaming(ids, success=bool(success), stream=int(stream))

    @property
    def supports_cooperative_prefill_deadlines(self) -> bool:
        # DMS executes one owned row at a time and attributes partial mutations
        # before entering the backend. Dense shared physical batches must keep
        # relying on scheduler cancellation rather than per-row exceptions.
        return bool(getattr(self.generator, "dms_metadata_path", None))

    @contextmanager
    def _prefill_request_control(self, row):
        raise_if_generation_stop_requested(row.request)
        row.lease = row.lease or self._acquire_lease()
        session = row.lease.session
        previous_control = getattr(session, "prefill_control", None)
        session.prefill_control = partial(raise_if_generation_stop_requested, row.request)
        try:
            yield
        finally:
            session.prefill_control = previous_control

    def _prefill_dms_row(self, row: _GGUFResidentLoopRow) -> None:
        with self._prefill_request_control(row):
            self._prefill_dms_row_controlled(row)

    def _prefill_dms_row_controlled(self, row: _GGUFResidentLoopRow) -> None:
        raise_if_generation_deadline_expired(row.request)
        row.lease = row.lease or self._acquire_lease()
        session = row.lease.session
        # ``register_batch`` already clamped the row's max_tokens to the store.
        session.dms_max_new_tokens = max(1, int(row.request.max_tokens)) + max(1, row.mtp2_candidate_budget) + 1
        if row.native_sampled:
            self._prepare_sampled_prefill(row)
        start = time.perf_counter()
        cache_enabled = self._prefix_cache_mode != "off"
        cache_eligible = cache_enabled
        row.prefix_eligible = cache_eligible
        row.prefix_lookup = cache_eligible
        self._dms_cache_sequence = getattr(self, "_dms_cache_sequence", 0) + 1
        session._dms_cache_identity = self._dms_cache_sequence
        cache = getattr(self, "_dms_prefix_cache", None)
        if cache is None:
            from hipengine.runtime.dms_prefix import DMSPrefixCache
            cache = self._dms_prefix_cache = DMSPrefixCache(
                _gguf_prefix_retained_state_bytes_limit(dms=True), _PREFIX_RETAINED_SNAPSHOTS_WIDE
            )
        snapshot = cache.lookup(session, row.prompt_ids, bool(row.native_sampled)) if cache_eligible else None
        hit = cache_eligible and snapshot is not None and snapshot.matches(
            session, row.prompt_ids, bool(row.native_sampled)
        )
        partial = (cache_eligible and snapshot is not None and not hit
                   and snapshot.compatible(session) and snapshot.cold is not None
                   and snapshot.cold.reused_tokens(row.prompt_ids) > 0)
        session._dms_prefill_reuse = snapshot if hit or partial else None
        if hit or partial:
            row.prefix_matched_tokens = row.prefix_reused_tokens = len(snapshot.tokens)
        prime_from_cached_hidden = False
        if (hit or partial) and row.mtp2_candidate_budget > 0:
            adapter = self._resolved_mtp2_adapter()
            prime_from_cached_hidden = row.request_id not in adapter.restorable_prefix_rows((row,))
            if prime_from_cached_hidden:
                # An AR cache source has target state but no NextN checkpoint.
                # Prime the draft from owned trunk rows, not a second target prefill.
                row.prefix_reused_tokens = 0
        sinks = self._begin_mtp2_prompt_streaming((row,))
        if hit or partial:
            row.prefix_reused_tokens = len(snapshot.tokens)
        sink = sinks[0]
        if sink is not None and cache_eligible:
            from hipengine.runtime.dms_prefill_cache import cache_boundary_points
            session._dms_cache_capture_tokens = tuple(row.prompt_ids)
            session._dms_cache_byte_budget = cache.max_bytes
            sink.capture_boundaries = (*cache_boundary_points(session), len(row.prompt_ids))
        if row.mtp2_candidate_budget > 0 and sink is None:
            raise NotImplementedError("DMS MTP requires the native NextN prompt streaming provider")
        row.prefix_fallback_reason = (
            None if hit or partial else "cache_off" if not cache_enabled else
            "dms_prefix_miss"
        )
        captured = None
        try:
            if prime_from_cached_hidden:
                from hipengine.runtime.dms_prefill_cache import prime_cached_hidden
                prime_cached_hidden(session, snapshot, sink, row.request_id)
            if hit:
                from hipengine.runtime.dms_prefix import restore_prompt
                result = restore_prompt(session, snapshot)
                row.prefix_matched_tokens = row.prefix_reused_tokens = len(row.prompt_ids)
                row.prefix_snapshot_hit = True
                row.prefix_source_kind = "dms_owned_prompt"
                row.prefix_state_clone_bytes = snapshot.nbytes
            else:
                session._dms_cache_capture_tokens = tuple(row.prompt_ids) if cache_eligible else None
                session._dms_cache_byte_budget = cache.max_bytes
                session._dms_prefill_reuse = snapshot if partial else None
                if partial:
                    row.prefix_matched_tokens = row.prefix_reused_tokens = len(snapshot.tokens)
                    row.prefix_snapshot_hit = True
                    row.prefix_source_kind = "dms_cold_prefill"
                    row.prefix_state_clone_bytes = snapshot.nbytes
                result = session.prefill(
                    row.prompt_ids, use_bulk=True, bulk_attention_mode="bulk",
                    return_logits=bool(row.native_sampled),
                    **({"target_hidden_chunk_sink": sink,
                        "target_hidden_request_id": row.request_id} if sink is not None else {}),
                )
                session._check_prefill_control()
                if cache_eligible:
                    from hipengine.runtime.dms_prefix import capture_prompt
                    captured = capture_prompt(
                        session, row.prompt_ids, result, sampled=bool(row.native_sampled)
                    )
            session._check_prefill_control()
        except BaseException:
            self._finish_mtp2_prompt_streaming((row,), sinks, success=False)
            raise
        self._finish_mtp2_prompt_streaming((row,), sinks, success=True)
        if captured is not None:
            evicted = cache.put(captured)
            adapter = getattr(self, "_mtp2_adapter", None)
            if adapter is not None:
                for old in evicted:
                    boundaries = (*(() if old.cold is None else old.cold.boundaries), len(old.tokens))
                    for end in boundaries:
                        prefix = old.tokens[:end]
                        still_owned = any(
                            prefix == kept.tokens[:end] and
                            (end == len(kept.tokens) or end in kept.cold.boundaries)
                            for kept in cache.entries.values()
                        )
                        if not still_owned:
                            adapter.discard_prefix_checkpoint(prefix)
        row.prefill_ms += _timing_ms_since(start)
        if getattr(getattr(self, "_mtp2_adapter", None),
                   "_prefix_checkpoint_store_instance", None) is not None:
            self._trim_prefix_snapshots()
        row.prefill_chunk_count += int(not hit)
        if row.native_sampled:
            sample = (
                session.sample_native_from_last_logits(row.sampling_request, row.sampling_state)
                if row.native_sampler else None
            )
            self._finish_sampled_prefill(row, result, native_compact_prefill=False, native_sample=sample)
        else:
            self._finish_native_prefill(row, result, native_compact_prefill=False)
        raise_if_generation_deadline_expired(row.request)

    def _prefill_native_row(self, row: _GGUFResidentLoopRow) -> None:
        if row.slot is not None:
            return
        lease = row.lease or self._acquire_lease()
        row.lease = lease
        if self._int8_boundary_split_boundary(row) > 0:
            # A prefix-eligible compact-INT8 miss is prefilled as aligned prefix
            # plus tail so its deepest boundary is captured as real state; the
            # plain full-prompt call below would advance straight past it.
            self._prefill_int8_boundary_split(row)
            return
        start = time.perf_counter()
        native_compact_prefill = False
        # Direct no-mirror INT8 uses one block-table-aware single-row prefill
        # route at every physical base. Keeping base-zero c1 on scalar bulk
        # prefill keeps the c1 control on the layer-outer executor (the
        # historical "different GDN state-capture arithmetic" divergence was
        # withdrawn 2026-09-10; the entries agree exactly with per-layer
        # oracles, but mixing executors across bases still compares two
        # schedules at c>N).
        packed_owner = self._packed_execution_owner(lease.session)
        if (
            getattr(self, "_resident_batch_owner", None) is None
            and not _gguf_single_row_block_table_prefill_required(lease.session)
            and row.mtp2_candidate_budget <= 0
        ):
            result = lease.session.prefill(row.prompt_ids, return_logits=False)
        else:
            prefill_batch = getattr(
                packed_owner,
                "prefill_batch_native",
                None,
            )
            if not callable(prefill_batch):
                raise RuntimeError(
                    "GGUF KV route requires block-table-aware single-row prefill"
                )
            streaming_sinks = self._begin_mtp2_prompt_streaming((row,))
            streaming = streaming_sinks[0] is not None
            mtp2_adapter = (
                self._resolved_mtp2_adapter()
                if row.mtp2_candidate_budget > 0
                else None
            )
            streaming_kwargs = (
                {
                    "target_hidden_chunk_sinks": streaming_sinks,
                    "target_hidden_request_ids": (row.request_id,),
                    "target_hidden_chunk_starts": (0,),
                }
                if streaming
                else {}
            )
            packed_prefill_declined = False
            try:
                results = prefill_batch(
                    [row.prompt_ids],
                    sessions=[lease.session],
                    full_prompt_lengths=[len(row.prompt_ids)],
                    return_logits=False,
                    return_hidden_seeds=bool(
                        row.mtp2_candidate_budget > 0
                        and (
                            not streaming
                            or bool(
                                getattr(
                                    mtp2_adapter,
                                    "requires_prefill_hidden_seeds",
                                    False,
                                )
                            )
                        )
                    ),
                    **streaming_kwargs,
                )
            except NotImplementedError:
                # A packed-route refusal is a shape limit, not a request
                # failure. The row may already own committed prompt chunks (a
                # declined incremental prefill resets the session and replays
                # the whole prompt here), so ending the response with an
                # unsupported_parameter error is both late and wrong: finish
                # the prompt on the registered strict per-session route and
                # keep decoding autoregressively. Sessions whose KV layout only
                # the block-table-aware route can represent still fail closed.
                self._finish_mtp2_prompt_streaming(
                    (row,),
                    streaming_sinks,
                    success=False,
                )
                if _gguf_single_row_block_table_prefill_required(lease.session):
                    raise
                row.mtp2_candidate_budget = 0
                row.mtp2_prompt_fallback_reason = "packed_prefill_unsupported_k0"
                self._fallback_reasons["packed_prefill_unsupported_k0"] += 1
                row.prefill_ms = 0.0
                row.prefill_chunk_count = 0
                result = lease.session.prefill(row.prompt_ids, return_logits=False)
                results = [result]
                packed_prefill_declined = True
            except Exception:
                self._finish_mtp2_prompt_streaming(
                    (row,),
                    streaming_sinks,
                    success=False,
                )
                raise
            self._finish_mtp2_prompt_streaming(
                (row,),
                streaming_sinks,
                success=True,
            )
            result_list = [] if results is None else list(results)
            if len(result_list) != 1:
                raise RuntimeError(
                    "shifted dynamic GGUF prefill did not return exactly one result"
                )
            result = result_list[0]
            native_compact_prefill = not packed_prefill_declined
        self._route_counts["native_full_prefill_rows"] += 1
        row.prefill_ms += _timing_ms_since(start)
        row.prefill_chunk_count += 1
        self._refresh_prefix_cache(row)
        self._finish_native_prefill(
            row,
            result,
            native_compact_prefill=native_compact_prefill,
        )

    def _prepare_sampled_prefill(
        self,
        row: _GGUFResidentLoopRow,
    ) -> tuple[GenerationRequest, RowSamplingState]:
        if row.sampling_request is None and row.sampling_state is None:
            sampling_request = _request_with_tokenizer_eos(
                row.request,
                self.generator.tokenizer,
            )
            sampling_state = _gguf_row_sampling_state(
                sampling_request,
                list(row.prompt_ids),
                row_index=row.row_index,
            )
            row.sampling_request = sampling_request
            row.sampler_plan = _gguf_sampler_plan(
                sampling_request,
                native_gpu_available=_native_gpu_sampler_requested(),
            )
            row.native_sampler = _gguf_native_sampler_plan_enabled(
                sampling_request,
                row.sampler_plan,
            )
            row.sampling_state = sampling_state
            return sampling_request, sampling_state
        if row.sampling_request is None or row.sampling_state is None:
            raise RuntimeError("GGUF sampled prefill has partial sampling state")
        return row.sampling_request, row.sampling_state

    def _finish_sampled_prefill(
        self,
        row: _GGUFResidentLoopRow,
        result: Any,
        *,
        native_compact_prefill: bool,
        native_sample: Any | None = None,
    ) -> None:
        if row.slot is not None:
            raise RuntimeError("GGUF sampled row was prefilled more than once")
        lease = row.lease
        if lease is None:
            raise RuntimeError("GGUF sampled prefill finished without a session lease")
        if getattr(lease.session, "prefill_control", None) is not None:
            lease.session._check_prefill_control()
        sampling_request, sampling_state = self._prepare_sampled_prefill(row)
        if native_sample is None:
            if row.native_sampler:
                raise RuntimeError("native GGUF prefill did not return a native sample")
            sample = _select_from_gguf_logits(
                result,
                sampling_request,
                sampling_state,
                self.generator.tokenizer,
            )
            full_vocab_logits_d2h, logits_d2h_bytes = _gguf_logits_d2h_metadata(
                result
            )
        else:
            if not row.native_sampler:
                raise RuntimeError("host GGUF prefill received a native sample")
            sample = native_sample
            full_vocab_logits_d2h, logits_d2h_bytes = False, 0
        token = int(sample.token_id)
        _gguf_queue_json_object_close_if_needed(
            sampling_state,
            self.generator.tokenizer,
            _gguf_token_text(self.generator.tokenizer, sample),
            remaining_tokens=max(0, int(sampling_request.max_tokens) - 1),
        )
        self._route_counts["native_sampled_prefill_rows"] += 1
        plan = row.sampler_plan
        if plan is None:
            raise RuntimeError("GGUF sampled prefill has no sampler plan")
        if row.native_sampler:
            self._route_counts["native_sampler_requests"] += 1
        else:
            self._route_counts["host_sampler_requests"] += 1
            self._fallback_reasons[
                str(plan.fallback_reason or plan.mode.value)
            ] += 1
        row.samples.append(sample)
        row.full_vocab_logits_d2h = full_vocab_logits_d2h
        row.logits_d2h_bytes = logits_d2h_bytes
        self._refresh_prefix_cache(row)
        row.slot = _GGUFARServingSlot(
            request_id=row.request_id,
            prompt_ids=list(row.prompt_ids),
            session=lease.session,
            prev_token=token,
            seq_position=int(lease.session.position),
            generated_ids=[token],
            timing={
                "tokenize_ms": float(row.tokenize_ms),
                "prompt_encode_ms": float(row.prompt_encode_ms),
                "render_ms": float(row.render_ms),
                "admission_prepare_ms": float(row.admission_prepare_ms),
                "prefill_ms": float(row.prefill_ms),
                "prefill_chunk_count": float(row.prefill_chunk_count),
                "request_total_ms": _timing_ms_since(row.submitted_at),
            },
            session_pool_key=lease.pool_key,
            done=(
                int(sampling_request.max_tokens) <= 1
                or _gguf_finished(
                    (token,),
                    self.generator.tokenizer,
                    sampling_request,
                )
            ),
            native_compact_prefill=bool(native_compact_prefill),
        )
        self._observe_mtp2_prefill(row, result)

    def _prefill_sampled_row(self, row: _GGUFResidentLoopRow) -> None:
        if row.slot is not None:
            return
        lease = row.lease or self._acquire_lease()
        row.lease = lease
        sampling_request, sampling_state = self._prepare_sampled_prefill(row)
        start = time.perf_counter()
        native_compact_prefill = False
        packed_owner = self._packed_execution_owner(lease.session)
        # A sampled row needs the prompt's first-token logits for its host
        # sampler, and a packed prefill refuses to return logits and host hidden
        # rows together, so a row that owes a draft provider takes the streamed
        # target-hidden sink the greedy path uses: the sink carries the rows and
        # the call still returns logits. Without a sink the row keeps the shipped
        # scalar prefill and decodes without a provider.
        streaming_sinks = (
            self._begin_mtp2_prompt_streaming((row,))
            if row.mtp2_candidate_budget > 0
            else (None,)
        )
        streaming = streaming_sinks[0] is not None
        if (
            getattr(self, "_resident_batch_owner", None) is None
            and not _gguf_single_row_block_table_prefill_required(lease.session)
            and not streaming
        ):
            result = lease.session.prefill(
                row.prompt_ids,
                return_logits=not row.native_sampler,
            )
        else:
            prefill_batch = getattr(
                packed_owner,
                "prefill_batch_native",
                None,
            )
            if not callable(prefill_batch):
                raise RuntimeError(
                    "sampled GGUF KV requires block-table-aware single-row prefill"
                )
            native_logits_kwargs = (
                {"require_logits": True} if row.native_sampler else {}
            )
            def streaming_kwargs(at: int, last: bool) -> dict[str, Any]:
                if not streaming:
                    return {}
                return {
                    "target_hidden_chunk_sinks": streaming_sinks,
                    "target_hidden_request_ids": (row.request_id,),
                    "target_hidden_chunk_starts": (at,),
                    "finish_target_hidden_sinks": last,
                }

            *leading, final_segment = _gguf_whole_prompt_segments(
                lease.session, tuple(row.prompt_ids)
            )
            try:
                at = 0
                for segment in leading:
                    prefill_batch(
                        [segment],
                        sessions=[lease.session],
                        full_prompt_lengths=[len(row.prompt_ids)],
                        return_logits=False,
                        return_hidden_seeds=False,
                        sample_output=False,
                        **streaming_kwargs(at, False),
                    )
                    at += len(segment)
                results = prefill_batch(
                    [final_segment],
                    sessions=[lease.session],
                    full_prompt_lengths=[len(row.prompt_ids)],
                    return_logits=not row.native_sampler,
                    return_hidden_seeds=False,
                    **streaming_kwargs(at, True),
                    **native_logits_kwargs,
                )
            except Exception:
                self._finish_mtp2_prompt_streaming(
                    (row,),
                    streaming_sinks,
                    success=False,
                )
                raise
            self._finish_mtp2_prompt_streaming(
                (row,),
                streaming_sinks,
                success=True,
            )
            result_list = [] if results is None else list(results)
            if len(result_list) != 1:
                raise RuntimeError(
                    "shifted sampled GGUF prefill did not return exactly one result"
                )
            result = result_list[0]
            native_compact_prefill = True
        row.prefill_ms += _timing_ms_since(start)
        row.prefill_chunk_count += 1
        native_sample = None
        if row.native_sampler:
            if native_compact_prefill:
                # Packed prefill leaves logits on its execution owner, while
                # the selected token still belongs to the request's slot.
                sample_native = getattr(
                    packed_owner,
                    "sample_native_from_packed_logits",
                    None,
                )
                if not callable(sample_native):
                    raise RuntimeError(
                        "GGUF packed prefill has no native sampler integration"
                    )
                native_sample = sample_native(
                    0,
                    sampling_request,
                    sampling_state,
                    output_session=lease.session,
                )
            else:
                sample_native = getattr(
                    lease.session,
                    "sample_native_from_last_logits",
                    None,
                )
                if not callable(sample_native):
                    raise RuntimeError(
                        "GGUF session has no native sampler integration"
                    )
                native_sample = sample_native(sampling_request, sampling_state)
        if native_sample is not None:
            self._route_counts["native_sampler_row_launches"] += 1
        self._finish_sampled_prefill(
            row,
            result,
            native_compact_prefill=native_compact_prefill,
            native_sample=native_sample,
        )

    def _prefill_processed_argmax_chunk(
        self,
        row: _GGUFResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        final_chunk: bool,
    ) -> None:
        if row.slot is not None:
            raise RuntimeError("GGUF processed-argmax row was prefilled more than once")
        if not chunk:
            raise RuntimeError("GGUF processed-argmax prefill chunk must be non-empty")
        sampling_request, _ = self._prepare_sampled_prefill(row)
        plan = row.sampler_plan
        if plan is None or plan.mode is not SamplingMode.PROCESSED_ARGMAX:
            raise RuntimeError(
                "GGUF prefix reuse only supports deterministic processed-argmax sampling"
            )
        lease = row.lease or self._acquire_lease()
        row.lease = lease
        session = lease.session
        result = None
        native_compact_prefill = False
        final_prefix_boundary = (len(row.prompt_ids) // 256) * 256

        # Processed argmax needs host logits, but its draft provider still
        # needs every newly computed prompt hidden row. Stream both cache
        # misses and restored suffixes through the packed prefill sink, just
        # as the native route does, without dropping the request's processors.
        sinks = (
            self._begin_mtp2_prompt_streaming((row,))
            if row.mtp2_candidate_budget > 0 else (None,)
        )
        if sinks[0] is not None:
            prefill_batch = getattr(
                self._packed_execution_owner(session), "prefill_batch_native", None
            )
            start = time.perf_counter()
            session_abs_start = int(session.position)
            chunk_start = session_abs_start - int(row.prefix_reused_tokens)
            snapshot_target = None
            # Always cut at the boundary, even when the kernel could capture it
            # inside one wide chunk: a later hit prefills only the tail, and the
            # same tail call here keeps a miss and a hit on the same logits.
            segments = tuple(
                piece
                for part in _gguf_prefix_suffix_segments(
                    session_abs_start, len(row.prompt_ids), chunk
                )
                for piece in _gguf_whole_prompt_segments(session, part)
            )
            try:
                if not callable(prefill_batch):
                    raise RuntimeError("MTP processed prefill requires packed hidden sinks")
                for index, segment in enumerate(segments):
                    want_output = bool(final_chunk and index == len(segments) - 1)
                    snapshot_target, snapshot_boundary = (
                        self._begin_in_kernel_prefix_snapshot(
                            row, chunk_abs_start=int(session.position), chunk=segment
                        )
                    )
                    results = prefill_batch(
                        [segment], sessions=[session],
                        full_prompt_lengths=[len(row.prompt_ids)],
                        return_logits=want_output, return_hidden_seeds=False,
                        sample_output=want_output,
                        target_hidden_chunk_sinks=sinks,
                        target_hidden_request_ids=(row.request_id,),
                        target_hidden_chunk_starts=(chunk_start,),
                        finish_target_hidden_sinks=False,
                    )
                    chunk_start += len(segment)
                    if snapshot_target is not None:
                        snapshot = session.finish_prefix_state_snapshot_in_kernel()
                        snapshot_target = None
                        self._register_in_kernel_prefix_snapshot(
                            row, boundary=snapshot_boundary, snapshot=snapshot
                        )
                    else:
                        self._refresh_prefix_cache_at_prompt_boundary(row, lease)
                    if want_output:
                        result_list = [] if results is None else list(results)
                        if len(result_list) != 1 or getattr(result_list[0], "logits", None) is None:
                            raise RuntimeError("MTP processed prefill returned no logits")
                        result = result_list[0]
                if final_chunk:
                    self._finish_mtp2_prompt_streaming((row,), sinks, success=True)
            except BaseException:
                if snapshot_target is not None:
                    abort = getattr(
                        session, "abort_prefix_state_snapshot_in_kernel", None
                    )
                    if callable(abort):
                        try:
                            abort()
                        except BaseException:
                            pass
                self._finish_mtp2_prompt_streaming((row,), sinks, success=False)
                raise
            row.prefill_ms += _timing_ms_since(start)
            row.prefill_chunk_count += len(segments)
            self._route_counts["processed_argmax_mtp_streamed_prefill_chunks"] += len(segments)
            if row.prefix_reused_tokens:
                self._prefix_phase_add("suffix_prefill", start)
            self._refresh_prefix_cache_at_prompt_boundary(row, lease)
            if final_chunk:
                self._finish_sampled_prefill(row, result, native_compact_prefill=True)
            return

        if row.prefix_reused_tokens:
            # A reused prefix is never prefilled, so this row's prompt activation
            # cannot produce the full-prompt hidden rows a provider needs. Run
            # the same admission the miss path runs, for its recorded reason:
            # it refuses a reused-prefix row (``prefix_reuse_k0``, or whichever
            # gate fires first) and would otherwise leave the row with no
            # published reason at all, so the served response reported the
            # planner's ``no_provider`` beside a ``not_k0`` route claim and no
            # reader could tell the row was refused at admission.
            self._begin_mtp2_prompt_streaming((row,))
            start = time.perf_counter()
            prefill_batch = (
                getattr(
                    self._packed_execution_owner(session),
                    "prefill_batch_native",
                    None,
                )
                if _gguf_prefix_batched_suffix_chunk_eligible(chunk)
                else None
            )
            if callable(prefill_batch):
                session_abs_start = int(getattr(session, "position", 0))
                snapshot_target, snapshot_boundary = self._begin_in_kernel_prefix_snapshot(
                    row, chunk_abs_start=session_abs_start, chunk=chunk
                )
                segments = (
                    (chunk,)
                    if snapshot_target is not None
                    else _gguf_prefix_suffix_segments(
                        session_abs_start,
                        len(row.prompt_ids),
                        chunk,
                    )
                )
                native_compact_prefill = True
                try:
                    for segment_index, segment in enumerate(segments):
                        last_segment = segment_index == len(segments) - 1
                        want_output = bool(final_chunk and last_segment)
                        results = prefill_batch(
                            [segment],
                            sessions=[session],
                            full_prompt_lengths=[len(row.prompt_ids)],
                            return_logits=want_output,
                            return_hidden_seeds=False,
                            sample_output=want_output,
                        )
                        if not last_segment:
                            # The segment ended exactly on the deepest prompt-
                            # aligned boundary; capture it before continuing.
                            self._refresh_prefix_cache(row)
                        elif final_chunk:
                            result_list = [] if results is None else list(results)
                            if len(result_list) != 1 or result_list[0] is None:
                                raise RuntimeError(
                                    "GGUF batched reused-suffix prefill returned no result"
                                )
                            result = result_list[0]
                    if snapshot_target is not None:
                        snapshot = session.finish_prefix_state_snapshot_in_kernel()
                        self._register_in_kernel_prefix_snapshot(
                            row, boundary=snapshot_boundary, snapshot=snapshot
                        )
                except BaseException:
                    if snapshot_target is not None:
                        abort = getattr(
                            session, "abort_prefix_state_snapshot_in_kernel", None
                        )
                        if callable(abort):
                            try:
                                abort()
                            except BaseException:
                                pass
                    raise
                self._route_counts["prefix_batched_suffix_prefill_chunks"] += 1
                self._route_counts["prefix_batched_suffix_prefill_tokens"] += len(chunk)
                self._route_counts["processed_argmax_prefix_batched_suffix_chunks"] += 1
                self._route_counts["processed_argmax_prefix_batched_suffix_tokens"] += len(chunk)
                row.prefill_ms += _timing_ms_since(start)
                self._prefix_phase_add("suffix_prefill", start)
                row.prefill_chunk_count += 1
                self._refresh_prefix_cache_at_prompt_boundary(row, lease)
            else:
                for index, token_id in enumerate(chunk):
                    result = session.step(
                        int(token_id),
                        return_logits=bool(final_chunk and index == len(chunk) - 1),
                    )
                    if int(session.position) == final_prefix_boundary:
                        self._refresh_prefix_cache(row)
                self._route_counts["prefix_c1_suffix_prefill_chunks"] += 1
                self._route_counts["prefix_c1_suffix_prefill_tokens"] += len(chunk)
                self._route_counts["processed_argmax_prefix_c1_suffix_chunks"] += 1
                self._route_counts["processed_argmax_prefix_c1_suffix_tokens"] += len(chunk)
                self._fallback_reasons["prefix_batched_suffix_unavailable"] += 1
                row.prefill_ms += _timing_ms_since(start)
                self._prefix_phase_add("suffix_prefill", start)
                row.prefill_chunk_count += 1
        else:
            if not final_chunk or chunk != row.prompt_ids:
                raise RuntimeError(
                    "processed-argmax private radix prefill requires the complete prompt"
                )
            aligned_prompt = chunk[:final_prefix_boundary]
            tail = chunk[final_prefix_boundary:]
            if not aligned_prompt:
                raise RuntimeError(
                    "processed-argmax radix prefill requires an aligned prompt boundary"
                )
            operation_start = time.perf_counter()
            if not _gguf_single_row_block_table_prefill_required(session):
                result = session.prefill(
                    aligned_prompt,
                    return_logits=not tail,
                )
            else:
                prefill_batch = getattr(session, "prefill_batch_native", None)
                if not callable(prefill_batch):
                    raise RuntimeError(
                        "processed-argmax radix prefill requires block-table-aware prefill"
                    )
                segments = _gguf_whole_prompt_segments(session, aligned_prompt)
                try:
                    for index, segment in enumerate(segments):
                        want_output = not tail and index == len(segments) - 1
                        results = prefill_batch(
                            [segment],
                            sessions=[session],
                            full_prompt_lengths=[len(row.prompt_ids)],
                            return_logits=want_output,
                            return_hidden_seeds=False,
                            **({} if want_output else {"sample_output": False}),
                        )
                except NotImplementedError as exc:
                    raise RuntimeError(
                        "processed-argmax radix prefill does not support private prefill"
                    ) from exc
                result_list = [] if results is None else list(results)
                if len(result_list) != 1:
                    raise RuntimeError(
                        "processed-argmax private prefill did not return exactly one result"
                    )
                result = result_list[0]
                native_compact_prefill = True
            if int(getattr(session, "position", -1)) != final_prefix_boundary:
                raise RuntimeError(
                    "processed-argmax private prefill advanced to the wrong boundary"
                )
            row.prefill_ms += _timing_ms_since(operation_start)
            row.prefill_chunk_count += 1
            self._route_counts[
                "processed_argmax_private_aligned_prefill_rows"
            ] += 1
            self._refresh_prefix_cache(row)
            if tail:
                tail_start = time.perf_counter()
                # A later hit on this prompt prefills the same tail as a packed
                # suffix. Use that call here too, so a miss and a hit return the
                # same logits; decode steps round differently and are slower.
                prefill_tail = (
                    getattr(
                        self._packed_execution_owner(session),
                        "prefill_batch_native",
                        None,
                    )
                    if _gguf_prefix_batched_suffix_chunk_eligible(tail)
                    else None
                )
                if callable(prefill_tail):
                    results = prefill_tail(
                        [tail],
                        sessions=[session],
                        full_prompt_lengths=[len(row.prompt_ids)],
                        return_logits=True,
                        return_hidden_seeds=False,
                        sample_output=True,
                    )
                    result_list = [] if results is None else list(results)
                    if len(result_list) != 1 or result_list[0] is None:
                        raise RuntimeError(
                            "processed-argmax packed tail prefill returned no result"
                        )
                    result = result_list[0]
                    native_compact_prefill = True
                    tail_route = "packed_tail"
                else:
                    for index, token_id in enumerate(tail):
                        result = session.step(
                            int(token_id),
                            return_logits=index == len(tail) - 1,
                        )
                    native_compact_prefill = False
                    tail_route = "c1_tail"
                self._route_counts[
                    f"processed_argmax_private_{tail_route}_chunks"
                ] += 1
                self._route_counts[
                    f"processed_argmax_private_{tail_route}_tokens"
                ] += len(tail)
                row.prefill_ms += _timing_ms_since(tail_start)
                row.prefill_chunk_count += 1

        if final_chunk:
            if result is None or getattr(result, "logits", None) is None:
                raise RuntimeError(
                    "processed-argmax final prefill did not return full-vocabulary logits"
                )
            self._finish_sampled_prefill(
                row,
                result,
                native_compact_prefill=native_compact_prefill,
            )

    def _prefill_native_chunk(
        self,
        row: _GGUFResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        final_chunk: bool,
    ) -> None:
        if row.resumable_prefill is _RESUMABLE_PREFILL_DONE:
            # The resumable layer-outer executor already produced this row's
            # first token; the scheduler's remaining chunks for this prompt are
            # bookkeeping only.
            return
        if row.slot is not None:
            raise RuntimeError("GGUF resident row was prefilled more than once")
        lease = row.lease or self._acquire_lease()
        row.lease = lease
        if row.prefix_reused_tokens:
            start = time.perf_counter()
            session = lease.session
            # A restorable hit row primes its provider from the checkpoint at
            # the boundary and then streams the suffix rows it is about to
            # prefill, which is the only source of provider state a reused
            # prefix can have: the reused tokens never run the target here.
            reused_prefix = int(row.prefix_reused_tokens)
            sink = None
            if row.mtp2_candidate_budget > 0:
                streaming_sinks = self._begin_mtp2_prompt_streaming((row,))
                sink = streaming_sinks[0] if streaming_sinks else None
            prefill_batch = (
                getattr(
                    self._packed_execution_owner(session),
                    "prefill_batch_native",
                    None,
                )
                if _gguf_prefix_batched_suffix_chunk_eligible(chunk)
                else None
            )
            if callable(prefill_batch):
                chunk_abs_start = int(getattr(session, "position", 0))
                snapshot_target, snapshot_boundary = self._begin_in_kernel_prefix_snapshot(
                    row, chunk_abs_start=chunk_abs_start, chunk=chunk
                )
                segments = (
                    (chunk,)
                    if snapshot_target is not None
                    else _gguf_prefix_suffix_segments(
                        chunk_abs_start,
                        len(row.prompt_ids),
                        chunk,
                    )
                )
                result = None
                segment_offset = 0
                try:
                    for segment_index, segment in enumerate(segments):
                        last_segment = segment_index == len(segments) - 1
                        # The sink carries the suffix, so its chunk start is the
                        # suffix-relative row index the engine reports as absolute.
                        streaming_kwargs = (
                            {
                                "target_hidden_chunk_sinks": (sink,),
                                "target_hidden_request_ids": (row.request_id,),
                                "target_hidden_chunk_starts": (
                                    chunk_abs_start - reused_prefix + segment_offset,
                                ),
                                # A suffix is prefilled in chunks, so this call does
                                # not own the sink's whole timeline: the adapter
                                # closes it once the prompt is complete.
                                "finish_target_hidden_sinks": False,
                            }
                            if sink is not None
                            else {}
                        )
                        segment_offset += len(segment)
                        results = prefill_batch(
                            [segment],
                            sessions=[session],
                            full_prompt_lengths=[len(row.prompt_ids)],
                            return_logits=False,
                            return_hidden_seeds=False,
                            sample_output=bool(final_chunk and last_segment),
                            **streaming_kwargs,
                        )
                        if not last_segment:
                            # The segment ended exactly on the deepest prompt-
                            # aligned boundary; capture it before continuing.
                            self._refresh_prefix_cache(row)
                        elif final_chunk:
                            result_list = [] if results is None else list(results)
                            if len(result_list) != 1 or result_list[0] is None:
                                raise RuntimeError(
                                    "GGUF batched reused-suffix prefill returned no result"
                                )
                            result = result_list[0]
                    if snapshot_target is not None:
                        snapshot = session.finish_prefix_state_snapshot_in_kernel()
                        self._register_in_kernel_prefix_snapshot(
                            row, boundary=snapshot_boundary, snapshot=snapshot
                        )
                except BaseException:
                    if snapshot_target is not None:
                        abort = getattr(
                            session, "abort_prefix_state_snapshot_in_kernel", None
                        )
                        if callable(abort):
                            try:
                                abort()
                            except BaseException:
                                pass
                    raise
                self._route_counts["prefix_batched_suffix_prefill_chunks"] += 1
                self._route_counts["prefix_batched_suffix_prefill_tokens"] += len(chunk)
                row.prefill_ms += _timing_ms_since(start)
                self._prefix_phase_add("suffix_prefill", start)
                row.prefill_chunk_count += 1
                self._refresh_prefix_cache_at_prompt_boundary(row, lease)
                if final_chunk:
                    if sink is not None:
                        # Commit the streamed suffix: the provider is now at the
                        # prompt's end and the row owns it. A sink that is short
                        # is refused there and the row decodes autoregressively.
                        self._finish_mtp2_prompt_streaming(
                            (row,),
                            (sink,),
                            success=True,
                        )
                    self._finish_native_prefill(
                        row,
                        result,
                        native_compact_prefill=True,
                    )
                return
            result = None
            for token_id in chunk:
                result = session.step(int(token_id), return_logits=False)
            if result is None:
                raise RuntimeError("GGUF shared-prefix suffix chunk must be non-empty")
            self._route_counts["prefix_c1_suffix_prefill_chunks"] += 1
            self._route_counts["prefix_c1_suffix_prefill_tokens"] += len(chunk)
            self._fallback_reasons["prefix_batched_suffix_unavailable"] += 1
            row.prefill_ms += _timing_ms_since(start)
            self._prefix_phase_add("suffix_prefill", start)
            row.prefill_chunk_count += 1
            self._refresh_prefix_cache_at_prompt_boundary(row, lease)
            if final_chunk:
                self._finish_native_prefill(
                    row,
                    result,
                    native_compact_prefill=False,
                )
            return
        if getattr(lease.session, "kv_attention_source", None) == "int8_direct":
            if self._prefill_resumable_int8_chunk(
                row,
                chunk,
                final_chunk=final_chunk,
            ):
                return
            # Exact no-mirror prefill owns one bounded transient BF16 oracle.
            # Releasing it between scheduler chunks would lose prior BF16 K/V,
            # so IKV-C1 buffers scheduler work and executes the complete prompt
            # once through the shifted block-table-aware single-row route.
            # (P6 keeps this as the fail-closed path for shapes the resumable
            # layer-outer executor declines.)
            self._fallback_reasons["int8_direct_full_prompt_prefill"] += 1
            self._disable_incremental_prefill(row, final_chunk=final_chunk)
            return
        prefill_batch = getattr(
            self._packed_execution_owner(lease.session),
            "prefill_batch_native",
            None,
        )
        if not callable(prefill_batch):
            self._disable_incremental_prefill(row, final_chunk=final_chunk)
            return
        start = time.perf_counter()
        sample_kwargs = {} if final_chunk else {"sample_output": False}
        streaming_sinks = self._begin_mtp2_prompt_streaming((row,))
        streaming = streaming_sinks[0] is not None
        chunk_start = max(0, int(row.prefill_tokens_seen) - len(chunk))
        streaming_kwargs = (
            {
                "target_hidden_chunk_sinks": streaming_sinks,
                "target_hidden_request_ids": (row.request_id,),
                "target_hidden_chunk_starts": (chunk_start,),
                "finish_target_hidden_sinks": bool(final_chunk),
            }
            if streaming
            else {}
        )
        try:
            results = prefill_batch(
                [chunk],
                sessions=[lease.session],
                full_prompt_lengths=[len(row.prompt_ids)],
                return_logits=False,
                return_hidden_seeds=False,
                **streaming_kwargs,
                **sample_kwargs,
            )
        except NotImplementedError:
            self._finish_mtp2_prompt_streaming(
                (row,),
                streaming_sinks,
                success=False,
            )
            row.mtp2_candidate_budget = 0
            row.mtp2_prompt_fallback_reason = "incremental_streaming_unsupported_k0"
            self._disable_incremental_prefill(row, final_chunk=final_chunk)
            return
        except Exception:
            self._finish_mtp2_prompt_streaming(
                (row,),
                streaming_sinks,
                success=False,
            )
            raise
        if final_chunk:
            self._finish_mtp2_prompt_streaming(
                (row,),
                streaming_sinks,
                success=True,
            )
        result_list = [] if results is None else list(results)
        if len(result_list) != 1:
            raise RuntimeError(
                f"GGUF incremental prefill returned {len(result_list)} result(s) for one row"
            )
        self._route_counts["native_incremental_prefill_chunks"] += 1
        if not final_chunk:
            self._route_counts["native_incremental_prefill_unsampled_chunks"] += 1
        row.prefill_ms += _timing_ms_since(start)
        self._prefix_phase_add("prefill_batched", start)
        row.prefill_chunk_count += 1
        self._refresh_prefix_cache_at_prompt_boundary(row, lease)
        if final_chunk:
            self._finish_native_prefill(
                row,
                result_list[0],
                native_compact_prefill=True,
            )

    def _prefill_resumable_int8_chunk(
        self,
        row: _GGUFResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        final_chunk: bool,
    ) -> bool:
        """Advance one bounded layer segment of a compact-INT8 prefill (P6).

        Roadmap F5: the old route did no model work on any chunk but the last,
        so a long prompt blocked admission, cancellation, and interleaved
        decode for its whole duration. The layer-outer packed executor already
        makes every layer boundary a consistent state, so this runs at most
        ``budget`` layers per scheduler poll and hands control back with real
        GPU work done. Returns True when the resumable executor owned this
        chunk (including the segment that completes the prompt); False when the
        caller must use the fail-closed full-prompt path.

        A prefix-eligible miss short-circuits to
        :meth:`_prefill_int8_boundary_split` before the layer-outer machinery:
        that executor commits the cursor only at the unaligned prompt end, so it
        would never expose the boundary a following turn reuses.
        """

        if row.prefix_reused_tokens:
            # Shared-prefix admission requires incremental prefill support that
            # the layer-outer executor does not provide.
            return False
        if self._int8_boundary_split_boundary(row) > 0:
            # A prefix-eligible miss must expose its deepest aligned boundary;
            # the layer-outer executor commits the cursor only at the unaligned
            # prompt end, so prefill the prefix and tail as two calls instead.
            self._prefill_int8_boundary_split(row)
            return True
        if not _gguf_packed_layer_outer_enabled():
            return False
        lease = row.lease
        if lease is None:
            return False
        owner = self._packed_execution_owner(lease.session)
        resume = getattr(
            owner,
            "prefill_batch_native_layer_outer_resumable",
            None,
        )
        if not callable(resume):
            return False
        layer_count = _gguf_resumable_layer_count(owner)
        if layer_count <= 0:
            return False
        state = row.resumable_prefill
        if state is None:
            remaining_layers = layer_count
            prompts: tuple[tuple[int, ...], ...] | None = (
                tuple(int(token) for token in row.prompt_ids),
            )
            sessions = (lease.session,)
        else:
            remaining_layers = max(0, layer_count - int(state.next_layer))
            prompts = None
            sessions = None
        chunk_len = max(1, len(chunk))
        # Polls still to come for this prompt, including this one. Future chunk
        # sizes are approximated by the current one; the final chunk always
        # finishes the remainder, so a misestimate only shifts work between
        # polls rather than dropping it.
        remaining_tokens = max(
            0,
            len(row.prompt_ids) - int(row.prefill_tokens_seen) + len(chunk),
        )
        remaining_polls = max(1, -(-remaining_tokens // chunk_len))
        if final_chunk:
            budget: int | None = None
        else:
            budget = max(1, -(-remaining_layers // remaining_polls))
        started = time.perf_counter()
        streaming_sinks = (
            self._begin_mtp2_prompt_streaming((row,))
            if state is None and int(getattr(row, "mtp2_candidate_budget", 0)) > 0
            else tuple(getattr(state, "target_hidden_chunk_sinks", ())) or (None,)
        )
        try:
            if state is None:
                resume_kwargs = (
                    {"target_hidden_chunk_sinks": streaming_sinks}
                    if any(sink is not None for sink in streaming_sinks) else {}
                )
                # One resident slot means no other row can run on the batch
                # owner while this prompt is suspended, so its live state can
                # stay in the shared workspace instead of a checkpoint copy.
                if int(getattr(self, "capacity", 0) or 0) == 1:
                    resume_kwargs["suspend_in_place"] = True
                result = resume(
                    prompts, sessions=sessions, layer_budget=budget, **resume_kwargs,
                )
            else:
                result = resume(state=state, layer_budget=budget)
        except NotImplementedError:
            if any(sink is not None for sink in streaming_sinks):
                self._finish_mtp2_prompt_streaming((row,), streaming_sinks, success=False)
            if state is None:
                # The layer-outer executor declined this shape before doing any
                # device work; the caller falls back to the full-prompt route.
                self._fallback_reasons["resumable_int8_prefill_declined"] += 1
                return False
            raise
        except BaseException:
            if any(sink is not None for sink in streaming_sinks):
                self._finish_mtp2_prompt_streaming((row,), streaming_sinks, success=False)
            raise
        row.prefill_ms += _timing_ms_since(started)
        row.prefill_chunk_count += 1
        self._refresh_prefix_cache(row)
        if isinstance(result, _GGUFResumablePrefillState):
            row.resumable_prefill = result
            self._route_counts["resumable_int8_prefill_segments"] += 1
            return True
        result_list = [] if result is None else list(result)
        if len(result_list) != 1:
            raise RuntimeError(
                "resumable layer-outer prefill returned"
                f" {len(result_list)} result(s) for one row"
            )
        row.resumable_prefill = _RESUMABLE_PREFILL_DONE
        self._route_counts["resumable_int8_prefill_completions"] += 1
        if any(sink is not None for sink in streaming_sinks):
            self._finish_mtp2_prompt_streaming((row,), streaming_sinks, success=True)
        self._finish_native_prefill(
            row,
            result_list[0],
            native_compact_prefill=True,
        )
        return True

    def _disable_incremental_prefill(
        self,
        row: _GGUFResidentLoopRow,
        *,
        final_chunk: bool,
    ) -> None:
        if row.prefix_reused_tokens:
            raise RuntimeError("GGUF shared-prefix admission requires incremental prefill support")
        row.incremental_prefill = False
        self._fallback_reasons["incremental_prefill_unsupported"] += 1
        if row.lease is not None:
            row.lease.session.reset()
        row.prefill_chunk_count = 0
        row.prefill_ms = 0.0
        if final_chunk:
            self._prefill_native_row(row)

    def _finish_native_prefill(
        self,
        row: _GGUFResidentLoopRow,
        result: Any,
        *,
        native_compact_prefill: bool,
    ) -> None:
        lease = row.lease
        if lease is None:
            raise RuntimeError("GGUF resident prefill finished without a session lease")
        if getattr(lease.session, "prefill_control", None) is not None:
            lease.session._check_prefill_control()
        token = int(getattr(result, "token_id"))
        vocab_size = int(
            getattr(getattr(self, "_shared_runner", None), "vocab_size", 0) or 0
        )
        if token < 0 or (vocab_size > 0 and token >= vocab_size):
            session = lease.session
            raise RuntimeError(
                "GGUF prefill produced an invalid token: "
                f"request_id={row.request_id} token={token} vocab={vocab_size} "
                f"position={getattr(session, 'position', None)} "
                f"kv_attention_source={getattr(session, 'kv_attention_source', None)} "
                f"kv_base_row={_gguf_device_kv_contiguous_base_row(session)}"
            )
        timing = {
            "tokenize_ms": float(row.tokenize_ms),
            "prompt_encode_ms": float(row.prompt_encode_ms),
            "render_ms": float(row.render_ms),
            "admission_prepare_ms": float(row.admission_prepare_ms),
            "prefill_ms": float(row.prefill_ms),
            "prefill_chunk_count": float(row.prefill_chunk_count),
            "request_total_ms": _timing_ms_since(row.submitted_at),
        }
        row.slot = _GGUFARServingSlot(
            request_id=row.request_id,
            prompt_ids=list(row.prompt_ids),
            session=lease.session,
            prev_token=token,
            seq_position=int(lease.session.position),
            generated_ids=[token],
            timing=timing,
            session_pool_key=lease.pool_key,
            done=(
                int(row.request.max_tokens) <= 1
                or _gguf_finished((token,), self.generator.tokenizer, row.request)
            ),
            native_compact_prefill=bool(native_compact_prefill),
        )
        self._observe_mtp2_prefill(row, result)

    def _observe_mtp2_prefill(self, row: _GGUFResidentLoopRow, result: Any) -> None:
        """Hand a prefilled row's hidden rows to its MTP provider, if it has one.

        Both prefill finishes call this: the greedy path and the sampled path.
        A row that registered a candidate budget owns provider draft state, and
        the provider's capability needs the prompt's hidden rows before it can
        admit the row, so skipping this on the sampled path left a sampled row
        without a provider for its whole lifetime (planner reason
        ``no_provider`` on every cycle).
        """

        if row.mtp2_candidate_budget <= 0:
            return
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return
        # This hook may capture the sampled target graph. Use the same scoped
        # kernel/arch environment as every later speculative device stage.
        with self._staged_adapter_arch_environment():
            adapter.observe_prefill_result(row.request_id, row.prompt_ids, result)

    def _run_resident_fallback(self, row: _GGUFResidentLoopRow) -> None:
        if row.fallback_output is not None:
            return
        if row.native_sampled:
            raise RuntimeError("sampled GGUF rows must use incremental resident model steps")
        self._route_counts["resident_fallback_requests"] += 1
        plan = _gguf_sampler_plan(row.request)
        fallback_reason = (
            "zero_max_tokens"
            if int(row.request.max_tokens) == 0
            else (plan.fallback_reason or plan.mode.value)
        )
        self._fallback_reasons[str(fallback_reason)] += 1
        if int(row.request.max_tokens) == 0:
            row.fallback_output = self._empty_output(row, None)
            return
        lease = row.lease or self._acquire_lease()
        row.lease = lease
        row.fallback_output = self.generator._generate_sampled(
            lease.session,
            list(row.prompt_ids),
            row.request,
            row_index=row.row_index,
        )

    def _step_native_rows(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        *,
        work: WorkItem | None = None,
    ) -> None:
        row_list = list(rows)
        if not row_list:
            return
        request_ids = tuple(int(row.request_id) for row in row_list)
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("native decode rows must have unique request ids")
        if work is None:
            work = WorkItem(
                kind=WorkKind.DECODE,
                request_ids=request_ids,
                row_to_request=request_ids,
            )
        elif set(work.request_ids) != set(request_ids):
            raise ValueError("physical-group work must contain exactly the native decode rows")

        shared_runner = getattr(self, "_shared_runner", None)
        physical_bucket_widths = _gguf_ar_physical_widths(
            str(getattr(shared_runner, "backend", "hip_gfx1100")),
            use_capability=getattr(self, "_resident_batch_owner", None) is not None,
        )
        width_sequence = None
        cost_table = getattr(self, "_gguf_ar_cost_table", None)
        resident_owner = getattr(self, "_resident_batch_owner", None)
        generator = getattr(self, "generator", None)
        if (
            cost_table is None
            and resident_owner is not None
            and generator is not None
            and os.environ.get(_GGUF_AR_D2_COST_ARTIFACT_ENV, "").strip()
        ):
            kv_dtype = getattr(
                getattr(resident_owner, "kv_storage_dtype", None),
                "value",
                "bf16",
            )
            cost_table = _gguf_ar_resolve_cost_table(
                str(getattr(shared_runner, "backend", "hip_gfx1100")),
                target_arch=str(getattr(shared_runner, "target_arch", "gfx1100")),
                model_path=generator.model_path,
                quant=generator._kv_weight_quant_key(),
                kv_dtype=str(kv_dtype),
                physical_widths=physical_bucket_widths,
            )
        d2_metadata = None
        if cost_table is not None and resident_owner is not None:
            width_sequence = d2_partition(len(work.request_ids), cost_table)
            identity = getattr(cost_table, "identity", None)
            records = tuple(getattr(cost_table, "records", ()))
            d2_metadata = {
                "width_sequence": list(width_sequence),
                "estimated_serial_model_step_ms": sum(
                    float(cost_table.cost_ms(width)) for width in width_sequence
                ),
                "cost_source": None if not records else str(records[0].source),
                "identity": (
                    None
                    if identity is None
                    else identity.to_json_dict()
                ),
            }
        groups = plan_physical_batch_groups(
            work,
            physical_bucket_widths=physical_bucket_widths,
            compact_active_rows=True,
            width_sequence=width_sequence,
        )
        row_by_request = {int(row.request_id): row for row in row_list}
        group_payloads: list[dict[str, Any]] = []
        for group in groups:
            group_rows = [row_by_request[request_id] for request_id in group.request_ids]
            packed = False
            serial_fallback_reason = "packed_decode_unavailable"
            native_sampler_rows = any(
                bool(getattr(row, "native_sampler", False)) for row in group_rows
            )
            host_sampler_rows = any(
                bool(getattr(row, "native_sampled", False))
                and not bool(getattr(row, "native_sampler", False))
                for row in group_rows
            )
            group_slots = [getattr(row, "slot", None) for row in group_rows]
            packed_decode_limit = min(
                (
                    int(getattr(slot.session, "packed_decode_max_rows", 8))
                    if slot is not None
                    else max(_GGUF_AR_PHYSICAL_BUCKET_WIDTHS)
                )
                for slot in group_slots
            )
            if native_sampler_rows and host_sampler_rows:
                serial_fallback_reason = "mixed_sampler_routes"
            elif group.physical_rows > packed_decode_limit:
                serial_fallback_reason = "packed_decode_width_unqualified"
            elif self.generator._ar_packed_decode_enabled() and (
                group.active_rows > 1 or group.physical_rows > 1
            ):
                if bool(getattr(self.generator, "native_batch_decode", False)):
                    packed = self._step_native_rows_compact(
                        group_rows,
                        physical_rows=group.physical_rows,
                        active_slot_indices=group.active_slot_indices,
                    )
                if not packed:
                    packed = self._step_native_chunk(
                        group_rows,
                        physical_rows=group.physical_rows,
                        active_slot_indices=group.active_slot_indices,
                        allow_graph=len(groups) == 1,
                    )
            if packed:
                execution_path = "packed_native"
            else:
                self._step_native_serial(
                    group_rows,
                    fallback_reason=serial_fallback_reason,
                )
                if group.active_rows == 1 and group.physical_rows == 1:
                    slot = group_rows[0].slot
                    graph = None if slot is None else slot.c1_decode_graph
                    raw_replay_count = getattr(graph, "replay_count", None)
                    graph_replays = (
                        max(0, int(raw_replay_count))
                        if raw_replay_count is not None
                        else max(0, int(getattr(graph, "replayed_steps", 0)))
                        // max(1, int(getattr(graph, "steps_per_replay", 1)))
                    )
                    execution_path = (
                        "native_c1_graph" if graph_replays > 0 else "native_c1_eager"
                    )
                    self._last_execution_manifest = {
                        "schema": 1,
                        "kind": "gguf_ar_c1_execution_manifest",
                        "mode": execution_path,
                        "rows": 1,
                        "physical_rows": 1,
                        "active_rows": 1,
                        "active_mask": [True],
                        "model_step": {
                            "complete_c1_session_replays": 0,
                            "complete_c1_layer_replays": 0,
                            "host_model_row_loop_sites": 0,
                            "host_model_row_iterations": 0,
                        },
                        "graph": {
                            "captured": graph is not None,
                            "replay_count": graph_replays,
                        },
                    }
                else:
                    execution_path = "serial_fallback"
                    attention_sources = {
                        str(getattr(slot.session, "kv_attention_source", "unknown"))
                        for slot in group_slots
                        if slot is not None
                    }
                    attention_source = (
                        next(iter(attention_sources))
                        if len(attention_sources) == 1
                        else "mixed"
                    )
                    self._last_execution_manifest = {
                        "schema": 1,
                        "kind": "gguf_ar_serial_fallback_execution_manifest",
                        "mode": "serial_c1_per_row",
                        "rows": group.active_rows,
                        "physical_rows": 1,
                        "physical_execution_width": 1,
                        "active_rows": group.active_rows,
                        "active_mask": list(group.active_mask),
                        "kv_attention_source": attention_source,
                        "serial_decode_fallback": True,
                        "throughput_claim_eligible": False,
                        "fallback_reason": serial_fallback_reason,
                        "model_step": {
                            "complete_c1_session_replays": group.active_rows,
                            "complete_c1_layer_replays": 0,
                            "host_model_row_loop_sites": 1,
                            "host_model_row_iterations": group.active_rows,
                        },
                    }
            if isinstance(self._last_execution_manifest, Mapping):
                direct_manifest = copy.deepcopy(dict(self._last_execution_manifest))
                direct_manifest["logical_c"] = group.logical_c
                direct_manifest["physical_group"] = group.to_json_dict()
                self._last_execution_manifest = direct_manifest
            group_payload = group.to_json_dict()
            group_payload["execution_path"] = execution_path
            if execution_path == "serial_fallback":
                group_payload["planned_physical_rows"] = int(group.physical_rows)
                group_payload["physical_execution_width"] = 1
            group_payloads.append(group_payload)

        self._last_physical_group_plan = {
            "schema": 1,
            "kind": "gguf_ar_physical_group_plan",
            "logical_c": len(request_ids),
            "physical_bucket_widths": list(physical_bucket_widths),
            "policy": (
                "artifact_backed_d2"
                if d2_metadata is not None
                else "occupancy_adaptive_dense_execution"
            ),
            "group_count": len(groups),
            "groups": group_payloads,
        }
        if d2_metadata is not None:
            self._last_physical_group_plan["d2"] = d2_metadata

    def _packed_graph_capture_membership_stable(self) -> bool:
        """Require every registered native row to finish prefill before capture."""

        return all(
            row.slot is not None
            for row in self._rows.values()
            if row.native_greedy and not row.native_sampled
        )

    def _step_native_rows_compact(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        *,
        physical_rows: int | None = None,
        active_slot_indices: Sequence[int] = (),
    ) -> bool:
        """Opt-in compact native-row decode on the resident batch owner (R0471).

        Connects the resident scheduler to ``step_rows_native`` (the
        ``ar_decode_native_rows`` route, where the optional DP4A adapter can
        engage). Engages only when the generator requested ``native_batch_decode``,
        the physical group is compact (active lanes == physical width, >= 2 rows),
        and every row is greedy. Returns False to fall back to the packed/serial
        route whenever it cannot engage, so the default path is untouched.
        """
        generator = getattr(self, "generator", None)
        if not bool(getattr(generator, "native_batch_decode", False)):
            return False
        slots = [row.slot for row in rows]
        if any(slot is None for slot in slots):
            return False
        concrete = [slot for slot in slots if slot is not None]
        width = int(physical_rows or len(concrete))
        active_indices = (
            tuple(range(len(concrete)))
            if not active_slot_indices
            else tuple(int(index) for index in active_slot_indices)
        )
        # step_rows_native requires compact physical slots and at least two rows.
        if (
            width < 2
            or len(concrete) != width
            or active_indices != tuple(range(width))
        ):
            return False
        # Sampled / native-sampler rows stay on the packed/serial route.
        if not all(
            row.native_greedy and not row.native_sampled and not row.native_sampler
            for row in rows
        ):
            return False
        owner = self._packed_execution_owner(concrete[0].session)
        step_rows = getattr(owner, "step_rows_native", None)
        if not callable(step_rows):
            return False
        bound_kv_sessions = (
            tuple(slot.session for slot in concrete)
            if getattr(owner, "defer_kv_allocation", False)
            else ()
        )
        # Flush any packed-workspace state back to the sessions before switching
        # to the native-row state layout.
        flush_packed_decode_owners_if_chunk_changed(concrete)
        # Align the owner's scalar cursor with slot-view 0. position_host[1:] is
        # already shared through the slot-view scratch views; row_positions
        # overrides index 0 with this scalar.
        if not bound_kv_sessions:
            owner._position = int(concrete[0].seq_position)
        try:
            result = step_rows(
                [int(slot.prev_token) for slot in concrete],
                return_logits=False,
                **({
                    "bound_kv_sessions": bound_kv_sessions,
                    "positions": tuple(int(slot.seq_position) for slot in concrete),
                } if bound_kv_sessions else {}),
            )
        except NotImplementedError:
            # Named capability miss (KV binding or slot layout); the packed or
            # serial route decodes these rows instead.
            self._fallback_reasons["native_rows_capability_miss"] += 1
            return False
        except MemoryAdmissionRefused:
            # Workspace could not back this step; decode via packed/serial
            # instead of failing the requests.
            self._fallback_reasons["native_rows_workspace_refused"] += 1
            return False
        if result is None:
            return False
        tokens = tuple(int(token) for token in result.token_ids)
        if len(tokens) != len(concrete):
            raise RuntimeError(
                f"GGUF resident native-row decode returned {len(tokens)} token(s) "
                f"for {len(concrete)} row(s)"
            )
        self._route_counts["native_rows_decode_steps"] += 1
        self._route_counts[f"native_c{width}_decode_steps"] += 1
        for row, slot, token in zip(rows, concrete, tokens, strict=True):
            self._record_native_token(row, token)
            if bound_kv_sessions:
                slot.session._position = int(slot.seq_position)
            slot.packed_decode_owner = owner
            slot.native_decode_steps += 1
        manifest = getattr(owner, "last_native_rows_execution_manifest", None)
        if isinstance(manifest, Mapping):
            self._last_execution_manifest = copy.deepcopy(dict(manifest))
        return True

    def _step_native_chunk(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        *,
        physical_rows: int | None = None,
        active_slot_indices: Sequence[int] = (),
        allow_graph: bool = True,
    ) -> bool:
        for row in rows:
            self._close_c1_decode_graph(row)
        slots = [row.slot for row in rows]
        if any(slot is None for slot in slots):
            raise RuntimeError("GGUF resident packed decode row is missing its session slot")
        concrete = [slot for slot in slots if slot is not None]
        owner_slot = concrete[0]
        execution_owner = self._packed_execution_owner(owner_slot.session)
        step_batch = getattr(execution_owner, "step_batch_native", None)
        if not callable(step_batch):
            return False
        width = int(physical_rows or len(concrete))
        active_indices = (
            tuple(range(len(concrete)))
            if not active_slot_indices
            else tuple(int(index) for index in active_slot_indices)
        )
        expected_sessions: list[Any | None] = [None] * width
        for slot, index in zip(concrete, active_indices, strict=True):
            expected_sessions[index] = slot.session
        expected_session_tuple = tuple(expected_sessions)
        owner_sessions = tuple(
            getattr(execution_owner, "_packed_decode_sessions", ())
        )
        if (
            bool(getattr(execution_owner, "_packed_decode_state_dirty", False))
            and owner_sessions != expected_session_tuple
        ):
            flush_owner = getattr(execution_owner, "flush_packed_decode_state", None)
            if not callable(flush_owner) or not bool(flush_owner()):
                raise RuntimeError(
                    "GGUF shared packed owner could not flush a changed session"
                    " tuple (dirty="
                    f"{bool(getattr(execution_owner, '_packed_decode_state_dirty', False))}"
                    ", state="
                    f"{getattr(execution_owner, '_packed_verify_state', None) is not None}"
                    ", layout="
                    f"{getattr(execution_owner, '_packed_decode_last_layout', None) is not None}"
                    f", recorded_sessions={len(owner_sessions)}"
                    f", expected_sessions={len(expected_session_tuple)})"
                )
        graphs = {
            id(graph): graph
            for slot in concrete
            for graph in (getattr(slot, "packed_decode_graph", None),)
            if graph is not None and not bool(getattr(graph, "closed", False))
        }
        graph = next(iter(graphs.values())) if len(graphs) == 1 else None
        if graph is not None and tuple(getattr(graph, "sessions", ())) != expected_session_tuple:
            graph = None
        if not bool(allow_graph):
            graph = None
        if graphs and graph is None:
            self._close_packed_decode_graphs(rows)

        flush_packed_decode_owners_if_chunk_changed(concrete)
        graph_eligible = bool(
            bool(allow_graph)
            and (
                graph is not None
                or (
                    _gguf_decode_graph_enabled()
                    and len(concrete) == width
                    and active_indices == tuple(range(width))
                    and all(
                        row.native_greedy and not row.native_sampled
                        for row in rows
                    )
                    and self._packed_graph_capture_membership_stable()
                    and not any(
                        bool(
                            getattr(
                                slot,
                                "packed_decode_graph_unavailable",
                                False,
                            )
                        )
                        for slot in concrete
                    )
                )
            )
        )
        if graph is None and graph_eligible:
            minimum_fn = getattr(execution_owner, "decode_graph_min_replay_steps", None)
            minimum = minimum_fn() if callable(minimum_fn) else None
            packed_minimum_fn = getattr(
                execution_owner,
                "packed_decode_graph_min_replay_steps",
                None,
            )
            remaining = min(
                max(0, int(row.request.max_tokens) - len(slot.generated_ids))
                for row, slot in zip(rows, concrete, strict=True)
            )
            scaled_minimum = (
                packed_minimum_fn(width)
                if callable(packed_minimum_fn)
                else (
                    None
                    if minimum is None
                    else max(1, (int(minimum) + width - 1) // width)
                )
            )
            capture = getattr(execution_owner, "capture_packed_decode_graph", None)
            if (
                scaled_minimum is not None
                and remaining >= scaled_minimum
                and callable(capture)
            ):
                try:
                    graph = capture(
                        [int(slot.prev_token) for slot in concrete],
                        sessions=tuple(slot.session for slot in concrete),
                        physical_rows=width,
                        active_slot_indices=active_indices,
                        steps_per_replay=1,
                        max_replay_steps=remaining,
                        record_steps=remaining,
                    )
                except NotImplementedError:
                    for slot in concrete:
                        slot.packed_decode_graph_unavailable = True
                else:
                    self._route_counts["native_packed_graph_captures"] += 1
                    for slot in concrete:
                        slot.packed_decode_graph = graph

        owner = execution_owner
        if graph is not None:
            graph.replay(1)
            physical_tokens = list(graph.read_latest_generated_token_ids())
            if len(physical_tokens) != width:
                raise RuntimeError(
                    f"GGUF resident packed graph returned {len(physical_tokens)} token(s) "
                    f"for physical width {width}"
                )
            self._route_counts["native_packed_graph_replays"] += 1
            self._observe_graph_handles(tuple(slot.session for slot in concrete))
            self._last_execution_manifest = _compact_live_execution_manifest(
                dict(getattr(graph, "execution_manifest", {}))
            )
            self._route_counts["native_packed_decode_steps"] += 1
            self._route_counts[f"native_c{width}_decode_steps"] += 1
            for row, slot, index in zip(rows, concrete, active_indices, strict=True):
                self._record_native_token(row, int(physical_tokens[index]))
                slot.packed_decode_owner = owner
                slot.native_decode_steps += 1
            return True

        native_sampler_rows = any(row.native_sampler for row in rows)
        sample_packed_native = getattr(
            owner,
            "sample_native_from_packed_logits",
            None,
        )
        sample_packed_native_rows = getattr(
            owner,
            "sample_native_from_packed_logits_rows",
            None,
        )
        if native_sampler_rows and not callable(sample_packed_native):
            raise RuntimeError("GGUF packed session has no native sampler integration")
        return_logits = any(
            row.native_sampled and not row.native_sampler for row in rows
        )
        batch_kwargs: dict[str, Any] = {
            "sessions": [slot.session for slot in concrete],
            "positions": [int(slot.seq_position) for slot in concrete],
            "return_logits": return_logits,
            "scatter_state": False,
        }
        if native_sampler_rows:
            batch_kwargs["require_logits"] = True
        if physical_rows is not None:
            batch_kwargs.update(
                {
                    "physical_rows": width,
                    "active_slot_indices": active_indices,
                }
            )
        try:
            results = step_batch(
                [int(slot.prev_token) for slot in concrete],
                **batch_kwargs,
            )
        except NotImplementedError:
            return False
        except MemoryAdmissionRefused:
            # The packed workspace is ensured before any row state moves; when
            # the pool cannot back it this step (pages freed by prefix eviction
            # retire at the next loop barrier), the rows decode individually
            # instead of failing their requests.
            self._fallback_reasons["packed_decode_workspace_refused"] += 1
            return False
        if results is None:
            return False
        result_list = list(results)
        if len(result_list) != len(concrete):
            raise RuntimeError(
                f"GGUF resident packed decode returned {len(result_list)} result(s) "
                f"for {len(concrete)} row(s)"
            )
        self._route_counts["native_packed_decode_steps"] += 1
        self._route_counts[f"native_c{width}_decode_steps"] += 1
        native_batch_samples: tuple[Any, ...] | None = None
        if (
            rows
            and all(row.native_sampler for row in rows)
            and callable(sample_packed_native_rows)
        ):
            if any(
                row.sampling_request is None or row.sampling_state is None
                for row in rows
            ):
                raise RuntimeError("GGUF native sampled batch has partial sampler state")
            try:
                native_batch_samples = tuple(
                    sample_packed_native_rows(
                        active_indices,
                        tuple(row.sampling_request for row in rows),
                        tuple(row.sampling_state for row in rows),
                    )
                )
            except NotImplementedError:
                native_batch_samples = None
            else:
                if len(native_batch_samples) != len(rows):
                    raise RuntimeError(
                        "GGUF native sampler batch returned the wrong row count"
                    )
                self._route_counts["native_sampler_batch_launches"] += 1
        for row_index, (row, slot, result, physical_index) in enumerate(
            zip(
                rows,
                concrete,
                result_list,
                active_indices,
                strict=True,
            )
        ):
            if row.native_sampler:
                if row.sampling_request is None or row.sampling_state is None:
                    raise RuntimeError("GGUF native sampled row has no sampler state")
                if native_batch_samples is None:
                    sample = sample_packed_native(
                        int(physical_index),
                        row.sampling_request,
                        row.sampling_state,
                        output_session=slot.session,
                    )
                    self._route_counts["native_sampler_row_launches"] += 1
                else:
                    sample = native_batch_samples[row_index]
                self._record_sampled_result(row, sample)
            elif row.native_sampled:
                self._record_sampled_result(row, result)
            else:
                self._record_native_token(row, int(getattr(result, "token_id")))
            slot.packed_decode_owner = owner
            slot.native_decode_steps += 1
        manifest = getattr(owner, "last_packed_execution_manifest", None)
        if isinstance(manifest, Mapping):
            self._last_execution_manifest = copy.deepcopy(dict(manifest))
        return True

    def _step_native_serial(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        *,
        fallback_reason: str = "packed_decode_unavailable",
    ) -> None:
        resident_owner = getattr(self, "_resident_batch_owner", None)
        if bool(getattr(resident_owner, "_packed_decode_state_dirty", False)):
            flush_owner = getattr(resident_owner, "flush_packed_decode_state", None)
            if not callable(flush_owner) or not bool(flush_owner()):
                raise RuntimeError(
                    "GGUF shared packed owner could not flush before serial decode"
                )
        self._flush_rows(rows)
        native_c1 = len(rows) == 1
        if native_c1:
            self._route_counts["native_c1_decode_steps"] += 1
        else:
            self._route_counts["serial_decode_fallback_steps"] += 1
            self._route_counts["serial_c1_row_steps"] += len(rows)
            self._fallback_reasons[str(fallback_reason)] += 1
        for row in rows:
            slot = row.slot
            if slot is None:
                raise RuntimeError("GGUF resident serial decode row is missing its session slot")
            result = (
                self._step_native_c1_graph(row)
                if native_c1 and row.native_greedy
                else slot.session.step(
                    int(slot.prev_token),
                    return_logits=bool(
                        row.native_sampled and not row.native_sampler
                    ),
                )
            )
            if row.native_sampler:
                if row.sampling_request is None or row.sampling_state is None:
                    raise RuntimeError("GGUF native sampled row has no sampler state")
                sample_native = getattr(
                    slot.session,
                    "sample_native_from_last_logits",
                    None,
                )
                if not callable(sample_native):
                    raise RuntimeError(
                        "GGUF session has no native sampler integration"
                    )
                sample = sample_native(row.sampling_request, row.sampling_state)
                self._route_counts["native_sampler_row_launches"] += 1
                self._record_sampled_result(row, sample)
            elif row.native_sampled:
                self._record_sampled_result(row, result)
            else:
                self._record_native_token(row, int(getattr(result, "token_id")))
            if native_c1:
                slot.native_c1_decode_steps += 1
            else:
                slot.serial_decode_steps += 1
            self._refresh_prefix_cache(row)

    def _step_native_c1_graph(self, row: _GGUFResidentLoopRow) -> Any:
        slot = row.slot
        if slot is None:
            raise RuntimeError("GGUF resident c1 decode row is missing its session slot")
        if getattr(slot.session, "_dms_backend", None) is not None:
            return slot.session.step(int(slot.prev_token), return_logits=False)
        if len(getattr(self, "_rows", {})) > 1:
            # Slot views deliberately share the batch owner's execution buffers.
            # A scalar graph captured for the c1 edge of a wider logical round
            # would be overwritten by the peer packed group before replay.
            self._close_c1_decode_graph(row)
            return slot.session.step(int(slot.prev_token), return_logits=False)
        graph = slot.c1_decode_graph
        if graph is not None and bool(getattr(graph, "closed", False)):
            # A shared-buffer growth invalidated this graph; fall back to the
            # eager step and let the next eligible round re-capture.
            slot.c1_decode_graph = None
            graph = None
        if graph is None:
            minimum_fn = getattr(slot.session, "decode_graph_min_replay_steps", None)
            minimum = minimum_fn() if callable(minimum_fn) else None
            remaining = max(0, int(row.request.max_tokens) - len(slot.generated_ids))
            use_graph = bool(
                _gguf_decode_graph_enabled()
                and minimum is not None
                and remaining >= int(minimum)
                and callable(getattr(slot.session, "capture_decode_graph", None))
            )
            if use_graph:
                graph = slot.session.capture_decode_graph(
                    position=int(slot.seq_position),
                    steps_per_replay=1,
                    max_replay_steps=remaining,
                    attention_max_context_len=int(slot.seq_position) + remaining,
                    input_token_id=int(slot.prev_token),
                )
                slot.c1_decode_graph = graph
        if graph is None:
            return slot.session.step(int(slot.prev_token), return_logits=False)
        graph.replay(1)
        return graph.read_sample(return_logits=False)

    def _close_packed_decode_graphs(
        self,
        rows: Sequence[_GGUFResidentLoopRow],
        *,
        flush_state: bool = True,
    ) -> None:
        graphs = {
            id(graph): graph
            for row in rows
            for slot in (row.slot,)
            if slot is not None
            for graph in (getattr(slot, "packed_decode_graph", None),)
            if graph is not None
        }
        for graph in graphs.values():
            sessions = tuple(
                session
                for session in tuple(getattr(graph, "sessions", ()))
                if session is not None
            )
            if sessions:
                self._observe_graph_handles(sessions)
            was_open = not bool(getattr(graph, "closed", False))
            flush = getattr(graph, "flush_packed_state", None)
            if was_open and flush_state and callable(flush):
                flush()
            close = getattr(graph, "close", None)
            if was_open and callable(close):
                close()
            if was_open:
                self._record_graph_invalidations((graph,), 1)
                self._kv_graph_invalidation_count += 1
        if not graphs:
            return
        for candidate in self._rows.values():
            slot = candidate.slot
            if (
                slot is not None
                and id(getattr(slot, "packed_decode_graph", None)) in graphs
            ):
                slot.packed_decode_graph = None

    def _close_c1_decode_graph(self, row: _GGUFResidentLoopRow) -> None:
        slot = row.slot
        if slot is None or slot.c1_decode_graph is None:
            return
        graph = slot.c1_decode_graph
        lease = row.lease
        session_handles: tuple[Any, ...] = ()
        if lease is not None:
            session_handles = self._graph_handles_for_sessions((lease.session,))
            self._observe_graph_handles((lease.session,))
        was_open = not bool(getattr(graph, "closed", False))
        graph.close()
        if was_open and any(handle is graph for handle in session_handles):
            self._record_graph_invalidations((graph,), 1)
            self._kv_graph_invalidation_count += 1
        slot.c1_decode_graph = None

    def _record_sampled_result(self, row: _GGUFResidentLoopRow, result: Any) -> None:
        sampling_request = row.sampling_request
        sampling_state = row.sampling_state
        if sampling_request is None or sampling_state is None:
            raise RuntimeError("GGUF sampled row has no sampling request/state")
        if row.native_sampler:
            sample = result
            row.full_vocab_logits_d2h = False
            row.logits_d2h_bytes = 0
        else:
            sample = _select_from_gguf_logits(
                result,
                sampling_request,
                sampling_state,
                self.generator.tokenizer,
            )
            full_vocab_logits_d2h, logits_d2h_bytes = _gguf_logits_d2h_metadata(
                result
            )
            if full_vocab_logits_d2h is not None:
                row.full_vocab_logits_d2h = full_vocab_logits_d2h
                row.logits_d2h_bytes = logits_d2h_bytes
        row.samples.append(sample)
        _gguf_queue_json_object_close_if_needed(
            sampling_state,
            self.generator.tokenizer,
            _gguf_token_text(self.generator.tokenizer, sample),
            remaining_tokens=max(
                0,
                int(sampling_request.max_tokens) - len(row.samples),
            ),
        )
        self._record_native_token(row, int(sample.token_id))

    def _record_native_token(self, row: _GGUFResidentLoopRow, token_id: int) -> None:
        slot = row.slot
        if slot is None:
            raise RuntimeError("GGUF resident row is missing its session slot")
        token = int(token_id)
        vocab_size = int(
            getattr(getattr(self, "_shared_runner", None), "vocab_size", 0) or 0
        )
        if token < 0 or (vocab_size > 0 and token >= vocab_size):
            raise RuntimeError(
                "GGUF decode produced an invalid token: "
                f"request_id={row.request_id} token={token} vocab={vocab_size} "
                f"position={slot.seq_position} "
                f"kv_attention_source={getattr(slot.session, 'kv_attention_source', None)} "
                f"kv_base_row={_gguf_device_kv_contiguous_base_row(slot.session)}"
            )
        slot.generated_ids.append(token)
        slot.prev_token = token
        slot.seq_position += 1
        finish_request = row.sampling_request or row.request
        slot.done = (
            len(slot.generated_ids) >= int(finish_request.max_tokens)
            or _gguf_finished(
                slot.generated_ids,
                self.generator.tokenizer,
                finish_request,
            )
        )

    def _flush_rows(self, rows: Sequence[_GGUFResidentLoopRow]) -> None:
        row_tuple = tuple(rows)
        self._close_packed_decode_graphs(row_tuple)
        slots = [row.slot for row in row_tuple if row.slot is not None]
        if slots:
            flush_packed_decode_owners(slots)

    def _flush_row_owner(self, row: _GGUFResidentLoopRow) -> None:
        slot = row.slot
        if slot is None or slot.packed_decode_owner is None:
            return
        owner = slot.packed_decode_owner
        related_rows = [
            candidate_row
            for candidate_row in self._rows.values()
            for candidate in (candidate_row.slot,)
            if candidate is not None and candidate.packed_decode_owner is owner
        ]
        all_done = bool(related_rows) and all(
            candidate.slot is not None and candidate.slot.done
            for candidate in related_rows
        )
        self._close_packed_decode_graphs(
            related_rows,
            flush_state=not all_done,
        )
        concrete = [
            candidate.slot for candidate in related_rows if candidate.slot is not None
        ]
        if all_done:
            # No session survives this physical group, so packed scratch state
            # has no future consumer. Closing the graph and invalidating the
            # owner's deferred binding is sufficient; scattering every layer
            # back to sessions only to reset them immediately adds a terminal
            # GPU synchronization.
            discard = getattr(owner, "discard_packed_decode_state", None)
            if not callable(discard):
                raise RuntimeError("GGUF packed decode owner cannot discard terminal state")
            discard()
            for slot in concrete:
                slot.packed_decode_owner = None
            return
        flush_packed_decode_owners(concrete)

    def _flush_all_packed_owners(self) -> None:
        rows = [row for row in self._rows.values() if row.slot is not None]
        self._close_packed_decode_graphs(rows)
        slots = [row.slot for row in rows if row.slot is not None]
        if slots:
            flush_packed_decode_owners(slots)

    def _stream_token_text(self, request_id: int, token_id: int, *, final: bool) -> str:
        # Speculative events can arrive after reclaim removed the row. Keep the
        # decoder alongside the published samples, not on the resident slot.
        decoders = getattr(self, "_stream_decoders", None)
        if decoders is None:
            self._stream_decoders = decoders = {}
        decoder = decoders.get(request_id)
        if decoder is None:
            row = getattr(self, "_rows", {}).get(request_id)
            request = (row.sampling_request or row.request) if row is not None else None
            decoder = decoders[request_id] = _GGUFStreamDecoder(
                self.generator.tokenizer,
                suppress_after_special=True,
                ignore_eos=bool(request is not None and request.ignore_eos),
            )
        text = decoder.feed(token_id, final=final)
        if final:
            decoders.pop(request_id, None)
        return text

    def decorate_speculative_stream_events(
        self,
        events: Sequence[GeneratedTokenEvent],
    ) -> tuple[GeneratedTokenEvent, ...]:
        """Attach tokenizer-owned text to canonical speculative token events."""

        decorated: list[GeneratedTokenEvent] = []
        for event in events:
            chunk = event.stream_chunk
            if chunk is None:
                decorated.append(event)
                continue
            text = self._stream_token_text(
                int(event.request_id), int(event.token_id), final=event.finished
            )
            token_logprob = self._take_cycle_token_logprob(
                int(event.request_id),
                int(event.token_id),
            )
            decorated.append(
                replace(
                    event,
                    stream_chunk=replace(
                        chunk,
                        text=text,
                        token_logprobs=(
                            chunk.token_logprobs
                            if token_logprob is None
                            else (token_logprob,)
                        ),
                    ),
                )
            )
        return tuple(decorated)

    def _take_cycle_token_logprob(
        self,
        request_id: int,
        token_id: int,
    ) -> TokenLogprob | None:
        """Consume the recorded metadata for one published token, if any.

        Returns ``None`` when the route recorded nothing for that token, so the
        caller keeps whatever metadata the scheduler already put on the chunk.
        """

        pending = self._cycle_token_samples.get(int(request_id))
        if not pending:
            return None
        for index, sample in enumerate(pending):
            if int(sample.token_id) != int(token_id):
                continue
            del pending[index]
            if not pending:
                self._cycle_token_samples.pop(int(request_id), None)
            return _gguf_token_logprob(self.generator.tokenizer, sample)
        return None

    def _native_stream_chunk(self, row: _GGUFResidentLoopRow) -> GenerationStreamChunk:
        slot = row.slot
        if slot is None or not slot.generated_ids:
            raise RuntimeError("GGUF resident model row has no token to stream")
        generated_ids = tuple(int(token) for token in slot.generated_ids)
        request = row.sampling_request or row.request
        sample = (
            row.samples[-1]
            if row.samples and len(row.samples) == len(generated_ids)
            else None
        )
        timing = dict(slot.timing)
        # Resident MTP2 publishes per-request counts in
        # diagnostics.specdec2_mtp2 for both streaming and blocking chunks.
        # Scalar ``mtp_*`` timing remains a legacy-provider fallback, not a
        # second copy of these counters.
        execution_path = (
            "gguf_specdec2_mtp2"
            if row.mtp2_cycles > 0
            else (
                "gguf_packed_ar_native_sampler_decode"
                if row.native_sampler
                else (
                    "gguf_packed_ar_host_sampler_decode"
                    if row.native_sampled
                    else "gguf_packed_ar_server_decode"
                )
            )
        )
        return GenerationStreamChunk(
            text=self._stream_token_text(
                int(row.request_id), generated_ids[-1], final=slot.done
            ),
            token_logprobs=(
                _gguf_stream_token_logprobs(self.generator.tokenizer, sample, request)
                if sample is not None
                else ()
            ),
            finish_details=(
                _gguf_finish_details(
                    generated_ids,
                    self.generator.tokenizer,
                    request,
                    row.sampling_state,
                    sampler_plan=row.sampler_plan,
                )
                if slot.done
                else None
            ),
            telemetry=_gguf_telemetry(
                row.prompt_ids,
                generated_ids,
                request,
                row_index=row.row_index,
                request_id=str(row.request_id),
                sampling_state=row.sampling_state,
                phase=(
                    None
                    if row.sampling_state is not None
                    and row.sampling_state.thinking_budget is not None
                    else "answer"
                ),
                forced_sample=sample,
                full_vocab_logits_d2h=row.full_vocab_logits_d2h,
                logits_d2h_bytes=row.logits_d2h_bytes,
                execution_path=execution_path,
                native_compact_prefill=slot.native_compact_prefill,
                native_caware_decode=slot.native_decode_steps > 0,
                serial_decode_fallback=slot.serial_decode_steps > 0,
                native_sampler_rows=row.native_sampler,
                timing=timing,
                sampler_plan=row.sampler_plan,
                diagnostics=self._request_diagnostics(
                    row,
                    include_kv_layout=slot.done,
                ),
            ),
            generated_token_ids=generated_ids if slot.done else None,
        )

    def _native_output(
        self,
        row: _GGUFResidentLoopRow,
        completed: CompletedRequest,
    ) -> GenerationOutput:
        slot = row.slot
        if slot is None:
            return self._empty_output(row, completed)
        generated_ids = tuple(int(token) for token in slot.generated_ids)
        request = row.sampling_request or row.request
        timing = dict(slot.timing)
        timing["request_total_ms"] = _timing_ms_since(row.submitted_at)
        finish_details = (
            completed.finish_details
            if completed.finish_reason in {"cancel", "disconnect", "timeout"}
            else _gguf_finish_details(
                generated_ids,
                self.generator.tokenizer,
                request,
                row.sampling_state,
                sampler_plan=row.sampler_plan,
            )
        )
        # Speculative outputs have token IDs but no per-token SampleResult.
        # A prefill-only sample list must not truncate the visible completion.
        token_logprobs = tuple(
            _gguf_token_logprob(self.generator.tokenizer, sample)
            for sample in row.samples
        ) if len(row.samples) == len(generated_ids) else ()
        execution_path = (
            "gguf_specdec2_mtp2"
            if row.mtp2_cycles > 0
            else (
                "gguf_packed_ar_native_sampler_decode"
                if row.native_sampler
                else (
                    "gguf_packed_ar_host_sampler_decode"
                    if row.native_sampled
                    else "gguf_packed_ar_server_decode"
                )
            )
        )
        if row.mtp2_candidate_budget > 0:
            timing.update(
                {
                    "specdec2_mtp2_prompt_streaming": float(
                        row.mtp2_prompt_streaming
                    ),
                    "specdec2_mtp2_prompt_prime_rows": float(
                        row.mtp2_prompt_prime_rows
                    ),
                    "specdec2_mtp2_prompt_reused_rows": float(
                        len(row.prompt_ids) - row.mtp2_prompt_prime_rows
                    ),
                    "specdec2_mtp2_prompt_carried_bytes": float(
                        row.mtp2_prompt_carried_bytes
                    ),
                }
            )
        if row.mtp2_cycles > 0:
            # Counts live in diagnostics.specdec2_mtp2; only non-duplicate
            # phase fields are mirrored into timing.
            timing.update(
                {
                    "specdec2_mtp2_cycles": float(row.mtp2_cycles),
                    "specdec2_mtp2_proposal_ms": float(row.mtp2_proposal_ms),
                    "specdec2_mtp2_target_ms": float(row.mtp2_target_ms),
                    "specdec2_mtp2_provider_update_ms": float(
                        row.mtp2_provider_update_ms
                    ),
                    "specdec2_mtp2_accept_ms": float(row.mtp2_accept_ms),
                    "specdec2_mtp2_target_readback_ms": float(
                        row.mtp2_target_readback_ms
                    ),
                    "specdec2_mtp2_accept_upload_ms": float(
                        row.mtp2_accept_upload_ms
                    ),
                    "specdec2_mtp2_accept_tail_ms": float(
                        row.mtp2_accept_tail_ms
                    ),
                    "specdec2_mtp2_accept_enqueue_ms": float(
                        row.mtp2_accept_enqueue_ms
                    ),
                    "specdec2_mtp2_selected_commit_ms": float(
                        row.mtp2_selected_commit_ms
                    ),
                    "specdec2_mtp2_candidate_readback_ms": float(
                        row.mtp2_candidate_readback_ms
                    ),
                    "specdec2_mtp2_k0_catchups": float(row.mtp2_k0_catchups),
                    "specdec2_mtp2_ngram_lookup_calls": float(
                        row.mtp2_ngram_lookup_calls
                    ),
                    "specdec2_mtp2_ngram_lookup_hits": float(
                        row.mtp2_ngram_lookup_hits
                    ),
                    "specdec2_mtp2_ngram_cycles": float(row.mtp2_ngram_cycles),
                    "specdec2_mtp2_ngram_probed_tokens": float(
                        row.mtp2_ngram_probed_tokens
                    ),
                    "specdec2_mtp2_ngram_accepted_tokens": float(
                        row.mtp2_ngram_accepted_tokens
                    ),
                    "specdec2_mtp2_recoverable_failures": float(
                        row.mtp2_recoverable_failures
                    ),
                }
            )
        return GenerationOutput(
            text=self.generator.tokenizer.decode(generated_ids),
            token_logprobs=token_logprobs,
            generated_token_ids=generated_ids,
            finish_details=finish_details,
            telemetry=_gguf_telemetry(
                row.prompt_ids,
                generated_ids,
                request,
                row_index=row.row_index,
                request_id=str(row.request_id),
                sampling_state=row.sampling_state,
                forced_sample=row.samples[-1] if row.samples else None,
                full_vocab_logits_d2h=row.full_vocab_logits_d2h,
                logits_d2h_bytes=row.logits_d2h_bytes,
                execution_path=execution_path,
                native_compact_prefill=slot.native_compact_prefill,
                native_caware_decode=slot.native_decode_steps > 0,
                serial_decode_fallback=slot.serial_decode_steps > 0,
                native_sampler_rows=row.native_sampler,
                timing=timing,
                sampler_plan=row.sampler_plan,
                diagnostics=self._request_diagnostics(row),
            ),
        )

    def _empty_output(
        self,
        row: _GGUFResidentLoopRow,
        completed: CompletedRequest | None,
    ) -> GenerationOutput:
        finish_details = (
            completed.finish_details
            if completed is not None and completed.finish_reason in {"cancel", "disconnect", "timeout"}
            else _gguf_finish_details((), self.generator.tokenizer, row.request)
        )
        return GenerationOutput(
            text="",
            generated_token_ids=(),
            finish_details=finish_details,
            telemetry=_gguf_telemetry(
                row.prompt_ids,
                (),
                row.request,
                row_index=row.row_index,
                request_id=str(row.request_id),
                execution_path="gguf_resident_model_loop",
                native_compact_prefill=False,
                native_caware_decode=False,
                serial_decode_fallback=False,
                native_sampler_rows=False,
                timing={
                    "tokenize_ms": float(row.tokenize_ms),
                    "prompt_encode_ms": float(row.prompt_encode_ms),
                    "render_ms": float(row.render_ms),
                    "admission_prepare_ms": float(row.admission_prepare_ms),
                    "request_total_ms": _timing_ms_since(row.submitted_at),
                },
                diagnostics=self._request_diagnostics(row),
            ),
        )

    def _execution_metadata(self, row: _GGUFResidentLoopRow) -> dict[str, Any]:
        slot = row.slot
        return {
            "native_greedy": bool(row.native_greedy),
            "native_sampled": bool(row.native_sampled),
            "native_sampler": bool(row.native_sampler),
            "native_compact_prefill": bool(slot is not None and slot.native_compact_prefill),
            "native_decode_steps": 0 if slot is None else int(slot.native_decode_steps),
            "native_c1_decode_steps": (
                0 if slot is None else int(slot.native_c1_decode_steps)
            ),
            "serial_decode_fallback": bool(
                slot is not None and slot.serial_decode_steps > 0
            ),
            "specdec2_mtp2_used": bool(row.mtp2_cycles > 0),
            "specdec2_mtp2_prompt_streaming": bool(row.mtp2_prompt_streaming),
            "specdec2_mtp2_prompt_prime_rows": int(row.mtp2_prompt_prime_rows),
            "specdec2_mtp2_prompt_carried_bytes": int(
                row.mtp2_prompt_carried_bytes
            ),
            "specdec2_mtp2_prompt_fallback_reason": row.mtp2_prompt_fallback_reason,
            "specdec2_mtp2_cycles": int(row.mtp2_cycles),
            "specdec2_mtp2_candidate_counts": list(row.mtp2_candidate_counts),
            "specdec2_mtp2_accepted_counts": list(row.mtp2_accepted_counts),
            "specdec2_mtp2_proposal_ms": float(row.mtp2_proposal_ms),
            "specdec2_mtp2_target_ms": float(row.mtp2_target_ms),
            "specdec2_mtp2_provider_update_ms": float(
                row.mtp2_provider_update_ms
            ),
            "specdec2_mtp2_accept_ms": float(row.mtp2_accept_ms),
            "specdec2_mtp2_target_readback_ms": float(row.mtp2_target_readback_ms),
            "specdec2_mtp2_accept_upload_ms": float(row.mtp2_accept_upload_ms),
            "specdec2_mtp2_accept_tail_ms": float(row.mtp2_accept_tail_ms),
            "specdec2_mtp2_accept_enqueue_ms": float(row.mtp2_accept_enqueue_ms),
            "specdec2_mtp2_selected_commit_ms": float(
                row.mtp2_selected_commit_ms
            ),
            "specdec2_mtp2_candidate_readback_ms": float(
                row.mtp2_candidate_readback_ms
            ),
            "specdec2_mtp2_k0_catchups": int(row.mtp2_k0_catchups),
            "specdec2_mtp2_ngram_lookup_calls": int(
                row.mtp2_ngram_lookup_calls
            ),
            "specdec2_mtp2_ngram_lookup_hits": int(
                row.mtp2_ngram_lookup_hits
            ),
            "specdec2_mtp2_ngram_cycles": int(row.mtp2_ngram_cycles),
            "specdec2_mtp2_ngram_probed_tokens": int(
                row.mtp2_ngram_probed_tokens
            ),
            "specdec2_mtp2_ngram_accepted_tokens": int(
                row.mtp2_ngram_accepted_tokens
            ),
            "specdec2_mtp2_proposal_batch_calls": int(
                row.mtp2_proposal_batch_calls
            ),
            "specdec2_mtp2_proposal_physical_rows": list(
                row.mtp2_proposal_physical_rows
            ),
            "specdec2_mtp2_target_batch_calls": int(row.mtp2_target_batch_calls),
            "specdec2_mtp2_target_physical_rows": list(
                row.mtp2_target_physical_rows
            ),
            "specdec2_mtp2_target_pass_ms": list(row.mtp2_target_pass_ms),
            "specdec2_mtp2_target_pass_start_ns": list(
                row.mtp2_target_pass_start_ns
            ),
            "specdec2_mtp2_target_pass_end_ns": list(row.mtp2_target_pass_end_ns),
            "specdec2_mtp2_cycle_profile_start_ns": list(
                row.mtp2_cycle_profile_start_ns
            ),
            "specdec2_mtp2_cycle_profile_end_ns": list(
                row.mtp2_cycle_profile_end_ns
            ),
            "specdec2_mtp2_accept_pass_ms": list(row.mtp2_accept_pass_ms),
            "specdec2_mtp2_provider_update_pass_ms": list(
                row.mtp2_provider_update_pass_ms
            ),
            "specdec2_mtp2_candidate_device_handoffs": int(
                row.mtp2_candidate_device_handoffs
            ),
            "specdec2_mtp2_candidate_d2h_after_target": int(
                row.mtp2_candidate_d2h_after_target
            ),
            "specdec2_mtp2_device_chain_oracle_trace": copy.deepcopy(
                row.mtp2_device_chain_oracle_trace
            ),
            "specdec2_mtp2_device_accept_calls": int(
                row.mtp2_device_accept_calls
            ),
            "specdec2_mtp2_selected_commit_batch_calls": int(
                row.mtp2_selected_commit_batch_calls
            ),
            "specdec2_mtp2_execution_routes": list(row.mtp2_execution_routes),
            "specdec2_mtp2_recoverable_failures": int(
                row.mtp2_recoverable_failures
            ),
            "specdec2_mtp2_failure_reasons": list(row.mtp2_failure_reasons),
            "prefix_eligible": bool(row.prefix_eligible),
            "prefix_lookup": bool(row.prefix_lookup),
            "prefix_matched_tokens": int(row.prefix_matched_tokens),
            "prefix_reused_tokens": int(row.prefix_reused_tokens),
            "prefix_source_request_id": row.prefix_source_request_id,
            "prefix_source_kind": row.prefix_source_kind,
            "prefix_state_clone_bytes": int(row.prefix_state_clone_bytes),
            "prefix_snapshot_hit": bool(row.prefix_snapshot_hit),
            "prefix_admission_fallback": bool(row.prefix_admission_fallback),
            "prefix_fallback_reason": row.prefix_fallback_reason,
        }


def _select_from_gguf_logits(
    result: Any,
    request: GenerationRequest,
    state: RowSamplingState,
    tokenizer: Qwen35GGUFTokenizer | None = None,
):
    logits = getattr(result, "logits", None)
    if logits is None:
        raise RuntimeError("GGUF sampled generation requires logits from the resident session")
    return select_token(
        logits.reshape(-1),
        request,
        state,
        token_text_for_id=(
            None
            if tokenizer is None
            else lambda token_id: tokenizer.decode([int(token_id)])
        ),
    )


def _gguf_logits_d2h_metadata(result: Any) -> tuple[bool | None, int | None]:
    logits = getattr(result, "logits", None)
    if logits is None:
        return None, None
    size = getattr(logits, "size", None)
    itemsize = getattr(getattr(logits, "dtype", None), "itemsize", None)
    try:
        if int(size) > 0 and int(itemsize) > 0:
            return True, int(size) * int(itemsize)
    except (TypeError, ValueError):
        pass
    shape = getattr(logits, "shape", None)
    if shape:
        try:
            vocab_size = int(shape[-1])
        except (TypeError, ValueError):
            return True, None
        if vocab_size > 0:
            return True, vocab_size * 4
    return True, None


def _request_with_tokenizer_eos(
    request: GenerationRequest,
    tokenizer: Qwen35GGUFTokenizer,
) -> GenerationRequest:
    if request.eos_token_id is not None:
        return request
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        return request
    return replace(request, eos_token_id=int(eos_token_id))


def _gguf_row_sampling_state(
    request: GenerationRequest,
    prompt_ids: list[int],
    *,
    row_index: int,
) -> RowSamplingState:
    return RowSamplingState(
        prompt_tokens=tuple(int(token) for token in prompt_ids),
        seed=row_seed_for_index(request, row_index),
        row_index=row_index,
        stop_token_sequences=request.stop_token_sequences,
        forced_tokens_pending=request.forced_tokens_pending,
        forced_token_reason=request.forced_token_reason,
        post_thinking_forced_tokens_pending=request.post_thinking_forced_tokens_pending,
        post_thinking_forced_token_reason=request.post_thinking_forced_token_reason,
        force_sequence_completion_token_sequences=request.force_sequence_completion_token_sequences,
        force_sequence_completion_reason=request.force_sequence_completion_reason,
        json_object_close_forcing=request.json_object_close_forcing,
        tool_call_constraint=request.tool_call_constraint,
        thinking_budget=thinking_budget_state_from_params(request),
    )


def _gguf_generation_output(
    tokenizer: Qwen35GGUFTokenizer,
    samples,
    *,
    finish_details: FinishDetails,
    telemetry: GenerationTelemetry | None = None,
) -> GenerationOutput:
    token_logprobs = tuple(_gguf_token_logprob(tokenizer, sample) for sample in samples)
    return GenerationOutput(
        text=tokenizer.decode(tuple(token.token_id for token in token_logprobs)),
        token_logprobs=token_logprobs,
        generated_token_ids=tuple(token.token_id for token in token_logprobs),
        finish_details=finish_details,
        telemetry=telemetry,
    )


def _with_batch_timing_ownership(
    outputs: list[GenerationOutput],
    *,
    batch_id: str,
) -> list[GenerationOutput]:
    """Mark copied group timing once while preserving every row's decode state."""

    group_rows = len(outputs)
    owned_outputs: list[GenerationOutput] = []
    for output_index, output in enumerate(outputs):
        telemetry = output.telemetry
        if telemetry is None or telemetry.timing is None:
            owned_outputs.append(output)
            continue
        owned_outputs.append(
            replace(
                output,
                telemetry=replace(
                    telemetry,
                    timing_scope="batch",
                    batch_id=batch_id,
                    group_rows=group_rows,
                    timing_owner=output_index == 0,
                ),
            )
        )
    return owned_outputs


def _gguf_stream_token_logprobs(
    tokenizer: Qwen35GGUFTokenizer,
    sample: Any,
    request: GenerationRequest,
) -> tuple[TokenLogprob, ...]:
    if not request.logprobs and int(request.top_logprobs) <= 0:
        return ()
    return (_gguf_token_logprob(tokenizer, sample),)


def _gguf_token_logprob(tokenizer: Qwen35GGUFTokenizer, sample: Any) -> TokenLogprob:
    return TokenLogprob(
        token_id=sample.token_id,
        token_text=_gguf_token_text(tokenizer, sample),
        logprob=sample.logprob,
        top_logprobs=tuple(
            (token_id, tokenizer.decode([int(token_id)]), logprob)
            for token_id, logprob in sample.top_logprobs
        ),
    )


def _gguf_token_text(tokenizer: Qwen35GGUFTokenizer, sample: Any) -> str:
    token_text = getattr(sample, "token_text", None)
    if token_text is not None:
        return str(token_text)
    return tokenizer.decode([int(sample.token_id)])


def _gguf_last_batch_generation(
    tokenizer: Qwen35GGUFTokenizer,
    request: GenerationRequest,
    plan: Any,
    prompt_rows_by_request: dict[int, list[int]],
    generated_ids_by_request: dict[int, list[int]],
    token_logprobs_by_request: dict[int, list[TokenLogprob]],
    *,
    outputs: tuple[GenerationOutput, ...],
    execution_path: str | None = None,
    native_batch: bool = False,
    native_compact_prefill: bool = False,
    native_decode_steps: int = 0,
    native_c1_decode_steps: int = 0,
    native_caware_decode: bool = False,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool = False,
    execution_paths: dict[str, str] | None = None,
    scheduling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request_ids = tuple(range(len(outputs)))
    path = (
        "gguf_native_continuous_decode"
        if native_batch
        else execution_path or _gguf_execution_path(plan)
    )
    prompt_lengths = [len(prompt_rows_by_request.get(request_id, ())) for request_id in request_ids]
    decode_steps = max((len(generated_ids_by_request.get(request_id, ())) for request_id in request_ids), default=0)
    native_caware_decode = bool(native_caware_decode or native_batch)
    native_sampler_rows = bool(native_sampler_rows or native_batch)
    serial_fallback = (
        False
        if native_batch
        else len(request_ids) > 1 if serial_decode_fallback is None else bool(serial_decode_fallback)
    )
    payload: dict[str, Any] = {
        "path": path,
        "batch_size": len(request_ids),
        "request_ids": list(request_ids),
        "prompt_lengths": prompt_lengths,
        "decode_steps": decode_steps,
        "native_decode_steps": int(native_decode_steps),
        "native_c1_decode_steps": int(native_c1_decode_steps),
        "serial_decode_fallback": serial_fallback,
        "native_compact_prefill": bool(native_compact_prefill),
        "native_caware_decode": native_caware_decode,
        "native_sampler_rows": native_sampler_rows,
        "throughput_claim_eligible": bool(native_batch and native_decode_steps > 0),
        "sampler_plan_metadata": [
            {
                "active_processors": list(plan.active_processors),
                "sampler_fast_path_blockers": list(plan.fast_path_blockers),
                "native_gpu_available": bool(plan.native_gpu_available or native_batch),
                **(
                    {"sampler_fallback_reason": plan.fallback_reason}
                    if plan.fallback_reason is not None
                    else {}
                ),
                "sampler_mode": plan.mode.value,
            }
            for _request_id in request_ids
        ],
    }
    if execution_paths:
        payload["native_execution_paths"] = dict(execution_paths)
    if scheduling:
        payload["continuous_scheduler"] = dict(scheduling)
    payload["scheduler_token_chunks"] = _gguf_scheduler_token_chunks(
        request_ids,
        prompt_rows_by_request,
        generated_ids_by_request,
        token_logprobs_by_request,
        tokenizer=tokenizer,
        request=request,
        plan=plan,
        execution_path=path,
        native_compact_prefill=bool(native_compact_prefill),
        native_caware_decode=native_caware_decode,
        serial_decode_fallback=serial_fallback,
        native_sampler_rows=native_sampler_rows,
    )
    return payload


def _gguf_mtp_last_batch_generation(
    tokenizer: Qwen35GGUFTokenizer,
    request: GenerationRequest,
    plan: Any,
    prompt_rows_by_request: dict[int, list[int]],
    generated_ids_by_request: dict[int, list[int]],
    token_logprobs_by_request: dict[int, list[TokenLogprob]],
    *,
    outputs: tuple[GenerationOutput, ...],
    cycles_by_request: dict[int, list[dict[str, Any]]],
    resident_slot_count: int = 1,
    target_verify_batching: str | None = None,
) -> dict[str, Any]:
    request_ids = tuple(range(len(outputs)))
    path = "gguf_llama_compat_mtp_server"
    cycles = [cycle for request_id in request_ids for cycle in cycles_by_request.get(request_id, ())]
    total_drafts = sum(int(cycle.get("generated_draft_tokens", 0)) for cycle in cycles)
    total_accepted = sum(int(cycle.get("accepted_draft_tokens", 0)) for cycle in cycles)
    visible_from_cycles = sum(int(cycle.get("visible_output_tokens", 0)) for cycle in cycles)
    mtp_summary = _mtp_cycle_summary(cycles)
    payload: dict[str, Any] = {
        "path": path,
        "batch_size": len(request_ids),
        "request_ids": list(request_ids),
        "prompt_lengths": [len(prompt_rows_by_request.get(request_id, ())) for request_id in request_ids],
        "decode_steps": max((len(generated_ids_by_request.get(request_id, ())) for request_id in request_ids), default=0),
        "native_decode_steps": 0,
        "serial_decode_fallback": False,
        "native_compact_prefill": False,
        "native_caware_decode": False,
        "native_sampler_rows": False,
        "throughput_claim_eligible": False,
        "speculative_mtp": {
            "serving_route": "llama_compat",
            "draft_n_max": 2,
            "target_verify": "bulk_direct_commit",
            "target_verify_batching": target_verify_batching or (
                "per_slot_serial"
                if int(resident_slot_count) > 1
                else "single_slot"
            ),
            "device_chain": True,
            "device_kv_cache": True,
            "resident_slot_count": int(resident_slot_count),
            "scheduler": (
                "resident_slots_phase_serial"
                if int(resident_slot_count) > 1
                else "single_resident_slot"
            ),
            "total_draft_tokens": total_drafts,
            "total_accepted_draft_tokens": total_accepted,
            "accept_per_draft": (total_accepted / total_drafts if total_drafts > 0 else 0.0),
            "visible_output_tokens_from_cycles": visible_from_cycles,
            "target_verify_rows": mtp_summary["linear_state_captured_rows"],
            "direct_cycles": mtp_summary["direct_cycles"],
            "full_accept_cycles": mtp_summary["full_accept_cycles"],
            "partial_accept_cycles": mtp_summary["partial_accept_cycles"],
            "reject_cycles": mtp_summary["reject_cycles"],
            "full_accept_rate": mtp_summary["full_accept_rate"],
            "accepted_draft_tokens_histogram": mtp_summary["accepted_draft_tokens_histogram"],
            "cycle_shape_histogram": mtp_summary["cycle_shape_histogram"],
            "linear_state_captured_rows": mtp_summary["linear_state_captured_rows"],
            "linear_state_commit_rows": mtp_summary["linear_state_commit_rows"],
            "linear_state_extra_rows": mtp_summary["linear_state_extra_rows"],
            "hidden_seed_captured_rows": mtp_summary["hidden_seed_captured_rows"],
            "hidden_seed_needed_rows": mtp_summary["hidden_seed_needed_rows"],
            "hidden_seed_extra_rows": mtp_summary["hidden_seed_extra_rows"],
            "cycles_by_request": {
                str(request_id): list(cycles_by_request.get(request_id, ()))
                for request_id in request_ids
            },
        },
        "sampler_plan_metadata": [
            {
                "active_processors": list(plan.active_processors),
                "sampler_fast_path_blockers": list(plan.fast_path_blockers),
                "native_gpu_available": False,
                **(
                    {"sampler_fallback_reason": plan.fallback_reason}
                    if plan.fallback_reason is not None
                    else {}
                ),
                "sampler_mode": plan.mode.value,
            }
            for _request_id in request_ids
        ],
    }
    payload["scheduler_token_chunks"] = _gguf_scheduler_token_chunks(
        request_ids,
        prompt_rows_by_request,
        generated_ids_by_request,
        token_logprobs_by_request,
        tokenizer=tokenizer,
        request=request,
        plan=plan,
        execution_path=path,
    )
    return payload


def _gguf_execution_path(plan: Any) -> str:
    if plan.mode is SamplingMode.GREEDY_FAST:
        return "gguf_serial_greedy_decode"
    return "gguf_serial_host_sampler_decode"


def _gguf_scheduler_token_chunks(
    request_ids: tuple[int, ...],
    prompt_rows_by_request: dict[int, list[int]],
    generated_ids_by_request: dict[int, list[int]],
    token_logprobs_by_request: dict[int, list[TokenLogprob]],
    *,
    tokenizer: Qwen35GGUFTokenizer,
    request: GenerationRequest,
    plan: Any,
    execution_path: str,
    native_compact_prefill: bool = False,
    native_caware_decode: bool = False,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool = False,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    serial_fallback = len(request_ids) > 1 if serial_decode_fallback is None else bool(serial_decode_fallback)
    for request_id in request_ids:
        generated_ids = generated_ids_by_request.get(request_id, [])
        token_logprobs = token_logprobs_by_request.get(request_id, [])
        prefix: list[int] = []
        for token_index, token_id in enumerate(generated_ids):
            prefix.append(int(token_id))
            final = token_index == len(generated_ids) - 1
            token_logprob = token_logprobs[token_index] if token_index < len(token_logprobs) else None
            token_text = (
                token_logprob.token_text
                if token_logprob is not None
                else tokenizer.decode([int(token_id)])
            )
            chunk = GenerationStreamChunk(
                text=token_text,
                token_logprobs=(
                    (token_logprob,)
                    if token_logprob is not None and (request.logprobs or int(request.top_logprobs) > 0)
                    else ()
                ),
                finish_details=(
                    _gguf_finish_details(prefix, tokenizer, request)
                    if final
                    else None
                ),
                telemetry=_gguf_telemetry(
                    prompt_rows_by_request.get(request_id, []),
                    prefix,
                    request,
                    row_index=request_id,
                    request_id=str(request_id),
                    phase="answer",
                    execution_path=execution_path,
                    native_compact_prefill=bool(native_compact_prefill),
                    native_caware_decode=bool(native_caware_decode),
                    serial_decode_fallback=serial_fallback,
                    native_sampler_rows=bool(native_sampler_rows),
                    sampler_plan=plan,
                ),
                generated_token_ids=tuple(prefix) if final else None,
            )
            chunks.append(_gguf_scheduler_token_chunk_payload(request_id, token_index, int(token_id), chunk))
    return chunks


def _gguf_scheduler_token_chunk_payload(
    request_id: int,
    token_index: int,
    token_id: int,
    chunk: GenerationStreamChunk,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_id": int(request_id),
        "token_index": int(token_index),
        "token_id": int(token_id),
        "finished": chunk.finish_details is not None,
        "chunk": {"text": chunk.text},
    }
    if chunk.token_logprobs:
        payload["chunk"]["token_logprobs"] = [
            {
                "token_id": token.token_id,
                "token_text": token.token_text,
                "logprob": token.logprob,
                "top_logprobs": [
                    {"token_id": top_id, "token_text": top_text, "logprob": top_logprob}
                    for top_id, top_text, top_logprob in token.top_logprobs
                ],
            }
            for token in chunk.token_logprobs
        ]
    if chunk.finish_details is not None:
        payload["chunk"]["finish_details"] = chunk.finish_details.to_json_dict()
    if chunk.generated_token_ids is not None:
        payload["chunk"]["generated_token_ids"] = list(chunk.generated_token_ids)
    if chunk.telemetry is not None:
        payload["chunk"]["telemetry"] = chunk.telemetry.to_json_dict()
    return payload


def _gguf_queue_json_object_close_if_needed(
    state: RowSamplingState,
    tokenizer: Qwen35GGUFTokenizer,
    token_text: str,
    *,
    remaining_tokens: int,
) -> None:
    state.observe_text_for_json_object_close(
        token_text,
        remaining_tokens=remaining_tokens,
        encode_text=lambda text: tuple(int(token) for token in tokenizer.encode(str(text))),
    )


def _gguf_telemetry(
    prompt_ids: list[int] | tuple[int, ...],
    generated_ids: list[int] | tuple[int, ...],
    request: GenerationRequest,
    *,
    row_index: int,
    request_id: str | None = None,
    sampling_state: RowSamplingState | None = None,
    phase: str | None = None,
    forced_sample: Any | None = None,
    full_vocab_logits_d2h: bool | None = None,
    logits_d2h_bytes: int | None = None,
    execution_path: str | None = None,
    native_compact_prefill: bool | None = None,
    native_caware_decode: bool | None = None,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool | None = None,
    timing: dict[str, float] | None = None,
    timing_scope: str | None = None,
    batch_id: str | None = None,
    group_rows: int | None = None,
    timing_owner: bool | None = None,
    sampler_plan: Any | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> GenerationTelemetry:
    if timing is not None and timing_scope is None:
        timing_scope = "choice"
        group_rows = 1 if group_rows is None else int(group_rows)
        timing_owner = True if timing_owner is None else bool(timing_owner)
    plan = _gguf_sampler_plan(request) if sampler_plan is None else sampler_plan
    state_payload = _gguf_decode_state_from_sampling_state(sampling_state)
    forced_token_id, forced_token_reason, forced_tokens_remaining = _gguf_forced_token_metadata(forced_sample)
    return GenerationTelemetry.from_decode_counts(
        request_id=request_id,
        row_index=row_index,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated_ids),
        phase=phase or state_payload.get("phase", "done"),
        reasoning_tokens=int(state_payload.get("reasoning_tokens", 0)),
        answer_tokens=int(state_payload.get("answer_tokens", 0)),
        forced_tokens_pending=tuple(state_payload.get("forced_tokens_pending", ())),
        forced_token_id=forced_token_id,
        forced_token_reason=forced_token_reason,
        forced_tokens_remaining=forced_tokens_remaining,
        post_thinking_forced_tokens_pending=tuple(state_payload.get("post_thinking_forced_tokens_pending", ())),
        post_thinking_forced_token_reason=state_payload.get("post_thinking_forced_token_reason"),
        force_sequence_completion_token_sequences=tuple(
            tuple(sequence) for sequence in state_payload.get("force_sequence_completion_token_sequences", ())
        ),
        force_sequence_completion_reason=state_payload.get("force_sequence_completion_reason"),
        budget_pressure=state_payload.get("budget_pressure"),
        sampler_mode=plan.mode.value,
        stop_suffix_state=_gguf_stop_suffix_state(generated_ids, request.stop_token_sequences),
        active_processors=plan.active_processors,
        sampler_fast_path_blockers=plan.fast_path_blockers,
        sampler_fallback_reason=plan.fallback_reason,
        full_vocab_logits_d2h=full_vocab_logits_d2h,
        logits_d2h_bytes=logits_d2h_bytes,
        execution_path=execution_path,
        native_compact_prefill=native_compact_prefill,
        native_caware_decode=native_caware_decode,
        serial_decode_fallback=serial_decode_fallback,
        native_sampler_rows=native_sampler_rows,
        timing=timing,
        timing_scope=timing_scope,
        batch_id=batch_id,
        group_rows=group_rows,
        timing_owner=timing_owner,
        diagnostics=diagnostics,
    )


def _gguf_forced_token_metadata(sample: Any | None) -> tuple[int | None, str | None, int | None]:
    if sample is None or not bool(getattr(sample, "forced", False)):
        return None, None, None
    return (
        int(getattr(sample, "token_id")),
        None if getattr(sample, "forced_reason", None) is None else str(getattr(sample, "forced_reason")),
        max(0, int(getattr(sample, "forced_tokens_remaining", 0))),
    )


def _gguf_decode_state_from_sampling_state(state: RowSamplingState | None) -> dict[str, Any]:
    if state is None:
        return {}
    payload: dict[str, Any] = {}
    if state.forced_tokens:
        payload["forced_tokens_pending"] = state.forced_tokens
    if state.post_thinking_forced_tokens_pending.pending_tokens:
        payload["post_thinking_forced_tokens_pending"] = state.post_thinking_forced_tokens_pending.pending_tokens
    if state.post_thinking_forced_token_reason is not None:
        payload["post_thinking_forced_token_reason"] = state.post_thinking_forced_token_reason
    if state.force_sequence_completion_token_sequences:
        payload["force_sequence_completion_token_sequences"] = state.force_sequence_completion_token_sequences
    if state.force_sequence_completion_reason is not None:
        payload["force_sequence_completion_reason"] = state.force_sequence_completion_reason
    budget = state.thinking_budget
    if budget is None:
        return payload
    payload["phase"] = str(budget.phase)
    payload["reasoning_tokens"] = int(budget.reasoning_tokens)
    payload["answer_tokens"] = int(budget.answer_tokens)
    forced_reason = getattr(budget.forced_tokens, "reason", None)
    pressure = "hard_close" if forced_reason == "thinking_hard_close" else budget.budget_pressure
    if pressure is not None:
        payload["budget_pressure"] = str(pressure)
    return payload


def _gguf_stop_suffix_state(
    generated_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> dict[str, Any] | None:
    if not stop_token_sequences:
        return None
    payload = token_sequence_state_for_tokens(generated_ids, stop_token_sequences).to_json_dict()
    return payload or None


def _gguf_finished(
    generated_ids: list[int] | tuple[int, ...],
    tokenizer: Qwen35GGUFTokenizer,
    request: GenerationRequest,
) -> bool:
    if not generated_ids:
        return False
    token_id = int(generated_ids[-1])
    eos_token_id = (
        getattr(tokenizer, "eos_token_id", None)
        if request.eos_token_id is None
        else request.eos_token_id
    )
    if (
        not request.ignore_eos
        and eos_token_id is not None
        and token_id == int(eos_token_id)
    ):
        return True
    if token_id in {int(stop_id) for stop_id in request.stop_token_ids}:
        return True
    for sequence in request.stop_token_sequences:
        if len(sequence) <= 0 or len(sequence) > len(generated_ids):
            continue
        if tuple(int(token) for token in generated_ids[-len(sequence) :]) == sequence:
            return True
    return False


def _gguf_finish_details(
    generated_ids: list[int] | tuple[int, ...],
    tokenizer: Qwen35GGUFTokenizer,
    request: GenerationRequest,
    state: RowSamplingState | None = None,
    *,
    sampler_plan: Any | None = None,
) -> FinishDetails:
    details: FinishDetails
    sampler_mode = (
        _sampler_mode_value(request)
        if sampler_plan is None
        else str(sampler_plan.mode.value)
    )
    if generated_ids:
        token_id = int(generated_ids[-1])
        eos_token_id = (
            getattr(tokenizer, "eos_token_id", None)
            if request.eos_token_id is None
            else request.eos_token_id
        )
        if (
            not request.ignore_eos
            and eos_token_id is not None
            and token_id == int(eos_token_id)
        ):
            details = FinishDetails(reason="eos", eos_token_id=token_id, sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
        if token_id in {int(stop_id) for stop_id in request.stop_token_ids}:
            details = FinishDetails(reason="stop", stop_sequence=(token_id,), sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
        sequence = _gguf_stop_sequence_match(generated_ids, request.stop_token_sequences)
        if sequence:
            details = FinishDetails(reason="stop", stop_sequence=sequence, sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
    if len(generated_ids) >= max(0, int(request.max_tokens)):
        details = FinishDetails(reason="length", length_limit=request.max_tokens, sampler_mode=sampler_mode)
        return finish_details_with_sampling_state(details, state)
    details = FinishDetails(reason="stop", sampler_mode=sampler_mode)
    return finish_details_with_sampling_state(details, state)


def _gguf_stop_sequence_match(
    generated_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> tuple[int, ...]:
    return token_sequence_state_for_tokens(generated_ids, stop_token_sequences).matched_sequence


def _sampler_mode_value(request: GenerationRequest) -> str:
    return _gguf_sampler_plan(request).mode.value


def _gguf_sampler_plan(
    request: GenerationRequest,
    *,
    native_gpu_available: bool = False,
):
    native_requested = _native_gpu_sampler_requested()
    return plan_sampler(
        request,
        native_gpu_available=bool(native_gpu_available and native_requested),
        native_gpu_requested=native_requested,
    )


def _gguf_native_sampler_plan_enabled(
    request: GenerationRequest,
    plan: Any,
) -> bool:
    return bool(
        plan.native_gpu_available
        and plan.mode is SamplingMode.GPU_SAMPLE
        and supports_native_gpu_sampling(request)
    )


def _native_gpu_sampler_requested() -> bool:
    value = os.environ.get("HIPENGINE_QWEN35_NATIVE_SAMPLER")
    return value is None or value.strip().lower() not in {"", "0", "false", "no", "off"}


def make_qwen35_gguf_bringup_generator(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    mtp_hot_vocab: str | None = None,
) -> Qwen35GGUFBringupGenerator:
    backend = "hip_gfx1100"
    return Qwen35GGUFBringupGenerator(
        mtp_hot_vocab=mtp_hot_vocab,
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        server_plain_ar_max_active_requests=int(
            backend_package_capability(
                backend,
                "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS",
                4,
            )
        ),
        server_plain_ar_max_active_requests_by_max_sequence_length=dict(
            backend_package_capability(
                backend,
                "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS_BY_MAX_SEQUENCE_LENGTH",
                {},
            )
        ),
    )


def _q4_k_m_single_request_chunk(backend: str, weight_index: GGUFModelInfo) -> int | None:
    single_chunk = backend_package_capability(
        backend, "GGUF_Q4_K_M_SINGLE_REQUEST_MAX_PREFILL_CHUNK_TOKENS", 0,
    )
    overrides = backend_package_capability(
        backend, "GGUF_Q4_K_M_SINGLE_REQUEST_CHUNKS_BY_GEOMETRY", {},
    )
    if overrides and isinstance(weight_index, GGUFModelInfo):
        geometry = GGUFModelGeometry.from_config(qwen35_gguf_config_from_metadata(weight_index))
        single_chunk = overrides.get(geometry, single_chunk)
    return int(single_chunk) or None


def make_qwen35_gguf_q4_k_m_generator_gfx1100(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    mtp_hot_vocab: str | None = None,
) -> Qwen35GGUFBringupGenerator:
    """Create the gfx1100 Q4_K_M generator with the measured fair launch default.

    gfx1151's F4 packet retained the scoped ``fair:256`` default for the same
    (backend-family, quant) shape, and the W7900 Qwen3.8-27B Q4_K_M/BF16-KV
    16K server measured width-4 packed AR decode under fair/burst-1 while the
    protect_decode default serialized concurrent request decodes. The explicit
    env override remains the pin for configurations that must stay on
    protect_decode (the A4 frozen UD-Q4_K_M gates).
    """

    backend = "hip_gfx1100"
    return Qwen35GGUFBringupGenerator(
        mtp_hot_vocab=mtp_hot_vocab,
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        single_request_max_prefill_chunk_tokens=_q4_k_m_single_request_chunk(backend, weight_index),
        engine_loop_config_defaults={
            "prefill_decode_policy": backend_package_capability(
                backend,
                "GGUF_Q4_K_M_PREFILL_DECODE_POLICY",
                "fair",
            ),
            "max_prefill_chunk_tokens": int(
                backend_package_capability(
                    backend,
                    "GGUF_Q4_K_M_MAX_PREFILL_CHUNK_TOKENS",
                    256,
                )
            ),
            "fair_prefill_burst_chunks": int(
                backend_package_capability(
                    backend,
                    "GGUF_Q4_K_M_FAIR_PREFILL_BURST_CHUNKS",
                    1,
                )
            ),
        },
        server_plain_ar_max_active_requests=int(
            backend_package_capability(
                backend,
                "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS",
                4,
            )
        ),
        server_plain_ar_max_active_requests_by_max_sequence_length=dict(
            backend_package_capability(
                backend,
                "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS_BY_MAX_SEQUENCE_LENGTH",
                {},
            )
        ),
    )


def make_qwen35_gguf_ud_q3_k_m_generator(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    mtp_hot_vocab: str | None = None,
) -> Qwen35GGUFBringupGenerator:
    """Select exact fully-bulk prefill and native c>N decode for UD-Q3_K_M."""

    return Qwen35GGUFBringupGenerator(
        mtp_hot_vocab=mtp_hot_vocab,
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend="hip_gfx1100",
        bulk_prefill_attention_mode="bulk",
        prefill_quant="gguf_ud_q3_k_m",
        prefill_attn_aotriton_min_tokens=0,
        native_batch_decode=True,
    )


def make_qwen35_gguf_bringup_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    mtp_hot_vocab: str | None = None,
) -> Qwen35GGUFBringupGenerator:
    return Qwen35GGUFBringupGenerator(
        mtp_hot_vocab=mtp_hot_vocab,
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend="hip_gfx1151",
    )


def make_qwen35_gguf_q4_k_m_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    mtp_hot_vocab: str | None = None,
) -> Qwen35GGUFBringupGenerator:
    """Create the gfx1151 Q4_K_M generator with F4-retained loop defaults."""

    backend = "hip_gfx1151"
    return Qwen35GGUFBringupGenerator(
        mtp_hot_vocab=mtp_hot_vocab,
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        engine_loop_config_defaults={
            "prefill_decode_policy": backend_package_capability(
                backend,
                "GGUF_Q4_K_M_PREFILL_DECODE_POLICY",
                "protect_decode",
            ),
            "max_prefill_chunk_tokens": int(
                backend_package_capability(
                    backend,
                    "GGUF_Q4_K_M_MAX_PREFILL_CHUNK_TOKENS",
                    256,
                )
            ),
            "fair_prefill_burst_chunks": int(
                backend_package_capability(
                    backend,
                    "GGUF_Q4_K_M_FAIR_PREFILL_BURST_CHUNKS",
                    1,
                )
            ),
        },
        single_request_max_prefill_chunk_tokens=_q4_k_m_single_request_chunk(backend, weight_index),
        server_plain_ar_max_active_requests=int(
            backend_package_capability(
                backend,
                "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS",
                4,
            )
        ),
    )


_GGUF_GENERATOR_FACTORIES_BY_BACKEND = {
    "hip_gfx1100": make_qwen35_gguf_bringup_generator,
    "hip_gfx1151": make_qwen35_gguf_bringup_generator_gfx1151,
}
_GGUF_GENERATOR_FACTORY_OVERRIDES = {
    ("hip_gfx1100", "gguf_ud_q3_k_m"): make_qwen35_gguf_ud_q3_k_m_generator,
    ("hip_gfx1100", "gguf_q4_k_m"): make_qwen35_gguf_q4_k_m_generator_gfx1100,
    ("hip_gfx1151", "gguf_q4_k_m"): make_qwen35_gguf_q4_k_m_generator_gfx1151,
}
for _model in ("qwen3_5_gguf", "qwen3_5_moe_gguf"):
    for _quant in (
        "gguf_q4_k_m",
        "gguf_q4_k_s",
        "gguf_q8_0",
        "gguf_q4_1",
        "gguf_ud_q4_k_xl",
        "gguf_ud_q3_k_m",
    ):
        for _backend, _default_factory in _GGUF_GENERATOR_FACTORIES_BY_BACKEND.items():
            register_text_generator(
                model=_model,
                backend=_backend,
                quant=_quant,
                factory=_GGUF_GENERATOR_FACTORY_OVERRIDES.get(
                    (_backend, _quant),
                    _default_factory,
                ),
            )


__all__ = [
    "Qwen35GGUFBringupGenerator",
    "make_qwen35_gguf_bringup_generator",
    "make_qwen35_gguf_bringup_generator_gfx1151",
    "make_qwen35_gguf_ud_q3_k_m_generator",
]
