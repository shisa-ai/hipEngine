"""Staged dense GGUF NextN/MTP2 adapter for the Generation-2 resident owner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import os
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import HipError, HipMemcpyKind
from hipengine.core.hipblaslt import HipblasLtError
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.tensor import Tensor
from hipengine.kernels.backends import backend_package_capability
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
    gguf_rmsnorm_bf16_f32_weight,
)
from hipengine.kernels.policy import GGUFModelGeometry
from hipengine.kernels.hip_gfx1100.speculative.dflash_accept import (
    ACCEPT_PACKED_PAYLOAD_FIELDS,
    build_dflash_accept,
    dflash_accept_chain_i32_packed,
    dflash_greedy_chain_eos_limit_i32,
)
from hipengine.runtime.gguf_target_graph_alias import native_target_graph_alias
from hipengine.kvcache import ClaimLifetime, ResourceClaimSet
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.mtp_sampled_accept import (
    chain_edge_rows,
    chain_token_logprobs,
    observe_published_tokens,
    published_forced_positions,
    row_forced_token_ids,
    row_prefix_states,
    sampled_accept_summary,
)
from hipengine.generation.sampling import (
    constraint_skips_token_text,
    logprobs_requested,
    speculative_sampling_mode,
)
from hipengine.speculative.accounting import (
    PRIMING_SOURCE_ABSENT,
    PRIMING_SOURCE_BUFFERED,
    PRIMING_SOURCE_LIVE,
    PRIMING_SOURCE_RESTORED,
    PROVIDER_ABSENT,
    PROVIDER_DECLINED,
    PROVIDER_PROMPT_BUFFERED,
    PROVIDER_READY,
    record_autoregressive_step,
    record_speculative_outputs,
)
from hipengine.runtime.gguf_linear import (
    mtp_serving_target_use_wmma_prefill,
)
from hipengine.runtime.qwen35_gguf_mtp import (
    Qwen35GGUFTransactionalVerifier,
    _StreamingNextNPromptSink,
)
from hipengine.runtime.qwen35_gguf_nextn import (
    Qwen35GGUFNextNBatchDeviceProposal,
    Qwen35GGUFNextNDeviceProposal,
)
from hipengine.speculative.frontier import (
    CandidateGraph,
    SpeculativeKVBinding,
    ProviderAttachment,
    ProviderCatchupMode,
    SpecK0Class,
    SpecPlanReason,
    SpecRequestPlan,
    SpecTransactionMode,
    SpeculativeCapability,
    TargetFrontier,
    pad_candidate_graph_rows,
    physical_group_pad_rows,
)
from hipengine.speculative.buffers import (
    TargetVerifyBufferOwner,
    TargetVerifyBufferSpec,
)
from hipengine.speculative.interfaces import (
    AcceptResult,
    DraftBatch,
    TargetAcceptSummary,
    TargetCommitPlan,
    TargetVerifyBatch,
    TargetVerifyBuffers,
)
from hipengine.speculative.mtp import MtpProposalContext
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError
from hipengine.speculative.prefix_checkpoint import PrefixCheckpointStore
from hipengine.speculative.provider import (
    SpeculativeRequestSemantics,
    validate_staged_target_adapter,
)
from hipengine.speculative.serving import SpeculativeMTPStaticEligibility
from hipengine.runtime.workspace import RuntimeWorkspace
from hipengine.core.specdec2_scope import (
    physical_target_arithmetic_session,
    moe_physical_c2_exact_linear_session,
    moe_physical_c2_numerics_session,
    moe_physical_c2_pairreuse_session,
    physical_exact_rowtiles_session,
    q4_t16_physical_extra_rowtiles_session,
    q5_t16_physical_rowtile_session,
    q6_t16_physical_mixed_rowtiles_session,
    q6_t16_physical_rowtile_session,
    target_verifier_active_slots_session,
)
from hipengine.speculative.transaction import (
    SpecCycleResult,
    SpecCycleStage,
    SpecCycleTelemetry,
    SpecCycleTransaction,
    SpeculativeStateJournal,
)


# The adapter no longer carries a fixed MTP context window. Prompt context is not
# an admission axis (docs/EXECUTION-PROFILES.md section 2.9): gating on it
# silently disables an already-qualified path, and the 1,023 sentinel existed
# only because no measurement had been taken past the 1,024 attention
# transition. Both of its stated causes are resolved. The staged linear-attention
# chain is byte-exact above the split threshold on the dense Q4_K_M path, so
# ``strict_long_rows`` no longer covers it and the multi-row verifier is what runs
# there (docs/REFACTOR.md, 2026-09-19); and measured long-context MTP reaches
# 1.42x-1.74x from 1,804 to 12,142 prompt tokens at 0.992-0.996 coverage with
# greedy output identical to AR. What remains as a bound is the target's own
# ``max_sequence_length``, which is allocated capacity rather than an evidence
# gap. Graph and draft bucket misses above the transition stay observable
# fallbacks for the cycle that hits them; they do not refuse the request.
#
# Preserve the incumbent C4 allocation floor. Wider production owners round
# their real K+1 frontier up to the backend's admitted row multiple.
_PHYSICAL_ACCEPT_MIN_ROWS = 24


def sampled_route_qualified_for(generator: Any) -> bool:
    """Whether the loaded plugin declares the sampled accept route.

    This is a static mode advertisement, not request admission. The serving
    resolver and physical-cell planner still check storage, depth, width,
    resources and request semantics before provider mutation.

    The answer comes from the plugin's capability declaration alone: a
    ``speculative_mtp_serving_implementations`` row whose ``backends`` cover the
    active ``(backend, target_arch)`` and whose ``sampling_modes`` contain
    ``sampled``. An artifact no evidence row describes still qualifies, because
    admission is never keyed on a model name, path, quant string, or digest.
    """

    if generator is None:
        return False
    plugin = getattr(generator, "model_plugin", None)
    backend = str(getattr(generator, "backend", "") or "")
    arch = str(getattr(generator, "target_arch", "") or "")
    declarations = tuple(
        getattr(plugin, "speculative_mtp_serving_implementations", ()) or ()
    )
    return any(
        "sampled" in declaration.sampling_modes
        and (backend, arch) in declaration.backends
        for declaration in declarations
    )


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _positive_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        value = int(str(raw).strip())
    except ValueError:
        return int(default)
    return value if value > 0 else int(default)


_FP16_SPECDEC2_PROFILE_SELECTIONS = {
    (
        "gdn_chain_recurrent_rmsnorm_gate",
        "specdec2_mtp2_target_state_rows",
    ): (
        "bf16_c1_exact_state_rows_tloop_fp16state",
        "bf16_c1_exact_state_rows_tloop",
    ),
}


def _fp16_specdec2_profile_authorized(generator: Any) -> bool:
    """Require a complete non-fallback production manifest before FP16 mutation."""

    profile = getattr(generator, "execution_profile", None)
    profile = getattr(profile, "value", profile)
    if str(profile) != "production" or bool(
        getattr(generator, "execution_profile_fell_back_to_strict", True)
    ):
        return False
    if not str(getattr(generator, "execution_profile_manifest_sha256", "") or ""):
        return False
    manifest = getattr(generator, "execution_profile_manifest", None)
    if not isinstance(manifest, Mapping):
        return False
    selections = manifest.get("selections", ())
    if not isinstance(selections, Sequence) or isinstance(selections, (str, bytes)):
        return False
    selected = {}
    for row in selections:
        if not isinstance(row, Mapping):
            return False
        key = (str(row.get("layer", "")), str(row.get("scope", "")))
        selected[key] = (
            str(row.get("selected_variant", "")),
            str(row.get("strict_fallback_variant", "")),
        )
    return all(selected.get(key) == variants for key, variants in _FP16_SPECDEC2_PROFILE_SELECTIONS.items())


def _target_verify_mode_for_context(
    requested: str,
    *,
    backend: str,
    end_position: int,
    target: Any | None = None,
) -> str:
    """Select the target verifier mode from execution context, not identity.

    The only inputs are the requested mode, the backend package's declared
    capabilities, the target's execution contract (compact-DMS storage), and the
    resulting context position. Selection never reads a quant name, file-type
    string, model name, artifact path, or digest: an unfamiliar artifact whose
    kernels can execute the native row path runs it. Cross-path numerical or
    generated-ID differences do not establish a state-ownership failure.
    """

    if target is not None and getattr(target, "_dms_backend", None) is not None:
        return "serial_exact"
    selected = str(requested)
    if selected != "native":
        return selected
    if target is None:
        native_context_limit = int(
            backend_package_capability(
                str(backend), "GGUF_SPECDEC2_NATIVE_TARGET_MAX_CONTEXT", int(end_position),
            )
        )
    else:
        from hipengine.runtime.gguf_native_spec_cycle import native_target_context_limit

        native_context_limit = native_target_context_limit(str(backend), target, default=int(end_position))
    return "native" if int(end_position) <= native_context_limit else "serial_exact"


@dataclass(slots=True)
class _MTP2ProviderGroup:
    key: tuple[int, ...]
    provider: Any
    provider_pool_key: Any | None
    request_ids: set[int]


def _trace_prefix_checkpoint(message: str) -> None:
    """Echo prefix-checkpoint capture activity under the opt-in trace flag.

    The capture is silent by design -- a checkpoint is an optimization and a
    request must not fail because one could not be taken -- which leaves a
    swallowed failure indistinguishable from capture being switched off. This is
    the operator's way to tell those apart.
    """

    try:
        if os.environ.get("HIPENGINE_MTP2_TRACE_DECLINE", "").strip() not in {"", "0"}:
            print(f"[mtp2-prefix-checkpoint] {message}", file=sys.stderr, flush=True)
    except Exception:
        # Diagnostics never fail a request: an operator-visible line is not
        # worth a partially-mutated prefill.
        pass


@dataclass(slots=True)
class _MTP2RequestState:
    request_id: int
    provider: Any
    provider_pool_key: Any | None
    provider_group_key: tuple[int, ...]
    verifier: Qwen35GGUFTransactionalVerifier | None
    root_hidden_buffer: DeviceBuffer
    last_proposal_seconds: float = 0.0
    proposal_checkpoint: Any | None = None
    # True while ``proposal_checkpoint`` is a backup that may still be restored.
    # It is retired -- set False -- the moment the backup's fate is decided: a
    # commit drops it, a restore consumes it. It stays False if the following
    # *release* then fails, because a retired backup must never be restored
    # again. Restoring a committed cycle would undo published state, and
    # restoring a rolled-back one would repeat a restore that already happened.
    # ``_release_provider_checkpoint`` is what keeps such a backup reachable.
    proposal_checkpoint_restorable: bool = False
    # Completed-checkpoint undo for the singleton target-verifier route. The
    # proposal opens it and captures the provider backup; the target execution
    # captures the prepared target transaction and then commits or rolls the
    # journal back. The packed routes leave it None and keep their own restore
    # sites, because they capture no adapter-level target undo.
    state_journal: SpeculativeStateJournal | None = None
    # Release phases this request has already completed. ``_drop_request``
    # keeps the state registered until every phase has run, so a failure leaves
    # the owners it never reached reachable; recording completion is what makes
    # a repeat drop safe, because a freed buffer or a closed verifier must never
    # be touched a second time.
    released_phases: set[str] = field(default_factory=set)
    proposal_context: MtpProposalContext | None = None
    proposal_device: Qwen35GGUFNextNDeviceProposal | None = None
    proposal_device_batch: Qwen35GGUFNextNBatchDeviceProposal | None = None
    sampled_accept_plan: "_DeviceSampledAcceptPlan | None" = None
    # Host sampled-accept draws run on a private clone so the row's live
    # sampler stream advances only when the target commits. The clone stays
    # here until adoption and is dropped on rollback, cancel, or failure.
    pending_sampling_accept: Any | None = None
    device_chain_prepare_error: str | None = None


@dataclass(frozen=True, slots=True)
class _DeviceSampledAcceptPlan:
    """Immutable native RNG inputs; live counters advance only at commit."""

    params: Any
    seed: int
    step_index: int
    rows: int


@dataclass(frozen=True, slots=True)
class _GGUFMTPTokenSample:
    """Per-published-token metadata for a committed speculative cycle.

    The resident runner reads ``row.samples`` to build
    ``GenerationOutput.token_logprobs`` and the streaming chunk's metadata, so a
    cycle that publishes several tokens appends one of these per token. Only
    ``token_id``, ``logprob``, and ``top_logprobs`` are read; the token text is
    derived from the tokenizer.
    """

    token_id: int
    logprob: float | None
    top_logprobs: tuple[tuple[int, float], ...] = ()


def publish_cycle_token_samples(
    owner: Any,
    request_id: int,
    samples: Sequence[Any],
) -> None:
    """Record a committed cycle's per-token metadata for its stream events.

    The stream events of a cycle are decorated after the commit, and a cycle
    that finishes the request has already reclaimed the row by then, so the
    metadata is recorded on the runner under the request id rather than only on
    the row. A runner without that store is left alone: its events then keep
    whatever metadata the scheduler produced.
    """

    cycle_samples = getattr(owner, "_cycle_token_samples", None)
    if cycle_samples is None:
        return
    cycle_samples[int(request_id)] = list(samples)


@dataclass(frozen=True, slots=True)
class _PhysicalAcceptPending:
    batch: TargetVerifyBatch
    buffers: TargetVerifyBuffers
    payload: Tensor
    request_count: int
    output_stride: int
    upload_seconds: float = 0.0
    tail_seconds: float = 0.0


@dataclass(slots=True)
class _C1ShadowAdapterState:
    lifecycle: C1ShadowSessionLifecycle
    provider: Any
    resource_bundle: Mapping[str, Any]


class _PhysicalTargetCommitError(RuntimeError):
    """Target state may be committed; AR fallback requires canonical rebuild."""

    target_ids: tuple[int, ...] = ()
    retire_ids: tuple[int, ...] = ()
    rebuild_failure: str | None = None

    def __str__(self) -> str:
        message = super().__str__()
        if self.rebuild_failure is None:
            return message
        return f"{message}; target rebuild failed: {self.rebuild_failure}"


def _error_chain(error: BaseException) -> Iterator[BaseException]:
    """Walk every cause, context and group member of a failure once."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def _has_device_fault(error: BaseException) -> bool:
    """Whether a failure involves a device fault or a non-recoverable interrupt."""
    return any(
        not isinstance(item, Exception) or isinstance(item, (HipError, HipblasLtError))
        for item in _error_chain(error)
    )


def _uncertain_target_commit(error: BaseException) -> bool:
    """Whether a target graph may have advanced a row nobody restored.

    The host cursor cannot show this: it moves only after the graph's result is
    read back.
    """
    return any(
        isinstance(item, NativeSpecTargetCommitUncertainError) and not item.target_restored
        for item in _error_chain(error)
    )


def _physical_commit_failure(error: BaseException) -> _PhysicalTargetCommitError | None:
    """Find an uncertain target commit, even behind a later rollback failure."""
    return next(
        (item for item in _error_chain(error) if isinstance(item, _PhysicalTargetCommitError)),
        None,
    )


class SharedPrefixReplayUnavailable(RuntimeError):
    """The target group cannot replay without rewriting a shared page."""


class TargetReplayOwnershipError(RuntimeError):
    """KV lease ownership is inconsistent, so no row can be safely retired."""


def _row_eos_token_id(row: Any, tokenizer: Any = None) -> int | None:
    for source in (getattr(row, "sampling_request", None), row.request, tokenizer):
        eos = getattr(source, "eos_token_id", None)
        if eos is not None:
            return int(eos)
    return None


def _commit_eager_cycle_row(
    row: Any,
    *,
    visible: Sequence[int],
    accepted: int,
    candidate_count: int,
    plan_reason: Any | None,
    target_position: int,
    eos_token_id: int | None = None,
    tokenizer: Any | None = None,
    host_draw_counts: Sequence[int] | None = None,
) -> bool:
    """Commit one eager cycle's visible tokens and attribute their execution mode.

    Returns whether the row finished on EOS. The pre-append token count is read
    first so a non-speculative cycle can report where speculation stopped, and
    the committed visible tokens are attributed exactly once (to the speculative
    path or to autoregressive decoding) by the shared accounting helper.
    """

    tokens = tuple(int(token) for token in visible)
    if not tokens:
        raise RuntimeError("eager MTP2 cycle commit requires visible tokens")
    committed_position = len(row.slot.generated_ids)
    sampling_state = getattr(row, "sampling_state", None)
    if sampling_state is not None:
        observer = None
        if sampling_state.has_token_text_constraint:
            _, observer = _packed_constraint_callbacks(row, tokenizer)
        observe_published_tokens(
            sampling_state, tokens, forced_positions=None, observe_text=observer,
        )
        if host_draw_counts is not None:
            # A finish rule may have shortened the verified prefix.
            for _ in range(host_draw_counts[len(tokens) - 1]):
                sampling_state.random_unit()
    row.slot.generated_ids.extend(tokens)
    row.slot.prev_token = int(tokens[-1])
    row.slot.seq_position = int(target_position)
    row.slot.native_decode_steps += 1
    eos = _row_eos_token_id(row) if eos_token_id is None else eos_token_id
    eos_finished = (
        eos is not None
        and not bool(getattr(row.request, "ignore_eos", False))
        and int(tokens[-1]) == int(eos)
    )
    row.slot.done = eos_finished or len(row.slot.generated_ids) >= int(
        row.request.max_tokens
    )
    record_speculative_outputs(
        row,
        candidate_count=int(candidate_count),
        accepted_count=int(accepted),
        visible_count=len(tokens),
        output_position=committed_position,
        plan_reason=plan_reason,
    )
    return eos_finished


def _device_chain_oracle_trace_rows(
    batch: TargetVerifyBatch,
    target_top1: Sequence[int],
    summary: TargetAcceptSummary,
    *,
    cycle_id: int,
) -> tuple[dict[str, Any], ...]:
    """Render bounded per-request proposal/target evidence after device accept."""

    top1 = tuple(int(value) for value in target_top1)
    if len(top1) != batch.rows:
        raise ValueError("device-chain oracle top-1 rows do not match target batch")
    if summary.request_ids != batch.request_ids:
        raise ValueError("device-chain oracle summary request IDs do not match target batch")
    traces: list[dict[str, Any]] = []
    for index, request_id in enumerate(batch.request_ids):
        candidate_rows = tuple(
            sorted(
                (
                    row
                    for row in batch.candidate_rows
                    if int(batch.row_to_request[row]) == int(request_id)
                ),
                key=lambda row: int(batch.draft_depths[row]),
            )
        )
        root_row = int(batch.root_rows[index])
        traces.append(
            {
                "cycle_id": int(cycle_id),
                "request_id": int(request_id),
                "root_token": int(batch.tokens[root_row]),
                "root_position": int(batch.positions[root_row]),
                "candidate_tokens": [int(batch.tokens[row]) for row in candidate_rows],
                "target_top1": [int(top1[row]) for row in (root_row, *candidate_rows)],
                "accepted_count": int(summary.accepted_counts[index]),
                "accepted_tokens": [
                    int(token) for token in summary.accepted_tokens[index]
                ],
                "next_token": (
                    None
                    if summary.next_tokens is None
                    else summary.next_tokens[index]
                ),
            }
        )
    return tuple(traces)


class C1ShadowOwnershipError(RuntimeError):
    """The physical C2 shadow lease violated request/resource ownership."""


@dataclass(slots=True)
class C1ShadowSessionLifecycle:
    """Request-owned resource lease for logical-C1 physical-C2 execution.

    The padding policy is intentionally resource-only. Both lanes participate
    in physical computation, but only ``request_id`` may publish output or own
    the public request commit. The adapter supplies concrete restore/reclaim
    callbacks so provider pools, target sessions, and device resources keep
    their native lifecycle implementations.
    """

    request_id: int
    real_slot: int
    shadow_slot: int
    target_session: Any
    shadow_target_session: Any
    provider_checkpoint: Any
    shadow_provider_checkpoint: Any
    hidden_row: Any
    shadow_hidden_row: Any
    kv_owner: Any
    shadow_kv_owner: Any
    recurrent_owner: Any
    shadow_recurrent_owner: Any
    restore_provider_checkpoint: Callable[[str, Any], None]
    reclaim: Callable[[str, str, Any, str], None]
    closed: bool = field(default=False, init=False)
    _restored_lanes: set[str] = field(default_factory=set, init=False)
    _reclaimed_resources: set[tuple[str, str]] = field(
        default_factory=set,
        init=False,
    )
    _reclaim_reason: str | None = field(default=None, init=False)

    _SURFACES = (
        "target_session",
        "provider_checkpoint",
        "hidden_row",
        "kv_owner",
        "recurrent_owner",
    )

    def __post_init__(self) -> None:
        self.request_id = int(self.request_id)
        if self.request_id < 0:
            raise C1ShadowOwnershipError("request_id must be non-negative")
        self._set_slots(self.real_slot, self.shadow_slot)
        for surface in self._SURFACES:
            real = getattr(self, surface)
            shadow = getattr(self, f"shadow_{surface}")
            if real is None or shadow is None:
                raise C1ShadowOwnershipError(f"{surface} owners must be present")
            if real is shadow:
                raise C1ShadowOwnershipError(
                    f"real and shadow {surface} owners must be distinct"
                )
        if not callable(self.restore_provider_checkpoint):
            raise C1ShadowOwnershipError(
                "restore_provider_checkpoint must be callable"
            )
        if not callable(self.reclaim):
            raise C1ShadowOwnershipError("reclaim must be callable")

    @property
    def shadow_request_id(self) -> int:
        return -(int(self.request_id) + 1)

    @property
    def physical_slots(self) -> tuple[int, int]:
        return int(self.real_slot), int(self.shadow_slot)

    @property
    def target_sessions(self) -> tuple[Any, Any]:
        return self.target_session, self.shadow_target_session

    @property
    def provider_checkpoints(self) -> tuple[Any, Any]:
        return self.provider_checkpoint, self.shadow_provider_checkpoint

    @property
    def hidden_rows(self) -> tuple[Any, Any]:
        return self.hidden_row, self.shadow_hidden_row

    @property
    def kv_owners(self) -> tuple[Any, Any]:
        return self.kv_owner, self.shadow_kv_owner

    @property
    def recurrent_owners(self) -> tuple[Any, Any]:
        return self.recurrent_owner, self.shadow_recurrent_owner

    @property
    def compute_mask(self) -> tuple[bool, bool]:
        return True, True

    @property
    def publish_mask(self) -> tuple[bool, bool]:
        return True, False

    @property
    def request_commit_mask(self) -> tuple[bool, bool]:
        return True, False

    def _require_open(self) -> None:
        if self.closed:
            raise C1ShadowOwnershipError("shadow lifecycle is closed")

    def _set_slots(self, real_slot: int, shadow_slot: int) -> None:
        real = int(real_slot)
        shadow = int(shadow_slot)
        if real < 0 or shadow < 0:
            raise C1ShadowOwnershipError("physical slots must be non-negative")
        if real == shadow:
            raise C1ShadowOwnershipError("physical slots must be distinct")
        self.real_slot = real
        self.shadow_slot = shadow

    def assert_publish_owner(self, request_id: int) -> None:
        self._require_open()
        requested = int(request_id)
        if requested == self.shadow_request_id:
            raise C1ShadowOwnershipError("shadow request cannot publish")
        if requested != self.request_id:
            raise C1ShadowOwnershipError("request does not own publication")

    def assert_request_commit_owner(self, request_id: int) -> None:
        self._require_open()
        requested = int(request_id)
        if requested == self.shadow_request_id:
            raise C1ShadowOwnershipError("shadow request cannot own public commit")
        if requested != self.request_id:
            raise C1ShadowOwnershipError("request does not own public commit")

    def compact(self, *, real_slot: int, shadow_slot: int) -> None:
        self._require_open()
        self._set_slots(real_slot, shadow_slot)

    def cancel(self, request_id: int) -> None:
        if self.closed:
            return
        requested = int(request_id)
        if requested != self.request_id:
            raise C1ShadowOwnershipError("only the real request may cancel shadow")
        for lane, checkpoint in zip(
            ("real", "shadow"), self.provider_checkpoints, strict=True
        ):
            if lane in self._restored_lanes:
                continue
            self.restore_provider_checkpoint(lane, checkpoint)
            self._restored_lanes.add(lane)
        self.close(reason="cancelled")

    def close(self, *, reason: str = "teardown") -> None:
        if self.closed:
            return
        parsed_reason = str(reason)
        if not parsed_reason:
            raise C1ShadowOwnershipError("reclaim reason must be non-empty")
        if self._reclaim_reason is None:
            self._reclaim_reason = parsed_reason
        elif self._reclaim_reason != parsed_reason:
            raise C1ShadowOwnershipError("reclaim reason changed during retry")
        for surface in self._SURFACES:
            for lane, resource in (
                ("real", getattr(self, surface)),
                ("shadow", getattr(self, f"shadow_{surface}")),
            ):
                key = (surface, lane)
                if key in self._reclaimed_resources:
                    continue
                self.reclaim(surface, lane, resource, parsed_reason)
                self._reclaimed_resources.add(key)
        self.closed = True


def _physical_prompt_streaming_widths(owner: Any, generator: Any) -> tuple[int, ...]:
    """Resolve package-owned model/quant/profile prompt-streaming widths."""

    shared_runner = getattr(owner, "_shared_runner", None)
    weights = getattr(shared_runner, "weights", None)
    if weights is None:
        return ()
    geometry = getattr(weights, "geometry", None)
    if geometry is None:
        geometry = GGUFModelGeometry.try_from_config(getattr(weights, "config", None))
    if not isinstance(geometry, GGUFModelGeometry):
        return ()
    file_type_name = str(getattr(weights, "file_type_name", "") or "")
    profile = getattr(generator, "execution_profile", None)
    profile = str(getattr(profile, "value", profile) or "")
    plan = getattr(generator, "physical_target_plan", None)
    if plan is not None:
        profile = plan.profile
    policies = (plan.prompt_policies if plan is not None else
                getattr(generator, "physical_target_prompt_policies", None))
    if policies is None:
        policies = backend_package_capability(
            str(getattr(generator, "backend", "")),
            "GGUF_SPECDEC2_PHYSICAL_PROMPT_STREAMING_POLICIES",
            {},
        )
    if not isinstance(policies, Mapping):
        raise RuntimeError("backend prompt-streaming policies must be a mapping")
    raw = policies.get((geometry, file_type_name, profile), ())
    if not raw:
        # Physical prompt streaming is a geometry/profile capability. A
        # quantization file-type label must not turn an otherwise executable
        # Qwen lane into an admission miss.
        raw = policies.get((geometry, None, profile), ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise RuntimeError("backend prompt-streaming widths must be a sequence")
    widths = tuple(sorted({int(value) for value in raw}))
    if any(value < 1 or value > _MTP2_MAX_PHYSICAL_REQUESTS for value in widths):
        raise RuntimeError(
            "backend prompt-streaming widths must be within "
            f"[1, {_MTP2_MAX_PHYSICAL_REQUESTS}]"
        )
    return widths


# Structural bounds and direct/profile resolution share one owner module.
from hipengine.generation.physical_target_rows import (
    DEFAULT_PHYSICAL_WIDTH_DEPTHS as _MTP2_CERTIFIED_WIDTH_DEPTHS,
    MTP2_MAX_CANDIDATE_DEPTH,
    MTP2_MAX_PHYSICAL_REQUESTS as _MTP2_MAX_PHYSICAL_REQUESTS,
    resolve_physical_width_depths,
)


def _physical_width_depths(generator: Any) -> tuple[tuple[int, int], ...]:
    """Use the profile-owned table, resolving direct callers at construction."""

    plan = getattr(generator, "physical_target_plan", None)
    bound = (plan.width_depths if plan is not None else
             getattr(generator, "physical_target_width_depths", None))
    if bound is not None:
        return bound
    profile_value = getattr(generator, "execution_profile", None)
    return resolve_physical_width_depths(
        str(getattr(generator, "backend", "") or ""),
        str(getattr(profile_value, "value", profile_value) or ""),
        capability=backend_package_capability,
    )


def _constraint_text_observer(
    params: Any,
    *,
    token_text_for_id: Callable[[int], str] | None,
    encode_text: Callable[[str], Any] | None,
    remaining_decode: int,
    drafted: bool = False,
):
    """Build the per-row text observer the text-keyed constraints need.

    ``json_object_close_forcing`` and ``tool_call_constraint`` read the decoded
    text of the tokens a request has emitted: they advance a text DFA, mask the
    row's support from it, and queue a closing suffix when the remaining budget
    is exactly enough to close the structure. A cycle publishes several tokens at
    once, so each row has to see the text of the tokens before it, exactly as one
    autoregressive step per token would.

    Draft walks report the child's one-based depth, while publication reports
    the token's zero-based index. Both need the budget after this token.
    Returns ``None`` when no tokenizer is
    available, which leaves the walk a pure token walk.
    """

    if token_text_for_id is None or encode_text is None:
        return None

    def observe_text(state: Any, token_id: int, depth: int) -> None:
        if constraint_skips_token_text(params, state, int(token_id)):
            # The autoregressive route observes no text for an EOS token under a
            # constraint. The rule is shared so the two routes cannot drift.
            return
        consumed = int(depth) if drafted else int(depth) + 1
        state.observe_selected_token_text(
            token_text_for_id(int(token_id)),
            remaining_tokens=max(0, int(remaining_decode) - consumed),
            encode_text=encode_text,
            drafted=bool(drafted),
        )

    return observe_text


def _packed_constraint_callbacks(row, tokenizer):
    """Use the same request-local text and remaining budget for verify and commit."""
    if tokenizer is None:
        raise RuntimeError("packed text constraints require a tokenizer")
    params = row.sampling_request

    def decode(token):
        return tokenizer.decode([int(token)])

    return decode, _constraint_text_observer(
        params, token_text_for_id=decode, encode_text=tokenizer.encode,
        remaining_decode=int(params.max_tokens) - len(row.slot.generated_ids),
    )


class Qwen35GGUFMTP2Adapter:
    """Staged dense adapter over package-qualified physical request widths."""

    def __init__(
        self,
        owner: Any,
        *,
        enabled: bool,
        target_verify_mode: str,
        candidate_budget: int,
        quant: str = "gguf_q4_k_m",
        device_chain_qualification_oracle: bool = False,
    ) -> None:
        self.owner = owner
        self.generator = owner.generator
        self.enabled = bool(enabled)
        self.target_verify_mode = str(target_verify_mode)
        self.candidate_budget = int(candidate_budget)
        self.quant = str(quant)
        self.target_key = "qwen_dense_gguf"
        self.provider_key = "qwen_nextn_dense"
        from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan

        self.physical_target_plan = getattr(self.generator, "physical_target_plan", None)
        self.physical_target_arithmetic = (
            self.physical_target_plan.arithmetic if self.physical_target_plan is not None
            else getattr(self.generator, "physical_target_arithmetic", PhysicalTargetArithmeticPlan())
        )
        self.policy_prefix = "dense-nextn"
        profile = getattr(self.generator, "execution_profile", None)
        profile = getattr(profile, "value", profile)
        from hipengine.generation.physical_target_rows import resolve_physical_target_rows

        rows_plan = (
            self.physical_target_plan.rows if self.physical_target_plan is not None
            else getattr(self.generator, "physical_target_rows", None)
        )
        if rows_plan is None:
            rows_plan = resolve_physical_target_rows(
                str(getattr(self.generator, "backend", "")), str(profile),
            )
        self.physical_target_rows = rows_plan
        self.production_target_pad_row_counts = rows_plan.pad_counts
        self.production_exact_target_row_counts = rows_plan.exact_counts
        self.production_physical_q6_mixed_rowtiles = rows_plan.mixed_q6_rowtiles
        self.production_physical_extra_rowtiles = rows_plan.extra_q4_rowtiles
        self.production_physical_q5_rowtile = rows_plan.q5_rowtiles
        self.production_physical_q6_rowtile = rows_plan.q6_rowtiles
        self._target_pad_token_scratch: DeviceBuffer | None = None
        self._target_pad_token_capacity = 0
        self.physical_width_depths = _physical_width_depths(self.generator)
        self.physical_max_requests = max(
            width for width, _depth in self.physical_width_depths
        )
        self.physical_prompt_streaming_widths = _physical_prompt_streaming_widths(
            owner,
            self.generator,
        )
        self.physical_prompt_streaming = bool(self.physical_prompt_streaming_widths)
        self.device_chain_qualification_oracle = bool(device_chain_qualification_oracle)
        if not 1 <= self.candidate_budget <= MTP2_MAX_CANDIDATE_DEPTH:
            raise ValueError(
                "MTP2 candidate budget must be within "
                f"[1, {MTP2_MAX_CANDIDATE_DEPTH}]"
            )
        policy_max_requests = max(
            width for width, _depth in self.physical_width_depths
        )
        self._configured_physical_max_requests = policy_max_requests
        physical_capacity = min(
            max(1, int(getattr(self.owner, "capacity", policy_max_requests))),
            self._configured_physical_max_requests,
        )
        self.physical_max_requests = max(
            (
                width
                for width, _depth in self.physical_width_depths
                if width <= physical_capacity
            ),
            default=0,
        )
        frontier_rows = self.physical_max_requests * (self.candidate_budget + 1)
        padded_frontier_rows = frontier_rows
        if self.production_target_pad_row_counts:
            chunk = min(self.production_target_pad_row_counts)
            padded_frontier_rows = (
                (frontier_rows + chunk - 1) // chunk
            ) * chunk
        self.physical_accept_max_rows = max(
            _PHYSICAL_ACCEPT_MIN_ROWS,
            padded_frontier_rows,
        )
        self._last_partition_contract: dict[str, Any] = {}
        self._intents: dict[int, int] = {}
        # The planner's resolved sampling mode per request. The adapter's
        # own route probe reads the row's request, which is not the resolved
        # sampler block the planner saw; the two disagree on a request whose
        # mode comes from the scheduler's params (temperature plus EOS, for
        # instance), so the planner's answer is recorded here and reused.
        self._sampling_mode_by_request: dict[int, str] = {}
        self._static_eligibility_by_request: dict[
            int, SpeculativeMTPStaticEligibility
        ] = {}
        self._prompt_hidden_rows: dict[int, np.ndarray] = {}
        # Prefix-checkpoint capture. The store is built lazily on the first
        # capture, and both halves of the key come from the runner: the block
        # size decides which boundary is worth taking, and the block ids are
        # what a later lookup validates. With no capacity or no key provider the
        # capture is off, which is the default until the runner wires them.
        self.prefix_checkpoint_capacity: int | None = 0
        self.prefix_checkpoint_block_size: int = 0
        self.prefix_checkpoint_key: Any = None
        self._prefix_checkpoint_store_instance: PrefixCheckpointStore | None = None
        self._prompt_streaming_sinks: dict[int, _StreamingNextNPromptSink] = {}
        self._prompt_streaming_group_keys: dict[int, tuple[int, ...]] = {}
        self._prompt_streaming_norm_buffers: dict[int, DeviceBuffer] = {}
        # Rows whose prompt activation was refused while another activation was
        # in flight. The refusal is about the sink, not about the row's
        # eligibility: a prompt that already started cannot open a sink later
        # without leaving a partial hidden-row buffer behind, so the sink stays
        # refused for that prompt while the row's speculative intent survives.
        self._streaming_refused_requests: set[int] = set()
        self._states: dict[int, _MTP2RequestState] = {}
        self._c1_shadow_states: dict[int, _C1ShadowAdapterState] = {}
        self._provider_groups: dict[tuple[int, ...], _MTP2ProviderGroup] = {}
        self._disabled_requests: set[int] = set()
        self._active_claims: ResourceClaimSet | None = None
        self._active_prompt_claims: ResourceClaimSet | None = None
        self._prompt_claims_by_request: dict[int, ResourceClaimSet] = {}
        self._transaction_sequence = 0
        self._batch_accept_workspace: RuntimeWorkspace | None = None
        self._batch_accept_owner: TargetVerifyBufferOwner | None = None
        self._batch_accept_remaining: Tensor | None = None
        self._batch_accept_payload: Tensor | None = None
        self._batch_accept_eos_meta: Tensor | None = None
        self._batch_accept_library: Any | None = None
        self._cycle_workspace: RuntimeWorkspace | None = None
        self._cycle_proposal_hidden: Tensor | None = None
        self._cycle_repair_hidden: Tensor | None = None
        self._cycle_workspace_shape: tuple[int, int] | None = None
        validate_staged_target_adapter(self)

    def _physical_request_capacity(self) -> int:
        """Return the widest physical group this owner may form."""

        return min(
            max(
                1,
                int(getattr(self.owner, "capacity", _MTP2_MAX_PHYSICAL_REQUESTS)),
            ),
            int(
                getattr(
                    self,
                    "_configured_physical_max_requests",
                    _MTP2_MAX_PHYSICAL_REQUESTS,
                )
            ),
        )

    def _physical_width_depth_policy(self) -> tuple[tuple[int, int], ...]:
        """Return policy cells that fit this adapter's resident capacity."""

        cells = getattr(self, "physical_width_depths", None)
        if cells is None:
            try:
                cells = _physical_width_depths(self.generator)
            except (AttributeError, RuntimeError, ValueError):
                # Partially constructed test doubles retain the certified
                # C1-C4 cells; real adapters fail closed in __init__.
                cells = _MTP2_CERTIFIED_WIDTH_DEPTHS
            self.physical_width_depths = tuple(cells)
        capacity = self._physical_request_capacity()
        return tuple(
            (int(width), int(depth))
            for width, depth in cells
            if int(width) <= capacity
        )

    def _physical_width_depth_admitted(self, width: int, depth: int) -> bool:
        return (int(width), int(depth)) in self._physical_width_depth_policy()

    def _explicit_group_intent(self, request_ids: Sequence[int]) -> bool:
        """Whether every row in this group explicitly asked for speculation.

        ``automatic_eligible`` describes which policy may select a cell, not
        which intent created the group: an implementation declaration is
        automatic-eligible in both request modes, so it cannot tell an
        operator's explicit request from an automatic selection. The request's
        own flag is that intent, and both the server route decision and
        ``LLM.generate()`` carry it to the row. A row whose request is
        unavailable counts as automatic, so a partial test double cannot widen
        policy.
        """

        row_for = getattr(getattr(self, "owner", None), "_row", None)
        if not callable(row_for):
            return False
        ids = tuple(int(value) for value in request_ids)
        if not ids:
            return False
        for rid in ids:
            try:
                row = row_for(rid)
            except (KeyError, AttributeError, TypeError):
                return False
            request = getattr(row, "request", None)
            if request is None or bool(
                getattr(request, "speculative_mtp_automatic", True)
            ):
                return False
        return True

    def _capability_width_depth_admitted(
        self,
        width: int,
        depth: int,
        request_ids: Sequence[int],
    ) -> bool:
        """Whether the declared bounds and structural limits execute this cell.

        This is the runnability question for an explicit request, not a
        performance one. Width is bounded by this adapter's structural limit and
        the widest group its resident capacity may assemble, and per request by
        the group bound the serving plan resolved: the declaration's row count
        for an explicit request, the measured row for automatic policy. Depth is
        bounded per request by the resolved static eligibility, which is the
        multi-row declaration's K3 for a group cell and the singleton chain's K7
        at width one. A listed policy cell is admitted before any of this, so
        automatic selection never depends on the capability path.
        """

        width = int(width)
        depth = int(depth)
        ids = tuple(int(value) for value in request_ids)
        if not ids or len(ids) != width:
            return False
        if not 1 <= width <= _MTP2_MAX_PHYSICAL_REQUESTS:
            return False
        if not 1 <= depth <= MTP2_MAX_CANDIDATE_DEPTH:
            return False
        bound = min(_MTP2_MAX_PHYSICAL_REQUESTS, self._physical_request_capacity())
        if bound <= 0 or width > bound:
            return False
        for rid in ids:
            eligibility = self._static_eligibility(rid)
            if eligibility is None or not eligibility.eligible:
                return False
            if depth > int(eligibility.max_candidate_count):
                return False
            if width > int(eligibility.max_realized_group_rows):
                return False
        return True

    def _physical_width_depth_admitted_for_group(
        self,
        width: int,
        depth: int,
        request_ids: Sequence[int],
    ) -> bool:
        """Admit a listed policy cell, or an explicitly requested cell.

        The listed table is the automatic performance policy: it records which
        cells are worth offering at each width, and automatic selection stays
        inside it. An explicit request asks a different question -- can the
        kernels execute this cell? -- so it is admitted from the declaration's
        own depth and row bounds, the adapter's structural limits, and resident
        capacity. Every request in the group must carry that explicit intent;
        one automatic row keeps the whole group on the listed table.
        """

        if self._physical_width_depth_admitted(width, depth):
            return True
        ids = tuple(int(value) for value in request_ids)
        if not ids:
            return False
        if len(ids) == int(width) == 1:
            eligibility = self._static_eligibility(ids[0])
            if (
                eligibility is not None
                and eligibility.eligible
                and eligibility.implementation_key is not None
                and 1 <= int(depth) <= eligibility.max_candidate_count
                and int(width) <= eligibility.max_realized_group_rows
            ):
                return True
        if not self._explicit_group_intent(ids):
            return False
        return self._capability_width_depth_admitted(int(width), int(depth), ids)

    def _max_physical_requests(self) -> int:
        """Return the largest listed width that fits resident capacity."""

        cells = self._physical_width_depth_policy()
        if not cells:
            return 0
        bound = max(width for width, _depth in cells)
        self.physical_max_requests = int(bound)
        return int(bound)

    @property
    def physical_request_bound(self) -> int:
        """Public coalescing/plan width bound owned by this adapter's capability."""

        return self._max_physical_requests()

    def _target_profile_supported(self, target: Any) -> bool:
        runner = getattr(target, "runner", None)
        return bool(
            not bool(getattr(runner, "fp16_recurrent_state", False))
            or _fp16_specdec2_profile_authorized(self.generator)
        )

    def _bind_target_profile_metadata(self, target: Any) -> None:
        target._specdec2_execution_profile_manifest_sha256 = str(
            getattr(self.generator, "execution_profile_manifest_sha256", "legacy")
            or "legacy"
        )
        runner = getattr(target, "runner", None)
        target._specdec2_recurrent_state_dtype = (
            "fp16" if bool(getattr(runner, "fp16_recurrent_state", False)) else "fp32"
        )

    @staticmethod
    def _target_graph_supported(target: Any) -> bool:
        return getattr(target, "_dms_backend", None) is None and not bool(
            getattr(getattr(target, "runner", None), "fp16_recurrent_state", False)
        )

    def _static_eligibility(
        self,
        request_id: int,
    ) -> SpeculativeMTPStaticEligibility | None:
        return getattr(self, "_static_eligibility_by_request", {}).get(
            int(request_id)
        )

    def _singleton_only(self, request_id: int) -> bool:
        eligibility = self._static_eligibility(request_id)
        return bool(
            eligibility is not None
            and eligibility.eligible
            and int(eligibility.max_realized_group_rows) == 1
            and int(getattr(self.owner, "capacity", 1)) > 1
        )

    def _physical_c1_enabled(self) -> bool:
        """Return the package-owned physical-C1 route flag."""

        # Partially constructed test doubles may omit ``generator``; the route
        # stays closed for them exactly as for unflagged backends.
        generator = getattr(self, "generator", None)
        if generator is None:
            return False
        return bool(
            backend_package_capability(
                str(getattr(generator, "backend", "") or ""),
                "GGUF_SPECDEC2_MTP2_PHYSICAL_C1",
                False,
            )
        )

    def _physical_c1_request(self, request_id: int) -> bool:
        """True when this request runs the packed one-row physical route.

        Requires explicit C1 target ownership in static evidence, a listed
        (1, K) policy cell or an implementation-declared cell, and the package
        capability. Wider request bounds are preserved when a peer retires.
        Existing Qwen3.6 and gfx1151 evidence retains the legacy singleton.
        """

        if getattr(getattr(self, "generator", None), "dms_metadata_path", None) is not None:
            return False
        if not self._physical_c1_enabled():
            return False
        eligibility = self._static_eligibility(request_id)
        if eligibility is None or not eligibility.eligible:
            return False
        if int(eligibility.max_realized_group_rows) < 1:
            return False
        if not eligibility.packed_c1_target:
            return False
        return self._physical_width_depth_admitted_for_group(
            1,
            self.candidate_budget,
            (request_id,),
        )

    def eos_finish_supported(self, request_id: int) -> bool:
        """EOS is supported by both eager selection and graph terminal recommit."""

        rid = int(request_id)
        if not self.enabled:
            return False
        state = self._states.get(rid)
        verifier = None if state is None else getattr(state, "verifier", None)
        if verifier is None:
            return False
        target = getattr(verifier, "target", None)
        if target is None or not self._target_graph_supported(target):
            return False
        return True

    def register_request(
        self,
        request_id: int,
        candidate_budget: int,
        *,
        static_eligibility: SpeculativeMTPStaticEligibility | None = None,
    ) -> None:
        rid = int(request_id)
        budget = min(self.candidate_budget, max(1, int(candidate_budget)))
        self._intents[rid] = budget
        eligibility_by_request = getattr(
            self,
            "_static_eligibility_by_request",
            None,
        )
        if eligibility_by_request is None:
            eligibility_by_request = {}
            self._static_eligibility_by_request = eligibility_by_request
        if static_eligibility is None:
            eligibility_by_request.pop(rid, None)
        else:
            if not isinstance(static_eligibility, SpeculativeMTPStaticEligibility):
                raise TypeError(
                    "static_eligibility must be SpeculativeMTPStaticEligibility"
                )
            if not static_eligibility.eligible:
                raise ValueError("permanent-AR eligibility cannot register a provider")
            eligibility_by_request[rid] = static_eligibility
        self._disabled_requests.discard(rid)

    def acquire_c1_shadow_lifecycle(
        self,
        request_id: int,
        *,
        real_slot: int,
        shadow_slot: int,
    ) -> C1ShadowSessionLifecycle:
        """Acquire concrete C1 shadow resources through owner/provider pools.

        This API is unselected until the physical-C2 target route lands. The
        resident owner supplies and reclaims the shadow target/hidden/KV/state
        bundle; the adapter owns provider request/checkpoint lifetime.
        """

        rid = int(request_id)
        shadow_states = getattr(self, "_c1_shadow_states", None)
        if shadow_states is None:
            shadow_states = {}
            self._c1_shadow_states = shadow_states
        if rid in shadow_states:
            raise C1ShadowOwnershipError(
                f"request_id {rid} already owns a C1 shadow lifecycle"
            )
        state = self._states.get(rid)
        if state is None:
            raise C1ShadowOwnershipError("C1 shadow requires an active provider state")
        row = self.owner._row(rid)
        if row.lease is None or row.slot is None:
            raise C1ShadowOwnershipError("C1 shadow requires an active target row")
        real_target = row.lease.session
        real_hidden = state.root_hidden_buffer
        real_kv = row.kv_allocation
        real_recurrent = getattr(real_target, "scratch", None)
        if real_kv is None or real_recurrent is None:
            raise C1ShadowOwnershipError(
                "C1 shadow requires live KV and recurrent owners"
            )
        acquire = getattr(self.owner, "acquire_c1_shadow_resources", None)
        reclaim = getattr(self.owner, "reclaim_c1_shadow_resource", None)
        abort = getattr(self.owner, "abort_c1_shadow_resources", None)
        if not callable(acquire) or not callable(reclaim) or not callable(abort):
            raise C1ShadowOwnershipError(
                "resident owner has no C1 shadow resource-pool ABI"
            )
        shadow_id = -(rid + 1)
        bundle: Mapping[str, Any] | None = None
        captured: list[Any] = []
        shadow_provider_open = False
        try:
            bundle = acquire(
                request_id=rid,
                shadow_request_id=shadow_id,
                real_slot=int(real_slot),
                shadow_slot=int(shadow_slot),
            )
            if not isinstance(bundle, dict):
                raise C1ShadowOwnershipError(
                    "C1 shadow resource bundle must be a mutable mapping"
                )
            required = (
                "target_session",
                "hidden_row",
                "kv_owner",
                "recurrent_owner",
            )
            missing = [name for name in required if bundle.get(name) is None]
            if missing:
                raise C1ShadowOwnershipError(
                    "C1 shadow resource bundle missing: " + ", ".join(missing)
                )
            shadow_target = bundle["target_session"]
            clone_target = getattr(shadow_target, "clone_current_state_from", None)
            if not callable(clone_target):
                raise C1ShadowOwnershipError(
                    "C1 shadow target has no arbitrary state-clone ABI"
                )
            bundle["target_state_clone_bytes"] = int(
                clone_target(real_target, stream=0)
            )
            shadow_hidden = bundle["hidden_row"]
            if int(getattr(shadow_hidden, "nbytes", 0)) != int(
                getattr(real_hidden, "nbytes", -1)
            ):
                raise C1ShadowOwnershipError(
                    "C1 shadow hidden-row size does not match the real owner"
                )
            real_target.runtime.memcpy_async(
                int(shadow_hidden.ptr),
                int(real_hidden.ptr),
                int(real_hidden.nbytes),
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )
            real_target.runtime.device_synchronize()
            state.provider.reset_request(shadow_id)
            shadow_provider_open = True
            executor = state.provider.executor
            clone_provider = getattr(executor, "clone_request_state", None)
            if not callable(clone_provider):
                raise C1ShadowOwnershipError(
                    "C1 shadow provider has no exact request-state clone ABI"
                )
            clone_provider(rid, shadow_id)
            real_checkpoint = executor.capture_request_checkpoint(rid)
            captured.append(real_checkpoint)
            shadow_checkpoint = executor.capture_request_checkpoint(shadow_id)
            captured.append(shadow_checkpoint)

            def restore_checkpoint(lane: str, checkpoint: Any) -> None:
                del lane
                executor.restore_request_checkpoint(checkpoint)

            def reclaim_resource(
                surface: str,
                lane: str,
                resource: Any,
                reason: str,
            ) -> None:
                if surface == "provider_checkpoint":
                    executor.release_request_checkpoint(resource)
                    return
                reclaim(
                    bundle,
                    surface=surface,
                    lane=lane,
                    resource=resource,
                    reason=reason,
                )

            lifecycle = C1ShadowSessionLifecycle(
                request_id=rid,
                real_slot=int(real_slot),
                shadow_slot=int(shadow_slot),
                target_session=real_target,
                shadow_target_session=bundle["target_session"],
                provider_checkpoint=real_checkpoint,
                shadow_provider_checkpoint=shadow_checkpoint,
                hidden_row=real_hidden,
                shadow_hidden_row=bundle["hidden_row"],
                kv_owner=real_kv,
                shadow_kv_owner=bundle["kv_owner"],
                recurrent_owner=real_recurrent,
                shadow_recurrent_owner=bundle["recurrent_owner"],
                restore_provider_checkpoint=restore_checkpoint,
                reclaim=reclaim_resource,
            )
            shadow_states[rid] = _C1ShadowAdapterState(
                lifecycle=lifecycle,
                provider=state.provider,
                resource_bundle=bundle,
            )
            return lifecycle
        except Exception:
            executor = getattr(state.provider, "executor", None)
            release_checkpoint = getattr(
                executor,
                "release_request_checkpoint",
                None,
            )
            if callable(release_checkpoint):
                for checkpoint in captured:
                    release_checkpoint(checkpoint)
            if shadow_provider_open:
                state.provider.release_request(shadow_id)
            if bundle is not None:
                abort(bundle, reason="acquire_failed")
            raise

    def drop_c1_shadow_lifecycle(
        self,
        request_id: int,
        *,
        reason: str = "teardown",
        cancel: bool = False,
    ) -> None:
        """Restore/reclaim one request's shadow resources exactly once."""

        rid = int(request_id)
        shadow_states = getattr(self, "_c1_shadow_states", None)
        if shadow_states is None:
            return
        shadow_state = shadow_states.get(rid)
        if shadow_state is None:
            return
        if cancel:
            shadow_state.lifecycle.cancel(rid)
        else:
            shadow_state.lifecycle.close(reason=str(reason))
        if not shadow_state.lifecycle.closed:
            raise C1ShadowOwnershipError("C1 shadow cleanup did not close")
        shadow_state.provider.release_request(
            shadow_state.lifecycle.shadow_request_id
        )
        shadow_states.pop(rid, None)

    def _physical_prompt_streaming_admitted(self, request_count: int) -> bool:
        if not bool(self.physical_prompt_streaming):
            return False
        widths = tuple(getattr(self, "physical_prompt_streaming_widths", ()))
        return not widths or int(request_count) in widths

    def prompt_activation_available(self) -> bool:
        """Prompt lifetimes may overlap; each activation owns provider slots.

        Chunks are submitted serially on the target stream. A live prompt does
        not exclude a later row from opening its own sink and provider slot.
        """

        return True

    def _retire_prompt_claims(self, request_ids: Sequence[int]) -> None:
        claims = getattr(self, "_prompt_claims_by_request", {})
        for request_id in request_ids:
            claims.pop(int(request_id), None)
        units: dict[str, int] = {}
        for claim in claims.values():
            for pool, amount in claim.units_by_pool().items():
                units[pool] = units.get(pool, 0) + amount
        self._active_prompt_claims = (
            ResourceClaimSet.from_mapping(
                "gguf-mtp2-prompts", units, lifetime=ClaimLifetime.WORK_ITEM,
            )
            if claims else None
        )

    def begin_prompt_streaming(
        self,
        request_ids: Sequence[int],
        *,
        checkpoints: Mapping[int, Callable[[], None] | None] | None = None,
    ) -> tuple[_StreamingNextNPromptSink, ...] | None:
        """Open exact shifted NextN sinks before target prompt prefill."""

        ids = tuple(int(value) for value in request_ids)
        _trace_prefix_checkpoint(f"begin_prompt_streaming ids={ids}")
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("streaming prompt request IDs must be non-empty and unique")
        if any(request_id not in self._intents for request_id in ids):
            return None
        if any(request_id in self._disabled_requests for request_id in ids):
            return None
        existing = tuple(self._prompt_streaming_sinks.get(request_id) for request_id in ids)
        if all(sink is not None for sink in existing):
            return tuple(sink for sink in existing if sink is not None)
        streaming = tuple(
            request_id
            for request_id, sink in zip(ids, existing, strict=True)
            if sink is not None
        )
        pending = tuple(
            request_id
            for request_id, sink in zip(ids, existing, strict=True)
            if sink is None
        )
        if any(request_id in self._streaming_refused_requests for request_id in pending):
            # A previous chunk of these rows' prompts ran without a sink, so the
            # only buffer they could still produce is a partial one. Refuse the
            # sink without touching the rows' budget: whether they can speculate
            # is decided by their priming source (see _priming_source), not by
            # this refusal. A mixed call still carries its streaming rows.
            pending = tuple(
                request_id
                for request_id in pending
                if request_id not in self._streaming_refused_requests
            )
            if not pending:
                if not streaming:
                    return None
                return tuple(
                    self._prompt_streaming_sinks.get(request_id) for request_id in ids
                )
        if any(request_id in self._states for request_id in pending):
            raise RuntimeError("streaming prompt ownership is only opened once per request")
        # Only the rows that are not streaming yet need a new activation; rows
        # that already hold a sink keep it and are carried through the return.
        rows = tuple(self.owner._row(request_id) for request_id in pending)
        automatic_singleton = bool(
            len(pending) == 1 and self._singleton_only(pending[0])
        )
        if (
            int(getattr(self.owner, "capacity", 1)) > 1
            and not automatic_singleton
            and not self._physical_prompt_streaming_admitted(len(pending))
        ):
            for row in rows:
                row.mtp2_prompt_fallback_reason = "physical_streaming_category_rejected"
            return None
        # A reused prefix has no prompt rows to prime from, so such a row is
        # refused unless a checkpoint captured at that boundary can be restored
        # and its suffix streamed -- see _restore_prefix_checkpoint_for_streaming.
        restorable = set(self.restorable_prefix_rows(rows))
        if any(
            row.lease is None
            or (
                int(row.prefix_reused_tokens) > 0
                and int(row.request_id) not in restorable
            )
            for row in rows
        ):
            for row in rows:
                if (
                    int(getattr(row, "prefix_reused_tokens", 0)) > 0
                    and int(row.request_id) not in restorable
                ):
                    row.mtp2_prompt_fallback_reason = "prefix_reuse_k0"
            return None
        targets = tuple(row.lease.session for row in rows)
        if any(not self._target_profile_supported(target) for target in targets):
            for row in rows:
                row.mtp2_prompt_fallback_reason = "target_profile_k0"
            return None
        # A request is refused here only when its prompt leaves no room for even
        # one generated token inside the target's own capacity. Prompt length is
        # otherwise not an admission axis: the staged long-context verifier is
        # qualified and measured, so a long prompt takes the same route a short
        # one does.
        context_misses = tuple(
            (row, target)
            for row, target in zip(rows, targets, strict=True)
            if len(row.prompt_ids) + 1 >= int(target.target_layout.max_sequence_length)
        )
        if context_misses:
            for row, _target in context_misses:
                row.mtp2_candidate_budget = 0
                row.mtp2_prompt_fallback_reason = "target_context_k0"
            return None
        if not hasattr(self, "_prompt_claims_by_request"):
            self._prompt_claims_by_request = {}
        for request_id, row in zip(pending, rows, strict=True):
            self._prompt_claims_by_request[request_id] = ResourceClaimSet.from_mapping(
                f"gguf-mtp2-prompt:{request_id}",
                {
                    "gguf_mtp2.prompt_rows": len(row.prompt_ids),
                    "gguf_mtp2.carried_hidden_rows": 1,
                    "gguf_mtp2.provider_request_slots": 1,
                },
                request_id=request_id,
                lifetime=ClaimLifetime.WORK_ITEM,
            )
        self._retire_prompt_claims(())
        missing = len(pending)
        group = (
            None
            if automatic_singleton
            else next(
                (
                    candidate
                    for candidate in self._provider_groups.values()
                    if len(candidate.request_ids) + missing
                    <= int(candidate.provider.executor.max_requests)
                ),
                None,
            )
        )
        acquired = group is None
        if group is None:
            max_positions = min(
                int(target.target_layout.max_sequence_length) for target in targets
            )
            provider_capacity = (
                1
                if automatic_singleton
                else max(len(pending), self._max_physical_requests())
            )
            try:
                provider, pool_key, _reused = self.generator._acquire_dense_mtp_draft_provider(
                    targets[0],
                    max_positions=max_positions,
                    pool_enabled=self.owner._shared_runner is not None,
                    max_requests=provider_capacity,
                )
            except BaseException:
                self._retire_prompt_claims(pending)
                raise
            if not callable(getattr(provider.executor, "enqueue_prompt_rows", None)):
                self._retire_prompt_claims(pending)
                self.generator._release_mtp_draft_runner(pool_key, provider)
                for row in rows:
                    row.mtp2_prompt_fallback_reason = "provider_no_streaming_prompt_abi"
                return None
            group = _MTP2ProviderGroup(
                key=tuple(sorted(pending)),
                provider=provider,
                provider_pool_key=pool_key,
                request_ids=set(),
            )
            self._provider_groups[group.key] = group
        created: list[int] = []
        if not hasattr(self, "_prompt_streaming_norm_buffers"):
            self._prompt_streaming_norm_buffers = {}
        checkpoint_by_id = {} if checkpoints is None else dict(checkpoints)
        try:
            for request_id, row, target in zip(pending, rows, targets, strict=True):
                # Publish provisional ownership before any fallible setup so
                # rollback also drains a reset row that never obtained a sink.
                self._prompt_streaming_group_keys[request_id] = group.key
                group.request_ids.add(request_id)
                created.append(request_id)
                group.provider.reset_request(request_id)
                checkpoint = checkpoint_by_id.get(request_id)
                if checkpoint is None:
                    checkpoint = lambda row=row: raise_if_generation_deadline_expired(
                        row.request
                    )
                hidden_size = int(group.provider.executor.hidden_size)
                hidden_nbytes = hidden_size * DType.BF16.itemsize
                target_hidden = getattr(target, "_prefill_hidden_a", None)
                if target.runner is None:
                    raise RuntimeError("GGUF target prefill runner is closed")
                # A completed DMS request releases bulk storage. Its next
                # prefill reacquires that storage lazily; the normalization
                # sink needs only a bounded row buffer, not its backing plane.
                hidden_rows = (
                    4096 if target_hidden is None
                    else int(target_hidden.nbytes) // hidden_nbytes
                )
                capacity = min(
                    len(row.prompt_ids),
                    hidden_rows,
                    # Normalization is row-local. Reuse a bounded buffer even
                    # when layer-outer DMS hands off a full-context slab.
                    4096,
                )
                if capacity <= 0:
                    raise RuntimeError(
                        "GGUF target prefill hidden storage has no row capacity"
                    )
                norm_buffer = malloc(
                    capacity * hidden_nbytes,
                    runtime=target.runtime,
                )
                self._prompt_streaming_norm_buffers[request_id] = norm_buffer

                def transform_hidden_rows(
                    src_ptr: int,
                    count: int,
                    stream: int,
                    *,
                    target=target,
                    norm_buffer=norm_buffer,
                    capacity=capacity,
                ) -> int:
                    if int(count) > int(capacity):
                        raise RuntimeError(
                            "streaming normalized hidden rows exceed capacity"
                        )
                    gguf_rmsnorm_bf16_f32_weight(
                        int(src_ptr),
                        target.runner.weights.root("output_norm").allocation().tensor.ptr,
                        norm_buffer.ptr,
                        rows=int(count),
                        hidden_size=int(target.runner.hidden_size),
                        eps=target.runner.weights.config.rms_norm_eps,
                        stream=int(stream),
                        runtime=target.runtime,
                    )
                    return int(norm_buffer.ptr)

                # The sink is the route the served engine primes a provider
                # through, so this is the hook a first-turn prefix-cache hit
                # depends on; the catch-up walks only run on the attach paths.
                # The callback is bound to this request rather than read from
                # adapter state, so two sinks in flight cannot swap rows.
                def capture_streamed_prefix(
                    boundary: int,
                    boundary_hidden_ptr: int,
                    *,
                    request_id: int = int(request_id),
                    prompt_ids: tuple[int, ...] = tuple(row.prompt_ids),
                    provider: Any = group.provider,
                    target: Any = target,
                    hidden_nbytes: int = int(hidden_nbytes),
                ) -> None:
                    self._capture_prefix_checkpoint(
                        provider,
                        request_id,
                        prompt_ids,
                        None,
                        int(boundary),
                        DeviceBuffer(int(boundary_hidden_ptr), hidden_nbytes),
                        target,
                    )

                # A prefix-cache hit is prefilled only after the reused prefix,
                # so its provider state comes from the checkpoint a previous turn
                # captured at that boundary: restore it, then stream the suffix
                # the target is about to run. The sink feeds tokens[0] against
                # the row it carries, so the suffix sink starts at the boundary
                # with the checkpoint's boundary row as the carried row.
                sink_tokens = row.prompt_ids
                sink_start_position = 0
                sink_initial_hidden = None
                reused = int(getattr(row, "prefix_reused_tokens", 0) or 0)
                if reused > 0:
                    restored = self._restore_prefix_checkpoint_for_streaming(
                        row,
                        int(request_id),
                        reused,
                        provider=group.provider,
                        hidden_size=int(hidden_size),
                    )
                    if restored is None:
                        # The checkpoint is absent, stale, or cannot be put back
                        # into a provider slot. The row's reason is already
                        # recorded; it decodes autoregressively like every hit
                        # row does today instead of failing its request.
                        self._free_prompt_streaming_norm_buffer(
                            int(request_id),
                            target=target,
                        )
                        group.provider.release_request(request_id)
                        group.request_ids.discard(request_id)
                        self._prompt_streaming_group_keys.pop(request_id, None)
                        created.remove(request_id)
                        self._retire_prompt_claims((request_id,))
                        continue
                    sink_tokens, sink_start_position, sink_initial_hidden = restored
                sink = _StreamingNextNPromptSink(
                    request_id=request_id,
                    prompt_tokens=sink_tokens,
                    hidden_size=hidden_size,
                    executor=group.provider.executor,
                    runtime=target.runtime,
                    checkpoint=checkpoint,
                    start_position=int(sink_start_position),
                    initial_hidden=sink_initial_hidden,
                    transform_hidden_rows=transform_hidden_rows,
                    max_chunk_rows=capacity,
                    prefix_capture=(
                        capture_streamed_prefix
                        if self.prefix_checkpoint_capacity is None or self.prefix_checkpoint_capacity > 0
                        else None
                    ),
                    capture_boundary=self._prefix_checkpoint_boundary(
                        len(tuple(row.prompt_ids))
                    ),
                )
                self._prompt_streaming_sinks[request_id] = sink
        except Exception:
            self._abort_prompt_streaming(tuple(created), stream=0)
            for request_id in pending:
                self._free_prompt_streaming_norm_buffer(request_id, target=None)
            if acquired and not group.request_ids:
                self._provider_groups.pop(group.key, None)
            self._retire_prompt_claims(pending)
            raise
        if acquired and not group.request_ids:
            self._provider_groups.pop(group.key, None)
            self.generator._release_mtp_draft_runner(group.provider_pool_key, group.provider)
        return tuple(
            self._prompt_streaming_sinks.get(request_id) for request_id in ids
        )

    def _prompt_streaming_sink_is_incomplete(self, sink: Any) -> bool:
        """Whether a prompt sink is missing rows it was built to consume.

        A sink that does not report its progress (a lightweight test double, or
        an executor that streams without a timeline) is treated as complete: the
        adapter only refuses a row it can prove is missing rows.
        """

        consumed = getattr(sink, "consumed_rows", None)
        total = getattr(sink, "total_rows", None)
        if consumed is None or total is None:
            return False
        return int(consumed) != int(total)

    def finish_prompt_streaming(
        self,
        request_ids: Sequence[int],
        *,
        success: bool,
        stream: int = 0,
    ) -> None:
        """Commit carried prompt rows or roll back every provider/sink owner."""

        _trace_prefix_checkpoint(
            f"finish_prompt_streaming ids={tuple(int(v) for v in request_ids)} "
            f"success={bool(success)}"
        )

        ids = tuple(int(value) for value in request_ids)
        if not success:
            self._abort_prompt_streaming(ids, stream=int(stream))
            return
        # A chunked prefill route can end a prompt without every row reaching the
        # sink (a tail chunk on a route with no hidden-row source, for example).
        # Priming from a timeline with holes in it would silently corrupt the
        # provider, so such a request falls back to autoregressive decoding with
        # the refusal recorded instead of failing.
        incomplete = tuple(
            request_id
            for request_id in ids
            if self._prompt_streaming_sink_is_incomplete(
                self._prompt_streaming_sinks[request_id]
            )
        )
        if incomplete:
            for request_id in incomplete:
                self.owner._row(request_id).mtp2_prompt_fallback_reason = (
                    "prompt_stream_incomplete_k0"
                )
            self._abort_prompt_streaming(incomplete, stream=int(stream))
            ids = tuple(value for value in ids if value not in incomplete)
            if not ids:
                return
        buffers: dict[int, DeviceBuffer] = {}
        try:
            for request_id in ids:
                sink = self._prompt_streaming_sinks[request_id]
                group = self._provider_groups[
                    self._prompt_streaming_group_keys[request_id]
                ]
                finish = getattr(group.provider.executor, "finish_prompt_priming", None)
                if callable(finish):
                    finish(request_id, stream=int(stream), synchronize=False)
                # The prefill call that consumed the last row is not necessarily
                # the one that owns the whole timeline (a reused-prefix suffix is
                # prefilled in chunks), so the sink is closed here, where the
                # prompt is known to be complete.
                close_sink = getattr(sink, "finish", None)
                if callable(close_sink):
                    close_sink(
                        request_id=int(request_id),
                        total_rows=int(getattr(sink, "total_rows", 0)),
                        stream=int(stream),
                    )
                buffers[request_id] = sink.take_final_pending_buffer()
            pending_states: dict[int, _MTP2RequestState] = {}
            for request_id in ids:
                row = self.owner._row(request_id)
                target = row.lease.session
                group_key = self._prompt_streaming_group_keys[request_id]
                group = self._provider_groups[group_key]
                verifier = (
                    Qwen35GGUFTransactionalVerifier(
                        target,
                        max_candidate_budget=self.candidate_budget,
                        quant=self.quant,
                        target_verify_mode=_target_verify_mode_for_context(
                            self.target_verify_mode,
                            backend=self.generator.backend,
                            target=target,
                            end_position=(
                                len(row.prompt_ids) + self.candidate_budget + 1
                            ),
                        ),
                        capture_prefill_gdn=True,
                    )
                    if len(ids) == 1
                    and not self._physical_c1_request(request_id)
                    and (
                        int(getattr(self.owner, "capacity", 1)) == 1
                        or self._singleton_only(request_id)
                    )
                    else None
                )
                pending_states[request_id] = _MTP2RequestState(
                    request_id=request_id,
                    provider=group.provider,
                    provider_pool_key=group.provider_pool_key,
                    provider_group_key=group_key,
                    verifier=verifier,
                    root_hidden_buffer=buffers[request_id],
                )
            for request_id, state in pending_states.items():
                row = self.owner._row(request_id)
                target = row.lease.session
                target._last_target_hidden_ptr = int(state.root_hidden_buffer.ptr)
                target._last_target_hidden_normalized = True
                self._states[request_id] = state
                row.mtp2_prompt_streaming = True
                row.mtp2_prompt_prime_rows = int(getattr(
                    self._prompt_streaming_sinks[request_id], "total_rows", len(row.prompt_ids)
                ))
                row.mtp2_prompt_carried_bytes = int(state.root_hidden_buffer.nbytes)
                row.mtp2_prompt_fallback_reason = None
                self._prompt_hidden_rows.pop(request_id, None)
        except Exception:
            for state in locals().get("pending_states", {}).values():
                if state.verifier is not None:
                    state.verifier.close()
            for request_id, buffer in buffers.items():
                target = self.owner._row(request_id).lease.session
                if request_id in self._states:
                    self._states.pop(request_id, None)
                    if int(getattr(target, "_last_target_hidden_ptr", 0)) == int(
                        buffer.ptr
                    ):
                        target._last_target_hidden_ptr = 0
                free(buffer, runtime=target.runtime)
            self._abort_prompt_streaming(ids, stream=int(stream))
            raise
        finally:
            for request_id in ids:
                sink = self._prompt_streaming_sinks.pop(request_id, None)
                self._prompt_streaming_group_keys.pop(request_id, None)
                if sink is not None:
                    sink.close()
                self._free_prompt_streaming_norm_buffer(request_id, target=None)
            self._retire_prompt_claims(ids)

    def _free_prompt_streaming_norm_buffer(
        self,
        request_id: int,
        *,
        target: Any | None,
    ) -> None:
        rid = int(request_id)
        norm_buffers = getattr(self, "_prompt_streaming_norm_buffers", None)
        if not norm_buffers:
            return
        buffer = norm_buffers.pop(rid, None)
        if buffer is None:
            return
        if target is None:
            try:
                row = self.owner._row(rid)
                target = None if row.lease is None else row.lease.session
            except (KeyError, AttributeError):
                target = None
        if target is None:
            raise RuntimeError(
                "streaming hidden normalization buffer lost its target owner"
            )
        free(buffer, runtime=target.runtime)

    def _abort_prompt_streaming(
        self,
        request_ids: Sequence[int],
        *,
        stream: int,
    ) -> None:
        groups: set[tuple[int, ...]] = set()
        for request_id in tuple(int(value) for value in request_ids):
            sink = self._prompt_streaming_sinks.pop(request_id, None)
            group_key = self._prompt_streaming_group_keys.pop(request_id, None)
            if group_key is None:
                if sink is not None:
                    sink.close()
                continue
            group = self._provider_groups.get(group_key)
            if group is not None:
                finish = getattr(group.provider.executor, "finish_prompt_priming", None)
                if callable(finish):
                    finish(request_id, stream=int(stream), synchronize=True)
                group.provider.release_request(request_id)
                group.request_ids.discard(request_id)
                groups.add(group_key)
            if sink is not None:
                sink.close()
            self._free_prompt_streaming_norm_buffer(request_id, target=None)
        for group_key in groups:
            group = self._provider_groups.get(group_key)
            if group is not None and not group.request_ids:
                self._provider_groups.pop(group_key, None)
                self.generator._release_mtp_draft_runner(
                    group.provider_pool_key,
                    group.provider,
                )
        self._retire_prompt_claims(request_ids)

    def observe_prefill_result(self, request_id: int, prompt_ids: Sequence[int], result: Any) -> None:
        rid = int(request_id)
        if os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
            print(
                f"[prefill-debug] rid={rid} registered={rid in self._intents} "
                f"hidden_seeds={getattr(result, 'hidden_seeds', None) is not None} "
                f"budget={getattr(self.owner._row(rid), 'mtp2_candidate_budget', None)}",
                file=sys.stderr,
                flush=True,
            )
        if rid not in self._intents:
            return
        # Resolve the row's prefill-time identity once: the sampled accept
        # variant is warmed below (outside the capacity-1 warmup), and the
        # capacity-1 warmup reuses the same names.
        row = self.owner._row(rid)
        target = None if row.lease is None else row.lease.session
        if target is not None:
            # Sampled graphs can be captured before provider creation. Bind the
            # same immutable profile here so opening the provider cannot change
            # the graph identity at its first device-proposal handoff.
            self._bind_target_profile_metadata(target)
        token_id = getattr(result, "token_id", None)
        budget = int(self._intents[rid])
        state = self._states.get(rid)
        if (
            int(getattr(self.owner, "capacity", 1)) > 1
            or self._physical_c1_request(rid)
        ):
            prepare_device_commit = getattr(
                target,
                "prepare_external_verify_state_commit",
                None,
            )
            if callable(prepare_device_commit):
                prepare_device_commit()
        if (
            target is not None
            and token_id is not None
            and self._sampled_accept_candidate(rid)
            and native_target_graph_alias(
                target, budget, device_accept=True, sampled=True,
            ) is None
        ):
            # Warm the sampled accept variant independently of the row's
            # verifier. This hook is the only capture site and it runs at
            # prefill, while the verifier is created on the row's first
            # admitted cycle; the verify path never captures with an
            # in-flight proposal, so without this a sampled row keeps the
            # host accept (one full-vocabulary logits row per verified
            # prefix) for its whole life and every cycle declines the
            # device plan for a missing graph.
            warm_target = getattr(
                target,
                "prepare_native_spec_target_graph",
                None,
            )
            if callable(warm_target):
                try:
                    warm_target(
                        (int(token_id), *((0,) * budget)),
                        request_id=rid,
                        sampled_accept=True,
                        capture_prefill_gdn=True,
                    )
                except Exception as exc:
                    if state is not None:
                        state.device_chain_prepare_error = (
                            f"sampled-warmup {type(exc).__name__}:{exc}"
                        )

        if int(getattr(self.owner, "capacity", 1)) == 1:
            if (
                state is not None
                and state.verifier is not None
                and target is not None
                and token_id is not None
            ):
                try:
                    prepare_proposal = getattr(
                        state.provider,
                        "prepare_device_proposal",
                        None,
                    )
                    prepare_target = getattr(
                        target,
                        "prepare_native_spec_target_graph",
                        None,
                    )
                    if callable(prepare_proposal):
                        prepare_proposal(rid, candidate_budget=budget)
                    if callable(prepare_target):
                        prepare_target(
                            (int(token_id), *((0,) * budget)),
                            request_id=rid,
                            capture_prefill_gdn=True,
                        )
                        if self._sampled_accept_candidate(rid):
                            # The sampled variant is warmed at prefill, before
                            # this verifier exists; this second call covers a row
                            # that reaches prefill already owning one.
                            prepare_target(
                                (int(token_id), *((0,) * budget)),
                                request_id=rid,
                                sampled_accept=True,
                                capture_prefill_gdn=True,
                            )
                    for bucket_budget in range(1, budget + 1):
                        draft = DraftBatch(
                            request_ids=(rid,),
                            candidate_tokens=(0,) * bucket_budget,
                            parent_positions=tuple(
                                int(target.position) + depth - 1
                                for depth in range(1, bucket_budget + 1)
                            ),
                            draft_depths=tuple(
                                range(1, bucket_budget + 1)
                            ),
                            row_to_request=(rid,) * bucket_budget,
                            mode="verify_chain",
                        )
                        verify_batch = TargetVerifyBatch.from_draft(
                            draft,
                            root_tokens=(int(token_id),),
                            root_positions=(int(target.position),),
                        )
                        for execution_route in ("graph", "eager"):
                            state.verifier.graph_bucket(
                                (
                                    "specdec2",
                                    "verify_chain",
                                    bucket_budget + 1,
                                    execution_route,
                                ),
                                verify_batch,
                            )
                    state.device_chain_prepare_error = None
                except Exception as exc:
                    state.device_chain_prepare_error = (
                        f"{type(exc).__name__}:{exc}"
                    )
        hidden = getattr(result, "hidden_seeds", None)
        if hidden is None:
            self._prompt_hidden_rows.pop(rid, None)
            if rid in self._states:
                return
            # The prompt finish returned no hidden rows and this row owns no
            # provider state: record why, because a row in this state is refused
            # by every later capability call and would otherwise publish no
            # reason at all. A reused prefix is the common cause -- the reused
            # tokens are never prefilled, so the full-prompt rows a provider
            # needs cannot exist.
            row = self.owner._row(rid)
            if row is not None and getattr(row, "mtp2_prompt_fallback_reason", None) is None:
                row.mtp2_prompt_fallback_reason = (
                    "prefix_reuse_k0"
                    if int(getattr(row, "prefix_reused_tokens", 0) or 0) > 0
                    else "prompt_hidden_rows_unavailable"
                )
            return
        rows = np.ascontiguousarray(hidden, dtype=np.float32)
        expected_rows = len(tuple(prompt_ids))
        hidden_size = int(getattr(self.owner._shared_runner, "hidden_size", 0))
        if rows.shape != (expected_rows, hidden_size):
            raise RuntimeError(
                "GGUF MTP2 prefill hidden rows have shape "
                f"{rows.shape}, expected {(expected_rows, hidden_size)}"
            )
        self._prompt_hidden_rows[rid] = rows

    def _decline(self, reason: str):
        """Record why a speculative capability was refused, then refuse it.

        Admission has many independent gates; without a recorded reason a
        non-engaging cell is indistinguishable from a disabled one. The
        attribute is always set (cheap) and echoed to stderr only when
        HIPENGINE_MTP2_TRACE_DECLINE is set. ``_decline_serial`` lets the
        caller tell a decline recorded by *this* call from a stale one left by
        an earlier call, which is what makes the per-row readiness report
        trustworthy.
        """

        self._decline_serial = int(getattr(self, "_decline_serial", 0)) + 1
        self._last_capability_decline = str(reason)
        if os.environ.get("HIPENGINE_MTP2_TRACE_DECLINE", "").strip() not in {"", "0"}:
            seen = getattr(self, "_declines_traced", None)
            if seen is None:
                seen = set()
                self._declines_traced = seen
            if reason not in seen:
                seen.add(reason)
                print(f"[mtp2-decline] {reason}", file=sys.stderr, flush=True)
        return None

    def _sampled_route_qualified(self) -> bool:
        """Advertise processed acceptance when the plugin implements it.

        This is a static mode advertisement, not request admission. The serving
        resolver and physical-cell planner still check storage, depth, width,
        resources and request semantics before provider mutation. The answer is
        the plugin's capability declaration, so an unfamiliar artifact that the
        kernels can execute is not withheld for want of a measurement.
        """

        return sampled_route_qualified_for(getattr(self, "generator", None))

    def _sampled_route_request(self, request_id: int) -> bool:
        """Return whether this request's due cycle must use the sampled route."""

        _qualified = self._sampled_route_qualified()
        import os as _os
        if _os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
            import sys as _sys
            _row = self.owner._row(int(request_id))
            _params = getattr(_row, "sampling_request", None) or getattr(_row, "request", None)
            print(
                f"[route-debug] rid={request_id} qualified={_qualified} "
                f"row={type(_row).__name__ if _row is not None else None} "
                f"native_greedy={getattr(_row, 'native_greedy', None)} "
                f"native_sampler={getattr(_row, 'native_sampler', None)} "
                f"params={type(_params).__name__ if _params is not None else None} "
                f"mode={None if _params is None else speculative_sampling_mode(_params)}",
                file=_sys.stderr,
                flush=True,
            )
        if not _qualified:
            return False
        row = self.owner._row(int(request_id))
        if row is None:
            return False
        recorded = self._sampling_mode_by_request.get(int(request_id))
        if recorded is not None:
            return recorded == "sampled"
        params = getattr(row, "sampling_request", None) or getattr(row, "request", None)
        if params is None:
            return False
        return speculative_sampling_mode(params) == "sampled"

    def _sampled_accept_candidate(self, request_id: int) -> bool:
        """Whether this row may need the captured sampled accept variant.

        The warmup runs at prefill, before the planner has published a mode for
        the row, and the row's raw request still carries the thinking-budget
        fields the server relaxes for the MTP path, so the planner's own
        predicate answers "processed" at that point. The variant is therefore
        captured for native full-vocabulary rows without processors; the plan
        gate still decides whether a cycle uses it.
        """

        if not self._sampled_route_qualified():
            return False
        row = self.owner._row(int(request_id))
        if row is None or not bool(getattr(row, "native_sampler", False)):
            return False
        params = getattr(row, "sampling_request", None) or getattr(row, "request", None)
        if params is None:
            return False
        from hipengine.runtime.native_sampler import _needs_processors

        return (
            float(getattr(params, "temperature", 0.0)) > 0.0
            and int(getattr(params, "top_k", 0)) == 0
            and not _needs_processors(params)
            and getattr(self.generator, "native_sampler_algorithm", "sorted") == "sorted"
        )

    def _device_sampled_accept_plan(
        self,
        request_id: int,
        target: Any,
        candidate_budget: int,
    ) -> "_DeviceSampledAcceptPlan | None":
        """Return a device sampled-accept plan for this row, or None.

        The graph uses the same sorted native sampler as AR, with immutable
        request parameters and absolute-position RNG inputs. Processor-bearing
        and bounded-top-k requests use the eager acceptance path.
        """

        from hipengine.runtime.native_sampler import _needs_processors

        def _decline(reason: str) -> None:
            if os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
                print(
                    f"[sampled-plan] rid={int(request_id)} declined: {reason}",
                    file=sys.stderr,
                    flush=True,
                )

        row = self.owner._row(int(request_id))
        if row is None or not bool(getattr(row, "native_sampler", False)):
            _decline("row missing or host sampler")
            return None
        if getattr(target, "native_sampler_algorithm", "sorted") != "sorted":
            _decline("strict sampler uses eager native selection")
            return None
        state = getattr(row, "sampling_state", None)
        params = getattr(row, "sampling_request", None) or getattr(row, "request", None)
        if state is None or params is None:
            _decline("no sampling state or params")
            return None
        # The planner's resolved mode, not the row's raw request: a temperature
        # request carries EOS, and the raw request then reads as "processed"
        # while the planner (which sees the scheduler's resolved params) calls
        # the same row "sampled". Reading the raw request here silently kept
        # every sampled row on the host accept, which is the 5.3x cycle.
        recorded = self._sampling_mode_by_request.get(int(request_id))
        if recorded is not None:
            if recorded != "sampled":
                _decline(f"planner mode {recorded!r}")
                return None
        elif speculative_sampling_mode(params) != "sampled":
            _decline(
                "raw request mode "
                f"{speculative_sampling_mode(params)!r} with no recorded planner mode"
            )
            return None
        if _needs_processors(params):
            _decline("parameters need logits processors")
            return None
        if int(getattr(params, "top_k", 0)) != 0:
            _decline("bounded top-k uses eager native selection")
            return None
        if getattr(state, "tool_call_constraint_state", None) is not None:
            _decline("active tool-call constraint")
            return None
        if getattr(state, "_json_object_constraint", None) is not None:
            _decline("active json-object constraint")
            return None
        if bool(getattr(state, "has_forced_tokens", False)):
            _decline("pending forced tokens")
            return None
        if logprobs_requested(params):
            # The captured graph accepts on the device and returns no logits row
            # to the host, so there is nothing to report a published token's
            # logprob from. The eager native path reports the sampler's own
            # per-row value, which is what the autoregressive route reports.
            _decline("logprobs requested; the graph accept has no host logits rows")
            return None
        temperature = float(getattr(params, "temperature", 0.0))
        if not temperature > 0.0:
            _decline("temperature is zero")
            return None
        budget = int(candidate_budget)
        if native_target_graph_alias(target, budget, device_accept=True, sampled=True) is None:
            request_state = self._states.get(int(request_id))
            warmup_error = getattr(request_state, "device_chain_prepare_error", None)
            _decline(
                f"eager native sampler for uncaptured depth {budget}"
                + (f" (warmup error: {warmup_error})" if warmup_error else "")
            )
            return None
        return _DeviceSampledAcceptPlan(
            params=params,
            seed=int(state.seed),
            step_index=int(state.step_index),
            rows=budget + 1,
        )

    def capability(
        self,
        request_semantics: Sequence[SpeculativeRequestSemantics],
    ) -> SpeculativeCapability | None:
        """Resolve the capability and publish the outcome on every row it asked about.

        The resolution itself lives in ``_capability_impl``; this wrapper exists
        so every refusal path -- recorded or silent -- reports the row's own
        provider readiness. A row refused here used to publish nothing but the
        planner's ``no_provider``, which is indistinguishable from a row whose
        provider was still priming.
        """

        semantics = tuple(request_semantics)
        decline_serial = int(getattr(self, "_decline_serial", 0))
        silent_serial = int(getattr(self, "_silent_decline_serial", 0))
        result = self._capability_impl(semantics)
        self._note_capability_readiness(
            semantics,
            result,
            decline_serial=decline_serial,
            silent_serial=silent_serial,
        )
        return result

    def _priming_source(self, request_id: int) -> tuple[str, str | None]:
        """Classify this row's draft-provider priming source.

        Returns ``(source, invalid_reason)``. ``source`` names where provider
        state would come from; ``invalid_reason`` is None only when that source
        is complete and current for the row's decode position, and otherwise
        names why the row must be served autoregressively instead.

        The buffered prompt rows are the one source that can be *present but
        unusable*, in two ways that used to be invisible:

        * Incomplete. The catch-up walk requires one hidden row per prompt
          token and raises ``ValueError`` when the shape disagrees, so a prompt
          that started without a sink -- leaving only a partial buffer -- turned
          a scheduling outcome into an engine execution failure instead of an
          autoregressive fallback.
        * Stale. The catch-up walk leaves the provider at the row's first draft
          step: it hands the target the last prompt hidden row, which the draft
          step consumes together with the next root token. That is the row's
          current position only while the row has generated at most that one
          token. A row admitted later -- after a refusal that has since cleared
          -- would draft from the prompt's end while the target is several
          tokens ahead, and because the target verifies every candidate the
          cost is silent acceptance loss rather than a wrong answer.

        Live provider state needs no such check: it advances with the row. A
        source that cannot be inspected (no ``shape``, no ``prompt_ids``) is
        reported valid, because every production buffer is an array and every
        production row carries its prompt, so the guard is active where it
        matters and a test double is not turned into a fabricated refusal.
        """

        rid = int(request_id)
        if rid in self._states:
            return PRIMING_SOURCE_LIVE, None
        row = self.owner._row(rid)
        reused = int(getattr(row, "prefix_reused_tokens", 0) or 0)
        if reused > 0:
            # A prefix-cache hit is prefilled only after the reused prefix, so
            # its provider state cannot come from prompt rows at all: it comes
            # from the checkpoint a previous turn captured at this boundary.
            return self._restored_priming_source(row, rid, reused)
        buffered = self._prompt_hidden_rows.get(rid)
        if buffered is None:
            return PRIMING_SOURCE_ABSENT, "provider_state_absent"
        prompt_ids = tuple(getattr(row, "prompt_ids", ()) or ())
        shape = getattr(buffered, "shape", None)
        if (
            shape is not None
            and len(shape) == 2
            and prompt_ids
            and int(shape[0]) != len(prompt_ids)
        ):
            return PRIMING_SOURCE_BUFFERED, "prompt_buffer_incomplete_k0"
        slot = getattr(row, "slot", None)
        generated = (
            len(tuple(getattr(slot, "generated_ids", ()) or ()))
            if slot is not None
            else 0
        )
        if generated > 1:
            return PRIMING_SOURCE_BUFFERED, "prompt_buffer_stale_k0"
        return PRIMING_SOURCE_BUFFERED, None

    def _restored_priming_source(
        self,
        row: Any,
        request_id: int,
        reused: int,
    ) -> tuple[str, str | None]:
        """Classify a prefix-cache hit row's restored-checkpoint source.

        The checkpoint is content, not ownership: it is keyed by the token
        prefix and validated against the row's current block ids, so a hit whose
        ids have moved is a miss rather than a restore into the wrong blocks.
        The currency rule is the same one the buffered source carries -- a
        restore lands the provider at the boundary, which is the row's current
        position only while the row has generated at most that first token.
        """

        checkpoint = self._lookup_prefix_checkpoint(row, request_id, reused)
        if checkpoint is None:
            return PRIMING_SOURCE_RESTORED, "restored_checkpoint_absent_k0"
        slot = getattr(row, "slot", None)
        generated = (
            len(tuple(getattr(slot, "generated_ids", ()) or ()))
            if slot is not None
            else 0
        )
        if generated > 1:
            return PRIMING_SOURCE_RESTORED, "restored_checkpoint_stale_k0"
        if checkpoint.boundary_hidden is None:
            # A restore without the boundary row cannot hand the first draft
            # step the row it consumes, so the row is served autoregressively.
            return PRIMING_SOURCE_RESTORED, "restored_checkpoint_hidden_absent_k0"
        # The checkpoint is complete and current, and the sink that streams the
        # row's suffix is built from it at activation (see
        # _restore_prefix_checkpoint_for_streaming), so the row can prime.
        return PRIMING_SOURCE_RESTORED, None

    def restorable_prefix_rows(self, rows: Any) -> tuple[int, ...]:
        """Request ids whose reused prefix has a checkpoint that can be restored.

        A pure query: it validates the checkpoint the same way priming does
        without restoring or consuming anything, so the runner can decide
        whether a hit row may claim a provider before it opens a sink.
        """

        restorable: list[int] = []
        for row in rows:
            reused = int(getattr(row, "prefix_reused_tokens", 0) or 0)
            if reused <= 0:
                continue
            request_id = int(row.request_id)
            checkpoint = self._lookup_prefix_checkpoint(row, request_id, reused)
            if checkpoint is None or checkpoint.boundary_hidden is None:
                continue
            restorable.append(request_id)
        return tuple(restorable)

    def _restore_prefix_checkpoint_for_streaming(
        self,
        row: Any,
        request_id: int,
        reused: int,
        *,
        provider: Any,
        hidden_size: int,
    ) -> tuple[tuple[int, ...], int, Any] | None:
        """Restore a hit row's checkpoint and return its warm sink inputs.

        Returns ``(suffix_tokens, start_position, initial_hidden)`` for the sink
        that will stream the suffix the target is about to prefill, or ``None``
        after recording why the row cannot be primed. A restore that cannot be
        performed is never raised: the checkpoint is an optimization, and a
        request must not fail because its prefix could not be put back.
        """

        checkpoint = self._lookup_prefix_checkpoint(row, request_id, reused)
        if checkpoint is None:
            row.mtp2_prompt_fallback_reason = "restored_checkpoint_absent_k0"
            return None
        if checkpoint.boundary_hidden is None:
            # Without the boundary row there is nothing for the first draft step
            # to consume, so the restored provider would draft from a position
            # the walk never reached.
            row.mtp2_prompt_fallback_reason = "restored_checkpoint_hidden_absent_k0"
            return None
        restore = getattr(provider.executor, "restore_prefix_state", None)
        if not callable(restore):
            row.mtp2_prompt_fallback_reason = "restored_checkpoint_unrestorable_k0"
            return None
        try:
            restore(checkpoint, int(request_id))
        except Exception:
            row.mtp2_prompt_fallback_reason = "restored_checkpoint_restore_failed_k0"
            return None
        prompt_ids = tuple(int(token) for token in row.prompt_ids)
        prefix_len = int(checkpoint.prefix_len)
        initial_hidden = Tensor.from_handle(
            int(checkpoint.boundary_hidden.ptr),
            (1, int(hidden_size)),
            DType.BF16,
            Device("hip", 0),
        )
        return prompt_ids[prefix_len:], prefix_len, initial_hidden

    def _lookup_prefix_checkpoint(
        self,
        row: Any,
        request_id: int,
        reused: int,
    ) -> Any | None:
        """Return the validated checkpoint for this row's reused prefix, if any."""

        store = getattr(self, "_prefix_checkpoint_store_instance", None)
        if store is None:
            return None
        key_provider = getattr(self, "prefix_checkpoint_key", None)
        if not callable(key_provider):
            return None
        prompt_ids = tuple(getattr(row, "prompt_ids", ()) or ())
        if len(prompt_ids) < int(reused):
            return None
        try:
            block_ids = key_provider(int(request_id), int(reused))
        except Exception:
            return None
        if not block_ids:
            return None
        return store.get(prompt_ids[: int(reused)], tuple(block_ids))

    def _note_capability_readiness(
        self,
        semantics: Sequence[SpeculativeRequestSemantics],
        result: SpeculativeCapability | None,
        *,
        decline_serial: int,
        silent_serial: int,
    ) -> None:
        """Publish readiness (and the decline reason) for each request asked about."""

        note = getattr(self.owner, "note_provider_readiness", None)
        if not callable(note):
            return
        if result is not None:
            for item in semantics:
                request_id = int(item.request_id)
                source, invalid_reason = self._priming_source(request_id)
                if invalid_reason is not None:
                    # A granted capability whose source is unusable cannot be
                    # reported ready: the buffer is present but the row will be
                    # refused, and readiness exists to make that visible.
                    note(
                        request_id,
                        PROVIDER_ABSENT,
                        invalid_reason,
                        source == PRIMING_SOURCE_LIVE,
                    )
                    continue
                readiness = (
                    PROVIDER_READY
                    if source == PRIMING_SOURCE_LIVE
                    else PROVIDER_PROMPT_BUFFERED
                )
                note(request_id, readiness, None, source == PRIMING_SOURCE_LIVE)
            return
        declined = int(getattr(self, "_decline_serial", 0)) != int(decline_serial)
        if declined:
            state = PROVIDER_DECLINED
            reason = self._last_capability_decline
        elif int(getattr(self, "_silent_decline_serial", 0)) != int(silent_serial):
            state = PROVIDER_ABSENT
            reason = getattr(self, "_last_capability_silent_reason", None)
        else:
            # A refusal with no recorded gate: report the absence without
            # inventing a reason for it.
            state = PROVIDER_ABSENT
            reason = "capability_refused_without_a_recorded_reason"
        for item in semantics:
            request_id = int(item.request_id)
            # A refusal says nothing about whether this row still holds provider
            # state, and the two have opposite lifecycle consequences: a row
            # refused by its realized width keeps the provider it may use again
            # when its group narrows, while a row whose state is gone cannot
            # speculate until something primes it again.
            note(
                request_id,
                state,
                reason,
                int(request_id) in self._states,
            )

    def _capability_impl(
        self,
        request_semantics: Sequence[SpeculativeRequestSemantics],
    ) -> SpeculativeCapability | None:
        semantics = tuple(request_semantics)
        for item in semantics:
            mode = str(getattr(item, "sampling_mode", "") or "")
            if mode:
                self._sampling_mode_by_request[int(item.request_id)] = mode
        physical_max_requests = self._max_physical_requests()
        import os as _os
        if _os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
            import sys as _sys
            print(
                f"[cap-debug] enabled={self.enabled} max_width={physical_max_requests} "
                f"semantics={[(s.request_id, s.sampling_mode) for s in semantics]}",
                file=_sys.stderr,
                flush=True,
            )
        if not self.enabled or not (
            1 <= len(semantics) <= physical_max_requests
        ):
            return self._decline(
                f"width {len(semantics)} outside 1..{physical_max_requests}"
                if self.enabled
                else "adapter disabled"
            )
        static_eligibilities = tuple(
            self._static_eligibility(item.request_id)
            for item in semantics
        )
        static_bounds = tuple(
            int(eligibility.max_realized_group_rows)
            for eligibility in static_eligibilities
            if eligibility is not None
        )
        if static_bounds and len(semantics) > min(static_bounds):
            return self._decline(
                f"width {len(semantics)} exceeds static group bound {min(static_bounds)}"
            )
        static_candidate_bounds = tuple(
            int(eligibility.max_candidate_count)
            for eligibility in static_eligibilities
            if eligibility is not None
        )
        max_candidate_count = min(
            self.candidate_budget,
            *(static_candidate_bounds or (self.candidate_budget,)),
        )
        if not self._physical_width_depth_admitted_for_group(
            len(semantics),
            max_candidate_count,
            [item.request_id for item in semantics],
        ):
            return self._decline(
                f"cell (C{len(semantics)}, K{max_candidate_count}) not in policy "
                f"{self._physical_width_depth_policy()}"
            )
        singleton_only = tuple(
            self._singleton_only(item.request_id)
            for item in semantics
        )
        physical_c1 = tuple(
            self._physical_c1_request(item.request_id)
            for item in semantics
        )
        targets = []
        for item in semantics:
            rid = int(item.request_id)
            if rid not in self._intents or rid in self._disabled_requests:
                return self._decline(f"request {rid} unregistered or disabled")
            row = self.owner._row(rid)
            source_reason = self._priming_source(rid)[1]
            if (
                not (row.native_greedy or self._sampled_route_request(rid))
                or not row.first_token_emitted
                or row.lease is None
                or row.slot is None
                or source_reason is not None
            ):
                if _os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
                    import sys as _sys

                    print(
                        f"[cap-silent-none] rid={rid} "
                        f"sampled_route={self._sampled_route_request(rid)} "
                        f"native_greedy={row.native_greedy} "
                        f"first_token_emitted={row.first_token_emitted} "
                        f"lease={row.lease is not None} "
                        f"budget={getattr(row, 'mtp2_candidate_budget', None)} "
                        f"intent={rid in self._intents} "
                        f"state={rid in self._states} "
                        f"prompt_hidden={rid in self._prompt_hidden_rows} "
                        f"slot_type={type(row.slot).__name__ if row.slot is not None else None} "
                        f"slot_tokens={len(row.slot.generated_ids) if row.slot is not None else None} "
                        f"prefill_seen={getattr(row, 'prefill_tokens_seen', None)} "
                        f"fallback_output={row.fallback_output is not None} "
                        f"prompt_fallback={getattr(row, 'mtp2_prompt_fallback_reason', None)} "
                        f"owner={type(self.owner).__name__}",
                        file=_sys.stderr,
                        flush=True,
                    )
                # A silent refusal is still a refusal: name the condition that
                # failed so the row's readiness is reported as absent-with-reason
                # instead of as an unexplained ``no_provider`` planner reason.
                if not (row.native_greedy or self._sampled_route_request(rid)):
                    silent_reason = "row_not_admitted_to_speculation"
                elif not row.first_token_emitted:
                    silent_reason = "first_token_pending"
                elif row.lease is None:
                    silent_reason = "row_has_no_lease"
                elif row.slot is None:
                    silent_reason = "row_has_no_slot"
                elif source_reason is not None:
                    silent_reason = source_reason
                else:
                    silent_reason = "provider_state_unavailable"
                self._silent_decline_serial = (
                    int(getattr(self, "_silent_decline_serial", 0)) + 1
                )
                self._last_capability_silent_reason = silent_reason
                return None
            target = row.lease.session
            # A compact-DMS row is journaled by the store's own transaction
            # (Qwen35GGUFTransactionalVerifier selects _DMSStoreJournal for a
            # session carrying a _dms_backend, which snapshots per-head live
            # counts, token positions, eviction, host payload and scales, the
            # allocator ownership, and the device store). The resident span
            # journal could not serve this row: its writes land in per-head
            # extents with per-slot payload and scale planes, so a journaled
            # commit would publish a prefix the store never wrote.
            if not self._target_profile_supported(target):
                return self._decline("target execution profile unsupported")
            targets.append(target)
        if len(semantics) == 1:
            existing = self._states.get(int(semantics[0].request_id))
            owner = getattr(targets[0], "_target_scratch_owner", None)
            automatic_singleton = bool(singleton_only[0])
            physical_c1_singleton = bool(physical_c1[0])
            eligibility = static_eligibilities[0]
            physical_singleton = bool(
                eligibility is not None
                and eligibility.eligible
                and int(eligibility.max_realized_group_rows) > 1
            )
            if (
                existing is not None
                and existing.verifier is None
                and not physical_singleton
                and not physical_c1_singleton
            ) or (
                not automatic_singleton
                and not physical_singleton
                and not physical_c1_singleton
                and (
                    int(getattr(owner, "slot_count", 1)) > 1
                    or int(getattr(self.owner, "capacity", 1)) > 1
                )
            ):
                return self._decline(
                    "c1 singleton shape refused: "
                    f"existing_state={existing is not None}, "
                    f"automatic_singleton={automatic_singleton}, "
                    f"physical_singleton={physical_singleton}, "
                    f"slot_count={int(getattr(owner, 'slot_count', 1))}, "
                    f"capacity={int(getattr(self.owner, 'capacity', 1))}"
                )
        # Streaming activation spans the target's whole capacity. The 1,023
        # admission window is gone: it was a guard over unmeasured territory, not
        # a capability bound, and the long-context verifier is now qualified and
        # measured (see the note at the head of this module).
        max_context = min(
            int(target.target_layout.max_sequence_length) for target in targets
        )
        sampled_route_qualified = self._sampled_route_qualified()
        realized_verify_modes = {
            str(state.verifier.target_verify_mode)
            for item in semantics
            if (state := self._states.get(int(item.request_id))) is not None
            and state.verifier is not None
        }
        if len(realized_verify_modes) > 1:
            return self._decline(
                f"mixed target verify modes {sorted(realized_verify_modes)}"
            )
        realized_verify_mode = (
            next(iter(realized_verify_modes))
            if realized_verify_modes
            else self.target_verify_mode
        )
        profile = str(getattr(self.generator, "execution_profile", None) or "legacy_exact")
        max_requests = physical_max_requests
        max_frontier_rows = max_requests * (max_candidate_count + 1)
        group_width = len(semantics)
        listed_proposal_widths = [
            width
            for width in (1, 2, 4, 8)
            if (width, max_candidate_count) in self._physical_width_depth_policy()
        ]
        # The realized due group is one physical group. The listed widths are a
        # ceiling list that ``_physical_groups`` decomposes against, so an
        # admitted cell the table does not list has to name its own width or
        # the group would silently split into narrower passes.
        proposal_widths = set(listed_proposal_widths)
        if self._physical_width_depth_admitted_for_group(
            group_width,
            max_candidate_count,
            [item.request_id for item in semantics],
        ):
            proposal_widths.add(int(group_width))
        proposal_widths = tuple(sorted(proposal_widths))
        return SpeculativeCapability(
            capability_key=(
                f"gguf_mtp2_c{max_requests}:{self.generator.backend}:{self.quant}:"
                f"{realized_verify_mode}:{max_candidate_count}"
            ),
            target_key=str(getattr(self, "target_key", "qwen_dense_gguf")),
            provider_key=str(
                getattr(self, "provider_key", "qwen_nextn_dense")
            ),
            method_key="mtp2",
            policy_fingerprint=(
                f"{getattr(self, 'policy_prefix', 'dense-nextn')}:"
                f"{realized_verify_mode}:b{max_candidate_count}:"
                "prompt-streaming"
                f"{int(getattr(self, 'physical_prompt_streaming', False))}:"
                "extra-rowtiles"
                f"{int(getattr(self, 'production_physical_extra_rowtiles', False))}:"
                "q5-rowtile"
                f"{int(getattr(self, 'production_physical_q5_rowtile', False))}:"
                "q6-rowtile"
                f"{int(getattr(self, 'production_physical_q6_rowtile', False))}:"
                "q6-mixed-rowtiles"
                f"{int(getattr(self, 'production_physical_q6_mixed_rowtiles', False))}:"
                "exact-target-rows"
                f"{','.join(str(value) for value in getattr(self, 'production_exact_target_row_counts', ()))}"
            ),
            execution_profile=profile,
            kv_backend_key=str(getattr(target, "kv_storage_dtype", "bf16")),
            attachment=ProviderAttachment.TARGET_ATTACHED,
            catchup_mode=ProviderCatchupMode.TARGET_OUTPUT,
            supported_modes=("verify_chain",),
            supported_sampling_modes=(
                ("greedy", "sampled") if sampled_route_qualified else ("greedy",)
            ),
            max_requests=max_requests,
            max_candidates_per_request=max_candidate_count,
            max_frontier_rows=max_frontier_rows,
            proposal_widths=proposal_widths,
            target_row_buckets=tuple(range(2, max_frontier_rows + 1)),
            target_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            provider_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            graph_supported=realized_verify_mode == "native",
            eager_supported=True,
            strict_fallback_key="gguf_target_ar",
            max_context_tokens=max_context,
            kv_binding=SpeculativeKVBinding.for_resident_target(
                target=target,
                storage_view_key=str(getattr(target, "kv_storage_dtype", "bf16")),
                topology_key="gguf_paged_dense",
                transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            ),
        )

    def partition_max_requests(self, request_ids: Sequence[int]) -> int:
        """Return a physical subgroup bound without selecting a future due C/K."""

        ids = tuple(int(value) for value in request_ids)
        if not self.enabled or not ids:
            return 0
        eligibility = tuple(self._static_eligibility(request_id) for request_id in ids)
        physical_max_requests = self._max_physical_requests()
        owner_capacity = max(1, int(getattr(self.owner, "capacity", 1)))
        static_bounds = [
            0 if row is None else int(row.max_realized_group_rows)
            for row in eligibility
        ]
        valid = not any(row is None or not row.eligible for row in eligibility)
        bound = (
            min(physical_max_requests, owner_capacity, *static_bounds)
            if valid
            else 0
        )
        # Exact automatic-singleton evidence must fail the composed due group to
        # K0; it may not be reinterpreted as many independently profitable C1s.
        # An explicitly qualified physical-C1 request (rows==1 evidence, listed
        # (1, K) cell, package route flag) resolves bound 1 and rides the packed
        # one-row provider group, never the legacy singleton verifier. A
        # multi-request due batch of C1-qualified rows stays closed: it must not
        # decompose into serial singleton MTP cycles.
        if len(ids) == 1 and bound == 1 and self._physical_c1_request(ids[0]):
            resolved = 1
        else:
            resolved = bound if bound > 1 else 0
        # M5 whole-batch routing: over-width due batches measured slower as MTP
        # sub-groups fall through to one full-batch AR decode.
        route = backend_package_capability(
            str(getattr(self.generator, "backend", "") or ""),
            "GGUF_SPECDEC2_MTP2_BATCH_ROUTE_ABOVE_REQUESTS",
            {},
        )
        if resolved and isinstance(route, Mapping):
            profile_value = getattr(self.generator, "execution_profile", None)
            profile = str(getattr(profile_value, "value", profile_value) or "")
            threshold = route.get(profile)
            if threshold is not None and len(ids) > int(threshold):
                resolved = 0
        self._last_partition_contract = {
            "request_ids": list(ids),
            "static_max_realized_group_rows": static_bounds,
            "owner_capacity": owner_capacity,
            "physical_max_requests": physical_max_requests,
            "resolved_max_requests": resolved,
        }
        return resolved

    def claims_fit(self, plan: SpecRequestPlan) -> bool:
        request_ids = tuple(int(value) for value in plan.speculative_request_ids)
        candidate_counts = tuple(
            int(value)
            for value in getattr(plan, "candidate_counts", ())
            if int(value) > 0
        )
        realized_depth = max(candidate_counts, default=self.candidate_budget)
        counts = candidate_counts or (self.candidate_budget,) * len(request_ids)
        # A listed performance cell does not widen any request's safety row.
        # Recheck at the final claims boundary, including explicit cells.
        if len(counts) != len(request_ids) or any(
            (row := self._static_eligibility(rid)) is None
            or not row.eligible
            or len(request_ids) > int(row.max_realized_group_rows)
            or count > min(self.candidate_budget, int(row.max_candidate_count))
            for rid, count in zip(request_ids, counts)
        ):
            return False
        physical_singleton = bool(
            len(request_ids) == 1
            and (eligibility := self._static_eligibility(request_ids[0])) is not None
            and eligibility.eligible
            and int(eligibility.max_realized_group_rows) > 1
        )
        return bool(
            self.enabled
            and self._active_claims is None
            # The staged target result owns every due request in the plan. A
            # mixed positive-K/K0 group needs a separately declared partition;
            # this adapter must fail it closed before provider mutation.
            and tuple(int(value) for value in plan.request_ids) == request_ids
            and 1 <= len(request_ids) <= self._max_physical_requests()
            and self._physical_width_depth_admitted_for_group(
                len(request_ids),
                realized_depth,
                request_ids,
            )
            and not (
                len(request_ids) == 1
                and int(getattr(self.owner, "capacity", 1)) > 1
                and not self._singleton_only(request_ids[0])
                and not self._physical_c1_request(request_ids[0])
                and not physical_singleton
            )
            and not any(
                request_id in self._disabled_requests
                for request_id in plan.speculative_request_ids
            )
        )

    def prepare_k0(
        self,
        plan: SpecRequestPlan,
        request_semantics: Sequence[SpeculativeRequestSemantics],
        *,
        stream: int | None = None,
    ) -> None:
        del request_semantics, stream
        reason_by_id = dict(zip(plan.request_ids, plan.reasons, strict=True))
        k0_by_id = dict(
            zip(
                plan.request_ids,
                getattr(
                    plan,
                    "k0_classes",
                    tuple(
                        SpecK0Class.TRANSITIONAL
                        if reason in {
                            SpecPlanReason.NO_PROVIDER,
                            SpecPlanReason.POLICY_SELECTED_AR,
                        }
                        else SpecK0Class.PURE
                        for reason in plan.reasons
                    ),
                ),
                strict=True,
            )
        )
        ids = tuple(
            int(request_id)
            for request_id in plan.request_ids
            if int(request_id) in self._intents
            and int(request_id) not in self._disabled_requests
            and (
                int(request_id) in self._states
                or int(request_id) in self._prompt_hidden_rows
            )
        )
        attach = tuple(
            request_id
            for request_id in ids
            if request_id not in self._states
            and reason_by_id[request_id] is SpecPlanReason.NO_PROVIDER
            and self.owner._row(request_id).lease is not None
            and self._target_profile_supported(
                self.owner._row(request_id).lease.session
            )
        )
        if attach:
            for request_id in attach:
                self.owner._flush_row_owner(self.owner._row(request_id))
            self._ensure_request_states(attach)
        for rid in ids:
            row = self.owner._row(rid)
            if row.lease is None or row.slot is None:
                continue
            if k0_by_id[rid] is not SpecK0Class.TRANSITIONAL:
                continue
            if not row.first_token_emitted:
                continue
            state = self._states.get(rid)
            if state is None:
                continue
            target = row.lease.session
            root_token = int(row.slot.generated_ids[-1])
            root_position = int(target.position)
            executor = state.provider.executor
            hidden_size = int(executor.hidden_size)
            seed_rows, _repair_hidden = self._cycle_hidden_tensors(
                target.runtime,
                hidden_size=hidden_size,
            )
            executor.advance_state_only(
                rid,
                root_token,
                root_position,
                self._stage_target_seed(
                    target, seed_rows, 0, hidden_size=hidden_size
                ),
            )
            row.mtp2_k0_catchups += 1

    def note_speculative_ar_commit(
        self,
        request_id: int,
        reason: Any | None = None,
    ) -> None:
        """Attribute one autoregressive token to the decode that emitted it.

        The resident loop calls this after the AR decode that produced the
        token, carrying the reason its plan selected autoregressive decoding.
        Counting here rather than in :meth:`prepare_k0` is what keeps a plan
        that is prepared more than once for the same row (a mixed group retried
        as its speculative subset) from counting one emitted token twice.

        The request may already have left speculation when the decode returns:
        the token that reaches ``max_new_tokens`` retires it inside the decode.
        That is why this does not require live intent, only a row that still
        owns a lease and a slot. The loop calls it only for a row whose decode
        just emitted output, so an unknown or released row means the caller and
        this owner disagree and nothing should be recorded.

        ``output_position`` is the index the token just occupied, which is what
        locates the first fallback after speculative output.
        """

        rid = int(request_id)
        rows = getattr(self.owner, "_rows", None)
        if isinstance(rows, Mapping) and rid not in rows:
            return
        row = self.owner._row(rid)
        if row.lease is None or row.slot is None:
            return
        generated = getattr(row.slot, "generated_ids", None)
        record_autoregressive_step(
            row,
            plan_reason=reason,
            output_position=(
                None if generated is None else max(0, len(generated) - 1)
            ),
        )

    def _cycle_hidden_tensors(
        self,
        runtime: Any,
        *,
        hidden_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Return stable max-width proposal and repair BF16 slabs."""

        physical_max_requests = self._max_physical_requests()
        shape = (
            physical_max_requests,
            int(hidden_size),
        )
        if shape[1] <= 0:
            raise ValueError("cycle hidden workspace requires positive hidden_size")
        if getattr(self, "_cycle_workspace", None) is None:
            workspace = RuntimeWorkspace(
                device=Device("hip", 0),
                runtime=runtime,
            )
            proposal = workspace.reserve_tensor(
                "gguf_mtp2/cycle/proposal_hidden",
                shape,
                DType.BF16,
            )
            repair = workspace.reserve_tensor(
                "gguf_mtp2/cycle/repair_hidden",
                shape,
                DType.BF16,
            )
            self._cycle_workspace = workspace
            self._cycle_proposal_hidden = proposal
            self._cycle_repair_hidden = repair
            self._cycle_workspace_shape = shape
        elif getattr(self, "_cycle_workspace_shape", None) != shape:
            raise RuntimeError(
                "GGUF MTP2 cycle workspace shape changed after allocation"
            )
        if (
            self._cycle_proposal_hidden is None
            or self._cycle_repair_hidden is None
        ):
            raise RuntimeError("GGUF MTP2 cycle hidden workspace is incomplete")
        return self._cycle_proposal_hidden, self._cycle_repair_hidden

    @staticmethod
    def _stage_target_seed(
        target: Any,
        seed_rows: Tensor,
        index: int,
        *,
        hidden_size: int,
    ) -> Tensor:
        """Copy one target row into cycle-owned storage, output-normalized.

        The NextN block consumes output-normalized target hidden rows, at the
        prompt and at every decode root. The verifier overwrites the session's
        own row with the committed one, so a consumer that still needs the root
        seed after verification must read this copy.
        """

        row_nbytes = int(hidden_size) * DType.BF16.itemsize
        seed_ptr = int(seed_rows.ptr) + int(index) * row_nbytes
        source = target.last_target_hidden
        if bool(getattr(target, "_last_target_hidden_normalized", False)):
            target.runtime.memcpy(
                seed_ptr,
                source.ptr,
                row_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        else:
            gguf_rmsnorm_bf16_f32_weight(
                source.ptr,
                target.runner.weights.root("output_norm").allocation().tensor.ptr,
                seed_ptr,
                rows=1,
                hidden_size=int(hidden_size),
                eps=target.runner.weights.config.rms_norm_eps,
                runtime=target.runtime,
            )
        return Tensor.from_handle(
            seed_ptr,
            (1, int(hidden_size)),
            DType.BF16,
            Device("hip", 0),
        )

    def _close_cycle_workspace(self) -> None:
        workspace = getattr(self, "_cycle_workspace", None)
        if workspace is not None:
            workspace.free()
        self._cycle_workspace = None
        self._cycle_proposal_hidden = None
        self._cycle_repair_hidden = None
        self._cycle_workspace_shape = None

    def physical_width_contract(self) -> dict[str, Any]:
        return {
            "physical_max_requests": int(
                getattr(self, "physical_max_requests", 4)
            ),
            "physical_accept_max_rows": int(
                getattr(
                    self,
                    "physical_accept_max_rows",
                    _PHYSICAL_ACCEPT_MIN_ROWS,
                )
            ),
            "resolved_target_policy": {
                "rows": (
                    self.physical_target_rows.to_dict()
                    if hasattr(self, "physical_target_rows") else None
                ),
                "arithmetic": (
                    {
                        "disable_f32_residual": self.physical_target_arithmetic.disable_f32_residual,
                        "pairreuse": self.physical_target_arithmetic.pairreuse,
                        "exact_linear": self.physical_target_arithmetic.exact_linear,
                    }
                    if hasattr(self, "physical_target_arithmetic") else None
                ),
                "width_depth_cells": [
                    list(cell) for cell in getattr(self, "physical_width_depths", ())
                ],
                "prompt_streaming_widths": list(
                    getattr(self, "physical_prompt_streaming_widths", ())
                ),
            },
            "last_target_shape": dict(
                getattr(self, "_last_target_shape_contract", {})
            ),
            "last_partition": dict(
                getattr(self, "_last_partition_contract", {})
            ),
        }

    def cycle_workspace_contract(self) -> dict[str, Any]:
        return {
            "allocated": self._cycle_workspace is not None,
            "shape": (
                None
                if self._cycle_workspace_shape is None
                else list(self._cycle_workspace_shape)
            ),
            "proposal_ptr": (
                0
                if self._cycle_proposal_hidden is None
                else int(self._cycle_proposal_hidden.ptr)
            ),
            "repair_ptr": (
                0
                if self._cycle_repair_hidden is None
                else int(self._cycle_repair_hidden.ptr)
            ),
        }

    def component_claims(
        self,
        plan: SpecRequestPlan,
    ) -> Mapping[str, ResourceClaimSet]:
        rows = int(plan.logical_frontier_rows)
        candidates = int(sum(plan.candidate_counts))
        requests = len(plan.request_ids)
        return {
            "target": ResourceClaimSet.from_mapping(
                f"{plan.operation_id}:target",
                {"gguf_mtp2.target_rows": rows},
                lifetime=ClaimLifetime.TRANSACTION,
            ),
            "provider": ResourceClaimSet.from_mapping(
                f"{plan.operation_id}:provider",
                {"gguf_mtp2.provider_rows": candidates},
                lifetime=ClaimLifetime.TRANSACTION,
            ),
            "transient": ResourceClaimSet.from_mapping(
                f"{plan.operation_id}:transient",
                {
                    "gguf_mtp2.result_rows": requests,
                    "gguf_mtp2.cycle_hidden_rows": 2
                    * self._max_physical_requests(),
                },
                lifetime=ClaimLifetime.WORK_ITEM,
            ),
        }

    def reserve_claims(self, claims: ResourceClaimSet) -> str:
        if self._active_claims is not None:
            raise RuntimeError("GGUF MTP2 claims are already reserved")
        self._active_claims = claims
        return claims.claim_id

    def release_claims(self, reservation: str) -> None:
        if self._active_claims is None or self._active_claims.claim_id != str(reservation):
            raise RuntimeError("GGUF MTP2 claim release does not match active ownership")
        self._active_claims = None

    def prepare_requests(
        self,
        plan: SpecRequestPlan,
        request_semantics: Sequence[SpeculativeRequestSemantics],
        *,
        stream: int | None = None,
    ) -> None:
        del stream
        ids = tuple(int(value) for value in plan.speculative_request_ids)
        for request_id in ids:
            if request_id not in self._states:
                self.owner._flush_row_owner(self.owner._row(request_id))
        self._ensure_request_states(ids)
        if not (len(ids) == 1 and self._physical_c1_request(ids[0])):
            self._ensure_active_singleton_target_verifier(ids)

    def _ensure_active_singleton_target_verifier(
        self,
        request_ids: tuple[int, ...],
    ) -> None:
        """Attach the supported C1 target specialization to a lone provider.

        Provider batching and target ownership are independent. A physical-C1
        request keeps its packed target owner; other lone requests (including
        gfx1151 and a survivor in a nonzero resident slot) use this session's
        transactional verifier and graph buckets. The verifier remains owned by
        the request state and is retired with it, not shared across requests.
        """

        if len(request_ids) != 1:
            return
        request_id = int(request_ids[0])
        state = self._states[request_id]
        if state.verifier is not None:
            return
        row = self.owner._row(request_id)
        if row.lease is None:
            raise RuntimeError("GGUF MTP2 singleton request has no target session")
        target = row.lease.session
        state.verifier = Qwen35GGUFTransactionalVerifier(
            target,
            max_candidate_budget=self.candidate_budget,
            quant=self.quant,
            target_verify_mode=_target_verify_mode_for_context(
                self.target_verify_mode,
                backend=self.generator.backend,
                target=target,
                end_position=(
                    int(target.position) + self.candidate_budget + 1
                ),
            ),
            capture_prefill_gdn=True,
        )

    def _ensure_request_states(self, ids: tuple[int, ...]) -> None:
        missing = tuple(request_id for request_id in ids if request_id not in self._states)
        if not missing:
            return
        if len(missing) == 1 and self._physical_c1_request(missing[0]):
            # Physical C1: a one-row provider group under the staged batch
            # owner, never the legacy AR-row singleton verifier.
            self._open_batch_requests(missing)
            return
        if len(missing) == 1 and self._singleton_only(missing[0]):
            self._states[missing[0]] = self._open_request(missing[0])
            return
        existing_groups = {
            self._states[request_id].provider_group_key
            for request_id in ids
            if request_id in self._states
        }
        if len(existing_groups) > 1:
            raise RuntimeError("GGUF MTP2 requests belong to incompatible provider groups")
        if existing_groups:
            group = self._provider_groups[next(iter(existing_groups))]
            if len(group.request_ids) + len(missing) > int(group.provider.executor.max_requests):
                raise RuntimeError("GGUF MTP2 provider group has no refill capacity")
            for request_id in missing:
                self._states[request_id] = self._attach_request_to_group(
                    request_id,
                    group,
                )
            return
        reusable_group = next(
            (
                group
                for group in self._provider_groups.values()
                if len(group.request_ids) + len(missing)
                <= int(group.provider.executor.max_requests)
            ),
            None,
        )
        if reusable_group is not None:
            for request_id in missing:
                self._states[request_id] = self._attach_request_to_group(
                    request_id,
                    reusable_group,
                )
            return
        if len(ids) == 1 and int(getattr(self.owner, "capacity", 1)) == 1:
            self._states[ids[0]] = self._open_request(ids[0])
        else:
            self._open_batch_requests(ids)

    def propose_batch(
        self,
        plan: SpecRequestPlan,
        request_semantics: Sequence[SpeculativeRequestSemantics],
        *,
        stream: int | None = None,
    ) -> CandidateGraph:
        del stream
        ids = tuple(int(value) for value in plan.speculative_request_ids)
        physical_max_requests = self._max_physical_requests()
        if not (1 <= len(ids) <= physical_max_requests):
            raise NotImplementedError(
                f"GGUF MTP2 supports c1 through c{physical_max_requests} proposal"
            )
        states = tuple(self._states[request_id] for request_id in ids)
        if len({state.provider_group_key for state in states}) != 1:
            raise RuntimeError("physical NextN proposal requires one provider group")
        rows = tuple(self.owner._row(request_id) for request_id in ids)
        targets = tuple(row.lease.session for row in rows)
        slots = tuple(row.slot for row in rows)
        if any(slot is None for slot in slots):
            raise RuntimeError("GGUF MTP2 row has no committed root token")
        counts_by_id = dict(zip(plan.request_ids, plan.candidate_counts, strict=True))
        budgets = tuple(int(counts_by_id[request_id]) for request_id in ids)
        hidden_size = int(states[0].provider.executor.hidden_size)
        hidden_batch, _repair_hidden = self._cycle_hidden_tensors(
            targets[0].runtime,
            hidden_size=hidden_size,
        )
        journal: SpeculativeStateJournal | None = None
        captured_states: list[_MTP2RequestState] = []
        try:
            seeds: list[Tensor] = []
            for index, target in enumerate(targets):
                self.owner._flush_row_owner(rows[index])
                if int(target.position) != int(slots[index].seq_position):
                    raise RuntimeError(
                        "GGUF MTP2 target session cursor is stale after owner flush: "
                        f"request={ids[index]} target={int(target.position)} "
                        f"slot={int(slots[index].seq_position)}"
                    )
                seeds.append(
                    self._stage_target_seed(
                        target, hidden_batch, index, hidden_size=hidden_size
                    )
                )
            context = MtpProposalContext(
                request_ids=ids,
                root_tokens=tuple(int(slot.generated_ids[-1]) for slot in slots),
                root_positions=tuple(int(target.position) for target in targets),
                target_hidden=Tensor.from_handle(
                    hidden_batch.ptr,
                    (len(ids), hidden_size),
                    DType.BF16,
                    Device("hip", 0),
                ),
            )
            journal = (
                self._begin_state_journal(states[0])
                if self._state_journal_shape(states)
                else None
            )
            checkpoints = {}
            for request_id, state in zip(ids, states, strict=True):
                if state.proposal_checkpoint is not None:
                    raise RuntimeError("GGUF MTP2 proposal checkpoint is already open")
                executor = state.provider.executor
                if journal is None:
                    checkpoints[request_id] = executor.capture_request_checkpoint(
                        request_id
                    )
                    # Publish the backup on the state before the proposal mutates
                    # anything. A failed proposal must keep every captured backup
                    # reachable for rollback and retry.
                    state.proposal_checkpoint = checkpoints[request_id]
                    state.proposal_checkpoint_restorable = True
                    captured_states.append(state)
                    continue
                checkpoints[request_id] = journal.capture(
                    "provider",
                    lambda rid=request_id, capture=(
                        executor.capture_request_checkpoint
                    ): capture(rid),
                    executor.restore_request_checkpoint,
                )
                # Publish the backup on the state before the proposal mutates
                # anything. The journal's release site reads it, so a proposal
                # failure must not leave the device backup unreachable.
                state.proposal_checkpoint = checkpoints[request_id]
                state.proposal_checkpoint_restorable = True
                captured_states.append(state)
            proposal_started = time.perf_counter()
            device_draft = None
            device_proposal = None
            sampled_device_plan = None
            if len(ids) == 1 and states[0].verifier is not None:
                verifier = states[0].verifier
                remaining_by_id = {
                    int(item.request_id): int(item.remaining_decode)
                    for item in request_semantics
                }
                device_ready = getattr(verifier, "device_proposal_ready", None)
                launch_device = getattr(
                    states[0].provider, "launch_device_proposal", None
                )
                target_device_ready = bool(
                    self._target_graph_supported(targets[0])
                    and callable(device_ready)
                    and device_ready(
                        budgets[0],
                        remaining_decode=remaining_by_id[ids[0]],
                    )
                )
                sampled_route = self._sampled_route_request(ids[0])
                sampled_device_state = None
                if sampled_route:
                    sampled_device_plan = self._device_sampled_accept_plan(
                        ids[0],
                        targets[0],
                        budgets[0],
                    )
                    if sampled_device_plan is not None:
                        sampled_device_state = sampled_device_plan
                if (
                    (not sampled_route or sampled_device_state is not None)
                    and target_device_ready
                    and callable(launch_device)
                ):
                    device_proposal = launch_device(
                        context,
                        candidate_budget=budgets[0],
                    )
                if device_proposal is None:
                    draft = states[0].provider.propose(
                        context,
                        candidate_budget=budgets[0],
                        return_logits=False,
                        # Proposal capture is independent of target capture:
                        # the host-result path synchronizes before eager verify.
                        allow_graph=not sampled_route,
                    )
                else:
                    draft = None
                    rows[0].mtp2_candidate_device_handoffs += 1
            else:
                draft = None
                device_draft = states[0].provider.propose_batch_device(
                    context,
                    candidate_counts=budgets,
                )
                physical_shapes = tuple(
                    sum(1 for count in budgets if depth < count)
                    for depth in range(max(budgets))
                )
                for row in rows:
                    row.mtp2_proposal_batch_calls += len(physical_shapes)
                    row.mtp2_proposal_physical_rows.extend(physical_shapes)
                    row.mtp2_candidate_device_handoffs += 1
            proposal_seconds = time.perf_counter() - proposal_started
            for index, (request_id, state) in enumerate(zip(ids, states, strict=True)):
                state.last_proposal_seconds = proposal_seconds
                state.proposal_checkpoint = checkpoints[request_id]
                state.proposal_checkpoint_restorable = True
                state.proposal_context = MtpProposalContext(
                    request_ids=(request_id,),
                    root_tokens=(int(context.root_tokens[index]),),
                    root_positions=(int(context.root_positions[index]),),
                    target_hidden=seeds[index],
                )
                state.proposal_device = device_proposal
                state.proposal_device_batch = device_draft
                state.sampled_accept_plan = sampled_device_plan
        except Exception:
            if journal is not None:
                # The journal owns every backup this proposal captured, so its
                # reverse rollback restores and releases exactly those and the
                # request keeps no half-published proposal staging.
                self._rollback_state_journal(states[0])
                raise
            # The packed route has no adapter-level journal, so restore every
            # captured provider backup explicitly. A failed restore keeps that
            # state's backup published and restorable for a later retry while
            # the remaining requests are still restored.
            self._restore_provider_checkpoints(captured_states)
            raise
        if device_draft is None and device_proposal is None:
            assert draft is not None
            enabled = draft.active_mask or (True,) * draft.draft_rows
            active_indices = tuple(
                index for index, active in enumerate(enabled) if bool(active)
            )
            candidate_tokens = tuple(
                draft.candidate_tokens[index] for index in active_indices
            )
            draft_depths = tuple(
                draft.draft_depths[index] for index in active_indices
            )
            row_to_request = tuple(
                draft.row_to_request[index] for index in active_indices
            )
            candidate_token_ids = None
            draft_mode = draft.mode
            draft_metadata = draft.provider_metadata
            method_key = "mtp2"
            policy_fingerprint = (
                f"{getattr(self, 'policy_prefix', 'dense-nextn')}-strict"
            )
        else:
            candidate_tokens = ()
            draft_depths = tuple(
                depth
                for count in budgets
                for depth in range(1, count + 1)
            )
            row_to_request = tuple(
                request_id
                for request_id, count in zip(ids, budgets, strict=True)
                for _ in range(count)
            )
            if device_draft is not None:
                candidate_token_ids = device_draft.token_ids
                handoff = "device_i32"
            else:
                assert device_proposal is not None
                candidate_token_ids = Tensor.from_handle(
                    device_proposal.result_ptr,
                    (device_proposal.budget,),
                    DType.INT32,
                    device_proposal.final_hidden.device,
                    strides=(2,),
                )
                handoff = "device_graph_i32x2"
            draft_mode = "verify_chain"
            draft_metadata = (
                ("candidate_handoff", handoff),
                ("candidate_rows", sum(budgets)),
            )
            method_key = "mtp2"
            policy_fingerprint = (
                f"{getattr(self, 'policy_prefix', 'dense-nextn')}-strict"
            )
        parents_list: list[int] = []
        last_row_by_request: dict[int, int] = {}
        for row_index, (request_id, depth) in enumerate(
            zip(row_to_request, draft_depths, strict=True)
        ):
            parents_list.append(
                -1 if depth == 1 else last_row_by_request[request_id]
            )
            last_row_by_request[request_id] = row_index
        parents = tuple(parents_list)
        counts = tuple(
            sum(1 for owner in row_to_request if owner == request_id)
            for request_id in plan.request_ids
        )
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        semantics_by_id = {item.request_id: item for item in request_semantics}
        return CandidateGraph(
            provider_key=str(plan.provider_key),
            method_key=method_key,
            policy_fingerprint=policy_fingerprint,
            cycle_id=plan.cycle_id,
            transaction_id=plan.cycle_id,
            request_ids=plan.request_ids,
            resident_slots=plan.resident_slots,
            root_positions=tuple(
                int(semantics_by_id[request_id].context_tokens) - 1
                for request_id in plan.request_ids
            ),
            row_offsets=tuple(offsets),
            row_to_request=row_to_request,
            parent_candidate_rows=parents,
            draft_depths=draft_depths,
            active_mask=(True,) * len(row_to_request),
            candidate_tokens=candidate_tokens,
            token_ids=candidate_token_ids,
            candidate_ids=(),
            mode=draft_mode,
            provider_metadata=draft_metadata,
        )

    def execute_target_frontier(
        self,
        plan: SpecRequestPlan,
        frontier: TargetFrontier,
        complete_claims: ResourceClaimSet,
        *,
        commit: bool,
        cancelled_request_ids: Callable[[], Sequence[int]],
    ) -> SpecCycleResult:
        if not commit:
            raise ValueError("GGUF MTP2 target frontier requires commit=True")
        if self._active_claims != complete_claims:
            raise RuntimeError("GGUF MTP2 target does not own complete claims")
        physical_provider = any(
            self._states[int(request_id)].verifier is None
            for request_id in plan.speculative_request_ids
        )
        if (len(plan.speculative_request_ids) > 1 or physical_provider) and (
            frontier.target_batch is not None
            or (
                frontier.candidate_graph is not None
                and frontier.candidate_graph.token_ids is not None
            )
        ):
            return self._execute_target_frontier_batch(
                plan,
                frontier,
                complete_claims,
                cancelled_request_ids=cancelled_request_ids,
            )
        if len(plan.speculative_request_ids) != 1:
            raise NotImplementedError("GGUF MTP2 target has no speculative rows")
        rid = int(plan.speculative_request_ids[0])
        # The singleton frontier commits only this row, so its cycle record and
        # its output attribution both index the plan by that row rather than by
        # plan position 0 (a mixed plan may list a K0 row first).
        plan_index = plan.request_ids.index(rid)
        state = self._states[rid]
        if state.verifier is None:
            raise NotImplementedError(
                "a survivor of a physical provider group requires physical target padding"
            )
        if state.state_journal is None:
            # The proposal opens this journal for exactly this shape and captures
            # the provider backup in it. Reaching the singleton target without it
            # would mean committing or cancelling a cycle whose provider undo has
            # no owner, so refuse by name instead of dropping the undo silently.
            raise RuntimeError(
                "GGUF MTP2 C1 target requires the proposal cycle's state journal"
            )
        row = self.owner._row(rid)
        target = row.lease.session
        slot = row.slot
        if slot is None:
            raise RuntimeError("GGUF MTP2 target row has no AR root")
        self._transaction_sequence += 1
        transaction_id = self._transaction_sequence
        transaction = SpecCycleTransaction(
            operation_id=plan.operation_id,
            transaction_id=transaction_id,
            cycle_id=plan.cycle_id,
            request_ids=plan.request_ids,
            reserved_claims=complete_claims,
            pre_target_cursors=tuple(
                int(self.owner._row(request_id).lease.session.position)
                for request_id in plan.request_ids
            ),
            pre_provider_cursors=(int(target.position),),
            pre_rng_counters=(0,) * len(plan.request_ids),
            target_transaction_mode=plan.target_transaction_mode,
            provider_transaction_mode=plan.provider_transaction_mode,
            target_owner=f"{plan.operation_id}:gguf-target",
            provider_owner=f"{plan.operation_id}:nextn",
            provider_request_ids=(rid,),
            target_checkpoint_ids=tuple(
                f"target:{request_id}:{self.owner._row(request_id).lease.session.position}"
                for request_id in plan.request_ids
            ),
            provider_checkpoint_ids=(f"provider:{rid}:{target.position}",),
            target_open=True,
            provider_open=True,
        )
        if tuple(int(value) for value in cancelled_request_ids()):
            self._rollback_state_journal(state)
            self._drop_request(rid, disable=True)
            return SpecCycleResult(
                stage=SpecCycleStage.CANCELLED,
                transaction=replace(
                    transaction,
                    target_open=False,
                    provider_open=False,
                    rolled_back=True,
                ),
                cancelled_request_ids=(rid,),
            )
        prepared = None
        target_seconds = 0.0
        provider_update_seconds = 0.0
        try:
            # Everything below runs with the proposal's journal open, so every
            # refusal and every cancellation has to close it. Leaving it open
            # would strand the provider backup and the target transaction that
            # only this cycle can restore or commit.
            sampled_route = self._sampled_route_request(rid)
            sampled_device_plan = state.sampled_accept_plan
            sampled_device_state = sampled_device_plan
            batch = frontier.target_batch
            device_proposal = state.proposal_device
            if batch is None:
                graph = frontier.candidate_graph
                if device_proposal is None or graph is None or graph.token_ids is None:
                    raise NotImplementedError("GGUF MTP2 requires a host or device chain")
                if (
                    graph.token_ids.ptr != device_proposal.result_ptr
                    or graph.token_ids.strides != (2,)
                ):
                    raise RuntimeError("C1 candidate graph lost its device proposal")
                placeholder = getattr(
                    state.provider,
                    "placeholder_device_proposal",
                    None,
                )
                if not callable(placeholder):
                    raise RuntimeError("C1 provider omitted its device placeholder")
                shape_draft = placeholder(device_proposal)
                batch = TargetVerifyBatch.from_draft(
                    shape_draft,
                    root_tokens=frontier.root_tokens,
                    root_positions=frontier.root_positions,
                )
            remaining = max(0, int(row.request.max_tokens) - len(slot.generated_ids))
            graph_key = (
                "specdec2",
                batch.mode,
                batch.rows,
                plan.execution_route,
            )
            bucket = state.verifier.graph_bucket(graph_key, batch)
            target_started_ns = time.perf_counter_ns()
            prepared = state.verifier.prepare(
                batch,
                transaction_id=transaction_id,
                graph_bucket=bucket,
                remaining_decode=(remaining,),
                return_logits=(
                    sampled_route and sampled_device_plan is None
                    and not row.native_sampler
                ),
                **(
                    # A staged sampled plan can still take an eager verifier
                    # path (for example when the final cycle shrinks depth).
                    # Keep its resident logits available for the accept walk.
                    {"return_device_logits": True}
                    if sampled_route and row.native_sampler
                    else {}
                ),
                device_proposal=(
                    device_proposal
                    if sampled_device_plan is not None or not sampled_route
                    else None
                ),
                sampled_accept=sampled_device_state,
                qualification_oracle=bool(
                    getattr(
                        self,
                        "device_chain_qualification_oracle",
                        False,
                    )
                ),
                allow_graph=(
                    (not sampled_route or sampled_device_plan is not None)
                    and int(batch.candidate_count) == int(self.candidate_budget)
                ),
            )
            target_finished_ns = time.perf_counter_ns()
            target_seconds = (target_finished_ns - target_started_ns) / 1e9
            # The prepared object *is* the open target transaction, and it owns
            # the target undo. Capture it now that ``prepare`` published it: the
            # journal's reverse rollback then restores the target before the
            # provider, the order the explicit call sites used.
            state.state_journal.capture(
                "target",
                lambda: prepared,
                state.verifier.rollback,
            )
            sampled_logit_readback_bytes = (
                int(prepared.target_logits.nbytes) if sampled_route else 0
            )
            # The launch consumed the staged draws: drop the plan now so a
            # rollback or a later cycle cannot reuse a stale stream position.
            state.sampled_accept_plan = None
            cancelled = tuple(int(value) for value in cancelled_request_ids())
            if cancelled:
                self._rollback_state_journal(state)
                self._drop_request(rid, disable=True)
                return SpecCycleResult(
                    stage=SpecCycleStage.CANCELLED,
                    transaction=replace(
                        transaction,
                        target_open=False,
                        provider_open=False,
                        rolled_back=True,
                    ),
                    cancelled_request_ids=cancelled,
                )
            summary = prepared.summary
            device_sampled_commit = bool(
                getattr(prepared, "native_device_accept_commit", False)
            )
            row_logprob_metadata: (
                tuple[tuple[float | None, tuple[tuple[int, float], ...]], ...] | None
            ) = None
            forced_ids: tuple[int | None, ...] | None = None
            if sampled_route and not device_sampled_commit:
                (
                    summary,
                    row_logprob_metadata,
                    forced_ids,
                ) = self._sampled_accept_summary(
                    row,
                    prepared,
                    batch,
                    transaction_id=transaction_id,
                    remaining_decode=remaining,
                )
                # The prepared object is the open transaction's identity, so the
                # recomputed summary is written onto it; a copy is refused by
                # the verifier's own commit/rollback identity check.
                adopt = getattr(state.verifier, "adopt_accept_summary", None)
                if not callable(adopt):
                    raise RuntimeError(
                        "sampled MTP route requires a verifier that adopts a "
                        "recomputed accept summary"
                    )
                prepared = adopt(prepared, summary)
            from hipengine.speculative.streaming import limit_chain_accept_finish

            terminal_summary, chain_finish = limit_chain_accept_finish(
                prepared.batch, summary,
                eos_token_id=_row_eos_token_id(row, getattr(self.generator, "tokenizer", None)),
                published_tokens=tuple(slot.generated_ids),
                generated_tokens=len(slot.generated_ids),
                stop_token_ids=tuple(getattr(row.request, "stop_token_ids", ()) or ()),
                stop_token_sequences=tuple(
                    getattr(row.request, "stop_token_sequences", ()) or ()
                ),
                min_tokens=int(getattr(row.request, "min_tokens", 0) or 0),
                ignore_eos=bool(getattr(row.request, "ignore_eos", False)),
            )
            eos_finished = chain_finish is not None
            finish_reason = None if chain_finish is None else chain_finish.reason
            if terminal_summary is not summary:
                prepared = state.verifier.adopt_terminal_summary(prepared, terminal_summary)
                summary = terminal_summary
            commit_plan = TargetCommitPlan(
                transaction_id=transaction_id,
                request_ids=summary.request_ids,
                accepted_counts=summary.accepted_counts,
                commit_rows=summary.commit_rows,
                commit_tokens=summary.commit_tokens,
                commit_positions=summary.commit_positions,
                next_tokens=summary.next_tokens,
                candidate_counts=summary.candidate_counts,
                draft_depth=summary.draft_depth,
                tree_shape=summary.tree_shape,
                mode=summary.mode,
            )
            accepted = int(summary.accepted_counts[0])
            # Logprob metadata is read from the verified rows the accept just
            # used, so it must be collected while the prepared transaction still
            # owns them. The tokens scored are the ones this cycle publishes,
            # which is the finish rule's terminal prefix when it limited one.
            logprob_metadata = self._cycle_token_logprobs(
                row,
                prepared,
                summary,
                row_metadata=row_logprob_metadata,
                remaining_decode=remaining,
            )
            provider_update_started = time.perf_counter()
            if device_proposal is None:
                self._repair_provider_state(
                    state,
                    accepted_count=accepted,
                    candidate_count=int(plan.candidate_counts[plan_index]),
                )
            else:
                self._repair_provider_state_device(
                    state,
                    device_proposal,
                    accepted_count=accepted,
                )
            provider_update_seconds = time.perf_counter() - provider_update_started
            cancelled = tuple(int(value) for value in cancelled_request_ids())
            if cancelled:
                self._rollback_state_journal(state)
                self._drop_request(rid, disable=True)
                return SpecCycleResult(
                    stage=SpecCycleStage.CANCELLED,
                    transaction=replace(
                        transaction,
                        target_open=False,
                        provider_open=False,
                        rolled_back=True,
                    ),
                    cancelled_request_ids=cancelled,
                )
            state.verifier.commit(prepared, commit_plan)
            native_graph_submitted = bool(prepared.native_graph_submitted)
            if prepared.native_device_accept_commit:
                row.mtp2_device_accept_calls += 1
            state.verifier.finish(prepared)
            cycle_profile_finished_ns = time.perf_counter_ns()
            self._adopt_sampling_accept_state(row, state)
            # The target published its commit. Drop this cycle's undo before any
            # post-commit work can fail: a later exception must never roll back
            # state the scheduler is about to be told is committed.
            self._commit_state_journal(state)
            prepared = None
            next_token = None if summary.next_tokens is None else summary.next_tokens[0]
            output_ids = (
                *tuple(int(token) for token in summary.accepted_tokens[0]),
                *(() if next_token is None else (int(next_token),)),
            )
            if not output_ids:
                raise RuntimeError("GGUF MTP2 committed cycle produced no visible token")
            committed_position = len(slot.generated_ids)
            if logprob_metadata is not None:
                if len(logprob_metadata) != len(output_ids):
                    raise RuntimeError(
                        "sampled MTP route produced logprob metadata for "
                        f"{len(logprob_metadata)} of {len(output_ids)} published tokens"
                    )
                # The row's per-token sample list is what the resident runner
                # turns into ``GenerationOutput.token_logprobs`` for the
                # blocking output. The stream events for these tokens are
                # published after the commit, and a cycle that finishes the
                # request reclaims its row before that happens, so the same
                # records are also handed to the runner under the request id
                # where the event decorator can still reach them.
                published_samples = [
                    _GGUFMTPTokenSample(
                        token_id=int(token),
                        logprob=logprob,
                        top_logprobs=tuple(
                            (int(top_token), float(top_logprob))
                            for top_token, top_logprob in top_logprobs
                        ),
                    )
                    for token, (logprob, top_logprobs) in zip(
                        output_ids, logprob_metadata, strict=True
                    )
                ]
                row.samples.extend(published_samples)
                publish_cycle_token_samples(
                    self.owner,
                    int(row.request_id),
                    published_samples,
                )
            if sampled_route:
                sampling_state = getattr(row, "sampling_state", None)
                if sampling_state is None:
                    raise RuntimeError(
                        "sampled MTP route lost the row's live sampler state"
                    )
                # A forced token is emitted by the autoregressive route without a
                # draw, so a cycle that published one consumed that queue entry.
                # The pops are applied here rather than in the accept so a row the
                # walk never reached -- which published nothing -- keeps its
                # pending tokens.
                forced_positions = None
                if forced_ids is not None:
                    forced_positions = published_forced_positions(
                        batch,
                        summary.accepted_counts,
                        output_ids,
                        forced_ids,
                    )
                commit_params = getattr(row, "sampling_request", None) or getattr(
                    row, "request", None
                )
                commit_tokenizer = getattr(self.generator, "tokenizer", None)
                observe_published_tokens(
                    sampling_state,
                    output_ids,
                    forced_positions=(
                        forced_positions
                        if forced_positions is not None
                        else (False,) * len(output_ids)
                    ),
                    observe_text=(
                        None
                        if commit_params is None or commit_tokenizer is None
                        else _constraint_text_observer(
                            commit_params,
                            token_text_for_id=lambda token_id: commit_tokenizer.decode(
                                [int(token_id)]
                            ),
                            encode_text=lambda text: tuple(
                                int(t) for t in commit_tokenizer.encode(str(text))
                            ),
                            remaining_decode=int(remaining),
                        )
                    ),
                )
                if bool(getattr(row, "native_sampler", False)):
                    row.full_vocab_logits_d2h = sampled_logit_readback_bytes > 0
                    row.logits_d2h_bytes = sampled_logit_readback_bytes
            # From here the row is ahead of the scheduler. A later failure must
            # retire it: AR fallback would drop these tokens from the stream.
            note_commit = getattr(self.owner, "note_execution_commit", None)
            if callable(note_commit):
                note_commit(rid)
            slot.generated_ids.extend(output_ids)
            slot.prev_token = int(output_ids[-1])
            slot.seq_position = int(target.position)
            slot.native_decode_steps += 1
            slot.done = eos_finished or len(slot.generated_ids) >= int(row.request.max_tokens)
            record_speculative_outputs(
                row,
                candidate_count=int(plan.candidate_counts[plan_index]),
                accepted_count=accepted,
                visible_count=len(output_ids),
                output_position=committed_position,
                plan_reason=plan.reasons[plan_index],
            )
            row.mtp2_proposal_ms += float(state.last_proposal_seconds) * 1000.0
            row.mtp2_target_ms += float(target_seconds) * 1000.0
            row.mtp2_target_pass_ms.append(float(target_seconds) * 1000.0)
            row.mtp2_target_pass_start_ns.append(int(target_started_ns))
            row.mtp2_target_pass_end_ns.append(int(target_finished_ns))
            row.mtp2_cycle_profile_start_ns.append(int(target_started_ns))
            row.mtp2_cycle_profile_end_ns.append(int(cycle_profile_finished_ns))
            row.mtp2_provider_update_ms += float(provider_update_seconds) * 1000.0
            row.mtp2_provider_update_pass_ms.append(
                float(provider_update_seconds) * 1000.0
            )
            accept = AcceptResult(
                request_ids=plan.request_ids,
                accepted_counts=summary.accepted_counts,
                accepted_tokens=summary.accepted_tokens,
                transaction_id=transaction_id,
                selected_candidate_rows=summary.commit_rows,
                correction_or_bonus_tokens=(
                    None if next_token is None else int(next_token),
                ),
                target_cursor_deltas=(len(output_ids),),
                provider_cursor_deltas=summary.accepted_counts,
                finish_reasons=(finish_reason,),
            )
            actual_execution_route = (
                "graph" if native_graph_submitted else "eager"
            )
            row.mtp2_execution_routes.append(actual_execution_route)
            telemetry = SpecCycleTelemetry(
                operation_id=plan.operation_id,
                request_ids=plan.request_ids,
                candidate_counts=plan.candidate_counts,
                plan_reasons=plan.reasons,
                k0_classes=plan.k0_classes,
                proposal_widths=plan.proposal_widths,
                target_row_decomposition=plan.target_row_decomposition,
                execution_route=actual_execution_route,
                proposal_seconds=max(0.0, state.last_proposal_seconds),
                target_seconds=target_seconds,
                provider_update_seconds=provider_update_seconds,
                weight_sweeps=len(plan.target_row_decomposition),
            )
            committed = replace(
                transaction,
                target_committed=True,
                provider_committed=True,
            )
            return SpecCycleResult.committed(
                committed,
                accept,
                telemetry=telemetry,
            )
        except Exception:
            self._rollback_state_journal(state)
            raise

    def _sampled_accept_summary(
        self,
        row: Any,
        prepared: Any,
        batch: TargetVerifyBatch,
        *,
        transaction_id: int,
        remaining_decode: int,
    ) -> tuple[
        TargetAcceptSummary,
        tuple[tuple[float | None, tuple[tuple[int, float], ...]], ...] | None,
        tuple[int | None, ...] | None,
    ]:
        """Accept the verified chain by sampling from the request's own law.

        The verifier produced one logits row per verified prefix; each row is
        processed against its own drafted history and coupled against the
        drafted chain with ``min(1, p/q)`` plus residual resampling, drawing from
        a private clone of the row's sampler stream. The live stream advances
        only when the cycle commits.

        The second element is per-row logprob metadata for the rows the native
        sampler selected from, or ``None`` when the request asked for no logprobs
        or the host sampler path produced it from the logits rows instead. It is
        returned rather than recomputed because the native sampler's reported
        value is the one the autoregressive route reports for the same request,
        and a host rebuild could differ in the last digits.

        The third element is each row's pending forced-token override, or ``None``
        when the route that produced the summary resolved no overrides. It is the
        walk the accept coupled against, returned so the caller can consume
        exactly the overrides its published tokens used.
        """

        sampling_state = getattr(row, "sampling_state", None)
        params = getattr(row, "sampling_request", None) or getattr(
            row, "request", None
        )
        if sampling_state is None or params is None:
            raise RuntimeError(
                "sampled MTP route requires the row's live sampler request/state"
            )
        tokenizer = getattr(self.generator, "tokenizer", None)
        token_text_for_id = (
            None
            if tokenizer is None
            else (lambda token_id: tokenizer.decode([int(token_id)]))
        )
        observe_text = _constraint_text_observer(
            params,
            token_text_for_id=token_text_for_id,
            encode_text=(
                None
                if tokenizer is None
                else (lambda text: tuple(int(t) for t in tokenizer.encode(str(text))))
            ),
            remaining_decode=int(remaining_decode),
            # This is the verification walk: it advances each row by the draft's
            # token, which the constraint may reject.
            drafted=True,
        )
        if bool(getattr(row, "native_sampler", False)):
            # Eager verifier/processor shapes still use the native sampler.
            # Speculative prefixes are private clones; only committed outputs
            # are observed into the live state by the transaction owner.
            # ``row_prefix_states`` and ``row_forced_token_ids`` come from the
            # module import: a function-local import would bind the name for the
            # whole function and leave the host path below reading an unbound
            # local.
            session = row.lease.session
            workspace = session._native_sampler()
            device = getattr(prepared, "target_logits_device", None)
            expected_shape = (int(batch.rows), int(workspace.vocab_size))
            expected_bytes = expected_shape[0] * expected_shape[1] * 4
            if device is None:
                logits = np.ascontiguousarray(prepared.target_logits, dtype=np.float32)
                if logits.shape != expected_shape:
                    raise RuntimeError(
                        f"sampled MTP requires logits shaped {expected_shape}, "
                        f"received {logits.shape}"
                    )
                device = workspace._upload("mtp_eager_logits", logits)
            if int(device.ptr) <= 0 or int(device.nbytes) < expected_bytes:
                raise RuntimeError(
                    f"sampled MTP requires {expected_bytes} bytes of resident logits"
                )
            prefixes = row_prefix_states(
                batch,
                {int(batch.request_ids[0]): sampling_state},
                observe_text=observe_text,
            )
            if any(
                forced is not None
                for forced in row_forced_token_ids(
                    batch,
                    {int(batch.request_ids[0]): sampling_state},
                    observe_text=observe_text,
                )
            ):
                # The device sampler draws each row's token on its own stream and
                # returns no host row, so it cannot be given the point mass a
                # forced token needs. ``supports_native_gpu_sampling`` already
                # refuses those requests; this keeps a future native shape from
                # publishing a token the request forced to something else.
                raise RuntimeError(
                    "native GGUF sampler cannot honor a pending forced token"
                )
            results = [
                workspace.sample(
                    device.ptr + index * workspace.vocab_size * 4, params, prefix,
                )
                for index, prefix in enumerate(prefixes)
            ]
            accepted = batch.accept_from_top1(
                [result.token_id for result in results],
                remaining_decode=(int(remaining_decode),),
                transaction_id=int(transaction_id),
            )
            row_metadata = (
                tuple(
                    (result.logprob, tuple(result.top_logprobs))
                    for result in results
                )
                if logprobs_requested(params)
                else None
            )
            return TargetAcceptSummary.from_accept_result(batch, accepted), row_metadata, None
        # Draw from a private clone so cancellation, rollback or a failure
        # before commit leaves the live sampler stream and draw count
        # untouched. The clone is adopted only after the target commits.
        accept_state = sampling_state.clone()
        summary = sampled_accept_summary(
            batch,
            prepared.target_logits,
            {int(batch.request_ids[0]): accept_state},
            params_for=lambda request_id: params,
            draws=accept_state.random_unit,
            token_text_for_id=token_text_for_id,
            transaction_id=int(transaction_id),
            remaining_decode=(int(remaining_decode),),
            observe_text=observe_text,
        )
        forced_ids = row_forced_token_ids(
            batch,
            {int(batch.request_ids[0]): accept_state},
            # The same walk the summary's own laws came from: a row's override is
            # what the text walk queued for it.
            observe_text=observe_text,
        )
        states = getattr(self, "_states", None)
        if states is not None:
            state = states.get(int(batch.request_ids[0]))
            if state is not None:
                state.pending_sampling_accept = accept_state
        return summary, None, forced_ids

    def _cycle_token_logprobs(
        self,
        row: Any,
        prepared: Any,
        summary: Any,
        *,
        row_metadata: (
            tuple[tuple[float | None, tuple[tuple[int, float], ...]], ...] | None
        ) = None,
        remaining_decode: int = 0,
    ) -> tuple[tuple[float | None, tuple[tuple[int, float], ...]], ...] | None:
        """Return this cycle's published-token logprob metadata, or ``None``.

        ``None`` means the request did not ask for logprobs, so no logits row is
        touched. When it did, every published token is scored against the row
        that predicted it -- the same verified rows the accept just used -- and
        the value is the one the autoregressive route reports for that token:
        ``row_metadata`` is the native sampler's own report when that sampler
        selected the rows, and otherwise ``reported_logprob`` applies the branch
        rule ``select_token`` reports with. The tokens scored are the ones the
        cycle publishes after the finish rule selected its terminal prefix, so a
        cycle that stopped early reports metadata for the tokens it published and
        none for the rest.
        """

        params = getattr(row, "sampling_request", None) or getattr(row, "request", None)
        if params is None or not logprobs_requested(params):
            return None
        sampling_state = getattr(row, "sampling_state", None)
        if sampling_state is None:
            raise RuntimeError(
                "logprob metadata requires the row's live sampler state; the "
                "sampled route owns it and an autoregressive row cannot reach "
                "this commit"
            )
        batch = prepared.batch
        if len(batch.request_ids) != 1:
            raise RuntimeError(
                "logprob metadata is collected for the row that owns the commit"
            )
        next_tokens = summary.next_tokens
        next_token = None if next_tokens is None else next_tokens[0]
        published = (
            *tuple(int(token) for token in summary.accepted_tokens[0]),
            *(() if next_token is None else (int(next_token),)),
        )
        accepted = int(summary.accepted_counts[0])
        if row_metadata is not None:
            rows = chain_edge_rows(batch, [accepted])[0]
            if len(row_metadata) < len(rows):
                raise RuntimeError(
                    "native sampler reported "
                    f"{len(row_metadata)} of {len(rows)} verified rows"
                )
            return tuple(row_metadata[row] for row in rows[: len(published)])
        tokenizer = getattr(self.generator, "tokenizer", None)
        metadata = chain_token_logprobs(
            batch,
            prepared.target_logits,
            {int(batch.request_ids[0]): sampling_state},
            [published],
            [accepted],
            params_for=lambda request_id: params,
            token_text_for_id=(
                None
                if tokenizer is None
                else (lambda token_id: tokenizer.decode([int(token_id)]))
            ),
            observe_text=(
                None
                if tokenizer is None
                else _constraint_text_observer(
                    params,
                    token_text_for_id=lambda token_id: tokenizer.decode([int(token_id)]),
                    encode_text=lambda text: tuple(
                        int(t) for t in tokenizer.encode(str(text))
                    ),
                    remaining_decode=int(remaining_decode),
                    # Scoring reconstructs draft prefixes, including rejected rows.
                    drafted=True,
                )
            ),
        )
        return metadata[0]

    def _record_target_submission_shape(self, jobs, *, pad_rows: int) -> None:
        submitted = sum(len(job["input_token_ids"]) for job in jobs)
        previous = getattr(self, "_last_target_shape_contract", {})
        self._last_target_shape_contract = {
            "logical_rows": submitted - int(pad_rows),
            "pad_rows": int(pad_rows),
            "selected_rows": submitted,
            "reason": previous.get("reason", "padding_not_applicable"),
            "submitted_rows": submitted,
            "request_count": len(jobs),
        }

    def _target_group_pad_rows(self, *, request_count: int, candidate_rows: int) -> int:
        """Return inactive pad rows lifting a physical group to admitted multiples."""

        pad_rows = physical_group_pad_rows(
            self.production_target_pad_row_counts,
            request_count,
            candidate_rows,
            int(getattr(self, "physical_accept_max_rows", _PHYSICAL_ACCEPT_MIN_ROWS)),
            exact_counts=getattr(self, "production_exact_target_row_counts", ()),
        )
        logical_rows = int(request_count) + int(candidate_rows)
        exact = getattr(self, "production_exact_target_row_counts", ())
        counts = tuple(value for value in self.production_target_pad_row_counts if value > 0)
        if logical_rows <= 0:
            reason = "empty_group"
        elif logical_rows in exact:
            reason = "exact_row_count"
        elif not counts:
            reason = "no_padding_policy"
        elif pad_rows:
            reason = "padded_to_row_multiple"
        elif logical_rows % min(counts) == 0:
            reason = "aligned_row_multiple"
        else:
            reason = "accept_capacity_fallback"
        self._last_target_shape_contract = {
            "logical_rows": logical_rows,
            "pad_rows": pad_rows,
            "selected_rows": logical_rows + pad_rows,
            "reason": reason,
        }
        return pad_rows

    def _target_pad_token_tensor(
        self,
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
        *,
        pad_rows: int,
        runtime: Any,
    ) -> Tensor:
        """Materialize ``[proposal tokens | pad tokens]`` in adapter scratch."""

        real = int(proposal.token_ids.numel)
        total = real + int(pad_rows)
        nbytes = total * DType.INT32.itemsize
        if (
            self._target_pad_token_scratch is None
            or self._target_pad_token_capacity < nbytes
        ):
            capacity = max(nbytes, 64)
            if self._target_pad_token_scratch is not None:
                free(self._target_pad_token_scratch)
                self._target_pad_token_scratch = None
            self._target_pad_token_scratch = malloc(capacity, runtime=runtime)
            self._target_pad_token_capacity = capacity
        scratch = self._target_pad_token_scratch
        runtime.memcpy_async(
            scratch.ptr,
            proposal.token_ids.ptr,
            real * DType.INT32.itemsize,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            0,
        )
        pads = np.zeros((int(pad_rows),), dtype=np.int32)
        copy_host_array_to_device(
            DeviceBuffer(scratch.ptr + real * DType.INT32.itemsize, pads.nbytes),
            pads,
            pads.nbytes,
            runtime=runtime,
        )
        return Tensor.from_handle(
            scratch.ptr,
            (total,),
            DType.INT32,
            proposal.token_ids.device,
        )

    def _batch_accept_resources(
        self,
        runtime: Any,
    ) -> tuple[TargetVerifyBufferOwner, Tensor, Tensor]:
        if self._batch_accept_workspace is None:
            max_requests = self._max_physical_requests()
            max_rows = int(
                getattr(
                    self,
                    "physical_accept_max_rows",
                    max_requests * (self.candidate_budget + 1),
                )
            )
            bucket = f"gguf-mtp2-physical-r{max_rows}-c{max_requests}"
            workspace = RuntimeWorkspace(device=Device("hip", 0), runtime=runtime)
            try:
                spec = TargetVerifyBufferSpec(
                    backend=str(self.generator.backend),
                    bucket=bucket,
                    device=Device("hip", 0),
                    max_rows=max_rows,
                    max_requests=max_requests,
                    mode="verify_chain",
                )
                owner = TargetVerifyBufferOwner.allocate(
                    spec,
                    workspace=workspace,
                )
                remaining = workspace.reserve_tensor(
                    f"target_verify/{bucket}/remaining_decode",
                    (max_requests,),
                    DType.INT32,
                )
                payload = workspace.reserve_tensor(
                    f"target_verify/{bucket}/packed_accept_payload",
                    (max_requests, ACCEPT_PACKED_PAYLOAD_FIELDS),
                    DType.INT32,
                )
                eos_meta = workspace.reserve_tensor(
                    f"target_verify/{bucket}/eos_limit_meta",
                    (3 * max_requests,),
                    DType.INT32,
                )
            except Exception:
                workspace.free()
                self._batch_accept_workspace = None
                self._batch_accept_owner = None
                self._batch_accept_remaining = None
                self._batch_accept_payload = None
                self._batch_accept_eos_meta = None
                raise
            self._batch_accept_workspace = workspace
            self._batch_accept_owner = owner
            self._batch_accept_remaining = remaining
            self._batch_accept_payload = payload
            self._batch_accept_eos_meta = eos_meta
        if (
            self._batch_accept_owner is None
            or self._batch_accept_remaining is None
            or self._batch_accept_payload is None
        ):
            raise RuntimeError("physical accept workspace is incomplete")
        return (
            self._batch_accept_owner,
            self._batch_accept_remaining,
            self._batch_accept_payload,
        )

    @staticmethod
    def _upload_accept_array(tensor: Tensor, values: np.ndarray, runtime: Any) -> None:
        array = np.ascontiguousarray(values)
        if array.nbytes > tensor.numel * tensor.dtype.itemsize:
            raise ValueError("physical accept upload exceeds tensor capacity")
        copy_host_array_to_device(
            DeviceBuffer(tensor.ptr, array.nbytes),
            array,
            array.nbytes,
            runtime=runtime,
        )

    _ACCEPT_STAGING_BYTES = 4 << 20
    _ACCEPT_STAGING_SLOT_BYTES = 1 << 16
    _ACCEPT_STAGING_SLOTS = _ACCEPT_STAGING_BYTES // _ACCEPT_STAGING_SLOT_BYTES

    def _accept_staging_backing(self, runtime: Any) -> Any:
        """Return the page-locked accept upload arena, registering it once.

        ``None`` selects blocking pageable uploads when the runtime cannot
        register host memory or registration fails under locked-memory pressure.
        A registration failure is sticky for this adapter; a successful arena
        is retained until close unregisters it. Both paths are supported parts
        of the accept-upload contract, not competing numerical variants.
        """
        state = getattr(self, "_accept_staging_state", "uninit")
        if state == "off":
            return None
        arena = getattr(self, "_accept_staging_arena", None)
        if state == "ok" and arena is not None:
            return arena
        register = getattr(runtime, "host_register", None)
        if not callable(register):
            self._accept_staging_state = "off"
            return None
        prepared = np.zeros(self._ACCEPT_STAGING_BYTES, dtype=np.uint8)
        try:
            register(int(prepared.ctypes.data), int(prepared.nbytes))
        except Exception:
            # Page-locking is an optimization. ``hipHostRegister`` fails under
            # locked-memory pressure, and the documented fallback is the
            # blocking pageable upload, not an aborted accept cycle.
            self._reset_accept_staging()
            self._accept_staging_state = "off"
            return None
        self._accept_staging_arena = prepared
        self._accept_staging_registered_ptr = int(prepared.ctypes.data)
        self._accept_staging_unregister = getattr(runtime, "host_unregister", None)
        self._accept_staging_state = "ok"
        return prepared

    def _reset_accept_staging(self) -> None:
        """Drop every arena reference without touching the runtime."""

        self._accept_staging_arena = None
        self._accept_staging_registered_ptr = 0
        self._accept_staging_unregister = None

    def _release_accept_staging(self) -> None:
        """Unregister and release the page-locked accept arena once.

        Safe to call when staging was never allocated, and idempotent. The
        accept window always ends in the blocking target-accept readback, which
        drains the enqueued arena uploads before a cycle returns, so no arena
        copy can still be in flight at teardown time.
        """

        registered_ptr = int(getattr(self, "_accept_staging_registered_ptr", 0) or 0)
        unregister = getattr(self, "_accept_staging_unregister", None)
        allocated = getattr(self, "_accept_staging_arena", None) is not None
        self._reset_accept_staging()
        self._accept_staging_state = "off"
        if not allocated or registered_ptr <= 0 or not callable(unregister):
            return
        unregister(registered_ptr)

    def _upload_accept_array_staged(
        self,
        tensor: Tensor,
        values: np.ndarray,
        runtime: Any,
        arena: np.ndarray,
        slot: int,
    ) -> bool:
        """Enqueue one accept upload from page-locked memory; False if it must stay blocking.

        Each upload owns one bounded slot of the adapter's registered arena.
        Oversized uploads or exhausted slots use the blocking pageable path.
        Bytes are copied into the persistent arena before ``memcpy_async`` on
        stream zero, so temporary metadata arrays may die as soon as this
        method returns. The accept window ends in the blocking default-stream
        D2H ``_read_target_batch_accept`` dependency, which drains these uploads
        before the next cycle reuses the slots or close releases the arena.
        """
        array = np.ascontiguousarray(values)
        if array.nbytes > tensor.numel * tensor.dtype.itemsize:
            raise ValueError("physical accept upload exceeds tensor capacity")
        nbytes = int(array.nbytes)
        if nbytes > self._ACCEPT_STAGING_SLOT_BYTES:
            return False
        base = int(slot) * self._ACCEPT_STAGING_SLOT_BYTES
        arena[base : base + nbytes] = np.frombuffer(array, dtype=np.uint8)
        runtime.memcpy_async(
            tensor.ptr,
            int(arena.ctypes.data) + base,
            nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
            0,
        )
        return True

    @staticmethod
    def _limit_target_batch_eos(proposal, results, rows, remaining, *, runtime, tokenizer=None):
        """Host reference for the greedy-chain EOS bound (opt-in oracle only).

        The default route applies the same bound on device inside
        :meth:`_enqueue_target_batch_accept`; this reads EOS requests' bounded
        candidate and target IDs and is reached only by the qualification oracle.
        """
        from hipengine.speculative.streaming import greedy_chain_eos_limit

        limits = list(remaining)
        offset = 0
        for index, (rid, count, result, row) in enumerate(zip(
            proposal.request_ids, proposal.candidate_counts, results, rows, strict=True
        )):
            if int(result.request_id) != int(rid):
                raise ValueError("EOS target/proposal request identities differ")
            request = row.request
            eos = _row_eos_token_id(row, tokenizer)
            if eos is not None and not bool(getattr(request, "ignore_eos", False)):
                candidates = np.empty((int(count),), dtype=np.int32)
                target = np.empty((int(count) + 1,), dtype=np.int32)
                copy_device_to_host(host_array_ptr(candidates), DeviceBuffer(
                    proposal.token_ids.ptr + offset * DType.INT32.itemsize,
                    candidates.nbytes), runtime=runtime)
                copy_device_to_host(host_array_ptr(target), DeviceBuffer(
                    result.target_top1.ptr, target.nbytes), runtime=runtime)
                limits[index] = greedy_chain_eos_limit(
                    candidates, target, remaining_decode=limits[index], eos_token_id=eos)
            offset += int(count)
        return tuple(limits)

    def _enqueue_target_batch_accept(
        self,
        batch: TargetVerifyBatch,
        *,
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
        target_results: Sequence[Any],
        remaining_decode: Sequence[int],
        transaction_id: int,
        runtime: Any,
        pad_rows: int = 0,
        eos_token_ids: Sequence[int | None] | None = None,
    ) -> _PhysicalAcceptPending:
        """Chain physical proposal/target IDs into GPU accept without D2H.

        ``eos_token_ids`` holds each request's active EOS id (``None`` when the
        request has none or ignores it). The greedy-chain EOS bound is then
        applied to the uploaded budget on device before accept, so EOS adds no
        candidate or target readback.
        """

        results = tuple(target_results)
        if proposal.request_ids != batch.request_ids or len(results) != len(
            batch.request_ids
        ):
            raise ValueError("physical accept identities do not align")
        if tuple(int(result.request_id) for result in results) != batch.request_ids:
            raise ValueError("physical target result request IDs changed")
        if any(
            int(result.transaction_id) != int(transaction_id)
            for result in results
        ):
            raise ValueError("physical target result transaction changed")
        slot_counts = tuple(int(count) for count in proposal.candidate_counts)
        if int(pad_rows) > 0:
            if not slot_counts:
                raise ValueError("target row padding requires at least one request")
            slot_counts = (
                slot_counts[:-1]
                + (slot_counts[-1] + int(pad_rows),)
            )
        if tuple(int(result.rows) - 1 for result in results) != slot_counts:
            raise ValueError("physical target rows do not match proposal counts")
        owner, remaining_owner, payload_owner = self._batch_accept_resources(runtime)
        buffers = owner.bind(batch, transaction_id=int(transaction_id))
        request_count = len(batch.request_ids)
        remaining = Tensor.from_handle(
            remaining_owner.ptr,
            (request_count,),
            DType.INT32,
            remaining_owner.device,
        )
        payload = Tensor.from_handle(
            payload_owner.ptr,
            (request_count, ACCEPT_PACKED_PAYLOAD_FIELDS),
            DType.INT32,
            payload_owner.device,
        )
        upload_seconds = 0.0
        staging_arena = self._accept_staging_backing(runtime)
        staging_slot = 0

        def _upload_timed(tensor: Tensor, values: np.ndarray, rt: Any) -> None:
            nonlocal upload_seconds, staging_slot
            started = time.perf_counter()
            staged = False
            if staging_arena is not None and staging_slot < self._ACCEPT_STAGING_SLOTS:
                staged = self._upload_accept_array_staged(
                    tensor,
                    values,
                    rt,
                    staging_arena,
                    staging_slot,
                )
                if staged:
                    staging_slot += 1
            if not staged:
                self._upload_accept_array(tensor, values, rt)
            upload_seconds += time.perf_counter() - started

        roots = np.asarray(tuple(proposal.root_tokens), dtype=np.int32)
        _upload_timed(
            Tensor.from_handle(
                buffers.token_ids.ptr,
                (request_count,),
                DType.INT32,
                buffers.token_ids.device,
            ),
            roots,
            runtime,
        )
        for tensor, values in (
            (buffers.positions, np.asarray(batch.positions, dtype=np.int32)),
            (buffers.parent_rows, np.asarray(batch.parent_rows, dtype=np.int32)),
            (buffers.draft_depths, np.asarray(batch.draft_depths, dtype=np.int32)),
            (buffers.row_to_request, np.asarray(batch.row_to_request, dtype=np.int32)),
            (buffers.active_mask, np.asarray(batch.active_mask, dtype=np.uint8)),
            (remaining, np.asarray(tuple(remaining_decode), dtype=np.int32)),
        ):
            _upload_timed(tensor, values, runtime)
        runtime.memcpy_async(
            buffers.token_ids.ptr + request_count * DType.INT32.itemsize,
            proposal.token_ids.ptr,
            proposal.token_ids.numel * DType.INT32.itemsize,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            0,
        )
        if int(pad_rows) > 0:
            pads = np.zeros((int(pad_rows),), dtype=np.int32)
            _upload_timed(
                Tensor.from_handle(
                    buffers.token_ids.ptr
                    + (request_count + int(proposal.token_ids.numel))
                    * DType.INT32.itemsize,
                    (int(pad_rows),),
                    DType.INT32,
                    buffers.token_ids.device,
                ),
                pads,
                runtime,
            )
        tail_started = time.perf_counter()
        candidate_offset = request_count
        for request_index, (result, candidate_count) in enumerate(
            zip(results, slot_counts, strict=True)
        ):
            runtime.memcpy_async(
                buffers.target_top1.ptr
                + request_index * DType.INT32.itemsize,
                result.target_top1.ptr,
                DType.INT32.itemsize,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )
            runtime.memcpy_async(
                buffers.target_top1.ptr
                + candidate_offset * DType.INT32.itemsize,
                result.target_top1.ptr + DType.INT32.itemsize,
                int(candidate_count) * DType.INT32.itemsize,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )
            candidate_offset += int(candidate_count)
        if self._batch_accept_library is None:
            self._batch_accept_library = build_dflash_accept(
                load=True,
                compiler_version=getattr(self.generator, "compiler_version", None),
                require_cached=bool(
                    getattr(self.generator, "require_cached_build", False)
                ),
            )
        eos_ids = tuple(eos_token_ids) if eos_token_ids is not None else ()
        if eos_ids and len(eos_ids) != request_count:
            raise ValueError("EOS ids do not align with physical accept requests")
        if any(eos is not None for eos in eos_ids):
            eos_meta = self._batch_accept_eos_meta
            if eos_meta is None:
                raise RuntimeError("physical accept workspace has no EOS metadata")
            # Unpadded proposal counts: padding rows follow the last request and
            # are never reachable from a chain.
            counts = np.asarray(
                tuple(int(count) for count in proposal.candidate_counts),
                dtype=np.int32,
            )
            first_rows = request_count + np.concatenate(
                (np.zeros((1,), dtype=np.int64), np.cumsum(counts[:-1], dtype=np.int64))
            ).astype(np.int32)
            eos_values = np.asarray(
                tuple(-1 if eos is None else int(eos) for eos in eos_ids),
                dtype=np.int32,
            )
            if np.any(eos_values[np.asarray([eos is not None for eos in eos_ids])] < 0):
                raise ValueError("EOS token ids must be non-negative")
            _upload_timed(
                eos_meta,
                np.concatenate((first_rows, counts, eos_values)).astype(np.int32),
                runtime,
            )
            dflash_greedy_chain_eos_limit_i32(
                buffers.token_ids.ptr,
                buffers.target_top1.ptr,
                eos_meta.ptr,
                remaining.ptr,
                request_count,
                library=self._batch_accept_library,
                runtime=runtime,
            )
        output_stride = (
            int(buffers.committed_output_ids.strides[0])
            if buffers.committed_output_ids is not None
            and buffers.committed_output_ids.strides is not None
            else batch.rows
        )
        dflash_accept_chain_i32_packed(
            buffers.token_ids.ptr,
            buffers.positions.ptr,
            buffers.parent_rows.ptr,
            buffers.draft_depths.ptr,
            buffers.active_mask.ptr,
            buffers.target_top1.ptr,
            remaining.ptr,
            buffers.accepted_counts.ptr,
            buffers.commit_rows.ptr,
            buffers.commit_tokens.ptr,
            buffers.commit_positions.ptr,
            buffers.next_tokens.ptr if buffers.next_tokens is not None else 0,
            buffers.full_accept.ptr if buffers.full_accept is not None else 0,
            (
                buffers.committed_output_ids.ptr
                if buffers.committed_output_ids is not None
                else 0
            ),
            (
                buffers.committed_output_lengths.ptr
                if buffers.committed_output_lengths is not None
                else 0
            ),
            payload.ptr,
            batch.rows,
            request_count,
            output_stride,
            library=self._batch_accept_library,
            runtime=runtime,
        )
        return _PhysicalAcceptPending(
            batch=batch,
            buffers=buffers,
            payload=payload,
            request_count=request_count,
            output_stride=output_stride,
            upload_seconds=upload_seconds,
            tail_seconds=time.perf_counter() - tail_started,
        )

    @staticmethod
    def _read_target_batch_accept(
        pending: _PhysicalAcceptPending,
        *,
        runtime: Any,
    ) -> TargetAcceptSummary:
        """Read one bounded committed-output/status result after device commit.

        The first blocking default-stream D2H copy is the required producer-to-
        host dependency. Do not synchronize the whole device first: unrelated
        streams need not retire before this transaction's bounded payload.
        """

        payload_host = np.empty(
            (pending.request_count, ACCEPT_PACKED_PAYLOAD_FIELDS),
            dtype=np.int32,
        )
        copy_device_to_host(
            host_array_ptr(payload_host),
            DeviceBuffer(pending.payload.ptr, payload_host.nbytes),
            payload_host.nbytes,
            runtime=runtime,
        )
        committed = np.full(
            (pending.request_count, pending.output_stride),
            -1,
            dtype=np.int32,
        )
        output = pending.buffers.committed_output_ids
        if output is None:
            raise RuntimeError("physical accept omitted committed output IDs")
        for request_index, candidate_count in enumerate(
            pending.batch.candidate_counts
        ):
            count = int(candidate_count) + 1
            copy_device_to_host(
                host_array_ptr(committed)
                + request_index * pending.output_stride * DType.INT32.itemsize,
                DeviceBuffer(
                    output.ptr
                    + request_index
                    * pending.output_stride
                    * DType.INT32.itemsize,
                    count * DType.INT32.itemsize,
                ),
                count * DType.INT32.itemsize,
                runtime=runtime,
            )
        accepted_counts = tuple(int(value) for value in payload_host[:, 0])
        accepted_tokens = tuple(
            tuple(
                int(token)
                for token in committed[index, 1 : accepted + 1].tolist()
            )
            for index, accepted in enumerate(accepted_counts)
        )
        return TargetAcceptSummary(
            request_ids=pending.batch.request_ids,
            accepted_counts=accepted_counts,
            accepted_tokens=accepted_tokens,
            commit_rows=tuple(int(value) for value in payload_host[:, 1]),
            commit_tokens=tuple(int(value) for value in payload_host[:, 2]),
            commit_positions=tuple(int(value) for value in payload_host[:, 3]),
            next_tokens=tuple(
                None if int(value) < 0 else int(value)
                for value in payload_host[:, 4]
            ),
            full_accept=tuple(bool(value) for value in payload_host[:, 5]),
            candidate_counts=pending.batch.candidate_counts,
            transaction_id=pending.buffers.transaction_id,
            draft_depth=pending.batch.draft_depth,
            tree_shape=pending.batch.tree_shape,
            mode=pending.batch.mode,
        )

    def _qualify_target_batch_device_accept(
        self,
        frontier: TargetFrontier,
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
        target_results: Sequence[Any],
        summary: TargetAcceptSummary,
        remaining_decode: Sequence[int],
        *,
        provider: Any,
        runtime: Any,
    ) -> float:
        """Run the explicitly requested qualification adapter after commit."""

        from hipengine.benchmark.device_chain_oracle import qualify_device_accept

        return qualify_device_accept(
            self.owner, frontier, proposal, target_results, summary,
            remaining_decode, provider=provider, runtime=runtime,
            trace_rows=_device_chain_oracle_trace_rows,
        )

    def _accept_target_batch_on_device(
        self,
        batch: TargetVerifyBatch,
        target_top1: Sequence[int],
        remaining_decode: Sequence[int],
        *,
        transaction_id: int,
        runtime: Any,
    ) -> tuple[TargetAcceptSummary, TargetVerifyBuffers]:
        """Emit one GPU accept payload for the whole physical target group."""

        owner, remaining_owner, payload_owner = self._batch_accept_resources(runtime)
        buffers = owner.bind(batch, transaction_id=int(transaction_id))
        request_count = len(batch.request_ids)
        remaining = Tensor.from_handle(
            remaining_owner.ptr,
            (request_count,),
            DType.INT32,
            remaining_owner.device,
        )
        payload = Tensor.from_handle(
            payload_owner.ptr,
            (request_count, ACCEPT_PACKED_PAYLOAD_FIELDS),
            DType.INT32,
            payload_owner.device,
        )
        for tensor, values in (
            (buffers.token_ids, np.asarray(batch.tokens, dtype=np.int32)),
            (buffers.positions, np.asarray(batch.positions, dtype=np.int32)),
            (buffers.parent_rows, np.asarray(batch.parent_rows, dtype=np.int32)),
            (buffers.draft_depths, np.asarray(batch.draft_depths, dtype=np.int32)),
            (buffers.row_to_request, np.asarray(batch.row_to_request, dtype=np.int32)),
            (buffers.active_mask, np.asarray(batch.active_mask, dtype=np.uint8)),
            (buffers.target_top1, np.asarray(tuple(target_top1), dtype=np.int32)),
            (remaining, np.asarray(tuple(remaining_decode), dtype=np.int32)),
        ):
            self._upload_accept_array(tensor, values, runtime)
        if self._batch_accept_library is None:
            self._batch_accept_library = build_dflash_accept(
                load=True,
                compiler_version=getattr(self.generator, "compiler_version", None),
                require_cached=bool(
                    getattr(self.generator, "require_cached_build", False)
                ),
            )
        dflash_accept_chain_i32_packed(
            buffers.token_ids.ptr,
            buffers.positions.ptr,
            buffers.parent_rows.ptr,
            buffers.draft_depths.ptr,
            buffers.active_mask.ptr,
            buffers.target_top1.ptr,
            remaining.ptr,
            buffers.accepted_counts.ptr,
            buffers.commit_rows.ptr,
            buffers.commit_tokens.ptr,
            buffers.commit_positions.ptr,
            buffers.next_tokens.ptr if buffers.next_tokens is not None else 0,
            buffers.full_accept.ptr if buffers.full_accept is not None else 0,
            (
                buffers.committed_output_ids.ptr
                if buffers.committed_output_ids is not None
                else 0
            ),
            (
                buffers.committed_output_lengths.ptr
                if buffers.committed_output_lengths is not None
                else 0
            ),
            payload.ptr,
            batch.rows,
            request_count,
            batch.rows,
            library=self._batch_accept_library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        payload_host = np.empty(
            (request_count, ACCEPT_PACKED_PAYLOAD_FIELDS),
            dtype=np.int32,
        )
        copy_device_to_host(
            host_array_ptr(payload_host),
            DeviceBuffer(payload.ptr, payload_host.nbytes),
            payload_host.nbytes,
            runtime=runtime,
        )
        summary = TargetAcceptSummary.from_gpu_payload(
            batch,
            {
                "accepted_counts": tuple(int(value) for value in payload_host[:, 0]),
                "commit_rows": tuple(int(value) for value in payload_host[:, 1]),
                "commit_tokens": tuple(int(value) for value in payload_host[:, 2]),
                "commit_positions": tuple(int(value) for value in payload_host[:, 3]),
                "next_tokens": tuple(int(value) for value in payload_host[:, 4]),
                "full_accept": tuple(bool(value) for value in payload_host[:, 5]),
            },
        )
        return replace(summary, transaction_id=int(transaction_id)), buffers

    def _packed_native_sampler(self, owner: Any, count: int):
        from hipengine.runtime.native_sampler import NativeSamplerChainWorkspace

        cache = getattr(self, "_packed_sampler_workspaces", None)
        if cache is None:
            cache = self._packed_sampler_workspaces = {}
        key = (id(owner), int(count))
        if key not in cache:
            base = owner._native_sampler()
            cache[key] = NativeSamplerChainWorkspace(
                runtime=owner.runtime, vocab_size=int(owner.runner.vocab_size),
                rows=count, sampler_library=base.sampler_library,
            )
        return cache[key]

    def _sample_packed_target_rows(self, owner, results, rows, *, transaction_id) -> dict[int, list[int]]:
        """Select packed IDs and return cumulative host draws per reachable prefix."""
        from hipengine.runtime.native_sampler import _needs_processors
        from hipengine.generation.mtp_sampled_accept import row_prefix_states
        from hipengine.speculative.interfaces import TargetVerifyBatch

        if len(results) != len(rows) or any(
            result.request_id != row.request_id
            or result.transaction_id != transaction_id
            for result, row in zip(results, rows, strict=True)
        ):
            raise ValueError("packed sampling request/transaction identities differ")
        vocab = int(owner.runner.vocab_size)
        logits = owner._verify_logits_buf
        host_draw_counts: dict[int, list[int]] = {}
        for result, row in zip(results, rows, strict=True):
            if not getattr(row, "native_sampled", getattr(row, "native_sampler", False)):
                continue
            if row.sampling_state is None or row.sampling_request is None:
                raise ValueError("sampled packed row has no state or parameters")
            if (
                logits is None or result.row_start < 0 or result.rows <= 0
                or (result.row_start + result.rows) * vocab * 4 > logits.nbytes
            ):
                raise ValueError("packed sampler logits span exceeds its owner")
        for result, row in zip(results, rows, strict=True):
            if not getattr(row, "native_sampled", getattr(row, "native_sampler", False)):
                continue
            state, params = row.sampling_state, row.sampling_request
            ptr = logits.ptr + result.row_start * vocab * 4
            if (
                row.native_sampler and int(params.top_k) == 0
                and not _needs_processors(params)
                and getattr(owner, "native_sampler_algorithm", "sorted") == "sorted"
            ):
                sampler = self._packed_native_sampler(owner, result.rows)
                sampler.stage(_DeviceSampledAcceptPlan(
                    params=params, seed=int(state.seed), step_index=int(state.step_index),
                    rows=result.rows,
                ))
                sampler.enqueue(ptr, result.target_top1.ptr)
                row.full_vocab_logits_d2h = False
                row.logits_d2h_bytes = 0
                continue
            # History processors need each hypothetical drafted prefix, not the
            # neighbor's history. Only bounded candidate IDs leave the device.
            tokens = np.empty(result.rows, dtype=np.int64)
            copy_device_to_host(host_array_ptr(tokens), DeviceBuffer(
                result.input_token_ids.ptr, tokens.nbytes), runtime=owner.runtime)
            selected = []
            if row.native_sampler:
                local = TargetVerifyBatch(
                    request_ids=(row.request_id,), tokens=tuple(int(t) for t in tokens),
                    positions=tuple(range(result.start_position, result.start_position + result.rows)),
                    row_to_request=(row.request_id,) * result.rows,
                    parent_rows=(-1, *range(result.rows - 1)), root_rows=(0,),
                    candidate_rows=tuple(range(1, result.rows)),
                    draft_depths=tuple(range(result.rows)), active_mask=(True,) * result.rows,
                )
                prefixes = row_prefix_states(local, {row.request_id: state})
                workspace = owner._native_sampler()
                for index, prefix in enumerate(prefixes):
                    selected.append(workspace.sample(ptr + index * vocab * 4, params, prefix).token_id)
                row.full_vocab_logits_d2h = False
                row.logits_d2h_bytes = 0
            else:
                from hipengine.generation.sampling import select_token

                host_logits = np.empty((result.rows, vocab), dtype=np.float32)
                copy_device_to_host(host_array_ptr(host_logits), DeviceBuffer(
                    ptr, host_logits.nbytes), runtime=owner.runtime)
                decode = observer = None
                if state.has_token_text_constraint:
                    decode, observer = _packed_constraint_callbacks(row, self.generator.tokenizer)
                # Follow the reachable chain on one private sampler. select_token
                # consumes no draw for forced tokens or deterministic selections.
                prefix = state.clone()
                counts = host_draw_counts[row.request_id] = []
                for index in range(result.rows):
                    if index and selected[-1] != tokens[index]:
                        # The chain ends at the first mismatch. Never sample a
                        # rejected prefix or validate its pending forced tokens.
                        selected.extend([0] * (result.rows - index))
                        break
                    token = select_token(
                        host_logits[index], params, prefix, token_text_for_id=decode,
                    ).token_id
                    selected.append(token)
                    counts.append(prefix.rng_draw_count - state.rng_draw_count)
                    if observer is not None:
                        observer(prefix, token, index)
                row.full_vocab_logits_d2h = True
                row.logits_d2h_bytes = host_logits.nbytes
            selected = np.asarray(selected, dtype=np.int32)
            copy_host_array_to_device(
                DeviceBuffer(result.target_top1.ptr, selected.nbytes),
                selected,
                selected.nbytes,
                runtime=owner.runtime,
            )

        return host_draw_counts

    def _execute_target_frontier_batch(
        self,
        plan: SpecRequestPlan,
        frontier: TargetFrontier,
        complete_claims: ResourceClaimSet,
        *,
        cancelled_request_ids: Callable[[], Sequence[int]],
    ) -> SpecCycleResult:
        """Execute the packed target owner for physical request groups.

        This also handles an admitted physical-C1 group. It does not replace
        the session-local transactional verifier used by the singleton route:
        that owner has its own graph capture, selected-row commit and rollback
        lifetime. Converging them requires packed graph capture and a matched
        public C1 comparison, not simply redirecting singleton dispatch here.
        """
        self._last_target_shape_contract = {}
        ids = tuple(int(value) for value in plan.speculative_request_ids)
        states = tuple(self._states[request_id] for request_id in ids)
        rows = tuple(self.owner._row(request_id) for request_id in ids)
        targets = tuple(row.lease.session for row in rows)
        batch = frontier.target_batch
        device_draft = states[0].proposal_device_batch
        device_candidates = device_draft
        if batch is None:
            if device_candidates is None or frontier.candidate_graph is None:
                raise RuntimeError("device target frontier lost its proposal descriptor")
            if device_draft is not None and any(
                state.proposal_device_batch is not device_draft for state in states
            ):
                raise RuntimeError("physical requests do not share one device proposal")
            if frontier.candidate_graph.token_ids is not device_candidates.token_ids:
                raise RuntimeError("candidate graph does not own the device proposal tokens")
        self._transaction_sequence += 1
        transaction_id = self._transaction_sequence
        transaction = SpecCycleTransaction(
            operation_id=plan.operation_id,
            transaction_id=transaction_id,
            cycle_id=plan.cycle_id,
            request_ids=plan.request_ids,
            reserved_claims=complete_claims,
            pre_target_cursors=tuple(
                int(self.owner._row(request_id).lease.session.position)
                for request_id in plan.request_ids
            ),
            pre_provider_cursors=tuple(int(target.position) for target in targets),
            pre_rng_counters=(0,) * len(plan.request_ids),
            target_transaction_mode=plan.target_transaction_mode,
            provider_transaction_mode=plan.provider_transaction_mode,
            target_owner=f"{plan.operation_id}:gguf-target-batch",
            provider_owner=f"{plan.operation_id}:nextn-batch",
            provider_request_ids=ids,
            target_checkpoint_ids=tuple(
                f"target:{request_id}:{self.owner._row(request_id).lease.session.position}"
                for request_id in plan.request_ids
            ),
            provider_checkpoint_ids=tuple(
                f"provider:{request_id}:{target.position}"
                for request_id, target in zip(ids, targets, strict=True)
            ),
            target_open=True,
            provider_open=True,
        )
        cancelled = tuple(int(value) for value in cancelled_request_ids())
        if cancelled:
            self._restore_provider_checkpoints(states)
            return SpecCycleResult(
                stage=SpecCycleStage.CANCELLED,
                transaction=replace(
                    transaction,
                    target_open=False,
                    provider_open=False,
                    rolled_back=True,
                ),
                cancelled_request_ids=cancelled,
            )
        root_row_by_id: dict[int, int] = {}
        candidate_rows_by_id: dict[int, tuple[int, ...]] = {}
        jobs = []
        if batch is not None:
            root_row_by_id = dict(
                zip(batch.request_ids, batch.root_rows, strict=True)
            )
            candidate_rows_by_id = {
                request_id: tuple(
                    sorted(
                        (
                            row_index
                            for row_index in batch.candidate_rows
                            if batch.row_to_request[row_index] == request_id
                        ),
                        key=lambda row_index: batch.draft_depths[row_index],
                    )
                )
                for request_id in ids
            }
        root_token_by_id = dict(
            zip(frontier.request_ids, frontier.root_tokens, strict=True)
        )
        device_offsets: dict[int, tuple[int, int]] = {}
        pad_rows = 0
        pad_token_tensor: Tensor | None = None
        if device_draft is not None:
            offset = 0
            for request_id, count in zip(
                device_draft.request_ids,
                device_draft.candidate_counts,
                strict=True,
            ):
                device_offsets[int(request_id)] = (offset, int(count))
                offset += int(count)
            if batch is None and device_draft.request_ids:
                pad_rows = self._target_group_pad_rows(
                    request_count=len(device_draft.request_ids),
                    candidate_rows=sum(
                        int(count) for count in device_draft.candidate_counts
                    ),
                )
            if pad_rows:
                pad_token_tensor = self._target_pad_token_tensor(
                    device_draft,
                    pad_rows=pad_rows,
                    runtime=targets[0].runtime,
                )
                last_request = int(device_draft.request_ids[-1])
                last_offset, last_count = device_offsets[last_request]
                device_offsets[last_request] = (last_offset, last_count + pad_rows)
        for request_id, target in zip(ids, targets, strict=True):
            job = {
                "session": target,
                "request_id": int(request_id),
                "resident_slot": int(plan.resident_slots[plan.request_ids.index(request_id)]),
                "transaction_id": int(transaction_id),
                "bulk_attention_mode": "bulk",
                "use_wmma_prefill": mtp_serving_target_use_wmma_prefill(
                    getattr(self.generator, "execution_profile", None),
                    profile_fell_back_to_strict=bool(
                        getattr(
                            self.generator,
                            "execution_profile_fell_back_to_strict",
                            True,
                        )
                    ),
                ),
                "capture_linear_state_rows": True,
                "defer_linear_state_commit": True,
                "defer_state_scatter": True,
                "require_logits": self._sampled_route_request(request_id),
            }
            if batch is not None:
                root_row = root_row_by_id[request_id]
                candidate_rows = candidate_rows_by_id[request_id]
                job["input_token_ids"] = (
                    int(batch.tokens[root_row]),
                    *tuple(int(batch.tokens[row]) for row in candidate_rows),
                )
            else:
                assert device_draft is not None
                offset, count = device_offsets[request_id]
                job["input_token_ids"] = (
                    int(root_token_by_id[request_id]),
                    *((0,) * count),
                )
                candidate_source = (
                    pad_token_tensor
                    if pad_token_tensor is not None
                    else device_draft.token_ids
                )
                job["candidate_token_ids_device"] = Tensor.from_handle(
                    candidate_source.ptr + offset * DType.INT32.itemsize,
                    (count,),
                    DType.INT32,
                    candidate_source.device,
                )
            jobs.append(job)
        owner = self.owner._packed_execution_owner(targets[0])
        verify_batch = getattr(owner, "verify_target_blocks_batch", None)
        if not callable(verify_batch):
            raise RuntimeError("physical target owner has no packed verifier")
        target_started_ns = time.perf_counter_ns()
        device_result = batch is None
        with (
            target_verifier_active_slots_session(len(jobs)),
            q4_t16_physical_extra_rowtiles_session(
                bool(getattr(self, "production_physical_extra_rowtiles", False))
            ),
            physical_exact_rowtiles_session(
                bool(getattr(self, "production_exact_target_row_counts", ()))
            ),
            q5_t16_physical_rowtile_session(
                bool(getattr(self, "production_physical_q5_rowtile", False))
            ),
            q6_t16_physical_rowtile_session(
                bool(getattr(self, "production_physical_q6_rowtile", False))
            ),
            q6_t16_physical_mixed_rowtiles_session(
                bool(
                    getattr(
                        self,
                        "production_physical_q6_mixed_rowtiles",
                        False,
                    )
                )
            ),
            physical_target_arithmetic_session(self.physical_target_arithmetic),
        ):
            results = list(
                verify_batch(
                    jobs,
                    device_result=device_result,
                    capture_prefill_gdn=True,
                )
            )
        target_finished_ns = time.perf_counter_ns()
        self._record_target_submission_shape(jobs, pad_rows=pad_rows)
        target_seconds = (target_finished_ns - target_started_ns) / 1e9
        physical_target_rows = sum(len(job["input_token_ids"]) for job in jobs)
        for row in rows:
            reasons = getattr(row, "mtp2_target_shape_reasons", None)
            if reasons is not None:
                reason = str(self._last_target_shape_contract["reason"])
                reasons[reason] = reasons.get(reason, 0) + 1
            row.mtp2_target_batch_calls += 1
            row.mtp2_target_physical_rows.append(physical_target_rows)
            row.mtp2_target_pass_ms.append(float(target_seconds) * 1000.0)
            row.mtp2_target_pass_start_ns.append(int(target_started_ns))
            row.mtp2_target_pass_end_ns.append(int(target_finished_ns))
        if len(results) != len(ids):
            raise RuntimeError("physical target verifier returned wrong result count")
        host_draw_counts = {}
        if any(self._sampled_route_request(rid) for rid in ids):
            if not device_result:
                raise RuntimeError("sampled physical verification requires resident device results")
            host_draw_counts = self._sample_packed_target_rows(
                owner, results, rows, transaction_id=transaction_id,
            )
        candidate_readback_seconds = 0.0
        bounded_readback_seconds = 0.0
        accept_upload_seconds = 0.0
        accept_enqueue_seconds = 0.0
        accept_tail_seconds = 0.0
        remaining = tuple(
            max(0, int(row.request.max_tokens) - len(row.slot.generated_ids))
            for row in rows
        )
        if device_result:
            assert device_candidates is not None
            graph = frontier.candidate_graph
            assert graph is not None
            if batch is None:
                if pad_rows:
                    if pad_token_tensor is None or graph.token_ids is None:
                        raise RuntimeError(
                            "target row padding lost its device token tensor"
                        )
                    graph = pad_candidate_graph_rows(
                        graph,
                        pad_rows=pad_rows,
                        pad_token_id=0,
                        token_ids=pad_token_tensor,
                    )
                shape_graph = replace(
                    graph,
                    candidate_tokens=(0,) * graph.candidate_rows,
                )
                batch = TargetVerifyBatch.from_draft(
                    shape_graph.to_draft_batch(),
                    root_tokens=frontier.root_tokens,
                    root_positions=frontier.root_positions,
                )
            cancelled = tuple(int(value) for value in cancelled_request_ids())
            if cancelled:
                targets[0].runtime.device_synchronize()
                self._restore_provider_checkpoints(states)
                return SpecCycleResult(
                    stage=SpecCycleStage.CANCELLED,
                    transaction=replace(
                        transaction,
                        target_open=False,
                        provider_open=False,
                        rolled_back=True,
                    ),
                    cancelled_request_ids=cancelled,
                )
            tokenizer = getattr(self.generator, "tokenizer", None)
            eos_token_ids = tuple(
                None if bool(getattr(row.request, "ignore_eos", False))
                else _row_eos_token_id(row, tokenizer)
                for row in rows
            )
            accept_started = time.perf_counter()
            accept_enqueue_started = time.perf_counter()
            pending = self._enqueue_target_batch_accept(
                batch,
                proposal=device_candidates,
                target_results=results,
                remaining_decode=remaining,
                transaction_id=transaction_id,
                runtime=targets[0].runtime,
                pad_rows=pad_rows,
                eos_token_ids=eos_token_ids,
            )
            accept_enqueue_seconds = time.perf_counter() - accept_enqueue_started
            accept_upload_seconds = float(pending.upload_seconds)
            accept_tail_seconds = float(pending.tail_seconds)
            commit_batch = getattr(
                owner,
                "_commit_deferred_packed_verify_states_batch_device",
                None,
            )
            if not callable(commit_batch):
                raise RuntimeError(
                    "physical target owner has no device selected-state commit"
                )
            commit_started = time.perf_counter()
            try:
                commit_contract = commit_batch(
                    results,
                    targets,
                    accept_buffers=pending.buffers,
                )
                commit_seconds = time.perf_counter() - commit_started
                readback_started = time.perf_counter()
                gpu_summary = self._read_target_batch_accept(
                    pending,
                    runtime=targets[0].runtime,
                )
                bounded_readback_seconds = time.perf_counter() - readback_started
                if device_draft is not None and bool(
                    getattr(self, "device_chain_qualification_oracle", False)
                ):
                    # The opt-in oracle reads candidates anyway, so it derives
                    # the EOS-bounded budget on the host and thereby also checks
                    # the device EOS bound the accept consumed.
                    oracle_remaining = self._limit_target_batch_eos(
                        device_candidates, results, rows, remaining,
                        runtime=targets[0].runtime, tokenizer=tokenizer,
                    )
                    candidate_readback_seconds = (
                        self._qualify_target_batch_device_accept(
                            frontier,
                            device_draft,
                            results,
                            gpu_summary,
                            oracle_remaining,
                            provider=states[0].provider,
                            runtime=targets[0].runtime,
                        )
                    )
                    for row in rows:
                        row.mtp2_candidate_d2h_after_target += 1
                accept_seconds = time.perf_counter() - accept_started
                if int(commit_contract.get("requests", 0)) != len(ids):
                    raise RuntimeError(
                        "physical selected-state commit omitted requests"
                    )
                for target, summary_position in zip(
                    targets, gpu_summary.commit_positions, strict=True
                ):
                    next_position = int(summary_position) + 1
                    target._position = next_position
                    target.scratch.position_host[0] = next_position
                    target.scratch.context_host[0] = next_position + 1
                accept = AcceptResult(
                    request_ids=ids,
                    accepted_counts=gpu_summary.accepted_counts,
                    accepted_tokens=gpu_summary.accepted_tokens,
                    transaction_id=transaction_id,
                    selected_candidate_rows=gpu_summary.commit_rows,
                    next_tokens=gpu_summary.next_tokens,
                    correction_or_bonus_tokens=gpu_summary.next_tokens,
                    target_cursor_deltas=tuple(
                        int(count) + (1 if next_token is not None else 0)
                        for count, next_token in zip(
                            gpu_summary.accepted_counts,
                            gpu_summary.next_tokens or (None,) * len(ids),
                            strict=True,
                        )
                    ),
                    provider_cursor_deltas=gpu_summary.accepted_counts,
                    finish_reasons=(None,) * len(ids),
                )
                provider_update_started = time.perf_counter()
                assert device_draft is not None
                self._repair_provider_states_batch_device(
                    states,
                    device_draft,
                    accepted_counts=gpu_summary.accepted_counts,
                )
                provider_update_seconds = (
                    time.perf_counter() - provider_update_started
                )
            except BaseException as error:
                failure = _PhysicalTargetCommitError(
                    "physical target selected commit path failed: "
                    f"{type(error).__name__}:{error}"
                )
                failure.target_ids = ids
                raise failure from error
        else:
            assert batch is not None
            target_top1 = [0] * batch.rows
            for request_id, result in zip(ids, results, strict=True):
                rows_for_request = (
                    root_row_by_id[request_id],
                    *candidate_rows_by_id[request_id],
                )
                if len(result.token_ids) != len(rows_for_request):
                    raise RuntimeError("physical target verifier omitted request rows")
                for row_index, token in zip(
                    rows_for_request,
                    result.token_ids,
                    strict=True,
                ):
                    target_top1[row_index] = int(token)
            from hipengine.speculative.streaming import greedy_chain_eos_limit

            remaining = tuple(
                greedy_chain_eos_limit(
                    tuple(batch.tokens[index] for index in candidate_rows_by_id[request_id]),
                    tuple(target_top1[index] for index in (
                        root_row_by_id[request_id], *candidate_rows_by_id[request_id],
                    )),
                    remaining_decode=budget,
                    eos_token_id=(
                        None if bool(getattr(row.request, "ignore_eos", False))
                        else _row_eos_token_id(row, getattr(self.generator, "tokenizer", None))
                    ),
                )
                for request_id, row, budget in zip(ids, rows, remaining, strict=True)
            )
            accept_started = time.perf_counter()
            gpu_summary, accept_buffers = self._accept_target_batch_on_device(
                batch,
                target_top1,
                remaining,
                transaction_id=transaction_id,
                runtime=targets[0].runtime,
            )
            accept = batch.accept_from_top1(
                target_top1,
                transaction_id=transaction_id,
                remaining_decode=remaining,
            )
            cpu_summary = replace(
                TargetAcceptSummary.from_accept_result(batch, accept),
                transaction_id=transaction_id,
            )
            if any(
                getattr(gpu_summary, field) != getattr(cpu_summary, field)
                for field in (
                    "request_ids",
                    "accepted_counts",
                    "accepted_tokens",
                    "commit_rows",
                    "commit_tokens",
                    "commit_positions",
                    "next_tokens",
                    "full_accept",
                )
            ):
                raise RuntimeError(
                    "physical GPU accept payload does not match the CPU oracle"
                )
            accept_seconds = time.perf_counter() - accept_started
            provider_update_started = time.perf_counter()
            self._repair_provider_states_batch(
                states,
                accepted_counts=accept.accepted_counts,
                candidate_counts=tuple(
                    plan.candidate_counts[plan.request_ids.index(request_id)]
                    for request_id in ids
                ),
            )
            provider_update_seconds = (
                time.perf_counter() - provider_update_started
            )
            cancelled = tuple(int(value) for value in cancelled_request_ids())
            if cancelled:
                self._restore_provider_checkpoints(states)
                return SpecCycleResult(
                    stage=SpecCycleStage.CANCELLED,
                    transaction=replace(
                        transaction,
                        target_open=False,
                        provider_open=False,
                        rolled_back=True,
                    ),
                    cancelled_request_ids=cancelled,
                )
            commit_batch = getattr(
                owner,
                "_commit_deferred_packed_verify_states_batch",
                None,
            )
            if not callable(commit_batch):
                raise RuntimeError(
                    "physical target owner has no batch selected-state commit"
                )
            commit_started = time.perf_counter()
            try:
                commit_contract = commit_batch(
                    results,
                    targets,
                    accepted_counts=gpu_summary.accepted_counts,
                    accept_buffers=accept_buffers,
                )
                commit_seconds = time.perf_counter() - commit_started
                if int(commit_contract.get("requests", 0)) != len(ids):
                    raise RuntimeError(
                        "physical selected-state commit omitted requests"
                    )
            except BaseException as error:
                failure = _PhysicalTargetCommitError(
                    "physical target selected commit path failed: "
                    f"{type(error).__name__}:{error}"
                )
                failure.target_ids = ids
                raise failure from error
        cycle_profile_finished_ns = time.perf_counter_ns()
        for row in rows:
            row.mtp2_device_accept_calls += 1
        for row in rows:
            row.mtp2_selected_commit_batch_calls += 1
            row.mtp2_execution_routes.append("eager")
        output_ids: list[tuple[int, ...]] = []
        finish_reasons: list[str | None] = []
        next_tokens = accept.next_tokens or (None,) * len(ids)
        note_commit = getattr(self.owner, "note_execution_commit", None)
        for index, (request_id, target, row, accepted, accepted_tokens, next_token) in enumerate(
            zip(
                ids,
                targets,
                rows,
                accept.accepted_counts,
                accept.accepted_tokens,
                next_tokens,
                strict=True,
            )
        ):
            visible = (
                *tuple(int(token) for token in accepted_tokens),
                *(() if next_token is None else (int(next_token),)),
            )
            if not visible:
                raise RuntimeError(
                    "physical target cycle produced no visible token: "
                    f"request={request_id} accepted={accepted} "
                    f"next={next_token} remaining={remaining[index]} "
                    f"summary={gpu_summary!r}"
                )
            if callable(note_commit):
                # Mark before publishing: this row's target is committed, and a
                # failure after its tokens land cannot fall back to
                # autoregressive decoding without losing them.
                note_commit(int(request_id))
            eos_finished = _commit_eager_cycle_row(
                row,
                visible=visible,
                accepted=int(accepted),
                candidate_count=int(
                    plan.candidate_counts[plan.request_ids.index(request_id)]
                ),
                plan_reason=plan.reasons[plan.request_ids.index(request_id)],
                target_position=int(target.position),
                eos_token_id=_row_eos_token_id(row, getattr(self.generator, "tokenizer", None)),
                tokenizer=getattr(self.generator, "tokenizer", None),
                host_draw_counts=host_draw_counts.get(request_id),
            )
            finish_reasons.append("eos" if eos_finished else None)
            row.mtp2_proposal_ms += float(states[index].last_proposal_seconds) * 1000.0
            row.mtp2_target_ms += float(target_seconds) * 1000.0
            row.mtp2_cycle_profile_start_ns.append(int(target_started_ns))
            row.mtp2_cycle_profile_end_ns.append(int(cycle_profile_finished_ns))
            row.mtp2_provider_update_ms += float(provider_update_seconds) * 1000.0
            row.mtp2_accept_ms += float(accept_seconds) * 1000.0
            row.mtp2_accept_enqueue_ms += accept_enqueue_seconds * 1000.0
            row.mtp2_accept_upload_ms += accept_upload_seconds * 1000.0
            row.mtp2_accept_tail_ms += accept_tail_seconds * 1000.0
            row.mtp2_target_readback_ms += float(bounded_readback_seconds) * 1000.0
            row.mtp2_accept_pass_ms.append(float(accept_seconds) * 1000.0)
            row.mtp2_provider_update_pass_ms.append(
                float(provider_update_seconds) * 1000.0
            )
            row.mtp2_selected_commit_ms += float(commit_seconds) * 1000.0
            row.mtp2_candidate_readback_ms += (
                float(candidate_readback_seconds) * 1000.0
            )
            output_ids.append(visible)
            self._release_provider_checkpoint(states[index])
        committed_accept = AcceptResult(
            request_ids=ids,
            accepted_counts=accept.accepted_counts,
            accepted_tokens=accept.accepted_tokens,
            transaction_id=transaction_id,
            selected_candidate_rows=accept.selected_candidate_rows,
            next_tokens=tuple(next_tokens),
            correction_or_bonus_tokens=tuple(next_tokens),
            target_cursor_deltas=tuple(len(tokens) for tokens in output_ids),
            provider_cursor_deltas=accept.accepted_counts,
            finish_reasons=tuple(finish_reasons),
        )
        telemetry = SpecCycleTelemetry(
            operation_id=plan.operation_id,
            request_ids=plan.request_ids,
            candidate_counts=plan.candidate_counts,
            plan_reasons=plan.reasons,
            k0_classes=plan.k0_classes,
            proposal_widths=plan.proposal_widths,
            target_row_decomposition=plan.target_row_decomposition,
            execution_route="eager",
            proposal_seconds=max(state.last_proposal_seconds for state in states),
            target_seconds=target_seconds,
            accept_commit_seconds=accept_seconds + commit_seconds,
            provider_update_seconds=provider_update_seconds,
            scheduler_readback_seconds=(
                candidate_readback_seconds + bounded_readback_seconds
            ),
            weight_sweeps=1,
        )
        return SpecCycleResult.committed(
            replace(
                transaction,
                target_committed=True,
                provider_committed=True,
            ),
            committed_accept,
            telemetry=telemetry,
        )

    def _repair_provider_states_batch_device(
        self,
        states: tuple[_MTP2RequestState, ...],
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
        *,
        accepted_counts: Sequence[int],
    ) -> None:
        """Repair physical provider state without materializing candidate IDs."""

        accepted = tuple(int(value) for value in accepted_counts)
        if (
            not states
            or len(states) != len(accepted)
            or proposal.request_ids
            != tuple(int(state.request_id) for state in states)
        ):
            raise ValueError("physical device repair requires aligned request rows")
        if any(
            value < 0 or value > count
            for value, count in zip(
                accepted, proposal.candidate_counts, strict=True
            )
        ):
            raise ValueError("accepted count is outside the device proposal")
        executor = states[0].provider.executor
        hidden_size = int(executor.hidden_size)
        hidden_nbytes = hidden_size * DType.BF16.itemsize
        _proposal_hidden, repair_hidden = self._cycle_hidden_tensors(
            executor.runtime,
            hidden_size=hidden_size,
        )

        def packed_hidden(values: Sequence[Tensor]) -> Tensor:
            rows = tuple(values)
            for row, hidden in enumerate(rows):
                executor.runtime.memcpy(
                    repair_hidden.ptr + row * hidden_nbytes,
                    hidden.ptr,
                    hidden_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            return Tensor.from_handle(
                repair_hidden.ptr,
                (len(rows), hidden_size),
                DType.BF16,
                Device("hip", 0),
            )

        restored: list[tuple[_MTP2RequestState, MtpProposalContext]] = []
        root_snapshot_restore = getattr(executor, "restore_request_root_state", None)
        root_snapshot_requests: set[int] = set()
        keep_proposal_state: set[int] = set()
        for state, accepted_count, candidate_count in zip(
            states,
            accepted,
            proposal.candidate_counts,
            strict=True,
        ):
            checkpoint = state.proposal_checkpoint
            context = state.proposal_context
            if checkpoint is None or context is None:
                raise RuntimeError("GGUF MTP2 device repair has no checkpoint")
            count = int(candidate_count)
            if accepted_count == 0 and callable(root_snapshot_restore):
                root_snapshot_restore(state.request_id)
                root_snapshot_requests.add(int(state.request_id))
            elif count > 1 and accepted_count == count - 1:
                # A K-token proposal has already advanced provider state through
                # candidate K-1. Publishing that state is exact and needs no
                # restore/replay.
                keep_proposal_state.add(int(state.request_id))
            elif accepted_count < count:
                executor.restore_request_checkpoint(checkpoint)
                restored.append((state, context))
        if restored:
            ids = tuple(state.request_id for state, _context in restored)
            tokens = tuple(int(context.root_tokens[0]) for _state, context in restored)
            positions = tuple(
                int(context.root_positions[0]) for _state, context in restored
            )
            hidden = packed_hidden(
                tuple(context.target_hidden for _state, context in restored)
            )
            advance_one = getattr(executor, "advance_state_only", None)
            if len(restored) == 1 and callable(advance_one):
                advance_one(
                    ids[0],
                    tokens[0],
                    positions[0],
                    Tensor.from_handle(
                        hidden.ptr,
                        (1, hidden_size),
                        DType.BF16,
                        hidden.device,
                    ),
                )
            else:
                executor.advance_state_batch_only(ids, tokens, positions, hidden)

        offsets: dict[int, int] = {}
        cursor = 0
        for request_id, count in zip(
            proposal.request_ids, proposal.candidate_counts, strict=True
        ):
            offsets[int(request_id)] = cursor
            cursor += int(count)
        operations: list[list[tuple[Tensor, int, Tensor]]] = []
        for state, accepted_count, candidate_count, hidden_rows in zip(
            states,
            accepted,
            proposal.candidate_counts,
            proposal.hidden_rows,
            strict=True,
        ):
            root_position = int(proposal.root_positions[
                proposal.request_ids.index(state.request_id)
            ])
            request_id = int(state.request_id)
            if request_id in root_snapshot_requests or request_id in keep_proposal_state:
                candidate_indices = ()
            elif accepted_count == int(candidate_count):
                candidate_indices = (int(candidate_count) - 1,)
            else:
                candidate_indices = tuple(range(accepted_count))
            base = offsets[state.request_id]
            operations.append(
                [
                    (
                        Tensor.from_handle(
                            proposal.token_ids.ptr
                            + (base + candidate_index) * DType.INT32.itemsize,
                            (1,),
                            DType.INT32,
                            proposal.token_ids.device,
                        ),
                        root_position + candidate_index + 1,
                        hidden_rows[candidate_index],
                    )
                    for candidate_index in candidate_indices
                ]
            )
        for depth in range(max((len(rows) for rows in operations), default=0)):
            active = tuple(
                index for index, rows in enumerate(operations) if depth < len(rows)
            )
            ids = tuple(states[index].request_id for index in active)
            tokens = tuple(operations[index][depth][0] for index in active)
            positions = tuple(operations[index][depth][1] for index in active)
            hidden = packed_hidden(
                tuple(operations[index][depth][2] for index in active)
            )
            if len(active) == 1:
                advance_one = getattr(executor, "advance_state_only_device", None)
                if callable(advance_one):
                    advance_one(
                        ids[0],
                        tokens[0],
                        positions[0],
                        Tensor.from_handle(
                            hidden.ptr,
                            (1, hidden_size),
                            DType.BF16,
                            hidden.device,
                        ),
                    )
                else:
                    executor.advance_state_batch_only_device(
                        ids, tokens, positions, hidden
                    )
            else:
                executor.advance_state_batch_only_device(
                    ids, tokens, positions, hidden
                )

    def _repair_provider_states_batch(
        self,
        states: tuple[_MTP2RequestState, ...],
        *,
        accepted_counts: Sequence[int],
        candidate_counts: Sequence[int],
    ) -> None:
        accepted = tuple(int(value) for value in accepted_counts)
        counts = tuple(int(value) for value in candidate_counts)
        if not states or len(accepted) != len(states) or len(counts) != len(states):
            raise ValueError("physical provider repair requires aligned request rows")
        if len({state.provider_group_key for state in states}) != 1:
            raise RuntimeError("physical provider repair requires one provider group")
        executor = states[0].provider.executor
        operations: list[list[tuple[int, int, Tensor]]] = []
        for state, accepted_count, candidate_count in zip(
            states,
            accepted,
            counts,
            strict=True,
        ):
            checkpoint = state.proposal_checkpoint
            context = state.proposal_context
            results = state.provider.last_results.get(int(state.request_id))
            if checkpoint is None or context is None:
                raise RuntimeError("GGUF MTP2 provider repair has no proposal checkpoint")
            if results is None or len(results) != candidate_count:
                raise RuntimeError("GGUF MTP2 provider repair lost proposal rows")
            if accepted_count < 0 or accepted_count > len(results):
                raise ValueError("accepted_count is outside proposal rows")
            if accepted_count == len(results):
                tail = results[-1]
                operations.append(
                    [
                        (
                            int(tail.token_id),
                            int(tail.position) + 1,
                            tail.hidden,
                        )
                    ]
                )
                continue
            executor.restore_request_checkpoint(checkpoint)
            replay = [
                (
                    int(context.root_tokens[0]),
                    int(context.root_positions[0]),
                    context.target_hidden,
                )
            ]
            replay.extend(
                (
                    int(results[index].token_id),
                    int(context.root_positions[0]) + index + 1,
                    results[index].hidden,
                )
                for index in range(accepted_count)
            )
            operations.append(replay)
        hidden_size = int(executor.hidden_size)
        hidden_nbytes = hidden_size * DType.BF16.itemsize
        _proposal_hidden, hidden_batch = self._cycle_hidden_tensors(
            executor.runtime,
            hidden_size=hidden_size,
        )
        for depth in range(max(len(rows) for rows in operations)):
            active = tuple(
                index for index, rows in enumerate(operations) if depth < len(rows)
            )
            for packed_row, state_index in enumerate(active):
                executor.runtime.memcpy(
                    hidden_batch.ptr + packed_row * hidden_nbytes,
                    operations[state_index][depth][2].ptr,
                    hidden_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            ids = tuple(states[index].request_id for index in active)
            tokens = tuple(operations[index][depth][0] for index in active)
            positions = tuple(operations[index][depth][1] for index in active)
            hidden = Tensor.from_handle(
                hidden_batch.ptr,
                (len(active), hidden_size),
                DType.BF16,
                Device("hip", 0),
            )
            if len(active) == 1:
                executor.advance_state_only(
                    ids[0],
                    tokens[0],
                    positions[0],
                    Tensor.from_handle(
                        hidden.ptr,
                        (1, hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                )
            else:
                executor.advance_state_batch_only(
                    ids,
                    tokens,
                    positions,
                    hidden,
                )

    @staticmethod
    def _keep_proposal_prefix(
        executor: Any,
        checkpoint: Any,
        context: MtpProposalContext,
        accepted: int,
    ) -> bool:
        """Publish the accepted prefix of a proposal by moving its cursor.

        The proposal already wrote the root and accepted-candidate K/V cells
        from the tokens and hidden rows a replay would use. Only a provider
        that also owns recurrent state has to restore and replay.
        """

        if getattr(checkpoint, "state_pairs", None) != ():
            return False
        last_position = int(context.root_positions[0]) + int(accepted)
        executor.restore_request_checkpoint(
            replace(
                checkpoint,
                position=last_position,
                context_length=last_position + 1,
            )
        )
        return True

    def _repair_provider_state_device(
        self,
        state: _MTP2RequestState,
        proposal: Qwen35GGUFNextNDeviceProposal,
        *,
        accepted_count: int,
    ) -> None:
        """Repair C1 provider state from proposal device rows only."""

        checkpoint = state.proposal_checkpoint
        context = state.proposal_context
        hidden_rows = proposal.hidden_rows
        if checkpoint is None or context is None or hidden_rows is None:
            raise RuntimeError("GGUF MTP2 C1 device repair lost proposal ownership")
        accepted = int(accepted_count)
        if accepted < 0 or accepted > int(proposal.budget):
            raise ValueError("accepted_count is outside the device proposal")
        executor = state.provider.executor
        if accepted < int(proposal.budget) and self._keep_proposal_prefix(
            executor, checkpoint, context, accepted
        ):
            return
        if accepted < int(proposal.budget):
            executor.restore_request_checkpoint(checkpoint)
            executor.advance_state_only(
                state.request_id,
                int(context.root_tokens[0]),
                int(context.root_positions[0]),
                context.target_hidden,
            )
            candidate_indices = tuple(range(accepted))
        else:
            candidate_indices = (int(proposal.budget) - 1,)
        hidden_size = int(hidden_rows.shape[1])
        hidden_nbytes = hidden_size * DType.BF16.itemsize
        for candidate_index in candidate_indices:
            executor.advance_state_only_device(
                state.request_id,
                Tensor.from_handle(
                    proposal.result_ptr
                    + candidate_index * 2 * DType.INT32.itemsize,
                    (1,),
                    DType.INT32,
                    proposal.final_hidden.device,
                ),
                int(context.root_positions[0]) + candidate_index + 1,
                Tensor.from_handle(
                    hidden_rows.ptr + candidate_index * hidden_nbytes,
                    (1, hidden_size),
                    DType.BF16,
                    hidden_rows.device,
                ),
            )

    def _repair_provider_state(
        self,
        state: _MTP2RequestState,
        *,
        accepted_count: int,
        candidate_count: int,
    ) -> None:
        checkpoint = state.proposal_checkpoint
        context = state.proposal_context
        if checkpoint is None or context is None:
            raise RuntimeError("GGUF MTP2 provider repair has no proposal checkpoint")
        results = state.provider.last_results.get(int(state.request_id))
        if results is None or len(results) != int(candidate_count):
            raise RuntimeError("GGUF MTP2 provider repair lost proposal rows")
        accepted = int(accepted_count)
        if accepted < 0 or accepted > len(results):
            raise ValueError("accepted_count is outside proposal rows")
        executor = state.provider.executor
        if accepted == len(results):
            state.provider.advance_full_accept_tail(
                state.request_id,
                accepted_count=accepted,
            )
            return
        if self._keep_proposal_prefix(executor, checkpoint, context, accepted):
            return
        executor.restore_request_checkpoint(checkpoint)
        executor.advance_state_only(
            state.request_id,
            int(context.root_tokens[0]),
            int(context.root_positions[0]),
            context.target_hidden,
        )
        for index in range(accepted):
            proposal_row = results[index]
            executor.advance_state_only(
                state.request_id,
                int(proposal_row.token_id),
                int(context.root_positions[0]) + index + 1,
                proposal_row.hidden,
            )

    @staticmethod
    def _state_journal_shape(states: Sequence[_MTP2RequestState]) -> bool:
        """Whether this proposal is the singleton target-verifier route.

        Only that route has an adapter-level target undo to move. A packed route
        captures per-row linear state inside the target owner and recovers an
        uncertain selected commit by rebuilding canonical rows, so it keeps its
        existing explicit restore sites and no journal is opened for it.
        """

        return len(states) == 1 and states[0].verifier is not None

    def _begin_state_journal(
        self, state: _MTP2RequestState
    ) -> SpeculativeStateJournal:
        """Open this request's cycle journal, refusing a second live one."""

        if state.state_journal is not None:
            raise RuntimeError(
                "GGUF MTP2 previous cycle still owns a state journal"
            )
        state.state_journal = SpeculativeStateJournal()
        return state.state_journal

    @staticmethod
    def _adopt_sampling_accept_state(row: Any, state: _MTP2RequestState) -> None:
        """Advance the live sampler stream to the cycle's accepted draws.

        Host sampled acceptance draws from a clone so a cycle that cancels or
        rolls back cannot advance committed RNG state. Adoption copies the
        clone's exact generator state and draw count onto the live row state
        only once the target commit is published.
        """

        pending = state.pending_sampling_accept
        if pending is None:
            return
        state.pending_sampling_accept = None
        sampling_state = getattr(row, "sampling_state", None)
        if sampling_state is None:
            return
        sampling_state._rng.bit_generator.state = deepcopy(
            pending._rng.bit_generator.state
        )
        sampling_state.rng_draw_count = pending.rng_draw_count

    def _commit_state_journal(self, state: _MTP2RequestState) -> None:
        """Drop this cycle's undo after the target published its commit.

        The journal is cleared and the backup is retired before it is released,
        so a release failure can neither leave a closed journal behind that a
        later rollback would still try to use, nor let containment restore state
        this cycle already published. The retired backup stays on the request so
        its release can be retried.
        """

        journal = state.state_journal
        state.pending_sampling_accept = None
        if journal is None:
            return
        journal.commit()
        state.state_journal = None
        state.proposal_checkpoint_restorable = False
        self._release_provider_checkpoint(state)

    def _rollback_state_journal(self, state: _MTP2RequestState) -> None:
        """Restore every captured owner, then release the provider backup.

        ``SpeculativeStateJournal`` restores in reverse capture order, so the
        target goes back before the provider, and it retries only the owners
        whose restore failed. A failed restore therefore never repeats a restore
        that already succeeded, and the journal stays on the request with its
        provider checkpoint still allocated: releasing a backup a pending
        restore still needs would turn a retryable failure into a use-after-free.

        Once every restore has completed the backup is retired before the
        release, so a failed release is retried by the release path alone and can
        never re-run a restore that already succeeded.
        """

        state.pending_sampling_accept = None
        journal = state.state_journal
        if journal is None:
            return
        try:
            journal.rollback()
        finally:
            if not journal.pending:
                state.state_journal = None
                state.proposal_checkpoint_restorable = False
                self._release_provider_checkpoint(state)

    def _restore_provider_checkpoint(self, state: _MTP2RequestState) -> None:
        """Restore the proposal's provider backup, then retire and release it.

        A backup whose fate is already decided is not restored again: this is
        the containment path, and the cycle it belongs to either committed --
        where a restore would undo published state -- or rolled back already.
        Only its outstanding release remains, so that is all this does.

        A failed restore leaves both the checkpoint and its restorable flag in
        place so a retry can reach the only backup; retirement happens only
        after the restore returns, before the release is attempted.
        """

        checkpoint = state.proposal_checkpoint
        if checkpoint is None:
            state.proposal_checkpoint_restorable = False
            return
        if state.proposal_checkpoint_restorable:
            try:
                state.provider.executor.restore_request_checkpoint(checkpoint)
            except BaseException:
                # An unrestored provider backup makes this request unsafe to plan
                # again. Keep the state registered with its backup and flag so a
                # later drop or explicit retry can restore it.
                disabled = getattr(self, "_disabled_requests", None)
                if disabled is not None:
                    disabled.add(int(state.request_id))
                raise
            state.proposal_checkpoint_restorable = False
        self._release_provider_checkpoint(state)

    def _restore_provider_checkpoints(
        self, states: Sequence[_MTP2RequestState]
    ) -> None:
        """Restore every provider backup, then surface any failures.

        A multi-request rollback must not skip later states when one restore
        raises: each state's backup is independent, and leaving one unreachable
        would turn a retryable failure into a lost backup. A single failure
        keeps its original exception; multiple failures are grouped.
        """

        failures: list[BaseException] = []
        for state in states:
            try:
                self._restore_provider_checkpoint(state)
            except BaseException as error:
                failures.append(error)
        if not failures:
            return
        if len(failures) == 1:
            raise failures[0]
        raise BaseExceptionGroup(
            "GGUF MTP2 provider checkpoint restore failed", failures
        )

    def _release_provider_checkpoint(self, state: _MTP2RequestState) -> None:
        """Release the backup and clear the proposal staging it protected.

        The pointer and its retirement flag are cleared only after the release
        returns, so a failed release stays retryable instead of losing the only
        handle to a live device backup.
        """

        checkpoint = state.proposal_checkpoint
        if checkpoint is None:
            state.proposal_checkpoint_restorable = False
            return
        state.provider.executor.release_request_checkpoint(checkpoint)
        state.proposal_checkpoint = None
        state.proposal_checkpoint_restorable = False
        state.proposal_context = None
        state.proposal_device = None
        state.proposal_device_batch = None

    def rollback_cycle(
        self,
        plan: SpecRequestPlan,
        candidate_graph: CandidateGraph | None,
        error: BaseException,
    ) -> None:
        del candidate_graph, error
        failures: list[BaseException] = []
        for request_id in plan.speculative_request_ids:
            rid = int(request_id)
            state = self._states.get(rid)
            restore_failed = False
            if state is not None and state.state_journal is None:
                # The packed routes capture no adapter-level target undo, so
                # their containment still restores the provider directly. A
                # request holding a journal is restored by ``_drop_request``,
                # which owns the single rollback attempt for a torn-down cycle.
                try:
                    self._restore_provider_checkpoint(state)
                except BaseException as failure:
                    restore_failed = True
                    failures.append(failure)
            if restore_failed:
                # Keep the state registered with its backup and restorable flag
                # so a retry can reach the failed restore; dropping it would
                # release the only handle to a live device backup. Disabling it
                # also keeps planning and AR fallback away from unrestored state.
                disabled = getattr(self, "_disabled_requests", None)
                if disabled is not None:
                    disabled.add(rid)
                continue
            try:
                self._drop_request(rid, disable=True)
            except BaseException as failure:
                failures.append(failure)
        if failures:
            if len(failures) == 1:
                raise failures[0]
            raise BaseExceptionGroup("GGUF MTP2 cycle rollback failed", failures)

    def recover_cycle_failure(
        self,
        plan: SpecRequestPlan,
        error: BaseException,
    ) -> bool:
        """Fall back to AR only while every target cursor is still canonical."""

        reason = f"{type(error).__name__}:{error}"
        if os.environ.get("HIPENGINE_DEBUG_SAMPLED_ROUTE"):
            print(
                f"[cycle-failure] ids={tuple(plan.speculative_request_ids)} "
                f"reason={reason}",
                file=sys.stderr,
                flush=True,
            )
        rows = tuple(
            self.owner._row(int(request_id))
            for request_id in plan.speculative_request_ids
        )
        if not rows:
            return False
        # Rollback runs first and can fail too. Its error must not hide a commit
        # that already moved the target: the cursors alone still look canonical.
        physical = _physical_commit_failure(error)
        if physical is not None:
            if physical is not error:
                reason = f"{reason}; commit={type(physical).__name__}:{physical}"
            rebuild = getattr(
                self.owner,
                "restore_speculative_target_rows",
                None,
            )
            category = "postcommit_rebuild_failed"
            retirable = not _has_device_fault(error)
            restored = False
            if retirable:
                try:
                    restored = callable(rebuild) and bool(rebuild(plan))
                    if not restored:
                        physical.rebuild_failure = "target replay was refused"
                except Exception as rebuild_error:
                    if isinstance(rebuild_error, SharedPrefixReplayUnavailable):
                        category = "shared_prefix_replay_unavailable"
                    physical.rebuild_failure = f"{type(rebuild_error).__name__}: {rebuild_error}"
                    # Device faults and broken page ownership can affect peers.
                    retirable = not _has_device_fault(rebuild_error) and not any(
                        isinstance(item, TargetReplayOwnershipError)
                        for item in _error_chain(rebuild_error)
                    )
            if not restored:
                if physical.rebuild_failure is not None:
                    reason = f"{reason}; rebuild={physical.rebuild_failure}"
                # Only the physical executor can attest to the target group.
                # The runner must still prove device completion before retirement.
                if retirable and physical.target_ids == tuple(plan.speculative_request_ids):
                    physical.retire_ids = physical.target_ids
                else:
                    category = "postcommit_failure_fatal"
                for row in rows:
                    row.mtp2_failure_reasons.extend((category, reason))
                return False
            if self._pending_provider_restore(plan):
                # The rebuild restored the target, but the draft undo failed.
                physical.retire_ids = tuple(plan.speculative_request_ids)
                for row in rows:
                    row.mtp2_failure_reasons.extend(
                        ("provider_restore_pending_ar_fallback_refused", reason)
                    )
                return False
            for row in rows:
                row.mtp2_recoverable_failures += 1
                row.mtp2_failure_reasons.extend(
                    ("postcommit_target_rebuild_ar_fallback", reason)
                )
            return True
        # A matching cursor only proves row position, not device health.
        if _has_device_fault(error):
            return False
        committed = self._committed_request_ids(plan)
        if committed:
            # A row of this cycle already published its committed tokens and
            # advanced its cursor, so the outer scheduler is behind it.  An
            # autoregressive fallback would decode from the advanced position
            # and drop the committed tokens from the client stream; containment
            # retires exactly those rows instead.
            for row in rows:
                row.mtp2_failure_reasons.extend(
                    ("postcommit_eager_commit_ar_fallback_refused", reason)
                )
            return False
        if _uncertain_target_commit(error):
            for row in rows:
                row.mtp2_failure_reasons.extend(
                    ("uncertain_target_commit_ar_fallback_refused", reason)
                )
            return False
        if self._pending_provider_restore(plan):
            for row in rows:
                row.mtp2_failure_reasons.extend(
                    ("provider_restore_pending_ar_fallback_refused", reason)
                )
            return False
        for row in rows:
            if row.slot is None or row.lease is None:
                return False
            if int(row.lease.session.position) != int(row.slot.seq_position):
                return False
        for row in rows:
            row.mtp2_recoverable_failures += 1
            row.mtp2_failure_reasons.extend(
                ("precommit_failure_ar_fallback", reason)
            )
        return True

    def _pending_provider_restore(self, plan: SpecRequestPlan) -> tuple[int, ...]:
        """Cycle requests whose undo has not completed yet."""

        states = getattr(self, "_states", {})
        pending: list[int] = []
        for request_id in plan.speculative_request_ids:
            state = states.get(int(request_id))
            if state is not None and (
                state.state_journal is not None
                or (
                    state.proposal_checkpoint is not None
                    and state.proposal_checkpoint_restorable
                )
            ):
                pending.append(int(request_id))
        return tuple(pending)

    def _committed_request_ids(self, plan: SpecRequestPlan) -> tuple[int, ...]:
        """Rows of this cycle whose canonical commit the owner already recorded."""

        committed = getattr(self.owner, "execution_committed_request_ids", None)
        recorded = (
            frozenset() if not callable(committed) else frozenset(committed())
        )
        if not recorded:
            return ()
        return tuple(
            int(request_id)
            for request_id in plan.speculative_request_ids
            if int(request_id) in recorded
        )

    def containment_evidence(
        self,
        plan: SpecRequestPlan,
        error: BaseException,
    ) -> tuple[str, tuple[int, ...]] | None:
        """Mutation class and retirable rows for a failed speculative cycle.

        Returns ``("committed", rows)`` when this cycle recorded a canonical
        commit before the failure, ``("partial", rows)`` when no commit was
        recorded but rows cannot be proven canonical (their device cursor moved
        past the slot record, their undo did not complete, or their lease is
        unreachable), and ``None`` when
        the mutation window stays unresolved. A failed physical commit is
        retirable only when the executor identified the exact group and its
        rebuild failed without a device fault or broken KV ownership.
        Canonical rows are recovery's responsibility.
        """

        if _has_device_fault(error):
            return None
        physical = _physical_commit_failure(error)
        if physical is not None:
            if physical.retire_ids and physical.retire_ids == tuple(plan.speculative_request_ids):
                return "partial", physical.retire_ids
            return None
        committed = self._committed_request_ids(plan)
        uncertain = _uncertain_target_commit(error)
        pending = self._pending_provider_restore(plan)
        retirable: list[int] = []
        for request_id in plan.speculative_request_ids:
            rid = int(request_id)
            if rid in committed:
                continue
            row = self.owner._row(rid)
            if uncertain or rid in pending or row is None or row.slot is None or row.lease is None:
                retirable.append(rid)
                continue
            if int(row.lease.session.position) != int(row.slot.seq_position):
                retirable.append(rid)
        if not committed and not retirable:
            return None
        rows = (*committed, *retirable)
        return ("committed" if committed else "partial", rows)

    def release_request(self, request_id: int) -> None:
        rid = int(request_id)
        if rid in self._prompt_streaming_sinks:
            self._abort_prompt_streaming((rid,), stream=0)
        state = self._states.get(rid)
        if state is not None:
            # The request is leaving and the provider resets its slot, so an
            # undo that failed earlier has nothing left to protect. Retrying it
            # here could only fail again, with every other request's service at
            # stake. An open target transaction is closed by its verifier.
            state.state_journal = None
            state.proposal_checkpoint_restorable = False
        self._drop_request(rid, disable=False)
        self._intents.pop(rid, None)
        getattr(self, "_static_eligibility_by_request", {}).pop(rid, None)
        self._prompt_hidden_rows.pop(rid, None)
        self._disabled_requests.discard(rid)

    def discard_prefix_checkpoint(self, tokens: Sequence[int]) -> None:
        store = getattr(self, "_prefix_checkpoint_store_instance", None)
        if store is not None:
            store.drop(tokens)

    def has_prefix_checkpoint(
        self, tokens: Sequence[int], block_ids: Sequence[int],
    ) -> bool:
        store = getattr(self, "_prefix_checkpoint_store_instance", None)
        checkpoint = None if store is None else store.get(tokens, block_ids)
        return checkpoint is not None and getattr(checkpoint, "boundary_hidden", None) is not None

    def close(self) -> None:
        store = getattr(self, "_prefix_checkpoint_store_instance", None)
        if store is not None:
            store.clear()
        if self._prompt_streaming_sinks:
            self._abort_prompt_streaming(
                tuple(self._prompt_streaming_sinks),
                stream=0,
            )
        failures: list[BaseException] = []
        for request_id in tuple(self._states):
            try:
                self._drop_request(request_id, disable=False)
            except BaseException as error:
                # One request whose restore or release cannot complete must not
                # strand the others, and it keeps its owners so a later close can
                # retry. The failure is reported below instead of being lost.
                failures.append(error)
        self._intents.clear()
        getattr(self, "_static_eligibility_by_request", {}).clear()
        self._prompt_hidden_rows.clear()
        self._disabled_requests.clear()
        self._active_claims = None
        self._active_prompt_claims = None
        getattr(self, "_prompt_claims_by_request", {}).clear()
        for request_id in tuple(
            getattr(self, "_prompt_streaming_norm_buffers", {})
        ):
            self._free_prompt_streaming_norm_buffer(request_id, target=None)
        self._close_cycle_workspace()
        for workspace in getattr(self, "_packed_sampler_workspaces", {}).values():
            workspace.close()
        getattr(self, "_packed_sampler_workspaces", {}).clear()
        if self._batch_accept_workspace is not None:
            self._batch_accept_workspace.free()
            self._batch_accept_workspace = None
            self._batch_accept_owner = None
            self._batch_accept_remaining = None
            self._batch_accept_payload = None
            self._batch_accept_eos_meta = None
            self._batch_accept_library = None
        if self._target_pad_token_scratch is not None:
            free(self._target_pad_token_scratch)
            self._target_pad_token_scratch = None
            self._target_pad_token_capacity = 0
        # Keep host unregistration last: it may report a runtime failure after
        # dropping the arena, but must not strand the adapter's other owners.
        self._release_accept_staging()
        if failures:
            # ``BaseExceptionGroup`` rather than ``ExceptionGroup``: a sweep that
            # meets a KeyboardInterrupt or SystemExit cannot nest it in an
            # ExceptionGroup, and dropping the interrupt to keep the group type
            # would lose it. With only ordinary errors this still constructs an
            # ExceptionGroup.
            raise BaseExceptionGroup("GGUF MTP2 adapter close failed", failures)

    def _open_batch_requests(self, request_ids: tuple[int, ...]) -> None:
        rows = [self.owner._row(request_id) for request_id in request_ids]
        targets = [row.lease.session for row in rows]
        if any(not self._target_profile_supported(target) for target in targets):
            raise RuntimeError("GGUF MTP2 target execution profile is unsupported")
        for target in targets:
            self._bind_target_profile_metadata(target)
        max_positions = min(
            int(target.target_layout.max_sequence_length) for target in targets
        )
        provider_capacity = max(
            len(request_ids),
            self._max_physical_requests(),
        )
        provider, pool_key, _reused = self.generator._acquire_dense_mtp_draft_provider(
            targets[0],
            max_positions=max_positions,
            pool_enabled=self.owner._shared_runner is not None,
            max_requests=provider_capacity,
        )
        group_key = tuple(sorted(request_ids))
        group = _MTP2ProviderGroup(
            key=group_key,
            provider=provider,
            provider_pool_key=pool_key,
            request_ids=set(request_ids),
        )
        self._provider_groups[group_key] = group
        root_buffers: dict[int, DeviceBuffer] = {}
        try:
            for request_id in request_ids:
                provider.reset_request(request_id)
            root_buffers = self._catch_up_provider_batch(
                provider,
                request_ids,
                rows,
                targets,
            )
            for request_id, target in zip(request_ids, targets, strict=True):
                target._last_target_hidden_ptr = int(root_buffers[request_id].ptr)
                target._last_target_hidden_normalized = True
                self._states[request_id] = _MTP2RequestState(
                    request_id=request_id,
                    provider=provider,
                    provider_pool_key=pool_key,
                    provider_group_key=group_key,
                    verifier=None,
                    root_hidden_buffer=root_buffers[request_id],
                )
        except BaseException as error:
            for request_id, buffer in root_buffers.items():
                target = targets[request_ids.index(request_id)]
                try:
                    free(buffer, runtime=target.runtime)
                except BaseException as cleanup_error:
                    error.add_note(f"provider batch buffer rollback failed: {cleanup_error!r}")
            for request_id in request_ids:
                self._states.pop(request_id, None)
                try:
                    provider.release_request(request_id)
                except BaseException as cleanup_error:
                    error.add_note(f"provider batch request rollback failed: {cleanup_error!r}")
            self._provider_groups.pop(group_key, None)
            try:
                self.generator._release_mtp_draft_runner(pool_key, provider)
            except BaseException as cleanup_error:
                error.add_note(f"provider batch pool rollback failed: {cleanup_error!r}")
            raise

    def _attach_request_to_group(
        self,
        request_id: int,
        group: _MTP2ProviderGroup,
    ) -> _MTP2RequestState:
        row = self.owner._row(request_id)
        target = row.lease.session
        if not self._target_profile_supported(target):
            raise RuntimeError("GGUF MTP2 target execution profile is unsupported")
        self._bind_target_profile_metadata(target)
        try:
            group.provider.reset_request(request_id)
            root_hidden = self._catch_up_provider(
                group.provider,
                request_id,
                row.prompt_ids,
                self._prompt_hidden_rows[request_id],
                target,
            )
        except BaseException as error:
            try:
                group.provider.release_request(request_id)
            except BaseException as cleanup_error:
                error.add_note(f"provider refill rollback failed: {cleanup_error!r}")
            raise
        target._last_target_hidden_ptr = int(root_hidden.ptr)
        target._last_target_hidden_normalized = True
        group.request_ids.add(request_id)
        return _MTP2RequestState(
            request_id=request_id,
            provider=group.provider,
            provider_pool_key=group.provider_pool_key,
            provider_group_key=group.key,
            verifier=None,
            root_hidden_buffer=root_hidden,
        )

    def _catch_up_provider_batch(
        self,
        provider: Any,
        request_ids: tuple[int, ...],
        rows: Sequence[Any],
        targets: Sequence[Any],
    ) -> dict[int, DeviceBuffer]:
        prompt_lengths = tuple(len(row.prompt_ids) for row in rows)
        boundaries = tuple(
            self._prefix_checkpoint_boundary(length) for length in prompt_lengths
        )
        _trace_prefix_checkpoint(
            f"walk batch rows={len(rows)} lengths={prompt_lengths} "
            f"boundaries={boundaries}"
        )
        hidden_size = int(provider.executor.hidden_size)
        count = len(rows)
        hidden_batch = malloc(
            count * hidden_size * DType.BF16.itemsize,
            runtime=targets[0].runtime,
        )
        root_buffers: dict[int, DeviceBuffer] = {}
        try:
            zero = np.zeros((hidden_size,), dtype=np.uint16)
            for position in range(max(prompt_lengths)):
                active = tuple(
                    index
                    for index, prompt_length in enumerate(prompt_lengths)
                    if position < prompt_length
                )
                hidden_rows = []
                for index in active:
                    request_id = request_ids[index]
                    prompt_hidden = self._prompt_hidden_rows[request_id]
                    hidden_rows.append(
                        zero
                        if position == 0
                        else np.ascontiguousarray(
                            float_array_to_bf16_bits(prompt_hidden[position - 1]),
                            dtype=np.uint16,
                        )
                    )
                hidden_bits = np.ascontiguousarray(np.stack(hidden_rows), dtype=np.uint16)
                copy_host_array_to_device(
                    hidden_batch,
                    hidden_bits,
                    hidden_bits.nbytes,
                    runtime=targets[0].runtime,
                )
                active_ids = tuple(request_ids[index] for index in active)
                active_tokens = tuple(
                    int(rows[index].prompt_ids[position]) for index in active
                )
                hidden = Tensor.from_handle(
                    hidden_batch.ptr,
                    (len(active), hidden_size),
                    DType.BF16,
                    Device("hip", 0),
                )
                if len(active) == 1:
                    provider.executor.run_step(
                        active_ids[0],
                        active_tokens[0],
                        position,
                        Tensor.from_handle(
                            hidden.ptr,
                            (1, hidden_size),
                            DType.BF16,
                            Device("hip", 0),
                        ),
                        return_logits=False,
                    )
                else:
                    # Prompt catch-up consumes provider state only. Scoring a
                    # full LM head here performs one unnecessary vocabulary
                    # projection and D2H readback per prompt position.
                    provider.executor.advance_state_batch_only(
                        active_ids,
                        active_tokens,
                        (position,) * len(active),
                        hidden,
                    )
                for offset, index in enumerate(active):
                    boundary = boundaries[index]
                    if not boundary or position + 1 != boundary:
                        continue
                    # The rows are packed into the batch buffer in active order,
                    # not at their own index, so the slice is the row's offset
                    # within this iteration's active set.
                    request_id = request_ids[index]
                    self._capture_prefix_checkpoint(
                        provider,
                        request_id,
                        tuple(rows[index].prompt_ids),
                        self._prompt_hidden_rows[request_id],
                        boundary,
                        DeviceBuffer(
                            hidden_batch.ptr
                            + offset * hidden_size * DType.BF16.itemsize,
                            hidden_size * DType.BF16.itemsize,
                        ),
                        targets[index],
                    )
            for request_id, row, target in zip(request_ids, rows, targets, strict=True):
                bits = np.ascontiguousarray(
                    float_array_to_bf16_bits(
                        self._prompt_hidden_rows[request_id][-1]
                    ),
                    dtype=np.uint16,
                )
                buffer = malloc(bits.nbytes, runtime=target.runtime)
                copy_host_array_to_device(
                    buffer,
                    bits,
                    bits.nbytes,
                    runtime=target.runtime,
                )
                root_buffers[request_id] = buffer
            return root_buffers
        except Exception:
            for request_id, buffer in root_buffers.items():
                target = targets[request_ids.index(request_id)]
                free(buffer, runtime=target.runtime)
            raise
        finally:
            free(hidden_batch, runtime=targets[0].runtime)

    def _open_request(self, request_id: int) -> _MTP2RequestState:
        rid = int(request_id)
        row = self.owner._row(rid)
        if row.lease is None:
            raise RuntimeError("GGUF MTP2 request has no target session")
        target = row.lease.session
        if not self._target_profile_supported(target):
            raise RuntimeError("GGUF MTP2 target execution profile is unsupported")
        self._bind_target_profile_metadata(target)
        max_positions = int(target.target_layout.max_sequence_length)
        provider, pool_key, _reused = self.generator._acquire_dense_mtp_draft_provider(
            target,
            max_positions=max_positions,
            pool_enabled=self.owner._shared_runner is not None,
            max_requests=1,
        )
        group_key = (rid,)
        group = _MTP2ProviderGroup(
            key=group_key,
            provider=provider,
            provider_pool_key=pool_key,
            request_ids={rid},
        )
        self._provider_groups[group_key] = group
        verifier = None
        root_hidden_buffer = None
        try:
            provider.reset_request(rid)
            root_hidden_buffer = self._catch_up_provider(
                provider,
                rid,
                row.prompt_ids,
                self._prompt_hidden_rows[rid],
                target,
            )
            target._last_target_hidden_ptr = int(root_hidden_buffer.ptr)
            target._last_target_hidden_normalized = True
            verifier = Qwen35GGUFTransactionalVerifier(
                target,
                max_candidate_budget=self.candidate_budget,
                quant=self.quant,
                target_verify_mode=_target_verify_mode_for_context(
                    self.target_verify_mode,
                    backend=self.generator.backend,
                    target=target,
                    end_position=len(row.prompt_ids) + self.candidate_budget + 1,
                ),
                capture_prefill_gdn=True,
            )
            return _MTP2RequestState(
                request_id=rid,
                provider=provider,
                provider_pool_key=pool_key,
                provider_group_key=group_key,
                verifier=verifier,
                root_hidden_buffer=root_hidden_buffer,
            )
        except Exception:
            if verifier is not None:
                verifier.close()
            if root_hidden_buffer is not None:
                free(root_hidden_buffer, runtime=target.runtime)
            provider.release_request(rid)
            self._provider_groups.pop(group_key, None)
            self.generator._release_mtp_draft_runner(pool_key, provider)
            raise

    def _catch_up_provider(
        self,
        provider: Any,
        request_id: int,
        prompt_ids: Sequence[int],
        hidden_rows: np.ndarray,
        target: Any,
    ) -> DeviceBuffer:
        rows = np.ascontiguousarray(hidden_rows, dtype=np.float32)
        hidden_size = int(provider.executor.hidden_size)
        if rows.shape != (len(tuple(prompt_ids)), hidden_size):
            raise ValueError("GGUF MTP2 prompt hidden rows do not align")
        boundary = self._prefix_checkpoint_boundary(len(tuple(prompt_ids)))
        _trace_prefix_checkpoint(
            f"walk single request={request_id} length={len(tuple(prompt_ids))} "
            f"boundary={boundary}"
        )
        hidden_buffer = malloc(hidden_size * DType.BF16.itemsize, runtime=target.runtime)
        try:
            zero_bits = np.zeros((hidden_size,), dtype=np.uint16)
            for position, token in enumerate(prompt_ids):
                hidden_bits = (
                    zero_bits
                    if position == 0
                    else np.ascontiguousarray(
                        float_array_to_bf16_bits(rows[position - 1]),
                        dtype=np.uint16,
                    )
                )
                copy_host_array_to_device(
                    DeviceBuffer(hidden_buffer.ptr, hidden_bits.nbytes),
                    hidden_bits,
                    hidden_bits.nbytes,
                    runtime=target.runtime,
                )
                provider.executor.run_step(
                    int(request_id),
                    int(token),
                    int(position),
                    Tensor.from_handle(
                        hidden_buffer.ptr,
                        (1, hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                    return_logits=False,
                )
                if boundary and position + 1 == boundary:
                    # The cursor is at the boundary now, so this is the one
                    # iteration that can snapshot it.
                    self._capture_prefix_checkpoint(
                        provider,
                        request_id,
                        prompt_ids,
                        rows,
                        boundary,
                        hidden_buffer,
                        target,
                    )
            final_hidden_bits = np.ascontiguousarray(
                float_array_to_bf16_bits(rows[-1]),
                dtype=np.uint16,
            )
            copy_host_array_to_device(
                DeviceBuffer(hidden_buffer.ptr, final_hidden_bits.nbytes),
                final_hidden_bits,
                final_hidden_bits.nbytes,
                runtime=target.runtime,
            )
            return hidden_buffer
        except Exception:
            free(hidden_buffer, runtime=target.runtime)
            raise

    def _prefix_checkpoint_boundary(self, prompt_length: int) -> int:
        """Return the block-aligned prefix length to checkpoint, or 0 for none.

        The prefix cache only matches whole blocks, so a checkpoint taken at the
        prompt's end would never be looked up: the reusable prefix stops at the
        last full block. The block size belongs to the runner (it is the radix
        cache's), so this returns 0 -- capture disabled -- until the runner
        publishes it, which keeps the default behavior unchanged.
        """

        block = int(getattr(self, "prefix_checkpoint_block_size", 0) or 0)
        if block <= 0:
            return 0
        return (int(prompt_length) // block) * block

    def _prefix_checkpoint_store(self, provider: Any) -> PrefixCheckpointStore | None:
        """Return the capture store, or None when capture is not configured.

        Built on first use because the release callback belongs to the
        provider's executor, which owns the buffers the store holds. A
        provider whose executor cannot release a checkpoint does not get a
        store at all rather than one that would leak.
        """

        capacity = getattr(self, "prefix_checkpoint_capacity", 0)
        if capacity is not None:
            capacity = int(capacity)
        if capacity is not None and capacity <= 0:
            return None
        store = getattr(self, "_prefix_checkpoint_store_instance", None)
        if store is not None:
            return store
        release = getattr(provider.executor, "release_prefix_state", None)
        if not callable(release):
            return None
        store = PrefixCheckpointStore(capacity=capacity, release=release)
        self._prefix_checkpoint_store_instance = store
        return store

    def _capture_prefix_checkpoint(
        self,
        provider: Any,
        request_id: int,
        prompt_ids: Sequence[int],
        rows: np.ndarray | None,
        boundary: int,
        hidden_buffer: DeviceBuffer,
        target: Any,
    ) -> None:
        """Store provider state at a block-aligned prefix boundary.

        Two routes reach this with the provider cursor at the boundary. The
        catch-up walk passes ``rows`` and the row that produces the token *after*
        the prefix is ``rows[boundary - 1]``, which is staged into
        ``hidden_buffer`` here. The streaming prompt sink passes ``rows=None``
        and a ``hidden_buffer`` that already points at the chunk's boundary row
        in device memory, because that row is what the sink would feed next. The
        snapshot takes its own copy in both cases.

        A capture that cannot be taken is skipped, never raised: the checkpoint
        is an optimization, and a request must not fail because its prefix could
        not be cached. A later turn then simply misses and decodes
        autoregressively, which is today's behavior for every prefix hit.
        """

        store = self._prefix_checkpoint_store(provider)
        if store is None:
            _trace_prefix_checkpoint(
                f"skipped prefix={boundary}: capture disabled or unreleasable"
            )
            return
        key_provider = getattr(self, "prefix_checkpoint_key", None)
        if not callable(key_provider):
            _trace_prefix_checkpoint(f"skipped prefix={boundary}: no key provider")
            return
        try:
            block_ids = key_provider(int(request_id), int(boundary))
        except Exception:
            _trace_prefix_checkpoint(f"skipped prefix={boundary}: key provider raised")
            return
        if not block_ids:
            _trace_prefix_checkpoint(f"skipped prefix={boundary}: no block ids")
            return
        hidden_size = int(provider.executor.hidden_size)
        if rows is not None:
            boundary_bits = np.ascontiguousarray(
                float_array_to_bf16_bits(rows[boundary - 1]),
                dtype=np.uint16,
            )
            copy_host_array_to_device(
                DeviceBuffer(hidden_buffer.ptr, boundary_bits.nbytes),
                boundary_bits,
                boundary_bits.nbytes,
                runtime=target.runtime,
            )
        snapshot = getattr(provider.executor, "snapshot_prefix_state", None)
        if not callable(snapshot):
            _trace_prefix_checkpoint(
                f"skipped prefix={boundary}: executor cannot snapshot"
            )
            return
        try:
            checkpoint = snapshot(
                int(request_id),
                prefix_len=int(boundary),
                boundary_hidden=DeviceBuffer(
                    hidden_buffer.ptr, hidden_size * DType.BF16.itemsize
                ),
            )
        except Exception as exc:
            # Silent to the request, visible to an operator: a swallowed capture
            # failure is otherwise indistinguishable from capture being off.
            _trace_prefix_checkpoint(
                f"capture failed at prefix={boundary}: {type(exc).__name__}:{exc}"
            )
            return
        store.put(tuple(prompt_ids[:boundary]), tuple(block_ids), checkpoint)
        # A provider capture can add device residency after the target boundary
        # was retained. Re-evaluate the shared owner budget on this transition.
        trim = getattr(getattr(self, "owner", None), "_trim_prefix_snapshots", None)
        if callable(trim):
            trim()
        _trace_prefix_checkpoint(
            f"captured prefix={boundary} blocks={len(tuple(block_ids))} "
            f"held={len(store)}"
        )

    def _drop_request(self, request_id: int, *, disable: bool) -> None:
        rid = int(request_id)
        self._streaming_refused_requests.discard(rid)
        self._sampling_mode_by_request.pop(rid, None)
        self.drop_c1_shadow_lifecycle(rid, reason="request_drop")
        state = self._states.get(rid)
        if state is not None:
            # Every obligation below is retryable and runs while the state is
            # still registered. Popping first would destroy the only handle to
            # a pending restore, a live device backup, and the owners this
            # request has not released yet, turning a transient failure into a
            # leaked or corrupted request.
            try:
                state.pending_sampling_accept = None
                if state.state_journal is not None:
                    self._rollback_state_journal(state)
                else:
                    # A packed request may still hold an un-restored provider
                    # backup. Restore it before releasing; a failed restore
                    # keeps the state and backup reachable for a retry.
                    self._restore_provider_checkpoint(state)
                self._release_provider_checkpoint(state)
                self._release_request_owners(rid, state)
            except BaseException:
                # The request keeps whatever it has not released yet. It must not
                # be planned again while that work is outstanding, and the
                # failure must reach the caller instead of being reported to
                # nobody.
                self._disabled_requests.add(rid)
                raise
            self._states.pop(rid, None)
        if disable:
            self._disabled_requests.add(rid)

    def _release_request_owners(self, rid: int, state: _MTP2RequestState) -> None:
        """Close this request's remaining owners, each phase at most once.

        ``_drop_request`` retains the state until this returns, so a failure
        leaves every phase it had not reached reachable, and the phases already
        completed are recorded so a repeat drop never closes a verifier or frees
        a root buffer twice. The provider group is released last and only after
        its shared draft runner is gone, so a failed runner release leaves the
        group registered for a retry instead of stranding the runner.
        """

        released = state.released_phases
        if "verifier" not in released:
            if state.verifier is not None:
                state.verifier.close()
            released.add("verifier")
        if "hidden" not in released:
            # The row is resolved here rather than up front so a retry that only
            # owes the provider or group release never touches it.
            target = self.owner._row(rid).lease.session
            if int(getattr(target, "_last_target_hidden_ptr", 0)) == int(
                state.root_hidden_buffer.ptr
            ):
                target._last_target_hidden_ptr = 0
            free(state.root_hidden_buffer, runtime=target.runtime)
            released.add("hidden")
        if "provider" not in released:
            state.provider.release_request(rid)
            released.add("provider")
        if "group" not in released:
            group = self._provider_groups.get(state.provider_group_key)
            if group is not None:
                group.request_ids.discard(rid)
                if not group.request_ids:
                    self.generator._release_mtp_draft_runner(
                        group.provider_pool_key,
                        group.provider,
                    )
                    self._provider_groups.pop(group.key, None)
            released.add("group")


__all__ = [
    "C1ShadowOwnershipError",
    "C1ShadowSessionLifecycle",
    "Qwen35GGUFMTP2Adapter",
]
