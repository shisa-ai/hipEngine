"""Native execution and DraftModel provider for a GGUF trailing NextN block."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
import hashlib
import os
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.tensor import Tensor
from hipengine.kernels.backends import backend_package_capability, resolve_backend
from hipengine.kernels.hip_gfx1100.convert import bf16_copy_strided_rows
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
    gguf_rmsnorm_bf16_f32_weight,
)
from hipengine.kernels.hip_gfx1100.linear.lm_head import argmax_f32_rows_i32
from hipengine.kernels.hip_gfx1100.quant.gguf_q3_k_gemv import register_gguf_q3_k_gemv_kernels
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_pack8_gemv import (
    build_gguf_q6_k_pack8_gemv,
    gguf_q6_k_pack8_top1_stage2_gather_mapped_f32,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
    build_gguf_q6_k_t16_gemv,
)
from hipengine.kernels.hip_gfx1100.runtime import (
    advance_decode_position_i64,
    build_runtime_state,
    copy_i32_to_i64,
    set_decode_position_i64,
)
from hipengine.kernels.registry import KernelKey, MissingKernelError, is_registered, resolve
from hipengine.kvcache import KVLiveSpans
from hipengine.loading.qwen35_gguf_materialize import Qwen35GGUFDeviceWeight
from hipengine.loading.qwen35_gguf_nextn_materialize import (
    Qwen35GGUFNextNResidentWeights,
    materialize_qwen35_gguf_nextn_weights,
)
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import GGUF_OUTPUT_F32, launch_gguf_linear
from hipengine.runtime import qwen35_gguf_runner as _runner_policy
from hipengine.runtime.qwen35_gguf_runner import (
    Qwen35GGUFFullStackRunner,
    Qwen35GGUFResidentSession,
)
from hipengine.speculative.graph_stage import (
    GRAPH_STAGE_BINDING_MISS,
    SpecGraphBinding,
    SpecGraphStageCache,
    describe_failure,
)
from hipengine.speculative.mtp import (
    MTP_CHAIN_CANDIDATE_BUDGETS,
    MtpDraftRequest,
    MtpProposalContext,
    compile_mtp_chain,
)
from hipengine.speculative.interfaces import DraftBatch


@dataclass(frozen=True, slots=True)
class Qwen35GGUFNextNStepResult:
    """One draft-block output before target verification."""

    request_id: int
    input_token: int
    position: int
    token_id: int
    logit: float
    hidden: Tensor
    logits: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Qwen35GGUFNextNStateAdvance:
    """A draft-state append whose discarded prediction was not scored."""

    request_id: int
    input_token: int
    position: int


@dataclass(slots=True)
class Qwen35GGUFNextNRequestCheckpoint:
    """Request-local provisional provider state before one proposal."""

    request_id: int
    slot: int
    state_pairs: tuple[tuple[DeviceBuffer, DeviceBuffer], ...]
    position: int
    context_length: int
    released: bool = False


@dataclass(slots=True)
class Qwen35GGUFNextNPrefixCheckpoint:
    """Portable provider state at one prefix boundary.

    This is not a rewind inside one request: it outlives the request it came
    from, so a later request whose prompt reuses that prefix can be drafted
    without re-running the target over the prefix. The two are deliberately
    separate types, because the request-local checkpoint is bound to a provider
    request slot and carries no KV.

    ``prefix_len`` is the number of positions the snapshot covers. After a
    restore, the first draft step consumes the token at ``prefix_len`` together
    with ``boundary_hidden`` -- the hidden row the priming walk would have left
    in the root buffer at that boundary -- so the restored provider is
    positioned exactly where the walk would have left it.

    Prefix KV lives in owned host byte arrays. Capture copies device-to-host;
    restore copies host-to-device into the destination request's slot.
    Boundary hidden and recurrent-state backups remain on device.
    """

    prefix_len: int
    hidden_size: int
    # Per layer: this slot's slice of the private full-attention KV, truncated
    # to ``prefix_len`` rows and held as an owned host byte array. The provider's
    # KV is not the target's paged KV, so each checkpoint owns a separate copy.
    key_buffers: tuple[np.ndarray | None, ...]
    value_buffers: tuple[np.ndarray | None, ...]
    # Per layer: the Conv/GDN recurrent state as of ``prefix_len``. Captured
    # through the request-local checkpoint machinery, which already knows how to
    # back those buffers up at a given position. These stay device-resident:
    # they are small, and a restore writes them back into live provider state.
    state_backups: tuple[DeviceBuffer, ...]
    # The boundary hidden row also stays device-resident, because the adapter
    # that consumes a restored checkpoint hands this pointer to a kernel launch.
    boundary_hidden: DeviceBuffer | None
    position: int
    context_length: int
    released: bool = False

    @property
    def device_allocations(self) -> tuple[tuple[int, int], ...]:
        """Owning device pointer/byte pairs; host KV is excluded."""
        if self.released:
            return ()
        return tuple(sorted({
            (int(buffer.ptr), int(buffer.nbytes))
            for buffer in (*self.state_backups, self.boundary_hidden)
            if buffer is not None
        }))

    @property
    def nbytes(self) -> int:
        """Device bytes this checkpoint retains.

        The prefix KV is host memory and is reported by ``host_nbytes`` instead.
        Serving telemetry publishes this value as
        ``cache_provider_device_bytes``, so folding host bytes in here would
        overstate device residency.
        """

        if self.released:
            return 0
        return sum(
            int(buffer.nbytes)
            for buffer in (*self.state_backups, self.boundary_hidden)
            if buffer is not None
        )

    @property
    def host_nbytes(self) -> int:
        """Host bytes held by the prefix KV copies."""

        if self.released:
            return 0
        return sum(
            int(array.nbytes)
            for array in (*self.key_buffers, *self.value_buffers)
            if array is not None
        )


@dataclass(frozen=True, slots=True)
class Qwen35GGUFNextNDeviceProposal:
    """One in-flight cached proposal graph awaiting target-stream retirement.

    The result buffer stores contiguous ``(int32 token, float32 value)`` rows.
    A target graph may wait on ``completion_event`` and consume those rows on
    device; no host code may read the result buffer before that wait retires.
    """

    request_id: int
    root_token: int
    root_position: int
    budget: int
    result_ptr: int
    result_nbytes: int
    completion_event: int
    stream: int
    final_hidden: Tensor
    hidden_rows: Tensor | None = None

    def __post_init__(self) -> None:
        if self.request_id < 0 or self.root_token < 0 or self.root_position < 0:
            raise ValueError("device proposal identity fields must be non-negative")
        if self.budget not in _NEXTN_EXACT_CHAIN_GRAPH_BUDGETS:
            raise ValueError("device proposal budget is outside the exact graph ladder")
        if self.result_ptr <= 0 or self.completion_event <= 0 or self.stream <= 0:
            raise ValueError("device proposal requires live result, event, and stream handles")
        if self.result_nbytes != self.budget * _NEXTN_TOP1_RESULT_NBYTES:
            raise ValueError("device proposal result span must cover every top-1 row")
        if self.final_hidden.dtype != DType.BF16 or self.final_hidden.shape[0] != 1:
            raise ValueError("device proposal final hidden row must be rank-2 BF16")
        if self.hidden_rows is not None and (
            self.hidden_rows.dtype != DType.BF16
            or self.hidden_rows.shape
            != (self.budget, self.final_hidden.shape[1])
            or self.hidden_rows.device != self.final_hidden.device
        ):
            raise ValueError(
                "device proposal hidden rows must be BF16 [budget, hidden_size]"
            )


@dataclass(frozen=True, slots=True)
class Qwen35GGUFNextNBatchDeviceProposal:
    """Request-major physical proposal rows retained on the device.

    ``token_ids`` contains only active candidate rows, ordered by request and
    then draft depth. ``hidden_rows`` has the same logical ownership and stays
    device-resident for provider checkpoint repair after target verification.
    """

    request_ids: tuple[int, ...]
    root_tokens: tuple[int, ...]
    root_positions: tuple[int, ...]
    candidate_counts: tuple[int, ...]
    token_ids: Tensor
    hidden_rows: tuple[tuple[Tensor, ...], ...]

    def __post_init__(self) -> None:
        rows = len(self.request_ids)
        if rows < 1 or len(set(self.request_ids)) != rows:
            raise ValueError("batch device proposal requires unique request rows")
        if any(
            len(values) != rows
            for values in (
                self.root_tokens,
                self.root_positions,
                self.candidate_counts,
                self.hidden_rows,
            )
        ):
            raise ValueError("batch device proposal fields must align")
        if any(
            value < 0
            for value in (*self.request_ids, *self.root_tokens, *self.root_positions)
        ):
            raise ValueError("batch device proposal identity must be non-negative")
        if any(
            count <= 0 or count not in MTP_CHAIN_CANDIDATE_BUDGETS
            for count in self.candidate_counts
        ):
            raise ValueError("batch device proposal candidate count is unsupported")
        candidate_rows = sum(self.candidate_counts)
        if self.token_ids.dtype != DType.INT32 or self.token_ids.shape != (
            candidate_rows,
        ):
            raise ValueError(
                "batch device proposal token_ids must be INT32 [candidate_rows]"
            )
        for count, hidden in zip(
            self.candidate_counts,
            self.hidden_rows,
            strict=True,
        ):
            if len(hidden) != count:
                raise ValueError("batch device proposal hidden rows must match counts")
            if any(
                row.dtype != DType.BF16 or len(row.shape) != 2 or row.shape[0] != 1
                for row in hidden
            ):
                raise ValueError("batch device proposal hidden rows must be BF16 [1,H]")


@dataclass(slots=True)
class _Qwen35GGUFNextNProposalGraph:
    """One exact greedy proposal-chain graph bound to a resident request slot.

    Handle fields are mutable so a partial release can be resumed: each field is
    zeroed after a successful destroy, and :meth:`release` skips zeros. A retry
    therefore never destroys a handle the runtime already accepted.
    """

    slot: int
    budget: int
    stream: int
    graph: int
    graph_exec: int
    completion_event: int
    seed_ready_event: int = 0

    def release(self, runtime: HipRuntime) -> None:
        """Destroy every handle not yet released, in dependency order.

        Each release is attempted even if an earlier one fails. Successfully
        released handles are zeroed so a later retry skips them.
        """

        releases = (
            ("event_destroy", "seed_ready_event"),
            ("event_destroy", "completion_event"),
            ("graph_exec_destroy", "graph_exec"),
            ("graph_destroy", "graph"),
            ("stream_destroy", "stream"),
        )
        errors: list[BaseException] = []
        for name, attribute in releases:
            handle = int(getattr(self, attribute))
            if handle == 0:
                continue
            try:
                getattr(runtime, name)(handle)
            except BaseException as error:  # noqa: BLE001 - release every handle
                error.add_note(f"GGUF NextN proposal graph release: {name}({handle:#x})")
                errors.append(error)
            else:
                setattr(self, attribute, 0)
        if errors:
            raise BaseExceptionGroup("GGUF NextN proposal graph cleanup failed", errors)

    def pending_handles(self) -> tuple[int, ...]:
        """Return every handle this record still owns, in release order."""

        return tuple(
            handle
            for handle in (self.seed_ready_event, self.completion_event, self.graph_exec, self.graph, self.stream)
            if int(handle) != 0
        )


def _collect_device_pointers(prefix: str, value: object, out: dict[str, int]) -> None:
    """Record every device pointer reachable from one scratch or weight view.

    Only a device allocation can change what a captured kernel dereferences, so
    host mirrors, scalars, enums and labels are skipped. ``_FullStackScratch``
    exposes each allocation as a named field plus the ``buffers`` aggregate, and
    the aggregate is walked too so a field added only there is still covered.
    """

    pointer = getattr(value, "ptr", None)
    if isinstance(pointer, int) and not isinstance(pointer, bool):
        out[prefix] = int(pointer)
        return
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            if item is not None:
                _collect_device_pointers(f"{prefix}[{index}]", item, out)
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            if field.name.startswith("_"):
                continue
            name = f"{prefix}.{field.name}" if prefix else field.name
            _collect_device_pointers(name, getattr(value, field.name), out)


# Each chain depth captures an eager-equivalent attention schedule. The binding
# changes at split-count and kernel-policy transitions within resident capacity.
# The exact-chain graph ladder is the draft runtime's implementation-depth
# limit. Extending a budget here grows every capacity-derived buffer
# (``_NEXTN_TOP1_RESULT_CAPACITY`` consumers) coherently; qualified serving
# maxima remain gated separately by the adapter's width-depth policy.
_NEXTN_EXACT_CHAIN_GRAPH_BUDGETS = (1, 2, 3, 4, 5, 6, 7)
# The proposal-graph working set is one graph per (slot, budget) cell, so the
# bound below is the exact working set rather than a heuristic. Eviction exists
# so the cache cannot grow past it if a caller widens either axis without
# retiring the old cell.
_PROPOSAL_GRAPH_CACHE_MAX_ENTRIES = len(_NEXTN_EXACT_CHAIN_GRAPH_BUDGETS)
# The draft batch session never runs chunked prefill: it steps 2-8 hidden rows
# and (MoE) primes prompt K/V through a packed workspace that grows to the
# prompt itself. Its bulk prefill scratch rows still floor that packed
# workspace, so the natural 4,096-row chunk would pin two multi-GiB scratches
# for a one-layer draft (OOM on a 24 GB dense-27B server).
_NEXTN_BATCH_PREFILL_SCRATCH_ROWS = 128
_NEXTN_PROMPT_PRIME_ROWS = 256
_NEXTN_TOP1_RESULT_DTYPE = np.dtype([("token", np.int32), ("value", np.float32)])
_NEXTN_TOP1_RESULT_NBYTES = int(_NEXTN_TOP1_RESULT_DTYPE.itemsize)
_NEXTN_TOP1_RESULT_CAPACITY = max(_NEXTN_EXACT_CHAIN_GRAPH_BUDGETS)


def borrow_qwen35_gguf_nextn_fallback_weights(
    target: Qwen35GGUFResidentSession,
) -> dict[str, Qwen35GGUFDeviceWeight]:
    """Borrow effective target roots without rehydrating a mapped token table."""

    return borrow_qwen35_gguf_nextn_fallback_weights_from_runner(
        target.runner, runtime=target.runtime
    )


def borrow_qwen35_gguf_nextn_fallback_weights_from_runner(
    runner: Qwen35GGUFFullStackRunner | None,
    *,
    runtime: HipRuntime | None,
) -> dict[str, Qwen35GGUFDeviceWeight]:
    """Borrow the target runner's roots before any request session exists."""

    if runner is None or runner.weights is None:
        raise RuntimeError("target GGUF weights are unavailable")
    return {
        "token_embedding": runner.ensure_device_token_embedding(runtime=runtime),
        "lm_head": runner.weights.root("lm_head"),
    }


def _resolve_nextn_executor_backend(
    requested: str | None,
    borrowed_fallback_weights: Mapping[str, Qwen35GGUFDeviceWeight] | None,
) -> str:
    """Resolve one backend shared by the draft block and borrowed target roots."""

    borrowed_backends = {
        str(weight.backend) for weight in (borrowed_fallback_weights or {}).values()
    }
    if len(borrowed_backends) > 1:
        raise ValueError(
            "borrowed NextN fallback weights use multiple backends: "
            f"{sorted(borrowed_backends)}"
        )
    borrowed_backend = next(iter(borrowed_backends), None)
    normalized = "auto" if requested is None else str(requested).strip()
    if normalized == "auto" and borrowed_backend is not None:
        return borrowed_backend
    resolved = resolve_backend(normalized)
    if borrowed_backend is not None and resolved != borrowed_backend:
        raise ValueError(
            f"NextN backend {resolved!r} does not match borrowed fallback backend "
            f"{borrowed_backend!r}"
        )
    return resolved


class Qwen35GGUFNextNStepExecutor(Protocol):
    hidden_size: int

    def run_step(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        return_logits: bool = False,
    ) -> Qwen35GGUFNextNStepResult: ...

    def run_chain(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        candidate_budget: int,
        return_logits: bool = False,
    ) -> tuple[Qwen35GGUFNextNStepResult, ...]: ...

    def advance_state_only(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
    ) -> Qwen35GGUFNextNStateAdvance: ...

    def enqueue_prompt_rows(
        self,
        request_id: int,
        token_ids: tuple[int, ...],
        *,
        position_start: int,
        target_hidden_base_ptr: int,
        hidden_stride_bytes: int,
        stream: int,
    ) -> None: ...

    def finish_prompt_priming(
        self,
        request_id: int,
        *,
        stream: int,
        synchronize: bool,
    ) -> None: ...

    def reset_request(self, request_id: int) -> None: ...

    def close(self) -> None: ...


def _private_slot_buffer(
    buffer: DeviceBuffer,
    *,
    slot: int,
    slot_count: int,
) -> DeviceBuffer:
    row_nbytes, remainder = divmod(int(buffer.nbytes), int(slot_count))
    if remainder or row_nbytes <= 0:
        raise ValueError("NextN private slot buffer is not slot-major")
    return DeviceBuffer(int(buffer.ptr) + int(slot) * row_nbytes, row_nbytes)


def _prefix_kv_host_bytes(source: object) -> np.ndarray:
    """Return a checkpoint's host KV array, refusing any other payload.

    A device buffer here would be read as if it were a host address, so the
    representation is checked rather than trusted.
    """

    if (
        not isinstance(source, np.ndarray)
        or source.dtype != np.uint8
        or source.ndim != 1
        or not source.flags.c_contiguous
    ):
        raise ValueError(
            "GGUF NextN prefix checkpoint KV must be a contiguous host byte array"
        )
    return source


@dataclass(frozen=True)
class _NextNPromptPrimeScratch:
    """Bounded row workspace for batched prompt K/V appends.

    Field names follow the bulk full-attention views that consume it. A K/V
    append reads no query, attention or output buffer, so those are absent.
    """

    tokens: DeviceBuffer
    positions: DeviceBuffer
    embedding: DeviceBuffer
    norm: DeviceBuffer
    fusion: DeviceBuffer
    fused: DeviceBuffer
    full_k: DeviceBuffer
    full_v: DeviceBuffer
    full_key_raw: DeviceBuffer
    full_query: DeviceBuffer
    full_key: DeviceBuffer
    block_table: DeviceBuffer
    cos_table: DeviceBuffer
    sin_table: DeviceBuffer
    blocks: int
    block_size: int
    max_positions: int
    rows: int
    start: int = 0
    positions_tensor: Tensor | None = None
    append_spans: KVLiveSpans | None = None
    prefill_spans: KVLiveSpans | None = None
    key_cache: DeviceBuffer | None = None
    value_cache: DeviceBuffer | None = None
    full_q: None = None
    full_query_raw: None = None
    full_gate: None = None
    full_gated: None = None
    attn_out: None = None
    full_attn_split_batch_rows: int = 0

    @classmethod
    def allocate(
        cls,
        runner: Qwen35GGUFFullStackRunner,
        block_table: Tensor,
        *,
        max_positions: int,
        block_size: int,
        cos_table: DeviceBuffer,
        sin_table: DeviceBuffer,
        runtime: HipRuntime,
    ) -> "_NextNPromptPrimeScratch":
        rows = _NEXTN_PROMPT_PRIME_ROWS
        blocks = int(np.prod(block_table.shape))
        row_pages = np.empty((blocks,), dtype=np.int32)
        copy_device_to_host(
            host_array_ptr(row_pages),
            DeviceBuffer(block_table.ptr, row_pages.nbytes),
            row_pages.nbytes,
            runtime=runtime,
        )
        pages = np.ascontiguousarray(np.tile(row_pages, (rows, 1)))
        hidden = int(runner.hidden_size) * DType.BF16.itemsize
        kv = int(runner.kv_width)
        sizes = {
            "tokens": rows * DType.INT64.itemsize,
            "positions": rows * DType.INT64.itemsize,
            "embedding": rows * hidden,
            "norm": rows * hidden,
            "fusion": 2 * rows * hidden,
            "fused": rows * hidden,
            "full_k": rows * kv * DType.BF16.itemsize,
            "full_v": rows * kv * DType.BF16.itemsize,
            "full_key_raw": rows * kv * DType.FP32.itemsize,
            "full_query": rows * kv * DType.FP32.itemsize,
            "full_key": rows * kv * DType.FP32.itemsize,
            "block_table": pages.nbytes,
        }
        owned: dict[str, DeviceBuffer] = {}
        try:
            for name, nbytes in sizes.items():
                owned[name] = malloc(nbytes, runtime=runtime)
            copy_host_array_to_device(
                owned["block_table"], pages, pages.nbytes, runtime=runtime
            )
        except BaseException:
            for buffer in reversed(tuple(owned.values())):
                free(buffer, runtime=runtime)
            raise
        return cls(
            **owned,
            cos_table=cos_table,
            sin_table=sin_table,
            blocks=blocks,
            block_size=int(block_size),
            max_positions=int(max_positions),
            rows=rows,
        )

    @property
    def buffers(self) -> tuple[DeviceBuffer, ...]:
        return (
            self.tokens,
            self.positions,
            self.embedding,
            self.norm,
            self.fusion,
            self.fused,
            self.full_k,
            self.full_v,
            self.full_key_raw,
            self.full_query,
            self.full_key,
            self.block_table,
        )

    def for_rows(
        self,
        start: int,
        rows: int,
        *,
        key_cache: DeviceBuffer,
        value_cache: DeviceBuffer,
    ) -> "_NextNPromptPrimeScratch":
        device = Device("hip", 0)
        positions = Tensor.from_handle(
            self.positions.ptr, (rows,), DType.INT64, device
        )
        spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                self.block_table.ptr, (rows, self.blocks), DType.INT32, device
            ),
            live_counts=positions,
            max_live_count=int(start) + int(rows) - 1,
            storage_dtype=DType.BF16,
            row_positions=positions,
            span_role="prefill",
        )
        return replace(
            self,
            rows=int(rows),
            start=int(start),
            positions_tensor=positions,
            append_spans=spans,
            prefill_spans=spans,
            key_cache=key_cache,
            value_cache=value_cache,
        )


class Qwen35GGUFNextNExecutor:
    """Resident native executor for the separate GGUF NextN draft model.

    Target-normalized hidden rows enter through ``target_hidden``.  The executor
    applies NextN embedding/hidden normalization and Q8_0 fusion, runs only the
    mapped trailing full-attention block with its architecture-selected FFN,
    then uses the mapped shared-head
    norm and target output fallback.  It never mutates or extends the AR map.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        max_positions: int,
        max_requests: int = 1,
        runtime: HipRuntime | None = None,
        compiler_version: str | None = None,
        require_cached_build: bool = False,
        borrowed_fallback_weights: Mapping[str, Qwen35GGUFDeviceWeight] | None = None,
        hot_vocab_path: str | Path | None = None,
        backend: str | None = None,
        resident_weights: Qwen35GGUFNextNResidentWeights | None = None,
        target_verifier_production_q4_rowtile: bool | None = None,
        target_fp16_recurrent_state: bool | None = None,
        target_verifier_prefill_gdn_capture: bool | None = None,
        target_router_f32w_coop: bool | None = None,
        target_router_f32w_persistent_counter: bool | None = None,
        target_q8_t16_rowtile_all: bool | None = None,
        target_verify_f32_residual: bool | None = None,
        target_verify_f32_post_norm: bool | None = None,
        target_q4_t16_dual_silu_r28: bool | None = None,
    ) -> None:
        if max_positions <= 0:
            raise ValueError("max_positions must be positive")
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        self.model = Path(model)
        self.backend = (
            str(resident_weights.backend)
            if resident_weights is not None
            else _resolve_nextn_executor_backend(backend, borrowed_fallback_weights)
        )
        self.runtime = runtime or get_hip_runtime()
        self.compiler_version = compiler_version
        self.require_cached_build = bool(require_cached_build)
        self.max_requests = int(max_requests)
        self.closed = False
        self.target_verifier_production_q4_rowtile = (
            target_verifier_production_q4_rowtile
        )
        self.target_fp16_recurrent_state = target_fp16_recurrent_state
        self.target_verifier_prefill_gdn_capture = (
            target_verifier_prefill_gdn_capture
        )
        self.target_router_f32w_coop = target_router_f32w_coop
        self.target_router_f32w_persistent_counter = (
            target_router_f32w_persistent_counter
        )
        self.target_q8_t16_rowtile_all = target_q8_t16_rowtile_all
        self.target_verify_f32_residual = target_verify_f32_residual
        self.target_verify_f32_post_norm = target_verify_f32_post_norm
        self.target_q4_t16_dual_silu_r28 = target_q4_t16_dual_silu_r28
        register_gguf_q3_k_gemv_kernels()
        # Borrowed weights stay owned by the caller (the generator shares one
        # draft block across every provider shape); only self-materialized
        # weights are freed in ``close``.
        self._owns_weights = resident_weights is None
        self.weights: Qwen35GGUFNextNResidentWeights | None = (
            resident_weights
            if resident_weights is not None
            else materialize_qwen35_gguf_nextn_weights(
                self.model,
                borrowed_fallback_weights=borrowed_fallback_weights,
                hot_vocab_path=hot_vocab_path,
                runtime=self.runtime,
                backend=self.backend,
            )
        )
        adapted = self.weights.as_full_stack_weights()
        self.runner = Qwen35GGUFFullStackRunner(
            self.model,
            runtime=self.runtime,
            compiler_version=self.compiler_version,
            require_cached_build=self.require_cached_build,
            backend=self.backend,
            resident_weights=adapted,
            owns_resident_weights=False,
            target_fp16_recurrent_state=target_fp16_recurrent_state,
            target_verifier_prefill_gdn_capture=target_verifier_prefill_gdn_capture,
            target_router_f32w_coop=target_router_f32w_coop,
            target_router_f32w_persistent_counter=(
                target_router_f32w_persistent_counter
            ),
            target_q8_t16_rowtile_all=target_q8_t16_rowtile_all,
            target_verify_f32_residual=target_verify_f32_residual,
            target_verify_f32_post_norm=target_verify_f32_post_norm,
            target_q4_t16_dual_silu_r28=target_q4_t16_dual_silu_r28,
        )
        self.hidden_size = int(self.runner.hidden_size)
        self.vocab_size = int(self.runner.vocab_size)
        self._batch_session = Qwen35GGUFResidentSession(
            self.model,
            runtime=self.runtime,
            compiler_version=self.compiler_version,
            require_cached_build=self.require_cached_build,
            backend=self.backend,
            shared_runner=self.runner,
            max_sequence_length=int(max_positions),
            max_batch_size=self.max_requests,
            use_wmma_prefill=True,
            use_gemv_decode=True,
            prefill_chunk_size=_NEXTN_BATCH_PREFILL_SCRATCH_ROWS,
            target_verifier_production_q4_rowtile=(
                target_verifier_production_q4_rowtile
            ),
            target_fp16_recurrent_state=target_fp16_recurrent_state,
            target_verifier_prefill_gdn_capture=target_verifier_prefill_gdn_capture,
            target_router_f32w_coop=target_router_f32w_coop,
            target_router_f32w_persistent_counter=(
                target_router_f32w_persistent_counter
            ),
            target_q8_t16_rowtile_all=target_q8_t16_rowtile_all,
            target_verify_f32_residual=target_verify_f32_residual,
            target_verify_f32_post_norm=target_verify_f32_post_norm,
            target_q4_t16_dual_silu_r28=target_q4_t16_dual_silu_r28,
        )
        self.scratch = self._batch_session._target_scratch_owner
        if self.scratch is None:
            raise RuntimeError("GGUF NextN batch scratch is unavailable")
        self._batch_sessions = (
            self._batch_session,
            *tuple(
                self._batch_session.resident_slot_view(index)
                for index in range(1, self.max_requests)
            ),
        )
        self.scratch.zero_states(self.runtime)
        root_state_buffers = (
            *self.scratch.layer_conv_states,
            *self.scratch.layer_recurrent_states,
        )
        self._provider_root_state_snapshots = tuple(
            None
            if state is None
            else malloc(int(state.nbytes), runtime=self.runtime)
            for state in root_state_buffers
        )
        self._provider_root_state_metadata: dict[int, tuple[int, int, int]] = {}
        self._request_slots: dict[int, int] = {}
        # Pageable host token arrays backing nonblocking prompt-prime H2D
        # copies stay alive until the target prefill's completion boundary.
        self._prompt_priming_staging: dict[int, list[np.ndarray]] = {}
        self._bulk_prompt_prime = bool(
            self.max_requests > 1 and self.weights.config.is_moe
        )
        self._prompt_prime_rows: dict[int, dict[int, int]] = {}
        self._prompt_prime_capacity = int(max_positions)
        self._prompt_prime_workspace: _NextNPromptPrimeScratch | None = None
        self._token_host = np.zeros((self.max_requests,), dtype=np.int64)
        self._logits_host = np.empty((self.max_requests, self.vocab_size), dtype=np.float32)
        hidden_bytes = self.max_requests * self.hidden_size * DType.BF16.itemsize
        self._token_buf = malloc(self._token_host.nbytes, runtime=self.runtime)
        self._embedding_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._enorm_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._hnorm_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._batch_input_hidden = malloc(hidden_bytes, runtime=self.runtime)
        if self._bulk_prompt_prime:
            prompt_rows_bytes = (
                self._prompt_prime_capacity
                * self.hidden_size
                * DType.BF16.itemsize
            )
            self._prompt_prime_tokens = malloc(
                self._prompt_prime_capacity * DType.INT64.itemsize,
                runtime=self.runtime,
            )
            self._prompt_prime_hidden = malloc(
                self.max_requests * prompt_rows_bytes,
                runtime=self.runtime,
            )
            self._prompt_prime_embedding = malloc(prompt_rows_bytes, runtime=self.runtime)
            self._prompt_prime_enorm = malloc(prompt_rows_bytes, runtime=self.runtime)
            self._prompt_prime_hnorm = malloc(prompt_rows_bytes, runtime=self.runtime)
            self._prompt_prime_fusion = malloc(2 * prompt_rows_bytes, runtime=self.runtime)
            self._prompt_prime_fused = malloc(prompt_rows_bytes, runtime=self.runtime)
        else:
            self._prompt_prime_tokens = None
            self._prompt_prime_hidden = None
            self._prompt_prime_embedding = None
            self._prompt_prime_enorm = None
            self._prompt_prime_hnorm = None
            self._prompt_prime_fusion = None
            self._prompt_prime_fused = None
        self._batch_candidate_tokens_i32 = malloc(
            self.max_requests
            * _NEXTN_TOP1_RESULT_CAPACITY
            * DType.INT32.itemsize,
            runtime=self.runtime,
        )
        self._fusion_buf = malloc(2 * hidden_bytes, runtime=self.runtime)
        self._fused_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._layer_out_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._final_hidden_buf = malloc(hidden_bytes, runtime=self.runtime)
        self._proposal_history_hidden = malloc(
            self.max_requests
            * _NEXTN_TOP1_RESULT_CAPACITY
            * self.hidden_size
            * DType.BF16.itemsize,
            runtime=self.runtime,
        )
        self._logits_buf = malloc(self._logits_host.nbytes, runtime=self.runtime)
        self._lm_head_top1_kernel = None
        self._lm_head_top1_weight: Qwen35GGUFDeviceWeight | None = None
        self._lm_head_top1_block_values: DeviceBuffer | None = None
        self._lm_head_top1_block_indices: DeviceBuffer | None = None
        self._lm_head_top1_result: DeviceBuffer | None = None
        self._lm_head_top1_libraries: Mapping[str, object] | None = None
        self._lm_head_top1_token_map_ptr: int | None = None
        self._lm_head_top1_vocab_size = self.vocab_size
        self._lm_head_top1_mapped = False
        self.last_lm_head_path = "unobserved"
        self._prepare_exact_lm_head_top1()
        self._proposal_graphs = SpecGraphStageCache(
            max_entries=_PROPOSAL_GRAPH_CACHE_MAX_ENTRIES * int(self.max_requests)
        )
        # Handles from a failed capture whose release the runtime refused. They
        # are retried by ``close`` and reported by ``proposal_graph_cleanup``.
        self._proposal_graph_partials: list[_Qwen35GGUFNextNProposalGraph] = []
        self._proposal_graph_runtime_library: object | None = None
        self._proposal_graph_captures = 0
        self._proposal_graph_replays = 0
        self._proposal_graph_last_status = "unobserved"
        self._proposal_graph_last_error: str | None = None
        self._proposal_target_hidden: DeviceBuffer | None = None
        self._proposal_results: DeviceBuffer | None = None
        self._proposal_results_host: np.ndarray | None = None
        self._proposal_tile_maxima: DeviceBuffer | None = None
        if self._lm_head_top1_kernel is not None:
            self._proposal_target_hidden = malloc(hidden_bytes, runtime=self.runtime)
            self._proposal_results = malloc(
                self.max_requests * _NEXTN_TOP1_RESULT_CAPACITY * _NEXTN_TOP1_RESULT_NBYTES,
                runtime=self.runtime,
            )
            self._proposal_results_host = np.empty(
                (self.max_requests, _NEXTN_TOP1_RESULT_CAPACITY),
                dtype=_NEXTN_TOP1_RESULT_DTYPE,
            )
            # One row of per-tile maxima per draft: enough to estimate a draft's
            # probability without reading its whole vocabulary row.
            self._proposal_tile_maxima = malloc(
                self.max_requests * _NEXTN_TOP1_RESULT_CAPACITY * self._lm_head_top1_block_values.nbytes,
                runtime=self.runtime,
            )
            self._proposal_graph_last_status = "ready"
        else:
            self._proposal_graph_last_status = "ineligible"
        self._buffers = tuple(
            buffer
            for buffer in (
                self._token_buf,
                self._embedding_buf,
                self._enorm_buf,
                self._hnorm_buf,
                self._batch_input_hidden,
                self._prompt_prime_tokens,
                self._prompt_prime_hidden,
                self._prompt_prime_embedding,
                self._prompt_prime_enorm,
                self._prompt_prime_hnorm,
                self._prompt_prime_fusion,
                self._prompt_prime_fused,
                self._batch_candidate_tokens_i32,
                self._fusion_buf,
                self._fused_buf,
                self._layer_out_buf,
                self._final_hidden_buf,
                self._proposal_history_hidden,
                self._logits_buf,
                self._lm_head_top1_block_values,
                self._lm_head_top1_block_indices,
                self._lm_head_top1_result,
                self._proposal_target_hidden,
                self._proposal_results,
                self._proposal_tile_maxima,
                *self._provider_root_state_snapshots,
            )
            if buffer is not None
        )

    def _prepare_exact_lm_head_top1(self) -> None:
        """Bind full or selected-vocabulary top-1 scoring with strict fallback."""

        if self.weights is None or self.hidden_size % 256 != 0 or self.vocab_size % 8 != 0:
            return
        full_weight = self.weights.fallback("lm_head")
        hot_vocab = getattr(self.weights, "hot_vocab", None)
        candidates: list[tuple[object, int, str, int | None]] = []
        if hot_vocab is not None and int(hot_vocab.size) % 16 == 0:
            candidates.append(
                (
                    hot_vocab.lm_head,
                    int(hot_vocab.size),
                    "proposal_top1_mapped_bf16",
                    int(hot_vocab.token_ids.tensor.ptr),
                )
            )
        candidates.append(
            (full_weight, self.vocab_size, "proposal_top1_exact_bf16", None)
        )
        selected: tuple[object, int, str, int | None, object] | None = None
        for weight, score_vocab, variant, token_map_ptr in candidates:
            key = KernelKey(
                self.weights.backend,
                "linear+argmax",
                weight.spec.quant_key,
                variant,
            )
            if not is_registered(key):
                continue
            try:
                kernel = resolve(
                    backend=key.backend,
                    layer=key.layer,
                    quant=key.quant,
                    variant=key.variant,
                )
            except MissingKernelError:
                continue
            selected = (weight, score_vocab, variant, token_map_ptr, kernel)
            break
        if selected is None:
            return
        weight, score_vocab, variant, token_map_ptr, kernel = selected
        libraries = {
            "q6_pack8": build_gguf_q6_k_pack8_gemv(
                load=True,
                compiler_version=self.compiler_version,
                require_cached=self.require_cached_build,
            ),
            "q6_t16": build_gguf_q6_k_t16_gemv(
                load=True,
                compiler_version=self.compiler_version,
                require_cached=self.require_cached_build,
            ),
        }
        block_nbytes = (score_vocab // 8) * DType.FP32.itemsize
        self._lm_head_top1_block_values = malloc(block_nbytes, runtime=self.runtime)
        # Kernels with wider tiles fill only a prefix; the rest must never count.
        unused = np.full((block_nbytes // DType.FP32.itemsize,), -np.inf, dtype=np.float32)
        copy_host_array_to_device(self._lm_head_top1_block_values, unused, runtime=self.runtime)
        self._lm_head_top1_block_indices = malloc(block_nbytes, runtime=self.runtime)
        self._lm_head_top1_result = malloc(DType.INT32.itemsize + DType.FP32.itemsize, runtime=self.runtime)
        self._lm_head_top1_kernel = kernel
        self._lm_head_top1_weight = weight
        self._lm_head_top1_libraries = libraries
        self._lm_head_top1_token_map_ptr = token_map_ptr
        self._lm_head_top1_vocab_size = score_vocab
        self._lm_head_top1_mapped = variant == "proposal_top1_mapped_bf16"

    def _enqueue_exact_lm_head_top1(
        self,
        hidden_ptr: int,
        token_out_ptr: int,
        value_out_ptr: int,
        *,
        stream: int = 0,
    ) -> bool:
        """Enqueue exact compact scoring into caller-owned device outputs."""

        if (
            self._lm_head_top1_kernel is None
            or self._lm_head_top1_weight is None
            or self._lm_head_top1_block_values is None
            or self._lm_head_top1_block_indices is None
            or self._lm_head_top1_libraries is None
        ):
            return False
        common_args = (
            self._lm_head_top1_weight,
            int(hidden_ptr),
            self._logits_buf.ptr,
            self._lm_head_top1_block_values.ptr,
            self._lm_head_top1_block_indices.ptr,
            int(token_out_ptr),
            int(value_out_ptr),
        )
        if bool(getattr(self, "_lm_head_top1_mapped", False)):
            token_map_ptr = getattr(self, "_lm_head_top1_token_map_ptr", None)
            if token_map_ptr is None:
                return False
            self._lm_head_top1_kernel(
                *common_args,
                int(token_map_ptr),
                1,
                self.hidden_size,
                int(self._lm_head_top1_vocab_size),
                self.vocab_size,
                stream=int(stream),
                libraries=self._lm_head_top1_libraries,
                runtime=self.runtime,
            )
        else:
            self._lm_head_top1_kernel(
                *common_args,
                1,
                self.hidden_size,
                self.vocab_size,
                stream=int(stream),
                libraries=self._lm_head_top1_libraries,
                runtime=self.runtime,
            )
        return True

    def _run_exact_lm_head_top1(
        self,
        hidden_ptr: int,
        *,
        stream: int = 0,
    ) -> tuple[int, float] | None:
        """Return the exact token/value pair without materializing vocab logits."""

        if self._lm_head_top1_result is None:
            return None
        result_ptr = int(self._lm_head_top1_result.ptr)
        if not self._enqueue_exact_lm_head_top1(
            hidden_ptr,
            result_ptr,
            result_ptr + DType.INT32.itemsize,
            stream=stream,
        ):
            return None
        self.runtime.device_synchronize()
        result_host = np.empty((1,), dtype=_NEXTN_TOP1_RESULT_DTYPE)
        copy_device_to_host(
            host_array_ptr(result_host),
            self._lm_head_top1_result,
            self._lm_head_top1_result.nbytes,
            runtime=self.runtime,
        )
        return int(result_host["token"][0]), float(result_host["value"][0])

    def _sample_lm_head(
        self,
        hidden_ptr: int,
        *,
        return_logits: bool,
        stream: int = 0,
    ) -> tuple[int, float, np.ndarray | None]:
        if not return_logits:
            compact = self._run_exact_lm_head_top1(hidden_ptr, stream=stream)
            if compact is not None:
                self.last_lm_head_path = (
                    "selected_q6_top1"
                    if bool(getattr(self, "_lm_head_top1_mapped", False))
                    else "exact_q6_top1"
                )
                return compact[0], compact[1], None

        if self.weights is None:
            raise RuntimeError("GGUF NextN executor is closed")
        launch_gguf_linear(
            self.weights.fallback("lm_head"),
            hidden_ptr,
            self._logits_buf.ptr,
            rows=1,
            in_features=self.hidden_size,
            out_features=self.vocab_size,
            output_dtype=GGUF_OUTPUT_F32,
            stream=int(stream),
            runtime=self.runtime,
        )
        self.runtime.device_synchronize()
        copy_device_to_host(
            host_array_ptr(self._logits_host),
            self._logits_buf,
            self._logits_host.nbytes,
            runtime=self.runtime,
        )
        if not np.all(np.isfinite(self._logits_host)):
            raise FloatingPointError("GGUF NextN logits contain NaN or Inf")
        token = int(np.argmax(self._logits_host[0]))
        self.last_lm_head_path = "full_logits"
        logits = self._logits_host.copy() if return_logits else None
        return token, float(self._logits_host[0, token]), logits

    def _set_batch_session_position(self, slot: int, position: int) -> None:
        sessions = getattr(self, "_batch_sessions", None)
        if sessions is not None:
            sessions[int(slot)]._position = int(position)

    def _publish_batch_consumed_positions(
        self,
        request_ids: Sequence[int],
        positions: Sequence[int],
    ) -> None:
        """Restore c1 cursor semantics after packed hidden-row execution.

        ``step_hidden_batch_native`` advances each session to the next input
        cursor, but its generic packed-state scatter also publishes that cursor
        as the last consumed position and increments context once more. NextN
        checkpoints and after-root snapshots require the c1 convention instead:
        ``position_host=input_position`` and ``context=input_position+1`` while
        ``session.position`` remains the next input cursor.
        """

        ids = tuple(int(value) for value in request_ids)
        consumed = tuple(int(value) for value in positions)
        if len(ids) != len(consumed):
            raise ValueError("batch consumed positions must align with request IDs")
        for request_id, position in zip(ids, consumed, strict=True):
            slot = self._slot(request_id)
            slot_scratch = self.scratch.for_slot(slot, span_role="decode")
            slot_scratch.position_host[0] = position
            slot_scratch.context_host[0] = position + 1
            set_decode_position_i64(
                slot_scratch.position_buf.ptr,
                slot_scratch.context_buf.ptr,
                position,
                stream=0,
                library=self._batch_session._runtime_state_library,
                runtime=self.runtime,
            )

    def _slot(self, request_id: int) -> int:
        request_id = int(request_id)
        slot = self._request_slots.get(request_id)
        if slot is not None:
            return slot
        if len(self._request_slots) >= self.max_requests:
            raise RuntimeError("GGUF NextN executor has no free request slot")
        used = set(self._request_slots.values())
        slot = next(index for index in range(self.max_requests) if index not in used)
        self._request_slots[request_id] = slot
        return slot

    def _singleton_slot_scratch(self, slot: int):
        """Return one private-slot view with cache-local page coordinates."""

        slot_index = int(slot)
        scratch = self.scratch.for_slot(slot_index, span_role="decode")
        if slot_index == 0 or self.max_requests == 1:
            return scratch
        if scratch.kv_storage_dtype != DType.BF16:
            raise NotImplementedError(
                "NextN private singleton KV rebasing currently requires BF16"
            )
        zero = self.scratch.for_slot(0, span_role="decode")

        def sliced(buffers):
            return tuple(
                None
                if buffer is None
                else _private_slot_buffer(
                    buffer,
                    slot=slot_index,
                    slot_count=self.max_requests,
                )
                for buffer in buffers
            )

        return replace(
            scratch,
            full_key_caches=sliced(self.scratch.full_key_caches),
            full_value_caches=sliced(self.scratch.full_value_caches),
            block_table=zero.block_table,
            block_table_tensor=zero.block_table_tensor,
            append_spans=replace(
                scratch.append_spans,
                base_offsets=zero.block_table_tensor,
            ),
            decode_spans=replace(
                scratch.decode_spans,
                base_offsets=zero.block_table_tensor,
            ),
        )

    def _run_block(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        stream: int = 0,
        token_ready: bool = False,
        position_ready: bool = False,
        attention_context_cap: int | None = None,
        kv_write_only: bool = False,
    ) -> tuple[int, int]:
        """Run the state-mutating NextN block before shared norm/head scoring."""

        if self.closed or self.weights is None:
            raise RuntimeError("GGUF NextN executor is closed")
        if target_hidden.dtype != DType.BF16 or target_hidden.shape != (1, self.hidden_size):
            raise ValueError(f"target_hidden must be BF16 with shape (1, {self.hidden_size})")
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError("token_id is outside the GGUF vocabulary")
        slot = self._slot(request_id)
        slot_scratch = self._singleton_slot_scratch(slot)
        if position_ready:
            # Graph capture supplies dynamic device metadata. Keep the host mirror
            # coherent only so the full-attention helper does not enqueue a
            # synchronous legacy-stream upload while another stream is captured.
            slot_scratch.position_host[0] = int(position)
            slot_scratch.context_host[0] = int(position) + 1
        else:
            slot_scratch.set_full_attention_position(int(position), self.runtime)
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        token_ptr = self._token_buf.ptr + slot * DType.INT64.itemsize
        embedding_ptr = self._embedding_buf.ptr + slot * hidden_nbytes
        fusion_ptr = self._fusion_buf.ptr + slot * 2 * hidden_nbytes
        fused_ptr = self._fused_buf.ptr + slot * hidden_nbytes
        layer_out_ptr = self._layer_out_buf.ptr + slot * hidden_nbytes
        final_hidden_ptr = self._final_hidden_buf.ptr + slot * hidden_nbytes

        if not token_ready:
            token_host = np.asarray([int(token_id)], dtype=np.int64)
            copy_host_array_to_device(
                DeviceBuffer(token_ptr, token_host.nbytes),
                token_host,
                token_host.nbytes,
                runtime=self.runtime,
            )
        launch_gguf_embedding(
            self.weights.fallback("token_embedding"),
            token_ptr,
            embedding_ptr,
            rows=1,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            stream=int(stream),
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            embedding_ptr,
            self.weights.nextn("enorm").allocation().tensor.ptr,
            fusion_ptr,
            rows=1,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            stream=int(stream),
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            target_hidden.ptr,
            self.weights.nextn("hnorm").allocation().tensor.ptr,
            fusion_ptr + hidden_nbytes,
            rows=1,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            stream=int(stream),
            runtime=self.runtime,
        )
        launch_gguf_linear(
            self.weights.nextn("eh_proj"),
            fusion_ptr,
            fused_ptr,
            rows=1,
            in_features=2 * self.hidden_size,
            out_features=self.hidden_size,
            stream=int(stream),
            runtime=self.runtime,
        )
        self.runner._run_full_attention_layer(
            0,
            fused_ptr,
            layer_out_ptr,
            slot_scratch,
            position=int(position),
            stream=int(stream),
            attention_max_context_len=attention_context_cap,
            kv_write_only=bool(kv_write_only),
        )
        return layer_out_ptr, final_hidden_ptr

    def run_step(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        return_logits: bool = False,
    ) -> Qwen35GGUFNextNStepResult:
        layer_out_ptr, final_hidden_ptr = self._run_block(
            request_id,
            token_id,
            position,
            target_hidden,
        )
        slot = self._slot(request_id)
        self._set_batch_session_position(slot, int(position) + 1)
        if self.weights is None:
            raise RuntimeError("GGUF NextN executor is closed")
        gguf_rmsnorm_bf16_f32_weight(
            layer_out_ptr,
            self.weights.fallback("output_norm").allocation().tensor.ptr,
            final_hidden_ptr,
            rows=1,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            runtime=self.runtime,
        )
        token, logit, logits = self._sample_lm_head(
            final_hidden_ptr,
            return_logits=bool(return_logits),
        )
        hidden = Tensor.from_handle(
            final_hidden_ptr,
            (1, self.hidden_size),
            DType.BF16,
            Device("hip", 0),
        )
        return Qwen35GGUFNextNStepResult(
            request_id=int(request_id),
            input_token=int(token_id),
            position=int(position),
            token_id=token,
            logit=logit,
            hidden=hidden,
            logits=logits,
        )

    def _enqueue_batch_hidden_transition(
        self,
        target_hidden: Tensor,
        sessions: Sequence[Any],
        positions: Sequence[int],
        **step_options: Any,
    ) -> int:
        """Enqueue the shared NextN transition from pre-staged token IDs.

        Result adapters own token staging, synchronization policy and result
        materialization. Return the hidden-row byte stride for their views.
        """
        rows = len(sessions)
        launch_gguf_embedding(
            self.weights.fallback("token_embedding"),
            self._token_buf.ptr,
            self._embedding_buf.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            self._embedding_buf.ptr,
            self.weights.nextn("enorm").allocation().tensor.ptr,
            self._enorm_buf.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            target_hidden.ptr,
            self.weights.nextn("hnorm").allocation().tensor.ptr,
            self._hnorm_buf.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            runtime=self.runtime,
        )
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        for row in range(rows):
            destination = self._fusion_buf.ptr + row * 2 * hidden_nbytes
            self.runtime.memcpy_async(
                destination,
                self._enorm_buf.ptr + row * hidden_nbytes,
                hidden_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )
            self.runtime.memcpy_async(
                destination + hidden_nbytes,
                self._hnorm_buf.ptr + row * hidden_nbytes,
                hidden_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )
        launch_gguf_linear(
            self.weights.nextn("eh_proj"),
            self._fusion_buf.ptr,
            self._fused_buf.ptr,
            rows=rows,
            in_features=2 * self.hidden_size,
            out_features=self.hidden_size,
            runtime=self.runtime,
        )
        self._batch_session.step_hidden_batch_native(
            self._fused_buf.ptr,
            sessions=sessions,
            positions=positions,
            output_hidden_ptr=self._final_hidden_buf.ptr,
            logits_ptr=self._logits_buf.ptr,
            **step_options,
        )
        return hidden_nbytes

    def _run_step_batch_impl(
        self,
        request_ids: Sequence[int],
        token_ids: Sequence[int] | None,
        positions: Sequence[int],
        target_hidden: Tensor,
        *,
        score_output: bool,
        token_ids_device: Sequence[Tensor] | None = None,
        kv_write_only: bool = False,
    ) -> tuple[Qwen35GGUFNextNStepResult | Qwen35GGUFNextNStateAdvance, ...]:
        """Run one physically row-batched NextN state transition."""

        if kv_write_only and score_output:
            raise ValueError("K/V-only NextN transition cannot score output")

        ids = tuple(int(value) for value in request_ids)
        device_tokens = (
            None if token_ids_device is None else tuple(token_ids_device)
        )
        tokens = (
            (0,) * len(ids)
            if device_tokens is not None
            else tuple(int(value) for value in (() if token_ids is None else token_ids))
        )
        pos = tuple(int(value) for value in positions)
        rows = len(ids)
        if rows <= 1 or rows > self.max_requests:
            raise ValueError("NextN batch rows must be in [2, max_requests]")
        if len(set(ids)) != rows or len(tokens) != rows or len(pos) != rows:
            raise ValueError("NextN batch request/token/position rows must align")
        if device_tokens is not None and (
            token_ids is not None
            or len(device_tokens) != rows
            or any(
                tensor.dtype != DType.INT32
                or tensor.shape != (1,)
                or tensor.device.kind != "hip"
                for tensor in device_tokens
            )
        ):
            raise ValueError(
                "device NextN tokens must be one HIP INT32 scalar per request"
            )
        if target_hidden.dtype != DType.BF16 or target_hidden.shape != (
            rows,
            self.hidden_size,
        ):
            raise ValueError("target_hidden must be contiguous BF16 [rows, hidden]")
        if device_tokens is None and any(
            token < 0 or token >= self.vocab_size for token in tokens
        ):
            raise ValueError("NextN batch token is outside the vocabulary")
        slots = tuple(self._slot(request_id) for request_id in ids)
        sessions = tuple(self._batch_sessions[slot] for slot in slots)
        session_positions = tuple(int(session.position) for session in sessions)
        if session_positions != pos:
            scratch_positions = tuple(
                int(
                    self.scratch.for_slot(
                        slot,
                        span_role="decode",
                    ).position_host[0]
                )
                for slot in slots
            )
            raise ValueError(
                "NextN batch position does not match provider cursor: "
                f"sessions={session_positions!r} scratch={scratch_positions!r} "
                f"requested={pos!r} ids={ids!r} slots={slots!r}"
            )
        if device_tokens is None:
            self._token_host[:rows] = np.asarray(tokens, dtype=np.int64)
            copy_host_array_to_device(
                self._token_buf,
                self._token_host,
                rows * DType.INT64.itemsize,
                runtime=self.runtime,
            )
        else:
            for row, token in enumerate(device_tokens):
                copy_i32_to_i64(
                    token.ptr,
                    self._token_buf.ptr + row * DType.INT64.itemsize,
                    1,
                    library=self._batch_session._runtime_state_library,
                    runtime=self.runtime,
                )
        hidden_nbytes = self._enqueue_batch_hidden_transition(
            target_hidden, sessions, pos,
            score_output=bool(score_output),
            kv_write_only=bool(kv_write_only),
        )
        self._publish_batch_consumed_positions(ids, pos)
        if not score_output:
            self.last_lm_head_path = "physical_batch_state_only"
            return tuple(
                Qwen35GGUFNextNStateAdvance(
                    request_id=request_id,
                    input_token=token_id,
                    position=position,
                )
                for request_id, token_id, position in zip(
                    ids,
                    tokens,
                    pos,
                    strict=True,
                )
            )
        logits = np.empty((rows, self.vocab_size), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits),
            self._logits_buf,
            logits.nbytes,
            runtime=self.runtime,
        )
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("GGUF NextN batch logits contain NaN or Inf")
        results: list[Qwen35GGUFNextNStepResult] = []
        for row, (request_id, token_id, position) in enumerate(
            zip(ids, tokens, pos, strict=True)
        ):
            selected = int(np.argmax(logits[row]))
            results.append(
                Qwen35GGUFNextNStepResult(
                    request_id=request_id,
                    input_token=token_id,
                    position=position,
                    token_id=selected,
                    logit=float(logits[row, selected]),
                    hidden=Tensor.from_handle(
                        self._final_hidden_buf.ptr + row * hidden_nbytes,
                        (1, self.hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                    logits=None,
                )
            )
        self.last_lm_head_path = "physical_batch_full_logits"
        return tuple(results)

    def run_step_batch(
        self,
        request_ids: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
        target_hidden: Tensor,
    ) -> tuple[Qwen35GGUFNextNStepResult, ...]:
        """Run one physically row-batched NextN step for independent requests."""

        results = self._run_step_batch_impl(
            request_ids,
            token_ids,
            positions,
            target_hidden,
            score_output=True,
        )
        if not all(isinstance(result, Qwen35GGUFNextNStepResult) for result in results):
            raise RuntimeError("NextN scored batch returned a state-only result")
        return tuple(
            result
            for result in results
            if isinstance(result, Qwen35GGUFNextNStepResult)
        )

    def advance_state_batch_only(
        self,
        request_ids: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
        target_hidden: Tensor,
    ) -> tuple[Qwen35GGUFNextNStateAdvance, ...]:
        """Consume independent accepted inputs in one backbone without scoring."""

        results = self._run_step_batch_impl(
            request_ids,
            token_ids,
            positions,
            target_hidden,
            score_output=False,
            kv_write_only=True,
        )
        if not all(isinstance(result, Qwen35GGUFNextNStateAdvance) for result in results):
            raise RuntimeError("NextN state-only batch returned a scored result")
        return tuple(
            result
            for result in results
            if isinstance(result, Qwen35GGUFNextNStateAdvance)
        )

    def advance_state_batch_only_device(
        self,
        request_ids: Sequence[int],
        token_ids: Sequence[Tensor],
        positions: Sequence[int],
        target_hidden: Tensor,
    ) -> None:
        """Consume device-resident accepted IDs without host materialization."""

        results = self._run_step_batch_impl(
            request_ids,
            None,
            positions,
            target_hidden,
            score_output=False,
            token_ids_device=token_ids,
            kv_write_only=True,
        )
        if not all(isinstance(result, Qwen35GGUFNextNStateAdvance) for result in results):
            raise RuntimeError("NextN device state-only batch returned a scored result")

    def _device_top1_rows(
        self,
        rows: int,
        *,
        score_vocab_size: int | None = None,
        token_map_i32_ptr: int | None = None,
    ) -> Tensor:
        owner = self._batch_session
        score_vocab = self.vocab_size if score_vocab_size is None else int(score_vocab_size)
        if score_vocab <= 0 or score_vocab > self.vocab_size:
            raise ValueError("score vocabulary must be positive and no larger than full vocab")
        owner._ensure_verify_lm_head_buffers(int(rows), runtime=self.runtime)
        if (
            owner._verify_lm_block_values is None
            or owner._verify_lm_block_indices_i32 is None
            or owner._verify_lm_out_indices_i32 is None
            or owner._verify_lm_out_values is None
        ):
            raise RuntimeError("GGUF NextN device top-1 buffers are unavailable")
        argmax_f32_rows_i32(
            self._logits_buf.ptr,
            owner._verify_lm_block_values.ptr,
            owner._verify_lm_block_indices_i32.ptr,
            owner._verify_lm_out_indices_i32.ptr,
            owner._verify_lm_out_values.ptr,
            int(rows),
            score_vocab,
            threads=owner._lm_head_threads,
            library=owner._lm_head_library,
            runtime=self.runtime,
        )
        if token_map_i32_ptr is not None:
            gguf_q6_k_pack8_top1_stage2_gather_mapped_f32(
                owner._verify_lm_out_values.ptr,
                owner._verify_lm_out_indices_i32.ptr,
                int(token_map_i32_ptr),
                owner._verify_lm_out_indices_i32.ptr,
                None,
                int(rows),
                1,
                score_vocab,
                self.vocab_size,
                library=self._lm_head_top1_libraries["q6_pack8"],
                runtime=self.runtime,
            )
        return Tensor.from_handle(
            owner._verify_lm_out_indices_i32.ptr,
            (int(rows),),
            DType.INT32,
            Device("hip", 0),
        )

    def _run_step_batch_device_top1(
        self,
        request_ids: tuple[int, ...],
        positions: tuple[int, ...],
        target_hidden: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Consume pre-staged INT64 tokens and leave row top-1 IDs on device."""

        ids = tuple(int(value) for value in request_ids)
        pos = tuple(int(value) for value in positions)
        rows = len(ids)
        if rows <= 1 or rows > self.max_requests or len(pos) != rows:
            raise ValueError("device NextN batch rows must be in [2, max_requests]")
        if len(set(ids)) != rows:
            raise ValueError("device NextN batch request IDs must be unique")
        if target_hidden.dtype != DType.BF16 or target_hidden.shape != (
            rows,
            self.hidden_size,
        ):
            raise ValueError("device target_hidden must be BF16 [rows,H]")
        slots = tuple(self._slot(request_id) for request_id in ids)
        sessions = tuple(self._batch_sessions[slot] for slot in slots)
        if tuple(int(session.position) for session in sessions) != pos:
            raise ValueError("device NextN batch positions do not match provider cursors")
        hot_vocab = (
            getattr(self.weights, "hot_vocab", None)
            if bool(getattr(self, "_lm_head_top1_mapped", False))
            else None
        )
        hidden_nbytes = self._enqueue_batch_hidden_transition(
            target_hidden, sessions, pos,
            score_output=True,
            score_weight=None if hot_vocab is None else hot_vocab.lm_head,
            score_vocab_size=None if hot_vocab is None else int(hot_vocab.size),
            synchronize=False,
        )
        self._publish_batch_consumed_positions(ids, pos)
        token_ids = self._device_top1_rows(
            rows,
            score_vocab_size=None if hot_vocab is None else int(hot_vocab.size),
            token_map_i32_ptr=(
                None
                if hot_vocab is None
                else int(hot_vocab.token_ids.tensor.ptr)
            ),
        )
        hidden = tuple(
            Tensor.from_handle(
                self._final_hidden_buf.ptr + row * hidden_nbytes,
                (1, self.hidden_size),
                DType.BF16,
                Device("hip", 0),
            )
            for row in range(rows)
        )
        self.last_lm_head_path = (
            "physical_batch_selected_q6_top1"
            if hot_vocab is not None
            else "physical_batch_device_top1"
        )
        return token_ids, hidden

    def _run_step_device_top1(
        self,
        request_id: int,
        position: int,
        target_hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Consume one pre-staged slot token without a candidate host readback."""

        rid = int(request_id)
        slot = self._slot(rid)
        if int(self._batch_sessions[slot].position) != int(position):
            raise ValueError("device NextN position does not match provider cursor")
        layer_out_ptr, final_hidden_ptr = self._run_block(
            rid,
            0,
            int(position),
            target_hidden,
            token_ready=True,
        )
        self._set_batch_session_position(slot, int(position) + 1)
        gguf_rmsnorm_bf16_f32_weight(
            layer_out_ptr,
            self.weights.fallback("output_norm").allocation().tensor.ptr,
            final_hidden_ptr,
            rows=1,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            runtime=self.runtime,
        )
        hot_vocab = (
            getattr(self.weights, "hot_vocab", None)
            if bool(getattr(self, "_lm_head_top1_mapped", False))
            else None
        )
        if hot_vocab is not None:
            owner = self._batch_session
            owner._ensure_verify_lm_head_buffers(1, runtime=self.runtime)
            if (
                owner._verify_lm_out_indices_i32 is None
                or owner._verify_lm_out_values is None
                or not self._enqueue_exact_lm_head_top1(
                    final_hidden_ptr,
                    owner._verify_lm_out_indices_i32.ptr,
                    owner._verify_lm_out_values.ptr,
                )
            ):
                raise RuntimeError("selected NextN singleton top-1 is unavailable")
            token_ids = Tensor.from_handle(
                owner._verify_lm_out_indices_i32.ptr,
                (1,),
                DType.INT32,
                Device("hip", 0),
            )
            self.last_lm_head_path = "physical_singleton_selected_q6_top1"
        else:
            launch_gguf_linear(
                self.weights.fallback("lm_head"),
                final_hidden_ptr,
                self._logits_buf.ptr,
                rows=1,
                in_features=self.hidden_size,
                out_features=self.vocab_size,
                output_dtype=GGUF_OUTPUT_F32,
                runtime=self.runtime,
            )
            token_ids = self._device_top1_rows(1)
            self.last_lm_head_path = "physical_singleton_device_top1"
        return token_ids, Tensor.from_handle(
            final_hidden_ptr,
            (1, self.hidden_size),
            DType.BF16,
            Device("hip", 0),
        )

    def run_batch_proposal_device(
        self,
        context: MtpProposalContext,
        *,
        candidate_counts: Sequence[int],
    ) -> Qwen35GGUFNextNBatchDeviceProposal:
        """Run shared proposal depths without reading candidate IDs to the host."""

        ids = tuple(int(value) for value in context.request_ids)
        counts = tuple(int(value) for value in candidate_counts)
        rows = len(ids)
        if rows < 1 or len(counts) != rows or any(count <= 0 for count in counts):
            raise ValueError("device batch proposal requires aligned positive request depths")
        if max(counts) not in MTP_CHAIN_CANDIDATE_BUDGETS:
            raise ValueError("device batch proposal budget is unsupported")
        if any(
            int(token) < 0 or int(token) >= self.vocab_size
            for token in context.root_tokens
        ):
            raise ValueError("device batch proposal root token is outside the vocabulary")
        if context.target_hidden is None or context.target_hidden.shape != (
            rows,
            self.hidden_size,
        ):
            raise ValueError("device batch proposal target hidden rows do not align")
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        current_hidden = [
            Tensor.from_handle(
                context.target_hidden.ptr + row * hidden_nbytes,
                (1, self.hidden_size),
                DType.BF16,
                context.target_hidden.device,
            )
            for row in range(rows)
        ]
        hidden_rows: list[list[Tensor]] = [[] for _ in range(rows)]
        for depth in range(max(counts)):
            active = tuple(index for index, count in enumerate(counts) if depth < count)
            for packed_row, source_row in enumerate(active):
                self.runtime.memcpy(
                    self._batch_input_hidden.ptr + packed_row * hidden_nbytes,
                    current_hidden[source_row].ptr,
                    hidden_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            if depth == 0:
                root_tokens = np.asarray(
                    [int(context.root_tokens[index]) for index in active],
                    dtype=np.int64,
                )
                destination = (
                    self._token_buf.ptr
                    if len(active) > 1
                    else self._token_buf.ptr
                    + self._slot(ids[active[0]]) * DType.INT64.itemsize
                )
                copy_host_array_to_device(
                    DeviceBuffer(destination, root_tokens.nbytes),
                    root_tokens,
                    root_tokens.nbytes,
                    runtime=self.runtime,
                )
            else:
                for packed_row, source_row in enumerate(active):
                    destination_row = (
                        packed_row if len(active) > 1 else self._slot(ids[source_row])
                    )
                    copy_i32_to_i64(
                        self._batch_candidate_tokens_i32.ptr
                        + (offsets[source_row] + depth - 1) * DType.INT32.itemsize,
                        self._token_buf.ptr
                        + destination_row * DType.INT64.itemsize,
                        1,
                        library=self._batch_session._runtime_state_library,
                        runtime=self.runtime,
                    )
            packed_hidden = Tensor.from_handle(
                self._batch_input_hidden.ptr,
                (len(active), self.hidden_size),
                DType.BF16,
                Device("hip", 0),
            )
            if len(active) > 1:
                step_tokens, step_hidden = self._run_step_batch_device_top1(
                    tuple(ids[index] for index in active),
                    tuple(int(context.root_positions[index]) + depth for index in active),
                    packed_hidden,
                )
            else:
                source_row = active[0]
                token, hidden = self._run_step_device_top1(
                    ids[source_row],
                    int(context.root_positions[source_row]) + depth,
                    Tensor.from_handle(
                        packed_hidden.ptr,
                        (1, self.hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                )
                step_tokens, step_hidden = token, (hidden,)
            if depth == 0:
                for source_row in active:
                    self.capture_request_root_state(ids[source_row])
            for packed_row, source_row in enumerate(active):
                self.runtime.memcpy(
                    self._batch_candidate_tokens_i32.ptr
                    + (offsets[source_row] + depth) * DType.INT32.itemsize,
                    step_tokens.ptr + packed_row * DType.INT32.itemsize,
                    DType.INT32.itemsize,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                retained = self._preserve_proposal_hidden(
                    ids[source_row],
                    depth,
                    step_hidden[packed_row],
                )
                hidden_rows[source_row].append(retained)
                current_hidden[source_row] = retained
        return Qwen35GGUFNextNBatchDeviceProposal(
            request_ids=ids,
            root_tokens=tuple(int(value) for value in context.root_tokens),
            root_positions=tuple(int(value) for value in context.root_positions),
            candidate_counts=counts,
            token_ids=Tensor.from_handle(
                self._batch_candidate_tokens_i32.ptr,
                (offsets[-1],),
                DType.INT32,
                Device("hip", 0),
            ),
            hidden_rows=tuple(tuple(rows) for rows in hidden_rows),
        )

    def materialize_batch_device_proposal(
        self,
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
    ) -> tuple[int, ...]:
        """Read one bounded request-major candidate vector after target execution."""

        values = np.empty(proposal.token_ids.shape, dtype=np.int32)
        copy_device_to_host(
            host_array_ptr(values),
            DeviceBuffer(proposal.token_ids.ptr, values.nbytes),
            values.nbytes,
            runtime=self.runtime,
        )
        return tuple(int(value) for value in values)

    def _release_capture_partial(
        self,
        *,
        slot: int,
        budget: int,
        stream: int,
        graph: int,
        graph_exec: int,
        completion_event: int,
        capturing: bool,
        seed_ready_event: int = 0,
    ) -> list[BaseException]:
        """Own a failed capture's handles and release whatever the runtime accepts.

        A handle the runtime refuses stays on a retained record, so the executor's
        close retries it instead of dropping the only reference. Returns the
        failures that remain unresolved after this attempt.
        """

        runtime = self.runtime
        unresolved: list[BaseException] = []
        abandoned = 0
        if capturing:
            try:
                abandoned = int(runtime.stream_end_capture(stream) or 0)
            except BaseException as error:  # noqa: BLE001 - keep releasing
                unresolved.append(error)
        partial = _Qwen35GGUFNextNProposalGraph(
            slot=int(slot),
            budget=int(budget),
            stream=int(stream),
            graph=int(graph) or abandoned,
            graph_exec=int(graph_exec),
            completion_event=int(completion_event),
            seed_ready_event=int(seed_ready_event),
        )
        try:
            partial.release(runtime)
        except BaseException as error:  # noqa: BLE001 - retain, do not drop
            self._proposal_graph_partials.append(partial)
            if isinstance(error, BaseExceptionGroup):
                unresolved.extend(error.exceptions)
            else:
                unresolved.append(error)
        return unresolved

    def _retry_proposal_graph_partials(self) -> list[BaseException]:
        """Release retained failed-capture handles, keeping any still refused."""

        unresolved: list[BaseException] = []
        remaining: list[_Qwen35GGUFNextNProposalGraph] = []
        for partial in self._proposal_graph_partials:
            try:
                partial.release(self.runtime)
            except BaseException as error:  # noqa: BLE001 - retain, do not drop
                remaining.append(partial)
                if isinstance(error, BaseExceptionGroup):
                    unresolved.extend(error.exceptions)
                else:
                    unresolved.append(error)
        self._proposal_graph_partials = remaining
        return unresolved

    def _proposal_attention_signature(self, context: int) -> tuple:
        """The BF16 private draft cache uses the ordinary c1 attention policy."""

        cfg = self.runner.weights.config
        block_size = int(self.scratch.block_size)
        policy = _runner_policy._layer_attention_policy()
        if policy.use_full_attention_split_decode(context) or policy.use_short_full_attention_split_decode(
            cfg, backend=self.backend, block_size=block_size, active_context=context
        ):
            splits = min(int(self.scratch.full_attn_split_count),
                         (context + block_size - 1) // block_size)
            fn = policy.full_attention_split_gate_fn(
                cfg, backend=self.backend, block_size=block_size,
                num_splits=splits, active_context=context,
            )
            return ("split", splits, fn)
        short_max = int(backend_package_capability(
            self.backend, "GGUF_SHORT_C1_BATCH_ATTN_MAX_CONTEXT", 0
        ))
        return ("short_batch" if 0 < context <= short_max else "context",)

    def _proposal_attention_schedule(self, position: int, budget: int) -> tuple:
        """Bound each depth to a page-local interval with unchanged eager topology.

        Scan the small page interval rather than assuming every policy threshold
        is page-aligned. Device live counts still select the actual KV prefix.
        """

        capacity = int(self.scratch.max_positions)
        if position < 0 or position + budget > capacity:
            raise ValueError("NextN proposal exceeds resident cache capacity")
        block_size = int(self.scratch.block_size)
        schedule = []
        intervals = {}
        for depth in range(budget):
            context = position + depth + 1
            if context in intervals:
                schedule.append(intervals[context])
                continue
            signature = self._proposal_attention_signature(context)
            cap = context
            page_end = min(capacity, ((context + block_size - 1) // block_size) * block_size)
            for candidate in range(context + 1, page_end + 1):
                if self._proposal_attention_signature(candidate) != signature:
                    break
                cap = candidate
            entry = (cap, signature)
            for covered in range(context, cap + 1):
                intervals[covered] = entry
            schedule.append(entry)
        return tuple(schedule)

    def _capture_exact_chain_graph(
        self,
        request_id: int,
        slot: int,
        budget: int,
        *,
        schedule: tuple | None = None,
        start: int = 0,
    ) -> _Qwen35GGUFNextNProposalGraph:
        """Capture a greedy chain with an eager-equivalent attention schedule.

        ``start`` continues a proposal that already holds that many drafts.
        """

        if self.weights is None or self._proposal_target_hidden is None or self._proposal_results is None:
            raise RuntimeError("GGUF NextN proposal graph storage is unavailable")
        if self._proposal_graph_runtime_library is None:
            self._proposal_graph_runtime_library = build_runtime_state(
                load=True,
                compiler_version=self.compiler_version,
                require_cached=self.require_cached_build,
            )
        runtime_library = self._proposal_graph_runtime_library
        runtime = self.runtime
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        prior_position = int(slot_scratch.position_host[0])
        prior_context = int(slot_scratch.context_host[0])
        if schedule is None:
            schedule = self._proposal_attention_schedule(prior_position, budget)
        stream = runtime.stream_create()
        graph = 0
        graph_exec = 0
        completion_event = 0
        seed_ready_event = 0
        capturing = False
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        target_hidden_ptr = self._proposal_target_hidden.ptr + slot * hidden_nbytes
        token_ptr = self._token_buf.ptr + slot * DType.INT64.itemsize
        result_base = (
            self._proposal_results.ptr
            + (slot * _NEXTN_TOP1_RESULT_CAPACITY + int(start)) * _NEXTN_TOP1_RESULT_NBYTES
        )
        first_row = slot * _NEXTN_TOP1_RESULT_CAPACITY + int(start)
        if start:
            target_hidden_ptr = self._proposal_history_hidden.ptr + (first_row - 1) * hidden_nbytes
        tiles_nbytes = int(self._lm_head_top1_block_values.nbytes)
        try:
            runtime.device_synchronize()
            runtime.stream_begin_capture(stream)
            capturing = True
            hidden_ptr = target_hidden_ptr
            for depth in range(int(budget)):
                layer_out_ptr, final_hidden_ptr = self._run_block(
                    request_id,
                    0,
                    depth,
                    Tensor.from_handle(
                        hidden_ptr,
                        (1, self.hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                    stream=stream,
                    token_ready=True,
                    position_ready=True,
                    attention_context_cap=schedule[depth][0],
                )
                gguf_rmsnorm_bf16_f32_weight(
                    layer_out_ptr,
                    self.weights.fallback("output_norm").allocation().tensor.ptr,
                    final_hidden_ptr,
                    rows=1,
                    hidden_size=self.hidden_size,
                    eps=self.weights.config.rms_norm_eps,
                    stream=stream,
                    runtime=runtime,
                )
                result_ptr = result_base + depth * _NEXTN_TOP1_RESULT_NBYTES
                if not self._enqueue_exact_lm_head_top1(
                    final_hidden_ptr,
                    result_ptr,
                    result_ptr + DType.INT32.itemsize,
                    stream=stream,
                ):
                    raise RuntimeError("GGUF NextN exact top-1 graph route became unavailable")
                runtime.memcpy_async(
                    self._proposal_tile_maxima.ptr + (first_row + depth) * tiles_nbytes,
                    self._lm_head_top1_block_values.ptr,
                    tiles_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    stream,
                )
                hidden_row_ptr = self._proposal_history_hidden.ptr + (
                    first_row + depth
                ) * hidden_nbytes
                runtime.memcpy_async(
                    hidden_row_ptr,
                    final_hidden_ptr,
                    hidden_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    stream,
                )
                hidden_ptr = final_hidden_ptr
                if depth + 1 < int(budget):
                    copy_i32_to_i64(
                        result_ptr,
                        token_ptr,
                        1,
                        stream=stream,
                        library=runtime_library,
                        runtime=runtime,
                    )
                    advance_decode_position_i64(
                        slot_scratch.position_buf.ptr,
                        slot_scratch.context_buf.ptr,
                        stream=stream,
                        library=runtime_library,
                        runtime=runtime,
                    )
            graph = runtime.stream_end_capture(stream)
            capturing = False
            if not graph:
                raise RuntimeError("HIP returned a null GGUF NextN proposal graph")
            graph_exec = runtime.graph_instantiate(graph)
            if not graph_exec:
                raise RuntimeError("HIP returned a null GGUF NextN proposal graph executable")
            completion_event = runtime.event_create(flags=2)
            if not completion_event:
                raise RuntimeError("HIP returned a null GGUF NextN proposal completion event")
            seed_ready_event = runtime.event_create(flags=2)
            if not seed_ready_event:
                raise RuntimeError("HIP returned a null GGUF NextN proposal seed readiness event")
            return _Qwen35GGUFNextNProposalGraph(
                slot=int(slot),
                budget=int(budget),
                stream=int(stream),
                graph=int(graph),
                graph_exec=int(graph_exec),
                completion_event=int(completion_event),
                seed_ready_event=int(seed_ready_event),
            )
        except BaseException as error:
            for detail in self._release_capture_partial(
                slot=slot,
                budget=budget,
                stream=stream,
                graph=graph,
                graph_exec=graph_exec,
                completion_event=completion_event,
                capturing=capturing,
                seed_ready_event=seed_ready_event,
            ):
                error.add_note(f"GGUF NextN capture cleanup: {describe_failure(detail)}")
            raise
        finally:
            slot_scratch.position_host[0] = prior_position
            slot_scratch.context_host[0] = prior_context

    @staticmethod
    def _proposal_graph_key(slot: int, budget: int, start: int = 0) -> tuple[int, ...]:
        """Name a captured chain; one that continues a proposal also names its offset."""

        key = (int(slot), int(budget))
        return (*key, int(start)) if start else key

    def _proposal_graph_binding(
        self, *, slot: int, budget: int, schedule: tuple = (), start: int = 0,
    ) -> SpecGraphBinding:
        """Fingerprint every allocation the captured chain dereferences.

        The capture records kernels, so a pointer it reads is baked into the
        graph. That covers the executor's own per-slot rows, the scoring buffers,
        and every allocation reachable from the scratch view -- including the
        intermediate norm, attention and FFN rows a replacement would otherwise
        leave stale.

        ``_run_block`` passes ``_singleton_slot_scratch(slot)``, which slices the
        base scratch at fixed offsets from ``slot``, ``max_requests`` and
        ``kv_storage_dtype``. Fingerprinting the base plus those derivation axes
        therefore covers each derived slot view without rebuilding it here.
        """

        if self._proposal_target_hidden is None or self._proposal_results is None:
            raise RuntimeError("GGUF NextN proposal graph storage is unavailable")
        addresses: dict[str, int] = {
            "token": int(self._token_buf.ptr),
            "embedding": int(self._embedding_buf.ptr),
            "fusion": int(self._fusion_buf.ptr),
            "fused": int(self._fused_buf.ptr),
            "layer_out": int(self._layer_out_buf.ptr),
            "final_hidden": int(self._final_hidden_buf.ptr),
            "logits": int(self._logits_buf.ptr),
            "proposal_target_hidden": int(self._proposal_target_hidden.ptr),
            "proposal_results": int(self._proposal_results.ptr),
            "proposal_history_hidden": int(self._proposal_history_hidden.ptr),
            "proposal_tile_maxima": int(self._proposal_tile_maxima.ptr),
        }
        for name in (
            "_lm_head_top1_block_values",
            "_lm_head_top1_block_indices",
            "_lm_head_top1_result",
        ):
            pointer = getattr(getattr(self, name, None), "ptr", None)
            if pointer is not None:
                addresses[name.lstrip("_")] = int(pointer)
        scratch = self.scratch
        _collect_device_pointers("scratch", scratch, addresses)
        weights = self.weights
        if weights is not None:
            named_weights = (
                ("token_embedding", weights.fallback("token_embedding")),
                ("output_norm", weights.fallback("output_norm")),
                ("enorm", weights.nextn("enorm")),
                ("hnorm", weights.nextn("hnorm")),
                ("eh_proj", weights.nextn("eh_proj")),
                ("lm_head_top1", self._lm_head_top1_weight),
            )
            for label, weight in named_weights:
                if weight is None:
                    continue
                allocations = getattr(weight, "allocations", None)
                if allocations is None:
                    addresses[f"weights.{label}"] = int(weight.allocation().tensor.ptr)
                else:
                    for name, allocation in allocations.items():
                        addresses[f"weights.{label}.{name}"] = int(allocation.tensor.ptr)
        return SpecGraphBinding.build(
            bucket=self._proposal_graph_key(slot, budget, start),
            addresses=addresses,
            configuration=(
                int(self.hidden_size),
                int(self.vocab_size),
                bool(getattr(self, "_lm_head_top1_mapped", False)),
                int(getattr(self, "_lm_head_top1_vocab_size", 0) or 0),
                int(getattr(self, "_lm_head_top1_token_map_ptr", 0) or 0),
                int(getattr(scratch, "max_positions", 0) or 0),
                int(getattr(scratch, "slot_count", 0) or 0),
                int(getattr(scratch, "blocks_per_slot", 0) or 0),
                str(getattr(scratch, "kv_storage_dtype", "")),
                int(getattr(scratch, "full_attn_split_count", 0) or 0),
                schedule,
                # Weight objects are assigned once in ``__init__`` and freed only
                # by ``close`` after graphs retire, so identity is a sound guard
                # against a wholesale replacement.
                id(weights),
                id(self.runner),
                id(getattr(self.runner, "weights", None)),
            ),
        )

    def _close_proposal_graph(self, graph: _Qwen35GGUFNextNProposalGraph) -> None:
        """Release one captured chain, resuming from whatever it already released."""

        graph.release(self.runtime)

    def _pending_proposal_graph_failures(self) -> list[BaseException]:
        """Return the last release failure for every retained graph handle."""

        return [error for _key, error in self._proposal_graphs.pending_errors()]

    def _raise_cleanup_failures(
        self,
        failures: Sequence[BaseException] = (),
    ) -> None:
        """Raise every unresolved cleanup failure to the executor's owner."""

        collected = [*failures, *self._pending_proposal_graph_failures()]
        if collected:
            raise BaseExceptionGroup("GGUF NextN executor cleanup failed", collected)

    def _retire_proposal_graphs(self, *, reason: str) -> tuple[tuple[int, int], ...]:
        """Close every cached proposal graph, then retry any failed release once.

        A release can fail after the graph has left the lookup table. Retrying
        here recovers a transient failure; anything still pending stays
        reachable through :meth:`proposal_graph_cleanup` instead of being
        dropped, so a failed teardown is never silent.
        """

        retired = tuple(self._proposal_graphs.close(reason=reason))
        # Do not erase an interrupt by immediately succeeding on a retry.
        # close() propagates it after releasing the remaining resources.
        if all(isinstance(error, Exception) for error in self._pending_proposal_graph_failures()):
            self._proposal_graphs.retry_closes()
        return retired

    def proposal_graph_cleanup(self) -> dict[str, object]:
        """Return proposal-graph release state for the owning caller.

        ``pending_close`` lists graphs whose HIP handles the runtime refused to
        release; the cache retains each one so a later retry can still reach it.
        """

        cache = self._proposal_graphs
        return {
            "reusable": len(cache),
            "pending_partial_releases": len(self._proposal_graph_partials),
            "pending_partial_handles": [
                list(partial.pending_handles())
                for partial in self._proposal_graph_partials
            ],
            "pending_close": [list(key) for key in sorted(set(cache.pending_close_keys()))],
            "pending_close_count": int(cache.pending_close_count),
            "close_failure_count": int(cache.close_failure_count),
            "close_failures": [
                [list(key), detail] for key, detail in cache.close_failures
            ],
        }

    def _proposal_graph(
        self,
        request_id: int,
        slot: int,
        budget: int,
        *,
        schedule: tuple | None = None,
        start: int = 0,
    ) -> _Qwen35GGUFNextNProposalGraph | None:
        """Return the cached chain for this binding, capturing when it drifted."""

        key = self._proposal_graph_key(slot, budget, start)
        binding = self._proposal_graph_binding(
            slot=slot, budget=budget, schedule=schedule or (), start=start)
        graph, reason = self._proposal_graphs.acquire(key, binding)
        if graph is not None:
            return graph
        # Drain partial captures before allocating another graph. A persistent
        # destroy failure must not accumulate new unowned HIP resources.
        partial_errors = self._retry_proposal_graph_partials()
        if partial_errors:
            self._proposal_graph_last_status = "capture_fallback"
            self._proposal_graph_last_error = "; ".join(
                describe_failure(error) for error in partial_errors
            )
            return None
        # The stale entry is already released. Keep the drift in the recorded
        # context so a following capture failure reports both causes.
        drift = f"{reason}: captured binding changed" if reason == GRAPH_STAGE_BINDING_MISS else None
        graph, reason = self._proposal_graphs.capture(
            key,
            binding,
            lambda: self._capture_exact_chain_graph(request_id, slot, budget, **(
                {"schedule": schedule} if schedule is not None else {}
            ), start=int(start)),
            self._close_proposal_graph,
        )
        if graph is None:
            detail = self._proposal_graphs.last_failure(key) or reason
            self._proposal_graph_last_status = "capture_fallback"
            self._proposal_graph_last_error = f"{drift}; {detail}" if drift else detail
            return None
        self._proposal_graph_captures += 1
        self._proposal_graph_last_status = "captured"
        self._proposal_graph_last_error = None
        return graph

    def _launch_graph_chain_device(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        candidate_budget: int,
        cached_only: bool,
        start: int = 0,
    ) -> Qwen35GGUFNextNDeviceProposal | None:
        """Launch one graph chain and leave its top-1 rows device-resident.

        With ``start``, ``token_id`` and ``position`` are those of the last draft
        already held, and the result describes only the added rows.
        """

        budget = int(candidate_budget)
        if (
            budget not in _NEXTN_EXACT_CHAIN_GRAPH_BUDGETS
            or self._proposal_target_hidden is None
            or self._proposal_results is None
            or self._proposal_results_host is None
        ):
            self._proposal_graph_last_status = "eager_ineligible"
            return None
        if int(position) + budget > int(self.scratch.max_positions):
            self._proposal_graph_last_status = "eager_capacity"
            return None
        schedule = self._proposal_attention_schedule(int(position), budget)
        slot = self._slot(request_id)
        if cached_only:
            # A cached-only launch must still reject a drifted binding; the
            # capture path is deliberately not entered on this route.
            graph, _reason = self._proposal_graphs.acquire(
                self._proposal_graph_key(slot, budget, start),
                self._proposal_graph_binding(
                    slot=slot, budget=budget, schedule=schedule, start=start),
            )
        else:
            graph = self._proposal_graph(request_id, slot, budget, schedule=schedule, start=start)
        if graph is None:
            self._proposal_graph_last_status = "device_handoff_cache_miss"
            return None
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        target_hidden_ptr = self._proposal_target_hidden.ptr + slot * hidden_nbytes
        token_ptr = self._token_buf.ptr + slot * DType.INT64.itemsize
        result_ptr = (
            self._proposal_results.ptr
            + (slot * _NEXTN_TOP1_RESULT_CAPACITY + int(start)) * _NEXTN_TOP1_RESULT_NBYTES
        )
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        self._token_host[slot] = int(token_id)
        slot_scratch.position_host[0] = int(position)
        slot_scratch.context_host[0] = int(position) + 1
        token_host = self._token_host[slot : slot + 1]
        stream = graph.stream
        runtime = self.runtime
        # The caller publishes the seed on the default stream. HIP's blocking
        # D2D copy at that boundary need not finish before this nonblocking
        # stream reads it. Order even an aliased seed before graph replay.
        runtime.event_record(graph.seed_ready_event, 0)
        runtime.stream_wait_event(stream, graph.seed_ready_event)
        if not start and int(target_hidden.ptr) != int(target_hidden_ptr):
            runtime.memcpy_async(
                target_hidden_ptr,
                target_hidden.ptr,
                hidden_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                stream,
            )
        runtime.memcpy_async(
            token_ptr,
            host_array_ptr(token_host),
            token_host.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
            stream,
        )
        set_decode_position_i64(
            slot_scratch.position_buf.ptr,
            slot_scratch.context_buf.ptr,
            int(position),
            stream=stream,
            library=self._proposal_graph_runtime_library,
            runtime=runtime,
        )
        runtime.graph_launch(graph.graph_exec, stream)
        runtime.event_record(graph.completion_event, stream)
        final_hidden_ptr = self._final_hidden_buf.ptr + slot * hidden_nbytes
        hidden_rows_ptr = self._proposal_history_hidden.ptr + (
            slot * _NEXTN_TOP1_RESULT_CAPACITY + int(start)
        ) * hidden_nbytes
        slot_scratch.position_host[0] = int(position) + budget - 1
        slot_scratch.context_host[0] = int(position) + budget
        self._set_batch_session_position(slot, int(position) + budget)
        self.last_lm_head_path = (
            "selected_q6_top1"
            if bool(getattr(self, "_lm_head_top1_mapped", False))
            else "exact_q6_top1"
        )
        self._proposal_graph_replays += 1
        self._proposal_graph_last_status = "device_handoff"
        self._proposal_graph_last_error = None
        return Qwen35GGUFNextNDeviceProposal(
            request_id=int(request_id),
            root_token=int(token_id),
            root_position=int(position),
            budget=budget,
            result_ptr=int(result_ptr),
            result_nbytes=budget * _NEXTN_TOP1_RESULT_NBYTES,
            completion_event=int(graph.completion_event),
            stream=int(stream),
            final_hidden=Tensor.from_handle(
                final_hidden_ptr,
                (1, self.hidden_size),
                DType.BF16,
                Device("hip", 0),
            ),
            hidden_rows=Tensor.from_handle(
                hidden_rows_ptr,
                (budget, self.hidden_size),
                DType.BF16,
                Device("hip", 0),
            ),
        )

    def prepare_proposal_graph(
        self,
        request_id: int,
        *,
        candidate_budget: int,
    ) -> bool:
        """Capture one exact budget graph without executing proposal state."""

        budget = int(candidate_budget)
        if budget not in _NEXTN_EXACT_CHAIN_GRAPH_BUDGETS:
            return False
        slot = self._slot(int(request_id))
        position = int(self.scratch.for_slot(slot, span_role="decode").position_host[0])
        if position + budget > int(self.scratch.max_positions):
            return False
        schedule = self._proposal_attention_schedule(position, budget)
        return self._proposal_graph(int(request_id), slot, budget, schedule=schedule) is not None

    def launch_cached_graph_chain_device(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        candidate_budget: int,
    ) -> Qwen35GGUFNextNDeviceProposal | None:
        """Launch a resident graph without capture or host synchronization."""

        return self._launch_graph_chain_device(
            request_id,
            token_id,
            position,
            target_hidden,
            candidate_budget=int(candidate_budget),
            cached_only=True,
        )

    def read_proposal_confidence(self, proposal: Qwen35GGUFNextNDeviceProposal) -> tuple[int, float]:
        """Wait for a proposal; return its last token and the probability of the chain.

        Each draft's probability uses the largest score of every vocabulary tile
        in place of all scores, so it is a slight overestimate.
        """

        slot = self._slot(proposal.request_id)
        assert self._proposal_results_host is not None and self._proposal_tile_maxima is not None
        rows = self._proposal_results_host[slot, : proposal.budget]
        tiles_nbytes = int(self._lm_head_top1_block_values.nbytes)
        maxima = np.empty((proposal.budget, tiles_nbytes // DType.FP32.itemsize), dtype=np.float32)
        for host, device_ptr in (
            (rows, proposal.result_ptr),
            (maxima, self._proposal_tile_maxima.ptr + slot * _NEXTN_TOP1_RESULT_CAPACITY * tiles_nbytes),
        ):
            self.runtime.memcpy_async(
                host_array_ptr(host), device_ptr, host.nbytes, HipMemcpyKind.DEVICE_TO_HOST, proposal.stream)
        self.runtime.stream_synchronize(proposal.stream)
        log_probability = -np.log(np.exp(maxima - rows["value"][:, None]).sum(axis=1)).sum()
        return int(rows["token"][-1]), float(np.exp(log_probability))

    def extend_device_proposal(
        self, proposal: Qwen35GGUFNextNDeviceProposal, *, last_token: int, extra: int,
    ) -> Qwen35GGUFNextNDeviceProposal | None:
        """Continue a finished proposal by ``extra`` drafts through a cached graph."""

        added = self._launch_graph_chain_device(
            proposal.request_id, int(last_token), proposal.root_position + proposal.budget,
            proposal.final_hidden, candidate_budget=int(extra), cached_only=False,
            start=proposal.budget,
        )
        if added is None:
            return None
        budget = proposal.budget + int(extra)
        return replace(
            added, root_token=proposal.root_token, root_position=proposal.root_position,
            budget=budget, result_ptr=proposal.result_ptr,
            result_nbytes=budget * _NEXTN_TOP1_RESULT_NBYTES,
            hidden_rows=Tensor.from_handle(
                proposal.hidden_rows.ptr, (budget, self.hidden_size), DType.BF16, Device("hip", 0)),
        )

    def materialize_device_proposal(
        self,
        proposal: Qwen35GGUFNextNDeviceProposal,
        *,
        token_ids: tuple[int, ...],
        top1_values: tuple[float, ...],
    ) -> tuple[Qwen35GGUFNextNStepResult, ...]:
        """Build the ordinary draft ABI after the target stream retires."""

        tokens = tuple(int(token) for token in token_ids)
        values = tuple(float(value) for value in top1_values)
        if len(tokens) != proposal.budget or len(values) != proposal.budget:
            raise RuntimeError("device proposal payload omitted a candidate row")
        if any(token < 0 or token >= self.vocab_size for token in tokens):
            raise RuntimeError("GGUF NextN proposal graph produced an invalid token id")
        if not np.all(np.isfinite(np.asarray(values, dtype=np.float32))):
            raise FloatingPointError("GGUF NextN proposal graph produced NaN or Inf")
        rows = []
        current_token = int(proposal.root_token)
        for depth, (next_token, logit) in enumerate(zip(tokens, values, strict=True)):
            rows.append(
                Qwen35GGUFNextNStepResult(
                    request_id=int(proposal.request_id),
                    input_token=current_token,
                    position=int(proposal.root_position) + depth,
                    token_id=next_token,
                    logit=logit,
                    hidden=(
                        proposal.final_hidden
                        if proposal.hidden_rows is None
                        else Tensor.from_handle(
                            proposal.hidden_rows.ptr
                            + depth
                            * proposal.final_hidden.shape[1]
                            * DType.BF16.itemsize,
                            (1, proposal.final_hidden.shape[1]),
                            DType.BF16,
                            proposal.hidden_rows.device,
                        )
                    ),
                    logits=None,
                )
            )
            current_token = next_token
        self._proposal_graph_last_status = "replay"
        return tuple(rows)

    def _run_exact_graph_chain(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        candidate_budget: int,
    ) -> tuple[Qwen35GGUFNextNStepResult, ...] | None:
        """Replay one exact device-chained proposal graph, or request eager fallback."""

        proposal = self._launch_graph_chain_device(
            request_id,
            token_id,
            position,
            target_hidden,
            candidate_budget=int(candidate_budget),
            cached_only=False,
        )
        if proposal is None:
            return None
        slot = self._slot(request_id)
        assert self._proposal_results_host is not None
        result_host = self._proposal_results_host[slot, : proposal.budget]
        self.runtime.memcpy_async(
            host_array_ptr(result_host),
            proposal.result_ptr,
            proposal.result_nbytes,
            HipMemcpyKind.DEVICE_TO_HOST,
            proposal.stream,
        )
        self.runtime.stream_synchronize(proposal.stream)
        return self.materialize_device_proposal(
            proposal,
            token_ids=tuple(int(value) for value in result_host["token"]),
            top1_values=tuple(float(value) for value in result_host["value"]),
        )

    def run_chain(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
        *,
        candidate_budget: int,
        return_logits: bool = False,
        allow_graph: bool = True,
    ) -> tuple[Qwen35GGUFNextNStepResult, ...]:
        """Run one candidate chain through the exact graph route or eager fallback."""

        budget = int(candidate_budget)
        if budget not in MTP_CHAIN_CANDIDATE_BUDGETS:
            allowed = ", ".join(str(value) for value in MTP_CHAIN_CANDIDATE_BUDGETS)
            raise ValueError(f"candidate_budget must be one of {allowed}")
        if self.closed or self.weights is None:
            raise RuntimeError("GGUF NextN executor is closed")
        if target_hidden.dtype != DType.BF16 or target_hidden.shape != (1, self.hidden_size):
            raise ValueError(f"target_hidden must be BF16 with shape (1, {self.hidden_size})")
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError("token_id is outside the GGUF vocabulary")
        if position < 0 or int(position) + budget > int(self.scratch.max_positions):
            raise ValueError("GGUF NextN proposal positions exceed cache capacity")
        if not return_logits and bool(allow_graph):
            graph_rows = self._run_exact_graph_chain(
                request_id,
                token_id,
                position,
                target_hidden,
                candidate_budget=budget,
            )
            if graph_rows is not None:
                return graph_rows
        rows = []
        current_token = int(token_id)
        current_hidden = target_hidden
        for depth in range(budget):
            result = self.run_step(
                int(request_id),
                current_token,
                int(position) + depth,
                current_hidden,
                return_logits=return_logits,
            )
            preserved_hidden = self._preserve_proposal_hidden(
                request_id,
                depth,
                result.hidden,
            )
            result = Qwen35GGUFNextNStepResult(
                request_id=result.request_id,
                input_token=result.input_token,
                position=result.position,
                token_id=result.token_id,
                logit=result.logit,
                hidden=preserved_hidden,
                logits=result.logits,
            )
            rows.append(result)
            current_token = int(result.token_id)
            current_hidden = result.hidden
        return tuple(rows)

    def _preserve_proposal_hidden(
        self,
        request_id: int,
        depth: int,
        hidden: Tensor,
    ) -> Tensor:
        if not hasattr(self, "_proposal_history_hidden"):
            return hidden
        slot = self._slot(request_id)
        index = slot * _NEXTN_TOP1_RESULT_CAPACITY + int(depth)
        if depth < 0 or depth >= _NEXTN_TOP1_RESULT_CAPACITY:
            raise ValueError("proposal hidden depth exceeds retained capacity")
        nbytes = self.hidden_size * DType.BF16.itemsize
        destination = self._proposal_history_hidden.ptr + index * nbytes
        self.runtime.memcpy(
            destination,
            hidden.ptr,
            nbytes,
            HipMemcpyKind.DEVICE_TO_DEVICE,
        )
        return Tensor.from_handle(
            destination,
            (1, self.hidden_size),
            DType.BF16,
            hidden.device,
        )

    def proposal_graph_contract(self) -> dict[str, object]:
        """Return compact exact-chain graph ownership and replay telemetry."""

        return {
            "eligible": self._proposal_target_hidden is not None,
            "budgets": list(_NEXTN_EXACT_CHAIN_GRAPH_BUDGETS),
            "max_context": int(self.scratch.max_positions),
            "graphs": len(self._proposal_graphs),
            "captures": int(self._proposal_graph_captures),
            "replays": int(self._proposal_graph_replays),
            "unavailable": [list(key) for key in sorted(self._proposal_graphs.failed_keys())],
            "last_status": self._proposal_graph_last_status,
            "last_error": self._proposal_graph_last_error,
            "lm_head_path": self.last_lm_head_path,
            "lm_head_mapped": bool(getattr(self, "_lm_head_top1_mapped", False)),
            "lm_head_score_vocab": int(
                getattr(self, "_lm_head_top1_vocab_size", self.vocab_size)
            ),
            "lm_head_full_vocab": self.vocab_size,
        }

    def _prime_prompt_rows_bulk(self, request_id: int, *, stream: int) -> None:
        """Materialize one request's prompt K/V with batched weight sweeps."""

        queued = self._prompt_prime_rows.get(int(request_id), {})
        positions = tuple(sorted(queued))
        if not positions:
            return
        if positions != tuple(range(positions[0], positions[0] + len(positions))):
            raise ValueError("bulk NextN prompt rows must be contiguous")
        buffers = (
            self._prompt_prime_tokens,
            self._prompt_prime_hidden,
            self._prompt_prime_embedding,
            self._prompt_prime_enorm,
            self._prompt_prime_hnorm,
            self._prompt_prime_fusion,
            self._prompt_prime_fused,
        )
        if any(buffer is None for buffer in buffers):
            raise RuntimeError("bulk NextN prompt buffers are unavailable")
        rows = len(positions)
        tokens = np.ascontiguousarray(
            [queued[position] for position in positions], dtype=np.int64
        )
        self._prompt_priming_staging.setdefault(int(request_id), []).append(tokens)
        self.runtime.memcpy_async(
            self._prompt_prime_tokens.ptr,
            host_array_ptr(tokens),
            tokens.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
            int(stream),
        )
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        slot = self._slot(int(request_id))
        hidden_ptr = (
            self._prompt_prime_hidden.ptr
            + (slot * self._prompt_prime_capacity + positions[0]) * hidden_nbytes
        )
        launch_gguf_embedding(
            self.weights.fallback("token_embedding"),
            self._prompt_prime_tokens.ptr,
            self._prompt_prime_embedding.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            stream=int(stream),
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            self._prompt_prime_embedding.ptr,
            self.weights.nextn("enorm").allocation().tensor.ptr,
            self._prompt_prime_enorm.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            stream=int(stream),
            runtime=self.runtime,
        )
        gguf_rmsnorm_bf16_f32_weight(
            hidden_ptr,
            self.weights.nextn("hnorm").allocation().tensor.ptr,
            self._prompt_prime_hnorm.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            eps=self.weights.config.rms_norm_eps,
            stream=int(stream),
            runtime=self.runtime,
        )
        for row in range(rows):
            destination = self._prompt_prime_fusion.ptr + row * 2 * hidden_nbytes
            self.runtime.memcpy_async(
                destination,
                self._prompt_prime_enorm.ptr + row * hidden_nbytes,
                hidden_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                int(stream),
            )
            self.runtime.memcpy_async(
                destination + hidden_nbytes,
                self._prompt_prime_hnorm.ptr + row * hidden_nbytes,
                hidden_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                int(stream),
            )
        launch_gguf_linear(
            self.weights.nextn("eh_proj"),
            self._prompt_prime_fusion.ptr,
            self._prompt_prime_fused.ptr,
            rows=rows,
            in_features=2 * self.hidden_size,
            out_features=self.hidden_size,
            stream=int(stream),
            runtime=self.runtime,
        )
        self._batch_session.prime_hidden_sequence_kv(
            self._prompt_prime_fused.ptr,
            session=self._batch_sessions[slot],
            positions=positions,
            stream=int(stream),
        )
        self._publish_batch_consumed_positions(
            (int(request_id),), (positions[-1],)
        )

    def _run_queued_prompt_rows(self, request_id: int, *, stream: int) -> None:
        self._prime_prompt_rows_bulk(request_id, stream=stream)
        self._prompt_prime_rows.pop(request_id, None)

    def _prompt_prime_scratch(self) -> "_NextNPromptPrimeScratch":
        """Allocate the bounded row workspace on the first batched prompt."""

        scratch = self._prompt_prime_workspace
        if scratch is None:
            slot_zero = self._singleton_slot_scratch(0)
            scratch = _NextNPromptPrimeScratch.allocate(
                self.runner,
                slot_zero.block_table_tensor,
                max_positions=int(self.scratch.max_positions),
                block_size=int(self.scratch.block_size),
                cos_table=self.scratch.cos_table,
                sin_table=self.scratch.sin_table,
                runtime=self.runtime,
            )
            self._prompt_prime_workspace = scratch
            self._buffers = (*self._buffers, *scratch.buffers)
        return scratch

    def _append_prompt_kv_rows(
        self,
        request_id: int,
        tokens: np.ndarray,
        *,
        start: int,
        target_hidden_ptr: int,
        stream: int,
    ) -> None:
        """Append one bounded run of prompt K/V rows with batched projections.

        A discarded prompt prediction needs no attention, FFN or head, so the
        rows of a run are independent of each other.
        """

        if self.weights is None:
            raise RuntimeError("GGUF NextN executor is closed")
        rows = int(tokens.size)
        workspace = self._prompt_prime_scratch()
        cast_library = self.runner._cast_library()
        token_host = np.array(tokens, dtype=np.int64)
        position_host = np.arange(start, start + rows, dtype=np.int64)
        staging = self._prompt_priming_staging.setdefault(request_id, [])
        for destination, host in (
            (workspace.tokens, token_host),
            (workspace.positions, position_host),
        ):
            staging.append(host)
            self.runtime.memcpy_async(
                destination.ptr,
                host_array_ptr(host),
                host.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
                stream,
            )
        launch_gguf_embedding(
            self.weights.fallback("token_embedding"),
            workspace.tokens.ptr,
            workspace.embedding.ptr,
            rows=rows,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            stream=stream,
            runtime=self.runtime,
        )
        for column, (source, norm_name) in enumerate(
            ((workspace.embedding.ptr, "enorm"), (target_hidden_ptr, "hnorm"))
        ):
            gguf_rmsnorm_bf16_f32_weight(
                source,
                self.weights.nextn(norm_name).allocation().tensor.ptr,
                workspace.norm.ptr,
                rows=rows,
                hidden_size=self.hidden_size,
                eps=self.weights.config.rms_norm_eps,
                stream=stream,
                runtime=self.runtime,
            )
            bf16_copy_strided_rows(
                workspace.norm.ptr,
                workspace.fusion.ptr,
                rows,
                self.hidden_size,
                2 * self.hidden_size,
                column * self.hidden_size,
                stream=stream,
                library=cast_library,
                runtime=self.runtime,
            )
        launch_gguf_linear(
            self.weights.nextn("eh_proj"),
            workspace.fusion.ptr,
            workspace.fused.ptr,
            rows=rows,
            in_features=2 * self.hidden_size,
            out_features=self.hidden_size,
            stream=stream,
            runtime=self.runtime,
        )
        key_cache, value_cache = self._singleton_slot_scratch(
            self._slot(request_id)
        ).full_cache(0)
        self.runner.append_full_attention_kv_rows(
            0,
            workspace.fused.ptr,
            workspace.for_rows(
                start, rows, key_cache=key_cache, value_cache=value_cache
            ),
            stream=stream,
        )

    def enqueue_prompt_rows(
        self,
        request_id: int,
        token_ids: tuple[int, ...],
        *,
        position_start: int,
        target_hidden_base_ptr: int,
        hidden_stride_bytes: int,
        stream: int = 0,
    ) -> None:
        """Append exact prompt rows without scoring discarded draft logits.

        Tokens and position metadata are enqueued on the target prefill stream.
        The caller keeps the target-hidden source live until these consumers
        retire; :class:`_StreamingNextNPromptSink` does so by inserting every
        append before target prefill reuses its chunk buffers.
        """

        request_id = int(request_id)
        tokens = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        start = int(position_start)
        base_ptr = int(target_hidden_base_ptr)
        stride = int(hidden_stride_bytes)
        stream = int(stream)
        if tokens.size <= 0:
            raise ValueError("NextN prompt priming requires at least one token")
        if start < 0 or start + int(tokens.size) > int(self.scratch.max_positions):
            raise ValueError("NextN prompt priming positions exceed cache capacity")
        if base_ptr <= 0:
            raise ValueError("NextN prompt priming requires a device hidden pointer")
        hidden_nbytes = self.hidden_size * DType.BF16.itemsize
        if stride < hidden_nbytes:
            raise ValueError("NextN prompt priming hidden stride is smaller than one row")
        if getattr(self, "_bulk_prompt_prime", False):
            if self._prompt_prime_hidden is None:
                raise RuntimeError("bulk NextN prompt hidden storage is unavailable")
            slot = self._slot(request_id)
            queued = self._prompt_prime_rows.setdefault(request_id, {})
            for row, token in enumerate(tokens.tolist()):
                position = start + row
                previous = queued.get(position)
                if previous is not None and previous != int(token):
                    raise ValueError("conflicting bulk NextN prompt token at one position")
                queued[position] = int(token)
                destination = (
                    self._prompt_prime_hidden.ptr
                    + (slot * self._prompt_prime_capacity + position) * hidden_nbytes
                )
                self.runtime.memcpy_async(
                    destination,
                    base_ptr + row * stride,
                    hidden_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    stream,
                )
            return
        if self._proposal_graph_runtime_library is None:
            self._proposal_graph_runtime_library = build_runtime_state(
                load=True,
                compiler_version=self.compiler_version,
                require_cached=self.require_cached_build,
            )
        runtime_library = self._proposal_graph_runtime_library
        slot = self._slot(request_id)
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        if int(tokens.size) > 1 and stride == hidden_nbytes:
            for offset in range(0, int(tokens.size), _NEXTN_PROMPT_PRIME_ROWS):
                self._append_prompt_kv_rows(
                    request_id,
                    tokens[offset : offset + _NEXTN_PROMPT_PRIME_ROWS],
                    start=start + offset,
                    target_hidden_ptr=base_ptr + offset * hidden_nbytes,
                    stream=stream,
                )
            last = start + int(tokens.size) - 1
            slot_scratch.position_host[0] = last
            slot_scratch.context_host[0] = last + 1
            set_decode_position_i64(
                slot_scratch.position_buf.ptr,
                slot_scratch.context_buf.ptr,
                last,
                stream=stream,
                library=runtime_library,
                runtime=self.runtime,
            )
            self._set_batch_session_position(slot, last + 1)
            return
        token_ptr = self._token_buf.ptr + slot * DType.INT64.itemsize
        self._prompt_priming_staging.setdefault(request_id, []).append(tokens)
        token_host_ptr = host_array_ptr(tokens)

        for row, token in enumerate(tokens.tolist()):
            position = start + row
            self.runtime.memcpy_async(
                token_ptr,
                token_host_ptr + row * DType.INT64.itemsize,
                DType.INT64.itemsize,
                HipMemcpyKind.HOST_TO_DEVICE,
                stream,
            )
            slot_scratch.position_host[0] = position
            slot_scratch.context_host[0] = position + 1
            set_decode_position_i64(
                slot_scratch.position_buf.ptr,
                slot_scratch.context_buf.ptr,
                position,
                stream=stream,
                library=runtime_library,
                runtime=self.runtime,
            )
            self._run_block(
                request_id,
                int(token),
                position,
                Tensor.from_handle(
                    base_ptr + row * stride,
                    (1, self.hidden_size),
                    DType.BF16,
                    Device("hip", 0),
                ),
                stream=stream,
                token_ready=True,
                position_ready=True,
                kv_write_only=True,
            )
        # _run_block is the state-mutating primitive; unlike run_step/batch it
        # intentionally omits scoring and cursor publication. Publish the final
        # request cursor once after the full enqueued span so physical proposal
        # validates against the same exact prompt timeline as C1.
        self._set_batch_session_position(slot, start + int(tokens.size))

    def finish_prompt_priming(
        self,
        request_id: int,
        *,
        stream: int = 0,
        synchronize: bool = False,
    ) -> None:
        """Release host staging after the target-owned completion boundary."""

        request_id = int(request_id)
        if getattr(self, "_bulk_prompt_prime", False):
            self._run_queued_prompt_rows(request_id, stream=int(stream))
        if synchronize:
            self.runtime.stream_synchronize(int(stream))
        self._prompt_priming_staging.pop(request_id, None)

    def advance_state_only(
        self,
        request_id: int,
        token_id: int,
        position: int,
        target_hidden: Tensor,
    ) -> Qwen35GGUFNextNStateAdvance:
        """Consume an accepted tail without computing its discarded prediction."""

        self._run_block(
            request_id,
            token_id,
            position,
            target_hidden,
            kv_write_only=True,
        )
        slots = getattr(self, "_request_slots", None)
        if slots is not None:
            slot = self._slot(request_id)
            self._set_batch_session_position(slot, int(position) + 1)
        self.runtime.device_synchronize()
        return Qwen35GGUFNextNStateAdvance(
            request_id=int(request_id),
            input_token=int(token_id),
            position=int(position),
        )

    def advance_state_only_device(
        self,
        request_id: int,
        token_id: Tensor,
        position: int,
        target_hidden: Tensor,
    ) -> None:
        """Consume one device-resident accepted ID without reading it to host."""

        if (
            token_id.dtype != DType.INT32
            or token_id.shape != (1,)
            or token_id.device.kind != "hip"
        ):
            raise ValueError("device NextN token must be one HIP INT32 scalar")
        slot = self._slot(request_id)
        copy_i32_to_i64(
            token_id.ptr,
            self._token_buf.ptr + slot * DType.INT64.itemsize,
            1,
            library=self._batch_session._runtime_state_library,
            runtime=self.runtime,
        )
        self._run_block(
            int(request_id),
            0,
            int(position),
            target_hidden,
            token_ready=True,
            kv_write_only=True,
        )
        self._set_batch_session_position(slot, int(position) + 1)
        self.runtime.device_synchronize()

    def capture_request_root_state(self, request_id: int) -> None:
        """Persist the exact provider state/cursor immediately after its root."""

        rid = int(request_id)
        slot = self._request_slots.get(rid)
        if slot is None:
            raise ValueError("GGUF NextN root snapshot requires an active request")
        owner_states = (
            *self.scratch.layer_conv_states,
            *self.scratch.layer_recurrent_states,
        )
        for state, snapshot in zip(
            owner_states,
            self._provider_root_state_snapshots,
            strict=True,
        ):
            if state is None or snapshot is None:
                continue
            row_nbytes, remainder = divmod(int(state.nbytes), self.max_requests)
            if remainder:
                raise ValueError("GGUF NextN root snapshot state is not slot-major")
            self.runtime.memcpy(
                int(snapshot.ptr) + int(slot) * row_nbytes,
                int(state.ptr) + int(slot) * row_nbytes,
                row_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        consumed_position = int(slot_scratch.position_host[0])
        context_length = int(slot_scratch.context_host[0])
        if context_length != consumed_position + 1:
            raise RuntimeError(
                "GGUF NextN after-root snapshot cursor is inconsistent"
            )
        self._provider_root_state_metadata[rid] = (
            int(slot),
            consumed_position,
            context_length,
        )

    def restore_request_root_state(self, request_id: int) -> None:
        """Commit the captured after-root provider state without model replay."""

        rid = int(request_id)
        metadata = self._provider_root_state_metadata.get(rid)
        slot = self._request_slots.get(rid)
        if metadata is None or slot is None or int(metadata[0]) != int(slot):
            raise RuntimeError("GGUF NextN after-root snapshot is unavailable")
        owner_states = (
            *self.scratch.layer_conv_states,
            *self.scratch.layer_recurrent_states,
        )
        for state, snapshot in zip(
            owner_states,
            self._provider_root_state_snapshots,
            strict=True,
        ):
            if state is None or snapshot is None:
                continue
            row_nbytes, remainder = divmod(int(state.nbytes), self.max_requests)
            if remainder:
                raise ValueError("GGUF NextN root snapshot state is not slot-major")
            self.runtime.memcpy(
                int(state.ptr) + int(slot) * row_nbytes,
                int(snapshot.ptr) + int(slot) * row_nbytes,
                row_nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        _slot, consumed_position, context_length = metadata
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        slot_scratch.position_host[0] = int(consumed_position)
        slot_scratch.context_host[0] = int(context_length)
        self._set_batch_session_position(slot, int(context_length))
        copy_host_array_to_device(
            slot_scratch.position_buf,
            slot_scratch.position_host,
            slot_scratch.position_host.nbytes,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            slot_scratch.context_buf,
            slot_scratch.context_host,
            slot_scratch.context_host.nbytes,
            runtime=self.runtime,
        )

    def capture_request_checkpoint(
        self,
        request_id: int,
    ) -> Qwen35GGUFNextNRequestCheckpoint:
        """Snapshot mutable Conv/GDN state and logical cursor before proposal."""

        rid = int(request_id)
        slot = self._request_slots.get(rid)
        if slot is None:
            raise ValueError("GGUF NextN checkpoint requires an active request")
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        live_states = tuple(
            state
            for pair in zip(
                slot_scratch.layer_conv_states,
                slot_scratch.layer_recurrent_states,
                strict=True,
            )
            for state in pair
            if state is not None
        )
        allocated: list[DeviceBuffer] = []
        try:
            pairs: list[tuple[DeviceBuffer, DeviceBuffer]] = []
            for state in live_states:
                backup = malloc(int(state.nbytes), runtime=self.runtime)
                allocated.append(backup)
                self.runtime.memcpy(
                    backup.ptr,
                    state.ptr,
                    state.nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                pairs.append((state, backup))
        except BaseException:
            for backup in reversed(allocated):
                free(backup, runtime=self.runtime)
            raise
        # Scratch records the last consumed position; batch sessions record
        # the next input. Restore must not increment that cursor a second time.
        logical_position = int(slot_scratch.position_host[0])
        return Qwen35GGUFNextNRequestCheckpoint(
            request_id=rid,
            slot=int(slot),
            state_pairs=tuple(pairs),
            position=logical_position,
            context_length=int(slot_scratch.context_host[0]),
        )

    def restore_request_checkpoint(
        self,
        checkpoint: Qwen35GGUFNextNRequestCheckpoint,
    ) -> None:
        """Restore provider state/cursor and leave rejected KV suffix invisible."""

        if checkpoint.released:
            raise RuntimeError("GGUF NextN checkpoint is released")
        slot = self._request_slots.get(int(checkpoint.request_id))
        if slot != int(checkpoint.slot):
            raise RuntimeError("GGUF NextN checkpoint slot ownership changed")
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        for state, backup in checkpoint.state_pairs:
            self.runtime.memcpy(
                state.ptr,
                backup.ptr,
                state.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        slot_scratch.position_host[0] = int(checkpoint.position)
        slot_scratch.context_host[0] = int(checkpoint.context_length)
        # The session cursor is the *next* position to consume, which is the
        # consumed count, not the last consumed position.
        self._set_batch_session_position(slot, int(checkpoint.context_length))
        copy_host_array_to_device(
            slot_scratch.position_buf,
            slot_scratch.position_host,
            slot_scratch.position_host.nbytes,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            slot_scratch.context_buf,
            slot_scratch.context_host,
            slot_scratch.context_host.nbytes,
            runtime=self.runtime,
        )

    def release_request_checkpoint(
        self,
        checkpoint: Qwen35GGUFNextNRequestCheckpoint,
    ) -> None:
        if checkpoint.released:
            return
        for _state, backup in reversed(checkpoint.state_pairs):
            free(backup, runtime=self.runtime)
        checkpoint.released = True

    def _slot_state_buffers(self, slot_scratch: Any) -> tuple[DeviceBuffer, ...]:
        """This slot's mutable Conv/GDN state buffers, in layer-major order.

        The same ordering rule ``capture_request_checkpoint`` uses, so a backup
        taken from one slot can be written into another slot's live states by
        position rather than by identity.
        """

        return tuple(
            state
            for pair in zip(
                slot_scratch.layer_conv_states,
                slot_scratch.layer_recurrent_states,
                strict=True,
            )
            for state in pair
            if state is not None
        )

    def _cache_row_strides(
        self,
        source: DeviceBuffer,
        *,
        physical_slots: int,
        max_positions: int,
    ) -> tuple[int, int]:
        """Split one packed KV cache buffer into slot stride and row stride."""

        slot_nbytes, remainder = divmod(int(source.nbytes), int(physical_slots))
        if remainder:
            raise ValueError("GGUF NextN prefix checkpoint KV slot layout mismatch")
        row_nbytes, remainder = divmod(int(slot_nbytes), int(max_positions))
        if remainder:
            raise ValueError("GGUF NextN prefix checkpoint KV position layout mismatch")
        return slot_nbytes, row_nbytes

    def snapshot_prefix_state(
        self,
        request_id: int,
        *,
        prefix_len: int,
        boundary_hidden: DeviceBuffer | None = None,
    ) -> Qwen35GGUFNextNPrefixCheckpoint:
        """Copy this request's provider state at a prefix boundary into a blob.

        The provider cursor must already be at ``prefix_len``: the recurrent
        state is current state, not history, so a snapshot taken later would
        describe a later position. The priming walk visits every position in
        order, which is what makes a block-aligned boundary reachable -- the
        caller snapshots on the iteration that brings the cursor to it.

        ``boundary_hidden`` is the hidden row the walk has just staged for the
        token at ``prefix_len`` (the row for position ``prefix_len - 1``); it is
        what a restore hands the first draft step. It is optional so the
        KV/recurrent half can be captured and tested on its own.

        The prefix KV is copied into owned host byte arrays rather than into
        device buffers, so a checkpoint costs host memory instead of the device
        memory the request needs to finish.
        """

        rid = int(request_id)
        slot = self._request_slots.get(rid)
        if slot is None:
            raise ValueError("GGUF NextN prefix snapshot requires an active request")
        length = int(prefix_len)
        if length <= 0:
            raise ValueError("GGUF NextN prefix snapshot requires a positive prefix")
        if getattr(self, "_bulk_prompt_prime", False) and rid in self._prompt_prime_rows:
            # Bulk priming only queues the prompt rows. The cursor and K/V reach the
            # boundary once they have run, which needs their hidden rows to have landed.
            self.runtime.device_synchronize()
            self._run_queued_prompt_rows(rid, stream=0)
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        # The host mirrors are (last consumed position, consumed count), the same
        # pair ``capture_request_checkpoint`` and the after-root snapshot read,
        # so a prefix of ``length`` is consumed == length with the last consumed
        # position one behind it.
        consumed_position = int(slot_scratch.position_host[0])
        context_length = int(slot_scratch.context_host[0])
        if context_length != consumed_position + 1:
            raise RuntimeError(
                "GGUF NextN prefix snapshot cursor is inconsistent: "
                f"position={consumed_position} context={context_length}"
            )
        if context_length != length:
            raise ValueError(
                "GGUF NextN prefix snapshot requires the cursor at the boundary: "
                f"consumed={context_length} boundary={length}"
            )
        max_positions = int(slot_scratch.max_positions)
        if length > max_positions:
            raise ValueError(
                "GGUF NextN prefix snapshot exceeds the provider window: "
                f"prefix={length} max_positions={max_positions}"
            )
        physical_slots = int(getattr(self.scratch, "slot_count", 1))
        hidden_size = int(getattr(slot_scratch, "hidden_size", 0))
        keys: list[np.ndarray | None] = []
        values: list[np.ndarray | None] = []
        backups: list[DeviceBuffer] = []
        boundary: DeviceBuffer | None = None
        try:
            if boundary_hidden is not None:
                boundary = malloc(int(boundary_hidden.nbytes), runtime=self.runtime)
                self.runtime.memcpy(
                    int(boundary.ptr),
                    int(boundary_hidden.ptr),
                    int(boundary_hidden.nbytes),
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            for state in self._slot_state_buffers(slot_scratch):
                backup = malloc(int(state.nbytes), runtime=self.runtime)
                backups.append(backup)
                self.runtime.memcpy(
                    int(backup.ptr),
                    int(state.ptr),
                    int(state.nbytes),
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            for key_cache, value_cache in zip(
                slot_scratch.full_key_caches,
                slot_scratch.full_value_caches,
                strict=True,
            ):
                for source, destination in ((key_cache, keys), (value_cache, values)):
                    if source is None:
                        destination.append(None)
                        continue
                    slot_nbytes, row_nbytes = self._cache_row_strides(
                        source,
                        physical_slots=physical_slots,
                        max_positions=max_positions,
                    )
                    # Preserve the slot's prefix bytes without another device KV.
                    nbytes = length * row_nbytes
                    host = np.empty((nbytes,), dtype=np.uint8)
                    copy_device_to_host(
                        host_array_ptr(host),
                        DeviceBuffer(int(source.ptr) + slot * slot_nbytes, nbytes),
                        nbytes,
                        runtime=self.runtime,
                    )
                    destination.append(host)
        except BaseException:
            # Only the device allocations need unwinding; host byte arrays are
            # owned by this call and go away with it.
            for backup in reversed(backups):
                free(backup, runtime=self.runtime)
            if boundary is not None:
                free(boundary, runtime=self.runtime)
            raise
        return Qwen35GGUFNextNPrefixCheckpoint(
            prefix_len=length,
            hidden_size=hidden_size,
            key_buffers=tuple(keys),
            value_buffers=tuple(values),
            state_backups=tuple(backups),
            boundary_hidden=boundary,
            position=consumed_position,
            context_length=context_length,
        )

    def restore_prefix_state(
        self,
        checkpoint: Qwen35GGUFNextNPrefixCheckpoint,
        request_id: int,
    ) -> None:
        """Write a portable checkpoint into this request's provider slot.

        Unlike ``restore_request_checkpoint`` this crosses requests: the blob is
        content, not slot ownership, so the destination may be any slot whose
        window covers the prefix. The caller owns the target-side half -- the
        boundary hidden row it must publish as the row that produced the last
        prefix token -- because that is target state, not provider state.

        The destination layout is validated before anything is written, so a
        layout or size mismatch leaves the destination slot untouched. The host
        KV bytes are uploaded into this request's slot slice.
        """

        if checkpoint.released:
            raise RuntimeError("GGUF NextN prefix checkpoint is released")
        rid = int(request_id)
        slot = self._slot(rid)
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        max_positions = int(slot_scratch.max_positions)
        if checkpoint.prefix_len > max_positions:
            raise ValueError(
                "GGUF NextN prefix checkpoint exceeds the destination window: "
                f"prefix={checkpoint.prefix_len} max_positions={max_positions}"
            )
        physical_slots = int(getattr(self.scratch, "slot_count", 1))
        live_states = self._slot_state_buffers(slot_scratch)
        if len(live_states) != len(checkpoint.state_backups):
            raise ValueError("GGUF NextN prefix checkpoint state layout mismatch")
        for state, backup in zip(live_states, checkpoint.state_backups, strict=True):
            if int(state.nbytes) != int(backup.nbytes):
                raise ValueError("GGUF NextN prefix checkpoint state size mismatch")
        uploads: list[tuple[DeviceBuffer, np.ndarray, int]] = []
        for sources, caches in (
            (checkpoint.key_buffers, slot_scratch.full_key_caches),
            (checkpoint.value_buffers, slot_scratch.full_value_caches),
        ):
            for source, cache in zip(sources, caches, strict=True):
                if (source is None) != (cache is None):
                    raise ValueError("GGUF NextN prefix checkpoint KV layout mismatch")
                if source is None or cache is None:
                    continue
                host = _prefix_kv_host_bytes(source)
                slot_nbytes, row_nbytes = self._cache_row_strides(
                    cache,
                    physical_slots=physical_slots,
                    max_positions=max_positions,
                )
                nbytes = checkpoint.prefix_len * row_nbytes
                if int(host.nbytes) != nbytes:
                    raise ValueError(
                        "GGUF NextN prefix checkpoint KV row size mismatch: "
                        f"host={int(host.nbytes)} destination={nbytes}"
                    )
                uploads.append(
                    (
                        DeviceBuffer(int(cache.ptr) + slot * slot_nbytes, nbytes),
                        host,
                        nbytes,
                    )
                )
        for state, backup in zip(live_states, checkpoint.state_backups, strict=True):
            self.runtime.memcpy(
                int(state.ptr),
                int(backup.ptr),
                int(state.nbytes),
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        for destination, host, nbytes in uploads:
            copy_host_array_to_device(
                destination,
                host,
                nbytes,
                runtime=self.runtime,
            )
        slot_scratch.position_host[0] = int(checkpoint.position)
        slot_scratch.context_host[0] = int(checkpoint.context_length)
        self._set_batch_session_position(slot, int(checkpoint.context_length))
        copy_host_array_to_device(
            slot_scratch.position_buf,
            slot_scratch.position_host,
            slot_scratch.position_host.nbytes,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            slot_scratch.context_buf,
            slot_scratch.context_host,
            slot_scratch.context_host.nbytes,
            runtime=self.runtime,
        )

    def release_prefix_state(
        self,
        checkpoint: Qwen35GGUFNextNPrefixCheckpoint,
    ) -> None:
        """Release a portable checkpoint. Idempotent, like the request-local one.

        Only the state backups and the boundary row hold device memory. The host
        KV arrays are dropped from the checkpoint here rather than left for the
        garbage collector, so a long-context blob stops holding host RAM as soon
        as the store evicts it.
        """

        if checkpoint.released:
            return
        for backup in reversed(checkpoint.state_backups):
            free(backup, runtime=self.runtime)
        if checkpoint.boundary_hidden is not None:
            free(checkpoint.boundary_hidden, runtime=self.runtime)
        checkpoint.key_buffers = ()
        checkpoint.value_buffers = ()
        checkpoint.released = True

    def clone_request_state(
        self,
        source_request_id: int,
        destination_request_id: int,
    ) -> None:
        """Clone exact provider state into a distinct request-owned slot."""

        source_id = int(source_request_id)
        destination_id = int(destination_request_id)
        if source_id == destination_id:
            raise ValueError("NextN clone source and destination must differ")
        source_slot = self._request_slots.get(source_id)
        if source_slot is None:
            raise ValueError("NextN clone source request is not active")
        destination_slot = self._slot(destination_id)
        if destination_slot == source_slot:
            raise RuntimeError("NextN clone requires distinct request slots")
        source = self.scratch.for_slot(source_slot, span_role="decode")
        destination = self.scratch.for_slot(destination_slot, span_role="decode")
        for source_pair, destination_pair in zip(
            zip(source.layer_conv_states, source.layer_recurrent_states, strict=True),
            zip(
                destination.layer_conv_states,
                destination.layer_recurrent_states,
                strict=True,
            ),
            strict=True,
        ):
            for origin, target in zip(source_pair, destination_pair, strict=True):
                if (origin is None) != (target is None):
                    raise ValueError("NextN clone state layout mismatch")
                if origin is None:
                    continue
                if int(origin.nbytes) != int(target.nbytes):
                    raise ValueError("NextN clone state size mismatch")
                self.runtime.memcpy(
                    target.ptr,
                    origin.ptr,
                    origin.nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
        position = int(source.position_host[0])
        context = int(source.context_host[0])
        if context != position + 1:
            raise RuntimeError("NextN clone source cursor is inconsistent")
        physical_slots = int(getattr(self.scratch, "slot_count", 1))
        max_positions = int(source.max_positions)
        visible_rows = min(context, max_positions)
        for source_pair, destination_pair in zip(
            zip(source.full_key_caches, source.full_value_caches, strict=True),
            zip(
                destination.full_key_caches,
                destination.full_value_caches,
                strict=True,
            ),
            strict=True,
        ):
            for origin, target in zip(source_pair, destination_pair, strict=True):
                if (origin is None) != (target is None):
                    raise ValueError("NextN clone KV layout mismatch")
                if origin is None:
                    continue
                slot_nbytes, remainder = divmod(int(origin.nbytes), physical_slots)
                if remainder or int(target.nbytes) != int(origin.nbytes):
                    raise ValueError("NextN clone KV slot layout mismatch")
                row_nbytes, remainder = divmod(slot_nbytes, max_positions)
                if remainder:
                    raise ValueError("NextN clone KV position layout mismatch")
                self.runtime.memcpy(
                    int(target.ptr) + destination_slot * slot_nbytes,
                    int(origin.ptr) + source_slot * slot_nbytes,
                    visible_rows * row_nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
        destination.position_host[0] = position
        destination.context_host[0] = context
        self._set_batch_session_position(destination_slot, context)
        copy_host_array_to_device(
            destination.position_buf,
            destination.position_host,
            destination.position_host.nbytes,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            destination.context_buf,
            destination.context_host,
            destination.context_host.nbytes,
            runtime=self.runtime,
        )
        metadata = self._provider_root_state_metadata.get(source_id)
        if metadata is not None:
            self._provider_root_state_metadata[destination_id] = (
                destination_slot,
                int(metadata[1]),
                int(metadata[2]),
            )
        self.runtime.device_synchronize()

    def request_state_fingerprint(self, request_id: int) -> dict[str, object]:
        """Return exact visible provider state/KV/cursor hashes for gates."""

        rid = int(request_id)
        slot = self._request_slots.get(rid)
        if slot is None:
            raise ValueError("GGUF NextN fingerprint requires an active request")
        slot_scratch = self.scratch.for_slot(slot, span_role="decode")
        self.runtime.device_synchronize()

        def read_digest(buffer, *, nbytes: int | None = None) -> tuple[str, int]:
            count = int(buffer.nbytes if nbytes is None else nbytes)
            host = np.empty((count,), dtype=np.uint8)
            copy_device_to_host(
                host_array_ptr(host),
                DeviceBuffer(int(buffer.ptr), count),
                count,
                runtime=self.runtime,
            )
            return hashlib.sha256(host.tobytes()).hexdigest(), count

        state_hash = hashlib.sha256()
        state_bytes = 0
        for pair in zip(
            slot_scratch.layer_conv_states,
            slot_scratch.layer_recurrent_states,
            strict=True,
        ):
            for state in pair:
                if state is None:
                    continue
                digest, count = read_digest(state)
                state_hash.update(bytes.fromhex(digest))
                state_bytes += count
        context = int(slot_scratch.context_host[0])
        max_positions = int(slot_scratch.max_positions)
        visible_rows = min(max(0, context), max_positions)
        kv_hash = hashlib.sha256()
        kv_bytes = 0
        physical_slots = int(getattr(self.scratch, "slot_count", 1))
        if physical_slots <= 0:
            raise RuntimeError("GGUF NextN KV cache has no physical slots")
        for pair in zip(
            slot_scratch.full_key_caches,
            slot_scratch.full_value_caches,
            strict=True,
        ):
            for cache in pair:
                if cache is None:
                    continue
                slot_nbytes, remainder = divmod(int(cache.nbytes), physical_slots)
                if remainder or slot_nbytes % max_positions:
                    raise RuntimeError("GGUF NextN KV cache is not slot/position divisible")
                count = visible_rows * (slot_nbytes // max_positions)
                if count <= 0:
                    continue
                slot_cache = DeviceBuffer(
                    int(cache.ptr) + int(slot) * slot_nbytes,
                    slot_nbytes,
                )
                digest, count = read_digest(slot_cache, nbytes=count)
                kv_hash.update(bytes.fromhex(digest))
                kv_bytes += count
        return {
            "request_id": rid,
            "slot": int(slot),
            "position": int(slot_scratch.position_host[0]),
            "context_length": context,
            "state_sha256": state_hash.hexdigest(),
            "state_bytes": state_bytes,
            "visible_kv_sha256": kv_hash.hexdigest(),
            "visible_kv_bytes": kv_bytes,
        }

    def reset_request(self, request_id: int) -> None:
        self._provider_root_state_metadata.pop(int(request_id), None)
        staging = getattr(self, "_prompt_priming_staging", None)
        if staging is not None:
            staging.pop(int(request_id), None)
        queued = getattr(self, "_prompt_prime_rows", None)
        if queued is not None:
            queued.pop(int(request_id), None)
        slot = self._request_slots.get(int(request_id))
        if slot is None:
            return
        self.scratch.for_slot(slot).zero_states(self.runtime)
        self._set_batch_session_position(slot, 0)

    def release_request(self, request_id: int) -> None:
        request_id = int(request_id)
        self.reset_request(request_id)
        self._prompt_priming_staging.pop(request_id, None)
        self._prompt_prime_rows.pop(request_id, None)
        self._request_slots.pop(request_id, None)

    def close(self) -> None:
        """Release every owned resource, then raise any unresolved failure.

        The first call attempts graphs, buffers, sessions and weights even when an
        earlier release fails. A later call retries only provider handles the
        runtime refused, because every other resource was already released.
        """

        if self.closed:
            failures = self._retry_proposal_graph_partials()
            self._proposal_graphs.retry_closes()
            self._raise_cleanup_failures(failures)
            return
        self.closed = True
        failures: list[BaseException] = self._retry_proposal_graph_partials()
        # Every cached chain is released even if one release fails; the cache
        # retains the handles and its true failure count.
        self._retire_proposal_graphs(reason="executor_closed")
        self._prompt_priming_staging.clear()
        self._prompt_prime_rows.clear()
        for buffer in reversed(self._buffers):
            try:
                free(buffer, runtime=self.runtime)
            except BaseException as error:  # noqa: BLE001 - release every buffer
                error.add_note("GGUF NextN executor cleanup: buffer free")
                failures.append(error)
        for name, closer in (
            ("batch session", self._batch_session.close),
            ("runner", self.runner.close),
        ):
            try:
                closer()
            except BaseException as error:  # noqa: BLE001 - release every owner
                error.add_note(f"GGUF NextN executor cleanup: {name}")
                failures.append(error)
        if self.weights is not None and self._owns_weights:
            try:
                self.weights.free(runtime=self.runtime)
            except BaseException as error:  # noqa: BLE001 - release every weight
                error.add_note("GGUF NextN executor cleanup: weights")
                failures.append(error)
        self.weights = None
        self._raise_cleanup_failures(failures)

    def __enter__(self) -> "Qwen35GGUFNextNExecutor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except BaseException as cleanup:
            if exc is None:
                raise
            # An in-flight exception stays primary; the cleanup failure rides
            # along instead of replacing it.
            exc.add_note(f"GGUF NextN executor cleanup: {describe_failure(cleanup)}")


class Qwen35GGUFNextNDraftProvider:
    """Target-attached NextN DraftModel provider emitting candidate-only rows."""

    def __init__(
        self,
        executor: Qwen35GGUFNextNStepExecutor,
        *,
        pad_token_id: int = 0,
        owns_executor: bool = False,
    ) -> None:
        self.executor = executor
        self.pad_token_id = int(pad_token_id)
        self.owns_executor = bool(owns_executor)
        self.last_results: dict[int, tuple[Qwen35GGUFNextNStepResult, ...]] = {}
        if self.pad_token_id < 0:
            raise ValueError("pad_token_id must be non-negative")

    @classmethod
    def from_model(
        cls,
        model: str | Path,
        *,
        pad_token_id: int = 0,
        **executor_kwargs,
    ) -> "Qwen35GGUFNextNDraftProvider":
        return cls(
            Qwen35GGUFNextNExecutor(model, **executor_kwargs),
            pad_token_id=pad_token_id,
            owns_executor=True,
        )

    def propose(
        self,
        context: MtpProposalContext,
        *,
        candidate_budget: int,
        return_logits: bool = False,
        allow_graph: bool = True,
    ) -> DraftBatch:
        budget = int(candidate_budget)
        if budget not in MTP_CHAIN_CANDIDATE_BUDGETS:
            allowed = ", ".join(str(value) for value in MTP_CHAIN_CANDIDATE_BUDGETS)
            raise ValueError(f"candidate_budget must be one of {allowed}")
        if context.target_hidden is None:
            raise ValueError("GGUF NextN proposal requires target_hidden")
        if context.target_hidden.dtype != DType.BF16:
            raise ValueError("GGUF NextN target_hidden must use BF16")
        if context.target_hidden.shape != (len(context.request_ids), self.executor.hidden_size):
            raise ValueError("GGUF NextN target_hidden shape must align with requests")

        row_nbytes = self.executor.hidden_size * DType.BF16.itemsize
        requests: list[MtpDraftRequest] = []
        for index, request_id in enumerate(context.request_ids):
            hidden = Tensor.from_handle(
                context.target_hidden.ptr + index * row_nbytes,
                (1, self.executor.hidden_size),
                DType.BF16,
                context.target_hidden.device,
            )
            current_token = int(context.root_tokens[index])
            position = int(context.root_positions[index])
            run_chain = getattr(self.executor, "run_chain", None)
            if callable(run_chain):
                chain_kwargs = {
                    "candidate_budget": budget,
                    "return_logits": return_logits,
                }
                if not allow_graph:
                    chain_kwargs["allow_graph"] = False
                results = list(
                    run_chain(
                        int(request_id),
                        current_token,
                        position,
                        hidden,
                        **chain_kwargs,
                    )
                )
                if len(results) != budget:
                    raise RuntimeError("GGUF NextN executor chain returned the wrong row count")
            else:
                results = []
                for depth in range(budget):
                    result = self.executor.run_step(
                        int(request_id),
                        current_token,
                        position + depth,
                        hidden,
                        return_logits=return_logits,
                    )
                    results.append(result)
                    current_token = int(result.token_id)
                    hidden = result.hidden
            self.last_results[int(request_id)] = tuple(results)
            requests.append(
                MtpDraftRequest(
                    request_id=int(request_id),
                    root_position=position,
                    candidate_tokens=tuple(result.token_id for result in results),
                    active_count=len(results),
                )
            )
        return compile_mtp_chain(
            requests,
            candidate_budget=budget,
            pad_token_id=self.pad_token_id,
        )

    def propose_batch_device(
        self,
        context: MtpProposalContext,
        *,
        candidate_counts: Sequence[int],
    ) -> Qwen35GGUFNextNBatchDeviceProposal:
        """Launch a physical C>1 proposal without materializing candidate IDs."""

        launch = getattr(self.executor, "run_batch_proposal_device", None)
        if not callable(launch):
            raise NotImplementedError(
                "GGUF NextN executor has no device-resident batch proposal"
            )
        proposal = launch(
            context,
            candidate_counts=tuple(int(value) for value in candidate_counts),
        )
        if not isinstance(proposal, Qwen35GGUFNextNBatchDeviceProposal):
            raise TypeError("device batch proposal returned an invalid descriptor")
        if proposal.request_ids != tuple(int(value) for value in context.request_ids):
            raise ValueError("device batch proposal request IDs changed")
        return proposal

    def materialize_batch_device_proposal(
        self,
        proposal: Qwen35GGUFNextNBatchDeviceProposal,
    ) -> DraftBatch:
        """Read bounded candidate IDs after target lowering and bind repair rows."""

        materialize = getattr(
            self.executor,
            "materialize_batch_device_proposal",
            None,
        )
        if not callable(materialize):
            raise RuntimeError("GGUF NextN executor cannot materialize a batch proposal")
        token_ids = tuple(int(value) for value in materialize(proposal))
        if len(token_ids) != sum(proposal.candidate_counts):
            raise RuntimeError("device batch proposal omitted candidate IDs")
        requests: list[MtpDraftRequest] = []
        cursor = 0
        for request_id, root_token, root_position, count, hidden_rows in zip(
            proposal.request_ids,
            proposal.root_tokens,
            proposal.root_positions,
            proposal.candidate_counts,
            proposal.hidden_rows,
            strict=True,
        ):
            request_tokens = token_ids[cursor : cursor + count]
            cursor += count
            current = int(root_token)
            results: list[Qwen35GGUFNextNStepResult] = []
            for depth, (token, hidden) in enumerate(
                zip(request_tokens, hidden_rows, strict=True)
            ):
                results.append(
                    Qwen35GGUFNextNStepResult(
                        request_id=int(request_id),
                        input_token=current,
                        position=int(root_position) + depth,
                        token_id=int(token),
                        logit=0.0,
                        hidden=hidden,
                        logits=None,
                    )
                )
                current = int(token)
            self.last_results[int(request_id)] = tuple(results)
            requests.append(
                MtpDraftRequest(
                    request_id=int(request_id),
                    root_position=int(root_position),
                    candidate_tokens=request_tokens,
                    active_count=int(count),
                )
            )
        return compile_mtp_chain(
            requests,
            candidate_budget=max(proposal.candidate_counts),
            pad_token_id=self.pad_token_id,
        )

    def propose_batch(
        self,
        context: MtpProposalContext,
        *,
        candidate_counts: Sequence[int],
    ) -> DraftBatch:
        """Physically batch every shared depth and fall back only for ragged tails."""

        counts = tuple(int(value) for value in candidate_counts)
        rows = len(context.request_ids)
        if rows <= 1 or len(counts) != rows or any(count <= 0 for count in counts):
            raise ValueError("physical NextN proposal requires C>1 positive depths")
        budget = max(counts)
        if budget not in MTP_CHAIN_CANDIDATE_BUDGETS:
            raise ValueError("physical NextN proposal budget is unsupported")
        if context.target_hidden is None or context.target_hidden.shape != (
            rows,
            self.executor.hidden_size,
        ):
            raise ValueError("physical NextN target_hidden must align with requests")
        current_tokens = [int(value) for value in context.root_tokens]
        current_hidden = [
            Tensor.from_handle(
                context.target_hidden.ptr
                + row * self.executor.hidden_size * DType.BF16.itemsize,
                (1, self.executor.hidden_size),
                DType.BF16,
                context.target_hidden.device,
            )
            for row in range(rows)
        ]
        per_request: list[list[Qwen35GGUFNextNStepResult]] = [
            [] for _ in range(rows)
        ]
        hidden_nbytes = self.executor.hidden_size * DType.BF16.itemsize
        for depth in range(budget):
            active = tuple(index for index, count in enumerate(counts) if depth < count)
            if len(active) > 1:
                for packed_row, source_row in enumerate(active):
                    self.executor.runtime.memcpy(
                        self.executor._batch_input_hidden.ptr
                        + packed_row * hidden_nbytes,
                        current_hidden[source_row].ptr,
                        hidden_nbytes,
                        HipMemcpyKind.DEVICE_TO_DEVICE,
                    )
                step_rows = self.executor.run_step_batch(
                    tuple(context.request_ids[index] for index in active),
                    tuple(current_tokens[index] for index in active),
                    tuple(
                        int(context.root_positions[index]) + depth
                        for index in active
                    ),
                    Tensor.from_handle(
                        self.executor._batch_input_hidden.ptr,
                        (len(active), self.executor.hidden_size),
                        DType.BF16,
                        Device("hip", 0),
                    ),
                )
            else:
                index = active[0]
                step_rows = (
                    self.executor.run_step(
                        int(context.request_ids[index]),
                        current_tokens[index],
                        int(context.root_positions[index]) + depth,
                        current_hidden[index],
                        return_logits=False,
                    ),
                )
            if len(step_rows) != len(active):
                raise RuntimeError("physical NextN step returned the wrong row count")
            for source_index, result in zip(active, step_rows, strict=True):
                hidden = self.executor._preserve_proposal_hidden(
                    int(context.request_ids[source_index]),
                    depth,
                    result.hidden,
                )
                retained = Qwen35GGUFNextNStepResult(
                    request_id=result.request_id,
                    input_token=result.input_token,
                    position=result.position,
                    token_id=result.token_id,
                    logit=result.logit,
                    hidden=hidden,
                    logits=result.logits,
                )
                per_request[source_index].append(retained)
                current_tokens[source_index] = int(retained.token_id)
                current_hidden[source_index] = retained.hidden
        requests = []
        for request_id, root_position, results in zip(
            context.request_ids,
            context.root_positions,
            per_request,
            strict=True,
        ):
            self.last_results[int(request_id)] = tuple(results)
            requests.append(
                MtpDraftRequest(
                    request_id=int(request_id),
                    root_position=int(root_position),
                    candidate_tokens=tuple(result.token_id for result in results),
                    active_count=len(results),
                )
            )
        return compile_mtp_chain(
            requests,
            candidate_budget=budget,
            pad_token_id=self.pad_token_id,
        )

    def prepare_device_proposal(
        self,
        request_id: int,
        *,
        candidate_budget: int,
    ) -> bool:
        """Prepare a provider-owned exact graph before the first hot cycle."""

        prepare = getattr(self.executor, "prepare_proposal_graph", None)
        if not callable(prepare):
            return False
        return bool(
            prepare(
                int(request_id),
                candidate_budget=int(candidate_budget),
            )
        )

    def launch_device_proposal(
        self,
        context: MtpProposalContext,
        *,
        candidate_budget: int,
    ) -> Qwen35GGUFNextNDeviceProposal | None:
        """Launch a cached one-request graph while keeping results on device."""

        budget = int(candidate_budget)
        if budget not in MTP_CHAIN_CANDIDATE_BUDGETS:
            raise ValueError("candidate_budget is outside the MTP chain ladder")
        if len(context.request_ids) != 1 or context.target_hidden is None:
            return None
        if context.target_hidden.dtype != DType.BF16:
            raise ValueError("GGUF NextN target_hidden must use BF16")
        if context.target_hidden.shape != (1, self.executor.hidden_size):
            raise ValueError("GGUF NextN target_hidden shape must align with requests")
        launch = getattr(self.executor, "launch_cached_graph_chain_device", None)
        if not callable(launch):
            return None
        return launch(
            int(context.request_ids[0]),
            int(context.root_tokens[0]),
            int(context.root_positions[0]),
            context.target_hidden,
            candidate_budget=budget,
        )

    def placeholder_device_proposal(
        self,
        proposal: Qwen35GGUFNextNDeviceProposal,
    ) -> DraftBatch:
        """Return shape-only scheduler rows while proposal IDs remain on device."""

        return compile_mtp_chain(
            (
                MtpDraftRequest(
                    request_id=int(proposal.request_id),
                    root_position=int(proposal.root_position),
                    candidate_tokens=(self.pad_token_id,) * int(proposal.budget),
                    active_count=int(proposal.budget),
                ),
            ),
            candidate_budget=int(proposal.budget),
            pad_token_id=self.pad_token_id,
        )

    def finish_device_proposal(
        self,
        proposal: Qwen35GGUFNextNDeviceProposal,
        *,
        token_ids: tuple[int, ...],
        top1_values: tuple[float, ...],
    ) -> DraftBatch:
        """Publish a target-retired device proposal through the normal DraftBatch ABI."""

        materialize = getattr(self.executor, "materialize_device_proposal", None)
        if not callable(materialize):
            raise RuntimeError("GGUF NextN executor cannot materialize a device proposal")
        results = tuple(
            materialize(
                proposal,
                token_ids=tuple(int(token) for token in token_ids),
                top1_values=tuple(float(value) for value in top1_values),
            )
        )
        if len(results) != int(proposal.budget):
            raise RuntimeError("GGUF NextN device proposal returned the wrong row count")
        self.last_results[int(proposal.request_id)] = results
        return compile_mtp_chain(
            (
                MtpDraftRequest(
                    request_id=int(proposal.request_id),
                    root_position=int(proposal.root_position),
                    candidate_tokens=tuple(int(result.token_id) for result in results),
                    active_count=len(results),
                ),
            ),
            candidate_budget=int(proposal.budget),
            pad_token_id=self.pad_token_id,
        )

    def advance_full_accept_tail(
        self,
        request_id: int,
        *,
        accepted_count: int,
    ) -> Qwen35GGUFNextNStepResult | Qwen35GGUFNextNStateAdvance | None:
        """Append the last candidate when the whole proposed chain commits.

        A B-token proposal executes inputs ``root, d1, ..., d{B-1}``, so its
        draft KV already covers every partial-accept commit row. A full accept
        additionally commits ``dB``; consume that final candidate once before
        the next proposal so the resident draft KV has the same accepted prefix.
        Rejected suffix cells need no copy or clear because the next root write
        publishes a shorter context and overwrites the first rejected position.
        """

        rid = int(request_id)
        results = self.last_results.get(rid)
        if not results:
            raise ValueError("GGUF NextN accept update requires a prior proposal")
        accepted = int(accepted_count)
        if accepted < 0 or accepted > len(results):
            raise ValueError("accepted_count must be within the prior proposal budget")
        if accepted < len(results):
            return None
        tail = results[-1]
        advance_state_only = getattr(self.executor, "advance_state_only", None)
        if callable(advance_state_only):
            return advance_state_only(
                rid,
                int(tail.token_id),
                int(tail.position) + 1,
                tail.hidden,
            )
        return self.executor.run_step(
            rid,
            int(tail.token_id),
            int(tail.position) + 1,
            tail.hidden,
            return_logits=False,
        )

    def reset_request(self, request_id: int) -> None:
        self.executor.reset_request(int(request_id))
        self.last_results.pop(int(request_id), None)

    def release_request(self, request_id: int) -> None:
        release = getattr(self.executor, "release_request", None)
        if release is None:
            self.executor.reset_request(int(request_id))
        else:
            release(int(request_id))
        self.last_results.pop(int(request_id), None)

    def close(self) -> None:
        if self.owns_executor:
            self.executor.close()


Qwen35GGUFNextNDraftModel = Qwen35GGUFNextNDraftProvider


__all__ = [
    "Qwen35GGUFNextNBatchDeviceProposal",
    "Qwen35GGUFNextNDeviceProposal",
    "Qwen35GGUFNextNRequestCheckpoint",
    "Qwen35GGUFNextNDraftModel",
    "Qwen35GGUFNextNDraftProvider",
    "Qwen35GGUFNextNExecutor",
    "Qwen35GGUFNextNStateAdvance",
    "Qwen35GGUFNextNStepExecutor",
    "Qwen35GGUFNextNStepResult",
    "borrow_qwen35_gguf_nextn_fallback_weights",
]
