"""SoloSpec draft pass over a resident Qwen3.5/3.8 GGUF session.

The pass runs the target's own layers with bidirectional attention inside the
block and the adapter's LoRA deltas, then restores the session's committed
state. The runner only exposes the hooks this needs: replacement attention
spans, the native attention route and a per-layer output delta.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.specdec2_scope import single_native_verifier_session
from hipengine.core.tensor import Tensor
from hipengine.kernels.hip_gfx1100.fused import (
    gguf_rmsnorm_bf16_f32_weight,
    gguf_rmsnorm_bf16_f32_weight_out_f32,
)
from hipengine.kvcache import KVLiveSpans
from hipengine.loading.qwen35_gguf import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
)
from hipengine.runtime.gguf_launch_policy import launch_decision_session
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_BF16,
    gemv_decode_session,
    gguf_wmma_prefill_enabled,
    native_batch_decode_session,
    target_verifier_production_q4_rowtile_session,
    target_verifier_rowtile_session,
    wmma_prefill_session,
)
from hipengine.runtime.qwen35_gguf_runner import (
    Qwen35GGUFBlockVerifyResult,
    _copy_bf16_rows_to_host_f32,
)
from hipengine.runtime.qwen35_gguf_timing import _HipEventStageRecorder


@dataclass(frozen=True)
class SoloSpecProposal:
    """Host-visible SoloSpec chain draft proposal result.

    ``input_token_ids`` is the full draft block, with the visible pending root
    token at row 0.  ``proposal_token_ids`` and ``hidden_seeds`` cover only
    rows ``1..B-1``, the masked proposal rows.  ``hidden_seeds[row]`` is the
    FP32 post-output_norm LM-head input for draft row ``row + 1``.
    """

    input_token_ids: list[int]
    proposal_token_ids: list[int]
    hidden_seeds: np.ndarray
    start_position: int
    lm_head_logits_f32: np.ndarray | None = None
    pre_output_norm_hidden: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.start_position < 0:
            raise ValueError("start_position must be non-negative")
        if len(self.input_token_ids) < 2:
            raise ValueError("draft proposal block requires at least two rows")
        if len(self.proposal_token_ids) != len(self.input_token_ids) - 1:
            raise ValueError("proposal_token_ids must match the B-1 masked rows")
        if self.hidden_seeds.ndim != 2 or self.hidden_seeds.dtype != np.float32:
            raise ValueError("hidden_seeds must be a rank-2 float32 array")
        if self.hidden_seeds.shape[0] != len(self.proposal_token_ids):
            raise ValueError("hidden_seeds rows must match proposal_token_ids length")
        if self.pre_output_norm_hidden is not None:
            if self.pre_output_norm_hidden.shape != self.hidden_seeds.shape:
                raise ValueError("pre_output_norm_hidden shape must match hidden_seeds")
            if self.pre_output_norm_hidden.dtype != np.float32:
                raise ValueError("pre_output_norm_hidden must be float32")
        if self.lm_head_logits_f32 is not None:
            if self.lm_head_logits_f32.ndim != 2:
                raise ValueError("lm_head_logits_f32 must be rank-2")
            if self.lm_head_logits_f32.shape[0] != len(self.proposal_token_ids):
                raise ValueError("lm_head_logits_f32 rows must match proposal_token_ids length")
            if self.lm_head_logits_f32.dtype != np.float32:
                raise ValueError("lm_head_logits_f32 must be float32")


@dataclass(frozen=True)
class _DraftRun:
    """Internal host-visible draft trunk output for a selected LM-head row slice."""

    input_token_ids: list[int]
    hidden_seeds: np.ndarray
    start_position: int
    lm_head_token_ids: np.ndarray
    pre_output_norm_hidden: np.ndarray | None = None
    lm_head_logits_f32: np.ndarray | None = None


def _target_tensor_shapes(session) -> dict[str, tuple[int, ...]]:
    """Return resident target tensor shapes for SoloSpec layout validation."""

    if session.runner is None or session.runner.weights is None:
        raise RuntimeError("GGUF resident session is closed")
    return {
        weight.spec.source.name: tuple(int(dim) for dim in weight.spec.source.shape)
        for weight in session.runner.weights.weights
    }


def load_solospec_lora_state(
    session,
    adapter_path: str | Path | None = None,
    *,
    verify_hashes: bool = False,
    max_rows: int = 32,
    adapter=None,
):
    """Load a SoloSpec adapter and upload its F32 A/B pairs to device."""

    if session.runner is None or session.runner.weights is None:
        raise RuntimeError("GGUF resident session is closed")
    from hipengine.loading.solospec import load_solospec_adapter
    from hipengine.speculative.solospec import SoloSpecLoRAState

    if adapter is None:
        if adapter_path is None:
            raise ValueError("adapter_path or adapter is required")
        adapter = load_solospec_adapter(adapter_path, verify_hashes=verify_hashes)
    return SoloSpecLoRAState(
        adapter,
        backend=session.backend,
        target_config=session.runner.weights.config,
        target_tensor_shapes=_target_tensor_shapes(session),
        max_rows=max_rows,
        runtime=session.runtime or get_hip_runtime(),
    )


def draft_block(
    session,
    input_token_ids: list[int] | tuple[int, ...],
    *,
    bidirectional: bool = True,
    lora_state: object | None = None,
    capture_pre_output_norm_hidden: bool = False,
    capture_lm_head_logits: bool = False,
    record_stage_timings: bool = False,
    stream: int = 0,
) -> Qwen35GGUFBlockVerifyResult:
    """Run one SoloSpec draft block against the frozen target weights.

    With ``bidirectional=True`` every full-attention row attends to the
    whole draft block plus its prefix; with ``False`` the pass is the
    ordinary causal target block. Target weights are used unchanged and
    optional ``lora_state`` adds the SoloSpec adapter deltas on the mapped
    projections. Committed linear-attention state, position, and hidden
    seed state are restored before returning, so the next verify pass
    starts from unchanged committed state. Draft KV rows remain in the
    cache until that verify pass overwrites them.
    """

    tokens = [int(token) for token in input_token_ids]
    result = _run_draft_block(
        session,
        tokens,
        bidirectional=bidirectional,
        lora_state=lora_state,
        capture_pre_output_norm_hidden=capture_pre_output_norm_hidden,
        capture_lm_head_logits=capture_lm_head_logits,
        record_stage_timings=record_stage_timings,
        stream=stream,
        lm_head_start_row=0,
        lm_head_row_count=len(tokens),
    )
    return Qwen35GGUFBlockVerifyResult(
        input_token_ids=result.input_token_ids,
        token_ids=[int(token) for token in result.lm_head_token_ids.tolist()],
        hidden_seeds=np.ascontiguousarray(result.hidden_seeds, dtype=np.float32),
        start_position=result.start_position,
        pre_output_norm_hidden=result.pre_output_norm_hidden,
        lm_head_logits_f32=result.lm_head_logits_f32,
    )


def propose_draft_block(
    session,
    pending_token_id: int,
    *,
    width: int = 32,
    mask_token_id: int = 248063,
    lora_state: object | None = None,
    capture_pre_output_norm_hidden: bool = False,
    capture_lm_head_logits: bool = False,
    record_stage_timings: bool = False,
    stream: int = 0,
) -> SoloSpecProposal:
    """Run one bidirectional SoloSpec draft pass and return chain proposals.

    Row 0 is the visible pending root token; rows ``1..width-1`` are the
    mask token.  The LM head runs only over the ``width-1`` masked hidden
    rows, and the mask token is suppressed before greedy argmax, matching
    the reference chain rollout.  Committed target state is restored before
    returning, so verification can start from the unchanged prefix.
    """

    width = int(width)
    if width < 2:
        raise ValueError("SoloSpec draft width must be at least 2")
    pending = int(pending_token_id)
    mask = int(mask_token_id)
    if session.runner is None or session.runner.weights is None:
        raise RuntimeError("GGUF resident session is closed")
    vocab_size = int(session.runner.vocab_size)
    for name, token in (("pending_token_id", pending), ("mask_token_id", mask)):
        if token < 0 or token >= vocab_size:
            raise ValueError(f"{name} must lie in [0, {vocab_size})")
    tokens = [pending] + [mask] * (width - 1)
    result = _run_draft_block(
        session,
        tokens,
        bidirectional=True,
        lora_state=lora_state,
        capture_pre_output_norm_hidden=capture_pre_output_norm_hidden,
        capture_lm_head_logits=capture_lm_head_logits,
        record_stage_timings=record_stage_timings,
        stream=stream,
        lm_head_start_row=1,
        lm_head_row_count=width - 1,
    )
    logits = result.lm_head_logits_f32
    if logits is None and np.any(result.lm_head_token_ids == mask):
        result = _run_draft_block(
            session,
            tokens,
            bidirectional=True,
            lora_state=lora_state,
            capture_pre_output_norm_hidden=capture_pre_output_norm_hidden,
            capture_lm_head_logits=True,
            record_stage_timings=record_stage_timings,
            stream=stream,
            lm_head_start_row=1,
            lm_head_row_count=width - 1,
        )
        logits = result.lm_head_logits_f32
    if logits is not None:
        proposal_logits = np.array(logits, dtype=np.float32, copy=True)
        proposal_logits[:, mask] = -np.inf
        proposals = [int(token) for token in np.argmax(proposal_logits, axis=-1).tolist()]
    else:
        proposals = [int(token) for token in result.lm_head_token_ids.tolist()]
    return SoloSpecProposal(
        input_token_ids=list(tokens),
        proposal_token_ids=proposals,
        hidden_seeds=np.ascontiguousarray(result.hidden_seeds, dtype=np.float32),
        start_position=result.start_position,
        lm_head_logits_f32=result.lm_head_logits_f32,
        pre_output_norm_hidden=result.pre_output_norm_hidden,
    )


def _run_draft_block(
    session,
    input_token_ids: list[int] | tuple[int, ...],
    *,
    bidirectional: bool,
    lora_state: object | None,
    capture_pre_output_norm_hidden: bool,
    capture_lm_head_logits: bool,
    record_stage_timings: bool,
    stream: int,
    lm_head_start_row: int,
    lm_head_row_count: int,
) -> _DraftRun:
    if session.runner is None or session.runner.weights is None or session.scratch is None:
        raise RuntimeError("GGUF resident session is closed")
    if session.kv_storage_dtype != DType.BF16:
        raise NotImplementedError("SoloSpec draft requires BF16 KV storage")
    if session.use_expert_sidecar:
        raise NotImplementedError("SoloSpec draft does not support expert sidecars yet")
    tokens = [int(token) for token in input_token_ids]
    rows = len(tokens)
    if rows <= 0:
        raise ValueError("draft block requires at least one token")
    vocab_size = int(session.runner.vocab_size)
    if any(token < 0 or token >= vocab_size for token in tokens):
        raise ValueError(f"draft token ids must lie in [0, {vocab_size})")
    lm_head_start_row = int(lm_head_start_row)
    lm_head_row_count = int(lm_head_row_count)
    if lm_head_start_row < 0 or lm_head_start_row >= rows:
        raise ValueError(
            f"draft LM-head start row {lm_head_start_row} must lie in [0, {rows})"
        )
    if lm_head_row_count <= 0 or lm_head_start_row + lm_head_row_count > rows:
        raise ValueError(
            f"draft LM-head row slice [{lm_head_start_row}, "
            f"{lm_head_start_row + lm_head_row_count}) exceeds draft rows={rows}"
        )
    start = int(session._position)
    end = start + rows
    if end > int(session.scratch.max_positions):
        raise ValueError(
            f"draft block [{start}, {end}) exceeds max_positions {int(session.scratch.max_positions)}"
        )
    runtime = session.runtime or get_hip_runtime()
    session._ensure_bulk_prefill_workspace()
    if session._bulk_prefill_scratch is None:
        raise RuntimeError("GGUF resident bulk prefill scratch is closed")
    if rows > int(session._bulk_prefill_scratch.rows):
        raise ValueError(
            f"draft block rows={rows} exceeds bulk prefill capacity "
            f"{int(session._bulk_prefill_scratch.rows)}"
        )
    session._ensure_bulk_prefill_hidden_capacity(
        rows,
        runtime=runtime,
        consumer="SoloSpec draft",
    )
    if (
        session._prefill_token_buf is None
        or session._prefill_hidden_a is None
        or session._prefill_hidden_b is None
    ):
        raise RuntimeError("GGUF resident draft buffers are closed")
    session._ensure_verify_block_buffers(rows, runtime=runtime)
    hidden_seed_buf = session._verify_hidden_seed_buf
    if hidden_seed_buf is None:
        raise RuntimeError("GGUF verifier hidden-seed buffer is closed")

    bulk_scratch = session._bulk_prefill_scratch.for_chunk(
        start,
        rows,
        total_tokens=end,
        runtime=runtime,
        stream=stream,
    )
    draft_runtime = runtime
    apply_lora = None
    if lora_state is not None:
        lora_backend = getattr(lora_state, "backend", None)
        if lora_backend is not None and str(lora_backend) != str(session.backend):
            raise ValueError(
                f"SoloSpec LoRA backend {lora_backend!r} does not match "
                f"session backend {session.backend!r}"
            )
        lora_max_rows = int(getattr(lora_state, "max_rows", 0))
        if lora_max_rows < rows:
            raise ValueError(
                f"SoloSpec LoRA state max_rows={lora_max_rows} is smaller "
                f"than draft rows={rows}"
            )

        def apply_lora(layer_id, x_ptr, y_ptr, lora_rows, *, stream=0, runtime=None):
            lora_state.apply(
                layer_id,
                x_ptr,
                y_ptr,
                lora_rows,
                stream=stream,
                runtime=runtime or draft_runtime,
            )

    snapshot = session._linear_state_snapshot()
    hidden_seed_flag = bool(getattr(session, "_hidden_seed_fp32_populated", False))
    draft_span_buffers: list[DeviceBuffer] = []
    draft_spans = None
    if bidirectional:
        try:
            context_host = np.full((rows,), end, dtype=np.int64)
            positions_host = np.full((rows,), end - 1, dtype=np.int64)
            context_buf = malloc(context_host.nbytes, runtime=runtime)
            draft_span_buffers.append(context_buf)
            positions_buf = malloc(positions_host.nbytes, runtime=runtime)
            draft_span_buffers.append(positions_buf)
            copy_host_array_to_device(context_buf, context_host, runtime=runtime)
            copy_host_array_to_device(positions_buf, positions_host, runtime=runtime)
            device = bulk_scratch.prefill_spans.base_offsets.device
            draft_spans = KVLiveSpans.paged_uniform(
                block_table=bulk_scratch.block_table_tensor,
                live_counts=Tensor.from_handle(
                    context_buf.ptr, (rows,), DType.INT64, device
                ),
                max_live_count=end,
                storage_dtype=DType.BF16,
                row_positions=Tensor.from_handle(
                    positions_buf.ptr, (rows,), DType.INT64, device
                ),
                span_role="prefill",
            )
        except Exception:
            for buffer in draft_span_buffers:
                free(buffer, runtime=runtime)
            raise

    tokens_arr = np.asarray(tokens, dtype=np.int64)
    pre_output_norm_hidden_host = None
    lm_head_logits_host = None
    token_host = None
    hidden_host = None
    stage_timings = {} if record_stage_timings else None
    if stage_timings is not None:
        session.last_draft_stage_timings_ms = stage_timings
    recorder = _HipEventStageRecorder(
        runtime,
        enabled=bool(record_stage_timings),
        stream=stream,
    )
    try:
        recorder.start()
        session._copy_token_embeddings_to_device(
            tokens_arr,
            session._prefill_hidden_a.ptr,
            rows=rows,
            token_ids_device_ptr=session._prefill_token_buf.ptr,
            stream=stream,
        )
        src = session._prefill_hidden_a
        dst = session._prefill_hidden_b
        layer_types = session.runner.weights.config.layer_types
        block_wmma_prefill = gguf_wmma_prefill_enabled(session.use_wmma_prefill)
        verify_like_causal = bool(
            not bidirectional and lora_state is None and end < 1024
        )
        if verify_like_causal:
            layer_contexts = (
                launch_decision_session(
                    getattr(session, "launch_decision_owner", None)
                ),
                wmma_prefill_session(block_wmma_prefill),
                gemv_decode_session(session.use_gemv_decode),
                native_batch_decode_session(False),
                single_native_verifier_session(False),
                session._iq_dense_mmq_verify_context(rows=rows),
            )
        else:
            layer_contexts = (
                launch_decision_session(
                    getattr(session, "launch_decision_owner", None)
                ),
                wmma_prefill_session(block_wmma_prefill),
                gemv_decode_session(session.use_gemv_decode),
                target_verifier_rowtile_session(True),
                target_verifier_production_q4_rowtile_session(
                    session.target_verifier_production_q4_rowtile
                ),
                session._iq_dense_mmq_verify_context(rows=rows),
            )
        with ExitStack() as layer_stack:
            for layer_context in layer_contexts:
                layer_stack.enter_context(layer_context)
            for layer_id, layer_type in enumerate(layer_types):
                if layer_type == LINEAR_ATTENTION:
                    session.runner._run_linear_attention_prefill_layer_rows(
                        layer_id,
                        src.ptr,
                        dst.ptr,
                        bulk_scratch,
                        rows=rows,
                        stream=stream,
                        decode_scratch=session.scratch,
                        expert_sidecar=None,
                        stage_prefix="solospec_draft_linear_attn",
                        gpu_stage_recorder=recorder,
                        output_required=True,
                        lora_delta=apply_lora,
                    )
                elif layer_type == FULL_ATTENTION:
                    layer_scratch = session._full_attention_prefill_scratch_for_layer(
                        bulk_scratch,
                        layer_id,
                    )
                    if verify_like_causal:
                        session.runner._run_full_attention_decode_batch_layer_rows(
                            layer_id,
                            src.ptr,
                            dst.ptr,
                            replace(
                                layer_scratch,
                                cos_table=session.scratch.cos_table,
                                sin_table=session.scratch.sin_table,
                            ),
                            stream=stream,
                            expert_sidecar=None,
                            stage_timings=None,
                            sync_stage_timings=False,
                            stage_prefix="solospec_draft_full_attn",
                            verify_f32_post_norm=None,
                        )
                        recorder.mark("solospec_draft_full_attn_decode_batch")
                    else:
                        session.runner._run_full_attention_prefill_layer_aotriton(
                            layer_id,
                            src.ptr,
                            dst.ptr,
                            layer_scratch,
                            cos_table_ptr=session.scratch.cos_table_buf.ptr,
                            sin_table_ptr=session.scratch.sin_table_buf.ptr,
                            max_positions=int(session.scratch.max_positions),
                            stream=stream,
                            aotriton_bridge=None,
                            expert_sidecar=None,
                            dms_capture=None,
                            stage_prefix="solospec_draft_full_attn",
                            gpu_stage_recorder=recorder,
                            allow_aotriton=False,
                            aotriton_min_tokens=None,
                            paged_max_context_len=end,
                            force_native_attention=True,
                            attention_spans=draft_spans,
                            lora_delta=apply_lora,
                        )
                else:
                    raise ValueError(
                        f"unsupported layer type {layer_type!r} at layer {layer_id}"
                    )
                src, dst = dst, src
        recorder.mark("draft_trunk_done")
        selected_hidden_ptr = (
            src.ptr + lm_head_start_row * int(session.runner.hidden_size) * 2
        )
        if capture_pre_output_norm_hidden:
            pre_output_norm_hidden_host = _copy_bf16_rows_to_host_f32(
                selected_hidden_ptr,
                lm_head_row_count,
                session.runner.hidden_size,
                runtime=runtime,
            )
        output_norm_weight_ptr = session.runner.weights.root("output_norm").allocation().tensor.ptr
        gguf_rmsnorm_bf16_f32_weight(
            selected_hidden_ptr,
            output_norm_weight_ptr,
            bulk_scratch.norm.ptr,
            rows=lm_head_row_count,
            hidden_size=session.runner.hidden_size,
            eps=session.runner.weights.config.rms_norm_eps,
            stream=stream,
            runtime=runtime,
        )
        gguf_rmsnorm_bf16_f32_weight_out_f32(
            selected_hidden_ptr,
            output_norm_weight_ptr,
            hidden_seed_buf.ptr,
            rows=lm_head_row_count,
            hidden_size=session.runner.hidden_size,
            eps=session.runner.weights.config.rms_norm_eps,
            stream=stream,
            runtime=runtime,
        )
        session._enqueue_target_block_rows_from_hidden(
            bulk_scratch.norm.ptr,
            lm_head_row_count,
            activation_dtype=GGUF_ACTIVATION_BF16,
            stream=stream,
            require_logits=bool(capture_lm_head_logits),
        )
        recorder.mark("draft_lm_head")
        token_host = session._read_target_block_row_tokens(
            lm_head_row_count,
            stream=stream,
            update_decode_index=False,
        )
        if capture_lm_head_logits:
            if session._verify_logits_buf is None:
                raise RuntimeError("GGUF verifier logits buffer is closed")
            lm_head_logits_host = np.empty(
                (lm_head_row_count, int(session.runner.vocab_size)), dtype=np.float32
            )
            copy_device_to_host(
                host_array_ptr(lm_head_logits_host),
                DeviceBuffer(session._verify_logits_buf.ptr, lm_head_logits_host.nbytes),
                lm_head_logits_host.nbytes,
                runtime=runtime,
            )
        hidden_host = np.empty(
            (lm_head_row_count, session.runner.hidden_size), dtype=np.float32
        )
        copy_device_to_host(
            host_array_ptr(hidden_host),
            hidden_seed_buf,
            hidden_host.nbytes,
            runtime=runtime,
        )
        recorder.resolve_into(stage_timings)
    finally:
        recorder.close()
        if stream:
            runtime.stream_synchronize(stream)
        else:
            runtime.device_synchronize()
        try:
            session._restore_linear_state_snapshot(snapshot, position=start)
            session._hidden_seed_fp32_populated = hidden_seed_flag
        finally:
            for buffer in draft_span_buffers:
                free(buffer, runtime=runtime)
    return _DraftRun(
        input_token_ids=tokens,
        hidden_seeds=np.ascontiguousarray(hidden_host, dtype=np.float32),
        start_position=start,
        lm_head_token_ids=token_host,
        pre_output_norm_hidden=(
            None
            if pre_output_norm_hidden_host is None
            else np.ascontiguousarray(pre_output_norm_hidden_host, dtype=np.float32)
        ),
        lm_head_logits_f32=(
            None
            if lm_head_logits_host is None
            else np.ascontiguousarray(lm_head_logits_host, dtype=np.float32)
        ),
    )
