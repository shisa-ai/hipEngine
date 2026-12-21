"""Resident GGUF MTP NextN draft runner.

This is the production-shaped companion to the correctness-first NumPy wrapper
in ``hip_gfx1100.speculative.mtp_nextn``.  It keeps the one-layer NextN draft
chain on device across depths and returns only the small top-k token IDs needed
by the Python acceptance harness.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.convert.cast import (
    bf16_to_f32,
    build_cast,
    f32_to_bf16,
)
from hipengine.kernels.hip_gfx1100.convert.gather import (
    build_gather,
    gather_f32_rows_by_i32id,
)
from hipengine.kernels.hip_gfx1100.fused.paro_combine import (
    build_paro_combine,
    weighted_sum_shared_gate_combine_residual_out_bf16_f32w,
)
from hipengine.kernels.hip_gfx1100.fused.paro_silu import (
    build_paro_silu,
    silu_mul_separate_out_bf16,
)
from hipengine.kernels.hip_gfx1100.linear.lm_head import (
    build_lm_head,
    topk_f32_rows_i32,
)
from hipengine.kernels.hip_gfx1100.moe.router import (
    build_qwen35_router,
    qwen35_router_logits_f32_f32w,
    qwen35_router_select,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    build_gguf_k_gemv,
    gguf_q5_k_gemv_f32_f32_out,
    gguf_q5_k_selected_gemv_bf16_bf16_out,
    gguf_q5_k_selected_silu_gemv_bf16_bf16_out,
    gguf_q6_k_gemv_f32_f32_out,
    gguf_q6_k_selected_gemv_bf16_bf16_out,
    gguf_q6_k_selected_silu_gemv_bf16_bf16_out,
    gguf_q8_0_dual_gemv_f32_f32_out,
    gguf_q8_0_gemv_f32_f32_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    build_gguf_q4_k_gemv,
    gguf_q4_k_gemv_f32_f32_out,
    gguf_q4_k_quantize_bf16_q8_1,
    gguf_q4_k_quantize_f32_q8_1,
    gguf_q4_k_selected_dual_gemv_bf16_bf16_out,
    gguf_q4_k_selected_gemv_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_pack8_gemv import (
    build_gguf_q6_k_pack8_gemv,
    gguf_q6_k_pack8_gemv_decode_bf16_f32_out,
    gguf_q6_k_pack8_gemv_decode_bf16_top1_gather_f32,
    gguf_q6_k_pack8_gemv_decode_bf16_top1_stage1_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_gather_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack16_gather_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack16_stage1_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack8_llama_gather_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack8_llama_stage1_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_scalehoist_gather_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_scalehoist_stage1_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_row_gather_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_row_stage1_f32,
    gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_stage1_f32,
    gguf_q6_k_pack8_top1_stage2_gather_f32,
    gguf_q6_k_x8_dscale_gemv_decode_q8_1_dp4a_top1_gather_f32,
    gguf_q6_k_x8_dscale_gemv_decode_q8_1_dp4a_top1_stage1_f32,
    gguf_q6_k_x8_gemv_decode_q8_1_dp4a_top1_gather_f32,
    gguf_q6_k_x8_gemv_decode_q8_1_dp4a_top1_stage1_f32,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dp4a_gemv import (
    build_gguf_q8_0_dp4a_gemv,
    gguf_q8_0_dp4a_dual_split_rowtile4_gemv_f32_f32_out,
    gguf_q8_0_dp4a_gemv_f32_f32_out,
    gguf_q8_0_dp4a_triple_split_rowtile4_gemv_f32_f32_out,
)
from hipengine.kernels.hip_gfx1100.runtime import (
    build_runtime_state,
    record_f32_row_indexed,
)
from hipengine.speculative.weight_uploads import WeightUploadCache

from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import (
    build_mtp_nextn,
    mtp_add_f32,
    mtp_dense_attn_f32,
    mtp_linear_f32,
    mtp_rmsnorm_f32,
    mtp_rope_f32,
    mtp_sigmoid_gate_mul_f32,
    mtp_silu_mul_f32,
    mtp_split_q_gate_f32,
)
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf import GGMLQuantizationType
from hipengine.quant.gguf_x8 import repack_gguf_q6_k_x8, repack_gguf_q6_k_x8_dscale_f32
from hipengine.speculative.native_cycle import (
    NativeSpecCycleControl,
    NativeSpecCycleDType,
    NativeSpecCycleMode,
    NativeSpecCyclePointers,
    NativeSpecCycleShape,
    NativeSpecCycleStage,
    NativeSpecCycleStatePointers,
    NativeSpecCycleStatus,
)
# Importing the provider registers the gfx1100 proposal-graph launcher factory.
from hipengine.speculative import native_cycle_graph as _native_cycle_graph_registration  # noqa: F401

_Q8_1_BLOCK = 32
_Q8_1_BLOCK_BYTES = 36
_DRAFT_DENSE_Q8_DP4A_STAGES_ENV = "HIPENGINE_RESIDENT_MTP_DRAFT_DENSE_Q8_DP4A_STAGES"
_DRAFT_DENSE_Q8_DP4A_DRAFT_STAGES = frozenset(
    {"project", "qkv", "attn_out", "shared_gate_up", "shared_down"}
)
_DRAFT_DENSE_Q8_DP4A_INIT_STAGES = frozenset({"init_project", "init_kv"})
_DRAFT_DENSE_Q8_DP4A_ALL_STAGES = _DRAFT_DENSE_Q8_DP4A_DRAFT_STAGES | _DRAFT_DENSE_Q8_DP4A_INIT_STAGES


def _stage_add(timings: dict[str, float] | None, name: str, ms: float) -> None:
    if timings is None:
        return
    if ms < 0.0:
        raise RuntimeError(f"negative resident MTP stage timing for {name}: {ms}")
    timings[name] = timings.get(name, 0.0) + float(ms)


class _GpuEventStageRecorder:
    """HIP-event timing for queued draft work without per-stage sync points."""

    def __init__(self, runtime: HipRuntime, *, enabled: bool, stream: int = 0) -> None:
        self.runtime = runtime
        self.enabled = bool(enabled)
        self.stream = int(stream)
        self._last_event: int | None = None
        self._intervals: list[tuple[str, int | None, int, int]] = []
        self._events: list[int] = []
        self._pool: list[int] = []

    def reserve(self, count: int) -> None:
        if not self.enabled:
            return
        for _ in range(max(0, int(count))):
            self._pool.append(self._create_event())

    def start(self) -> None:
        if not self.enabled:
            return
        self._last_event = self._new_event()
        self.runtime.event_record(self._last_event, self.stream)

    def mark(self, name: str, *, depth: int | None = None) -> None:
        if not self.enabled:
            return
        if self._last_event is None:
            self.start()
        assert self._last_event is not None
        event = self._new_event()
        self.runtime.event_record(event, self.stream)
        self._intervals.append((str(name), None if depth is None else int(depth), self._last_event, event))
        self._last_event = event

    def resolve_into(self, timings: dict[str, float] | None) -> None:
        if not self.enabled:
            return
        try:
            for name, depth, start, stop in self._intervals:
                self.runtime.event_synchronize(stop)
                ms = self.runtime.event_elapsed_time_ms(start, stop)
                _stage_add(timings, name, ms)
                if depth is not None:
                    _stage_add(timings, f"{name}_d{depth}", ms)
                    _stage_add(timings, f"draft_gpu_depth{depth}_forward", ms)
                    if int(depth) == 0:
                        _stage_add(timings, "draft_gpu_decode_initial", ms)
                    else:
                        _stage_add(timings, "draft_gpu_decode_next", ms)
        finally:
            self.close()

    def close(self) -> None:
        while self._pool:
            self.runtime.event_destroy(self._pool.pop())
        while self._events:
            self.runtime.event_destroy(self._events.pop())
        self._last_event = None
        self._intervals.clear()

    def _new_event(self) -> int:
        event = self._pool.pop() if self._pool else self._create_event()
        self._events.append(event)
        return event

    def _create_event(self) -> int:
        return self.runtime.event_create()


def _margins_from_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    top = float(scores[0])
    return [float(top - float(score)) for score in scores]


def _summary_float(value: float) -> float:
    return round(float(value), 8)


def _summarize_f32_row(
    row: np.ndarray,
    *,
    label: str,
    depth: int | None = None,
    token_id: int | None = None,
    position: int | None = None,
) -> dict[str, object]:
    values = np.ascontiguousarray(np.asarray(row, dtype=np.float32).reshape(-1))
    if values.size == 0:
        raise ValueError("cannot summarize an empty hidden row")
    values64 = values.astype(np.float64, copy=False)
    result: dict[str, object] = {
        "label": str(label),
        "size": int(values.size),
        "sha256_16": hashlib.sha256(values.view(np.uint8)).hexdigest()[:16],
        "mean": _summary_float(np.mean(values64)),
        "rms": _summary_float(np.sqrt(np.mean(values64 * values64))),
        "min": _summary_float(np.min(values64)),
        "max": _summary_float(np.max(values64)),
        "first8": [_summary_float(x) for x in values[:8]],
        "last8": [_summary_float(x) for x in values[-8:]],
    }
    if depth is not None:
        result["depth"] = int(depth)
    if token_id is not None:
        result["token_id"] = int(token_id)
    if position is not None:
        result["position"] = int(position)
    return result


def _bf16_host_to_f32(array: np.ndarray) -> np.ndarray:
    raw = np.asarray(array)
    if raw.dtype == np.float32:
        return np.ascontiguousarray(raw, dtype=np.float32)
    if raw.dtype not in (np.uint16, np.int16):
        return np.ascontiguousarray(raw.astype(np.float32), dtype=np.float32)
    out = np.empty(raw.shape, dtype=np.float32)
    out.view(np.uint32)[:] = raw.astype(np.uint32) << 16
    return np.ascontiguousarray(out, dtype=np.float32)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "off", "no", ""}


def _parse_draft_dense_q8_dp4a_stages(*, enabled: bool) -> frozenset[str]:
    raw = os.environ.get(_DRAFT_DENSE_Q8_DP4A_STAGES_ENV)
    if raw is None or raw.strip() == "":
        return _DRAFT_DENSE_Q8_DP4A_ALL_STAGES if enabled else frozenset()
    stages: set[str] = set()
    for part in raw.split(","):
        token = part.strip().lower().replace("-", "_")
        if not token:
            continue
        if token in {"0", "false", "off", "no", "none"}:
            return frozenset()
        if token == "all":
            stages.update(_DRAFT_DENSE_Q8_DP4A_ALL_STAGES)
        elif token == "draft":
            stages.update(_DRAFT_DENSE_Q8_DP4A_DRAFT_STAGES)
        elif token == "init":
            stages.update(_DRAFT_DENSE_Q8_DP4A_INIT_STAGES)
        elif token in _DRAFT_DENSE_Q8_DP4A_ALL_STAGES:
            stages.add(token)
        else:
            choices = ", ".join(sorted(_DRAFT_DENSE_Q8_DP4A_ALL_STAGES | {"all", "draft", "init"}))
            raise ValueError(f"{_DRAFT_DENSE_Q8_DP4A_STAGES_ENV} contains unknown stage {part!r}; choices: {choices}")
    return frozenset(stages)


def _env_choice(name: str, default: str, choices: set[str]) -> str:
    raw = os.environ.get(name, default).strip().lower()
    if raw not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}")
    return raw


def apply_moe_down_combine(
    *,
    gate_bf16_ptr: int,
    up_bf16_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    shared_out_ptr: int,
    shared_gate_logit_ptr: int,
    residual_ptr: int,
    down_exps_ptr: int,
    inter_bf16_ptr: int,
    down_out_bf16_ptr: int,
    attended_bf16_ptr: int,
    shared_bf16_ptr: int,
    ffn_out_bf16_ptr: int,
    ffn_out_f32_ptr: int,
    top_k: int,
    inter: int,
    hidden: int,
    num_experts: int,
    silu_lib,
    k_lib,
    combine_lib,
    cast_lib,
    q4_lib=None,
    runtime: HipRuntime | None = None,
    stream: int = 0,
    stage_marker=None,
    selected_silu_down_fused: bool = False,
    down_exps_qtype: GGMLQuantizationType = GGMLQuantizationType.Q5_K,
) -> None:
    """Device-resident NextN selected-MoE down + combine (no host readback).

    Mirrors the verifier's proven sequence so the draft path matches its bf16
    precision: one ``silu_mul`` over all ``top_k`` experts, one selected-down
    GEMV that reads the device ``selected`` indices (raw Q5_K/Q6_K/Q4_K,
    selected order: ``out[k] = down[selected[k]] @ inter[k]``), and one combine
    that folds the routing-weighted expert sum + sigmoid-gated shared expert +
    residual.  The expert indices and routing weights never leave the GPU.

    ``residual`` / ``shared_out`` are the draft's f32 buffers; they are cast to
    bf16 to feed the bf16 combine kernel, whose bf16 output is cast back to f32
    in ``ffn_out_f32_ptr`` for the downstream RMSNorm.
    """
    runtime = runtime or get_hip_runtime()
    fused_qtypes = {
        GGMLQuantizationType.Q5_K: gguf_q5_k_selected_silu_gemv_bf16_bf16_out,
        GGMLQuantizationType.Q6_K: gguf_q6_k_selected_silu_gemv_bf16_bf16_out,
    }
    selected_qtypes = {
        GGMLQuantizationType.Q5_K: (
            gguf_q5_k_selected_gemv_bf16_bf16_out,
            k_lib,
        ),
        GGMLQuantizationType.Q6_K: (
            gguf_q6_k_selected_gemv_bf16_bf16_out,
            k_lib,
        ),
        GGMLQuantizationType.Q4_K: (
            gguf_q4_k_selected_gemv_bf16_bf16_out,
            q4_lib,
        ),
    }
    if selected_silu_down_fused and down_exps_qtype in fused_qtypes:
        # Exact replacement for silu_mul_separate_out_bf16 + selected down:
        # the fused kernel rounds SiLU(gate)*up to bf16 before the dot.
        fused_qtypes[down_exps_qtype](
            gate_bf16_ptr, up_bf16_ptr, selected_ptr, down_exps_ptr, down_out_bf16_ptr,
            top_k, top_k, num_experts, inter, hidden,
            stream=stream, library=k_lib, runtime=runtime,
        )
        if stage_marker is not None:
            stage_marker("draft_run_moe_selected_silu_down_fused")
    else:
        # SiLU(gate) * up over all top_k experts at once (bf16 in/out).
        silu_mul_separate_out_bf16(
            gate_bf16_ptr, up_bf16_ptr, inter_bf16_ptr, top_k, inter,
            stream=stream, library=silu_lib, runtime=runtime,
        )
        if stage_marker is not None:
            stage_marker("draft_run_moe_selected_silu")
        # Selected-down GEMV: each expert consumes its own intermediate row
        # (x_rows == rows == top_k  =>  lanes_per_x_row == 1  =>  x_row == row).
        if down_exps_qtype not in selected_qtypes:
            raise NotImplementedError(
                f"resident GGUF MTP draft selected down does not support {down_exps_qtype.name}"
            )
        selected_fn, selected_lib = selected_qtypes[down_exps_qtype]
        if selected_lib is None:
            selected_lib = build_gguf_q4_k_gemv(load=True)
        selected_fn(
            inter_bf16_ptr, selected_ptr, down_exps_ptr, down_out_bf16_ptr,
            top_k, top_k, num_experts, inter, hidden,
            stream=stream, library=selected_lib, runtime=runtime,
        )
        if stage_marker is not None:
            stage_marker("draft_run_moe_selected_down")
    # Cast the f32 residual + shared-expert output to bf16 for the combine.
    f32_to_bf16(residual_ptr, attended_bf16_ptr, hidden, stream=stream, library=cast_lib, runtime=runtime)
    f32_to_bf16(shared_out_ptr, shared_bf16_ptr, hidden, stream=stream, library=cast_lib, runtime=runtime)
    if stage_marker is not None:
        stage_marker("draft_run_moe_combine_cast_inputs")
    # routing-weighted expert sum + sigmoid(gate)*shared + residual, in one launch.
    weighted_sum_shared_gate_combine_residual_out_bf16_f32w(
        down_out_bf16_ptr, routing_ptr, shared_bf16_ptr, shared_gate_logit_ptr,
        attended_bf16_ptr, ffn_out_bf16_ptr, top_k, hidden,
        stream=stream, library=combine_lib, runtime=runtime,
    )
    bf16_to_f32(ffn_out_bf16_ptr, ffn_out_f32_ptr, hidden, stream=stream, library=cast_lib, runtime=runtime)
    if stage_marker is not None:
        stage_marker("draft_run_moe_weighted_combine")


class NativeSpecProposalGraphUnsupportedError(RuntimeError):
    """The reusable B1/B2 proposal graph cannot represent this invocation."""


@dataclass
class _NativeMTPProposalGraph:
    runner: "Qwen35GGUFResidentMTPDraftRunner"
    graph: int
    graph_exec: int
    stream: int
    launcher: object
    control: NativeSpecCycleControl
    budget: int
    top_k: int
    key_cache: DeviceBuffer
    value_cache: DeviceBuffer
    cache_capacity: int
    attention_capacity: int
    rotary_dim: int
    capture_wall_ms: float
    capture_reported: bool = False
    closed: bool = False

    def launch(
        self,
        hidden_seed_ptr: int,
        *,
        start_token: int,
        start_position: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_cache_len: int,
        stage_timings: dict[str, float] | None,
    ) -> tuple[list[int], list[list[int]], int]:
        if self.closed:
            raise RuntimeError("native MTP proposal graph is closed")
        runner = self.runner
        runtime = runner.runtime or get_hip_runtime()
        n = int(self.budget)
        cache_len = int(dense_cache_len)
        if cache_len < 0 or cache_len + n > int(self.cache_capacity):
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph exceeds its draft KV allocation"
            )
        if cache_len + n > int(self.attention_capacity):
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph exceeds its captured attention bucket"
            )
        token = int(start_token)
        if token < 0 or token >= int(runner.token_embd_f32.shape[0]):
            raise ValueError("draft token id outside embedding table")
        positions = np.arange(n, dtype=np.int64) + int(start_position)
        if positions[0] < 0 or int(positions[-1]) >= int(np.asarray(rope_cos).shape[0]):
            raise ValueError("native proposal graph exceeds the supplied RoPE table")
        contexts = np.arange(n, dtype=np.int64) + cache_len + 1
        cache_indices = np.arange(n, dtype=np.int64) + cache_len
        d = int(runner.qk_head_dim)
        rope_w = int(np.asarray(rope_cos).shape[1])
        cos_strided = np.zeros((n, d), dtype=np.float32)
        sin_strided = np.zeros((n, d), dtype=np.float32)
        cos_strided[:, :rope_w] = np.asarray(rope_cos[positions], dtype=np.float32)
        sin_strided[:, :rope_w] = np.asarray(rope_sin[positions], dtype=np.float32)
        embed = np.ascontiguousarray(
            runner.token_embd_f32[token:token + 1], dtype=np.float32
        )
        host_staging = (
            embed,
            np.ascontiguousarray(cos_strided),
            np.ascontiguousarray(sin_strided),
            np.ascontiguousarray(positions),
            np.ascontiguousarray(contexts),
            np.ascontiguousarray(cache_indices),
        )

        seed_start = time.perf_counter()
        runtime.memcpy_async(
            runner.seed_a.ptr,
            int(hidden_seed_ptr),
            runner.hidden_size * 4,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            self.stream,
        )
        _stage_add(stage_timings, "draft_seed_upload", (time.perf_counter() - seed_start) * 1000.0)
        prepare_start = time.perf_counter()
        for dst, src in (
            (runner.token_embed, host_staging[0]),
            (runner.cos_all, host_staging[1]),
            (runner.sin_all, host_staging[2]),
            (runner.pos_all, host_staging[3]),
            (runner.ctx_all, host_staging[4]),
            (runner.cache_index_all, host_staging[5]),
        ):
            runtime.memcpy_async(
                dst.ptr,
                host_array_ptr(src),
                src.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
                self.stream,
            )
        _stage_add(stage_timings, "draft_prepare_inputs", (time.perf_counter() - prepare_start) * 1000.0)

        control = replace(
            self.control,
            cycle_id=int(self.launcher.launch_count),
            transaction_id=int(self.launcher.launch_count),
        )
        submit_start = time.perf_counter()
        result = self.launcher.launch(control)
        submit_ms = (time.perf_counter() - submit_start) * 1000.0
        if result.status is not NativeSpecCycleStatus.COMPLETE:
            raise RuntimeError(
                "native MTP proposal graph failed: "
                f"status={result.status.name} error={result.error.name} "
                f"backend_error={result.backend_error_code}"
            )
        _stage_add(stage_timings, "native_spec_proposal_submit", submit_ms)
        _stage_add(stage_timings, "draft_device_chain_drain", submit_ms)
        capture_ms = 0.0 if self.capture_reported else float(self.capture_wall_ms)
        if capture_ms:
            _stage_add(stage_timings, "native_spec_proposal_capture", capture_ms)
        self.capture_reported = True

        topk_host = np.empty((n, int(self.top_k)), dtype=np.int32)
        readback_start = time.perf_counter()
        copy_device_to_host(
            host_array_ptr(topk_host),
            DeviceBuffer(runner.topk_all.ptr, topk_host.nbytes),
            topk_host.nbytes,
            runtime=runtime,
        )
        readback_ms = (time.perf_counter() - readback_start) * 1000.0
        _stage_add(stage_timings, "draft_topk_d2h", readback_ms)
        _stage_add(stage_timings, "draft_topk_readback", submit_ms + readback_ms)
        tokens = [int(topk_host[depth, 0]) for depth in range(n)]
        rows = [[int(value) for value in topk_host[depth].tolist()] for depth in range(n)]
        runner.last_proposal_native_graph = True
        runner.last_proposal_graph_submit_ms = submit_ms
        runner.last_proposal_graph_capture_ms = capture_ms
        self.control = control
        return tokens, rows, cache_len + n

    @property
    def launch_count(self) -> int:
        return int(self.launcher.launch_count)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        runtime = self.runner.runtime or get_hip_runtime()
        try:
            runtime.graph_exec_destroy(self.graph_exec)
        finally:
            try:
                runtime.graph_destroy(self.graph)
            finally:
                runtime.stream_destroy(self.stream)


@dataclass
class Qwen35GGUFResidentMTPDraftRunner:
    """Device-resident chain runner for the real Qwen3.6 GGUF NextN block."""

    weights: dict[str, tuple[np.ndarray, object, object]]
    token_embd_f32: np.ndarray
    runtime: HipRuntime | None = None
    vocab_cap: int = 32768
    device_chain_enabled: bool | None = None
    prewarm_device_chain: bool = False
    sync_stage_timings: bool = False
    gpu_event_stage_timings: bool = False
    compiler_version: str | None = None
    require_cached_build: bool = False
    num_heads: int = 16
    num_kv_heads: int = 2
    experts_used: int = 8
    eps: float = 1e-6
    upload_cache: WeightUploadCache | None = None
    _owns_upload_cache: bool = field(default=False, init=False)
    _buffers: list[DeviceBuffer] = field(default_factory=list, init=False)
    last_top1_probs: list[float] = field(default_factory=list, init=False)
    last_stage_timings_ms: dict[str, float] = field(default_factory=dict, init=False)
    last_hidden_state_summaries: list[dict[str, object]] = field(default_factory=list, init=False)
    last_proposal_native_graph: bool = field(default=False, init=False)
    last_proposal_graph_capture_ms: float = field(default=0.0, init=False)
    last_proposal_graph_submit_ms: float = field(default=0.0, init=False)
    _native_proposal_graphs: dict[tuple[int, ...], _NativeMTPProposalGraph] = field(
        default_factory=dict, init=False
    )
    _proposal_runtime_state_lib: object | None = field(default=None, init=False)
    _native_proposal_key_cache: DeviceBuffer | None = field(default=None, init=False)
    _native_proposal_value_cache: DeviceBuffer | None = field(default=None, init=False)
    _native_proposal_kv_capacity: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.runtime = self.runtime or get_hip_runtime()
        self._owns_upload_cache = self.upload_cache is None
        if self.upload_cache is None:
            self.upload_cache = WeightUploadCache()
        self.hidden_size = int(self.token_embd_f32.shape[1])
        self.qk_head_dim = int(np.asarray(self._get("blk.40.attn_q_norm.weight")).shape[0])
        self.value_head_dim = self.qk_head_dim
        self.inter_dim = int(self._get("blk.40.ffn_gate_exps.weight").shape[1])
        self.vocab = min(int(self.vocab_cap), int(self._get("output.weight").shape[0]))
        if self.vocab <= 0 or self.vocab % 8 != 0:
            raise ValueError("resident GGUF MTP vocab cap must be positive and divisible by 8")
        self._check_real_model_qtypes()
        build_kwargs = {
            "load": True,
            "compiler_version": self.compiler_version,
            "require_cached": bool(self.require_cached_build),
        }
        draft_dense_q8_dp4a_requested = _env_flag("HIPENGINE_RESIDENT_MTP_DRAFT_DENSE_Q8_DP4A", False)
        self._draft_dense_q8_dp4a_stages = _parse_draft_dense_q8_dp4a_stages(
            enabled=draft_dense_q8_dp4a_requested
        )
        self._draft_dense_q8_dp4a_enabled = bool(self._draft_dense_q8_dp4a_stages)
        self._selected_silu_down_fused = _env_flag(
            "HIPENGINE_RESIDENT_MTP_DRAFT_SELECTED_SILU_DOWN_FUSED", False
        )
        self._mtp_lib = build_mtp_nextn(**build_kwargs)
        self._k_lib = build_gguf_k_gemv(**build_kwargs)
        self._q4_lib = build_gguf_q4_k_gemv(**build_kwargs)
        self._q6_pack8_lib = build_gguf_q6_k_pack8_gemv(**build_kwargs)
        self._q8_dp4a_lib = (
            build_gguf_q8_0_dp4a_gemv(**build_kwargs)
            if self._draft_dense_q8_dp4a_enabled
            else None
        )
        self._cast_lib = build_cast(**build_kwargs)
        self._router_lib = build_qwen35_router(**build_kwargs)
        self._lm_head_lib = build_lm_head(**build_kwargs)
        self._silu_lib = build_paro_silu(**build_kwargs)
        self._combine_lib = build_paro_combine(**build_kwargs)
        self._gather_lib = build_gather(**build_kwargs)
        self._q6_top1_dp4a_enabled = _env_flag("HIPENGINE_RESIDENT_MTP_DRAFT_Q6_TOP1_DP4A", False)
        self._q6_top1_stage1_shape = _env_choice(
            "HIPENGINE_GGUF_Q6_TOP1_STAGE1_SHAPE",
            "pack8",
            {"pack8", "pack16", "pack8_llama", "pack8_scalehoist", "row", "x8", "x8_dscale"},
        )
        if self._q6_top1_stage1_shape == "pack16" and self.vocab % 16 != 0:
            raise ValueError("pack16 Q6 top-1 diagnostic requires vocab divisible by 16")
        self._router_row_parallel_enabled = _env_flag("HIPENGINE_RESIDENT_MTP_DRAFT_ROUTER_ROW_PARALLEL", False)
        self._device_chain_enabled = bool(self.device_chain_enabled)
        # Max draft depth the precomputed-rope / topk-accumulator buffers cover.
        self._draft_chain_cap = 16
        self._embed_table_f32: DeviceBuffer | None = None
        from hipengine.generation.construction import ConstructionOwner

        with ConstructionOwner() as construction:
            construction.take(self)
            self._upload_weights()
            self._allocate_buffers()
            if self.prewarm_device_chain and self._device_chain_enabled:
                self.ensure_device_chain_ready()
            construction.release()

    def _get(self, name: str) -> np.ndarray:
        return self.weights[name][0]

    def _qt(self, name: str) -> GGMLQuantizationType:
        return GGMLQuantizationType(self.weights[name][1])

    def _dense_gemv_f32(
        self,
        x_ptr: int,
        weight_name: str,
        weight_ptr: int,
        out_ptr: int,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        stream: int = 0,
    ) -> None:
        """Launch one dense draft projection for its uploaded GGUF type."""

        runtime = self.runtime or get_hip_runtime()
        qtype = self._qt(weight_name)
        if qtype == GGMLQuantizationType.Q8_0:
            gguf_q8_0_gemv_f32_f32_out(
                x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
                stream=stream, library=self._k_lib, runtime=runtime,
            )
        elif qtype == GGMLQuantizationType.Q4_K:
            gguf_q4_k_gemv_f32_f32_out(
                x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
                stream=stream, library=self._q4_lib, runtime=runtime,
            )
        elif qtype == GGMLQuantizationType.Q5_K:
            gguf_q5_k_gemv_f32_f32_out(
                x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
                stream=stream, library=self._k_lib, runtime=runtime,
            )
        elif qtype == GGMLQuantizationType.Q6_K:
            gguf_q6_k_gemv_f32_f32_out(
                x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
                stream=stream, library=self._k_lib, runtime=runtime,
            )
        else:
            raise NotImplementedError(
                f"resident GGUF MTP draft dense projection {weight_name} "
                f"does not support {qtype.name}"
            )

    def _check_real_model_qtypes(self) -> None:
        dense_types = (
            GGMLQuantizationType.Q8_0,
            GGMLQuantizationType.Q4_K,
            GGMLQuantizationType.Q5_K,
            GGMLQuantizationType.Q6_K,
        )
        expected = {
            "blk.40.nextn.eh_proj.weight": dense_types,
            "blk.40.attn_q.weight": dense_types,
            "blk.40.attn_k.weight": dense_types,
            "blk.40.attn_v.weight": dense_types,
            "blk.40.attn_output.weight": dense_types,
            "blk.40.ffn_gate_exps.weight": (GGMLQuantizationType.Q4_K,),
            "blk.40.ffn_up_exps.weight": (GGMLQuantizationType.Q4_K,),
            "blk.40.ffn_down_exps.weight": (
                GGMLQuantizationType.Q5_K,
                GGMLQuantizationType.Q6_K,
                GGMLQuantizationType.Q4_K,
            ),
            "blk.40.ffn_gate_shexp.weight": dense_types,
            "blk.40.ffn_up_shexp.weight": dense_types,
            "blk.40.ffn_down_shexp.weight": dense_types,
            "output.weight": (GGMLQuantizationType.Q6_K,),
        }
        for name, allowed in expected.items():
            qtype = self._qt(name)
            if qtype not in allowed:
                names = "/".join(value.name for value in allowed)
                raise NotImplementedError(
                    f"resident GGUF MTP draft expects {name} in {names}, got {qtype.name}"
                )

    def _upload(self, name: str, data: np.ndarray | None = None) -> DeviceBuffer:
        array = self._get(name) if data is None else data
        return self.upload_cache.upload(
            f"resident_mtp:{name}", np.ascontiguousarray(array), runtime=self.runtime
        )

    def _upload_weights(self) -> None:
        self.eh_proj = self._upload("blk.40.nextn.eh_proj.weight")
        self.hnorm = self._upload("blk.40.nextn.hnorm.weight")
        self.enorm = self._upload("blk.40.nextn.enorm.weight")
        self.attn_norm = self._upload("blk.40.attn_norm.weight")
        self.wq = self._upload("blk.40.attn_q.weight")
        self.wk = self._upload("blk.40.attn_k.weight")
        self.wv = self._upload("blk.40.attn_v.weight")
        self.wo = self._upload("blk.40.attn_output.weight")
        self.q_norm = self._upload("blk.40.attn_q_norm.weight")
        self.k_norm = self._upload("blk.40.attn_k_norm.weight")
        self.post_norm_weight = self._upload("blk.40.post_attention_norm.weight")
        self.router_weight_f32 = self._upload(
            "blk.40.ffn_gate_inp.weight:f32",
            _bf16_host_to_f32(self._get("blk.40.ffn_gate_inp.weight")),
        )
        self.shared_gate_vec_f32 = self._upload(
            "blk.40.ffn_gate_inp_shexp.weight:f32",
            _bf16_host_to_f32(self._get("blk.40.ffn_gate_inp_shexp.weight")).reshape(1, self.hidden_size),
        )
        self.gate_exps = self._upload("blk.40.ffn_gate_exps.weight")
        self.up_exps = self._upload("blk.40.ffn_up_exps.weight")
        self.down_exps = self._upload("blk.40.ffn_down_exps.weight")
        self.shared_gate = self._upload("blk.40.ffn_gate_shexp.weight")
        self.shared_up = self._upload("blk.40.ffn_up_shexp.weight")
        self.shared_down = self._upload("blk.40.ffn_down_shexp.weight")
        self.shared_head_norm = self._upload("blk.40.nextn.shared_head_norm.weight")
        self.shared_head = self._upload("output.weight")
        self.shared_head_x8: DeviceBuffer | None = None
        self.shared_head_x8_dscale: DeviceBuffer | None = None
        if self._q6_top1_stage1_shape in {"x8", "x8_dscale"}:
            raw_head = np.ascontiguousarray(self._get("output.weight")[: self.vocab], dtype=np.uint8)
            packed_head = np.ascontiguousarray(repack_gguf_q6_k_x8(raw_head.reshape(1, self.vocab, -1)).tiles[0])
            self.shared_head_x8 = self._upload(f"output.weight:q6_x8_top1:vocab{self.vocab}", packed_head)
            if self._q6_top1_stage1_shape == "x8_dscale":
                packed_dscale = repack_gguf_q6_k_x8_dscale_f32(raw_head.reshape(1, self.vocab, -1))[0]
                self.shared_head_x8_dscale = self._upload(
                    f"output.weight:q6_x8_dscale_top1:vocab{self.vocab}",
                    np.ascontiguousarray(packed_dscale, dtype=np.float32),
                )

    def _malloc(self, nbytes: int) -> DeviceBuffer:
        buf = malloc(int(nbytes), runtime=self.runtime)
        self._buffers.append(buf)
        return buf

    def _allocate_buffers(self) -> None:
        h = self.hidden_size
        heads = self.num_heads
        kv_heads = self.num_kv_heads
        d = self.qk_head_dim
        top_k = self.experts_used
        inter = self.inter_dim
        self.seed_a = self._malloc(h * 4)
        self.seed_b = self._malloc(h * 4)
        self.token_embed = self._malloc(h * 4)
        self.e_norm = self._malloc(h * 4)
        self.h_norm = self._malloc(h * 4)
        self.concat = self._malloc(h * 2 * 4)
        self.projected = self._malloc(h * 4)
        self.attn_normed = self._malloc(h * 4)
        self.q_full = self._malloc(heads * 2 * d * 4)
        self.query = self._malloc(heads * d * 4)
        self.gate = self._malloc(heads * d * 4)
        self.key_cur = self._malloc(kv_heads * d * 4)
        self.value_cur = self._malloc(kv_heads * d * 4)
        self.cos = self._malloc(d * 4)
        self.sin = self._malloc(d * 4)
        self.position_i64 = self._malloc(8)
        self.context_i64 = self._malloc(8)
        self.attn = self._malloc(heads * d * 4)
        self.gated = self._malloc(heads * d * 4)
        self.wo_out = self._malloc(h * 4)
        self.attended = self._malloc(h * 4)
        self.post_norm = self._malloc(h * 4)
        self.post_norm_bf16 = self._malloc(h * 2)
        self.router_logits = self._malloc(256 * 4)
        self.selected = self._malloc(top_k * 8)
        self.routing = self._malloc(top_k * 4)
        self.gate_bf16 = self._malloc(top_k * inter * 2)
        self.up_bf16 = self._malloc(top_k * inter * 2)
        self.shared_gate_out = self._malloc(inter * 4)
        self.shared_up_out = self._malloc(inter * 4)
        self.shared_inter = self._malloc(inter * 4)
        self.shared_out = self._malloc(h * 4)
        self.shared_gate_logit = self._malloc(4)
        self.ffn_out = self._malloc(h * 4)
        # Device-resident MoE-down + combine scratch (bf16, matches the verifier).
        self.inter_bf16 = self._malloc(top_k * inter * 2)
        self.down_out_bf16 = self._malloc(top_k * h * 2)
        self.attended_bf16 = self._malloc(h * 2)
        self.shared_bf16 = self._malloc(h * 2)
        self.ffn_out_bf16 = self._malloc(h * 2)
        self.head_normed_bf16 = self._malloc(h * 2)
        self.head_normed_q8_1 = self._malloc((h // 32) * 36)
        self.dense_q8_1: DeviceBuffer | None = None
        if self._draft_dense_q8_dp4a_enabled:
            max_dense_in = max(h * 2, h, heads * d, inter)
            if max_dense_in % _Q8_1_BLOCK != 0:
                raise ValueError("draft dense-Q8 dp4a inputs must be divisible by q8_1 block size 32")
            self.dense_q8_1 = self._malloc((max_dense_in // _Q8_1_BLOCK) * _Q8_1_BLOCK_BYTES)
        self.logits = self._malloc(self.vocab * 4)
        self.q6_top1_block_values = self._malloc(self.vocab * 4)
        self.q6_top1_block_indices = self._malloc(self.vocab * 4)
        self.topk_values = self._malloc(64 * 4)
        self.topk_indices = self._malloc(64 * 4)
        # Device-chain (sub-win B) scratch: per-depth rope/pos/ctx precomputed
        # once, top-k accumulated on device, single D->H at chain end.
        cap = self._draft_chain_cap
        self.cos_all = self._malloc(cap * d * 4)
        self.sin_all = self._malloc(cap * d * 4)
        self.pos_all = self._malloc(cap * 8)
        self.ctx_all = self._malloc(cap * 8)
        self.cache_index_all = self._malloc(cap * 8)
        self.topk_all = self._malloc(cap * top_k * 4)

    def _draft_dense_q8_dp4a_stage_enabled(self, stage: str) -> bool:
        if not bool(getattr(self, "_draft_dense_q8_dp4a_enabled", False)):
            return False
        stages = getattr(self, "_draft_dense_q8_dp4a_stages", None)
        return stages is None or str(stage) in stages

    def close(self) -> None:
        runtime = self.runtime or get_hip_runtime()
        for graph in tuple(self._native_proposal_graphs.values()):
            graph.close()
        self._native_proposal_graphs.clear()
        for buf in reversed(self._buffers):
            free(buf, runtime=runtime)
        self._buffers.clear()
        if self._owns_upload_cache and self.upload_cache is not None:
            self.upload_cache.close()

    def __enter__(self) -> "Qwen35GGUFResidentMTPDraftRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _try_dense_q8_dp4a_f32(
        self,
        x_ptr: int,
        qweight_ptr: int,
        out_ptr: int,
        *,
        stage: str,
        rows: int,
        in_features: int,
        out_features: int,
        stream: int = 0,
    ) -> bool:
        if (
            not self._draft_dense_q8_dp4a_enabled
            or not self._draft_dense_q8_dp4a_stage_enabled(stage)
            or self.dense_q8_1 is None
            or self._q8_dp4a_lib is None
        ):
            return False
        if int(rows) <= 0 or int(in_features) <= 0 or int(in_features) % _Q8_1_BLOCK != 0:
            return False
        required = int(rows) * (int(in_features) // _Q8_1_BLOCK) * _Q8_1_BLOCK_BYTES
        if int(self.dense_q8_1.nbytes) < required:
            return False
        runtime = self.runtime or get_hip_runtime()
        gguf_q4_k_quantize_f32_q8_1(
            x_ptr,
            self.dense_q8_1.ptr,
            int(rows),
            int(in_features),
            stream=stream,
            library=self._q4_lib,
            runtime=runtime,
        )
        gguf_q8_0_dp4a_gemv_f32_f32_out(
            self.dense_q8_1.ptr,
            qweight_ptr,
            out_ptr,
            int(rows),
            int(in_features),
            int(out_features),
            stream=stream,
            library=self._q8_dp4a_lib,
            runtime=runtime,
        )
        return True

    def _try_dense_q8_dp4a_dual_f32(
        self,
        x_ptr: int,
        qweight_a_ptr: int,
        qweight_b_ptr: int,
        out_a_ptr: int,
        out_b_ptr: int,
        *,
        stage: str,
        rows: int,
        in_features: int,
        out_features_a: int,
        out_features_b: int,
        stream: int = 0,
    ) -> bool:
        if (
            not self._draft_dense_q8_dp4a_enabled
            or not self._draft_dense_q8_dp4a_stage_enabled(stage)
            or self.dense_q8_1 is None
            or self._q8_dp4a_lib is None
        ):
            return False
        if int(rows) <= 0 or int(in_features) <= 0 or int(in_features) % _Q8_1_BLOCK != 0:
            return False
        required = int(rows) * (int(in_features) // _Q8_1_BLOCK) * _Q8_1_BLOCK_BYTES
        if int(self.dense_q8_1.nbytes) < required:
            return False
        runtime = self.runtime or get_hip_runtime()
        gguf_q4_k_quantize_f32_q8_1(
            x_ptr,
            self.dense_q8_1.ptr,
            int(rows),
            int(in_features),
            stream=stream,
            library=self._q4_lib,
            runtime=runtime,
        )
        gguf_q8_0_dp4a_dual_split_rowtile4_gemv_f32_f32_out(
            self.dense_q8_1.ptr,
            qweight_a_ptr,
            qweight_b_ptr,
            out_a_ptr,
            out_b_ptr,
            int(rows),
            int(in_features),
            int(out_features_a),
            int(out_features_b),
            stream=stream,
            library=self._q8_dp4a_lib,
            runtime=runtime,
        )
        return True

    def _try_dense_q8_dp4a_triple_f32(
        self,
        x_ptr: int,
        qweight_a_ptr: int,
        qweight_b_ptr: int,
        qweight_c_ptr: int,
        out_a_ptr: int,
        out_b_ptr: int,
        out_c_ptr: int,
        *,
        stage: str,
        rows: int,
        in_features: int,
        out_features_a: int,
        out_features_b: int,
        out_features_c: int,
        stream: int = 0,
    ) -> bool:
        if (
            not self._draft_dense_q8_dp4a_enabled
            or not self._draft_dense_q8_dp4a_stage_enabled(stage)
            or self.dense_q8_1 is None
            or self._q8_dp4a_lib is None
        ):
            return False
        if int(rows) <= 0 or int(in_features) <= 0 or int(in_features) % _Q8_1_BLOCK != 0:
            return False
        required = int(rows) * (int(in_features) // _Q8_1_BLOCK) * _Q8_1_BLOCK_BYTES
        if int(self.dense_q8_1.nbytes) < required:
            return False
        runtime = self.runtime or get_hip_runtime()
        gguf_q4_k_quantize_f32_q8_1(
            x_ptr,
            self.dense_q8_1.ptr,
            int(rows),
            int(in_features),
            stream=stream,
            library=self._q4_lib,
            runtime=runtime,
        )
        gguf_q8_0_dp4a_triple_split_rowtile4_gemv_f32_f32_out(
            self.dense_q8_1.ptr,
            qweight_a_ptr,
            qweight_b_ptr,
            qweight_c_ptr,
            out_a_ptr,
            out_b_ptr,
            out_c_ptr,
            int(rows),
            int(in_features),
            int(out_features_a),
            int(out_features_b),
            int(out_features_c),
            stream=stream,
            library=self._q8_dp4a_lib,
            runtime=runtime,
        )
        return True

    def _rotary_dim_from_rope_table(self, rope_cos: np.ndarray) -> int:
        width = int(np.asarray(rope_cos).shape[-1])
        if width <= 0 or width % 2 != 0:
            raise ValueError("RoPE table width must be a positive even rotary dimension")
        if width > self.qk_head_dim:
            raise ValueError("RoPE table width exceeds qk_head_dim")
        return width

    def ensure_device_chain_ready(self) -> None:
        """Preload resident state needed by the device-chained draft path."""

        self._ensure_embed_table()

    def ensure_native_proposal_kv_capacity(
        self,
        minimum_rows: int,
        *,
        bucket_rows: int = 1023,
    ) -> tuple[DeviceBuffer, DeviceBuffer, int]:
        """Return runner-owned FP32 draft K/V with graph-stable addresses."""

        required = int(minimum_rows)
        bucket = int(bucket_rows)
        if required <= 0 or bucket < required:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph draft K/V requirement exceeds its fixed bucket"
            )
        if (
            self._native_proposal_key_cache is not None
            and self._native_proposal_value_cache is not None
            and int(self._native_proposal_kv_capacity) >= required
        ):
            return (
                self._native_proposal_key_cache,
                self._native_proposal_value_cache,
                int(self._native_proposal_kv_capacity),
            )
        for graph in tuple(self._native_proposal_graphs.values()):
            graph.close()
        self._native_proposal_graphs.clear()
        row_bytes = int(self.num_kv_heads) * int(self.qk_head_dim) * 4
        self._native_proposal_key_cache = self._malloc(bucket * row_bytes)
        self._native_proposal_value_cache = self._malloc(bucket * row_bytes)
        self._native_proposal_kv_capacity = bucket
        return (
            self._native_proposal_key_cache,
            self._native_proposal_value_cache,
            int(self._native_proposal_kv_capacity),
        )

    def propose_chain(
        self,
        hidden_seed: np.ndarray,
        *,
        start_token: int,
        start_position: int,
        draft_n_max: int,
        top_k: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer | None = None,
        dense_value_cache: DeviceBuffer | None = None,
        dense_cache_len: int = 0,
        draft_p_min: float = 0.0,
        record_top1_probs: bool = False,
        record_topk_scores: bool = False,
        record_hidden_stats: bool = False,
        record_stage_stats: bool = False,
        record_cache_rows: tuple[int, ...] | list[int] | None = None,
        record_attention_debug: bool = False,
        record_stage_timings: bool = False,
    ) -> tuple[list[int], list[list[int]], int]:
        stage_timings: dict[str, float] | None = {} if record_stage_timings else None
        self.last_stage_timings_ms = stage_timings if stage_timings is not None else {}
        if draft_n_max <= 0:
            raise ValueError("draft_n_max must be positive")
        if top_k <= 0 or top_k > 64:
            raise ValueError("resident GGUF MTP top_k must be in 1..64")
        t_seed0 = time.perf_counter() if stage_timings is not None else 0.0
        hidden = np.ascontiguousarray(hidden_seed, dtype=np.float32)
        if hidden.shape != (1, self.hidden_size):
            raise ValueError("hidden_seed must have shape [1, hidden_size]")
        copy_host_array_to_device(self.seed_a, hidden, hidden.nbytes, runtime=self.runtime)
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_seed_upload", (time.perf_counter() - t_seed0) * 1000)
        return self._propose_chain_from_seed_buffer(
            start_token=start_token,
            start_position=start_position,
            draft_n_max=draft_n_max,
            top_k=top_k,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            dense_key_cache=dense_key_cache,
            dense_value_cache=dense_value_cache,
            dense_cache_len=dense_cache_len,
            draft_p_min=draft_p_min,
            record_top1_probs=record_top1_probs,
            record_topk_scores=record_topk_scores,
            record_hidden_stats=record_hidden_stats,
            record_stage_stats=record_stage_stats,
            record_cache_rows=record_cache_rows,
            record_attention_debug=record_attention_debug,
            stage_timings=stage_timings,
        )

    def propose_chain_from_device_seed(
        self,
        hidden_seed_ptr: int,
        *,
        start_token: int,
        start_position: int,
        draft_n_max: int,
        top_k: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer | None = None,
        dense_value_cache: DeviceBuffer | None = None,
        dense_cache_len: int = 0,
        draft_p_min: float = 0.0,
        record_top1_probs: bool = False,
        record_topk_scores: bool = False,
        record_hidden_stats: bool = False,
        record_stage_stats: bool = False,
        record_cache_rows: tuple[int, ...] | list[int] | None = None,
        record_attention_debug: bool = False,
        record_stage_timings: bool = False,
        stream: int = 0,
    ) -> tuple[list[int], list[list[int]], int]:
        """Run the draft chain from an already-resident target hidden seed."""

        self.last_proposal_native_graph = False
        self.last_proposal_graph_capture_ms = 0.0
        self.last_proposal_graph_submit_ms = 0.0
        stage_timings: dict[str, float] | None = {} if record_stage_timings else None
        self.last_stage_timings_ms = stage_timings if stage_timings is not None else {}
        ptr = int(hidden_seed_ptr)
        if ptr <= 0:
            raise ValueError("hidden_seed_ptr must be a non-zero device pointer")
        runtime = self.runtime or get_hip_runtime()
        t_seed0 = time.perf_counter() if stage_timings is not None else 0.0
        if stream:
            runtime.memcpy_async(
                self.seed_a.ptr,
                ptr,
                self.hidden_size * 4,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                stream,
            )
        else:
            runtime.memcpy(self.seed_a.ptr, ptr, self.hidden_size * 4, HipMemcpyKind.DEVICE_TO_DEVICE)
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_seed_upload", (time.perf_counter() - t_seed0) * 1000)
        return self._propose_chain_from_seed_buffer(
            start_token=start_token,
            start_position=start_position,
            draft_n_max=draft_n_max,
            top_k=top_k,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            dense_key_cache=dense_key_cache,
            dense_value_cache=dense_value_cache,
            dense_cache_len=dense_cache_len,
            draft_p_min=draft_p_min,
            record_top1_probs=record_top1_probs,
            record_topk_scores=record_topk_scores,
            record_hidden_stats=record_hidden_stats,
            record_stage_stats=record_stage_stats,
            record_cache_rows=record_cache_rows,
            record_attention_debug=record_attention_debug,
            stage_timings=stage_timings,
            stream=stream,
        )

    def propose_chain_from_device_seed_graph(
        self,
        hidden_seed_ptr: int,
        *,
        start_token: int,
        start_position: int,
        draft_n_max: int,
        top_k: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer | None = None,
        dense_value_cache: DeviceBuffer | None = None,
        dense_cache_len: int = 0,
        draft_p_min: float = 0.0,
        record_top1_probs: bool = False,
        record_topk_scores: bool = False,
        record_hidden_stats: bool = False,
        record_stage_stats: bool = False,
        record_cache_rows: tuple[int, ...] | list[int] | None = None,
        record_attention_debug: bool = False,
        record_stage_timings: bool = False,
        stream: int = 0,
    ) -> tuple[list[int], list[list[int]], int]:
        """Replay one strict B1/B2 NextN proposal as one native graph submit."""

        self.last_proposal_native_graph = False
        self.last_proposal_graph_capture_ms = 0.0
        self.last_proposal_graph_submit_ms = 0.0
        stage_timings: dict[str, float] | None = {} if record_stage_timings else None
        self.last_stage_timings_ms = stage_timings if stage_timings is not None else {}
        if int(hidden_seed_ptr) <= 0:
            raise ValueError("hidden_seed_ptr must be a non-zero device pointer")
        if not self._device_chain_enabled:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph requires the device-chained draft provider"
            )
        if int(draft_n_max) not in {1, 2} or int(top_k) != 1:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph supports only strict top-1 B1/B2 chains"
            )
        if float(draft_p_min) != 0.0 or any(
            (
                record_top1_probs,
                record_topk_scores,
                record_hidden_stats,
                record_stage_stats,
                bool(record_cache_rows),
                record_attention_debug,
            )
        ):
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph does not support diagnostic readbacks or confidence gates"
            )
        if stream:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph owns its capture stream"
            )
        if dense_key_cache is None or dense_value_cache is None:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph requires dense draft K/V allocations"
            )
        graph = self._get_or_capture_native_proposal_graph(
            budget=int(draft_n_max),
            top_k=int(top_k),
            rope_cos=rope_cos,
            dense_key_cache=dense_key_cache,
            dense_value_cache=dense_value_cache,
        )
        return graph.launch(
            int(hidden_seed_ptr),
            start_token=int(start_token),
            start_position=int(start_position),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            dense_cache_len=int(dense_cache_len),
            stage_timings=stage_timings,
        )

    def _get_or_capture_native_proposal_graph(
        self,
        *,
        budget: int,
        top_k: int,
        rope_cos: np.ndarray,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
    ) -> _NativeMTPProposalGraph:
        row_bytes = int(self.num_kv_heads) * int(self.qk_head_dim) * 4
        key_capacity, key_remainder = divmod(int(dense_key_cache.nbytes), row_bytes)
        value_capacity, value_remainder = divmod(int(dense_value_cache.nbytes), row_bytes)
        if key_remainder or value_remainder or key_capacity != value_capacity:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph requires aligned equal-capacity FP32 draft K/V"
            )
        rotary_dim = self._rotary_dim_from_rope_table(rope_cos)
        attention_capacity = min(int(key_capacity), 1023)
        key = (
            int(budget),
            int(top_k),
            int(dense_key_cache.ptr),
            int(dense_key_cache.nbytes),
            int(dense_value_cache.ptr),
            int(dense_value_cache.nbytes),
            int(key_capacity),
            int(attention_capacity),
            int(rotary_dim),
        )
        graph = self._native_proposal_graphs.get(key)
        if graph is not None and not graph.closed:
            return graph
        graph = self._capture_native_proposal_graph(
            budget=int(budget),
            top_k=int(top_k),
            dense_key_cache=dense_key_cache,
            dense_value_cache=dense_value_cache,
            cache_capacity=int(key_capacity),
            attention_capacity=int(attention_capacity),
            rotary_dim=int(rotary_dim),
        )
        self._native_proposal_graphs[key] = graph
        return graph

    def _capture_native_proposal_graph(
        self,
        *,
        budget: int,
        top_k: int,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
        cache_capacity: int,
        attention_capacity: int,
        rotary_dim: int,
    ) -> _NativeMTPProposalGraph:
        capture_start = time.perf_counter()
        self._ensure_embed_table()
        if self._proposal_runtime_state_lib is None:
            self._proposal_runtime_state_lib = build_runtime_state(
                load=True,
                compiler_version=self.compiler_version,
                require_cached=bool(self.require_cached_build),
            )
        factory = resolve(
            backend="hip_gfx1100",
            layer="speculative_cycle",
            quant="w4_gguf",
            variant="native_v1_b2_proposal_graph",
            missing="none",
        )
        if factory is None:
            raise NativeSpecProposalGraphUnsupportedError(
                "native proposal graph launcher is not registered"
            )
        runtime = self.runtime or get_hip_runtime()
        runtime.device_synchronize()
        stream = runtime.stream_create()
        graph = 0
        graph_exec = 0
        try:
            runtime.stream_begin_capture(stream)
            try:
                current_seed = self.seed_a
                next_seed = self.seed_b
                for depth in range(int(budget)):
                    self._run_one(
                        current_seed,
                        next_seed,
                        cos_ptr=self.cos_all.ptr + depth * self.qk_head_dim * 4,
                        sin_ptr=self.sin_all.ptr + depth * self.qk_head_dim * 4,
                        pos_ptr=self.pos_all.ptr + depth * 8,
                        ctx_ptr=self.ctx_all.ptr + depth * 8,
                        dense_key_cache=dense_key_cache,
                        dense_value_cache=dense_value_cache,
                        dense_cache_len=0,
                        rotary_dim=int(rotary_dim),
                        top1_out_ptr=self.topk_all.ptr + depth * int(top_k) * 4,
                        top1_next_embed_ptr=(
                            self.token_embed.ptr if depth + 1 < int(budget) else None
                        ),
                        dynamic_cache_index_ptr=self.cache_index_all.ptr + depth * 8,
                        dynamic_cache_capacity=int(cache_capacity),
                        dynamic_attention_capacity=int(attention_capacity),
                        runtime_state_library=self._proposal_runtime_state_lib,
                        stream=stream,
                    )
                    current_seed, next_seed = next_seed, current_seed
                graph = runtime.stream_end_capture(stream)
            except Exception:
                try:
                    runtime.stream_end_capture(stream)
                except Exception:
                    pass
                raise
            if not graph:
                raise RuntimeError("HIP returned a null native proposal graph")
            graph_exec = runtime.graph_instantiate(graph)
            if not graph_exec:
                raise RuntimeError("HIP returned a null native proposal graph executable")
            rows = int(budget) + 1
            control = NativeSpecCycleControl(
                cycle_id=0,
                transaction_id=0,
                stages=NativeSpecCycleStage.PROPOSE,
                mode=NativeSpecCycleMode.CHAIN,
                shape=NativeSpecCycleShape(
                    request_count=1,
                    request_capacity=1,
                    row_count=rows,
                    active_row_count=rows,
                    row_capacity=rows,
                    candidate_count=int(budget),
                    active_candidate_count=int(budget),
                    candidate_capacity=int(budget),
                    candidate_budget=int(budget),
                    span_count=rows,
                    span_capacity=rows,
                    max_live_count=int(attention_capacity),
                    context_bucket=int(attention_capacity),
                    hidden_size=int(self.hidden_size),
                    hidden_row_capacity=rows,
                    output_stride=rows,
                    metadata_dtype=NativeSpecCycleDType.INT64,
                    hidden_dtype=NativeSpecCycleDType.FP32,
                    kv_dtype=NativeSpecCycleDType.FP32,
                ),
                pointers=NativeSpecCyclePointers(
                    state=NativeSpecCycleStatePointers(
                        hidden_seed_in=self.seed_a.ptr,
                        candidate_token_ids=self.topk_all.ptr,
                        draft_key_cache=dense_key_cache.ptr,
                        draft_value_cache=dense_value_cache.ptr,
                    )
                ),
                stream=stream,
            )
            launcher = factory(
                graph_exec=graph_exec,
                runtime=runtime,
                bound_control=control,
                compiler_version=self.compiler_version,
                require_cached=bool(self.require_cached_build),
            )
            return _NativeMTPProposalGraph(
                runner=self,
                graph=graph,
                graph_exec=graph_exec,
                stream=stream,
                launcher=launcher,
                control=control,
                budget=int(budget),
                top_k=int(top_k),
                key_cache=dense_key_cache,
                value_cache=dense_value_cache,
                cache_capacity=int(cache_capacity),
                attention_capacity=int(attention_capacity),
                rotary_dim=int(rotary_dim),
                capture_wall_ms=(time.perf_counter() - capture_start) * 1000.0,
            )
        except Exception:
            if graph_exec:
                runtime.graph_exec_destroy(graph_exec)
            if graph:
                runtime.graph_destroy(graph)
            runtime.stream_destroy(stream)
            raise

    def _propose_chain_from_seed_buffer(
        self,
        *,
        start_token: int,
        start_position: int,
        draft_n_max: int,
        top_k: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer | None,
        dense_value_cache: DeviceBuffer | None,
        dense_cache_len: int,
        draft_p_min: float,
        record_top1_probs: bool = False,
        record_topk_scores: bool = False,
        record_hidden_stats: bool = False,
        record_stage_stats: bool = False,
        record_cache_rows: tuple[int, ...] | list[int] | None = None,
        record_attention_debug: bool = False,
        stage_timings: dict[str, float] | None = None,
        stream: int = 0,
    ) -> tuple[list[int], list[list[int]], int]:
        self.last_top1_probs = []
        self.last_topk_scores = []
        self.last_topk_margins = []
        self.last_hidden_state_summaries = []
        if draft_n_max <= 0:
            raise ValueError("draft_n_max must be positive")
        if top_k <= 0 or top_k > 64:
            raise ValueError("resident GGUF MTP top_k must be in 1..64")
        if (
            self._device_chain_enabled
            and draft_p_min <= 0.0
            and not bool(record_top1_probs)
            and not bool(record_hidden_stats)
            and not bool(record_stage_stats)
            and int(draft_n_max) <= self._draft_chain_cap
            and int(top_k) <= self.experts_used
        ):
            gpu_events = (
                _GpuEventStageRecorder(self.runtime or get_hip_runtime(), enabled=True, stream=stream)
                if bool(self.gpu_event_stage_timings) and stage_timings is not None
                else None
            )
            try:
                return self._propose_chain_device(
                    current_seed=self.seed_a,
                    next_seed=self.seed_b,
                    start_token=int(start_token),
                    start_position=int(start_position),
                    draft_n_max=int(draft_n_max),
                    top_k=int(top_k),
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    dense_key_cache=dense_key_cache,
                    dense_value_cache=dense_value_cache,
                    dense_cache_len=int(dense_cache_len),
                    stage_timings=stage_timings,
                    gpu_events=gpu_events,
                    stream=stream,
                )
            except BaseException:
                if gpu_events is not None:
                    gpu_events.close()
                raise
        current_seed = self.seed_a
        next_seed = self.seed_b
        current_token = int(start_token)
        current_pos = int(start_position)
        current_cache_len = int(dense_cache_len)
        tokens: list[int] = []
        topk_rows: list[list[int]] = []
        rotary_dim = self._rotary_dim_from_rope_table(rope_cos)
        if record_hidden_stats or record_stage_stats:
            self.last_hidden_state_summaries.append(
                self._summarize_seed_buffer(
                    current_seed,
                    label="draft_seed_input",
                    depth=-1,
                    token_id=current_token,
                    position=current_pos,
                )
            )
        for depth in range(int(draft_n_max)):
            t_prepare0 = time.perf_counter() if stage_timings is not None else 0.0
            if current_token < 0 or current_token >= int(self.token_embd_f32.shape[0]):
                raise ValueError("draft token id outside embedding table")
            embed = np.ascontiguousarray(self.token_embd_f32[current_token:current_token + 1], dtype=np.float32)
            copy_host_array_to_device(self.token_embed, embed, embed.nbytes, runtime=self.runtime)
            pos = np.asarray([current_pos], dtype=np.int64)
            ctx = np.asarray([current_cache_len + 1], dtype=np.int64)
            cos = np.ascontiguousarray(rope_cos[pos], dtype=np.float32)
            sin = np.ascontiguousarray(rope_sin[pos], dtype=np.float32)
            copy_host_array_to_device(self.cos, cos, cos.nbytes, runtime=self.runtime)
            copy_host_array_to_device(self.sin, sin, sin.nbytes, runtime=self.runtime)
            copy_host_array_to_device(self.position_i64, pos, pos.nbytes, runtime=self.runtime)
            copy_host_array_to_device(self.context_i64, ctx, ctx.nbytes, runtime=self.runtime)
            if stage_timings is not None:
                _stage_add(stage_timings, "draft_prepare_inputs", (time.perf_counter() - t_prepare0) * 1000)
            t_forward0 = time.perf_counter() if stage_timings is not None else 0.0
            self._run_one(
                current_seed,
                next_seed,
                cos_ptr=self.cos.ptr,
                sin_ptr=self.sin.ptr,
                pos_ptr=self.position_i64.ptr,
                ctx_ptr=self.context_i64.ptr,
                dense_key_cache=dense_key_cache,
                dense_value_cache=dense_value_cache,
                dense_cache_len=current_cache_len,
                rotary_dim=rotary_dim,
                stage_timings=stage_timings,
            )
            if record_stage_stats:
                self.last_hidden_state_summaries.extend(
                    self._summarize_draft_stage_buffers(
                        depth=depth,
                        token_id=current_token,
                        position=current_pos,
                        dense_key_cache=dense_key_cache,
                        dense_value_cache=dense_value_cache,
                        dense_cache_len=current_cache_len,
                        record_cache_rows=record_cache_rows,
                        record_attention_debug=record_attention_debug,
                    )
                )
            if record_hidden_stats:
                self.last_hidden_state_summaries.append(
                    self._summarize_seed_buffer(
                        next_seed,
                        label="draft_next_seed",
                        depth=depth,
                        token_id=current_token,
                        position=current_pos,
                    )
                )
            if stage_timings is not None:
                _stage_add(stage_timings, "draft_mtp_layer_forward", (time.perf_counter() - t_forward0) * 1000)
            t_topk0 = time.perf_counter() if stage_timings is not None else 0.0
            if bool(record_topk_scores):
                top_ids, top_scores, top1_prob = self._read_topk_with_scores(
                    top_k,
                    compute_top1_prob=bool(draft_p_min > 0.0 or record_top1_probs),
                )
                self.last_topk_scores.append(top_scores)
                self.last_topk_margins.append(_margins_from_scores(top_scores))
                if record_top1_probs:
                    self.last_top1_probs.append(float(top1_prob or 0.0))
                if top1_prob is not None and top1_prob < float(draft_p_min):
                    break
            elif draft_p_min > 0.0 or record_top1_probs:
                top_ids, top1_prob = self._read_topk_with_prob(top_k)
                if record_top1_probs:
                    self.last_top1_probs.append(float(top1_prob))
                if top1_prob < float(draft_p_min):
                    break
            else:
                top_ids = self._read_topk(top_k)
            if stage_timings is not None:
                _stage_add(stage_timings, "draft_topk_readback", (time.perf_counter() - t_topk0) * 1000)
            draft_token = int(top_ids[0])
            tokens.append(draft_token)
            topk_rows.append([int(token) for token in top_ids])
            if dense_key_cache is not None:
                current_cache_len += 1
            current_token = draft_token
            current_pos += 1
            current_seed, next_seed = next_seed, current_seed
        return tokens, topk_rows, current_cache_len

    def _summarize_device_f32(
        self,
        ptr_or_buffer: int | DeviceBuffer,
        elements: int,
        *,
        label: str,
        depth: int | None = None,
        token_id: int | None = None,
        position: int | None = None,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        count = int(elements)
        if count <= 0:
            raise ValueError("cannot summarize an empty device row")
        host = self._read_device_f32(ptr_or_buffer, count)
        result = _summarize_f32_row(
            host,
            label=label,
            depth=depth,
            token_id=token_id,
            position=position,
        )
        if extra:
            result.update(extra)
        return result

    def _read_device_f32(self, ptr_or_buffer: int | DeviceBuffer, elements: int) -> np.ndarray:
        runtime = self.runtime or get_hip_runtime()
        count = int(elements)
        if count <= 0:
            raise ValueError("cannot read an empty device row")
        host = np.empty(count, dtype=np.float32)
        if isinstance(ptr_or_buffer, DeviceBuffer):
            src = DeviceBuffer(ptr_or_buffer.ptr, count * 4)
        else:
            src = DeviceBuffer(int(ptr_or_buffer), count * 4)
        copy_device_to_host(host_array_ptr(host), src, host.nbytes, runtime=runtime)
        return host

    def _summarize_draft_stage_buffers(
        self,
        *,
        depth: int,
        token_id: int,
        position: int,
        dense_key_cache: DeviceBuffer | None,
        dense_value_cache: DeviceBuffer | None,
        dense_cache_len: int,
        record_cache_rows: tuple[int, ...] | list[int] | None = None,
        record_attention_debug: bool = False,
    ) -> list[dict[str, object]]:
        h = self.hidden_size
        heads = self.num_heads
        kv_heads = self.num_kv_heads
        d = self.qk_head_dim
        hd = heads * d
        kvd = kv_heads * d
        common = {
            "depth": int(depth),
            "token_id": int(token_id),
            "position": int(position),
        }
        summaries = [
            self._summarize_device_f32(self.token_embed, h, label="draft_stage_token_embed", **common),
            self._summarize_device_f32(self.e_norm, h, label="draft_stage_e_norm", **common),
            self._summarize_device_f32(self.h_norm, h, label="draft_stage_h_norm", **common),
            self._summarize_device_f32(self.projected, h, label="draft_stage_projected", **common),
            self._summarize_device_f32(self.attn_normed, h, label="draft_stage_attn_normed", **common),
            self._summarize_device_f32(self.query, hd, label="draft_stage_query_rope", **common),
            self._summarize_device_f32(self.key_cur, kvd, label="draft_stage_key_cur_rope", **common),
            self._summarize_device_f32(self.value_cur, kvd, label="draft_stage_value_cur", **common),
            self._summarize_device_f32(self.attn, hd, label="draft_stage_attn_pregate", **common),
            self._summarize_device_f32(self.gated, hd, label="draft_stage_attn_gated", **common),
            self._summarize_device_f32(self.wo_out, h, label="draft_stage_attn_out", **common),
            self._summarize_device_f32(self.attended, h, label="draft_stage_attn_residual", **common),
            self._summarize_device_f32(self.post_norm, h, label="draft_stage_attn_post_norm", **common),
            self._summarize_device_f32(self.ffn_out, h, label="draft_stage_ffn_out", **common),
        ]
        if dense_key_cache is not None:
            if dense_value_cache is None:
                raise ValueError("dense_value_cache is required with dense_key_cache")
            key_row_bytes = kvd * 4
            value_row_bytes = kvd * 4
            current_row = int(dense_cache_len)
            cache_common = {
                **common,
                "cache_tokens": current_row + 1,
                "cache_row": current_row,
            }
            summaries.append(
                self._summarize_device_f32(
                    dense_key_cache.ptr + current_row * key_row_bytes,
                    kvd,
                    label="draft_stage_dense_key_current",
                    extra=cache_common,
                )
            )
            summaries.append(
                self._summarize_device_f32(
                    dense_value_cache.ptr + current_row * value_row_bytes,
                    kvd,
                    label="draft_stage_dense_value_current",
                    extra=cache_common,
                )
            )
            if current_row > 0:
                prev_common = {
                    **common,
                    "cache_tokens": current_row + 1,
                    "cache_row": current_row - 1,
                }
                summaries.append(
                    self._summarize_device_f32(
                        dense_key_cache.ptr + (current_row - 1) * key_row_bytes,
                        kvd,
                        label="draft_stage_dense_key_prev",
                        extra=prev_common,
                    )
                )
                summaries.append(
                    self._summarize_device_f32(
                        dense_value_cache.ptr + (current_row - 1) * value_row_bytes,
                        kvd,
                        label="draft_stage_dense_value_prev",
                        extra=prev_common,
                    )
                )
            seen_rows = {current_row}
            if current_row > 0:
                seen_rows.add(current_row - 1)
            for raw_row in record_cache_rows or ():
                cache_row = int(raw_row)
                if cache_row < 0 or cache_row >= current_row + 1 or cache_row in seen_rows:
                    continue
                history_common = {
                    **common,
                    "cache_tokens": current_row + 1,
                    "cache_row": cache_row,
                }
                summaries.append(
                    self._summarize_device_f32(
                        dense_key_cache.ptr + cache_row * key_row_bytes,
                        kvd,
                        label="draft_stage_dense_key_history",
                        extra=history_common,
                    )
                )
                summaries.append(
                    self._summarize_device_f32(
                        dense_value_cache.ptr + cache_row * value_row_bytes,
                        kvd,
                        label="draft_stage_dense_value_history",
                        extra=history_common,
                    )
                )
                seen_rows.add(cache_row)
            if record_attention_debug:
                summaries.append(
                    self._summarize_attention_debug(
                        depth=depth,
                        token_id=token_id,
                        position=position,
                        dense_key_cache=dense_key_cache,
                        dense_value_cache=dense_value_cache,
                        dense_cache_len=dense_cache_len,
                    )
                )
        return summaries

    def _summarize_attention_debug(
        self,
        *,
        depth: int,
        token_id: int,
        position: int,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
        dense_cache_len: int,
    ) -> dict[str, object]:
        heads = self.num_heads
        kv_heads = self.num_kv_heads
        d = self.qk_head_dim
        if heads <= 0 or kv_heads <= 0 or d <= 0 or heads % kv_heads != 0:
            raise ValueError("invalid attention shape for MTP attention debug")
        cache_tokens = int(dense_cache_len) + 1
        if cache_tokens <= 0:
            raise ValueError("attention debug requires at least one cache row")
        query = self._read_device_f32(self.query, heads * d).reshape(heads, d)
        key = self._read_device_f32(
            dense_key_cache,
            cache_tokens * kv_heads * d,
        ).reshape(cache_tokens, kv_heads, d)
        value = self._read_device_f32(
            dense_value_cache,
            cache_tokens * kv_heads * d,
        ).reshape(cache_tokens, kv_heads, d)
        device_attn = self._read_device_f32(self.attn, heads * d).reshape(heads, d)
        kv_group = heads // kv_heads
        scale = np.float32(d ** -0.5)
        head_summaries: list[dict[str, object]] = []
        mean_abs_diffs: list[float] = []
        max_abs_diffs: list[float] = []
        for qh in range(heads):
            kh = qh // kv_group
            scores = np.empty(cache_tokens, dtype=np.float32)
            for row in range(cache_tokens):
                scores[row] = np.float32(np.dot(key[row, kh], query[qh]) * scale)
            max_score = np.float32(np.max(scores))
            exp_scores = np.exp((scores - max_score).astype(np.float32)).astype(np.float32)
            exp_sum = np.float32(np.sum(exp_scores, dtype=np.float32))
            weights = exp_scores / exp_sum if float(exp_sum) > 0.0 else np.zeros_like(exp_scores)
            cpu_out = np.zeros(d, dtype=np.float32)
            for row in range(cache_tokens):
                cpu_out += np.float32(weights[row]) * value[row, kh]
            diff = np.abs(cpu_out - device_attn[qh])
            mean_abs = float(np.mean(diff.astype(np.float64)))
            max_abs = float(np.max(diff.astype(np.float64)))
            mean_abs_diffs.append(mean_abs)
            max_abs_diffs.append(max_abs)
            top_count = min(5, cache_tokens)
            top_rows = np.argsort(weights)[-top_count:][::-1]
            probe_rows: list[int] = []
            for row in (0, 1, 2, cache_tokens - 2, cache_tokens - 1):
                if 0 <= row < cache_tokens and row not in probe_rows:
                    probe_rows.append(int(row))
            for row in top_rows:
                row_int = int(row)
                if row_int not in probe_rows and len(probe_rows) < 10:
                    probe_rows.append(row_int)
            head_summaries.append(
                {
                    "query_head": int(qh),
                    "kv_head": int(kh),
                    "visible_count": int(cache_tokens),
                    "max_score": _summary_float(float(max_score)),
                    "exp_sum": _summary_float(float(exp_sum)),
                    "query_first4": [_summary_float(float(x)) for x in query[qh, :4]],
                    "top_rows": [int(row) for row in top_rows],
                    "top_scores": [_summary_float(float(scores[row])) for row in top_rows],
                    "top_weights": [_summary_float(float(weights[row])) for row in top_rows],
                    "row_probes": [
                        {
                            "row": int(row),
                            "score": _summary_float(float(scores[row])),
                            "weight": _summary_float(float(weights[row])),
                            "key_first4": [_summary_float(float(x)) for x in key[row, kh, :4]],
                            "value_first4": [_summary_float(float(x)) for x in value[row, kh, :4]],
                        }
                        for row in probe_rows
                    ],
                    "cpu_out_first4": [_summary_float(float(x)) for x in cpu_out[:4]],
                    "device_out_first4": [_summary_float(float(x)) for x in device_attn[qh, :4]],
                    "cpu_device_mae": _summary_float(mean_abs),
                    "cpu_device_max_abs": _summary_float(max_abs),
                }
            )
        return {
            "label": "draft_stage_attention_debug",
            "depth": int(depth),
            "token_id": int(token_id),
            "position": int(position),
            "cache_tokens": int(cache_tokens),
            "heads": int(heads),
            "kv_heads": int(kv_heads),
            "head_dim": int(d),
            "scale": _summary_float(float(scale)),
            "cpu_device_mae_mean": _summary_float(float(np.mean(mean_abs_diffs))),
            "cpu_device_max_abs": _summary_float(float(np.max(max_abs_diffs))),
            "per_head": head_summaries,
        }

    def _summarize_seed_buffer(
        self,
        buffer: DeviceBuffer,
        *,
        label: str,
        depth: int | None = None,
        token_id: int | None = None,
        position: int | None = None,
    ) -> dict[str, object]:
        runtime = self.runtime or get_hip_runtime()
        host = np.empty((1, self.hidden_size), dtype=np.float32)
        copy_device_to_host(host_array_ptr(host), buffer, host.nbytes, runtime=runtime)
        return _summarize_f32_row(
            host[0],
            label=label,
            depth=depth,
            token_id=token_id,
            position=position,
        )

    def _ensure_embed_table(self) -> None:
        """Lazily upload the vocab-capped FP32 embedding rows for device gather.

        Draft tokens are always top-k of the capped LM head (``< self.vocab``),
        so the resident table covers every reachable depth-1+ token id.  The
        rows are an exact copy of ``token_embd_f32`` -> the device-chain draft
        embeddings are bit-identical to the host-gather path.
        """
        if self._embed_table_f32 is not None:
            return
        rows = int(self.vocab)
        table = np.ascontiguousarray(self.token_embd_f32[:rows], dtype=np.float32)
        self._embed_table_f32 = self.upload_cache.upload(
            f"resident_mtp:token_embd_f32:vocab{rows}:hidden{self.hidden_size}",
            table,
            runtime=self.runtime,
        )

    def _propose_chain_device(
        self,
        *,
        current_seed: DeviceBuffer,
        next_seed: DeviceBuffer,
        start_token: int,
        start_position: int,
        draft_n_max: int,
        top_k: int,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer | None,
        dense_value_cache: DeviceBuffer | None,
        dense_cache_len: int,
        stage_timings: dict[str, float] | None = None,
        gpu_events: _GpuEventStageRecorder | None = None,
        stream: int = 0,
    ) -> tuple[list[int], list[list[int]], int]:
        """Device-chained NextN draft: one drain + one D->H for the whole chain.

        Removes the per-depth ``device_synchronize`` + top-1 readback + host
        embedding re-upload (each a blocking transfer).  Per-depth rope / pos /
        ctx are precomputed and uploaded once; each depth's top-1 is gathered
        device-side from the resident embedding table to feed the next depth.
        """
        runtime = self.runtime or get_hip_runtime()
        n = int(draft_n_max)
        d = self.qk_head_dim
        t_ensure0 = time.perf_counter() if stage_timings is not None else 0.0
        self._ensure_embed_table()
        if stage_timings is not None:
            _stage_add(
                stage_timings,
                "draft_device_chain_ensure_embed_table",
                (time.perf_counter() - t_ensure0) * 1000,
            )
        if start_token < 0 or start_token >= int(self.token_embd_f32.shape[0]):
            raise ValueError("draft token id outside embedding table")
        t_prepare0 = time.perf_counter() if stage_timings is not None else 0.0
        # Depth-0 embedding: single host gather + upload (start_token may exceed
        # the capped resident table; depths 1+ are device-gathered).
        embed0 = np.ascontiguousarray(self.token_embd_f32[start_token:start_token + 1], dtype=np.float32)
        copy_host_array_to_device(self.token_embed, embed0, embed0.nbytes, runtime=runtime)
        # Precompute per-depth rope / position / context once; upload once.
        rope_w = int(np.asarray(rope_cos).shape[1])
        rotary_dim = self._rotary_dim_from_rope_table(rope_cos)
        positions = np.arange(n, dtype=np.int64) + int(start_position)
        if dense_key_cache is not None:
            ctxs = np.arange(n, dtype=np.int64) + int(dense_cache_len) + 1
        else:
            ctxs = np.full(n, int(dense_cache_len) + 1, dtype=np.int64)
        cos_strided = np.zeros((n, d), dtype=np.float32)
        sin_strided = np.zeros((n, d), dtype=np.float32)
        cos_strided[:, :rope_w] = np.asarray(rope_cos[positions], dtype=np.float32)
        sin_strided[:, :rope_w] = np.asarray(rope_sin[positions], dtype=np.float32)
        copy_host_array_to_device(self.cos_all, np.ascontiguousarray(cos_strided), cos_strided.nbytes, runtime=runtime)
        copy_host_array_to_device(self.sin_all, np.ascontiguousarray(sin_strided), sin_strided.nbytes, runtime=runtime)
        copy_host_array_to_device(self.pos_all, np.ascontiguousarray(positions), positions.nbytes, runtime=runtime)
        copy_host_array_to_device(self.ctx_all, np.ascontiguousarray(ctxs), ctxs.nbytes, runtime=runtime)
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_prepare_inputs", (time.perf_counter() - t_prepare0) * 1000)
        current_cache_len = int(dense_cache_len)
        if gpu_events is not None:
            gpu_events.reserve(n * 9 + 1)
            gpu_events.start()
        for depth in range(n):
            t_forward0 = time.perf_counter() if stage_timings is not None else 0.0
            self._run_one(
                current_seed,
                next_seed,
                cos_ptr=self.cos_all.ptr + depth * d * 4,
                sin_ptr=self.sin_all.ptr + depth * d * 4,
                pos_ptr=self.pos_all.ptr + depth * 8,
                ctx_ptr=self.ctx_all.ptr + depth * 8,
                dense_key_cache=dense_key_cache,
                dense_value_cache=dense_value_cache,
                dense_cache_len=current_cache_len,
                rotary_dim=rotary_dim,
                stage_timings=stage_timings,
                gpu_events=gpu_events,
                gpu_event_depth=depth,
                top1_out_ptr=(self.topk_all.ptr + depth * top_k * 4) if top_k == 1 else None,
                top1_next_embed_ptr=(
                    self.token_embed.ptr
                    if top_k == 1 and depth + 1 < n
                    else None
                ),
                stream=stream,
            )
            if stage_timings is not None:
                _stage_add(stage_timings, "draft_mtp_layer_forward", (time.perf_counter() - t_forward0) * 1000)
            if dense_key_cache is not None:
                current_cache_len += 1
            # Record this depth's top-k on device (no sync, no readback).
            t_topk0 = time.perf_counter() if stage_timings is not None else 0.0
            if top_k != 1:
                self._topk_indices_into(self.topk_all.ptr + depth * top_k * 4, top_k, stream=stream)
                # Device-gather the next depth's embedding from this depth's top-1.
                if depth + 1 < n:
                    gather_f32_rows_by_i32id(
                        self._embed_table_f32.ptr,
                        self.topk_all.ptr + depth * top_k * 4,
                        self.token_embed.ptr,
                        1,
                        self.hidden_size,
                        self.vocab,
                        stream=stream,
                        library=self._gather_lib,
                        runtime=runtime,
                    )
            if gpu_events is not None:
                gpu_events.mark("draft_gpu_device_topk_gather", depth=depth)
            if bool(getattr(self, "sync_stage_timings", False)) and stage_timings is not None:
                if stream:
                    runtime.stream_synchronize(stream)
                else:
                    runtime.device_synchronize()
            if stage_timings is not None:
                _stage_add(stage_timings, "draft_device_topk_gather", (time.perf_counter() - t_topk0) * 1000)
            current_seed, next_seed = next_seed, current_seed
        # Single drain + readback of the whole chain's top-k.
        t_readback0 = time.perf_counter() if stage_timings is not None else 0.0
        t_drain0 = time.perf_counter() if stage_timings is not None else 0.0
        if stream:
            runtime.stream_synchronize(stream)
        else:
            runtime.device_synchronize()
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_device_chain_drain", (time.perf_counter() - t_drain0) * 1000)
        if gpu_events is not None:
            gpu_events.resolve_into(stage_timings)
        topk_host = np.empty((n, int(top_k)), dtype=np.int32)
        t_d2h0 = time.perf_counter() if stage_timings is not None else 0.0
        copy_device_to_host(
            host_array_ptr(topk_host),
            DeviceBuffer(self.topk_all.ptr, topk_host.nbytes),
            topk_host.nbytes,
            runtime=runtime,
        )
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_topk_d2h", (time.perf_counter() - t_d2h0) * 1000)
        if stage_timings is not None:
            _stage_add(stage_timings, "draft_topk_readback", (time.perf_counter() - t_readback0) * 1000)
        tokens = [int(topk_host[depth, 0]) for depth in range(n)]
        topk_rows = [[int(token) for token in topk_host[depth].tolist()] for depth in range(n)]
        return tokens, topk_rows, current_cache_len

    def write_kv_rows(
        self,
        hidden_seed_rows: np.ndarray,
        token_ids: np.ndarray,
        *,
        positions: np.ndarray,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
        dense_cache_len: int,
        stream: int = 0,
    ) -> int:
        hidden = np.ascontiguousarray(hidden_seed_rows, dtype=np.float32)
        tokens = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        pos = np.ascontiguousarray(positions, dtype=np.int64).reshape(-1)
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_size:
            raise ValueError("hidden_seed_rows must have shape [rows, hidden_size]")
        if hidden.shape[0] != tokens.shape[0] or tokens.shape[0] != pos.shape[0]:
            raise ValueError("hidden rows, token ids, and positions must have the same length")
        runtime = self.runtime or get_hip_runtime()
        current_len = int(dense_cache_len)
        host_staging: list[np.ndarray] = []
        for row in range(int(tokens.shape[0])):
            token = int(tokens[row])
            if token < 0 or token >= int(self.token_embd_f32.shape[0]):
                raise ValueError("commit token id outside embedding table")
            hidden_row = np.ascontiguousarray(hidden[row:row + 1], dtype=np.float32)
            embed = np.ascontiguousarray(self.token_embd_f32[token:token + 1], dtype=np.float32)
            cos = np.ascontiguousarray(rope_cos[pos[row:row + 1]], dtype=np.float32)
            sin = np.ascontiguousarray(rope_sin[pos[row:row + 1]], dtype=np.float32)
            host_staging.extend((hidden_row, embed, cos, sin))
            runtime.memcpy_async(
                self.seed_a.ptr,
                host_array_ptr(hidden_row),
                hidden_row.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
                stream,
            )
            runtime.memcpy_async(
                self.token_embed.ptr,
                host_array_ptr(embed),
                embed.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
                stream,
            )
            self._write_one_kv(
                dense_key_cache=dense_key_cache,
                dense_value_cache=dense_value_cache,
                dense_cache_len=current_len,
                cos=cos,
                sin=sin,
                stream=stream,
            )
            current_len += 1
        runtime.stream_synchronize(stream)
        return current_len

    def write_kv_rows_from_device_seed_base(
        self,
        hidden_seed_base_ptr: int,
        token_ids: np.ndarray,
        *,
        positions: np.ndarray,
        rope_cos: np.ndarray,
        rope_sin: np.ndarray,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
        dense_cache_len: int,
        hidden_stride_bytes: int | None = None,
        stream: int = 0,
    ) -> int:
        """Write accepted MTP K/V rows from contiguous device hidden seeds."""

        base_ptr = int(hidden_seed_base_ptr)
        if base_ptr <= 0:
            raise ValueError("hidden_seed_base_ptr must be a non-zero device pointer")
        tokens = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        pos = np.ascontiguousarray(positions, dtype=np.int64).reshape(-1)
        if tokens.shape[0] != pos.shape[0]:
            raise ValueError("token ids and positions must have the same length")
        stride = int(hidden_stride_bytes or (self.hidden_size * 4))
        if stride < self.hidden_size * 4:
            raise ValueError("hidden_stride_bytes is smaller than one fp32 hidden row")
        runtime = self.runtime or get_hip_runtime()
        current_len = int(dense_cache_len)
        host_staging: list[np.ndarray] = []
        for row in range(int(tokens.shape[0])):
            token = int(tokens[row])
            if token < 0 or token >= int(self.token_embd_f32.shape[0]):
                raise ValueError("commit token id outside embedding table")
            embed = np.ascontiguousarray(self.token_embd_f32[token:token + 1], dtype=np.float32)
            cos = np.ascontiguousarray(rope_cos[pos[row:row + 1]], dtype=np.float32)
            sin = np.ascontiguousarray(rope_sin[pos[row:row + 1]], dtype=np.float32)
            host_staging.extend((embed, cos, sin))
            # Keep every copy and consumer on one stream.  Synchronous D2D
            # copies do not reliably establish ordering against default-stream
            # launches on every ROCm stream mode.
            runtime.memcpy_async(
                self.seed_a.ptr,
                base_ptr + row * stride,
                self.hidden_size * 4,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                stream,
            )
            runtime.memcpy_async(
                self.token_embed.ptr,
                host_array_ptr(embed),
                embed.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
                stream,
            )
            self._write_one_kv(
                dense_key_cache=dense_key_cache,
                dense_value_cache=dense_value_cache,
                dense_cache_len=current_len,
                cos=cos,
                sin=sin,
                stream=stream,
            )
            current_len += 1
        runtime.stream_synchronize(stream)
        return current_len

    def _project_current_to_attn_normed(
        self,
        hidden_seed: DeviceBuffer,
        *,
        dense_q8_stage: str = "project",
        stage_marker=None,
        stream: int = 0,
    ) -> None:
        runtime = self.runtime or get_hip_runtime()
        h = self.hidden_size
        mtp_rmsnorm_f32(self.token_embed.ptr, self.enorm.ptr, self.e_norm.ptr, 1, h, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        mtp_rmsnorm_f32(hidden_seed.ptr, self.hnorm.ptr, self.h_norm.ptr, 1, h, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        runtime.memcpy_async(
            self.concat.ptr,
            self.e_norm.ptr,
            h * 4,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            stream,
        )
        runtime.memcpy_async(
            self.concat.ptr + h * 4,
            self.h_norm.ptr,
            h * 4,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            stream,
        )
        if stage_marker is not None:
            stage_marker("draft_run_project_norm_concat")
        if not (
            self._qt("blk.40.nextn.eh_proj.weight") == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_f32(
                self.concat.ptr,
                self.eh_proj.ptr,
                self.projected.ptr,
                stage=dense_q8_stage,
                rows=1,
                in_features=h * 2,
                out_features=h,
                stream=stream,
            )
        ):
            self._dense_gemv_f32(
                self.concat.ptr,
                "blk.40.nextn.eh_proj.weight",
                self.eh_proj.ptr,
                self.projected.ptr,
                1,
                h * 2,
                h,
                stream=stream,
            )
        if stage_marker is not None:
            stage_marker("draft_run_project_eh_proj")
        mtp_rmsnorm_f32(self.projected.ptr, self.attn_norm.ptr, self.attn_normed.ptr, 1, h, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        if stage_marker is not None:
            stage_marker("draft_run_project_attn_norm")

    def _write_one_kv(
        self,
        *,
        dense_key_cache: DeviceBuffer,
        dense_value_cache: DeviceBuffer,
        dense_cache_len: int,
        cos: np.ndarray,
        sin: np.ndarray,
        stream: int = 0,
    ) -> None:
        runtime = self.runtime or get_hip_runtime()
        h = self.hidden_size
        kv_heads = self.num_kv_heads
        d = self.qk_head_dim
        self._project_current_to_attn_normed(self.seed_a, dense_q8_stage="init_project", stream=stream)
        wk_qtype = self._qt("blk.40.attn_k.weight")
        wv_qtype = self._qt("blk.40.attn_v.weight")
        if not (
            wk_qtype == GGMLQuantizationType.Q8_0
            and wv_qtype == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_dual_f32(
                self.attn_normed.ptr,
                self.wk.ptr,
                self.wv.ptr,
                self.key_cur.ptr,
                self.value_cur.ptr,
                stage="init_kv",
                rows=1,
                in_features=h,
                out_features_a=kv_heads * d,
                out_features_b=kv_heads * d,
                stream=stream,
            )
        ):
            self._dense_gemv_f32(
                self.attn_normed.ptr,
                "blk.40.attn_k.weight",
                self.wk.ptr,
                self.key_cur.ptr,
                1,
                h,
                kv_heads * d,
                stream=stream,
            )
            self._dense_gemv_f32(
                self.attn_normed.ptr,
                "blk.40.attn_v.weight",
                self.wv.ptr,
                self.value_cur.ptr,
                1,
                h,
                kv_heads * d,
                stream=stream,
            )
        mtp_rmsnorm_f32(self.key_cur.ptr, self.k_norm.ptr, self.key_cur.ptr, kv_heads, d, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        rotary_dim = self._rotary_dim_from_rope_table(cos)
        runtime.memcpy_async(
            self.cos.ptr,
            host_array_ptr(cos),
            cos.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
            stream,
        )
        runtime.memcpy_async(
            self.sin.ptr,
            host_array_ptr(sin),
            sin.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
            stream,
        )
        mtp_rope_f32(
            self.key_cur.ptr,
            self.cos.ptr,
            self.sin.ptr,
            self.key_cur.ptr,
            1,
            kv_heads,
            d,
            rotary_dim,
            rotary_dim // 2,
            stream=stream,
            runtime=runtime,
        )
        key_row_bytes = kv_heads * d * 4
        value_row_bytes = kv_heads * d * 4
        runtime.memcpy_async(
            dense_key_cache.ptr + int(dense_cache_len) * key_row_bytes,
            self.key_cur.ptr,
            key_row_bytes,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            stream,
        )
        runtime.memcpy_async(
            dense_value_cache.ptr + int(dense_cache_len) * value_row_bytes,
            self.value_cur.ptr,
            value_row_bytes,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            stream,
        )

    def _run_one(
        self,
        hidden_seed: DeviceBuffer,
        next_seed: DeviceBuffer,
        *,
        cos_ptr: int,
        sin_ptr: int,
        pos_ptr: int,
        ctx_ptr: int,
        dense_key_cache: DeviceBuffer | None,
        dense_value_cache: DeviceBuffer | None,
        dense_cache_len: int,
        rotary_dim: int,
        stage_timings: dict[str, float] | None = None,
        gpu_events: _GpuEventStageRecorder | None = None,
        gpu_event_depth: int | None = None,
        top1_out_ptr: int | None = None,
        top1_next_embed_ptr: int | None = None,
        dynamic_cache_index_ptr: int | None = None,
        dynamic_cache_capacity: int | None = None,
        dynamic_attention_capacity: int | None = None,
        runtime_state_library: object | None = None,
        stream: int = 0,
    ) -> None:
        runtime = self.runtime or get_hip_runtime()
        h = self.hidden_size
        heads = self.num_heads
        kv_heads = self.num_kv_heads
        d = self.qk_head_dim
        top_k = self.experts_used
        inter = self.inter_dim
        sync_stages = bool(self.sync_stage_timings and stage_timings is not None)

        def mark_stage(name: str, t0: float) -> float:
            if sync_stages:
                if stream:
                    runtime.stream_synchronize(stream)
                else:
                    runtime.device_synchronize()
                _stage_add(stage_timings, name, (time.perf_counter() - t0) * 1000)
                return time.perf_counter()
            return t0

        def add_aggregate_stage(name: str, t0: float) -> None:
            if sync_stages:
                _stage_add(stage_timings, name, (time.perf_counter() - t0) * 1000)

        def mark_substage(name: str) -> None:
            nonlocal t_stage
            t_stage = mark_stage(name, t_stage)

        t_stage = time.perf_counter() if sync_stages else 0.0
        t_project0 = time.perf_counter() if sync_stages else 0.0
        self._project_current_to_attn_normed(
            hidden_seed,
            stage_marker=mark_substage if sync_stages else None,
            stream=stream,
        )
        add_aggregate_stage("draft_run_project", t_project0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_project", depth=gpu_event_depth)
        t_qkv0 = time.perf_counter() if sync_stages else 0.0
        t_stage = t_qkv0 if sync_stages else t_stage
        wq_qtype = self._qt("blk.40.attn_q.weight")
        wk_qtype = self._qt("blk.40.attn_k.weight")
        wv_qtype = self._qt("blk.40.attn_v.weight")
        qkv_dp4a = (
            wq_qtype == GGMLQuantizationType.Q8_0
            and wk_qtype == GGMLQuantizationType.Q8_0
            and wv_qtype == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_triple_f32(
                self.attn_normed.ptr,
                self.wq.ptr,
                self.wk.ptr,
                self.wv.ptr,
                self.q_full.ptr,
                self.key_cur.ptr,
                self.value_cur.ptr,
                stage="qkv",
                rows=1,
                in_features=h,
                out_features_a=heads * 2 * d,
                out_features_b=kv_heads * d,
                out_features_c=kv_heads * d,
                stream=stream,
            )
        )
        if not qkv_dp4a:
            self._dense_gemv_f32(
                self.attn_normed.ptr,
                "blk.40.attn_q.weight",
                self.wq.ptr,
                self.q_full.ptr,
                1,
                h,
                heads * 2 * d,
                stream=stream,
            )
        mtp_split_q_gate_f32(self.q_full.ptr, self.query.ptr, self.gate.ptr, 1, heads, d, stream=stream, library=self._mtp_lib, runtime=runtime)
        mtp_rmsnorm_f32(self.query.ptr, self.q_norm.ptr, self.query.ptr, heads, d, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_qkv_q_gate", t_stage)
        if not qkv_dp4a:
            self._dense_gemv_f32(
                self.attn_normed.ptr,
                "blk.40.attn_k.weight",
                self.wk.ptr,
                self.key_cur.ptr,
                1,
                h,
                kv_heads * d,
                stream=stream,
            )
        mtp_rmsnorm_f32(self.key_cur.ptr, self.k_norm.ptr, self.key_cur.ptr, kv_heads, d, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        mtp_rope_f32(
            self.query.ptr,
            cos_ptr,
            sin_ptr,
            self.query.ptr,
            1,
            heads,
            d,
            int(rotary_dim),
            int(rotary_dim) // 2,
            stream=stream,
            runtime=runtime,
        )
        mtp_rope_f32(
            self.key_cur.ptr,
            cos_ptr,
            sin_ptr,
            self.key_cur.ptr,
            1,
            kv_heads,
            d,
            int(rotary_dim),
            int(rotary_dim) // 2,
            stream=stream,
            runtime=runtime,
        )
        t_stage = mark_stage("draft_run_qkv_k_rope", t_stage)
        if not qkv_dp4a:
            self._dense_gemv_f32(
                self.attn_normed.ptr,
                "blk.40.attn_v.weight",
                self.wv.ptr,
                self.value_cur.ptr,
                1,
                h,
                kv_heads * d,
                stream=stream,
            )
        if dense_key_cache is not None:
            if dense_value_cache is None:
                raise ValueError("dense_value_cache is required with dense_key_cache")
            key_row_bytes = kv_heads * d * 4
            value_row_bytes = kv_heads * d * 4
            if dynamic_cache_index_ptr is not None:
                if (
                    dynamic_cache_capacity is None
                    or dynamic_attention_capacity is None
                    or runtime_state_library is None
                ):
                    raise ValueError(
                        "dynamic draft KV write requires capacities and runtime-state library"
                    )
                record_f32_row_indexed(
                    self.key_cur.ptr,
                    dense_key_cache.ptr,
                    int(dynamic_cache_index_ptr),
                    kv_heads * d,
                    int(dynamic_cache_capacity),
                    stream=stream,
                    library=runtime_state_library,
                    runtime=runtime,
                )
                record_f32_row_indexed(
                    self.value_cur.ptr,
                    dense_value_cache.ptr,
                    int(dynamic_cache_index_ptr),
                    kv_heads * d,
                    int(dynamic_cache_capacity),
                    stream=stream,
                    library=runtime_state_library,
                    runtime=runtime,
                )
                cache_tokens = int(dynamic_attention_capacity)
            elif stream:
                runtime.memcpy_async(
                    dense_key_cache.ptr + int(dense_cache_len) * key_row_bytes,
                    self.key_cur.ptr,
                    key_row_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    stream,
                )
                runtime.memcpy_async(
                    dense_value_cache.ptr + int(dense_cache_len) * value_row_bytes,
                    self.value_cur.ptr,
                    value_row_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    stream,
                )
                cache_tokens = int(dense_cache_len) + 1
            else:
                runtime.memcpy(
                    dense_key_cache.ptr + int(dense_cache_len) * key_row_bytes,
                    self.key_cur.ptr,
                    key_row_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                runtime.memcpy(
                    dense_value_cache.ptr + int(dense_cache_len) * value_row_bytes,
                    self.value_cur.ptr,
                    value_row_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                cache_tokens = int(dense_cache_len) + 1
            key_ptr = dense_key_cache.ptr
            value_ptr = dense_value_cache.ptr
        else:
            key_ptr = self.key_cur.ptr
            value_ptr = self.value_cur.ptr
            cache_tokens = 1
        t_stage = mark_stage("draft_run_qkv_v_kvwrite", t_stage)
        add_aggregate_stage("draft_run_qkv_kvwrite", t_qkv0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_qkv_kvwrite", depth=gpu_event_depth)
        t_attention0 = time.perf_counter() if sync_stages else 0.0
        t_stage = t_attention0 if sync_stages else t_stage
        mtp_dense_attn_f32(
            self.query.ptr,
            key_ptr,
            value_ptr,
            pos_ptr,
            ctx_ptr,
            self.attn.ptr,
            1,
            heads,
            kv_heads,
            d,
            d,
            cache_tokens,
            d ** -0.5,
            stream=stream,
            library=self._mtp_lib,
            runtime=runtime,
        )
        t_stage = mark_stage("draft_run_attention_core", t_stage)
        mtp_sigmoid_gate_mul_f32(self.attn.ptr, self.gate.ptr, self.gated.ptr, heads, d, stream=stream, library=self._mtp_lib, runtime=runtime)
        if not (
            self._qt("blk.40.attn_output.weight") == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_f32(
                self.gated.ptr,
                self.wo.ptr,
                self.wo_out.ptr,
                stage="attn_out",
                rows=1,
                in_features=heads * d,
                out_features=h,
                stream=stream,
            )
        ):
            self._dense_gemv_f32(
                self.gated.ptr,
                "blk.40.attn_output.weight",
                self.wo.ptr,
                self.wo_out.ptr,
                1,
                heads * d,
                h,
                stream=stream,
            )
        mtp_add_f32(self.projected.ptr, self.wo_out.ptr, self.attended.ptr, h, stream=stream, library=self._mtp_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_attention_out", t_stage)
        add_aggregate_stage("draft_run_attention", t_attention0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_attention", depth=gpu_event_depth)

        t_ffn0 = time.perf_counter() if sync_stages else 0.0
        t_stage = t_ffn0 if sync_stages else t_stage
        mtp_rmsnorm_f32(self.attended.ptr, self.post_norm_weight.ptr, self.post_norm.ptr, 1, h, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_ffn_post_norm", t_stage)
        if self._router_row_parallel_enabled:
            qwen35_router_logits_f32_f32w(
                self.post_norm.ptr,
                self.router_weight_f32.ptr,
                self.router_logits.ptr,
                1,
                h,
                256,
                threads=256,
                stream=stream,
                library=self._router_lib,
                runtime=runtime,
            )
        else:
            mtp_linear_f32(
                self.post_norm.ptr,
                self.router_weight_f32.ptr,
                self.router_logits.ptr,
                1,
                h,
                256,
                stream=stream,
                library=self._mtp_lib,
                runtime=runtime,
            )
        t_stage = mark_stage("draft_run_ffn_router_linear", t_stage)
        qwen35_router_select(
            self.router_logits.ptr,
            self.selected.ptr,
            self.routing.ptr,
            1,
            256,
            256,
            top_k,
            threads=256,
            stream=stream,
            library=self._router_lib,
            runtime=runtime,
        )
        t_stage = mark_stage("draft_run_ffn_router_select_only", t_stage)
        f32_to_bf16(self.post_norm.ptr, self.post_norm_bf16.ptr, h, stream=stream, library=self._cast_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_ffn_post_norm_cast_bf16", t_stage)
        add_aggregate_stage("draft_run_ffn_router_select", t_ffn0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_ffn_router_select", depth=gpu_event_depth)
        gguf_q4_k_selected_dual_gemv_bf16_bf16_out(
            self.post_norm_bf16.ptr,
            self.selected.ptr,
            self.gate_exps.ptr,
            self.up_exps.ptr,
            self.gate_bf16.ptr,
            self.up_bf16.ptr,
            1,
            top_k,
            256,
            h,
            inter,
            stream=stream,
            library=self._q4_lib,
            runtime=runtime,
        )
        t_stage = mark_stage("draft_run_ffn_selected_gate_up", t_stage)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_ffn_selected_gate_up", depth=gpu_event_depth)
        shared_gate_qtype = self._qt("blk.40.ffn_gate_shexp.weight")
        shared_up_qtype = self._qt("blk.40.ffn_up_shexp.weight")
        shared_gate_up_dp4a = (
            shared_gate_qtype == GGMLQuantizationType.Q8_0
            and shared_up_qtype == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_dual_f32(
                self.post_norm.ptr,
                self.shared_gate.ptr,
                self.shared_up.ptr,
                self.shared_gate_out.ptr,
                self.shared_up_out.ptr,
                stage="shared_gate_up",
                rows=1,
                in_features=h,
                out_features_a=inter,
                out_features_b=inter,
                stream=stream,
            )
        )
        if not shared_gate_up_dp4a:
            if (
                shared_gate_qtype == GGMLQuantizationType.Q8_0
                and shared_up_qtype == GGMLQuantizationType.Q8_0
            ):
                gguf_q8_0_dual_gemv_f32_f32_out(
                    self.post_norm.ptr,
                    self.shared_gate.ptr,
                    self.shared_up.ptr,
                    self.shared_gate_out.ptr,
                    self.shared_up_out.ptr,
                    1,
                    h,
                    inter,
                    stream=stream,
                    library=self._k_lib,
                    runtime=runtime,
                )
            else:
                self._dense_gemv_f32(
                    self.post_norm.ptr,
                    "blk.40.ffn_gate_shexp.weight",
                    self.shared_gate.ptr,
                    self.shared_gate_out.ptr,
                    1,
                    h,
                    inter,
                    stream=stream,
                )
                self._dense_gemv_f32(
                    self.post_norm.ptr,
                    "blk.40.ffn_up_shexp.weight",
                    self.shared_up.ptr,
                    self.shared_up_out.ptr,
                    1,
                    h,
                    inter,
                    stream=stream,
                )
        t_stage = mark_stage("draft_run_ffn_shared_gate_up", t_stage)
        mtp_silu_mul_f32(self.shared_gate_out.ptr, self.shared_up_out.ptr, self.shared_inter.ptr, inter, stream=stream, library=self._mtp_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_ffn_shared_silu", t_stage)
        if not (
            self._qt("blk.40.ffn_down_shexp.weight") == GGMLQuantizationType.Q8_0
            and self._try_dense_q8_dp4a_f32(
                self.shared_inter.ptr,
                self.shared_down.ptr,
                self.shared_out.ptr,
                stage="shared_down",
                rows=1,
                in_features=inter,
                out_features=h,
                stream=stream,
            )
        ):
            self._dense_gemv_f32(
                self.shared_inter.ptr,
                "blk.40.ffn_down_shexp.weight",
                self.shared_down.ptr,
                self.shared_out.ptr,
                1,
                inter,
                h,
                stream=stream,
            )
        t_stage = mark_stage("draft_run_ffn_shared_down", t_stage)
        # A one-row shared-gate dot needs parallelism across hidden columns; the
        # generic F32 linear only parallelizes across output rows.
        if self._router_row_parallel_enabled:
            qwen35_router_logits_f32_f32w(
                self.post_norm.ptr,
                self.shared_gate_vec_f32.ptr,
                self.shared_gate_logit.ptr,
                1,
                h,
                1,
                threads=256,
                stream=stream,
                library=self._router_lib,
                runtime=runtime,
            )
        else:
            mtp_linear_f32(
                self.post_norm.ptr,
                self.shared_gate_vec_f32.ptr,
                self.shared_gate_logit.ptr,
                1,
                h,
                1,
                stream=stream,
                library=self._mtp_lib,
                runtime=runtime,
            )
        t_stage = mark_stage("draft_run_ffn_shared_gate_linear", t_stage)
        add_aggregate_stage("draft_run_ffn_up_shared", t_ffn0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_ffn_up_shared", depth=gpu_event_depth)

        t_moe_down0 = time.perf_counter() if sync_stages else 0.0
        t_stage = t_moe_down0 if sync_stages else t_stage
        # Device-resident selected-MoE down + combine: no host readback of
        # selected/routing, no per-expert Python loop (matches the verifier).
        apply_moe_down_combine(
            gate_bf16_ptr=self.gate_bf16.ptr,
            up_bf16_ptr=self.up_bf16.ptr,
            selected_ptr=self.selected.ptr,
            routing_ptr=self.routing.ptr,
            shared_out_ptr=self.shared_out.ptr,
            shared_gate_logit_ptr=self.shared_gate_logit.ptr,
            residual_ptr=self.attended.ptr,
            down_exps_ptr=self.down_exps.ptr,
            inter_bf16_ptr=self.inter_bf16.ptr,
            down_out_bf16_ptr=self.down_out_bf16.ptr,
            attended_bf16_ptr=self.attended_bf16.ptr,
            shared_bf16_ptr=self.shared_bf16.ptr,
            ffn_out_bf16_ptr=self.ffn_out_bf16.ptr,
            ffn_out_f32_ptr=self.ffn_out.ptr,
            top_k=top_k,
            inter=inter,
            hidden=h,
            num_experts=256,
            silu_lib=self._silu_lib,
            k_lib=self._k_lib,
            combine_lib=self._combine_lib,
            cast_lib=self._cast_lib,
            q4_lib=self._q4_lib,
            runtime=runtime,
            stream=stream,
            stage_marker=mark_substage if sync_stages else None,
            selected_silu_down_fused=bool(getattr(self, "_selected_silu_down_fused", False)),
            down_exps_qtype=self._qt("blk.40.ffn_down_exps.weight"),
        )

        add_aggregate_stage("draft_run_moe_down_combine", t_moe_down0)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_moe_down_combine", depth=gpu_event_depth)
        t_stage = time.perf_counter() if sync_stages else t_stage
        t_lm_head0 = time.perf_counter() if sync_stages else 0.0
        mtp_rmsnorm_f32(self.ffn_out.ptr, self.shared_head_norm.ptr, next_seed.ptr, 1, h, eps=self.eps, stream=stream, library=self._mtp_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_lm_head_norm", t_stage)
        f32_to_bf16(next_seed.ptr, self.head_normed_bf16.ptr, h, stream=stream, library=self._cast_lib, runtime=runtime)
        t_stage = mark_stage("draft_run_lm_head_cast_bf16", t_stage)
        if top1_out_ptr is not None:
            if bool(getattr(self, "_q6_top1_dp4a_enabled", False)):
                gguf_q4_k_quantize_bf16_q8_1(
                    self.head_normed_bf16.ptr,
                    self.head_normed_q8_1.ptr,
                    1,
                    h,
                    stream=stream,
                    library=self._q4_lib,
                    runtime=runtime,
                )
                t_stage = mark_stage("draft_run_lm_head_quant_q8_1", t_stage)
                t_q6_top1 = t_stage
                q6_top1_stage1_shape = str(getattr(self, "_q6_top1_stage1_shape", "pack8"))
                q6_top1_stage2_blocks = (
                    self.vocab
                    if q6_top1_stage1_shape == "row"
                    else self.vocab // 16
                    if q6_top1_stage1_shape == "pack16"
                    else self.vocab // 8
                )
                q6_top1_stage_name = {
                    "row": "draft_run_lm_head_q6_top1_dp4a_row_stage1",
                    "pack16": "draft_run_lm_head_q6_top1_dp4a_pack16_stage1",
                    "x8": "draft_run_lm_head_q6_top1_dp4a_x8_stage1",
                    "x8_dscale": "draft_run_lm_head_q6_top1_dp4a_x8_dscale_stage1",
                    "pack8_llama": "draft_run_lm_head_q6_top1_dp4a_pack8_llama_stage1",
                    "pack8_scalehoist": "draft_run_lm_head_q6_top1_dp4a_scalehoist_stage1",
                }.get(q6_top1_stage1_shape, "draft_run_lm_head_q6_top1_dp4a_stage1")
                q6_top1_stage2_name = (
                    "draft_run_lm_head_q6_top1_dp4a_row_stage2_gather"
                    if q6_top1_stage1_shape == "row"
                    else "draft_run_lm_head_q6_top1_dp4a_stage2_gather"
                )
                q6_top1_gather_name = {
                    "row": "draft_run_lm_head_q6_top1_dp4a_row_gather",
                    "pack16": "draft_run_lm_head_q6_top1_dp4a_pack16_gather",
                    "x8": "draft_run_lm_head_q6_top1_dp4a_x8_gather",
                    "x8_dscale": "draft_run_lm_head_q6_top1_dp4a_x8_dscale_gather",
                    "pack8_llama": "draft_run_lm_head_q6_top1_dp4a_pack8_llama_gather",
                    "pack8_scalehoist": "draft_run_lm_head_q6_top1_dp4a_scalehoist_gather",
                }.get(q6_top1_stage1_shape, "draft_run_lm_head_q6_top1_dp4a_gather")
                if sync_stages:
                    if q6_top1_stage1_shape == "row":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_row_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    elif q6_top1_stage1_shape == "pack8_scalehoist":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_scalehoist_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    elif q6_top1_stage1_shape == "x8":
                        if self.shared_head_x8 is None:
                            raise RuntimeError("X8 Q6 top-1 sidecar was not materialized")
                        gguf_q6_k_x8_gemv_decode_q8_1_dp4a_top1_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head_x8.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    elif q6_top1_stage1_shape == "x8_dscale":
                        if self.shared_head_x8 is None or self.shared_head_x8_dscale is None:
                            raise RuntimeError("X8 dscale Q6 top-1 sidecars were not materialized")
                        gguf_q6_k_x8_dscale_gemv_decode_q8_1_dp4a_top1_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head_x8.ptr,
                            self.shared_head_x8_dscale.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    elif q6_top1_stage1_shape == "pack16":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack16_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    elif q6_top1_stage1_shape == "pack8_llama":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack8_llama_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    else:
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_stage1_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            1,
                            h,
                            self.vocab,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_stage_name, t_stage)
                    gguf_q6_k_pack8_top1_stage2_gather_f32(
                        self.q6_top1_block_values.ptr,
                        self.q6_top1_block_indices.ptr,
                        int(top1_out_ptr),
                        self.topk_values.ptr,
                        self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                        int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                        1,
                        q6_top1_stage2_blocks,
                        h if top1_next_embed_ptr is not None else 0,
                        self.vocab,
                        stream=stream,
                        library=self._q6_pack8_lib,
                        runtime=runtime,
                    )
                    t_stage = mark_stage(q6_top1_stage2_name, t_stage)
                    _stage_add(
                        stage_timings,
                        q6_top1_gather_name,
                        (time.perf_counter() - t_q6_top1) * 1000,
                    )
                else:
                    if q6_top1_stage1_shape == "row":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_row_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    elif q6_top1_stage1_shape == "pack8_scalehoist":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_scalehoist_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    elif q6_top1_stage1_shape == "x8":
                        if self.shared_head_x8 is None:
                            raise RuntimeError("X8 Q6 top-1 sidecar was not materialized")
                        gguf_q6_k_x8_gemv_decode_q8_1_dp4a_top1_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head_x8.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    elif q6_top1_stage1_shape == "x8_dscale":
                        if self.shared_head_x8 is None or self.shared_head_x8_dscale is None:
                            raise RuntimeError("X8 dscale Q6 top-1 sidecars were not materialized")
                        gguf_q6_k_x8_dscale_gemv_decode_q8_1_dp4a_top1_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head_x8.ptr,
                            self.shared_head_x8_dscale.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    elif q6_top1_stage1_shape == "pack16":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack16_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    elif q6_top1_stage1_shape == "pack8_llama":
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_pack8_llama_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
                    else:
                        gguf_q6_k_pack8_gemv_decode_q8_1_dp4a_top1_gather_f32(
                            self.head_normed_q8_1.ptr,
                            self.shared_head.ptr,
                            self.q6_top1_block_values.ptr,
                            self.q6_top1_block_indices.ptr,
                            int(top1_out_ptr),
                            self.topk_values.ptr,
                            self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                            int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                            1,
                            h,
                            self.vocab,
                            h if top1_next_embed_ptr is not None else 0,
                            stream=stream,
                            library=self._q6_pack8_lib,
                            runtime=runtime,
                        )
                        t_stage = mark_stage(q6_top1_gather_name, t_stage)
            else:
                t_q6_top1 = t_stage
                if sync_stages:
                    gguf_q6_k_pack8_gemv_decode_bf16_top1_stage1_f32(
                        self.head_normed_bf16.ptr,
                        self.shared_head.ptr,
                        self.q6_top1_block_values.ptr,
                        self.q6_top1_block_indices.ptr,
                        1,
                        h,
                        self.vocab,
                        stream=stream,
                        library=self._q6_pack8_lib,
                        runtime=runtime,
                    )
                    t_stage = mark_stage("draft_run_lm_head_q6_top1_bf16_stage1", t_stage)
                    gguf_q6_k_pack8_top1_stage2_gather_f32(
                        self.q6_top1_block_values.ptr,
                        self.q6_top1_block_indices.ptr,
                        int(top1_out_ptr),
                        self.topk_values.ptr,
                        self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                        int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                        1,
                        self.vocab // 8,
                        h if top1_next_embed_ptr is not None else 0,
                        self.vocab,
                        stream=stream,
                        library=self._q6_pack8_lib,
                        runtime=runtime,
                    )
                    t_stage = mark_stage("draft_run_lm_head_q6_top1_bf16_stage2_gather", t_stage)
                    _stage_add(
                        stage_timings,
                        "draft_run_lm_head_q6_top1_bf16_gather",
                        (time.perf_counter() - t_q6_top1) * 1000,
                    )
                else:
                    gguf_q6_k_pack8_gemv_decode_bf16_top1_gather_f32(
                        self.head_normed_bf16.ptr,
                        self.shared_head.ptr,
                        self.q6_top1_block_values.ptr,
                        self.q6_top1_block_indices.ptr,
                        int(top1_out_ptr),
                        self.topk_values.ptr,
                        self._embed_table_f32.ptr if top1_next_embed_ptr is not None else None,
                        int(top1_next_embed_ptr) if top1_next_embed_ptr is not None else None,
                        1,
                        h,
                        self.vocab,
                        h if top1_next_embed_ptr is not None else 0,
                        stream=stream,
                        library=self._q6_pack8_lib,
                        runtime=runtime,
                    )
                    t_stage = mark_stage("draft_run_lm_head_q6_top1_bf16_gather", t_stage)
        else:
            gguf_q6_k_pack8_gemv_decode_bf16_f32_out(
                self.head_normed_bf16.ptr,
                self.shared_head.ptr,
                self.logits.ptr,
                1,
                h,
                self.vocab,
                stream=stream,
                library=self._q6_pack8_lib,
                runtime=runtime,
            )
            t_stage = mark_stage("draft_run_lm_head_q6_full_logits", t_stage)
        if sync_stages:
            _stage_add(stage_timings, "draft_run_lm_head", (time.perf_counter() - t_lm_head0) * 1000)
        if gpu_events is not None:
            gpu_events.mark("draft_gpu_run_lm_head", depth=gpu_event_depth)

    def _topk_indices_into(self, out_indices_ptr: int, top_k: int, *, stream: int = 0) -> None:
        """Write the top-``top_k`` logit indices to a device buffer (no sync)."""
        runtime = self.runtime or get_hip_runtime()
        if int(top_k) <= 8:
            topk_f32_rows_i32(
                self.logits.ptr,
                self.topk_values.ptr,
                out_indices_ptr,
                1,
                self.vocab,
                int(top_k),
                threads=256,
                stream=stream,
                library=self._lm_head_lib,
                runtime=runtime,
            )
            return
        raise ValueError("device top-k is only supported for top_k <= 8")

    def _read_topk(self, top_k: int) -> list[int]:
        runtime = self.runtime or get_hip_runtime()
        if int(top_k) > 8:
            runtime.device_synchronize()
            logits = np.empty((self.vocab,), dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(logits),
                DeviceBuffer(self.logits.ptr, logits.nbytes),
                logits.nbytes,
                runtime=runtime,
            )
            top_count = min(int(top_k), int(logits.shape[0]))
            top_idx = np.argpartition(logits, -top_count)[-top_count:]
            top_sorted = top_idx[np.argsort(logits[top_idx])[::-1]]
            return [int(token) for token in top_sorted.tolist()]
        self._topk_indices_into(self.topk_indices.ptr, top_k)
        runtime.device_synchronize()
        out = np.empty((int(top_k),), dtype=np.int32)
        copy_device_to_host(host_array_ptr(out), DeviceBuffer(self.topk_indices.ptr, out.nbytes), out.nbytes, runtime=runtime)
        return [int(token) for token in out.tolist()]

    def _read_topk_with_prob(self, top_k: int) -> tuple[list[int], float]:
        """Read full logits, return top-k ids and the top-1 softmax probability."""

        runtime = self.runtime or get_hip_runtime()
        runtime.device_synchronize()
        logits = np.empty((self.vocab,), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits),
            DeviceBuffer(self.logits.ptr, logits.nbytes),
            logits.nbytes,
            runtime=runtime,
        )
        top_count = min(int(top_k), int(logits.shape[0]))
        top_idx = np.argpartition(logits, -top_count)[-top_count:]
        top_sorted = top_idx[np.argsort(logits[top_idx])[::-1]]
        shifted = logits - float(logits[top_sorted[0]])
        exp = np.exp(shifted)
        top1_prob = float(exp[int(top_sorted[0])] / exp.sum())
        return [int(token) for token in top_sorted.tolist()], top1_prob

    def _read_topk_with_scores(
        self,
        top_k: int,
        *,
        compute_top1_prob: bool = False,
    ) -> tuple[list[int], list[float], float | None]:
        """Read full logits and return top-k ids, logits, and optional top-1 prob."""

        runtime = self.runtime or get_hip_runtime()
        runtime.device_synchronize()
        logits = np.empty((self.vocab,), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits),
            DeviceBuffer(self.logits.ptr, logits.nbytes),
            logits.nbytes,
            runtime=runtime,
        )
        top_count = min(int(top_k), int(logits.shape[0]))
        top_idx = np.argpartition(logits, -top_count)[-top_count:]
        top_sorted = top_idx[np.argsort(logits[top_idx])[::-1]]
        top_ids = [int(token) for token in top_sorted.tolist()]
        scores = [float(logits[token]) for token in top_ids]
        top1_prob = None
        if compute_top1_prob:
            shifted = logits - float(scores[0])
            exp = np.exp(shifted)
            top1_prob = float(exp[int(top_sorted[0])] / exp.sum())
        return top_ids, scores, top1_prob


__all__ = ["Qwen35GGUFResidentMTPDraftRunner"]
