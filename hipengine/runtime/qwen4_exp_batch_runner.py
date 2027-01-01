"""Independent-request full-model decode for the Qwen4Exp GGUF target.

One :class:`Qwen4ExpGGUFBatchRunner` owns a fixed set of physical state slots
and executes one complete Qwen4Exp decode step for N independent requests in
one layer traversal: embedding lookup, every PLE/GDN/QSA layer, and the
norm/head projection. It shares the immutable resident weights with the c1
runner, reuses the same GR/MoE/projection helpers, and adds no serving path.

What this module is not
-----------------------

* It does not touch the generation engine, the server, or any default. The
  committed ``decode_batch`` path still loops c1 runners.
* It does not claim production numerics or speed. The QSA mixer here is the
  mixed dense/sparse rows mixer, the GDN mixer is the indexed decode owner, and
  the PLE stage is the indexed-conv owner, so every stage is a *different*
  arithmetic path from the c1 single-request kernels. Deviations against c1 are
  measured by ``tests/test_gpu_qwen4exp_batch_runner.py``; the calibrated
  production-profile gate (``docs/EXECUTION-PROFILES.md``) is separate work.
* It does not express MTP, speculative rows, or prefill. A slot holds exactly
  one live token per step, and prefill stays on the c1 runner, which is what
  :meth:`Qwen4ExpGGUFBatchRunner.import_prefilled` consumes.

Ownership
---------

State is addressed by *physical slot*, not by request or batch row. ``slot_ids``
is the caller's row order and may be any permutation of the admitted slots, so
row ``r`` reads and writes only slot ``slot_ids[r]``. A slot must be admitted
before any step touches it, and release requires the owner token that admission
returned, so a stale handle cannot free another request's state. Admission and
release both zero the slot, which is the only state a fresh request may see.

Step semantics
--------------

``step`` validates the whole row set (slots, ownership, positions, token ids,
paged and index capacity) before the first mutation, and a rejected call leaves
every slot healthy. The stages that follow are not transactional: a failure
after the index append leaves the affected slots' device state partially
advanced and their PLE n-gram history advanced. So a failed step *poisons* its
rows, and a poisoned slot refuses ``step`` and ``import_prefilled`` until the
caller resets it (:meth:`reset_slot`) or releases and re-admits it. Slots that
were not rows of the failed call stay usable. A retry of the failed row set
therefore cannot silently continue corrupted state.

A row set that names slots explicitly must also name each slot's owner token,
so a scheduler holding a stale handle cannot advance a request that was
released and re-admitted into the same physical slot.

Per-step metadata
-----------------

Every QSA layer needs its own position, context, and index query position per
active row. Those are packed into one buffer (:class:`Qwen4ExpBatchStepMetadata`)
that each owner publishes through stable, non-owning views, so a step performs
one host-to-device copy for all of them instead of three per layer. The views
have a fixed address for the buffer's lifetime, which is what a captured graph
replays against. The owners' own block tables and slot-index vectors keep their
unchanged-content upload suppression.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, fields, replace
from functools import partial
from types import MappingProxyType
from typing import Any, Callable, Hashable, Mapping, Sequence

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.generation.row_scores import DeviceScores, RowScores
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_copy_strided_rows
from hipengine.kernels.backends import load_backend_kernel_package
from hipengine.kernels.cpu_reference.qwen4_exp import PLEHashState, ple_hash_rows
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
    qwen4_exp_repeat_bf16_branches,
)
from hipengine.kernels.hip_gfx1100.linear.lm_head import (
    argmax_f32_rows_i32,
    lm_head_argmax_stage1_blocks,
)
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import split_qsa_fits
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import ScreenedHead
from hipengine.kernels.hip_gfx1100.sampling.shortlist import SHORTLIST_VARIANT
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen4_exp_scratch import wide_block_nbytes
from hipengine.runtime.gguf_linear import batch_rowtile_session, resolve_q8_dense_wide_policy
from hipengine.runtime.moe_graph import MoeGraphCache
from hipengine.runtime.qwen4_exp_batch_check import CHAIN_ROWS, CheckedRequest, Qwen4ExpBatchCheck
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.runtime.qwen4_exp_batch_gdn import (
    Qwen4ExpBatchGdnMixerPlan,
    Qwen4ExpBatchGdnState,
    run_qwen4_exp_batch_gdn_input_projections,
    run_qwen4_exp_batch_gdn_output_projection,
    run_qwen4_exp_batch_gdn_recurrence,
    validate_qwen4_exp_batch_gdn_mixer,
)
from hipengine.runtime.qwen4_exp_batch_ple import (
    Qwen4ExpBatchPleState,
    run_qwen4_exp_batch_ple_stage,
)
from hipengine.runtime.qwen4_exp_batch_qsa import (
    Qwen4ExpBatchQsaSelectionScratch,
    _ordered_c1_key,
    _stage_selection,
    run_qwen4_exp_batch_qsa_attention,
    run_qwen4_exp_batch_qsa_input_projections,
    run_qwen4_exp_batch_qsa_output_projection,
    validate_qwen4_exp_batch_qsa_mixed_mixer,
)
from hipengine.runtime.qwen4_exp_step_replay import CannotRecord
from hipengine.runtime.qwen4_exp_batch_qsa_index import (
    Qwen4ExpBatchQsaIndexRowPlan,
    Qwen4ExpBatchQsaIndexState,
)
from hipengine.runtime.qwen4_exp_batch_state import (
    Qwen4ExpBatchAttentionRowPlan,
    Qwen4ExpBatchAttentionState,
    Qwen4ExpBatchStepMetadata,
)
from hipengine.runtime.qwen4_exp_batch_updates import RecurrentUpdates
from hipengine.runtime.qwen4_exp_head import head_sketch
from hipengine.runtime.qwen4_exp_kv import kv_token_bytes, require_kv_storage
from hipengine.runtime.qwen4_exp_runner import (
    ResidualWrite, ExpertGridPolicy, resolve_expert_grid_policy,
    _qwen4_exp_q8_tile_scope,
    _resolve_production_moe_prefill_enabled,
    _resolve_q4_dp4a_decode,
    Qwen4ExpGDNLayerDeviceWeights,
    Qwen4ExpGDNLayerScratch,
    Qwen4ExpGRScratch,
    Qwen4ExpPLEScratch,
    Qwen4ExpQSALayerDeviceWeights,
    Qwen4ExpQSALayerScratch,
    bind_qwen4_exp_gdn_layer,
    bind_qwen4_exp_qsa_layer,
    qwen4_exp_gr_write_bf16_bf16,
    qwen4_exp_gr_write_bf16_f32,
    launch_qwen4_exp_lm_head,
    run_qwen4_exp_gr_read,
    run_qwen4_exp_moe,
    resolve_q8_selected_down,
    resolve_q51_iu8_exact,
    resolve_q5k_iu8_exact,
    SMALL_BLOCK_ROWS,
    small_block_kernels,
    wide_block_kernels,
    resolve_q4_iu8_prefill,
    resolve_q4_iu8_layers,
    resolve_q4_iu8_planes,
    resolve_q4_iu8_risk_mult,
    resolve_q5k_iu8_risk_mult,
    resolve_q51_iu8_risk_mult,
    resolve_q4_iu8_exact,
    stage_qwen4_exp_ple_rows,
)

#: Paged KV block size, matching the c1 runner and the production page table.
QWEN4_EXP_BATCH_BLOCK_SIZE = 256


@dataclass(frozen=True)
class Qwen4ExpBatchDecodeResult:
    """One N-row decode step's output, indexed by batch row.

    ``tokens[r]`` is row ``r``'s greedy top-1 id and ``logits`` is the
    ``[rows, vocab_size]`` FP32 logit matrix when the caller asked for it, or a
    ``RowScores`` per row when it named the temperatures of the draws. Rows
    are in the caller's ``slot_ids`` order, so ``slot_ids[r]`` names the slot
    whose state this row advanced.
    """

    slot_ids: tuple[int, ...]
    positions: np.ndarray
    tokens: np.ndarray
    logits: np.ndarray | list[RowScores] | None

    @property
    def rows(self) -> int:
        return len(self.slot_ids)


@dataclass
class _SlotAdmission:
    slot: int
    owner: int
    position: int = 0
    requested_end: int | None = None
    rope_shift: int = 0  # From a position to its place for the rotation. Less than 0 after an image.


@dataclass(frozen=True)
class Qwen4ExpBatchCheckResult:
    """What the target says after every row of a check. Rows ``first[i]`` on belong to request ``i``."""

    first: tuple[int, ...]
    tokens: np.ndarray
    logits: np.ndarray | list[RowScores] | None
    #: The residual after the last layer, ``float32[rows, residual_width]``, if it was asked for.
    hidden: np.ndarray | None


@dataclass(frozen=True)
class _StepPlan:
    rows: int
    slots: tuple[int, ...]
    positions: np.ndarray
    #: The requests of a check, whose rows are successive tokens. Empty for a step.
    requests: tuple[CheckedRequest, ...] = ()


@dataclass(frozen=True)
class _StepOwners:
    """Every QSA owner's validated row set for one step, in layer order.

    Built before the step's first device write, so a rejected row set cannot
    leave a packed metadata buffer uploaded or an owner's active rows published.
    """

    attention: tuple[Qwen4ExpBatchAttentionRowPlan, ...]
    index: tuple[Qwen4ExpBatchQsaIndexRowPlan, ...]
    reuse_single: bool = False


def _block_table_copy_plan(
    *, source_blocks: Sequence[int], destination_blocks: Sequence[int],
    position: int, block_size: int,
    operands: Sequence[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    """Plan destination/source/byte-count copies without copying unwritten tails."""

    position = operator.index(position)
    block_size = operator.index(block_size)
    if position < 0 or block_size <= 0:
        raise ValueError("copy prefix must be nonnegative and block size positive")
    count = (position + block_size - 1) // block_size
    if len(source_blocks) < count or len(destination_blocks) < count:
        raise ValueError("block tables do not cover the copy prefix")
    copies = []
    for logical in range(count):
        source_block = operator.index(source_blocks[logical])
        destination_block = operator.index(destination_blocks[logical])
        if source_block < 0 or destination_block < 0:
            raise ValueError("copy block ids must be nonnegative")
        rows = min(block_size, position - logical * block_size)
        for source, destination, row_bytes in operands:
            row_bytes = operator.index(row_bytes)
            if row_bytes <= 0:
                raise ValueError("copy row size must be positive")
            copies.append((int(destination) + destination_block * block_size * row_bytes,
                           int(source) + source_block * block_size * row_bytes,
                           rows * row_bytes))
    return tuple(copies)


def _release_owners(owners: list[object], runtime: HipRuntime) -> None:
    """Free buffers and close owners from the end, leaving a failure pending."""

    while owners:
        owner = owners[-1]
        if isinstance(owner, DeviceBuffer):
            free(owner, runtime=runtime)
        else:
            owner.close()
        owners.pop()


class _BufferGroup:
    """Own plain device buffers with a retry-safe reverse free."""

    def __init__(self, buffers: Sequence[DeviceBuffer], runtime: HipRuntime) -> None:
        self.buffers = list(buffers)
        self.runtime = runtime
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        # Pop only after the free returns: a raising free leaves the remaining
        # slabs reachable, and a retry frees each exactly once.
        while self.buffers:
            free(self.buffers[-1], runtime=self.runtime)
            self.buffers.pop()
        self.closed = True


def run_qwen4_exp_batch_gdn_layer(
    residual_ptr: int,
    weights: Qwen4ExpGDNLayerDeviceWeights,
    *,
    pending_write: ResidualWrite | None = None,
    defer_write: list[ResidualWrite] | None = None,
    expert_grid_policy: ExpertGridPolicy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    q4_pair_prefill: bool = False,
    q51_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    state: Qwen4ExpBatchGdnState,
    scratch: Qwen4ExpGDNLayerScratch,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    conv_kernel: int,
    ffn: int,
    experts: int,
    top_k: int,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    graph_cache: MoeGraphCache | None = None,
    graph_key: Hashable | None = None,
    mixed_tap: Callable[[int, int, int], None] | None = None,
    check: Callable[..., None] | None = None,
    updates: tuple[object, int, int] | None = None,
    q51_down_m1: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_exact_grouped_down: bool = True,
    q51_wmma_down: bool = False,
    q51_out8: bool = True,
    q4_exact_grouped_gate: bool = True,
    q4_exact_grouped_all: bool = True,
    q4_out4: bool = True,
    q4_tile_m: int | None = None,
    q4_tile_n: int | None = None,
    forkb_grouped_down: bool = False,
    q8_down_row4_prefill: bool = False,
    q8_down_bundle_prefill: bool = False,
    q8_down_variant: str | None = None,
    q8_selected_down_enabled: bool | None = None,
    q4_iu8_prefill_enabled: bool | None = None,
    q4_iu8_layers: str | None = None,
    q4_iu8_exact_enabled: bool | None = None,
    q4_iu8_planes: int | None = None,
    q4_iu8_risk_mult: float | None = None,
    q5k_iu8_risk_mult: float | None = None,
    q51_iu8_risk_mult: float | None = None,
    q51_iu8_exact_enabled: bool | None = None,
    q5k_iu8_exact_enabled: bool | None = None,
) -> DeviceBuffer:
    """Execute one complete N-row GDN+MoE layer over request-owned state slots.

    The GR reads/writes and the MoE are the committed row-generic helpers the c1
    runner uses; only the mixer owner changes (indexed decode instead of the
    single-request owner). ``state.prepare(slot_ids)`` must already have admitted
    the rows.

    With ``graph_cache`` the layer runs as two captured segments around the
    eager indexed conv/recurrence: the GR read plus the four input projections,
    then the output projection, GR write, FFN read, MoE, and GR write. Both
    segments read only fixed scratch and weight pointers and their launch
    geometry depends only on ``rows``, which is part of ``graph_key``; the
    stateful mixer core never enters a graph. The FFN read can fold the
    preceding residual write into the singleton grouped normalization.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp GDN layer scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match GDN layer scratch owner")
    if check is None:
        plan = validate_qwen4_exp_batch_gdn_mixer(
            weights.mixer.projections,
            state=state,
            scratch=scratch.gdn,
            rows=rows,
            hidden=hidden,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_dim=head_dim,
            conv_kernel=conv_kernel,
            conv_weight_ptr=weights.mixer.conv_weight_ptr,
            dt_bias_ptr=weights.mixer.dt_bias_ptr,
            a_ptr=weights.mixer.a_ptr,
            norm_weight_ptr=weights.mixer.norm_weight_ptr,
            runtime=active_runtime,
        )
    else:
        plan = Qwen4ExpBatchGdnMixerPlan(
            active_runtime, rows, state.qkv_width, state.core_width, 0)
    graph = _layer_graph(graph_cache, graph_key, weights)

    def pre_mixer(segment_stream: int) -> None:
        run_qwen4_exp_gr_read(
            residual_ptr,
            weights.attention_gr.norm_weight_ptr,
            weights.attention_gr.down,
            weights.attention_gr.up,
            weights.attention_gr.inject,
            scratch.attention_gr,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            stream=segment_stream, runtime=active_runtime, pending_write=pending_write,
        )
        run_qwen4_exp_batch_gdn_input_projections(
            plan,
            scratch.attention_gr.mixed.ptr,
            weights.mixer.projections,
            state=state,
            scratch=scratch.gdn,
            hidden=hidden,
            stream=segment_stream,
        )

    def post_mixer(segment_stream: int) -> None:
        mixer_output = run_qwen4_exp_batch_gdn_output_projection(
            plan,
            weights.mixer.projections,
            scratch=scratch.gdn,
            hidden=hidden,
            stream=segment_stream,
        )
        _run_layer_ffn(
            residual_ptr,
            mixer_output.ptr,
            weights,
            scratch,
            defer_write=defer_write,
            expert_grid_policy=expert_grid_policy,
            moe_decode_warp=moe_decode_warp,
            selected_down_decode_pack8=selected_down_decode_pack8,
            q4_pair_prefill=q4_pair_prefill,
            q51_pair_prefill=q51_pair_prefill,
            q5k_row4_prefill=q5k_row4_prefill,
            q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
            q4_dp4a_decode_layers=q4_dp4a_decode_layers,
            production_moe_prefill_enabled=production_moe_prefill_enabled,
            router_producer_variant=router_producer_variant,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            ffn=ffn, experts=experts, top_k=top_k,
            stream=segment_stream, runtime=active_runtime,
            q51_down_m1=q51_down_m1,
            q51_fold128_prefill=q51_fold128_prefill,
            q51_fold_pair_prefill=q51_fold_pair_prefill,
            q51_exact_grouped_down=q51_exact_grouped_down,
            q51_wmma_down=q51_wmma_down,
            q51_out8=q51_out8,
            q4_exact_grouped_gate=q4_exact_grouped_gate,
            q4_exact_grouped_all=q4_exact_grouped_all,
            q4_out4=q4_out4,
            q4_tile_m=q4_tile_m,
            q4_tile_n=q4_tile_n,
            forkb_grouped_down=forkb_grouped_down,
            q8_down_row4_prefill=q8_down_row4_prefill,
            q8_down_bundle_prefill=q8_down_bundle_prefill,
            q8_down_variant=q8_down_variant,
            q4_iu8_prefill_enabled=q4_iu8_prefill_enabled,
            q4_iu8_layers=q4_iu8_layers,
            q4_iu8_exact_enabled=q4_iu8_exact_enabled,
            q4_iu8_planes=q4_iu8_planes,
            q4_iu8_risk_mult=q4_iu8_risk_mult,
            q5k_iu8_risk_mult=q5k_iu8_risk_mult,
            q51_iu8_risk_mult=q51_iu8_risk_mult,
            q51_iu8_exact_enabled=q51_iu8_exact_enabled,
            q5k_iu8_exact_enabled=q5k_iu8_exact_enabled,
            q8_selected_down_enabled=q8_selected_down_enabled,
            routed_f16_enabled=routed_f16_enabled,
            q4_bundle_prefill=q4_bundle_prefill,
            iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
        )

    _run_segment(
        graph, graph_key, "pre_mixer", pre_mixer,
        outputs=(
            (scratch.gdn.qkv.ptr, rows * plan.qkv_width * 4),
            (scratch.gdn.gate.ptr, rows * plan.core_width * 4),
            (scratch.gdn.alpha.ptr, rows * state.num_v_heads * 4),
            (scratch.gdn.beta.ptr, rows * state.num_v_heads * 4),
            (scratch.attention_gr.inject_logits.ptr, rows * branches * 4),
        ),
        stream=stream,
    )
    if mixed_tap is not None:
        mixed_tap(scratch.attention_gr.mixed.ptr, rows, stream)
    if check is not None:
        check(weights.mixer, scratch.gdn, rows, stream=stream)
    else:
        run_qwen4_exp_batch_gdn_recurrence(
            plan,
            state=state,
            scratch=scratch.gdn,
            conv_weight_ptr=weights.mixer.conv_weight_ptr,
            dt_bias_ptr=weights.mixer.dt_bias_ptr,
            a_ptr=weights.mixer.a_ptr,
            norm_weight_ptr=weights.mixer.norm_weight_ptr,
            stream=stream,
            updates=updates,
        )
    _run_segment(
        graph, graph_key, "post_mixer", post_mixer,
        outputs=((scratch.output.ptr, rows * branches * hidden * DType.BF16.itemsize),),
        mutable_inputs=((residual_ptr, rows * branches * hidden * DType.BF16.itemsize),),
        stream=stream,
    )
    return scratch.output


def _layer_graph(
    graph_cache: MoeGraphCache | None,
    graph_key: Hashable | None,
    weights: object,
) -> MoeGraphCache | None:
    """The cache a layer may capture into, or ``None`` for the eager path.

    An inject-free GR read memsets its inject logits on the null stream, which
    a capture would not record, so that rare layout stays eager exactly as the
    c1 layer graph keeps it.
    """

    if graph_cache is None or graph_key is None or not graph_cache.enabled:
        return None
    if weights.attention_gr.inject is None or weights.ffn_gr.inject is None:
        return None
    return graph_cache


def _run_segment(
    graph: MoeGraphCache | None,
    graph_key: Hashable | None,
    name: str,
    launch: Callable[[int], None],
    *,
    outputs: Sequence[tuple[int, int]],
    mutable_inputs: Sequence[tuple[int, int]] = (),
    stream: int,
    key: Hashable | None = None,
) -> None:
    """Replay a stateless segment, capturing and validating on first use.

    ``key`` names a unit that is not a layer (the output head); it defaults to
    ``(graph_key, name)``, the layer-segment convention.
    """

    if graph is None:
        launch(stream)
        return
    (first_ptr, first_bytes), *rest = outputs
    graph.run(
        (graph_key, name) if key is None else key,
        eager=launch,
        out_ptr=first_ptr,
        out_nbytes=first_bytes,
        out_regions=tuple(rest),
        mutable_inputs=tuple(mutable_inputs),
        stream=stream,
    )


def _run_layer_ffn(
    residual_ptr: int,
    mixer_output_ptr: int,
    weights: object,
    scratch: object,
    *,
    defer_write: list[ResidualWrite] | None = None,
    expert_grid_policy: ExpertGridPolicy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    gr_wave_scale: bool = False,
    gr_dpp_reduction: bool = False,
    q4_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    ffn: int,
    experts: int,
    top_k: int,
    stream: int,
    runtime: HipRuntime,
    q51_pair_prefill: bool = False,
    q51_down_m1: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_exact_grouped_down: bool = True,
    q51_wmma_down: bool = False,
    q51_out8: bool = True,
    q4_exact_grouped_gate: bool = True,
    q4_exact_grouped_all: bool = True,
    q4_out4: bool = True,
    q4_tile_m: int | None = None,
    q4_tile_n: int | None = None,
    forkb_grouped_down: bool = False,
    q8_down_row4_prefill: bool = False,
    q8_down_bundle_prefill: bool = False,
    q8_down_variant: str | None = None,
    q8_selected_down_enabled: bool | None = None,
    q4_iu8_prefill_enabled: bool | None = None,
    q4_iu8_layers: str | None = None,
    q4_iu8_exact_enabled: bool | None = None,
    q4_iu8_planes: int | None = None,
    q4_iu8_risk_mult: float | None = None,
    q5k_iu8_risk_mult: float | None = None,
    q51_iu8_risk_mult: float | None = None,
    q51_iu8_exact_enabled: bool | None = None,
    q5k_iu8_exact_enabled: bool | None = None,
) -> None:
    """GR write after the mixer, FFN GR read, MoE, and the final GR write.

    The eight expert-down decisions (``q51_down_m1``, the two Q5_1 fold rungs,
    the Q5_1 exact grouped down chain gate, its out8 fallback rung,
    ``forkb_grouped_down`` and the two Q8_0 row4 rungs) are the owning runner's
    plan-published selections, forwarded to the MoE dispatch unchanged. A batch
    tops out at ``QWEN4_EXP_MAX_BATCH_ROWS`` rows, so fold128 is reachable at
    exactly its own threshold and the rows>=512 rungs stay on their parents; the
    Q5_1 down M1
    and PF-1 fork-b decisions are reachable at every multi-row batch width, and
    the out8 fallback rung is live wherever the exact grouped Q5_1 down chain
    runs with the expert-grid family off.

    ``q8_down_variant`` is the plan-published grouped Q8_0 expert-down owner,
    forwarded to the MoE dispatch unchanged: the guarded block-scale leaf takes
    the sparse risk buffers and the unguarded leaves keep the plain ABI.
    """

    attention_inject = scratch.attention_gr.inject_logits
    # The read launches this write, in one kernel with its norm where there is one for the shape.
    pending_write = ResidualWrite(residual_ptr, mixer_output_ptr, attention_inject.ptr)
    ffn_read = run_qwen4_exp_gr_read(
        scratch.after_attention.ptr,
        weights.ffn_gr.norm_weight_ptr,
        weights.ffn_gr.down,
        weights.ffn_gr.up,
        weights.ffn_gr.inject,
        scratch.ffn_gr,
        pending_write=pending_write,
        gr_wave_scale=gr_wave_scale,
        gr_dpp_reduction=gr_dpp_reduction,
        rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
        stream=stream, runtime=runtime,
    )
    moe_output = run_qwen4_exp_moe(
        ffn_read.mixed.ptr,
        weights.moe,
        expert_grid_policy=expert_grid_policy,
        moe_decode_warp=moe_decode_warp,
        selected_down_decode_pack8=selected_down_decode_pack8,
        routed_f16_enabled=routed_f16_enabled,
        q4_pair_prefill=q4_pair_prefill,
        q4_bundle_prefill=q4_bundle_prefill,
        iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
        q5k_row4_prefill=q5k_row4_prefill,
        q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
        q4_dp4a_decode_layers=q4_dp4a_decode_layers,
        production_moe_prefill_enabled=production_moe_prefill_enabled,
        router_producer_variant=router_producer_variant,
        scratch=scratch.moe,
        rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
        stream=stream, runtime=runtime,
        q51_down_m1=q51_down_m1,
        q51_pair_prefill=q51_pair_prefill,
        q51_fold128_prefill=q51_fold128_prefill,
        q51_fold_pair_prefill=q51_fold_pair_prefill,
        q51_exact_grouped_down=q51_exact_grouped_down,
        q51_wmma_down=q51_wmma_down,
        q51_out8=q51_out8,
        q4_exact_grouped_gate=q4_exact_grouped_gate,
        q4_exact_grouped_all=q4_exact_grouped_all,
        q4_out4=q4_out4,
        q4_tile_m=q4_tile_m,
        q4_tile_n=q4_tile_n,
        forkb_grouped_down=forkb_grouped_down,
        q8_down_row4_prefill=q8_down_row4_prefill,
        q8_down_bundle_prefill=q8_down_bundle_prefill,
        q8_down_variant=q8_down_variant,
        q8_selected_down_enabled=q8_selected_down_enabled,
        q4_iu8_prefill_enabled=q4_iu8_prefill_enabled,
        q4_iu8_layers=q4_iu8_layers,
        q4_iu8_exact_enabled=q4_iu8_exact_enabled,
        q4_iu8_planes=q4_iu8_planes,
        q4_iu8_risk_mult=q4_iu8_risk_mult,
        q5k_iu8_risk_mult=q5k_iu8_risk_mult,
        q51_iu8_risk_mult=q51_iu8_risk_mult,
        q51_iu8_exact_enabled=q51_iu8_exact_enabled,
        q5k_iu8_exact_enabled=q5k_iu8_exact_enabled,
    )
    if defer_write is not None:
        defer_write.append(ResidualWrite(scratch.after_attention.ptr, moe_output.output.ptr,
                                         ffn_read.inject_logits.ptr, block_bf16=True))
        return
    qwen4_exp_gr_write_bf16_bf16(
        scratch.after_attention.ptr,
        moe_output.output.ptr,
        ffn_read.inject_logits.ptr,
        scratch.output.ptr,
        rows,
        branches,
        hidden,
        stream=stream,
        runtime=runtime,
    )


def run_qwen4_exp_batch_qsa_layer(
    residual_ptr: int,
    weights: Qwen4ExpQSALayerDeviceWeights,
    *,
    pending_write: ResidualWrite | None = None,
    defer_write: list[ResidualWrite] | None = None,
    expert_grid_policy: ExpertGridPolicy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    q4_pair_prefill: bool = False,
    q51_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    attention_state: Qwen4ExpBatchAttentionState,
    index_state: Qwen4ExpBatchQsaIndexState,
    selection: Qwen4ExpBatchQsaSelectionScratch,
    scratch: Qwen4ExpQSALayerScratch,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    index_heads: int,
    index_dim: int,
    index_rotary_dim: int,
    ffn: int,
    experts: int,
    top_k: int,
    rope_positions_ptr: int | None = None,
    attention_context_limit: int | None = None,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    graph_cache: MoeGraphCache | None = None,
    graph_key: Hashable | None = None,
    mixed_tap: Callable[[int, int, int], None] | None = None,
    q51_down_m1: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_exact_grouped_down: bool = True,
    q51_wmma_down: bool = False,
    q51_out8: bool = True,
    q4_exact_grouped_gate: bool = True,
    q4_exact_grouped_all: bool = True,
    q4_out4: bool = True,
    q4_tile_m: int | None = None,
    q4_tile_n: int | None = None,
    forkb_grouped_down: bool = False,
    q8_down_row4_prefill: bool = False,
    q8_down_bundle_prefill: bool = False,
    q8_down_variant: str | None = None,
    q8_selected_down_enabled: bool | None = None,
    q4_iu8_prefill_enabled: bool | None = None,
    q4_iu8_layers: str | None = None,
    q4_iu8_exact_enabled: bool | None = None,
    q4_iu8_planes: int | None = None,
    q4_iu8_risk_mult: float | None = None,
    q5k_iu8_risk_mult: float | None = None,
    q51_iu8_risk_mult: float | None = None,
    q51_iu8_exact_enabled: bool | None = None,
    q5k_iu8_exact_enabled: bool | None = None,
) -> DeviceBuffer:
    """Execute one complete N-row QSA+MoE layer over request-owned slots.

    The mixer is the mixed dense/sparse rows owner: every row carries its own
    ``(positions, count)`` selection, so a batch may hold requests on either
    side of the index bound. ``attention_state.prepare`` and
    ``index_state.prepare`` must already have admitted the same slots in the
    same row order.

    With ``graph_cache`` the GR read plus the Q/K/V/index-key projections, and
    the output projection plus the FFN half, replay as captured segments. The
    index append, KV write, selection, and attention read per-row positions and
    host selections, so they stay eager on every step.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp QSA layer scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match QSA layer scratch owner")
    plan = validate_qwen4_exp_batch_qsa_mixed_mixer(
        weights.mixer,
        attention_state=attention_state,
        index_state=index_state,
        selection=selection,
        scratch=scratch.qsa,
        rows=rows,
        hidden=hidden,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        theta=theta,
        index_heads=index_heads,
        index_dim=index_dim,
        index_rotary_dim=index_rotary_dim,
        rope_positions_ptr=rope_positions_ptr,
        attention_context_limit=attention_context_limit,
        runtime=active_runtime,
    )
    graph = _layer_graph(graph_cache, graph_key, weights)

    def pre_mixer(segment_stream: int) -> None:
        run_qwen4_exp_gr_read(
            residual_ptr,
            weights.attention_gr.norm_weight_ptr,
            weights.attention_gr.down,
            weights.attention_gr.up,
            weights.attention_gr.inject,
            scratch.attention_gr,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            stream=segment_stream, runtime=active_runtime, pending_write=pending_write,
        )
        run_qwen4_exp_batch_qsa_input_projections(
            plan,
            scratch.attention_gr.mixed.ptr,
            weights.mixer,
            scratch=scratch.qsa,
            hidden=hidden,
            index_dim=index_dim,
            stream=segment_stream,
        )

    def post_mixer(segment_stream: int) -> None:
        mixer_output = run_qwen4_exp_batch_qsa_output_projection(
            plan,
            weights.mixer,
            scratch=scratch.qsa,
            hidden=hidden,
            stream=segment_stream,
        )
        _run_layer_ffn(
            residual_ptr,
            mixer_output.ptr,
            weights,
            scratch,
            defer_write=defer_write,
            expert_grid_policy=expert_grid_policy,
            moe_decode_warp=moe_decode_warp,
            selected_down_decode_pack8=selected_down_decode_pack8,
            q4_pair_prefill=q4_pair_prefill,
            q51_pair_prefill=q51_pair_prefill,
            q5k_row4_prefill=q5k_row4_prefill,
            q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
            q4_dp4a_decode_layers=q4_dp4a_decode_layers,
            production_moe_prefill_enabled=production_moe_prefill_enabled,
            router_producer_variant=router_producer_variant,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            ffn=ffn, experts=experts, top_k=top_k,
            stream=segment_stream, runtime=active_runtime,
            q51_down_m1=q51_down_m1,
            q51_fold128_prefill=q51_fold128_prefill,
            q51_fold_pair_prefill=q51_fold_pair_prefill,
            q51_exact_grouped_down=q51_exact_grouped_down,
            q51_wmma_down=q51_wmma_down,
            q51_out8=q51_out8,
            q4_exact_grouped_gate=q4_exact_grouped_gate,
            q4_exact_grouped_all=q4_exact_grouped_all,
            q4_out4=q4_out4,
            q4_tile_m=q4_tile_m,
            q4_tile_n=q4_tile_n,
            forkb_grouped_down=forkb_grouped_down,
            q8_down_row4_prefill=q8_down_row4_prefill,
            q8_down_bundle_prefill=q8_down_bundle_prefill,
            q8_down_variant=q8_down_variant,
            q4_iu8_prefill_enabled=q4_iu8_prefill_enabled,
            q4_iu8_layers=q4_iu8_layers,
            q4_iu8_exact_enabled=q4_iu8_exact_enabled,
            q4_iu8_planes=q4_iu8_planes,
            q4_iu8_risk_mult=q4_iu8_risk_mult,
            q5k_iu8_risk_mult=q5k_iu8_risk_mult,
            q51_iu8_risk_mult=q51_iu8_risk_mult,
            q51_iu8_exact_enabled=q51_iu8_exact_enabled,
            q5k_iu8_exact_enabled=q5k_iu8_exact_enabled,
            q8_selected_down_enabled=q8_selected_down_enabled,
            routed_f16_enabled=routed_f16_enabled,
            q4_bundle_prefill=q4_bundle_prefill,
            iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
        )

    _run_segment(
        graph, graph_key, "pre_mixer", pre_mixer,
        outputs=(
            (scratch.qsa.q_projected.ptr, rows * plan.q_width * 2 * 4),
            (scratch.qsa.key_projected.ptr, rows * plan.kv_width * 4),
            (scratch.qsa.value_projected.ptr, rows * plan.kv_width * 4),
            (scratch.qsa.index_k_projected.ptr, rows * index_dim * 4),
            (scratch.attention_gr.mixed.ptr, rows * hidden * 4),
            (scratch.attention_gr.inject_logits.ptr, rows * branches * 4),
        ),
        stream=stream,
    )
    if mixed_tap is not None:
        mixed_tap(scratch.attention_gr.mixed.ptr, rows, stream)
    run_qwen4_exp_batch_qsa_attention(
        plan,
        scratch.attention_gr.mixed.ptr,
        weights.mixer,
        attention_state=attention_state,
        index_state=index_state,
        selection=selection,
        scratch=scratch.qsa,
        hidden=hidden,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        theta=theta,
        index_heads=index_heads,
        index_dim=index_dim,
        index_rotary_dim=index_rotary_dim,
        rope_positions_ptr=rope_positions_ptr,
        stream=stream,
    )
    _run_segment(
        graph, graph_key, "post_mixer", post_mixer,
        outputs=((scratch.output.ptr, rows * branches * hidden * DType.BF16.itemsize),),
        mutable_inputs=((residual_ptr, rows * branches * hidden * DType.BF16.itemsize),),
        stream=stream,
    )
    return scratch.output


class Qwen4ExpGGUFBatchRunner:
    """One full-model decode step for N independent Qwen4Exp requests.

    ``resident`` is the immutable weight residency shared with the c1 runner
    (``Qwen4ExpGGUFTextGenerator._resident`` or
    ``Qwen4ExpGGUFResidentModelRunner.resident``). This runner owns only state:
    the paged KV slabs, per-layer GDN recurrent/conv slots, PLE conv-history
    slots, per-layer index slabs, the PLE n-gram history, and N-row scratch.

    ``state_slots`` is the number of concurrently resident requests. Every slot
    costs one request's KV cache, so it is the serving-side capacity knob;
    ``max_positions`` is the per-request decode capacity and must be at least
    the index compression ratio (one complete index block).
    """

    # Without ``check_rows`` a runner has no check, and none ever waits.
    _check: Qwen4ExpBatchCheck | None = None
    _checking: _StepPlan | None = None

    # The expert-down decisions are the owning runner's plan-published
    # selections. They are class defaults so an owner built without the binder's
    # publish keeps every parent, exactly like an unbound c1 runner. A batch
    # tops out at ``QWEN4_EXP_MAX_BATCH_ROWS`` (64) rows: fold128 is reachable at
    # exactly its own threshold while the rows>=512 rungs stay on their parents,
    # and the Q5_1 down M1 and PF-1 fork-b decisions select from rows>=2, so they
    # are reachable here too. The exact grouped Q5_1 down chain gate and its
    # non-expertgrid fallback rung are the decisions every plan publishes on, so
    # their defaults are the production chain and the out8 owner.
    q51_exact_grouped_down: bool = True
    # The F16 WMMA down owner's admission, published off by the profile
    # binder: it is the down-only MX-1 diagnostic below that chain, and the
    # production grouped MoE route admits the owner on its own. Decode never
    # reaches the production term, so a captured segment that ran this owner
    # is keyed on it.
    q51_wmma_down: bool = False
    # Manifest-owned selection, included in the captured segment policy key.
    routed_f16_enabled: bool = False
    moe_decode_warp: frozenset[str] = frozenset()
    selected_down_decode_pack8: frozenset[str] = frozenset()
    dense_unpack_enabled: bool = False
    # The chain's non-expertgrid fallback rung: every plan publishes the out8
    # owner, and the output1 base is a diagnostic binding on one runner.
    q51_out8: bool = True
    # The Q4 gate/up chain's own gate and its `_ALL` joint term, published by
    # the profile binder: the chain runs on every Q4_K multi-row chunk unless
    # an arm closes the gate, and both decide what the captured segment
    # launches.
    q4_exact_grouped_gate: bool = True
    q4_exact_grouped_all: bool = True
    # The Q4 gate/up ladder's non-expertgrid fallback rung, published by the
    # profile binder: the captured MoE segment bakes its gate/up launch in, so
    # this belongs in the capture key like the Q5_1 rungs above.
    q4_out4: bool = True
    expert_grid_policy: ExpertGridPolicy | None = None
    q4_bundle_prefill: bool = False
    iq_grouped_prefill_enabled: bool = False
    q4_pair_prefill: bool = False
    # The Q4 DP4A decode pair is the owning runner's decision. ``None``
    # enablement keeps it off. Construction copies the generator's pair;
    # neither bound nor unbound calls read ambient state. The pair is part
    # of the captured-segment identity for c1 rows.
    q4_dp4a_decode_enabled: bool | None = None
    q4_dp4a_decode_layers: frozenset[int] | None = None
    # The production grouped-MoE prefill gate is the owning runner's decision.
    # ``None`` keeps the direct/unbound fallback; a bound value never reads the
    # ambient key. The selector's rows>=16 guard stays at the consumer, so a
    # c1 capture key is inert and only an active batch width carries it.
    production_moe_prefill_enabled: bool | None = None
    # The router-logit producer is the plan's decision, published on the
    # generator and carried here. ``None`` keeps the exact tile4 parent, and a
    # captured segment bakes the router launch in, so it belongs in the key.
    router_producer_variant: str | None = None
    gr_wave_scale: bool = False
    # GR-up DPP reduction, carried from the owning generator like the rest of
    # the request-local GR decisions. A batch tops out at
    # ``QWEN4_EXP_MAX_BATCH_ROWS`` rows, far below the selector's 257-row guard,
    # so the decision cannot reach a baked launch and is not part of the capture
    # key; it travels for the same reason ``gr_wave_scale`` does, so an owner
    # that publishes it hands over a consistent GR choice.
    gr_dpp_reduction: bool = False
    # The compact F16 Q4_K dual gate/up tile pair, published 16/16 by the
    # profile binder and ``None`` (the dispatch heuristic) on an unbound owner.
    # The MoE runs eager inside the captured segment, so a decode capture
    # records this launch and the pair belongs in the capture key.
    q4_tile_m: int | None = None
    q4_tile_n: int | None = None
    # The Q8_0 dense WMMA prefill tile pair, published (64, 32) by the profile
    # binder and ``None`` on an unbound owner. A step at rows>1 can reach that
    # family, so the pair is bound around the step and carried in the capture
    # key of the segment it builds.
    q8_wmma_tiles: tuple[int, int] | None = None
    q51_down_m1: bool = False
    q51_pair_prefill: bool = False
    q51_fold128_prefill: bool = False
    q51_fold_pair_prefill: bool = False
    forkb_grouped_down: bool = False
    q8_down_row4_prefill: bool = False
    q5k_row4_prefill: bool = False
    q8_down_bundle_prefill: bool = False
    # The grouped Q8_0 expert-down owner, published by the profile binder: the
    # guarded block-scale leaf on the production plan, the unguarded WMMA parent
    # on every plan that keeps it. ``None`` is the unbound parent. The MoE runs
    # eager inside the captured layer segment, so the name is part of the key.
    q8_down_variant: str | None = None
    storage: object | None = None
    q8_selected_down_enabled: bool | None = None
    q4_iu8_prefill_enabled: bool | None = None
    q4_iu8_layers: str | None = None
    q4_iu8_planes: int | None = None
    q4_iu8_risk_mult: float | None = None
    q5k_iu8_risk_mult: float | None = None
    q51_iu8_risk_mult: float | None = None
    q4_iu8_exact_enabled: bool | None = None
    q51_iu8_exact_enabled: bool | None = None
    q5k_iu8_exact_enabled: bool | None = None
    # The plan's decisions about the kernels for 2 to 8 rows, see ``small_block_kernels``.
    verify_gr_decode_rows: bool = False
    verify_q5k_gate: bool = False
    screened_head: bool = False  # Whether greedy passes may find their tokens with the head's sketch.
    loom_q8_enabled: bool = False
    # The same for passes of more rows, which run in the kernels of a prompt piece.
    q8_dense_wide_policy: Any = None
    gr_wide: bool = False
    dense_f16_pair_enabled: bool = False
    dense_f16_gemm_variants: tuple = ()
    _wide_workspace: DeviceBuffer | None = None
    _scores: DeviceScores | None = None  # Lists the likely tokens of passes whose scores stay on the device.

    def __init__(
        self,
        resident: object,
        *,
        state_slots: int,
        max_positions: int,
        backend: str = "hip_gfx1151",
        block_size: int = QWEN4_EXP_BATCH_BLOCK_SIZE,
        runtime: HipRuntime | None = None,
        graph_segments: bool = True,
        pool_blocks: int | str | None = None,
        pool_reserve_bytes: int = 3 * 1024**3,
        storage: object | None = None,
        kv_storage: str = "bf16",
        check_rows: int = 0,
    ) -> None:
        plan = getattr(resident, "plan")
        config = plan.config
        slots = int(state_slots)
        positions = int(max_positions)
        if slots <= 0:
            raise ValueError("state_slots must be positive")
        if not 0 < positions <= int(config.context_length):
            raise ValueError(
                f"max_positions must be in 1..{int(config.context_length)}, got {positions}"
            )
        if positions < int(config.qsa_compression_ratio):
            raise ValueError(
                "max_positions must cover one complete index block "
                f"({int(config.qsa_compression_ratio)} positions)"
            )
        if int(block_size) <= 0:
            raise ValueError("block_size must be positive")
        self.resident = resident
        self.config = config
        self.backend = str(backend)
        self.runtime = runtime or get_hip_runtime()
        self.state_slots = slots
        # A step has one row per slot. With ``check_rows`` a pass may check that
        # many rows of drafts, several per slot.
        self.row_capacity = max(slots, int(check_rows))
        self._builds_check = int(check_rows) > 0
        self._taps: dict[int, Callable[[int, int, int], None]] = {}
        self._last_residual: DeviceBuffer | None = None
        self.max_positions = positions
        self.block_size = int(block_size)
        # ``None`` keeps the static layout (one full-context window per slot).
        # An integer or ``"auto"`` shares one physical block pool between the
        # slots; ``"auto"`` sizes it from the device memory left after every
        # other allocation, keeping ``pool_reserve_bytes`` free.
        if pool_blocks is not None and pool_blocks != "auto":
            pool_blocks = int(pool_blocks)
            if pool_blocks <= 0:
                raise ValueError("pool_blocks must be positive")
        self._pool_request = pool_blocks
        self._pool_reserve_bytes = int(pool_reserve_bytes)
        # One slot can use the cache and index buffers of the c1 runner that
        # prefills for it. The caller then keeps that runner idle until the
        # slot is released.
        self.storage = storage
        self.kv_storage = str(kv_storage)
        if storage is not None:
            if slots != 1 or int(storage.max_sequence_length) != positions:
                raise ValueError("shared cache storage requires one slot of the source's extent")
            self._pool_request = pool_blocks = (positions + int(block_size) - 1) // int(block_size)
        self.pooled = pool_blocks is not None
        blocks_per_request = (positions + int(block_size) - 1) // int(block_size)
        self._block_host = np.zeros((slots, blocks_per_request), dtype=np.int32)
        self._free_blocks: list[int] = []
        self._slot_blocks = [0] * slots
        self.closed = False
        self.closing = False
        self._owned: list[Any] = []
        self._buffers: _BufferGroup | None = None
        self._admissions: list[_SlotAdmission | None] = [None] * slots
        self._poisoned: set[int] = set()
        self._next_owner = 0
        self._ple_hash_states: dict[int, PLEHashState] = {}
        self.gdn_bindings: Mapping[int, Qwen4ExpGDNLayerDeviceWeights] = {}
        self.qsa_bindings: Mapping[int, Qwen4ExpQSALayerDeviceWeights] = {}
        self.attention_states: tuple[Qwen4ExpBatchAttentionState, ...] = ()
        self.index_states: tuple[Qwen4ExpBatchQsaIndexState, ...] = ()
        # One packed buffer carries every QSA owner's dynamic per-step metadata,
        # so a step publishes it with one upload instead of three per layer.
        self.step_metadata: Qwen4ExpBatchStepMetadata | None = None
        self.gdn_states: tuple[Qwen4ExpBatchGdnState, ...] = ()
        self.updates: RecurrentUpdates | None = None
        self.ple_state: Qwen4ExpBatchPleState | None = None
        self.selection: Qwen4ExpBatchQsaSelectionScratch | None = None
        self.gdn_scratch: Qwen4ExpGDNLayerScratch | None = None
        self.qsa_scratch: Qwen4ExpQSALayerScratch | None = None
        self.ple_scratch: Qwen4ExpPLEScratch | None = None
        self.head_scratch: Qwen4ExpGRScratch | None = None
        self.token_ids: DeviceBuffer | None = None
        self.embedding: DeviceBuffer | None = None
        self.ple_embedding: DeviceBuffer | None = None
        self.residual: DeviceBuffer | None = None
        self.logits: DeviceBuffer | None = None
        # Finds the likeliest tokens without the whole output head, where nobody asks for the logits.
        self._screen: Any = None
        self._screened = False
        self._last_step_rows = 0
        # Native sampling from a check's retained logits is valid only while
        # that explicitly requested check is pending.  ``_last_step_rows``
        # stays reserved for ordinary step results.
        self._check_logits_pending = False
        self._native_sampler_workspace_obj: Any = None
        self.argmax_ids: DeviceBuffer | None = None
        self.argmax_values: DeviceBuffer | None = None
        self.argmax_blocks_i32: DeviceBuffer | None = None
        self._ple_layers = frozenset(int(layer) for layer in config.ple_layers)
        # Stateless segments replay from captured graphs: per-layer segments are
        # keyed by ``(layer, rows)`` and the output head by
        # ``("head", rows, residual_ptr)``. The cache validates every capture
        # bit-exact against an eager run and keeps a rejected key eager.
        self._step_replay = None
        self._graphs: MoeGraphCache | None = None
        try:
            load_backend_kernel_package(self.backend)
            require_kv_storage(self.backend, self.kv_storage)
            self.gdn_bindings = MappingProxyType(
                {
                    layer: bind_qwen4_exp_gdn_layer(resident, layer)
                    for layer, kind in enumerate(config.layer_types)
                    if kind == "gdn"
                }
            )
            self.qsa_bindings = MappingProxyType(
                {
                    layer: bind_qwen4_exp_qsa_layer(resident, layer)
                    for layer, kind in enumerate(config.layer_types)
                    if kind == "qsa"
                }
            )
            self._allocate()
            self._graphs = MoeGraphCache(self.runtime, enabled=bool(graph_segments))
        except BaseException:
            self.close()
            raise

    # -- construction -----------------------------------------------------

    def _allocate(self) -> None:
        cfg = self.config
        qkv_width = 2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size
        # One paged K/V cache per QSA layer, exactly as the c1 runner keeps one
        # ``Qwen4ExpDenseAttentionState`` per QSA layer. A single shared cache
        # would have every QSA layer append over the previous layer's keys at the
        # same physical block and position, which the one-QSA-layer synthetic
        # fixture cannot show and the real 12-QSA-layer model hits immediately.
        gdn_states = tuple(
            Qwen4ExpBatchGdnState.allocate(
                state_slots=self.state_slots,
                num_k_heads=cfg.gdn_group_count,
                num_v_heads=cfg.gdn_time_step_rank,
                head_dim=cfg.gdn_state_size,
                conv_kernel=cfg.gdn_conv_kernel,
                runtime=self.runtime,
            )
            for _ in range(cfg.layer_types.count("gdn"))
        )
        self.gdn_states = gdn_states
        self._owned.extend(gdn_states)
        if gdn_states:
            self.updates = RecurrentUpdates(
                gdn_states, backend=self.backend, slots=self.state_slots,
                rows=min(self.row_capacity, CHAIN_ROWS) if self._builds_check else 1, runtime=self.runtime)
            self._owned.append(self.updates)
        if self._ple_layers:
            ple_state = Qwen4ExpBatchPleState.allocate(
                state_slots=self.state_slots,
                branches=cfg.residual_branch_count,
                hidden=cfg.hidden_size,
                conv_kernel=cfg.ple_conv_kernel,
                dilation=cfg.ple_ngram_size,
                runtime=self.runtime,
            )
            self.ple_state = ple_state
            self._owned.append(ple_state)
        selection_stride = (
            cfg.qsa_block_budget * cfg.qsa_compression_ratio + cfg.qsa_compression_ratio - 1
        ) if cfg.qsa_layer_count else 1
        ordered_key = _ordered_c1_key(
            backend=self.backend, rows=1, device_selection=bool(cfg.qsa_layer_count),
            selected_stride=selection_stride, head_dim=cfg.attention_key_length,
            block_size=self.block_size, query_heads=cfg.attention_head_count,
            kv_heads=cfg.attention_kv_head_count, workspace_bytes=16 * selection_stride * 12,
        )
        selection = Qwen4ExpBatchQsaSelectionScratch.allocate(
            rows=self.row_capacity, stride=selection_stride,
            index_heads=cfg.indexer_head_count,
            index_dim=cfg.indexer_key_length,
            ordered_c1_backend=ordered_key.backend if ordered_key is not None else None,
            split_heads=cfg.attention_head_count if self.kv_storage == "bf16" and split_qsa_fits(
                block_size=self.block_size, query_heads=cfg.attention_head_count,
                kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length, stride=selection_stride) else 0,
            runtime=self.runtime,
        )
        self.selection = selection
        self._owned.append(selection)
        gdn_scratch = Qwen4ExpGDNLayerScratch.allocate(
            rows=self.row_capacity,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            qkv_width=qkv_width,
            core_width=cfg.gdn_inner_size,
            scalar_width=cfg.gdn_time_step_rank,
            ffn=cfg.expert_feed_forward_length,
            experts=cfg.expert_count,
            top_k=cfg.expert_used_count,
            runtime=self.runtime,
        )
        self.gdn_scratch = gdn_scratch
        self._owned.append(gdn_scratch)
        qsa_scratch = Qwen4ExpQSALayerScratch.allocate(
            rows=self.row_capacity,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            query_heads=cfg.attention_head_count,
            kv_heads=cfg.attention_kv_head_count,
            head_dim=cfg.attention_key_length,
            ffn=cfg.expert_feed_forward_length,
            experts=cfg.expert_count,
            top_k=cfg.expert_used_count,
            index_heads=cfg.indexer_head_count,
            index_dim=cfg.indexer_key_length,
            runtime=self.runtime,
        )
        self.qsa_scratch = qsa_scratch
        self._owned.append(qsa_scratch)
        for layer_scratch in (gdn_scratch, qsa_scratch):
            layer_scratch.moe.keep_risk_buffers(
                rows=self.row_capacity, top_k=cfg.expert_used_count, hidden=cfg.hidden_size,
                ffn=cfg.expert_feed_forward_length)
        if self._ple_layers:
            ple_scratch = Qwen4ExpPLEScratch.allocate(
                rows=self.row_capacity,
                branches=cfg.residual_branch_count,
                hidden=cfg.hidden_size,
                runtime=self.runtime,
            )
            self.ple_scratch = ple_scratch
            self._owned.append(ple_scratch)
        head_scratch = Qwen4ExpGRScratch.allocate(
            rows=self.row_capacity,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            runtime=self.runtime,
        )
        self.head_scratch = head_scratch
        self._owned.append(head_scratch)
        # Allocated before the pooled K/V slabs so the pool is sized from the
        # memory every other fixed allocation left, and before the QSA owners so
        # the packed decode input and metadata views outlive their consumers.
        step_metadata = Qwen4ExpBatchStepMetadata.allocate(
            layers=cfg.qsa_layer_count,
            state_slots=self.row_capacity,
            runtime=self.runtime,
            ple_width=cfg.hidden_size if self._ple_layers else 0,
        )
        self.step_metadata = step_metadata
        self._owned.append(step_metadata)
        self.token_ids = step_metadata.token_ids
        self.ple_embedding = step_metadata.ple_embedding
        argmax_blocks = lm_head_argmax_stage1_blocks(cfg.vocab_size, threads=256)
        buffers = _BufferGroup(
            [
                malloc(
                    self.row_capacity * cfg.hidden_size * DType.BF16.itemsize,
                    runtime=self.runtime,
                ),
                malloc(
                    self.row_capacity
                    * cfg.residual_branch_count
                    * cfg.hidden_size
                    * DType.BF16.itemsize,
                    runtime=self.runtime,
                ),
                malloc(
                    self.row_capacity * cfg.vocab_size * DType.FP32.itemsize,
                    runtime=self.runtime,
                ),
                malloc(
                    self.row_capacity * DType.INT32.itemsize,
                    runtime=self.runtime,
                ),
                # The row-wise argmax writes one stage-1 partial per row and
                # block, so the scratch scales with the row count.
                malloc(
                    self.row_capacity * argmax_blocks * DType.FP32.itemsize,
                    runtime=self.runtime,
                ),
                malloc(
                    self.row_capacity * argmax_blocks * DType.INT32.itemsize,
                    runtime=self.runtime,
                ),
            ],
            self.runtime,
        )
        self._buffers = buffers
        (
            self.embedding,
            self.residual,
            self.logits,
            self.argmax_ids,
            self.argmax_values,
            self.argmax_blocks_i32,
        ) = buffers.buffers
        shortlist = KernelKey(self.backend, "score_shortlist", "f32", SHORTLIST_VARIANT)
        if is_registered(shortlist):
            self._scores = DeviceScores(
                resolve(backend=shortlist.backend, layer=shortlist.layer, quant=shortlist.quant,
                        variant=shortlist.variant)(cfg.vocab_size, self.row_capacity, runtime=self.runtime),
                lambda row: self._read_logits(row, 1)[0])
            self._owned.append(self._scores)
        sketch = head_sketch(self.resident, backend=self.backend, vocabulary=cfg.vocab_size, hidden=cfg.hidden_size,
                             runtime=self.runtime)
        if sketch is not None:
            self._screen = ScreenedHead(sketch, self.row_capacity)
            self._owned.append(self._screen)
        if self._builds_check:
            self._check = Qwen4ExpBatchCheck(
                cfg, backend=self.backend, rows=self.row_capacity, slots=self.state_slots,
                gdn_states=self.gdn_states, updates=self.updates, ple_state=self.ple_state, runtime=self.runtime)
            self._owned.append(self._check)
        # The K/V and raw index-key slabs come last so a pooled layout can be
        # sized from the memory every other allocation left.
        pool_blocks = self._resolve_pool_blocks()
        attention_states = tuple(
            Qwen4ExpBatchAttentionState.allocate(
                state_slots=self.state_slots,
                max_positions=self.max_positions,
                block_size=self.block_size,
                kv_heads=cfg.attention_kv_head_count,
                head_dim=cfg.attention_key_length,
                runtime=self.runtime,
                pool_blocks=pool_blocks,
                block_host=self._block_host if pool_blocks is not None else None,
                position_view=step_metadata.views(layer).position,
                context_view=step_metadata.views(layer).context,
                storage=None if self.storage is None else self.storage.attention_states[layer],
                kv_storage=self.kv_storage,
                row_capacity=self.row_capacity,
            )
            for layer in range(cfg.qsa_layer_count)
        )
        self.attention_states = attention_states
        self._owned.extend(attention_states)
        index_states = tuple(
            Qwen4ExpBatchQsaIndexState.allocate(
                attention_state=attention,
                index_heads=cfg.indexer_head_count,
                index_dim=cfg.indexer_key_length,
                compression_ratio=cfg.qsa_compression_ratio,
                block_budget=cfg.qsa_block_budget,
                runtime=self.runtime,
                position_view=step_metadata.views(layer).index_position,
                storage=None if self.storage is None else self.storage.index_states[layer],
            )
            for layer, attention in enumerate(attention_states)
        )
        self.index_states = index_states
        self._owned.extend(index_states)
        if self.pooled:
            self._free_blocks = list(range(int(attention_states[0].pool_blocks)))
        else:
            self._block_host = attention_states[0].block_host if attention_states else self._block_host
            self._slot_blocks = [self._blocks_per_request] * self.state_slots

    @property
    def _blocks_per_request(self) -> int:
        return int(self._block_host.shape[1])

    @staticmethod
    def pool_block_bytes(
        config: object, block_size: int = QWEN4_EXP_BATCH_BLOCK_SIZE, kv_storage: str = "bf16",
    ) -> int:
        """Device bytes one pooled block costs across every QSA layer.

        One block holds ``block_size`` positions of K and V per QSA layer
        plus the matching FP32 raw index keys.
        """

        kv = 2 * kv_token_bytes(
            kv_storage, int(config.attention_kv_head_count), int(config.attention_key_length))
        index = int(config.indexer_key_length) * DType.FP32.itemsize
        return int(block_size) * (kv + index) * int(config.qsa_layer_count)

    @staticmethod
    def index_fixed_bytes(config: object, *, slots: int, positions: int) -> int:
        """Index slabs of ``slots`` slots that do not live in the block pool."""

        ratio = int(config.qsa_compression_ratio)
        complete = int(positions) // ratio
        stride = int(config.qsa_block_budget) * ratio + ratio - 1
        per_layer = int(slots) * (
            complete * ratio * 4
            + complete * 8
            + complete * int(config.indexer_key_length) * 4
            + complete * 4
            + 8
            + stride * 8
            + 4
        )
        return per_layer * int(config.qsa_layer_count)

    def _index_fixed_bytes(self) -> int:
        return self.index_fixed_bytes(
            self.config, slots=self.state_slots, positions=self.max_positions)

    def _resolve_pool_blocks(self) -> int | None:
        request = self._pool_request
        if request is None:
            return None
        maximum = self.state_slots * self._blocks_per_request
        if request != "auto":
            return min(int(request), maximum)
        free_bytes, _total = self.runtime.mem_get_info()
        budget = int(free_bytes) - self._index_fixed_bytes() - self._pool_reserve_bytes
        blocks = budget // self.pool_block_bytes(self.config, self.block_size, self.kv_storage)
        if blocks < 1:
            raise MemoryError(
                "Qwen4Exp batch KV pool does not fit: "
                f"{int(free_bytes)} bytes free, {self._index_fixed_bytes()} needed "
                f"for {self.state_slots} slots' index state and "
                f"{self._pool_reserve_bytes} kept in reserve; lower the active "
                "request count or the context"
            )
        return int(min(blocks, maximum))

    @property
    def pool_blocks(self) -> int:
        """Physical blocks in the K/V slabs (shared in pooled mode)."""

        states = self.attention_states
        return int(states[0].pool_blocks) if states else 0

    @property
    def free_block_count(self) -> int:
        """Blocks a new admission can still take (pooled mode)."""

        if not self.pooled:
            return sum(
                self._blocks_per_request for admission in self._admissions if admission is None
            )
        return len(self._free_blocks)

    def blocks_for_positions(self, positions: int) -> int:
        """Paged blocks a request of ``positions`` positions holds."""

        if isinstance(positions, (bool, np.bool_)):
            raise ValueError("positions must be a positive integer")
        try:
            needed = operator.index(positions)
        except TypeError:
            raise ValueError("positions must be a positive integer") from None
        if needed <= 0:
            raise ValueError("positions must be positive")
        return (needed + self.block_size - 1) // self.block_size

    def slot_capacity(self, slot: int) -> int:
        """Positions ``slot``'s assigned blocks hold (0 when not admitted)."""

        return self._slot_blocks[self._require_slot(slot)] * self.block_size

    @property
    def _segments(self) -> MoeGraphCache | None:
        """The layer graphs for passes that are not recorded, where no recordings take over.

        To capture them takes 50 to 150 ms at the first pass of each width with Qwen4-35B, where a pass from them is no
        faster than its single launches and widths that come often are recorded whole. Plain steps of Flash-Next, which
        has no recordings, are 3 to 9% faster with them.
        """

        return self._graphs if getattr(self, "_step_replay", None) is None else None

    @property
    def graph_stats(self) -> dict[str, int]:
        """Capture/replay/eager/reject counts of the stateless graph segments."""

        stats = {} if self._graphs is None else self._graphs.stats
        owner = getattr(self, '_step_replay', None)
        if owner is not None:
            stats.update(step_capture=owner.captures, step_replay=owner.replays)
        return stats

    # -- slot ownership ---------------------------------------------------

    @property
    def active_slots(self) -> tuple[int, ...]:
        """Admitted slots in ascending slot order.

        This is the row set a ``step`` without an explicit ``slots`` argument
        advances, and its order is the physical slot order rather than the order
        the slots were admitted in.
        """

        return tuple(slot for slot, admission in enumerate(self._admissions) if admission is not None)

    @property
    def free_slots(self) -> tuple[int, ...]:
        return tuple(slot for slot, admission in enumerate(self._admissions) if admission is None)

    def owner_of(self, slot: int) -> int:
        """Owner token of ``slot``, or 0 when it is free."""

        admission = self._admissions[self._require_slot(slot)]
        return 0 if admission is None else admission.owner

    def admission(self, slot: int, owner: int) -> _SlotAdmission:
        """Return the live admission identity after validating its owner token."""

        self._require_open()
        parsed = self._require_slot(slot)
        self._require_owner(parsed, owner)
        return self._admissions[parsed]

    def position(self, slot: int) -> int:
        """Next append position of an admitted slot."""

        parsed = self._require_slot(slot)
        self._require_admitted(parsed)
        return self._admissions[parsed].position

    @property
    def ple_hash_states(self) -> Mapping[int, PLEHashState]:
        """Per-slot PLE n-gram history, keyed by physical slot."""

        return MappingProxyType(dict(self._ple_hash_states))

    @property
    def poisoned_slots(self) -> tuple[int, ...]:
        """Slots whose device state a failed call left partially advanced."""

        return tuple(sorted(self._poisoned))

    def is_poisoned(self, slot: int) -> bool:
        """Whether ``slot`` needs an explicit reset before it can be used."""

        return self._require_slot(slot) in self._poisoned

    def _require_healthy(self, slot: int) -> None:
        if slot in self._poisoned:
            raise RuntimeError(
                f"slot {slot} is poisoned by a failed step: its device state is "
                "partially advanced, so advancing it again would continue "
                "corrupted state. Call reset_slot(slot, owner) or release the "
                "slot and admit it again first."
            )

    def admit(self, slot: int, *, positions: int | None = None) -> int:
        """Take ownership of ``slot`` and zero the request state it holds.

        Returns a fresh owner token. The token is the only handle that can
        release the slot again, and it is never reused, so a handle from a
        previous request cannot free the current one.

        In pooled mode ``positions`` is the request's whole extent (prompt plus
        decode budget); that many positions of blocks are taken from the pool
        and held until release, so an admitted request can never run out of KV
        space. The static layout ignores it and gives every slot its window.
        """

        self._require_open()
        parsed = self._require_slot(slot)
        if self.owner_of(parsed):
            raise RuntimeError(
                f"slot {parsed} is already owned by request {self.owner_of(parsed)}"
            )
        if positions is not None:
            self.blocks_for_positions(positions)
            if positions > self.max_positions:
                raise ValueError(
                    f"{positions} positions exceed the per-slot capacity {self.max_positions}"
                )
        if self.pooled:
            if positions is None:
                raise ValueError("a pooled batch runner admits a slot with its positions")
            needed = self.blocks_for_positions(positions)
            if needed > self._blocks_per_request:
                raise ValueError(
                    f"{int(positions)} positions exceed the per-slot capacity "
                    f"{self.max_positions}"
                )
            if needed > len(self._free_blocks):
                raise RuntimeError(
                    f"Qwen4Exp batch KV pool has {len(self._free_blocks)} free "
                    f"blocks; {int(positions)} positions need {needed}"
                )
            taken = self._free_blocks[:needed]
            del self._free_blocks[:needed]
            self._block_host[parsed, :] = 0
            self._block_host[parsed, :needed] = taken
            self._slot_blocks[parsed] = needed
            try:
                for index_state in self.index_states:
                    index_state.map_slot(parsed, needed)
                self._zero_slot(parsed)
            except BaseException:
                # No owner was published. Return the provisional reservation;
                # reuse always resets device state before publishing an owner.
                self._free_blocks.extend(int(block) for block in taken)
                self._free_blocks.sort()
                self._block_host[parsed, :] = 0
                self._slot_blocks[parsed] = 0
                raise
        if not self.pooled:
            self._zero_slot(parsed)
        self._poisoned.discard(parsed)
        self._next_owner += 1
        self._admissions[parsed] = _SlotAdmission(parsed, self._next_owner, requested_end=positions)
        self._ple_hash_states.pop(parsed, None)
        return self._next_owner

    def release(self, slot: int, owner: int) -> None:
        """Drop ownership of ``slot`` and zero its request state."""

        self._require_open()
        parsed = self._require_slot(slot)
        self._require_owner(parsed, owner)
        if self._checking is not None and parsed in self._checking.slots:
            raise RuntimeError(f"slot {parsed} is part of a check that waits for its commit")
        self._zero_slot(parsed)
        self._poisoned.discard(parsed)
        self._admissions[parsed] = None
        self._ple_hash_states.pop(parsed, None)
        if self.pooled:
            held = self._slot_blocks[parsed]
            self._free_blocks.extend(int(b) for b in self._block_host[parsed, :held])
            self._free_blocks.sort()
            self._block_host[parsed, :] = 0
            self._slot_blocks[parsed] = 0

    def reset_slot(self, slot: int, owner: int) -> None:
        """Zero an owned slot in place, keeping the owner token and position 0.

        This is the slot-reuse path for a request that is replaced without
        releasing the slot, and it is also the recovery path for a poisoned
        slot: the owner token stays valid because the physical owner did not
        change. The poison mark is cleared only after the zeroing succeeded, so
        a reset that fails leaves the slot refusing work.
        """

        self._require_open()
        parsed = self._require_slot(slot)
        self._require_owner(parsed, owner)
        if self._checking is not None and parsed in self._checking.slots:
            raise RuntimeError(f"slot {parsed} is part of a check that waits for its commit")
        self._zero_slot(parsed)
        self._poisoned.discard(parsed)
        self._admissions[parsed].position = 0
        self._ple_hash_states.pop(parsed, None)

    def _zero_slot(self, slot: int) -> None:
        attention_states = self._require_attention_states()
        held = self._slot_blocks[slot]
        blocks = [int(block) for block in self._block_host[slot, :held]]
        for state in (*attention_states, *self.index_states, *self.gdn_states):
            state.reset_slot(slot, blocks=blocks)
        if self.updates is not None:
            self.updates.forget(slot)
        if self.ple_state is not None:
            self.ple_state.reset_slot(slot, blocks=blocks)

    # -- c1 hand-off ------------------------------------------------------

    def import_prefilled(self, slot: int, owner: int, *, source: object) -> int:
        """Seed ``slot`` from a prefilled c1 runner and return its position.

        ``source`` is a live :class:`Qwen4ExpGGUFResidentModelRunner` whose
        request was prefilled by the committed c1 path. The import copies, for
        this slot only, the paged K/V blocks, the raw index keys, every GDN
        layer's recurrent/conv row, the PLE conv history, and the PLE n-gram
        history. Pooled index keys are *not* copied: the slot's pooled count is
        reset so the next selection re-pools from the copied raw keys, which is
        the same derivation the c1 owner performs.

        The slot must already be admitted (``owner``) and untouched, the source
        must be open with an identical model config, and every copied source
        buffer must be a distinct allocation from its destination. All checks
        run before the first write, so a rejected import leaves the slot exactly
        as admission left it.

        Not supported, by design: a source with a different paged block size, a
        source whose index count disagrees with its position, and a source with
        a pending index rollback. Each raises a concrete error instead of
        approximating the copy.
        """

        self._require_open()
        parsed = self._require_slot(slot)
        self._require_owner(parsed, owner)
        self._require_healthy(parsed)
        if self.position(parsed) != 0 or any(
            state.cursor_host[parsed] for state in self.index_states
        ):
            raise ValueError(
                f"slot {parsed} already holds request history; import requires a "
                "fresh slot"
            )
        if getattr(source, "closed", True):
            raise ValueError("import source runner is closed")
        source_config = getattr(source, "config", None)
        if source_config is None:
            raise ValueError("import source has no model config")
        self._require_matching_config(source_config)
        position = int(getattr(source, "position", -1))
        if position <= 0:
            raise ValueError(
                "import source has no prefilled position; prefill it before importing"
            )
        if position > self.max_positions:
            raise ValueError(
                f"import position {position} exceeds max_positions {self.max_positions}"
            )
        attention_states = self._require_attention_states()
        needed_blocks = (position + self.block_size - 1) // self.block_size
        if needed_blocks > self._slot_blocks[parsed]:
            raise ValueError(
                f"import position {position} needs {needed_blocks} paged blocks but "
                f"slot {parsed} holds {self._slot_blocks[parsed]}"
            )
        source_attention = tuple(getattr(source, "attention_states", ()))
        if len(source_attention) != len(attention_states):
            raise ValueError(
                f"import source has {len(source_attention)} QSA attention states, "
                f"expected {len(attention_states)}"
            )
        source_blocks: list[np.ndarray] = []
        for layer, state in enumerate(source_attention):
            if int(state.block_size) != self.block_size:
                raise ValueError(
                    f"import source QSA layer {layer} uses paged block size "
                    f"{int(state.block_size)}, this runner uses {self.block_size}; "
                    "a cross-block-size copy is not implemented"
                )
            blocks = np.asarray(state.block_host)
            if blocks.ndim == 2:
                if blocks.shape[0] != 1:
                    raise ValueError(
                        f"import source QSA layer {layer} holds {blocks.shape[0]} "
                        "requests; import needs a single-request source"
                    )
                blocks = blocks[0]
            if blocks.ndim != 1 or blocks.size < needed_blocks:
                raise ValueError(
                    f"import source QSA layer {layer} block table does not cover "
                    f"{needed_blocks} blocks"
                )
            source_blocks.append(blocks)
        source_index = tuple(getattr(source, "index_states", ()))
        if len(source_index) != len(self.index_states):
            raise ValueError(
                f"import source has {len(source_index)} QSA index states, "
                f"expected {len(self.index_states)}"
            )
        for layer, index_state in enumerate(source_index):
            if getattr(index_state, "pending_rollback", None) is not None:
                raise ValueError(
                    f"import source QSA layer {layer} has a pending index rollback"
                )
            if int(index_state.count) != position:
                raise ValueError(
                    f"import source QSA layer {layer} index count "
                    f"{int(index_state.count)} does not match position {position}"
                )
            if int(index_state.capacity) < position:
                raise ValueError(
                    f"import source QSA layer {layer} index capacity "
                    f"{int(index_state.capacity)} is below position {position}"
                )
        source_decode = getattr(source, "state", None)
        if source_decode is None:
            raise ValueError("import source has no decode state")
        if self.gdn_states:
            conv_bytes = int(self.gdn_states[0].conv_bytes_per_slot)
            matrix_bytes = int(self.gdn_states[0].recurrent_bytes_per_slot)
            if int(source_decode.gdn_conv.nbytes) != conv_bytes * len(self.gdn_states):
                raise ValueError(
                    "import source GDN conv bytes do not match this runner's "
                    "slot layout"
                )
            if (
                int(source_decode.gdn_matrix.nbytes)
                != matrix_bytes * len(self.gdn_states)
            ):
                raise ValueError(
                    "import source GDN recurrent bytes do not match this "
                    "runner's slot layout"
                )
        if self.ple_state is not None:
            if int(source_decode.ple_conv.nbytes) != int(
                self.ple_state.history_bytes_per_slot
            ):
                raise ValueError(
                    "import source PLE conv history bytes do not match this "
                    "runner's slot layout"
                )
            source_hashes = getattr(source, "ple_hash_states", None)
            if source_hashes is None:
                raise ValueError(
                    "import source does not expose its PLE n-gram history"
                )
            if 0 not in source_hashes:
                raise ValueError(
                    "import source has no PLE n-gram history for its request; "
                    "prefill it with the c1 runner before importing"
                )
        shares_storage = self.storage is not None
        if shares_storage and (source is not self.storage or any(
            not np.array_equal(blocks[:needed_blocks], self._block_host[parsed, :needed_blocks])
            for blocks in source_blocks
        )):
            raise ValueError("a slot that shares its cache imports only from the runner that owns it")
        for layer, state in enumerate(() if shares_storage else source_attention):
            _require_disjoint(
                state.key_cache,
                attention_states[layer].key_cache,
                name=f"QSA layer {layer} key cache",
            )
            _require_disjoint(
                state.value_cache,
                attention_states[layer].value_cache,
                name=f"QSA layer {layer} value cache",
            )
            _require_disjoint(
                source_index[layer].raw_keys,
                self.index_states[layer].raw_keys,
                name=f"QSA layer {layer} index keys",
            )
        for gdn_state in self.gdn_states:
            _require_disjoint(
                source_decode.gdn_conv,
                gdn_state.conv_state,
                name="GDN conv state",
            )
            _require_disjoint(
                source_decode.gdn_matrix,
                gdn_state.recurrent_state,
                name="GDN recurrent state",
            )
        if self.ple_state is not None:
            _require_disjoint(
                source_decode.ple_conv,
                self.ple_state.history,
                name="PLE conv history",
            )

        # The K/V and raw index keys are already in place when storage is shared.
        copy_plans = ((),) * len(self.index_states) if shares_storage else self._prefilled_copy_plans(
            parsed, position=position, needed_blocks=needed_blocks,
            source_attention=source_attention, source_blocks=source_blocks,
            source_index=source_index,
        )
        # Copy phase. The slot is admitted and zeroed, so every write below is
        # the slot's first state. A failure part-way through leaves the slot
        # holding a mix of copied and zeroed state, so it is poisoned rather
        # than left usable.
        try:
            self._copy_prefilled_state(
                parsed,
                position=position,
                copy_plans=copy_plans,
                source_decode=source_decode,
                ple_hash_state=(
                    source.ple_hash_states[0] if self.ple_state is not None else None
                ),
            )
        except BaseException:
            self._poisoned.add(parsed)
            raise
        self._admissions[parsed].position = position
        if getattr(source, "prompt_rope", None) is not None:  # It has read images.
            self._admissions[parsed].rope_shift = source.rope_shift
            for index in self.index_states:
                index.place_blocks(parsed, source.block_places(index.complete_blocks, index.compression_ratio))
        return position

    def _prefilled_copy_plans(
        self, slot: int, *, position: int, needed_blocks: int,
        source_attention: Sequence[object], source_blocks: Sequence[np.ndarray],
        source_index: Sequence[object],
    ) -> tuple[tuple[tuple[int, int, int], ...], ...]:
        """Validate all copy mappings before entering the mutating phase."""

        attention_states = self._require_attention_states()
        attention = attention_states[0]
        row_bytes = attention.token_bytes
        slot_blocks = self._block_host[slot]
        copy_plans = []
        for layer, state in enumerate(source_attention):
            destination_attention = attention_states[layer]
            index_state = self.index_states[layer]
            index_row_bytes = index_state.index_dim * DType.FP32.itemsize
            buffers = (
                (state.key_cache, destination_attention.key_cache, row_bytes),
                (state.value_cache, destination_attention.value_cache, row_bytes),
                (source_index[layer].raw_keys, index_state.raw_keys, index_row_bytes),
            )
            for logical in range(needed_blocks):
                rows = min(self.block_size, position - logical * self.block_size)
                for source, destination, width in buffers:
                    for buffer, block in (
                        (source, source_blocks[layer][logical]),
                        (destination, slot_blocks[logical]),
                    ):
                        end = (operator.index(block) * self.block_size + rows) * width
                        if block < 0 or end > buffer.nbytes:
                            raise ValueError("import block prefix is outside its owned buffer")
            copy_plans.append(_block_table_copy_plan(
                source_blocks=source_blocks[layer][:needed_blocks],
                destination_blocks=slot_blocks[:needed_blocks],
                position=position, block_size=self.block_size,
                operands=tuple((source.ptr, destination.ptr, width)
                               for source, destination, width in buffers),
            ))
        return tuple(copy_plans)

    def _copy_prefilled_state(
        self, slot: int, *, position: int,
        copy_plans: Sequence[Sequence[tuple[int, int, int]]],
        source_decode: object, ple_hash_state: PLEHashState | None,
    ) -> None:
        """Execute validated prefix copies and copy request-private GDN/PLE state."""

        for index_state, copies in zip(self.index_states, copy_plans, strict=True):
            for destination, source, nbytes in copies:
                self.runtime.memcpy(
                    destination, source, nbytes, HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            # Pooled keys are re-derived by the next selection, not copied.
            index_state.cursor_host[slot] = position
            index_state.pooled_count_host[slot] = 0
        if self.gdn_states:
            self.updates.forget(slot)
            layers = len(self.gdn_states)
            conv_bytes = int(self.gdn_states[0].conv_bytes_per_slot)
            matrix_bytes = int(self.gdn_states[0].recurrent_bytes_per_slot)
            source_conv_stride = int(source_decode.gdn_conv.nbytes) // layers
            source_matrix_stride = int(source_decode.gdn_matrix.nbytes) // layers
            for layer, gdn_state in enumerate(self.gdn_states):
                self.runtime.memcpy(
                    gdn_state.conv_slot_ptr(slot),
                    source_decode.gdn_conv.ptr + layer * source_conv_stride,
                    conv_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                self.runtime.memcpy(
                    gdn_state.recurrent_slot_ptr(slot),
                    source_decode.gdn_matrix.ptr + layer * source_matrix_stride,
                    matrix_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
        if self.ple_state is not None:
            self.runtime.memcpy(
                self.ple_state.history_slot_ptr(slot),
                source_decode.ple_conv.ptr,
                int(self.ple_state.history_bytes_per_slot),
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            if ple_hash_state is None:
                raise RuntimeError(
                    "a PLE layer needs the source request's n-gram history"
                )
            self._ple_hash_states[slot] = _copy_ple_hash_state(ple_hash_state)

    # -- decode step ------------------------------------------------------

    def _q4_tile_policy(self) -> tuple[int | None, int | None]:
        """The compact F16 Q4_K gate/up tile pair a captured segment bakes in.

        The pair is request-local runner state and the owner resolves it at
        capture time, so a segment built under one pair must not replay under
        another. ``None`` is the unbound heuristic and is part of the identity.
        """

        return (self.q4_tile_m, self.q4_tile_n)

    def _q4_dp4a_policy(self, rows: int) -> tuple[bool | None, tuple[int, ...]]:
        """The Q4 DP4A decode decision a captured c1 segment depends on.

        DP4A only selects at ``rows == 1``. At wider rows the decision is inert,
        so the key carries a stable sentinel. Bound and unbound pairs resolve
        without touching the environment; absent enablement keeps DP4A off.
        """

        if int(rows) != 1:
            return (None, ())
        enabled, layers = _resolve_q4_dp4a_decode(
            getattr(self, "q4_dp4a_decode_enabled", None),
            getattr(self, "q4_dp4a_decode_layers", None),
        )
        return (bool(enabled), tuple(sorted(layers)))

    def _production_moe_policy(self, rows: int) -> bool:
        """The production MoE gate a captured segment depends on.

        The selector only activates at ``rows >= 16``. A c1 or narrower segment
        therefore carries a stable false and never reads the ambient key; an
        active batch width resolves the owner (or its direct fallback) so a
        segment built under one decision cannot replay under another.
        """

        if int(rows) < 16:
            return False
        return _resolve_production_moe_prefill_enabled(
            getattr(self, "production_moe_prefill_enabled", None)
        )

    def _q8_tile_policy(self) -> tuple[tuple[int, int] | None]:
        """The Q8_0 dense tile pair a captured layer segment bakes in.

        A step at ``rows>1`` can launch the Q8_0 dense WMMA prefill inside the
        captured segment, and that launch resolves this pair. ``None`` is the
        unbound heuristic and is part of the identity.
        """

        return (self.q8_wmma_tiles,)

    def _expert_down_policy(self) -> tuple[object, ...]:
        """The expert-down decisions a captured layer segment depends on.

        The MoE runs eager inside the layer's captured ``post_mixer`` segment,
        so the expert-path selectors resolve at capture time and their launches
        are baked into the graph. Every capture key therefore carries these
        plan-published decisions, including Q5_K gate/up row4: a runner whose
        selection changes captures a new segment instead of replaying one built
        under the old
        selection. ``q51_exact_grouped_down`` is the exact grouped Q5_1 down
        chain's own gate, and every Q5_1 ladder rung sits inside the chain it
        gates; ``q51_wmma_down`` admits the F16 WMMA down owner below that
        chain, and a decode row cannot reach the production admission that also
        selects it; ``q51_out8`` is that chain's non-expertgrid fallback rung, so a
        captured segment built on the out8 owner must not replay under the
        output1 base. ``q4_exact_grouped_gate`` and ``q4_exact_grouped_all`` are
        the Q4_K gate/up chain's own gate and its `_ALL` joint term, and
        ``q4_out4`` is that chain's non-expertgrid fallback rung; all three
        select launches inside the segment. ``router_producer_variant`` selects
        the router-logit kernel itself, which the segment also bakes in.
        ``q8_down_variant`` names the grouped Q8_0 expert-down owner: the
        guarded block-scale leaf takes the sparse risk-buffer launch ABI, so a
        segment built on it must not replay under the WMMA parent.
        """

        return (
            bool(self.q51_down_m1),
            bool(getattr(self, "q51_pair_prefill", False)),
            bool(self.q51_fold128_prefill),
            bool(self.q51_fold_pair_prefill),
            bool(self.q51_exact_grouped_down),
            bool(self.q51_wmma_down),
            bool(getattr(self, "routed_f16_enabled", False)),
            bool(self.q51_out8),
            bool(self.q4_exact_grouped_gate),
            bool(self.q4_exact_grouped_all),
            bool(self.q4_out4),
            resolve_expert_grid_policy(getattr(self, 'expert_grid_policy', None)),
            bool(getattr(self, "q4_bundle_prefill", False)),
            bool(getattr(self, "iq_grouped_prefill_enabled", False)),
            bool(getattr(self, "q4_pair_prefill", False)),
            bool(self.forkb_grouped_down),
            bool(self.q8_down_row4_prefill),
            bool(self.q8_down_bundle_prefill),
            bool(self.q5k_row4_prefill),
            getattr(self, "moe_decode_warp", frozenset()),
            self.selected_down_decode_pack8,
            # A named producer, not a rung: it selects the router-logit kernel
            # the captured segment bakes in, so the key carries the name itself
            # rather than a boolean collapse of it.
            getattr(self, "router_producer_variant", None),
            # A named owner, like the router producer: the guarded leaf is a
            # different launch inside the segment, so the key carries the name.
            getattr(self, "q8_down_variant", None),
            resolve_q8_selected_down(self),
            resolve_q4_iu8_prefill(self),
            resolve_q4_iu8_layers(self),
            resolve_q4_iu8_planes(self),
            resolve_q4_iu8_risk_mult(self),
            resolve_q4_iu8_exact(self),
            resolve_q51_iu8_exact(self),
            resolve_q5k_iu8_exact(self),
            resolve_q5k_iu8_risk_mult(self),
            resolve_q51_iu8_risk_mult(self),
            # The kernels of a small block. The output head bakes the second one in too.
            bool(getattr(self, 'loom_q8_enabled', False)),
            bool(getattr(self, 'verify_gr_decode_rows', False)),
        )

    def step(
        self,
        token_ids: Sequence[int],
        *,
        slots: Sequence[int] | None = None,
        owners: Sequence[int] | None = None,
        capture_logits: bool | Sequence[float] = True,
        require_logits: bool = False,
    ) -> Qwen4ExpBatchDecodeResult:
        """Advance every row by one token and return its logits.

        ``slots`` is the row-to-slot mapping: row ``r`` advances slot
        ``slots[r]``, in any order, and the returned result keeps that order.
        It defaults to every admitted slot in ascending slot order, and that
        default is the only form that does not need ``owners``.

        Naming slots explicitly requires ``owners``: the owner token each slot's
        admission returned. A token that no longer matches means the request
        that held the slot was released and another one was admitted into the
        same physical slot, so the call is refused instead of advancing a
        stranger's state.

        Token ids and slot indices must be integers (``operator.index``), so a
        float or a bool is rejected instead of being truncated. The whole row
        set, including every QSA owner's row plan, is validated before the first
        device write; a rejected call leaves every slot healthy. A call that
        fails *after* it started mutating poisons its rows (see
        :attr:`poisoned_slots`).

        ``capture_logits=False`` skips the ``[rows, vocab]`` readback and
        returns only greedy ids from the committed row-wise argmax kernel. The
        temperatures of the rows' draws instead of ``True`` leave the logits on
        the device and return a ``RowScores`` for each row.
        ``require_logits=True`` keeps the full logits in the device buffer
        without reading them back, for a caller that samples them on device.
        """

        self._require_open()
        tokens = _token_ids(token_ids)
        plan = self._plan_step(tokens, slots, owners)
        self._screened = self._screens(plan.rows, capture_logits or require_logits)
        self._last_step_rows = 0
        result = self._run(plan, tokens, lambda: self._finish_step(plan, capture_logits))
        self._last_step_rows = plan.rows
        return result

    def _screens(self, rows: int, capture_logits: bool | Sequence[float]) -> bool:
        return self.screened_head and self._screen is not None and not capture_logits and rows <= self._screen.rows

    def _run(self, plan: _StepPlan, tokens: np.ndarray, finish: Callable[[], Any]) -> Any:
        """Execute the validated rows of a step or of a check, then ``finish``."""

        # Any step or check may overwrite the device logits; sampling from the
        # previous pass is only valid after the replacing pass succeeds.
        self._last_step_rows = 0
        self._check_logits_pending = False
        if self._scores is not None:
            self._scores.before_overwriting()

        if (
            self.selection is None
            or self.gdn_scratch is None
            or self.qsa_scratch is None
            or self.head_scratch is None
            or (self._ple_layers and self.ple_scratch is None)
        ):
            raise RuntimeError("Qwen4Exp batch runner has no live decode scratch")
        token_weight = self.resident.weight("root.token_embedding")
        embedding_kernel = resolve_qwen4_embedding_kernel(self.backend, token_weight, resolve_kernel=resolve)
        owner_plans = self._plan_owners(plan)
        kernels = self._block_kernels(plan.rows)
        # Everything above is host-side validation and lookup, and perhaps an allocation. From here on the
        # slots' device state changes, so a failure poisons the rows: a retry
        # would append and advance on top of a half-applied step.
        try:
            wide = bool(getattr(self, "verify_gr_decode_rows", False))
            with _qwen4_exp_q8_tile_scope(self), batch_rowtile_session(plan.rows, wide=wide):
                with kernels:
                    self._execute_step(
                        plan,
                        tokens,
                        owner_plans=owner_plans,
                        embedding_kernel=embedding_kernel,
                        token_weight=token_weight,
                    )
                    return finish()
        except BaseException:
            self._poisoned.update(plan.slots)
            raise

    def _block_kernels(self, rows: int) -> Any:
        """The kernels for a pass of so many rows: those of a small block, or of a prompt piece if the plan has them."""

        if rows <= SMALL_BLOCK_ROWS[-1] or not resolve_q8_dense_wide_policy(self).enabled:
            return small_block_kernels(self, rows)
        if self._wide_workspace is None:
            self._wide_workspace = malloc(wide_block_nbytes(self.config, self.row_capacity), runtime=self.runtime)
        return wide_block_kernels(self, rows, self._wide_workspace)

    def _plan_owners(self, plan: _StepPlan) -> _StepOwners:
        """Validate every QSA owner's row set without touching a device buffer.

        The attention and index owners read the packed per-step metadata, so
        their rows are validated before that buffer's single upload: a rejected
        row set cannot leave uploaded metadata behind for a step that never ran.
        """

        attention_states = self._require_attention_states()
        self._require_step_metadata()
        index_states = self.index_states
        if len(index_states) != len(attention_states):
            raise RuntimeError(
                f"{len(attention_states)} attention owners do not match "
                f"{len(index_states)} index owners"
            )
        chains = {"chains": True} if plan.requests else {}
        if plan.rows == 1 and not chains and self._can_refresh_single(plan):
            return _StepOwners((), (), reuse_single=True)
        return _StepOwners(
            attention=tuple(
                state.validate_rows(plan.slots, plan.positions, **chains)
                for state in attention_states
            ),
            index=tuple(state.validate_rows(plan.slots, **chains) for state in index_states),
        )

    def _can_refresh_single(self, plan: _StepPlan) -> bool:
        """Reuse only live, unchanged page bindings. Reset clears active rows."""
        slot = plan.slots[0]
        position = int(plan.positions[0])
        metadata = self._require_step_metadata()
        for layer, (att, idx) in enumerate(zip(self.attention_states, self.index_states, strict=True)):
            if not isinstance(att, Qwen4ExpBatchAttentionState) or not isinstance(idx, Qwen4ExpBatchQsaIndexState):
                return False
            att._require_open()
            idx._require_open()
            active = att.active
            index = idx.active
            views = metadata.views(layer)
            if (active is None or index is None or idx.attention is not att
                    or active.slot_ids != plan.slots or index.slot_ids != plan.slots
                    or active.max_context_len != position or position >= att.max_positions
                    or int(idx.cursor_host[slot]) != position
                    or active.position.ptr != views.position.ptr
                    or active.context.ptr != views.context.ptr
                    or active.block_table.ptr != att.block_table.ptr
                    or not np.array_equal(att.block_host[slot], att.block_table_host[0])):
                return False
        # These vectors carry slot IDs only. A width change, reset or failed
        # upload invalidates the active mapping and requires normal prepare().
        for owner in (*self.gdn_states, self.ple_state):
            if owner is None:
                continue
            owner._require_open()
            mapping = owner.active
            if (mapping is None or mapping.slot_ids != plan.slots
                    or mapping.indices.ptr != owner.indices.ptr
                    or owner.indices_host[0] != slot or mapping.indices_host[0] != slot):
                return False
        return True

    def _refresh_single(self, position: int, metadata: Qwen4ExpBatchStepMetadata) -> None:
        """Refresh host cursors after upload, keeping the row's fixed device spans."""
        for layer, (att, idx) in enumerate(zip(self.attention_states, self.index_states, strict=True)):
            att.position_host[0] = position
            att.context_host[0] = position + 1
            att.active = replace(att.active, max_context_len=position + 1)
            # Sparse selection may have rebound the query pointer to the append
            # position. Restore the pre-append view, just as publish() does.
            idx.publish_single(position, metadata.views(layer))

    def _require_step_metadata(self) -> Qwen4ExpBatchStepMetadata:
        metadata = self.step_metadata
        if metadata is None:
            raise RuntimeError(
                "Qwen4Exp batch runner has no packed step metadata buffer"
            )
        if metadata.layers != len(self.attention_states):
            raise RuntimeError(
                f"the packed step metadata holds {metadata.layers} layers for "
                f"{len(self.attention_states)} attention owners"
            )
        if metadata.state_slots != self.row_capacity:
            raise RuntimeError(
                f"the packed step metadata holds {metadata.state_slots} slots for "
                f"a {self.row_capacity}-row runner"
            )
        return metadata

    def _execute_step(
        self,
        plan: _StepPlan,
        tokens: np.ndarray,
        *,
        owner_plans: _StepOwners,
        embedding_kernel: object,
        token_weight: object,
    ) -> None:
        """Run one validated step. Callers must poison ``plan.slots`` on failure.

        Every owner's row set arrives already validated in ``owner_plans``. This
        method stages all of them into the packed metadata buffer, publishes it
        with one copy, and only then admits the rows on the owners, so no owner
        publishes a row set whose siblings were rejected.
        """

        cfg = self.config
        attention_states = self._require_attention_states()
        step_metadata = self._require_step_metadata()
        rows = plan.rows
        position_host = np.ascontiguousarray(plan.positions)
        ple_upload = None
        if self._ple_layers:
            ple_rows, ple_states = ple_hash_rows(
                tokens.tolist(),
                positions=position_host.tolist(),
                sequence_ids=[int(slot) for slot in plan.slots],
                states=self._ple_hash_states,
                eos_token_id=cfg.ple_eos_token_id,
                layer_multipliers=cfg.ple_layer_multipliers,
                head_offsets=cfg.ple_head_offsets,
                head_vocab_sizes=cfg.ple_head_vocab_sizes,
                heads_per_ngram=cfg.ple_heads_per_ngram,
                ngram_size=cfg.ple_ngram_size,
            )
            ple_upload = stage_qwen4_exp_ple_rows(
                self.resident.ple_staging, ple_rows, hidden=cfg.hidden_size
            )
        if owner_plans.reuse_single:
            step_metadata.stage_single(int(position_host[0]))
        for layer, attention_plan in enumerate(owner_plans.attention):
            index_plan = owner_plans.index[layer]
            step_metadata.stage(
                layer,
                positions=attention_plan.positions,
                contexts=attention_plan.contexts,
                index_positions=index_plan.positions,
            )
        # A request's rows follow each other, and those with one row come first.
        words: dict[int, int] = {}
        if self.updates is not None:
            words = self.updates.plan(
                [(request.slot, len(request.tokens)) for request in plan.requests] or [(slot, 1) for slot in plan.slots])
            step_metadata.update_words_host[:rows] = [words[slot] for slot in plan.slots]
        step_metadata.row_slots_host[:rows] = plan.slots
        step_metadata.rope_rows_host[:rows] = position_host + np.fromiter(
            (self._admissions[int(slot)].rope_shift for slot in plan.slots), dtype=np.int64, count=rows)
        # Publish token IDs, PLE and QSA metadata together before any launch.
        step_metadata.upload(tokens, ple_upload)
        if self._ple_layers and not plan.requests:
            self._ple_hash_states = ple_states
        embedding_kernel(
            self.token_ids.ptr,
            token_weight.allocation("raw").tensor.ptr,
            self.embedding.ptr,
            rows,
            cfg.hidden_size,
            cfg.vocab_size,
            runtime=self.runtime,
        )
        qwen4_exp_repeat_bf16_branches(
            self.embedding.ptr,
            self.residual.ptr,
            cfg.residual_branch_count,
            cfg.hidden_size,
            rows=rows,
            runtime=self.runtime,
        )
        if owner_plans.reuse_single:
            self._refresh_single(int(position_host[0]), step_metadata)
        for layer, attention_plan in enumerate(owner_plans.attention):
            attention_states[layer].publish(
                attention_plan, packed=step_metadata.views(layer)
            )
        for layer, index_plan in enumerate(owner_plans.index):
            self.index_states[layer].publish(
                index_plan, packed=step_metadata.views(layer)
            )
        if plan.requests:
            self._check.begin(plan.requests, words)
        elif not owner_plans.reuse_single:
            for gdn_state in self.gdn_states:
                gdn_state.prepare(plan.slots)
            if self.ple_state is not None:
                self.ple_state.prepare(plan.slots)
        replay = getattr(self, '_step_replay', None)
        mode = None
        if (replay is not None and replay.ordered and owner_plans.reuse_single
                and self._graphs is not None and self._graphs.enabled):
            from hipengine.runtime.qwen4_exp_step_replay import capture_mode, capture_span
            position, slot = int(position_host[0]), plan.slots[0]
            mode = capture_mode(self.index_states, position, slot)
            if mode is not None:
                policy = self._replay_policy(rows)
                # The selection for any rows finds the slot in a table. Otherwise the recording is for this slot.
                tabled = mode and all(index.selects_any_rows for index in self.index_states)
                if mode and not tabled:
                    policy += (slot,)
                # Pool capacity is page-rounded and can overstate the request budget.
                remaining = capture_span(position, self._admissions[slot].requested_end, mode,
                                         self.index_states[0].dense_equivalent_limit)
                if not replay.can_run(mode, policy, remaining):
                    mode = None
        if mode is None:
            key = None if replay is None else self._rows_replay_key(plan)
            if key is not None and replay.often(key):
                self._replay_rows(plan, key, replay)
            else:
                # A check has another width nearly every time, and to capture its graphs takes longer than several checks.
                checking = bool(plan.requests)
                self._execute_layers(rows, 0, None if checking else self._segments, checking=checking)
        else:
            def execute(stream: int) -> int:
                if tabled:
                    self.selection.scored_blocks = self.index_states[0].complete_blocks
                    self.selection.row_slots_ptr = step_metadata.row_slots.ptr
                try:
                    return self._execute_layers(rows, stream, None, chain_residuals=True)
                finally:
                    self.selection.scored_blocks = 0

            replay.run(self.index_states, position, mode, policy, execute, slot=slot)
        if self.updates is not None and not plan.requests:
            for slot in plan.slots:
                self.updates.keep(slot, 1)

    def _replay_policy(self, rows: int) -> tuple:
        return (self._expert_down_policy(), self._q4_tile_policy(), self._q8_tile_policy(),
                self._q4_dp4a_policy(rows), self._production_moe_policy(rows),
                self.router_producer_variant, self.selection.split_sparse, self._screened)

    def _rows_replay_key(self, plan: _StepPlan) -> tuple | None:
        """What the launches of this step depend on, or None if it cannot be recorded.

        Slots and positions only come from tables. With every request in the range of dense attention there is no
        selection. Otherwise all rows go through it, and each scores its own context.
        """

        if (self._graphs is None or not self._graphs.enabled or self.kv_storage != "bf16"
                or (plan.rows == 1 and not plan.requests and self._step_replay.ordered)
                or (plan.requests and not self._records_checks)):
            return None
        longest, scored = int(plan.positions.max()), 0
        if longest >= min((index.dense_equivalent_limit for index in self.index_states), default=1 << 62):
            if not self._selects_any_rows():
                return None
            scored = self.index_states[0].complete_blocks
        return (plan.rows, self._check.shape if plan.requests else None, frozenset(self._taps),
                self._replay_policy(plan.rows), scored)

    @property
    def _records_checks(self) -> bool:
        """Whether a recorded check is faster. Each of its shapes costs 25 to 90 ms to record.

        The layers of Flash-Next, the geometry without the ordered attention, are three times those of Qwen4-35B. The
        GPU is then busy for longer than the launches take, and a check takes the same time with and without a recording.
        """

        return self._step_replay is not None and self._step_replay.ordered

    def _selects_any_rows(self) -> bool:
        """Whether a pass with long contexts can run without the host: selection and attention for any rows."""

        selection = self.selection
        return (selection is not None and selection.split_sparse and selection.split_workspace is not None
                and all(index.selects_any_rows for index in self.index_states))

    def _replay_rows(self, plan: _StepPlan, key: tuple, replay: Any) -> None:
        """Run a step of several rows, or a check, from its recording. The layers up to the PLE stage run as usual."""

        rows, checking, scored, selection = plan.rows, bool(plan.requests), key[-1], self.selection
        if scored:
            for binding in self.qsa_bindings.values():
                self.index_states[binding.qsa_state_index].pool_backlog(
                    dict.fromkeys(plan.slots), key_norm_weight_ptr=binding.mixer.index_k_norm_weight_ptr,
                    rotary_dim=self.config.rope_dimension_count, theta=self.config.rope_freq_base)
        else:
            _stage_selection(
                selection, rows=rows, contexts=self.attention_states[0].context_host, sparse_rows=(),
                sparse_counts=None, sparse_positions=None, runtime=self.runtime)
        first = max(self._ple_layers, default=0)
        before = [(index.cursor_host.copy(), index.pooled_count_host.copy()) for index in self.index_states]
        start = self._execute_layers(rows, 0, self._segments, checking=checking, stop=first)
        if first in self._ple_layers:
            start = self._run_ple_stage(first, start, rows, 0, self._check if checking else None)
        taps, width = self._taps, int(self.config.hidden_size) * DType.FP32.itemsize
        places = {layer: self._check.tap_rows(layer, width) for layer in taps}

        def keep(place: int, ptr: int, count: int, stream: int) -> None:
            # A recording holds kernels only. This one copies the bits.
            bf16_copy_strided_rows(ptr, place, count, width // 2, width // 2, 0, stream=stream, runtime=self.runtime)

        def execute(stream: int) -> int:
            self._taps = {layer: partial(keep, place) for layer, place in places.items()}
            selection.scored_blocks, selection.row_slots_ptr = scored, self.step_metadata.row_slots.ptr
            try:
                return self._execute_layers(
                    rows, stream, None, chain_residuals=True, checking=checking, first=first, start=start)
            finally:
                self._taps, selection.scored_blocks = taps, 0

        try:
            output, recorded = replay.run_rows(key, execute, single=rows == 1)
        except CannotRecord:
            for index, (cursors, pooled) in zip(self.index_states, before, strict=True):
                index.cursor_host[:], index.pooled_count_host[:] = cursors, pooled
            self._execute_layers(rows, 0, self._segments, checking=checking, first=first, start=start)
            return
        if not recorded:
            for index in self.index_states:
                for slot in plan.slots:
                    index.cursor_host[slot] += 1
                if scored:
                    index.note_pooled(plan.slots)
        self._last_residual = DeviceBuffer(output, rows * self.config.residual_width * DType.BF16.itemsize)
        for layer, callback in taps.items():
            callback(places[layer], rows, 0)

    def _run_ple_stage(self, layer: int, residual_ptr: int, rows: int, stream: int, check: object | None) -> int:
        cfg, prefix = self.config, f"layers.{layer}."
        raw = lambda name: self.resident.weight(prefix + name).allocation("raw").tensor.ptr
        return run_qwen4_exp_batch_ple_stage(
            residual_ptr,
            self.ple_embedding.ptr,
            {name: self.resident.weight(prefix + name) for name in ("ple_key", "ple_value")},
            state=self.ple_state,
            scratch=self.ple_scratch,
            norm_key_ptr=raw("ple_norm_key"),
            norm_query_ptr=raw("ple_norm_query"),
            norm_conv_ptr=raw("ple_norm_conv"),
            conv_weight_ptr=raw("ple_conv1d"),
            rows=rows,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            conv_kernel=cfg.ple_conv_kernel,
            dilation=cfg.ple_ngram_size,
            stream=stream,
            runtime=self.runtime,
            check=check,
        ).ptr

    def _execute_layers(self, rows: int, stream: int, segments: MoeGraphCache | None,
                        *, chain_residuals: bool = False, checking: bool = False,
                        first: int = 0, stop: int | None = None, start: int | None = None) -> int:
        """Run the layers from ``first`` to before ``stop``, or to the logits. Returns the last residual.

        ``start`` is the residual to begin with, after the PLE stage if layer ``first`` has one.
        """

        cfg = self.config
        check = self._check if checking else None
        taps = self._taps if checking else {}
        attention_states = self._require_attention_states()
        selection = self.selection
        gdn_scratch = self.gdn_scratch
        qsa_scratch = self.qsa_scratch
        head_scratch = self.head_scratch
        residual_ptr = self.residual.ptr if start is None else start
        update_words = self._require_step_metadata().update_words.ptr
        # Only whole-stack capture guarantees the next read runs before any
        # scratch reuse. A PLE stage needs the previous output materialized.
        deferred = []
        for layer, kind in list(enumerate(cfg.layer_types))[first:stop]:
            pending = deferred.pop() if deferred else None
            defer = deferred if chain_residuals and layer + 1 not in self._ple_layers else None
            if layer in self._ple_layers and (start is None or layer > first):
                residual_ptr = self._run_ple_stage(layer, residual_ptr, rows, stream, check)
            if kind == "gdn":
                gdn_binding = self.gdn_bindings[layer]
                residual_ptr = run_qwen4_exp_batch_gdn_layer(
                    residual_ptr,
                    gdn_binding,
                    pending_write=pending, defer_write=defer,
                    mixed_tap=taps.get(layer),
                    check=None if check is None else partial(
                        check.run_recurrence, gdn_binding.gdn_state_index, words_ptr=update_words),
                    updates=(self.updates, self.updates.ring_ptr(gdn_binding.gdn_state_index), update_words),
                    expert_grid_policy=self.expert_grid_policy,
                    moe_decode_warp=self.moe_decode_warp,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    routed_f16_enabled=self.routed_f16_enabled,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    q4_dp4a_decode_enabled=self.q4_dp4a_decode_enabled,
                    q4_dp4a_decode_layers=self.q4_dp4a_decode_layers,
                    production_moe_prefill_enabled=(
                        self.production_moe_prefill_enabled),
                    state=self.gdn_states[gdn_binding.gdn_state_index],
                    scratch=gdn_scratch,
                    rows=rows,
                    branches=cfg.residual_branch_count,
                    hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    num_k_heads=cfg.gdn_group_count,
                    num_v_heads=cfg.gdn_time_step_rank,
                    head_dim=cfg.gdn_state_size,
                    conv_kernel=cfg.gdn_conv_kernel,
                    q51_pair_prefill=self.q51_pair_prefill,
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    stream=stream,
                    runtime=self.runtime,
                    graph_cache=segments,
                    graph_key=(layer, rows) + self._expert_down_policy()
                    + self._q4_tile_policy() + self._q8_tile_policy()
                    + (self._q4_dp4a_policy(rows),)
                    + (self._production_moe_policy(rows),),
                    router_producer_variant=self.router_producer_variant,
                    q51_down_m1=self.q51_down_m1,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_exact_grouped_down=self.q51_exact_grouped_down,
                    q51_wmma_down=self.q51_wmma_down,
                    q51_out8=self.q51_out8,
                    q4_exact_grouped_gate=self.q4_exact_grouped_gate,
                    q4_exact_grouped_all=self.q4_exact_grouped_all,
                    q4_out4=self.q4_out4,
                    q4_tile_m=self.q4_tile_m,
                    q4_tile_n=self.q4_tile_n,
                    forkb_grouped_down=self.forkb_grouped_down,
                    q8_down_row4_prefill=self.q8_down_row4_prefill,
                    q8_down_bundle_prefill=self.q8_down_bundle_prefill,
                    q8_down_variant=self.q8_down_variant,
                    q8_selected_down_enabled=self.q8_selected_down_enabled,
                    q4_iu8_prefill_enabled=self.q4_iu8_prefill_enabled,
                    q4_iu8_layers=self.q4_iu8_layers,
                    q4_iu8_exact_enabled=self.q4_iu8_exact_enabled,
                    q4_iu8_planes=self.q4_iu8_planes,
                    q4_iu8_risk_mult=self.q4_iu8_risk_mult,
                    q5k_iu8_risk_mult=self.q5k_iu8_risk_mult,
                    q51_iu8_risk_mult=self.q51_iu8_risk_mult,
                    q51_iu8_exact_enabled=self.q51_iu8_exact_enabled,
                    q5k_iu8_exact_enabled=self.q5k_iu8_exact_enabled,
                ).ptr
            else:
                qsa_binding = self.qsa_bindings[layer]
                residual_ptr = run_qwen4_exp_batch_qsa_layer(
                    residual_ptr,
                    qsa_binding,
                    pending_write=pending, defer_write=defer,
                    mixed_tap=taps.get(layer),
                    expert_grid_policy=self.expert_grid_policy,
                    moe_decode_warp=self.moe_decode_warp,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    routed_f16_enabled=self.routed_f16_enabled,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    q4_dp4a_decode_enabled=self.q4_dp4a_decode_enabled,
                    q4_dp4a_decode_layers=self.q4_dp4a_decode_layers,
                    production_moe_prefill_enabled=(
                        self.production_moe_prefill_enabled),
                    attention_state=attention_states[qsa_binding.qsa_state_index],
                    index_state=self.index_states[qsa_binding.qsa_state_index],
                    selection=selection,
                    scratch=qsa_scratch,
                    rows=rows,
                    branches=cfg.residual_branch_count,
                    hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    query_heads=cfg.attention_head_count,
                    kv_heads=cfg.attention_kv_head_count,
                    head_dim=cfg.attention_key_length,
                    rotary_dim=cfg.rope_dimension_count,
                    theta=cfg.rope_freq_base,
                    index_heads=cfg.indexer_head_count,
                    index_dim=cfg.indexer_key_length,
                    index_rotary_dim=cfg.rope_dimension_count,
                    q51_pair_prefill=self.q51_pair_prefill,
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    stream=stream,
                    runtime=self.runtime,
                    graph_cache=segments,
                    graph_key=(layer, rows) + self._expert_down_policy()
                    + self._q4_tile_policy() + self._q8_tile_policy()
                    + (self._q4_dp4a_policy(rows),)
                    + (self._production_moe_policy(rows),),
                    router_producer_variant=self.router_producer_variant,
                    q51_down_m1=self.q51_down_m1,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_exact_grouped_down=self.q51_exact_grouped_down,
                    q51_wmma_down=self.q51_wmma_down,
                    q51_out8=self.q51_out8,
                    q4_exact_grouped_gate=self.q4_exact_grouped_gate,
                    q4_exact_grouped_all=self.q4_exact_grouped_all,
                    q4_out4=self.q4_out4,
                    q4_tile_m=self.q4_tile_m,
                    q4_tile_n=self.q4_tile_n,
                    forkb_grouped_down=self.forkb_grouped_down,
                    q8_down_row4_prefill=self.q8_down_row4_prefill,
                    q8_down_bundle_prefill=self.q8_down_bundle_prefill,
                    q8_down_variant=self.q8_down_variant,
                    q8_selected_down_enabled=self.q8_selected_down_enabled,
                    q4_iu8_prefill_enabled=self.q4_iu8_prefill_enabled,
                    q4_iu8_layers=self.q4_iu8_layers,
                    q4_iu8_exact_enabled=self.q4_iu8_exact_enabled,
                    q4_iu8_planes=self.q4_iu8_planes,
                    q4_iu8_risk_mult=self.q4_iu8_risk_mult,
                    q5k_iu8_risk_mult=self.q5k_iu8_risk_mult,
                    q51_iu8_risk_mult=self.q51_iu8_risk_mult,
                    q51_iu8_exact_enabled=self.q51_iu8_exact_enabled,
                    q5k_iu8_exact_enabled=self.q5k_iu8_exact_enabled,
                ).ptr
        if stop is not None:
            return residual_ptr
        head_norm_ptr = self.resident.weight(
            "root.head_hc_norm"
        ).allocation("raw").tensor.ptr
        head_down = self.resident.weight("root.head_hc_down")
        head_up = self.resident.weight("root.head_hc_up")
        lm_head = self.resident.weight("root.lm_head")
        screened = self._screened

        def head_unit(segment_stream: int) -> None:
            """Final GR read plus the tied lm_head projection, as one unit."""

            head_read = run_qwen4_exp_gr_read(
                residual_ptr,
                head_norm_ptr,
                head_down,
                head_up,
                None,
                head_scratch,
                pending_write=deferred.pop() if deferred else None,
                rows=rows,
                branches=cfg.residual_branch_count,
                hidden=cfg.hidden_size,
                low_rank=cfg.residual_low_rank,
                stream=segment_stream,
                runtime=self.runtime,
            )
            if screened:
                self._screen.launch(head_read.mixed.ptr, rows, stream=segment_stream)
                return
            launch_qwen4_exp_lm_head(
                lm_head, head_read.mixed.ptr, self.logits.ptr, rows,
                cfg.hidden_size, cfg.vocab_size, stream=segment_stream, runtime=self.runtime,
            )

        # The head is stateless: it reads the final residual, writes its own
        # session-resident scratch and ``logits``, and keeps no state across
        # steps, so it is graph-safe exactly like a layer segment. Its launch
        # geometry is fixed by ``rows`` and a captured graph bakes in the
        # residual pointer, so the key carries both: a width or residual-pointer
        # change captures a new graph instead of replaying one that would read a
        # stale row set. The logits/argmax readback stays outside this unit, so
        # no host copy enters the capture.
        #
        # Unlike a layer segment this head needs no inject-free guard: the GR
        # read zero-fills its inject buffer on the stream it is handed
        # (``memset_async``), so the capture records that fill instead of
        # leaving it on the null stream.
        _run_segment(
            segments,
            None,
            "head",
            head_unit,
            outputs=(
                self._screen.result if screened else (self.logits.ptr, rows * cfg.vocab_size * DType.FP32.itemsize),
            ),
            stream=stream,
            key=("head", rows, residual_ptr, bool(self.verify_gr_decode_rows), screened),
        )
        self._last_residual = DeviceBuffer(residual_ptr, rows * cfg.residual_width * DType.BF16.itemsize)
        return residual_ptr

    def _native_sampler_workspace(self):
        workspace = getattr(self, "_native_sampler_workspace_obj", None)
        if workspace is None:
            from hipengine.kernels.hip_gfx1100.sampling import build_sampler
            from hipengine.runtime.native_sampler import NativeSamplerWorkspace

            workspace = NativeSamplerWorkspace(
                runtime=self.runtime,
                vocab_size=int(self.config.vocab_size),
                sampler_library=build_sampler(load=True),
            )
            self._native_sampler_workspace_obj = workspace
        return workspace

    def sample_native_row(
        self,
        row: int,
        params: Any,
        state: Any,
        *,
        grammar_mask_words: Any | None = None,
    ) -> Any:
        """Sample one row of the last step's device logits without host readback."""

        self._require_open()
        if self.logits is None:
            raise RuntimeError("Qwen4Exp batch runner has no logits buffer")
        if self._screened:
            raise RuntimeError("native sampling requires unscreened device logits")
        if isinstance(row, bool):
            raise ValueError("native sampler row must be an integer, got a bool")
        try:
            index = operator.index(row)
        except TypeError:
            raise ValueError(
                f"native sampler row must be an integer, got {type(row).__name__}"
            ) from None
        last_step_rows = int(getattr(self, "_last_step_rows", 0))
        ordinary = 0 <= index < last_step_rows
        pending = bool(getattr(self, "_check_logits_pending", False))
        checking = self._checking if pending else None
        verification = (
            checking is not None and 0 <= index < int(checking.rows)
        )
        if not (ordinary or verification):
            raise ValueError(
                f"native sampler row {index} is outside the last step's "
                f"{last_step_rows} row(s)"
            )
        offset = index * int(self.config.vocab_size) * DType.FP32.itemsize
        workspace = self._native_sampler_workspace()
        if grammar_mask_words is None:
            return workspace.sample(self.logits.ptr + offset, params, state)
        return workspace.sample(
            self.logits.ptr + offset, params, state,
            grammar_mask_words=grammar_mask_words,
        )

    def _read_logits(self, first: int, rows: int) -> np.ndarray:
        self.runtime.device_synchronize()
        logits = np.empty((rows, self.config.vocab_size), dtype=np.float32)
        copy_device_to_host(host_array_ptr(logits), DeviceBuffer(self.logits.ptr + first * logits[0].nbytes, logits.nbytes),
                            logits.nbytes, runtime=self.runtime)
        return logits

    def _read_rows(
        self, rows: int, capture_logits: bool | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray | list[RowScores] | None]:
        """The likeliest token after every row, and the logits if they are wanted."""

        cfg = self.config
        if capture_logits:
            if capture_logits is not True and self._scores is not None:
                return self._scores.rows(self.logits.ptr, capture_logits)
            logits = self._read_logits(0, rows)
            tokens_out = np.ascontiguousarray(
                np.argmax(logits, axis=1), dtype=np.int64
            )
        else:
            logits = None
            if self._screened:
                tokens_out = self._screen.tokens(rows)
                if tokens_out is not None:
                    return tokens_out, None
                # Too many tokens could win. The input of the head is still there.
                launch_qwen4_exp_lm_head(
                    self.resident.weight("root.lm_head"), self.head_scratch.mixed.ptr, self.logits.ptr, rows,
                    cfg.hidden_size, cfg.vocab_size, runtime=self.runtime)
            argmax_f32_rows_i32(
                self.logits.ptr,
                self.argmax_values.ptr,
                self.argmax_blocks_i32.ptr,
                self.argmax_ids.ptr,
                None,
                rows,
                cfg.vocab_size,
                runtime=self.runtime,
            )
            ids = np.empty(rows, dtype=np.int32)
            copy_device_to_host(
                host_array_ptr(ids),
                self.argmax_ids,
                ids.nbytes,
                runtime=self.runtime,
            )
            tokens_out = np.ascontiguousarray(ids, dtype=np.int64)
        return tokens_out, logits

    def _finish_step(self, plan: _StepPlan, capture_logits: bool | Sequence[float]) -> Qwen4ExpBatchDecodeResult:
        tokens, logits = self._read_rows(plan.rows, capture_logits)
        positions = np.ascontiguousarray(plan.positions)
        for slot, position in zip(plan.slots, positions, strict=True):
            self._admissions[slot].position = int(position) + 1
        return Qwen4ExpBatchDecodeResult(
            slot_ids=plan.slots,
            positions=positions,
            tokens=tokens,
            logits=logits,
        )

    # -- checks of drafts -------------------------------------------------

    @property
    def check_rows(self) -> int:
        """Rows that one check may have, 0 if this runner was not built for checks."""

        return 0 if self._check is None else self.row_capacity

    def check(
        self,
        requests: Sequence[tuple[int, int, Sequence[int]]],
        *,
        taps: Sequence[Mapping[int, Callable[[int, int, int], None]] | None] = (),
        capture_logits: bool | Sequence[float] = False,
        capture_hidden: bool = False,
        require_logits: bool = False,
    ) -> Qwen4ExpBatchCheckResult:
        """Run several successive tokens of each request, and keep none of the drafts yet.

        ``requests`` holds ``(slot, owner, tokens)``: the last token of the request, then its drafts.
        A request without drafts advances at once, as in :meth:`step`.
        :meth:`commit_check` or :meth:`discard_check` has to follow before anything else runs.
        ``taps[i]`` maps layers to callbacks that get the mixer's input rows of request ``i``:
        ``(ptr, rows, stream)``. ``capture_logits`` may be the temperature of each request's draws, as in :meth:`step`.
        ``require_logits=True`` keeps the full logits in the device buffer for
        per-row native sampling without reading them back to the host.
        """

        self._require_open()
        if self._check is None:
            raise RuntimeError("this batch runner was built without room for checks")
        chains = [tuple(int(token) for token in chain) for _, _, chain in requests]
        if not all(chains):
            raise ValueError("a check needs at least one token of every request")
        if max(map(len, chains)) > CHAIN_ROWS:
            raise ValueError(f"a check takes at most {CHAIN_ROWS} rows of one request")
        if len({slot for slot, _, _ in requests}) != len(chains):
            raise ValueError("a slot appears twice in one check")
        slots, owners, tokens, checked = [], [], [], [None] * len(chains)
        for index in sorted(range(len(chains)), key=lambda index: len(chains[index]) > 1):
            (slot, owner, _), chain = requests[index], chains[index]
            checked[index] = CheckedRequest(int(slot), len(tokens), self.position(slot), chain)
            slots += [slot] * len(chain)
            owners += [owner] * len(chain)
            tokens += chain
        if capture_logits and capture_logits is not True:
            capture_logits = [capture_logits[index] for index in sorted(
                range(len(chains)), key=lambda index: checked[index].first) for _ in chains[index]]
        host = _token_ids(tokens)
        plan = self._plan_step(host, slots, owners, requests=tuple(checked))
        width = int(self.config.hidden_size) * DType.FP32.itemsize
        callbacks: dict[int, list] = {}
        for request, tap in zip(checked, taps or [None] * len(checked), strict=True):
            for layer, callback in (tap or {}).items():
                callbacks.setdefault(int(layer), []).append((callback, request.first * width, len(request.tokens)))

        def show(calls: list, ptr: int, rows: int, stream: int) -> None:
            for callback, offset, count in calls:
                callback(ptr + offset, count, stream)

        self._taps = {layer: partial(show, calls) for layer, calls in callbacks.items()}
        self._screened = self._screens(plan.rows, capture_logits or require_logits)

        def finish() -> Qwen4ExpBatchCheckResult:
            tokens_out, logits = self._read_rows(plan.rows, capture_logits)
            hidden = None
            if capture_hidden:
                bits = np.empty((plan.rows, self.config.residual_width), dtype=np.uint16)
                copy_device_to_host(host_array_ptr(bits), self._last_residual, bits.nbytes, runtime=self.runtime)
                hidden = np.ascontiguousarray((bits.astype(np.uint32) << 16).view(np.float32))
            self._checking = plan
            self._check_logits_pending = bool(require_logits)
            return Qwen4ExpBatchCheckResult(
                tuple(request.first for request in checked), tokens_out, logits, hidden)

        try:
            return self._run(plan, host, finish)
        finally:
            self._taps = {}

    def commit_check(self, kept: Sequence[int]) -> None:
        """Advance request ``i`` of the last check by its first ``kept[i]`` rows, at least one."""

        plan, cfg = self._require_checking(), self.config
        if len(kept) != len(plan.requests) or any(
                not 1 <= int(count) <= len(request.tokens) for count, request in zip(kept, plan.requests)):
            raise ValueError("a check keeps at least the first row of each request, and no more than all of them")
        counts = [int(count) for count in kept]
        self._checking = None
        self._check_logits_pending = False
        try:
            self._check.commit(counts)
            self._rewind_index(plan, counts)
            for request, count in zip(plan.requests, counts, strict=True):
                if self._ple_layers:
                    _, states = ple_hash_rows(
                        list(request.tokens[:count]),
                        positions=list(range(request.position, request.position + count)),
                        sequence_ids=[request.slot] * count, states=self._ple_hash_states,
                        eos_token_id=cfg.ple_eos_token_id, layer_multipliers=cfg.ple_layer_multipliers,
                        head_offsets=cfg.ple_head_offsets, head_vocab_sizes=cfg.ple_head_vocab_sizes,
                        heads_per_ngram=cfg.ple_heads_per_ngram, ngram_size=cfg.ple_ngram_size)
                    self._ple_hash_states = states
                self._admissions[request.slot].position = request.position + count
        except BaseException:
            self._poisoned.update(request.slot for request in plan.requests)
            raise

    def record_lone_request(self, rows: Sequence[int] = (), *, taps: Iterable[int] = ()) -> None:
        """Record what a request alone runs: plain steps, and checks of ``rows`` rows with these ``taps`` layers.

        With a short and with a long context, in any slot, greedy and sampled, as a draw needs the scores of the whole
        head. Without this its first answers run unrecorded, or wait for the recordings. Shapes are all that counts,
        so an empty slot is put where it is needed.
        """

        replay, rows = self._step_replay, tuple(rows) if self._records_checks else ()
        if replay is None or self._graphs is None or not self._graphs.enabled:
            return
        sink = dict.fromkeys(taps, lambda ptr, count, stream: None)
        limit = min((index.dense_equivalent_limit for index in self.index_states), default=self.max_positions)
        for start in (1, limit + 16):
            end = start + 6 + max(rows, default=1)
            if end > self.max_positions:
                return
            owner = self.admit(0, positions=end)
            try:
                self._admissions[0].position = start
                for index in self.index_states:
                    index.stand_at(0, start)
                with replay.at_once():
                    for draws in (False, [1.0]):
                        for count in rows:
                            self.check([(0, owner, [0] * count)], taps=[sink], capture_logits=draws)
                            self.commit_check([1]) if count == 1 else self.discard_check()
                        for _ in range(2):  # Only a second step finds the tables of its slot in place, as a replay does.
                            self.step([0], slots=[0], owners=[owner], capture_logits=draws)
            finally:
                self.release(0, owner)

    def discard_check(self) -> None:
        """Forget the last check, if there is one: every request with drafts stands where it stood before.

        One without drafts has advanced and lost its token, so it can only be released.
        """

        plan, self._checking = self._checking, None
        self._check_logits_pending = False
        if plan is not None:
            self._check.discard()
            self._rewind_index(plan, [0] * len(plan.requests))
            self._poisoned.update(request.slot for request in plan.requests if len(request.tokens) == 1)

    def _rewind_index(self, plan: _StepPlan, counts: Sequence[int]) -> None:
        for index in self.index_states:
            for request, count in zip(plan.requests, counts, strict=True):
                index.rewind_slot(request.slot, request.position + count)

    def _require_checking(self) -> _StepPlan:
        self._require_open()
        if self._checking is None:
            raise RuntimeError("no check is waiting for a commit")
        return self._checking

    # -- validation -------------------------------------------------------

    def _plan_step(
        self,
        tokens: np.ndarray,
        slots: Sequence[int] | None,
        owners: Sequence[int] | None,
        *,
        requests: tuple[CheckedRequest, ...] = (),
    ) -> _StepPlan:
        """Validate the whole row set before the step mutates anything.

        Nothing here writes device or host state, so a rejection leaves every
        slot healthy.
        """

        self._require_attention_states()
        if self._checking is not None:
            raise RuntimeError("the last check waits for its commit")
        cfg = self.config
        rows = int(tokens.size)
        if rows <= 0:
            raise ValueError("a batch decode step needs at least one token")
        most = self.row_capacity if requests else self.state_slots
        if rows > most:
            raise ValueError(
                f"step admits at most {most} rows, got {rows}"
            )
        if slots is None:
            if owners is not None:
                raise ValueError(
                    "owners is only meaningful with explicit slots; a default "
                    "step advances the currently admitted slots"
                )
            chosen = self.active_slots
            if not chosen:
                raise RuntimeError(
                    "no slots are admitted; admit a slot before stepping"
                )
            granted = None
        else:
            if owners is None:
                raise ValueError(
                    "step with explicit slots requires the owner token of every "
                    "named slot; pass owners= (the tokens admit() returned) or "
                    "omit slots to advance the currently admitted slots"
                )
            chosen = tuple(
                self._row_slot(row, value) for row, value in enumerate(slots)
            )
            granted = tuple(
                _row_owner_token(row, value) for row, value in enumerate(owners)
            )
        if len(chosen) != rows:
            raise ValueError(
                f"slots and token_ids must have equal length, got {len(chosen)} "
                f"and {rows}"
            )
        if granted is not None and len(granted) != rows:
            raise ValueError(
                f"owners and token_ids must have equal length, got "
                f"{len(granted)} and {rows}"
            )
        if len(set(chosen)) != (len(requests) or len(chosen)):
            raise ValueError("a slot appears twice in one step's row set")
        for row, slot in enumerate(chosen):
            if not 0 <= slot < self.state_slots:
                raise ValueError(
                    f"row {row} slot {slot} is outside [0, {self.state_slots})"
                )
            self._require_admitted(slot)
            if granted is not None:
                self._require_owner(slot, granted[row])
            self._require_healthy(slot)
        if np.any(tokens < 0) or np.any(tokens >= int(cfg.vocab_size)):
            raise ValueError("token ids must be inside the model vocabulary")
        positions = np.ascontiguousarray(
            [request.position + place for request in sorted(requests, key=lambda request: request.first)
             for place in range(len(request.tokens))]
            or [self.position(slot) for slot in chosen], dtype=np.int64)
        if np.any(positions < 0) or np.any(positions >= self.max_positions):
            raise ValueError(
                "a step position reached the per-slot decode capacity "
                f"{self.max_positions}"
            )
        for slot, position in zip(chosen, positions.tolist()):
            if int(position) + 1 > self.slot_capacity(slot):
                raise ValueError(
                    f"slot {slot} context {int(position) + 1} exceeds the "
                    f"{self.slot_capacity(slot)} positions its paged blocks hold"
                )
        for index_state in self.index_states:
            if int(positions.max()) + 1 > int(index_state.capacity):
                raise ValueError(
                    f"context {int(positions.max()) + 1} exceeds the index "
                    f"capacity {int(index_state.capacity)}"
                )
        return _StepPlan(rows=rows, slots=chosen, positions=positions, requests=requests)

    def _require_matching_config(self, source_config: object) -> None:
        if source_config is self.config:
            return
        if source_config == self.config:
            return
        declared = getattr(type(self.config), "__dataclass_fields__", None)
        if declared is None:
            raise ValueError(
                "import source model config differs from this runner"
            )
        mismatched = [
            field.name
            for field in fields(self.config)
            if getattr(source_config, field.name, object())
            != getattr(self.config, field.name)
        ]
        raise ValueError(
            "import source model config differs from this runner: "
            + ", ".join(mismatched or ["unknown field"])
        )

    def _require_open(self) -> None:
        if self.closed or self.closing:
            raise RuntimeError("Qwen4Exp batch runner is closed")

    def _row_slot(self, row: int, value: object) -> int:
        """Parse one row's slot index, rejecting a non-integral value."""

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"row {row} slot must be an integer, got a bool")
        try:
            parsed = operator.index(value)
        except TypeError:
            raise ValueError(
                f"row {row} slot must be an integer, got {type(value).__name__}"
            ) from None
        return int(parsed)

    def _require_slot(self, slot: object) -> int:
        if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)):
            raise ValueError(f"slot must be an integer, got {type(slot).__name__}")
        parsed = int(slot)
        if not 0 <= parsed < self.state_slots:
            raise ValueError(
                f"slot {parsed} is outside [0, {self.state_slots})"
            )
        return parsed

    def _require_admitted(self, slot: int) -> None:
        if self._admissions[slot] is None:
            raise RuntimeError(
                f"slot {slot} is not admitted; admit it before using it in a step"
            )

    def _require_owner(self, slot: int, owner: object) -> None:
        if isinstance(owner, bool) or not isinstance(owner, (int, np.integer)):
            raise ValueError(
                f"owner token must be an integer, got {type(owner).__name__}"
            )
        parsed = int(owner)
        if not self.owner_of(slot):
            raise RuntimeError(f"slot {slot} is not admitted")
        if parsed != self.owner_of(slot):
            raise RuntimeError(
                f"slot {slot} is owned by request {self.owner_of(slot)}, not {parsed}"
            )

    def _require_attention_states(self) -> tuple[Qwen4ExpBatchAttentionState, ...]:
        states = self.attention_states
        if not states:
            raise RuntimeError("Qwen4Exp batch runner has no attention state")
        return states

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        if self.closed:
            return
        self.closing = True
        # Graphs reference the scratch below, so destroy them first.
        if getattr(self, '_step_replay', None) is not None:
            self._step_replay.close()
            self._step_replay = None
        if self._graphs is not None:
            self._graphs.close()
            self._graphs = None
        native_sampler = getattr(self, "_native_sampler_workspace_obj", None)
        if native_sampler is not None:
            native_sampler.close()
            self._native_sampler_workspace_obj = None
        for name in ('_loom_verify', '_loom_experts'):
            if getattr(self, name, None) is not None:
                getattr(self, name).close()
                setattr(self, name, None)
        # Pop only after a successful free/close, so a raising owner stays
        # reachable and a retry closes the remainder exactly once.
        while self._owned:
            owner = self._owned[-1]
            owner.close()
            self._owned.pop()
        if self._buffers is not None:
            self._buffers.close()
        if self._wide_workspace is not None:
            free(self._wide_workspace, runtime=self.runtime)
            self._wide_workspace = None
        self.attention_states = ()
        self.index_states = ()
        self.gdn_states = ()
        self.ple_state = None
        self.step_metadata = None
        self.selection = None
        self.gdn_scratch = None
        self.qsa_scratch = None
        self.ple_scratch = None
        self.head_scratch = None
        self.token_ids = None
        self.embedding = None
        self.ple_embedding = None
        self.residual = None
        self.logits = None
        self._last_step_rows = 0
        self._check_logits_pending = False
        self._scores = None
        self.argmax_ids = None
        self.argmax_values = None
        self.argmax_blocks_i32 = None
        self._poisoned.clear()
        self.closed = True

    def __enter__(self) -> "Qwen4ExpGGUFBatchRunner":
        self._require_open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _token_ids(token_ids: object) -> np.ndarray:
    """Parse a row set of token ids, rejecting anything non-integral.

    ``np.asarray(..., dtype=np.int64)`` would silently truncate ``3.7`` to ``3``
    and accept ``True`` as ``1``, which turns a caller's bug into a wrong token.
    """

    try:
        values = list(token_ids)
    except TypeError:
        raise ValueError("token_ids must be a sequence of integers") from None
    parsed = []
    for row, value in enumerate(values):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"row {row} token id must be an integer, got a bool")
        try:
            parsed.append(int(operator.index(value)))
        except TypeError:
            raise ValueError(
                f"row {row} token id must be an integer, got "
                f"{type(value).__name__}"
            ) from None
    return np.ascontiguousarray(np.asarray(parsed, dtype=np.int64))


def _row_owner_token(row: int, value: object) -> int:
    """Parse one row's owner token, rejecting a non-integral value."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"row {row} owner token must be an integer, got a bool")
    try:
        return int(operator.index(value))
    except TypeError:
        raise ValueError(
            f"row {row} owner token must be an integer, got {type(value).__name__}"
        ) from None


def _require_disjoint(
    source: DeviceBuffer, destination: DeviceBuffer, *, name: str
) -> None:
    """Reject an import whose source and destination share device bytes."""

    source_start = int(source.ptr)
    source_end = source_start + int(source.nbytes)
    destination_start = int(destination.ptr)
    destination_end = destination_start + int(destination.nbytes)
    if source_start < destination_end and destination_start < source_end:
        raise ValueError(
            f"{name} source and destination device ranges overlap; import "
            "requires two distinct state owners"
        )


def _copy_ple_hash_state(state: PLEHashState) -> PLEHashState:
    """Copy the n-gram history so the two runners cannot alias it."""

    return PLEHashState(
        tokens=tuple(int(token) for token in state.tokens),
        next_position=int(state.next_position),
    )


def batch_runner_call_table() -> dict[str, Callable[..., Any]]:
    """The exact row-generic helpers the batch runner calls outside mixers.

    These helpers are shared with the c1 path, so they are recorded as shared
    bindings rather than as batch-specific arithmetic. The batch-specific
    mixers, indexed kernels, and projection dispatch are bound by the batch
    manifest from their own modules.
    """

    return {
        "gr_read": run_qwen4_exp_gr_read,
        "gr_write_f32": qwen4_exp_gr_write_bf16_f32,
        "gr_write_bf16": qwen4_exp_gr_write_bf16_bf16,
        "moe": run_qwen4_exp_moe,
        "repeat_branches": qwen4_exp_repeat_bf16_branches,
        "argmax": argmax_f32_rows_i32,
    }


__all__ = [
    "QWEN4_EXP_BATCH_BLOCK_SIZE",
    "Qwen4ExpBatchDecodeResult",
    "Qwen4ExpGGUFBatchRunner",
    "batch_runner_call_table",
    "run_qwen4_exp_batch_gdn_layer",
    "run_qwen4_exp_batch_qsa_layer",
]
