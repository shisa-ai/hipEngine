"""Dedicated Qwen4Exp GGUF runtime composition.

This module begins with the strict gated-residual read owner used by every
Qwen3.8-Flash-Next token mixer and MoE. It is model-specific composition over
model-neutral GGUF projections and registered gfx11 primitives; it does not add
architecture branches to the engine or dispatch layer.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import contextvars
from functools import partial
import math
import os
import time
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from hipengine.runtime.side_queue import SideQueue
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.runtime.qwen4_exp_step_replay import (
    AR_CAPTURE, RECORDING, VERIFY_CAPTURE, StepReplay, overlap_next, recording_overlaps, verify_replay_plan,
)
from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    enqueue_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.tensor import Tensor
from hipengine.kernels.backends import (
    backend_package_capability,
    load_backend_kernel_package,
)
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa_flash import (
    qwen4_exp_qsa_flash_prefill,
)
from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import (
    QSA_DENSE_HEAD_PAIR_VARIANT,
    qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_promoted_spans,
    qwen35_paged_full_attn_decode_context_bf16_batch_spans,
    qwen35_paged_full_attn_decode_context_bf16_spans,
)
from hipengine.kernels.hip_gfx1100.attention.paged_kv_write import (
    qwen35_write_paged_kv_f32_batch_spans,
    qwen35_write_paged_kv_f32_spans,
)
from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn_heads import GDN_HEADS_VARIANT
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
    QSA_HEAD_QUAD_SINGLE_EXP_VARIANT,
    qsa_kernel_supports_gate_fusion,
    qwen4_exp_qsa_gate_context_f32,
    QSA_SPLIT_VARIANT, split_qsa_fits,
    qwen4_exp_qsa_gate_context_strided_f32,
    qwen4_exp_qsa_norm_rope_f32,
    qwen4_exp_qsa_norm_rope_rows_f32,
    qwen4_exp_qsa_norm_mrope_f32,
    qwen4_exp_qsa_norm_mrope_rows_f32,
    qwen4_exp_qsa_pool_norm_rope_f32,
    qwen4_exp_qsa_score_f32,
    qwen4_exp_qsa_score_rows_wmma_f16_f32,
    qwen4_exp_qsa_topk_mask_rows_f32,
    qwen4_exp_publish_selection,
    qwen4_exp_qsa_scatter_index_key_device_position_f32,
    qwen4_exp_qsa_scatter_index_keys_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32,
    QSA_ORDERED_C1_MAX_STRIDE,
    QSA_ORDERED_ROWS_VARIANT,
    QSA_SPLIT_VARIANT,
    split_qsa_fits,
    qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32,
    qwen4_exp_qsa_split_norm_rope_f32,
    qwen4_exp_qsa_split_norm_rope_rows_f32,
    qwen4_exp_qsa_split_norm_mrope_f32,
    qwen4_exp_qsa_split_norm_mrope_rows_f32,
    qwen4_exp_qsa_topk_expand_f32_i64,
    qwen4_exp_qsa_topk_expand_rows_f32_i64,
)
from hipengine.kernels.hip_gfx1100.convert.cast import f32_to_bf16
from hipengine.kernels.hip_gfx1100.fused.paro_combine import (
    shared_gate_combine_f32_shared_out_bf16,
    weighted_sum_batch_out_bf16_f32w,
    weighted_lanes_sum_out_bf16_f32w,
    weighted_sum_out_bf16_f32w,
)
from hipengine.kernels.hip_gfx1100.fused.paro_silu import (
    silu_mul_dual_out_bf16,
    silu_mul_separate_out_bf16,
)
from hipengine.kernels.hip_gfx1100.moe.group_scatter import (
    qwen35_moe_group_count,
    qwen35_moe_group_prefix,
    qwen35_moe_group_scatter_gather_lowp,
    qwen35_moe_group_scatter,
    qwen35_moe_wmma_tile_map,
)
from hipengine.kernels.hip_gfx1100.linear.lm_head import (
    argmax_f32,
    argmax_f32_rows_i32,
    lm_head_argmax_stage1_blocks,
)
from hipengine.kernels.hip_gfx1100.linear_attn.conv import (
    qwen35_linear_attn_conv_decode_f32,
)
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa_wmma import (
    qsa_wmma_geometry_supported,
    qsa_wmma_mask_words,
    qwen4_exp_qsa_wmma_attention_f32,
    qwen4_exp_qsa_wmma_gather_kv_f16,
    qwen4_exp_qsa_wmma_selection_mask,
)
from hipengine.kernels.hip_gfx1100.linear_attn import loom_gdn
from hipengine.kernels.hip_gfx1100.quant.loom_experts import (
    LEAST_ROWS as LOOM_EXPERT_ROWS,
    LoomExperts, PADDED_FFN, PADDED_HIDDEN, TASK_BYTES, VARIANT as LOOM_EXPERT_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.loom_verify import (
    GATE_ROUNDED_VARIANT as LOOM_VERIFY_GATE_ROUNDED_VARIANT,
    GATE_VARIANT as LOOM_VERIFY_GATE_VARIANT,
    LINEAR_VARIANT as LOOM_VERIFY_LINEAR_VARIANT,
    LoomVerify,
)
from hipengine.kernels.hip_gfx1100.quant.loom_q8 import (
    LoomQ8, prefer_loom_q8, VARIANT as LOOM_Q8_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16 import (
    Q5K_VERIFY_GATE_VARIANT,
    VERIFY_MAP_VARIANT,
    ROUTED_F16_GATE_UP_VARIANT,
    ROUTED_F16_LINEAR_VARIANT,
    ROUTED_F16_LINEAR_WORK_QUEUE_VARIANT,
    qwen4_exp_routed_f16_tile_map,
    qwen4_exp_routed_f16_tile_map_ordered,
    routed_f16_tile_capacity,
)
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_shared_experts import (
    SHARED_EXPERTS_ROWS, SHARED_EXPERTS_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    Q4_GATE_DECODE_NATIVE_VARIANT,
    gguf_q4_k_quantize_bf16_q8_1,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_selected_prefill import (
    Q4K_REPAIR_WAVE32_VARIANT,
    Q4K_RISK_TOKEN_PACKED_VARIANT,
    gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out,
    gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out,
    gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out,
    gguf_q4_k_selected_dual_sparse_exact_repair_bf16,
    gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out,
    gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out,
    gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_selected_prefill import (
    gguf_q5_k_selected_wmma_prefill_compact_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_q5_1 import (
    qwen4_exp_gather_bf16_lanes,
    qwen4_exp_q5_1_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out,
    qwen4_exp_q5_1_selected_grouped_prefill_compact_rowbatch8_out8_bf16_bf16_out,
    qwen4_exp_q5_1_selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out,
    qwen4_exp_q5_1_selected_grouped_wmma_prefill_compact_bf16_bf16_out,
    qwen4_exp_q5_1_selected_sparse_exact_repair_row_publish_bf16,
    qwen4_exp_q5_1_selected_wmma_iu8_risk_prefill_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
    qwen4_exp_gdn_decode_f32,
    qwen4_exp_gdn_peer_prefill_f32,
    qwen4_exp_gdn_prefill_columnwarps_f32,
    qwen4_exp_gdn_prefill_f32,
    qwen4_exp_gdn_prefill_tiled16_f32,
)
from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_mixer, qwen4_exp_prompt_mixer
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
    GR_WRITE_NORM_DECODE,
    qwen4_exp_gated_mean_f32,
    qwen4_exp_gated_mean_sigmoid_f32,
    qwen4_exp_gr_inject_bf16_f32,
    qwen4_exp_gr_write_bf16_bf16,
    qwen4_exp_grouped_rmsnorm_bf16_f16_scale,
    qwen4_exp_grouped_rmsnorm_bf16_f16_scale_inject,
    qwen4_exp_gr_write_norm_inject,
    qwen4_exp_grouped_rmsnorm_bf16_f32,
    _check_norm_publication,
    qwen4_exp_grouped_rmsnorm_f32,
    qwen4_exp_gr_write_bf16_f32,
    qwen4_exp_repeat_bf16_branches,
    qwen4_exp_scaled_silu_f32,
    qwen4_exp_silu_mul_f32,
    qwen4_exp_sigmoid_f32,
)
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_ple import (
    qwen4_exp_ple_add_delta_bf16_f32,
    qwen4_exp_ple_dilated_depthwise_conv_f32,
    qwen4_exp_ple_repeat_gated_value_f32,
    qwen4_exp_ple_signed_sqrt_gate_f32,
)
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.loading.row_prefetch import ChunkRowPrefetcher
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_wave_rows import SELECTED_VARIANT as WAVE_SELECTED_VARIANT
from hipengine.runtime.gguf_few_rows import MOST_ROWS as FEW_ROWS, few_rows, few_rows_enabled, launch_few_rows
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_F32,
    _batch_rowtile_width,
    _rowtile8_row_chunks,
    _invalidate_wide_f16_pair,
    _wide_f16_consumer_key,
    _wide_packed_key,
    DENSE_WIDE_LEAST_ROWS,
    batch_rowtile_session,
    dense_f16_gemm_session,
    dense_small_n_session,
    dense_unpack_session,
    window_decode_session,
    dense_wide_tail_session,
    wide_f16_activation_pair,
    wide_f16_activation_enabled,
    wide_f16_activation_session,
    wide_f16_activation_workspace,
    wide_f16_pair_enabled,
    wide_f16_pair_session,
    raw_k_prefill_rowbatch_session,
    raw_k_prefill_variant_session,
    Q8WMMALayerScope,
    Q8DenseWidePolicy,
    resolve_q8_dense_wide_policy,
    q8_dense_wide_policy_session,
    q8_dpp_reduction_session,
    q8_wmma_layer_scope_session,
    resolve_q8_wmma_layers,
    wmma_prefill_weight_filter_session,
    wmma_prefill_session,
    GGUF_OUTPUT_F32,
    _record_gguf_linear_dispatch,
    launch_gguf_linear,
    launch_gguf_linear_decode_rows,
    q8_mmq_lane_session,
    q8_mmq_prefill_session,
    resolve_q8_mmq_prefill_policy,
)
from hipengine.kernels.cpu_reference.qwen4_exp import (
    PLEHashState,
    QSASelection,
    ple_hash_rows,
    qsa_index_scores,
    qsa_prepare_index_keys,
    qsa_select_positions,
)
from hipengine.kernels.hip_gfx1100.moe import qwen4_exp_router
from hipengine.kernels.hip_gfx1100.moe.router import QWEN4_ROUTER_FIXED_VARIANT
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.kernels.registry import generation as _registry_generation
from hipengine.kernels.hip_gfx1100.moe import prompt_select
from hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm import (
    DENSE_F16_GEMM_VARIANT, DENSE_F16_PAIR_VARIANT, ROUTER_F16_GEMM_VARIANT,
)
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import QWEN4_GDN_COEFF_PAIR_VARIANT
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import (
    ROW_PAD,
    declare_f16_mirror,
    invalidate_f16_mirror, lookup_f16_mirror, lookup_f16_rows,
)
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_register_tiles as register_tiles
from hipengine.kernels.hip_gfx1100.quant.gguf_dense_unpack import DENSE_UNPACK_VARIANT
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f16_rows_to_f32, f32_to_f16_rows
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import (
    IQ_EXPERT_GATE_UP_VARIANT,
    IQ_EXPERT_GEMV_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_routed_gemm import (
    IQ_ROUTED_QUANTS,
    IQ_ROUTED_TILE_ROWS,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    DOWN_K512_DECODE_BLOCK_VARIANT,
    GDN_VERIFY_INPUTS_CONV_VARIANT,
    GDN_VERIFY_INPUTS_VARIANT,
    GR_DOWN_K256_COL2_DPP_VARIANT,
    GR_DOWN_WMMA_SMALL_M_VARIANT,
    GR_UP_K256_DPP_VARIANT,
    GR_UP_WMMA_SMALL_M_VARIANT,
    SHARED_DOWN_COMBINE_VARIANT,
    GR_UP_K256_PARALLEL_PREFILL_VARIANT,
    Q5_GATE_DECODE_BLOCK_VARIANT,
    Q5_GROUPED_K512_PINGPONG_VARIANT,
    Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
    Q6_GROUPED_K512_COL8_DPP_VARIANT,
    Q6_VOCAB_FIXED_DECODE_VARIANT,
    Q6_VOCAB_VERIFY_VARIANT,
    SHARED_VERIFY_GATE_VARIANT,
    qwen4_exp_gr_down_pack8_decode,
    qwen4_exp_gr_up_mean_pack8_decode,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import (
    _WRAPPERS as _GGUF_Q8_0_DENSE_WIDE_WRAPPERS,
    f32_to_f16 as gguf_q8_0_f32_to_f16,
    qwen4_exp_gr_up_mean_f16in_f32_out,
    qwen4_exp_gr_up_mean_residual_f16in_f32_out,
    gguf_q8_0_dense_wide256_f32_f32_out,
)
gguf_q8_0_dense_wide128x128_f16in_f32_f32_out = _GGUF_Q8_0_DENSE_WIDE_WRAPPERS[
    "dense_wide128x128_f16in_f32_f32_out"
]
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    gguf_q8_0_iu8_wmma_prefill_f32_f32,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_prefill import (
    normalize_wmma_tile_pair,
    wmma_tile_policy,
)
from hipengine.kvcache import KVLiveSpans
from hipengine.loading.qwen4_exp_materialize import LAYOUT_DENSE_F32, LAYOUT_RAW_GGUF, Qwen4ExpResidentWeights
from hipengine.loading.qwen4_exp_gguf import Qwen4ExpGGUFConfig
from hipengine.loading.qwen4_exp_scratch import (
    GR_SMALL_M_MAX_ROWS, GR_SMALL_M_SPLIT_K,
    WIDE_BLOCK_PARTS_BYTES, dense_unpack_nbytes, qwen4_exp_wide_f16_activation_nbytes, wide_q8_pack_nbytes,
    wide_q8_streamk_nbytes,
)
from hipengine.runtime.gguf_weight import GGUFDeviceWeight
from hipengine.runtime.moe_graph import MoeGraphCache
from hipengine.runtime.qwen4_exp_kv import (
    holds_int8,
    int8_attention,
    int8_gather,
    int8_workspace,
    int8_writer,
    kv_storage_dtype,
    kv_token_bytes,
    require_kv_storage,
)


def qwen4_exp_lm_head_variant(
    weight: GGUFDeviceWeight, rows: int, in_features: int, out_features: int,
) -> str | None:
    """Choose the registered single-row or verifier vocabulary projection."""
    if not 1 <= rows <= 8 or (in_features, out_features) != (2048, 248320):
        return None
    if weight.spec.layout != LAYOUT_RAW_GGUF:
        return None
    if rows > 1:
        key = KernelKey(weight.backend, 'linear', weight.spec.quant_key, Q6_VOCAB_VERIFY_VARIANT)
        return key.variant if is_registered(key) else None
    for variant in (Q6_VOCAB_FIXED_DECODE_VARIANT, "vocab_pack8_gemv_f32_f32_out"):
        if is_registered(KernelKey(weight.backend, "linear", weight.spec.quant_key, variant)):
            return variant
    return None


def launch_qwen4_exp_lm_head(
    weight: GGUFDeviceWeight, x_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, runtime: HipRuntime | None = None,
) -> None:
    """Project ``rows`` to the vocabulary, in parts of up to 8 rows. The kernel for more takes 167 ms for 32 rows."""

    for count, first in _small_block_parts(rows):
        launch_gguf_linear(
            weight, x_ptr + first * in_features * 4, out_ptr + first * out_features * 4, count,
            in_features, out_features, activation_dtype=GGUF_ACTIVATION_F32, output_dtype=GGUF_OUTPUT_F32,
            registered_variant=qwen4_exp_lm_head_variant(weight, count, in_features, out_features),
            stream=stream, runtime=runtime,
        )


_LOOM_PREFILL = contextvars.ContextVar('qwen4_loom_prefill', default=None)
_LOOM_VERIFY = contextvars.ContextVar('qwen4_loom_verify', default=None)


@contextlib.contextmanager
def _loom_prefill(owner, rows):
    enabled = getattr(owner, 'loom_q8_enabled', False)
    token = _LOOM_PREFILL.set(owner if enabled and LOOM_EXPERT_ROWS <= rows <= 4096 else None)
    try:
        yield
    finally:
        _LOOM_PREFILL.reset(token)


_WIDE_MIXERS = contextvars.ContextVar('qwen4_wide_mixers', default=False)


@contextlib.contextmanager
def wide_block_kernels(owner, rows: int, workspace: DeviceBuffer):
    """Run a shared pass of more rows than a small block with the kernels of a prompt piece, as the owner's plan has them.

    ``workspace`` holds a converted activation and the parts of a split projection, see ``wide_block_nbytes``.
    """

    token = _WIDE_MIXERS.set(bool(owner.gr_wide))
    try:
        with (_loom_prefill(owner, rows), q8_dense_wide_policy_session(resolve_q8_dense_wide_policy(owner)),
              wide_f16_activation_session(workspace_ptr=workspace.ptr, workspace_nbytes=workspace.nbytes,
                                          streamk_nbytes=WIDE_BLOCK_PARTS_BYTES),
              wide_f16_pair_session(bool(owner.dense_f16_pair_enabled)),
              dense_f16_gemm_session(owner.dense_f16_gemm_variants),
              few_rows(bool(getattr(owner, 'verify_gr_decode_rows', False)))):
            yield
    finally:
        _WIDE_MIXERS.reset(token)


@contextlib.contextmanager
def prompt_piece_kernels(owner, rows: int):
    """Run a layer that is not the target's, as a draft's, with the kernels and staging of its prompt pieces."""

    invalidate_f16_mirror()
    try:
        with (_loom_prefill(owner, rows), q8_dense_wide_policy_session(resolve_q8_dense_wide_policy(owner)),
              owner._wide_f16_activation_context(), _qwen4_exp_q8_tile_scope(owner)):
            yield
    finally:
        invalidate_f16_mirror()


@contextlib.contextmanager
def _small_piece(owner, rows):
    """Read a short piece with the kernels of a shared pass of so many rows, where the plan has F16 projections anyway."""
    if rows not in SMALL_BLOCK_ROWS or not resolve_q8_dense_wide_policy(owner).enabled:
        with few_rows(rows <= FEW_ROWS and bool(getattr(owner, 'verify_gr_decode_rows', False))):
            yield
        return
    with small_block_kernels(owner, rows), batch_rowtile_session(rows):
        yield


def _register_tiles(weight, layer, variant, rows, k, n):
    """A product of ``gguf_q8_0_register_tiles`` for this weight in a long production piece, or None."""
    if (_LOOM_PREFILL.get() is None or not register_tiles.supports(rows, k, n)
            or weight.spec.layout != LAYOUT_RAW_GGUF or weight.spec.source.shape != (n, k)):
        return None
    key = KernelKey(weight.backend, layer, weight.spec.quant_key, variant)
    if not is_registered(key):
        return None
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _f16_rows(x, rows, width, *, stream, runtime) -> tuple[int, int]:
    """The FP16 image of FP32 rows and its stride: the producer's, or one in the staging area. Zeros without either."""
    half = lookup_f16_rows(x, rows, width)
    if half[0]:
        return half
    stage, stride = wide_f16_activation_workspace(), width + ROW_PAD
    if stage is None or stage.nbytes < rows * stride * 2:
        return 0, 0
    _invalidate_wide_f16_pair()
    f32_to_f16_rows(x, stage.ptr, rows, width, stride, stream=stream, runtime=runtime)
    return stage.ptr, stride


def _widen_rows(x, rows, width, *, stream, runtime) -> None:
    """Write the FP32 rows that so far exist as their FP16 image only."""
    half, stride = lookup_f16_rows(x, rows, width)
    if not half:
        raise RuntimeError("the FP16 image of these rows is gone")
    f16_rows_to_f32(half, x, rows, width, stride, stream=stream, runtime=runtime)


def _prefill_projection(weight, x, y, rows, k, n, *, activation_dtype, output_dtype, stream, runtime):
    tiles = (_register_tiles(weight, 'linear', register_tiles.REGISTER_TILES_VARIANT, rows, k, n)
             if activation_dtype == GGUF_ACTIVATION_F32 and output_dtype == GGUF_OUTPUT_F32 else None)
    half, stride = _f16_rows(x, rows, k, stream=stream, runtime=runtime) if tiles is not None else (0, 0)
    if half:
        tiles(half, weight.allocation('raw').tensor.ptr, y, rows, k, n, x_stride=stride, stream=stream, runtime=runtime)
        _record_gguf_linear_dispatch(backend=weight.backend, layer='linear', quant=weight.spec.quant_key,
            variant=register_tiles.REGISTER_TILES_VARIANT, abi='raw', rows=rows, in_features=k, out_features=n,
            activation_dtype=activation_dtype, output_dtype=output_dtype)
        return
    owner = _LOOM_PREFILL.get()
    if (owner is not None and prefer_loom_q8(rows, k, n)
            and activation_dtype == GGUF_ACTIVATION_F32 and output_dtype == GGUF_OUTPUT_F32
            and weight.spec.layout == LAYOUT_RAW_GGUF and weight.spec.source.shape == (n, k)):
        key = KernelKey(weight.backend, 'linear', weight.spec.quant_key, LOOM_Q8_VARIANT)
        if is_registered(key):
            workspace = getattr(owner, '_loom_q8', None)
            if workspace is None:
                workspace = LoomQ8(backend=owner.backend, runtime=owner.runtime)
                owner._loom_q8 = workspace
            if workspace.runtime is not runtime or workspace.backend != weight.backend:
                raise RuntimeError('Loom prefill workspace runtime or backend mismatch')
            op = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
            op(x, weight.allocation('raw').tensor.ptr, y, rows, k, n,
               stream=stream, runtime=runtime, library=workspace)
            _record_gguf_linear_dispatch(backend=key.backend, layer=key.layer, quant=key.quant,
                variant=key.variant, abi='raw', rows=rows, in_features=k, out_features=n,
                activation_dtype=activation_dtype, output_dtype=output_dtype)
            return
    launch_gguf_linear(weight, x, y, rows, k, n, activation_dtype=activation_dtype,
                       output_dtype=output_dtype, stream=stream, runtime=runtime)


def _launch_qwen4_exp_dense_pair(
    weight_a, weight_b, x_ptr, out_a_ptr, out_b_ptr, rows, in_features,
    out_features_a, out_features_b, *, stream=0, runtime=None,
) -> None:
    """Keep normal dispatch; optionally loan staging to this immediate pair."""
    scope = (
        wide_f16_activation_pair(weight_a, weight_b, x_ptr, out_a_ptr, out_b_ptr,
            rows=rows, in_features=in_features, out_features_a=out_features_a,
            out_features_b=out_features_b, stream=stream, runtime=runtime)
        if rows > 1 and wide_f16_pair_enabled()
        else contextlib.nullcontext()
    )
    with scope:
        for weight, output, n in ((weight_a, out_a_ptr, out_features_a),
                                  (weight_b, out_b_ptr, out_features_b)):
            if output == out_b_ptr:
                overlap_next(runtime, stream)
            _prefill_projection(weight, x_ptr, output, rows, in_features, n,
                activation_dtype=GGUF_ACTIVATION_F32, output_dtype=GGUF_OUTPUT_F32,
                stream=stream, runtime=runtime)


def _gdn_verify_inputs_kernel(weights, rows, hidden, qkv_width, core_width, heads, *, single_decode=False):
    supported = rows == 1 if single_decode else 2 <= rows <= 4
    if not supported or (hidden, qkv_width, core_width, heads) != (2048, 8192, 4096, 32):
        return None
    qkv, gate = weights['attn_qkv'], weights['attn_gate']
    if qkv.spec.quant_key != gate.spec.quant_key:
        return None
    for weight, layout, width in (
        (qkv, LAYOUT_RAW_GGUF, qkv_width), (gate, LAYOUT_RAW_GGUF, core_width),
        (weights['ssm_alpha'], LAYOUT_DENSE_F32, heads),
        (weights['ssm_beta'], LAYOUT_DENSE_F32, heads),
    ):
        if (weight.backend != qkv.backend or weight.spec.layout != layout
                or weight.spec.source.shape != (width, hidden)):
            return None
    key = KernelKey(qkv.backend, 'gdn_inputs', qkv.spec.quant_key, GDN_VERIFY_INPUTS_VARIANT)
    if not is_registered(key):
        return None
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)


WIDE_MIXER_ROWS = DENSE_WIDE_LEAST_ROWS  # From here on a residual mixer runs in its fused and wide kernels.


def _gdn_inputs_from_halves(
    weights, mixed_ptr, scratch, *, rows, hidden, qkv_width, core_width, heads, conv_weight_ptr, conv_state_ptr, stream,
    runtime,
) -> bool:
    """Launch all products of a recurrence layer's input from its FP16 image, if it has one and there are kernels.

    Those of q, k and v go through the convolution in the same launch.
    """

    half, stride = lookup_f16_rows(mixed_ptr, rows, hidden)
    if not half or hidden > register_tiles.WIDEST_REGISTER_K:
        return False
    convolve = _register_tiles(weights["attn_qkv"], "linear_conv", register_tiles.CONVOLVE_VARIANT, rows, hidden, qkv_width)
    gate = _register_tiles(weights["attn_gate"], "linear", register_tiles.REGISTER_TILES_VARIANT, rows, hidden, core_width)
    alpha, beta = weights["ssm_alpha"], weights["ssm_beta"]
    key = KernelKey(alpha.backend, "linear_pair", "f32", DENSE_F16_PAIR_VARIANT)
    if (convolve is None or gate is None or not is_registered(key) or heads % 8 or hidden % 64
            or any(w.spec.layout != LAYOUT_DENSE_F32 or w.spec.quant_key != "f32" for w in (alpha, beta))):
        return False
    launch = {"x_stride": stride, "runtime": runtime}
    with _beside(stream, runtime) as side:
        gate(half, weights["attn_gate"].allocation("raw").tensor.ptr, scratch.gate.ptr, rows, hidden, core_width,
             stream=side, **launch)
        resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
            half, alpha.allocation().tensor.ptr, beta.allocation().tensor.ptr, scratch.alpha.ptr, scratch.beta.ptr, rows,
            hidden, heads, stream=side, **launch)
    convolve(half, weights["attn_qkv"].allocation("raw").tensor.ptr, conv_weight_ptr, conv_state_ptr, scratch.qkv.ptr,
             scratch.conv.ptr, rows, hidden, qkv_width, stream=stream, **launch)
    _join(stream)
    return True


def try_qwen4_exp_gdn_coeff_pair(
    alpha, beta, x_ptr: int, alpha_ptr: int, beta_ptr: int,
    rows: int, hidden: int, heads: int, *, stream=0, runtime=None,
) -> bool:
    """Use the exact paired projection when its registered layout fits."""
    if (hidden, heads) != (2048, 32) or (rows != 1 and not 512 <= rows <= 4096):
        return False
    backend = getattr(alpha, "backend", None)
    if not backend or backend != getattr(beta, "backend", None):
        return False
    for weight in (alpha, beta):
        spec = getattr(weight, "spec", None)
        if (getattr(spec, "layout", None), getattr(spec, "quant_key", None)) != (LAYOUT_DENSE_F32, "f32"):
            return False
        if getattr(getattr(spec, "source", None), "shape", None) != (heads, hidden):
            return False
    key = KernelKey(backend, "linear_pair", "f32", QWEN4_GDN_COEFF_PAIR_VARIANT)
    if not is_registered(key):
        return False
    a_ptr, b_ptr = (w.allocation().tensor.ptr for w in (alpha, beta))
    if (x_ptr | a_ptr | b_ptr) & 15:
        return False
    resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
        x_ptr, a_ptr, b_ptr, alpha_ptr, beta_ptr, rows, stream=stream, runtime=runtime,
    )
    return True


def _qwen4_exp_layer_scope_contains(slot_path: str, scope: str | None) -> bool:
    """Does one weight's layer fall inside a ``"35-47"``/``"all"`` scope?

    The parser is shared by every layer-gated selector, so an empty or absent
    scope means "every layer" here. A selector whose absence means "off" owns
    that reading itself (see :func:`_qwen4_exp_gdn_peer_layer_allowed`), which
    keeps the parse and the gate from disagreeing.
    """

    parts = slot_path.split(".")
    if len(parts) <= 2 or parts[0] != "layers":
        return False
    try:
        layer = int(parts[1])
    except ValueError:
        return False
    raw = "" if scope is None else scope
    if raw in {"", "all"}:
        return True
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            low, high = token.split("-", 1)
            if int(low) <= layer <= int(high):
                return True
        elif int(token) == layer:
            return True
    return False


def _qwen4_exp_q4_iu8_layer_allowed(
    weights: Mapping[str, GGUFDeviceWeight], layers: str | None = None,
) -> bool:
    """Use the explicit plain-Q4 scope, with the original unbound default."""
    return _qwen4_exp_layer_scope_contains(
        weights['expert_gate'].spec.slot_path,
        '35-47' if layers is None else layers,
    )


def _qwen4_exp_q4_iu8_planes(planes: int | None = None) -> int:
    """Keep the explicit two-plane selector and unbound three-plane default."""
    return 2 if str(planes) == '2' else 3


def resolve_q4_iu8_planes(owner: Any) -> int:
    """Resolve the explicit owner plane count, defaulting to three planes."""
    return _qwen4_exp_q4_iu8_planes(getattr(owner, 'q4_iu8_planes', None))


@contextlib.contextmanager
def q4_iu8_planes(owner: Any, planes: int | None):
    """Bind plane selection and restore distinct or missing owner state."""
    missing = object()
    prior = [(target, getattr(target, 'q4_iu8_planes', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q4_iu8_planes = planes
        yield resolve_q4_iu8_planes(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q4_iu8_planes')
            else:
                target.q4_iu8_planes = value


def resolve_q4_iu8_risk_mult(owner: Any) -> float:
    """Resolve an owner multiplier, defaulting unbound calls to 4.0."""
    return _qwen4_exp_q4_iu8_risk_multiplier(getattr(owner, 'q4_iu8_risk_mult', None))


@contextlib.contextmanager
def q4_iu8_risk_mult(owner: Any, multiplier: float | None):
    """Bind a Q4 risk multiplier and restore distinct or missing owner state."""
    missing = object()
    prior = [(target, getattr(target, 'q4_iu8_risk_mult', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q4_iu8_risk_mult = multiplier
        yield resolve_q4_iu8_risk_mult(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q4_iu8_risk_mult')
            else:
                target.q4_iu8_risk_mult = value


def resolve_q5k_iu8_risk_mult(owner: Any) -> float:
    """Resolve the owner's Q5_K multiplier, defaulting to 16.0."""
    return _qwen4_exp_q5_k_iu8_risk_multiplier(getattr(owner, 'q5k_iu8_risk_mult', None))


def resolve_q51_iu8_risk_mult(owner: Any) -> float:
    """Resolve the owner's Q5_1 multiplier, defaulting to 16.0."""
    return _qwen4_exp_q51_iu8_risk_multiplier(getattr(owner, 'q51_iu8_risk_mult', None))


@contextlib.contextmanager
def q5k_iu8_risk_mult(owner: Any, multiplier: float | None):
    """Bind the owner and runner, restoring distinct or missing values."""
    _qwen4_exp_q5_k_iu8_risk_multiplier(multiplier)
    missing = object()
    prior = [(target, getattr(target, 'q5k_iu8_risk_mult', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q5k_iu8_risk_mult = multiplier
        yield resolve_q5k_iu8_risk_mult(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q5k_iu8_risk_mult')
            else:
                target.q5k_iu8_risk_mult = value


@contextlib.contextmanager
def q51_iu8_risk_mult(owner: Any, multiplier: float | None):
    """Bind the owner and runner, restoring distinct or missing values."""
    _qwen4_exp_q51_iu8_risk_multiplier(multiplier)
    missing = object()
    prior = [(target, getattr(target, 'q51_iu8_risk_mult', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q51_iu8_risk_mult = multiplier
        yield resolve_q51_iu8_risk_mult(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q51_iu8_risk_mult')
            else:
                target.q51_iu8_risk_mult = value


def resolve_q4_iu8_layers(owner: Any) -> str:
    """Resolve a plain-Q4 layer scope without treating an empty scope as absent."""
    layers = getattr(owner, 'q4_iu8_layers', None)
    return '35-47' if layers is None else layers


@contextlib.contextmanager
def q4_iu8_layers(owner: Any, layers: str | None):
    """Bind a plain-Q4 scope, restoring missing and distinct owner values."""
    missing = object()
    prior = [(target, getattr(target, 'q4_iu8_layers', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q4_iu8_layers = layers
        yield resolve_q4_iu8_layers(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q4_iu8_layers')
            else:
                target.q4_iu8_layers = value


#: The certified global layer scope of the GDN peer prefill owner. The
#: production plan publishes it on the owning runner (see
#: :func:`gdn_peer_prefill`); ``True`` restores it for a diagnostic arm.
GDN_PEER_CERTIFIED_SCOPE = ",".join(map(str, range(35, 48)))


def qwen4_exp_gdn_peer_prefill_selected(
    *, head_dim: int, published: str | None,
) -> bool:
    """Is the peer prefill owner in scope for this chunk's head width?

    Geometry and the published gate only. ``published`` is the owning runner's
    layer scope (see :func:`gdn_peer_prefill`), so an unbound runner or a plan
    that publishes no scope keeps the serial sigmoid owners. The layer test is
    :func:`_qwen4_exp_gdn_peer_layer_allowed`, and the columnwarp parent stays
    ahead of both inside its own gate.
    """

    return head_dim == 128 and bool(published)


def _qwen4_exp_gdn_peer_layer_allowed(
    weights: Mapping[str, GGUFDeviceWeight],
    *,
    published: str | None,
) -> bool:
    """Does this layer sit inside the peer owner's published scope?

    Unlike the shared parser, an empty or absent scope means "no layer": the
    published scope *is* the gate, so an unbound runner binds the serial owners
    rather than every layer.
    """

    if not published:
        return False
    return _qwen4_exp_layer_scope_contains(
        weights["attn_qkv"].spec.slot_path, published
    )


def resolve_gdn_colwarps_layers(owner: Any) -> str:
    """Resolve an owner's explicit scope, with all layers allowed when unbound."""
    published = getattr(owner, 'gdn_colwarps_layers', None)
    return 'all' if published is None else str(published)


def qwen4_exp_gdn_colwarps_layer_allowed(
    weight: GGUFDeviceWeight, *, published: str | None,
) -> bool:
    scope = 'all' if published is None else published
    return _qwen4_exp_layer_scope_contains(weight.spec.slot_path, scope)


@contextlib.contextmanager
def gdn_colwarps_layers(owner: Any, layers: str | None):
    """Bind a diagnostic layer scope on a generator and its current runner."""
    missing = object()
    targets = _gdn_colwarps_prefill_targets(owner)
    prior = [(target, getattr(target, 'gdn_colwarps_layers', missing))
             for target in targets]
    try:
        for target in targets:
            target.gdn_colwarps_layers = layers
        yield resolve_gdn_colwarps_layers(owner)
    finally:
        for target, previous in reversed(prior):
            if previous is missing:
                delattr(target, 'gdn_colwarps_layers')
            else:
                target.gdn_colwarps_layers = previous


def resolve_gdn_colwarps_prefill(owner: Any) -> bool:
    """The GDN columnwarp enablement gate the owner publishes.

    ``False`` for an unbound owner, so a direct caller and every plan that
    falls back to the strict binder run the serial owners. The gate only admits
    the tiled branch; the layer allowlist and the tile-16 admission decision
    stay at the dispatch.
    """

    return bool(getattr(owner, "gdn_colwarps_prefill", False))


def qwen4_exp_gdn_colwarps_prefill_selected(
    *, head_dim: int, published: bool,
) -> bool:
    """Does the tiled GDN prefill branch own this chunk?

    Geometry and the published gate only. ``published`` is the owning runner's
    decision (see :func:`gdn_colwarps_prefill`), so an unbound runner, the
    strict binder and every plan that falls back to it keep the serial owners.
    Which layers the branch serves is the separate
    owning runner's layer scope, and the tile-16
    admission decision still chooses the leaf inside an open gate.
    """

    return head_dim == 128 and bool(published)


@contextlib.contextmanager
def gdn_register_prefill(runner: Any, enabled: bool):
    """Bind register-state serial prefill on the owning diagnostic runner."""
    prior = getattr(runner, "gdn_register_prefill", False)
    runner.gdn_register_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.gdn_register_prefill = prior


def qwen4_exp_gdn_register_prefill_selected(
    *, backend: str, rows: int, num_k_heads: int, num_v_heads: int, head_dim: int,
    published: bool = False, variant: str | None = None,
) -> bool:
    if not published or rows < 2:
        return False
    geometry = (num_k_heads, num_v_heads, head_dim)
    if geometry == (16, 32, 128):
        if rows > 4096 or variant not in (GDN_PREFILL_NARROW_VARIANT, GDN_PREFILL_PRESCALE_VARIANT):
            return False
        if variant == GDN_PREFILL_PRESCALE_VARIANT:
            key = KernelKey(backend, "gdn_recurrence_norm_gate", "f32_state", variant)
            return is_registered(_qwen4_exp_gdn_prefill_key(
                KernelKey(backend, key.layer, key.quant, GDN_PREFILL_PARENT_VARIANT),
                rows=rows, num_k_heads=num_k_heads, num_v_heads=num_v_heads,
                head_dim=head_dim, variant=variant,
            ))
        required = GDN_PREFILL_NARROW_VARIANT
    elif geometry == (16, 48, 128):
        required = GDN_PREFILL_PARENT_VARIANT
    else:
        return False
    return is_registered(KernelKey(backend, "gdn_recurrence_norm_gate", "f32_state", required))


def qwen4_exp_gdn_tile16_prefill_selected(
    *,
    rows: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
) -> bool:
    """Does the binding Hk16/Hv48/D128 envelope fit the tile-16 owner?

    Geometry only. Which owner serves the chunk is the owning runner's
    ``gdn_tile16_prefill`` decision (see :func:`gdn_tile16_prefill`), so a
    diagnostic arm binds the columnwarp parent on the runner it measures
    instead of writing a process-wide switch. Non-envelope shapes keep that
    parent either way, and the serial strict route stays registered below both.
    """

    return (
        rows >= 16
        and num_k_heads == 16
        and num_v_heads in (32, 48)
        and head_dim == 128
    )


def qwen4_exp_gdn_tile16_owner_admitted(
    *,
    rows: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    supports_any_rows: bool,
    enabled: bool = True,
) -> bool:
    """Does the tile-16 branch own this chunk, or the columnwarp parent?

    The envelope predicate covers the tile-16 bodies, which need at least 16
    rows. A row-split owner serves any width from two rows up, so it also takes
    verifier and small-batch chunks where the columnwarp parent costs 147 us per
    layer at four rows. ``enabled`` is the owning runner's decision: False
    leaves every shape to that parent, including the row-split widths.
    """

    if not enabled:
        return False
    if qwen4_exp_gdn_tile16_prefill_selected(
        rows=rows,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
    ):
        return True
    return rows >= 2 and head_dim == 128 and bool(supports_any_rows)


def stage_qwen4_exp_ple_rows(
    staging: object,
    rows: Sequence[Sequence[int]],
    *,
    hidden: int,
) -> np.ndarray:
    """Gather one prompt chunk into a single owned PLE row matrix."""

    width = int(hidden)
    if width <= 0:
        raise ValueError("PLE hidden width must be positive")
    count = len(rows)
    if count == 0:
        return np.empty((0, width), dtype=np.float32)
    indices = np.asarray(rows, dtype=np.int64)
    if indices.ndim != 2 or indices.shape[0] != count:
        raise ValueError("PLE prompt row indices must have shape [rows, heads]")
    staged = np.asarray(staging.stage(indices.reshape(-1)), dtype=np.float32)
    if staged.size != count * width:
        raise ValueError("PLE staged values do not match prompt rows × hidden")
    # The result aliases the active pinned ring buffer until the next stage().
    # The sole runtime consumer performs its synchronous H2D copy immediately.
    return staged.reshape(count, width)


@dataclass(frozen=True)
class Qwen4ExpHostQSAIndexSnapshot:
    raw_keys: np.ndarray
    count: int


@dataclass
class Qwen4ExpHostQSAIndexState:
    raw_keys: np.ndarray
    compression_ratio: int
    block_budget: int
    count: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        capacity: int,
        index_dim: int,
        compression_ratio: int,
        block_budget: int,
    ) -> "Qwen4ExpHostQSAIndexState":
        if capacity <= 0 or index_dim <= 0:
            raise ValueError("QSA index capacity and dimension must be positive")
        if compression_ratio <= 0 or block_budget <= 0:
            raise ValueError("QSA compression ratio and budget must be positive")
        return cls(
            np.empty((capacity, index_dim), dtype=np.float32),
            int(compression_ratio),
            int(block_budget),
        )

    @property
    def capacity(self) -> int:
        return int(self.raw_keys.shape[0])

    @property
    def index_dim(self) -> int:
        return int(self.raw_keys.shape[1])

    def append(self, key: object, *, position: int) -> None:
        if int(position) != self.count:
            raise ValueError("QSA index position must equal contiguous count")
        if self.count >= self.capacity:
            raise ValueError("QSA index capacity exceeded")
        value = np.asarray(key, dtype=np.float32)
        if value.shape != (self.index_dim,):
            raise ValueError("QSA index key must have shape [index_dim]")
        self.raw_keys[self.count] = value
        self.count += 1

    def snapshot(self) -> Qwen4ExpHostQSAIndexSnapshot:
        return Qwen4ExpHostQSAIndexSnapshot(self.raw_keys[: self.count].copy(), self.count)

    def restore(self, snapshot: Qwen4ExpHostQSAIndexSnapshot) -> None:
        if snapshot.count < 0 or snapshot.count > self.capacity:
            raise ValueError("QSA index snapshot count exceeds capacity")
        if snapshot.raw_keys.shape != (snapshot.count, self.index_dim):
            raise ValueError("QSA index snapshot shape mismatch")
        self.raw_keys[: snapshot.count] = snapshot.raw_keys
        self.count = int(snapshot.count)

    def select(
        self,
        prepared_query: object,
        *,
        query_position: int,
        key_norm_weight: object,
        rotary_dim: int,
        theta: float,
        eps: float = 1e-6,
    ) -> QSASelection:
        if self.count <= 0 or int(query_position) != self.count - 1:
            raise ValueError("QSA query position must identify the latest index key")
        pooled = qsa_prepare_index_keys(
            self.raw_keys[: self.count],
            np.arange(self.count, dtype=np.int64),
            key_norm_weight,
            compression_ratio=self.compression_ratio,
            rotary_dim=rotary_dim,
            theta=theta,
            eps=eps,
        )
        query = np.asarray(prepared_query, dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self.index_dim:
            raise ValueError("prepared QSA query must have shape [heads, index_dim]")
        scores = qsa_index_scores(query[None], pooled.keys)
        return qsa_select_positions(
            scores,
            pooled.block_starts,
            query_positions=[query_position],
            available_positions=np.arange(self.count),
            compression_ratio=self.compression_ratio,
            block_budget=self.block_budget,
        )


@dataclass(frozen=True)
class Qwen4ExpDecodeStateSnapshot:
    buffers: Mapping[str, np.ndarray]


@dataclass
class Qwen4ExpDecodeStateDeviceSnapshot:
    buffers: Mapping[str, DeviceBuffer]
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate_like(
        cls, state: "Qwen4ExpDecodeState"
    ) -> "Qwen4ExpDecodeStateDeviceSnapshot":
        state._require_open()
        buffers: dict[str, DeviceBuffer] = {}
        try:
            for name, source in state.owned_buffers.items():
                buffers[name] = malloc(source.nbytes, runtime=state.runtime)
        except Exception:
            for buffer in reversed(tuple(buffers.values())):
                free(buffer, runtime=state.runtime)
            raise
        return cls(MappingProxyType(buffers), state.runtime)

    @property
    def nbytes_by_owner(self) -> Mapping[str, int]:
        return MappingProxyType({
            name: buffer.nbytes for name, buffer in self.buffers.items()
        })

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(tuple(self.buffers.values())):
            free(buffer, runtime=self.runtime)
        self.closed = True


@dataclass
class Qwen4ExpDecodeState:
    gdn_matrix: DeviceBuffer
    gdn_conv: DeviceBuffer
    ple_conv: DeviceBuffer
    residual: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        gdn_layers: int,
        gdn_value_heads: int,
        gdn_head_dim: int,
        gdn_conv_channels: int,
        gdn_conv_kernel: int,
        residual_branches: int,
        hidden: int,
        ple_conv_kernel: int,
        ple_dilation: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpDecodeState":
        dimensions = (
            gdn_layers,
            gdn_value_heads,
            gdn_head_dim,
            gdn_conv_channels,
            gdn_conv_kernel,
            residual_branches,
            hidden,
            ple_conv_kernel,
            ple_dilation,
        )
        if any(int(value) <= 0 for value in dimensions):
            raise ValueError("Qwen4Exp state dimensions must be positive")
        active_runtime = runtime or get_hip_runtime()
        sizes = (
            gdn_layers * gdn_value_heads * gdn_head_dim * gdn_head_dim * 4,
            gdn_layers * gdn_conv_kernel * gdn_conv_channels * 4,
            (ple_conv_kernel - 1) * ple_dilation * residual_branches * hidden * 4,
            residual_branches * hidden * 2,
        )
        buffers: list[DeviceBuffer] = []
        try:
            for size in sizes:
                buffers.append(malloc(size, runtime=active_runtime))
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        state = cls(*buffers, runtime=active_runtime)
        state.zero()
        return state

    @property
    def owned_buffers(self) -> Mapping[str, DeviceBuffer]:
        return MappingProxyType(
            {
                "gdn_matrix": self.gdn_matrix,
                "gdn_conv": self.gdn_conv,
                "ple_conv": self.ple_conv,
                "residual": self.residual,
            }
        )

    @property
    def nbytes_by_owner(self) -> Mapping[str, int]:
        return MappingProxyType(
            {name: buffer.nbytes for name, buffer in self.owned_buffers.items()}
        )

    def zero(self) -> None:
        self._require_open()
        for buffer in self.owned_buffers.values():
            self.runtime.memset(buffer.ptr, 0, buffer.nbytes)

    def device_snapshot(
        self,
        snapshot: Qwen4ExpDecodeStateDeviceSnapshot | None = None,
    ) -> Qwen4ExpDecodeStateDeviceSnapshot:
        self._require_open()
        if snapshot is None:
            snapshot = Qwen4ExpDecodeStateDeviceSnapshot.allocate_like(self)
        elif snapshot.closed:
            raise RuntimeError("Qwen4Exp device state snapshot is closed")
        elif snapshot.nbytes_by_owner != self.nbytes_by_owner:
            raise ValueError("Qwen4Exp reusable device snapshot shape does not match")
        for name, source in self.owned_buffers.items():
            self.runtime.memcpy(
                snapshot.buffers[name].ptr,
                source.ptr,
                source.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        return snapshot

    def restore_device_snapshot(
        self, snapshot: Qwen4ExpDecodeStateDeviceSnapshot
    ) -> None:
        self._require_open()
        if snapshot.closed:
            raise RuntimeError("Qwen4Exp device state snapshot is closed")
        if set(snapshot.buffers) != set(self.owned_buffers):
            raise ValueError("Qwen4Exp device state snapshot owner set does not match")
        for name, destination in self.owned_buffers.items():
            source = snapshot.buffers[name]
            if source.nbytes != destination.nbytes:
                raise ValueError(
                    f"Qwen4Exp device state snapshot size mismatch for {name}"
                )
            self.runtime.memcpy(
                destination.ptr,
                source.ptr,
                destination.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )

    def snapshot(self) -> Qwen4ExpDecodeStateSnapshot:
        self._require_open()
        buffers: dict[str, np.ndarray] = {}
        for name, buffer in self.owned_buffers.items():
            host = np.empty(buffer.nbytes, dtype=np.uint8)
            copy_device_to_host(host_array_ptr(host), buffer, runtime=self.runtime)
            buffers[name] = host
        return Qwen4ExpDecodeStateSnapshot(MappingProxyType(buffers))

    def restore(self, snapshot: Qwen4ExpDecodeStateSnapshot) -> None:
        self._require_open()
        if set(snapshot.buffers) != set(self.owned_buffers):
            raise ValueError("Qwen4Exp state snapshot owner set does not match")
        for name, buffer in self.owned_buffers.items():
            host = np.ascontiguousarray(snapshot.buffers[name], dtype=np.uint8)
            if host.nbytes != buffer.nbytes:
                raise ValueError(f"Qwen4Exp state snapshot size mismatch for {name}")
            copy_host_array_to_device(buffer, host, runtime=self.runtime)

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(tuple(self.owned_buffers.values())):
            free(buffer, runtime=self.runtime)
        self.closed = True

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp decode state is closed")


@dataclass
class Qwen4ExpDenseAttentionState:
    key_cache: DeviceBuffer
    value_cache: DeviceBuffer
    block_table: DeviceBuffer
    position: DeviceBuffer
    context: DeviceBuffer
    append_spans: KVLiveSpans
    decode_spans: KVLiveSpans
    block_host: np.ndarray
    position_host: np.ndarray
    context_host: np.ndarray
    block_size: int
    max_positions: int
    runtime: HipRuntime
    closed: bool = False
    owns_position_context: bool = True
    kv_storage: str = "bf16"
    owns_cache: bool = True

    @classmethod
    def allocate(
        cls,
        *,
        max_positions: int,
        block_size: int,
        kv_heads: int,
        head_dim: int,
        runtime: HipRuntime | None = None,
        position_view: DeviceBuffer | None = None,
        context_view: DeviceBuffer | None = None,
        kv_storage: str = "bf16",
        cache: tuple[DeviceBuffer, DeviceBuffer] | None = None,
    ) -> "Qwen4ExpDenseAttentionState":
        """``cache`` is room for the keys and the values that belongs to somebody else, who keeps and frees it."""

        if max_positions <= 0 or block_size <= 0 or kv_heads <= 0 or head_dim <= 0:
            raise ValueError("attention state dimensions must be positive")
        active_runtime = runtime or get_hip_runtime()
        blocks = (max_positions + block_size - 1) // block_size
        block_host = np.arange(blocks, dtype=np.int32)
        position_host = np.zeros(1, dtype=np.int64)
        context_host = np.ones(1, dtype=np.int64)
        buffers: list[DeviceBuffer] = []
        try:
            cache_bytes = blocks * block_size * kv_token_bytes(kv_storage, kv_heads, head_dim)
            if cache is None:
                key_cache = malloc(cache_bytes, runtime=active_runtime)
                buffers.append(key_cache)
                value_cache = malloc(cache_bytes, runtime=active_runtime)
                buffers.append(value_cache)
            else:
                key_cache, value_cache = cache
                if key_cache.nbytes != cache_bytes or value_cache.nbytes != cache_bytes:
                    raise ValueError("a lent K/V cache must have room for exactly these positions")
            block_table = malloc(block_host.nbytes, runtime=active_runtime)
            buffers.append(block_table)
            owns_position_context = True
            if position_view is None or context_view is None:
                position = malloc(position_host.nbytes, runtime=active_runtime)
                buffers.append(position)
                context = malloc(context_host.nbytes, runtime=active_runtime)
                buffers.append(context)
            else:
                if (
                    position_view.nbytes != position_host.nbytes
                    or context_view.nbytes != context_host.nbytes
                ):
                    raise ValueError(
                        "external QSA position/context views must be 8-byte int64 slots"
                    )
                position = position_view
                context = context_view
                owns_position_context = False
            copy_host_array_to_device(block_table, block_host, runtime=active_runtime)
            copy_host_array_to_device(position, position_host, runtime=active_runtime)
            copy_host_array_to_device(context, context_host, runtime=active_runtime)
            active_runtime.memset(key_cache.ptr, 0, key_cache.nbytes)
            active_runtime.memset(value_cache.ptr, 0, value_cache.nbytes)
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        device = Device("hip", 0)
        block_tensor = Tensor.from_handle(
            block_table.ptr, block_host.shape, DType.INT32, device
        )
        position_tensor = Tensor.from_handle(
            position.ptr, position_host.shape, DType.INT64, device
        )
        context_tensor = Tensor.from_handle(
            context.ptr, context_host.shape, DType.INT64, device
        )
        append_spans = KVLiveSpans.paged_uniform(
            block_table=block_tensor,
            live_counts=position_tensor,
            max_live_count=max_positions - 1,
            storage_dtype=kv_storage_dtype(kv_storage),
        )
        decode_spans = KVLiveSpans.paged_uniform(
            block_table=block_tensor,
            live_counts=context_tensor,
            max_live_count=max_positions,
            storage_dtype=kv_storage_dtype(kv_storage),
        )
        return cls(
            key_cache, value_cache, block_table, position, context,
            append_spans, decode_spans, block_host, position_host, context_host,
            block_size, max_positions, active_runtime,
            owns_position_context=owns_position_context,
            kv_storage=kv_storage,
            owns_cache=cache is None,
        )

    def written_cache_bytes(self) -> int:
        """Bytes of K/V storage that may hold data from the current request.

        Clearing K/V to the full allocated capacity costs time proportional to
        capacity rather than to work done, so at native capacity a short request
        pays to clear storage it never touched (RT-4: 29.182 ms at 128K, 99.6%
        wasted).  This returns the exact bound instead.

        Writes only ever occur below ``position``, so everything at or above
        ``round_up(position, block_size)`` has never been written and is already
        zero - either from the allocation memset or from an earlier bounded clear.
        Rounding up to a whole block is REQUIRED rather than conservative: the
        final partial block does contain written bytes.

        ``position_host`` is host-resident, so this needs no device read.
        """
        written = int(self.position_host[0])
        if written <= 0:
            return 0
        blocks = int(self.block_host.size)
        if blocks <= 0 or self.block_size <= 0:
            return 0
        bytes_per_block = self.key_cache.nbytes // blocks
        written_blocks = (written + self.block_size - 1) // self.block_size
        return min(written_blocks * bytes_per_block, self.key_cache.nbytes)

    def clear_written_cache(self) -> None:
        """Zero only the K/V storage this request could have written.

        Equivalent to clearing the full capacity by the invariant documented on
        :meth:`written_cache_bytes`, but proportional to work done.
        """
        bound = self.written_cache_bytes()
        if bound <= 0:
            return
        self.runtime.memset(self.key_cache.ptr, 0, bound)
        self.runtime.memset(self.value_cache.ptr, 0, bound)

    def set_position(self, value: int) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp attention state is closed")
        position = int(value)
        if not 0 <= position < self.max_positions:
            raise ValueError("attention position exceeds state capacity")
        self.position_host[0] = position
        self.context_host[0] = position + 1
        copy_host_array_to_device(
            self.position, self.position_host, runtime=self.runtime
        )
        copy_host_array_to_device(
            self.context, self.context_host, runtime=self.runtime
        )

    def close(self) -> None:
        if self.closed:
            return
        owned: tuple[DeviceBuffer, ...] = (self.block_table,)
        if self.owns_cache:
            owned = (self.key_cache, self.value_cache, *owned)
        if self.owns_position_context:
            owned = owned + (self.position, self.context)
        for buffer in reversed(owned):
            free(buffer, runtime=self.runtime)
        self.closed = True


def qwen4_exp_ple_warm_mode() -> str:
    """Resolve the PLE page-cache warm mode: off, sync, or background."""

    raw = os.environ.get("HIPENGINE_QWEN4_EXP_PLE_WARM", "bg").strip().lower()
    if raw in {"", "0", "off", "false", "no"}:
        return "off"
    if raw in {"1", "sync", "true", "yes"}:
        return "sync"
    if raw in {"bg", "background"}:
        return "bg"
    raise ValueError(
        "HIPENGINE_QWEN4_EXP_PLE_WARM must be 0/off, 1/sync, or bg/background"
    )


def _qwen4_exp_bounded_kv_reset_enabled() -> bool:
    # RT-4: clear only the K/V bytes this request could have written instead of the
    # full allocated capacity.  Sound by the invariant on
    # ``Qwen4ExpDenseAttentionState.written_cache_bytes``: allocation zeroes the
    # whole cache and writes only ever land below ``position``, so bytes above the
    # bound are already zero.
    #
    # PROMOTED to default (2026-09-30).  Measured at 128K capacity: reset
    # 15.689/15.519 ms -> 1.133/1.741 ms, 14.17 ms saved per request, decode
    # identical in both regimes.  Exactness proven by parent parity on
    # ``scripts/qwen4exp_layer2_profile_gate.py``: production_baseline and
    # bounded_kv_reset produce an identical candidate_logits_sha256, with
    # identical strict hashes across the two runs showing the harness itself is
    # reproducible; the raw K/V buffers are byte-identical at all 12 attention
    # states across three arms (flag off, off, on).  Set
    # HIPENGINE_QWEN4_EXP_BOUNDED_KV_RESET=0 to restore the full-capacity clear
    # for rollback or bisection.
    return os.environ.get("HIPENGINE_QWEN4_EXP_BOUNDED_KV_RESET", "1") not in {
        "",
        "0",
        "false",
        "False",
    }


def _qwen4_exp_batched_position_enabled() -> bool:
    # Promoted (R7 wrapper-host route): one shared 192B H2D replaces the 24
    # per-layer 8B blocking set_position copies per decode step. Bit-exact
    # token streams; TG median -0.77 ms/token (~1.3%). Set
    # HIPENGINE_QWEN4_EXP_BATCHED_POSITION=0 to restore per-layer copies.
    return os.environ.get("HIPENGINE_QWEN4_EXP_BATCHED_POSITION", "1") != "0"


@dataclass
class Qwen4ExpQSAPrefillMetadata:
    block_tables: DeviceBuffer
    positions: DeviceBuffer
    context_counts: DeviceBuffer
    selected_positions: DeviceBuffer
    selected_counts: DeviceBuffer
    scores: DeviceBuffer
    block_tables_host: np.ndarray
    positions_host: np.ndarray
    context_counts_host: np.ndarray
    selected_positions_host: np.ndarray
    selected_counts_host: np.ndarray
    rows: int
    block_table_len: int
    selection_capacity: int
    score_blocks: int
    max_positions: int
    runtime: HipRuntime
    storage_dtype: DType = DType.BF16
    closed: bool = False
    _uploaded_contiguous: tuple[int, int] | None = None

    @classmethod
    def allocate(
        cls,
        attention_state: Qwen4ExpDenseAttentionState,
        *,
        rows: int,
        selection_capacity: int,
        score_blocks: int | None = None,
    ) -> "Qwen4ExpQSAPrefillMetadata":
        if attention_state.closed:
            raise RuntimeError("QSA prefill metadata requires an open attention state")
        count = int(rows)
        selected = int(selection_capacity)
        score_capacity = (
            attention_state.max_positions
            if score_blocks is None
            else int(score_blocks)
        )
        if count <= 0 or selected <= 0 or score_capacity <= 0:
            raise ValueError(
                "QSA prefill rows, selection capacity, and score blocks must be positive"
            )
        tables = np.ascontiguousarray(
            np.tile(attention_state.block_host, (count, 1)), dtype=np.int32
        )
        positions = np.zeros(count, dtype=np.int64)
        contexts = np.ones(count, dtype=np.int64)
        selected_positions = np.full((count, selected), -1, dtype=np.int64)
        selected_counts = np.zeros(count, dtype=np.int32)
        hosts = (tables, positions, contexts, selected_positions, selected_counts)
        buffers: list[DeviceBuffer] = []
        try:
            for host in hosts:
                buffer = malloc(host.nbytes, runtime=attention_state.runtime)
                buffers.append(buffer)
                copy_host_array_to_device(
                    buffer, host, runtime=attention_state.runtime
                )
            buffers.append(
                malloc(
                    count * score_capacity * DType.FP32.itemsize,
                    runtime=attention_state.runtime,
                )
            )
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=attention_state.runtime)
            raise
        return cls(
            *buffers,
            *hosts,
            count,
            int(attention_state.block_host.size),
            selected,
            score_capacity,
            attention_state.max_positions,
            attention_state.runtime,
            storage_dtype=attention_state.append_spans.storage_dtype,
        )

    def set_contiguous(self, start_position: int, rows: int) -> None:
        if self.closed:
            raise RuntimeError("QSA prefill metadata is closed")
        start = int(start_position)
        count = int(rows)
        if count <= 0 or count > self.rows:
            raise ValueError("active QSA prefill rows exceed metadata capacity")
        if start < 0 or start + count > self.max_positions:
            raise ValueError("QSA prefill positions exceed attention capacity")
        self.positions_host[:count] = np.arange(start, start + count, dtype=np.int64)
        self.context_counts_host[:count] = self.positions_host[:count] + 1
        self.selected_positions_host[:count] = -1
        self.selected_counts_host[:count] = 0
        # Layers share these read-only position planes. Selection buffers are
        # layer-local scratch, so their host reset above must still happen.
        if self._uploaded_contiguous == (start, count):
            return
        # A partial copy failure invalidates even the previous cached pair.
        self._uploaded_contiguous = None
        copy_host_array_to_device(
            self.positions,
            self.positions_host,
            count * np.dtype(np.int64).itemsize,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            self.context_counts,
            self.context_counts_host,
            count * np.dtype(np.int64).itemsize,
            runtime=self.runtime,
        )
        self._uploaded_contiguous = (start, count)

    def spans(self, *, start_row: int, rows: int, decode: bool) -> KVLiveSpans:
        if self.closed:
            raise RuntimeError("QSA prefill metadata is closed")
        start = int(start_row)
        count = int(rows)
        if start < 0 or count <= 0 or start + count > self.rows:
            raise ValueError("QSA prefill span slice is outside metadata rows")
        device = Device("hip", 0)
        table_offset = start * self.block_table_len * np.dtype(np.int32).itemsize
        live_buffer = self.context_counts if decode else self.positions
        live_offset = start * np.dtype(np.int64).itemsize
        return KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                self.block_tables.ptr + table_offset,
                (count, self.block_table_len),
                DType.INT32,
                device,
            ),
            live_counts=Tensor.from_handle(
                live_buffer.ptr + live_offset,
                (count,),
                DType.INT64,
                device,
            ),
            max_live_count=self.max_positions if decode else self.max_positions - 1,
            storage_dtype=self.storage_dtype,
        )

    def upload_selections(self, rows: int) -> None:
        count = int(rows)
        if count <= 0 or count > self.rows:
            raise ValueError("selection rows exceed QSA prefill metadata capacity")
        copy_host_array_to_device(
            self.selected_positions,
            self.selected_positions_host,
            count * self.selection_capacity * np.dtype(np.int64).itemsize,
            runtime=self.runtime,
        )
        copy_host_array_to_device(
            self.selected_counts,
            self.selected_counts_host,
            count * np.dtype(np.int32).itemsize,
            runtime=self.runtime,
        )

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (
                self.block_tables,
                self.positions,
                self.context_counts,
                self.selected_positions,
                self.selected_counts,
                self.scores,
            )
        ):
            free(buffer, runtime=self.runtime)
        self.closed = True


def _qsa_select_starts_host(
    scores: object,
    block_starts: object,
    *,
    budget: int,
) -> np.ndarray:
    """Exact host control ordering for QSA blocks: score descending, then start.

    Retained as the readable statement of the tie contract the device radix
    selector must match (``qsa_topk_expand_f32_i64`` compacts the lowest block
    indices at an exact threshold). No engine path selects it: the promoted
    route is the device selector, and the CPU reference
    (``qsa_select_positions``) is what the gates compare against.
    """

    score = np.asarray(scores, dtype=np.float32)
    starts = np.asarray(block_starts, dtype=np.int64)
    count = int(budget)
    if score.ndim != 1 or starts.shape != score.shape:
        raise ValueError("QSA scores and block starts must have the same 1D shape")
    if count <= 0 or count > score.size:
        raise ValueError("QSA selection budget must be in 1..block count")
    if not np.all(np.isfinite(score)):
        raise ValueError("QSA scores must be finite")
    ranking = np.lexsort((starts, -score))
    return np.sort(starts[ranking[:count]]).astype(np.int64)


@dataclass
class Qwen4ExpQSAIndexDeviceState:
    raw_keys: DeviceBuffer
    member_indices: DeviceBuffer
    block_starts: DeviceBuffer
    pooled_keys: DeviceBuffer
    scores: DeviceBuffer
    selected_starts: DeviceBuffer
    selected_count: DeviceBuffer
    query_position: DeviceBuffer
    selected_positions: DeviceBuffer
    member_host: np.ndarray
    scores_host: np.ndarray
    physical_positions_host: np.ndarray
    capacity: int
    index_heads: int
    index_dim: int
    compression_ratio: int
    block_budget: int
    runtime: HipRuntime
    count: int = 0
    pooled_count: int = 0
    closed: bool = False
    owns_keys: bool = True

    @classmethod
    def allocate(
        cls,
        *,
        attention_state: Qwen4ExpDenseAttentionState,
        index_heads: int,
        index_dim: int,
        compression_ratio: int,
        block_budget: int,
        runtime: HipRuntime | None = None,
        keys: tuple[DeviceBuffer, DeviceBuffer] | None = None,
    ) -> "Qwen4ExpQSAIndexDeviceState":
        """``keys`` is room for the raw and the pooled keys that belongs to somebody else, who keeps and frees it."""

        if attention_state.closed:
            raise RuntimeError("QSA index state requires an open attention state")
        active_runtime = runtime or attention_state.runtime
        if active_runtime is not attention_state.runtime:
            raise ValueError("runtime must match the mirrored attention state")
        heads = int(index_heads)
        dimension = int(index_dim)
        ratio = int(compression_ratio)
        budget = int(block_budget)
        if heads <= 0 or dimension <= 0 or ratio <= 0 or budget <= 0:
            raise ValueError("QSA index heads, dimension, ratio, and budget must be positive")
        capacity = int(attention_state.max_positions)
        complete_blocks = capacity // ratio
        if complete_blocks <= 0:
            raise ValueError("QSA index capacity must contain one complete block")
        logical_positions = np.arange(capacity, dtype=np.int64)
        logical_blocks = logical_positions // attention_state.block_size
        physical_positions = (
            attention_state.block_host[logical_blocks].astype(np.int64)
            * attention_state.block_size
            + logical_positions % attention_state.block_size
        )
        member_host = np.ascontiguousarray(
            physical_positions[: complete_blocks * ratio].reshape(complete_blocks, ratio),
            dtype=np.int32,
        )
        # Upload sources for the device buffers whose host mirrors were only
        # ever read by the retired host selection route. They stay locals so the
        # device buffers keep their initial contents (the stateful graph probe
        # snapshots and restores them).
        block_starts_init = np.arange(complete_blocks, dtype=np.int64) * ratio
        selected_starts_init = np.full(budget, -1, dtype=np.int64)
        selected_count_init = np.zeros(1, dtype=np.int32)
        query_position_init = np.zeros(1, dtype=np.int64)
        # ``scores_host`` is the retrieval gate's D2H target for its final score
        # row, so it stays a field even though no engine path reads it.
        scores_host = np.empty(complete_blocks, dtype=np.float32)
        sizes = (
            # Whole pages, as in the K/V cache, so a batch slot can use this buffer.
            int(attention_state.block_host.size) * attention_state.block_size
            * dimension * DType.FP32.itemsize,
            member_host.nbytes,
            block_starts_init.nbytes,
            complete_blocks * dimension * DType.FP32.itemsize,
            complete_blocks * DType.FP32.itemsize,
            selected_starts_init.nbytes,
            selected_count_init.nbytes,
            query_position_init.nbytes,
            (budget * ratio + ratio - 1) * DType.INT64.itemsize,
        )
        lent = {} if keys is None else {0: keys[0], 3: keys[1]}
        if any(buffer.nbytes != sizes[place] for place, buffer in lent.items()):
            raise ValueError("lent index keys must have room for exactly these positions")
        buffers: list[DeviceBuffer] = []
        owned: list[DeviceBuffer] = []
        try:
            for place, size in enumerate(sizes):
                if place in lent:
                    buffers.append(lent[place])
                    continue
                buffers.append(malloc(size, runtime=active_runtime))
                owned.append(buffers[-1])
            copy_host_array_to_device(buffers[1], member_host, runtime=active_runtime)
            copy_host_array_to_device(
                buffers[2], block_starts_init, runtime=active_runtime
            )
            copy_host_array_to_device(
                buffers[5], selected_starts_init, runtime=active_runtime
            )
            copy_host_array_to_device(
                buffers[6], selected_count_init, runtime=active_runtime
            )
            copy_host_array_to_device(
                buffers[7], query_position_init, runtime=active_runtime
            )
            active_runtime.memset(buffers[0].ptr, 0, buffers[0].nbytes)
        except Exception:
            for buffer in reversed(owned):
                free(buffer, runtime=active_runtime)
            raise
        return cls(
            *buffers,
            member_host,
            scores_host,
            physical_positions,
            capacity,
            heads,
            dimension,
            ratio,
            budget,
            active_runtime,
            owns_keys=keys is None,
        )

    @property
    def dense_equivalent_limit(self) -> int:
        return self.block_budget * self.compression_ratio + self.compression_ratio - 1

    def append(self, raw_key_ptr: int, *, position: int, stream: int = 0) -> None:
        if self.closed:
            raise RuntimeError("QSA index state is closed")
        logical = int(position)
        if logical != self.count:
            raise ValueError("QSA index position must equal contiguous count")
        if logical >= self.capacity:
            raise ValueError("QSA index capacity exceeded")
        physical = int(self.physical_positions_host[logical])
        self.runtime.memcpy_async(
            self.raw_keys.ptr + physical * self.index_dim * DType.FP32.itemsize,
            int(raw_key_ptr),
            self.index_dim * DType.FP32.itemsize,
            HipMemcpyKind.DEVICE_TO_DEVICE,
            int(stream),
        )
        self.count += 1

    def append_device_position(
        self,
        raw_key_ptr: int,
        *,
        position_ptr: int,
        block_table_ptr: int,
        block_size: int,
        block_table_len: int,
        stream: int = 0,
    ) -> None:
        """Append one raw key at a request-owned device position.

        This exact graph primitive intentionally leaves the host ``count``
        mirror unchanged; the graph owner advances that mirror after replay.
        """

        if self.closed:
            raise RuntimeError("QSA index state is closed")
        qwen4_exp_qsa_scatter_index_key_device_position_f32(
            int(raw_key_ptr),
            self.raw_keys.ptr,
            int(block_table_ptr),
            int(position_ptr),
            int(block_size),
            int(block_table_len),
            self.index_dim,
            stream=int(stream),
            runtime=self.runtime,
        )

    def append_rows(
        self,
        raw_keys_ptr: int,
        *,
        start_position: int,
        rows: int,
        block_table_ptr: int,
        block_size: int,
        stream: int = 0,
    ) -> None:
        if self.closed:
            raise RuntimeError("QSA index state is closed")
        start = int(start_position)
        count = int(rows)
        if start != self.count:
            raise ValueError("QSA index row start must equal contiguous count")
        if count <= 0 or start + count > self.capacity:
            raise ValueError("QSA index row append exceeds state capacity")
        qwen4_exp_qsa_scatter_index_keys_f32(
            int(raw_keys_ptr),
            self.raw_keys.ptr,
            int(block_table_ptr),
            start,
            count,
            int(block_size),
            self.index_dim,
            stream=int(stream),
            runtime=self.runtime,
        )
        self.count += count

    def prepare_complete_blocks(
        self,
        blocks: int,
        *,
        key_norm_weight_ptr: int,
        rotary_dim: int,
        theta: float,
        eps: float = 1e-6,
        stream: int = 0,
    ) -> None:
        """Append only newly completed normalized/RoPE index-key blocks."""

        if self.closed:
            raise RuntimeError("QSA index state is closed")
        complete = int(blocks)
        maximum = self.capacity // self.compression_ratio
        if complete < 0 or complete > maximum:
            raise ValueError("QSA complete-block count exceeds index capacity")
        first = self.pooled_count
        if complete <= first:
            return
        count = complete - first
        qwen4_exp_qsa_pool_norm_rope_f32(
            self.raw_keys.ptr,
            self.member_indices.ptr
            + first * self.compression_ratio * DType.INT32.itemsize,
            self.block_starts.ptr + first * DType.INT64.itemsize,
            int(key_norm_weight_ptr),
            self.pooled_keys.ptr + first * self.index_dim * DType.FP32.itemsize,
            count,
            self.compression_ratio,
            self.index_dim,
            rotary_dim,
            theta,
            eps,
            stream=stream,
            runtime=self.runtime,
        )
        self.pooled_count = complete

    def select_positions_device(
        self,
        prepared_query_ptr: int,
        *,
        query_position: int,
        output_positions_ptr: int | None = None,
        output_count_ptr: int | None = None,
        key_norm_weight_ptr: int,
        rotary_dim: int,
        theta: float,
        eps: float = 1e-6,
        stream: int = 0,
    ) -> int:
        """Score and select entirely on device with strict tie/order semantics."""

        if self.closed:
            raise RuntimeError("QSA index state is closed")
        position = int(query_position)
        if position < 0 or position >= self.count:
            raise ValueError("QSA query position must identify an appended index key")
        blocks = (position + 1) // self.compression_ratio
        if blocks <= self.block_budget:
            raise ValueError("native QSA selection requires more blocks than the budget")
        self.prepare_complete_blocks(
            blocks,
            key_norm_weight_ptr=key_norm_weight_ptr,
            rotary_dim=rotary_dim,
            theta=theta,
            eps=eps,
            stream=stream,
        )
        qwen4_exp_qsa_score_f32(
            int(prepared_query_ptr),
            self.pooled_keys.ptr,
            self.scores.ptr,
            1,
            blocks,
            self.index_heads,
            self.index_dim,
            stream=stream,
            runtime=self.runtime,
        )
        positions_ptr = (
            self.selected_positions.ptr
            if output_positions_ptr is None
            else int(output_positions_ptr)
        )
        count_ptr = (
            self.selected_count.ptr
            if output_count_ptr is None
            else int(output_count_ptr)
        )
        qwen4_exp_qsa_topk_expand_f32_i64(
            self.scores.ptr,
            positions_ptr,
            count_ptr,
            blocks,
            position,
            self.compression_ratio,
            self.block_budget,
            stream=stream,
            runtime=self.runtime,
        )
        tail = position + 1 - blocks * self.compression_ratio
        return self.block_budget * self.compression_ratio + tail

    def select(
        self,
        prepared_query_ptr: int,
        *,
        query_position: int,
        key_norm_weight_ptr: int,
        rotary_dim: int,
        theta: float,
        eps: float = 1e-6,
        stream: int = 0,
    ) -> tuple[int, DeviceBuffer]:
        position = int(query_position)
        if position != self.count - 1:
            raise ValueError("QSA query position must identify the latest index key")
        selected_count = self.select_positions_device(
            prepared_query_ptr,
            query_position=position,
            key_norm_weight_ptr=key_norm_weight_ptr,
            rotary_dim=rotary_dim,
            theta=theta,
            eps=eps,
            stream=stream,
        )
        return selected_count, self.selected_positions

    def restore_count(self, count: int) -> None:
        if self.closed:
            raise RuntimeError("QSA index state is closed")
        restored = int(count)
        if restored < 0 or restored > self.capacity:
            raise ValueError("QSA index restore count exceeds capacity")
        self.count = restored
        # Dense rows append raw keys without preparing pooled blocks. Restoring
        # a cursor cannot make those uncomputed blocks valid; sparse selection
        # prepares the missing suffix when it is first needed.
        self.pooled_count = min(self.pooled_count, restored // self.compression_ratio)

    def reset(self) -> None:
        self.restore_count(0)

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (
                *((self.raw_keys, self.pooled_keys) if self.owns_keys else ()),
                self.member_indices,
                self.block_starts,
                self.scores,
                self.selected_starts,
                self.selected_count,
                self.query_position,
                self.selected_positions,
            )
        ):
            free(buffer, runtime=self.runtime)
        self.closed = True


@dataclass(frozen=True)
class Qwen4ExpGRDeviceWeights:
    norm_weight_ptr: int
    down: GGUFDeviceWeight
    up: GGUFDeviceWeight
    inject: GGUFDeviceWeight | None


@dataclass(frozen=True)
class Qwen4ExpGDNMixerDeviceWeights:
    projections: Mapping[str, GGUFDeviceWeight]
    conv_weight_ptr: int
    dt_bias_ptr: int
    a_ptr: int
    norm_weight_ptr: int


@dataclass(frozen=True)
class Qwen4ExpQSAMixerDeviceWeights:
    projections: Mapping[str, GGUFDeviceWeight]
    q_norm_weight_ptr: int
    k_norm_weight_ptr: int
    index_q_norm_weight_ptr: int = 0
    index_k_norm_weight_ptr: int = 0


@dataclass(frozen=True)
class Qwen4ExpQSALayerDeviceWeights:
    attention_gr: Qwen4ExpGRDeviceWeights
    mixer: Qwen4ExpQSAMixerDeviceWeights
    ffn_gr: Qwen4ExpGRDeviceWeights
    moe: Mapping[str, GGUFDeviceWeight]
    layer_id: int = -1
    layer_type: str = "qsa"
    qsa_state_index: int = -1


@dataclass(frozen=True)
class Qwen4ExpGDNLayerDeviceWeights:
    attention_gr: Qwen4ExpGRDeviceWeights
    mixer: Qwen4ExpGDNMixerDeviceWeights
    ffn_gr: Qwen4ExpGRDeviceWeights
    moe: Mapping[str, GGUFDeviceWeight]
    layer_id: int = -1
    layer_type: str = "gdn"
    gdn_state_index: int = -1
    has_ple: bool = False


@dataclass
class Qwen4ExpQSAScratch:
    q_projected: DeviceBuffer
    key_projected: DeviceBuffer
    value_projected: DeviceBuffer
    index_q_projected: DeviceBuffer
    index_k_projected: DeviceBuffer
    index_query: DeviceBuffer
    query: DeviceBuffer
    key: DeviceBuffer
    gate: DeviceBuffer
    context: DeviceBuffer
    gated: DeviceBuffer
    output: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        hidden: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        index_heads: int = 1,
        index_dim: int = 1,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpQSAScratch":
        dimensions = (rows, hidden, query_heads, kv_heads, head_dim, index_heads, index_dim)
        if any(int(value) <= 0 for value in dimensions):
            raise ValueError("Qwen4Exp QSA scratch dimensions must be positive")
        active_runtime = runtime or get_hip_runtime()
        q_width = query_heads * head_dim
        kv_width = kv_heads * head_dim
        elements = (
            rows * q_width * 2,
            rows * kv_width,
            rows * kv_width,
            rows * index_heads * index_dim,
            rows * index_dim,
            rows * index_heads * index_dim,
            rows * q_width,
            rows * kv_width,
            rows * q_width,
            rows * q_width,
            rows * q_width,
            rows * hidden,
        )
        buffers: list[DeviceBuffer] = []
        try:
            for count in elements:
                buffers.append(malloc(count * 4, runtime=active_runtime))
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(*buffers, runtime=active_runtime)

    def ordered_attention_scratch(
        self, *, query_heads: int, selected_count: int
    ) -> tuple[DeviceBuffer, DeviceBuffer]:
        if self.closed:
            raise RuntimeError("Qwen4Exp QSA scratch is closed")
        required = int(query_heads) * int(selected_count) * DType.FP32.itemsize
        if required <= 0:
            raise ValueError("ordered attention scratch dimensions must be positive")
        scores = getattr(self, "ordered_scores", None)
        coefficients = getattr(self, "ordered_coefficients", None)
        if scores is None or scores.nbytes < required:
            if scores is not None:
                free(scores, runtime=self.runtime)
                free(coefficients, runtime=self.runtime)
            scores = malloc(required, runtime=self.runtime)
            coefficients = malloc(2 * required, runtime=self.runtime)
            self.ordered_scores = scores
            self.ordered_coefficients = coefficients
        return scores, coefficients

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (
                self.q_projected, self.key_projected, self.value_projected,
                self.index_q_projected, self.index_k_projected, self.index_query,
                self.query, self.key, self.gate, self.context, self.gated, self.output,
            )
        ):
            free(buffer, runtime=self.runtime)
        for lazy_key in (
            "flash_k_scratch", "flash_v_scratch", "ordered_scores",
            "wmma_k_f16", "wmma_v_f16", "wmma_mask",
            "ordered_coefficients",
        ):
            lazy = getattr(self, lazy_key, None)
            if lazy is not None:
                free(lazy, runtime=self.runtime)
                setattr(self, lazy_key, None)
        self.closed = True


@dataclass
class Qwen4ExpQSALayerScratch:
    attention_gr: Qwen4ExpGRScratch
    qsa: Qwen4ExpQSAScratch
    ffn_gr: Qwen4ExpGRScratch
    moe: Qwen4ExpMoEScratch
    after_attention: DeviceBuffer
    output: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        branches: int,
        hidden: int,
        low_rank: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        ffn: int,
        experts: int,
        top_k: int,
        index_heads: int = 1,
        index_dim: int = 1,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpQSALayerScratch":
        active_runtime = runtime or get_hip_runtime()
        owners: list[object] = []
        try:
            attention_gr = Qwen4ExpGRScratch.allocate(
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                runtime=active_runtime,
            )
            owners.append(attention_gr)
            qsa = Qwen4ExpQSAScratch.allocate(
                rows=rows, hidden=hidden, query_heads=query_heads,
                kv_heads=kv_heads, head_dim=head_dim,
                index_heads=index_heads, index_dim=index_dim, runtime=active_runtime,
            )
            owners.append(qsa)
            ffn_gr = Qwen4ExpGRScratch.allocate(
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                runtime=active_runtime,
            )
            owners.append(ffn_gr)
            moe = Qwen4ExpMoEScratch.allocate(
                rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
                runtime=active_runtime,
            )
            owners.append(moe)
            after_attention = malloc(rows * branches * hidden * 2, runtime=active_runtime)
            owners.append(after_attention)
            output = malloc(rows * branches * hidden * 2, runtime=active_runtime)
            owners.append(output)
        except Exception:
            for owner in reversed(owners):
                close = getattr(owner, "close", None)
                if callable(close):
                    close()
                else:
                    free(owner, runtime=active_runtime)
            raise
        return cls(
            attention_gr, qsa, ffn_gr, moe,
            after_attention, output, active_runtime,
        )

    def close(self) -> None:
        if self.closed:
            return
        free(self.output, runtime=self.runtime)
        free(self.after_attention, runtime=self.runtime)
        self.moe.close()
        self.ffn_gr.close()
        self.qsa.close()
        self.attention_gr.close()
        self.closed = True


@dataclass
class Qwen4ExpGDNScratch:
    qkv: DeviceBuffer
    gate: DeviceBuffer
    alpha: DeviceBuffer
    beta: DeviceBuffer
    conv: DeviceBuffer
    core: DeviceBuffer
    output: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        qkv_width: int,
        core_width: int,
        scalar_width: int,
        hidden: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpGDNScratch":
        dimensions = (rows, qkv_width, core_width, scalar_width, hidden)
        if any(int(value) <= 0 for value in dimensions):
            raise ValueError("Qwen4Exp GDN scratch dimensions must be positive")
        active_runtime = runtime or get_hip_runtime()
        elements = (
            rows * qkv_width,
            rows * core_width,
            rows * scalar_width,
            rows * scalar_width,
            rows * qkv_width,
            rows * core_width,
            rows * hidden,
        )
        buffers: list[DeviceBuffer] = []
        try:
            for count in elements:
                buffers.append(malloc(count * 4, runtime=active_runtime))
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(*buffers, runtime=active_runtime)

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (self.qkv, self.gate, self.alpha, self.beta, self.conv, self.core, self.output)
        ):
            free(buffer, runtime=self.runtime)
        self.closed = True


@dataclass
class Qwen4ExpGDNLayerScratch:
    attention_gr: Qwen4ExpGRScratch
    gdn: Qwen4ExpGDNScratch
    ffn_gr: Qwen4ExpGRScratch
    moe: Qwen4ExpMoEScratch
    after_attention: DeviceBuffer
    output: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        branches: int,
        hidden: int,
        low_rank: int,
        qkv_width: int,
        core_width: int,
        scalar_width: int,
        ffn: int,
        experts: int,
        top_k: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpGDNLayerScratch":
        active_runtime = runtime or get_hip_runtime()
        owners: list[object] = []
        try:
            attention_gr = Qwen4ExpGRScratch.allocate(
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                runtime=active_runtime,
            )
            owners.append(attention_gr)
            gdn = Qwen4ExpGDNScratch.allocate(
                rows=rows, qkv_width=qkv_width, core_width=core_width,
                scalar_width=scalar_width, hidden=hidden, runtime=active_runtime,
            )
            owners.append(gdn)
            ffn_gr = Qwen4ExpGRScratch.allocate(
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                runtime=active_runtime,
            )
            owners.append(ffn_gr)
            moe = Qwen4ExpMoEScratch.allocate(
                rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
                runtime=active_runtime,
            )
            owners.append(moe)
            after_attention = malloc(rows * branches * hidden * 2, runtime=active_runtime)
            owners.append(after_attention)
            output = malloc(rows * branches * hidden * 2, runtime=active_runtime)
            owners.append(output)
        except Exception:
            for owner in reversed(owners):
                close = getattr(owner, "close", None)
                if callable(close):
                    close()
                else:
                    free(owner, runtime=active_runtime)
            raise
        return cls(
            attention_gr, gdn, ffn_gr, moe,
            after_attention, output, active_runtime,
        )

    def close(self) -> None:
        if self.closed:
            return
        free(self.output, runtime=self.runtime)
        free(self.after_attention, runtime=self.runtime)
        self.moe.close()
        self.ffn_gr.close()
        self.gdn.close()
        self.attention_gr.close()
        self.closed = True


@dataclass
class Qwen4ExpPLEScratch:
    key: DeviceBuffer
    value: DeviceBuffer
    query: DeviceBuffer
    gate: DeviceBuffer
    gated_value: DeviceBuffer
    normalized: DeviceBuffer
    conv: DeviceBuffer
    output: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        branches: int,
        hidden: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpPLEScratch":
        if rows <= 0 or branches <= 0 or hidden <= 0:
            raise ValueError("rows, branches, and hidden must be positive")
        active_runtime = runtime or get_hip_runtime()
        channels = branches * hidden
        byte_sizes = (
            rows * channels * 4,
            rows * hidden * 4,
            rows * channels * 4,
            rows * branches * 4,
            rows * channels * 4,
            rows * channels * 4,
            rows * channels * 4,
            rows * channels * 2,
        )
        buffers: list[DeviceBuffer] = []
        try:
            for size in byte_sizes:
                buffers.append(malloc(size, runtime=active_runtime))
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(*buffers, runtime=active_runtime)

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (
                self.key,
                self.value,
                self.query,
                self.gate,
                self.gated_value,
                self.normalized,
                self.conv,
                self.output,
            )
        ):
            free(buffer, runtime=self.runtime)
        self.closed = True


@dataclass
class Qwen4ExpMoEScratch:
    router_logits: DeviceBuffer
    selected: DeviceBuffer
    routing: DeviceBuffer
    hidden_bf16: DeviceBuffer
    expert_gate: DeviceBuffer
    expert_up: DeviceBuffer
    expert_intermediate: DeviceBuffer
    expert_down: DeviceBuffer
    routed: DeviceBuffer
    shared_gate: DeviceBuffer
    shared_up: DeviceBuffer
    shared_intermediate: DeviceBuffer
    shared_down: DeviceBuffer
    shared_gate_logits: DeviceBuffer
    output: DeviceBuffer
    group_counts: DeviceBuffer
    group_padded_counts: DeviceBuffer
    group_expert_start: DeviceBuffer
    group_scatter_offsets: DeviceBuffer
    group_sorted_lanes: DeviceBuffer
    group_sorted_experts: DeviceBuffer
    group_sorted_weights: DeviceBuffer
    group_wmma_expert_start: DeviceBuffer
    group_tile_expert: DeviceBuffer
    group_wmma_total: DeviceBuffer
    group_gate_up: DeviceBuffer
    group_lane_to_row: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False
    router_counters: DeviceBuffer | None = None  # Of the router in one launch, zero between its launches.
    group_risk_count: DeviceBuffer | None = None
    group_risk_indices: DeviceBuffer | None = None
    risk_generation: int = 0
    risk_buffers_stay: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        hidden: int,
        ffn: int,
        experts: int,
        top_k: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpMoEScratch":
        dimensions = (rows, hidden, ffn, experts, top_k)
        if any(int(value) <= 0 for value in dimensions) or top_k > experts:
            raise ValueError("Qwen4Exp MoE dimensions must be positive with top_k <= experts")
        active_runtime = runtime or get_hip_runtime()
        compact = rows * top_k
        tile_capacity = (compact + 15 * experts + 15) // 16
        byte_sizes = (
            rows * experts * 4,
            compact * DType.INT64.itemsize,
            compact * 4,
            rows * hidden * 2,
            compact * ffn * 2,
            compact * ffn * 2,
            compact * (ffn + ROW_PAD) * 2,
            compact * (hidden + ROW_PAD) * 2,
            rows * hidden * 2,
            rows * ffn * 4,
            rows * ffn * 4,
            rows * ffn * 4,
            rows * hidden * 4,
            rows * 4,
            rows * hidden * 2,
            experts * DType.INT32.itemsize,
            experts * DType.INT32.itemsize,
            (experts + 1) * DType.INT64.itemsize,
            experts * DType.INT32.itemsize,
            compact * DType.INT64.itemsize,
            compact * DType.INT64.itemsize,
            compact * DType.FP32.itemsize,
            (experts + 1) * DType.INT64.itemsize,
            tile_capacity * DType.INT64.itemsize,
            DType.INT64.itemsize,
            compact * 2 * ffn * DType.BF16.itemsize,
            compact * DType.INT64.itemsize,
        )
        buffers: list[DeviceBuffer] = []
        try:
            for size in (*byte_sizes, qwen4_exp_router.COUNTER_BYTES):
                buffers.append(malloc(size, runtime=active_runtime))
            active_runtime.memset(buffers[-1].ptr, 0, buffers[-1].nbytes)
        except Exception:
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(*buffers[:-1], runtime=active_runtime, router_counters=buffers[-1])

    def close(self) -> None:
        if self.closed:
            return
        if self.router_counters is not None:
            free(self.router_counters, runtime=self.runtime)
            self.router_counters = None
        for buffer in reversed(
            (
                self.router_logits,
                self.selected,
                self.routing,
                self.hidden_bf16,
                self.expert_gate,
                self.expert_up,
                self.expert_intermediate,
                self.expert_down,
                self.routed,
                self.shared_gate,
                self.shared_up,
                self.shared_intermediate,
                self.shared_down,
                self.shared_gate_logits,
                self.output,
                self.group_counts,
                self.group_padded_counts,
                self.group_expert_start,
                self.group_scatter_offsets,
                self.group_sorted_lanes,
                self.group_sorted_experts,
                self.group_sorted_weights,
                self.group_wmma_expert_start,
                self.group_tile_expert,
                self.group_wmma_total,
                self.group_gate_up,
                self.group_lane_to_row,
            )
        ):
            free(buffer, runtime=self.runtime)
        if self.group_risk_indices is not None:
            free(self.group_risk_indices, runtime=self.runtime)
            self.group_risk_indices = None
        if self.group_risk_count is not None:
            free(self.group_risk_count, runtime=self.runtime)
            self.group_risk_count = None
        self.closed = True

    def ensure_group_risk_buffers(
        self, *, compact_rows: int, out_features_total: int
    ) -> tuple[DeviceBuffer, DeviceBuffer]:
        """Lazily allocate the bounded risk counter/index queue.

        The index capacity is the full worst case (every output at risk) so
        the exact repair route can never silently drop a queued index.
        """

        if self.closed:
            raise RuntimeError("Qwen4Exp MoE scratch is closed")
        capacity = int(compact_rows) * int(out_features_total)
        if capacity <= 0 or capacity > 2**31 - 1:
            raise ValueError("risk index capacity must be a positive int32 count")
        if (
            self.group_risk_count is None
            or self.group_risk_indices is None
            or self.group_risk_indices.nbytes < capacity * DType.INT32.itemsize
        ):
            if self.risk_buffers_stay:
                raise RuntimeError("Qwen4Exp MoE risk buffers cannot grow: recorded launches point to them")
            if self.group_risk_indices is not None:
                free(self.group_risk_indices, runtime=self.runtime)
            if self.group_risk_count is not None:
                free(self.group_risk_count, runtime=self.runtime)
            self.risk_generation += 1
            self.group_risk_count = malloc(
                DType.INT32.itemsize, runtime=self.runtime)
            self.group_risk_indices = malloc(
                capacity * DType.INT32.itemsize, runtime=self.runtime)
        return self.group_risk_count, self.group_risk_indices

    def keep_risk_buffers(self, *, rows: int, top_k: int, hidden: int, ffn: int) -> None:
        """Allocate them for all ``rows`` now, so that they never move.

        For an owner that records its launches at several row counts. A graph keeps the address it was
        recorded with, and growing frees that.
        """

        self.ensure_group_risk_buffers(
            compact_rows=int(rows) * int(top_k), out_features_total=max(int(hidden), 2 * int(ffn)))
        self.risk_buffers_stay = True


@dataclass(frozen=True)
class Qwen4ExpMoEDeviceResult:
    output: DeviceBuffer
    selected: DeviceBuffer
    routing: DeviceBuffer
    experts: qwen4_exp_prompt_mixer.ExpertSum | None = None  # Then ``output`` is not written: this is what to sum.


@dataclass
class Qwen4ExpGRScratch:
    """Own full FP32 fallback planes; scale-only reads borrow disjoint lifetimes."""

    normalized: DeviceBuffer
    low_rank: DeviceBuffer
    gate: DeviceBuffer
    inject_logits: DeviceBuffer
    mixed: DeviceBuffer
    runtime: HipRuntime
    closed: bool = False
    wmma_partial: DeviceBuffer | None = None
    # What the phases of the one-launch mixer share, all zero between its launches.
    mixer_state: DeviceBuffer | None = None

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        branches: int,
        hidden: int,
        low_rank: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpGRScratch":
        if rows <= 0 or branches <= 0 or hidden <= 0 or low_rank <= 0:
            raise ValueError("rows, branches, hidden, and low_rank must be positive")
        active_runtime = runtime or get_hip_runtime()
        buffers: list[DeviceBuffer] = []
        wmma_partial = mixer_state = None
        try:
            for elements in (
                rows * branches * hidden,
                rows * low_rank,
                rows * branches * hidden,
                rows * branches,
                rows * hidden,
            ):
                buffers.append(malloc(elements * 4, runtime=active_runtime))
            wmma_partial = malloc(
                GR_SMALL_M_MAX_ROWS * GR_SMALL_M_SPLIT_K * low_rank * 4,
                runtime=active_runtime,
            )
            if qwen4_exp_mixer.supports(1, branches, hidden, low_rank):
                mixer_state = malloc(qwen4_exp_mixer.STATE_BYTES, runtime=active_runtime)
                active_runtime.memset(mixer_state.ptr, 0, mixer_state.nbytes)
        except Exception:
            for buffer in (mixer_state, wmma_partial):
                if buffer is not None:
                    free(buffer, runtime=active_runtime)
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(
            *buffers, runtime=active_runtime, wmma_partial=wmma_partial, mixer_state=mixer_state,
        )

    def _borrow(self, owner: DeviceBuffer, rows: int, width: int, itemsize: int) -> DeviceBuffer:
        if self.closed:
            raise RuntimeError("Qwen4Exp GR scratch is closed")
        nbytes = rows * width * itemsize
        if rows <= 0 or width <= 0 or nbytes > owner.nbytes:
            raise ValueError("Qwen4Exp GR view exceeds scratch capacity or has invalid geometry")
        return DeviceBuffer(owner.ptr, nbytes)

    def inv_rms_view(self, *, rows: int, branches: int) -> DeviceBuffer:
        """Borrow gate storage for FP32 scales only while the gate is unused."""
        return self._borrow(self.gate, rows, branches, 4)

    def mixed_f16_view(self, *, rows: int, hidden: int) -> DeviceBuffer:
        """Borrow the unwritten normalized plane for half(mixed), without ownership."""
        return self._borrow(self.normalized, rows, hidden, 2)

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(
            (
                self.normalized,
                self.low_rank,
                self.gate,
                self.inject_logits,
                self.mixed,
                self.wmma_partial,
                self.mixer_state,
            )
        ):
            if buffer is not None:
                free(buffer, runtime=self.runtime)
        self.closed = True


@dataclass(frozen=True)
class Qwen4ExpGRReadDeviceResult:
    normalized: DeviceBuffer
    gate: DeviceBuffer
    mixed: DeviceBuffer
    inject_logits: DeviceBuffer
    write_held: bool = False  # The residual lacks the pending write, which the layer's last write must take along.
    halves_only: bool = False  # ``mixed`` is not written. Its rows are there as the FP16 image only.


def bind_qwen4_exp_qsa_layer(
    resident: object,
    layer_id: int,
) -> Qwen4ExpQSALayerDeviceWeights:
    """Bind one validated resident QSA layer to dense F5 physical roles."""

    plan = getattr(resident, "plan")
    config = plan.config
    layer = int(layer_id)
    if not 0 <= layer < config.block_count:
        raise ValueError(f"layer_id must be in [0, {config.block_count}), got {layer}")
    if config.layer_types[layer] != "qsa":
        raise ValueError(f"Qwen4Exp layer {layer} is not QSA")

    def weight(slot: str) -> GGUFDeviceWeight:
        return resident.weight(f"layers.{layer}.{slot}")

    def pointer(slot: str) -> int:
        return int(weight(slot).allocation("raw").tensor.ptr)

    def gr(prefix: str) -> Qwen4ExpGRDeviceWeights:
        return Qwen4ExpGRDeviceWeights(
            norm_weight_ptr=pointer(f"hc_{prefix}_norm"),
            down=weight(f"hc_{prefix}_down"),
            up=weight(f"hc_{prefix}_up"),
            inject=weight(f"hc_{prefix}_inject"),
        )

    projection_slots = (
        "attn_q", "attn_k", "attn_v", "attn_output", "index_q", "index_k"
    )
    moe_slots = {
        "router": "router", "expert_gate": "expert_gate",
        "expert_up": "expert_up", "expert_down": "expert_down",
        "shared_gate": "shared_gate", "shared_up": "shared_up",
        "shared_down": "shared_down", "shared_gate_weight": "shared_expert_gate",
    }
    return Qwen4ExpQSALayerDeviceWeights(
        attention_gr=gr("attn"),
        mixer=Qwen4ExpQSAMixerDeviceWeights(
            projections=MappingProxyType(
                {slot: weight(slot) for slot in projection_slots}
            ),
            q_norm_weight_ptr=pointer("attn_q_norm"),
            k_norm_weight_ptr=pointer("attn_k_norm"),
            index_q_norm_weight_ptr=pointer("index_q_norm"),
            index_k_norm_weight_ptr=pointer("index_k_norm"),
        ),
        ffn_gr=gr("ffn"),
        moe=MappingProxyType(
            {target: weight(source) for target, source in moe_slots.items()}
        ),
        layer_id=layer,
        layer_type="qsa",
        qsa_state_index=sum(1 for kind in config.layer_types[:layer] if kind == "qsa"),
    )


def bind_qwen4_exp_gdn_layer(
    resident: object,
    layer_id: int,
) -> Qwen4ExpGDNLayerDeviceWeights:
    """Bind one validated resident GDN layer to physical runner roles."""

    plan = getattr(resident, "plan")
    config = plan.config
    layer = int(layer_id)
    if not 0 <= layer < config.block_count:
        raise ValueError(f"layer_id must be in [0, {config.block_count}), got {layer}")
    if config.layer_types[layer] != "gdn":
        raise ValueError(f"Qwen4Exp layer {layer} is not GDN")

    def weight(slot: str) -> GGUFDeviceWeight:
        return resident.weight(f"layers.{layer}.{slot}")

    def pointer(slot: str) -> int:
        return int(weight(slot).allocation("raw").tensor.ptr)

    def gr(prefix: str) -> Qwen4ExpGRDeviceWeights:
        return Qwen4ExpGRDeviceWeights(
            norm_weight_ptr=pointer(f"hc_{prefix}_norm"),
            down=weight(f"hc_{prefix}_down"),
            up=weight(f"hc_{prefix}_up"),
            inject=weight(f"hc_{prefix}_inject"),
        )

    mixer_slots = ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out")
    moe_slots = {
        "router": "router",
        "expert_gate": "expert_gate",
        "expert_up": "expert_up",
        "expert_down": "expert_down",
        "shared_gate": "shared_gate",
        "shared_up": "shared_up",
        "shared_down": "shared_down",
        "shared_gate_weight": "shared_expert_gate",
    }
    return Qwen4ExpGDNLayerDeviceWeights(
        attention_gr=gr("attn"),
        mixer=Qwen4ExpGDNMixerDeviceWeights(
            projections=MappingProxyType({slot: weight(slot) for slot in mixer_slots}),
            conv_weight_ptr=pointer("ssm_conv1d"),
            dt_bias_ptr=pointer("ssm_dt_bias"),
            a_ptr=pointer("ssm_a"),
            norm_weight_ptr=pointer("ssm_norm"),
        ),
        ffn_gr=gr("ffn"),
        moe=MappingProxyType(
            {target: weight(source) for target, source in moe_slots.items()}
        ),
        layer_id=layer,
        layer_type="gdn",
        gdn_state_index=sum(1 for kind in config.layer_types[:layer] if kind == "gdn"),
        has_ple=layer in config.ple_layers,
    )


def run_qwen4_exp_dense_qsa_token_mixer(
    mixed_ptr: int,
    weights: Qwen4ExpQSAMixerDeviceWeights,
    *,
    attention_state: Qwen4ExpDenseAttentionState,
    scratch: Qwen4ExpQSAScratch,
    position: int,
    rows: int,
    hidden: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    index_state: Qwen4ExpQSAIndexDeviceState | None = None,
    index_heads: int = 0,
    index_dim: int = 0,
    index_rotary_dim: int = 0,
    rope_positions_ptr: int | None = None,
    position_prepared: bool = False,
    device_position_owned: bool = False,
    attention_context_limit: int | None = None,
    cache_only: bool = False,
    qsa_ordered_decode: bool = False,
    qsa_ordered_decode_v2: bool = False,
    qsa_wave32: bool = True,
    eps: float = 1e-6,
    stream: int = 0,
    runtime: HipRuntime | None = None,
) -> DeviceBuffer | None:
    """Append exact scalar cache state; optionally omit the unused attention output.

    ``qsa_ordered_decode`` is the owning runner's plan-published ordered sparse
    decode prerequisite (see :func:`qsa_ordered_decode`). ``False`` keeps the
    non-ordered sparse owner; ``True`` runs the ordered route when
    ``head_dim`` is 256, and it never selects anything on a cache-only call or
    on decode positions the index state has not made sparse. An unbound caller
    keeps the non-ordered owner.

    ``qsa_ordered_decode_v2`` is the owning runner's plan-published ordered-v2
    sparse-decode decision (see :func:`qsa_ordered_decode_v2`). It only selects
    the v2 three-pass leaf inside the ordered route's own guards - the ordered
    prerequisite must be on, ``head_dim`` must be 256, and the selection must
    be 1..4096 rows - and never on a cache-only call or on decode positions the
    index state has not made sparse. An unbound caller keeps the ordered-v1
    parent.

    ``qsa_wave32`` is the owning runner's H128 sparse-attention decision (see
    :func:`qsa_wave32`) and defaults to the production wave32 owner, so an
    unbound H128 caller keeps that arithmetic. It selects the wave32 paged
    owner only for ``head_dim`` 128 on the non-ordered sparse arm; every other
    geometry keeps the wave64 parent, which is also what an explicit ``False``
    restores.
    """

    if rows != 1:
        raise ValueError("strict dense QSA decode currently requires rows == 1")
    if scratch.closed or attention_state.closed:
        raise RuntimeError("Qwen4Exp QSA scratch/state is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime or active_runtime is not attention_state.runtime:
        raise ValueError("runtime must match QSA scratch and attention state owners")
    required = {"attn_q", "attn_k", "attn_v", "attn_output"}
    missing = sorted(required - set(weights.projections))
    if missing:
        raise ValueError("missing Qwen4Exp QSA weights: " + ", ".join(missing))
    if device_position_owned and not position_prepared:
        raise ValueError("device-owned QSA position must be prepared before launch")
    if not position_prepared:
        attention_state.set_position(position)
    context_limit = position + 1 if attention_context_limit is None else int(attention_context_limit)
    if context_limit < position + 1 or context_limit > attention_state.max_positions:
        raise ValueError("QSA attention context limit must cover position within capacity")
    q_width = query_heads * head_dim
    kv_width = kv_heads * head_dim
    products = (
        ("attn_q", scratch.q_projected, q_width * 2),
        ("attn_k", scratch.key_projected, kv_width),
        ("attn_v", scratch.value_projected, kv_width),
    )
    if few_rows_enabled() and launch_few_rows(
            [(weights.projections[slot], output.ptr, features) for slot, output, features in products], mixed_ptr,
            rows=rows, width=hidden, spare_ptr=scratch.gated.ptr, stream=stream, runtime=active_runtime):
        products = ()  # All three in one launch. The gated context is not there yet, so its place was free.
    for slot, output, out_features in products:
        launch_gguf_linear(
            weights.projections[slot], mixed_ptr, output.ptr,
            rows, hidden, out_features,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=active_runtime,
        )
    selected_count = 0
    selected_positions: DeviceBuffer | None = None
    if index_state is not None:
        index_required = {"index_q", "index_k"}
        index_missing = sorted(index_required - set(weights.projections))
        if index_missing:
            raise ValueError("missing Qwen4Exp QSA index weights: " + ", ".join(index_missing))
        if index_heads != index_state.index_heads or index_dim != index_state.index_dim:
            raise ValueError("QSA index geometry must match its state owner")
        if weights.index_q_norm_weight_ptr == 0 or weights.index_k_norm_weight_ptr == 0:
            raise ValueError("QSA index norm weights are required with index state")
        launch_gguf_linear(
            weights.projections["index_k"], mixed_ptr, scratch.index_k_projected.ptr,
            rows, hidden, index_dim,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=active_runtime,
        )
        if device_position_owned:
            if position + 1 > index_state.dense_equivalent_limit:
                raise ValueError("device-owned dense QSA capture cannot cross sparse selection")
            index_state.append_device_position(
                scratch.index_k_projected.ptr,
                position_ptr=attention_state.position.ptr,
                block_table_ptr=attention_state.block_table.ptr,
                block_size=attention_state.block_size,
                block_table_len=int(attention_state.block_host.size),
                stream=stream,
            )
        else:
            index_state.append(
                scratch.index_k_projected.ptr, position=position, stream=stream
            )
        if not cache_only and not device_position_owned and index_state.count > index_state.dense_equivalent_limit:
            launch_gguf_linear(
                weights.projections["index_q"], mixed_ptr, scratch.index_q_projected.ptr,
                rows, hidden, index_heads * index_dim,
                activation_dtype=GGUF_ACTIVATION_F32,
                output_dtype=GGUF_OUTPUT_F32,
                stream=stream, runtime=active_runtime,
            )
            index_rope = (
                qwen4_exp_qsa_norm_mrope_f32
                if rope_positions_ptr is not None
                else qwen4_exp_qsa_norm_rope_f32
            )
            index_rope(
                scratch.index_q_projected.ptr,
                weights.index_q_norm_weight_ptr,
                attention_state.position.ptr
                if rope_positions_ptr is None
                else int(rope_positions_ptr),
                scratch.index_query.ptr,
                index_heads,
                index_dim,
                index_rotary_dim,
                theta,
                eps,
                stream=stream,
                runtime=active_runtime,
            )
            selected_count, selected_positions = index_state.select(
                scratch.index_query.ptr,
                query_position=position,
                key_norm_weight_ptr=weights.index_k_norm_weight_ptr,
                rotary_dim=index_rotary_dim,
                theta=theta,
                eps=eps,
                stream=stream,
            )
    split_rope = (
        qwen4_exp_qsa_split_norm_mrope_f32
        if rope_positions_ptr is not None
        else qwen4_exp_qsa_split_norm_rope_f32
    )
    split_rope(
        scratch.q_projected.ptr,
        scratch.key_projected.ptr,
        weights.q_norm_weight_ptr,
        weights.k_norm_weight_ptr,
        attention_state.position.ptr
        if rope_positions_ptr is None
        else int(rope_positions_ptr),
        scratch.query.ptr,
        scratch.key.ptr,
        scratch.gate.ptr,
        query_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        theta,
        eps,
        stream=stream,
        runtime=active_runtime,
    )
    int8_kv = holds_int8(attention_state)
    write_kv = (partial(int8_writer(weights), rows=1) if int8_kv else qwen35_write_paged_kv_f32_spans)
    write_kv(
        scratch.key.ptr,
        scratch.value_projected.ptr,
        attention_state.key_cache.ptr,
        attention_state.value_cache.ptr,
        attention_state.append_spans,
        block_size=attention_state.block_size,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        stream=stream,
        runtime=active_runtime,
    )
    if cache_only:
        return None
    gated_epilogue = False
    if int8_kv:
        sparse = selected_positions is not None
        stride = (selected_positions.nbytes // DType.INT64.itemsize if sparse else context_limit)
        int8_attention(weights)(
            scratch.query.ptr,
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            selected_positions.ptr if sparse else 0,
            index_state.selected_count.ptr if sparse else 0,
            scratch.context.ptr,
            attention_state.decode_spans,
            rows=1,
            selected_stride=stride,
            block_size=attention_state.block_size,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            workspace=int8_workspace(scratch, rows=1, query_heads=query_heads, stride=stride),
            stream=stream,
            runtime=active_runtime,
        )
    elif selected_positions is None:
        qwen35_paged_full_attn_decode_context_bf16_spans(
            scratch.query.ptr,
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            scratch.context.ptr,
            attention_state.decode_spans,
            context_limit,
            attention_state.block_size,
            query_heads,
            kv_heads,
            head_dim,
            head_dim ** -0.5,
            stream=stream,
            runtime=active_runtime,
        )
    else:
        ordered_decode = bool(head_dim == 256 and qsa_ordered_decode)
        # The ordered route and its v2 leaf are the owning runner's
        # plan-published decisions, not a process-wide switch: the ordered
        # prerequisite above decides whether any ordered decode runs at all,
        # the H256/count guards stay dispatch-time, and an unbound caller keeps
        # the non-ordered owner. The registered v1 parent remains the fallback
        # for an unavailable v2 leaf.
        split = (KernelKey(str(weights.projections["attn_q"].backend), "qsa_sparse_attention", "bf16_kv", QSA_SPLIT_VARIANT)
                 if few_rows_enabled() else None)
        if (split is not None and is_registered(split) and split_qsa_fits(
                block_size=attention_state.block_size, query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim,
                stride=selected_count)):
            # As in the target's steps: each wave takes a part of the positions.
            resolve(backend=split.backend, layer=split.layer, quant=split.quant, variant=split.variant)(
                scratch.query.ptr, attention_state.key_cache.ptr, attention_state.value_cache.ptr, selected_positions.ptr,
                index_state.selected_count.ptr, scratch.context.ptr, attention_state.decode_spans, rows=1,
                selected_stride=selected_count, block_size=attention_state.block_size, query_heads=query_heads,
                kv_heads=kv_heads, head_dim=head_dim, stream=stream, runtime=active_runtime,
                workspace=scratch.ordered_attention_scratch(query_heads=query_heads, selected_count=selected_count))
        elif ordered_decode:
            scores, coefficients = scratch.ordered_attention_scratch(
                query_heads=query_heads, selected_count=selected_count
            )

            def _resolve_ordered_v2():
                v2_key = KernelKey(
                    str(weights.projections["attn_q"].backend),
                    "qsa_sparse_attention", "bf16_kv",
                    "strict_ordered_three_pass_v2_spans")
                if not is_registered(v2_key):
                    return None
                return resolve(backend=v2_key.backend, layer=v2_key.layer,
                               quant=v2_key.quant, variant=v2_key.variant)

            attention_fn = _qwen4_exp_qsa_ordered_decode_leaf(
                ordered=ordered_decode, head_dim=head_dim,
                selected_count=selected_count,
                published=qsa_ordered_decode_v2,
                resolve_v2=_resolve_ordered_v2,
            )
            gated_epilogue = qsa_kernel_supports_gate_fusion(attention_fn)
            gate_args = {"gate_ptr": scratch.gate.ptr} if gated_epilogue else {}
            attention_fn(
                scratch.query.ptr,
                attention_state.key_cache.ptr,
                attention_state.value_cache.ptr,
                selected_positions.ptr,
                scores.ptr,
                coefficients.ptr,
                scratch.gated.ptr if gated_epilogue else scratch.context.ptr,
                attention_state.decode_spans,
                selected_count=selected_count,
                block_size=attention_state.block_size,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                scale=head_dim ** -0.5,
                stream=stream,
                runtime=active_runtime,
                **gate_args,
            )
        else:
            sparse_attention = qwen4_exp_qsa_sparse_attention_paged_bf16_f32
            if _qwen4_exp_qsa_wave32_selected(
                head_dim=head_dim, published=qsa_wave32
            ):
                sparse_attention = qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32
            gated_epilogue = qsa_kernel_supports_gate_fusion(sparse_attention)
            gate_args = {"gate_ptr": scratch.gate.ptr} if gated_epilogue else {}
            sparse_attention(
                scratch.query.ptr,
                attention_state.key_cache.ptr,
                attention_state.value_cache.ptr,
                selected_positions.ptr,
                scratch.gated.ptr if gated_epilogue else scratch.context.ptr,
                attention_state.decode_spans,
                selected_count=selected_count,
                block_size=attention_state.block_size,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                scale=head_dim ** -0.5,
                stream=stream,
                runtime=active_runtime,
                **gate_args,
            )
    if not gated_epilogue:
        qwen4_exp_qsa_gate_context_f32(
            scratch.context.ptr,
            scratch.gate.ptr,
            scratch.gated.ptr,
            rows * q_width,
            stream=stream,
            runtime=active_runtime,
        )
    launch_gguf_linear(
        weights.projections["attn_output"],
        scratch.gated.ptr,
        scratch.output.ptr,
        rows,
        q_width,
        hidden,
        activation_dtype=GGUF_ACTIVATION_F32,
        output_dtype=GGUF_OUTPUT_F32,
        stream=stream,
        runtime=active_runtime,
    )
    return scratch.output


# H256 prefill head grouping for the *scalar* sparse-prefill rows owner. The
# execution profile publishes the decision to the owning runner ("quad" on
# production lanes); "pair" exists only for explicit diagnostics and is never
# published. An unbound runner, an unknown value, or a shape the leaf does not
# cover keeps the single-head parent. This leaf is resolved here and launched
# only where WMMA attention does not own the chunk: the production profiles also
# publish qsa_wmma_enabled=True, so on those lanes the grouping is the
# fallback selection rather than the kernel that runs.
_QSA_HEAD_VARIANTS = {
    "pair": "strict_h256_head_pair_rows_spans",
    "quad": "strict_h256_head_quad_rows_spans",
}
_QSA_HEAD_PARENT = "parent"


@contextlib.contextmanager
def qsa_wmma_attention(runner: Any, enabled: bool | None = None):
    """Temporarily select WMMA attention on one diagnostic runner."""
    prior = getattr(runner, "qsa_wmma_enabled", False)
    if enabled is not None:
        runner.qsa_wmma_enabled = bool(enabled)
    try:
        yield prior
    finally:
        runner.qsa_wmma_enabled = prior


@contextlib.contextmanager
def qsa_prefill_head_mode(runner: Any, mode: str | None = None):
    """Bind an explicit head mode for a diagnostic arm.

    The request's own decision is published on the runner by the profile binder;
    a harness runs outside that request, so it selects its arm here and the
    scope puts the published value back on exit. ``None`` leaves it in force.
    """

    prior = getattr(runner, "qsa_prefill_head_mode", _QSA_HEAD_PARENT)
    if mode is not None:
        runner.qsa_prefill_head_mode = str(mode)
    try:
        yield prior
    finally:
        runner.qsa_prefill_head_mode = prior


# QSA chunk selection owner. Production takes the batched path (one score pass,
# the top-k mask, one expansion per row) and keeps the strict per-row device
# selection below it for a diagnostic arm. It is request-local state: the
# prefill chunk path forwards the owning runner's decision to the token mixer,
# so a harness binds the fallback on the runner it measures instead of writing a
# process-wide switch.
_QSA_BATCHED_SELECTION_UNSET = object()


@contextlib.contextmanager
def qsa_batched_selection(
    runner: Any, enabled: bool | object = _QSA_BATCHED_SELECTION_UNSET
):
    """Bind the QSA chunk selection owner for a diagnostic arm.

    ``False`` pins the per-row fallback for the measured window and ``True``
    restores the batched owner; leaving ``enabled`` unset keeps whatever the
    runner carries. The prior value is restored on exit, including on an
    exception.
    """

    prior = getattr(runner, "qsa_batched_selection", True)
    if enabled is not _QSA_BATCHED_SELECTION_UNSET:
        runner.qsa_batched_selection = bool(enabled)
    try:
        yield prior
    finally:
        runner.qsa_batched_selection = prior


# QSA H128 sparse-attention selection. The promoted production arithmetic for
# head_dim 128 is the wave32 paged owner, on both the decode dispatch and the
# prefill rows fallback below the H256 wave-prefill owner; the wave64 parents
# stay the registered strict fallback. It is request-local state: the c1 decode
# path and the prefill chunk path forward the owning runner's decision, so a
# harness binds the parent on the runner it measures instead of writing a
# process-wide switch.
_QSA_WAVE32_UNSET = object()


@contextlib.contextmanager
def qsa_wave32(runner: Any, enabled: bool | object = _QSA_WAVE32_UNSET):
    """Bind the QSA H128 sparse-attention owner for a diagnostic arm.

    ``False`` pins the wave64 parents for the measured window and ``True``
    restores the wave32 owners; leaving ``enabled`` unset keeps whatever the
    runner carries. The prior value is restored on exit, including on an
    exception.
    """

    prior = getattr(runner, "qsa_wave32", True)
    if enabled is not _QSA_WAVE32_UNSET:
        runner.qsa_wave32 = bool(enabled)
    try:
        yield prior
    finally:
        runner.qsa_wave32 = prior


def _qwen4_exp_qsa_wave32_selected(*, head_dim: int, published: bool) -> bool:
    """The dispatch-time guard on the H128 wave32 sparse-attention owners.

    The selection covers the head_dim 128 geometry only; every other geometry
    keeps its own owner, and the wave64 parents remain the registered strict
    fallback. The decision is the owning runner's, not a process switch.
    """

    return bool(head_dim == 128 and published)


# QSA ordered sparse-decode prerequisite. The production plan publishes the
# ordered route for the c1 H256 indexed sparse decode scope; the binder
# publishes that decision to the owning runner, and the dispatch-time selector
# keeps its geometry guard (head_dim 256) with the registered non-ordered owner
# below it. The ordered-v2 leaf rides this prerequisite as its own decision. It
# is request-local state, so a diagnostic arm binds it on the runner it
# measures instead of writing a process-wide switch.
_QSA_ORDERED_DECODE_UNSET = object()


@contextlib.contextmanager
def qsa_ordered_decode(
    owner: Any, enabled: bool | object = _QSA_ORDERED_DECODE_UNSET,
):
    """Bind the QSA ordered sparse-decode prerequisite for a diagnostic arm.

    ``False`` keeps the non-ordered sparse owner and ``True`` runs the ordered
    route inside its own guards; leaving ``enabled`` unset keeps whatever the
    plan published. The binding is a mutable owner field, so it stays in force
    for as long as the scope is open and the published value is restored on
    exit, including on an exception. The ordered-v2 leaf below it keeps its own
    field.
    """

    prior = getattr(owner, "qsa_ordered_decode", False)
    if enabled is not _QSA_ORDERED_DECODE_UNSET:
        owner.qsa_ordered_decode = bool(enabled)
    try:
        yield prior
    finally:
        owner.qsa_ordered_decode = prior


def resolve_qsa_ordered_decode(owner: Any) -> bool:
    """The ordered sparse-decode prerequisite a generator or runner publishes.

    ``False`` for an unbound owner, so a direct caller keeps the non-ordered
    sparse owner. The geometry guard and the ordered-v2 leaf stay at the
    dispatch.
    """

    return bool(getattr(owner, "qsa_ordered_decode", False))


# QSA ordered-v2 sparse-decode selection. The production plan publishes the
# ordered-v2 leaf for the c1 H256 indexed sparse decode scope; the binder
# publishes that decision to the owning runner, and the dispatch-time selector
# keeps its guards - the ordered prerequisite, head_dim 256, and a
# selection of 1..4096 positions - with the registered v1 parent as fallback.
# The fused coefficients+values sibling stays a separate env diagnostic over
# this decision. It is request-local state, so a diagnostic arm binds it on the
# runner it measures instead of writing a process-wide switch.
_QSA_ORDERED_DECODE_V2_UNSET = object()


@contextlib.contextmanager
def qsa_ordered_decode_v2(
    runner: Any, enabled: bool | object = _QSA_ORDERED_DECODE_V2_UNSET,
):
    """Bind the QSA ordered-v2 sparse-decode selection for a diagnostic arm.

    ``True`` selects the v2 three-pass leaf inside the ordered route's guards
    and ``False`` keeps the v1 ordered parent; leaving ``enabled`` unset keeps
    whatever the plan published. The binding is a mutable runner field, so it
    stays in force for as long as the scope is open and the published value is
    restored on exit, including on an exception.
    """

    prior = getattr(runner, "qsa_ordered_decode_v2", False)
    if enabled is not _QSA_ORDERED_DECODE_V2_UNSET:
        runner.qsa_ordered_decode_v2 = bool(enabled)
    try:
        yield prior
    finally:
        runner.qsa_ordered_decode_v2 = prior


def _qwen4_exp_qsa_ordered_decode_v2(
    *, ordered: bool, head_dim: int, selected_count: int, published: bool
) -> bool:
    """The dispatch-time guard on the ordered-v2 sparse decode leaf.

    The leaf is the c1 H256 indexed sparse decode owner, so it needs the ordered
    prerequisite, ``head_dim`` 256, a selection of 1..4096 positions and the
    owning runner's published decision. Anything else keeps the registered v1
    ordered parent.
    """

    return bool(
        ordered
        and head_dim == 256
        and 0 < selected_count <= 4096
        and published
    )


def _qwen4_exp_qsa_ordered_decode_leaf(
    *, ordered: bool, head_dim: int, selected_count: int, published: bool,
    resolve_v2=None,
):
    """Pick the sparse-decode attention kernel for one ordered decode step.

    ``None`` means the ordered route is off, so the caller keeps the
    non-ordered sparse owner. An unregistered v2 kernel falls back to the
    registered v1 ordered parent rather than to the non-ordered owner.
    """

    if not ordered:
        return None
    if not _qwen4_exp_qsa_ordered_decode_v2(
        ordered=ordered, head_dim=head_dim, selected_count=selected_count,
        published=published,
    ):
        return qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32
    resolved = None if resolve_v2 is None else resolve_v2()
    return resolved or qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32


def _qwen4_exp_qsa_prefill_head_key(
    key: KernelKey, *, query_heads: int, kv_heads: int, mode: str | None,
    rows: int = 0, selected_stride: int = 0,
) -> KernelKey:
    expected_query_heads = 16 if mode == "quad16" else 24
    if (key.variant != "strict_h256_page256_wave_rows_spans"
            or query_heads != expected_query_heads or kv_heads != 2):
        return key
    variant = _QSA_HEAD_VARIANTS.get("quad" if mode == "quad16" else str(mode))
    if variant is None:
        return key
    # The original quad schedule is faster for short sparse chunks.
    if mode == "quad16" and rows >= 1024 and selected_stride == 2051:
        long_quad = KernelKey(key.backend, key.layer, key.quant, QSA_HEAD_QUAD_SINGLE_EXP_VARIANT)
        if is_registered(long_quad):
            return long_quad
    candidate = KernelKey(key.backend, key.layer, key.quant, variant)
    return candidate if is_registered(candidate) else key


@contextlib.contextmanager
def qsa_h256_prefill_mode(runner: Any, mode: str | None = None):
    """Bind parent, generic wave or page256 H256 prefill on one runner."""

    if mode is not None and mode not in {"parent", "wave", "page256"}:
        raise ValueError(f"invalid H256 prefill mode {mode!r}")
    prior = getattr(runner, "qsa_h256_prefill_mode", "parent")
    if mode is not None:
        runner.qsa_h256_prefill_mode = mode
    try:
        yield prior
    finally:
        runner.qsa_h256_prefill_mode = prior


def qwen4_exp_qsa_h256_wave_prefill_variant(published: str = "parent") -> str:
    return (
        "strict_h256_page256_wave_rows_spans"
        if published == "page256"
        else "strict_h256_wave_rows_spans"
    )


def qwen4_exp_qsa_h256_wave_prefill_selected(
    *, head_dim: int, rows: int, backend: str, block_size: int = 256,
    published: str = "parent",
) -> bool:
    return (
        head_dim == 256 and rows >= 16
        and published in {"wave", "page256"}
        and (published != "page256" or block_size == 256)
        and is_registered(KernelKey(
            backend, "qsa_sparse_attention", "bf16_kv",
            qwen4_exp_qsa_h256_wave_prefill_variant(published)))
    )


@dataclass(frozen=True)
class QSAFlashPrefillPolicy:
    """Owner-local bulk flash policy and narrow sparse attention schedule."""

    enabled: bool
    layers: str = "all"
    split_sparse: bool = False


@contextlib.contextmanager
def qsa_flash_prefill(owner: Any, policy: QSAFlashPrefillPolicy | None):
    """Temporarily bind flash policy on a generator and its current runner."""
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    missing = object()
    previous = [(target, getattr(target, "qsa_flash_prefill_policy", missing))
                for target in targets]
    try:
        for target in targets:
            target.qsa_flash_prefill_policy = policy
        yield
    finally:
        for target, value in reversed(previous):
            if value is missing:
                delattr(target, "qsa_flash_prefill_policy")
            else:
                target.qsa_flash_prefill_policy = value


def qsa_flash_prefill_selected(
    weight: GGUFDeviceWeight, policy: QSAFlashPrefillPolicy | None, *,
    dense_rows: int = 1, head_dim: int = 256, kv_heads: int = 2,
) -> bool:
    """Apply explicit owner policy after geometry guards; unbound calls stay off."""
    if dense_rows <= 0 or head_dim != 256 or kv_heads * head_dim != 512:
        return False
    return policy is not None and policy.enabled and _qwen4_exp_layer_scope_contains(
        weight.spec.slot_path, policy.layers)


def _ordered_narrow_qsa_key(backend, rows, stride, block_size, query_heads, kv_heads, head_dim,
                            *, split_sparse=False):
    if not 1 <= rows <= 8:
        return None
    if split_sparse and split_qsa_fits(
            block_size=block_size, query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim, stride=stride):
        split = KernelKey(backend, 'qsa_sparse_attention', 'bf16_kv', QSA_SPLIT_VARIANT)
        if is_registered(split):
            return split
    if not (1 <= stride <= QSA_ORDERED_C1_MAX_STRIDE
            and (block_size, query_heads, kv_heads, head_dim) == (256, 16, 2, 256)):
        return None
    key = KernelKey(backend, 'qsa_sparse_attention', 'bf16_kv', QSA_ORDERED_ROWS_VARIANT)
    return key if is_registered(key) else None


def run_qwen4_exp_qsa_prefill_token_mixer(
    mixed_ptr: int,
    weights: Qwen4ExpQSAMixerDeviceWeights,
    *,
    attention_state: Qwen4ExpDenseAttentionState,
    index_state: Qwen4ExpQSAIndexDeviceState,
    scratch: Qwen4ExpQSAScratch,
    metadata: Qwen4ExpQSAPrefillMetadata,
    start_position: int,
    rows: int,
    hidden: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    index_heads: int,
    index_dim: int,
    index_rotary_dim: int,
    rope_positions_ptr: int | None = None,
    cache_only: bool = False,
    defer_decode_position: bool = False,
    qsa_flash_prefill_policy: QSAFlashPrefillPolicy | None = None,
    qsa_wmma_enabled: bool = False,
    h256_mode: str = "parent",
    head_mode: str | None = _QSA_HEAD_PARENT,
    batched_selection: bool = True,
    qsa_wave32: bool = True,
    eps: float = 1e-6,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    output_rows: tuple[int, ...] | None = None,
    prefill_cache_only: bool = False,
) -> DeviceBuffer | None:
    """Append a contiguous QSA chunk, optionally omitting unused attention.

    ``h256_mode`` is the owning runner's scalar H256 sparse-prefill choice;
    page256 keeps its block-size guard and the generic wave leaf is diagnostic.
    Head grouping and WMMA precedence are separate decisions. Kernel arithmetic
    and the ordered decode route are unchanged.

    ``head_mode`` is the owning runner's H256 prefill head grouping decision
    for the scalar rows owner (see :func:`qsa_prefill_head_mode`). It selects
    the fallback leaf: when ``qsa_wmma`` owns the chunk the grouping is resolved
    but that owner is not launched. It is ignored by the ``cache_only`` path,
    which returns before any attention dispatch.

    ``batched_selection`` is the owning runner's QSA chunk selection decision
    (see :func:`qsa_batched_selection`): True runs the batched score/top-k/expand
    owner, False the strict per-row fallback. The shape and count guards below
    apply to whichever arm runs.

    ``qsa_wave32`` is the owning runner's H128 sparse-attention decision (see
    :func:`qsa_wave32`) and defaults to the production wave32 owner, so an
    unbound H128 caller keeps that arithmetic. It selects the wave32 rows owner
    as the fallback below the H256 wave-prefill owner, only for ``head_dim``
    128 and only where WMMA attention does not own the chunk; every other
    geometry, an explicit ``False``, and a chunk WMMA owns keep the wave64 rows
    parent.
    """

    count = int(rows)
    start = int(start_position)
    if count <= 0 or count > metadata.rows:
        raise ValueError("QSA prefill rows must fit metadata capacity")
    if start != index_state.count:
        raise ValueError("QSA prefill start must equal the contiguous index cursor")
    if start + count > attention_state.max_positions:
        raise ValueError("QSA prefill chunk exceeds attention capacity")
    if scratch.closed or attention_state.closed or index_state.closed or metadata.closed:
        raise RuntimeError("Qwen4Exp QSA prefill scratch/state is closed")
    active_runtime = runtime or scratch.runtime
    if any(
        owner is not active_runtime
        for owner in (attention_state.runtime, index_state.runtime, metadata.runtime)
    ) or scratch.runtime is not active_runtime:
        raise ValueError("runtime must match all QSA prefill owners")
    required = {"attn_q", "attn_k", "attn_v", "attn_output", "index_q", "index_k"}
    missing = sorted(required - set(weights.projections))
    if missing:
        raise ValueError("missing Qwen4Exp QSA prefill weights: " + ", ".join(missing))
    if index_heads != index_state.index_heads or index_dim != index_state.index_dim:
        raise ValueError("QSA index geometry must match its state owner")
    if weights.index_q_norm_weight_ptr == 0 or weights.index_k_norm_weight_ptr == 0:
        raise ValueError("QSA index norm weights are required for prefill")
    metadata.set_contiguous(start, count)
    q_width = query_heads * head_dim
    kv_width = kv_heads * head_dim
    for slot, output, out_features in (
        ("attn_q", scratch.q_projected, q_width * 2),
        ("attn_k", scratch.key_projected, kv_width),
        ("attn_v", scratch.value_projected, kv_width),
        ("index_q", scratch.index_q_projected, index_heads * index_dim),
        ("index_k", scratch.index_k_projected, index_dim),
    ):
        if cache_only and slot in {"attn_q", "index_q"}:
            continue
        project = (
            launch_gguf_linear_decode_rows
            if cache_only and not prefill_cache_only
            else _prefill_projection
        )
        project(
            weights.projections[slot],
            mixed_ptr,
            output.ptr,
            count,
            hidden,
            out_features,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream,
            runtime=active_runtime,
        )
    # The gate multiply reads the gate half of the q projection in place, so
    # the split kernel does not copy it out (bit-identical).
    split_rope_rows = (
        qwen4_exp_qsa_split_norm_mrope_rows_f32
        if rope_positions_ptr is not None
        else qwen4_exp_qsa_split_norm_rope_rows_f32
    )
    norm_rope_rows = (
        qwen4_exp_qsa_norm_mrope_rows_f32
        if rope_positions_ptr is not None
        else qwen4_exp_qsa_norm_rope_rows_f32
    )
    positions_ptr = (
        metadata.positions.ptr if rope_positions_ptr is None else int(rope_positions_ptr)
    )
    if cache_only:
        # Prompt cache construction never consumes queries or gates. The
        # standalone norm/rope uses the split kernel's per-key reduction.
        norm_rope_rows(
            scratch.key_projected.ptr,
            weights.k_norm_weight_ptr,
            positions_ptr,
            scratch.key.ptr,
            count,
            kv_heads,
            head_dim,
            rotary_dim,
            theta,
            eps,
            stream=stream,
            runtime=active_runtime,
        )
    else:
        split_rope_rows(
            scratch.q_projected.ptr,
            scratch.key_projected.ptr,
            weights.q_norm_weight_ptr,
            weights.k_norm_weight_ptr,
            positions_ptr,
            scratch.query.ptr,
            scratch.key.ptr,
            0,
            count,
            query_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            theta,
            eps,
            stream=stream,
            runtime=active_runtime,
        )
        norm_rope_rows(
            scratch.index_q_projected.ptr,
            weights.index_q_norm_weight_ptr,
            metadata.positions.ptr
            if rope_positions_ptr is None
            else int(rope_positions_ptr),
            scratch.index_query.ptr,
            count,
            index_heads,
            index_dim,
            index_rotary_dim,
            theta,
            eps,
            stream=stream,
            runtime=active_runtime,
        )
    moving = VERIFY_CAPTURE.get()
    if moving:
        for row in range(count):
            index_state.append_device_position(
                scratch.index_k_projected.ptr + row * index_dim * DType.FP32.itemsize,
                position_ptr=metadata.positions.ptr + row * DType.INT64.itemsize,
                block_table_ptr=attention_state.block_table.ptr,
                block_size=attention_state.block_size, block_table_len=metadata.block_table_len,
                stream=stream)
    else:
        index_state.append_rows(
            scratch.index_k_projected.ptr, start_position=start, rows=count,
            block_table_ptr=attention_state.block_table.ptr,
            block_size=attention_state.block_size, stream=stream)

    int8_kv = holds_int8(attention_state)
    (int8_writer(weights) if int8_kv else qwen35_write_paged_kv_f32_batch_spans)(
        scratch.key.ptr,
        scratch.value_projected.ptr,
        attention_state.key_cache.ptr,
        attention_state.value_cache.ptr,
        metadata.spans(start_row=0, rows=count, decode=False),
        count,
        attention_state.block_size,
        kv_heads,
        head_dim,
        stream=stream,
        runtime=active_runtime,
    )
    if cache_only:
        return None
    dense_rows = max(0, min(count, index_state.dense_equivalent_limit - start))
    qsa_flash = not int8_kv and qsa_flash_prefill_selected(
        weights.projections["attn_q"], qsa_flash_prefill_policy,
        dense_rows=dense_rows, head_dim=head_dim, kv_heads=kv_heads,
    )
    # WMMA attention (fast profile): F16 K/V gathered once per chunk for
    # this layer, then one dense launch and one masked sparse launch.
    qsa_wmma = (
        qsa_wmma_enabled
        and qsa_wmma_geometry_supported(
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            compression_ratio=index_state.compression_ratio,
            context_tokens=start + count, query_rows=count,
        )
    )
    if qsa_wmma:
        context_len = start + count
        kv_bytes = context_len * kv_heads * head_dim * DType.FP16.itemsize
        mask_words = qsa_wmma_mask_words(context_len)
        mask_bytes = count * mask_words * DType.INT32.itemsize
        for name, nbytes in (
            ("wmma_k_f16", kv_bytes),
            ("wmma_v_f16", kv_bytes),
            ("wmma_mask", mask_bytes),
        ):
            owned = getattr(scratch, name, None)
            if owned is None or owned.nbytes < nbytes:
                if owned is not None:
                    free(owned, runtime=active_runtime)
                setattr(scratch, name, malloc(nbytes, runtime=active_runtime))
        (int8_gather(weights) if int8_kv else qwen4_exp_qsa_wmma_gather_kv_f16)(
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            metadata.spans(start_row=0, rows=1, decode=True),
            scratch.wmma_k_f16.ptr,
            scratch.wmma_v_f16.ptr,
            block_size=attention_state.block_size,
            first_position=0,
            context_len=context_len,
            stream=stream,
            runtime=active_runtime,
        )
        if dense_rows:
            qwen4_exp_qsa_wmma_attention_f32(
                scratch.query.ptr,
                scratch.wmma_k_f16.ptr,
                scratch.wmma_v_f16.ptr,
                scratch.context.ptr,
                query_heads=query_heads,
                rows=dense_rows,
                start_position=start,
                stream=stream,
                runtime=active_runtime,
            )
    elif qsa_flash:
        context_len = start + dense_rows
        kv_elems = context_len * kv_heads * head_dim
        kv_bytes = kv_elems * DType.BF16.itemsize
        k_scratch = getattr(scratch, "flash_k_scratch", None)
        if k_scratch is None or k_scratch.nbytes < kv_bytes:
            if k_scratch is not None:
                free(k_scratch, runtime=active_runtime)
                free(getattr(scratch, "flash_v_scratch"), runtime=active_runtime)
            k_scratch = malloc(kv_bytes, runtime=active_runtime)
            scratch.flash_k_scratch = k_scratch
            scratch.flash_v_scratch = malloc(kv_bytes, runtime=active_runtime)
        block_table_ptr = (
            metadata.block_tables.ptr
            + 0 * metadata.block_table_len * DType.INT32.itemsize
        )
        qwen4_exp_qsa_flash_prefill(
            scratch.query.ptr,
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            block_table_ptr,
            metadata.positions.ptr,
            scratch.flash_k_scratch.ptr,
            scratch.flash_v_scratch.ptr,
            scratch.context.ptr,
            dense_rows,
            query_heads,
            kv_heads,
            head_dim,
            attention_state.block_size,
            metadata.block_table_len,
            context_len,
            head_dim ** -0.5,
            stream=stream,
            runtime=active_runtime,
        )
    elif dense_rows and int8_kv:
        stride = (min(index_state.dense_equivalent_limit, metadata.max_positions)
                  if moving else start + dense_rows)
        int8_attention(weights)(
            scratch.query.ptr,
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            0,
            0,
            scratch.context.ptr,
            metadata.spans(start_row=0, rows=dense_rows, decode=True),
            rows=dense_rows,
            selected_stride=stride,
            block_size=attention_state.block_size,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            workspace=int8_workspace(
                scratch, rows=dense_rows, query_heads=query_heads, stride=stride),
            stream=stream,
            runtime=active_runtime,
        )
    elif dense_rows:
        if _qwen4_exp_qsa_dense_fixed256_enabled(dense_rows):
            # The promoted route needs the KV capacity to decide whether the
            # per-token offset table provably fits int32. The buffer is one
            # layer of bf16 KV, so tokens = bytes / (kv_heads * head_dim * 2).
            dense_attention = (
                qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_promoted_spans
            )
            kv_capacity_tokens = attention_state.key_cache.nbytes // (
                kv_heads * head_dim * 2
            )
            if 320 <= dense_rows <= 768 and start == 0:
                key = _qwen4_exp_qsa_dense_head_pair_key(
                    str(weights.projections["attn_q"].backend), start=start,
                    rows=dense_rows, block_size=attention_state.block_size,
                    query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim,
                    capacity=kv_capacity_tokens,
                )
                if key is not None:
                    dense_attention = resolve(backend=key.backend, layer=key.layer,
                                              quant=key.quant, variant=key.variant)
        else:
            dense_attention = qwen35_paged_full_attn_decode_context_bf16_batch_spans
            kv_capacity_tokens = 0
        dense_attention(
            scratch.query.ptr,
            attention_state.key_cache.ptr,
            attention_state.value_cache.ptr,
            scratch.context.ptr,
            metadata.spans(start_row=0, rows=dense_rows, decode=True),
            dense_rows,
            min(index_state.dense_equivalent_limit, metadata.max_positions) if moving else start + dense_rows,
            attention_state.block_size,
            query_heads,
            kv_heads,
            head_dim,
            head_dim ** -0.5,
            *((kv_capacity_tokens,) if kv_capacity_tokens else ()),
            stream=stream,
            runtime=active_runtime,
        )
    sparse_rows = count - dense_rows
    if sparse_rows:
        if moving:
            for row in range(count):
                qwen4_exp_qsa_pool_norm_rope_f32(
                    index_state.raw_keys.ptr, index_state.member_indices.ptr,
                    index_state.block_starts.ptr, weights.index_k_norm_weight_ptr,
                    index_state.pooled_keys.ptr, metadata.score_blocks,
                    index_state.compression_ratio, index_dim, index_rotary_dim, theta, eps,
                    position_ptr=metadata.positions.ptr + row * DType.INT64.itemsize,
                    stream=stream, runtime=active_runtime)
        else:
            index_state.prepare_complete_blocks(
                (start + count) // index_state.compression_ratio,
                key_norm_weight_ptr=weights.index_k_norm_weight_ptr,
                rotary_dim=index_rotary_dim, theta=theta, eps=eps, stream=stream)
        mask_direct = False
        if batched_selection:
            # Replay scores a fixed number of blocks. Device positions bound each row's top-k.
            score_blocks = moving or (start + count) // index_state.compression_ratio
            if score_blocks > metadata.score_blocks:
                raise ValueError("QSA score width exceeds prefill metadata capacity")
            # A draft check scores like the decode step it stands in for, replayed or not.
            checks_drafts = _GDN_STATE_ROWS_CAPTURE.get() is not None
            direct_select = not checks_drafts and index_heads == 4 and index_dim == 128
            sparse_query_ptr = (
                scratch.index_query.ptr
                + dense_rows * index_heads * index_dim * DType.FP32.itemsize
            )
            if direct_select:
                # Scores only the complete blocks each row can see (the only
                # scores top-k reads). The FP16-WMMA scorer shares each key
                # tile across 32 queries x 4 heads with FP32 accumulation;
                # the exact FP32 rows scorer remains the parity/fallback owner.
                qwen4_exp_qsa_score_rows_wmma_f16_f32(
                    sparse_query_ptr,
                    index_state.pooled_keys.ptr,
                    metadata.scores.ptr,
                    sparse_rows,
                    score_blocks,
                    start + dense_rows,
                    index_state.compression_ratio,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                qwen4_exp_qsa_score_f32(
                    sparse_query_ptr,
                    index_state.pooled_keys.ptr,
                    metadata.scores.ptr,
                    sparse_rows,
                    score_blocks,
                    index_heads,
                    index_dim,
                    stream=stream,
                    runtime=active_runtime,
                )
            # With the WMMA attention only the selection mask and the last
            # row's positions (for decode) are consumed, so the mask is
            # written straight from the scores and only the last row expands.
            mask_direct = direct_select and qsa_wmma
            expand_first = sparse_rows - 1 if mask_direct else 0
            if mask_direct:
                qwen4_exp_qsa_topk_mask_rows_f32(
                    metadata.scores.ptr,
                    scratch.wmma_mask.ptr,
                    sparse_rows,
                    start + dense_rows,
                    score_blocks,
                    mask_words,
                    index_state.compression_ratio,
                    index_state.block_budget,
                    stream=stream,
                    runtime=active_runtime,
                )
            expand_row = dense_rows + expand_first
            qwen4_exp_qsa_topk_expand_rows_f32_i64(
                metadata.scores.ptr
                + expand_first * score_blocks * DType.FP32.itemsize,
                metadata.positions.ptr + expand_row * DType.INT64.itemsize,
                metadata.selected_positions.ptr
                + expand_row * metadata.selection_capacity * DType.INT64.itemsize,
                metadata.selected_counts.ptr + expand_row * DType.INT32.itemsize,
                sparse_rows - expand_first,
                score_blocks,
                metadata.selection_capacity,
                index_state.compression_ratio,
                index_state.block_budget,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            for local_row in range(dense_rows, count):
                position = start + local_row
                selected_count = index_state.select_positions_device(
                    scratch.index_query.ptr
                    + local_row * index_heads * index_dim * DType.FP32.itemsize,
                    query_position=position,
                    output_positions_ptr=metadata.selected_positions.ptr
                    + local_row
                    * metadata.selection_capacity
                    * DType.INT64.itemsize,
                    output_count_ptr=metadata.selected_counts.ptr
                    + local_row * DType.INT32.itemsize,
                    key_norm_weight_ptr=weights.index_k_norm_weight_ptr,
                    rotary_dim=index_rotary_dim,
                    theta=theta,
                    eps=eps,
                    stream=stream,
                )
                if selected_count > metadata.selection_capacity:
                    raise ValueError("QSA selection exceeds prefill metadata capacity")
        last_row = count - 1
        positions = metadata.selected_positions.ptr + last_row * metadata.selection_capacity * DType.INT64.itemsize
        selected = metadata.selected_counts.ptr + last_row * DType.INT32.itemsize
        if moving:
            qwen4_exp_publish_selection(
                index_state.selected_positions.ptr, positions, index_state.selected_count.ptr,
                selected, index_state.selected_positions.nbytes // DType.INT64.itemsize,
                stream=stream, runtime=active_runtime)
        else:
            active_runtime.memcpy_async(
                index_state.selected_positions.ptr, positions, index_state.selected_positions.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE, stream)
            active_runtime.memcpy_async(
                index_state.selected_count.ptr, selected, DType.INT32.itemsize,
                HipMemcpyKind.DEVICE_TO_DEVICE, stream)
        if qsa_wmma:
            selected_offset = (
                dense_rows * metadata.selection_capacity * DType.INT64.itemsize
            )
            if not mask_direct:
                qwen4_exp_qsa_wmma_selection_mask(
                    metadata.selected_positions.ptr + selected_offset,
                    metadata.selected_counts.ptr + dense_rows * DType.INT32.itemsize,
                    scratch.wmma_mask.ptr,
                    rows=sparse_rows,
                    selected_stride=metadata.selection_capacity,
                    mask_words=mask_words,
                    stream=stream,
                    runtime=active_runtime,
                )
            qwen4_exp_qsa_wmma_attention_f32(
                scratch.query.ptr + dense_rows * q_width * DType.FP32.itemsize,
                scratch.wmma_k_f16.ptr,
                scratch.wmma_v_f16.ptr,
                scratch.context.ptr + dense_rows * q_width * DType.FP32.itemsize,
                query_heads=query_heads,
                rows=sparse_rows,
                start_position=start + dense_rows,
                mask_ptr=scratch.wmma_mask.ptr,
                mask_words=mask_words,
                stream=stream,
                runtime=active_runtime,
            )
        sparse_attention_rows = qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32
        backend = str(weights.projections["attn_q"].backend)
        if qwen4_exp_qsa_h256_wave_prefill_selected(
            head_dim=head_dim, rows=sparse_rows, backend=backend,
            block_size=attention_state.block_size, published=h256_mode,
        ):
            sparse_key=_qwen4_exp_qsa_prefill_head_key(
                KernelKey(backend,"qsa_sparse_attention","bf16_kv",
                          qwen4_exp_qsa_h256_wave_prefill_variant(h256_mode)),
                query_heads=query_heads, kv_heads=kv_heads, mode=head_mode,
                rows=sparse_rows, selected_stride=metadata.selection_capacity)
            sparse_attention_rows = resolve(
                backend=sparse_key.backend,layer=sparse_key.layer,
                quant=sparse_key.quant,variant=sparse_key.variant)
        elif _qwen4_exp_qsa_wave32_selected(
            head_dim=head_dim, published=qsa_wave32
        ):
            sparse_attention_rows = (
                qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32
            )
        if not qsa_wmma:
            ordered_key = None if int8_kv else _ordered_narrow_qsa_key(
                backend, sparse_rows, metadata.selection_capacity, attention_state.block_size,
                query_heads, kv_heads, head_dim,
                split_sparse=getattr(qsa_flash_prefill_policy, 'split_sparse', False))
            launch_kwargs = {}
            if int8_kv:
                sparse_attention_rows = int8_attention(weights)
                launch_kwargs['workspace'] = int8_workspace(
                    scratch, rows=sparse_rows, query_heads=query_heads,
                    stride=metadata.selection_capacity)
            if ordered_key is not None:
                sparse_attention_rows = resolve(
                    backend=ordered_key.backend, layer=ordered_key.layer,
                    quant=ordered_key.quant, variant=ordered_key.variant)
                launch_kwargs['workspace'] = scratch.ordered_attention_scratch(
                    query_heads=query_heads, selected_count=sparse_rows * metadata.selection_capacity)
            sparse_attention_rows(
                scratch.query.ptr + dense_rows * q_width * DType.FP32.itemsize,
                attention_state.key_cache.ptr,
                attention_state.value_cache.ptr,
                metadata.selected_positions.ptr
                + dense_rows * metadata.selection_capacity * DType.INT64.itemsize,
                metadata.selected_counts.ptr + dense_rows * DType.INT32.itemsize,
                scratch.context.ptr + dense_rows * q_width * DType.FP32.itemsize,
                metadata.spans(start_row=dense_rows, rows=sparse_rows, decode=True),
                rows=sparse_rows,
                selected_stride=metadata.selection_capacity,
                block_size=attention_state.block_size,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                scale=head_dim ** -0.5,
                stream=stream,
                runtime=active_runtime,
                **launch_kwargs,
            )
    if output_rows is None:
        output_runs: tuple[tuple[int, int], ...] = ((0, int(count)),)
    else:
        normalized = tuple(sorted({int(row) for row in output_rows}))
        if any(row < 0 or row >= count for row in normalized):
            raise ValueError("QSA output rows must lie within the chunk")
        runs: list[tuple[int, int]] = []
        for row in normalized:
            if runs and runs[-1][0] + runs[-1][1] == row:
                runs[-1] = (runs[-1][0], runs[-1][1] + 1)
            else:
                runs.append((row, 1))
        output_runs = tuple(runs)
    for output_start, output_count in output_runs:
        gated_f16 = 0
        # The gated context's F16 image goes to the wide-route workspace and
        # is declared, so the output projection skips its own conversion.
        workspace = wide_f16_activation_workspace()
        # Only the register tiles read padded rows.
        pad = 0 if _register_tiles(weights.projections["attn_output"], "linear", register_tiles.REGISTER_TILES_VARIANT,
                                   output_count, q_width, hidden) is None else ROW_PAD
        if workspace is not None and workspace.nbytes >= output_count * (q_width + pad) * 2:
            _invalidate_wide_f16_pair()
            gated_f16 = workspace.ptr
        context_ptr = scratch.context.ptr + output_start * q_width * DType.FP32.itemsize
        q_projected_ptr = (
            scratch.q_projected.ptr + output_start * q_width * 2 * DType.FP32.itemsize
        )
        gated_ptr = scratch.gated.ptr + output_start * q_width * DType.FP32.itemsize
        qwen4_exp_qsa_gate_context_strided_f32(
            context_ptr,
            q_projected_ptr,
            0 if gated_f16 and pad else gated_ptr,  # The tiles read the image and nothing else does.
            output_count * q_width,
            head_dim,
            output_f16_ptr=gated_f16,
            f16_width=q_width,
            f16_pad=pad,
            stream=stream,
            runtime=active_runtime,
        )
        if gated_f16:
            declare_f16_mirror(gated_ptr, output_count * q_width, gated_f16, width=q_width, stride=q_width + pad)
        _prefill_projection(
            weights.projections["attn_output"],
            gated_ptr,
            scratch.output.ptr + output_start * hidden * DType.FP32.itemsize,
            output_count,
            q_width,
            hidden,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream,
            runtime=active_runtime,
        )
        if gated_f16:
            invalidate_f16_mirror()
    if not defer_decode_position:
        attention_state.set_position(start + count - 1)
    return scratch.output


# From how many rows on a prompt piece leaves a residual write to the next mixer.
_FUSED_WRITE_ROWS = contextvars.ContextVar('qwen4_fused_write_rows', default=1024)


@contextlib.contextmanager
def _prompt_writes(owner):
    """Fuse the residual writes of every piece that the mixer of prompts takes, where this owner's plan has that."""

    fused = getattr(owner, "gr_wide", False) and is_registered(KernelKey(
        str(owner.backend), "gr_write+gr_grouped_rmsnorm", "gguf_q8_0", qwen4_exp_prompt_mixer.COMBINE_VARIANT))
    token = _FUSED_WRITE_ROWS.set(qwen4_exp_prompt_mixer.LEAST_ROWS if fused else 1024)
    try:
        yield
    finally:
        _FUSED_WRITE_ROWS.reset(token)


class ResidualWrite(NamedTuple):
    """A write of a block's output to the four streams of a residual that the next mixer launches."""

    source_ptr: int
    block_ptr: int
    logits_ptr: int
    block_bf16: bool = False
    prior_ptr: int = 0  # The FP32 block of a write that the layer's middle mixer held, and its logits.
    prior_logits_ptr: int = 0
    experts: qwen4_exp_prompt_mixer.ExpertSum | None = None  # In place of the block.

    @property
    def settles(self) -> bool:
        """Whether only the kernel that ends a layer can launch it."""

        return bool(self.prior_ptr or self.experts)


def _settle_write(write: ResidualWrite, output_ptr: int, *outputs, rows: int, hidden: int, eps: float = 1e-6, **launch):
    qwen4_exp_prompt_mixer.qwen4_exp_prompt_settle(
        write.source_ptr, write.logits_ptr, output_ptr, *outputs, rows=rows, hidden=hidden, eps=eps,
        block_ptr=0 if write.experts else write.block_ptr, experts=write.experts, prior_ptr=write.prior_ptr,
        prior_logits_ptr=write.prior_logits_ptr, **launch)


def _qwen4_exp_gr_pending_write(
    rows: int, source_ptr: int, block_ptr: int, logits_ptr: int,
) -> ResidualWrite | None:
    """Defer a prefill residual write into the next read's norm launch.

    Keep the 1024-row prefill floor, except where the mixer of prompts takes
    shorter pieces. Narrow state-row verification uses the decode write +
    norm instead. Exact parity is covered by
    `tests/test_gpu_qwen4exp_gr_write_norm.py`.
    """

    if rows < _FUSED_WRITE_ROWS.get() and not (2 <= rows <= 8 and _VERIFY_GR_DECODE_ROWS.get()):
        return None
    return ResidualWrite(int(source_ptr), int(block_ptr), int(logits_ptr))


def _qwen4_exp_gr_defer_write(
    defer_write: list | None, rows: int, source_ptr: int, block_ptr: int,
    logits_ptr: int, *, experts=None, held: ResidualWrite | None = None,
) -> bool:
    """Hand a layer's final BF16 residual write to the next layer's read, with the one its middle mixer held."""

    if defer_write is None or _qwen4_exp_gr_pending_write(rows, 1, 1, 1) is None:
        return False
    write = ResidualWrite(int(source_ptr), int(block_ptr), int(logits_ptr), True, experts=experts)
    if held is not None:
        write = write._replace(source_ptr=held.source_ptr, prior_ptr=held.block_ptr, prior_logits_ptr=held.logits_ptr)
    defer_write.append(write)
    return True


def _qwen4_exp_gr_flush_write(
    pending_write: ResidualWrite, output_ptr: int, rows: int,
    branches: int, hidden: int, *, stream: int, runtime: HipRuntime,
) -> None:
    """Launch a deferred residual write on its own."""

    if pending_write.settles:
        _settle_write(pending_write, output_ptr, rows=rows, hidden=hidden, stream=stream, runtime=runtime)
        return
    source_ptr, block_ptr, logits_ptr, block_bf16 = pending_write[:4]
    write = qwen4_exp_gr_write_bf16_bf16 if block_bf16 else qwen4_exp_gr_write_bf16_f32
    write(source_ptr, block_ptr, logits_ptr, output_ptr, rows, branches, hidden,
          stream=stream, runtime=runtime)


def _run_qwen4_exp_gr_norm_down(
    residual_ptr, norm_weight_ptr, down_weight, scratch, *,
    rows, branches, hidden, low_rank, eps, stream, runtime,
    scale_ptr: int = 0,
    gr_iu8_policy: GRIU8Policy | None = None,
    inject_weight_ptr: int = 0,
    inject_out_ptr: int = 0,
    pending_write: ResidualWrite | None = None,
) -> bool:
    """Publish only for a qualified immediate HC-down consumer; else parent.

    ``pending_write`` is a residual write ``(source, block, inject_logits,
    block_bf16)`` whose output is ``residual_ptr``; it runs before the norm
    reads ``residual_ptr``, fused into the norm launch where it can be.

    With ``scale_ptr`` the direct launch may skip the FP32 normalized plane
    and store ``inv_rms[rows, branches]`` there instead; the return value says
    whether it did, in which case ``scratch.normalized`` is not written.
    """
    width = branches * hidden
    count = rows * width
    iu8_down = (
        _qwen4_exp_gr_iu8_down_enabled(rows, gr_iu8_policy)
        and down_weight.spec.quant_key == "gguf_q8_0"
        and width % 32 == 0
    )
    workspace = wide_f16_activation_workspace()
    unsafe_workspace = False
    if workspace is not None and workspace.nbytes >= count * 2 and not iu8_down:
        try:
            # Admission safety belongs to staging, not to the legacy loan.
            # Check before either the direct producer or the fallback can write.
            _check_norm_publication(residual_ptr, norm_weight_ptr,
                scratch.normalized.ptr, workspace.ptr, rows, branches, hidden)
            raw = down_weight.allocation("raw")
            ranges = ((scratch.low_rank.ptr, rows * low_rank * 4),
                      (raw.tensor.ptr, raw.buffer.nbytes))
            if any(ptr <= 0 or size <= 0 or ptr + size > (1 << 64) - 1
                   or workspace.ptr < ptr + size and ptr < workspace.ptr + count * 2
                   for ptr, size in ranges):
                unsafe_workspace = True
        except ValueError:
            unsafe_workspace = True
        if unsafe_workspace:
            workspace = None
    if (_qwen4_exp_gr_f16_direct_enabled(rows, low_rank) and not iu8_down
            and workspace is not None and workspace.nbytes >= count * 2
            and down_weight.spec.quant_key == "gguf_q8_0"):
        producer = KernelKey(str(down_weight.backend), "gr_grouped_rmsnorm",
                             "bf16_f32", "f32_f16_publish")
        # Only where the ordinary dispatch already runs this projection on the
        # F16 wide tile: the direct launch then changes the tile shape and who
        # converts the activation, not a single output bit.
        if is_registered(producer) and _wide_f16_consumer_key(
                down_weight, rows=rows, in_features=width,
                out_features=low_rank) is not None:
            _invalidate_wide_f16_pair()
            if pending_write is not None and not (scale_ptr and inject_out_ptr):
                _qwen4_exp_gr_flush_write(
                    pending_write, residual_ptr, rows, branches, hidden,
                    stream=stream, runtime=runtime)
                pending_write = None
            if scale_ptr and inject_out_ptr and pending_write is not None:
                # The residual write and the norm in one launch: the written
                # row is normalized from LDS instead of being read back.
                source_ptr, block_ptr, logits_ptr, block_bf16 = pending_write[:4]
                qwen4_exp_gr_write_norm_inject(
                    source_ptr, block_ptr, logits_ptr, residual_ptr,
                    norm_weight_ptr, inject_weight_ptr, workspace.ptr,
                    scale_ptr, inject_out_ptr, rows, branches, hidden, eps,
                    block_bf16=block_bf16, stream=stream, runtime=runtime,
                )
                pending_write = None
            elif scale_ptr and inject_out_ptr:
                # One block per row: the norm and the inject logits from a
                # single read of the residual.
                qwen4_exp_grouped_rmsnorm_bf16_f16_scale_inject(
                    residual_ptr, norm_weight_ptr, inject_weight_ptr,
                    workspace.ptr, scale_ptr, inject_out_ptr,
                    rows, branches, hidden, eps, stream=stream, runtime=runtime,
                )
            elif scale_ptr:
                qwen4_exp_grouped_rmsnorm_bf16_f16_scale(
                    residual_ptr, norm_weight_ptr, workspace.ptr, scale_ptr,
                    rows, branches, hidden, eps, stream=stream, runtime=runtime,
                )
            else:
                resolve(backend=producer.backend, layer=producer.layer,
                        quant=producer.quant, variant=producer.variant)(
                    residual_ptr, norm_weight_ptr, scratch.normalized.ptr,
                    workspace.ptr, rows, branches, hidden, eps,
                    stream=stream, runtime=runtime,
                )
            down = gguf_q8_0_dense_wide128x128_f16in_f32_f32_out
            pack_kwargs = {}
            if workspace.pack_nbytes:
                key = KernelKey(producer.backend, 'linear', down_weight.spec.quant_key,
                                'dense_wide128x128_f16in_f32_f32_out')
                reader = _wide_packed_key(key, rows, width, low_rank, pack_kwargs)
                if reader != key:
                    down = resolve(backend=reader.backend, layer=reader.layer,
                                   quant=reader.quant, variant=reader.variant)
            streamk_kwargs = (
                {"streamk_ptr": workspace.streamk_ptr,
                 "streamk_nbytes": workspace.streamk_nbytes}
                if workspace.streamk_ptr and not pack_kwargs else {}
            )
            down(workspace.ptr, down_weight.allocation("raw").tensor.ptr,
                 scratch.low_rank.ptr, rows, width, low_rank,
                 stream=stream, runtime=runtime, **pack_kwargs, **streamk_kwargs)
            return bool(scale_ptr)
    if pending_write is not None:
        _qwen4_exp_gr_flush_write(
            pending_write, residual_ptr, rows, branches, hidden,
            stream=stream, runtime=runtime)
    qwen4_exp_grouped_rmsnorm_bf16_f32(
        residual_ptr, norm_weight_ptr, scratch.normalized.ptr, rows, branches, hidden, eps,
        stream=stream, runtime=runtime,
    )
    if iu8_down:
        gguf_q8_0_iu8_wmma_prefill_f32_f32(
            scratch.normalized.ptr, down_weight.allocation("raw").tensor.ptr,
            scratch.low_rank.ptr, rows, width, low_rank, stream=stream, runtime=runtime,
        )
    else:
        # Alias refusal must not let ordinary staging write the same
        # unsafe alias. Shadow only this launch; the session owner is restored.
        with (wide_f16_activation_session(False) if unsafe_workspace else contextlib.nullcontext()):
            launch_gguf_linear(down_weight, scratch.normalized.ptr, scratch.low_rank.ptr,
                rows, width, low_rank, activation_dtype=GGUF_ACTIVATION_F32,
                output_dtype=GGUF_OUTPUT_F32, stream=stream, runtime=runtime)
    return False


_VERIFY_GR_DECODE_ROWS = contextvars.ContextVar('verify_gr_decode_rows', default=False)
_VERIFY_Q5K_GATE = contextvars.ContextVar('verify_q5k_gate', default=False)
_SMALL_BLOCK = contextvars.ContextVar('small_block', default=False)
SMALL_BLOCK_ROWS = range(2, 17)


@contextlib.contextmanager
def small_block_kernels(owner: Any, rows: int, *, check: bool = False, rounded_gate: bool = False):
    """Run this pass with the kernels that were made for 2 to 16 rows.

    Each of them computes a row by itself, so it does not matter whether the rows are successive tokens
    of one request or one token of each of several. The owner's plan decides about the ones that round
    differently. ``check`` keeps them on for a draft check of any size, up to each kernel's own limit.
    ``rounded_gate`` admits the Q5_K gate that skips the exact repair, for up to four rows.
    The kernels of ``few_rows`` also run a single row, so that a row has the same bits alone.
    """

    small = check or rows in SMALL_BLOCK_ROWS
    narrow = 2 <= rows <= 4
    values = (
        (_SMALL_BLOCK, small),
        (_VERIFY_GR_DECODE_ROWS, small and bool(getattr(owner, 'verify_gr_decode_rows', False))),
        (_VERIFY_Q5K_GATE, narrow and rounded_gate and bool(getattr(owner, 'verify_q5k_gate', False))),
        (_LOOM_VERIFY, owner if narrow and getattr(owner, 'loom_q8_enabled', False) else None),
    )
    tokens = [(variable, variable.set(value)) for variable, value in values]
    try:
        with few_rows(bool(getattr(owner, 'verify_gr_decode_rows', False))):
            yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


def _qwen4_exp_gr_small_m_wmma_route(
    *,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    backend: str,
    down_quant: str,
    up_quant: str,
    inject_quant: str | None,
    verify_scope: bool,
    partial_bytes: int,
) -> tuple[KernelKey | None, KernelKey | None, int]:
    """Select registered small-M WMMA GR leaves for rows 2..16 of a small block.

    Geometry and row thresholds come from measured gfx1151 operator timings:
    K256 keeps the exact shared-row DPP up and DPP down through row 4,
    K320 keeps the pack8 down through row 3, and every other covered shape uses
    WMMA from row 4 down / row 3 up. Strict verification does not set
    ``verify_scope`` and therefore keeps its existing fallback path.
    """
    if (
        not verify_scope
        or not 2 <= rows <= GR_SMALL_M_MAX_ROWS
        or branches != 4
        or hidden <= 0
        or hidden % 16 != 0
        or low_rank <= 0
        or low_rank % 32 != 0
        or down_quant != "gguf_q8_0"
        or up_quant != "gguf_q8_0"
        or inject_quant not in (None, "f32")
    ):
        return None, None, 0
    width = branches * hidden
    if width % 32 != 0:
        return None, None, 0
    split_k = GR_SMALL_M_SPLIT_K
    geometry = (branches, hidden, low_rank)
    if geometry == (4, 2048, 256):
        down_min_rows, up_min_rows = 5, 5
    elif geometry == (4, 2560, 320):
        down_min_rows, up_min_rows = 4, 2
    else:
        down_min_rows, up_min_rows = 4, 3
    down_key = KernelKey(
        str(backend), "gr_decode", "gguf_q8_0", GR_DOWN_WMMA_SMALL_M_VARIANT,
    )
    up_key = KernelKey(
        str(backend), "gr_decode", "gguf_q8_0", GR_UP_WMMA_SMALL_M_VARIANT,
    )
    selected_down = (
        down_key
        if rows >= down_min_rows
        and partial_bytes >= split_k * rows * low_rank * 4
        and is_registered(down_key)
        else None
    )
    selected_up = (
        up_key
        if rows >= up_min_rows and is_registered(up_key)
        else None
    )
    if selected_down is None and selected_up is None:
        return None, None, 0
    return selected_down, selected_up, split_k


def _one_launch_mixer(scratch, down, up, inject, *, rows, branches, hidden, low_rank):
    """The kernel that runs this whole read in one launch, or None. ``down`` and ``up`` have to be raw Q8_0."""

    if (not few_rows_enabled() or scratch.mixer_state is None or down is None or up is None
            or not qwen4_exp_mixer.supports(rows, branches, hidden, low_rank)):
        return None
    if any(weight.spec.quant_key != quant or "raw" not in weight.allocations
           for weight, quant in ((down, "gguf_q8_0"), (up, "gguf_q8_0"), (inject, "f32")) if weight is not None):
        return None
    key = KernelKey(str(down.backend), "gr_mixer", "gguf_q8_0", qwen4_exp_mixer.MIXER_VARIANT)
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) if is_registered(key) else None


def _prompt_mixer(scratch, down, up, inject, *, rows, branches, hidden, low_rank):
    """The launches of a mixer for a long prompt piece, and where the norm goes, or None.

    The normalized plane has room for what they share: half(mixed), then the norm as FP16 rows and as signed bytes.
    """

    kernels, weights = qwen4_exp_prompt_mixer, (down, up)
    if not kernels.supports(rows, branches, hidden, low_rank) or any(
            weight is None or weight.spec.quant_key != "gguf_q8_0" or "raw" not in weight.allocations
            for weight in weights) or (inject is not None and (
                inject.spec.quant_key != "f32" or "raw" not in inject.allocations)):
        return None
    norm = (rows * (hidden + ROW_PAD) * 2 + 255) // 256 * 256
    codes = norm + (kernels.norm_nbytes(rows, hidden) + 255) // 256 * 256
    if codes + kernels.codes_nbytes(rows, hidden) > scratch.normalized.nbytes:
        return None
    keys = [KernelKey(str(down.backend), layer, "gguf_q8_0", variant) for layer, variant in (
        ("gr_write+gr_grouped_rmsnorm", kernels.COMBINE_VARIANT), ("gr_down", kernels.DOWN_VARIANT),
        ("linear+gr_gated_mean", kernels.UP_MEAN_VARIANT))]
    if not all(map(is_registered, keys)):
        return None
    return (*(resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) for key in keys),
            scratch.normalized.ptr + norm, scratch.normalized.ptr + codes)


def _fill_zero(ptr: int, nbytes: int, *, stream: int, runtime: HipRuntime) -> None:
    """Clear 4-byte words on ``stream``. A recording holds kernels only, so there a kernel does it."""

    if RECORDING.get():
        from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import clear_q5_counters
        clear_q5_counters(ptr, nbytes // 4, stream=stream, runtime=runtime)
    else:
        runtime.memset_async(ptr, 0, nbytes, stream)


def run_qwen4_exp_gr_read(
    residual_ptr: int,
    norm_weight_ptr: int,
    down_weight: GGUFDeviceWeight,
    up_weight: GGUFDeviceWeight,
    inject_weight: GGUFDeviceWeight | None,
    scratch: Qwen4ExpGRScratch,
    *,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    eps: float = 1e-6,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    pending_write: ResidualWrite | None = None,
    decode_rows: bool = False,
    gr_wave_scale: bool = False,
    gr_wide: bool = False,
    gr_dpp_reduction: bool = False,
    gr_iu8_policy: GRIU8Policy | None = None,
    hold_write: bool = False,
    halves_only: bool = False,
) -> Qwen4ExpGRReadDeviceResult:
    """Execute strict grouped GR read using model-neutral resident projections.

    ``pending_write`` is the residual write that produces ``residual_ptr``; the
    read launches it first, or inside its norm launch where that is
    bit-identical. With ``hold_write`` the read may leave ``residual_ptr``
    unwritten, says so in its result, and the caller passes the write on. With
    ``halves_only`` it may likewise write the mixed rows as an FP16 image only
    (``lookup_f16_rows``); a block without kernels for that calls
    ``_widen_rows`` first.

    ``gr_wave_scale`` and ``gr_dpp_reduction`` are the owning runner's
    plan-published GR-up decisions (see :func:`gr_wave_scale` and
    :func:`gr_dpp_reduction`). They select only inside the fused-up branch, at
    at least ``WIDE_MIXER_ROWS`` rows and four branches, and only after ``gr_wide`` and the iu8 route
    have declined: those two preempt the branch, so a published wide or iu8
    route leaves the DPP and wave-scale owners unselected rather than
    competing with them. An unbound caller keeps the fused exact parent.
    """

    gr_wide = gr_wide or _WIDE_MIXERS.get()
    down_is_q8 = (
        down_weight is not None
        and down_weight.spec.quant_key == "gguf_q8_0"
        and "raw" in down_weight.allocations
    )
    down_fused_weights = down_is_q8 and (
        inject_weight is None
        or (
            inject_weight.spec.quant_key == "f32"
            and "raw" in inject_weight.allocations
        )
    )
    up_fused_weights = (
        up_weight is not None
        and up_weight.spec.quant_key == "gguf_q8_0"
        and "raw" in up_weight.allocations
    )
    # The unfused fallback re-enters this function once per scalar row. Only a
    # fused down owner can take it; a non-Q8_0 up weight keeps the batched up
    # projection, and a non-Q8_0 down weight uses the batched path below. A
    # missing placeholder weight keeps the legacy fallback so callers that
    # stub only the norm launch still exercise that path.
    decode_rows = (
        rows > 1
        and (decode_rows or _VERIFY_GR_DECODE_ROWS.get())
        and (down_is_q8 or down_weight is None)
    )
    if scratch.closed:
        raise RuntimeError("Qwen4Exp GR scratch is closed")
    if rows <= 0 or branches <= 0 or hidden <= 0 or low_rank <= 0:
        raise ValueError("rows, branches, hidden, and low_rank must be positive")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match the GR scratch owner")
    # Every read rewrites ``mixed``; an image declared by an earlier read must
    # not outlive it.
    invalidate_f16_mirror()
    mixer = _one_launch_mixer(scratch, down_weight, up_weight, inject_weight,
                              rows=rows, branches=branches, hidden=hidden, low_rank=low_rank)
    if mixer is not None:
        source_ptr, block_ptr, logits_ptr, block_bf16 = (pending_write or (residual_ptr, 0, 0, False))[:4]
        mixer(
            source_ptr, block_ptr, logits_ptr, residual_ptr, norm_weight_ptr,
            down_weight.allocation("raw").tensor.ptr, up_weight.allocation("raw").tensor.ptr,
            0 if inject_weight is None else inject_weight.allocation("raw").tensor.ptr,
            scratch.normalized.ptr, scratch.mixed.ptr, scratch.gate.ptr, scratch.inject_logits.ptr,
            scratch.mixer_state.ptr, rows=rows, hidden=hidden, rank=low_rank, eps=eps, block_bf16=block_bf16,
            stream=stream, runtime=active_runtime,
        )
        # Nothing reads the gate, so its place holds the rows in half precision for the next products.
        declare_f16_mirror(scratch.mixed.ptr, rows * hidden, scratch.gate.ptr)
        return Qwen4ExpGRReadDeviceResult(normalized=scratch.normalized, gate=scratch.gate,
                                          mixed=scratch.mixed, inject_logits=scratch.inject_logits)
    residual_width = branches * hidden
    prompt = None
    if (not decode_rows and _qwen4_exp_gr_wide_enabled(rows, low_rank, gr_wide)
            and not _qwen4_exp_gr_iu8_enabled(rows, gr_iu8_policy)
            and not _qwen4_exp_gr_iu8_down_enabled(rows, gr_iu8_policy)):
        prompt = _prompt_mixer(scratch, down_weight, up_weight, inject_weight,
                               rows=rows, branches=branches, hidden=hidden, low_rank=low_rank)
    if prompt is not None:
        combine, down, up, norm_ptr, codes_ptr = prompt
        common = {"rows": rows, "stream": stream, "runtime": active_runtime}
        outputs = (norm_weight_ptr, 0 if inject_weight is None else inject_weight.allocation("raw").tensor.ptr,
                   norm_ptr, codes_ptr, scratch.inject_logits.ptr)
        held = False
        if pending_write is not None and pending_write.settles:
            _settle_write(pending_write, residual_ptr, *outputs, hidden=hidden, eps=eps, **common)
        else:
            source_ptr, block_ptr, logits_ptr, block_bf16 = (pending_write or (residual_ptr, 0, 0, False))[:4]
            held = hold_write and bool(block_ptr) and not block_bf16 and logits_ptr != scratch.inject_logits.ptr
            combine(source_ptr, block_ptr, logits_ptr, 0 if held else residual_ptr, *outputs, hidden=hidden, eps=eps,
                    block_bf16=block_bf16, **common)
        if inject_weight is None:
            _fill_zero(scratch.inject_logits.ptr, rows * branches * 4, stream=stream, runtime=active_runtime)
        down(codes_ptr, down_weight.allocation("raw").tensor.ptr, scratch.low_rank.ptr,
             width=residual_width, rank=low_rank, **common)
        half_ptr, stride = scratch.normalized.ptr, hidden + ROW_PAD
        up(scratch.low_rank.ptr, up_weight.allocation("raw").tensor.ptr, norm_ptr,
           0 if halves_only else scratch.mixed.ptr, half_ptr,
           rank=low_rank, hidden=hidden, half_stride=stride, **common)
        declare_f16_mirror(scratch.mixed.ptr, rows * hidden, half_ptr, width=hidden, stride=stride)
        return Qwen4ExpGRReadDeviceResult(normalized=scratch.normalized, gate=scratch.gate, mixed=scratch.mixed,
                                          inject_logits=scratch.inject_logits, write_held=held,
                                          halves_only=halves_only)
    if pending_write is not None and pending_write.settles:
        _qwen4_exp_gr_flush_write(pending_write, residual_ptr, rows, branches, hidden, stream=stream,
                                  runtime=active_runtime)
        pending_write = None
    if (
        _qwen4_exp_gr_decode_fused_enabled(1 if decode_rows else rows, branches, hidden, low_rank)
        and down_fused_weights
    ):
        write_norm = None
        if (pending_write is not None and (branches, hidden) == (4, 2048)
                and 1 <= rows <= 8):
            key = KernelKey(str(down_weight.backend), 'gr_write+gr_grouped_rmsnorm',
                            'bf16_f32', GR_WRITE_NORM_DECODE)
            if is_registered(key):
                write_norm = resolve(backend=key.backend, layer=key.layer,
                                     quant=key.quant, variant=key.variant)
        grid_k256 = (branches, hidden, low_rank) == (4, 2048, 256) and (
            rows == 1 or _VERIFY_GR_DECODE_ROWS.get()
        )
        if write_norm is not None:
            write_norm(*pending_write[:3], residual_ptr, norm_weight_ptr, scratch.normalized.ptr,
                       eps, rows=rows, block_bf16=pending_write[3],
                       stream=stream, runtime=active_runtime)
        else:
            if pending_write is not None:
                _qwen4_exp_gr_flush_write(
                    pending_write, residual_ptr, rows, branches, hidden,
                    stream=stream, runtime=active_runtime)
            qwen4_exp_grouped_rmsnorm_bf16_f32(
                residual_ptr, norm_weight_ptr, scratch.normalized.ptr, rows, branches,
                hidden, eps, stream=stream, runtime=active_runtime,
            )
        small_down_key, small_up_key, small_split_k = _qwen4_exp_gr_small_m_wmma_route(
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            backend=str(down_weight.backend),
            down_quant=down_weight.spec.quant_key,
            up_quant=up_weight.spec.quant_key,
            inject_quant=(
                None if inject_weight is None else inject_weight.spec.quant_key
            ),
            verify_scope=bool(_VERIFY_GR_DECODE_ROWS.get()),
            partial_bytes=(
                scratch.wmma_partial.nbytes if scratch.wmma_partial is not None else 0
            ),
        )
        if small_down_key is not None:
            resolve(
                backend=small_down_key.backend, layer=small_down_key.layer,
                quant=small_down_key.quant, variant=small_down_key.variant,
            )(
                scratch.normalized.ptr,
                down_weight.allocation("raw").tensor.ptr,
                0 if inject_weight is None else inject_weight.allocation("raw").tensor.ptr,
                scratch.low_rank.ptr,
                scratch.inject_logits.ptr,
                scratch.wmma_partial.ptr,
                rows,
                residual_width,
                low_rank,
                small_split_k,
                1.0 / branches,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            down = qwen4_exp_gr_down_pack8_decode
            if grid_k256:
                key = KernelKey(str(down_weight.backend), "gr_decode", down_weight.spec.quant_key,
                                GR_DOWN_K256_COL2_DPP_VARIANT)
                if is_registered(key):
                    down = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
            down(
                scratch.normalized.ptr,
                down_weight.allocation("raw").tensor.ptr,
                0 if inject_weight is None else inject_weight.allocation("raw").tensor.ptr,
                scratch.low_rank.ptr,
                scratch.inject_logits.ptr,
                rows,
                residual_width,
                low_rank,
                1.0 / branches,
                stream=stream,
                runtime=active_runtime,
            )
        if small_up_key is not None:
            resolve(
                backend=small_up_key.backend, layer=small_up_key.layer,
                quant=small_up_key.quant, variant=small_up_key.variant,
            )(
                scratch.low_rank.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.normalized.ptr,
                scratch.gate.ptr,
                scratch.mixed.ptr,
                rows,
                branches,
                hidden,
                low_rank,
                stream=stream,
                runtime=active_runtime,
            )
        elif up_fused_weights:
            up = qwen4_exp_gr_up_mean_pack8_decode
            if grid_k256:
                key = KernelKey(str(up_weight.backend), "gr_decode", up_weight.spec.quant_key,
                                GR_UP_K256_DPP_VARIANT)
                if is_registered(key):
                    up = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
            up(
                scratch.low_rank.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.normalized.ptr,
                scratch.mixed.ptr,
                rows,
                branches,
                hidden,
                low_rank,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            launch_gguf_linear(
                up_weight,
                scratch.low_rank.ptr,
                scratch.gate.ptr,
                rows,
                low_rank,
                residual_width,
                activation_dtype=GGUF_ACTIVATION_F32,
                output_dtype=GGUF_OUTPUT_F32,
                stream=stream,
                runtime=active_runtime,
            )
            qwen4_exp_gated_mean_sigmoid_f32(
                scratch.normalized.ptr,
                scratch.gate.ptr,
                scratch.mixed.ptr,
                rows,
                branches,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
        return Qwen4ExpGRReadDeviceResult(
            normalized=scratch.normalized,
            gate=scratch.gate,
            mixed=scratch.mixed,
            inject_logits=scratch.inject_logits,
        )
    if decode_rows:
        # Preserve the scalar fallback when the row-independent fused kernels
        # do not cover the geometry or weight layout.
        if pending_write is not None:
            _qwen4_exp_gr_flush_write(pending_write, residual_ptr, rows, branches,
                hidden, stream=stream, runtime=active_runtime)
        widths = {"normalized": residual_width, "low_rank": low_rank,
                  "gate": residual_width, "inject_logits": branches, "mixed": hidden}
        for row in range(rows):
            views = {name: DeviceBuffer(getattr(scratch, name).ptr + row * width * 4, width * 4)
                     for name, width in widths.items()}
            run_qwen4_exp_gr_read(residual_ptr + row * residual_width * 2,
                norm_weight_ptr, down_weight, up_weight, inject_weight,
                Qwen4ExpGRScratch(**views, runtime=active_runtime), rows=1,
                gr_wave_scale=gr_wave_scale,
                gr_wide=gr_wide,
                gr_dpp_reduction=gr_dpp_reduction,
                gr_iu8_policy=gr_iu8_policy,
                branches=branches, hidden=hidden, low_rank=low_rank, eps=eps,
                stream=stream, runtime=active_runtime)
        return Qwen4ExpGRReadDeviceResult(normalized=scratch.normalized,
            gate=scratch.gate, mixed=scratch.mixed, inject_logits=scratch.inject_logits)
    # Without the FP32 normalized plane: the up epilogue and the inject logits
    # recompute bf16(residual) * inv_rms * weight, the value the norm stores,
    # so nothing downstream changes. Requires the fused up epilogue and an
    # inject projection the residual kernel covers; ``scratch.gate`` is unused
    # on this path and holds inv_rms[rows, branches].
    scale_only = (
        _qwen4_exp_gr_f16_direct_enabled(rows, low_rank)
        and _qwen4_exp_gr_wide_enabled(rows, low_rank, gr_wide)
        and not _qwen4_exp_gr_iu8_enabled(rows, gr_iu8_policy)
        and branches == 4
        and hidden % 32 == 0
        and residual_width % 2048 == 0
        and up_weight.spec.quant_key == "gguf_q8_0"
        and (inject_weight is None or inject_weight.spec.quant_key == "f32")
    )
    # The exact fused norm computes inject logits whenever this supported
    # scale-only path has an inject projection. The separate kernel remains
    # available to parity tests and the non-fused fallback.
    norm_inject = scale_only and inject_weight is not None
    scales = scratch.inv_rms_view(rows=rows, branches=branches) if scale_only else None
    scale_only = _run_qwen4_exp_gr_norm_down(
        residual_ptr, norm_weight_ptr, down_weight, scratch,
        rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
        eps=eps, stream=stream, runtime=active_runtime,
        scale_ptr=scales.ptr if scales is not None else 0,
        gr_iu8_policy=gr_iu8_policy,
        inject_weight_ptr=(
            inject_weight.allocation("raw").tensor.ptr if norm_inject else 0
        ),
        inject_out_ptr=scratch.inject_logits.ptr if norm_inject else 0,
        pending_write=pending_write,
    )
    norm_inject = norm_inject and scale_only
    qwen4_exp_scaled_silu_f32(
        scratch.low_rank.ptr,
        scratch.low_rank.ptr,
        rows * low_rank,
        1.0 / branches,
        stream=stream,
        runtime=active_runtime,
    )
    fused_up_key = KernelKey(
        str(up_weight.backend),
        "linear+gr_gated_mean",
        up_weight.spec.quant_key,
        "coltile2_branch4_rowbatch4_f32_exact",
    )
    fused_up = (
        _qwen4_exp_gr_up_sigmoid_mean_enabled(rows)
        and branches == 4
        and is_registered(fused_up_key)
    )
    gr_iu8 = fused_up and _qwen4_exp_gr_iu8_enabled(rows, gr_iu8_policy)
    gr_wide = fused_up and not gr_iu8 and _qwen4_exp_gr_wide_enabled(
        rows, low_rank, gr_wide)
    if scale_only and not gr_wide:
        # ``scratch.normalized`` was not written; only the fused wide up
        # epilogue can run without it.
        raise RuntimeError("Qwen4Exp GR scale-only norm requires the wide up route")
    if gr_wide:
        # Measured 4.38x faster than the fused exact kernel at rows=1024,
        # K=320, N=10240 (1.4925 ms against 6.5379 ms, real weights). The
        # projection is the same tile the dense route already ships. The
        # epilogue applies the sigmoid inside the gated-mean pass, which is
        # bit-identical to the separate pair and does not write the gate:
        # no caller reads it, and ``scratch.gate`` keeps the logits here.
        workspace = wide_f16_activation_workspace()
        if (_qwen4_exp_gr_f16_direct_enabled(rows, low_rank)
                and workspace is not None
                and workspace.nbytes >= rows * low_rank * 2
                and hidden % 32 == 0):
            # The F32-input tile converts the activation to F16 while staging
            # it; converting once up front feeds the same bytes to the same
            # products. The fused kernel then applies the sigmoid gated mean
            # to the logits while they are still in registers, so neither the
            # logits nor the gate reach ``scratch.gate``; no caller reads it.
            _invalidate_wide_f16_pair()
            gguf_q8_0_f32_to_f16(
                scratch.low_rank.ptr, workspace.ptr, rows * low_rank,
                stream=stream, runtime=active_runtime,
            )
            if scale_only:
                # ``scratch.normalized`` is unwritten on this path; it holds
                # half(mixed), declared so the F16-operand projections that
                # read ``mixed`` next skip their own conversion.
                mirror = (scratch.mixed_f16_view(rows=rows, hidden=hidden)
                          if _qwen4_exp_gr_f16_mirror_enabled() else None)
                qwen4_exp_gr_up_mean_residual_f16in_f32_out(
                    workspace.ptr,
                    up_weight.allocation("raw").tensor.ptr,
                    residual_ptr,
                    scales.ptr,
                    norm_weight_ptr,
                    scratch.mixed.ptr,
                    rows,
                    low_rank,
                    branches,
                    hidden,
                    out_f16_ptr=mirror.ptr if mirror is not None else 0,
                    stream=stream,
                    runtime=active_runtime,
                )
                if mirror is not None:
                    declare_f16_mirror(
                        scratch.mixed.ptr, rows * hidden, mirror.ptr
                    )
            else:
                qwen4_exp_gr_up_mean_f16in_f32_out(
                    workspace.ptr,
                    up_weight.allocation("raw").tensor.ptr,
                    scratch.normalized.ptr,
                    scratch.mixed.ptr,
                    rows,
                    low_rank,
                    branches,
                    hidden,
                    stream=stream,
                    runtime=active_runtime,
                )
        elif scale_only:
            raise RuntimeError(
                "Qwen4Exp GR scale-only norm ran without the fused up epilogue"
            )
        else:
            gguf_q8_0_dense_wide256_f32_f32_out(
                scratch.low_rank.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.gate.ptr,
                rows,
                low_rank,
                residual_width,
                stream=stream,
                runtime=active_runtime,
            )
            qwen4_exp_gated_mean_sigmoid_f32(
                scratch.normalized.ptr,
                scratch.gate.ptr,
                scratch.mixed.ptr,
                rows,
                branches,
                hidden,
                stream=stream,
                runtime=active_runtime,
                store_gate=False,
            )
    elif gr_iu8:
        # T1 candidate: iu8-WMMA projection + separate sigmoid/gated-mean
        # epilogue (the unfused epilogue kernels are the retained exact ones).
        gguf_q8_0_iu8_wmma_prefill_f32_f32(
            scratch.low_rank.ptr,
            up_weight.allocation("raw").tensor.ptr,
            scratch.gate.ptr,
            rows,
            low_rank,
            residual_width,
            stream=stream,
            runtime=active_runtime,
        )
        qwen4_exp_sigmoid_f32(
            scratch.gate.ptr,
            scratch.gate.ptr,
            rows * residual_width,
            stream=stream,
            runtime=active_runtime,
        )
        qwen4_exp_gated_mean_f32(
            scratch.normalized.ptr,
            scratch.gate.ptr,
            scratch.mixed.ptr,
            rows,
            branches,
            hidden,
            stream=stream,
            runtime=active_runtime,
        )
    elif fused_up:
        fused_up_key = _qwen4_exp_gr_wave_scale_key(
            fused_up_key, rows=rows, branches=branches,
            published=gr_wave_scale, dpp=gr_dpp_reduction)
        fused_up_key = _qwen4_exp_gr_k256_full_rows_key(
            fused_up_key, rows=rows, branches=branches, low_rank=low_rank,
            hidden=hidden,
        )
        fused_up_key = _qwen4_exp_gr_k320_full_rows_key(
            fused_up_key, rows=rows, branches=branches, low_rank=low_rank,
            hidden=hidden,
        )
        resolve(
            backend=fused_up_key.backend,
            layer=fused_up_key.layer,
            quant=fused_up_key.quant,
            variant=fused_up_key.variant,
        )(
            scratch.low_rank.ptr,
            up_weight.allocation("raw").tensor.ptr,
            scratch.normalized.ptr,
            scratch.gate.ptr,
            scratch.mixed.ptr,
            rows,
            low_rank,
            branches,
            hidden,
            stream=stream,
            runtime=active_runtime,
        )
    else:
        launch_gguf_linear(
            up_weight,
            scratch.low_rank.ptr,
            scratch.gate.ptr,
            rows,
            low_rank,
            residual_width,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream,
            runtime=active_runtime,
        )
    fused_sigmoid_mean = not fused_up and _qwen4_exp_gr_sigmoid_mean_fused(rows)
    if not fused_up and not fused_sigmoid_mean:
        qwen4_exp_sigmoid_f32(
            scratch.gate.ptr,
            scratch.gate.ptr,
            rows * residual_width,
            stream=stream,
            runtime=active_runtime,
        )
    if inject_weight is None:
        if stream:
            _fill_zero(scratch.inject_logits.ptr, rows * branches * 4, stream=stream, runtime=active_runtime)
        else:
            active_runtime.memset(scratch.inject_logits.ptr, 0, rows * branches * 4)
    elif norm_inject:
        pass  # written by the norm launch
    elif scale_only:
        qwen4_exp_gr_inject_bf16_f32(
            residual_ptr,
            norm_weight_ptr,
            scales.ptr,
            inject_weight.allocation("raw").tensor.ptr,
            scratch.inject_logits.ptr,
            rows,
            branches,
            hidden,
            stream=stream,
            runtime=active_runtime,
        )
    else:
        launch_gguf_linear(
            inject_weight,
            scratch.normalized.ptr,
            scratch.inject_logits.ptr,
            rows,
            residual_width,
            branches,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream,
            runtime=active_runtime,
        )
    if not fused_up:
        gated_mean = (
            qwen4_exp_gated_mean_sigmoid_f32
            if fused_sigmoid_mean
            else qwen4_exp_gated_mean_f32
        )
        gated_mean(
            scratch.normalized.ptr,
            scratch.gate.ptr,
            scratch.mixed.ptr,
            rows,
            branches,
            hidden,
            stream=stream,
            runtime=active_runtime,
        )
    return Qwen4ExpGRReadDeviceResult(
        normalized=scratch.normalized,
        gate=scratch.gate,
        mixed=scratch.mixed,
        inject_logits=scratch.inject_logits,
    )


def _qwen4_exp_qsa_dense_fixed256_enabled(rows: int) -> bool:
    return rows >= 2


def _qwen4_exp_qsa_dense_head_pair_key(
    backend: str, *, start: int, rows: int, block_size: int, query_heads: int,
    kv_heads: int, head_dim: int, capacity: int,
) -> KernelKey | None:
    # Head sharing regresses long/continuation contexts and the 128-row public case.
    if (start != 0 or not 320 <= rows <= 768
        or (block_size, query_heads, kv_heads, head_dim) != (256, 16, 2, 256)
        or not rows <= capacity <= (2**31 - 1) // 512):
        return None
    key = KernelKey(backend, "qsa_dense_prefill", "bf16_kv", QSA_DENSE_HEAD_PAIR_VARIANT)
    return key if is_registered(key) else None


def _qwen4_exp_q51_register_cache_key(
    key: KernelKey, *, rows: int, in_features: int, published: bool = False,
) -> KernelKey:
    """Select the Q5_1 register-cache sibling of the folded-pair owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q51_register_cache`), not a process-wide switch: the production plan
    publishes the register-cache fallback for the rows>=512 K640 scope, and
    every plan that keeps the folded-pair parent publishes ``False``. The
    guards stay dispatch-time - rows, in_features, the folded-pair parent
    variant, and a registry that must actually carry the leaf - so an unbound
    runner or a missing registration keeps the parent. The downstream
    row-publish sibling is a separate decision that reads this leaf's variant.
    """

    if (rows < 512 or in_features != 640
            or key.variant != "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend,key.layer,key.quant,
                          "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


# GDN serial-prefill norm/gate owner. The execution profile publishes the
# decision to the owning runner: the narrow checked-index leaf inside its
# Hk16/Hv48/D128 2..4096-row bounds, the wide wave-norm leaf wherever the
# wave-norm admission applies, and ``None`` (the register parent) everywhere
# else. An unbound runner, an unknown value, or a leaf the registry does not
# carry keeps the parent, and rows outside the narrow bound still select the
# wide leaf. Diagnostic arms bind the value on the runner they measure, so
# neither arm writes a process-wide switch.
GDN_PREFILL_PARENT_VARIANT = "qwen4exp_sigmoid_register_prefill"
GDN_PREFILL_WIDE_VARIANT = "qwen4exp_sigmoid_wave_norm_prefill"
GDN_PREFILL_NARROW_VARIANT = "qwen4exp_sigmoid_wave_norm_narrow_prefill"
GDN_PREFILL_PRESCALE_VARIANT = "qwen4exp_sigmoid_prescale_prefill"
_GDN_PREFILL_UNSET = object()


@contextlib.contextmanager
def gdn_prefill_variant(runner: Any, variant: str | None | object = _GDN_PREFILL_UNSET):
    """Bind an explicit serial-prefill owner for a diagnostic arm.

    ``None`` selects the register parent and a wide/narrow name selects that
    leaf; leaving ``variant`` unset keeps whatever the profile published. The
    binding is a mutable runner field, so it stays in force for as long as the
    scope is open - a prefill that suspends between layer yields keeps the arm
    bound - and the published value is restored on exit, including on an
    exception.
    """

    prior = getattr(runner, "gdn_prefill_variant", None)
    if variant is not _GDN_PREFILL_UNSET:
        runner.gdn_prefill_variant = variant
    try:
        yield prior
    finally:
        runner.gdn_prefill_variant = prior


# GDN tile-16 prefill selection. The production plan opens the columnwarp gate
# and the runner's own decision admits the tile-16 owner inside it for the
# binding Hk16/Hv48/D128 envelope; the columnwarp parent serves everything else
# and remains the immediate rollback, with the serial strict route registered
# below both. Diagnostics bind the parent on the runner they measure instead
# of changing process-wide state.
_GDN_TILE16_UNSET = object()


@contextlib.contextmanager
def gdn_tile16_prefill(runner: Any, enabled: bool | object = _GDN_TILE16_UNSET):
    """Bind the tile-16 GDN prefill branch for a diagnostic arm.

    ``False`` pins the columnwarp parent for the measured window and ``True``
    restores the production owner; leaving ``enabled`` unset keeps whatever the
    runner carries. The binding is a mutable runner field, so it stays in force
    across a prefill that suspends between layer yields, and the prior value is
    restored on exit, including on an exception.
    """

    prior = getattr(runner, "gdn_tile16_prefill", True)
    if enabled is not _GDN_TILE16_UNSET:
        runner.gdn_tile16_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.gdn_tile16_prefill = prior


# GDN peer prefill ownership. The production plan publishes the certified global
# layer scope on the owning runner instead of a process-wide switch: inside that
# scope the peer owner reads the compact Q/K/V projections straight out of the
# pre-projection buffer, every layer outside it keeps the columnwarp parent, and
# the serial sigmoid owner stays registered below both. Strict, and every plan
# that falls back to the strict binder, publishes no scope at all. Diagnostics
# bind the scope on the runner they measure - `False` for the serial owners,
# `"all"` or a numeric set for an explicit one - which is the same state the
# plan publishes.
_GDN_PEER_UNSET = object()


def _gdn_peer_scope_value(scope: bool | str | None) -> str | None:
    if scope is None or scope is False:
        return None
    if scope is True:
        return GDN_PEER_CERTIFIED_SCOPE
    return str(scope)


@contextlib.contextmanager
def gdn_peer_prefill(
    runner: Any, scope: bool | str | None | object = _GDN_PEER_UNSET
):
    """Bind the GDN peer prefill owner's layer scope for a diagnostic arm.

    ``False`` or ``None`` binds the serial sigmoid owners for the measured
    window, ``True`` restores the certified global layers 35-47, and a string
    names an explicit scope (``"all"`` for every layer, ``"0-34"`` or
    ``"35,40,47"`` for a numeric set). Leaving ``scope`` unset keeps whatever
    the runner carries. The binding is a mutable runner field, so it stays in
    force across a prefill that suspends between layer yields, and the prior
    value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "gdn_peer_prefill_layers", None)
    if scope is not _GDN_PEER_UNSET:
        runner.gdn_peer_prefill_layers = _gdn_peer_scope_value(scope)
    try:
        yield prior
    finally:
        runner.gdn_peer_prefill_layers = prior


# GDN columnwarp enablement. The production plan publishes the gate on the
# owning generator and runner; the prefill chunk forwards it to the token mixer,
# where it decides whether the tiled GDN branch runs at all. The layer allowlist
# stays a process key: the gate decides whether, the list decides which layers.
# An unbound runner, the strict binder and every plan that falls back to it keep
# the serial strict owners.
_GDN_COLWARPS_UNSET = object()


def _gdn_colwarps_prefill_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def gdn_colwarps_prefill(
    owner: Any, enabled: bool | object = _GDN_COLWARPS_UNSET
):
    """Bind the GDN columnwarp enablement gate for a diagnostic arm.

    ``False`` closes the gate so the serial strict owners run, ``True`` restores
    the tiled branch, and leaving ``enabled`` unset keeps whatever the owner
    carries. The binding is a mutable field, so it stays in force across a
    prefill that suspends between layer yields, and the prior value is restored
    on exit, including on an exception. A generator binds its current runner
    with it; a bare runner is bound alone. The layer allowlist is a separate
    process key and is untouched.
    """

    targets = _gdn_colwarps_prefill_targets(owner)
    prior = [
        (target, getattr(target, "gdn_colwarps_prefill", False))
        for target in targets
    ]
    if enabled is not _GDN_COLWARPS_UNSET:
        for target in targets:
            target.gdn_colwarps_prefill = bool(enabled)
    try:
        yield prior[0][1]
    finally:
        for target, value in prior:
            target.gdn_colwarps_prefill = value


# GDN conv prefill ownership. Production runs the exact bulk conv owner for
# every chunk wider than one row and keeps the per-row decode-conv loop below it
# as the arithmetic reference. It is request-local state: the prefill chunk path
# forwards the owning runner's decision to the token mixer, so a diagnostic that
# needs the serial comparison binds it on the runner it measures.
_GDN_EXACT_CONV_UNSET = object()


@contextlib.contextmanager
def gdn_exact_bulk_conv(
    runner: Any, enabled: bool | object = _GDN_EXACT_CONV_UNSET
):
    """Bind the GDN conv prefill owner for a diagnostic arm.

    ``False`` pins the per-row serial fallback for the measured window and
    ``True`` restores the exact bulk owner; leaving ``enabled`` unset keeps
    whatever the runner carries. The prior value is restored on exit, including
    on an exception.
    """

    prior = getattr(runner, "gdn_exact_bulk_conv", True)
    if enabled is not _GDN_EXACT_CONV_UNSET:
        runner.gdn_exact_bulk_conv = bool(enabled)
    try:
        yield prior
    finally:
        runner.gdn_exact_bulk_conv = prior


# Q5_1 row-publish selection. The production plan declares the row-publish
# owner for the rows>=512 K640 grouped Q5_1 down scope; the binder publishes
# that decision to the owning runner, and the dispatch-time selector keeps its
# rows/K640/parent-variant/registration guards. It is request-local state, so a
# diagnostic arm binds it on the runner it measures instead of writing a
# process-wide switch.
# Q5_1 register-cache selection. The production plan publishes the
# register-cache fallback owner for the rows>=512 K640 grouped Q5_1 down scope;
# the binder publishes that decision to the owning runner, and the dispatch-time
# selector keeps its rows/K640/folded-pair-parent/registration guards. It is the
# parent of the row-publish sibling, which replaces it wherever that plan
# publishes the row-publish decision. It is request-local state, so a diagnostic
# arm binds it on the runner it measures instead of writing a process-wide
# switch.
_Q51_REGISTER_CACHE_UNSET = object()


@contextlib.contextmanager
def q51_register_cache(
    runner: Any, enabled: bool | object = _Q51_REGISTER_CACHE_UNSET,
):
    """Bind the Q5_1 register-cache selection for a diagnostic arm.

    ``True`` selects the register-cache sibling of the folded-pair owner inside
    its rows>=512 K640 scope and ``False`` keeps that scalar parent; leaving
    ``enabled`` unset keeps whatever the plan published. The binding is a
    mutable runner field, so it stays in force for as long as the scope is open
    and the published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q51_register_cache", False)
    if enabled is not _Q51_REGISTER_CACHE_UNSET:
        runner.q51_register_cache = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_register_cache = prior


_Q51_ROW_PUBLISH_UNSET = object()


@contextlib.contextmanager
def q51_row_publish(runner: Any, enabled: bool | object = _Q51_ROW_PUBLISH_UNSET):
    """Bind the Q5_1 row-publish selection for a diagnostic arm.

    ``True`` selects the row-publish sibling inside its rows>=512 K640 scope and
    ``False`` keeps the register-cache parent; leaving ``enabled`` unset keeps
    whatever the plan published. The binding is a mutable runner field, so it
    stays in force for as long as the scope is open and the published value is
    restored on exit, including on an exception.
    """

    prior = getattr(runner, "q51_row_publish", False)
    if enabled is not _Q51_ROW_PUBLISH_UNSET:
        runner.q51_row_publish = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_row_publish = prior


# Q8_0 down register selection. The production plan declares the register GEMV
# down owner for the rows>=512 K640 Q8_0 expert-down scope; the binder publishes
# that decision to the owning runner, and the dispatch-time selector keeps its
# rows/K640/bundle-parent/registration guards. One decision serves both MoE down
# paths, which resolve the same bundle key. It is request-local state, so a
# diagnostic arm binds it on the runner it measures instead of writing a
# process-wide switch.
_Q8_DOWN_REGISTER_UNSET = object()


@contextlib.contextmanager
def q8_down_register(runner: Any, enabled: bool | object = _Q8_DOWN_REGISTER_UNSET):
    """Bind the Q8_0 down register selection for a diagnostic arm.

    ``True`` selects the register GEMV sibling of the row4 bundle owner inside
    its rows>=512 K640 scope and ``False`` keeps the bundle parent; leaving
    ``enabled`` unset keeps whatever the plan published. The sorted grouped
    chain and the token-major mapped path resolve the same bundle key, so one
    binding moves both. The binding is a mutable runner field, so it stays in
    force for as long as the scope is open and the published value is restored
    on exit, including on an exception.
    """

    prior = getattr(runner, "q8_down_register", False)
    if enabled is not _Q8_DOWN_REGISTER_UNSET:
        runner.q8_down_register = bool(enabled)
    try:
        yield prior
    finally:
        runner.q8_down_register = prior


# Q5_1 exact grouped down gate. Production runs the exact grouped Q5_1 down
# chain for every multi-row prefill chunk; the binder publishes that decision to
# the owning runner, and the dispatch-time gate keeps its rows>=2, quant and
# production-MoE-preemptor guards. It is the gate of the chain the Q5_1 ladder
# sits inside, so closing it falls through to the sorted/WMMA owners below and
# makes every rung of that ladder unreachable. It is request-local state, so a
# diagnostic arm binds it on the runner it measures instead of writing a
# process-wide switch.
_Q51_EXACT_GROUPED_DOWN_UNSET = object()


@contextlib.contextmanager
def q51_exact_grouped_down(
    runner: Any, enabled: bool | object = _Q51_EXACT_GROUPED_DOWN_UNSET,
):
    """Bind the Q5_1 exact grouped down chain gate for a diagnostic arm.

    ``False`` skips the exact grouped Q5_1 down chain for the measured window so
    the dispatch falls through to the sorted/WMMA owners below it, and ``True``
    restores the production chain; leaving ``enabled`` unset keeps whatever the
    plan published. The gate is the chain's own, so a closed gate also makes
    every Q5_1 ladder rung inside it unreachable and, with the Q4 exact gate's
    ``_ALL`` sibling cleared, takes the Q4_K exact gate/up predicate with it.
    The binding is a mutable runner field, so it stays in force for as long as
    the scope is open and the published value is restored on exit, including on
    an exception.
    """

    prior = getattr(runner, "q51_exact_grouped_down", True)
    if enabled is not _Q51_EXACT_GROUPED_DOWN_UNSET:
        runner.q51_exact_grouped_down = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_exact_grouped_down = prior


# Q5_1 F16 WMMA down owner admission. Production publishes it off: the owner is
# the down-only MX-1 diagnostic below the exact grouped Q5_1 down chain, and the
# production grouped MoE route admits it on the Q5K gate/up window by itself. It
# is request-local state, so a diagnostic arm binds it on the runner it measures
# instead of writing a process-wide switch.
_Q51_WMMA_DOWN_UNSET = object()


@contextlib.contextmanager
def q51_wmma_down(
    runner: Any, enabled: bool | object = _Q51_WMMA_DOWN_UNSET,
):
    """Bind the Q5_1 F16 WMMA down owner admission for a diagnostic arm.

    ``True`` admits the F16 WMMA compact grouped Q5_1 down owner on the chunks
    the production grouped MoE route does not own, and ``False`` keeps the
    production admission alone; leaving ``enabled`` unset keeps whatever the
    plan published. The field only decides below the exact grouped Q5_1 down
    chain, and the routed-F16 route still owns the whole
    down leg ahead of the Q5_1 branch, so an arm that names this owner closes
    those first. The binding is a mutable runner field, so it stays in force for
    as long as the scope is open and the published value is restored on exit,
    including on an exception.
    """

    prior = getattr(runner, "q51_wmma_down", False)
    if enabled is not _Q51_WMMA_DOWN_UNSET:
        runner.q51_wmma_down = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_wmma_down = prior


# Compact F16 Q4_K gate/up tile pair. The binder publishes 16/16 to the owning
# runner, and an unbound runner keeps the dispatch heuristic; a diagnostic arm
# binds a pair on the runner it measures instead of writing a process-wide
# switch. The pair only shapes the compact F16 fallback owner below the exact
# grouped Q4_K chain and the iu8 owner, never their arithmetic.
_Q4_TILE_UNSET = object()


@contextlib.contextmanager
def q4_tile_m(runner: Any, enabled: int | None | object = _Q4_TILE_UNSET):
    """Bind the compact F16 Q4_K gate/up ``tile_m`` for a diagnostic arm.

    An integer binds that tile height, and ``None`` restores the unbound
    heuristic (64 from 512 rows up, 16 below); leaving ``enabled`` unset keeps
    whatever the plan published. The binding is a mutable runner field, so it
    stays in force for as long as the scope is open and the published value is
    restored on exit, including on an exception.
    """

    prior = getattr(runner, "q4_tile_m", None)
    if enabled is not _Q4_TILE_UNSET:
        runner.q4_tile_m = enabled
    try:
        yield prior
    finally:
        runner.q4_tile_m = prior


@contextlib.contextmanager
def q4_tile_n(runner: Any, enabled: int | None | object = _Q4_TILE_UNSET):
    """Bind the compact F16 Q4_K gate/up ``tile_n`` for a diagnostic arm.

    Same protocol as :func:`q4_tile_m`; ``None`` restores the 16-wide default.
    """

    prior = getattr(runner, "q4_tile_n", None)
    if enabled is not _Q4_TILE_UNSET:
        runner.q4_tile_n = enabled
    try:
        yield prior
    finally:
        runner.q4_tile_n = prior


# Q8_0 dense WMMA prefill tile pair. The binder publishes the plan's pair on the
# owning runner and the runner binds it for each scope that can launch that
# family, so the value is execution-owned rather than process-wide; a diagnostic
# arm rebinds the pair on the runner it measures.
_Q8_WMMA_TILES_UNSET = object()


@contextlib.contextmanager
def q8_wmma_tiles(runner: Any, pair: object = _Q8_WMMA_TILES_UNSET):
    """Bind the Q8_0 dense WMMA prefill tile pair for a diagnostic arm.

    ``(tile_m, tile_n)`` binds that pair, ``None`` restores the unbound arch
    heuristic, and leaving ``pair`` unset keeps whatever the plan published. The
    pair is validated against the owner's allowed tiles when the scope is
    entered, so an unsupported or half-specified pair fails here rather than at
    the first launch. Restored on exit, including on an exception.
    """

    prior = getattr(runner, "q8_wmma_tiles", None)
    if pair is not _Q8_WMMA_TILES_UNSET:
        if pair is not None:
            pair = normalize_wmma_tile_pair(*pair)
        runner.q8_wmma_tiles = pair
    try:
        yield prior
    finally:
        runner.q8_wmma_tiles = prior


@contextlib.contextmanager
def _qwen4_exp_q8_tile_scope(owner: Any):
    """Bind the owner's Q8_0 tile pair and one-row window route for one entry.

    Every Qwen4Exp entry that can reach the Q8_0 dense WMMA prefill under an
    existing opt-in enters this, so the pair never depends on which entry the
    scheduler happened to call. An owner that published nothing binds
    ``(None, None)``: the pair is *ownership*, not an optional override, so a
    nested runner must mask whatever pair its caller had bound rather than
    inherit it.
    """

    pair = getattr(owner, "q8_wmma_tiles", None)
    with (wmma_tile_policy(*(pair if pair is not None else (None, None))),
          window_decode_session(getattr(owner, "dense_unpack_enabled", False))):
        yield


# Q4 exact grouped gate/up gate. Production runs the exact grouped Q4_K gate/up
# chain for every multi-row Q4_K/Q4_K chunk; the binder publishes that decision to
# the owning runner, and the dispatch-time gate keeps its rows>=2, quant,
# production-MoE-preemptor and joint `_ALL` guards. Closing it is the only way to
# reach the F16 compact and plain-iu8 owners below it, because the chain is tested
# before both. It is request-local state, so a diagnostic arm binds it on the
# runner it measures instead of writing a process-wide switch.
_Q4_EXACT_GROUPED_GATE_UNSET = object()


@contextlib.contextmanager
def q4_exact_grouped_gate(
    runner: Any, enabled: bool | object = _Q4_EXACT_GROUPED_GATE_UNSET,
):
    """Bind the Q4_K exact grouped gate/up chain gate for a diagnostic arm.

    ``False`` skips the exact grouped Q4_K gate/up chain for the measured window
    so the dispatch falls through to the plain-iu8 or F16 compact owner below it,
    and ``True`` restores the production chain; leaving ``enabled`` unset keeps
    whatever the plan published. The gate is the chain's own, so a closed gate
    also makes every rung of the Q4 ladder inside it unreachable - including the
    out4/expertgrid owners and the pair2/bundle preemptors - and it changes the
    grouped Q5_1 down chain's input layout, because that chain reads the combined
    gate/up buffer only while this gate is on. The binding is a mutable runner
    field, so it stays in force for as long as the scope is open and the
    published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q4_exact_grouped_gate", True)
    if enabled is not _Q4_EXACT_GROUPED_GATE_UNSET:
        runner.q4_exact_grouped_gate = bool(enabled)
    try:
        yield prior
    finally:
        runner.q4_exact_grouped_gate = prior


# Q4 exact grouped `_ALL` joint term. The chain's predicate is
# `gate and (exact_grouped_down or all)`, so `_ALL` only matters where the exact
# grouped Q5_1 down chain is off: with it on, the Q4 chain runs on every Q4_K
# multi-row chunk; with it off, the Q4 chain is restricted to chunks the Q5_1
# down chain already owns. Production keeps it on. It is request-local state, so
# a diagnostic arm binds it on the runner it measures.
_Q4_EXACT_GROUPED_ALL_UNSET = object()


@contextlib.contextmanager
def q4_exact_grouped_all(
    runner: Any, enabled: bool | object = _Q4_EXACT_GROUPED_ALL_UNSET,
):
    """Bind the Q4_K exact grouped chain's `_ALL` joint term for an arm.

    ``False`` restricts the Q4 chain to chunks where the exact grouped Q5_1 down
    chain also runs, and ``True`` extends it to every Q4_K multi-row chunk;
    leaving ``enabled`` unset keeps whatever the plan published. It is a joint
    term, not a gate: it can only narrow a chain the gate already opened, and
    with the gate off or the down chain on it changes nothing. The binding is a
    mutable runner field, so it stays in force for as long as the scope is open
    and the published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q4_exact_grouped_all", True)
    if enabled is not _Q4_EXACT_GROUPED_ALL_UNSET:
        runner.q4_exact_grouped_all = bool(enabled)
    try:
        yield prior
    finally:
        runner.q4_exact_grouped_all = prior


# Q5_1 out8 fallback selection. It is one rung of the exact grouped Q5_1 down
# ladder: the fallback below the exact expert-grid family, choosing the out8
# rowbatch8 owner over the output1 one. The expert-grid family, the exact
# iu8-risk+repair chain above it, the pair2 preemptor and the fold siblings below
# it are separate decisions; this one only moves that rung. It is request-local
# state, so a diagnostic arm binds it on the runner it measures instead of
# writing a process-wide switch.
_Q51_OUT8_UNSET = object()


@contextlib.contextmanager
def q51_out8(runner: Any, enabled: bool | object = _Q51_OUT8_UNSET):
    """Bind the Q5_1 out8 fallback rung for a diagnostic arm.

    ``False`` pins the output1 rowbatch8 base for the measured window and
    ``True`` restores the out8 owner; leaving ``enabled`` unset keeps whatever
    the plan published. The rung only decides the non-expertgrid fallback, so an
    arm that also needs the output1 leaf to launch has to move the exact expert
    grid family (and the exact iu8-risk+repair chain above it) out of the way.
    The binding is a mutable runner field, so it stays in force for as long as
    the scope is open and the published value is restored on exit, including on
    an exception.
    """

    prior = getattr(runner, "q51_out8", True)
    if enabled is not _Q51_OUT8_UNSET:
        runner.q51_out8 = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_out8 = prior


# Q4 out4 fallback selection. It is one rung of the exact grouped Q4_K gate/up
# ladder: the fallback below the exact expert-grid family, choosing the out4
# rowbatch8 owner over the strict rowbatch8 base. The routed-F16 owner, the
# chain's own switches, the exact iu8-risk+repair chain and the expert-grid
# family with its pair2/bundle preemptors are separate decisions; this one only
# moves that rung. It is request-local state, so a diagnostic arm binds it on the
# runner it measures instead of writing a process-wide switch.
_Q4_OUT4_UNSET = object()


@contextlib.contextmanager
def q4_out4(runner: Any, enabled: bool | object = _Q4_OUT4_UNSET):
    """Bind the Q4 out4 fallback rung for a diagnostic arm.

    ``False`` pins the strict rowbatch8 base for the measured window and ``True``
    restores the out4 owner; leaving ``enabled`` unset keeps whatever the plan
    published. The rung only decides the non-expertgrid fallback, so an arm that
    also needs the strict base to launch has to move the exact expert grid family
    and the exact iu8-risk+repair chain above it out of the way. The binding is a
    mutable runner field, so it stays in force for as long as the scope is open
    and the published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q4_out4", True)
    if enabled is not _Q4_OUT4_UNSET:
        runner.q4_out4 = bool(enabled)
    try:
        yield prior
    finally:
        runner.q4_out4 = prior


# Q5_1 down M1 selection. The production plan declares the M1 owner for the
# exact grouped Q5_1 down chain's small-chunk scope; the binder publishes that
# decision to the owning runner, and the dispatch-time selector keeps its exact
# expert-grid gate and the pair2/fold ladder that preempts it at rows>=64. It is
# the parent rung of that ladder, so every fold plan reads the variant this
# decision selects. It is request-local state, so a diagnostic arm binds it on
# the runner it measures instead of writing a process-wide switch.
_Q51_DOWN_M1_UNSET = object()


@contextlib.contextmanager
def q51_down_m1(
    runner: Any, enabled: bool | object = _Q51_DOWN_M1_UNSET,
):
    """Bind the Q5_1 down M1 selection for a diagnostic arm.

    ``True`` selects the M1 sibling of the expertgrid64 exact grouped Q5_1 down
    owner inside its small-chunk scope and ``False`` keeps the preceding
    expertgrid64 owner; leaving ``enabled`` unset keeps whatever the plan
    published. The pair2/fold ladder above it still preempts it at rows>=64 and
    the exact expert-grid gate still decides whether that family is selected at
    all. The binding is a mutable runner field, so it stays in force for as long
    as the scope is open and the published value is restored on exit, including
    on an exception.
    """

    prior = getattr(runner, "q51_down_m1", False)
    if enabled is not _Q51_DOWN_M1_UNSET:
        runner.q51_down_m1 = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_down_m1 = prior


# Q5_1 fold128 selection. The production plan declares the fold128 owner for
# the grouped pair2 chain's rows>=64 scope; the binder publishes that decision
# to the owning runner, and the dispatch-time selector keeps its rows/
# pair2-parent/registration guards. It is the parent of the folded-pair,
# register-cache and row-publish siblings, so every one of those plans reads the
# variant this decision selects. It is request-local state, so a diagnostic arm
# binds it on the runner it measures instead of writing a process-wide switch.
_Q51_FOLD128_PREFILL_UNSET = object()


@contextlib.contextmanager
def q51_fold128_prefill(
    runner: Any, enabled: bool | object = _Q51_FOLD128_PREFILL_UNSET,
):
    """Bind the Q5_1 fold128 selection for a diagnostic arm.

    ``True`` selects the fold128 sibling of the grouped pair2 prefill owner
    inside its rows>=64 scope and ``False`` keeps that pair2 parent; leaving
    ``enabled`` unset keeps whatever the plan published. The binding is a
    mutable runner field, so it stays in force for as long as the scope is open
    and the published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q51_fold128_prefill", False)
    if enabled is not _Q51_FOLD128_PREFILL_UNSET:
        runner.q51_fold128_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_fold128_prefill = prior


# Q5_1 folded-pair selection. The production plan declares the folded-pair
# owner for the fold128 ladder's rows>=512 scope; the binder publishes that
# decision to the owning runner, and the dispatch-time selector keeps its rows/
# fold128-parent/registration guards. It is request-local state, so a
# diagnostic arm binds it on the runner it measures instead of writing a
# process-wide switch.
_Q51_FOLD_PAIR_PREFILL_UNSET = object()


@contextlib.contextmanager
def q51_fold_pair_prefill(
    runner: Any, enabled: bool | object = _Q51_FOLD_PAIR_PREFILL_UNSET,
):
    """Bind the Q5_1 folded-pair selection for a diagnostic arm.

    ``True`` selects the folded-pair sibling of the fold128 owner inside its
    rows>=512 scope and ``False`` keeps the fold128 parent; leaving ``enabled``
    unset keeps whatever the plan published. The binding is a mutable runner
    field, so it stays in force for as long as the scope is open and the
    published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q51_fold_pair_prefill", False)
    if enabled is not _Q51_FOLD_PAIR_PREFILL_UNSET:
        runner.q51_fold_pair_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_fold_pair_prefill = prior


# PF-1 fork-b grouped Q8_0 down selection. The production plan declares the
# grouped selected-gemv owner for the sorted chain's Q8_0 down scope; the binder
# publishes that decision to the owning runner, and the dispatch-time selector
# keeps its position in the chain - the Q8_0 WMMA down owner, when a plan binds
# one, preempts it outright. It is request-local state, so a diagnostic arm
# binds it on the runner it measures instead of writing a process-wide switch.
_FORKB_GROUPED_DOWN_UNSET = object()


@contextlib.contextmanager
def forkb_grouped_down(
    runner: Any, enabled: bool | object = _FORKB_GROUPED_DOWN_UNSET,
):
    """Bind the PF-1 fork-b grouped Q8_0 down selection for a diagnostic arm.

    ``True`` routes the sorted chain's Q8_0 down through the grouped selected
    gemv (one block per (expert, out_col) pair) and ``False`` keeps the strict
    per-expert selected gemv; leaving ``enabled`` unset keeps whatever the plan
    published. It only selects when no Q8_0 WMMA down owner is bound and the
    grouped chain is active, so a plan that binds that owner leaves it inert.
    The binding is a mutable runner field, so it stays in force for as long as
    the scope is open and the published value is restored on exit, including on
    an exception.
    """

    prior = getattr(runner, "forkb_grouped_down", False)
    if enabled is not _FORKB_GROUPED_DOWN_UNSET:
        runner.forkb_grouped_down = bool(enabled)
    try:
        yield prior
    finally:
        runner.forkb_grouped_down = prior


# Q8_0 down row4 selection. The production plan declares the row4 GEMV owner
# for the sorted grouped chain's rows>=512 scope; the binder publishes that
# decision to the owning runner, and the dispatch-time selector keeps its rows/
# parent-variant/registration guards. It is the parent of the bundle and
# register siblings, which read the variant it selects. It is request-local
# state, so a diagnostic arm binds it on the runner it measures instead of
# writing a process-wide switch.
_Q8_DOWN_ROW4_PREFILL_UNSET = object()


@contextlib.contextmanager
def q8_down_row4_prefill(
    runner: Any, enabled: bool | object = _Q8_DOWN_ROW4_PREFILL_UNSET,
):
    """Bind the Q8_0 down row4 selection for a diagnostic arm.

    ``True`` selects the row4 GEMV sibling of the sorted grouped chain inside
    its rows>=512 scope and ``False`` keeps that parent; leaving ``enabled``
    unset keeps whatever the plan published. The binding is a mutable runner
    field, so it stays in force for as long as the scope is open and the
    published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q8_down_row4_prefill", False)
    if enabled is not _Q8_DOWN_ROW4_PREFILL_UNSET:
        runner.q8_down_row4_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q8_down_row4_prefill = prior


# Q8_0 down bundle selection. The production plan declares the bundle GEMV
# owner for the row4 ladder's rows>=512 scope; the binder publishes that
# decision to the owning runner, and the dispatch-time selector keeps its rows/
# row4-parent/registration guards. The register sibling downstream replaces it
# in turn. It is request-local state, so a diagnostic arm binds it on the
# runner it measures instead of writing a process-wide switch.
_Q8_DOWN_BUNDLE_PREFILL_UNSET = object()


@contextlib.contextmanager
def q8_down_bundle_prefill(
    runner: Any, enabled: bool | object = _Q8_DOWN_BUNDLE_PREFILL_UNSET,
):
    """Bind the Q8_0 down bundle selection for a diagnostic arm.

    ``True`` selects the bundle GEMV sibling of the row4 owner inside its
    rows>=512 scope and ``False`` keeps the row4 parent; leaving ``enabled``
    unset keeps whatever the plan published. The binding is a mutable runner
    field, so it stays in force for as long as the scope is open and the
    published value is restored on exit, including on an exception.
    """

    prior = getattr(runner, "q8_down_bundle_prefill", False)
    if enabled is not _Q8_DOWN_BUNDLE_PREFILL_UNSET:
        runner.q8_down_bundle_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q8_down_bundle_prefill = prior


# The token-major mapped Q8_0 expert-down owner is the same kind of
# request-local decision: the plan publishes whether the bundle leaf may serve
# the rows>=512 scope, the dispatch-time selector keeps the current call's map,
# the row count and the registration guards, and a diagnostic arm binds the
# field on the runner it measures instead of writing a process-wide switch.
_Q8_MAPPED_DOWN_UNSET = object()


@contextlib.contextmanager
def q8_mapped_down(runner: Any, enabled: bool | object = _Q8_MAPPED_DOWN_UNSET):
    """Bind the Q8_0 token-major mapped down owner for a diagnostic arm.

    ``True`` admits the row4 bundle leaf through the token-major mapped path
    when this call built the Q5_K row4 map and ``rows>=512``; ``False`` keeps
    the token-major parent, and leaving ``enabled`` unset keeps whatever the
    plan published. The binding is a mutable runner field, so it stays in force
    for as long as the scope is open and the published value is restored on
    exit, including on an exception.
    """

    prior = getattr(runner, "q8_mapped_down", False)
    if enabled is not _Q8_MAPPED_DOWN_UNSET:
        runner.q8_mapped_down = bool(enabled)
    try:
        yield prior
    finally:
        runner.q8_mapped_down = prior


# The grouped Q8_0 expert-down owner is a name, not a bool: the plan publishes
# which registered leaf serves the grouped fallback, so the guarded block-scale
# owner is a plan decision instead of a process-wide switch. An unbound owner
# keeps the unguarded WMMA parent, which is the leaf every build resolved before
# the guarded owner existed.
Q8_DOWN_WMMA_VARIANT = "selected_grouped_wmma_prefill_bf16_bf16_out"
Q8_DOWN_GUARDED_VARIANT = (
    "selected_grouped_blockscale_guarded_prefill_bf16_bf16_out"
)
_Q8_DOWN_VARIANT_UNSET = object()


def _resolve_q8_selected_down(enabled: bool | None) -> bool:
    """Resolve the explicit selected-down choice; unbound calls keep the parent."""
    return bool(enabled)


def resolve_q8_selected_down(owner: Any) -> bool:
    """Resolve the owner's selected Q8 down choice, without process input."""
    return _resolve_q8_selected_down(getattr(owner, 'q8_selected_down_enabled', None))


@contextlib.contextmanager
def q8_selected_down_enabled(owner: Any, enabled: bool | None):
    """Bind one owner and its current runner, restoring distinct prior values."""
    targets = _q8_down_variant_targets(owner)
    missing = object()
    prior = [(target, getattr(target, 'q8_selected_down_enabled', missing))
             for target in targets]
    try:
        for target in targets:
            target.q8_selected_down_enabled = None if enabled is None else bool(enabled)
        yield resolve_q8_selected_down(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q8_selected_down_enabled')
            else:
                target.q8_selected_down_enabled = value


def _qwen4_exp_q8_down_variant(variant: str | None) -> str:
    """Resolve the grouped Q8_0 expert-down owner for one dispatch.

    An explicit owner name is returned unchanged, so an unknown name fails
    loudly at the registry instead of being rewritten to a fallback, and an
    unbound owner keeps the unguarded WMMA parent. Nothing here reads the
    process environment: the owner state is the only input.
    """

    return Q8_DOWN_WMMA_VARIANT if variant is None else str(variant)


def _qwen4_exp_q8_down_guarded(variant: str) -> bool:
    """Whether this owner takes the sparse risk-buffer launch ABI."""

    return variant == Q8_DOWN_GUARDED_VARIANT


def resolve_q8_down_variant(owner: Any) -> str:
    """Return the Q8_0 down owner a generator or runner would currently use."""

    return _qwen4_exp_q8_down_variant(getattr(owner, "q8_down_variant", None))


def _q8_down_variant_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def q8_down_variant(
    owner: Any, variant: str | None | object = _Q8_DOWN_VARIANT_UNSET,
):
    """Bind the grouped Q8_0 expert-down owner for a diagnostic arm.

    A generator target also binds its current runner. Omitted preserves the
    current owner value, ``None`` restores the unbound WMMA parent, and a name
    binds that registered leaf. The binding is a mutable owner field, so it
    stays in force for as long as the scope is open and the published value is
    restored on exit, including after an exception. No allocation or resource
    work happens here.
    """

    targets = _q8_down_variant_targets(owner)
    prior = [
        (target, getattr(target, "q8_down_variant", None)) for target in targets
    ]
    try:
        if variant is not _Q8_DOWN_VARIANT_UNSET:
            bound = None if variant is None else str(variant)
            for target in targets:
                target.q8_down_variant = bound
        yield prior
    finally:
        for target, previous in prior:
            target.q8_down_variant = previous


# The tile-16 GDN prefill leaf is a name, not a bool: inside the columnwarp
# gate the plan publishes which registered recurrence owner serves the chunk, so
# the multi-column, DPP and plain tile-16 names all travel one owner slot
# instead of a process-wide switch. An unbound or empty owner keeps the
# directly imported parent, which is the leaf every build resolved before the
# registered tile-16 names existed.
_GDN_TILE16_VARIANT_UNSET = object()


def _qwen4_exp_gdn_tile16_variant(variant: str | None) -> str | None:
    """Resolve the tile-16 GDN prefill owner for one dispatch.

    ``None`` and ``""`` both mean the directly imported
    ``qwen4_exp_gdn_prefill_tiled16_f32`` parent, which is what an unbound
    runner and every strict bind publish. Any other name is returned unchanged,
    so an unknown name fails loudly at the registry instead of being rewritten
    to a fallback. Nothing here reads the process environment: the owner state
    is the only input.
    """

    if variant is None:
        return None
    name = str(variant)
    return name or None


def resolve_gdn_tile16_variant(owner: Any) -> str | None:
    """Return the tile-16 prefill owner a generator or runner would use."""

    return _qwen4_exp_gdn_tile16_variant(
        getattr(owner, "gdn_tile16_variant", None))


def keeps_gdn_row_states(owner: Any, backend: str) -> bool:
    """Whether the recurrent step that ``owner`` selects can keep the state after each row.

    A draft check reads several rows in one step, and a rejected draft token has to be taken out again.
    """
    variant = resolve_gdn_tile16_variant(owner)
    kernel = qwen4_exp_gdn_prefill_tiled16_f32 if variant is None else resolve(
        backend=backend, layer="gdn_recurrence_norm_gate", quant="f32_state", variant=variant, missing="none")
    return resolve_gdn_colwarps_prefill(owner) and bool(getattr(kernel, "supports_state_rows", False))


def _gdn_tile16_variant_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def gdn_tile16_variant(
    owner: Any, variant: str | None | object = _GDN_TILE16_VARIANT_UNSET,
):
    """Bind the tile-16 GDN prefill owner for a diagnostic arm.

    A generator target also binds its current runner. Omitted preserves the
    current owner value, ``None`` (or ``""``) restores the directly imported
    parent, and a name binds that registered leaf. The binding is a mutable
    owner field, so it stays in force for as long as the scope is open and the
    published value is restored on exit, including after an exception. The
    columnwarp gate and the serial owners below it are untouched: this scope
    only decides which leaf runs *inside* an open gate.
    """

    targets = _gdn_tile16_variant_targets(owner)
    prior = [
        (target, getattr(target, "gdn_tile16_variant", None))
        for target in targets
    ]
    try:
        if variant is not _GDN_TILE16_VARIANT_UNSET:
            bound = _qwen4_exp_gdn_tile16_variant(variant)
            for target in targets:
                target.gdn_tile16_variant = bound
        yield prior
    finally:
        for target, previous in prior:
            target.gdn_tile16_variant = previous


def _qwen4_exp_gdn_prefill_key(
    key: KernelKey, *, rows: int = 0, num_k_heads: int = 0,
    num_v_heads: int = 0, head_dim: int = 0, variant: str | None = None,
) -> KernelKey:
    if key.variant != GDN_PREFILL_PARENT_VARIANT:
        return key
    variant = str(variant or "")
    if variant == GDN_PREFILL_PRESCALE_VARIANT:
        if 2 <= rows <= 4096 and (num_k_heads, num_v_heads, head_dim) == (16, 32, 128):
            prescale = KernelKey(key.backend, key.layer, key.quant, variant)
            if is_registered(prescale):
                return prescale
        variant = GDN_PREFILL_NARROW_VARIANT
    if variant not in (GDN_PREFILL_WIDE_VARIANT, GDN_PREFILL_NARROW_VARIANT):
        return key
    if (variant == GDN_PREFILL_NARROW_VARIANT and 2 <= rows <= 4096
            and num_k_heads == 16 and num_v_heads in (32, 48) and head_dim == 128):
        narrow = KernelKey(key.backend, key.layer, key.quant,
                           GDN_PREFILL_NARROW_VARIANT)
        if is_registered(narrow):
            return narrow
    wide = KernelKey(key.backend, key.layer, key.quant, GDN_PREFILL_WIDE_VARIANT)
    return wide if is_registered(wide) else key


def _qwen4_exp_q51_row_publish_key(
    key: KernelKey, *, rows: int, in_features: int, published: bool = False,
) -> KernelKey:
    """Select the Q5_1 row-publish sibling of the register-cache prefill owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q51_row_publish`), not a process-wide switch: the production plan
    declares the row-publish owner for the rows>=512 K640 scope, and every plan
    that keeps the register-cache parent publishes ``False``. The guards stay
    dispatch-time - rows, in_features, the register-cache parent variant, and a
    registry that must actually carry the leaf - so an unbound runner or a
    missing registration keeps the parent.
    """

    if (rows < 512 or in_features != 640
            or key.variant != "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                         "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


@dataclass(frozen=True)
class ExpertGridPolicy:
    """Independent Q4 gate/up and Q5_1 down expert-grid family choices."""
    q4: bool = True
    q5: bool = True

    def __post_init__(self):
        if type(self.q4) is not bool or type(self.q5) is not bool:
            raise ValueError('expert-grid family choices must be booleans')

    def to_report(self):
        return {'q4': self.q4, 'q5': self.q5}


def resolve_expert_grid_policy(policy: ExpertGridPolicy | None) -> ExpertGridPolicy:
    """Return typed execution state or the unchanged both-family default."""
    if policy is not None:
        if not isinstance(policy, ExpertGridPolicy):
            raise TypeError('expert_grid_policy must be an ExpertGridPolicy or None')
        return policy
    return ExpertGridPolicy()


@contextlib.contextmanager
def expert_grid_policy(owner: Any, policy: ExpertGridPolicy | None):
    """Bind generator/current runner family choices and restore on exit."""
    if policy is not None and not isinstance(policy, ExpertGridPolicy):
        raise TypeError('expert_grid_policy must be an ExpertGridPolicy or None')
    missing = object()
    prior = [(target, getattr(target, 'expert_grid_policy', missing))
             for target in _q8_mmq_prefill_targets(owner)]
    try:
        for target, _ in prior:
            target.expert_grid_policy = policy
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'expert_grid_policy')
            else:
                target.expert_grid_policy = previous


def _qwen4_exp_q51_down_key(
    *,
    backend: str,
    quant: str,
    rows: int,
    in_features: int,
    q51_down_m1: bool = False,
    q51_out8: bool = True,
    q51_pair_prefill: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_register_cache: bool = False,
    q51_row_publish: bool = False,
    expert_grid_policy: ExpertGridPolicy | None = None,
) -> KernelKey:
    """The exact grouped Q5_1 down owner, before its own resolve.

    This is the ladder the chain's guards select, in dispatch order: the exact
    expert-grid family (``expert_grid_policy``), the out8 fallback rung
    (``q51_out8``, see :func:`q51_out8`), the output1 base, then the pair2
    preemptor, then the fold128/folded-pair/register-cache/row-publish siblings.
    The caller owns everything above it - ``production_grouped_moe``, the routed
    F16 owner, the chain gate and the exact iu8-risk+repair switch - so
    this function is only reached by a chunk that already runs the chain.

    Every input is either a dispatch-time guard (rows, in_features, the
    registry) or the owning runner's published decision, so the same call on the
    same runner and chunk always returns the same owner. The fold siblings only
    replace the pair2 parent variant, so they are inert while the pair2
    preemptor keeps the parent - but they are read here rather than assumed.
    """

    if resolve_expert_grid_policy(expert_grid_policy).q5:
        variant = (
            "selected_grouped_prefill_compact_rowbatch8_out8_"
            "expertgrid64_m1_bf16_bf16_out"
            if q51_down_m1
            else "selected_grouped_prefill_compact_rowbatch8_out8_"
            "expertgrid64_bf16_bf16_out"
        )
    elif q51_out8:
        variant = "selected_grouped_prefill_compact_rowbatch8_out8_bf16_bf16_out"
    else:
        variant = "selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out"
    if qwen4_exp_q51_pair_prefill_selected(
        backend, quant, rows=rows, in_features=in_features,
        published=q51_pair_prefill,
    ):
        variant = "selected_grouped_prefill_pair2_bf16_bf16_out"
    key = _qwen4_exp_q51_fold128_key(
        KernelKey(backend, "moe_linear", quant, variant), rows=rows,
        published=q51_fold128_prefill)
    key = _qwen4_exp_q51_fold_pair_key(
        key, rows=rows, published=q51_fold_pair_prefill)
    key = _qwen4_exp_q51_register_cache_key(
        key, rows=rows, in_features=in_features,
        published=q51_register_cache)
    return _qwen4_exp_q51_row_publish_key(
        key, rows=rows, in_features=in_features,
        published=q51_row_publish)


def _qwen4_exp_q51_fold_pair_key(
    key: KernelKey, *, rows: int, published: bool = False,
) -> KernelKey:
    """Select the Q5_1 folded-pair sibling of the fold128 prefill owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q51_fold_pair_prefill`), not a process-wide switch: the production
    plan declares the folded-pair owner for the rows>=512 scope, and every plan
    that keeps the fold128 parent publishes ``False``. The guards stay
    dispatch-time - rows, the fold128 parent variant, and a registry that must
    actually carry the leaf - so an unbound runner or a missing registration
    keeps the parent.
    """

    if (rows < 512 or key.variant != "selected_grouped_prefill_pair2_fold128_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


def _qwen4_exp_q51_fold128_key(
    key: KernelKey, *, rows: int, published: bool = False,
) -> KernelKey:
    """Select the Q5_1 fold128 sibling of the grouped pair2 prefill owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q51_fold128_prefill`), not a process-wide switch: the production
    plan declares the fold128 owner for the rows>=64 scope, and every plan that
    keeps the pair2 parent publishes ``False``. The guards stay dispatch-time -
    rows, the pair2 parent variant, and a registry that must actually carry the
    leaf - so an unbound runner or a missing registration keeps the parent. The
    downstream folded-pair and register-cache/row-publish siblings are separate
    decisions that read this leaf's variant.
    """

    if (rows < 64 or key.variant != "selected_grouped_prefill_pair2_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "selected_grouped_prefill_pair2_fold128_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


def _qwen4_exp_iq_grouped_gate_up_key(
    *,
    backend: str,
    gate_quant: str,
    up_quant: str,
    rows: int,
    in_features: int,
    out_features: int,
    experts: int,
    published: bool,
) -> KernelKey | None:
    """Select the grouped IQ dual gate/up owner when production publishes it.

    The key is resolved through the registry rather than keyed on a quant name:
    only the IQ prefill family carries the scalar dual grouped variant, and
    strict/unpublished callers keep the selected-GEMV fallback.
    """
    if not published or rows < 16 or gate_quant != up_quant:
        return None
    if (
        in_features <= 0
        or in_features % 256 != 0
        or out_features <= 0
        or experts <= 0
    ):
        return None
    key = KernelKey(
        backend,
        "moe_linear",
        gate_quant,
        "selected_dual_grouped_prefill_compact_bf16_bf16_out",
    )
    return key if is_registered(key) else None


def _qwen4_exp_k_grouped_down_key(
    *, backend: str, quant: str, rows: int, in_features: int,
    out_features: int, experts: int, map_ready: bool, published: bool,
    sorted_top_k: int | None = None,
) -> KernelKey | None:
    """Reuse a live expert map for exact Q5_K/Q6_K down projection."""
    if not published or not map_ready or rows < 64 or in_features % 256:
        return None
    if quant not in {"gguf_q5_k", "gguf_q6_k"}:
        return None
    if (in_features, out_features, experts) == (512, 2048, 256):
        if sorted_top_k is not None and rows * sorted_top_k >= 8192:
            key = KernelKey(backend, "linear", quant, Q5_GROUPED_K512_PINGPONG_VARIANT)
            if is_registered(key):
                return key
        for variant in (Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
                        Q6_GROUPED_K512_COL8_DPP_VARIANT,
                        "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out",
                        "selected_grouped_k512_col4_gemv_bf16_bf16_out",
                        "selected_grouped_k512_reuse_gemv_bf16_bf16_out"):
            key = KernelKey(backend, "linear", quant, variant)
            if is_registered(key):
                return key
    key = KernelKey(backend, "linear", quant, "selected_grouped_row4_gemv_bf16_bf16_out")
    return key if is_registered(key) else None


def _qwen4_exp_mapped_down_key(*, backend: str, quant: str, rows: int,
                              map_ready: bool, published: bool = False) -> KernelKey | None:
    """Select the token-major mapped Q8_0 expert-down owner for this call.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q8_mapped_down`), not a process-wide switch: the production plan
    declares the mapped owner for the rows>=512 token-major scope, and every
    plan that keeps the token-major parent publishes ``False``. ``map_ready``
    is this invocation's own ownership proof - the Q5_K row4 map it just built -
    so allocated scratch never admits the key. The guards stay dispatch-time -
    rows, the current call's map, and a registry that must actually carry the
    leaf - so an unbound runner or a missing registration keeps the parent.
    """

    if not published or not map_ready or rows < 512:
        return None
    key = KernelKey(backend,"linear",quant,"selected_grouped_row4_bundle_gemv_bf16_bf16_out")
    return key if is_registered(key) else None


def _qwen4_exp_q8_down_register_key(
    key: KernelKey, *, rows: int, in_features: int, published: bool = False,
) -> KernelKey:
    """Select the register GEMV sibling of the row4 bundle Q8_0 down owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q8_down_register`), not a process-wide switch: the production plan
    declares the register owner for the rows>=512 K640 scope, and every plan
    that keeps the bundle parent publishes ``False``. Both MoE down paths
    resolve the same bundle key - the sorted grouped chain through
    :func:`_qwen4_exp_q8_down_bundle_key`, the token-major mapped path through
    :func:`_qwen4_exp_mapped_down_key` - so one published value serves both.
    The guards stay dispatch-time - rows, in_features, the bundle parent
    variant, and a registry that must actually carry the leaf - so an unbound
    runner or a missing registration keeps the parent.
    """

    if (rows < 512 or in_features != 640
            or key.variant != "selected_grouped_row4_bundle_gemv_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend,key.layer,key.quant,
                          "selected_grouped_row4_register_gemv_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


def _qwen4_exp_q8_down_bundle_key(
    key: KernelKey, *, rows: int, published: bool = False,
) -> KernelKey:
    """Select the bundle GEMV sibling of the row4 Q8_0 down owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q8_down_bundle_prefill`), not a process-wide switch: the production
    plan declares the bundle owner for the rows>=512 scope, and every plan that
    keeps the row4 parent publishes ``False``. The guards stay dispatch-time -
    rows, the row4 parent variant, and a registry that must actually carry the
    leaf - so an unbound runner or a missing registration keeps the parent. The
    downstream register decision is separate and reads this leaf's variant.
    """

    if (rows < 512 or key.variant != "selected_grouped_row4_gemv_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "selected_grouped_row4_bundle_gemv_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


def _qwen4_exp_q8_down_row4_key(
    key: KernelKey, *, rows: int, published: bool = False,
) -> KernelKey:
    """Select the row4 GEMV sibling of the sorted grouped Q8_0 down owner.

    ``published`` is the owning runner's plan-published decision (see
    :func:`q8_down_row4_prefill`), not a process-wide switch: the production
    plan declares the row4 owner for the rows>=512 sorted-chain scope, and
    every plan that keeps the parent publishes ``False``. The guards stay
    dispatch-time - rows, the parent variant, and a registry that must actually
    carry the leaf - so an unbound runner or a missing registration keeps the
    parent. The downstream bundle and register decisions are separate and read
    this leaf's variant.
    """

    if (rows < 512 or key.variant != "selected_grouped_gemv_bf16_bf16_out"
            or not published):
        return key
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "selected_grouped_row4_gemv_bf16_bf16_out")
    return candidate if is_registered(candidate) else key


def _qwen4_exp_gr_wave_scale_key(
    key: KernelKey, *, rows: int, branches: int, published: bool = False,
    dpp: bool = False,
) -> KernelKey:
    """Select the exact GR-up reduction owner for this read.

    ``published`` is the owning runner's plan-published wave-scale decision (see
    :func:`gr_wave_scale`) and ``dpp`` is its plan-published DPP decision (see
    :func:`gr_dpp_reduction`). Neither is a process-wide switch, so an unbound
    caller keeps the fused exact parent. The guards stay dispatch-time: a read
    below ``WIDE_MIXER_ROWS`` rows, or off four branches, selects nothing.

    DPP is an exact replacement for the wave-scale owner, so it preempts a
    published wave-scale owner. The wave-scale owner stays the first fallback
    even when only DPP was published, because a missing DPP registration must
    not silently lose the profile's exact wave-scale route, and the fused exact
    parent is the last rung. ``gr_wide`` and ``HIPENGINE_QWEN4_EXP_GR_IU8`` are
    separate decisions that preempt this branch in :func:`run_qwen4_exp_gr_read`;
    this selector never widens or re-routes them.
    """

    if rows < WIDE_MIXER_ROWS or branches != 4:
        return key
    if not published and not dpp:
        return key
    if dpp:
        candidate = KernelKey(key.backend, key.layer, key.quant,
                              "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact")
        if is_registered(candidate):
            return candidate
    candidate = KernelKey(key.backend, key.layer, key.quant,
                          "coltile2_branch4_rowbatch4_wave_scale_f32_exact")
    return candidate if is_registered(candidate) else key




def _qwen4_exp_gr_k256_full_rows_key(
    key: KernelKey, *, rows: int, branches: int, low_rank: int, hidden: int,
) -> KernelKey:
    """Select the exact DPP sibling for complete native rank-256 tiles."""
    if (
        key.variant != "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
        or not WIDE_MIXER_ROWS <= rows <= 4096
        or rows % 4 != 0
        or (low_rank, hidden, branches) != (256, 2048, 4)
    ):
        return key
    for variant in (GR_UP_K256_PARALLEL_PREFILL_VARIANT,
                    "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32_exact"):
        candidate = KernelKey(key.backend, key.layer, key.quant, variant)
        if is_registered(candidate):
            return candidate
    return key


def _qwen4_exp_gr_k320_full_rows_key(
    key: KernelKey, *, rows: int, branches: int, low_rank: int, hidden: int = 2560
) -> KernelKey:
    """Select the registered K320 specialization of the exact DPP owner.

    The candidate is narrower than the promoted DPP owner: it is valid only for
    K=320, H=2560, four branches, and complete ROW_BATCH=4 groups. All other
    shapes keep the already-selected DPP owner or its parent fallback.
    """
    if (
        key.variant != "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
        or rows < WIDE_MIXER_ROWS
        or rows % 4 != 0
        or branches != 4
        or low_rank != 320
        or hidden != 2560
    ):
        return key
    candidate = KernelKey(
        key.backend, key.layer, key.quant,
        "coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32_exact",
    )
    return candidate if is_registered(candidate) else key


def _qwen4_exp_gr_iu8_down_enabled(rows: int, policy: GRIU8Policy | None = None) -> bool:
    """iu8-WMMA GR down route, selected by the owner's ``GRIU8Policy``.

    The UD-Q4_K_XL production recovery binds it off: on that artifact the
    three-plane fp32 projection failed its standalone depth gate against
    strict, and that repair campaign was closed on 2026-11-07. Other quants
    keep the binder's production choice.
    """

    return rows > 256 and resolve_gr_iu8_policy(policy).down


def _qwen4_exp_gr_wide_enabled(
    rows: int, low_rank: int, published: bool = False,
) -> bool:
    """Wide-tile GR up route published by the owning runner's plan.

    ``published`` is the owning runner's plan decision (see ``gr_wide``): the
    F16 route composition publishes it on, and every other plan publishes the
    fused exact parent. Its composition gate is distinct from the historical
    standalone rejection; the prefill-boundary KL screen is not an admission
    gate. The row and rank guards stay here, so a published route never widens
    below them, and no process key selects this leaf. The UD-Q4_K_XL recovery
    keeps it off; that composition repair campaign was closed on 2026-11-07.
    """
    return rows >= WIDE_MIXER_ROWS and low_rank % 64 == 0 and published


_GR_F16_DIRECT = contextvars.ContextVar("qwen4_exp_gr_f16_direct", default=True)


@contextlib.contextmanager
def gr_f16_direct(enabled: bool):
    """Select direct launches inside a diagnostic execution context."""
    token = _GR_F16_DIRECT.set(bool(enabled))
    try:
        yield
    finally:
        _GR_F16_DIRECT.reset(token)


def _qwen4_exp_gr_f16_direct_enabled(rows: int, low_rank: int) -> bool:
    """Exact direct launches, subject to each caller's workspace/consumer guards."""
    return rows >= WIDE_MIXER_ROWS and low_rank % 64 == 0 and _GR_F16_DIRECT.get()


@contextlib.contextmanager
def gdn_decode_rowsplit(runner: Any, enabled: bool | None = None):
    """Temporarily select the decode owner on one diagnostic runner."""
    prior = getattr(runner, "gdn_decode_rowsplit", False)
    if enabled is not None:
        runner.gdn_decode_rowsplit = bool(enabled)
    try:
        yield prior
    finally:
        runner.gdn_decode_rowsplit = prior


def _qwen4_exp_gdn_decode_step(backend: str, head_dim: int, enabled: bool):
    key = KernelKey(backend, "gdn_recurrence_norm_gate", "f32_state",
                    "qwen4exp_gdn_rowsplit_decode")
    if enabled and head_dim == 128 and is_registered(key):
        return resolve(backend=key.backend, layer=key.layer, quant=key.quant,
                       variant=key.variant)
    return qwen4_exp_gdn_decode_f32


@contextlib.contextmanager
def moe_decode_warp(runner: Any, enabled: frozenset[str] | None = None):
    """Override warp legs on one diagnostic runner, restoring on exit."""
    prior = getattr(runner, "moe_decode_warp", frozenset())
    if enabled is not None:
        if not enabled <= {"GATE_UP", "DOWN"}:
            raise ValueError("unknown MoE decode warp leg")
        runner.moe_decode_warp = frozenset(enabled)
    try:
        yield prior
    finally:
        runner.moe_decode_warp = prior


def _qwen4_exp_moe_decode_warp_key(
    parent: KernelKey, compact: int, enabled: frozenset[str], leg: str,
) -> KernelKey:
    """Select within the caller's c1/DP4A prerequisite, preserving its parent."""
    variants = {
        "GATE_UP": "selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out",
        "DOWN": "selected_weighted_sum_warp256_fast_bf16_bf16_out",
    }
    if leg not in enabled or compact > 12:
        return parent
    key = KernelKey(parent.backend, parent.layer, parent.quant, variants[leg])
    return key if is_registered(key) else parent


_Q4_DP4A_DECODE_VARIANT = (
    "selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out"
)


def _parse_q4_dp4a_decode_layers(
    value: str | Sequence[int],
) -> frozenset[int]:
    """Parse the historical layer list without changing its empty semantics."""

    if isinstance(value, str):
        return frozenset(
            int(item) for item in value.split(",") if item.strip()
        )
    return frozenset(int(item) for item in value)


def _resolve_q4_dp4a_decode(
    enabled: bool | None,
    layers: frozenset[int] | None,
) -> tuple[bool, frozenset[int]]:
    """Resolve explicit owner choices; unbound calls keep DP4A off.

    An absent layer list keeps the historical empty scope: every layer,
    not no layers. Enablement remains independent from that scope.
    """
    return bool(enabled), frozenset() if layers is None else frozenset(layers)


def q4_dp4a_decode_graph_key(
    prefix: str,
    layer: int,
    decision: tuple[bool, frozenset[int]],
) -> tuple[str, int, bool, tuple[int, ...]]:
    """Canonical graph identity for one resolved owner decision."""

    enabled, layers = decision
    return (prefix, layer, bool(enabled), tuple(sorted(layers)))


def _qwen4_exp_q4_dp4a_decode_key(backend: str, quant: str) -> KernelKey:
    return KernelKey(backend, "linear", quant, _Q4_DP4A_DECODE_VARIANT)


def _qwen4_exp_q4_dp4a_decode_scope(
    *,
    rows: int,
    gate_quant: str,
    up_quant: str,
    gate_layer: int,
    enabled: bool,
    layers: frozenset[int],
) -> bool:
    """The DP4A leaf's c1, pair, enabled and layer-scope guards."""

    return bool(
        rows == 1
        and gate_quant == up_quant
        and enabled
        and (not layers or gate_layer in layers)
    )


def _qwen4_exp_q4_dp4a_decode_selected(
    *,
    rows: int,
    gate_quant: str,
    up_quant: str,
    gate_layer: int,
    enabled: bool,
    layers: frozenset[int],
    registered: bool,
) -> bool:
    """The scope guards plus registration, in the historical short-circuit order."""

    return _qwen4_exp_q4_dp4a_decode_scope(
        rows=rows,
        gate_quant=gate_quant,
        up_quant=up_quant,
        gate_layer=gate_layer,
        enabled=enabled,
        layers=layers,
    ) and bool(registered)


@contextlib.contextmanager
def q4_dp4a_decode(
    owner: Any,
    enabled: bool | None = None,
    layers: str | Sequence[int] | None = None,
):
    """Override the Q4 DP4A decode pair on one generator or runner.

    A generator target also binds its current runner, so a diagnostic that
    names the generator does not leave the already-built owner behind. A
    provided ``enabled`` without a layer list uses the historical empty scope.
    Omitted fields preserve the owner's current value; both are restored on
    exit, including on failure.
    """

    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    prior = [
        (
            target,
            getattr(target, "q4_dp4a_decode_enabled", None),
            getattr(target, "q4_dp4a_decode_layers", None),
        )
        for target in targets
    ]
    parsed = None if layers is None else _parse_q4_dp4a_decode_layers(layers)
    try:
        for target in targets:
            if enabled is not None:
                target.q4_dp4a_decode_enabled = bool(enabled)
                target.q4_dp4a_decode_layers = (
                    frozenset() if parsed is None else parsed
                )
            elif parsed is not None:
                target.q4_dp4a_decode_layers = parsed
        yield prior
    finally:
        for target, prior_enabled, prior_layers in prior:
            target.q4_dp4a_decode_enabled = prior_enabled
            target.q4_dp4a_decode_layers = prior_layers


def _qwen4_exp_gr_decode_fused_enabled(
    rows: int, branches: int, hidden: int, low_rank: int,
) -> bool:
    """Three-launch hyper-connection read at one row.

    Bit-identical to the six-launch chain at rows == 1, where that chain runs
    the 256- and 128-thread pack8 GEMVs. Other geometries retain the chain.
    """
    return (
        rows == 1
        and branches == 4
        and hidden % 2 == 0
        and (4 * hidden) % 32 == 0
        and low_rank > 0
        and low_rank % 32 == 0
    )


_GR_F16_MIRROR = contextvars.ContextVar("qwen4_exp_gr_f16_mirror", default=True)


@contextlib.contextmanager
def gr_f16_mirror(enabled: bool):
    """Select mirror publication for a diagnostic execution context."""
    prior = _GR_F16_MIRROR.get()
    token = _GR_F16_MIRROR.set(bool(enabled))
    try:
        yield prior
    finally:
        _GR_F16_MIRROR.reset(token)


def _qwen4_exp_gr_f16_mirror_enabled() -> bool:
    """Whether this execution publishes half(mixed) on the scale-only path."""
    return _GR_F16_MIRROR.get()


def _qwen4_exp_gr_up_sigmoid_mean_enabled(rows: int) -> bool:
    return rows >= WIDE_MIXER_ROWS


def _qwen4_exp_gr_iu8_enabled(rows: int, policy: GRIU8Policy | None = None) -> bool:
    """iu8-WMMA GR up route, selected by the owner's ``GRIU8Policy``.

    Three-plane fp32 staging preserves the raw Q8_0 weight path. The UD-Q4_K_XL
    production recovery binds it off because it failed the standalone depth
    gate against strict there (repair campaign closed 2026-11-07); the exact
    fused parent is that artifact's route and every other quant's fallback.
    """

    return rows > 256 and resolve_gr_iu8_policy(policy).up


def _qwen4_exp_gr_sigmoid_mean_fused(rows: int) -> bool:
    """Select the exact launch-contracted GR epilogue in its measured row range."""

    return rows < WIDE_MIXER_ROWS


@contextlib.contextmanager
def q8_mmq_f32_planes(owner: Any, planes: int | None):
    """Bind the F32-output plane count without changing resources or BF16 math."""
    if planes is not None and (type(planes) is not int or planes not in (2, 3)):
        raise ValueError("q8_mmq_f32_planes must be 2 or 3")
    targets = _q8_mmq_prefill_targets(owner)
    missing = object()
    prior = [(target, getattr(target, 'q8_mmq_f32_planes', missing))
             for target in targets]
    try:
        for target in targets:
            target.q8_mmq_f32_planes = planes
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'q8_mmq_f32_planes')
            else:
                target.q8_mmq_f32_planes = previous


def _qwen4_exp_q8_mmq_policy(policy, *, f32_planes: int | None = None):
    """Apply the explicit F32-plane choice; unbound calls keep base."""

    if policy is None:
        return None
    if f32_planes is not None:
        if type(f32_planes) is not int or f32_planes not in (2, 3):
            raise ValueError("q8_mmq_f32_planes must be 2 or 3")
        if f32_planes != policy.f32_planes:
            policy = replace(policy, f32_planes=f32_planes)
    return policy


_ROUTER_PRODUCER_TILE4_VARIANT = "f32_hidden_token_tile4_dense_exact"
_ROUTER_PRODUCER_WARP_REDUCE_VARIANT = "f32_hidden_warp_reduce_dense_exact"
_ROUTER_PRODUCER_DPP_VARIANT = "f32_hidden_token_tile4_dpp_exact"
# F16-operand WMMA GEMM producer (UD production plan): operands rounded to
# F16, so near-tied expert selections can differ from the FP32 producers.
_ROUTER_PRODUCER_F16_GEMM_VARIANT = "f32_hidden_f16_wmma_gemm"
_ROUTER_PRODUCER_VARIANTS = (
    _ROUTER_PRODUCER_TILE4_VARIANT,
    _ROUTER_PRODUCER_WARP_REDUCE_VARIANT,
    _ROUTER_PRODUCER_DPP_VARIANT,
    _ROUTER_PRODUCER_F16_GEMM_VARIANT,
)


_ROUTER_F16_GEMM_MIN_ROWS = 64


def _qwen4_exp_router_producer_variant(
    rows: int, requested: str | None = None,
) -> str | None:
    """Return the multirow F32 router producer variant, or None for the linear path.

    ``requested`` is the owning runner's plan-published producer (see
    :func:`router_producer_variant`): the strict and Q4_K_M plans publish the
    exact tile4 parent, and the arithmetic-recovery plan publishes the
    F16-operand WMMA GEMM. ``None`` keeps that exact tile4 parent, so an
    unbound runner never runs a diagnostic producer. Ordered DPP is the exact
    producer that serves the widths the F16 GEMM's 128-row tiles leave nearly
    empty, and it stays a named choice for gate arms. No process key selects
    this leaf; unknown values raise rather than silently running an inert
    measurement arm.
    """

    if rows < 2:
        return None
    if requested is None:
        return _ROUTER_PRODUCER_TILE4_VARIANT
    if requested not in _ROUTER_PRODUCER_VARIANTS:
        raise ValueError(
            "router_producer_variant must be one of "
            + ", ".join(_ROUTER_PRODUCER_VARIANTS)
            + f"; got {requested!r}"
        )
    if (
        requested == _ROUTER_PRODUCER_F16_GEMM_VARIANT
        and rows < _ROUTER_F16_GEMM_MIN_ROWS
    ):
        # The F16 WMMA GEMM stages 128-row tiles; at verifier and
        # small-batch widths its tiles are almost empty (4 rows: 184 us per
        # layer against 26 us for one row on the DPP producer). The exact
        # DPP producer serves those widths.
        return _ROUTER_PRODUCER_DPP_VARIANT
    return requested


def _qwen4_exp_router_geometry_variant(
    variant: str | None, backend: str, rows: int, hidden: int, experts: int,
) -> str | None:
    if variant == _ROUTER_PRODUCER_TILE4_VARIANT and 33 <= rows <= 4096 and (hidden, experts) == (2048, 256):
        key = KernelKey(backend, "router_logits", "f32", QWEN4_ROUTER_FIXED_VARIANT)
        if is_registered(key):
            return key.variant
    return variant


@contextlib.contextmanager
def router_producer_variant(runner: Any, mode: str | None = None):
    """Temporarily bind the router-logit producer field on one owning runner.

    ``mode`` is the producer to bind for the scope. ``None`` binds the unbound
    selection, which the dispatch reads as the exact tile4 parent; it is not a
    restore of the plan's published producer, so a ``None`` scope around a plan
    that publishes the F16-operand GEMM runs tile4 for its duration. The prior
    field value is yielded and put back on exit, including on error, so the
    plan's decision comes back.

    The runner field is the owner: the profile binder publishes the plan's
    producer to it, the constructor and clone inheritance can set it, and this
    scope is one way a gate arm names a different one for the work it measures.
    """

    if mode is not None and mode not in _ROUTER_PRODUCER_VARIANTS:
        raise ValueError(
            "router_producer_variant must be one of "
            + ", ".join(_ROUTER_PRODUCER_VARIANTS)
            + f"; got {mode!r}"
        )
    prior = getattr(runner, "router_producer_variant", None)
    runner.router_producer_variant = mode
    try:
        yield prior
    finally:
        runner.router_producer_variant = prior


_PRODUCTION_MOE_PREFILL_UNSET = object()


def _resolve_production_moe_prefill_enabled(
    enabled: bool | None,
) -> bool:
    """Use the explicit owner choice; unbound callers keep the strict parent."""

    return bool(enabled)


def resolve_production_moe_prefill(owner: Any) -> bool:
    """Return the decision a generator or runner would currently use."""

    return _resolve_production_moe_prefill_enabled(
        getattr(owner, "production_moe_prefill_enabled", None)
    )


def _production_moe_prefill_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def production_moe_prefill_enabled(
    owner: Any,
    enabled: bool | None | object = _PRODUCTION_MOE_PREFILL_UNSET,
):
    """Override the production grouped-MoE prefill decision on one owner.

    A generator target also binds its current runner. Omitted preserves the
    current owner value, ``None`` selects the unbound strict parent, and a
    bool binds that decision. The previous state is restored on exit, including
    after an exception. No allocation or resource work happens here.
    """

    targets = _production_moe_prefill_targets(owner)
    prior = [
        (target, getattr(target, "production_moe_prefill_enabled", None))
        for target in targets
    ]
    try:
        for target in targets:
            if enabled is not _PRODUCTION_MOE_PREFILL_UNSET:
                target.production_moe_prefill_enabled = (
                    None if enabled is None else bool(enabled)
                )
        yield prior
    finally:
        for target, previous in prior:
            target.production_moe_prefill_enabled = previous


_Q8_MMQ_PREFILL_UNSET = object()


def _resolve_q8_mmq_prefill_enabled(enabled: bool | None) -> bool:
    """Use the explicit owner choice; an unbound caller does not prepare MMQ."""

    return bool(enabled)


def resolve_q8_mmq_prepack(owner: Any) -> bool:
    """Resolve explicit prepack ownership; unbound calls keep raw weights."""
    return bool(getattr(owner, 'q8_mmq_prepack_enabled', None))


@contextlib.contextmanager
def q8_mmq_prepack_enabled(owner: Any, enabled: bool | None):
    """Bind a prepack choice without allocating or discarding owned sidecars.

    Call ``configure_mmq_prefill_resources()`` explicitly before running a
    newly enabled prepacked route. Both generator and current runner restore
    their prior decisions on exit, including after an exception.
    """
    targets = _q8_mmq_prefill_targets(owner)
    missing = object()
    prior = [(target, getattr(target, 'q8_mmq_prepack_enabled', missing))
             for target in targets]
    try:
        for target in targets:
            target.q8_mmq_prepack_enabled = None if enabled is None else bool(enabled)
        yield resolve_q8_mmq_prepack(owner)
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'q8_mmq_prepack_enabled')
            else:
                target.q8_mmq_prepack_enabled = previous


def resolve_q8_mmq_prefill(owner: Any) -> bool:
    """Return the Q8 MMQ prefill decision a generator or runner would use."""

    return _resolve_q8_mmq_prefill_enabled(
        getattr(owner, "q8_mmq_prefill_enabled", None)
    )


def _q8_mmq_prefill_targets(owner: Any) -> list[Any]:
    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@contextlib.contextmanager
def q8_mmq_prefill_enabled(
    owner: Any,
    enabled: bool | None | object = _Q8_MMQ_PREFILL_UNSET,
):
    """Override the Q8 MMQ prefill decision on one owner.

    A generator target also binds its current runner. Omitted preserves the
    current owner value, ``None`` selects the unbound strict parent, and a
    bool binds that decision. The previous state is restored on exit, including
    after an exception. No allocation or resource work happens here: call
    ``configure_mmq_prefill_resources()`` explicitly to prepare a newly enabled
    workspace.
    """

    targets = _q8_mmq_prefill_targets(owner)
    prior = [
        (target, getattr(target, "q8_mmq_prefill_enabled", None))
        for target in targets
    ]
    try:
        for target in targets:
            if enabled is not _Q8_MMQ_PREFILL_UNSET:
                target.q8_mmq_prefill_enabled = (
                    None if enabled is None else bool(enabled)
                )
        yield prior
    finally:
        for target, previous in prior:
            target.q8_mmq_prefill_enabled = previous


def _qwen4_exp_production_moe_prefill_enabled(
    weight: GGUFDeviceWeight, *, rows: int,
    enabled: bool | None = None,
) -> bool:
    """Resolve at the historical guarded consumer point.

    The row guard comes first, so an inactive width never reads the owner
    decision. The slot-path and backend-capability guards follow, in
    the same order as before. A bound false decision returns before either.
    """

    if rows < 16:
        return False
    if not _resolve_production_moe_prefill_enabled(enabled):
        return False
    parts = weight.spec.slot_path.split(".")
    if len(parts) < 3 or parts[0] != "layers":
        return False
    admitted = backend_package_capability(
        str(weight.backend),
        "QWEN4_EXP_PRODUCTION_MOE_PREFILL_LAYERS",
        (),
    )
    return int(parts[1]) in admitted


def _qwen4_exp_q51_wmma_down_enabled(
    production_grouped_moe: bool, published: bool,
) -> bool:
    """Whether the F16 WMMA compact grouped Q5_1 down owner takes the chunk.

    Two admissions, one decision. The production grouped MoE route owns the Q5_1
    down leg for the Q5K gate/up window on its own, so the owner runs there
    whatever the plan published; everywhere else the plan-published runner field
    decides. Neither term narrows the other, so a plan that keeps the field off
    still gets the production owner on the chunks the production route owns.
    """

    return bool(production_grouped_moe or published)


def _qwen4_exp_q4_compact_tiles(
    *, rows: int, tile_m: int | None, tile_n: int | None,
) -> tuple[int, int]:
    """Resolve the compact F16 Q4_K dual gate/up tile pair for one dispatch.

    Two plan-published runner fields, one launch shape. The profile binder
    publishes 16/16 for every plan, which is what the retired process keys were
    pinned to; an unbound runner (no binder) keeps the historical heuristic -
    64 rows of work per tile from 512 rows up and 16 below it, with a 16-wide N
    tile. Each side resolves on its own, exactly like the two keys it replaces,
    and the owner's allowed-tile validation still rejects anything unsupported.
    """

    resolved_m = 64 if rows >= 512 else 16
    resolved_n = 16
    return (
        resolved_m if tile_m is None else tile_m,
        resolved_n if tile_n is None else tile_n,
    )


_Q5K_ROW4_PREFILL_UNSET = object()


@contextlib.contextmanager
def q5k_row4_prefill(runner: Any, enabled: bool | object = _Q5K_ROW4_PREFILL_UNSET):
    """Bind the runner's Q5_K gate/up row4 choice and restore it on exit."""

    prior = getattr(runner, "q5k_row4_prefill", False)
    if enabled is not _Q5K_ROW4_PREFILL_UNSET:
        runner.q5k_row4_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q5k_row4_prefill = prior


def qwen4_exp_grouped_row4_prefill_selected(
    weights: Mapping[str, GGUFDeviceWeight], *, rows: int, backend: str,
    published: bool = False,
) -> bool:
    if rows < 64 or not published:
        return False
    return all(
        is_registered(KernelKey(
            backend, "linear", weights[name].spec.quant_key,
            "selected_grouped_row4_gemv_bf16_bf16_out",
        ))
        for name in ("expert_gate", "expert_up")
    )


@contextlib.contextmanager
def q4_bundle_prefill(runner: Any, enabled: bool):
    """Temporarily bind bundled Q4 publication on one owning runner."""
    prior = getattr(runner, "q4_bundle_prefill", False)
    runner.q4_bundle_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q4_bundle_prefill = prior


def qwen4_exp_q4_bundle_prefill_selected(
    backend: str, quant: str, *, published: bool = False,
) -> bool:
    return (
        published
        and is_registered(KernelKey(
            backend, "moe_linear", quant,
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out"))
    )


@contextlib.contextmanager
def q4_pair_prefill(runner: Any, enabled: bool):
    """Temporarily bind Q4 pair2 selection on one owning runner."""
    prior = getattr(runner, "q4_pair_prefill", False)
    runner.q4_pair_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q4_pair_prefill = prior


@contextlib.contextmanager
def gr_wave_scale(runner: Any, enabled: bool):
    """Temporarily select the owning runner's exact GR wave-scale route."""
    prior = getattr(runner, "gr_wave_scale", False)
    runner.gr_wave_scale = bool(enabled)
    try:
        yield
    finally:
        runner.gr_wave_scale = prior


def _gr_owner_targets(owner: Any) -> list[Any]:
    """The owner object plus the runner it currently holds, if any."""

    targets = [owner]
    runner = getattr(owner, "runner", None)
    if runner is not None and runner is not owner:
        targets.append(runner)
    return targets


@dataclass(frozen=True)
class GRIU8Policy:
    up: bool
    down: bool


def resolve_gr_iu8_policy(policy: GRIU8Policy | None) -> GRIU8Policy:
    """Use explicit owner choices; unbound calls keep both parent projections."""
    return GRIU8Policy(False, False) if policy is None else policy


@contextlib.contextmanager
def gr_iu8(owner: Any, policy: GRIU8Policy | None):
    """Bind the GR projection pair on an owner and restore each prior value."""
    missing = object()
    targets = _gr_owner_targets(owner)
    prior = [(target, getattr(target, 'gr_iu8_policy', missing)) for target in targets]
    try:
        for target in targets:
            target.gr_iu8_policy = policy
        yield resolve_gr_iu8_policy(policy)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'gr_iu8_policy')
            else:
                target.gr_iu8_policy = value


@contextlib.contextmanager
def gr_wide(owner: Any, enabled: bool):
    """Temporarily bind the GR-up wide tile on one owning runner.

    ``enabled`` is the route to bind for the scope. A generator target also
    binds its current runner, so a harness that holds the generator selects the
    route its dispatches read. The prior field value of each target is yielded
    and put back on exit, including on error, so the plan's decision comes
    back.

    A runner the owner builds or swaps in during the scope inherits the bound
    route (the binder, the constructor and clone inheritance all copy the
    generator's field), so the exit also puts that runner back to the owner's
    prior route. Otherwise an arm's route would outlive the measured window on
    the owner that serves later rows.

    The runner field is the owner: the profile binder publishes the plan's
    route to it, the constructor and clone inheritance can set it, and this
    scope is one way a gate arm names the other route for the work it measures.
    The ``WIDE_MIXER_ROWS`` and low_rank%64==0 guards stay at the dispatch consumer.
    """

    targets = _gr_owner_targets(owner)
    owner_prior = bool(getattr(owner, "gr_wide", False))
    prior = [(target, bool(getattr(target, "gr_wide", False)))
             for target in targets]
    try:
        for target in targets:
            target.gr_wide = bool(enabled)
        yield [previous for _, previous in prior]
    finally:
        restored = {id(target) for target in targets}
        for target, previous in prior:
            target.gr_wide = previous
        for target in _gr_owner_targets(owner):
            if id(target) not in restored:
                target.gr_wide = owner_prior


# GR-up DPP reduction. The production UD plan publishes the exact DPP sibling
# for the wide/four-branch fused GR-up read; the binder publishes that
# decision to the owning runner, and the dispatch-time selector keeps the row
# and branch guards with the wave-scale owner as its first fallback and the
# fused exact parent below it. It is request-local state, so a diagnostic arm
# binds it on the owner it measures instead of writing a process-wide switch.
_GR_DPP_REDUCTION_UNSET = object()


@contextlib.contextmanager
def gr_dpp_reduction(
    owner: Any, enabled: bool | object = _GR_DPP_REDUCTION_UNSET,
):
    """Bind the GR-up DPP decision on one owning runner.

    ``enabled`` is the route to bind for the scope; leaving it unset keeps
    whatever the plan published. A generator target also binds its current
    runner, so a harness that holds the generator selects the route its
    dispatches read. The prior field value of each target is yielded and put
    back on exit, including on error, so the plan's decision comes back.

    A runner the owner builds or swaps in during the scope inherits the bound
    route (the binder, the constructor and clone inheritance all copy the
    generator's field), so the exit also puts that runner back to the owner's
    prior route. Otherwise an arm's route would outlive the measured window on
    the owner that serves later rows.

    The runner field is the owner: the profile binder publishes the plan's
    decision to it, the constructor and clone inheritance copy it, and this
    scope is how a gate arm names the other route. The ``WIDE_MIXER_ROWS`` and branch==4
    guards and the DPP-to-wave-scale-to-parent fallback stay at the dispatch.
    """

    targets = _gr_owner_targets(owner)
    owner_prior = bool(getattr(owner, "gr_dpp_reduction", False))
    prior = [(target, bool(getattr(target, "gr_dpp_reduction", False)))
             for target in targets]
    try:
        if enabled is not _GR_DPP_REDUCTION_UNSET:
            for target in targets:
                target.gr_dpp_reduction = bool(enabled)
        yield [previous for _, previous in prior]
    finally:
        restored = {id(target) for target in targets}
        for target, previous in prior:
            target.gr_dpp_reduction = previous
        for target in _gr_owner_targets(owner):
            if id(target) not in restored:
                target.gr_dpp_reduction = owner_prior


def resolve_gr_dpp_reduction(owner: Any) -> bool:
    """The GR-up DPP decision a generator or runner publishes.

    ``False`` for an unbound owner, so a direct caller keeps the wave-scale
    fallback chain rather than the sibling. The row and branch guards stay at
    the dispatch.
    """

    return bool(getattr(owner, "gr_dpp_reduction", False))


def resolve_q8_dpp_reduction(owner: Any) -> bool | None:
    """Return an explicit owner choice; None preserves unbound diagnostics."""
    value = getattr(owner, 'q8_dpp_reduction_enabled', None)
    if value is not None and type(value) is not bool:
        raise TypeError('q8_dpp_reduction_enabled must be a boolean or None')
    return value


@contextlib.contextmanager
def q8_dpp_reduction_enabled(owner: Any, enabled: bool | None):
    """Bind generator/current runner DPP selection and restore missing state."""
    if enabled is not None and type(enabled) is not bool:
        raise TypeError('q8_dpp_reduction_enabled must be a boolean or None')
    missing = object()
    prior = [(target, getattr(target, 'q8_dpp_reduction_enabled', missing))
             for target in _q8_mmq_prefill_targets(owner)]
    try:
        for target, _ in prior:
            target.q8_dpp_reduction_enabled = enabled
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'q8_dpp_reduction_enabled')
            else:
                target.q8_dpp_reduction_enabled = previous


@contextlib.contextmanager
def q4k_rowtile_enabled(owner: Any, enabled: bool | None):
    """Bind the diagnostic rowtile override across the service-thread boundary."""
    if enabled is not None and type(enabled) is not bool:
        raise TypeError('q4k_rowtile_enabled must be a boolean or None')
    missing = object()
    prior = [(target, getattr(target, 'q4k_rowtile_enabled', missing))
             for target in _q8_mmq_prefill_targets(owner)]
    try:
        for target, _ in prior:
            target.q4k_rowtile_enabled = enabled
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'q4k_rowtile_enabled')
            else:
                target.q4k_rowtile_enabled = previous


def _q4k_rowtile_owner_context(owner: Any):
    from hipengine.runtime.gguf_linear import q4k_rowtile_session

    enabled = getattr(owner, 'q4k_rowtile_enabled', None)
    return (contextlib.nullcontext() if enabled is None
            else q4k_rowtile_session(enabled))


@contextlib.contextmanager
def q8_wave_scale_prefill(runner: Any, enabled: bool):
    """Select the raw Q8 prefill geometry on the diagnostic runner."""
    prior = getattr(runner, "q8_wave_scale_prefill", False)
    runner.q8_wave_scale_prefill = bool(enabled)
    try:
        yield
    finally:
        runner.q8_wave_scale_prefill = prior


def qwen4_exp_q4_pair_prefill_selected(
    backend: str, quant: str, *, rows: int, in_features: int,
    published: bool = False,
) -> bool:
    return (
        rows >= 64 and 0 < in_features <= 4096 and in_features % 256 == 0
        and published
        and is_registered(KernelKey(
            backend, "moe_linear", quant, "selected_dual_grouped_pair2_bf16_bf16_out"))
    )


def _qwen4_exp_q4_exact_grouped_chain(
    *,
    production_grouped_moe: bool,
    rows: int,
    gate_quant: str,
    up_quant: str,
    exact_grouped_gate: bool,
    exact_grouped_all: bool,
    exact_grouped_down: bool,
) -> bool:
    """The exact grouped Q4_K gate/up chain's joint predicate.

    The chain runs on a chunk when every one of these holds, in this order:

    * the production grouped-MoE owner does not preempt it;
    * the chunk is multi-row (``rows >= 2``; decode never runs it);
    * the gate *and* up weights are Q4_K;
    * the owning runner published the chain's gate
      (``q4_exact_grouped_gate``, see :func:`q4_exact_grouped_gate`);
    * and the chunk is either one the exact grouped Q5_1 down chain already
      owns, or the runner published the ``_ALL`` joint term
      (``q4_exact_grouped_all``, see :func:`q4_exact_grouped_all`).

    Only the last two are runner decisions; the rest are dispatch-time state, so
    an arm cannot widen the chain past them. ``exact_grouped_down`` is the Q5_1
    chain's own local, already gated by ``q51_exact_grouped_down``.
    """

    return (
        not production_grouped_moe
        and rows >= 2
        and gate_quant == "gguf_q4_k"
        and up_quant == "gguf_q4_k"
        and exact_grouped_gate
        and (exact_grouped_down or exact_grouped_all)
    )


def _qwen4_exp_q4_gate_up_key(
    *,
    backend: str,
    quant: str,
    rows: int,
    in_features: int,
    q4_out4: bool = True,
    q4_bundle_prefill: bool = False,
    q4_pair_prefill: bool = False,
    expert_grid_policy: ExpertGridPolicy | None = None,
) -> KernelKey:
    """The exact grouped Q4_K gate/up owner, before its own launch.

    This is the ladder the chain's guards select, in dispatch order: the exact
    expert-grid family (``expert_grid_policy``), the out4 fallback rung
    (``q4_out4``, see :func:`q4_out4`), the strict rowbatch8 base, then the pair2
    and bundle preemptors inside the expert-grid family. The caller owns
    everything above it - the routed-F16 owner, ``production_grouped_moe``, the
    chain's ``q4_exact_grouped_gate``/``q4_exact_grouped_all`` decisions and the
    iu8-risk+repair switch - so this function is only reached by a chunk that
    already runs the chain.

    Every input is either a dispatch-time guard (rows, in_features, the
    registry) or the owning runner's published decision, so the same call on the
    same runner and chunk always returns the same owner. The pair2 and bundle
    preemptors are gated on the expert-grid family, so they cannot replace this
    rung's owner while that family is closed - but they are read here rather
    than assumed. Every arm resolves through the registry, so a diagnostic
    wrapper registered on one of these keys sees the launch the dispatch makes.
    """

    expert_grid64 = resolve_expert_grid_policy(expert_grid_policy).q4
    if expert_grid64:
        variant = "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out"
    elif q4_out4:
        variant = "selected_dual_grouped_rowbatch8_out4_bf16_bf16_out"
    else:
        variant = "selected_dual_grouped_rowbatch8_bf16_bf16_out"
    if expert_grid64 and qwen4_exp_q4_pair_prefill_selected(
        backend, quant, rows=rows, in_features=in_features,
        published=q4_pair_prefill,
    ):
        variant = "selected_dual_grouped_pair2_bf16_bf16_out"
    elif expert_grid64 and qwen4_exp_q4_bundle_prefill_selected(
        backend, quant, published=q4_bundle_prefill,
    ):
        variant = "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out"
    return KernelKey(backend, "moe_linear", quant, variant)


@dataclass(frozen=True)
class RawPrefillPolicy:
    """One owner's raw-prefill row reuse and registered geometry choice."""
    rowbatch: int = 32
    variant: str = 'coltile8'

    def __post_init__(self):
        from hipengine.runtime.gguf_linear import _RAW_K_PREFILL_ROWBATCHES, _RAW_K_PREFILL_VARIANTS
        if type(self.rowbatch) is not int or self.rowbatch not in _RAW_K_PREFILL_ROWBATCHES:
            raise ValueError('raw prefill rowbatch must be 0, 4, 8, 16, or 32')
        if self.variant not in _RAW_K_PREFILL_VARIANTS:
            raise ValueError('raw prefill variant must name a supported geometry')

    def to_report(self):
        return {'rowbatch': self.rowbatch, 'variant': self.variant}


def resolve_raw_prefill_policy(owner: Any) -> RawPrefillPolicy:
    """Return the owner's raw geometry or the unchanged unbound default."""
    policy = getattr(owner, 'raw_prefill_policy', None)
    if policy is not None:
        if not isinstance(policy, RawPrefillPolicy):
            raise TypeError('raw_prefill_policy must be a RawPrefillPolicy or None')
        return policy
    return RawPrefillPolicy()


@contextlib.contextmanager
def raw_prefill_policy(owner: Any, policy: RawPrefillPolicy | None):
    """Bind generator/current runner and restore distinct or absent values."""
    if policy is not None and not isinstance(policy, RawPrefillPolicy):
        raise TypeError('raw_prefill_policy must be a RawPrefillPolicy or None')
    missing = object()
    prior = [(target, getattr(target, 'raw_prefill_policy', missing))
             for target in _q8_mmq_prefill_targets(owner)]
    try:
        for target, _ in prior:
            target.raw_prefill_policy = policy
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'raw_prefill_policy')
            else:
                target.raw_prefill_policy = previous


def _qwen4_exp_q4k_prefill_key(
    backend: str, *, rows: int, hidden: int, ffn: int, experts: int, top_k: int, planes: int,
) -> KernelKey:
    if planes == 3 and 2 <= rows <= 4096 and (hidden, ffn, experts, top_k) == (2048, 512, 256, 8):
        key = KernelKey(backend, "moe_linear", "gguf_q4_k", Q4K_RISK_TOKEN_PACKED_VARIANT)
        if is_registered(key):
            return key
    variant = ("selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out" if planes == 2 else
               "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out")
    return KernelKey(backend, "moe_linear", "gguf_q4_k", variant)


def _qwen4_exp_q5k_prefill_key(
    backend: str, *, rows: int, hidden: int, ffn: int, experts: int, top_k: int,
) -> KernelKey:
    from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
        Q5K_RISK_CHECKED_VARIANT,
        Q5K_RISK_TOKEN_PACKED_VARIANT,
    )

    if 2 <= rows <= 4096 and (hidden, ffn, experts, top_k) == (2048, 512, 256, 8):
        key = KernelKey(backend, "moe_linear", "gguf_q5_k", Q5K_RISK_TOKEN_PACKED_VARIANT)
        if is_registered(key):
            return key
    return KernelKey(backend, "moe_linear", "gguf_q5_k", Q5K_RISK_CHECKED_VARIANT)


def _qwen4_exp_q4k_repair_key(
    backend: str, *, compact: int, hidden: int, ffn: int, experts: int,
) -> KernelKey:
    if 0 < compact <= 32768 and (hidden, ffn, experts) == (2048, 512, 256):
        key = KernelKey(backend, "moe_linear", "gguf_q4_k", Q4K_REPAIR_WAVE32_VARIANT)
        if is_registered(key):
            return key
    return KernelKey(backend, "moe_linear", "gguf_q4_k", "selected_dual_sparse_exact_repair_bf16")


def _qwen4_exp_q5k_repair_key(
    backend: str, *, compact: int, hidden: int, ffn: int, experts: int,
) -> KernelKey:
    from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
        Q5K_REPAIR_NATIVE_VARIANT,
    )

    if 0 < compact <= 32768 and (hidden, ffn, experts) == (2048, 512, 256):
        key = KernelKey(backend, "moe_linear", "gguf_q5_k", Q5K_REPAIR_NATIVE_VARIANT)
        if is_registered(key):
            return key
    return KernelKey(backend, "moe_linear", "gguf_q5_k", "selected_dual_sparse_exact_repair_bf16")


def _qwen4_exp_q5_k_iu8_risk_multiplier(multiplier: float | None = None) -> float:
    """Kahan-bound multiplier for the exact Q5_K iu8 risk criterion.

    Mirrors the Q5_1 down route's conservative default (16.0 keeps a
    measured ~1.3x margin over the flip-escape floor at the production
    multiplier screen); the Q5_K gate/up activations share the same
    magnitude class.
    """

    raw = 16.0 if multiplier is None else multiplier
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            "HIPENGINE_QWEN4_EXP_Q5_K_IU8_RISK_MULT must be a positive float"
        )
    if not (value > 0.0) or value != value:
        raise ValueError(
            "HIPENGINE_QWEN4_EXP_Q5_K_IU8_RISK_MULT must be a positive float"
        )
    return value


def _qwen4_exp_q4_iu8_prefill_enabled(enabled: bool | None = None) -> bool:
    """Resolve the explicit plain-Q4 choice; unbound calls keep the parent."""
    return bool(enabled)


def resolve_q4_iu8_prefill(owner: Any) -> bool:
    """Return the plain Q4 prefill choice for a generator or runner."""
    return _qwen4_exp_q4_iu8_prefill_enabled(
        getattr(owner, 'q4_iu8_prefill_enabled', None))


@contextlib.contextmanager
def q4_iu8_prefill_enabled(owner: Any, enabled: bool | None):
    """Bind the owner and current runner, restoring their distinct values."""
    missing = object()
    prior = [(target, getattr(target, 'q4_iu8_prefill_enabled', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q4_iu8_prefill_enabled = None if enabled is None else bool(enabled)
        yield resolve_q4_iu8_prefill(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q4_iu8_prefill_enabled')
            else:
                target.q4_iu8_prefill_enabled = value


def _qwen4_exp_q4_iu8_exact_enabled(enabled: bool | None = None) -> bool:
    """Resolve the explicit Q4 choice; an unbound call keeps the parent."""
    return bool(enabled)


def resolve_q4_iu8_exact(owner: Any) -> bool:
    """Return the exact Q4 choice for a generator or runner."""
    return _qwen4_exp_q4_iu8_exact_enabled(getattr(owner, 'q4_iu8_exact_enabled', None))


@contextlib.contextmanager
def q4_iu8_exact_enabled(owner: Any, enabled: bool | None):
    """Bind the owner and its current runner, restoring distinct prior values."""
    missing = object()
    prior = [(target, getattr(target, 'q4_iu8_exact_enabled', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q4_iu8_exact_enabled = None if enabled is None else bool(enabled)
        yield resolve_q4_iu8_exact(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q4_iu8_exact_enabled')
            else:
                target.q4_iu8_exact_enabled = value


def _qwen4_exp_q5k_iu8_exact_enabled(enabled: bool | None = None) -> bool:
    """Resolve the explicit Q5_K choice; an unbound call keeps the parent."""
    return bool(enabled)


def resolve_q5k_iu8_exact(owner: Any) -> bool:
    """Return the exact Q5_K choice for a generator or runner."""
    return _qwen4_exp_q5k_iu8_exact_enabled(getattr(owner, 'q5k_iu8_exact_enabled', None))


@contextlib.contextmanager
def q5k_iu8_exact_enabled(owner: Any, enabled: bool | None):
    """Bind the owner and its current runner, restoring distinct prior values."""
    missing = object()
    prior = [(target, getattr(target, 'q5k_iu8_exact_enabled', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q5k_iu8_exact_enabled = None if enabled is None else bool(enabled)
        yield resolve_q5k_iu8_exact(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q5k_iu8_exact_enabled')
            else:
                target.q5k_iu8_exact_enabled = value


def _qwen4_exp_q51_iu8_exact_enabled(enabled: bool | None = None) -> bool:
    """Resolve the explicit Q5_1 choice; an unbound call keeps the parent."""
    return bool(enabled)


def resolve_q51_iu8_exact(owner: Any) -> bool:
    """Return the exact Q5_1 choice for a generator or runner."""
    return _qwen4_exp_q51_iu8_exact_enabled(getattr(owner, 'q51_iu8_exact_enabled', None))


@contextlib.contextmanager
def q51_iu8_exact_enabled(owner: Any, enabled: bool | None):
    """Bind the owner and its current runner, restoring distinct prior values."""
    missing = object()
    prior = [(target, getattr(target, 'q51_iu8_exact_enabled', missing))
             for target in _q8_down_variant_targets(owner)]
    try:
        for target, _ in prior:
            target.q51_iu8_exact_enabled = None if enabled is None else bool(enabled)
        yield resolve_q51_iu8_exact(owner)
    finally:
        for target, value in prior:
            if value is missing:
                delattr(target, 'q51_iu8_exact_enabled')
            else:
                target.q51_iu8_exact_enabled = value


# Wide-tile routed F16 GEMMs over the raw expert weights (fast profile): the
# gate/up pair with a SwiGLU epilogue and the down projection, each decoding a
# weight tile once per macro tile of grouped rows. The binder publishes the
# runner's manifest selection; without it the grouped chains below are untouched.
# Grouped prefill row counts each gate/up quant routes from, matching the
# scopes the fast plan declares.
_ROUTED_F16_MIN_ROWS = {
    "gguf_q4_k": 2, "gguf_q5_k": 64, **dict.fromkeys(IQ_ROUTED_QUANTS, 16),
}
_ROUTED_F16_GATE_UP_QUANTS = frozenset(_ROUTED_F16_MIN_ROWS)
# (K alignment, largest macro tile): match the raw kernel ABI.
_ROUTED_F16_DOWN_LAYOUTS = {
    "gguf_q5_1": (64, 64),
    "gguf_q8_0": (64, 64),
    "gguf_q5_k": (256, 48),
    "gguf_q6_k": (256, 64),
    "gguf_q4_k": (256, 48),
    **dict.fromkeys(IQ_ROUTED_QUANTS, (256, IQ_ROUTED_TILE_ROWS)),
}


def _routed_f16_registered(backend: str, gate_quant: str, down_quant: str) -> bool:
    """Whether this backend has both routed products for one layer's quants."""

    return all(is_registered(KernelKey(backend, "moe_linear", quant, variant)) for quant, variant in (
        (gate_quant, ROUTED_F16_GATE_UP_VARIANT), (down_quant, ROUTED_F16_LINEAR_VARIANT)))


@contextlib.contextmanager
def routed_f16_enabled(runner: Any, enabled: bool | None = None):
    """Override routed F16 selection on one runner for a diagnostic scope."""
    prior = getattr(runner, "routed_f16_enabled", False)
    if enabled is not None:
        runner.routed_f16_enabled = bool(enabled)
    try:
        yield prior
    finally:
        runner.routed_f16_enabled = prior


def _small_block_parts(rows: int) -> list[tuple[int, int]]:
    """``(count, first row)`` of the launches of a kernel that takes up to 8 rows."""

    return [(rows, 0)] if rows <= 8 else _rowtile8_row_chunks(rows)


def _shared_verify_gate_kernel(gate, up, rows: int, hidden: int, ffn: int):
    supported = rows == 1 or (
        rows in SMALL_BLOCK_ROWS and _SMALL_BLOCK.get()) or few_rows_enabled() and rows <= FEW_ROWS
    if not supported or (hidden, ffn) != (2048, 512):
        return None
    if gate.backend != up.backend or gate.spec.quant_key != up.spec.quant_key:
        return None
    if gate.spec.layout != LAYOUT_RAW_GGUF or up.spec.layout != LAYOUT_RAW_GGUF:
        return None
    key = KernelKey(gate.backend, 'linear_pair', gate.spec.quant_key, SHARED_VERIFY_GATE_VARIANT)
    if not is_registered(key):
        return None
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _verify_restore_kernel(backend: str, layers: int, matrix: int, conv: int):
    if not 1 <= layers <= 65535 or min(matrix, conv) <= 0 or matrix % 16 or conv % 16:
        return None
    key = KernelKey(backend, 'gdn_state_layout', 'f32_state', 'restore_row')
    if not is_registered(key):
        return None
    return resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _verify_restore_conv_kernel(backend: str, layers: int, conv: int):
    if not 1 <= layers <= 65535 or conv <= 0 or conv % 16:
        return None
    key = KernelKey(backend, 'gdn_state_layout', 'f32_state', 'restore_conv_row')
    if not is_registered(key):
        return None
    return resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _verify_replay_kernel(backend: str):
    key = KernelKey(backend, 'gdn_state_layout', 'f32_state', 'replay_rowsplit')
    if not is_registered(key):
        return None
    return resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _verify_combine_kernel(backend: str, rows: int, top_k: int):
    if top_k != 8 or not 1 <= rows <= 8 or not _SMALL_BLOCK.get():
        return None
    key = KernelKey(backend, 'weighted_lanes_sum+shared_gate_combine', 'bf16', 'top8')
    if not is_registered(key):
        return None
    return resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)


def _one_launch_router(weight, scratch, rows: int, hidden: int, experts: int, top_k: int):
    """The kernel that routes a few rows in one launch, or None."""

    if (not few_rows_enabled() or scratch.router_counters is None or weight.spec.layout != LAYOUT_DENSE_F32
            or not qwen4_exp_router.supports(rows, hidden, experts, top_k)):
        return None
    key = KernelKey(str(weight.backend), "router", "f32", qwen4_exp_router.ROUTER_VARIANT)
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) if is_registered(key) else None


def _shared_experts_kernels(weights, rows: int, hidden: int, ffn: int, experts: int, top_k: int):
    """The map, gate/up and down kernels that read each expert of a small block once, or None.

    Their rows have the same bits in any company, but not those of the exact kernels, so the plan has to choose them.
    """

    if not few_rows_enabled() or rows not in SHARED_EXPERTS_ROWS or (hidden, ffn, experts, top_k) != (2048, 512, 256, 8):
        return None
    gate, up, down = (weights[name] for name in ("expert_gate", "expert_up", "expert_down"))
    if gate.spec.quant_key != up.spec.quant_key or any(
            weight.spec.layout != LAYOUT_RAW_GGUF or weight.backend != gate.backend for weight in (gate, up, down)):
        return None
    keys = [KernelKey(str(gate.backend), layer, quant, SHARED_EXPERTS_VARIANT) for layer, quant in (
        ("moe_group_compact", "generic"), ("moe_linear_pair", gate.spec.quant_key), ("moe_linear", down.spec.quant_key))]
    if not all(map(is_registered, keys)):
        return None
    return [resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) for key in keys]


def _verify_map_kernel(backend: str, experts: int, rows: int, compact: int):
    # Top-k selects distinct experts per token, so each expert sees at most
    # `rows` lanes. Each projection must cover that bound in one tile.
    if not (experts == 256 and 1 <= rows <= 16 and 1 <= compact <= 32):
        return None
    if not _SMALL_BLOCK.get():
        return None
    key = KernelKey(backend, "moe_group_compact", "generic", VERIFY_MAP_VARIANT)
    if not is_registered(key):
        return None
    return resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)


_ROUTED_F16_ANY_ROWS = 1 << 30


def _routed_f16_gate_up_tile_rows(compact_rows: int, experts: int) -> int:
    """Macro tile for the paired gate/up GEMM from the mean expert bucket."""

    return 128 if compact_rows >= 64 * experts else 64


def _routed_f16_down_tile_rows(compact_rows: int, experts: int) -> int:
    """Macro tile for the down GEMM from the mean expert bucket."""

    if compact_rows >= 32 * experts:
        return 64
    return 48 if compact_rows >= 12 * experts else 16


_ROUTED_F16_COHORT_MIN_EXPERTS = 16
_ROUTED_F16_COHORT_MIN_RATIO = 6
_ROUTED_F16_GATE_WIDE_MIN_ROWS = 65
_ROUTED_F16_DOWN_WIDE_MIN_ROWS = 49


def _routed_f16_gate_up_cohorts(compact_rows: int, experts: int) -> tuple[tuple[int, int, int], ...]:
    """Row-count cohorts ``(min_rows, max_rows, tile_rows)`` for gate/up.

    Above a mean bucket of six rows, small experts stay on a 64-row tile and
    hot experts (>=65 rows) move to the 128-row tile, cutting weight decode on
    hot experts without padding the long tail. Smaller batches keep the
    uniform single-cohort launch.
    """

    if (
        experts >= _ROUTED_F16_COHORT_MIN_EXPERTS
        and compact_rows >= _ROUTED_F16_COHORT_MIN_RATIO * experts
    ):
        return (
            (0, _ROUTED_F16_GATE_WIDE_MIN_ROWS, 64),
            (_ROUTED_F16_GATE_WIDE_MIN_ROWS, _ROUTED_F16_ANY_ROWS, 128),
        )
    return ((0, _ROUTED_F16_ANY_ROWS, _routed_f16_gate_up_tile_rows(compact_rows, experts)),)


def _routed_f16_down_cohorts(
    compact_rows: int, experts: int, max_tile_rows: int
) -> tuple[tuple[int, int, int], ...]:
    """Row-count cohorts ``(min_rows, max_rows, tile_rows)`` for down.

    Quants with a 64-row down tile use 48 rows for small experts and 64 for
    hot experts (>=49 rows) once the mean bucket reaches six rows. Quants
    capped at 48 rows, and smaller batches, keep the uniform launch.
    """

    if (
        experts >= _ROUTED_F16_COHORT_MIN_EXPERTS
        and max_tile_rows >= 64
        and compact_rows >= _ROUTED_F16_COHORT_MIN_RATIO * experts
    ):
        return (
            (0, _ROUTED_F16_DOWN_WIDE_MIN_ROWS, 48),
            (_ROUTED_F16_DOWN_WIDE_MIN_ROWS, _ROUTED_F16_ANY_ROWS, 64),
        )
    return (
        (
            0,
            _ROUTED_F16_ANY_ROWS,
            min(max_tile_rows, _routed_f16_down_tile_rows(compact_rows, experts)),
        ),
    )


def _routed_f16_cohort_capacity(
    compact: int,
    experts: int,
    tile_rows: int,
    min_rows: int,
    max_rows: int,
) -> int:
    """Safe tile capacity for one row-count cohort of a grouped prefix."""

    full = routed_f16_tile_capacity(compact, experts, tile_rows)
    if min_rows <= 0 and max_rows > compact:
        return full
    max_included = min(experts, compact // max(1, min_rows))
    if max_rows - 1 <= tile_rows:
        bound = max_included
    else:
        bound = compact // tile_rows + max_included
    return max(1, min(full, bound))


def _routed_f16_tile_map(
    scratch: "Qwen4ExpMoEScratch",
    *,
    compact: int,
    experts: int,
    tile_rows: int,
    stream: int,
    runtime: HipRuntime,
    ordered: bool = False,
    min_rows: int = 0,
    max_rows: int = _ROUTED_F16_ANY_ROWS,
) -> int:
    """Build the routed tile map in the grouped scratch; returns its capacity.

    The int32 entries and count reuse the grouped 16-row tile buffers, which
    are sized for at least as many int64 entries. ``ordered`` publishes the
    heaviest-first tile order and resets the persistent queue counter in the
    second int32 slot of ``group_wmma_total``. ``min_rows`` (inclusive) and
    ``max_rows`` (exclusive) select a row-count cohort.
    """

    capacity = _routed_f16_cohort_capacity(
        compact, experts, tile_rows, min_rows, max_rows
    )
    if capacity * DType.INT32.itemsize > scratch.group_tile_expert.nbytes:
        raise RuntimeError("Qwen4Exp routed F16 tile capacity is invalid")
    if ordered:
        qwen4_exp_routed_f16_tile_map_ordered(
            scratch.group_expert_start.ptr,
            scratch.group_tile_expert.ptr,
            scratch.group_wmma_total.ptr,
            experts,
            tile_rows=tile_rows,
            tile_capacity=capacity,
            min_rows=min_rows,
            max_rows=max_rows,
            stream=stream,
            runtime=runtime,
        )
    else:
        qwen4_exp_routed_f16_tile_map(
            scratch.group_expert_start.ptr,
            scratch.group_tile_expert.ptr,
            scratch.group_wmma_total.ptr,
            experts,
            tile_rows=tile_rows,
            tile_capacity=capacity,
            min_rows=min_rows,
            max_rows=max_rows,
            stream=stream,
            runtime=runtime,
        )
    return capacity


def _run_qwen4_exp_q51_wmma_down(
    *,
    input_ptr: int,
    expert_start_ptr: int,
    wmma_expert_start_ptr: int,
    tile_expert_ptr: int,
    weights_ptr: int,
    output_ptr: int,
    wmma_total_buffer: DeviceBuffer,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    tile_capacity: int,
    stream: int,
    runtime: HipRuntime,
) -> int:
    """Run the F16 Q5_1 grouped down owner on a current 16-row WMMA tile map.

    The owner consumes a 16-row tile map and requires a positive multiple-of-16
    host row count. Only the non-exact gate/up paths build that map for the
    current invocation, so a down-only configuration (production exact gate/up
    with the F16 down owner) would otherwise pass a stale zero. Rebuilding the
    map here from this invocation's compact expert
    starts makes the map and count current by construction, independent of
    which gate/up route ran. The extra map launch and D2H readback are charged
    only on this F16 down route.
    """

    qwen35_moe_wmma_tile_map(
        expert_start_ptr,
        wmma_expert_start_ptr,
        tile_expert_ptr,
        wmma_total_buffer.ptr,
        num_experts,
        tile_capacity=tile_capacity,
        stream=stream,
        runtime=runtime,
    )
    wmma_total_host = np.empty(1, dtype=np.int64)
    if stream:
        runtime.stream_synchronize(stream)
    copy_device_to_host(
        host_array_ptr(wmma_total_host),
        wmma_total_buffer,
        DType.INT64.itemsize,
        runtime=runtime,
    )
    wmma_total_rows = int(wmma_total_host[0])
    if (
        wmma_total_rows <= 0
        or wmma_total_rows % 16
        or wmma_total_rows > tile_capacity * 16
    ):
        raise RuntimeError("Qwen4Exp F16 Q5_1 down tile row count is invalid")
    qwen4_exp_q5_1_selected_grouped_wmma_prefill_compact_bf16_bf16_out(
        input_ptr,
        expert_start_ptr,
        wmma_expert_start_ptr,
        tile_expert_ptr,
        weights_ptr,
        output_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        wmma_total_rows,
        stream=stream,
        runtime=runtime,
    )
    return wmma_total_rows


def _qwen4_exp_q8_static_tile_count(compact_rows: int, num_experts: int) -> int:
    """Upper bound on 16-row WMMA tiles for the compact expert layout.

    Each active expert contributes at least one tile; the remaining compact
    rows contribute at most one additional tile per 16 rows. The tile-map
    kernel fills every capacity slot with ``-1`` before writing the actual
    experts, and the grouped WMMA kernels skip negative tile ids, so launching
    the upper bound is safe. This is the same bound the exact iu8 routes use.
    """

    active = min(int(compact_rows), int(num_experts))
    return active + (int(compact_rows) - active) // 16


def _run_qwen4_exp_q8_wmma_down(
    *,
    input_ptr: int,
    expert_start_ptr: int,
    wmma_expert_start_ptr: int,
    tile_expert_ptr: int,
    weights_ptr: int,
    output_ptr: int,
    wmma_total_buffer: DeviceBuffer,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    tile_capacity: int,
    stream: int,
    runtime: HipRuntime,
    owner: Any,
    risk_kwargs: Mapping[str, Any],
) -> int:
    """Run the Q8_0 grouped WMMA down owner on a current 16-row tile map.

    ``scratch.group_wmma_total`` is shared by the grouped prefill path. The
    group-prefix kernel writes the compact padded row total there before the
    gate/up leg; the exact Q4/Q5 gate/up owners overwrite it with a 16-row tile
    map, but the strict Q4 owner does not. A Q8_0 down owner that reads the
    shared buffer after strict Q4 therefore sees the group-prefix total (for a
    1023-row chunk with top-k 10, 10230) rather than a tile row count, and the
    guarded wrapper rejects it because 10230 is not a multiple of 16.

    Rebuild the map here from this invocation's compact expert starts. Pass the
    static tile upper bound to the owner instead of reading the map's actual
    count back: the map kernel initializes the capacity window to ``-1`` and
    the grouped WMMA kernels skip negative tiles. This avoids a D2H readback
    and matches the existing exact iu8 tile-map launches. The map and launch
    bound are current by construction, independent of which gate/up route ran.
    """

    static_tiles = _qwen4_exp_q8_static_tile_count(compact_rows, num_experts)
    if static_tiles <= 0 or static_tiles > tile_capacity:
        raise RuntimeError("Qwen4Exp Q8_0 WMMA down tile count is invalid")
    qwen35_moe_wmma_tile_map(
        expert_start_ptr,
        wmma_expert_start_ptr,
        tile_expert_ptr,
        wmma_total_buffer.ptr,
        num_experts,
        tile_capacity=static_tiles,
        stream=stream,
        runtime=runtime,
    )
    wmma_total_rows = static_tiles * 16
    owner(
        input_ptr,
        expert_start_ptr,
        wmma_expert_start_ptr,
        tile_expert_ptr,
        weights_ptr,
        output_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        wmma_total_rows,
        **dict(risk_kwargs),
        stream=stream,
        runtime=runtime,
    )
    return wmma_total_rows


def _qwen4_exp_q51_iu8_risk_multiplier(multiplier: float | None = None) -> float:
    """Kahan-bound multiplier for the exact Q5_1 iu8 risk criterion.

    Screened on captured actual down-input activations across four cases
    and five layers: flip escapes at 4.0 (up to 7 per chunk-layer) are gone
    by 12.0; the default 16.0 keeps a ~1.3x margin over the measured floor
    at ~1.3x operation-complete speedup. Under the production-correctness
    contract a rare escape is bounded drift, not a contract violation;
    16.0 is chosen so the route stays bit-identical to the strict parent
    in practice, keeping every existing gate green.
    """

    raw = 16.0 if multiplier is None else multiplier
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            "HIPENGINE_QWEN4_EXP_Q51_IU8_RISK_MULT must be a positive float"
        )
    if not (value > 0.0) or value != value:
        raise ValueError(
            "HIPENGINE_QWEN4_EXP_Q51_IU8_RISK_MULT must be a positive float"
        )
    return value


def _qwen4_exp_q4_iu8_risk_multiplier(multiplier: float | None = None) -> float:
    """Kahan-bound multiplier for the exact iu8 risk criterion.

    Screened floor on actual weights is between 0.5 and 1 (below it, BF16
    flips escape the repair); the default 4.0 keeps a >=4x margin at
    1.50-1.82x operation-complete speedup.
    """

    raw = 4.0 if multiplier is None else multiplier
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            "q4_iu8_risk_mult must be a positive float"
        )
    if not (value > 0.0) or value != value:
        raise ValueError(
            "q4_iu8_risk_mult must be a positive float"
        )
    return value


# Repair-rate instrumentation for the exact iu8 risk+repair routes.
#
# The risk criterion decides, per output element, whether the iu8-WMMA result
# is close enough to the exact parent to keep or must be recomputed by the
# sparse exact-repair kernel. Its trigger rate is the number that decides
# whether the pattern is worth extending to another family: a low rate keeps
# the speedup, a rate near 1.0 means the fast kernel only pays for repair it
# then discards. Nothing here runs unless the opt-in env var is set, because
# the readback synchronizes the caller's stream.
RISK_DIAGNOSTICS_ENV = "HIPENGINE_QWEN4_EXP_RISK_DIAGNOSTICS"
_RISK_DIAGNOSTIC_LIMIT = 8192
_risk_diagnostic_records: list[dict[str, Any]] = []


def qwen4_exp_risk_diagnostics_enabled() -> bool:
    """Whether the opt-in repair-rate readback is active."""

    return os.environ.get(RISK_DIAGNOSTICS_ENV, "0") not in {
        "", "0", "false", "False",
    }


def reset_qwen4_exp_risk_diagnostics() -> None:
    _risk_diagnostic_records.clear()


def qwen4_exp_risk_diagnostics() -> tuple[dict[str, Any], ...]:
    """Raw per-call repair observations, in execution order."""

    return tuple(_risk_diagnostic_records)


def _observe_qwen4_exp_risk_queue(
    *,
    runtime: HipRuntime,
    stream: int,
    risk_count: DeviceBuffer,
    route: str,
    role: str,
    layer: str,
    rows: int,
    compact_rows: int,
    out_features_total: int,
    experts: int,
    risk_capacity: int,
) -> None:
    """Read one risk-queue count back to host and record the observation.

    Diagnostic only. It synchronizes ``stream`` before the device-to-host
    copy, which is why the caller gates it behind the opt-in env var.
    """

    if not qwen4_exp_risk_diagnostics_enabled():
        return
    if len(_risk_diagnostic_records) >= _RISK_DIAGNOSTIC_LIMIT:
        return
    observed = np.empty(1, dtype=np.int32)
    if stream:
        runtime.stream_synchronize(stream)
    copy_device_to_host(
        host_array_ptr(observed),
        risk_count,
        DType.INT32.itemsize,
        runtime=runtime,
    )
    risk = int(observed[0])
    outputs = int(compact_rows) * int(out_features_total)
    _risk_diagnostic_records.append(
        {
            "route": route,
            "role": role,
            "layer": layer,
            "rows": int(rows),
            "compact_rows": int(compact_rows),
            "out_features_total": int(out_features_total),
            "experts": int(experts),
            "risk": risk,
            "outputs": outputs,
            "risk_capacity": int(risk_capacity),
            "repair_rate": (float(risk) / float(outputs)) if outputs > 0 else None,
            "over_capacity": bool(risk > int(risk_capacity)),
        }
    )


def summarize_qwen4_exp_risk_diagnostics(
    records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate repair observations by route/role and by route/role/layer."""

    rows = list(_risk_diagnostic_records if records is None else records)

    def bucket() -> dict[str, Any]:
        return {
            "calls": 0,
            "outputs": 0,
            "risk": 0,
            "max_repair_rate": 0.0,
            "over_capacity_calls": 0,
        }

    def accumulate(target: dict[str, Any], record: Mapping[str, Any]) -> None:
        target["calls"] += 1
        target["outputs"] += int(record.get("outputs") or 0)
        target["risk"] += int(record.get("risk") or 0)
        rate = record.get("repair_rate")
        if isinstance(rate, (int, float)) and rate > target["max_repair_rate"]:
            target["max_repair_rate"] = float(rate)
        if record.get("over_capacity"):
            target["over_capacity_calls"] += 1

    by_role: dict[tuple[str, str], dict[str, Any]] = {}
    by_layer: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in rows:
        accumulate(by_role.setdefault(
            (str(record.get("route")), str(record.get("role"))), bucket()
        ), record)
        accumulate(by_layer.setdefault(
            (str(record.get("route")), str(record.get("role")),
             str(record.get("layer"))), bucket()
        ), record)

    def finish(entry: dict[str, Any]) -> dict[str, Any]:
        outputs = entry["outputs"]
        entry["aggregate_repair_rate"] = (
            float(entry["risk"]) / float(outputs) if outputs > 0 else None
        )
        return entry

    return {
        "calls": len(rows),
        "by_role": {
            f"{route}:{role}": finish(entry)
            for (route, role), entry in sorted(by_role.items())
        },
        "by_layer": {
            f"{route}:{role}:{layer}": finish(entry)
            for (route, role, layer), entry in sorted(by_layer.items())
        },
    }


@contextlib.contextmanager
def q51_pair_prefill(runner: Any, enabled: bool):
    """Bind pair2 selection on one runner and restore it on exit."""
    prior = getattr(runner, "q51_pair_prefill", False)
    runner.q51_pair_prefill = bool(enabled)
    try:
        yield prior
    finally:
        runner.q51_pair_prefill = prior


def qwen4_exp_q51_pair_prefill_selected(
    backend: str, quant: str, *, rows: int, in_features: int,
    published: bool = False,
) -> bool:
    return (
        rows >= 64 and in_features <= 4096
        and published
        and is_registered(KernelKey(
            backend, "moe_linear", quant, "selected_grouped_prefill_pair2_bf16_bf16_out"))
    )


_MOE_BACKEND_REGISTRY_GENERATIONS: dict[str, int] = {}


def _ensure_qwen4_exp_moe_backend(backend: str) -> None:
    generation = _registry_generation()
    if _MOE_BACKEND_REGISTRY_GENERATIONS.get(backend) == generation:
        return
    load_backend_kernel_package(backend)
    # Do not certify a generation that changed during the refresh.
    if _registry_generation() == generation:
        _MOE_BACKEND_REGISTRY_GENERATIONS[backend] = generation
    else:
        _MOE_BACKEND_REGISTRY_GENERATIONS.pop(backend, None)


def _qwen4_exp_selected_gemv_variant(quant_key: str) -> str:
    """The registered selected-GEMV owner for one expert projection.

    Q5_1 uses the logical-256 t64 reduction. The wave64 variant remains
    registered for direct numerical diagnostics, not selected by this dispatch.
    """

    if quant_key == "gguf_q5_1":
        return "selected_gemv_logical256_t64_bf16_bf16_out"
    return "selected_gemv_bf16_bf16_out"


def _batch_selected_pack8_variant(
    *, backend: str, quant: str, rows: int, selected_rows: int, experts: int,
) -> str | None:
    """Only the physical AR step owns this route, not a same-size prefill."""
    if not (2 <= rows <= 16 and rows == _batch_rowtile_width.get()
            and selected_rows == 8 * rows and experts == 256):
        return None
    key = KernelKey(backend, "linear", quant, "selected_batch_pack8_bf16_bf16_out")
    return key.variant if is_registered(key) else None


_FEW_TOKENS = 16  # Measured up to here on a Radeon 8060S.


def _few_tokens_experts_variant(backend: str, quant: str, rows: int, in_features: int) -> str | None:
    """The kernel with a wave per output feature for the experts of a few tokens, where the plan has its like."""

    key = KernelKey(backend, "linear", quant, WAVE_SELECTED_VARIANT)
    return key.variant if (
        rows <= _FEW_TOKENS and in_features % 256 == 0 and few_rows_enabled() and is_registered(key)) else None


def _qwen4_exp_selected_gate_decode_variant(
    *, backend: str, quant: str, rows: int, selected_rows: int,
    in_features: int, out_features: int, experts: int,
) -> str:
    """Use the exact fixed-K singleton or packed batch gate/up leaf."""
    few = _few_tokens_experts_variant(backend, quant, rows, in_features)
    if few is not None:
        return few
    if rows > 1 and (in_features, out_features) == (2048, 512):
        batch = _batch_selected_pack8_variant(
            backend=backend, quant=quant, rows=rows, selected_rows=selected_rows, experts=experts,
        )
        if batch is not None:
            return batch
    if (rows, selected_rows, in_features, out_features, experts) == (1, 8, 2048, 512, 256):
        for variant in (Q5_GATE_DECODE_BLOCK_VARIANT, "selected_k2048_dpp_decode_bf16_bf16_out"):
            if is_registered(KernelKey(backend, "linear", quant, variant)):
                return variant
    return _qwen4_exp_selected_gemv_variant(quant)


def _qwen4_exp_fused_gate_decode_key(
    *, backend: str, gate_quant: str, up_quant: str, rows: int, selected_rows: int,
    in_features: int, out_features: int, experts: int,
    published: frozenset[str] = frozenset(),
) -> KernelKey | None:
    if gate_quant != up_quant:
        return None
    window = KernelKey(backend, "linear", gate_quant, IQ_EXPERT_GATE_UP_VARIANT)
    window_ready = (gate_quant in published and in_features % 256 == 0
                    and out_features % 8 == 0 and is_registered(window))
    if rows != 1:
        return window if window_ready else None
    if (selected_rows, in_features, out_features, experts) == (8, 2048, 512, 256):
        key = KernelKey(backend, "linear", gate_quant, Q4_GATE_DECODE_NATIVE_VARIANT)
        if is_registered(key):
            return key
    if window_ready:
        return window
    key = KernelKey(backend, "linear", gate_quant, "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out")
    return key if is_registered(key) else None


def _qwen4_exp_selected_down_decode_variant(
    *, backend: str, quant: str, rows: int, selected_rows: int, in_features: int,
    out_features: int, experts: int, published: frozenset[str],
) -> str:
    """Select the published window kernel, or the exact singleton or packed batch owner."""
    few = _few_tokens_experts_variant(backend, quant, rows, in_features)
    if few is not None:
        return few
    if quant in published and in_features % 256 == 0 and out_features % 8 == 0:
        key = KernelKey(backend, "linear", quant, IQ_EXPERT_GEMV_VARIANT)
        if is_registered(key):
            return key.variant
    if rows > 1 and (in_features, out_features) == (512, 2048):
        batch = _batch_selected_pack8_variant(
            backend=backend, quant=quant, rows=rows, selected_rows=selected_rows, experts=experts,
        )
        if batch is not None:
            return batch
    if (rows, in_features, out_features, experts) == (1, 512, 2048, 256) and quant in published:
        if selected_rows == 8:
            key = KernelKey(backend, "linear", quant, DOWN_K512_DECODE_BLOCK_VARIANT)
            if is_registered(key):
                return key.variant
        key = KernelKey(backend, "linear", quant, "selected_pack8_gemv_bf16_bf16_out")
        if is_registered(key):
            return key.variant
    return _qwen4_exp_selected_gemv_variant(quant)


def _try_loom_verify(weights, scratch, rows, hidden, ffn, experts, top_k, verify_gate, runtime):
    owner = _LOOM_VERIFY.get()
    if owner is None or not 2 <= rows <= 4:
        return None
    if (hidden, ffn, experts, top_k) != (2048, 512, 256, 8):
        return None
    gate, up, down = (weights[name] for name in ('expert_gate', 'expert_up', 'expert_down'))
    gate_quant = gate.spec.quant_key
    if gate_quant != up.spec.quant_key or gate_quant not in ('gguf_q4_k', 'gguf_q5_k'):
        return None
    if down.spec.quant_key not in ('gguf_q5_k', 'gguf_q6_k'):
        return None
    if any(w.spec.layout != LAYOUT_RAW_GGUF or w.backend != owner.backend for w in (gate, up, down)):
        return None
    gate_key = KernelKey(
        owner.backend, 'moe_linear', gate_quant,
        LOOM_VERIFY_GATE_ROUNDED_VARIANT if verify_gate else LOOM_VERIFY_GATE_VARIANT,
    )
    down_key = KernelKey(owner.backend, 'moe_linear', down.spec.quant_key, LOOM_VERIFY_LINEAR_VARIANT)
    if not is_registered(gate_key):
        return None
    if not verify_gate and not is_registered(down_key):
        return None
    if runtime is not owner.runtime:
        raise RuntimeError('Loom verify runtime mismatch')
    library = getattr(owner, '_loom_verify', None)
    if library is None:
        library = owner._loom_verify = LoomVerify(backend=owner.backend, runtime=runtime)
    if library.runtime is not runtime or library.backend != owner.backend:
        raise RuntimeError('Loom verify workspace runtime or backend mismatch')
    gate_op = resolve(
        backend=gate_key.backend, layer=gate_key.layer, quant=gate_key.quant, variant=gate_key.variant,
    )
    down_op = None if verify_gate else resolve(
        backend=down_key.backend, layer=down_key.layer, quant=down_key.quant, variant=down_key.variant,
    )
    return library, gate_op, down_op


def _loom_experts(weights, scratch, rows, hidden, ffn, experts, top_k, runtime, *, padded=False):
    """The launch of a long piece's routed experts, after which their rows lack only the sum, or None."""
    owner = _LOOM_PREFILL.get()
    if (owner is None or not LOOM_EXPERT_ROWS <= rows <= 4096 or (hidden, ffn, experts, top_k) != (2048, 512, 256, 8)
            or scratch.group_gate_up.nbytes < TASK_BYTES or padded and (
                scratch.expert_down.nbytes < rows * top_k * PADDED_HIDDEN * 2
                or scratch.expert_intermediate.nbytes < rows * top_k * PADDED_FFN * 2)):
        return None
    gate, up, down = (weights[name] for name in ('expert_gate', 'expert_up', 'expert_down'))
    if (gate.spec.quant_key != up.spec.quant_key or any(
            w.spec.layout != LAYOUT_RAW_GGUF or w.backend != owner.backend for w in (gate, up, down))):
        return None
    key = KernelKey(owner.backend, 'moe_routed', f'{gate.spec.quant_key}+{down.spec.quant_key}',
                    LOOM_EXPERT_VARIANT)
    if not is_registered(key):
        return None
    if runtime is not owner.runtime:
        raise RuntimeError('Loom expert runtime mismatch')
    name = '_loom_experts_padded' if padded else '_loom_experts'
    library = getattr(owner, name, None)
    if library is None:
        library = LoomExperts(backend=owner.backend, runtime=runtime, padded=padded)
        setattr(owner, name, library)
    op = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
    # The native grouped gate buffer is idle. Reuse it for the route records.
    return partial(op, ids=scratch.selected.ptr, tasks=scratch.group_gate_up.ptr, gate=gate.allocation('raw').tensor.ptr,
                   up=up.allocation('raw').tensor.ptr, down=down.allocation('raw').tensor.ptr,
                   intermediate=scratch.expert_intermediate.ptr, output=scratch.expert_down.ptr, rows=rows, library=library)


def _try_loom_experts(weights, scratch, rows, hidden, ffn, experts, top_k, stream, runtime, *, sum_later=False):
    launch = _loom_experts(weights, scratch, rows, hidden, ffn, experts, top_k, runtime)
    if launch is None:
        return False
    launch(scratch.hidden_bf16.ptr, stream=stream)
    if not sum_later:
        weighted_sum_batch_out_bf16_f32w(scratch.expert_down.ptr, scratch.routing.ptr,
            scratch.routed.ptr, rows, top_k, hidden, stream=stream, runtime=runtime)
    return True


def _side_queue(runtime):
    """The second queue of the runner whose prompt this is, or None."""
    owner = _LOOM_PREFILL.get()
    if owner is None or RECORDING.get():
        return None
    queue = getattr(owner, '_side_queue', None)
    if queue is None:
        queue = owner._side_queue = SideQueue(runtime)
    return queue


def _beside(stream, runtime):
    """Where to launch what runs beside the launches that follow on ``stream`` until ``_join``. See ``SideQueue``."""
    queue = _side_queue(runtime)
    return contextlib.nullcontext(stream) if queue is None else queue.beside(stream)


def _join(stream) -> None:
    queue = getattr(_LOOM_PREFILL.get(), '_side_queue', None)
    if queue is not None:
        queue.join(stream)


def _experts_from_halves(mixed_ptr, weights, scratch, *, rows, hidden, ffn, experts, top_k, stream, runtime):
    """A long piece's expert block, from the FP16 image of its input to what the residual write sums, or None.

    None without the image or where a kernel does not take this shape.
    """

    half, stride = lookup_f16_rows(mixed_ptr, rows, hidden)
    router, scalar = weights["router"], weights["shared_gate_weight"]
    backend = str(router.backend)
    keys = [KernelKey(backend, "router_logits", "f32", ROUTER_F16_GEMM_VARIANT), KernelKey(backend, "router_select", "fp32", prompt_select.SELECT_VARIANT),
            KernelKey(backend, "dense_gemv", "f32", DENSE_F16_GEMM_VARIANT)]
    shared = [_register_tiles(weights[slot], "linear", register_tiles.REGISTER_TILES_VARIANT, rows, hidden, ffn)
              for slot in ("shared_gate", "shared_up")]
    if (not half or stride != hidden + ROW_PAD or top_k != qwen4_exp_prompt_mixer.EXPERTS_USED or None in shared
            or (experts, top_k) != (prompt_select.EXPERTS, prompt_select.TOP_K)
            or any(w.spec.layout != LAYOUT_DENSE_F32 or w.spec.quant_key != "f32" for w in (router, scalar))
            or not all(map(is_registered, keys))):
        return None
    routed = _loom_experts(weights, scratch, rows, hidden, ffn, experts, top_k, runtime, padded=True)
    if routed is None:
        return None
    logits, select, product = (
        resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) for key in keys)
    launch = {"stream": stream, "runtime": runtime}
    # Both products find the image by the address of the FP32 rows.
    with _beside(stream, runtime) as side:
        beside = {"stream": side, "runtime": runtime}
        for tiles, slot, out in zip(shared, ("shared_gate", "shared_up"), (scratch.shared_gate, scratch.shared_up), strict=True):
            tiles(half, weights[slot].allocation("raw").tensor.ptr, out.ptr, rows, hidden, ffn, x_stride=stride, **beside)
        qwen4_exp_silu_mul_f32(scratch.shared_gate.ptr, scratch.shared_up.ptr, scratch.shared_intermediate.ptr, rows * ffn,
                               **beside)
        product(mixed_ptr, scalar.allocation("raw").tensor.ptr, scratch.shared_gate_logits.ptr, rows, hidden, 1, **beside)
        _prefill_projection(weights["shared_down"], scratch.shared_intermediate.ptr, scratch.shared_down.ptr, rows, ffn,
                            hidden, activation_dtype=GGUF_ACTIVATION_F32, output_dtype=GGUF_OUTPUT_F32, **beside)
    logits(mixed_ptr, router.allocation("raw").tensor.ptr, scratch.router_logits.ptr, rows, hidden, experts, **launch)
    select(scratch.router_logits.ptr, scratch.selected.ptr, scratch.routing.ptr, tokens=rows, **launch)
    routed(half, stream=stream)
    _join(stream)
    return Qwen4ExpMoEDeviceResult(
        scratch.output, scratch.selected, scratch.routing,
        experts=qwen4_exp_prompt_mixer.ExpertSum(
            scratch.expert_down.ptr, scratch.routing.ptr, scratch.shared_down.ptr, scratch.shared_gate_logits.ptr, top_k,
            PADDED_HIDDEN))


def run_qwen4_exp_moe(
    mixed_ptr: int,
    weights: Mapping[str, GGUFDeviceWeight],
    *,
    expert_grid_policy: ExpertGridPolicy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    routed_f16_work_queue: bool = False,
    q4_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    scratch: Qwen4ExpMoEScratch,
    rows: int,
    hidden: int,
    ffn: int,
    experts: int,
    top_k: int,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    graph_cache: MoeGraphCache | None = None,
    graph_key: object | None = None,
    q51_down_m1: bool = False,
    q51_pair_prefill: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_register_cache: bool = False,
    q51_row_publish: bool = False,
    forkb_grouped_down: bool = False,
    q8_down_row4_prefill: bool = False,
    q8_down_bundle_prefill: bool = False,
    q8_down_register: bool = False,
    q8_mapped_down: bool = False,
    q8_down_variant: str | None = None,
    q8_selected_down_enabled: bool | None = None,
    q4_iu8_prefill_enabled: bool | None = None,
    q4_iu8_layers: str | None = None,
    q4_iu8_exact_enabled: bool | None = None,
    q51_iu8_exact_enabled: bool | None = None,
    q5k_iu8_exact_enabled: bool | None = None,
    q4_iu8_planes: int | None = None,
    q4_iu8_risk_mult: float | None = None,
    q5k_iu8_risk_mult: float | None = None,
    q51_iu8_risk_mult: float | None = None,
    q51_exact_grouped_down: bool = True,
    q51_wmma_down: bool = False,
    q51_out8: bool = True,
    q4_exact_grouped_gate: bool = True,
    q4_exact_grouped_all: bool = True,
    q4_out4: bool = True,
    q4_tile_m: int | None = None,
    q4_tile_n: int | None = None,
    sum_later: bool = False,
    halves_only: bool = False,
) -> Qwen4ExpMoEDeviceResult:
    """Run normalized softmax top-k routed experts plus gated shared expert.

    With ``sum_later`` a long piece may return its experts' rows and what to
    sum them with, for the residual write that takes them. With ``halves_only``
    the input exists as its FP16 image only.

    ``q5k_row4_prefill`` is the owning runner's gate/up row4 choice. It keeps
    the rows>=64 and registered-kernel guards, below grouped-chain preemptors.

    ``q51_down_m1`` is the owning runner's plan-published Q5_1 down M1 decision
    (see :func:`q51_down_m1`); it only selects inside the exact grouped Q5_1
    down chain's small-chunk scope, below the pair2/fold ladder that preempts it
    at rows>=64, and never on decode.

    ``forkb_grouped_down`` is the owning runner's plan-published PF-1 fork-b
    decision (see :func:`forkb_grouped_down`); it only selects the sorted
    chain's Q8_0 down owner when no Q8_0 WMMA down owner is bound, and never on
    decode.

    ``q51_fold128_prefill`` is the owning runner's plan-published Q5_1 fold128
    decision (see :func:`q51_fold128_prefill`); it only selects inside the
    grouped pair2 chain's rows>=64 scope and never on decode.

    ``q51_fold_pair_prefill`` is the owning runner's plan-published Q5_1
    folded-pair decision (see :func:`q51_fold_pair_prefill`); it only selects
    inside the fold128 ladder's rows>=512 scope and never on decode.

    ``q8_down_row4_prefill`` is the owning runner's plan-published Q8_0 down
    row4 decision (see :func:`q8_down_row4_prefill`); it only selects inside the
    sorted grouped chain's rows>=512 scope and never on decode.

    ``q8_down_bundle_prefill`` is the owning runner's plan-published Q8_0 down
    bundle decision (see :func:`q8_down_bundle_prefill`); it only selects inside
    the row4 ladder's rows>=512 scope and never on decode.

    ``q51_register_cache`` is the owning runner's plan-published Q5_1
    register-cache fallback decision (see :func:`q51_register_cache`); it only
    selects inside the grouped pair2 chain's rows>=512 K640 scope and never on
    decode.

    ``q51_row_publish`` is the owning runner's plan-published Q5_1 row-publish
    decision (see :func:`q51_row_publish`); it only selects inside the grouped
    pair2 chain's rows>=512 K640 scope and never on decode.

    ``q51_out8`` is the owning runner's out8 fallback decision for the exact
    grouped Q5_1 down chain (see :func:`q51_out8`); it only picks between the
    out8 rowbatch8 owner and the output1 base on the chain's non-expertgrid
    rung, so the exact expert-grid family above it, the exact iu8-risk+repair
    chain above that, and the pair2/fold siblings below it are unaffected, and
    it never selects on decode.

    ``q4_exact_grouped_gate`` is the owning runner's gate for the exact grouped
    Q4_K gate/up chain (see :func:`q4_exact_grouped_gate`), and
    ``q4_exact_grouped_all`` is that chain's joint `_ALL` term (see
    :func:`q4_exact_grouped_all`). The chain's other guards - rows>=2, a Q4_K/Q4_K
    gate/up pair and the ``production_grouped_moe`` preemptor - are dispatch-time
    state, not runner decisions, so an arm cannot widen the chain past them.
    Closing the gate falls through to the plain-iu8 or F16 compact owner below it
    and makes every rung of the Q4 ladder unreachable.

    ``q4_out4`` is the owning runner's out4 fallback decision for the exact
    grouped Q4_K gate/up chain (see :func:`q4_out4`); it only picks between the
    out4 rowbatch8 owner and the strict rowbatch8 base on the chain's
    non-expertgrid rung, so the routed-F16 owner, the chain's own switches, the
    exact iu8-risk+repair chain and the expert-grid family's pair2/bundle
    preemptors are unaffected, and it never selects on decode.

    ``q8_down_register`` is the owning runner's plan-published Q8_0 down
    register decision (see :func:`q8_down_register`); it selects inside the
    sorted grouped chain and the token-major mapped path for the same
    rows>=512 K640 scope, and never on decode.

    ``q8_mapped_down`` is the owning runner's plan-published Q8_0 token-major
    mapped down decision (see :func:`q8_mapped_down`); it only admits the
    bundle leaf when this call built the Q5_K row4 map and rows>=512, and never
    on decode.

    ``q8_down_variant`` is the owning runner's plan-published grouped Q8_0
    expert-down owner (see :func:`q8_down_variant`). ``None`` keeps the
    unguarded WMMA parent; the guarded block-scale leaf is the only owner that
    takes the sparse risk buffers. No process key selects this leaf.

    ``q51_exact_grouped_down`` is the owning runner's plan-published Q5_1 exact
    grouped down decision (see :func:`q51_exact_grouped_down`); it is the gate
    of the exact grouped Q5_1 down chain itself, so ``False`` skips that chain
    for the whole multi-row prefill and falls through to the sorted/WMMA owners
    below it. It never selects on decode.

    ``q4_tile_m`` / ``q4_tile_n`` are the owning runner's plan-published tile
    pair for the compact F16 Q4_K dual gate/up fallback owner (see
    :func:`q4_tile_m`); ``None`` on either side keeps the dispatch heuristic
    for that side. The pair only shapes that owner's launch, below the exact
    grouped Q4_K chain and the iu8 owner.

    ``q4_dp4a_decode_enabled`` / ``q4_dp4a_decode_layers`` are the owning
    runner's resolved Q4 DP4A decode pair. ``None`` enablement keeps DP4A
    off; neither bound nor unbound calls read process keys. An empty layer
    set means every layer.

    ``q51_wmma_down`` is the owning runner's plan-published admission of the F16
    WMMA compact grouped Q5_1 down owner (see :func:`q51_wmma_down`). It only
    decides below the exact grouped Q5_1 down chain, and the production grouped
    MoE route admits that owner on its own: the dispatch runs it whenever
    ``production_grouped_moe`` owns the chunk, whatever this field says, so the
    field only widens the route to the chunks the production route does not own.

    ``router_producer_variant`` is the owning runner's plan-published
    router-logit producer (see :func:`router_producer_variant`). ``None`` keeps
    the exact tile4 parent; a named value selects that registered producer, and
    the F16 WMMA GEMM's 128-row tiles still hand small widths to the exact DPP
    producer. Gate arms bind this field on the runner they measure.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp MoE scratch is closed")
    if rows <= 0:
        raise ValueError("Qwen4Exp MoE rows must be positive")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match the MoE scratch owner")
    if graph_cache is not None and not (sum_later or halves_only):
        if rows != 1 or graph_key is None:
            raise ValueError("Qwen4Exp MoE graph requires c1 and an explicit key")

        def eager(graph_stream: int) -> None:
            q4_dp4a_enabled, q4_dp4a_layers = _resolve_q4_dp4a_decode(
                q4_dp4a_decode_enabled, q4_dp4a_decode_layers
            )
            run_qwen4_exp_moe(
                mixed_ptr,
                weights,
                expert_grid_policy=expert_grid_policy,
                moe_decode_warp=moe_decode_warp,
                routed_f16_enabled=routed_f16_enabled,
                routed_f16_work_queue=routed_f16_work_queue,
                q4_pair_prefill=q4_pair_prefill,
                q4_bundle_prefill=q4_bundle_prefill,
                iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
                q5k_row4_prefill=q5k_row4_prefill,
                selected_down_decode_pack8=selected_down_decode_pack8,
                q4_dp4a_decode_enabled=q4_dp4a_enabled,
                q4_dp4a_decode_layers=q4_dp4a_layers,
                production_moe_prefill_enabled=production_moe_prefill_enabled,
                router_producer_variant=router_producer_variant,
                scratch=scratch, sum_later=sum_later, halves_only=halves_only,
                rows=rows,
                hidden=hidden,
                ffn=ffn,
                experts=experts,
                top_k=top_k,
                stream=graph_stream,
                runtime=active_runtime,
                q51_down_m1=q51_down_m1,
                q51_pair_prefill=q51_pair_prefill,
                q51_fold128_prefill=q51_fold128_prefill,
                q51_fold_pair_prefill=q51_fold_pair_prefill,
                q51_register_cache=q51_register_cache,
                q51_row_publish=q51_row_publish,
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
                q8_down_register=q8_down_register,
                q8_mapped_down=q8_mapped_down,
                q8_down_variant=q8_down_variant,
                q8_selected_down_enabled=q8_selected_down_enabled,
                q4_iu8_prefill_enabled=q4_iu8_prefill_enabled,
                q4_iu8_layers=q4_iu8_layers,
                q4_iu8_planes=q4_iu8_planes,
                q4_iu8_risk_mult=q4_iu8_risk_mult,
                q5k_iu8_risk_mult=q5k_iu8_risk_mult,
                q51_iu8_risk_mult=q51_iu8_risk_mult,
                q4_iu8_exact_enabled=q4_iu8_exact_enabled,
                q51_iu8_exact_enabled=q51_iu8_exact_enabled,
                q5k_iu8_exact_enabled=q5k_iu8_exact_enabled,
            )

        graph_cache.run(
            (graph_key, moe_decode_warp, selected_down_decode_pack8),
            eager=eager,
            out_ptr=scratch.output.ptr,
            out_nbytes=rows * hidden * DType.BF16.itemsize,
            stream=stream,
        )
        return Qwen4ExpMoEDeviceResult(
            scratch.output, scratch.selected, scratch.routing
        )
    required = {
        "router",
        "expert_gate",
        "expert_up",
        "expert_down",
        "shared_gate",
        "shared_up",
        "shared_down",
        "shared_gate_weight",
    }
    missing = sorted(required - set(weights))
    if missing:
        raise ValueError("missing Qwen4Exp MoE weights: " + ", ".join(missing))
    backend = str(weights["expert_gate"].backend)
    _ensure_qwen4_exp_moe_backend(backend)
    if sum_later:
        summed = _experts_from_halves(mixed_ptr, weights, scratch, rows=rows, hidden=hidden, ffn=ffn, experts=experts,
                                      top_k=top_k, stream=stream, runtime=active_runtime)
        if summed is not None:
            return summed
    if halves_only:
        _widen_rows(mixed_ptr, rows, hidden, stream=stream, runtime=active_runtime)
    router_variant = _qwen4_exp_router_geometry_variant(
        _qwen4_exp_router_producer_variant(rows, router_producer_variant),
        backend, rows, hidden, experts,
    )
    # The shared expert reads only this layer's input, so a replay runs it beside
    # the router and the routed experts instead of after them.
    shared_gate_pair = _shared_verify_gate_kernel(
        weights["shared_gate"], weights["shared_up"], rows, hidden, ffn)
    scalar = weights["shared_gate_weight"]
    fuse_scalar = (shared_gate_pair is not None
                   and scalar.backend == weights["shared_gate"].backend
                   and scalar.spec.layout == LAYOUT_DENSE_F32
                   and scalar.spec.source.shape in ((hidden,), (1, hidden)))

    def launch_shared_gate() -> None:
        for count, first in _small_block_parts(rows):
            shared_gate_pair(
                mixed_ptr + first * hidden * 4, weights["shared_gate"].allocation("raw").tensor.ptr,
                weights["shared_up"].allocation("raw").tensor.ptr,
                scratch.shared_intermediate.ptr + first * ffn * 4, count,
                stream=stream, runtime=active_runtime,
                scalar_ptr=scalar.allocation().tensor.ptr if fuse_scalar else 0,
                logits_ptr=scratch.shared_gate_logits.ptr + first * 4 if fuse_scalar else 0,
            )

    def launch_shared_down() -> None:
        # Up to eight rows have the bits of the kernel that also combines. The gate and up products of a pair are not
        # stored, so their place is free.
        if rows > 8 and launch_few_rows(
                ((weights["shared_down"], scratch.shared_down.ptr, hidden),), scratch.shared_intermediate.ptr, rows=rows,
                width=ffn, spare_ptr=scratch.shared_gate.ptr if shared_gate_pair is not None else 0, stream=stream,
                runtime=active_runtime):
            return
        launch_gguf_linear(
            weights["shared_down"], scratch.shared_intermediate.ptr, scratch.shared_down.ptr,
            rows, ffn, hidden,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=active_runtime,
        )

    shared_gate_early = shared_gate_pair is not None and recording_overlaps()
    shared_down_early = shared_gate_early and rows == 1
    if shared_gate_early:
        launch_shared_gate()
        overlap_next(active_runtime, stream)
    router = _one_launch_router(weights["router"], scratch, rows, hidden, experts, top_k)
    if router is not None:
        half = weights["router"].allocations.get("bf16")
        router(
            mixed_ptr, lookup_f16_mirror(mixed_ptr, rows * hidden),
            (half or weights["router"].allocation("raw")).tensor.ptr, scratch.router_logits.ptr, scratch.selected.ptr,
            scratch.routing.ptr, scratch.hidden_bf16.ptr, scratch.router_counters.ptr, rows=rows, hidden=hidden,
            experts=experts, top_k=top_k, weight_bf16=half is not None, stream=stream, runtime=active_runtime,
        )
    elif router_variant is not None:
        router_logits = resolve(
            backend=backend,
            layer="router_logits",
            quant="f32",
            variant=router_variant,
        )
        router_logits(
            mixed_ptr,
            weights["router"].allocation("raw").tensor.ptr,
            scratch.router_logits.ptr,
            rows,
            hidden,
            experts,
            stream=stream,
            runtime=active_runtime,
        )
    else:
        launch_gguf_linear(
            weights["router"], mixed_ptr, scratch.router_logits.ptr,
            rows, hidden, experts,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=active_runtime,
        )
    if router is None:
        select_cast = resolve(
            backend=backend, layer="router_select+cast", quant="fp32",
        )
        select_cast(
            scratch.router_logits.ptr, scratch.selected.ptr, scratch.routing.ptr,
            mixed_ptr, scratch.hidden_bf16.ptr, rows, experts, experts, top_k, hidden,
            stream=stream, runtime=active_runtime,
        )
    if shared_down_early:
        launch_shared_down()
        overlap_next(active_runtime, stream)
    compact = rows * top_k

    def selected_projection(
        slot: str,
        input_ptr: int,
        output_ptr: int,
        x_rows: int,
        selected_rows: int,
        in_features: int,
        out_features: int,
        *,
        selected_ptr: int | None = None,
        variant: str | None = None,
    ) -> None:
        weight = weights[slot]
        variant = variant or _qwen4_exp_selected_gemv_variant(weight.spec.quant_key)
        function = resolve(
            backend=backend,
            layer="linear",
            quant=weight.spec.quant_key,
            variant=variant,
        )
        function(
            input_ptr,
            scratch.selected.ptr if selected_ptr is None else selected_ptr,
            weight.allocation("raw").tensor.ptr,
            output_ptr,
            x_rows,
            selected_rows,
            experts,
            in_features,
            out_features,
            stream=stream,
            runtime=active_runtime,
        )

    production_grouped_moe = _qwen4_exp_production_moe_prefill_enabled(
        weights["expert_gate"], rows=rows,
        enabled=production_moe_prefill_enabled,
    )
    exact_grouped_down = (
        not production_grouped_moe
        and weights["expert_down"].spec.quant_key == "gguf_q5_1"
        and rows >= 2
        and q51_exact_grouped_down
    )
    exact_grouped_q4_gate = _qwen4_exp_q4_exact_grouped_chain(
        production_grouped_moe=production_grouped_moe,
        rows=rows,
        gate_quant=weights["expert_gate"].spec.quant_key,
        up_quant=weights["expert_up"].spec.quant_key,
        exact_grouped_gate=q4_exact_grouped_gate,
        exact_grouped_all=q4_exact_grouped_all,
        exact_grouped_down=exact_grouped_down,
    )
    # Exact integer WMMA plus sparse repair only owns the raw Q5_K pair.
    # Enabling it must not change grouping for other gate/up quants.
    q5_k_iu8_exact = (
        _qwen4_exp_q5k_iu8_exact_enabled(q5k_iu8_exact_enabled)
        and weights["expert_gate"].spec.quant_key == "gguf_q5_k"
        and weights["expert_up"].spec.quant_key == "gguf_q5_k"
        and rows >= 2
        and hidden % 256 == 0
        and ffn % 128 == 0
    )
    gate_quants = {
        weights["expert_gate"].spec.quant_key,
        weights["expert_up"].spec.quant_key,
    }
    shared_experts = _shared_experts_kernels(weights, rows, hidden, ffn, experts, top_k)
    # The narrow verifier keeps the selected down projection. It reads
    # grouped SwiGLU rows through the same sorted expert map as exact Q5_K.
    verify_gate = shared_experts is None and routed_f16_enabled and q5_k_iu8_exact and _VERIFY_Q5K_GATE.get()
    down_quant = weights["expert_down"].spec.quant_key
    down_alignment, down_tile_max = _ROUTED_F16_DOWN_LAYOUTS.get(down_quant, (1, 0))
    routed_f16 = verify_gate or (
        shared_experts is None
        and routed_f16_enabled
        and len(gate_quants) == 1
        and gate_quants <= _ROUTED_F16_GATE_UP_QUANTS
        and rows >= _ROUTED_F16_MIN_ROWS[weights["expert_gate"].spec.quant_key]
        and hidden % 256 == 0
        and down_tile_max > 0
        and ffn % down_alignment == 0
        and _routed_f16_registered(backend, weights["expert_gate"].spec.quant_key, down_quant)
    )
    grouped_iq_gate_up_key = _qwen4_exp_iq_grouped_gate_up_key(
        backend=backend,
        gate_quant=weights["expert_gate"].spec.quant_key,
        up_quant=weights["expert_up"].spec.quant_key,
        rows=rows,
        in_features=hidden,
        out_features=ffn,
        experts=experts,
        published=iq_grouped_prefill_enabled,
    )
    grouped_prefill = (
        shared_experts is not None
        or routed_f16
        or exact_grouped_down or exact_grouped_q4_gate or q5_k_iu8_exact
        or grouped_iq_gate_up_key is not None
        or (
            production_grouped_moe
            and (
                weights["expert_gate"].spec.quant_key,
                weights["expert_up"].spec.quant_key,
            )
            in {
                ("gguf_q4_k", "gguf_q4_k"),
                ("gguf_q5_k", "gguf_q5_k"),
            }
        )
    )
    verify_combine = _verify_combine_kernel(backend, rows, top_k) if grouped_prefill else None
    verify_map = _verify_map_kernel(backend, experts, rows, compact) if routed_f16 else None
    loom_routed = (routed_f16 and verify_map is None and verify_combine is None
                   and _try_loom_experts(weights, scratch, rows, hidden, ffn, experts, top_k,
                                         stream, active_runtime, sum_later=sum_later))
    def clear_counters(buffer):
        _fill_zero(buffer.ptr, buffer.nbytes, stream=stream, runtime=active_runtime)

    if shared_experts is not None:
        sort_lanes, shared_gate_up, shared_expert_down = shared_experts
        lists = scratch.group_tile_expert.ptr, scratch.group_wmma_total.ptr
        launch = dict(stream=stream, runtime=active_runtime)
        sort_lanes(
            scratch.selected.ptr, scratch.routing.ptr, scratch.group_expert_start.ptr,
            scratch.group_sorted_lanes.ptr, scratch.group_sorted_experts.ptr,
            scratch.group_sorted_weights.ptr, *lists, compact, stream=stream, runtime=active_runtime,
        )
        shared_gate_up(
            scratch.hidden_bf16.ptr, scratch.group_expert_start.ptr, scratch.group_sorted_lanes.ptr, *lists,
            weights["expert_gate"].allocation("raw").tensor.ptr, weights["expert_up"].allocation("raw").tensor.ptr,
            scratch.expert_intermediate.ptr, **launch,
        )
        shared_expert_down(
            scratch.expert_intermediate.ptr, scratch.group_expert_start.ptr, *lists,
            weights["expert_down"].allocation("raw").tensor.ptr, scratch.expert_down.ptr, **launch,
        )
    elif verify_map is not None:
        verify_map(
            scratch.selected.ptr, scratch.routing.ptr, scratch.group_expert_start.ptr,
            scratch.group_sorted_lanes.ptr, scratch.group_sorted_experts.ptr,
            scratch.group_sorted_weights.ptr, scratch.group_tile_expert.ptr,
            scratch.group_wmma_total.ptr, compact, stream=stream, runtime=active_runtime,
        )
    elif grouped_prefill and not loom_routed:
        clear_counters(scratch.group_counts)
        qwen35_moe_group_count(
            scratch.selected.ptr,
            scratch.group_counts.ptr,
            compact,
            experts,
            stream=stream,
            runtime=active_runtime,
        )
        qwen35_moe_group_prefix(
            scratch.group_counts.ptr,
            scratch.group_padded_counts.ptr,
            scratch.group_expert_start.ptr,
            scratch.group_wmma_total.ptr,
            experts,
            1,
            stream=stream,
            runtime=active_runtime,
        )
        clear_counters(scratch.group_scatter_offsets)
        # Routed gate/up reads token rows through the lane map. Other grouped
        # kernels still require the gathered BF16 activation copy.
        if routed_f16:
            qwen35_moe_group_scatter(
                scratch.selected.ptr,
                scratch.routing.ptr,
                scratch.group_expert_start.ptr,
                scratch.group_scatter_offsets.ptr,
                scratch.group_sorted_lanes.ptr,
                scratch.group_sorted_experts.ptr,
                scratch.group_sorted_weights.ptr,
                compact,
                experts,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            qwen35_moe_group_scatter_gather_lowp(
                scratch.hidden_bf16.ptr,
                scratch.selected.ptr,
                scratch.routing.ptr,
                scratch.group_expert_start.ptr,
                scratch.group_scatter_offsets.ptr,
                scratch.group_sorted_lanes.ptr,
                scratch.group_sorted_experts.ptr,
                scratch.group_sorted_weights.ptr,
                scratch.expert_down.ptr,
                compact,
                experts,
                top_k,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
    loom_verify = (
        _try_loom_verify(weights, scratch, rows, hidden, ffn, experts, top_k,
                         verify_gate, active_runtime)
        if routed_f16 and not loom_routed and verify_map is not None else None
    )
    if loom_routed:
        pass  # The fused owner has already published scratch.routed.
    elif shared_experts is not None:
        if verify_combine is None:
            weighted_lanes_sum_out_bf16_f32w(
                scratch.expert_down.ptr, scratch.group_sorted_weights.ptr,
                scratch.group_sorted_lanes.ptr, scratch.group_lane_to_row.ptr,
                scratch.routed.ptr, rows, top_k, hidden, stream=stream, runtime=active_runtime,
            )
    elif grouped_prefill:
        tile_capacity = scratch.group_tile_expert.nbytes // DType.INT64.itemsize
        wmma_total_rows = 0
        # Routed F16 builds its own device-counted maps for both projections.
        # Reading the unused WMMA count here also prevents stream capture.
        if not routed_f16 and not exact_grouped_down and not exact_grouped_q4_gate:
            # The exact Q5_K owner skips the map's -1 padding, like Q8 down.
            static_tiles = _qwen4_exp_q8_static_tile_count(compact, experts) if q5_k_iu8_exact else 0
            if static_tiles > tile_capacity:
                raise RuntimeError("Qwen4Exp grouped MoE tile capacity is invalid")
            qwen35_moe_wmma_tile_map(
                scratch.group_expert_start.ptr,
                scratch.group_wmma_expert_start.ptr,
                scratch.group_tile_expert.ptr,
                scratch.group_wmma_total.ptr,
                experts,
                tile_capacity=static_tiles or tile_capacity,
                stream=stream,
                runtime=active_runtime,
            )
            if static_tiles:
                wmma_total_rows = static_tiles * 16
            else:
                wmma_total_host = np.empty(1, dtype=np.int64)
                if stream:
                    active_runtime.stream_synchronize(stream)
                copy_device_to_host(
                    host_array_ptr(wmma_total_host),
                    scratch.group_wmma_total,
                    DType.INT64.itemsize,
                    runtime=active_runtime,
                )
                wmma_total_rows = int(wmma_total_host[0])
                if wmma_total_rows <= 0 or wmma_total_rows > tile_capacity * 16:
                    raise RuntimeError("Qwen4Exp grouped MoE tile row count is invalid")
        if routed_f16:
            gate_quant = weights["expert_gate"].spec.quant_key
            if loom_verify is not None and loom_verify[1] is not None:
                library, gate_op, _down_op = loom_verify
                gate_op(
                    scratch.hidden_bf16.ptr,
                    scratch.selected.ptr,
                    scratch.group_sorted_lanes.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.expert_intermediate.ptr,
                    rows,
                    library=library,
                    stream=stream,
                )
            else:
                if verify_map is not None or verify_gate:
                    if verify_map is not None and rows <= 4:
                        gate_up_tile_rows = 4
                    else:
                        gate_up_tile_rows = 64 if verify_gate else _routed_f16_gate_up_tile_rows(compact, experts)
                    gate_up_capacity = compact if verify_map is not None else _routed_f16_tile_map(
                        scratch,
                        compact=compact,
                        experts=experts,
                        tile_rows=gate_up_tile_rows,
                        stream=stream,
                        runtime=active_runtime,
                    )
                    resolve(
                        backend=backend,
                        layer="moe_linear",
                        quant=gate_quant,
                        variant=Q5K_VERIFY_GATE_VARIANT if verify_gate else ROUTED_F16_GATE_UP_VARIANT,
                    )(
                        scratch.hidden_bf16.ptr,
                        scratch.group_expert_start.ptr,
                        scratch.group_tile_expert.ptr,
                        scratch.group_wmma_total.ptr,
                        weights["expert_gate"].allocation("raw").tensor.ptr,
                        weights["expert_up"].allocation("raw").tensor.ptr,
                        scratch.expert_intermediate.ptr,
                        hidden,
                        ffn,
                        tile_rows=gate_up_tile_rows,
                        tile_capacity=gate_up_capacity,
                        row_lanes_ptr=scratch.group_sorted_lanes.ptr,
                        top_k=top_k,
                        stream=stream,
                        runtime=active_runtime,
                    )
                else:
                    gate_up_cohorts = (
                        ((0, _ROUTED_F16_ANY_ROWS, IQ_ROUTED_TILE_ROWS),)
                        if gate_quant in IQ_ROUTED_QUANTS
                        else _routed_f16_gate_up_cohorts(compact, experts)
                    )
                    for cohort_min, cohort_max, gate_up_tile_rows in gate_up_cohorts:
                        gate_up_capacity = _routed_f16_tile_map(
                            scratch,
                            compact=compact,
                            experts=experts,
                            tile_rows=gate_up_tile_rows,
                            min_rows=cohort_min,
                            max_rows=cohort_max,
                            stream=stream,
                            runtime=active_runtime,
                        )
                        resolve(
                            backend=backend,
                            layer="moe_linear",
                            quant=gate_quant,
                            variant=ROUTED_F16_GATE_UP_VARIANT,
                        )(
                            scratch.hidden_bf16.ptr,
                            scratch.group_expert_start.ptr,
                            scratch.group_tile_expert.ptr,
                            scratch.group_wmma_total.ptr,
                            weights["expert_gate"].allocation("raw").tensor.ptr,
                            weights["expert_up"].allocation("raw").tensor.ptr,
                            scratch.expert_intermediate.ptr,
                            hidden,
                            ffn,
                            tile_rows=gate_up_tile_rows,
                            tile_capacity=gate_up_capacity,
                            row_lanes_ptr=scratch.group_sorted_lanes.ptr,
                            top_k=top_k,
                            stream=stream,
                            runtime=active_runtime,
                        )
        elif exact_grouped_q4_gate:
            q4_iu8_exact = (
                _qwen4_exp_q4_iu8_exact_enabled(q4_iu8_exact_enabled)
                and rows >= 2
                and hidden % 256 == 0
                and ffn % 128 == 0
                and weights["expert_gate"].spec.quant_key == "gguf_q4_k"
                and weights["expert_up"].spec.quant_key == "gguf_q4_k"
            )
            if q4_iu8_exact:
                # Exact iu8-risk+repair route: GPU tile map with the static
                # upper bound (no device read), risk-collecting iu8-WMMA
                # gate/up, sparse exact repair reproducing the pair2 parent,
                # then the combined-layout SiLU (bit-identical element-wise
                # to the separate-layout SiLU used by the pair2 path).
                tile_capacity = (
                    scratch.group_tile_expert.nbytes // DType.INT64.itemsize
                )
                active = min(compact, experts)
                static_tiles = active + (compact - active) // 16
                if static_tiles > tile_capacity:
                    raise RuntimeError(
                        "Qwen4Exp grouped MoE tile capacity is invalid"
                    )
                qwen35_moe_wmma_tile_map(
                    scratch.group_expert_start.ptr,
                    scratch.group_wmma_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    scratch.group_wmma_total.ptr,
                    experts,
                    tile_capacity=static_tiles,
                    stream=stream,
                    runtime=active_runtime,
                )
                risk_count, risk_indices = scratch.ensure_group_risk_buffers(
                    compact_rows=compact, out_features_total=2 * ffn
                )
                active_runtime.memset_async(
                    risk_count.ptr, 0, DType.INT32.itemsize, stream
                )
                risk_capacity = compact * 2 * ffn
                risk_key = _qwen4_exp_q4k_prefill_key(
                    backend, rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
                    planes=_qwen4_exp_q4_iu8_planes(q4_iu8_planes),
                )
                iu8_risk_gate_up = resolve(
                    backend=risk_key.backend, layer=risk_key.layer, quant=risk_key.quant,
                    variant=risk_key.variant,
                )
                gate_input = scratch.expert_down.ptr
                token_pack = {}
                if risk_key.variant == Q4K_RISK_TOKEN_PACKED_VARIANT:
                    # Combined output uses group_gate_up. The idle expert-up
                    # buffer supplies exactly 8 KiB per source token.
                    gate_input = scratch.hidden_bf16.ptr
                    token_pack = {
                        "workspace_ptr": scratch.expert_up.ptr,
                        "sorted_lanes_ptr": scratch.group_sorted_lanes.ptr,
                    }
                repair_key = _qwen4_exp_q4k_repair_key(
                    backend, compact=compact, hidden=hidden, ffn=ffn, experts=experts,
                )
                sparse_exact_repair = resolve(
                    backend=repair_key.backend, layer=repair_key.layer, quant=repair_key.quant,
                    variant=repair_key.variant,
                )
                iu8_risk_gate_up(
                    gate_input,
                    scratch.group_expert_start.ptr,
                    scratch.group_wmma_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.group_gate_up.ptr,
                    risk_count.ptr,
                    risk_indices.ptr,
                    risk_capacity,
                    _qwen4_exp_q4_iu8_risk_multiplier(q4_iu8_risk_mult),
                    compact,
                    hidden,
                    ffn,
                    ffn,
                    experts,
                    static_tiles * 16,
                    stream=stream,
                    runtime=active_runtime,
                    **token_pack,
                )
                sparse_exact_repair(
                    scratch.expert_down.ptr,
                    scratch.group_expert_start.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.group_gate_up.ptr,
                    risk_count.ptr,
                    risk_indices.ptr,
                    risk_capacity,
                    compact,
                    hidden,
                    ffn,
                    ffn,
                    experts,
                    stream=stream,
                    runtime=active_runtime,
                )
                _observe_qwen4_exp_risk_queue(
                    runtime=active_runtime,
                    stream=stream,
                    risk_count=risk_count,
                    route="q4_iu8_exact",
                    role="expert_gate_up",
                    layer=weights["expert_gate"].spec.slot_path,
                    rows=rows,
                    compact_rows=compact,
                    out_features_total=2 * ffn,
                    experts=experts,
                    risk_capacity=risk_capacity,
                )
                silu_mul_dual_out_bf16(
                    scratch.group_gate_up.ptr,
                    scratch.expert_intermediate.ptr,
                    rows=compact,
                    features=ffn,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                grouped_q4_key = _qwen4_exp_q4_gate_up_key(
                    expert_grid_policy=expert_grid_policy,
                    backend=backend,
                    quant=weights["expert_gate"].spec.quant_key,
                    rows=rows, in_features=hidden,
                    q4_out4=q4_out4,
                    q4_pair_prefill=q4_pair_prefill,
                    q4_bundle_prefill=q4_bundle_prefill,
                )
                grouped_q4_gate = resolve(
                    backend=grouped_q4_key.backend, layer=grouped_q4_key.layer,
                    quant=grouped_q4_key.quant, variant=grouped_q4_key.variant)
                grouped_q4_gate(
                    scratch.expert_down.ptr,
                    scratch.group_expert_start.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.expert_gate.ptr,
                    scratch.expert_up.ptr,
                    compact,
                    experts,
                    hidden,
                    ffn,
                    stream=stream,
                    runtime=active_runtime,
                )
                silu_mul_separate_out_bf16(
                    scratch.expert_gate.ptr,
                    scratch.expert_up.ptr,
                    scratch.expert_intermediate.ptr,
                    compact,
                    ffn,
                    stream=stream,
                    runtime=active_runtime,
                )
        elif exact_grouped_down:
            selected_projection(
                "expert_gate", scratch.hidden_bf16.ptr, scratch.expert_gate.ptr,
                rows, compact, hidden, ffn,
            )
            selected_projection(
                "expert_up", scratch.hidden_bf16.ptr, scratch.expert_up.ptr,
                rows, compact, hidden, ffn,
            )
            silu_mul_separate_out_bf16(
                scratch.expert_gate.ptr,
                scratch.expert_up.ptr,
                scratch.expert_intermediate.ptr,
                compact,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
            qwen4_exp_gather_bf16_lanes(
                scratch.expert_intermediate.ptr,
                scratch.group_sorted_lanes.ptr,
                scratch.expert_gate.ptr,
                compact,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        elif weights["expert_gate"].spec.quant_key == "gguf_q4_k":
            q4_iu8 = (
                _qwen4_exp_q4_iu8_prefill_enabled(q4_iu8_prefill_enabled)
                and rows >= 2
                and hidden % 256 == 0
                and ffn % 128 == 0
                and _qwen4_exp_q4_iu8_layer_allowed(weights, q4_iu8_layers)
            )
            if q4_iu8:
                gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out(
                    scratch.expert_down.ptr,
                    scratch.group_expert_start.ptr,
                    scratch.group_wmma_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.group_gate_up.ptr,
                    compact,
                    hidden,
                    ffn,
                    ffn,
                    experts,
                    wmma_total_rows,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                compact_tile_m, compact_tile_n = _qwen4_exp_q4_compact_tiles(
                    rows=rows, tile_m=q4_tile_m, tile_n=q4_tile_n
                )
                gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out(
                    scratch.expert_down.ptr,
                    scratch.group_expert_start.ptr,
                    scratch.group_wmma_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    weights["expert_gate"].allocation("raw").tensor.ptr,
                    weights["expert_up"].allocation("raw").tensor.ptr,
                    scratch.group_gate_up.ptr,
                    compact,
                    hidden,
                    ffn,
                    ffn,
                    experts,
                    wmma_total_rows,
                    tile_m=compact_tile_m,
                    tile_n=compact_tile_n,
                    stream=stream,
                    runtime=active_runtime,
                )
            silu_mul_dual_out_bf16(
                scratch.group_gate_up.ptr,
                scratch.expert_intermediate.ptr,
                rows=compact,
                features=ffn,
                stream=stream,
                runtime=active_runtime,
            )
        elif grouped_iq_gate_up_key is not None:
            resolve(
                backend=grouped_iq_gate_up_key.backend,
                layer=grouped_iq_gate_up_key.layer,
                quant=grouped_iq_gate_up_key.quant,
                variant=grouped_iq_gate_up_key.variant,
            )(
                scratch.expert_down.ptr,
                scratch.group_expert_start.ptr,
                weights["expert_gate"].allocation("raw").tensor.ptr,
                weights["expert_up"].allocation("raw").tensor.ptr,
                scratch.group_gate_up.ptr,
                compact_rows=compact,
                in_features=hidden,
                out_features=ffn,
                num_experts=experts,
                stream=stream,
                runtime=active_runtime,
            )
            silu_mul_dual_out_bf16(
                scratch.group_gate_up.ptr,
                scratch.expert_intermediate.ptr,
                rows=compact,
                features=ffn,
                stream=stream,
                runtime=active_runtime,
            )
        elif q5_k_iu8_exact:
            # #15 Q5_K KL-shaving variant: exact iu8-risk+repair gate/up for
            # the Q5_K layer(s), mirroring the Q4_K production route. The
            # 3-plane activation quantization, Kahan-bounded risk collection
            # and sparse repair reproduce the strict row4 parent bit-exactly
            # (128-thread strided k ownership + shuffle/wave tree), so the
            # published gate/up arithmetic is unchanged; only the kernel
            # executes through the iu8-WMMA datapath. The lazy registration
            # is idempotent and keeps the route resolvable on every path
            # (the gfx1151 alias pass may run before any harness-side
            # registration).
            from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
                register_gguf_q5_k_q8_1_selected_prefill_kernels as _register_q5k_iu8,
            )
            try:
                _register_q5k_iu8(replace=False)
            except Exception:
                pass  # already registered by the import-time or probe path
            risk_count, risk_indices = scratch.ensure_group_risk_buffers(
                compact_rows=compact, out_features_total=2 * ffn
            )
            from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
                Q5K_RISK_TOKEN_PACKED_VARIANT,
            )
            clear_counters(risk_count)
            risk_capacity = compact * 2 * ffn
            risk_key = _qwen4_exp_q5k_prefill_key(
                backend, rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
            )
            i8_risk_gate_up = resolve(
                backend=risk_key.backend, layer=risk_key.layer, quant=risk_key.quant,
                variant=risk_key.variant,
            )
            gate_input = scratch.expert_down.ptr
            token_pack = {}
            if risk_key.variant == Q5K_RISK_TOKEN_PACKED_VARIANT:
                # Combined gate/up publishes to group_gate_up; expert_up is
                # idle here and provides exactly 8 KiB per source token.
                gate_input = scratch.hidden_bf16.ptr
                token_pack = {
                    "workspace_ptr": scratch.expert_up.ptr,
                    "sorted_lanes_ptr": scratch.group_sorted_lanes.ptr,
                }
            repair_key = _qwen4_exp_q5k_repair_key(
                backend, compact=compact, hidden=hidden, ffn=ffn, experts=experts,
            )
            sparse_repair = resolve(
                backend=repair_key.backend, layer=repair_key.layer, quant=repair_key.quant,
                variant=repair_key.variant,
            )
            i8_risk_gate_up(
                gate_input,
                scratch.group_expert_start.ptr,
                scratch.group_wmma_expert_start.ptr,
                scratch.group_tile_expert.ptr,
                weights["expert_gate"].allocation("raw").tensor.ptr,
                weights["expert_up"].allocation("raw").tensor.ptr,
                scratch.group_gate_up.ptr,
                risk_count.ptr,
                risk_indices.ptr,
                risk_capacity,
                _qwen4_exp_q5_k_iu8_risk_multiplier(q5k_iu8_risk_mult),
                compact,
                hidden,
                ffn,
                ffn,
                experts,
                wmma_total_rows,
                stream=stream,
                runtime=active_runtime,
                **token_pack,
            )
            sparse_repair(
                scratch.expert_down.ptr,
                scratch.group_expert_start.ptr,
                weights["expert_gate"].allocation("raw").tensor.ptr,
                weights["expert_up"].allocation("raw").tensor.ptr,
                scratch.group_gate_up.ptr,
                risk_count.ptr,
                risk_indices.ptr,
                risk_capacity,
                compact,
                hidden,
                ffn,
                ffn,
                experts,
                stream=stream,
                runtime=active_runtime,
            )
            silu_mul_dual_out_bf16(
                scratch.group_gate_up.ptr,
                scratch.expert_intermediate.ptr,
                rows=compact,
                features=ffn,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            for slot, output in (
                ("expert_gate", scratch.expert_gate),
                ("expert_up", scratch.expert_up),
            ):
                gguf_q5_k_selected_wmma_prefill_compact_bf16_bf16_out(
                    scratch.expert_down.ptr,
                    scratch.group_expert_start.ptr,
                    scratch.group_wmma_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    weights[slot].allocation("raw").tensor.ptr,
                    output.ptr,
                    compact,
                    hidden,
                    ffn,
                    experts,
                    wmma_total_rows,
                    stream=stream,
                    runtime=active_runtime,
                )
            silu_mul_separate_out_bf16(
                scratch.expert_gate.ptr,
                scratch.expert_up.ptr,
                scratch.expert_intermediate.ptr,
                compact,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        if loom_verify is not None and loom_verify[2] is not None:
            library, _gate_op, down_op = loom_verify
            down_op(
                scratch.expert_intermediate.ptr,
                scratch.selected.ptr,
                scratch.group_sorted_lanes.ptr,
                weights["expert_down"].allocation("raw").tensor.ptr,
                scratch.expert_down.ptr,
                rows,
                library=library,
                stream=stream,
            )
        elif routed_f16 and not verify_gate:
            down_work_queue = bool(
                routed_f16_work_queue and verify_map is None
                and is_registered(KernelKey(backend, "moe_linear", down_quant,
                                            ROUTED_F16_LINEAR_WORK_QUEUE_VARIANT)))
            if down_quant in IQ_ROUTED_QUANTS:
                down_cohorts = ((0, _ROUTED_F16_ANY_ROWS, IQ_ROUTED_TILE_ROWS),)
            elif verify_map is not None:
                down_cohorts = (
                    (
                        0,
                        _ROUTED_F16_ANY_ROWS,
                        min(down_tile_max, _routed_f16_down_tile_rows(compact, experts)),
                    ),
                )
            else:
                down_cohorts = _routed_f16_down_cohorts(compact, experts, down_tile_max)
            for cohort_min, cohort_max, down_tile_rows in down_cohorts:
                down_capacity = compact if verify_map is not None else _routed_f16_tile_map(
                    scratch,
                    compact=compact,
                    experts=experts,
                    tile_rows=down_tile_rows,
                    min_rows=cohort_min,
                    max_rows=cohort_max,
                    stream=stream,
                    runtime=active_runtime,
                    ordered=down_work_queue,
                )
                resolve(
                    backend=backend,
                    layer="moe_linear",
                    quant=weights["expert_down"].spec.quant_key,
                    variant=(
                        ROUTED_F16_LINEAR_WORK_QUEUE_VARIANT
                        if down_work_queue
                        else ROUTED_F16_LINEAR_VARIANT
                    ),
                )(
                    scratch.expert_intermediate.ptr,
                    scratch.group_expert_start.ptr,
                    scratch.group_tile_expert.ptr,
                    scratch.group_wmma_total.ptr,
                    weights["expert_down"].allocation("raw").tensor.ptr,
                    scratch.expert_down.ptr,
                    ffn,
                    hidden,
                    tile_rows=down_tile_rows,
                    tile_capacity=down_capacity,
                    stream=stream,
                    runtime=active_runtime,
                )
        elif weights["expert_down"].spec.quant_key == "gguf_q5_1":
            q5_wmma = _qwen4_exp_q51_wmma_down_enabled(
                production_grouped_moe, q51_wmma_down
            )
            if exact_grouped_down:
                # PF-3 production: fused single-loop logical256 Q5_1 down
                # prefill, bit-exact vs the strict owner. Production selects
                # M1 after the one-process/one-residency canonical gate;
                # strict selects the preceding expertgrid64 owner.
                q51_iu8_exact = (
                    _qwen4_exp_q51_iu8_exact_enabled(q51_iu8_exact_enabled)
                    and rows >= 2
                    and ffn % 128 == 0
                )
                if q51_iu8_exact:
                    # Default-off exact iu8-risk+repair Q5_1 down route:
                    # weight-exact iu8-WMMA with the Kahan risk criterion,
                    # then the sparse exact repair reproducing the pair2
                    # row-publish arithmetic.
                    tile_capacity = (
                        scratch.group_tile_expert.nbytes // DType.INT64.itemsize
                    )
                    active = min(compact, experts)
                    static_tiles = active + (compact - active) // 16
                    if static_tiles > tile_capacity:
                        raise RuntimeError(
                            "Qwen4Exp grouped MoE tile capacity is invalid"
                        )
                    qwen35_moe_wmma_tile_map(
                        scratch.group_expert_start.ptr,
                        scratch.group_wmma_expert_start.ptr,
                        scratch.group_tile_expert.ptr,
                        scratch.group_wmma_total.ptr,
                        experts,
                        tile_capacity=static_tiles,
                        stream=stream,
                        runtime=active_runtime,
                    )
                    risk_count, risk_indices = scratch.ensure_group_risk_buffers(
                        compact_rows=compact, out_features_total=hidden
                    )
                    active_runtime.memset_async(
                        risk_count.ptr, 0, DType.INT32.itemsize, stream
                    )
                    risk_capacity = compact * hidden
                    down_input_ptr = (
                        scratch.expert_intermediate.ptr
                        if exact_grouped_q4_gate
                        else scratch.expert_gate.ptr
                    )
                    q51_iu8_risk_down = resolve(
                        backend=backend, layer="moe_linear",
                        quant="gguf_q5_1",
                        variant="selected_wmma_iu8_risk_prefill_bf16_bf16_out",
                    )
                    q51_sparse_repair = resolve(
                        backend=backend, layer="moe_linear",
                        quant="gguf_q5_1",
                        variant="selected_sparse_exact_repair_row_publish_bf16",
                    )
                    q51_iu8_risk_down(
                        down_input_ptr,
                        scratch.group_expert_start.ptr,
                        scratch.group_wmma_expert_start.ptr,
                        scratch.group_tile_expert.ptr,
                        weights["expert_down"].allocation("raw").tensor.ptr,
                        scratch.expert_down.ptr,
                        risk_count.ptr,
                        risk_indices.ptr,
                        risk_capacity,
                        _qwen4_exp_q51_iu8_risk_multiplier(q51_iu8_risk_mult),
                        compact,
                        ffn,
                        hidden,
                        experts,
                        static_tiles * 16,
                        stream=stream,
                        runtime=active_runtime,
                    )
                    q51_sparse_repair(
                        down_input_ptr,
                        scratch.group_expert_start.ptr,
                        weights["expert_down"].allocation("raw").tensor.ptr,
                        scratch.expert_down.ptr,
                        risk_count.ptr,
                        risk_indices.ptr,
                        risk_capacity,
                        compact,
                        ffn,
                        hidden,
                        experts,
                        stream=stream,
                        runtime=active_runtime,
                    )
                else:
                    grouped_q5_key = _qwen4_exp_q51_down_key(
                        expert_grid_policy=expert_grid_policy,
                        backend=backend,
                        quant=weights["expert_down"].spec.quant_key,
                        rows=rows, in_features=ffn,
                        q51_down_m1=q51_down_m1,
                        q51_out8=q51_out8,
                        q51_pair_prefill=q51_pair_prefill,
                        q51_fold128_prefill=q51_fold128_prefill,
                        q51_fold_pair_prefill=q51_fold_pair_prefill,
                        q51_register_cache=q51_register_cache,
                        q51_row_publish=q51_row_publish,
                    )
                    grouped_q5_down = resolve(
                        backend=grouped_q5_key.backend, layer=grouped_q5_key.layer,
                        quant=grouped_q5_key.quant, variant=grouped_q5_key.variant)
                    grouped_q5_down(
                        (
                            scratch.expert_intermediate.ptr
                            if exact_grouped_q4_gate
                            else scratch.expert_gate.ptr
                        ),
                        scratch.group_expert_start.ptr,
                        weights["expert_down"].allocation("raw").tensor.ptr,
                        scratch.expert_down.ptr,
                        compact,
                        experts,
                        ffn,
                        hidden,
                        stream=stream,
                        runtime=active_runtime,
                    )
            elif q5_wmma:
                # The F16 Q5_1 down owner needs a current 16-row WMMA tile map
                # and its host row count. Only the non-exact gate/up paths build
                # that map, so the down-only configuration (production exact
                # gate/up) would otherwise pass a stale zero; rebuild it here.
                _run_qwen4_exp_q51_wmma_down(
                    input_ptr=scratch.expert_intermediate.ptr,
                    expert_start_ptr=scratch.group_expert_start.ptr,
                    wmma_expert_start_ptr=scratch.group_wmma_expert_start.ptr,
                    tile_expert_ptr=scratch.group_tile_expert.ptr,
                    weights_ptr=weights["expert_down"].allocation("raw").tensor.ptr,
                    output_ptr=scratch.expert_down.ptr,
                    wmma_total_buffer=scratch.group_wmma_total,
                    compact_rows=compact,
                    num_experts=experts,
                    in_features=ffn,
                    out_features=hidden,
                    tile_capacity=tile_capacity,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                qwen4_exp_q5_1_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out(
                    scratch.expert_intermediate.ptr,
                    scratch.group_expert_start.ptr,
                    weights["expert_down"].allocation("raw").tensor.ptr,
                    scratch.expert_down.ptr,
                    compact,
                    experts,
                    ffn,
                    hidden,
                    stream=stream,
                    runtime=active_runtime,
                )
        elif weights["expert_down"].spec.quant_key == "gguf_q8_0":
            # PF-1 fork (b) T0 candidate: grouped selected down, one
            # block per (expert, out_col) pair serving every lane of the pair so
            # the expert's weight row is read once. Per-output arithmetic is
            # identical to the strict per-expert selected gemv (bit-exact,
            # RED-pinned in tests/test_gpu_qwen4exp_pf1_forkb_selected_down.py);
            # kernel-level paired A/B at the p4096 compact shape measured
            # 32.42 vs 47.42 ms median (-31.6%). The incumbent strict selected
            # gemv and the legacy P1 grouped/WMMA owners stay available below.
            # Production selects the grouped owner after the exact
            # one-process/one-residency canonical gate; strict keeps the
            # per-expert selected gemv.
            if _resolve_q8_selected_down(q8_selected_down_enabled):
                # #19 R9 candidate: the Q5_1-style grouped WMMA down for the
                # Q8_0 expert-down layers (2, 4, 30, 46, 47). Same f16-WMMA
                # dequant arithmetic class as the promoted Q5_1 down route
                # (NOT bit-exact vs the row4 grouped parent); qualified by
                # the production numerical envelope. Resolved through the
                # registry so counted wrappers (state gate) can intercept
                # the route. The shared ``group_wmma_total`` buffer is also
                # written by ``qwen35_moe_group_prefix`` (the compact padded
                # row total) and only overwritten with a 16-row tile map by
                # the exact Q4/Q5 gate/up owners. A strict Q4 gate/up leaves
                # the prefix total there, so the Q8_0 owner must rebuild the
                # current map rather than read the shared buffer. The helper
                # rebuilds and validates the map for this invocation; a
                # missing/invalid map raises instead of silently falling back
                # to a different registered owner.
                tile_capacity = (
                    scratch.group_tile_expert.nbytes // DType.INT64.itemsize
                )
                q8_variant = _qwen4_exp_q8_down_variant(q8_down_variant)
                q8_wmma_down = resolve(
                    backend=backend,
                    layer="linear",
                    quant=weights["expert_down"].spec.quant_key,
                    variant=q8_variant,
                )
                q8_kwargs = {}
                if _qwen4_exp_q8_down_guarded(q8_variant):
                    count, indices = scratch.ensure_group_risk_buffers(
                        compact_rows=compact, out_features_total=hidden)
                    q8_kwargs = dict(risk_count_ptr=count.ptr, risk_indices_ptr=indices.ptr,
                                     risk_capacity=compact * hidden)
                _run_qwen4_exp_q8_wmma_down(
                    input_ptr=scratch.expert_intermediate.ptr,
                    expert_start_ptr=scratch.group_expert_start.ptr,
                    wmma_expert_start_ptr=scratch.group_wmma_expert_start.ptr,
                    tile_expert_ptr=scratch.group_tile_expert.ptr,
                    weights_ptr=weights["expert_down"].allocation("raw").tensor.ptr,
                    output_ptr=scratch.expert_down.ptr,
                    wmma_total_buffer=scratch.group_wmma_total,
                    compact_rows=compact,
                    num_experts=experts,
                    in_features=ffn,
                    out_features=hidden,
                    tile_capacity=tile_capacity,
                    stream=stream,
                    runtime=active_runtime,
                    owner=q8_wmma_down,
                    risk_kwargs=q8_kwargs,
                )
            elif forkb_grouped_down:
                # x (expert_intermediate) and out (expert_down) are already in
                # sorted-lane order here, so the kernel serves row = sorted
                # position directly (lane_to_row=nullptr).
                grouped_key = _qwen4_exp_q8_down_row4_key(
                    KernelKey(backend, "linear", weights["expert_down"].spec.quant_key,
                              "selected_grouped_gemv_bf16_bf16_out"), rows=rows,
                    published=q8_down_row4_prefill)
                grouped_key = _qwen4_exp_q8_down_bundle_key(
                    grouped_key, rows=rows, published=q8_down_bundle_prefill)
                grouped_key = _qwen4_exp_q8_down_register_key(
                    grouped_key, rows=rows, in_features=ffn,
                    published=q8_down_register)
                grouped_q8_down = resolve(
                    backend=grouped_key.backend, layer=grouped_key.layer,
                    quant=grouped_key.quant, variant=grouped_key.variant)
                grouped_q8_down(
                    scratch.expert_intermediate.ptr,
                    scratch.group_expert_start.ptr,
                    None,
                    weights["expert_down"].allocation("raw").tensor.ptr,
                    scratch.expert_down.ptr,
                    compact,
                    compact,
                    experts,
                    ffn,
                    hidden,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                # Strict fallback: every shipped Q8_0 down owner is off, so the
                # incumbent strict per-expert selected gemv computes the Q8_0
                # down layers (layer 2, 4, 30, 46, 47). The two legacy grouped
                # opt-ins that used to sit above this arm are retired; the
                # grouped kernel stays registered for the Gemma4 expert route
                # and the direct harnesses.
                selected_projection(
                    "expert_down",
                    scratch.expert_intermediate.ptr,
                    scratch.expert_down.ptr,
                    compact,
                    compact,
                    ffn,
                    hidden,
                    selected_ptr=scratch.group_sorted_experts.ptr,
                )
        elif (grouped_down_key := _qwen4_exp_k_grouped_down_key(
            backend=backend, quant=down_quant, rows=rows, in_features=ffn,
            out_features=hidden, experts=experts, map_ready=True, published=q5k_row4_prefill,
            sorted_top_k=top_k,
        )) is not None:
            resolve(
                backend=grouped_down_key.backend, layer=grouped_down_key.layer,
                quant=grouped_down_key.quant, variant=grouped_down_key.variant,
            )(
                scratch.expert_intermediate.ptr, scratch.group_expert_start.ptr,
                None, weights["expert_down"].allocation("raw").tensor.ptr,
                scratch.expert_down.ptr, compact, compact, experts, ffn, hidden,
                stream=stream, runtime=active_runtime,
            )
        else:
            selected_projection(
                "expert_down",
                scratch.expert_intermediate.ptr,
                scratch.expert_down.ptr,
                compact,
                compact,
                ffn,
                hidden,
                selected_ptr=scratch.group_sorted_experts.ptr,
            )
        if verify_combine is None:
            weighted_lanes_sum_out_bf16_f32w(
                scratch.expert_down.ptr, scratch.group_sorted_weights.ptr,
                scratch.group_sorted_lanes.ptr, scratch.group_lane_to_row.ptr,
                scratch.routed.ptr, rows, top_k, hidden,
                stream=stream, runtime=active_runtime,
            )
    else:
        gate_weight = weights["expert_gate"]
        up_weight = weights["expert_up"]
        dual_key = KernelKey(
            backend,
            "linear",
            gate_weight.spec.quant_key,
            "selected_dual_gemv_bf16_bf16_out",
        )
        fused_key = _qwen4_exp_fused_gate_decode_key(
            backend=backend, gate_quant=gate_weight.spec.quant_key,
            up_quant=up_weight.spec.quant_key, rows=rows, selected_rows=compact,
            in_features=hidden, out_features=ffn, experts=experts,
            published=selected_down_decode_pack8,
        )
        dp4a_key = _qwen4_exp_q4_dp4a_decode_key(
            backend, gate_weight.spec.quant_key)
        gate_parts = gate_weight.spec.slot_path.split(".")
        gate_layer = (
            int(gate_parts[1])
            if len(gate_parts) >= 3 and gate_parts[0] == "layers"
            else -1
        )
        q4_dp4a_enabled, q4_dp4a_layers = _resolve_q4_dp4a_decode(
            q4_dp4a_decode_enabled, q4_dp4a_decode_layers
        )
        use_dp4a = _qwen4_exp_q4_dp4a_decode_scope(
            rows=rows,
            gate_quant=gate_weight.spec.quant_key,
            up_quant=up_weight.spec.quant_key,
            gate_layer=gate_layer,
            enabled=q4_dp4a_enabled,
            layers=q4_dp4a_layers,
        ) and is_registered(dp4a_key)
        fused_silu = fused_key is not None
        mapped_gate_up_ready = False
        if use_dp4a:
            gguf_q4_k_quantize_bf16_q8_1(
                scratch.hidden_bf16.ptr,
                scratch.group_gate_up.ptr,
                rows,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
            # The warp-per-expert DP4A owner (one block per output column,
            # one wave per selected expert, no barriers) when the profile
            # selects it and the row count fits; same per-group integer
            # arithmetic as the logical128/t64 owner, a different reduction
            # order. History of the earlier rejection is in the worklog.
            dp4a_key = _qwen4_exp_moe_decode_warp_key(
                dp4a_key, compact, moe_decode_warp, "GATE_UP")
            resolve(
                backend=dp4a_key.backend,
                layer=dp4a_key.layer,
                quant=dp4a_key.quant,
                variant=dp4a_key.variant,
            )(
                scratch.group_gate_up.ptr,
                scratch.selected.ptr,
                gate_weight.allocation("raw").tensor.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.expert_intermediate.ptr,
                rows,
                compact,
                experts,
                hidden,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        elif fused_key is not None:
            resolve(
                backend=fused_key.backend,
                layer=fused_key.layer,
                quant=fused_key.quant,
                variant=fused_key.variant,
            )(
                scratch.hidden_bf16.ptr,
                scratch.selected.ptr,
                gate_weight.allocation("raw").tensor.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.expert_intermediate.ptr,
                rows,
                compact,
                experts,
                hidden,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        elif (
            rows == 1
            and gate_weight.spec.quant_key == up_weight.spec.quant_key
            and is_registered(dual_key)
        ):
            resolve(
                backend=dual_key.backend,
                layer=dual_key.layer,
                quant=dual_key.quant,
                variant=dual_key.variant,
            )(
                scratch.hidden_bf16.ptr,
                scratch.selected.ptr,
                gate_weight.allocation("raw").tensor.ptr,
                up_weight.allocation("raw").tensor.ptr,
                scratch.expert_gate.ptr,
                scratch.expert_up.ptr,
                rows,
                compact,
                experts,
                hidden,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            row4 = qwen4_exp_grouped_row4_prefill_selected(
                weights, rows=rows, backend=backend, published=q5k_row4_prefill)
            if row4:
                # Map only: projections publish original token-major lanes,
                # leaving SiLU/down/ordered combine ownership unchanged.
                active_runtime.memset_async(
                    scratch.group_counts.ptr, 0, scratch.group_counts.nbytes, stream)
                qwen35_moe_group_count(
                    scratch.selected.ptr, scratch.group_counts.ptr, compact,
                    experts, stream=stream, runtime=active_runtime)
                qwen35_moe_group_prefix(
                    scratch.group_counts.ptr, scratch.group_padded_counts.ptr,
                    scratch.group_expert_start.ptr, scratch.group_wmma_total.ptr,
                    experts, 1, stream=stream, runtime=active_runtime)
                active_runtime.memset_async(
                    scratch.group_scatter_offsets.ptr, 0,
                    scratch.group_scatter_offsets.nbytes, stream)
                qwen35_moe_group_scatter(
                    scratch.selected.ptr, scratch.routing.ptr,
                    scratch.group_expert_start.ptr, scratch.group_scatter_offsets.ptr,
                    scratch.group_sorted_lanes.ptr, scratch.group_sorted_experts.ptr,
                    scratch.group_sorted_weights.ptr, compact, experts,
                    stream=stream, runtime=active_runtime)
                mapped_gate_up_ready = True
                for name, output in (
                    ("expert_gate", scratch.expert_gate),
                    ("expert_up", scratch.expert_up),
                ):
                    weight = weights[name]
                    resolve(
                        backend=backend, layer="linear", quant=weight.spec.quant_key,
                        variant="selected_grouped_row4_gemv_bf16_bf16_out",
                    )(
                        scratch.hidden_bf16.ptr, scratch.group_expert_start.ptr,
                        scratch.group_sorted_lanes.ptr, weight.allocation("raw").tensor.ptr,
                        output.ptr, rows, compact, experts, hidden, ffn,
                        stream=stream, runtime=active_runtime,
                    )
            else:
                for slot, output in (("expert_gate", scratch.expert_gate),
                                     ("expert_up", scratch.expert_up)):
                    selected_projection(
                        slot, scratch.hidden_bf16.ptr, output.ptr, rows, compact, hidden, ffn,
                        variant=_qwen4_exp_selected_gate_decode_variant(
                            backend=backend, quant=weights[slot].spec.quant_key,
                            rows=rows, selected_rows=compact, in_features=hidden,
                            out_features=ffn, experts=experts,
                        ),
                    )
        if not fused_silu and not use_dp4a:
            silu_mul_separate_out_bf16(
                scratch.expert_gate.ptr,
                scratch.expert_up.ptr,
                scratch.expert_intermediate.ptr,
                compact,
                ffn,
                stream=stream,
                runtime=active_runtime,
            )
        down_weight = weights["expert_down"]
        fused_down_key = KernelKey(
            backend,
            "linear",
            down_weight.spec.quant_key,
            "selected_weighted_sum_logical256_t64_bf16_bf16_out",
        )
        fused_down = bool(rows == 1 and is_registered(fused_down_key))
        if fused_down:
            # Vectorized half-block loads, one wave per selected expert; the
            # intra-dot reduction order differs from the logical256/t64 owner.
            fused_down_key = _qwen4_exp_moe_decode_warp_key(
                fused_down_key, compact, moe_decode_warp, "DOWN")
        if fused_down:
            resolve(
                backend=fused_down_key.backend,
                layer=fused_down_key.layer,
                quant=fused_down_key.quant,
                variant=fused_down_key.variant,
            )(
                scratch.expert_intermediate.ptr,
                scratch.selected.ptr,
                down_weight.allocation("raw").tensor.ptr,
                scratch.routing.ptr,
                scratch.routed.ptr,
                compact,
                experts,
                ffn,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
        else:
            mapped_key = _qwen4_exp_k_grouped_down_key(
                backend=backend, quant=down_weight.spec.quant_key, rows=rows,
                in_features=ffn, out_features=hidden, experts=experts,
                map_ready=mapped_gate_up_ready, published=q5k_row4_prefill,
            ) or _qwen4_exp_mapped_down_key(
                backend=backend,quant=down_weight.spec.quant_key,rows=rows,
                map_ready=mapped_gate_up_ready,published=q8_mapped_down)
            if mapped_key is not None:
                mapped_key = _qwen4_exp_q8_down_register_key(
                    mapped_key, rows=rows, in_features=ffn,
                    published=q8_down_register)
                resolve(backend=mapped_key.backend,layer=mapped_key.layer,
                        quant=mapped_key.quant,variant=mapped_key.variant)(
                    scratch.expert_intermediate.ptr,scratch.group_expert_start.ptr,
                    scratch.group_sorted_lanes.ptr,down_weight.allocation("raw").tensor.ptr,
                    scratch.expert_down.ptr,compact,compact,experts,ffn,hidden,
                    stream=stream,runtime=active_runtime)
            else:
                selected_projection(
                    "expert_down", scratch.expert_intermediate.ptr,
                    scratch.expert_down.ptr, compact, compact, ffn, hidden,
                    variant=_qwen4_exp_selected_down_decode_variant(
                        backend=backend, quant=down_weight.spec.quant_key, rows=rows,
                        selected_rows=compact, in_features=ffn, out_features=hidden,
                        experts=experts, published=selected_down_decode_pack8,
                    ),
                )
            if rows == 1:
                weighted_sum_out_bf16_f32w(
                    scratch.expert_down.ptr,
                    scratch.routing.ptr,
                    scratch.routed.ptr,
                    compact,
                    hidden,
                    stream=stream,
                    runtime=active_runtime,
                )
            else:
                weighted_sum_batch_out_bf16_f32w(
                    scratch.expert_down.ptr,
                    scratch.routing.ptr,
                    scratch.routed.ptr,
                    rows,
                    top_k,
                    hidden,
                    stream=stream,
                    runtime=active_runtime,
                )
    gate, up = weights["shared_gate"], weights["shared_up"]
    if shared_gate_early:
        pass
    elif shared_gate_pair is not None:
        launch_shared_gate()
    else:
        _launch_qwen4_exp_dense_pair(
            gate, up, mixed_ptr, scratch.shared_gate.ptr, scratch.shared_up.ptr,
            rows, hidden, ffn, ffn, stream=stream, runtime=active_runtime,
        )
        qwen4_exp_silu_mul_f32(
            scratch.shared_gate.ptr, scratch.shared_up.ptr, scratch.shared_intermediate.ptr,
            rows * ffn, stream=stream, runtime=active_runtime,
        )
    shared_down = weights["shared_down"]
    fused_shared_combine = None
    if (verify_combine is not None and 2 <= rows <= 8
            and (hidden, ffn) == (2048, 512)
            and shared_down.spec.quant_key == 'gguf_q8_0'
            and shared_down.spec.layout == LAYOUT_RAW_GGUF
            and shared_down.spec.source.shape == (hidden, ffn)
            and shared_down.backend == gate.backend):
        key = KernelKey(
            shared_down.backend, 'shared_down+combine',
            shared_down.spec.quant_key, SHARED_DOWN_COMBINE_VARIANT,
        )
        if is_registered(key):
            fused_shared_combine = resolve(
                backend=key.backend, layer=key.layer, quant=key.quant,
                variant=key.variant,
            )
    if not fuse_scalar:
        launch_gguf_linear(
            scalar, mixed_ptr, scratch.shared_gate_logits.ptr, rows, hidden, 1,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=active_runtime,
        )
    if fused_shared_combine is not None:
        fused_shared_combine(
            scratch.shared_intermediate.ptr,
            shared_down.allocation("raw").tensor.ptr,
            scratch.expert_down.ptr, scratch.group_sorted_weights.ptr,
            scratch.group_sorted_lanes.ptr, scratch.shared_gate_logits.ptr,
            scratch.output.ptr, rows, stream=stream, runtime=active_runtime,
        )
    else:
        if not shared_down_early:
            launch_shared_down()
        # Both paths round the routed sum and shared output to BF16 before adding.
        if verify_combine is not None:
            verify_combine(
                scratch.expert_down.ptr, scratch.group_sorted_weights.ptr,
                scratch.group_sorted_lanes.ptr, scratch.shared_down.ptr,
                scratch.shared_gate_logits.ptr, scratch.output.ptr, rows, hidden,
                stream=stream, runtime=active_runtime,
            )
        elif loom_routed and sum_later:
            return Qwen4ExpMoEDeviceResult(
                scratch.output, scratch.selected, scratch.routing,
                experts=qwen4_exp_prompt_mixer.ExpertSum(
                    scratch.expert_down.ptr, scratch.routing.ptr, scratch.shared_down.ptr,
                    scratch.shared_gate_logits.ptr, top_k, hidden))
        else:
            shared_gate_combine_f32_shared_out_bf16(
                scratch.routed.ptr, scratch.shared_down.ptr,
                scratch.shared_gate_logits.ptr, scratch.output.ptr, rows, hidden,
                stream=stream, runtime=active_runtime,
            )
    return Qwen4ExpMoEDeviceResult(scratch.output, scratch.selected, scratch.routing)


def run_qwen4_exp_dense_qsa_layer(
    residual_ptr: int,
    weights: Qwen4ExpQSALayerDeviceWeights,
    *,
    expert_grid_policy: ExpertGridPolicy | None = None,
    gr_iu8_policy: GRIU8Policy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    routed_f16_work_queue: bool = False,
    gr_wave_scale: bool = False,
    gr_wide: bool = False,
    gr_dpp_reduction: bool = False,
    q4_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    attention_state: Qwen4ExpDenseAttentionState,
    scratch: Qwen4ExpQSALayerScratch,
    mixed_tap=None,
    position: int,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    ffn: int,
    experts: int,
    top_k: int,
    index_state: Qwen4ExpQSAIndexDeviceState | None = None,
    index_heads: int = 0,
    index_dim: int = 0,
    index_rotary_dim: int = 0,
    rope_positions_ptr: int | None = None,
    position_prepared: bool = False,
    device_position_owned: bool = False,
    attention_context_limit: int | None = None,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    moe_graph_cache: MoeGraphCache | None = None,
    moe_graph_key: object | None = None,
    cache_only: bool = False,
    qsa_ordered_decode: bool = False,
    qsa_ordered_decode_v2: bool = False,
    qsa_wave32: bool = True,
    q51_down_m1: bool = False,
    q51_pair_prefill: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_register_cache: bool = False,
    q51_row_publish: bool = False,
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
    q8_down_register: bool = False,
    q8_mapped_down: bool = False,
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
) -> DeviceBuffer | None:
    """Execute a QSA+MoE layer, or only its independent cache-state writes.

    ``qsa_ordered_decode`` is the owning runner's plan-published ordered sparse
    decode prerequisite, forwarded to the token mixer (see
    :func:`qsa_ordered_decode`); it selects nothing on a cache-only call and
    only for the head_dim 256 geometry.

    ``qsa_ordered_decode_v2`` is the owning runner's plan-published ordered-v2
    sparse-decode decision, forwarded to the token mixer (see
    :func:`qsa_ordered_decode_v2`); it selects nothing on a cache-only call and
    only inside the ordered route's own guards.

    ``qsa_wave32`` is the owning runner's H128 sparse-attention decision,
    forwarded to the token mixer (see :func:`qsa_wave32`); it selects nothing on
    a cache-only call and only for the head_dim 128 geometry.

    The six expert-down decisions (``q51_down_m1``, ``q51_fold128_prefill``,
    ``q51_fold_pair_prefill``, ``forkb_grouped_down``, ``q8_down_row4_prefill``,
    ``q8_down_bundle_prefill``) and the register/row-publish/mapped siblings are
    the owning runner's plan-published MoE down selections, forwarded to the MoE
    dispatch unchanged; ``q51_exact_grouped_down`` is the exact grouped Q5_1
    down chain's own gate and is forwarded the same way. ``q51_out8`` is that
    chain's non-expertgrid fallback rung (see :func:`q51_out8`): it picks the
    out8 rowbatch8 owner over the output1 base and selects nothing on a
    cache-only call. ``q4_out4`` is the Q4 gate/up ladder's equivalent rung (see
    :func:`q4_out4`): it picks the out4 rowbatch8 owner over the strict base and
    likewise selects nothing on a cache-only call.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp QSA layer scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match QSA layer scratch owner")
    attention_read = run_qwen4_exp_gr_read(
        residual_ptr,
        weights.attention_gr.norm_weight_ptr,
        weights.attention_gr.down,
        weights.attention_gr.up,
        weights.attention_gr.inject,
        scratch.attention_gr,
        rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
        stream=stream, runtime=active_runtime,
        gr_wave_scale=gr_wave_scale,
        gr_wide=gr_wide,
        gr_dpp_reduction=gr_dpp_reduction,
        gr_iu8_policy=gr_iu8_policy,
    )
    if mixed_tap is not None:
        mixed_tap(attention_read.mixed.ptr, rows, stream)
    mixer = run_qwen4_exp_dense_qsa_token_mixer(
        attention_read.mixed.ptr,
        weights.mixer,
        attention_state=attention_state,
        scratch=scratch.qsa,
        position=position,
        rows=rows, hidden=hidden, query_heads=query_heads, kv_heads=kv_heads,
        head_dim=head_dim, rotary_dim=rotary_dim, theta=theta,
        index_state=index_state, index_heads=index_heads, index_dim=index_dim,
        index_rotary_dim=index_rotary_dim,
        rope_positions_ptr=rope_positions_ptr,
        position_prepared=position_prepared,
        device_position_owned=device_position_owned,
        attention_context_limit=attention_context_limit,
        cache_only=cache_only,
        qsa_ordered_decode=qsa_ordered_decode,
        qsa_ordered_decode_v2=qsa_ordered_decode_v2,
        qsa_wave32=qsa_wave32,
        stream=stream, runtime=active_runtime,
    )
    if cache_only:
        return None
    pending_write = _qwen4_exp_gr_pending_write(
        rows, residual_ptr, mixer.ptr, attention_read.inject_logits.ptr)
    if pending_write is None:
        qwen4_exp_gr_write_bf16_f32(
            residual_ptr, mixer.ptr, attention_read.inject_logits.ptr,
            scratch.after_attention.ptr, rows, branches, hidden,
            stream=stream, runtime=active_runtime,
        )
    ffn_read = run_qwen4_exp_gr_read(
        scratch.after_attention.ptr,
        weights.ffn_gr.norm_weight_ptr,
        weights.ffn_gr.down,
        weights.ffn_gr.up,
        weights.ffn_gr.inject,
        scratch.ffn_gr,
        gr_wave_scale=gr_wave_scale,
        gr_wide=gr_wide,
        gr_dpp_reduction=gr_dpp_reduction,
        gr_iu8_policy=gr_iu8_policy,
        rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
        stream=stream, runtime=active_runtime,
        pending_write=pending_write,
    )
    moe = run_qwen4_exp_moe(
        ffn_read.mixed.ptr, weights.moe, scratch=scratch.moe,
        expert_grid_policy=expert_grid_policy,
        moe_decode_warp=moe_decode_warp,
        routed_f16_enabled=routed_f16_enabled,
        routed_f16_work_queue=routed_f16_work_queue,
        q4_pair_prefill=q4_pair_prefill,
        q4_bundle_prefill=q4_bundle_prefill,
        iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
        q5k_row4_prefill=q5k_row4_prefill,
        selected_down_decode_pack8=selected_down_decode_pack8,
        q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
        q4_dp4a_decode_layers=q4_dp4a_decode_layers,
        production_moe_prefill_enabled=production_moe_prefill_enabled,
        router_producer_variant=router_producer_variant,
        rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
        stream=stream, runtime=active_runtime,
        graph_cache=moe_graph_cache, graph_key=moe_graph_key,
        q51_down_m1=q51_down_m1,
        q51_pair_prefill=q51_pair_prefill,
        q51_fold128_prefill=q51_fold128_prefill,
        q51_fold_pair_prefill=q51_fold_pair_prefill,
        q51_register_cache=q51_register_cache,
        q51_row_publish=q51_row_publish,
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
        q8_down_register=q8_down_register,
        q8_mapped_down=q8_mapped_down,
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
    qwen4_exp_gr_write_bf16_bf16(
        scratch.after_attention.ptr,
        moe.output.ptr,
        ffn_read.inject_logits.ptr, scratch.output.ptr,
        rows, branches, hidden, stream=stream, runtime=active_runtime,
    )
    return scratch.output


def run_qwen4_exp_qsa_prefill_layer(
    residual_ptr: int,
    weights: Qwen4ExpQSALayerDeviceWeights,
    *,
    expert_grid_policy: ExpertGridPolicy | None = None,
    gr_iu8_policy: GRIU8Policy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    routed_f16_work_queue: bool = False,
    gr_wave_scale: bool = False,
    gr_wide: bool = False,
    gr_dpp_reduction: bool = False,
    q4_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    attention_state: Qwen4ExpDenseAttentionState,
    index_state: Qwen4ExpQSAIndexDeviceState,
    scratch: Qwen4ExpQSALayerScratch,
    mixed_tap=None,
    metadata: Qwen4ExpQSAPrefillMetadata,
    start_position: int,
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
    head_mode: str | None = _QSA_HEAD_PARENT,
    defer_decode_position: bool = False,
    qsa_flash_prefill_policy: QSAFlashPrefillPolicy | None = None,
    qsa_wmma_enabled: bool = False,
    h256_mode: str = "parent",
    batched_selection: bool = True,
    qsa_wave32: bool = True,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    pending_write: ResidualWrite | None = None,
    defer_write: list | None = None,
    q51_down_m1: bool = False,
    q51_pair_prefill: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_register_cache: bool = False,
    q51_row_publish: bool = False,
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
    q8_down_register: bool = False,
    q8_mapped_down: bool = False,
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
    consumed_rows: tuple[int, ...] | None = None,
    selected_down_decode_pack8: frozenset[str] = frozenset(),
) -> DeviceBuffer:
    """Execute one complete Qwen4Exp QSA+MoE prompt chunk.

    ``head_mode`` is the owning runner's H256 prefill head grouping decision for
    the scalar rows owner and is forwarded unchanged to the token mixer, which
    resolves that leaf but launches it only when WMMA attention does not own the
    chunk.

    ``batched_selection`` is the owning runner's QSA chunk selection decision,
    forwarded unchanged to the token mixer (see :func:`qsa_batched_selection`).

    ``qsa_wave32`` is the owning runner's H128 sparse-attention decision,
    forwarded unchanged to the token mixer (see :func:`qsa_wave32`); the mixer
    applies it only as the fallback below the H256 wave-prefill owner and only
    for the head_dim 128 geometry.

    ``q51_down_m1`` is the owning runner's plan-published Q5_1 down M1 decision,
    forwarded to the MoE down dispatch; it only selects inside the exact grouped
    Q5_1 down chain's small-chunk scope, below the pair2/fold ladder.

    ``q51_fold128_prefill`` is the owning runner's plan-published Q5_1 fold128
    decision, forwarded to the MoE down dispatch; it only selects inside the
    grouped pair2 chain's rows>=64 scope.

    ``q51_fold_pair_prefill`` is the owning runner's plan-published Q5_1
    folded-pair decision, forwarded to the same dispatch; it only selects
    inside the fold128 ladder's rows>=512 scope.

    ``forkb_grouped_down`` is the owning runner's plan-published PF-1 fork-b
    decision, forwarded to the same dispatch; it only selects the sorted chain's
    Q8_0 down owner when no Q8_0 WMMA down owner is bound.

    ``q8_down_row4_prefill`` is the owning runner's plan-published Q8_0 down
    row4 decision, forwarded to the same dispatch; it only selects inside the
    sorted grouped chain's rows>=512 scope.

    ``q8_down_bundle_prefill`` is the owning runner's plan-published Q8_0 down
    bundle decision, forwarded to the same dispatch; it only selects inside the
    row4 ladder's rows>=512 scope.

    ``q51_register_cache`` is the owning runner's plan-published Q5_1
    register-cache fallback decision, forwarded to the MoE down dispatch; it
    only selects inside the grouped pair2 chain's rows>=512 K640 scope.

    ``q51_row_publish`` is the owning runner's plan-published Q5_1 row-publish
    decision, forwarded to the MoE down dispatch; it only selects inside the
    grouped pair2 chain's rows>=512 K640 scope.

    ``q8_down_register`` is the owning runner's plan-published Q8_0 down
    register decision, forwarded to the same dispatch for the sorted and
    mapped paths.

    ``q8_mapped_down`` is the owning runner's plan-published Q8_0 token-major
    mapped down decision, forwarded to the same dispatch.

    ``pending_write`` is the previous layer's deferred residual write (its
    output is ``residual_ptr``). With ``defer_write`` this layer's own final
    write may be appended there instead of launched; the returned buffer is
    then written by whoever consumes the pending write.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp QSA prefill layer scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match QSA prefill layer scratch")
    attention_read = run_qwen4_exp_gr_read(
        residual_ptr,
        weights.attention_gr.norm_weight_ptr,
        weights.attention_gr.down,
        weights.attention_gr.up,
        weights.attention_gr.inject,
        scratch.attention_gr,
        gr_iu8_policy=gr_iu8_policy,
        gr_wave_scale=gr_wave_scale,
        gr_wide=gr_wide,
        gr_dpp_reduction=gr_dpp_reduction,
        rows=rows,
        branches=branches,
        hidden=hidden,
        low_rank=low_rank,
        stream=stream,
        runtime=active_runtime,
        pending_write=pending_write,
    )
    if mixed_tap is not None:
        mixed_tap(attention_read.mixed.ptr, rows, stream)
    cache_only_tail = consumed_rows is not None and len(consumed_rows) == 0
    mixer_output_rows = (
        None if consumed_rows is None or cache_only_tail else tuple(consumed_rows)
    )
    mixer = run_qwen4_exp_qsa_prefill_token_mixer(
        attention_read.mixed.ptr,
        weights.mixer,
        attention_state=attention_state,
        index_state=index_state,
        scratch=scratch.qsa,
        metadata=metadata,
        start_position=start_position,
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
        head_mode=head_mode,
        defer_decode_position=defer_decode_position,
        qsa_wmma_enabled=qsa_wmma_enabled,
        qsa_flash_prefill_policy=qsa_flash_prefill_policy,
        h256_mode=h256_mode,
        batched_selection=batched_selection,
        qsa_wave32=qsa_wave32,
        stream=stream,
        runtime=active_runtime,
        cache_only=cache_only_tail,
        output_rows=mixer_output_rows,
        prefill_cache_only=cache_only_tail,
    )
    if cache_only_tail:
        return DeviceBuffer(
            residual_ptr,
            rows * branches * hidden * DType.BF16.itemsize,
        )
    if mixer_output_rows is None:
        pending_write = _qwen4_exp_gr_pending_write(
            rows, residual_ptr, mixer.ptr, attention_read.inject_logits.ptr)
    else:
        pending_write = None
    if mixer_output_rows is None:
        tail_runs: tuple[tuple[int, int], ...] = ((0, int(rows)),)
    else:
        normalized = tuple(sorted({int(row) for row in mixer_output_rows}))
        if any(row < 0 or row >= rows for row in normalized):
            raise ValueError("QSA consumed rows must lie within the chunk")
        runs: list[tuple[int, int]] = []
        for row in normalized:
            if runs and runs[-1][0] + runs[-1][1] == row:
                runs[-1] = (runs[-1][0], runs[-1][1] + 1)
            else:
                runs.append((row, 1))
        tail_runs = tuple(runs)
    for tail_start, tail_rows in tail_runs:
        residual_offset = tail_start * branches * hidden * DType.BF16.itemsize
        mixer_offset = tail_start * hidden * DType.FP32.itemsize
        inject_offset = tail_start * branches * DType.FP32.itemsize
        after_offset = residual_offset
        output_offset = residual_offset
        if mixer_output_rows is None and pending_write is not None:
            row_pending = pending_write
        else:
            row_pending = None
        if row_pending is None:
            qwen4_exp_gr_write_bf16_f32(
                residual_ptr + residual_offset,
                mixer.ptr + mixer_offset,
                attention_read.inject_logits.ptr + inject_offset,
                scratch.after_attention.ptr + after_offset,
                tail_rows,
                branches,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
        ffn_read = run_qwen4_exp_gr_read(
            scratch.after_attention.ptr + after_offset,
            weights.ffn_gr.norm_weight_ptr,
            weights.ffn_gr.down,
            weights.ffn_gr.up,
            weights.ffn_gr.inject,
            scratch.ffn_gr,
            gr_iu8_policy=gr_iu8_policy,
            gr_wave_scale=gr_wave_scale,
            gr_wide=gr_wide,
            gr_dpp_reduction=gr_dpp_reduction,
            rows=tail_rows,
            branches=branches,
            hidden=hidden,
            low_rank=low_rank,
            stream=stream,
            runtime=active_runtime,
            pending_write=row_pending,
            hold_write=row_pending is not None and defer_write is not None,
            halves_only=row_pending is not None,
        )
        moe = run_qwen4_exp_moe(
            ffn_read.mixed.ptr,
            weights.moe,
            expert_grid_policy=expert_grid_policy,
            moe_decode_warp=moe_decode_warp,
            routed_f16_enabled=routed_f16_enabled,
            routed_f16_work_queue=routed_f16_work_queue,
            q4_pair_prefill=q4_pair_prefill,
            q4_bundle_prefill=q4_bundle_prefill,
            selected_down_decode_pack8=selected_down_decode_pack8,
            iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
            q5k_row4_prefill=q5k_row4_prefill,
            q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
            q4_dp4a_decode_layers=q4_dp4a_decode_layers,
            production_moe_prefill_enabled=production_moe_prefill_enabled,
            router_producer_variant=router_producer_variant,
            scratch=scratch.moe,
            sum_later=ffn_read.write_held,
            halves_only=ffn_read.halves_only,
            rows=tail_rows,
            hidden=hidden,
            ffn=ffn,
            experts=experts,
            top_k=top_k,
            stream=stream,
            runtime=active_runtime,
            q51_down_m1=q51_down_m1,
            q51_pair_prefill=q51_pair_prefill,
            q51_fold128_prefill=q51_fold128_prefill,
            q51_fold_pair_prefill=q51_fold_pair_prefill,
            q51_register_cache=q51_register_cache,
            q51_row_publish=q51_row_publish,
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
            q8_down_register=q8_down_register,
            q8_mapped_down=q8_mapped_down,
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
        if (
            mixer_output_rows is not None
            or not _qwen4_exp_gr_defer_write(
                defer_write, tail_rows, scratch.after_attention.ptr + after_offset,
                moe.output.ptr, ffn_read.inject_logits.ptr, experts=moe.experts,
                held=row_pending if ffn_read.write_held else None,
            )
        ):
            qwen4_exp_gr_write_bf16_bf16(
                scratch.after_attention.ptr + after_offset,
                moe.output.ptr,
                ffn_read.inject_logits.ptr,
                scratch.output.ptr + output_offset,
                tail_rows,
                branches,
                hidden,
                stream=stream,
                runtime=active_runtime,
            )
    return scratch.output


def run_qwen4_exp_gdn_layer(
    residual_ptr: int,
    weights: Qwen4ExpGDNLayerDeviceWeights,
    *,
    expert_grid_policy: ExpertGridPolicy | None = None,
    gr_iu8_policy: GRIU8Policy | None = None,
    moe_decode_warp: frozenset[str] = frozenset(),
    routed_f16_enabled: bool = False,
    routed_f16_work_queue: bool = False,
    gr_wave_scale: bool = False,
    gr_wide: bool = False,
    gr_dpp_reduction: bool = False,
    q4_pair_prefill: bool = False,
    q4_bundle_prefill: bool = False,
    iq_grouped_prefill_enabled: bool = False,
    q5k_row4_prefill: bool = False,
    selected_down_decode_pack8: frozenset[str] = frozenset(),
    q4_dp4a_decode_enabled: bool | None = None,
    q4_dp4a_decode_layers: frozenset[int] | None = None,
    production_moe_prefill_enabled: bool | None = None,
    router_producer_variant: str | None = None,
    conv_state_ptr: int,
    recurrent_state_ptr: int,
    scratch: Qwen4ExpGDNLayerScratch,
    mixed_tap=None,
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
    moe_graph_cache: MoeGraphCache | None = None,
    moe_graph_key: object | None = None,
    layer_graph_cache: MoeGraphCache | None = None,
    layer_graph_key: object | None = None,
    pending_write: ResidualWrite | None = None,
    defer_write: list | None = None,
    prefill_variant: str | None = None,
    gdn_colwarps_prefill: bool = False,
    gdn_colwarps_layers: str | None = None,
    gdn_register_prefill: bool = False,
    gdn_tile16_prefill: bool = True,
    gdn_tile16_variant: str | None = None,
    gdn_peer_prefill_layers: str | None = None,
    gdn_exact_bulk_conv: bool = True,
    gdn_decode_rowsplit: bool = False,
    output_gate_type: str = "sigmoid",
    q51_down_m1: bool = False,
    q51_pair_prefill: bool = False,
    q51_fold128_prefill: bool = False,
    q51_fold_pair_prefill: bool = False,
    q51_register_cache: bool = False,
    q51_row_publish: bool = False,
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
    q8_down_register: bool = False,
    q8_mapped_down: bool = False,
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
    """Execute one complete strict Qwen4Exp GDN+MoE physical layer.

    ``prefill_variant`` is the owning runner's GDN serial-prefill owner (see
    :func:`gdn_prefill_variant`): it selects the narrow/wide wave-norm leaf for
    multi-row chunks and leaves the register parent and decode untouched.

    ``gdn_colwarps_prefill`` is the owning runner's columnwarp enablement gate
    (see :func:`gdn_colwarps_prefill`), forwarded to the token mixer.

    ``gdn_tile16_prefill`` is the owning runner's tile-16 prefill decision (see
    :func:`gdn_tile16_prefill`), forwarded to the token mixer.

    ``gdn_tile16_variant`` is the owning runner's tile-16 prefill owner (see
    :func:`gdn_tile16_variant`), forwarded to the token mixer: it names the
    registered leaf inside the columnwarp gate and leaves the directly imported
    parent in place when unbound.

    ``gdn_peer_prefill_layers`` is the owning runner's peer prefill scope (see
    :func:`gdn_peer_prefill`), forwarded to the token mixer.

    ``gdn_exact_bulk_conv`` is the owning runner's conv prefill decision (see
    :func:`gdn_exact_bulk_conv`), forwarded to the token mixer.

    ``q51_down_m1`` is the owning runner's plan-published Q5_1 down M1
    decision, forwarded to the MoE down dispatch.

    ``q51_fold128_prefill`` is the owning runner's plan-published Q5_1 fold128
    decision, forwarded to the MoE down dispatch.

    ``q51_fold_pair_prefill`` is the owning runner's plan-published Q5_1
    folded-pair decision, forwarded to the same dispatch.

    ``forkb_grouped_down`` is the owning runner's plan-published PF-1 fork-b
    decision, forwarded to the same dispatch.

    ``q8_down_row4_prefill`` is the owning runner's plan-published Q8_0 down
    row4 decision, forwarded to the same dispatch.

    ``q8_down_bundle_prefill`` is the owning runner's plan-published Q8_0 down
    bundle decision, forwarded to the same dispatch.

    ``q51_register_cache`` is the owning runner's plan-published Q5_1
    register-cache fallback decision, forwarded to the MoE down dispatch.

    ``q51_row_publish`` is the owning runner's plan-published Q5_1 row-publish
    decision, forwarded to the MoE down dispatch.

    ``q8_down_register`` is the owning runner's plan-published Q8_0 down
    register decision, forwarded to the same dispatch.

    ``q8_mapped_down`` is the owning runner's plan-published Q8_0 token-major
    mapped down decision, forwarded to the same dispatch.

    ``pending_write`` / ``defer_write`` as for the QSA prefill layer; only
    multi-row (uncaptured) chunks use them.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp GDN layer scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match the GDN layer scratch owner")
    layer_graph = (
        layer_graph_cache
        if (layer_graph_cache is not None and rows == 1 and layer_graph_key is not None)
        else None
    )
    if layer_graph is not None and pending_write is not None:
        raise ValueError("a deferred residual write cannot enter a captured layer")
    if layer_graph is not None and (
        weights.attention_gr.inject is None or weights.ffn_gr.inject is None
    ):
        # Inject-free GR reads memset inject_logits; keep that rare layout on
        # the plain path until it is needed.
        layer_graph = None
    if layer_graph is not None:
        # #20 R10: graph-capture the three stateless segments around the
        # stateful GDN conv/recurrent mixer (the retired whole-layer decode
        # graph machinery died on the mixer's in-place state hazard; these
        # segments only recompute from fixed scratch pointers, so they replay
        # bit-exact and the self-validating cache rejects any unit that does
        # not).
        def _segment_gr_read_attn(graph_stream: int) -> None:
            run_qwen4_exp_gr_read(
                residual_ptr,
                weights.attention_gr.norm_weight_ptr,
                weights.attention_gr.down,
                weights.attention_gr.up,
                weights.attention_gr.inject,
                scratch.attention_gr,
                gr_iu8_policy=gr_iu8_policy,
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                stream=graph_stream, runtime=active_runtime,
                gr_wave_scale=gr_wave_scale,
                gr_wide=gr_wide,
                gr_dpp_reduction=gr_dpp_reduction,
            )

        layer_graph.run(
            (layer_graph_key, "gr_read_attn"),
            eager=_segment_gr_read_attn,
            out_ptr=scratch.attention_gr.mixed.ptr,
            out_nbytes=scratch.attention_gr.mixed.nbytes,
            out_regions=(
                (
                    scratch.attention_gr.inject_logits.ptr,
                    scratch.attention_gr.inject_logits.nbytes,
                ),
            ),
            stream=stream,
        )
        attention_read = Qwen4ExpGRReadDeviceResult(
            normalized=scratch.attention_gr.normalized,
            gate=scratch.attention_gr.gate,
            mixed=scratch.attention_gr.mixed,
            inject_logits=scratch.attention_gr.inject_logits,
        )
    else:
        attention_read = run_qwen4_exp_gr_read(
            residual_ptr,
            weights.attention_gr.norm_weight_ptr,
            weights.attention_gr.down,
            weights.attention_gr.up,
            weights.attention_gr.inject,
            scratch.attention_gr,
            gr_iu8_policy=gr_iu8_policy,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            stream=stream, runtime=active_runtime,
            pending_write=pending_write,
            gr_wave_scale=gr_wave_scale,
            gr_wide=gr_wide,
            gr_dpp_reduction=gr_dpp_reduction,
            halves_only=mixed_tap is None and defer_write is not None,
        )
    if mixed_tap is not None:
        mixed_tap(attention_read.mixed.ptr, rows, stream)
    mixer_output = run_qwen4_exp_gdn_token_mixer(
        attention_read.mixed.ptr,
        weights.mixer.projections,
        conv_weight_ptr=weights.mixer.conv_weight_ptr,
        dt_bias_ptr=weights.mixer.dt_bias_ptr,
        a_ptr=weights.mixer.a_ptr,
        norm_weight_ptr=weights.mixer.norm_weight_ptr,
        conv_state_ptr=conv_state_ptr,
        recurrent_state_ptr=recurrent_state_ptr,
        scratch=scratch.gdn,
        rows=rows, hidden=hidden,
        num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=head_dim,
        conv_kernel=conv_kernel, stream=stream, runtime=active_runtime,
        prefill_variant=prefill_variant,
        gdn_colwarps_prefill=gdn_colwarps_prefill,
        gdn_colwarps_layers=gdn_colwarps_layers,
        gdn_register_prefill=gdn_register_prefill,
        gdn_tile16_prefill=gdn_tile16_prefill,
        gdn_tile16_variant=gdn_tile16_variant,
        gdn_peer_prefill_layers=gdn_peer_prefill_layers,
        gdn_exact_bulk_conv=gdn_exact_bulk_conv,
        gdn_decode_rowsplit=gdn_decode_rowsplit,
        output_gate_type=output_gate_type,
        halves_only=attention_read.halves_only,
    )
    if layer_graph is not None:
        def _segment_gr_write_ffn_read(graph_stream: int) -> None:
            qwen4_exp_gr_write_bf16_f32(
                residual_ptr, mixer_output.ptr, attention_read.inject_logits.ptr,
                scratch.after_attention.ptr, rows, branches, hidden,
                stream=graph_stream, runtime=active_runtime,
            )
            run_qwen4_exp_gr_read(
                scratch.after_attention.ptr,
                weights.ffn_gr.norm_weight_ptr,
                weights.ffn_gr.down,
                weights.ffn_gr.up,
                weights.ffn_gr.inject,
                scratch.ffn_gr,
                gr_iu8_policy=gr_iu8_policy,
                rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
                stream=graph_stream, runtime=active_runtime,
                gr_wave_scale=gr_wave_scale,
                gr_wide=gr_wide,
                gr_dpp_reduction=gr_dpp_reduction,
            )

        layer_graph.run(
            (layer_graph_key, "gr_write_ffn_read"),
            eager=_segment_gr_write_ffn_read,
            out_ptr=scratch.ffn_gr.mixed.ptr,
            out_nbytes=scratch.ffn_gr.mixed.nbytes,
            out_regions=(
                (
                    scratch.ffn_gr.inject_logits.ptr,
                    scratch.ffn_gr.inject_logits.nbytes,
                ),
            ),
            stream=stream,
        )
        ffn_read = Qwen4ExpGRReadDeviceResult(
            normalized=scratch.ffn_gr.normalized,
            gate=scratch.ffn_gr.gate,
            mixed=scratch.ffn_gr.mixed,
            inject_logits=scratch.ffn_gr.inject_logits,
        )
    else:
        pending_write = _qwen4_exp_gr_pending_write(
            rows, residual_ptr, mixer_output.ptr, attention_read.inject_logits.ptr)
        if pending_write is None:
            qwen4_exp_gr_write_bf16_f32(
                residual_ptr, mixer_output.ptr, attention_read.inject_logits.ptr,
                scratch.after_attention.ptr, rows, branches, hidden,
                stream=stream, runtime=active_runtime,
            )
        ffn_read = run_qwen4_exp_gr_read(
            scratch.after_attention.ptr,
            weights.ffn_gr.norm_weight_ptr,
            weights.ffn_gr.down,
            weights.ffn_gr.up,
            weights.ffn_gr.inject,
            scratch.ffn_gr,
            gr_iu8_policy=gr_iu8_policy,
            rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
            stream=stream, runtime=active_runtime,
            pending_write=pending_write,
            hold_write=pending_write is not None and defer_write is not None,
            halves_only=pending_write is not None,
            gr_wave_scale=gr_wave_scale,
            gr_wide=gr_wide,
            gr_dpp_reduction=gr_dpp_reduction,
        )
    moe_output = run_qwen4_exp_moe(
        ffn_read.mixed.ptr,
        weights.moe,
        expert_grid_policy=expert_grid_policy,
        moe_decode_warp=moe_decode_warp,
        routed_f16_enabled=routed_f16_enabled,
        routed_f16_work_queue=routed_f16_work_queue,
        q4_pair_prefill=q4_pair_prefill,
        q4_bundle_prefill=q4_bundle_prefill,
        iq_grouped_prefill_enabled=iq_grouped_prefill_enabled,
        q5k_row4_prefill=q5k_row4_prefill,
        selected_down_decode_pack8=selected_down_decode_pack8,
        q4_dp4a_decode_enabled=q4_dp4a_decode_enabled,
        q4_dp4a_decode_layers=q4_dp4a_decode_layers,
        production_moe_prefill_enabled=production_moe_prefill_enabled,
        router_producer_variant=router_producer_variant,
        scratch=scratch.moe,
        sum_later=ffn_read.write_held,
        halves_only=ffn_read.halves_only,
        rows=rows, hidden=hidden, ffn=ffn, experts=experts, top_k=top_k,
        stream=stream, runtime=active_runtime,
        graph_cache=moe_graph_cache, graph_key=moe_graph_key,
        q51_down_m1=q51_down_m1,
        q51_pair_prefill=q51_pair_prefill,
        q51_fold128_prefill=q51_fold128_prefill,
        q51_fold_pair_prefill=q51_fold_pair_prefill,
        q51_register_cache=q51_register_cache,
        q51_row_publish=q51_row_publish,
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
        q8_down_register=q8_down_register,
        q8_mapped_down=q8_mapped_down,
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
    if layer_graph is not None:
        def _segment_epilogue(graph_stream: int) -> None:
            qwen4_exp_gr_write_bf16_bf16(
                scratch.after_attention.ptr,
                moe_output.output.ptr,
                ffn_read.inject_logits.ptr,
                scratch.output.ptr,
                rows,
                branches,
                hidden,
                stream=graph_stream,
                runtime=active_runtime,
            )

        layer_graph.run(
            (layer_graph_key, "epilogue"),
            eager=_segment_epilogue,
            out_ptr=scratch.output.ptr,
            out_nbytes=scratch.output.nbytes,
            stream=stream,
        )
    elif not _qwen4_exp_gr_defer_write(
        defer_write, rows, scratch.after_attention.ptr, moe_output.output.ptr,
        ffn_read.inject_logits.ptr, experts=moe_output.experts,
        held=pending_write if ffn_read.write_held else None,
    ):
        qwen4_exp_gr_write_bf16_bf16(
            scratch.after_attention.ptr,
            moe_output.output.ptr,
            ffn_read.inject_logits.ptr,
            scratch.output.ptr,
            rows,
            branches,
            hidden,
            stream=stream,
            runtime=active_runtime,
        )
    return scratch.output


def run_qwen4_exp_ple(
    residual_ptr: int,
    embedding_ptr: int,
    weights: Mapping[str, GGUFDeviceWeight],
    *,
    norm_key_ptr: int,
    norm_query_ptr: int,
    norm_conv_ptr: int,
    conv_weight_ptr: int,
    conv_history_ptr: int,
    scratch: Qwen4ExpPLEScratch,
    rows: int,
    branches: int,
    hidden: int,
    conv_kernel: int,
    dilation: int,
    eps: float = 1e-6,
    stream: int = 0,
    runtime: HipRuntime | None = None,
) -> DeviceBuffer:
    """Execute strict PLE projections, branch gate, Conv, and residual injection."""

    if scratch.closed:
        raise RuntimeError("Qwen4Exp PLE scratch is closed")
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match the PLE scratch owner")
    required = {"ple_key", "ple_value"}
    missing = sorted(required - set(weights))
    if missing:
        raise ValueError("missing Qwen4Exp PLE weights: " + ", ".join(missing))
    channels = branches * hidden
    if rows >= WIDE_MIXER_ROWS and hidden % 64 == 0:
        # Both products read the same rows: once in FP16, padded, they need to come from memory less often.
        half, stride = _f16_rows(embedding_ptr, rows, hidden, stream=stream, runtime=active_runtime)
        if half:
            declare_f16_mirror(embedding_ptr, rows * hidden, half, width=hidden, stride=stride)
    launch_gguf_linear(
        weights["ple_key"],
        embedding_ptr,
        scratch.key.ptr,
        rows,
        hidden,
        channels,
        activation_dtype=GGUF_ACTIVATION_F32,
        output_dtype=GGUF_OUTPUT_F32,
        stream=stream,
        runtime=active_runtime,
    )
    launch_gguf_linear(
        weights["ple_value"],
        embedding_ptr,
        scratch.value.ptr,
        rows,
        hidden,
        hidden,
        activation_dtype=GGUF_ACTIVATION_F32,
        output_dtype=GGUF_OUTPUT_F32,
        stream=stream,
        runtime=active_runtime,
    )
    invalidate_f16_mirror()
    qwen4_exp_grouped_rmsnorm_f32(
        scratch.key.ptr,
        norm_key_ptr,
        scratch.key.ptr,
        rows,
        branches,
        hidden,
        eps,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_grouped_rmsnorm_bf16_f32(
        residual_ptr,
        norm_query_ptr,
        scratch.query.ptr,
        rows,
        branches,
        hidden,
        eps,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_ple_signed_sqrt_gate_f32(
        scratch.key.ptr,
        scratch.query.ptr,
        scratch.gate.ptr,
        rows,
        branches,
        hidden,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_ple_repeat_gated_value_f32(
        scratch.value.ptr,
        scratch.gate.ptr,
        scratch.gated_value.ptr,
        rows,
        branches,
        hidden,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_grouped_rmsnorm_f32(
        scratch.gated_value.ptr,
        norm_conv_ptr,
        scratch.normalized.ptr,
        rows,
        branches,
        hidden,
        eps,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_ple_dilated_depthwise_conv_f32(
        scratch.normalized.ptr,
        conv_weight_ptr,
        conv_history_ptr,
        scratch.conv.ptr,
        rows,
        channels,
        conv_kernel,
        dilation,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_scaled_silu_f32(
        scratch.conv.ptr,
        scratch.conv.ptr,
        rows * channels,
        1.0,
        stream=stream,
        runtime=active_runtime,
    )
    qwen4_exp_ple_add_delta_bf16_f32(
        residual_ptr,
        scratch.gated_value.ptr,
        scratch.conv.ptr,
        scratch.output.ptr,
        rows * channels,
        stream=stream,
        runtime=active_runtime,
    )
    return scratch.output


# Per-token state capture for a speculative verify pass: maps a GDN layer's
# recurrent-state pointer to (recurrent state rows, conv state rows) buffers.
# Set only around ``Qwen4ExpGGUFResidentModelRunner.verify_target_block_state_rows``.
_GDN_STATE_ROWS_CAPTURE: contextvars.ContextVar[Mapping[int, tuple[int, int]] | None] = (
    contextvars.ContextVar("qwen4_exp_gdn_state_rows_capture", default=None)
)
# ReplaySSM record capture for the same verify pass: maps a GDN layer's
# recurrent-state pointer to its compact per-token FP32 record buffer.
_GDN_REPLAY_RECORDS_CAPTURE: contextvars.ContextVar[Mapping[int, int] | None] = (
    contextvars.ContextVar("qwen4_exp_gdn_replay_records_capture", default=None)
)


def _launch_qwen4_exp_gdn_coefficients_separately(
    weights, mixed_ptr, scratch, rows, hidden, heads, *, stream, runtime,
):
    for slot, output in (("ssm_alpha", scratch.alpha), ("ssm_beta", scratch.beta)):
        launch_gguf_linear(
            weights[slot], mixed_ptr, output.ptr, rows, hidden, heads,
            activation_dtype=GGUF_ACTIVATION_F32, output_dtype=GGUF_OUTPUT_F32,
            stream=stream, runtime=runtime,
        )


def run_qwen4_exp_gdn_token_mixer(
    mixed_ptr: int,
    weights: Mapping[str, GGUFDeviceWeight],
    *,
    conv_weight_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    conv_state_ptr: int,
    recurrent_state_ptr: int,
    scratch: Qwen4ExpGDNScratch,
    rows: int,
    hidden: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    conv_kernel: int,
    stream: int = 0,
    runtime: HipRuntime | None = None,
    prefill_variant: str | None = None,
    gdn_colwarps_prefill: bool = False,
    gdn_colwarps_layers: str | None = None,
    gdn_register_prefill: bool = False,
    gdn_tile16_prefill: bool = True,
    gdn_tile16_variant: str | None = None,
    gdn_peer_prefill_layers: str | None = None,
    gdn_exact_bulk_conv: bool = True,
    gdn_decode_rowsplit: bool = False,
    output_gate_type: str = "sigmoid",
    halves_only: bool = False,
) -> DeviceBuffer:
    """Execute strict Qwen4Exp GDN projections, Conv, recurrence, and output.

    ``prefill_variant`` is the owning runner's GDN serial-prefill owner (see
    :func:`gdn_prefill_variant`); it selects the narrow/wide wave-norm leaf for
    multi-row chunks and leaves the register parent and decode untouched.
    ``gdn_colwarps_prefill`` is the owning runner's columnwarp enablement gate
    (see :func:`gdn_colwarps_prefill`): True admits the tiled branch on the
    binding D128 shape and the separate layer allowlist, and False keeps the
    serial owners. No process key selects it.
    ``gdn_tile16_prefill`` is the owning runner's tile-16 decision (see
    :func:`gdn_tile16_prefill`): False pins the columnwarp parent inside the
    columnwarp gate for a diagnostic arm.
    ``gdn_tile16_variant`` is the owning runner's tile-16 prefill owner (see
    :func:`gdn_tile16_variant`): inside an open columnwarp gate it names the
    registered recurrence leaf (multi-column, DPP, or the plain tile-16 name),
    and an unbound or empty owner keeps the directly imported tile-16 parent.
    No process key selects this leaf.
    ``gdn_peer_prefill_layers`` is the owning runner's peer prefill scope (see
    :func:`gdn_peer_prefill`): the peer owner takes the layers inside it and
    everything else, including an unbound runner, keeps the serial owners.
    ``gdn_exact_bulk_conv`` is the owning runner's conv prefill decision (see
    :func:`gdn_exact_bulk_conv`): False runs the per-row serial fallback for
    chunks wider than one row. Decode always runs the decode conv kernel.
    With ``halves_only`` the input exists as its FP16 image only.
    """

    if scratch.closed:
        raise RuntimeError("Qwen4Exp GDN scratch is closed")
    if rows <= 0:
        raise ValueError("Qwen4Exp GDN rows must be positive")
    from hipengine.core.gdn_output_gate import normalize_gdn_output_gate_type
    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        build_qwen4_exp_gdn,
        build_qwen4_exp_gdn_dpp,
    )

    gate_type = normalize_gdn_output_gate_type(
        output_gate_type, field="output_gate_type"
    )
    base_gdn_library = None
    dpp_gdn_library = None
    if gate_type != "sigmoid":
        base_gdn_library = build_qwen4_exp_gdn(
            load=True, output_gate_type=gate_type
        )
        dpp_gdn_library = build_qwen4_exp_gdn_dpp(
            multi_column=True, output_gate_type=gate_type
        )

    def _gdn_kwargs(library):
        return {} if library is None else {"library": library}
    active_runtime = runtime or scratch.runtime
    if active_runtime is not scratch.runtime:
        raise ValueError("runtime must match the GDN scratch owner")
    qkv_width = 2 * num_k_heads * head_dim + num_v_heads * head_dim
    core_width = num_v_heads * head_dim
    required = {"attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"}
    missing = sorted(required - set(weights))
    if missing:
        raise ValueError("missing Qwen4Exp GDN weights: " + ", ".join(missing))
    capture_map = _GDN_STATE_ROWS_CAPTURE.get()
    state_rows_capture = (
        capture_map.get(int(recurrent_state_ptr)) if capture_map else None
    )
    replay_map = _GDN_REPLAY_RECORDS_CAPTURE.get()
    replay_records_ptr = (
        replay_map.get(int(recurrent_state_ptr)) if replay_map else None
    )
    if replay_records_ptr and not state_rows_capture:
        raise RuntimeError(
            "GDN replay-record capture needs the conv state-row capture"
        )
    if state_rows_capture and not gdn_exact_bulk_conv:
        # The per-row loop runs the decode owner once per row and has nowhere to
        # publish per-token state; only the bulk owner takes state_rows_ptr.
        raise RuntimeError(
            "GDN state-row capture needs the exact bulk conv; the per-row "
            "serial fallback cannot publish state rows"
        )
    captured: set[str] = set()
    peer_prefill = (
        qwen4_exp_gdn_peer_prefill_selected(
            head_dim=head_dim, published=gdn_peer_prefill_layers
        )
        and _qwen4_exp_gdn_peer_layer_allowed(
            weights, published=gdn_peer_prefill_layers
        )
    )
    colwarps_prefill = (
        qwen4_exp_gdn_colwarps_prefill_selected(
            head_dim=head_dim, published=gdn_colwarps_prefill)
        and qwen4_exp_gdn_colwarps_layer_allowed(
            weights['attn_qkv'], published=gdn_colwarps_layers)
    )
    together = launch_few_rows(
        ((weights["attn_qkv"], scratch.qkv.ptr, qkv_width), (weights["attn_gate"], scratch.gate.ptr, core_width),
         (weights["ssm_alpha"], scratch.alpha.ptr, num_v_heads), (weights["ssm_beta"], scratch.beta.ptr, num_v_heads)),
        mixed_ptr, rows=rows, width=hidden, stream=stream, runtime=active_runtime)
    inputs = _gdn_verify_inputs_kernel(
        weights, rows, hidden, qkv_width, core_width, num_v_heads,
    ) if state_rows_capture and not together else None
    fused_conv_inputs = None
    convolved = bool(
        gdn_exact_bulk_conv and conv_kernel == 4 and not state_rows_capture and not together
        and _gdn_inputs_from_halves(
            weights, mixed_ptr, scratch, rows=rows, hidden=hidden, qkv_width=qkv_width, core_width=core_width,
            heads=num_v_heads, conv_weight_ptr=conv_weight_ptr, conv_state_ptr=conv_state_ptr, stream=stream,
            runtime=active_runtime))
    if halves_only and not convolved:
        _widen_rows(mixed_ptr, rows, hidden, stream=stream, runtime=active_runtime)
    if (inputs is not None and rows >= 2 and conv_kernel == 4
            and (colwarps_prefill or not peer_prefill)):
        key = KernelKey(
            weights['attn_qkv'].backend, 'gdn_inputs',
            weights['attn_qkv'].spec.quant_key,
            GDN_VERIFY_INPUTS_CONV_VARIANT,
        )
        vectors = (conv_state_ptr | conv_weight_ptr | state_rows_capture[1])
        if is_registered(key) and (vectors & 15) == 0:
            fused_conv_inputs = resolve(
                backend=key.backend, layer=key.layer, quant=key.quant,
                variant=key.variant,
            )
    if fused_conv_inputs is not None:
        fused_conv_inputs(
            mixed_ptr, weights['attn_qkv'].allocation('raw').tensor.ptr,
            weights['attn_gate'].allocation('raw').tensor.ptr, scratch.gate.ptr,
            weights['ssm_alpha'].allocation().tensor.ptr,
            weights['ssm_beta'].allocation().tensor.ptr,
            scratch.alpha.ptr, scratch.beta.ptr,
            conv_state_ptr, conv_weight_ptr, scratch.conv.ptr,
            state_rows_capture[1], rows, stream=stream, runtime=active_runtime,
        )
    elif inputs is not None:
        inputs(
            mixed_ptr, weights['attn_qkv'].allocation('raw').tensor.ptr,
            weights['attn_gate'].allocation('raw').tensor.ptr, scratch.qkv.ptr, scratch.gate.ptr,
            weights['ssm_alpha'].allocation().tensor.ptr, weights['ssm_beta'].allocation().tensor.ptr,
            scratch.alpha.ptr, scratch.beta.ptr, rows, stream=stream, runtime=active_runtime,
        )
    elif not together and not convolved:
        # In a long piece the products of q, k and v go through the convolution in the same launch.
        convolve = (_register_tiles(weights["attn_qkv"], "linear_conv", register_tiles.CONVOLVE_VARIANT, rows, hidden,
                                    qkv_width)
                    if (gdn_exact_bulk_conv and conv_kernel == 4 and hidden <= register_tiles.WIDEST_REGISTER_K
                        and not state_rows_capture) else None)
        half, stride = (_f16_rows(mixed_ptr, rows, hidden, stream=stream, runtime=active_runtime)
                        if convolve is not None else (0, 0))
        if half:
            convolve(
                half, weights["attn_qkv"].allocation("raw").tensor.ptr, conv_weight_ptr, conv_state_ptr,
                scratch.qkv.ptr, scratch.conv.ptr, rows, hidden, qkv_width, x_stride=stride, stream=stream,
                runtime=active_runtime,
            )
            convolved = True
            _prefill_projection(
                weights["attn_gate"], mixed_ptr, scratch.gate.ptr, rows, hidden, core_width,
                activation_dtype=GGUF_ACTIVATION_F32, output_dtype=GGUF_OUTPUT_F32, stream=stream,
                runtime=active_runtime,
            )
        else:
            _launch_qwen4_exp_dense_pair(
                weights["attn_qkv"], weights["attn_gate"], mixed_ptr,
                scratch.qkv.ptr, scratch.gate.ptr, rows, hidden, qkv_width, core_width,
                stream=stream, runtime=active_runtime,
            )
        overlap_next(active_runtime, stream)
        if not try_qwen4_exp_gdn_coeff_pair(
            weights["ssm_alpha"], weights["ssm_beta"], mixed_ptr, scratch.alpha.ptr,
            scratch.beta.ptr, rows, hidden, num_v_heads, stream=stream, runtime=active_runtime,
        ):
            _launch_qwen4_exp_gdn_coefficients_separately(
                weights, mixed_ptr, scratch, rows, hidden, num_v_heads,
                stream=stream, runtime=active_runtime,
            )
    if rows == 1:
        qwen35_linear_attn_conv_decode_f32(
            scratch.qkv.ptr,
            conv_state_ptr,
            conv_weight_ptr,
            scratch.conv.ptr,
            qkv_width,
            conv_kernel,
            stream=stream,
            runtime=active_runtime,
        )
        decode_step = _qwen4_exp_gdn_decode_step(
            weights["attn_qkv"].backend, head_dim, gdn_decode_rowsplit)
        decode_library = (
            base_gdn_library
            if decode_step is qwen4_exp_gdn_decode_f32
            else dpp_gdn_library
        )
        decode_step(
            scratch.conv.ptr,
            scratch.gate.ptr,
            scratch.alpha.ptr,
            scratch.beta.ptr,
            dt_bias_ptr,
            a_ptr,
            norm_weight_ptr,
            recurrent_state_ptr,
            scratch.core.ptr,
            num_k_heads,
            num_v_heads,
            head_dim,
            head_dim,
            stream=stream,
            runtime=active_runtime,
            **_gdn_kwargs(decode_library),
        )
    else:
        if gdn_exact_bulk_conv:
            if fused_conv_inputs is None and not convolved:
                resolve(
                    backend=str(weights["attn_qkv"].backend),
                    layer="linear_attn_conv_prefill",
                    quant="qwen4_exp",
                    variant="f32_decode_exact_k4",
                )(
                    scratch.qkv.ptr,
                    conv_state_ptr,
                    conv_weight_ptr,
                    scratch.conv.ptr,
                    rows,
                    qkv_width,
                    conv_kernel,
                    stream=stream,
                    runtime=active_runtime,
                    **({"state_rows_ptr": state_rows_capture[1]}
                       if state_rows_capture else {}),
                )
            captured.add("conv")
        else:
            for row in range(rows):
                qwen35_linear_attn_conv_decode_f32(
                    scratch.qkv.ptr + row * qkv_width * DType.FP32.itemsize,
                    conv_state_ptr,
                    conv_weight_ptr,
                    scratch.conv.ptr + row * qkv_width * DType.FP32.itemsize,
                    qkv_width,
                    conv_kernel,
                    stream=stream,
                    runtime=active_runtime,
                )
        if colwarps_prefill:
            tile16_variant = _qwen4_exp_gdn_tile16_variant(gdn_tile16_variant)
            tile16 = (
                resolve(
                    backend=weights["attn_qkv"].backend,
                    layer="gdn_recurrence_norm_gate", quant="f32_state",
                    variant=tile16_variant,
                )
                if tile16_variant else qwen4_exp_gdn_prefill_tiled16_f32
            )
            if qwen4_exp_gdn_tile16_owner_admitted(
                rows=rows,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_dim=head_dim,
                supports_any_rows=getattr(tile16, "supports_any_rows", False),
                enabled=gdn_tile16_prefill,
            ):
                # PF-5 production: exact token-tile-16 owner, bit-exact to
                # the columnwarp parent at the binding Hk16/Hv48/D128 shape.
                # A recurrence owner that can publish half(core) writes it
                # into the wide F16 stage, where the output projection (the
                # next launch, and the only reader of ``core``) finds it in
                # place of its own conversion.
                core_image_kwargs = {}
                core_count, core_f32, core_stride = rows * core_width, scratch.core.ptr, 0
                image_workspace = wide_f16_activation_workspace()
                if (
                    getattr(tile16, "publishes_f16_image", False)
                    and _qwen4_exp_gr_f16_mirror_enabled()
                    and image_workspace is not None
                    and image_workspace.nbytes >= core_count * 2
                ):
                    _invalidate_wide_f16_pair()
                    core_image_kwargs["core_f16_ptr"] = image_workspace.ptr
                state_rows_kwargs = {}
                if state_rows_capture:
                    if replay_records_ptr:
                        if not getattr(tile16, "supports_replay_records", False):
                            raise RuntimeError(
                                "GDN replay-record capture needs the row-split recurrence")
                        state_rows_kwargs["replay_records_ptr"] = replay_records_ptr
                        captured.add("recurrence")
                    else:
                        if not getattr(tile16, "supports_state_rows", False):
                            raise RuntimeError(
                                "GDN state-row capture needs the row-split recurrence")
                        state_rows_kwargs["state_rows_ptr"] = state_rows_capture[0]
                        # Full acceptance keeps the live matrix; only partial
                        # commits read snapshots in commit_target_block_rows.
                        state_rows_kwargs["prefixes_only"] = True
                        captured.add("recurrence")
                owner = _LOOM_PREFILL.get()
                per_head = KernelKey(weights['attn_qkv'].backend, 'gdn_recurrence_norm_gate', 'f32_state',
                                     GDN_HEADS_VARIANT)
                if (tile16_variant == 'qwen4exp_gdn_rowsplit_prefill' and not state_rows_capture
                        and gate_type == 'sigmoid' and head_dim == 128 and is_registered(per_head)):
                    # The arithmetic of the row-split owner, with the output stage in the same launch.
                    tile16 = resolve(backend=per_head.backend, layer=per_head.layer, quant=per_head.quant,
                                     variant=per_head.variant)
                    stride = core_width + ROW_PAD
                    if ('core_f16_ptr' in core_image_kwargs and image_workspace.nbytes >= rows * stride * 2
                            and _register_tiles(weights['ssm_out'], 'linear', register_tiles.REGISTER_TILES_VARIANT,
                                                rows, core_width, hidden) is not None):
                        # The register tiles of the output projection read padded half(core) and nothing else does.
                        core_f32, core_stride = 0, stride
                        core_image_kwargs['f16_stride'] = stride
                elif (getattr(owner, 'loom_gdn_enabled', False) and not state_rows_capture
                        and tile16_variant == 'qwen4exp_gdn_rowsplit_prefill'
                        and loom_gdn.supports(rows, num_k_heads, num_v_heads, head_dim)):
                    key = KernelKey(weights['attn_qkv'].backend, 'gdn_recurrence_norm_gate',
                                    'f32_state', loom_gdn.VARIANT)
                    if is_registered(key):
                        workspace = getattr(owner, '_loom_gdn', None)
                        if workspace is None:
                            workspace = owner._loom_gdn = loom_gdn.LoomGDN(
                                backend=key.backend, runtime=active_runtime)
                        core_image_kwargs['workspace'] = workspace
                        tile16 = resolve(backend=key.backend, layer=key.layer,
                                         quant=key.quant, variant=key.variant)
                tile16_library = (
                    dpp_gdn_library
                    if tile16_variant and (
                        "rowsplit" in tile16_variant
                        or "dpp" in tile16_variant
                        or "multi" in tile16_variant
                    )
                    else base_gdn_library
                )
                tile16(
                    scratch.conv.ptr,
                    scratch.gate.ptr,
                    scratch.alpha.ptr,
                    scratch.beta.ptr,
                    dt_bias_ptr,
                    a_ptr,
                    norm_weight_ptr,
                    recurrent_state_ptr,
                    core_f32,
                    rows,
                    num_k_heads,
                    num_v_heads,
                    head_dim,
                    head_dim,
                    stream=stream,
                    runtime=active_runtime,
                    **_gdn_kwargs(tile16_library),
                    **core_image_kwargs,
                    **state_rows_kwargs,
                )
                if 'core_f16_ptr' in core_image_kwargs:
                    declare_f16_mirror(
                        scratch.core.ptr, core_count, image_workspace.ptr, width=core_width, stride=core_stride,
                    )
            else:
                qwen4_exp_gdn_prefill_columnwarps_f32(
                    scratch.conv.ptr,
                    scratch.gate.ptr,
                    scratch.alpha.ptr,
                    scratch.beta.ptr,
                    dt_bias_ptr,
                    a_ptr,
                    norm_weight_ptr,
                    recurrent_state_ptr,
                    scratch.core.ptr,
                    rows,
                    num_k_heads,
                    num_v_heads,
                    head_dim,
                    head_dim,
                    stream=stream,
                    runtime=active_runtime,
                    **_gdn_kwargs(base_gdn_library),
                )
        elif peer_prefill:
            compact_width = rows * num_k_heads * head_dim
            query_ptr = scratch.qkv.ptr
            key_ptr = query_ptr + compact_width * DType.FP32.itemsize
            value_ptr = key_ptr + compact_width * DType.FP32.itemsize
            qwen4_exp_gdn_peer_prefill_f32(
                scratch.conv.ptr,
                scratch.gate.ptr,
                scratch.alpha.ptr,
                scratch.beta.ptr,
                dt_bias_ptr,
                a_ptr,
                norm_weight_ptr,
                recurrent_state_ptr,
                query_ptr,
                key_ptr,
                value_ptr,
                scratch.core.ptr,
                rows,
                num_k_heads,
                num_v_heads,
                head_dim,
                head_dim,
                stream=stream,
                runtime=active_runtime,
                **_gdn_kwargs(base_gdn_library),
            )
        else:
            serial_prefill = qwen4_exp_gdn_prefill_f32
            backend = str(weights["attn_qkv"].backend)
            if qwen4_exp_gdn_register_prefill_selected(
                published=gdn_register_prefill, variant=prefill_variant,
                backend=backend, rows=rows, num_k_heads=num_k_heads,
                num_v_heads=num_v_heads, head_dim=head_dim,
            ):
                serial_key = _qwen4_exp_gdn_prefill_key(
                    KernelKey(backend, "gdn_recurrence_norm_gate", "f32_state",
                              GDN_PREFILL_PARENT_VARIANT),
                    rows=rows, num_k_heads=num_k_heads,
                    num_v_heads=num_v_heads, head_dim=head_dim,
                    variant=prefill_variant,
                )
                serial_prefill = resolve(
                    backend=serial_key.backend, layer=serial_key.layer,
                    quant=serial_key.quant, variant=serial_key.variant)
            serial_prefill(
                scratch.conv.ptr,
                scratch.gate.ptr,
                scratch.alpha.ptr,
                scratch.beta.ptr,
                dt_bias_ptr,
                a_ptr,
                norm_weight_ptr,
                recurrent_state_ptr,
                scratch.core.ptr,
                rows,
                num_k_heads,
                num_v_heads,
                head_dim,
                head_dim,
                stream=stream,
                runtime=active_runtime,
                **_gdn_kwargs(base_gdn_library),
            )
    if state_rows_capture and captured != {"conv", "recurrence"}:
        raise RuntimeError(
            "GDN state-row capture requested but this chunk ran "
            f"{sorted(captured) or 'no capturing owner'}")
    _prefill_projection(
        weights["ssm_out"],
        scratch.core.ptr,
        scratch.output.ptr,
        rows,
        core_width,
        hidden,
        activation_dtype=GGUF_ACTIVATION_F32,
        output_dtype=GGUF_OUTPUT_F32,
        stream=stream,
        runtime=active_runtime,
    )
    # The image of ``core`` lives in the shared wide F16 stage, which the next
    # staged conversion overwrites; retire the declaration with its one reader.
    invalidate_f16_mirror()
    return scratch.output


@dataclass
class Qwen4ExpTargetVerifyOutput:
    """Bounded request-owned rows<=8 storage for future target verification."""

    rows_capacity: int
    residual_rows: DeviceBuffer
    logits_rows: DeviceBuffer
    token_ids: DeviceBuffer
    head_scratch: Qwen4ExpGRScratch
    runtime: HipRuntime
    closed: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        rows: int,
        branches: int,
        hidden: int,
        low_rank: int,
        vocab: int,
        runtime: HipRuntime | None = None,
    ) -> "Qwen4ExpTargetVerifyOutput":
        capacity = int(rows)
        if not 1 <= capacity <= 8:
            raise ValueError("Qwen4Exp target verify rows must be in 1..8")
        if min(int(branches), int(hidden), int(low_rank), int(vocab)) <= 0:
            raise ValueError("Qwen4Exp target verify dimensions must be positive")
        active_runtime = runtime or get_hip_runtime()
        buffers: list[DeviceBuffer] = []
        head_scratch = None
        try:
            buffers = [
                malloc(capacity * branches * hidden * DType.BF16.itemsize, runtime=active_runtime),
                malloc(capacity * vocab * DType.FP32.itemsize, runtime=active_runtime),
                malloc(capacity * DType.INT64.itemsize, runtime=active_runtime),
            ]
            head_scratch = Qwen4ExpGRScratch.allocate(
                rows=capacity,
                branches=branches,
                hidden=hidden,
                low_rank=low_rank,
                runtime=active_runtime,
            )
        except Exception:
            if head_scratch is not None:
                head_scratch.close()
            for buffer in reversed(buffers):
                free(buffer, runtime=active_runtime)
            raise
        return cls(capacity, *buffers, head_scratch, active_runtime)

    @property
    def owned_buffers(self) -> Mapping[str, DeviceBuffer]:
        return MappingProxyType({
            "residual_rows": self.residual_rows,
            "logits_rows": self.logits_rows,
            "token_ids": self.token_ids,
        })

    @property
    def nbytes_by_owner(self) -> Mapping[str, int]:
        return MappingProxyType({
            name: buffer.nbytes for name, buffer in self.owned_buffers.items()
        })

    def require_rows(self, rows: int) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp target verify output is closed")
        count = int(rows)
        if not 1 <= count <= self.rows_capacity:
            raise ValueError(
                f"Qwen4Exp target verify rows must be in 1..{self.rows_capacity}"
            )

    def close(self) -> None:
        if self.closed:
            return
        self.head_scratch.close()
        for buffer in reversed(tuple(self.owned_buffers.values())):
            free(buffer, runtime=self.runtime)
        self.closed = True


def qwen4_exp_moe_graph_enabled(
    backend: str, explicit: bool | None = None
) -> bool:
    """Admit the captured c1 MoE decode section for ``backend``.

    ``explicit`` is the harness/test control: a caller that must compare the
    captured and eager profiles on one residency passes the arm it wants, and
    every other caller leaves it ``None`` so the backend package's own
    capability decides. There is deliberately no process env override; the
    retired ``HIPENGINE_QWEN4_EXP_MOE_GRAPH`` switch made a fixture's eager
    isolation silently inert once the read was gone.
    """

    if explicit is not None:
        return bool(explicit)
    return bool(backend_package_capability(backend, "QWEN4_EXP_MOE_GRAPH", False))


@dataclass(frozen=True)
class Qwen4ExpRunnerSnapshot:
    decode_state: Qwen4ExpDecodeStateSnapshot
    position: int
    ple_hash_states: Mapping[int, PLEHashState]


@dataclass
class Qwen4ExpRunnerDeviceTransaction:
    """One all-or-nothing device-state and cursor transaction."""

    decode_state: Qwen4ExpDecodeStateDeviceSnapshot
    position: int
    ple_hash_states: Mapping[int, PLEHashState]
    reusable_snapshot: bool = False
    committed: bool = False
    rolled_back: bool = False
    closed: bool = False

    def require_active(self) -> None:
        if self.committed or self.rolled_back or self.closed:
            raise RuntimeError("Qwen4Exp device transaction is already finalized")

    def close(self) -> None:
        if self.closed:
            return
        if not self.reusable_snapshot:
            self.decode_state.close()
        self.closed = True


@dataclass(frozen=True)
class Qwen4ExpTokenResult:
    token_id: int
    logits: np.ndarray | None
    hidden_seeds: np.ndarray | None = None
    native_sample: Any | None = None

    @property
    def hidden_seed(self) -> np.ndarray | None:
        if self.hidden_seeds is None:
            return None
        return self.hidden_seeds[-1]


@dataclass(frozen=True)
class Qwen4ExpTargetVerifyResult:
    token_ids: tuple[int, ...]
    logits: tuple[np.ndarray, ...] | None
    hidden_seeds: np.ndarray | None


@dataclass(frozen=True)
class Qwen4ExpTargetAcceptResult:
    verify: Qwen4ExpTargetVerifyResult
    accepted: int
    consumed: int
    replayed: bool


@dataclass(eq=False)
class Qwen4ExpPrefillWorkspace:
    """Own prefill storage independently of decode state and borrowed views."""

    config: Qwen4ExpGGUFConfig
    runtime: HipRuntime
    resident: Qwen4ExpResidentWeights | None
    backend: str | None
    max_sequence_length: int
    prefill_chunk_size: int
    gdn_prefill_scratch: Qwen4ExpGDNLayerScratch
    qsa_prefill_scratch: Qwen4ExpQSALayerScratch
    ple_prefill_scratch: Qwen4ExpPLEScratch
    qsa_prefill_metadata: Qwen4ExpQSAPrefillMetadata
    _prefill_buffers: list[DeviceBuffer] = field(default_factory=list)
    closed: bool = False

    @classmethod
    def allocate_scratch(cls, runner, chunk_size):
        cfg = runner.config
        rows = min(int(chunk_size), runner.max_sequence_length)
        if rows <= 0:
            raise ValueError("prefill workspace chunk must be positive")
        owners = []
        try:
            gdn = Qwen4ExpGDNLayerScratch.allocate(
                rows=rows, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
                low_rank=cfg.residual_low_rank,
                qkv_width=2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size,
                core_width=cfg.gdn_inner_size, scalar_width=cfg.gdn_time_step_rank,
                ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count,
                top_k=cfg.expert_used_count, runtime=runner.runtime)
            owners.append(gdn)
            qsa = Qwen4ExpQSALayerScratch.allocate(
                rows=rows, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
                low_rank=cfg.residual_low_rank, query_heads=cfg.attention_head_count,
                kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length,
                ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count,
                top_k=cfg.expert_used_count, index_heads=cfg.indexer_head_count,
                index_dim=cfg.indexer_key_length, runtime=runner.runtime)
            owners.append(qsa)
            ple = Qwen4ExpPLEScratch.allocate(
                rows=rows, branches=cfg.residual_branch_count,
                hidden=cfg.hidden_size, runtime=runner.runtime)
            owners.append(ple)
            metadata = Qwen4ExpQSAPrefillMetadata.allocate(
                runner.attention_states[0], rows=rows,
                selection_capacity=cfg.qsa_dense_equivalent_max_tokens,
                score_blocks=(runner.max_sequence_length + cfg.qsa_compression_ratio - 1)
                // cfg.qsa_compression_ratio)
            owners.append(metadata)
            return cls(cfg, runner.runtime, getattr(runner, "resident", None),
                       getattr(runner, "backend", None), runner.max_sequence_length,
                       int(chunk_size), gdn, qsa, ple, metadata)
        except BaseException:
            for owner in reversed(owners):
                owner.close()
            raise

    def allocate_inputs(self):
        if self.closed or self._prefill_buffers:
            raise RuntimeError("prefill inputs already allocated or owner closed")
        cfg = self.config
        rows = min(self.prefill_chunk_size, self.max_sequence_length)
        try:
            for nbytes in (
                rows * np.dtype(np.int64).itemsize,
                rows * cfg.hidden_size * DType.BF16.itemsize,
                rows * cfg.hidden_size * DType.FP32.itemsize,
                rows * cfg.residual_branch_count * cfg.hidden_size * DType.BF16.itemsize,
                3 * rows * np.dtype(np.int64).itemsize,
            ):
                self._prefill_buffers.append(malloc(nbytes, runtime=self.runtime))
        except BaseException:
            self.close_inputs()
            raise

    def close_inputs(self):
        for buffer in reversed(self._prefill_buffers):
            free(buffer, runtime=self.runtime)
        self._prefill_buffers.clear()

    def close(self):
        if self.closed:
            return
        self.close_inputs()
        for owner in (self.qsa_prefill_metadata, self.ple_prefill_scratch,
                      self.qsa_prefill_scratch, self.gdn_prefill_scratch):
            owner.close()
        self.closed = True


def _q8_wmma_weight_filter(
    scope: Q8WMMALayerScope,
):
    """Build the route's weight filter from the same scope the memo sees."""

    layers = scope.layers

    def select(weight: GGUFDeviceWeight) -> bool:
        if layers is None:
            return True
        parts = weight.spec.slot_path.split(".")
        return bool(
            weight.spec.quant_key == "gguf_q8_0"
            and len(parts) >= 3
            and parts[0] == "layers"
            and int(parts[1]) in layers
        )

    return select


@contextlib.contextmanager
def gguf_wmma_prefill(owner: Any, enabled: bool | None):
    """Bind generic WMMA enablement on one owner, restoring absent attributes."""
    missing = object()
    targets = [owner]
    current = getattr(owner, 'runner', None)
    if current is not None and current is not owner:
        targets.append(current)
    prior = [(target, getattr(target, 'gguf_wmma_prefill_enabled', missing))
             for target in targets]
    try:
        for target in targets:
            target.gguf_wmma_prefill_enabled = None if enabled is None else bool(enabled)
        yield
    finally:
        for target, previous in prior:
            if previous is missing:
                delattr(target, 'gguf_wmma_prefill_enabled')
            else:
                target.gguf_wmma_prefill_enabled = previous


@contextlib.contextmanager
def _q8_wmma_scope_sessions(scope: Q8WMMALayerScope, owner: Any = None):
    """Bind the Q8 scope, generic owner enablement and matching weight filter."""

    enabled = getattr(owner, 'gguf_wmma_prefill_enabled', None)
    with (
        q8_wmma_layer_scope_session(scope),
        contextlib.nullcontext() if enabled is None else wmma_prefill_session(
            True if not scope.is_empty else enabled),
        wmma_prefill_weight_filter_session(
            None if scope.is_empty else _q8_wmma_weight_filter(scope)
        ),
    ):
        yield


class Qwen4ExpGGUFResidentModelRunner:
    """Strict c1 text runner for the complete 48-layer Qwen4Exp target."""

    # The execution-profile binder publishes DP-2's lane decision here, per
    # runner; an unbound runner keeps the parent route. This is the request's
    # own decision, not the effective one: a diagnostic scope may outrank it.
    mixed_taps = None
    # Of a prompt with images: their rows, the places of its tokens for the rotation, and what a later token's place
    # differs from its position by. ``read_images`` sets them.
    prompt_images: Any | None = None
    prompt_rope: np.ndarray | None = None
    rope_shift = 0
    kv_storage: str = "bf16"
    dense_f16_pair_enabled: bool = False
    dense_f16_gemm_variants: tuple[tuple[str, str], ...] = ()
    dense_small_n_enabled: bool | None = None
    dense_unpack_enabled: bool = False
    dense_wide_tail_variant: str | None = None
    # Same shape for the Q8 MMQ lane: the profile publishes which variant
    # siblings this runner's prefill may select. Publication is independent of
    # the MMQ parent owner, so a diagnostic that binds the parent on after the
    # binder still gets the children the production plan selected.
    dense_mmq_token64_enabled: bool = False
    dense_mmq_raw_vector_enabled: bool = False
    dense_mmq_vec4_enabled: bool = False
    # The Q4 DP4A decode pair is the owning runner's decision. ``None`` is the
    # unbound/direct state, where the historical process keys remain the
    # fallback; a bound pair never reads them. The empty layer scope keeps its
    # historical meaning: every layer.
    q4_dp4a_decode_enabled: bool | None = None
    q4_dp4a_decode_layers: frozenset[int] | None = None
    # The production grouped-MoE prefill gate is the owning runner's decision.
    # ``None`` is the unbound/direct state, where the historical process key
    # remains the fallback; a bound decision never reads it. The row>=16 guard
    # and the layer capability check stay at the dispatch consumer.
    production_moe_prefill_enabled: bool | None = None
    # The router-logit producer is the owning runner's plan decision. ``None``
    # keeps the exact tile4 parent, and a named value selects that registered
    # producer; gate arms bind it on the runner they measure.
    router_producer_variant: str | None = None
    # The Q8 MMQ prefill workspace is the owning runner's decision. ``None`` is
    # the unbound/direct state, where the historical process key remains the
    # fallback; a bound decision never reads it. Resource preparation stays an
    # explicit ``configure_mmq_prefill_resources()`` call.
    q8_mmq_prefill_enabled: bool | None = None
    # The same choice controls sidecar preparation and prefill session entry.
    q8_mmq_prepack_enabled: bool | None = None
    q8_mmq_f32_planes: int | None = None
    # The f16 WMMA dense-Q8 layer scope is the owning runner's decision. An
    # empty Q8WMMALayerScope means every layer; ``None`` uses the explicit
    # session scope, or the same all-layer scope without a session.
    q8_wmma_layer_scope: Q8WMMALayerScope | None = None
    gguf_wmma_prefill_enabled: bool | None = None
    qsa_flash_prefill_policy: QSAFlashPrefillPolicy | None = None
    # None preserves unbound environment diagnostics until the binder migrates.
    q8_dense_wide_policy: Q8DenseWidePolicy | None = None
    raw_prefill_policy: RawPrefillPolicy | None = None
    q8_dpp_reduction_enabled: bool | None = None
    expert_grid_policy: ExpertGridPolicy | None = None
    # H256 QSA prefill head grouping, published from the plan's own selection
    # ("quad" on the UD lane). "pair" is diagnostic-only and never published; an
    # unbound runner keeps the single-head parent.
    qsa_prefill_head_mode: str = "parent"
    qsa_wmma_enabled: bool = False
    qsa_h256_prefill_mode: str = "parent"
    # QSA chunk selection owner: True runs the batched score/top-k/expand path,
    # False the strict per-row fallback. The prefill chunk path is its only
    # reader and forwards it to the token mixer, so a diagnostic binds the
    # fallback on the one runner it measures.
    qsa_batched_selection: bool = True
    # QSA H128 sparse-attention owner: True runs the wave32 paged kernels (the
    # decode dispatch and the prefill rows fallback below the H256 wave-prefill
    # owner), the promoted production arithmetic for head_dim 128; False keeps
    # the wave64 parents, which stay the registered strict fallback. The
    # geometry guard stays dispatch-time and the H256 owners keep their own
    # preemption. Both the c1 decode path and the prefill chunk path forward it,
    # so a diagnostic binds the parent on the one runner it measures.
    qsa_wave32: bool = True
    # QSA ordered sparse-decode prerequisite, published by the profile binder
    # from the plan's own c1 H256 indexed sparse decode row: True on a
    # production plan, False on every plan that keeps the non-ordered sparse
    # decode owner. The dispatch-time selector keeps the H256 guard, and the
    # ordered-v2 leaf below it stays independent. A diagnostic scope may
    # outrank it.
    qsa_ordered_decode: bool = False
    # QSA ordered-v2 sparse decode, published by the profile binder from the
    # plan's own c1 H256 indexed sparse decode row: True on a production plan,
    # False on every plan that keeps the ordered v1 parent. The dispatch-time
    # selector keeps the ordered prerequisite, H256 and 1..4096 guards. A
    # diagnostic scope may outrank it.
    qsa_ordered_decode_v2: bool = False
    # Scalar D128 decode choice from the manifest; batch indexed decode is separate.
    gdn_decode_rowsplit: bool = False
    # GDN serial-prefill owner, published by the profile binder from the plan's
    # own selection: the narrow checked-index leaf on the UD lane, the wide
    # wave-norm leaf where that admission applies, and None (the register
    # parent) everywhere else. A diagnostic scope may outrank it.
    gdn_prefill_variant: str | None = None
    gdn_register_prefill: bool = False
    # GDN columnwarp enablement gate, published by the profile binder as a
    # request-local decision instead of a process-wide switch. ``False`` (an
    # unbound runner, strict, and every plan that falls back to the strict
    # binder) keeps the serial strict owners; ``True`` admits the tiled branch
    # on the binding D128 shape and the separate
    # owning runner's GDN columnwarp layer scope. The prefill chunk
    # path is its only reader: decode runs one row and the batch GDN mixer is
    # decode-only, so neither reads it. A diagnostic scope binds this field on
    # the one runner it measures; a fresh runner or a serving clone inherits the
    # published value, never that binding.
    gdn_colwarps_prefill: bool = False
    # None preserves the unbound diagnostic environment until profile publication.
    gdn_colwarps_layers: str | None = None
    # GDN tile-16 prefill owner inside the columnwarp gate, for the binding
    # Hk16/Hv48/D128 envelope. True on every runner the profile constructs, and
    # the prefill chunk path is its only reader: decode runs one row, and the
    # batch GDN mixer is decode-only. A diagnostic scope binds the columnwarp
    # parent on the one runner it measures; a fresh runner or a serving clone
    # inherits this default, never that binding.
    gdn_tile16_prefill: bool = True
    # GDN tile-16 prefill owner inside that gate: the plan publishes which
    # registered recurrence leaf serves the chunk (the multi-column owner on
    # every plan that keeps the gate open, the f16-route plan's own tiled
    # composition row on the UD lane), and ``None`` keeps the directly imported
    # tile-16 parent, which is what every strict bind publishes. Like the
    # admission decision above, the prefill chunk path is its only reader: a
    # decode row and the batch GDN mixer never reach it. A diagnostic scope
    # binds this field on the one runner it measures; a fresh runner or a
    # serving clone inherits the published value, never that binding.
    gdn_tile16_variant: str | None = None
    # GDN peer prefill owner's layer scope, published by the profile binder as a
    # request-local decision rather than a process-wide switch. ``None`` (an
    # unbound runner, strict, and every plan that falls back to the strict
    # binder) binds the serial sigmoid owners; a scope string such as the
    # certified layers 35-47 lets the peer owner take those layers inside the
    # prefill chunk path. Decode runs one row and the batch GDN mixer is
    # decode-only, so neither reads it. A diagnostic scope binds this field on
    # the one runner it measures; a fresh runner or a serving clone inherits the
    # published value, never that binding.
    gdn_peer_prefill_layers: str | None = None
    # GDN conv prefill owner: True runs the exact bulk conv for chunks wider
    # than one row, False the per-row serial fallback. Decode always runs the
    # decode conv kernel. The prefill chunk path is its only reader and forwards
    # it to the token mixer, so a diagnostic binds the serial arm on the one
    # runner it measures.
    gdn_exact_bulk_conv: bool = True
    # Q5_1 exact grouped down gate, published by the profile binder for every
    # plan: True runs the exact grouped Q5_1 down chain on each multi-row
    # prefill chunk, and False skips that chain so the dispatch falls through to
    # the sorted/WMMA owners below it. It is the chain's own gate, so every Q5_1
    # ladder rung inside it is unreachable while it is closed. Decode never
    # selects the chain. A diagnostic scope may outrank it.
    q51_exact_grouped_down: bool = True
    # Q5_1 F16 WMMA down owner admission, published off by the profile binder for
    # every plan: it is the down-only MX-1 diagnostic below the exact grouped
    # Q5_1 down chain, and the production grouped MoE route admits that owner on
    # the Q5K gate/up window by itself. The dispatch ORs the two, so this field
    # only widens the route to chunks the production route does not own. Decode
    # never reaches the production term, so a decode capture that ran this owner
    # is keyed on it. A diagnostic scope may outrank it.
    q51_wmma_down: bool = False
    # Manifest-derived routed-expert selection; unbound runners keep the parent.
    routed_f16_enabled: bool = False
    # Production-only persistent work queue for the routed F16 down owner;
    # strict/fast keep the static tile grid.
    routed_f16_work_queue: bool = False
    moe_decode_warp: frozenset[str] = frozenset()
    # Q4_K exact grouped gate/up gate and its `_ALL` joint term, published by the
    # profile binder for every plan: the chain runs on every Q4_K/Q4_K multi-row
    # chunk unless an arm closes the gate, and `_ALL` only narrows it to chunks
    # the exact grouped Q5_1 down chain already owns. Closing the gate is the
    # route to the plain-iu8 and F16 compact gate/up owners below the chain.
    q4_exact_grouped_gate: bool = True
    q4_exact_grouped_all: bool = True
    # Q5_1 out8 fallback selection, published by the profile binder for every
    # plan: True runs the out8 rowbatch8 owner as the exact grouped Q5_1 down
    # chain's non-expertgrid fallback, and False keeps the output1 rowbatch8
    # base. It is one rung: the exact expert-grid family above it keeps its own
    # out8 variants, and the pair2/fold rungs below it replace the variant
    # either way. A diagnostic scope may outrank it.
    q51_out8: bool = True
    # Q4 out4 fallback selection, published by the profile binder for every
    # plan: True runs the out4 rowbatch8 owner as the exact grouped Q4_K gate/up
    # chain's non-expertgrid fallback, and False keeps the strict rowbatch8 base.
    # It is one rung: the expert-grid family above it keeps its own out4 variant
    # and the pair2/bundle preemptors inside it, and the iu8 chain above that is
    # unaffected. A diagnostic scope may outrank it.
    q4_out4: bool = True
    q4_bundle_prefill: bool = False
    iq_grouped_prefill_enabled: bool = False
    q4_pair_prefill: bool = False
    q8_wave_scale_prefill: bool = False
    verify_gr_decode_rows: bool = False
    verify_q5k_gate: bool = False
    gr_wave_scale: bool = False
    # The GR-up wide tile is the owning runner's plan decision: the F16 route
    # composition publishes it on, and every other plan publishes the fused
    # exact parent. The ``WIDE_MIXER_ROWS`` and low_rank%64==0 guards stay at the dispatch
    # consumer, so a published route never widens below them, and a diagnostic
    # arm binds this field on the runner it measures.
    gr_wide: bool = False
    # GR-up DPP reduction, published by the profile binder from the plan's own
    # ``qwen4exp_rows_gt256_gr_up`` row: True on the plan that selects the exact
    # DPP sibling, False on every plan that keeps the wave-scale owner. The
    # dispatch-time selector keeps the ``WIDE_MIXER_ROWS``/branch==4 guards, preempts the
    # wave-scale owner only when both are published, and falls back DPP ->
    # wave-scale -> fused exact parent. A diagnostic scope may outrank it.
    gr_dpp_reduction: bool = False
    # None preserves legacy direct-call inputs until profile publication.
    gr_iu8_policy: GRIU8Policy | None = None
    # The compact F16 Q4_K dual gate/up tile pair, published 16/16 by the
    # profile binder for every plan and ``None`` (the dispatch heuristic) on an
    # unbound runner: M is 64 from 512 rows up and 16 below, N is 16. The pair
    # only shapes that fallback owner's launch below the exact grouped Q4_K
    # chain and the iu8 owner. Multi-row batch capture identity includes the
    # pair. A diagnostic scope may outrank the publication.
    q4_tile_m: int | None = None
    q4_tile_n: int | None = None
    # The Q8_0 dense WMMA prefill tile pair, published (64, 32) by the profile
    # binder and ``None`` on an unbound runner (the arch heuristic). It is bound
    # around each execution entry that can reach that family, so a co-resident
    # model in the same process keeps its own default. A diagnostic arm rebinds
    # it on the runner it measures.
    q8_wmma_tiles: tuple[int, int] | None = None
    # Q5_1 down M1 selection, published by the profile binder for the exact
    # grouped Q5_1 down chain's small-chunk scope: True on a production plan,
    # False on every plan that keeps the preceding expertgrid64 owner. The
    # pair2/fold ladder above it preempts it at rows>=64, and the exact expert
    # grid gate still decides whether that family is selected at all. A
    # diagnostic scope may outrank it.
    q51_down_m1: bool = False
    # Pair2 selection is profile-owned; rows, input width and registry
    # capability still guard the selected variant at dispatch.
    q51_pair_prefill: bool = False
    # Q5_1 fold128 selection, published by the profile binder for the grouped
    # pair2 chain's rows>=64 scope: True on a production plan, False on every
    # plan that keeps the pair2 parent. It is the parent of the folded-pair,
    # register-cache and row-publish siblings, so each of those plans reads the
    # variant this selects. A diagnostic scope may outrank it.
    q51_fold128_prefill: bool = False
    # Q5_1 folded-pair selection, published by the profile binder for the
    # fold128 ladder's rows>=512 scope: True on a production plan, False on
    # every plan that keeps the fold128 parent. A diagnostic scope may outrank
    # it.
    q51_fold_pair_prefill: bool = False
    # Q5_1 register-cache fallback selection, published by the profile binder for
    # the rows>=512 K640 grouped Q5_1 down scope: True on a production plan,
    # False on every plan that keeps the folded-pair parent. It is the parent of
    # the row-publish sibling, so a plan that publishes row-publish replaces the
    # leaf this selects. A diagnostic scope may outrank it.
    q51_register_cache: bool = False
    # Q5_1 row-publish selection, published by the profile binder from the plan's
    # own rows>=512 K640 row: True where that plan declares the row-publish
    # sibling of the register-cache prefill owner, False on every plan that
    # keeps the parent. A diagnostic scope may outrank it.
    q51_row_publish: bool = False
    # PF-1 fork-b grouped Q8_0 down selection, published by the profile binder
    # for the sorted chain's Q8_0 down scope: True on a production plan, False
    # on every plan that keeps the strict per-expert selected gemv. A plan that
    # binds the Q8_0 WMMA down owner preempts it, so it is inert there. A
    # diagnostic scope may outrank it.
    forkb_grouped_down: bool = False
    # Q8_0 down row4 selection, published by the profile binder for the sorted
    # grouped chain's rows>=512 scope: True on a production plan, False on every
    # plan that keeps the sorted parent. It is the parent of the bundle and
    # register siblings, which read the variant it selects. A diagnostic scope
    # may outrank it.
    q8_down_row4_prefill: bool = False
    # Q5_K token-major gate/up row4, published by the profile binder.
    q5k_row4_prefill: bool = False
    selected_down_decode_pack8: frozenset[str] = frozenset()
    # Q8_0 down bundle selection, published by the profile binder for the row4
    # ladder's rows>=512 scope: True on a production plan, False on every plan
    # that keeps the row4 parent. The register sibling downstream replaces it in
    # turn. A diagnostic scope may outrank it.
    q8_down_bundle_prefill: bool = False
    # Q8_0 down register selection, published by the profile binder for the
    # rows>=512 K640 Q8_0 expert-down scope: True on a production plan, False on
    # every plan that keeps the row4 bundle parent. The sorted grouped chain and
    # the token-major mapped path both read it. A diagnostic scope may outrank
    # it.
    q8_down_register: bool = False
    # Q8_0 token-major mapped down owner, published by the profile binder for
    # the rows>=512 scope: True on a production plan, False on every plan that
    # keeps the token-major parent. It admits the row4 bundle leaf only when the
    # current call built the Q5_K row4 map. A diagnostic scope may outrank it.
    q8_mapped_down: bool = False
    # Grouped Q8_0 expert-down owner, published by the profile binder: the
    # guarded block-scale leaf on the production plan, the unguarded WMMA parent
    # on every plan that keeps it. A diagnostic scope may outrank it.
    q8_down_variant: str | None = None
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
    bounded_kv_reset: bool = True

    def __init__(
        self,
        resident: Qwen4ExpResidentWeights,
        *,
        max_sequence_length: int = 2_051,
        prefill_chunk_size: int = 512,
        backend: str = "hip_gfx1151",
        runtime: HipRuntime | None = None,
        moe_graph_enabled: bool | None = None,
        bounded_kv_reset: bool | None = None,
        q4_dp4a_decode_enabled: bool | None = None,
        q4_dp4a_decode_layers: frozenset[int] | None = None,
        production_moe_prefill_enabled: bool | None = None,
        router_producer_variant: str | None = None,
        q8_mmq_prefill_enabled: bool | None = None,
        q8_selected_down_enabled: bool | None = None,
        q4_iu8_prefill_enabled: bool | None = None,
        q4_iu8_layers: str | None = None,
        q4_iu8_planes: int | None = None,
        q4_iu8_risk_mult: float | None = None,
        q5k_iu8_risk_mult: float | None = None,
        q51_iu8_risk_mult: float | None = None,
        q4_iu8_exact_enabled: bool | None = None,
        q51_iu8_exact_enabled: bool | None = None,
        q5k_iu8_exact_enabled: bool | None = None,
        gr_iu8_policy: GRIU8Policy | None = None,
        q8_mmq_prepack_enabled: bool | None = None,
        q8_mmq_f32_planes: int | None = None,
        q8_wmma_layer_scope: Q8WMMALayerScope | None = None,
        gguf_wmma_prefill_enabled: bool | None = None,
        qsa_flash_prefill_policy: QSAFlashPrefillPolicy | None = None,
        q8_dense_wide_policy: Q8DenseWidePolicy | None = None,
        raw_prefill_policy: RawPrefillPolicy | None = None,
        q8_dpp_reduction_enabled: bool | None = None,
        expert_grid_policy: ExpertGridPolicy | None = None,
        kv_storage: str = "bf16",
    ) -> None:
        self.resident = resident
        self.config = resident.plan.config
        self.backend = str(backend)
        self.bounded_kv_reset = (
            _qwen4_exp_bounded_kv_reset_enabled()
            if bounded_kv_reset is None else bool(bounded_kv_reset)
        )
        self.q4_dp4a_decode_enabled = q4_dp4a_decode_enabled
        self.q4_dp4a_decode_layers = (
            None
            if q4_dp4a_decode_layers is None
            else frozenset(q4_dp4a_decode_layers)
        )
        self.production_moe_prefill_enabled = production_moe_prefill_enabled
        self.router_producer_variant = router_producer_variant
        self.q8_mmq_prefill_enabled = q8_mmq_prefill_enabled
        self.q8_selected_down_enabled = q8_selected_down_enabled
        self.q4_iu8_prefill_enabled = q4_iu8_prefill_enabled
        self.q4_iu8_layers = q4_iu8_layers
        self.q4_iu8_planes = q4_iu8_planes
        self.q4_iu8_risk_mult = q4_iu8_risk_mult
        self.q5k_iu8_risk_mult = q5k_iu8_risk_mult
        self.q51_iu8_risk_mult = q51_iu8_risk_mult
        self.q4_iu8_exact_enabled = q4_iu8_exact_enabled
        self.q51_iu8_exact_enabled = q51_iu8_exact_enabled
        self.q5k_iu8_exact_enabled = q5k_iu8_exact_enabled
        self.gr_iu8_policy = gr_iu8_policy
        self.q8_mmq_prepack_enabled = q8_mmq_prepack_enabled
        self.q8_mmq_f32_planes = q8_mmq_f32_planes
        self.q8_wmma_layer_scope = q8_wmma_layer_scope
        self.gguf_wmma_prefill_enabled = gguf_wmma_prefill_enabled
        self.qsa_flash_prefill_policy = qsa_flash_prefill_policy
        self.q8_dense_wide_policy = q8_dense_wide_policy
        self.raw_prefill_policy = raw_prefill_policy
        self.q8_dpp_reduction_enabled = q8_dpp_reduction_enabled
        self.expert_grid_policy = expert_grid_policy
        if not 0 < int(max_sequence_length) <= self.config.context_length:
            raise ValueError(
                "Qwen4Exp runner max_sequence_length must be in "
                f"1..{self.config.context_length}"
            )
        self.runtime = runtime or get_hip_runtime()
        # R7 wrapper-host route: populate the PLE table into page cache so
        # decode-step row gathers hit warm pages instead of storage faults
        # (measured 1.4-27.7 ms/step cold, case-dependent). Pure cache hint.
        # ``sync`` keeps the historical opt-in blocking sweep; ``bg`` starts
        # a bounded explicit-read worker after load and gates on available
        # memory (table bytes + 8 GiB headroom) so constrained hosts skip it.
        # The 28.8 GB page-cache residency still requires the memory gate on
        # shared hosts; short-lived runners cancel/join the worker on close.
        self.ple_page_cache_warm_mode = qwen4_exp_ple_warm_mode()
        ple_table = self.resident.ple_table
        if self.ple_page_cache_warm_mode == "sync" and hasattr(ple_table, "warm_page_cache"):
            ple_table.warm_page_cache()
            self.ple_page_cache_warm = (
                ple_table.page_cache_warm_status()
                if hasattr(ple_table, "page_cache_warm_status") else {}
            )
        elif self.ple_page_cache_warm_mode == "bg" and hasattr(
            ple_table, "start_background_warm_page_cache"
        ):
            self.ple_page_cache_warm = ple_table.start_background_warm_page_cache()
        else:
            status = getattr(ple_table, "page_cache_warm_status", None)
            self.ple_page_cache_warm = status() if callable(status) else {}
        self.max_sequence_length = int(max_sequence_length)
        self.kv_storage = str(kv_storage)
        self.prefill_chunk_size = int(prefill_chunk_size)
        if self.prefill_chunk_size <= 0:
            raise ValueError("Qwen4Exp prefill_chunk_size must be positive")
        load_backend_kernel_package(self.backend)
        require_kv_storage(self.backend, self.kv_storage)
        self.rebind_resident_weights()
        self.state: Qwen4ExpDecodeState | None = None
        self.gdn_scratch: Qwen4ExpGDNLayerScratch | None = None
        self.qsa_scratch: Qwen4ExpQSALayerScratch | None = None
        self.ple_scratch: Qwen4ExpPLEScratch | None = None
        self.head_scratch: Qwen4ExpGRScratch | None = None
        self._target_verify_output: Qwen4ExpTargetVerifyOutput | None = None
        self._device_transaction_snapshot: Qwen4ExpDecodeStateDeviceSnapshot | None = None
        self._device_transaction_lease = False
        # Batched verify with per-row state capture (MTP): device buffers sized
        # for the largest block seen, and the block awaiting its commit.
        self._verify_replay = None
        self._verify_rows_buffers: dict[str, DeviceBuffer] = {}
        self._verify_rows_capacity = 0
        self._verify_rows_replay = False
        self._pending_verify_block: tuple[Any, ...] | None = None
        self._pending_verify_replay = False
        self.gdn_prefill_scratch: Qwen4ExpGDNLayerScratch | None = None
        self.qsa_prefill_scratch: Qwen4ExpQSALayerScratch | None = None
        self.ple_prefill_scratch: Qwen4ExpPLEScratch | None = None
        self.qsa_prefill_metadata: Qwen4ExpQSAPrefillMetadata | None = None
        self.attention_states: tuple[Qwen4ExpDenseAttentionState, ...] = ()
        self.index_states: tuple[Qwen4ExpQSAIndexDeviceState, ...] = ()
        self._buffers: list[DeviceBuffer] = []
        self._prefill_buffers: list[DeviceBuffer] = []
        self._prefill_workspaces: list[Qwen4ExpPrefillWorkspace] = []
        self._q8_mmq_weight_sidecars = None
        self._ple_hash_states: dict[int, PLEHashState] = {}
        self.moe_graph_cache: MoeGraphCache | None = None
        self.position = 0
        self.closed = False
        try:
            self._allocate()
            self.moe_graph_cache = MoeGraphCache(
                self.runtime,
                enabled=qwen4_exp_moe_graph_enabled(
                    self.backend, moe_graph_enabled
                ),
            )
            layer_graph_override = os.environ.get(
                "HIPENGINE_QWEN4_EXP_LAYER_GRAPHS"
            )
            layer_graph_enabled = bool(
                backend_package_capability(
                    self.backend, "QWEN4_EXP_LAYER_GRAPHS", False
                )
                if layer_graph_override is None
                else layer_graph_override not in {"", "0", "false", "False"}
            )
            self.layer_graph_cache: MoeGraphCache | None = MoeGraphCache(
                self.runtime, enabled=layer_graph_enabled
            )
        except Exception:
            self.close()
            raise

    def _allocate(self) -> None:
        cfg = self.config
        qkv_width = 2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size
        self.state = Qwen4ExpDecodeState.allocate(
            gdn_layers=cfg.layer_types.count("gdn"),
            gdn_value_heads=cfg.gdn_time_step_rank,
            gdn_head_dim=cfg.gdn_state_size,
            gdn_conv_channels=qkv_width,
            gdn_conv_kernel=cfg.gdn_conv_kernel,
            residual_branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            ple_conv_kernel=cfg.ple_conv_kernel,
            ple_dilation=cfg.ple_ngram_size,
            runtime=self.runtime,
        )
        self.gdn_scratch = Qwen4ExpGDNLayerScratch.allocate(
            rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank, qkv_width=qkv_width,
            core_width=cfg.gdn_inner_size, scalar_width=cfg.gdn_time_step_rank,
            ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count,
            top_k=cfg.expert_used_count, runtime=self.runtime,
        )
        self.qsa_scratch = Qwen4ExpQSALayerScratch.allocate(
            rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank, query_heads=cfg.attention_head_count,
            kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length,
            ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count,
            top_k=cfg.expert_used_count, index_heads=cfg.indexer_head_count,
            index_dim=cfg.indexer_key_length, runtime=self.runtime,
        )
        self.qsa_scratch.qsa.ordered_attention_scratch(
            query_heads=cfg.attention_head_count,
            selected_count=cfg.qsa_dense_equivalent_max_tokens,
        )
        self.ple_scratch = Qwen4ExpPLEScratch.allocate(
            rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            runtime=self.runtime,
        )
        self.head_scratch = Qwen4ExpGRScratch.allocate(
            rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank, runtime=self.runtime,
        )
        self._batched_position = _qwen4_exp_batched_position_enabled()
        self._shared_position_context: DeviceBuffer | None = None
        self._shared_position_context_host: np.ndarray | None = None
        if self._batched_position:
            state_count = cfg.layer_types.count("qsa")
            # One interleaved [position, context] int64 pair per QSA state; a
            # single blocking H2D copy per decode step replaces the 24
            # per-layer set_position copies (R7 wrapper-host screen).
            self._shared_position_context = malloc(
                2 * state_count * DType.INT64.itemsize, runtime=self.runtime
            )
            self._shared_position_context_host = np.zeros(
                2 * state_count, dtype=np.int64
            )
            self._shared_position_context_host[1::2] = 1
            copy_host_array_to_device(
                self._shared_position_context,
                self._shared_position_context_host,
                runtime=self.runtime,
            )
        self.attention_states = tuple(
            Qwen4ExpDenseAttentionState.allocate(
                max_positions=self.max_sequence_length,
                block_size=256,
                kv_heads=cfg.attention_kv_head_count,
                head_dim=cfg.attention_key_length,
                runtime=self.runtime,
                kv_storage=self.kv_storage,
                position_view=(
                    DeviceBuffer(
                        self._shared_position_context.ptr + 16 * index,
                        DType.INT64.itemsize,
                    )
                    if self._batched_position
                    else None
                ),
                context_view=(
                    DeviceBuffer(
                        self._shared_position_context.ptr + 16 * index + 8,
                        DType.INT64.itemsize,
                    )
                    if self._batched_position
                    else None
                ),
            )
            for index in range(cfg.layer_types.count("qsa"))
        )
        self.index_states = tuple(
            Qwen4ExpQSAIndexDeviceState.allocate(
                attention_state=attention,
                index_heads=cfg.indexer_head_count,
                index_dim=cfg.indexer_key_length,
                compression_ratio=cfg.qsa_compression_ratio,
                block_budget=cfg.qsa_block_budget,
                runtime=self.runtime,
            )
            for attention in self.attention_states
        )
        workspace = Qwen4ExpPrefillWorkspace.allocate_scratch(self, self.prefill_chunk_size)
        self._prefill_workspaces = [workspace]
        self.gdn_prefill_scratch = workspace.gdn_prefill_scratch
        self.qsa_prefill_scratch = workspace.qsa_prefill_scratch
        self.ple_prefill_scratch = workspace.ple_prefill_scratch
        self.qsa_prefill_metadata = workspace.qsa_prefill_metadata
        argmax_blocks = lm_head_argmax_stage1_blocks(cfg.vocab_size, threads=256)
        for nbytes in (
            np.dtype(np.int64).itemsize,
            cfg.hidden_size * 2,
            cfg.hidden_size * 4,
            cfg.vocab_size * 4,
            cfg.residual_width * DType.BF16.itemsize,
            3 * np.dtype(np.int64).itemsize,
            argmax_blocks * DType.FP32.itemsize,
            argmax_blocks * DType.INT64.itemsize,
            DType.FP32.itemsize,
        ):
            self._buffers.append(malloc(nbytes, runtime=self.runtime))
        # Keep primary input allocations after decode I/O, preserving allocation order.
        workspace.allocate_inputs()
        self._prefill_buffers = workspace._prefill_buffers
        self._q8_mmq_policy = None
        self._q8_mmq_library = None
        self._q8_mmq_buffers: tuple[DeviceBuffer, ...] = ()
        self._configure_q8_mmq_prefill_resources()
        self._configure_q8_mmq_weight_sidecars()

    def _wide_f16_activation_context(self):
        """Bind stable runner-owned staging only during chunked prefill.

        All consumers enqueue on the prefill stream. Each launch overwrites
        the scratch only after the previous consumer, so no input cache or
        cross-request invalidation is needed. The original workspace capacity
        bounds the allocation even while a smaller prefill owner is borrowed.
        """
        self._require_open()
        # Qualified against the production F32-input owner; retain an opt-out.
        if not resolve_q8_dense_wide_policy(self).enabled or not wide_f16_activation_enabled(True):
            return self._wide_f16_pair_scopes(
                wide_f16_activation_session(False), enabled=False)
        buffer = getattr(self, "_wide_f16_activation_buffer", None)
        if buffer is None:
            nbytes = qwen4_exp_wide_f16_activation_nbytes(
                self.config, context_tokens=self.max_sequence_length,
                prefill_chunk_size=self._prefill_workspaces[0].prefill_chunk_size)
            buffer = malloc(nbytes, runtime=self.runtime)
            self._buffers.append(buffer)
            self._wide_f16_activation_buffer = buffer
        return self._wide_f16_pair_scopes(
            wide_f16_activation_session(
                workspace_ptr=buffer.ptr, workspace_nbytes=buffer.nbytes,
                pack_nbytes=wide_q8_pack_nbytes(
                    self.config, context_tokens=self.max_sequence_length,
                    prefill_chunk_size=self._prefill_workspaces[0].prefill_chunk_size),
                streamk_nbytes=wide_q8_streamk_nbytes(
                    self.config, context_tokens=self.max_sequence_length,
                    prefill_chunk_size=self._prefill_workspaces[0].prefill_chunk_size)),
            enabled=bool(self.dense_f16_pair_enabled),
        )

    def _dense_unpack_storage(self) -> tuple[int, int]:
        """The runner's storage for one unpacked weight, or zeros without the route."""

        if not self.dense_unpack_enabled or not is_registered(
                KernelKey(self.backend, "linear", "gguf_q6_k", DENSE_UNPACK_VARIANT)):
            return 0, 0
        buffer = getattr(self, "_dense_unpack_buffer", None)
        if buffer is None:
            buffer = malloc(dense_unpack_nbytes(self.config), runtime=self.runtime)
            self._buffers.append(buffer)
            self._dense_unpack_buffer = buffer
        return buffer.ptr, buffer.nbytes

    @contextlib.contextmanager
    def _wide_f16_pair_scopes(self, workspace_scope, *, enabled: bool):
        """Bind this runner's projection decisions around its workspace.

        The scopes open on ``__enter__`` and unwind in reverse order, so a
        context that is constructed and dropped leaves no workspace or route
        state behind, and an exception inside the body restores each scope.
        """

        with (workspace_scope, wide_f16_pair_session(enabled),
              dense_f16_gemm_session(self.dense_f16_gemm_variants),
              dense_small_n_session(self.dense_small_n_enabled),
              dense_unpack_session(*self._dense_unpack_storage()),
              dense_wide_tail_session(self.dense_wide_tail_variant)):
            yield

    def _allocate_extra_prefill_workspace(self, chunk_size):
        """Prepare an inactive owner; callers must admit its additional memory."""
        self._require_open()
        if self._q8_mmq_buffers or self._q8_mmq_weight_sidecars is not None:
            raise ValueError("extra prefill workspaces require no global MMQ resources")
        workspace = Qwen4ExpPrefillWorkspace.allocate_scratch(self, chunk_size)
        try:
            workspace.allocate_inputs()
        except BaseException:
            workspace.close()
            raise
        self._prefill_workspaces.append(workspace)
        return workspace

    def _configure_q8_mmq_weight_sidecars(self) -> None:
        if (self._q8_mmq_weight_sidecars is not None
                or not resolve_q8_mmq_prepack(self) or self._q8_mmq_library is None):
            return
        from hipengine.runtime.gguf_q8_mmq_sidecars import Q8MMQWeightSidecars
        owner = Q8MMQWeightSidecars(runtime=self.runtime,library=self._q8_mmq_library)
        try:
            for binding in self.gdn_bindings.values():
                for slot in ("attn_qkv", "ssm_out"):
                    weight = binding.mixer.projections[slot]
                    n,k = map(int,weight.spec.source.shape)
                    if (k,n) not in {(2560,10240), (6144,2560)}:
                        continue
                    owner.prepare(weight)
        except BaseException:
            owner.close()
            raise
        self._q8_mmq_weight_sidecars = owner

    def _configure_q8_mmq_prefill_resources(self) -> None:
        # Reuse the owned resources before consulting the owner decision:
        # a later diagnostic that turns the lane off must not drop a
        # workspace the runner already owns.
        if self._q8_mmq_buffers:
            return
        if not _resolve_q8_mmq_prefill_enabled(
            getattr(self, "q8_mmq_prefill_enabled", None)
        ):
            return
        policy = resolve_q8_mmq_prefill_policy("gguf_ud_q4_k_xl")
        if policy is None:
            return
        from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_mmq_prefill import (
            build_gguf_q8_0_mmq_prefill,
            q8_mmq_d4x3_nbytes,
        )

        rows_cap = min(int(self.prefill_chunk_size), int(policy.max_rows))
        hidden_cap = max(int(hidden) for hidden, _ in policy.min_rows)
        library = build_gguf_q8_0_mmq_prefill(load=True)
        allocated: list[DeviceBuffer] = []
        try:
            allocated.append(malloc(
                q8_mmq_d4x3_nbytes(rows_cap, hidden_cap), runtime=self.runtime
            ))
            allocated.append(malloc(
                DType.INT32.itemsize, runtime=self.runtime
            ))
            allocated.append(malloc(
                policy.risk_indices_nbytes(rows_cap), runtime=self.runtime
            ))
        except BaseException as error:
            for buffer in reversed(allocated):
                try:
                    free(buffer, runtime=self.runtime)
                except BaseException as cleanup:
                    # Preserve the partial-resource error that made the
                    # rollback necessary, but keep the cleanup failure visible
                    # and keep releasing the remaining acquired buffers.
                    error.add_note(
                        "Q8 MMQ prefill allocation cleanup failed: "
                        f"{cleanup!r}")
            raise
        self._q8_mmq_policy = policy
        self._q8_mmq_library = library
        self._q8_mmq_buffers = tuple(allocated)
        self._buffers.extend(self._q8_mmq_buffers)

    def rebind_resident_weights(self) -> None:
        """Bind every layer to the resident set's current weight objects.

        The layer bindings hold weight objects, not slots, so a weight
        published through ``swap_weight`` after construction (a new
        allocation stage) is only dispatched once the layers are rebound.
        """

        if getattr(self, '_verify_replay', None) is not None:
            self._verify_replay.close()
            self._verify_replay = None
        resident = self.resident
        self.gdn_bindings = {
            layer: bind_qwen4_exp_gdn_layer(resident, layer)
            for layer, kind in enumerate(self.config.layer_types)
            if kind == "gdn"
        }
        self.qsa_bindings = {
            layer: bind_qwen4_exp_qsa_layer(resident, layer)
            for layer, kind in enumerate(self.config.layer_types)
            if kind == "qsa"
        }

    def configure_mmq_prefill_resources(self) -> None:
        """Allocate profile-selected MMQ resources after cold-path binding."""

        if self.closed:
            raise RuntimeError("Qwen4Exp runner is closed")
        self._configure_q8_mmq_prefill_resources()
        self._configure_q8_mmq_weight_sidecars()

    def _q8_mmq_prefill_context(self):
        """Expose the guarded Q8 MMQ session while a chunked prefill runs."""

        enabled = _resolve_q8_mmq_prefill_enabled(
            getattr(self, "q8_mmq_prefill_enabled", None)
        )
        if enabled and not self._q8_mmq_buffers:
            raise ValueError(
                "Q8 MMQ prefill is enabled but no device workspace is prepared; "
                "call configure_mmq_prefill_resources() explicitly"
            )
        workspace, risk_count, risk_indices = (
            self._q8_mmq_buffers
            if enabled
            else (None, None, None)
        )
        prepacked = None
        if enabled and resolve_q8_mmq_prepack(self):
            if self._q8_mmq_weight_sidecars is None:
                raise RuntimeError("Q8 MMQ prepacked route requires prepared sidecar ownership")
            prepacked = self._q8_mmq_weight_sidecars.mapping
        return self._q8_mmq_scopes(
            q8_mmq_prefill_session(
                workspace_ptr=0 if workspace is None else workspace.ptr,
                workspace_nbytes=0 if workspace is None else workspace.nbytes,
                risk_count_ptr=0 if risk_count is None else risk_count.ptr,
                risk_count_nbytes=0 if risk_count is None else risk_count.nbytes,
                risk_indices_ptr=0 if risk_indices is None else risk_indices.ptr,
                risk_indices_nbytes=0 if risk_indices is None else risk_indices.nbytes,
                policy=(
                    _qwen4_exp_q8_mmq_policy(
                        self._q8_mmq_policy,
                        f32_planes=getattr(self, 'q8_mmq_f32_planes', None),
                    )
                    if enabled
                    else None
                ),
                library=self._q8_mmq_library if enabled else None,
                prepacked_weights=prepacked,
            ),
            token64=bool(self.dense_mmq_token64_enabled),
            raw_vector=bool(self.dense_mmq_raw_vector_enabled),
            vec4=bool(self.dense_mmq_vec4_enabled),
        )

    @contextlib.contextmanager
    def _q8_mmq_scopes(
        self,
        session_scope,
        *,
        token64: bool,
        raw_vector: bool,
        vec4: bool,
    ):
        """Bind this runner's MMQ lane decisions around the workspace it owns.

        Both scopes open on ``__enter__`` and unwind in reverse order, so a
        context that is constructed and dropped leaves no state behind, and an
        exception inside the body restores both.
        """

        with session_scope, q8_mmq_lane_session(
            token64=token64, raw_vector=raw_vector, vec4=vec4,
        ):
            yield

    def target_verify_output(self, rows: int) -> Qwen4ExpTargetVerifyOutput:
        """Return lazily allocated rows<=8 verifier output storage."""

        self._require_open()
        count = int(rows)
        capacity = min(8, self.max_sequence_length)
        if not 1 <= count <= capacity:
            raise ValueError(f"Qwen4Exp target verify rows must be in 1..{capacity}")
        if self._target_verify_output is None:
            cfg = self.config
            self._target_verify_output = Qwen4ExpTargetVerifyOutput.allocate(
                rows=capacity,
                branches=cfg.residual_branch_count,
                hidden=cfg.hidden_size,
                low_rank=cfg.residual_low_rank,
                vocab=cfg.vocab_size,
                runtime=self.runtime,
            )
        self._target_verify_output.require_rows(count)
        return self._target_verify_output

    @property
    def token_id_buffer(self) -> DeviceBuffer:
        return self._buffers[0]

    @property
    def embedding_buffer(self) -> DeviceBuffer:
        return self._buffers[1]

    @property
    def ple_embedding_buffer(self) -> DeviceBuffer:
        return self._buffers[2]

    @property
    def logits_buffer(self) -> DeviceBuffer:
        return self._buffers[3]

    @property
    def argmax_block_values(self) -> DeviceBuffer:
        return self._buffers[6]

    @property
    def argmax_block_indices(self) -> DeviceBuffer:
        return self._buffers[7]

    @property
    def argmax_value(self) -> DeviceBuffer:
        return self._buffers[8]

    @property
    def last_target_hidden(self) -> DeviceBuffer:
        """Authoritative pre-final-mix widened BF16 target row for MTP."""

        return self._buffers[4]

    @property
    def rope_position_buffer(self) -> DeviceBuffer:
        return self._buffers[5]

    @property
    def prefill_token_ids(self) -> DeviceBuffer:
        return self._prefill_buffers[0]

    @property
    def prefill_embeddings(self) -> DeviceBuffer:
        return self._prefill_buffers[1]

    @property
    def prefill_ple_embeddings(self) -> DeviceBuffer:
        return self._prefill_buffers[2]

    @property
    def prefill_residual(self) -> DeviceBuffer:
        return self._prefill_buffers[3]

    @property
    def prefill_rope_positions(self) -> DeviceBuffer:
        return self._prefill_buffers[4]

    def verify_target_block_serial_exact(
        self,
        input_token_ids: Sequence[int],
        *,
        capture_logits: bool = True,
        capture_hidden_seeds: bool = True,
    ) -> Qwen4ExpTargetVerifyResult:
        """Execute the rows<=8 verifier oracle through serial target steps."""

        self._require_open()
        tokens = tuple(int(token) for token in input_token_ids)
        if not 1 <= len(tokens) <= 8:
            raise ValueError("Qwen4Exp target verify rows must be in 1..8")
        results = [
            self.step(
                token,
                capture_hidden_seed=capture_hidden_seeds,
                capture_logits=capture_logits,
                capture_target_hidden=True,
            )
            for token in tokens
        ]
        return Qwen4ExpTargetVerifyResult(
            token_ids=tuple(int(result.token_id) for result in results),
            logits=(
                tuple(np.asarray(result.logits, dtype=np.float32) for result in results)
                if capture_logits
                else None
            ),
            hidden_seeds=(
                np.concatenate(
                    [
                        np.asarray(result.hidden_seeds, dtype=np.float32)
                        for result in results
                    ],
                    axis=0,
                )
                if capture_hidden_seeds
                else None
            ),
        )

    def verify_target_block_deferred_head(
        self,
        input_token_ids: Sequence[int],
    ) -> Qwen4ExpTargetVerifyResult:
        """Run serial target bodies and score their captured rows together."""

        self._require_open()
        # The per-row bodies are serial decode, but the deferred head read is
        # one rows>1 pass over the captured rows, so this entry owns the plan's
        # Q8_0 tile pair for its whole body.
        with _qwen4_exp_q8_tile_scope(self):
            return self._deferred_head_rows(input_token_ids)

    def _deferred_head_rows(
        self,
        input_token_ids: Sequence[int],
    ) -> Qwen4ExpTargetVerifyResult:
        tokens = tuple(int(token) for token in input_token_ids)
        output = self.target_verify_output(len(tokens))
        cfg = self.config
        row_bytes = cfg.residual_width * DType.BF16.itemsize
        hidden_rows: list[np.ndarray] = []
        for row, token in enumerate(tokens):
            result = self.step(
                token,
                capture_hidden_seed=True,
                capture_logits=False,
                capture_target_hidden=True,
                deferred_head_output_ptr=output.residual_rows.ptr + row * row_bytes,
            )
            assert result.hidden_seeds is not None
            hidden_rows.append(result.hidden_seeds)
        head = run_qwen4_exp_gr_read(
            output.residual_rows.ptr,
            self.resident.weight("root.head_hc_norm").allocation("raw").tensor.ptr,
            self.resident.weight("root.head_hc_down"),
            self.resident.weight("root.head_hc_up"),
            None,
            output.head_scratch,
            gr_wave_scale=self.gr_wave_scale,
            gr_wide=self.gr_wide,
            gr_dpp_reduction=self.gr_dpp_reduction,
            gr_iu8_policy=self.gr_iu8_policy,
            rows=len(tokens),
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            runtime=self.runtime,
        )
        launch_gguf_linear(
            self.resident.weight("root.lm_head"),
            head.mixed.ptr,
            output.logits_rows.ptr,
            len(tokens),
            cfg.hidden_size,
            cfg.vocab_size,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            runtime=self.runtime,
        )
        logits = np.empty((len(tokens), cfg.vocab_size), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits), output.logits_rows, logits.nbytes, runtime=self.runtime
        )
        return Qwen4ExpTargetVerifyResult(
            token_ids=tuple(int(token) for token in np.argmax(logits, axis=1)),
            logits=tuple(row for row in logits),
            hidden_seeds=np.concatenate(hidden_rows, axis=0),
        )

    def _state_row_strides(self) -> tuple[int, int]:
        cfg = self.config
        matrix = (
            cfg.gdn_time_step_rank * cfg.gdn_state_size * cfg.gdn_state_size
            * DType.FP32.itemsize
        )
        conv = (
            (2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size)
            * cfg.gdn_conv_kernel * DType.FP32.itemsize
        )
        return matrix, conv

    def _verify_replay_record_bytes(self) -> int:
        cfg = self.config
        d = int(cfg.gdn_state_size)
        k_heads = int(cfg.gdn_group_count)
        v_heads = int(cfg.gdn_time_step_rank)
        return ((k_heads + v_heads) * d + 3 * v_heads) * DType.FP32.itemsize

    def _verify_replay_records_available(self) -> bool:
        cfg = self.config
        if int(cfg.gdn_state_size) != 128:
            return False
        k_heads = int(cfg.gdn_group_count)
        v_heads = int(cfg.gdn_time_step_rank)
        if not (1 <= k_heads <= 64 and 4 <= v_heads <= 256 and v_heads % 4 == 0):
            return False
        if _verify_replay_kernel(self.backend) is None:
            return False
        variant = _qwen4_exp_gdn_tile16_variant(
            getattr(self, "gdn_tile16_variant", None)
        )
        tile16 = (
            qwen4_exp_gdn_prefill_tiled16_f32 if variant is None else
            resolve(backend=self.backend, layer="gdn_recurrence_norm_gate",
                    quant="f32_state", variant=variant, missing="none")
        )
        return bool(getattr(tile16, "supports_replay_records", False))

    def _verify_rows_workspace(
        self, rows: int, *, replay: bool = False
    ) -> Mapping[str, DeviceBuffer]:
        if (rows <= getattr(self, "_verify_rows_capacity", 0)
                and getattr(self, "_verify_rows_replay", False) == replay):
            return self._verify_rows_buffers
        assert self.state is not None
        if replay:
            # Growing it would drop every width recorded so far.
            rows = 8
        cfg = self.config
        matrix, conv = self._state_row_strides()
        gdn_layers = len(self.gdn_bindings)
        argmax_blocks = lm_head_argmax_stage1_blocks(cfg.vocab_size, threads=256)
        sizes = {
            "gdn_conv_rows": gdn_layers * rows * conv,
            "ple_conv": self.state.ple_conv.nbytes,
            "ple_out": rows * cfg.residual_width * DType.FP32.itemsize,
            "argmax_ids": rows * DType.INT32.itemsize,
            "argmax_values": rows * argmax_blocks * DType.FP32.itemsize,
            "argmax_blocks": rows * argmax_blocks * DType.INT32.itemsize,
        }
        if replay:
            sizes["replay_records"] = (
                gdn_layers * rows * self._verify_replay_record_bytes()
            )
        else:
            sizes["gdn_matrix_rows"] = gdn_layers * rows * matrix
        if self._verify_replay is not None:
            self._verify_replay.close()
            self._verify_replay = None
        for buffer in getattr(self, "_verify_rows_buffers", {}).values():
            free(buffer, runtime=self.runtime)
        self._verify_rows_buffers = {}
        self._verify_rows_capacity = 0
        for name, nbytes in sizes.items():
            self._verify_rows_buffers[name] = malloc(nbytes, runtime=self.runtime)
        self._verify_rows_capacity = rows
        self._verify_rows_replay = replay
        return self._verify_rows_buffers

    def verify_target_block_state_rows(
        self,
        input_token_ids: Sequence[int],
        *,
        capture_logits: bool = False,
    ) -> Qwen4ExpTargetVerifyResult:
        """Verify 2..8 rows in one prefill-shaped pass, keeping each row's state.

        The pass advances the target by every input row, like
        :meth:`verify_target_block_batched_body`, and leaves the committed GDN
        matrix untouched. When the row-split owner supports compact records,
        the recurrence writes ReplaySSM's FP32 (k, v, inv_k, decay, beta)
        records and :meth:`commit_target_block_rows` replays the first
        ``consumed`` tokens into the live matrix; otherwise the recurrence
        writes per-token state rows and the commit copies the selected row.
        The conv state still captures rows and the PLE history is restored by
        recompute, so the commit also rewinds the attention, index, PLE and
        position cursors. Per-row logits come from prefill-shaped kernels
        (production arithmetic), not from the serial decode step.
        """

        self._require_open()
        # The pass launches rows>1 dense projections both in the prefill body
        # and in the deferred head read, so it owns the plan's Q8_0 tile pair
        # for the whole entry rather than for the prefill chunk alone.
        with _qwen4_exp_q8_tile_scope(self):
            # Keep the body and deferred head on the same independent-row
            # reduction without changing ordinary short prompt appends.
            # DFlash2's mixed-feature schedule lost two code tasks with the
            # rounded Q5_K gate. Keep the exact repair path for those rows.
            with small_block_kernels(self, len(input_token_ids), check=True,
                                     rounded_gate=not self.mixed_taps):
                return self._verify_state_rows(
                    input_token_ids, capture_logits=capture_logits
                )

    def _verify_state_rows(
        self,
        input_token_ids: Sequence[int],
        *,
        capture_logits: bool = False,
    ) -> Qwen4ExpTargetVerifyResult:
        if self._pending_verify_block is not None:
            raise RuntimeError("commit the previous Qwen4Exp verify block first")
        tokens = tuple(int(token) for token in input_token_ids)
        count = len(tokens)
        if not 2 <= count <= 8:
            raise ValueError("Qwen4Exp state-row verify needs 2..8 rows")
        assert self.state is not None
        cfg = self.config
        replay = self._verify_replay_records_available()
        buffers = self._verify_rows_workspace(count, replay=replay)
        matrix, conv = self._state_row_strides()
        record_bytes = self._verify_replay_record_bytes() if replay else 0
        capture: dict[int, tuple[int, int]] = {}
        replay_capture: dict[int, int] = {}
        for binding in self.gdn_bindings.values():
            index = int(binding.gdn_state_index)
            matrix_ptr = self.state.gdn_matrix.ptr + index * matrix
            conv_ptr = buffers["gdn_conv_rows"].ptr + index * count * conv
            if replay:
                capture[matrix_ptr] = (0, conv_ptr)
                replay_capture[matrix_ptr] = (
                    buffers["replay_records"].ptr + index * count * record_bytes
                )
            else:
                capture[matrix_ptr] = (
                    buffers["gdn_matrix_rows"].ptr + index * count * matrix,
                    conv_ptr,
                )
        self.runtime.memcpy_async(
            buffers["ple_conv"].ptr, self.state.ple_conv.ptr,
            self.state.ple_conv.nbytes, HipMemcpyKind.DEVICE_TO_DEVICE, 0,
        )
        start = int(self.position)
        hash_states = dict(self._ple_hash_states)
        output = self.target_verify_output(count)
        # Verification uses prefill spans throughout. Publish the scalar
        # decode cursors together instead of synchronizing after each layer.
        compact = (self._shared_position_context is not None
                   and self._shared_position_context_host is not None)
        token = _GDN_STATE_ROWS_CAPTURE.set(MappingProxyType(capture))
        replay_token = (
            _GDN_REPLAY_RECORDS_CAPTURE.set(MappingProxyType(replay_capture))
            if replay else None
        )
        try:
            last_residual_ptr, hidden_rows = self._prefill_chunk(
                tokens, capture_hidden_seeds=not self.mixed_taps, defer_decode_position=compact
            )
        finally:
            if replay_token is not None:
                _GDN_REPLAY_RECORDS_CAPTURE.reset(replay_token)
            _GDN_STATE_ROWS_CAPTURE.reset(token)
        if compact:
            self._prepare_decode_positions(start + count - 1)
        self._pending_verify_block = (tokens, start, hash_states, count)
        self._pending_verify_replay = replay
        row_bytes = cfg.residual_width * DType.BF16.itemsize
        head = run_qwen4_exp_gr_read(
            int(last_residual_ptr) - (count - 1) * row_bytes,
            self.resident.weight("root.head_hc_norm").allocation("raw").tensor.ptr,
            self.resident.weight("root.head_hc_down"),
            self.resident.weight("root.head_hc_up"),
            None,
            output.head_scratch,
            gr_wave_scale=self.gr_wave_scale,
            gr_wide=self.gr_wide,
            gr_dpp_reduction=self.gr_dpp_reduction,
            gr_iu8_policy=self.gr_iu8_policy,
            rows=count,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            runtime=self.runtime,
        )
        weight = self.resident.weight('root.lm_head')
        launch_qwen4_exp_lm_head(
            weight, head.mixed.ptr, output.logits_rows.ptr, count,
            cfg.hidden_size, cfg.vocab_size, runtime=self.runtime,
        )
        if hidden_rows is None:
            # A draft that reads the captured layers on the device needs no rows here.
            hidden_rows = np.empty((count, 0), dtype=np.float32)
        if capture_logits:
            logits = np.empty((count, cfg.vocab_size), dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(logits), output.logits_rows, logits.nbytes,
                runtime=self.runtime,
            )
            return Qwen4ExpTargetVerifyResult(
                token_ids=tuple(int(token) for token in np.argmax(logits, axis=1)),
                logits=tuple(row for row in logits),
                hidden_seeds=np.asarray(hidden_rows, dtype=np.float32),
            )
        # The decode step's device argmax per row; only the ids come back.
        ids_buffer = buffers["argmax_ids"]
        argmax_f32_rows_i32(
            output.logits_rows.ptr, buffers["argmax_values"].ptr,
            buffers["argmax_blocks"].ptr, ids_buffer.ptr, None,
            count, cfg.vocab_size, runtime=self.runtime,
        )
        ids = np.empty(count, dtype=np.int32)
        copy_device_to_host(host_array_ptr(ids), ids_buffer, ids.nbytes, runtime=self.runtime)
        return Qwen4ExpTargetVerifyResult(
            token_ids=tuple(int(token) for token in ids),
            logits=(),
            hidden_seeds=np.asarray(hidden_rows, dtype=np.float32),
        )

    def commit_target_block_rows(self, consumed: int) -> None:
        """Keep the first ``consumed`` rows of the pending state-row verify."""

        self._require_open()
        if self._pending_verify_block is None:
            raise RuntimeError("no Qwen4Exp verify block is pending")
        tokens, start, hash_states, count = self._pending_verify_block
        replay = bool(getattr(self, "_pending_verify_replay", False))
        self._pending_verify_replay = False
        consumed = int(consumed)
        if not 1 <= consumed <= count:
            raise ValueError("consumed rows must be in 1..block rows")
        self._pending_verify_block = None
        if consumed == count and not replay:
            return
        assert self.state is not None
        cfg = self.config
        buffers = self._verify_rows_buffers
        matrix, conv = self._state_row_strides()
        last = consumed - 1
        layers = len(self.gdn_bindings)
        if replay:
            replay_kernel = _verify_replay_kernel(self.backend)
            if replay_kernel is None:
                raise RuntimeError("Qwen4Exp replay commit kernel is unavailable")
            replay_kernel(
                self.state.gdn_matrix.ptr, buffers["replay_records"].ptr,
                layers, count, consumed, cfg.gdn_group_count,
                cfg.gdn_time_step_rank, runtime=self.runtime,
            )
            if consumed < count:
                restore_conv = (
                    _verify_restore_conv_kernel(self.backend, layers, conv)
                    if layers else None
                )
                if restore_conv is not None:
                    restore_conv(
                        self.state.gdn_conv.ptr, buffers["gdn_conv_rows"].ptr,
                        conv, count, last, layers, runtime=self.runtime,
                    )
                else:
                    for binding in self.gdn_bindings.values():
                        index = int(binding.gdn_state_index)
                        self.runtime.memcpy_async(
                            self.state.gdn_conv.ptr + index * conv,
                            buffers["gdn_conv_rows"].ptr
                            + (index * count + last) * conv,
                            conv, HipMemcpyKind.DEVICE_TO_DEVICE, 0,
                        )
            if consumed == count:
                return
        else:
            restore = (
                _verify_restore_kernel(self.backend, layers, matrix, conv)
                if layers else None
            )
            if restore is not None:
                # State indices are dense by construction in bind_qwen4_exp_gdn_layer.
                restore(
                    self.state.gdn_matrix.ptr, self.state.gdn_conv.ptr,
                    buffers['gdn_matrix_rows'].ptr, buffers['gdn_conv_rows'].ptr,
                    matrix, conv, count, last, layers, runtime=self.runtime,
                )
            else:
                for binding in self.gdn_bindings.values():
                    index = int(binding.gdn_state_index)
                    self.runtime.memcpy_async(
                        self.state.gdn_matrix.ptr + index * matrix,
                        buffers["gdn_matrix_rows"].ptr + (index * count + last) * matrix,
                        matrix, HipMemcpyKind.DEVICE_TO_DEVICE, 0,
                    )
                    self.runtime.memcpy_async(
                        self.state.gdn_conv.ptr + index * conv,
                        buffers["gdn_conv_rows"].ptr + (index * count + last) * conv,
                        conv, HipMemcpyKind.DEVICE_TO_DEVICE, 0,
                    )
        assert self.ple_prefill_scratch is not None
        # The PLE conv history a prefill of the consumed rows leaves: restore
        # the history from before the block and rerun the conv on those rows
        # (its history update only copies inputs).
        self.runtime.memcpy_async(
            self.state.ple_conv.ptr, buffers["ple_conv"].ptr,
            self.state.ple_conv.nbytes, HipMemcpyKind.DEVICE_TO_DEVICE, 0,
        )
        for layer in cfg.ple_layers:
            qwen4_exp_ple_dilated_depthwise_conv_f32(
                self.ple_prefill_scratch.normalized.ptr,
                self.resident.weight(f"layers.{layer}.ple_conv1d")
                .allocation("raw").tensor.ptr,
                self.state.ple_conv.ptr,
                buffers["ple_out"].ptr,
                consumed,
                cfg.residual_width,
                cfg.ple_conv_kernel,
                cfg.ple_ngram_size,
                runtime=self.runtime,
            )
        position = start + consumed
        _, accepted_hash_states = ple_hash_rows(
            list(tokens[:consumed]),
            positions=list(range(start, position)),
            sequence_ids=[0] * consumed,
            states=hash_states,
            eos_token_id=cfg.ple_eos_token_id,
            layer_multipliers=cfg.ple_layer_multipliers,
            head_offsets=cfg.ple_head_offsets,
            head_vocab_sizes=cfg.ple_head_vocab_sizes,
            heads_per_ngram=cfg.ple_heads_per_ngram,
            ngram_size=cfg.ple_ngram_size,
        )
        self.adopt_prefix_cursor(position, accepted_hash_states)

    def verify_target_block_with_acceptance(
        self,
        input_token_ids: Sequence[int],
        candidate_token_ids: Sequence[int],
    ) -> Qwen4ExpTargetAcceptResult:
        """Verify a fixed chain and replay only the committed rejection prefix."""

        inputs = tuple(int(token) for token in input_token_ids)
        candidates = tuple(int(token) for token in candidate_token_ids)
        if not inputs or len(inputs) != len(candidates) or len(inputs) > 8:
            raise ValueError(
                "Qwen4Exp target verify inputs/candidates must have equal rows in 1..8"
            )
        transaction = self.begin_device_transaction(reuse_snapshot=True)
        try:
            block = self.verify_target_block_deferred_head(inputs)
        except Exception:
            self.rollback_device_transaction(transaction)
            raise
        accepted = 0
        for truth, candidate in zip(block.token_ids, candidates, strict=True):
            if truth != candidate:
                break
            accepted += 1
        consumed = min(accepted + 1, len(inputs))
        if consumed == len(inputs):
            self.commit_device_transaction(transaction)
            committed = block
            replayed = False
        else:
            self.rollback_device_transaction(transaction)
            committed = self.verify_target_block_serial_exact(
                inputs[:consumed],
                capture_logits=True,
                capture_hidden_seeds=True,
            )
            replayed = True
        return Qwen4ExpTargetAcceptResult(
            verify=committed,
            accepted=accepted,
            consumed=consumed,
            replayed=replayed,
        )

    def begin_device_transaction(
        self, *, reuse_snapshot: bool = False
    ) -> Qwen4ExpRunnerDeviceTransaction:
        """Capture mutable state and all append-only cursor ownership."""

        self._require_open()
        assert self.state is not None
        if reuse_snapshot:
            if self._device_transaction_lease:
                raise RuntimeError("Qwen4Exp reusable device snapshot is already leased")
            if self._device_transaction_snapshot is None:
                self._device_transaction_snapshot = self.state.device_snapshot()
            else:
                self.state.device_snapshot(self._device_transaction_snapshot)
            decode_state = self._device_transaction_snapshot
            self._device_transaction_lease = True
        else:
            decode_state = self.state.device_snapshot()
        return Qwen4ExpRunnerDeviceTransaction(
            decode_state=decode_state,
            position=int(self.position),
            ple_hash_states=MappingProxyType(dict(self._ple_hash_states)),
            reusable_snapshot=bool(reuse_snapshot),
        )

    def rollback_device_transaction(
        self, transaction: Qwen4ExpRunnerDeviceTransaction
    ) -> None:
        """Restore device state, QSA cursors, and host PLE hash state."""

        self._require_open()
        transaction.require_active()
        assert self.state is not None
        self.state.restore_device_snapshot(transaction.decode_state)
        self.adopt_prefix_cursor(transaction.position, transaction.ple_hash_states)
        # A rollback invalidates any verify block whose rows or logits were
        # produced after the snapshot.
        self._pending_verify_block = None
        self._pending_verify_replay = False
        transaction.rolled_back = True
        transaction.close()
        if transaction.reusable_snapshot:
            self._device_transaction_lease = False

    def commit_device_transaction(
        self, transaction: Qwen4ExpRunnerDeviceTransaction
    ) -> None:
        """Keep current state and release the rollback snapshot."""

        self._require_open()
        transaction.require_active()
        transaction.committed = True
        transaction.close()
        if transaction.reusable_snapshot:
            self._device_transaction_lease = False

    def snapshot(self) -> Qwen4ExpRunnerSnapshot:
        """Capture mutable non-append state plus the shared KV/index cursor."""

        self._require_open()
        assert self.state is not None
        return Qwen4ExpRunnerSnapshot(
            self.state.snapshot(),
            self.position,
            MappingProxyType(dict(self._ple_hash_states)),
        )

    def restore(self, snapshot: Qwen4ExpRunnerSnapshot) -> None:
        """Rollback request-local state; append-only K/V is bounded by the cursor."""

        self._require_open()
        assert self.state is not None
        position = int(snapshot.position)
        if position < 0 or position > self.max_sequence_length:
            raise ValueError("Qwen4Exp runner snapshot position exceeds capacity")
        self.state.restore(snapshot.decode_state)
        self.adopt_prefix_cursor(position, snapshot.ple_hash_states)

    def adopt_prefix_cursor(
        self, position: int, ple_hash_states: Mapping[int, PLEHashState]
    ) -> None:
        """Point the KV/index cursors and PLE history at ``position``.

        The caller has already written the K/V rows, index keys, pooled index
        blocks and recurrent state that describe that position. The attention
        and index states bound-check the cursor.

        With shared position/context staging the QSA cursor moves with one
        interleaved copy instead of two 8-byte copies per state. That copy
        writes every state at once, so each state's closed flag and position
        bound is checked first and a refusal leaves the device untouched.
        """

        self._require_open()
        position = int(position)
        cursor = max(position - 1, 0)
        compact = (
            self._shared_position_context is not None
            and self._shared_position_context_host is not None
        )
        if compact:
            for attention in self.attention_states:
                if attention.closed:
                    raise RuntimeError("Qwen4Exp attention state is closed")
                if not 0 <= cursor < attention.max_positions:
                    raise ValueError("attention position exceeds state capacity")
            for index in self.index_states:
                if index.closed:
                    raise RuntimeError("QSA index state is closed")
                if position < 0 or position > index.capacity:
                    raise ValueError("QSA index restore count exceeds capacity")
            self._prepare_decode_positions(cursor)
        else:
            for attention in self.attention_states:
                attention.set_position(cursor)
        for index in self.index_states:
            index.restore_count(position)
        self._ple_hash_states = dict(ple_hash_states)
        self.position = position
        self._forget_pending_verify()

    def _forget_pending_verify(self) -> None:
        """The rows of a check that nobody committed describe a state that is gone."""

        self._pending_verify_block = None
        self._pending_verify_replay = False

    def reset(self) -> None:
        self._require_open()
        self._pending_verify_block = None
        self._pending_verify_replay = False
        pending = getattr(self, "_pending_prefill_append", None)
        if pending is not None:
            context, steps, _ = pending
            context.run(steps.close)
            self._pending_prefill_append = None
        assert self.state is not None
        self.state.zero()
        bounded = self.bounded_kv_reset
        for attention in self.attention_states:
            if bounded:
                # RT-4: clear only what this request could have written.  Sound by
                # the invariant on ``written_cache_bytes`` - allocation zeroes the
                # whole cache and writes only ever land below ``position`` - so the
                # bytes above the bound are already zero and clearing them is pure
                # waste (29.182 ms at 128K, 99.6% of it spent on untouched bytes).
                attention.clear_written_cache()
            else:
                self.runtime.memset(attention.key_cache.ptr, 0, attention.key_cache.nbytes)
                self.runtime.memset(attention.value_cache.ptr, 0, attention.value_cache.nbytes)
            attention.set_position(0)
        for index in self.index_states:
            index.reset()
        self._ple_hash_states = {}
        self.position = 0
        self._forget_pending_verify()
        if self.prompt_rope is not None:
            self.read_images(None, None)

    def read_images(self, images: Any | None, rope: np.ndarray | None) -> None:
        """Say what the prompt has besides text, before any of it is read: ``None`` twice for text alone.

        ``images`` gives the embedding rows of its image tokens (``ImageRows``), ``rope`` the places of all its tokens for
        the rotation, ``[3, tokens]``. Pieces, a resumed prefix and the steps that follow take theirs from here.
        """

        placed = self.prompt_rope is not None
        if (images is None) != (rope is None):
            raise ValueError("images come with the places of their prompt's tokens")
        self.prompt_images = images
        self.prompt_rope = None if rope is None else np.ascontiguousarray(rope, dtype=np.int64)
        if self.prompt_rope is not None and (
                self.prompt_rope.ndim != 2 or len(self.prompt_rope) != 3 or np.any(self.prompt_rope < 0)):
            raise ValueError("the places of a prompt's tokens are [3, tokens] and not negative")
        self.rope_shift = 0 if rope is None else int(self.prompt_rope.max()) + 1 - self.prompt_rope.shape[1]
        if placed or rope is not None:
            for index in self.index_states:
                blocks = index.block_starts.nbytes // DType.INT64.itemsize
                starts = self.block_places(blocks, index.compression_ratio)
                if starts is None:
                    starts = np.arange(blocks, dtype=np.int64) * index.compression_ratio
                copy_host_array_to_device(index.block_starts, starts, starts.nbytes, runtime=self.runtime)

    def rope_places(self, start: int, count: int) -> np.ndarray | None:
        """``[3, count]`` places for the rotation of the tokens from ``start`` on, or None where they are the positions."""

        if self.prompt_rope is None:
            return None
        places = np.tile(np.arange(start, start + count, dtype=np.int64) + self.rope_shift, (3, 1))
        inside = max(0, min(count, self.prompt_rope.shape[1] - start))
        places[:, :inside] = self.prompt_rope[:, start:start + inside]
        return places

    def block_places(self, blocks: int, ratio: int) -> np.ndarray | None:
        """Where the blocks of the sparse index begin for the rotation of their keys, as ``rope_places``."""

        if self.prompt_rope is None:
            return None
        starts = np.arange(blocks, dtype=np.int64) * ratio
        inside = starts < self.prompt_rope.shape[1]
        return np.where(inside, self.prompt_rope[0, np.where(inside, starts, 0)], starts + self.rope_shift)

    @property
    def ple_hash_states(self) -> Mapping[int, PLEHashState]:
        """Request-local PLE n-gram history, keyed by sequence id.

        Read-only copy for a hand-off owner (the batch runner's
        ``import_prefilled``) that must not alias this runner's history.
        """

        return MappingProxyType(dict(self._ple_hash_states))

    def _launch_single_row_head(self, hidden_ptr: int) -> None:
        cfg = self.config
        weight = self.resident.weight("root.lm_head")
        launch_gguf_linear(
            weight, hidden_ptr, self.logits_buffer.ptr, 1, cfg.hidden_size, cfg.vocab_size,
            activation_dtype=GGUF_ACTIVATION_F32,
            output_dtype=GGUF_OUTPUT_F32,
            registered_variant=qwen4_exp_lm_head_variant(weight, 1, cfg.hidden_size, cfg.vocab_size),
            runtime=self.runtime,
        )

    def _finish_lm_head(
        self,
        *,
        capture_logits: bool,
        hidden_seeds: np.ndarray | None,
    ) -> Qwen4ExpTokenResult:
        if capture_logits:
            self.runtime.device_synchronize()
            logits = np.empty(self.config.vocab_size, dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(logits), self.logits_buffer, runtime=self.runtime
            )
            return Qwen4ExpTokenResult(
                int(np.argmax(logits)), logits, hidden_seeds=hidden_seeds
            )
        argmax_f32(
            self.logits_buffer.ptr,
            self.argmax_block_values.ptr,
            self.argmax_block_indices.ptr,
            self.token_id_buffer.ptr,
            self.argmax_value.ptr,
            self.config.vocab_size,
            runtime=self.runtime,
        )
        token = np.empty(1, dtype=np.int64)
        copy_device_to_host(
            host_array_ptr(token),
            self.token_id_buffer,
            token.nbytes,
            runtime=self.runtime,
        )
        return Qwen4ExpTokenResult(int(token[0]), None, hidden_seeds=hidden_seeds)

    def _upload_grammar_mask_words(self, mask_words: np.ndarray):
        arr = np.ascontiguousarray(mask_words, dtype=np.uint32).reshape(-1)
        if arr.size == 0:
            raise ValueError("grammar mask must be non-empty")
        buf = getattr(self, "_grammar_mask_words_buf", None)
        if buf is None or int(buf.nbytes) < int(arr.nbytes):
            if buf is not None:
                free(buf, runtime=self.runtime)
            buf = malloc(max(4, int(arr.nbytes)), runtime=self.runtime)
            self._grammar_mask_words_buf = buf
        copy_host_array_to_device(buf, arr, runtime=self.runtime)
        return buf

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

    def sample_verify_row_native(
        self,
        row: int,
        params: Any,
        state: Any,
        *,
        grammar_mask_words: np.ndarray | None = None,
        stream: int = 0,
    ) -> Any:
        """Sample one row of the pending state-row verify on the native sampler.

        The verify logits stay on the device until the caller commits or
        discards the block. Sampling a row advances only the supplied state;
        the caller passes a private prefix state for each candidate row and
        commits the live state only for rows it keeps.
        """
        if self.closed:
            raise RuntimeError("Qwen4Exp resident runner is closed")
        pending = self._pending_verify_block
        if pending is None:
            raise RuntimeError("no Qwen4Exp verify block is pending")
        count = int(pending[3])
        index = int(row)
        if isinstance(row, bool) or not 0 <= index < count:
            raise ValueError(f"verify row {row!r} is outside the pending {count} row(s)")
        output = self.target_verify_output(count)
        stride = int(self.config.vocab_size) * DType.FP32.itemsize
        ptr = output.logits_rows.ptr + index * stride
        workspace = self._native_sampler_workspace()
        if grammar_mask_words is not None:
            mask = np.ascontiguousarray(np.asarray(grammar_mask_words, dtype=np.uint32)).reshape(-1)
            if mask.size == 0:
                raise ValueError("grammar mask must be non-empty")
            if int(mask.size) * 32 < int(self.config.vocab_size):
                raise ValueError("grammar mask words do not cover the vocabulary")
            return workspace.sample(
                ptr, params, state, grammar_mask_words=mask, stream=int(stream)
            )
        return workspace.sample(ptr, params, state, stream=int(stream))

    def sample_native(
        self,
        params: Any,
        state: Any,
        *,
        stream: int = 0,
    ) -> Qwen4ExpTokenResult:
        """Select one row from ``logits_buffer`` on the native GPU sampler.

        The full logits row stays on the device; only the selected token and
        any requested logprob metadata are read back.
        """
        if self.closed:
            raise RuntimeError("Qwen4Exp resident runner is closed")
        if self.logits_buffer is None:
            raise RuntimeError("Qwen4Exp logits buffer is unavailable")
        workspace = self._native_sampler_workspace()
        sample = workspace.sample(
            self.logits_buffer.ptr,
            params,
            state,
            stream=int(stream),
        )
        return Qwen4ExpTokenResult(int(sample.token_id), None, native_sample=sample)

    def sample_native_with_grammar(
        self,
        params: Any,
        state: Any,
        grammar_mask_words: np.ndarray,
        *,
        stream: int = 0,
    ) -> Qwen4ExpTokenResult:
        """Select from ``logits_buffer`` with a packed grammar bitmask.

        Stochastic requests use the native GPU sampler with the mask folded
        into its processor kernel; greedy requests apply the mask and argmax
        on device. Only the selected token/logit/logprob/top candidates are
        read back, not the full logits row.
        """
        if self.closed:
            raise RuntimeError("Qwen4Exp resident runner is closed")
        if self.logits_buffer is None:
            raise RuntimeError("Qwen4Exp logits buffer is unavailable")
        mask = np.ascontiguousarray(np.asarray(grammar_mask_words, dtype=np.uint32)).reshape(-1)
        if mask.size == 0:
            raise ValueError("grammar mask must be non-empty")
        if int(mask.size) * 32 < int(self.config.vocab_size):
            raise ValueError("grammar mask words do not cover the vocabulary")
        if float(getattr(params, "temperature", 0.0)) > 0.0:
            workspace = self._native_sampler_workspace()
            sample = workspace.sample(
                self.logits_buffer.ptr,
                params,
                state,
                grammar_mask_words=mask,
                stream=int(stream),
            )
            return Qwen4ExpTokenResult(int(sample.token_id), None, native_sample=sample)
        from hipengine.generation.sampling import SampleResult, SamplingMode
        from hipengine.kernels.hip_gfx1100.sampling import (
            apply_grammar_mask_f32_rows,
            build_sampler,
        )

        mask_buf = self._upload_grammar_mask_words(mask)
        apply_grammar_mask_f32_rows(
            self.logits_buffer.ptr,
            mask_buf.ptr,
            1,
            int(self.config.vocab_size),
            int(mask.size),
            threads=128,
            stream=int(stream),
            library=build_sampler(load=True),
            runtime=self.runtime,
        )
        argmax_f32(
            self.logits_buffer.ptr,
            self.argmax_block_values.ptr,
            self.argmax_block_indices.ptr,
            self.token_id_buffer.ptr,
            self.argmax_value.ptr,
            self.config.vocab_size,
            stream=int(stream),
            runtime=self.runtime,
        )
        token = np.empty(1, dtype=np.int64)
        value = np.empty(1, dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(token), self.token_id_buffer, token.nbytes, runtime=self.runtime
        )
        copy_device_to_host(
            host_array_ptr(value), self.argmax_value, value.nbytes, runtime=self.runtime
        )
        token_id = int(token[0])
        logit = float(value[0])
        if token_id < 0 or token_id >= int(self.config.vocab_size) or not np.isfinite(logit):
            raise ValueError("grammar and token controls allow no finite token")
        state.observe(token_id)
        sample = SampleResult(
            token_id=token_id,
            logit=logit,
            logprob=None,
            mode=SamplingMode.PROCESSED_ARGMAX,
            candidate_count=1,
            top_logprobs=(),
            active_processors=(),
            fast_path_blockers=(),
        )
        return Qwen4ExpTokenResult(token_id, None, native_sample=sample)

    def _prepare_decode_positions(self, position: int) -> None:
        """Batched set_position for every QSA state via one 8B-per-state H2D copy."""
        if self._shared_position_context is None or self._shared_position_context_host is None:
            raise RuntimeError("batched QSA positions requested without shared staging")
        host = self._shared_position_context_host
        host[0::2] = position
        host[1::2] = position + 1
        enqueue_host_array_to_device(
            self._shared_position_context,
            host,
            runtime=self.runtime,
        )
        for state in self.attention_states:
            state.position_host[0] = position
            state.context_host[0] = position + 1

    def step(
        self,
        token_id: int,
        *,
        capture_hidden_seed: bool = False,
        capture_logits: bool = True,
        capture_target_hidden: bool = True,
        token_id_resident: bool = False,
        deferred_head_output_ptr: int | None = None,
    ) -> Qwen4ExpTokenResult:
        self._require_open()
        if self.position >= self.max_sequence_length:
            raise ValueError("Qwen4Exp dense runner sequence capacity exceeded")
        cfg = self.config
        q4_dp4a_decision = _resolve_q4_dp4a_decode(
            self.q4_dp4a_decode_enabled, self.q4_dp4a_decode_layers)
        q4_dp4a_enabled, q4_dp4a_layers = q4_dp4a_decision
        assert self.state is not None
        assert self.gdn_scratch is not None
        assert self.qsa_scratch is not None
        assert self.ple_scratch is not None
        assert self.head_scratch is not None
        token_host = np.asarray([int(token_id)], dtype=np.int64)
        rope_positions_ptr = None
        if self.prompt_rope is not None:
            rope_host = np.ascontiguousarray(self.rope_places(self.position, 1)[:, 0])
            copy_host_array_to_device(
                self.rope_position_buffer,
                rope_host,
                rope_host.nbytes,
                runtime=self.runtime,
            )
            rope_positions_ptr = self.rope_position_buffer.ptr
        if token_host[0] < 0 or token_host[0] >= cfg.vocab_size:
            raise ValueError("token_id is outside Qwen4Exp vocabulary")
        if not token_id_resident:
            copy_host_array_to_device(
                self.token_id_buffer,
                token_host,
                runtime=self.runtime,
            )
        token_weight = self.resident.weight("root.token_embedding")
        embedding = resolve_qwen4_embedding_kernel(self.backend, token_weight, resolve_kernel=resolve)
        embedding(
            self.token_id_buffer.ptr,
            token_weight.allocation("raw").tensor.ptr,
            self.embedding_buffer.ptr,
            1,
            cfg.hidden_size,
            cfg.vocab_size,
            runtime=self.runtime,
        )
        qwen4_exp_repeat_bf16_branches(
            self.embedding_buffer.ptr,
            self.state.residual.ptr,
            cfg.residual_branch_count,
            cfg.hidden_size,
            runtime=self.runtime,
        )
        # The PLE row is first read at the first PLE layer. With a pinned
        # staging ring its host hash, gather and copy run after the layers
        # before it are enqueued, so they overlap GPU work; the copy is then
        # asynchronous on the same stream (bit-identical).
        overlap_ple = (
            self.resident.ple_staging.pinned
            and min(cfg.ple_layers, default=0) > 0
        )

        def stage_ple() -> None:
            ple_rows, self._ple_hash_states = ple_hash_rows(
                [int(token_id)],
                positions=[self.position],
                sequence_ids=[0],
                states=self._ple_hash_states,
                eos_token_id=cfg.ple_eos_token_id,
                layer_multipliers=cfg.ple_layer_multipliers,
                head_offsets=cfg.ple_head_offsets,
                head_vocab_sizes=cfg.ple_head_vocab_sizes,
                heads_per_ngram=cfg.ple_heads_per_ngram,
                ngram_size=cfg.ple_ngram_size,
            )
            staged = self.resident.ple_staging.stage(ple_rows[0]).reshape(1, cfg.hidden_size)
            ple_telemetry = self.resident.ple_table.telemetry() is not None
            ple_h2d_started = time.perf_counter_ns() if ple_telemetry else 0
            if overlap_ple:
                self.runtime.memcpy_async(
                    self.ple_embedding_buffer.ptr,
                    host_array_ptr(staged),
                    staged.nbytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                    0,
                )
            else:
                copy_host_array_to_device(
                    self.ple_embedding_buffer,
                    staged,
                    staged.nbytes,
                    runtime=self.runtime,
                )
            if ple_h2d_started:
                self.resident.ple_staging.record_h2d(
                    nbytes=staged.nbytes,
                    wall_ns=time.perf_counter_ns() - ple_h2d_started,
                )

        if not overlap_ple:
            stage_ple()
        residual_ptr = self.state.residual.ptr
        gdn_conv_row_bytes = (
            (2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size)
            * cfg.gdn_conv_kernel * 4
        )
        gdn_matrix_row_bytes = (
            cfg.gdn_time_step_rank * cfg.gdn_state_size * cfg.gdn_state_size * 4
        )
        for layer, kind in enumerate(cfg.layer_types):
            if layer == 0 and self._batched_position:
                self._prepare_decode_positions(self.position)
            if layer in cfg.ple_layers:
                if overlap_ple and layer == min(cfg.ple_layers):
                    stage_ple()
                layer_prefix = f"layers.{layer}."
                residual_ptr = run_qwen4_exp_ple(
                    residual_ptr,
                    self.ple_embedding_buffer.ptr,
                    {
                        "ple_key": self.resident.weight(layer_prefix + "ple_key"),
                        "ple_value": self.resident.weight(layer_prefix + "ple_value"),
                    },
                    norm_key_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_key"
                    ).allocation("raw").tensor.ptr,
                    norm_query_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_query"
                    ).allocation("raw").tensor.ptr,
                    norm_conv_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_conv"
                    ).allocation("raw").tensor.ptr,
                    conv_weight_ptr=self.resident.weight(
                        layer_prefix + "ple_conv1d"
                    ).allocation("raw").tensor.ptr,
                    conv_history_ptr=self.state.ple_conv.ptr,
                    scratch=self.ple_scratch,
                    rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
                    conv_kernel=cfg.ple_conv_kernel, dilation=cfg.ple_ngram_size,
                    runtime=self.runtime,
                ).ptr
            if kind == "gdn":
                binding = self.gdn_bindings[layer]
                residual_ptr = run_qwen4_exp_gdn_layer(
                    residual_ptr,
                    binding,
                    conv_state_ptr=(
                        self.state.gdn_conv.ptr
                        + binding.gdn_state_index * gdn_conv_row_bytes
                    ),
                    recurrent_state_ptr=(
                        self.state.gdn_matrix.ptr
                        + binding.gdn_state_index * gdn_matrix_row_bytes
                    ),
                    scratch=self.gdn_scratch,
                    mixed_tap=self.mixed_taps and self.mixed_taps.get(layer),
                    moe_decode_warp=self.moe_decode_warp,
                    gdn_decode_rowsplit=self.gdn_decode_rowsplit,
                    output_gate_type=getattr(cfg, "output_gate_type", "sigmoid"),
                    routed_f16_enabled=self.routed_f16_enabled,
                    routed_f16_work_queue=self.routed_f16_work_queue,
                    gr_wave_scale=self.gr_wave_scale,
                    gr_wide=self.gr_wide,
                    gr_dpp_reduction=self.gr_dpp_reduction,
                    gr_iu8_policy=self.gr_iu8_policy,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    num_k_heads=cfg.gdn_group_count,
                    expert_grid_policy=self.expert_grid_policy,
                    num_v_heads=cfg.gdn_time_step_rank,
                    head_dim=cfg.gdn_state_size,
                    conv_kernel=cfg.gdn_conv_kernel,
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    runtime=self.runtime,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    moe_graph_cache=self.moe_graph_cache,
                    moe_graph_key=q4_dp4a_decode_graph_key(
                        "gdn", layer, q4_dp4a_decision),
                    q4_dp4a_decode_enabled=q4_dp4a_enabled,
                    q4_dp4a_decode_layers=q4_dp4a_layers,
                    production_moe_prefill_enabled=self.production_moe_prefill_enabled,
                    router_producer_variant=self.router_producer_variant,
                    layer_graph_cache=self.layer_graph_cache,
                    layer_graph_key=q4_dp4a_decode_graph_key(
                        "gdn", layer, q4_dp4a_decision),
                    q51_down_m1=self.q51_down_m1,
                    q51_pair_prefill=self.q51_pair_prefill,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_register_cache=self.q51_register_cache,
                    q51_row_publish=self.q51_row_publish,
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
                    q8_down_register=self.q8_down_register,
                    q8_mapped_down=self.q8_mapped_down,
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
                binding = self.qsa_bindings[layer]
                residual_ptr = run_qwen4_exp_dense_qsa_layer(
                    residual_ptr,
                    binding,
                    gr_iu8_policy=self.gr_iu8_policy,
                    moe_decode_warp=self.moe_decode_warp,
                    routed_f16_enabled=self.routed_f16_enabled,
                    routed_f16_work_queue=self.routed_f16_work_queue,
                    gr_wave_scale=self.gr_wave_scale,
                    gr_wide=self.gr_wide,
                    gr_dpp_reduction=self.gr_dpp_reduction,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    attention_state=self.attention_states[binding.qsa_state_index],
                    index_state=self.index_states[binding.qsa_state_index],
                    scratch=self.qsa_scratch,
                    mixed_tap=self.mixed_taps and self.mixed_taps.get(layer),
                    position=self.position,
                    position_prepared=self._batched_position,
                    rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    query_heads=cfg.attention_head_count,
                    expert_grid_policy=self.expert_grid_policy,
                    kv_heads=cfg.attention_kv_head_count,
                    head_dim=cfg.attention_key_length,
                    rotary_dim=cfg.rope_dimension_count,
                    theta=cfg.rope_freq_base,
                    index_heads=cfg.indexer_head_count,
                    index_dim=cfg.indexer_key_length,
                    index_rotary_dim=cfg.rope_dimension_count,
                    rope_positions_ptr=rope_positions_ptr,
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    runtime=self.runtime,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    moe_graph_cache=self.moe_graph_cache,
                    moe_graph_key=q4_dp4a_decode_graph_key(
                        "qsa", layer, q4_dp4a_decision),
                    q4_dp4a_decode_enabled=q4_dp4a_enabled,
                    q4_dp4a_decode_layers=q4_dp4a_layers,
                    production_moe_prefill_enabled=self.production_moe_prefill_enabled,
                    router_producer_variant=self.router_producer_variant,
                    cache_only=False,
                    qsa_ordered_decode=self.qsa_ordered_decode,
                    qsa_ordered_decode_v2=self.qsa_ordered_decode_v2,
                    qsa_wave32=self.qsa_wave32,
                    q51_down_m1=self.q51_down_m1,
                    q51_pair_prefill=self.q51_pair_prefill,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_register_cache=self.q51_register_cache,
                    q51_row_publish=self.q51_row_publish,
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
                    q8_down_register=self.q8_down_register,
                    q8_mapped_down=self.q8_mapped_down,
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
        if capture_target_hidden:
            self.runtime.memcpy(
                self.last_target_hidden.ptr,
                residual_ptr,
                self.last_target_hidden.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        hidden_seeds = (
            self._read_hidden_seed_rows(
                self.last_target_hidden.ptr if capture_target_hidden else residual_ptr,
                1,
            )
            if capture_hidden_seed
            else None
        )
        if deferred_head_output_ptr is not None:
            destination = int(deferred_head_output_ptr)
            if destination <= 0:
                raise ValueError("deferred Qwen4Exp head output pointer must be positive")
            self.runtime.memcpy(
                destination,
                residual_ptr,
                cfg.residual_width * DType.BF16.itemsize,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            self.position += 1
            return Qwen4ExpTokenResult(-1, None, hidden_seeds=hidden_seeds)
        head_read = run_qwen4_exp_gr_read(
            residual_ptr,
            self.resident.weight("root.head_hc_norm").allocation("raw").tensor.ptr,
            self.resident.weight("root.head_hc_down"),
            self.resident.weight("root.head_hc_up"),
            None,
            self.head_scratch,
            gr_wave_scale=self.gr_wave_scale,
            gr_wide=self.gr_wide,
            gr_dpp_reduction=self.gr_dpp_reduction,
            gr_iu8_policy=self.gr_iu8_policy,
            rows=1, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank, runtime=self.runtime,
        )
        self._launch_single_row_head(head_read.mixed.ptr)
        result = self._finish_lm_head(
            capture_logits=capture_logits,
            hidden_seeds=hidden_seeds,
        )
        self.position += 1
        return result

    def _read_hidden_seed_rows(self, source_ptr: int, rows: int) -> np.ndarray:
        count = int(rows)
        if count <= 0 or int(source_ptr) <= 0:
            raise ValueError("target hidden capture requires positive rows and pointer")
        bits = np.empty((count, self.config.residual_width), dtype=np.uint16)
        copy_device_to_host(
            host_array_ptr(bits),
            DeviceBuffer(int(source_ptr), bits.nbytes),
            bits.nbytes,
            runtime=self.runtime,
        )
        return np.ascontiguousarray(
            (bits.astype(np.uint32) << 16).view(np.float32)
        )

    def _prefill_chunk(self, token_ids, **kwargs):
        with _qwen4_exp_q8_tile_scope(self):
            steps = self._prefill_chunk_steps(token_ids, **kwargs)
            while True:
                try:
                    next(steps)
                except StopIteration as done:
                    return done.value

    def _prefill_chunk_steps(
        self,
        token_ids: tuple[int, ...],
        *,
        capture_hidden_seeds: bool = False,
        yield_layers: bool = False,
        defer_decode_position: bool = False,
        last_layer_consumed_rows: tuple[int, ...] | None = None,
    ):
        count = len(token_ids)
        if self.prompt_images is not None:
            # Other requests may run between the layers of the encoder too, before anything of this piece is on the device.
            for left in self.prompt_images.loading(self.position, count):
                if yield_layers:
                    yield left + len(self.config.layer_types)
        invalidate_f16_mirror()
        if count <= 0 or count > min(self.prefill_chunk_size, self.max_sequence_length):
            raise ValueError("Qwen4Exp prefill chunk has invalid row count")
        if self.position + count > self.max_sequence_length:
            raise ValueError("Qwen4Exp prefill chunk exceeds sequence capacity")
        cfg = self.config
        q4_dp4a_decision = _resolve_q4_dp4a_decode(
            self.q4_dp4a_decode_enabled, self.q4_dp4a_decode_layers)
        q4_dp4a_enabled, q4_dp4a_layers = q4_dp4a_decision
        assert self.state is not None
        assert self.gdn_prefill_scratch is not None
        assert self.qsa_prefill_scratch is not None
        assert self.ple_prefill_scratch is not None
        assert self.qsa_prefill_metadata is not None
        token_host = np.ascontiguousarray(token_ids, dtype=np.int64)
        if np.any(token_host < 0) or np.any(token_host >= cfg.vocab_size):
            raise ValueError("token_id is outside Qwen4Exp vocabulary")
        # A block this small is a verify step: its uploads join the stream its
        # readers follow on, and its few embedding rows need no helper thread.
        small = count <= 8
        upload = enqueue_host_array_to_device if small else copy_host_array_to_device
        upload(
            self.prefill_token_ids,
            token_host,
            token_host.nbytes,
            runtime=self.runtime,
        )
        rope_positions_ptr = None
        rope_host = self.rope_places(self.position, count)
        if rope_host is not None:
            copy_host_array_to_device(
                self.prefill_rope_positions,
                rope_host,
                rope_host.nbytes,
                runtime=self.runtime,
            )
            rope_positions_ptr = self.prefill_rope_positions.ptr
        token_weight = self.resident.weight("root.token_embedding")
        embedding = resolve_qwen4_embedding_kernel(self.backend, token_weight, resolve_kernel=resolve)
        embedding(
            self.prefill_token_ids.ptr,
            token_weight.allocation("raw").tensor.ptr,
            self.prefill_embeddings.ptr,
            count,
            cfg.hidden_size,
            cfg.vocab_size,
            runtime=self.runtime,
        )
        start = self.position
        if self.prompt_images is not None:
            row_nbytes = cfg.hidden_size * DType.BF16.itemsize
            for offset, values in self.prompt_images.runs(start, count):
                bits = np.ascontiguousarray(float_array_to_bf16_bits(values), dtype=np.uint16)
                copy_host_array_to_device(
                    DeviceBuffer(self.prefill_embeddings.ptr + offset * row_nbytes, bits.nbytes), bits, bits.nbytes,
                    runtime=self.runtime)
        qwen4_exp_repeat_bf16_branches(
            self.prefill_embeddings.ptr,
            self.prefill_residual.ptr,
            cfg.residual_branch_count,
            cfg.hidden_size,
            rows=count,
            runtime=self.runtime,
        )
        positions = list(range(start, start + count))
        rows, self._ple_hash_states = ple_hash_rows(
            token_host.tolist(),
            positions=positions,
            sequence_ids=[0] * count,
            states=self._ple_hash_states,
            eos_token_id=cfg.ple_eos_token_id,
            layer_multipliers=cfg.ple_layer_multipliers,
            head_offsets=cfg.ple_head_offsets,
            head_vocab_sizes=cfg.ple_head_vocab_sizes,
            heads_per_ngram=cfg.ple_heads_per_ngram,
            ngram_size=cfg.ple_ngram_size,
        )
        def upload_ple(staged: np.ndarray) -> None:
            ple_telemetry = self.resident.ple_table.telemetry() is not None
            ple_h2d_started = time.perf_counter_ns() if ple_telemetry else 0
            upload(
                self.prefill_ple_embeddings,
                staged,
                staged.nbytes,
                runtime=self.runtime,
            )
            if ple_h2d_started:
                # The decode path records its copy; without this the PLE telemetry
                # counts only decode copies and understates the request H2D payload
                # (5 MiB prefill vs 1.25 MiB of decode copies at p512).
                self.resident.ple_staging.record_h2d(
                    nbytes=staged.nbytes,
                    wall_ns=time.perf_counter_ns() - ple_h2d_started,
                )

        ple_prefetch: dict[str, ChunkRowPrefetcher | None] = {"prefetch": None}
        if cfg.ple_layers and not small:
            ple_prefetch["prefetch"] = ChunkRowPrefetcher(
                [
                    (
                        "ple",
                        lambda: stage_qwen4_exp_ple_rows(
                            self.resident.ple_staging,
                            rows,
                            hidden=cfg.hidden_size,
                        ),
                    )
                ],
                name="qwen4exp-ple-prefetch",
            ).start()
        else:
            upload_ple(stage_qwen4_exp_ple_rows(
                self.resident.ple_staging,
                rows,
                hidden=cfg.hidden_size,
            ))

        def consume_ple_prefetch() -> None:
            prefetcher = ple_prefetch["prefetch"]
            if prefetcher is None:
                return
            try:
                upload_ple(prefetcher.take("ple"))
            finally:
                prefetcher.close()
                ple_prefetch["prefetch"] = None

        layer_types = tuple(getattr(self.config, "layer_types", ()) or ())
        if last_layer_consumed_rows is not None and (
            not layer_types or layer_types[-1] != "qsa"
        ):
            last_layer_consumed_rows = None

        def layers(stream):
            return self._prefill_layer_steps(
                start, count, q4_dp4a_enabled, q4_dp4a_layers,
                rope_positions_ptr, defer_decode_position, yield_layers, stream,
                ple_consumer=consume_ple_prefetch,
                last_layer_consumed_rows=last_layer_consumed_rows,
            )

        plan = None
        if (not yield_layers and defer_decode_position and rope_positions_ptr is None
                and _GDN_STATE_ROWS_CAPTURE.get() is not None and _VERIFY_GR_DECODE_ROWS.get()):
            plan = verify_replay_plan(self, start, count)
        try:
            if plan is not None:
                sparse, blocks, transport = plan
                owner = self._verify_replay
                if owner is None or owner.options['transport'] != transport:
                    if owner is not None:
                        owner.close()
                    owner = self._verify_replay = StepReplay(self.runtime, self.backend, transport)
                policy = (count, blocks, self.prefill_residual.ptr, q4_dp4a_decision,
                          self.qsa_flash_prefill_policy)
                if self.mixed_taps:
                    # Wider prefill can replace the exact-repair queues between
                    # requests. Never replay a graph that captured older storage.
                    policy += (self.gdn_prefill_scratch.moe.risk_generation,
                               self.qsa_prefill_scratch.moe.risk_generation)
            if plan is None or not owner.pays(sparse, policy):
                residual_ptr = yield from layers(0)
            else:
                # Replay graphs skip the Python layer walk, so the captured
                # device PLE buffer must be refreshed before verify() launches.
                consume_ple_prefetch()
                residual_ptr = owner.verify(self, start, count, sparse, blocks, policy, layers)
        finally:
            prefetcher = ple_prefetch["prefetch"]
            if prefetcher is not None:
                prefetcher.close()
                ple_prefetch["prefetch"] = None
        if yield_layers:
            self.runtime.device_synchronize()
            yield 0
            invalidate_f16_mirror()
        if last_layer_consumed_rows == ():
            self.position += count
            return residual_ptr + (count - 1) * cfg.residual_width * DType.BF16.itemsize, None
        hidden_seeds = self._read_hidden_seed_rows(residual_ptr, count) if capture_hidden_seeds else None
        self.position += count
        return residual_ptr + (count - 1) * cfg.residual_width * DType.BF16.itemsize, hidden_seeds

    def _prefill_layer_steps(self, start, count, q4_dp4a_enabled, q4_dp4a_layers,
                             rope_positions_ptr, defer_decode_position, yield_layers, stream,
                             *, ple_consumer=None,
                             last_layer_consumed_rows: tuple[int, ...] | None = None):
        cfg = self.config
        residual_ptr = self.prefill_residual.ptr
        gdn_conv_row_bytes = (
            (2 * cfg.gdn_group_count * cfg.gdn_state_size + cfg.gdn_inner_size)
            * cfg.gdn_conv_kernel
            * DType.FP32.itemsize
        )
        gdn_matrix_row_bytes = (
            cfg.gdn_time_step_rank
            * cfg.gdn_state_size
            * cfg.gdn_state_size
            * DType.FP32.itemsize
        )
        # A layer may hand its final residual write to the next layer's read
        # (bit-identical); it is flushed before anything else reads the
        # residual.
        pending_write = None

        def flush_pending(output_ptr: int) -> None:
            nonlocal pending_write
            if pending_write is not None:
                _qwen4_exp_gr_flush_write(
                    pending_write, output_ptr, count, cfg.residual_branch_count,
                    cfg.hidden_size, stream=stream, runtime=self.runtime)
                pending_write = None

        for layer, kind in enumerate(cfg.layer_types):
            if yield_layers and layer:
                # Complete the residual before returning to the scheduler.
                flush_pending(residual_ptr)
                self.runtime.device_synchronize()
                yield len(cfg.layer_types) - layer
                invalidate_f16_mirror()
            deferred: list = []
            if layer in cfg.ple_layers:
                if ple_consumer is not None:
                    ple_consumer()
                flush_pending(residual_ptr)
                layer_prefix = f"layers.{layer}."
                residual_ptr = run_qwen4_exp_ple(
                    residual_ptr,
                    self.prefill_ple_embeddings.ptr,
                    {
                        "ple_key": self.resident.weight(layer_prefix + "ple_key"),
                        "ple_value": self.resident.weight(layer_prefix + "ple_value"),
                    },
                    norm_key_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_key"
                    ).allocation("raw").tensor.ptr,
                    norm_query_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_query"
                    ).allocation("raw").tensor.ptr,
                    norm_conv_ptr=self.resident.weight(
                        layer_prefix + "ple_norm_conv"
                    ).allocation("raw").tensor.ptr,
                    conv_weight_ptr=self.resident.weight(
                        layer_prefix + "ple_conv1d"
                    ).allocation("raw").tensor.ptr,
                    conv_history_ptr=self.state.ple_conv.ptr,
                    scratch=self.ple_prefill_scratch,
                    rows=count,
                    branches=cfg.residual_branch_count,
                    hidden=cfg.hidden_size,
                    conv_kernel=cfg.ple_conv_kernel,
                    dilation=cfg.ple_ngram_size,
                    runtime=self.runtime, stream=stream,
                ).ptr
            if kind == "gdn":
                binding = self.gdn_bindings[layer]
                residual_ptr = run_qwen4_exp_gdn_layer(
                    residual_ptr,
                    binding,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    conv_state_ptr=(
                        self.state.gdn_conv.ptr
                        + binding.gdn_state_index * gdn_conv_row_bytes
                    ),
                    recurrent_state_ptr=(
                        self.state.gdn_matrix.ptr
                        + binding.gdn_state_index * gdn_matrix_row_bytes
                    ),
                    scratch=self.gdn_prefill_scratch,
                    mixed_tap=self.mixed_taps and self.mixed_taps.get(layer),
                    moe_decode_warp=self.moe_decode_warp,
                    routed_f16_enabled=self.routed_f16_enabled,
                    routed_f16_work_queue=self.routed_f16_work_queue,
                    gr_wave_scale=self.gr_wave_scale,
                    gr_wide=self.gr_wide,
                    gr_dpp_reduction=self.gr_dpp_reduction,
                    gr_iu8_policy=self.gr_iu8_policy,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    rows=count,
                    branches=cfg.residual_branch_count,
                    hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    num_k_heads=cfg.gdn_group_count,
                    expert_grid_policy=self.expert_grid_policy,
                    num_v_heads=cfg.gdn_time_step_rank,
                    head_dim=cfg.gdn_state_size,
                    conv_kernel=cfg.gdn_conv_kernel,
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    runtime=self.runtime,
                    pending_write=pending_write,
                    defer_write=deferred, stream=stream,
                    prefill_variant=self.gdn_prefill_variant,
                    gdn_decode_rowsplit=self.gdn_decode_rowsplit,
                    output_gate_type=getattr(cfg, "output_gate_type", "sigmoid"),
                    gdn_colwarps_prefill=self.gdn_colwarps_prefill,
                    gdn_colwarps_layers=self.gdn_colwarps_layers,
                    gdn_register_prefill=self.gdn_register_prefill,
                    gdn_tile16_prefill=self.gdn_tile16_prefill,
                    gdn_tile16_variant=self.gdn_tile16_variant,
                    gdn_peer_prefill_layers=self.gdn_peer_prefill_layers,
                    gdn_exact_bulk_conv=self.gdn_exact_bulk_conv,
                    q4_dp4a_decode_enabled=q4_dp4a_enabled,
                    q4_dp4a_decode_layers=q4_dp4a_layers,
                    production_moe_prefill_enabled=self.production_moe_prefill_enabled,
                    router_producer_variant=self.router_producer_variant,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    q51_down_m1=self.q51_down_m1,
                    q51_pair_prefill=self.q51_pair_prefill,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_register_cache=self.q51_register_cache,
                    q51_row_publish=self.q51_row_publish,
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
                    q8_down_register=self.q8_down_register,
                    q8_mapped_down=self.q8_mapped_down,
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
                binding = self.qsa_bindings[layer]
                consumed_rows = (
                    last_layer_consumed_rows
                    if layer == len(cfg.layer_types) - 1
                    else None
                )
                residual_ptr = run_qwen4_exp_qsa_prefill_layer(
                    residual_ptr,
                    binding,
                    selected_down_decode_pack8=self.selected_down_decode_pack8,
                    gr_iu8_policy=self.gr_iu8_policy,
                    moe_decode_warp=self.moe_decode_warp,
                    routed_f16_enabled=self.routed_f16_enabled,
                    routed_f16_work_queue=self.routed_f16_work_queue,
                    gr_wave_scale=self.gr_wave_scale,
                    gr_wide=self.gr_wide,
                    gr_dpp_reduction=self.gr_dpp_reduction,
                    q4_pair_prefill=self.q4_pair_prefill,
                    q4_bundle_prefill=self.q4_bundle_prefill,
                    iq_grouped_prefill_enabled=self.iq_grouped_prefill_enabled,
                    attention_state=self.attention_states[binding.qsa_state_index],
                    index_state=self.index_states[binding.qsa_state_index],
                    scratch=self.qsa_prefill_scratch,
                    mixed_tap=self.mixed_taps and self.mixed_taps.get(layer),
                    metadata=self.qsa_prefill_metadata,
                    start_position=start,
                    rows=count,
                    branches=cfg.residual_branch_count,
                    hidden=cfg.hidden_size,
                    low_rank=cfg.residual_low_rank,
                    query_heads=cfg.attention_head_count,
                    expert_grid_policy=self.expert_grid_policy,
                    kv_heads=cfg.attention_kv_head_count,
                    head_dim=cfg.attention_key_length,
                    rotary_dim=cfg.rope_dimension_count,
                    theta=cfg.rope_freq_base,
                    index_heads=cfg.indexer_head_count,
                    index_dim=cfg.indexer_key_length,
                    index_rotary_dim=cfg.rope_dimension_count,
                    rope_positions_ptr=rope_positions_ptr,
                    head_mode=self.qsa_prefill_head_mode,
                    defer_decode_position=defer_decode_position,
                    qsa_wmma_enabled=self.qsa_wmma_enabled,
                    qsa_flash_prefill_policy=self.qsa_flash_prefill_policy,
                    h256_mode=self.qsa_h256_prefill_mode,
                    q5k_row4_prefill=self.q5k_row4_prefill,
                    batched_selection=self.qsa_batched_selection,
                    qsa_wave32=self.qsa_wave32,
                    q4_dp4a_decode_enabled=q4_dp4a_enabled,
                    q4_dp4a_decode_layers=q4_dp4a_layers,
                    production_moe_prefill_enabled=self.production_moe_prefill_enabled,
                    router_producer_variant=self.router_producer_variant,
                    q51_down_m1=self.q51_down_m1,
                    q51_pair_prefill=self.q51_pair_prefill,
                    q51_fold128_prefill=self.q51_fold128_prefill,
                    q51_fold_pair_prefill=self.q51_fold_pair_prefill,
                    q51_register_cache=self.q51_register_cache,
                    q51_row_publish=self.q51_row_publish,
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
                    q8_down_register=self.q8_down_register,
                    q8_mapped_down=self.q8_mapped_down,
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
                    ffn=cfg.expert_feed_forward_length,
                    experts=cfg.expert_count,
                    top_k=cfg.expert_used_count,
                    runtime=self.runtime,
                    pending_write=pending_write,
                    defer_write=deferred, stream=stream,
                    consumed_rows=consumed_rows,
                ).ptr
            pending_write = deferred[0] if deferred else None
        flush_pending(residual_ptr)
        return residual_ptr

    def prefill_serial(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        capture_hidden_seeds: bool = False,
        capture_logits: bool = True,
        capture_target_hidden: bool = True,
    ) -> Qwen4ExpTokenResult:
        if not token_ids:
            raise ValueError("Qwen4Exp prefill requires at least one token")
        self.reset()
        result = None
        captured: list[np.ndarray] = []
        for index, token in enumerate(token_ids):
            result = self.step(
                int(token),
                capture_hidden_seed=capture_hidden_seeds,
                capture_logits=(capture_logits if index + 1 == len(token_ids) else False),
                capture_target_hidden=capture_target_hidden,
            )
            if result.hidden_seeds is not None:
                captured.append(result.hidden_seeds)
        assert result is not None
        if not capture_hidden_seeds:
            return result
        return Qwen4ExpTokenResult(
            result.token_id,
            result.logits,
            hidden_seeds=np.concatenate(captured, axis=0),
        )

    def prefill_chunk_grid(self, length: int) -> tuple[int, int] | None:
        """Regular stride and final split for the 16-head wide attention route."""
        cap = self.prefill_chunk_size
        if length <= cap or cap < 1024 or cap % 512 or not self.qsa_wmma_enabled:
            return None
        cfg = self.config
        if cfg.attention_head_count != 16 or not qsa_wmma_geometry_supported(
            query_heads=cfg.attention_head_count, kv_heads=cfg.attention_kv_head_count,
            head_dim=cfg.attention_key_length, compression_ratio=cfg.qsa_compression_ratio,
            context_tokens=self.position + length, query_rows=512,
        ):
            return None
        split = (length - 1) // cap * cap
        # Borrow a full tile, keeping both chunks aligned to the wide route.
        # Very short tails are faster on the existing decode-shaped kernels.
        if 16 <= length - split < 512:
            split -= 512
        return cap, split

    def prefill_chunk_limit(self, remaining: int, cap: int) -> int:
        """Never extend the scheduler's budget or split a reduced quantum."""
        if cap != self.prefill_chunk_size or remaining <= cap:
            return cap
        grid = self.prefill_chunk_grid(remaining)
        return min(cap, grid[1]) if grid is not None else cap

    def _prefill_chunked_impl(self, token_ids, **kwargs):
        steps = self._prefill_chunked_steps(token_ids, **kwargs)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _prefill_chunked_steps(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        capture_hidden_seeds: bool = False,
        capture_logits: bool = True,
        capture_target_hidden: bool = True,
        images: Any | None = None,
        rope: np.ndarray | None = None,
        reset: bool = True,
        yield_layers: bool = False,
        hidden_seed_consumer=None,
        final_chunk: bool = True,
    ):
        if not token_ids:
            raise ValueError("Qwen4Exp prefill requires at least one token")
        start_position = 0 if reset else self.position
        if start_position + len(token_ids) > self.max_sequence_length:
            raise ValueError("Qwen4Exp prefill exceeds sequence capacity")
        if reset:
            self.reset()
        if rope is not None:
            self.read_images(images, rope)
        last_residual_ptr = 0
        captured: list[np.ndarray] = []
        values = tuple(int(token) for token in token_ids)
        raw_policy = resolve_raw_prefill_policy(self)
        selected_raw_rowbatch = raw_policy.rowbatch
        selected_raw_variant = raw_policy.variant
        if selected_raw_variant == "coltile8" and self.q8_wave_scale_prefill:
            selected_raw_variant = "coltile8_wave_scale"
        q8_wmma_scope = resolve_q8_wmma_layers(self)

        layer_types = tuple(getattr(self.config, "layer_types", ()) or ())
        allow_tail_skip = bool(
            not capture_hidden_seeds
            and bool(layer_types)
            and layer_types[-1] == "qsa"
        )
        cap = self.prefill_chunk_size
        start = 0
        while start < len(values):
            remaining = len(values) - start
            size = self.prefill_chunk_limit(remaining, cap) if remaining > cap else remaining
            stop = start + size
            if allow_tail_skip and ((not final_chunk) or stop < len(values)):
                last_layer_consumed_rows = ()
            else:
                last_layer_consumed_rows = None
            with (
                raw_k_prefill_rowbatch_session(selected_raw_rowbatch),
                raw_k_prefill_variant_session(selected_raw_variant),
                _q8_wmma_scope_sessions(q8_wmma_scope, self),
                q8_dense_wide_policy_session(resolve_q8_dense_wide_policy(self)),
                q8_dpp_reduction_session(resolve_q8_dpp_reduction(self)),
                _q4k_rowtile_owner_context(self),
                self._q8_mmq_prefill_context(),
                self._wide_f16_activation_context(),
                _loom_prefill(self, size),
                _qwen4_exp_q8_tile_scope(self),
                _small_piece(self, size),
                _prompt_writes(self),
            ):
                chunk_kwargs = dict(
                    capture_hidden_seeds=capture_hidden_seeds and hidden_seed_consumer is None,
                    last_layer_consumed_rows=last_layer_consumed_rows,
                )
                chunk = values[start:stop]
                start = stop
                if yield_layers:
                    last_residual_ptr, hidden_rows = yield from self._prefill_chunk_steps(
                        chunk, yield_layers=True, **chunk_kwargs,
                    )
                else:
                    last_residual_ptr, hidden_rows = self._prefill_chunk(chunk, **chunk_kwargs)
            if hidden_seed_consumer is not None:
                # Borrow only until this synchronous callback returns, before
                # another chunk can reuse the target scratch. Restore target
                # projection contexts first; the predictor has its own policy.
                stride = self.config.residual_width * DType.BF16.itemsize
                view = DeviceBuffer(last_residual_ptr - (len(chunk) - 1) * stride,
                                    len(chunk) * stride)
                last_seed = hidden_seed_consumer(chunk, view)
                if capture_hidden_seeds:
                    captured[:] = [np.asarray(last_seed, dtype=np.float32).reshape(1, -1)]
            elif hidden_rows is not None:
                captured.append(hidden_rows)
        cfg = self.config
        if not final_chunk and allow_tail_skip:
            return Qwen4ExpTokenResult(token_id=0, logits=None, hidden_seeds=None)
        assert self.head_scratch is not None
        if capture_target_hidden:
            self.runtime.memcpy(
                self.last_target_hidden.ptr,
                last_residual_ptr,
                self.last_target_hidden.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        head_read = run_qwen4_exp_gr_read(
            last_residual_ptr,
            self.resident.weight("root.head_hc_norm").allocation("raw").tensor.ptr,
            self.resident.weight("root.head_hc_down"),
            self.resident.weight("root.head_hc_up"),
            None,
            self.head_scratch,
            gr_wave_scale=self.gr_wave_scale,
            gr_wide=self.gr_wide,
            gr_dpp_reduction=self.gr_dpp_reduction,
            gr_iu8_policy=self.gr_iu8_policy,
            rows=1,
            branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank,
            runtime=self.runtime,
        )
        self._launch_single_row_head(head_read.mixed.ptr)
        return self._finish_lm_head(
            capture_logits=capture_logits,
            hidden_seeds=(
                np.concatenate(captured, axis=0)
                if capture_hidden_seeds
                else None
            ),
        )

    def prefill_append_resumable(self, token_ids, *, time_budget_seconds=None, finish_seconds=0.0,
                                 final_chunk=True, **kwargs):
        """Advance prepared prompt work to a quiescent layer boundary.

        The saved Python context isolates dispatch sessions while suspended.
        Device state and scratch remain owned by this request's staging runner.
        A layer cannot be interrupted; the time budget is a target, not a bound.
        A piece that ends within ``finish_seconds``, judged by the pace of its
        layers so far, goes on to its end: every turn more costs its request a
        pass of the others.
        """
        tokens = tuple(int(token) for token in token_ids)
        if time_budget_seconds is None:
            # A Radeon 8060S reads 1,000 tokens in 0.4 s. The others wait no longer for them than in two turns together.
            time_budget_seconds, finish_seconds = 0.15, 0.4
        if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
            raise ValueError("prefill time budget must be finite and positive")
        self._require_open()
        pending = getattr(self, "_pending_prefill_append", None)
        if pending is None:
            context = contextvars.copy_context()
            steps = self._prefill_chunked_steps(
                tokens, reset=False, yield_layers=True, final_chunk=final_chunk, **kwargs
            )
            pending = (context, steps, tokens)
            self._pending_prefill_append = pending
        context, steps, expected = pending
        if tokens != expected:
            raise ValueError("resumed prefill must name the same prompt chunk")
        started, ran = time.perf_counter(), 0
        try:
            while True:
                left = context.run(next, steps)  # Layers that this piece still has to go through.
                ran += 1
                spent = time.perf_counter() - started
                if left and spent >= time_budget_seconds and spent * (1 + left / ran) > finish_seconds:
                    return None
        except StopIteration as done:
            self._pending_prefill_append = None
            return done.value
        except BaseException:
            context.run(steps.close)
            self._pending_prefill_append = None
            raise

    def prefill_append(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        capture_hidden_seeds: bool = False,
        capture_logits: bool = True,
        capture_target_hidden: bool = True,
        hidden_seed_consumer=None,
        final_chunk: bool = True,
    ) -> Qwen4ExpTokenResult:
        """Append prompt work to the current request using its prepared workspace.

        The caller owns reset, chunk boundaries and request retirement. Each
        call restores dispatch contexts before returning to the scheduler; no
        context manager or temporary workspace binding spans another request.
        A hidden consumer synchronously receives each chunk's borrowed BF16
        rows and returns its final host seed. With a consumer, hidden capture
        returns only that final row rather than downloading the entire prompt.
        Without hidden capture the consumer may read the mixer taps only: the
        rows it gets lack the last layer's output where nothing else needs it.
        """
        return self._prefill_chunked_impl(
            token_ids,
            capture_hidden_seeds=capture_hidden_seeds,
            capture_logits=capture_logits,
            capture_target_hidden=capture_target_hidden,
            hidden_seed_consumer=hidden_seed_consumer,
            reset=False,
            final_chunk=final_chunk,
        )

    def prefill(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        capture_hidden_seeds: bool = False,
        capture_logits: bool = True,
        capture_target_hidden: bool = True,
        images: Any | None = None,
        rope: np.ndarray | None = None,
        hidden_seed_consumer=None,
        final_chunk: bool = True,
    ) -> Qwen4ExpTokenResult:
        return self._prefill_chunked_impl(
            token_ids,
            capture_hidden_seeds=capture_hidden_seeds,
            capture_logits=capture_logits,
            capture_target_hidden=capture_target_hidden,
            images=images,
            rope=rope,
            hidden_seed_consumer=hidden_seed_consumer,
            final_chunk=final_chunk,
        )

    def generate(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        max_new_tokens: int,
    ) -> tuple[int, ...]:
        count = int(max_new_tokens)
        if count <= 0:
            raise ValueError("max_new_tokens must be positive")
        result = self.prefill(
            token_ids,
            capture_logits=False,
            capture_target_hidden=False,
        )
        output: list[int] = []
        for index in range(count):
            output.append(result.token_id)
            if index + 1 < count:
                result = self.step(
                    result.token_id,
                    capture_logits=False,
                    capture_target_hidden=False,
                    token_id_resident=True,
                )
        return tuple(output)

    def close(self) -> None:
        if self.closed:
            return
        pending = getattr(self, "_pending_prefill_append", None)
        if pending is not None:
            context, steps, _ = pending
            context.run(steps.close)
            self._pending_prefill_append = None
        if self.moe_graph_cache is not None:
            self.moe_graph_cache.close()
            self.moe_graph_cache = None
        if getattr(self, "layer_graph_cache", None) is not None:
            self.layer_graph_cache.close()
            self.layer_graph_cache = None
        if getattr(self, '_verify_replay', None) is not None:
            self._verify_replay.close()
            self._verify_replay = None
        for attribute in ("_native_sampler_workspace_obj", "_grammar_native_workspace_obj"):
            workspace = getattr(self, attribute, None)
            if workspace is not None:
                workspace.close()
                setattr(self, attribute, None)
        grammar_mask_buf = getattr(self, "_grammar_mask_words_buf", None)
        if grammar_mask_buf is not None:
            free(grammar_mask_buf, runtime=self.runtime)
            self._grammar_mask_words_buf = None
        if self._target_verify_output is not None:
            self._target_verify_output.close()
            self._target_verify_output = None
        if self._device_transaction_snapshot is not None:
            self._device_transaction_snapshot.close()
            self._device_transaction_snapshot = None
            self._device_transaction_lease = False
        for buffer in getattr(self, "_verify_rows_buffers", {}).values():
            free(buffer, runtime=self.runtime)
        self._verify_rows_buffers = {}
        self._verify_rows_capacity = 0
        self._verify_rows_replay = False
        self._pending_verify_block = None
        self._pending_verify_replay = False
        if getattr(self, '_loom_gdn', None) is not None:
            self._loom_gdn.close()
            self._loom_gdn = None
        for name in ('_loom_experts', '_loom_experts_padded', '_side_queue'):
            if getattr(self, name, None) is not None:
                getattr(self, name).close()
                setattr(self, name, None)
        if getattr(self, '_loom_verify', None) is not None:
            self._loom_verify.close()
            self._loom_verify = None
        if getattr(self, '_loom_q8', None) is not None:
            self._loom_q8.close()
            self._loom_q8 = None
        if self._q8_mmq_weight_sidecars is not None:
            self._q8_mmq_weight_sidecars.close()
            self._q8_mmq_weight_sidecars = None
        self._q8_mmq_policy = None
        self._q8_mmq_library = None
        self._q8_mmq_buffers = ()
        for workspace in reversed(getattr(self, "_prefill_workspaces", ())):
            workspace.close_inputs()
        self._prefill_buffers = []
        for buffer in reversed(self._buffers):
            free(buffer, runtime=self.runtime)
        self._buffers = []
        self._wide_f16_activation_buffer = None
        for state in reversed(self.index_states):
            state.close()
        self.index_states = ()
        for state in reversed(self.attention_states):
            state.close()
        self.attention_states = ()
        if self._shared_position_context is not None:
            free(self._shared_position_context, runtime=self.runtime)
            self._shared_position_context = None
            self._shared_position_context_host = None
        for workspace in reversed(getattr(self, "_prefill_workspaces", ())):
            workspace.close()
        self._prefill_workspaces = []
        for owner in (
            self.head_scratch,
            self.ple_scratch,
            self.qsa_scratch,
            self.gdn_scratch,
            self.state,
        ):
            if owner is not None:
                owner.close()
        self.closed = True

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp resident model runner is closed")


__all__ = [
    "Qwen4ExpDecodeState",
    "bind_qwen4_exp_gdn_layer",
    "bind_qwen4_exp_qsa_layer",
    "Qwen4ExpDecodeStateSnapshot",
    "Qwen4ExpDecodeStateDeviceSnapshot",
    "Qwen4ExpDenseAttentionState",
    "Qwen4ExpGDNLayerDeviceWeights",
    "Qwen4ExpGDNLayerScratch",
    "Qwen4ExpGDNMixerDeviceWeights",
    "Qwen4ExpGDNScratch",
    "Qwen4ExpGGUFResidentModelRunner",
    "Qwen4ExpHostQSAIndexSnapshot",
    "Qwen4ExpHostQSAIndexState",
    "Qwen4ExpGRDeviceWeights",
    "Qwen4ExpGRReadDeviceResult",
    "Qwen4ExpMoEDeviceResult",
    "Qwen4ExpMoEScratch",
    "Qwen4ExpGRScratch",
    "Qwen4ExpPLEScratch",
    "Qwen4ExpQSAIndexDeviceState",
    "Qwen4ExpQSAPrefillMetadata",
    "Qwen4ExpRunnerSnapshot",
    "Qwen4ExpRunnerDeviceTransaction",
    "Qwen4ExpTokenResult",
    "Qwen4ExpTargetAcceptResult",
    "Qwen4ExpTargetVerifyOutput",
    "Qwen4ExpTargetVerifyResult",
    "Qwen4ExpQSALayerDeviceWeights",
    "Qwen4ExpQSALayerScratch",
    "Qwen4ExpQSAMixerDeviceWeights",
    "Qwen4ExpQSAScratch",
    "run_qwen4_exp_dense_qsa_layer",
    "run_qwen4_exp_dense_qsa_token_mixer",
    "run_qwen4_exp_qsa_prefill_token_mixer",
    "stage_qwen4_exp_ple_rows",
    "run_qwen4_exp_gdn_layer",
    "run_qwen4_exp_qsa_prefill_layer",
    "run_qwen4_exp_gdn_token_mixer",
    "run_qwen4_exp_moe",
    "run_qwen4_exp_ple",
    "run_qwen4_exp_gr_read",
]
