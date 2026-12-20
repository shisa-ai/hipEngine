"""Raw-pointer wrappers for Qwen3.5 paged full-attention decode kernels."""

from __future__ import annotations

import ctypes
from dataclasses import replace
from functools import partial
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.dtype import DType
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.core.tensor import Tensor
from hipengine.kernels.registry import KernelKey, register
from hipengine.kvcache import KVLiveSpans

_SOURCE = Path(__file__).with_name("paged_attn_decode.hip")
_OUTPUT_NAME = "qwen35_paged_attn_decode.so"
_SYMBOL_GATE_MUL_BF16 = "hipengine_qwen35_full_attn_gate_mul_bf16"
_SYMBOL_GATE_MUL_FP16 = "hipengine_qwen35_full_attn_gate_mul_fp16"
_SYMBOL_DENSE_CONTEXT = "hipengine_qwen35_full_attn_decode_context_bf16"
_SYMBOL_CONTEXT = "hipengine_qwen35_paged_full_attn_decode_context_bf16_spans"
_SYMBOL_CONTEXT_BATCH = "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_spans"
_SYMBOL_CONTEXT_BATCH_FIXED256 = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans"
)
_SYMBOL_CONTEXT_BATCH_FIXED256_THREADS = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_threads_spans"
)
_SYMBOL_CONTEXT_BATCH_C1_EXACT = "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_c1_exact_spans"
_SYMBOL_CONTEXT_OFFSETS_FIT_INT32 = "hipengine_qwen35_fullattn_context_offsets_fit_int32"
_SYMBOL_CONTEXT_BATCH_FIXED256_EXPERIMENT = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_experiment_spans"
)
_SYMBOL_CONTEXT_BATCH_FIXED256_PROMOTED = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_promoted_spans"
)
_SYMBOL_CONTEXT_BATCH_Q3_C1_EXACT = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_q3_c1_exact_spans"
)
_SYMBOL_CONTEXT_BATCH_SHARED_NATIVE_EXACT = (
    "hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_shared_native_exact_spans"
)
_SYMBOL_SPLIT_CONTEXT = "hipengine_qwen35_paged_full_attn_decode_split_k_context_bf16_spans"
_SYMBOL_SPLIT_WARP_CONTEXT = "hipengine_qwen35_paged_full_attn_decode_split_k_warp_context_bf16_spans"
_SYMBOL_SPLIT_WARP_CONTEXT_BATCH = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_warp_context_batch_bf16_spans"
)
_SYMBOL_SPLIT_GQA_CONTEXT = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_bf16_spans"
_SYMBOL_SPLIT_GQA_CONTEXT_BATCH = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_batch_bf16_spans"
_SYMBOL_SPLIT_REDUCE = "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_f32"
_SYMBOL_SPLIT_REDUCE_GATE_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_f32"
_SYMBOL_PREFILL_GQA_GATE_FP16 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans"
_SYMBOL_PREFILL_GQA_GATE_TREE_FP16 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_spans"
_SYMBOL_PREFILL_VARLEN_GQA_GATE_FP16 = "hipengine_qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_spans"
_SYMBOL_SPLIT_REDUCE_GATE_BF16 = "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16"
_SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16_batch"
)
_SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH_STRIDED = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16_batch_strided"
)
_SYMBOL_SPLIT_PARALLEL_REDUCE_GATE_BF16 = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_parallel_reduce_gate_bf16"
)
_SYMBOL_SPLIT_REDUCE_GATE_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_fp16"
_SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16_batch"
)
_SYMBOL_SPLIT_REDUCE_GATE_FP16_BATCH = "hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_fp16_batch"
_SYMBOL_SPLIT_GQA_GATE_FP16_BATCH_DIRECT = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_spans"
)
_SYMBOL_GATE_MUL_BF16_TO_BF16 = "hipengine_qwen35_full_attn_gate_mul_bf16_to_bf16"
_SYMBOL_SPLIT_GQA_INT8_CONTEXT_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_f32_spans"
_SYMBOL_SPLIT_GQA_INT8_CONTEXT_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_fp16_spans"
_SYMBOL_SPLIT_GQA_INT8_WMMA_CONTEXT_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma_scale_f32_spans"
_SYMBOL_SPLIT_GQA_INT8_WMMA_CONTEXT_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma_scale_fp16_spans"
_SYMBOL_SPLIT_GQA_INT8_CONTEXT_BATCH_F32 = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_f32_batch_spans"
)
_SYMBOL_SPLIT_GQA_INT8_CONTEXT_BATCH_FP16 = (
    "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_fp16_batch_spans"
)
_SYMBOL_SPLIT_GQA_INT8_BLOCK16_CONTEXT_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16_scale_f32_spans"
_SYMBOL_SPLIT_GQA_INT8_BLOCK16_CONTEXT_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16_scale_fp16_spans"
_SYMBOL_SPLIT_GQA_INT8_HADAMARD_GROUP32_CONTEXT_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_hadamard_group32_scale_f32_spans"
_SYMBOL_SPLIT_GQA_INT8_HADAMARD_GROUP32_CONTEXT_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_hadamard_group32_scale_fp16_spans"
_SYMBOL_SPLIT_GQA_INT8_KEY_BF16_VALUE_CONTEXT_F32 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value_scale_f32_spans"
_SYMBOL_SPLIT_GQA_INT8_KEY_BF16_VALUE_CONTEXT_FP16 = "hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value_scale_fp16_spans"
_SYMBOL_PREFILL_GQA_GATE_BF16 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans"
_SYMBOL_PREFILL_GQA_GATE_BF16_GLOBAL_SCORES = (
    "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_global_scores_spans"
)
_SYMBOL_PREFILL_GQA_GATE_BF16_DECODE_ORDER = (
    "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_decode_order_spans"
)
_SYMBOL_PREFILL_GQA_GATE_INT8_F32 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_spans"
_SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT = (
    "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_spans"
)
_SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT_FLASH = (
    "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_flash_spans"
)
_SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT_WMMA = (
    "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_wmma_spans"
)
_SYMBOL_PREFILL_GQA_GATE_INT8_FP16 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_fp16_spans"
_SYMBOL_PREFILL_GQA_GATE_INT8_HADAMARD_GROUP32_F32 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_hadamard_group32_scale_f32_spans"
_SYMBOL_PREFILL_GQA_GATE_INT8_HADAMARD_GROUP32_FP16 = "hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_hadamard_group32_scale_fp16_spans"


def plan_qwen35_paged_attn_decode_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="qwen35_paged_attn_decode",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_qwen35_paged_attn_decode(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="qwen35_paged_attn_decode",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def qwen35_full_attn_gate_mul_bf16(
    attn_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    total: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply BF16 sigmoid gate to a contiguous FP32 full-attention output."""

    _check_positive(total, "total")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GATE_MUL_BF16)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(attn_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(total),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_full_attn_gate_mul_fp16(
    attn_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    total: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply FP16 sigmoid gate to a contiguous FP32 full-attention output."""

    _check_positive(total, "total")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GATE_MUL_FP16)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(attn_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(total),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_full_attn_decode_context_bf16(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    context_len_ptr: int,
    max_context_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode dense BF16 full attention using a device context-length scalar."""

    _check_dense_decode_shape(max_context_len, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_DENSE_CONTEXT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(context_len_ptr),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode paged BF16 full attention using ``KVLiveSpans`` metadata.

    Fixed-page spans bridge to the preserved parent context-tensor kernel:
    ``spans.base_offsets`` is the int32 page table and ``spans.live_counts`` is
    the int64 context length tensor.
    """

    _check_decode_shape(spans, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_batch_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run batched Qwen3.5 paged attention context decode via row spans."""

    block_table_len = _check_decode_batch_shape(spans, rows, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the generic batch reduction with fixed 256-thread geometry."""

    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_FIXED256)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_fullattn_context_offsets_fit_int32(
    kv_capacity_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> bool:
    """Report whether the promoted route will use its int32 offset table.

    The guard bounds every element offset the per-token table can hold by the KV
    cache element count. A non-positive capacity means the caller cannot bound
    it, so the int64 table is used.
    """

    library = library or build_qwen35_paged_attn_decode(load=True)
    fn = getattr(library, _SYMBOL_CONTEXT_OFFSETS_FIT_INT32)
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int
    return bool(fn(ctypes.c_int64(kv_capacity_tokens),
                   ctypes.c_int64(num_kv_heads),
                   ctypes.c_int64(head_dim)))


def qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_experiment_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    variant: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run one measurement-only QK unroll depth for the context leaf.

    Every variant is intended to be byte-identical to the promoted route; the
    microbench asserts that before reporting any timing.
    """

    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_FIXED256_EXPERIMENT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_int64(variant),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)

def qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_promoted_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    kv_capacity_tokens: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the promoted full-attention context route.

    ``kv_capacity_tokens`` is the KV cache capacity in tokens. It bounds the
    widest element offset the per-token table can hold, so the int32 table is
    selected only when that range provably fits and the int64 table is used
    otherwise. The two routes are byte-identical; only the shared-memory request
    and the QK loop unroll differ. Pass 0 when the capacity cannot be bounded.
    """

    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_FIXED256_PROMOTED)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_int64(kv_capacity_tokens),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


QSA_DENSE_HEAD_PAIR_VARIANT = "h256_head_pair_initial_spans_exact"
_QSA_DENSE_HEAD_PAIR_ARGS = (ctypes.c_void_p,) * 6 + (ctypes.c_int64,) * 4 + (ctypes.c_void_p,)


def qwen4_qsa_dense_head_pair_spans(
    query_ptr: int, key_cache_ptr: int, value_cache_ptr: int, out_ptr: int,
    spans: KVLiveSpans, rows: int, max_context_len: int, block_size: int,
    num_q_heads: int, num_kv_heads: int, head_dim: int, scale: float,
    kv_capacity_tokens: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Share BF16 loads across two heads while retaining fixed256 arithmetic."""
    if not 320 <= rows == max_context_len <= 768 or (
        block_size, num_q_heads, num_kv_heads, head_dim, scale
    ) != (256, 16, 2, 256, 0.0625):
        raise ValueError("dense head pair requires an initial 320–768 row H256 QSA chunk")
    if not rows <= kv_capacity_tokens <= (2**31 - 1) // 512:
        raise ValueError("dense head pair requires a bounded int32 KV element range")
    pages = _check_decode_batch_shape(
        spans, rows, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_qsa_dense_head_pair_spans",
                          _QSA_DENSE_HEAD_PAIR_ARGS, ctypes.c_int)
    _check_launch(runtime, fn(
        query_ptr, key_cache_ptr, value_cache_ptr, out_ptr,
        spans.base_offsets.ptr, spans.live_counts.ptr, rows, max_context_len,
        pages, kv_capacity_tokens, stream,
    ))


def qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_threads_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the fixed256 context-batch body with a runtime block width.

    Production-geometry probe, not a strict variant: ``threads != 256`` changes
    the warp reduction tree and value accumulation order, so output is not
    byte-exact versus the 256-thread c1-exact leaf.
    """

    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_FIXED256_THREADS)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_batch_c1_exact_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run batch decode with the c1 launch shape for bit-exact verifier rows."""

    block_table_len = _check_decode_batch_shape(spans, rows, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_C1_EXACT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_batch_q3_c1_exact_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the retained Q3 256-thread generic batch reduction."""

    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_Q3_C1_EXACT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_context_bf16_batch_shared_native_exact_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Batch verifier rows over one shared resident physical page table."""

    block_table_len = _check_decode_shared_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_CONTEXT_BATCH_SHARED_NATIVE_EXACT)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_split_k_warp_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent Qwen3.5 warp-specialized split-K context and reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_WARP_CONTEXT,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent Qwen3.5 grouped-GQA split-K context and reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_warp_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent warp-cooperative split-K context and BF16 gated reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_WARP_CONTEXT,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_warp_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent warp-cooperative split-K context and FP16 gated reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_WARP_CONTEXT,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent grouped-GQA split-K context and BF16 gated reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_parallel_reduce_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run grouped-GQA context plus a split-parallel BF16 gated reduction."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_PARALLEL_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_batch_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run row-batched grouped-GQA split-K context and BF16 gated reduce."""

    block_table_len = _check_qwen35_gqa_batch_shape(
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context_batch(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        block_table_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT_BATCH,
    )
    _launch_gate_reduce_batch(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        rows,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        context_len_ptr=spans.live_counts.ptr,
        chunk_size=chunk_size,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent grouped-GQA split-K context and FP16 gated reduce."""

    _check_qwen35_gqa_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run small-B row-batched Qwen3.5 GQA decode and FP16 gated reduce."""

    block_table_len = _check_qwen35_gqa_batch_shape(
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context_batch(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        block_table_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=_SYMBOL_SPLIT_GQA_CONTEXT_BATCH,
    )
    _launch_gate_reduce_batch(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16_BATCH,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        rows,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        context_len_ptr=spans.live_counts.ptr,
        chunk_size=chunk_size,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_warp_gate_bf16_batch_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run row-batched decode-order warp split-K with BF16 gate/output."""

    _launch_split_gate_batch(
        _SYMBOL_SPLIT_WARP_CONTEXT_BATCH,
        _SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        gate_ptr,
        out_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        gate_stride1,
        gate_stride2,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _launch_split_gate_batch(
    context_symbol: str,
    reduce_symbol: str,
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    block_table_len = _check_qwen35_gqa_batch_shape(
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context_batch(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        block_table_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        symbol=context_symbol,
    )
    _launch_gate_reduce_batch(
        reduce_symbol,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        rows,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        context_len_ptr=spans.live_counts.ptr,
        chunk_size=chunk_size,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the Qwen3.5 row-batched GQA decode directly gated for one split."""

    block_table_len = _check_qwen35_gqa_batch_shape(
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    if num_splits != 1:
        raise ValueError("direct Qwen3.5 GQA batch gate requires num_splits=1")
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SPLIT_GQA_GATE_FP16_BATCH_DIRECT)
    fn.argtypes = [
        ctypes.c_void_p,  # query
        ctypes.c_void_p,  # key_cache
        ctypes.c_void_p,  # value_cache
        ctypes.c_void_p,  # gate
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # base_offsets
        ctypes.c_void_p,  # live_counts
        ctypes.c_int64,   # rows
        ctypes.c_int64,   # chunk_size
        ctypes.c_int64,   # num_splits
        ctypes.c_int64,   # block_size
        ctypes.c_int64,   # block_table_len
        ctypes.c_int64,   # num_q_heads
        ctypes.c_int64,   # num_kv_heads
        ctypes.c_int64,   # head_dim
        ctypes.c_int64,   # gate_stride1
        ctypes.c_int64,   # gate_stride2
        ctypes.c_float,   # scale
        ctypes.c_void_p,  # stream
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run native append-then-attend causal GQA prefill with FP16 gate/output."""

    block_table_len = _check_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PREFILL_GQA_GATE_FP16)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_prefill_int8_gqa_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run streaming causal GQA prefill over INT8 per-token/head K/V.

    This is the INT8 retained-KV prefill path: it consumes the same paged
    cache and scale metadata used by decode and performs an online softmax
    reduction per row/head, without materializing a BF16 K/V oracle cache or
    row/head/split partial tensors proportional to context length.
    """

    block_table_len = _check_int8_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _int8_prefill_gqa_symbol(spans))
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_prefill_int8_gqa_gate_bf16_out_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run streaming causal GQA prefill over INT8 per-token/head K/V (BF16 out).

    Identical arithmetic to ``qwen35_paged_attn_prefill_int8_gqa_gate_fp16_spans``
    except the gated output is stored as BF16 bits for the GGUF resident
    (BF16-pipeline) route, matching every other owner of the ``full_gated``
    scratch buffer that feeds the attn_output projection.
    """

    block_table_len = _check_int8_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _int8_prefill_gqa_bf16out_symbol(spans))
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)



def qwen35_paged_attn_prefill_int8_gqa_gate_bf16_out_wmma_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the WMMA flash INT8 causal prefill with a BF16 output.

    Same INT8 store/scale contract and BF16 output bits as the sequential
    and flash kernels, with the score tiles computed by RDNA3 wave32 WMMA
    (fp16 operands, fp32 accumulate) after the Laguna/llama.cpp
    fattn-mma-f16 structure: one block per (kv head, eight query rows),
    K/V dequantized to fp16 in a reused LDS tile. Probabilities and the
    PV accumulation use the f16-accumulate structure of that lineage.
    Shipped for the 24/4/256 geometry with fp32 per-token/head scales;
    other shapes raise.
    """

    block_table_len = _check_int8_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    if num_q_heads != 24 or num_kv_heads != 4 or head_dim != 256:
        raise ValueError(
            "WMMA INT8 prefill requires the 24/4 GQA geometry with head_dim 256; "
            f"got {num_q_heads}/{num_kv_heads}/{head_dim}"
        )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT_WMMA)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_prefill_int8_gqa_gate_bf16_out_flash_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the GQA-grouped flash INT8 causal prefill with a BF16 output.

    Identical INT8 store/scale contract and BF16 output bits as the
    sequential kernel, restructured for prefill speed: one block per
    (kv head, query row), one warp per q head of the group, so the twelve
    q heads of a GQA group share every int8 K/V row through L1 instead of
    re-reading it per q head (the per-q-head kernels were bound by that
    12x traffic amplification). Online softmax keeps the running max/sum
    and per-lane output accumulators in registers: no score workspace, no
    split-K partials, and no reduce pass at any context length. Shipped for
    the 96 q head / 8 kv head / 128 dim geometry; other shapes raise.
    """

    block_table_len = _check_int8_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    if num_q_heads != 24 or num_kv_heads != 4 or head_dim != 256:
        raise ValueError(
            "flash INT8 prefill requires the 24/4 GQA geometry with head_dim 256; "
            f"got {num_q_heads}/{num_kv_heads}/{head_dim}"
        )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT_FLASH)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_prefill_int8_hadamard_group32_gqa_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run causal prefill directly over Hadamard-group32 INT8 K/V."""

    block_table_len = _check_int8_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _int8_hadamard_group32_prefill_gqa_symbol(spans))
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    ancestor_mask_ptr: int,
    tree_committed_count_ptr: int,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Tree-aware prefill GQA gate attention.

    Identical kernel layout to ``qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans``
    but adds an ``ancestor_mask`` (``[rows, rows]`` uint8) that filters the
    verifier-row block ``[tree_committed_count, tree_committed_count + rows)``
    inside the K cache.  Committed-context positions below
    ``tree_committed_count`` are visible to every row; the mask only constrains
    which verifier rows each query row can attend to.  Used by the DDTree
    full-attention verifier.
    """

    block_table_len = _check_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    if ancestor_mask_ptr <= 0:
        raise ValueError("ancestor_mask_ptr must reference a [rows, rows] uint8 device buffer")
    if tree_committed_count_ptr <= 0:
        raise ValueError("tree_committed_count_ptr must reference an int64 device scalar (graph-capture-safe)")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PREFILL_GQA_GATE_TREE_FP16)
    fn.argtypes = [
        ctypes.c_void_p,  # query
        ctypes.c_void_p,  # key_cache
        ctypes.c_void_p,  # value_cache
        ctypes.c_void_p,  # gate
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # block_tables
        ctypes.c_void_p,  # context_counts
        ctypes.c_void_p,  # row_positions
        ctypes.c_void_p,  # ancestor_mask
        ctypes.c_void_p,  # tree_committed_count_ptr
        ctypes.c_int64,   # rows
        ctypes.c_int64,   # max_context_len
        ctypes.c_int64,   # block_size
        ctypes.c_int64,   # block_table_len
        ctypes.c_int64,   # num_q_heads
        ctypes.c_int64,   # num_kv_heads
        ctypes.c_int64,   # head_dim
        ctypes.c_int64,   # gate_stride1
        ctypes.c_int64,   # gate_stride2
        ctypes.c_float,   # scale
        ctypes.c_void_p,  # stream
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_void_p(ancestor_mask_ptr),
        ctypes.c_void_p(tree_committed_count_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    cu_seqlens_q_ptr: int,
    cu_seqlens_k_ptr: int,
    rows: int,
    segments: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run varlen/block-diagonal append-then-attend prefill with FP16 gate/output.

    ``cu_seqlens_q`` and ``cu_seqlens_k`` are device int32 arrays with
    ``segments + 1`` entries. ``spans`` remains row-shaped so each packed query
    row can carry the block table and visible context for its owning request.
    """

    block_table_len = _check_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(segments, "segments")
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PREFILL_VARLEN_GQA_GATE_FP16)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_void_p(cu_seqlens_q_ptr),
        ctypes.c_void_p(cu_seqlens_k_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(segments),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_full_attn_decode_split_k_gate_f32_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent split-K paged BF16 attention and FP32 gated reduce via spans."""

    _check_split_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )

    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_F32,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )

def qwen35_paged_full_attn_decode_split_k_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent split-K paged BF16 attention and BF16 gated reduce via spans."""

    _check_split_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )

    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )

def qwen35_paged_full_attn_decode_split_k_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent split-K paged BF16 attention and FP16 gated reduce via spans."""

    _check_split_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )

    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_decode_split_k_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run parent split-K paged BF16 attention decode and reduce via spans."""

    _check_split_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )

    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )

def qwen35_full_attn_gate_mul_bf16_to_bf16(
    attn_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    total: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply BF16 sigmoid gate to a contiguous BF16 full-attention output."""

    _check_positive(total, "total")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GATE_MUL_BF16_TO_BF16)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(attn_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(total),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_decode_int8_gqa_splitk_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode Qwen3.5 grouped-GQA split-K attention directly from INT8 K/V + scales."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode grouped-GQA attention with INT8 WMMA QK and PV over INT8 K/V.

    Q and softmax P are quantized per row; V's per-token scale is folded into
    P before quantization. The exact scalar INT8 split-K owner remains the
    strict fallback. Requires ``chunk_size`` small enough for the ~24 KiB
    shared-memory layout (the production 256-token chunk fits).
    """

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    if chunk_size > 512:
        raise ValueError("INT8 WMMA split-K decode requires chunk_size <= 512")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_wmma_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_block16_gqa_splitk_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode Qwen3.5 grouped-GQA split-K attention from block16 INT8 K/V."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_block16_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode split-K GQA directly from Hadamard-group32 INT8 K/V."""

    _run_int8_hadamard_group32_decode(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        out_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        gate_ptr=None,
        gate_reduce_symbol=None,
        gate_stride1=1,
        gate_stride2=1,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode Hadamard-group32 INT8 GQA and apply a BF16 sigmoid gate."""

    _run_int8_hadamard_group32_decode(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        out_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        gate_ptr=gate_ptr,
        gate_reduce_symbol=_SYMBOL_SPLIT_REDUCE_GATE_BF16,
        gate_stride1=gate_stride1,
        gate_stride2=gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode Hadamard-group32 INT8 GQA and apply an FP16 sigmoid gate."""

    _run_int8_hadamard_group32_decode(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        out_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        gate_ptr=gate_ptr,
        gate_reduce_symbol=_SYMBOL_SPLIT_REDUCE_GATE_FP16,
        gate_stride1=gate_stride1,
        gate_stride2=gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _run_int8_hadamard_group32_decode(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    gate_ptr: int | None,
    gate_reduce_symbol: str | None,
    gate_stride1: int,
    gate_stride2: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    if gate_ptr is not None:
        _check_positive(gate_stride1, "gate_stride1")
        _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_hadamard_group32_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    if gate_ptr is None:
        _launch_reduce(
            partial_out_ptr,
            partial_m_ptr,
            partial_l_ptr,
            out_ptr,
            num_q_heads,
            num_splits,
            head_dim,
            stream=stream,
            library=library,
            runtime=runtime,
        )
    else:
        assert gate_reduce_symbol is not None
        _launch_gate_reduce(
            gate_reduce_symbol,
            partial_out_ptr,
            partial_m_ptr,
            partial_l_ptr,
            gate_ptr,
            out_ptr,
            num_q_heads,
            num_splits,
            head_dim,
            gate_stride1,
            gate_stride2,
            stream=stream,
            library=library,
            runtime=runtime,
        )


def qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode Qwen3.5 grouped-GQA split-K attention from INT8 K plus BF16 V."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=_metadata_v_scale_ptr(spans),
    )
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_key_bf16_value_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_reduce(
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )



def qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode INT8 WMMA grouped-GQA attention and apply BF16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    if chunk_size > 512:
        raise ValueError("INT8 WMMA split-K decode requires chunk_size <= 512")
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_wmma_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode INT8 WMMA grouped-GQA attention and apply FP16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    if chunk_size > 512:
        raise ValueError("INT8 WMMA split-K decode requires chunk_size <= 512")
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_wmma_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode INT8 grouped-GQA split-K attention and apply BF16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_batch_strided_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    query_row_stride: int,
    gate_row_stride: int,
    gate_head_stride: int,
    gate_dim_stride: int,
    out_row_stride: int,
    out_head_stride: int,
    out_dim_stride: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    _shared_table: bool = False,
) -> None:
    """Run row-batched INT8 GQA split-K with explicitly strided BF16 gate/output."""

    block_table_len = _check_int8_qwen35_gqa_batch_shape(
        spans,
        rows,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
        shared_table=_shared_table,
    )
    _check_minimum_stride(
        query_row_stride,
        num_q_heads * head_dim,
        "query_row_stride",
    )
    for value, name in (
        (gate_row_stride, "gate_row_stride"),
        (gate_head_stride, "gate_head_stride"),
        (gate_dim_stride, "gate_dim_stride"),
        (out_row_stride, "out_row_stride"),
        (out_head_stride, "out_head_stride"),
        (out_dim_stride, "out_dim_stride"),
    ):
        _check_positive(value, name)
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_gqa_split_context_batch(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        rows,
        query_row_stride,
        chunk_size,
        num_splits,
        block_size,
        block_table_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
        shared_table=_shared_table,
    )
    _launch_gate_reduce_batch_strided(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16_BATCH_STRIDED,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        rows,
        num_q_heads,
        num_splits,
        head_dim,
        gate_row_stride,
        gate_head_stride,
        gate_dim_stride,
        out_row_stride,
        out_head_stride,
        out_dim_stride,
        context_len_ptr=spans.live_counts.ptr,
        chunk_size=chunk_size,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_block16_gqa_splitk_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode block16 INT8 grouped-GQA split-K attention and apply BF16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_block16_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode INT8-key/BF16-value grouped-GQA split-K attention and apply BF16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=_metadata_v_scale_ptr(spans),
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_key_bf16_value_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_BF16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_attn_decode_int8_gqa_splitk_gate_fp16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode INT8 grouped-GQA split-K attention and apply FP16 sigmoid gate."""

    _check_int8_qwen35_gqa_shape(
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    _launch_int8_gqa_split_context(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    _launch_gate_reduce(
        _SYMBOL_SPLIT_REDUCE_GATE_FP16,
        partial_out_ptr,
        partial_m_ptr,
        partial_l_ptr,
        gate_ptr,
        out_ptr,
        num_q_heads,
        num_splits,
        head_dim,
        gate_stride1,
        gate_stride2,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    split_partial_out_ptr: int = 0,
    split_partial_m_ptr: int = 0,
    split_partial_l_ptr: int = 0,
    split_batch_rows: int = 0,
    split_count: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    global_score_workspace: bool = False,
) -> None:
    """Run native causal prefill, bounding score LDS with owned global scratch."""

    _check_prefill_gqa_shape(
        spans, rows, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim,
    )
    threads = 32 if max_context_len <= 1024 else 64
    use_global_scores = global_score_workspace or (max_context_len + threads + head_dim) * 4 > 65536
    if use_global_scores:
        # The existing split partial-output arena is dead during this leaf.
        # Its capacity is [split_batch_rows, Q heads, split_count, head_dim]
        # FP32 elements. Reuse it, without allocations or context-sized LDS.
        if split_partial_out_ptr <= 0 or split_batch_rows <= 0 or split_count <= 0:
            raise ValueError("global-score prefill requires an owned nonzero workspace")
        workspace_rows = min(
            int(split_batch_rows),
            int(split_batch_rows) * int(split_count) * int(head_dim) // int(max_context_len),
        )
        if workspace_rows <= 0:
            raise ValueError("global-score prefill workspace cannot hold one query row")
        q_row_bytes = num_q_heads * head_dim * DType.FP32.itemsize
        lowp_row_bytes = num_q_heads * head_dim * DType.BF16.itemsize
        gate_row_bytes = num_q_heads * gate_stride1 * DType.BF16.itemsize
        for start in range(0, int(rows), workspace_rows):
            batch_rows = min(workspace_rows, int(rows) - start)
            _launch_prefill_gqa_gate(
                _SYMBOL_PREFILL_GQA_GATE_BF16_GLOBAL_SCORES,
                query_ptr + start * q_row_bytes,
                key_cache_ptr,
                value_cache_ptr,
                gate_ptr + start * gate_row_bytes,
                out_ptr + start * lowp_row_bytes,
                _slice_uniform_spans(spans, start, batch_rows),
                batch_rows, max_context_len, block_size, num_q_heads, num_kv_heads,
                head_dim, gate_stride1, gate_stride2, scale,
                stream=stream, library=library, runtime=runtime,
                score_workspace_ptr=split_partial_out_ptr,
                score_stride=max_context_len,
            )
        return
    _launch_prefill_gqa_gate(
        _SYMBOL_PREFILL_GQA_GATE_BF16,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        gate_ptr,
        out_ptr,
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        gate_stride1,
        gate_stride2,
        scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_paged_full_attn_prefill_gqa_gate_bf16_decode_order_spans(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    split_partial_out_ptr: int = 0,
    split_partial_m_ptr: int = 0,
    split_partial_l_ptr: int = 0,
    split_batch_rows: int = 0,
    split_count: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run BF16 prefill with the resident decode arithmetic by context."""

    rows = int(rows)
    max_context_len = int(max_context_len)
    chunk_start = max_context_len - rows
    if rows <= 0 or chunk_start < 0:
        raise ValueError("decode-order prefill rows must end at max_context_len")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()

    # Resident decode uses the dense 256-thread wave partition below context
    # 1024. Only launch that kernel for the matching prefix; this also bounds
    # its dynamic score LDS independently of long prompt context.
    unsplit_rows = min(rows, max(0, 1023 - chunk_start))
    if unsplit_rows:
        _launch_prefill_gqa_gate(
            _SYMBOL_PREFILL_GQA_GATE_BF16_DECODE_ORDER,
            query_ptr,
            key_cache_ptr,
            value_cache_ptr,
            gate_ptr,
            out_ptr,
            _slice_uniform_spans(spans, 0, unsplit_rows),
            unsplit_rows,
            chunk_start + unsplit_rows,
            block_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            gate_stride1,
            gate_stride2,
            scale,
            stream=stream,
            library=library,
            runtime=runtime,
        )

    if unsplit_rows == rows:
        return
    if min(split_partial_out_ptr, split_partial_m_ptr, split_partial_l_ptr) <= 0:
        raise ValueError("decode-order split prefill requires nonzero partial workspaces")
    _check_positive(split_batch_rows, "split_batch_rows")
    _check_positive(split_count, "split_count")

    # The resident c=1 crossover keeps the per-Q-head warp producer below
    # context 4096. Prefill query batches provide enough independent blocks for
    # grouped-GQA sooner: use it from two rows while retaining the resident
    # singleton policy. Both producers preserve each Q head's arithmetic order.
    _launch_decode_order_split_range(
        qwen35_paged_full_attn_decode_split_k_warp_gate_bf16_batch_spans,
        qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_batch_spans,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        gate_ptr,
        out_ptr,
        split_partial_out_ptr,
        split_partial_m_ptr,
        split_partial_l_ptr,
        spans,
        row_start=unsplit_rows,
        row_end=rows,
        chunk_start=chunk_start,
        split_batch_rows=split_batch_rows,
        split_count=split_count,
        block_size=block_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        gate_stride1=gate_stride1,
        gate_stride2=gate_stride2,
        scale=scale,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _launch_decode_order_split_range(
    singleton_launch,
    grouped_launch,
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    *,
    row_start: int,
    row_end: int,
    chunk_start: int,
    split_batch_rows: int,
    split_count: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    q_row_bytes = num_q_heads * head_dim * DType.FP32.itemsize
    lowp_row_bytes = num_q_heads * head_dim * DType.BF16.itemsize
    for batch_start in range(int(row_start), int(row_end), int(split_batch_rows)):
        batch_end = min(int(row_end), batch_start + int(split_batch_rows))
        batch_rows = batch_end - batch_start
        max_batch_context = chunk_start + batch_end
        num_splits = (max_batch_context + block_size - 1) // block_size
        if num_splits > split_count:
            raise ValueError(
                f"decode-order split count {num_splits} exceeds workspace capacity {split_count}"
            )
        launch = (
            grouped_launch
            if batch_rows >= 2 or max_batch_context >= 4096
            else singleton_launch
        )
        launch(
            query_ptr + batch_start * q_row_bytes,
            key_cache_ptr,
            value_cache_ptr,
            gate_ptr + batch_start * lowp_row_bytes,
            out_ptr + batch_start * lowp_row_bytes,
            partial_out_ptr,
            partial_m_ptr,
            partial_l_ptr,
            _slice_uniform_spans(spans, batch_start, batch_rows),
            batch_rows,
            block_size,
            num_splits,
            block_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            gate_stride1,
            gate_stride2,
            scale,
            stream=stream,
            library=library,
            runtime=runtime,
        )


def _slice_uniform_spans(spans: KVLiveSpans, row_start: int, rows: int) -> KVLiveSpans:
    if spans.spans_mode != "uniform" or spans.base_offsets.ndim != 2:
        raise ValueError("decode-order prefill requires row-major uniform spans")
    if spans.token_positions is not None or spans.evict_mask is not None:
        raise ValueError("decode-order prefill does not support token-position or evict-mask slices")
    table_rows, block_table_len = spans.base_offsets.shape
    row_start = int(row_start)
    rows = int(rows)
    if row_start < 0 or rows <= 0 or row_start + rows > table_rows:
        raise ValueError("span slice is outside the available rows")

    def tensor_slice(tensor: Tensor | None, *, elements_per_row: int = 1) -> Tensor | None:
        if tensor is None:
            return None
        ptr = tensor.ptr + row_start * elements_per_row * tensor.dtype.itemsize
        shape = (rows, elements_per_row) if tensor.ndim == 2 else (rows,)
        return Tensor.from_handle(ptr, shape, tensor.dtype, tensor.device)

    return replace(
        spans,
        base_offsets=tensor_slice(spans.base_offsets, elements_per_row=block_table_len),
        live_counts=tensor_slice(spans.live_counts),
        request_ids=tensor_slice(spans.request_ids),
        row_positions=tensor_slice(spans.row_positions),
    )


def _launch_prefill_gqa_gate(
    symbol: str,
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
    score_workspace_ptr: int = 0,
    score_stride: int = 0,
) -> None:
    block_table_len = _check_prefill_gqa_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(gate_stride1, "gate_stride1")
    _check_positive(gate_stride2, "gate_stride2")
    library = library or build_qwen35_paged_attn_decode(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = (
        [ctypes.c_void_p] * 8
        + [ctypes.c_int64] * 9
        + [ctypes.c_float, ctypes.c_void_p]
    )
    extra_args = ()
    if symbol == _SYMBOL_PREFILL_GQA_GATE_BF16_GLOBAL_SCORES:
        if score_workspace_ptr <= 0 or score_stride < max_context_len:
            raise ValueError("global-score prefill workspace pointer/stride is invalid")
        fn.argtypes += [ctypes.c_void_p, ctypes.c_int64]
        extra_args = (ctypes.c_void_p(score_workspace_ptr), ctypes.c_int64(score_stride))
    fn.restype = ctypes.c_int
    row_positions_ptr = 0 if spans.row_positions is None else spans.row_positions.ptr
    err = fn(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_void_p(row_positions_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(max_context_len),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
        *extra_args,
    )
    _check_launch(runtime, err)


def _launch_int8_gqa_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    symbol = _int8_gqa_context_symbol(spans)
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_paged_attn_verify_int8_gqa_splitk_gate_bf16_spans(*args, **kwargs) -> None:
    """INT8 verifier rows over one shared page table and per-row causal counts.

    The call signature and strided output match the batch decode primitive.
    The registered c1 span leaf remains the independent row fallback.
    """

    qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_batch_strided_spans(
        *args, **kwargs, _shared_table=True,
    )


def _launch_int8_wmma_gqa_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    symbol = _int8_wmma_gqa_context_symbol(spans)
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_int8_gqa_split_context_batch(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    query_row_stride: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    block_table_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
    shared_table: bool = False,
) -> None:
    symbol = _int8_gqa_context_batch_symbol(spans)
    if shared_table:
        symbol = symbol.replace("_batch_spans", "_verify_chain_spans")
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(query_row_stride),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_int8_block16_gqa_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    symbol = _int8_block16_gqa_context_symbol(spans)
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_int8_hadamard_group32_gqa_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    v_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    split = getattr(library, _int8_hadamard_group32_gqa_context_symbol(spans))
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(v_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_int8_key_bf16_value_gqa_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    k_scale_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    symbol = _int8_key_bf16_value_gqa_context_symbol(spans)
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(k_scale_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _check_int8_qwen35_gqa_shape(
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    k_scale_ptr: int,
    v_scale_ptr: int,
) -> None:
    if spans.spans_mode != "uniform":
        raise ValueError("INT8 paged attention decode currently requires uniform spans")
    if spans.storage_dtype != DType.INT8_PER_TOKEN_HEAD:
        raise ValueError("INT8 paged attention decode requires int8_per_token_head storage spans")
    if spans.live_counts.dtype != DType.INT64:
        raise ValueError("INT8 paged attention decode requires int64 live_counts")
    _check_positive(chunk_size, "chunk_size")
    _check_positive(num_splits, "num_splits")
    _check_positive(block_size, "block_size")
    _check_positive(spans.base_offsets.numel, "block_table_len")
    _check_positive(num_q_heads, "num_q_heads")
    _check_positive(num_kv_heads, "num_kv_heads")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    _check_positive(head_dim, "head_dim")
    supported_gqa = (num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}
    if block_size != 256 or not supported_gqa or head_dim != 256:
        raise ValueError(
            "INT8 GQA split-K specialization requires block_size=256, head_dim=256, "
            "and (num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}"
        )
    if ((chunk_size * num_splits + block_size - 1) // block_size) > spans.base_offsets.numel:
        raise ValueError("span base_offsets block table is too short for max split-K context")
    _check_int8_scale_metadata(
        spans,
        block_size,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )


def _check_int8_qwen35_gqa_batch_shape(
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    k_scale_ptr: int,
    v_scale_ptr: int,
    shared_table: bool = False,
) -> int:
    if spans.spans_mode != "uniform":
        raise ValueError("INT8 paged attention batch decode currently requires uniform spans")
    if spans.storage_dtype != DType.INT8_PER_TOKEN_HEAD:
        raise ValueError("INT8 paged attention batch decode requires int8_per_token_head storage spans")
    if spans.live_counts.dtype != DType.INT64:
        raise ValueError("INT8 paged attention batch decode requires int64 live_counts")
    _check_positive(rows, "rows")
    _check_positive(chunk_size, "chunk_size")
    _check_positive(num_splits, "num_splits")
    _check_positive(block_size, "block_size")
    _check_positive(num_q_heads, "num_q_heads")
    _check_positive(num_kv_heads, "num_kv_heads")
    _check_positive(head_dim, "head_dim")
    if spans.live_counts.numel < rows:
        raise ValueError("live_counts must have at least rows entries")
    if shared_table:
        if spans.span_role != "verify_chain" or len(spans.base_offsets.shape) != 1:
            raise ValueError("INT8 verifier requires a single shared verify_chain page table")
        block_table_len = spans.base_offsets.numel
    else:
        if spans.base_offsets.numel % rows != 0:
            raise ValueError("INT8 batch block table must be row-major [rows, blocks]")
        block_table_len = spans.base_offsets.numel // rows
    if block_table_len <= 0:
        raise ValueError("block_table_len must be positive")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    supported_gqa = (num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}
    if block_size != 256 or not supported_gqa or head_dim != 256:
        raise ValueError(
            "INT8 GQA split-K batch specialization requires block_size=256, "
            "head_dim=256, and (num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}"
        )
    if ((chunk_size * num_splits + block_size - 1) // block_size) > block_table_len:
        raise ValueError("span base_offsets block table is too short for max split-K context")
    metadata = spans.scale_metadata
    if metadata is None or metadata.granularity != "per_token_head":
        raise ValueError("INT8 GQA split-K batch requires per_token_head scale metadata")
    _check_int8_scale_metadata(
        spans,
        block_size,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
        required_blocks=block_table_len,
    )
    return block_table_len


def _check_int8_prefill_gqa_shape(
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    k_scale_ptr: int,
    v_scale_ptr: int,
) -> int:
    if spans.spans_mode != "uniform":
        raise ValueError("INT8 paged attention prefill currently requires uniform spans")
    if spans.storage_dtype != DType.INT8_PER_TOKEN_HEAD:
        raise ValueError("INT8 paged attention prefill requires int8_per_token_head storage spans")
    if spans.live_counts.dtype != DType.INT64:
        raise ValueError("INT8 paged attention prefill requires int64 live_counts")
    _check_positive(rows, "rows")
    _check_positive(max_context_len, "max_context_len")
    _check_positive(block_size, "block_size")
    _check_positive(num_q_heads, "num_q_heads")
    _check_positive(num_kv_heads, "num_kv_heads")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    _check_positive(head_dim, "head_dim")
    if head_dim > 256:
        raise ValueError("INT8 paged attention prefill currently requires head_dim <= 256")
    if spans.live_counts.numel < rows:
        raise ValueError("live_counts must have at least rows entries")
    if spans.row_positions is not None and spans.row_positions.dtype != DType.INT64:
        raise ValueError("INT8 paged attention prefill row_positions must be int64 when provided")
    if spans.row_positions is not None and spans.row_positions.numel < rows:
        raise ValueError("row_positions must have at least rows entries")
    if spans.base_offsets.numel % rows != 0:
        raise ValueError("prefill block table must be row-major [rows, blocks]")
    block_table_len = spans.base_offsets.numel // rows
    if block_table_len <= 0:
        raise ValueError("block_table_len must be positive")
    if ((max_context_len + block_size - 1) // block_size) > block_table_len:
        raise ValueError("span base_offsets block table is too short for max prefill context")
    _check_int8_prefill_scale_metadata(
        spans,
        block_size,
        num_kv_heads,
        head_dim,
        k_scale_ptr=k_scale_ptr,
        v_scale_ptr=v_scale_ptr,
    )
    return block_table_len


def _check_int8_prefill_scale_metadata(
    spans: KVLiveSpans,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    k_scale_ptr: int,
    v_scale_ptr: int,
) -> None:
    metadata = spans.scale_metadata
    if metadata is None:  # defensive; KVLiveSpans rejects this combination first.
        raise ValueError("int8_per_token_head spans require scale metadata")
    if int(k_scale_ptr) != int(metadata.k_scale.ptr):
        raise ValueError("k_scale_ptr must match spans.scale_metadata.k_scale")
    if int(v_scale_ptr) != int(metadata.v_scale.ptr):
        raise ValueError("v_scale_ptr must match spans.scale_metadata.v_scale")
    if metadata.scale_dtype not in {DType.FP16, DType.FP32}:
        raise ValueError("INT8 attention scale metadata must be fp16 or fp32")
    if metadata.granularity == "per_token_head":
        if len(metadata.k_scale.shape) != 3 or len(metadata.v_scale.shape) != 3:
            raise ValueError("INT8 attention scale tensors must have shape [blocks, block_size, num_kv_heads]")
        scale_blocks, scale_block_size, scale_heads = (int(dim) for dim in metadata.k_scale.shape)
        v_scale_blocks, v_scale_block_size, v_scale_heads = (int(dim) for dim in metadata.v_scale.shape)
        if (
            scale_block_size != block_size
            or scale_heads != num_kv_heads
            or v_scale_block_size != block_size
            or v_scale_heads != num_kv_heads
        ):
            raise ValueError("INT8 attention scale tensor shape must match block_size and num_kv_heads")
    elif metadata.granularity in {"block16", "hadamard_group32"}:
        group_dim = 16 if metadata.granularity == "block16" else 32
        expected_groups = int(head_dim) // group_dim if int(head_dim) % group_dim == 0 else -1
        if len(metadata.k_scale.shape) != 4 or len(metadata.v_scale.shape) != 4:
            raise ValueError(
                f"{metadata.granularity} INT8 attention scale tensors must have shape "
                "[blocks, block_size, num_kv_heads, scale_groups]"
            )
        scale_blocks, scale_block_size, scale_heads, scale_dim_blocks = (
            int(dim) for dim in metadata.k_scale.shape
        )
        v_scale_blocks, v_scale_block_size, v_scale_heads, v_scale_dim_blocks = (
            int(dim) for dim in metadata.v_scale.shape
        )
        if (
            scale_block_size != block_size
            or scale_heads != num_kv_heads
            or scale_dim_blocks != expected_groups
            or v_scale_block_size != block_size
            or v_scale_heads != num_kv_heads
            or v_scale_dim_blocks != expected_groups
        ):
            raise ValueError(
                f"{metadata.granularity} INT8 attention scale tensor shape must match "
                f"block_size, num_kv_heads, and {expected_groups} scale groups"
            )
    else:
        raise ValueError(
            "INT8 attention scale granularity must be per_token_head, block16, or hadamard_group32"
        )
    if v_scale_blocks != scale_blocks:
        raise ValueError("INT8 attention key/value scale tensors must have the same block count")
    if scale_blocks <= 0:
        raise ValueError("INT8 attention scale tensors must have at least one block")


def _check_int8_scale_metadata(
    spans: KVLiveSpans,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    k_scale_ptr: int,
    v_scale_ptr: int,
    required_blocks: int | None = None,
) -> None:
    """Validate the INT8 scale planes against the spans they serve.

    ``required_blocks`` is the block-table length one row indexes: table
    entries are pool block indices, and the rows of a packed batch repeat
    their request's blocks, so the entry count is not a pool size. It defaults
    to the whole table, which is one row's for single-row decode.
    """
    metadata = spans.scale_metadata
    if metadata is None:  # defensive; KVLiveSpans rejects this combination first.
        raise ValueError("int8_per_token_head spans require scale metadata")
    if int(k_scale_ptr) != int(metadata.k_scale.ptr):
        raise ValueError("k_scale_ptr must match spans.scale_metadata.k_scale")
    if int(v_scale_ptr) != int(metadata.v_scale.ptr):
        raise ValueError("v_scale_ptr must match spans.scale_metadata.v_scale")
    if metadata.scale_dtype not in {DType.FP16, DType.FP32}:
        raise ValueError("INT8 attention scale metadata must be fp16 or fp32")
    if metadata.granularity == "per_token_head":
        if len(metadata.k_scale.shape) != 3:
            raise ValueError("INT8 attention scale tensors must have shape [blocks, block_size, num_kv_heads]")
        scale_blocks, scale_block_size, scale_heads = (int(dim) for dim in metadata.k_scale.shape)
        if scale_block_size != block_size or scale_heads != num_kv_heads:
            raise ValueError("INT8 attention scale tensor shape must match block_size and num_kv_heads")
    elif metadata.granularity in {"block16", "hadamard_group32"}:
        group_dim = 16 if metadata.granularity == "block16" else 32
        expected_groups = int(head_dim) // group_dim if int(head_dim) % group_dim == 0 else -1
        if len(metadata.k_scale.shape) != 4:
            raise ValueError(
                f"{metadata.granularity} INT8 attention scale tensors must have shape "
                "[blocks, block_size, num_kv_heads, scale_groups]"
            )
        scale_blocks, scale_block_size, scale_heads, scale_dim_blocks = (
            int(dim) for dim in metadata.k_scale.shape
        )
        if (
            scale_block_size != block_size
            or scale_heads != num_kv_heads
            or scale_dim_blocks != expected_groups
        ):
            raise ValueError(
                f"{metadata.granularity} INT8 attention scale tensor shape must match "
                f"block_size, num_kv_heads, and {expected_groups} scale groups"
            )
    else:
        raise ValueError(
            "INT8 attention scale granularity must be per_token_head, block16, or hadamard_group32"
        )
    if required_blocks is None:
        required_blocks = spans.base_offsets.numel
    if scale_blocks < int(required_blocks):
        raise ValueError("INT8 attention scale tensors must cover the paged block table")


def _int8_gqa_context_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_SPLIT_GQA_INT8_CONTEXT_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_CONTEXT_FP16
    return _SYMBOL_SPLIT_GQA_INT8_CONTEXT_F32


def _int8_wmma_gqa_context_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_WMMA_CONTEXT_FP16
    return _SYMBOL_SPLIT_GQA_INT8_WMMA_CONTEXT_F32


def _int8_gqa_context_batch_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_SPLIT_GQA_INT8_CONTEXT_BATCH_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_CONTEXT_BATCH_FP16
    raise ValueError("per-token/head INT8 batch scales must use fp16 or fp32")


def _int8_block16_gqa_context_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_SPLIT_GQA_INT8_BLOCK16_CONTEXT_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_BLOCK16_CONTEXT_FP16
    return _SYMBOL_SPLIT_GQA_INT8_BLOCK16_CONTEXT_F32


def _int8_hadamard_group32_gqa_context_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_SPLIT_GQA_INT8_HADAMARD_GROUP32_CONTEXT_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_HADAMARD_GROUP32_CONTEXT_FP16
    raise ValueError("Hadamard-group32 INT8 scales must use fp16 or fp32")


def _int8_key_bf16_value_gqa_context_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_SPLIT_GQA_INT8_KEY_BF16_VALUE_CONTEXT_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_SPLIT_GQA_INT8_KEY_BF16_VALUE_CONTEXT_FP16
    return _SYMBOL_SPLIT_GQA_INT8_KEY_BF16_VALUE_CONTEXT_F32


def _metadata_v_scale_ptr(spans: KVLiveSpans) -> int:
    metadata = spans.scale_metadata
    return 0 if metadata is None else int(metadata.v_scale.ptr)


def _int8_prefill_gqa_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_PREFILL_GQA_GATE_INT8_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_PREFILL_GQA_GATE_INT8_FP16
    return _SYMBOL_PREFILL_GQA_GATE_INT8_F32


def _int8_prefill_gqa_bf16out_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP16:
        raise ValueError("GGUF bf16-out INT8 prefill requires fp32 scales")
    return _SYMBOL_PREFILL_GQA_GATE_INT8_F32_BF16OUT


def _int8_hadamard_group32_prefill_gqa_symbol(spans: KVLiveSpans) -> str:
    metadata = spans.scale_metadata
    scale_dtype = metadata.scale_dtype if metadata is not None else None
    if scale_dtype == DType.FP32:
        return _SYMBOL_PREFILL_GQA_GATE_INT8_HADAMARD_GROUP32_F32
    if scale_dtype == DType.FP16:
        return _SYMBOL_PREFILL_GQA_GATE_INT8_HADAMARD_GROUP32_FP16
    raise ValueError("Hadamard-group32 INT8 scales must use fp16 or fp32")


def register_qwen35_paged_attn_decode_kernels(*, replace: bool = True) -> None:
    register(
        KernelKey("hip_gfx1100", "full_attn_gate_mul", "w4_paro", "bf16"),
        qwen35_full_attn_gate_mul_bf16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_gate_mul", "w4_paro", "fp16"),
        qwen35_full_attn_gate_mul_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_decode", "w4_paro", "bf16_context"),
        qwen35_full_attn_decode_context_bf16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_context_spans"),
        qwen35_paged_full_attn_decode_context_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_context_batch_spans"),
        qwen35_paged_full_attn_decode_context_bf16_batch_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_context_batch_c1_exact_spans"),
        qwen35_paged_full_attn_decode_context_bf16_batch_c1_exact_spans,
        replace=replace,
    )
    # PARO's own name for the c1-exact batch-context contract. The shared
    # ``..._c1_exact_spans`` key above is repointed at the fixed256 body by the
    # gfx1151 package for the GGUF consumer; PARO resolves this name instead so
    # it keeps this body under its real backend key. Both names alias to the
    # same callable here; only the gfx1151 override distinguishes them.
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "w4_paro",
            "bf16_context_batch_c1_exact_paro_spans",
        ),
        qwen35_paged_full_attn_decode_context_bf16_batch_c1_exact_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "w4_paro",
            "bf16_context_batch_paged_c1_exact_spans",
        ),
        qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "gguf_ud_q3_k_m",
            "bf16_context_batch_native_exact_spans",
        ),
        qwen35_paged_full_attn_decode_context_bf16_batch_q3_c1_exact_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "gguf_q4_k_m",
            "bf16_context_batch_shared_native_exact_spans",
        ),
        qwen35_paged_full_attn_decode_context_bf16_batch_shared_native_exact_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_spans"),
        qwen35_paged_full_attn_decode_split_k_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_warp_spans"),
        qwen35_paged_full_attn_decode_split_k_warp_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_warp_gate_bf16_spans"),
        qwen35_paged_full_attn_decode_split_k_warp_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_warp_gate_fp16_spans"),
        qwen35_paged_full_attn_decode_split_k_warp_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gqa_spans"),
        qwen35_paged_full_attn_decode_split_k_gqa_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gqa_gate_bf16_spans"),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "w4_paro",
            "bf16_split_k_gqa_gate_bf16_batch_spans",
        ),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_batch_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "w4_paro",
            "bf16_split_k_gqa_gate_bf16_parallel_reduce_spans",
        ),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_bf16_parallel_reduce_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gqa_gate_fp16_spans"),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gqa_gate_fp16_batch_spans"),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gqa_gate_fp16_batch_direct_spans"),
        qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_prefill", "w4_paro", "qwen35_causal_gqa_gate_fp16"),
        qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_prefill", "w4_paro", "bf16_gqa_gate_fp16_spans"),
        qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_prefill", "w4_paro", "bf16_gqa_gate_bf16_spans"),
        qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_prefill", "int8_per_token_head", "per_token_head_gqa_gate_fp16_spans"),
        qwen35_paged_attn_prefill_int8_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_prefill",
            "int8_per_token_head",
            "per_token_head_gqa_gate_bf16_out_spans",
        ),
        qwen35_paged_attn_prefill_int8_gqa_gate_bf16_out_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_prefill",
            "int8_hadamard_group32",
            "hadamard_group32_gqa_gate_fp16_spans",
        ),
        qwen35_paged_attn_prefill_int8_hadamard_group32_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_prefill", "w4_paro", "qwen35_tree_gqa_gate_fp16"),
        qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_prefill", "w4_paro", "qwen35_varlen_causal_gqa_gate_fp16"),
        qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gate_f32_spans"),
        qwen35_paged_full_attn_decode_split_k_gate_f32_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gate_bf16_spans"),
        qwen35_paged_full_attn_decode_split_k_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "w4_paro", "bf16_split_k_gate_fp16_spans"),
        qwen35_paged_full_attn_decode_split_k_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "wmma_i8_gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "wmma_i8_gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "wmma_i8_gqa_splitk_gate_fp16_spans"),
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_key_bf16_value", "gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_block16", "gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_block16_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "int8_hadamard_group32",
            "hadamard_group32_gqa_splitk_spans",
        ),
        qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "int8_hadamard_group32",
            "hadamard_group32_gqa_splitk_gate_bf16_spans",
        ),
        qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "int8_hadamard_group32",
            "hadamard_group32_gqa_splitk_gate_fp16_spans",
        ),
        qwen35_paged_attn_decode_int8_hadamard_group32_gqa_splitk_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "gqa_splitk_gate_fp16_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "int8_per_token_head",
            "per_token_head_gqa_splitk_gate_bf16_batch_strided_spans",
        ),
        qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_batch_strided_spans,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "paged_attn_decode",
            "int8_per_token_head",
            "per_token_head_gqa_splitk_gate_bf16_verify_chain_spans",
        ),
        qwen35_paged_attn_verify_int8_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_key_bf16_value", "gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_block16", "gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_block16_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "per_token_head_gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_key_bf16_value", "per_token_head_gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_block16", "block16_gqa_splitk_spans"),
        qwen35_paged_attn_decode_int8_block16_gqa_splitk_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "per_token_head_gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_per_token_head", "per_token_head_gqa_splitk_gate_fp16_spans"),
        qwen35_paged_attn_decode_int8_gqa_splitk_gate_fp16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_key_bf16_value", "per_token_head_gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_key_bf16_value_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_decode", "int8_block16", "block16_gqa_splitk_gate_bf16_spans"),
        qwen35_paged_attn_decode_int8_block16_gqa_splitk_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_prefill", "gguf_qwen35", "causal_gqa_gate_bf16"),
        qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "full_attn_prefill", "gguf_qwen35", "causal_gqa_gate_bf16_global_scores"),
        partial(qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans, global_score_workspace=True),
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "full_attn_prefill",
            "gguf_ud_q3_k_m",
            "causal_gqa_gate_bf16",
        ),
        qwen35_paged_full_attn_prefill_gqa_gate_bf16_decode_order_spans,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "paged_attn_prefill", "gguf_qwen35", "bf16_gqa_gate_bf16_spans"),
        qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans,
        replace=replace,
    )


def _check_dense_decode_shape(
    max_context_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _check_positive(max_context_len, "max_context_len")
    _check_positive(num_q_heads, "num_q_heads")
    _check_positive(num_kv_heads, "num_kv_heads")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    _check_positive(head_dim, "head_dim")
    if head_dim > 256:
        raise ValueError("head_dim must be <= 256")


def _check_decode_shape(
    spans: KVLiveSpans,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    if spans.spans_mode != "uniform":
        raise ValueError("paged attention decode currently requires uniform spans")
    if spans.storage_dtype != DType.BF16:
        raise ValueError("paged attention decode currently requires bf16 storage spans")
    if spans.live_counts.dtype != DType.INT64:
        raise ValueError("paged attention decode parent bridge requires int64 live_counts")
    _check_positive(max_context_len, "max_context_len")
    _check_positive(block_size, "block_size")
    if block_size != 256:
        raise ValueError("paged attention decode parent kernel requires block_size=256")
    _check_positive(spans.base_offsets.numel, "block_table_len")
    _check_positive(num_q_heads, "num_q_heads")
    _check_positive(num_kv_heads, "num_kv_heads")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    _check_positive(head_dim, "head_dim")
    if head_dim > 256:
        raise ValueError("head_dim must be <= 256")
    if ((max_context_len + block_size - 1) // block_size) > spans.base_offsets.numel:
        raise ValueError("span base_offsets block table is too short for max_context_len")


def _check_decode_batch_shape(
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    _check_decode_shape(spans, max_context_len, block_size, num_q_heads, num_kv_heads, head_dim)
    _check_positive(rows, "rows")
    if spans.live_counts.numel < rows:
        raise ValueError("live_counts must have at least rows entries")
    if spans.base_offsets.numel % rows != 0:
        raise ValueError("base_offsets must contain an equal block table per row")
    block_table_len = spans.base_offsets.numel // rows
    _check_positive(block_table_len, "block_table_len_per_row")
    if ((max_context_len + block_size - 1) // block_size) > block_table_len:
        raise ValueError("each row block table is too short for max_context_len")
    return block_table_len


def _check_decode_shared_batch_shape(
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    _check_decode_shape(
        spans,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(rows, "rows")
    if spans.live_counts.numel < rows:
        raise ValueError("live_counts must have at least rows entries")
    if len(spans.base_offsets.shape) != 1:
        raise ValueError("shared batch base_offsets must contain one block table")
    block_table_len = spans.base_offsets.numel
    if ((max_context_len + block_size - 1) // block_size) > block_table_len:
        raise ValueError("shared block table is too short for max_context_len")
    return block_table_len


def _check_prefill_gqa_shape(
    spans: KVLiveSpans,
    rows: int,
    max_context_len: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        max_context_len,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    if spans.row_positions is not None and spans.row_positions.dtype != DType.INT64:
        raise ValueError("prefill row_positions must be int64 when provided")
    return block_table_len


def _launch_reduce(
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    out_ptr: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    reduce = getattr(library, _SYMBOL_SPLIT_REDUCE)
    reduce.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    reduce.restype = ctypes.c_int
    err = reduce(
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(head_dim),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)

def _launch_gate_reduce(
    symbol: str,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    reduce_gate = getattr(library, symbol)
    reduce_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    reduce_gate.restype = ctypes.c_int
    err = reduce_gate(
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)

def _launch_gate_reduce_batch(
    symbol: str,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    rows: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
    gate_stride1: int,
    gate_stride2: int,
    *,
    context_len_ptr: int | None = None,
    chunk_size: int = 0,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    reduce_gate = getattr(library, symbol)
    reduce_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    reduce_gate.restype = ctypes.c_int
    err = reduce_gate(
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_stride1),
        ctypes.c_int64(gate_stride2),
        ctypes.c_void_p(context_len_ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_gate_reduce_batch_strided(
    symbol: str,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    gate_ptr: int,
    out_ptr: int,
    rows: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
    gate_row_stride: int,
    gate_head_stride: int,
    gate_dim_stride: int,
    out_row_stride: int,
    out_head_stride: int,
    out_dim_stride: int,
    *,
    context_len_ptr: int | None = None,
    chunk_size: int = 0,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
) -> None:
    reduce_gate = getattr(library, symbol)
    reduce_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    reduce_gate.restype = ctypes.c_int
    err = reduce_gate(
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(gate_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(head_dim),
        ctypes.c_int64(gate_row_stride),
        ctypes.c_int64(gate_head_stride),
        ctypes.c_int64(gate_dim_stride),
        ctypes.c_int64(out_row_stride),
        ctypes.c_int64(out_head_stride),
        ctypes.c_int64(out_dim_stride),
        ctypes.c_void_p(context_len_ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_split_context(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
    symbol: str = _SYMBOL_SPLIT_CONTEXT,
) -> None:
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(spans.base_offsets.numel),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)

def _launch_split_context_batch(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    partial_out_ptr: int,
    partial_m_ptr: int,
    partial_l_ptr: int,
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    block_table_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    *,
    stream: int,
    library: ctypes.CDLL,
    runtime: HipRuntime,
    symbol: str,
) -> None:
    split = getattr(library, symbol)
    split.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    split.restype = ctypes.c_int
    err = split(
        ctypes.c_void_p(query_ptr),
        ctypes.c_void_p(key_cache_ptr),
        ctypes.c_void_p(value_cache_ptr),
        ctypes.c_void_p(partial_out_ptr),
        ctypes.c_void_p(partial_m_ptr),
        ctypes.c_void_p(partial_l_ptr),
        ctypes.c_void_p(spans.base_offsets.ptr),
        ctypes.c_void_p(spans.live_counts.ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(chunk_size),
        ctypes.c_int64(num_splits),
        ctypes.c_int64(block_size),
        ctypes.c_int64(block_table_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_float(scale),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _check_split_shape(
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _check_decode_shape(
        spans,
        chunk_size * num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(chunk_size, "chunk_size")
    _check_positive(num_splits, "num_splits")
    if head_dim % 8 != 0:
        raise ValueError("split-K paged attention requires head_dim divisible by 8")
    if head_dim > 1024:
        raise ValueError("head_dim must fit in one reduce block")


def _check_qwen35_gqa_shape(
    spans: KVLiveSpans,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    _check_split_shape(spans, chunk_size, num_splits, block_size, num_q_heads, num_kv_heads, head_dim)
    supported_gqa = (num_q_heads, num_kv_heads) in ((16, 2), (24, 4))
    if block_size != 256 or not supported_gqa or head_dim != 256:
        raise ValueError(
            "Qwen3.5 GQA split-K specialization requires block_size=256, "
            "(num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}, head_dim=256"
        )


def _check_qwen35_gqa_batch_shape(
    spans: KVLiveSpans,
    rows: int,
    chunk_size: int,
    num_splits: int,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    block_table_len = _check_decode_batch_shape(
        spans,
        rows,
        chunk_size * num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    _check_positive(chunk_size, "chunk_size")
    _check_positive(num_splits, "num_splits")
    supported_gqa = (num_q_heads, num_kv_heads) in ((16, 2), (24, 4))
    if block_size != 256 or not supported_gqa or head_dim != 256:
        raise ValueError(
            "Qwen3.5 GQA split-K specialization requires block_size=256, "
            "(num_q_heads, num_kv_heads) in {(16, 2), (24, 4)}, head_dim=256"
        )
    return block_table_len


def _check_minimum_stride(value: int, minimum: int, name: str) -> None:
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _check_launch(runtime: HipRuntime, err: int) -> None:
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


register_qwen35_paged_attn_decode_kernels()
