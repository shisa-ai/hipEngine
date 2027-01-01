"""Raw-pointer wrappers for strict Qwen4Exp QSA control primitives."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.dtype import DType
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.core.memory import DeviceBuffer, malloc, free
from hipengine.kernels.registry import KernelKey, register
from hipengine.kvcache import KVLiveSpans

_SOURCE = Path(__file__).with_name("qwen4_exp_qsa.hip")
_SPLIT_SOURCE = _SOURCE.with_name('qwen4_exp_qsa_split.hip')
QSA_SPLIT_VARIANT = 'split_sparse_h256_fp32_rows'
QSA_SPLIT_MAX_ROWS = 64
_OUTPUT_NAME = "qwen4_exp_qsa.so"
QSA_HEAD_QUAD_SINGLE_EXP_VARIANT = "strict_h256_head_quad_single_exp_rows_spans"
QSA_ORDERED_C1_VARIANT = "strict_h256_ordered_c1_device_count_spans"
QSA_ORDERED_DENSE_C1_VARIANT = "strict_h256_ordered_dense_c1_live_count_spans"
QSA_ORDERED_C1_MAX_STRIDE = 4096
QSA_ORDERED_ROWS_VARIANT = "strict_ordered_three_pass_rows_spans"
_ARGS_SPLIT = (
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
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_SPLIT_ROWS = (ctypes.c_void_p,) * 8 + (ctypes.c_int64,) * 5 + (
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_NORM = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_NORM_ROWS = (ctypes.c_void_p,) * 4 + (ctypes.c_int64,) * 4 + (
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_SCATTER_INDEX = (ctypes.c_void_p,) * 3 + (ctypes.c_int64,) * 4 + (
    ctypes.c_void_p,
)
_ARGS_SCATTER_INDEX_DEVICE_POSITION = (ctypes.c_void_p,) * 4 + (
    ctypes.c_int64,
) * 3 + (ctypes.c_void_p,)
_ARGS_GATE = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_SPARSE_ATTN = (ctypes.c_void_p,) * 6 + (ctypes.c_int64,) * 6 + (
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_void_p,
)
_ARGS_SPARSE_ATTN_ORDERED = (ctypes.c_void_p,) * 8 + (ctypes.c_int64,) * 6 + (
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_void_p,
)
_ARGS_SPARSE_ATTN_ROWS = (ctypes.c_void_p,) * 7 + (ctypes.c_int64,) * 7 + (
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_void_p,
)

_ARGS_SPARSE_ATTN_ORDERED_ROWS = (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 7 + (
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_SPARSE_ATTN_ORDERED_ROWS_GATED = _ARGS_SPARSE_ATTN_ORDERED_ROWS + (
    ctypes.c_void_p,
)
_ARGS_POOL = (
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
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_SCORE = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_TOPK_EXPAND_ROWS = (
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
)
_ARGS_TOPK_EXPAND = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_SELECT = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)


def plan_qwen4_exp_qsa_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="qwen4_exp_qsa",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_qwen4_exp_qsa(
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
        family="qwen4_exp_qsa",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def qwen4_exp_qsa_split_norm_rope_f32(
    q_projected_ptr: int,
    key_ptr: int,
    q_weight_ptr: int,
    k_weight_ptr: int,
    position_ptr: int,
    query_out_ptr: int,
    key_out_ptr: int,
    gate_out_ptr: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("head counts and head_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= head_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_split_norm_rope_f32",
        _ARGS_SPLIT,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            q_projected_ptr, key_ptr, q_weight_ptr, k_weight_ptr, position_ptr,
            query_out_ptr, key_out_ptr, gate_out_ptr,
            num_q_heads, num_kv_heads, head_dim, rotary_dim,
            float(theta), float(eps), stream,
        ),
    )


def qwen4_exp_qsa_split_norm_rope_rows_f32(
    q_projected_ptr: int,
    key_ptr: int,
    q_weight_ptr: int,
    k_weight_ptr: int,
    positions_ptr: int,
    query_out_ptr: int,
    key_out_ptr: int,
    gate_out_ptr: int,
    rows: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply strict Q/K norm, split-half RoPE, and gate split to token rows."""

    if rows <= 0 or num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("rows, head counts, and head_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= head_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_split_norm_rope_rows_f32",
        _ARGS_SPLIT_ROWS,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            q_projected_ptr, key_ptr, q_weight_ptr, k_weight_ptr, positions_ptr,
            query_out_ptr, key_out_ptr, gate_out_ptr, rows, num_q_heads,
            num_kv_heads, head_dim, rotary_dim, float(theta), float(eps), stream,
        ),
    )


def qwen4_exp_qsa_norm_rope_f32(
    input_ptr: int,
    weight_ptr: int,
    position_ptr: int,
    output_ptr: int,
    heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """RMS-normalize and split-half partial-RoPE raw QSA index queries."""

    if heads <= 0 or head_dim <= 0:
        raise ValueError("heads and head_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= head_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_norm_rope_f32",
        _ARGS_NORM,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            input_ptr,
            weight_ptr,
            position_ptr,
            output_ptr,
            heads,
            head_dim,
            rotary_dim,
            float(theta),
            float(eps),
            stream,
        ),
    )


def qwen4_exp_qsa_norm_rope_rows_f32(
    input_ptr: int,
    weight_ptr: int,
    positions_ptr: int,
    output_ptr: int,
    rows: int,
    heads: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """RMS-normalize and split-half partial-RoPE QSA index-query rows."""

    if rows <= 0 or heads <= 0 or head_dim <= 0:
        raise ValueError("rows, heads, and head_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= head_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_norm_rope_rows_f32",
        _ARGS_NORM_ROWS,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            input_ptr, weight_ptr, positions_ptr, output_ptr, rows, heads,
            head_dim, rotary_dim, float(theta), float(eps), stream,
        ),
    )


def qwen4_exp_qsa_split_norm_mrope_f32(
    q_projected_ptr: int, key_ptr: int, q_weight_ptr: int, k_weight_ptr: int,
    positions_ptr: int, query_out_ptr: int, key_out_ptr: int, gate_out_ptr: int,
    num_q_heads: int, num_kv_heads: int, head_dim: int, rotary_dim: int,
    theta: float, eps: float = 1e-6, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Apply strict interleaved T/H/W MRoPE to one QSA row."""
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_split_norm_mrope_f32",
        _ARGS_SPLIT, ctypes.c_int,
    )
    _check_launch(runtime, fn(
        q_projected_ptr, key_ptr, q_weight_ptr, k_weight_ptr, positions_ptr,
        query_out_ptr, key_out_ptr, gate_out_ptr, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, float(theta), float(eps), stream,
    ))


def qwen4_exp_qsa_norm_mrope_f32(
    input_ptr: int, weight_ptr: int, positions_ptr: int, output_ptr: int,
    heads: int, head_dim: int, rotary_dim: int, theta: float,
    eps: float = 1e-6, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Apply strict interleaved T/H/W MRoPE to index queries for one row."""
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_norm_mrope_f32",
        _ARGS_NORM, ctypes.c_int,
    )
    _check_launch(runtime, fn(
        input_ptr, weight_ptr, positions_ptr, output_ptr, heads, head_dim,
        rotary_dim, float(theta), float(eps), stream,
    ))


def qwen4_exp_qsa_split_norm_mrope_rows_f32(
    q_projected_ptr: int, key_ptr: int, q_weight_ptr: int, k_weight_ptr: int,
    positions_ptr: int, query_out_ptr: int, key_out_ptr: int, gate_out_ptr: int,
    rows: int, num_q_heads: int, num_kv_heads: int, head_dim: int,
    rotary_dim: int, theta: float, eps: float = 1e-6, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Apply strict interleaved T/H/W MRoPE to QSA prompt rows."""
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_split_norm_mrope_rows_f32",
        _ARGS_SPLIT_ROWS, ctypes.c_int,
    )
    _check_launch(runtime, fn(
        q_projected_ptr, key_ptr, q_weight_ptr, k_weight_ptr, positions_ptr,
        query_out_ptr, key_out_ptr, gate_out_ptr, rows, num_q_heads,
        num_kv_heads, head_dim, rotary_dim, float(theta), float(eps), stream,
    ))


def qwen4_exp_qsa_norm_mrope_rows_f32(
    input_ptr: int, weight_ptr: int, positions_ptr: int, output_ptr: int,
    rows: int, heads: int, head_dim: int, rotary_dim: int, theta: float,
    eps: float = 1e-6, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Apply strict interleaved T/H/W MRoPE to index-query prompt rows."""
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_norm_mrope_rows_f32",
        _ARGS_NORM_ROWS, ctypes.c_int,
    )
    _check_launch(runtime, fn(
        input_ptr, weight_ptr, positions_ptr, output_ptr, rows, heads,
        head_dim, rotary_dim, float(theta), float(eps), stream,
    ))


def qwen4_exp_qsa_gate_context_f32(
    context_ptr: int,
    gate_ptr: int,
    output_ptr: int,
    elements: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if elements <= 0:
        raise ValueError("elements must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_gate_context_f32",
        _ARGS_GATE,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(context_ptr, gate_ptr, output_ptr, elements, stream))


def qwen4_exp_qsa_gate_context_strided_f32(
    context_ptr: int,
    q_projected_ptr: int,
    output_ptr: int,
    elements: int,
    head_dim: int,
    *,
    output_f16_ptr: int = 0,
    f16_width: int = 0,
    f16_pad: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """:func:`qwen4_exp_qsa_gate_context_f32` with the gate read from the q
    projection (``[row][head][2 * head_dim]``, gate second); optionally also
    writes the output's F16 image, with ``f16_pad`` unwritten values after
    every ``f16_width``, or only that, without ``output``."""

    if elements <= 0 or head_dim <= 0 or elements % head_dim:
        raise ValueError("elements must be a positive multiple of head_dim")
    if head_dim % 4 or f16_width % 4 or f16_pad % 4:
        raise ValueError("heads, rows and padding come in fours")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_gate_context_strided_f32",
        (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
         ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p),
        ctypes.c_int,
    )
    _check_launch(runtime, fn(
        context_ptr, q_projected_ptr, output_ptr or None, output_f16_ptr or None,
        elements, head_dim, f16_width, f16_pad, stream))


def qwen4_exp_qsa_sparse_attention_paged_bf16_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    selected_count: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if selected_count <= 0 or block_size <= 0 or query_heads <= 0 or kv_heads <= 0:
        raise ValueError("selected_count, block_size, and head counts must be positive")
    if query_heads % kv_heads or head_dim <= 0 or head_dim > 256:
        raise ValueError("invalid sparse QSA GQA geometry")
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_f32",
        _ARGS_SPARSE_ATTN,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            spans.base_offsets.ptr, output_ptr, selected_count, block_size,
            spans.base_offsets.numel, query_heads, kv_heads, head_dim,
            attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    scores_ptr: int,
    coefficients_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    selected_count: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    """Exact ordered three-pass sparse QSA attention for c1 decode."""

    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if selected_count <= 0 or block_size <= 0 or query_heads <= 0 or kv_heads <= 0:
        raise ValueError("selected_count, block_size, and head counts must be positive")
    if query_heads % kv_heads or head_dim <= 0 or head_dim > 256:
        raise ValueError("invalid ordered sparse QSA GQA geometry")
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32",
        _ARGS_SPARSE_ATTN_ORDERED,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            spans.base_offsets.ptr, scores_ptr, coefficients_ptr, output_ptr,
            selected_count, block_size, spans.base_offsets.numel, query_heads,
            kv_heads, head_dim, attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    scores_ptr: int,
    coefficients_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    selected_count: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    """Exact ordered three-pass sparse QSA decode with de-latencied passes.

    Preserves the strict ordered arithmetic bit-for-bit: the warp score tree
    reproduces the 256-thread parent tree, the coefficient max trajectory is an
    exact ``fmaxf`` scan, the pointwise ``expf`` inputs are unchanged, and both
    serial recurrences (denominator, weighted-V) keep the parent operand order.
    """

    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if selected_count <= 0 or block_size <= 0 or query_heads <= 0 or kv_heads <= 0:
        raise ValueError("selected_count, block_size, and head counts must be positive")
    if query_heads % kv_heads or head_dim != 256:
        raise ValueError("ordered v2 sparse QSA requires divisible GQA with head_dim=256")
    if selected_count > 4096:
        raise ValueError("ordered v2 sparse QSA requires selected_count <= 4096")
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32",
        _ARGS_SPARSE_ATTN_ORDERED,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            spans.base_offsets.ptr, scores_ptr, coefficients_ptr, output_ptr,
            selected_count, block_size, spans.base_offsets.numel, query_heads,
            kv_heads, head_dim, attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    selected_count: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    """Production H128 sparse attention using one barrier-free wave32 per Q head."""

    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if selected_count <= 0 or block_size <= 0 or query_heads <= 0 or kv_heads <= 0:
        raise ValueError("selected_count, block_size, and head counts must be positive")
    if query_heads % kv_heads or head_dim != 128:
        raise ValueError("wave32 sparse QSA requires divisible GQA with head_dim=128")
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32",
        _ARGS_SPARSE_ATTN,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            spans.base_offsets.ptr, output_ptr, selected_count, block_size,
            spans.base_offsets.numel, query_heads, kv_heads, head_dim,
            attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    selected_counts_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    rows: int,
    selected_stride: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    """Run variable-selection QSA rows over one shared paged BF16 K/V owner."""

    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if rows <= 0 or selected_stride <= 0 or block_size <= 0:
        raise ValueError("rows, selected_stride, and block_size must be positive")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by positive KV heads")
    if head_dim <= 0 or head_dim > 256:
        raise ValueError("head_dim must be in 1..256")
    if spans.live_counts.numel != rows or spans.base_offsets.numel % rows:
        raise ValueError("row QSA spans must provide one table and live count per row")
    block_table_len = spans.base_offsets.numel // rows
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32",
        _ARGS_SPARSE_ATTN_ROWS,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            selected_counts_ptr, spans.base_offsets.ptr, output_ptr, rows,
            selected_stride, block_size, block_table_len, query_heads, kv_heads,
            head_dim, attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    selected_counts_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    rows: int,
    selected_stride: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
) -> None:
    """Run production H128 wave32 QSA over variable-selection prompt rows."""

    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if rows <= 0 or selected_stride <= 0 or block_size <= 0:
        raise ValueError("rows, selected_stride, and block_size must be positive")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by positive KV heads")
    if head_dim != 128:
        raise ValueError("wave32 sparse QSA requires head_dim=128")
    if spans.live_counts.numel != rows or spans.base_offsets.numel % rows:
        raise ValueError("row QSA spans must provide one table and live count per row")
    block_table_len = spans.base_offsets.numel // rows
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32",
        _ARGS_SPARSE_ATTN_ROWS,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
            selected_counts_ptr, spans.base_offsets.ptr, output_ptr, rows,
            selected_stride, block_size, block_table_len, query_heads, kv_heads,
            head_dim, attention_scale, stream, gate_ptr or None,
        ),
    )


def qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
    query_ptr: int, key_cache_ptr: int, value_cache_ptr: int,
    selected_positions_ptr: int, selected_counts_ptr: int, output_ptr: int,
    spans: KVLiveSpans, *,
    rows: int, selected_stride: int, block_size: int,
    query_heads: int, kv_heads: int, head_dim: int,
    scale: float | None = None, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
    _page256: bool = False,
    _head_pair: bool = False,
    _head_quad: bool = False,
    _single_exp: bool = False,
) -> None:
    """Exact H256 parent reduction mapped to eight coordinates per wave lane."""
    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if rows <= 0 or selected_stride <= 0 or block_size <= 0:
        raise ValueError("rows, selected_stride, and block_size must be positive")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by positive KV heads")
    if head_dim != 256:
        raise ValueError("exact H256 wave QSA requires head_dim=256")
    if _page256 and block_size != 256:
        raise ValueError("page256 QSA requires block_size=256")
    if _head_pair and (block_size != 256 or (query_heads//kv_heads)%2):
        raise ValueError("head pair requires page256 and even GQA ratio")
    if _head_quad and (block_size !=256 or (query_heads//kv_heads)%4):
        raise ValueError("head quad requires page256 and GQA ratio divisible by4")
    if _single_exp and (rows < 1024 or selected_stride != 2051 or query_heads != 16 or kv_heads != 2):
        raise ValueError("single-exp head quad requires at least 1024 rows, stride 2051, and 16 query/2 KV heads")
    if spans.live_counts.numel != rows or spans.base_offsets.numel % rows:
        raise ValueError("row QSA spans must provide one table and live count per row")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, (
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32"
            if _single_exp else
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32"
            if _head_quad else
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32"
            if _head_pair else
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32"
            if _page256 else
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32"),
        _ARGS_SPARSE_ATTN_ROWS, ctypes.c_int)
    _check_launch(runtime, fn(
        query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
        selected_counts_ptr, spans.base_offsets.ptr, output_ptr, rows,
        selected_stride, block_size, spans.base_offsets.numel // rows,
        query_heads, kv_heads, head_dim,
        head_dim ** -0.5 if scale is None else float(scale), stream,
        gate_ptr or None))


def qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32(*args, **kwargs) -> None:
    """H256 exact wave route with binding page256 address specialization."""
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
        *args, **kwargs, _page256=True)

def qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32(*args, **kwargs) -> None:
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
        *args, **kwargs, _page256=True, _head_pair=True)

def qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32(*args, **kwargs) -> None:
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
        *args, **kwargs, _page256=True, _head_quad=True)


def qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32(*args, **kwargs) -> None:
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
        *args, **kwargs, _page256=True, _head_quad=True, _single_exp=True)


def qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32(
    query_ptr: int, key_cache_ptr: int, value_cache_ptr: int,
    positions_ptr: int, counts_ptr: int, output_ptr: int, spans: KVLiveSpans,
    *, workspace_ptr: int, workspace_bytes: int, rows: int, selected_stride: int,
    block_size: int, query_heads: int, kv_heads: int, head_dim: int,
    scale: float | None = None, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None, gate_ptr: int = 0, _dense: bool = False,
) -> None:
    """Run exact split-pass H256 attention over one device-selected row."""
    if (spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16
            or spans.live_counts.numel != 1):
        raise ValueError("ordered c1 QSA requires one uniform BF16 KV span")
    if (rows, block_size, query_heads, kv_heads, head_dim) != (1, 256, 16, 2, 256):
        raise ValueError("ordered c1 QSA requires one H256/page256 row with 16 query and two KV heads")
    if not 1 <= selected_stride <= QSA_ORDERED_C1_MAX_STRIDE:
        raise ValueError("ordered c1 QSA selection stride is out of bounds")
    plane_bytes = query_heads * selected_stride * DType.FP32.itemsize
    if workspace_ptr <= 0 or workspace_bytes < 3 * plane_bytes:
        raise ValueError("ordered c1 QSA workspace is missing or undersized")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    if _dense:
        if spans.live_counts.dtype != DType.INT64 or spans.token_positions is not None or spans.evict_mask is not None:
            raise ValueError("ordered dense c1 QSA requires contiguous positions and an int64 live count")
        positions_ptr, counts_ptr = 0, spans.live_counts.ptr
    symbol = ("hipengine_qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32" if _dense else
              "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32")
    fn = signed_kernel_fn(
        library, symbol,
        (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 4
        + (ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p),
        ctypes.c_int,
    )
    _check_launch(runtime, fn(
        query_ptr, key_cache_ptr, value_cache_ptr, positions_ptr, spans.base_offsets.ptr,
        workspace_ptr, workspace_ptr + plane_bytes, output_ptr, counts_ptr, selected_stride,
        spans.base_offsets.numel, query_heads, kv_heads,
        head_dim ** -0.5 if scale is None else float(scale), stream, gate_ptr or None,
    ))


def qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32(*args, **kwargs) -> None:
    """Attend contiguous positions using the live count already in the KV span."""
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32(*args, **kwargs, _dense=True)


def split_qsa_fits(*, block_size: int, query_heads: int, kv_heads: int, head_dim: int, stride: int) -> bool:
    """Whether attention of this shape can be split by positions."""

    return ((block_size, kv_heads, head_dim) == (256, 2, 256) and query_heads in (16, 24)
            and 128 <= stride <= QSA_ORDERED_C1_MAX_STRIDE)


def qwen4_exp_qsa_split_sparse_f32(
    query_ptr, key_cache_ptr, value_cache_ptr, positions_ptr, counts_ptr, output_ptr,
    spans: KVLiveSpans, *, rows, selected_stride, block_size, query_heads, kv_heads,
    head_dim, workspace=None, workspace_ptr=0, workspace_bytes=0, scale=None,
    stream=0, library=None, runtime=None,
) -> None:
    """Split AR (contiguous scratch) or verifier (paired scratch) attention."""
    if (spans.spans_mode != 'uniform' or spans.storage_dtype != DType.BF16
            or not 1 <= rows <= QSA_SPLIT_MAX_ROWS or spans.live_counts.numel != rows
            or spans.base_offsets.numel % rows or spans.base_offsets.dtype != DType.INT32
            or not split_qsa_fits(block_size=block_size, query_heads=query_heads, kv_heads=kv_heads,
                                  head_dim=head_dim, stride=selected_stride)):
        raise ValueError('split sparse QSA requires uniform H256/page256 BF16 spans')
    plane = rows * query_heads * selected_stride * DType.FP32.itemsize
    if not positions_ptr:
        if (counts_ptr or rows != 1 or workspace is not None or spans.live_counts.dtype != DType.INT64
                or spans.token_positions is not None or spans.evict_mask is not None):
            raise ValueError('split dense QSA requires one contiguous int64 live count')
        counts_ptr = spans.live_counts.ptr
    if workspace is None:
        if not workspace_ptr or workspace_bytes < 3 * plane:
            raise ValueError('split sparse QSA needs three scratch planes')
        stats, partials = workspace_ptr, workspace_ptr + plane
    else:
        if workspace[0].nbytes < plane or workspace[1].nbytes < 2 * plane:
            raise ValueError('split sparse QSA scratch buffers are undersized')
        stats, partials = workspace[0].ptr, workspace[1].ptr
    # Native graph inspection resolves one code object per shared library.
    library = library or build_hip(sources=[_SPLIT_SOURCE], family='qwen4_exp_qsa_split',
                                   profile='decode', load=True)
    fn = signed_kernel_fn(library, 'hipengine_qwen4_exp_qsa_split_sparse_f32',
                          _ARGS_SPARSE_ATTN_ORDERED_ROWS + (ctypes.c_int,), ctypes.c_int)
    _check_launch(runtime or get_hip_runtime(), fn(
        query_ptr, key_cache_ptr, value_cache_ptr, positions_ptr, counts_ptr,
        spans.base_offsets.ptr, stats, partials, output_ptr, rows, selected_stride,
        block_size, spans.base_offsets.numel // rows, query_heads, kv_heads, head_dim,
        head_dim ** -0.5 if scale is None else float(scale), stream, int(workspace is None),
    ))


def qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32(
    query_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    selected_positions_ptr: int,
    selected_counts_ptr: int,
    output_ptr: int,
    spans: KVLiveSpans,
    *,
    rows: int,
    selected_stride: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    gate_ptr: int = 0,
    workspace: tuple[DeviceBuffer, DeviceBuffer] | None = None,
) -> None:
    """Exact ordered three-pass sparse QSA attention for multi-row (chunked) prefill.

    Preserves the exact ordered arithmetic of the retained decode reuse
    (``strict_ordered_three_pass_spans``): no partial-softmax reassociation.
    Invalid/padded selections are skipped deterministically. Caller-owned
    score and coefficient buffers stay live through stream completion. Without
    them the wrapper allocates, synchronizes and frees its own scratch.
    """
    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.BF16:
        raise ValueError("sparse QSA attention requires uniform BF16 KVLiveSpans")
    if rows <= 0 or selected_stride <= 0 or block_size <= 0:
        raise ValueError("rows, selected_stride, and block_size must be positive")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by positive KV heads")
    if head_dim <= 0 or head_dim > 256:
        raise ValueError("head_dim must be in 1..256")
    if spans.live_counts.numel != rows or spans.base_offsets.numel % rows:
        raise ValueError("row QSA spans must provide one table and live count per row")
    block_table_len = spans.base_offsets.numel // rows
    attention_scale = head_dim ** -0.5 if scale is None else float(scale)
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()

    plane_bytes = rows * query_heads * selected_stride * DType.FP32.itemsize
    if workspace is not None:
        scores, coefficients = workspace
        if scores.nbytes < plane_bytes or coefficients.nbytes < 2 * plane_bytes:
            raise ValueError('ordered row QSA workspace is undersized')
    else:
        scores = malloc(plane_bytes, runtime=runtime)
        coefficients = malloc(2 * plane_bytes, runtime=runtime)
    try:
        fn = signed_kernel_fn(
            library,
            "hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32",
            _ARGS_SPARSE_ATTN_ORDERED_ROWS_GATED,
            ctypes.c_int,
        )
        _check_launch(
            runtime,
            fn(
                query_ptr, key_cache_ptr, value_cache_ptr, selected_positions_ptr,
                selected_counts_ptr, spans.base_offsets.ptr, scores.ptr,
                coefficients.ptr, output_ptr, rows, selected_stride, block_size,
                block_table_len, query_heads, kv_heads, head_dim, attention_scale,
                stream, gate_ptr or None,
            ),
        )
        if workspace is None:
            runtime.device_synchronize()
    finally:
        if workspace is None:
            free(scores, runtime=runtime)
            free(coefficients, runtime=runtime)


def qwen4_exp_qsa_scatter_index_keys_f32(
    source_ptr: int,
    destination_ptr: int,
    block_table_ptr: int,
    start_position: int,
    rows: int,
    block_size: int,
    index_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Scatter one contiguous index-key chunk through the paged block table."""

    if start_position < 0 or rows <= 0 or block_size <= 0 or index_dim <= 0:
        raise ValueError(
            "start_position must be nonnegative and rows/block_size/index_dim positive"
        )
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_scatter_index_keys_f32",
        _ARGS_SCATTER_INDEX,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            source_ptr,
            destination_ptr,
            block_table_ptr,
            start_position,
            rows,
            block_size,
            index_dim,
            stream,
        ),
    )


def qwen4_exp_publish_selection(out, positions, count, selected, capacity, *, stream, runtime):
    """Publish the final row in a kernel-only graph (no memcpy nodes)."""
    if min(out, positions, count, selected) <= 0 or not 0 < capacity < 2**31 - 256:
        raise ValueError('invalid QSA selection pointers or capacity')
    fn = signed_kernel_fn(
        build_qwen4_exp_qsa(load=True), 'hipengine_qwen4_exp_publish_selection',
        (ctypes.c_void_p,) * 4 + (ctypes.c_int, ctypes.c_void_p), ctypes.c_int,
    )
    _check_launch(runtime, fn(out, positions, count, selected, capacity, stream))


def qwen4_exp_qsa_scatter_index_key_device_position_f32(
    source_ptr: int,
    destination_ptr: int,
    block_table_ptr: int,
    position_ptr: int,
    block_size: int,
    block_table_len: int,
    index_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Scatter one index key using a request-owned device position scalar."""

    if min(source_ptr, destination_ptr, block_table_ptr, position_ptr) <= 0:
        raise ValueError("QSA device-position index scatter pointers must be positive")
    if block_size <= 0 or block_table_len <= 0 or index_dim <= 0:
        raise ValueError("QSA device-position index geometry must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_scatter_index_key_device_position_f32",
        _ARGS_SCATTER_INDEX_DEVICE_POSITION,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            source_ptr,
            destination_ptr,
            block_table_ptr,
            position_ptr,
            block_size,
            block_table_len,
            index_dim,
            stream,
        ),
    )


def qwen4_exp_qsa_pool_norm_rope_f32(
    raw_keys_ptr: int,
    member_indices_ptr: int,
    block_starts_ptr: int,
    weight_ptr: int,
    output_ptr: int,
    blocks: int,
    ratio: int,
    index_dim: int,
    rotary_dim: int,
    theta: float,
    eps: float = 1e-6,
    *,
    position_ptr: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Pool complete blocks, or only the newly completed block at a device position."""

    if blocks <= 0 or ratio <= 0 or index_dim <= 0:
        raise ValueError("blocks, ratio, and index_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > index_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= index_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_pool_norm_rope_f32",
        _ARGS_POOL + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            raw_keys_ptr,
            member_indices_ptr,
            block_starts_ptr,
            weight_ptr,
            output_ptr,
            blocks,
            ratio,
            index_dim,
            rotary_dim,
            float(theta),
            float(eps),
            stream,
            position_ptr,
        ),
    )


_ARGS_SCORE_H4_D128_REG = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p,
)


def qwen4_exp_qsa_score_h4_d128_reg_f32(
    queries_ptr: int,
    pooled_keys_ptr: int,
    scores_ptr: int,
    query_count: int,
    blocks: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Register-resident exact QSA block scores for 1-4 query rows.

    Four index heads of 128 dimensions with one to four queries run an
    eight-block-per-warp register-resident kernel; each score keeps the parent's
    sequential per-head dot order and head-tree sum, so outputs are bit-identical
    to :func:`qwen4_exp_qsa_score_f32` with ``parent=True``.
    """

    if not 1 <= query_count <= 4 or blocks <= 0:
        raise ValueError("query_count must be 1..4 and blocks must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_score_h4_d128_reg_f32",
        _ARGS_SCORE_H4_D128_REG,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(
        queries_ptr, pooled_keys_ptr, scores_ptr, query_count, blocks, stream))


def qwen4_exp_qsa_pool_rows_f32(
    raw_keys_ptr: int, member_indices_ptr: int, block_starts_ptr: int, weight_ptr: int, output_ptr: int,
    positions_ptr: int, slots_ptr: int, rows: int, blocks: int, ratio: int, index_dim: int, rotary_dim: int,
    theta: float, eps: float = 1e-6, *,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Pool the block that each row's position completes, if any, in the ``blocks`` keys of its slot.

    Every launch argument is the same in every step, as a recording needs. Rows of one slot have
    successive positions, and the raw keys of all of them are there already.
    """

    if min(rows, blocks, ratio, index_dim) <= 0:
        raise ValueError("rows, blocks, ratio, and index_dim must be positive")
    if rotary_dim <= 0 or rotary_dim > index_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and <= index_dim")
    library = library or build_qwen4_exp_qsa(load=True)
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_pool_rows_f32",
        (ctypes.c_void_p,) * 7 + (ctypes.c_int64,) * 5 + (ctypes.c_float,) * 2 + (ctypes.c_void_p,), ctypes.c_int)
    _check_launch(runtime or get_hip_runtime(), fn(
        raw_keys_ptr, member_indices_ptr, block_starts_ptr, weight_ptr, output_ptr, positions_ptr, slots_ptr,
        rows, blocks, ratio, index_dim, rotary_dim, float(theta), float(eps), stream))


# Workgroups of a row, each with eight blocks at a time. On a Radeon 8060S 128 to 512 take the same time up to 4,096
# blocks, and with 8,192 a context of 65,536 takes half as long again. Workgroups that find nothing to do cost nothing
# up to about 2,048 a row.
SCORE_GROUPS = 256


def qwen4_exp_qsa_score_slots_h4_d128_f32(
    queries_ptr: int, pooled_keys_ptr: int, scores_ptr: int, positions_ptr: int, slots_ptr: int,
    rows: int, blocks: int, slot_blocks: int, ratio: int, *, groups: int = SCORE_GROUPS,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Score each row's four queries of 128 against the complete blocks of its slot, at most ``blocks`` of them.

    ``scores`` has ``slot_blocks`` places per row. The scores have the bits of ``qwen4_exp_qsa_score_f32``.
    A row reads its own context only, whatever ``blocks`` allows, in at most ``groups`` workgroups.
    """

    if min(rows, blocks, ratio, groups) <= 0 or blocks > slot_blocks:
        raise ValueError("rows, blocks and ratio must be positive, and blocks within those of a slot")
    library = library or build_qwen4_exp_qsa(load=True)
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_score_slots_h4_d128_f32",
        (ctypes.c_void_p,) * 5 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,), ctypes.c_int)
    _check_launch(runtime or get_hip_runtime(), fn(
        queries_ptr, pooled_keys_ptr, scores_ptr, positions_ptr, slots_ptr, rows, blocks, slot_blocks, ratio, groups,
        stream))


def qwen4_exp_qsa_score_f32(
    queries_ptr: int,
    pooled_keys_ptr: int,
    scores_ptr: int,
    query_count: int,
    blocks: int,
    heads: int,
    index_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    parent: bool = False,
) -> None:
    """Compute ReLU-per-index-head QSA block scores.

    Four heads of 128 dimensions with one to four queries run the
    register-resident rows kernel, 5 to 15 queries run it several times, and
    at least 16 queries run the tiled kernel, all bit-identical to the pair-per-workgroup parent; ``parent=True``
    launches the parent on any geometry for parity tests.
    """

    if query_count <= 0 or blocks <= 0 or heads <= 0 or index_dim <= 0:
        raise ValueError("query_count, blocks, heads, and index_dim must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_score_parent_f32"
        if parent
        else "hipengine_qwen4_exp_qsa_score_f32",
        _ARGS_SCORE,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            queries_ptr,
            pooled_keys_ptr,
            scores_ptr,
            query_count,
            blocks,
            heads,
            index_dim,
            stream,
        ),
    )


_ARGS_SCORE_ROWS = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_TOPK_MASK_ROWS = (
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p,
)


def qwen4_exp_qsa_score_rows_f32(
    queries_ptr: int,
    pooled_keys_ptr: int,
    scores_ptr: int,
    query_count: int,
    blocks: int,
    first_position: int,
    ratio: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Prefill QSA block scores for four heads of 128 dimensions.

    Row ``r`` sits at absolute position ``first_position + r`` and only its
    ``(position + 1) // ratio`` complete blocks are scored (the scores the
    top-k kernels read); ``first_position < 0`` scores every block. Written
    scores are bit-identical to :func:`qwen4_exp_qsa_score_f32`.
    """

    if query_count <= 0 or blocks <= 0 or ratio <= 0:
        raise ValueError("query_count, blocks and ratio must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_score_rows_f32", _ARGS_SCORE_ROWS, ctypes.c_int)
    _check_launch(runtime, fn(
        queries_ptr, pooled_keys_ptr, scores_ptr, query_count, blocks,
        first_position, ratio, stream))


def qwen4_exp_qsa_score_rows_wmma_f16_f32(
    queries_ptr: int,
    pooled_keys_ptr: int,
    scores_ptr: int,
    query_count: int,
    blocks: int,
    first_position: int,
    ratio: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """FP16-WMMA prefill QSA block scores for four heads of 128 dimensions.

    Same causal visible-block contract as :func:`qwen4_exp_qsa_score_rows_f32`,
    with FP16 operands and FP32 WMMA accumulation, per-head ReLU, head-tree
    sum and ``rsqrt(128)`` scale. Scores differ from the exact FP32 kernel by
    FP16 rounding; the exact kernel remains the parity/fallback owner.
    """

    if query_count <= 0 or blocks <= 0 or ratio <= 0:
        raise ValueError("query_count, blocks and ratio must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_score_rows_wmma_f16_f32",
        _ARGS_SCORE_ROWS,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(
        queries_ptr, pooled_keys_ptr, scores_ptr, query_count, blocks,
        first_position, ratio, stream))


def qwen4_exp_qsa_topk_mask_rows_f32(
    scores_ptr: int,
    mask_ptr: int,
    rows: int,
    first_position: int,
    score_stride: int,
    mask_words: int,
    ratio: int,
    budget: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Exact top-k of :func:`qwen4_exp_qsa_topk_expand_rows_f32_i64` as a mask.

    Writes the WMMA prefill attention's per-row selection bitmask (bit ``b``
    = block ``b``) for rows at consecutive positions from ``first_position``,
    the mask the expand kernel followed by the selection-mask kernel writes.
    """

    if rows <= 0 or first_position < 0 or ratio <= 0 or budget <= 0:
        raise ValueError("invalid top-k mask rows, position, ratio or budget")
    if mask_words <= 0 or mask_words > 2048:
        raise ValueError("mask_words must be in [1, 2048]")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_qsa_topk_mask_rows_f32", _ARGS_TOPK_MASK_ROWS,
        ctypes.c_int)
    _check_launch(runtime, fn(
        scores_ptr, mask_ptr, rows, first_position, score_stride, mask_words,
        ratio, budget, stream))


def qwen4_exp_qsa_topk_expand_f32_i64(
    scores_ptr: int,
    selected_positions_ptr: int,
    selected_count_ptr: int,
    blocks: int,
    query_position: int,
    ratio: int,
    budget: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """GPU exact top-k with lower-index ties and sorted token expansion."""

    if blocks <= 0 or ratio <= 0 or budget <= 0 or budget > blocks:
        raise ValueError("blocks, ratio, and budget must satisfy blocks >= budget > 0")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_topk_expand_f32_i64",
        _ARGS_TOPK_EXPAND,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            scores_ptr,
            selected_positions_ptr,
            selected_count_ptr,
            blocks,
            query_position,
            ratio,
            budget,
            stream,
        ),
    )


def qwen4_exp_qsa_topk_expand_rows_f32_i64(
    scores_ptr: int,
    query_positions_ptr: int,
    selected_positions_ptr: int,
    selected_counts_ptr: int,
    rows: int,
    score_stride: int,
    output_stride: int,
    ratio: int,
    budget: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Batched exact top-k over variable visible prefixes."""

    if rows <= 0 or score_stride < budget or ratio <= 0 or budget <= 0:
        raise ValueError("invalid batched top-k rows, score stride, ratio, or budget")
    if output_stride < budget * ratio + ratio - 1:
        raise ValueError("batched top-k output stride is too small")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_topk_expand_rows_f32_i64",
        _ARGS_TOPK_EXPAND_ROWS,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            scores_ptr,
            query_positions_ptr,
            selected_positions_ptr,
            selected_counts_ptr,
            rows,
            score_stride,
            output_stride,
            ratio,
            budget,
            stream,
        ),
    )


def qwen4_exp_qsa_select_blocks_f32_i64(
    scores_ptr: int,
    block_starts_ptr: int,
    query_positions_ptr: int,
    selected_starts_ptr: int,
    selected_counts_ptr: int,
    query_count: int,
    blocks: int,
    ratio: int,
    budget: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Strict deterministic complete-block selection with lower-start tie break."""

    if query_count <= 0 or blocks <= 0 or ratio <= 0 or budget <= 0:
        raise ValueError("query_count, blocks, ratio, and budget must be positive")
    library = library or build_qwen4_exp_qsa(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_qsa_select_blocks_f32_i64",
        _ARGS_SELECT,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            scores_ptr,
            block_starts_ptr,
            query_positions_ptr,
            selected_starts_ptr,
            selected_counts_ptr,
            query_count,
            blocks,
            ratio,
            budget,
            stream,
        ),
    )


def _mark_gate_fusion(function):
    """Advertise the optional exact gate epilogue on a QSA sparse wrapper."""

    function.supports_gate_fusion = True
    return function


for _gated_function in (
    qwen4_exp_qsa_sparse_attention_paged_bf16_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32,
    qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32,
    qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32,
):
    _mark_gate_fusion(_gated_function)


def qsa_kernel_supports_gate_fusion(function) -> bool:
    """Whether a QSA sparse wrapper accepts the fused exact gate epilogue.

    Callers that pass ``gate_ptr`` must also route the attention output to the
    gated buffer and skip ``qwen4_exp_qsa_gate_context_f32``. Wrappers without
    the marker (including monkeypatched test doubles and the split owner) keep
    the unfused context + gate launch.
    """

    return bool(getattr(function, "supports_gate_fusion", False))


def register_qwen4_exp_qsa_kernels(*, replace: bool = True) -> None:
    registrations = {
        KernelKey(
            "hip_gfx1100",
            "qsa_split_norm_rope",
            "f32",
            "strict",
        ): qwen4_exp_qsa_split_norm_rope_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_split_norm_rope",
            "f32",
            "strict_rows",
        ): qwen4_exp_qsa_split_norm_rope_rows_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_norm_rope",
            "f32",
            "strict",
        ): qwen4_exp_qsa_norm_rope_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_norm_rope",
            "f32",
            "strict_rows",
        ): qwen4_exp_qsa_norm_rope_rows_f32,
        KernelKey(
            "hip_gfx1100", "qsa_split_norm_rope", "f32", "strict_mrope"
        ): qwen4_exp_qsa_split_norm_mrope_f32,
        KernelKey(
            "hip_gfx1100", "qsa_split_norm_rope", "f32", "strict_mrope_rows"
        ): qwen4_exp_qsa_split_norm_mrope_rows_f32,
        KernelKey(
            "hip_gfx1100", "qsa_norm_rope", "f32", "strict_mrope"
        ): qwen4_exp_qsa_norm_mrope_f32,
        KernelKey(
            "hip_gfx1100", "qsa_norm_rope", "f32", "strict_mrope_rows"
        ): qwen4_exp_qsa_norm_mrope_rows_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_gate_context",
            "f32",
            "strict",
        ): qwen4_exp_qsa_gate_context_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "strict_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "strict_rows_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "strict_h256_wave_rows_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32,
        KernelKey(
            "hip_gfx1100", "qsa_sparse_attention", "bf16_kv",
            "strict_h256_head_quad_rows_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32,
        KernelKey(
            "hip_gfx1100", "qsa_sparse_attention", "bf16_kv",
            "strict_h256_head_pair_rows_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32,
        KernelKey(
            "hip_gfx1100", "qsa_sparse_attention", "bf16_kv",
            "strict_h256_page256_wave_rows_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            QSA_ORDERED_ROWS_VARIANT,
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "strict_ordered_three_pass_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "strict_ordered_three_pass_v2_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "production_wave32_h128_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_sparse_attention",
            "bf16_kv",
            "production_rows_wave32_h128_spans",
        ): qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_index_append",
            "f32",
            "strict_rows_paged",
        ): qwen4_exp_qsa_scatter_index_keys_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_index_append",
            "f32",
            "strict_device_position_c1",
        ): qwen4_exp_qsa_scatter_index_key_device_position_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_pool_norm_rope",
            "f32",
            "strict",
        ): qwen4_exp_qsa_pool_norm_rope_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_index_score",
            "f32",
            "strict",
        ): qwen4_exp_qsa_score_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_index_score",
            "f32",
            "wmma_f16_rows",
        ): qwen4_exp_qsa_score_rows_wmma_f16_f32,
        KernelKey(
            "hip_gfx1100",
            "qsa_select_blocks",
            "f32_i64",
            "strict",
        ): qwen4_exp_qsa_select_blocks_f32_i64,
        KernelKey(
            "hip_gfx1100",
            "qsa_select_blocks",
            "f32_i64",
            "strict_device_expand",
        ): qwen4_exp_qsa_topk_expand_f32_i64,
        KernelKey(
            "hip_gfx1100",
            "qsa_select_blocks",
            "f32_i64",
            "strict_device_expand_rows",
        ): qwen4_exp_qsa_topk_expand_rows_f32_i64,
    }
    for key, function in registrations.items():
        register(key, function, replace=replace)


def _check_launch(runtime: HipRuntime, error: int) -> None:
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


register_qwen4_exp_qsa_kernels()


__all__ = [
    "build_qwen4_exp_qsa",
    "plan_qwen4_exp_qsa_build",
    "qwen4_exp_qsa_gate_context_f32",
    "qwen4_exp_qsa_norm_rope_f32",
    "qwen4_exp_qsa_norm_rope_rows_f32",
    "qwen4_exp_qsa_norm_mrope_f32",
    "qwen4_exp_qsa_norm_mrope_rows_f32",
    "qwen4_exp_qsa_pool_norm_rope_f32",
    "qwen4_exp_qsa_pool_rows_f32",
    "qwen4_exp_qsa_score_f32",
    "qwen4_exp_qsa_score_slots_h4_d128_f32",
    "qwen4_exp_qsa_score_h4_d128_reg_f32",
    "qwen4_exp_qsa_score_rows_f32",
    "qwen4_exp_qsa_score_rows_wmma_f16_f32",
    "qwen4_exp_qsa_gate_context_strided_f32",
    "qwen4_exp_qsa_topk_mask_rows_f32",
    "qwen4_exp_qsa_scatter_index_key_device_position_f32",
    "qwen4_exp_qsa_scatter_index_keys_f32",
    "qwen4_exp_qsa_split_norm_rope_f32",
    "qwen4_exp_qsa_split_norm_rope_rows_f32",
    "qwen4_exp_qsa_split_norm_mrope_f32",
    "qwen4_exp_qsa_split_norm_mrope_rows_f32",
    "qwen4_exp_qsa_select_blocks_f32_i64",
    "qwen4_exp_qsa_topk_expand_f32_i64",
    "qwen4_exp_qsa_topk_expand_rows_f32_i64",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32",
    "qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32",
    "register_qwen4_exp_qsa_kernels",
]
