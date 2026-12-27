"""INT8 K/V cache for Qwen4: write, gather and attention.

One record holds the 256 codes of a token and K/V head, then their FP32 scale:
260 bytes against 512 in BF16. The scale is inside the record, so every owner
that copies or clears whole rows of a cache works unchanged.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.dtype import DType
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register
from hipengine.kvcache import KVLiveSpans

KV_INT8_QUANT = "int8_kv"
KV_INT8_RECORD_BYTES = 260
KV_INT8_HEAD_DIM = 256
KV_INT8_PAGE = 256
KV_INT8_WRITE_VARIANT = "f32_rows_spans"
KV_INT8_GATHER_VARIANT = "rows_f16_spans"
KV_INT8_ATTENTION_VARIANT = "h256_page256_rows_spans"

_SOURCE = Path(__file__).with_name("qwen4_exp_qsa_int8.hip")
_P, _I = ctypes.c_void_p, ctypes.c_int64


def build_qwen4_exp_qsa_int8(*, load: bool = True, **options):
    return build_hip(sources=[_SOURCE], family="qwen4_exp_qsa_int8", profile="decode",
                     output_name="qwen4_exp_qsa_int8", load=load, **options)


def _call(symbol, argtypes, args, library, runtime) -> None:
    fn = signed_kernel_fn(library or build_qwen4_exp_qsa_int8(), symbol, argtypes, ctypes.c_int)
    error = fn(*args)
    if error != HIP_SUCCESS:
        runtime = runtime or get_hip_runtime()
        raise HipError(error, f"{symbol} failed: {runtime.error_string(error)}")


def _table_len(spans: KVLiveSpans, rows: int, block_size: int, head_dim: int) -> int:
    if spans.spans_mode != "uniform" or spans.storage_dtype != DType.INT8:
        raise ValueError("INT8 Qwen4 attention requires uniform INT8 KVLiveSpans")
    if block_size != KV_INT8_PAGE or head_dim != KV_INT8_HEAD_DIM:
        raise ValueError("INT8 Qwen4 attention requires 256-token pages and 256-wide heads")
    if (rows < 1 or spans.live_counts.numel != rows or spans.base_offsets.numel % rows
            or spans.base_offsets.dtype != DType.INT32 or spans.live_counts.dtype != DType.INT64):
        raise ValueError("INT8 Qwen4 spans need one int32 page table and one int64 count per row")
    return spans.base_offsets.numel // rows


def qwen4_exp_kv_int8_write(
    key_ptr: int, value_ptr: int, key_cache_ptr: int, value_cache_ptr: int, spans: KVLiveSpans,
    rows: int, block_size: int, num_kv_heads: int, head_dim: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Quantize FP32 rows to the position that each row's live count names."""
    table_len = _table_len(spans, rows, block_size, head_dim)
    _call("hipengine_qwen4_exp_kv_int8_write", (_P,) * 6 + (_I,) * 3 + (_P,),
          (key_ptr, value_ptr, key_cache_ptr, value_cache_ptr, spans.base_offsets.ptr,
           spans.live_counts.ptr, rows, table_len, num_kv_heads, stream), library, runtime)


def qwen4_exp_kv_int8_gather_f16(
    key_cache_ptr: int, value_cache_ptr: int, spans: KVLiveSpans, k_out_ptr: int, v_out_ptr: int, *,
    block_size: int, first_position: int, context_len: int, kv_heads: int = 2,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Expand positions [first_position, context_len) to contiguous F16 rows."""
    table_len = _table_len(spans, 1, block_size, KV_INT8_HEAD_DIM)
    if not 0 <= first_position < context_len <= table_len * block_size:
        raise ValueError("INT8 K/V gather range is empty or exceeds the page table")
    _call("hipengine_qwen4_exp_kv_int8_gather_f16", (_P,) * 3 + (_I,) * 3 + (_P,) * 3,
          (key_cache_ptr, value_cache_ptr, spans.base_offsets.ptr, first_position, context_len, kv_heads,
           k_out_ptr, v_out_ptr, stream), library, runtime)


def qwen4_exp_kv_int8_attention(
    query_ptr: int, key_cache_ptr: int, value_cache_ptr: int, positions_ptr: int, counts_ptr: int,
    output_ptr: int, spans: KVLiveSpans, *, rows: int, selected_stride: int, block_size: int,
    query_heads: int, kv_heads: int, head_dim: int, workspace: tuple = (), scale: float | None = None,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Attend selected positions, or with no positions every live one, per row.

    ``workspace`` is ``(stats, partials)`` device addresses and their sizes. It
    lets a few rows spread over the device; without it each row and head is one
    block, which suits many rows.
    """
    table_len = _table_len(spans, rows, block_size, head_dim)
    if not positions_ptr:
        if counts_ptr or spans.token_positions is not None or spans.evict_mask is not None:
            raise ValueError("contiguous INT8 attention takes its counts from the spans")
        counts_ptr = spans.live_counts.ptr
    stats = partials = 0
    if workspace:
        stats, stats_bytes, partials, partials_bytes = workspace
        parts = rows * query_heads * max(1, selected_stride // 128)
        if stats_bytes < parts * 8 or partials_bytes < parts * head_dim * 4:
            raise ValueError("INT8 attention workspace is undersized")
    _call("hipengine_qwen4_exp_kv_int8_attention",
          (_P,) * 9 + (_I,) * 5 + (ctypes.c_float, _P),
          (query_ptr, key_cache_ptr, value_cache_ptr, positions_ptr or None, counts_ptr,
           spans.base_offsets.ptr, stats or None, partials or None, output_ptr, rows, selected_stride,
           table_len, query_heads, kv_heads, head_dim ** -0.5 if scale is None else float(scale), stream),
          library, runtime)


def register_qwen4_exp_qsa_int8_kernels(*, replace: bool = True) -> None:
    for layer, variant, kernel in (
        ("paged_kv_write", KV_INT8_WRITE_VARIANT, qwen4_exp_kv_int8_write),
        ("paged_kv_gather", KV_INT8_GATHER_VARIANT, qwen4_exp_kv_int8_gather_f16),
        ("qsa_sparse_attention", KV_INT8_ATTENTION_VARIANT, qwen4_exp_kv_int8_attention),
    ):
        register(KernelKey("hip_gfx1100", layer, KV_INT8_QUANT, variant), kernel, replace=replace)


register_qwen4_exp_qsa_int8_kernels()
