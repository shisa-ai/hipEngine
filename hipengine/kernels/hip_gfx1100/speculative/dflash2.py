"""Raw-pointer GPU DFlash2 drafter kernels (grouped dynamic conv, top-16,
candidate selector).

Exact-math native kernels RED-pinned against ``kernels/cpu_reference/dflash2.py``
(see ``tests/test_gpu_dflash2_native_kernels.py``).  The conv reads BF16 inputs and
accumulates FP32; the selector projects hidden to the low-rank context gate and
runs the greedy walk over the top-K candidate table with BF16 codebook gathers.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("dflash2.hip")
_OUTPUT_NAME = "dflash2.so"
_SYMBOL_GROUPED_CONV = "hipengine_dflash2_grouped_conv"
_SYMBOL_GROUPED_CONV_F32BASE = "hipengine_dflash2_grouped_conv_f32base"
_SYMBOL_TOP16_ROWS = "hipengine_dflash2_top16_rows"
_SYMBOL_SELECTOR = "hipengine_dflash2_selector"
_SYMBOL_SLIDING_ATTENTION = "hipengine_dflash2_sliding_attention_f32_bf16"
_SYMBOL_WINDOW_ATTENTION = "hipengine_dflash2_window_attention"

DFLASH2_SELECTOR_MAX_TOP_K = 16
DFLASH2_SELECTOR_MAX_RANK = 256


@lru_cache(maxsize=1)
def _conv_build_flags():
    # Include the INT8 producer header in the JIT key, not in each launch.
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import uniform_group_flags

    return uniform_group_flags()


def plan_dflash2_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="dflash2",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        extra_flags=_conv_build_flags(),
    )


def build_dflash2(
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
        family="dflash2",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        extra_flags=_conv_build_flags(),
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def dflash2_grouped_conv(
    hidden_bf16_ptr: int,
    dyn_bf16_ptr: int,
    base_bf16_ptr: int,
    out_bf16_ptr: int,
    rows: int,
    hidden_size: int,
    group_size: int,
    *,
    dyn_offset: int = 0,
    dyn_stride: int | None = None,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Causal grouped dynamic conv: ``out = conv(hidden, dyn, base)``.

    ``dyn`` is a strided BF16 coefficient view; ``dyn_offset``/``dyn_stride``
    select the side block within a wider projection buffer (input side: offset
    0 over a 1280-wide row; output side: offset ``2*groups`` over the same
    row).  Defaults model a compact ``(rows, 2*groups)`` buffer.  ``base`` is
    ``(2, hidden)`` BF16.
    """
    if hidden_size <= 0 or group_size <= 0 or hidden_size % group_size != 0:
        raise ValueError("grouped dynamic conv requires group_size dividing hidden_size")
    groups = hidden_size // group_size
    if dyn_stride is None:
        dyn_stride = 2 * groups
    if dyn_offset < 0 or dyn_stride <= 0:
        raise ValueError("grouped dynamic conv dyn offset/stride must be non-negative")
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_CONV)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(hidden_bf16_ptr),
        ctypes.c_void_p(dyn_bf16_ptr),
        ctypes.c_void_p(base_bf16_ptr),
        ctypes.c_void_p(out_bf16_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(hidden_size),
        ctypes.c_int32(group_size),
        ctypes.c_int32(groups),
        ctypes.c_int64(dyn_offset),
        ctypes.c_int64(dyn_stride),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def dflash2_grouped_conv_f32base(
    hidden_bf16_ptr: int,
    dyn_bf16_ptr: int,
    base_f32_ptr: int,
    out_bf16_ptr: int,
    rows: int,
    hidden_size: int,
    group_size: int,
    kernel_size: int,
    *,
    dyn_offset: int = 0,
    dyn_stride: int | None = None,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Causal grouped dynamic conv with an F32 base kernel side slice.

    ``base`` points at one ``(kernel_size, hidden_size)`` F32 side slice;
    ``dyn`` is the strided BF16 coefficient view for that side.  Compact
    ``(rows, 2*kernel_size*groups)`` dynamic buffers default to that stride.
    """
    if rows <= 0 or hidden_size <= 0 or group_size <= 0 or hidden_size % group_size != 0:
        raise ValueError("grouped dynamic conv requires group_size dividing hidden_size")
    if kernel_size <= 0:
        raise ValueError("grouped dynamic conv requires a positive kernel_size")
    groups = hidden_size // group_size
    if dyn_stride is None:
        dyn_stride = 2 * kernel_size * groups
    if dyn_offset < 0 or dyn_stride <= 0:
        raise ValueError("grouped dynamic conv dyn offset/stride must be non-negative")
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_CONV_F32BASE)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(hidden_bf16_ptr),
        ctypes.c_void_p(dyn_bf16_ptr),
        ctypes.c_void_p(base_f32_ptr),
        ctypes.c_void_p(out_bf16_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(hidden_size),
        ctypes.c_int32(group_size),
        ctypes.c_int32(groups),
        ctypes.c_int32(kernel_size),
        ctypes.c_int64(dyn_offset),
        ctypes.c_int64(dyn_stride),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _conv_shape(rows, hidden):
    if rows <= 0 or hidden <= 0 or hidden % 256 or rows * hidden >= 2**31:
        raise ValueError('expected positive matrix sizes, 256-aligned hidden and signed 32-bit indices')


def dflash2_conv_int8(x, dyn, base, scratch, rows, hidden, *, stream=0, runtime=None):
    """Two input taps per 16 channels, rounded to BF16 before INT8 preparation."""
    _conv_shape(rows, hidden)
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(build_dflash2(), 'hipengine_dflash2_conv_int8', (p, p, p, p, i, i, p), i)
    (runtime or get_hip_runtime()).check(int(fn(x, dyn, base, scratch, rows, hidden, stream)))


def dflash2_conv_add_norm(x, dyn, base, residual, scale, out, norm, rows, hidden, eps, *, stream=0, runtime=None):
    """Output taps with the same dynamic buffer, output-side base and two distinct BF16 outputs."""
    _conv_shape(rows, hidden)
    if hidden > 8192 or out in (x, residual, norm) or norm in (x, residual):
        raise ValueError('expected disjoint outputs and at most 8192 columns')
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(build_dflash2(), 'hipengine_dflash2_conv_add_norm',
                          (p, p, p, p, p, p, p, i, i, ctypes.c_float, p), i)
    (runtime or get_hip_runtime()).check(int(fn(x, dyn, base, residual, scale, out, norm, rows, hidden, eps, stream)))


def dflash2_bf16_candidates(logits, hidden, projection, ids, values, projected, scratch,
                            rows, vocab, width, rank, *, stream=0, library=None, runtime=None):
    """Select 16 raw BF16 logits per row and project the selector hidden state.

    Scratch holds 16 uint32 entries per row per started chunk of 8,192 logits.
    It may replace unused FP32 logits, but not the source or any output.
    """
    if not 4096 <= vocab <= 262144 or not 1 <= rows <= 65535 or rows * vocab >= 2**31:
        raise ValueError('expected up to 32 vocabulary chunks and signed 32-bit row offsets')
    if width <= 0 or not 1 <= rank <= DFLASH2_SELECTOR_MAX_RANK:
        raise ValueError('invalid selector projection dimensions')
    pointers = (logits, hidden, projection, ids, values, projected, scratch)
    if not all(pointers) or len(set(pointers)) != len(pointers):
        raise ValueError('expected separate BF16 candidate buffers')
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(library or build_dflash2(), 'hipengine_dflash2_bf16_candidates',
                          (p,) * 7 + (i, i, ctypes.c_int64, i, p), i)
    (runtime or get_hip_runtime()).check(int(fn(*pointers, rows, vocab, width, rank, stream)))


def dflash2_top16_rows(
    logits_f32_ptr: int,
    out_ids_i32_ptr: int,
    out_values_f32_ptr: int,
    rows: int,
    vocab_size: int,
    top_k: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Row-wise top-k values/ids (descending) over FP32 logits."""
    if rows <= 0:
        raise ValueError("top16 rows must be positive")
    if top_k <= 0 or top_k > DFLASH2_SELECTOR_MAX_TOP_K:
        raise ValueError(f"top_k must be in [1, {DFLASH2_SELECTOR_MAX_TOP_K}]")
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_TOP16_ROWS)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(logits_f32_ptr),
        ctypes.c_void_p(out_ids_i32_ptr),
        ctypes.c_void_p(out_values_f32_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(vocab_size),
        ctypes.c_int32(top_k),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def dflash2_selector(
    hidden_bf16_ptr: int,
    hidden_projection_bf16_ptr: int,
    cand_ids_i32_ptr: int,
    cand_vals_f32_ptr: int,
    anchor_ids_i32_ptr: int,
    codebook_a_bf16_ptr: int,
    codebook_b_bf16_ptr: int,
    h_scratch_f32_ptr: int,
    path_i32_ptr: int,
    scores_f32_ptr: int,
    rows: int,
    hidden_size: int,
    rank: int,
    top_k: int,
    vocab_size: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Greedy DFlash2 candidate-selector walk over one batch of rows.

    ``hidden`` is ``(rows, hidden_size)`` BF16; ``cand_ids``/``cand_vals`` are
    ``(rows, top_k)``; ``anchor_ids`` is ``(1,)``; codebooks are
    ``(vocab_size, rank)`` BF16.  ``path`` is ``(rows,)`` i32; ``scores`` is
    ``(rows, top_k)`` f32. A null path requests only the hidden projection
    in ``h_scratch`` and leaves scores untouched.
    """
    if rows <= 0:
        raise ValueError("selector rows must be positive")
    if rank <= 0 or rank > DFLASH2_SELECTOR_MAX_RANK:
        raise ValueError(f"selector rank must be in [1, {DFLASH2_SELECTOR_MAX_RANK}]")
    if top_k <= 0 or top_k > DFLASH2_SELECTOR_MAX_TOP_K:
        raise ValueError(f"selector top_k must be in [1, {DFLASH2_SELECTOR_MAX_TOP_K}]")
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTOR)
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
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(hidden_bf16_ptr),
        ctypes.c_void_p(hidden_projection_bf16_ptr),
        ctypes.c_void_p(cand_ids_i32_ptr),
        ctypes.c_void_p(cand_vals_f32_ptr),
        ctypes.c_void_p(anchor_ids_i32_ptr),
        ctypes.c_void_p(codebook_a_bf16_ptr),
        ctypes.c_void_p(codebook_b_bf16_ptr),
        ctypes.c_void_p(h_scratch_f32_ptr),
        ctypes.c_void_p(path_i32_ptr),
        ctypes.c_void_p(scores_f32_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(hidden_size),
        ctypes.c_int32(rank),
        ctypes.c_int32(top_k),
        ctypes.c_int64(vocab_size),
        ctypes.c_int64(1),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


@lru_cache(maxsize=1)
def _tree_fn(library):
    return signed_kernel_fn(library or build_dflash2(), 'hipengine_dflash2_host_tree_15x16',
                            (ctypes.c_void_p,) * 3, ctypes.c_int)


def dflash2_host_tree(ids: np.ndarray, scores: np.ndarray, *, library: ctypes.CDLL | None = None):
    """Select 15 proposals from host arrays, or defer to the validated heap.

    Return owned lists of candidate IDs, rooted parent rows and depths.
    A partial result is never used, even if only the last decision tied.
    """
    if (ids.shape != (15, 16) or scores.shape != (15, 16, 16)
            or ids.dtype != np.int32 or scores.dtype != np.float32
            or not ids.flags.c_contiguous or not scores.flags.c_contiguous
            or not ids.flags.aligned or not scores.flags.aligned):
        return None
    packet = np.empty((3, 15), dtype=np.int32)
    if not _tree_fn(library)(ids.ctypes.data, scores.ctypes.data, packet.ctypes.data):
        return None
    return packet.tolist()


def dflash2_transition_scores(
    h_ptr: int, ids_ptr: int, vals_ptr: int, anchor_ptr: int,
    predecessor_ptr: int, successor_ptr: int, scores_ptr: int,
    rows: int, rank: int, top_k: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Score all top-k edges using the selector's projected hidden scratch.

    Output is FP32 [rows, predecessor, successor]. Row zero uses the anchor
    for every predecessor. IDs must be valid indices into both BF16 tables.
    """
    if not 0 < rows <= 2**31 - 1 or not 0 < rank <= DFLASH2_SELECTOR_MAX_RANK:
        raise ValueError('invalid selector lattice rows or rank')
    if not 0 < top_k <= DFLASH2_SELECTOR_MAX_TOP_K:
        raise ValueError('invalid selector lattice top_k')
    lib = library or build_dflash2(load=True)
    fn = lib.hipengine_dflash2_transition_scores
    fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(h_ptr, ids_ptr, vals_ptr, anchor_ptr, predecessor_ptr, successor_ptr,
             scores_ptr, rows, rank, top_k, stream)
    if err != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(err)


def dflash2_window_attention_supported(query_len: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    return query_len == 8 and head_dim == 128 and num_q_heads in (
        2 * num_kv_heads, 4 * num_kv_heads, 8 * num_kv_heads)


def dflash2_window_attention_parts_nbytes(kv_len: int, num_q_heads: int, num_kv_heads: int) -> int:
    """Room for the best score, the weight sum and 128 values of each query and tile of keys."""
    tile = 64 if num_q_heads == 8 * num_kv_heads else 128
    return num_q_heads * 8 * ((kv_len + tile - 1) // tile) * 130 * 4


def dflash2_window_attention(
    query_f32_ptr: int,
    key_f32_ptr: int,
    value_bf16_ptr: int,
    query_positions_i32_ptr: int,
    key_positions_i32_ptr: int,
    out_bf16_ptr: int,
    parts_ptr: int,
    kv_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    *,
    sliding_window: int = 0,
    is_causal: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """``dflash2_sliding_attention_f32_bf16`` for one block of eight rows and heads of 128.

    It reads each key and value once for all rows and the query heads that share it. It rounds
    queries and keys to BF16 for the matrix instruction.
    """
    if not dflash2_window_attention_supported(8, num_q_heads, num_kv_heads, 128) or kv_len <= 0 or sliding_window < 0:
        raise ValueError("window attention needs two, four or eight query heads to a K/V head, and some keys")
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_WINDOW_ATTENTION)
    fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 3 + [ctypes.c_int32] * 2 + [ctypes.c_float, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    runtime.check(int(fn(
        query_f32_ptr, key_f32_ptr, value_bf16_ptr, query_positions_i32_ptr, key_positions_i32_ptr, out_bf16_ptr,
        parts_ptr, kv_len, num_q_heads, num_kv_heads, sliding_window, int(is_causal), 128 ** -0.5, stream)))


def dflash2_sliding_attention_f32_bf16(
    query_f32_ptr: int,
    key_f32_ptr: int,
    value_bf16_ptr: int,
    query_positions_i32_ptr: int,
    key_positions_i32_ptr: int,
    out_bf16_ptr: int,
    batch_size: int,
    query_len: int,
    kv_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    sliding_window: int = 0,
    is_causal: bool = False,
    scale: float | None = None,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Sliding-window (bidirectional unless causal) GQA attention.

    ``query`` is f32 ``(batch, query_len, q_heads, head_dim)``; ``key`` is f32
    ``(batch, kv_len, kv_heads, head_dim)``; ``value`` is bf16 with the same
    key layout.  Positions are absolute i32 arrays; rows outside the window are
    masked (-inf).  Output is bf16.
    """
    if batch_size <= 0 or query_len <= 0 or kv_len <= 0:
        raise ValueError("sliding attention requires positive batch/query/kv lengths")
    if num_q_heads <= 0 or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError("sliding attention requires q_heads divisible by kv_heads")
    if head_dim <= 0:
        raise ValueError("sliding attention head_dim must be positive")
    if sliding_window < 0:
        raise ValueError("sliding attention window must be non-negative")
    scale_value = float(head_dim ** -0.5 if scale is None else scale)
    library = library or build_dflash2(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SLIDING_ATTENTION)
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
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(query_f32_ptr),
        ctypes.c_void_p(key_f32_ptr),
        ctypes.c_void_p(value_bf16_ptr),
        ctypes.c_void_p(query_positions_i32_ptr),
        ctypes.c_void_p(key_positions_i32_ptr),
        ctypes.c_void_p(out_bf16_ptr),
        ctypes.c_int64(batch_size),
        ctypes.c_int64(query_len),
        ctypes.c_int64(kv_len),
        ctypes.c_int64(num_q_heads),
        ctypes.c_int64(num_kv_heads),
        ctypes.c_int64(head_dim),
        ctypes.c_int32(sliding_window),
        ctypes.c_int32(1 if is_causal else 0),
        ctypes.c_float(scale_value),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def register_dflash2_kernels(*, replace: bool = True) -> None:
    register(
        KernelKey("hip_gfx1100", "dflash2_grouped_conv", "bf16"),
        dflash2_grouped_conv,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "dflash2_grouped_conv_f32base", "bf16"),
        dflash2_grouped_conv_f32base,
        replace=replace,
    )
    register(KernelKey('hip_gfx1100', 'dflash2_grouped_conv_f32base', 'bf16', 'group_int8'),
             dflash2_conv_int8, replace=replace)
    register(KernelKey('hip_gfx1100', 'dflash2_grouped_conv_f32base', 'bf16', 'add_norm'),
             dflash2_conv_add_norm, replace=replace)
    register(
        KernelKey("hip_gfx1100", "dflash2_selector", "bf16"),
        dflash2_selector,
        replace=replace,
    )
    register(KernelKey('hip_gfx1100', 'dflash2_selector', 'bf16', 'bf16_candidates'),
             dflash2_bf16_candidates, replace=replace)
    register(KernelKey('hip_gfx1100', 'dflash2_proposal_tree', 'fp32', 'host_15x16'),
             dflash2_host_tree, replace=replace)
    register(
        KernelKey("hip_gfx1100", "dflash2_selector", "bf16", "transition_scores"),
        dflash2_transition_scores,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "dflash2_top16_rows", "fp32"),
        dflash2_top16_rows,
        replace=replace,
    )


register_dflash2_kernels()

__all__ = [
    "DFLASH2_SELECTOR_MAX_TOP_K",
    "DFLASH2_SELECTOR_MAX_RANK",
    "build_dflash2",
    "dflash2_grouped_conv",
    "dflash2_grouped_conv_f32base",
    "dflash2_conv_int8",
    "dflash2_conv_add_norm",
    "dflash2_selector",
    "dflash2_bf16_candidates",
    "dflash2_host_tree",
    "dflash2_transition_scores",
    "dflash2_top16_rows",
    "plan_dflash2_build",
    "register_dflash2_kernels",
]
