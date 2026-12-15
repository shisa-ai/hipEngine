"""Raw-pointer wrappers for Qwen3.5 native router kernels."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("router.hip")
_OUTPUT_NAME = "qwen35_router.so"
_SYMBOL_LOGITS = "hipengine_qwen35_router_logits_bf16"
_SYMBOL_LOGITS_FP16 = "hipengine_qwen35_router_logits_fp16"
_SYMBOL_LOGITS_F32W = "hipengine_qwen35_router_logits_bf16_f32w"
_SYMBOL_LOGITS_F32W_TOKEN_TILE_8 = (
    "hipengine_qwen35_router_logits_bf16_f32w_token_tile_8"
)
_SYMBOL_LOGITS_F32W_TOKEN_TILE_16 = (
    "hipengine_qwen35_router_logits_bf16_f32w_token_tile_16"
)
_SYMBOL_LOGITS_F32W_WAVE0_TREE = (
    "hipengine_qwen35_router_logits_bf16_f32w_wave0_tree"
)
_SYMBOL_LOGITS_F32W_WAVE0_TREE_ANYORDER = (
    "hipengine_qwen35_router_logits_bf16_f32w_wave0_tree_anyorder"
)

_SYMBOL_LOGITS_FP16_F32W = "hipengine_qwen35_router_logits_fp16_f32w"
_SYMBOL_LOGITS_F32_F32W = "hipengine_qwen35_router_logits_f32_f32w"
_SYMBOL_LOGITS_F32_F32W_TILE4_DENSE_EXACT = (
    "hipengine_qwen35_router_logits_f32_f32w_token_tile4_dense_exact"
)
_SYMBOL_LOGITS_F32_F32W_TILE4_DPP_EXACT = (
    "hipengine_qwen35_router_logits_f32_f32w_token_tile4_dpp_exact"
)
_SYMBOL_LOGITS_F32_F32W_WARP_REDUCE_DENSE_EXACT = (
    "hipengine_qwen35_router_logits_f32_f32w_warp_reduce_dense_exact"
)
_SYMBOL_SELECT = "hipengine_qwen35_router_select"
_SYMBOL_SELECT_CAST_BF16 = "hipengine_qwen35_router_select_cast_bf16"
_SYMBOL_TOPK_SHARED_OUT = "hipengine_qwen35_router_topk_shared_out_bf16"
_SYMBOL_TOPK_SHARED_OUT_FP16 = "hipengine_qwen35_router_topk_shared_out_fp16"
_SYMBOL_TOPK_SHARED_SIGMOID_OUT = "hipengine_qwen35_router_topk_shared_sigmoid_out_bf16"
_SYMBOL_TOPK_SHARED_SIGMOID_OUT_FP16 = "hipengine_qwen35_router_topk_shared_sigmoid_out_fp16"
_SYMBOL_TOPK_SHARED_COOP_OUT = "hipengine_qwen35_router_topk_shared_coop_out_bf16"
_SYMBOL_TOPK_SHARED_COOP_OUT_FP16 = "hipengine_qwen35_router_topk_shared_coop_out_fp16"
_SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT = "hipengine_qwen35_router_topk_split_shared_coop_out_bf16"
_SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_BF16_F32W = "hipengine_qwen35_router_topk_split_shared_coop_out_bf16_f32w"
_SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_BF16_F32W_PERSISTENT = (
    "hipengine_qwen35_router_topk_split_shared_coop_out_bf16_f32w_persistent"
)
_SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_FP16 = "hipengine_qwen35_router_topk_split_shared_coop_out_fp16"
_ALLOWED_THREADS = {64, 128, 256, 512}

# All six topk_shared variants (out_{bf16,fp16}, sigmoid_out_{bf16,fp16},
# coop_out_{bf16,fp16}) share this argtypes signature.  Cached once per
# library handle by signed_kernel_fn so repeated launches skip the per-call
# argtypes/restype assignment (~213 ns/call microbench).
_ARGTYPES_TOPK_SHARED = (
    ctypes.c_void_p,  # hidden
    ctypes.c_void_p,  # combined_weight
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # selected
    ctypes.c_void_p,  # routing
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # num_rows
    ctypes.c_int64,   # num_experts
    ctypes.c_int64,   # top_k
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_ROUTER_LOGITS = (
    ctypes.c_void_p,  # hidden
    ctypes.c_void_p,  # weight
    ctypes.c_void_p,  # logits
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # num_rows
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_ROUTER_LOGITS_ANYORDER = (
    ctypes.c_void_p,  # hidden
    ctypes.c_void_p,  # weight
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # completion counters
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # num_rows
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_ROUTER_SELECT = (
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # selected
    ctypes.c_void_p,  # routing
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # logits_stride
    ctypes.c_int64,   # num_experts
    ctypes.c_int64,   # top_k
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_ROUTER_SELECT_CAST = (
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # selected
    ctypes.c_void_p,  # routing
    ctypes.c_void_p,  # hidden_f32
    ctypes.c_void_p,  # hidden_bf16
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # logits_stride
    ctypes.c_int64,   # num_experts
    ctypes.c_int64,   # top_k
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_TOPK_SPLIT_SHARED = (
    ctypes.c_void_p,  # hidden
    ctypes.c_void_p,  # expert_weight
    ctypes.c_void_p,  # shared_weight
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # selected
    ctypes.c_void_p,  # routing
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # num_experts
    ctypes.c_int64,   # top_k
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)
_ARGTYPES_TOPK_SPLIT_SHARED_PERSISTENT = (
    ctypes.c_void_p,  # hidden
    ctypes.c_void_p,  # expert_weight
    ctypes.c_void_p,  # shared_weight
    ctypes.c_void_p,  # logits
    ctypes.c_void_p,  # selected
    ctypes.c_void_p,  # routing
    ctypes.c_void_p,  # completion_counter
    ctypes.c_int64,   # tokens
    ctypes.c_int64,   # hidden_size
    ctypes.c_int64,   # num_experts
    ctypes.c_int64,   # top_k
    ctypes.c_int64,   # threads
    ctypes.c_void_p,  # stream
)


def plan_qwen35_router_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="qwen35_router",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_qwen35_router(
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
        family="qwen35_router",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


# Hoisted per-process router library. Every router launch used to call
# ``build_qwen35_router(load=True)`` per call; with a pinned compiler version on
# the session that key misses the loaded-library cache (the launch path passes
# ``compiler_version=None``) and re-runs the full build/load machinery, costing
# ~30-35 us per call (~1.7 ms/step for 40 cooperative router launches on the
# ZBook gfx1151 eager decode). Caching the handle once keeps the launch path a
# plain ctypes call (~15 us). Callers that need a distinct build (custom
# cache_root / compiler_version) must pass ``library=`` explicitly.
_ROUTER_LIBRARY: ctypes.CDLL | None = None


def _router_library() -> ctypes.CDLL:
    global _ROUTER_LIBRARY
    if _ROUTER_LIBRARY is None:
        _ROUTER_LIBRARY = build_qwen35_router(load=True)
    return _ROUTER_LIBRARY


def qwen35_router_logits_bf16(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch router logits for BF16-bit hidden/weight buffers and F32 logits."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_LOGITS, _ARGTYPES_ROUTER_LOGITS, ctypes.c_int)
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size, num_rows, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_logits_fp16(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch router logits for FP16 hidden buffers, BF16-bit weights, and F32 logits."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_LOGITS_FP16, _ARGTYPES_ROUTER_LOGITS, ctypes.c_int)
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size, num_rows, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_logits_bf16_f32w(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch router logits for BF16 hidden, F32 weights, and F32 logits."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_LOGITS_F32W, _ARGTYPES_ROUTER_LOGITS, ctypes.c_int)
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size, num_rows, threads, stream)
    _check_launch(runtime, err)


def _qwen35_router_logits_bf16_f32w_token_tile(
    symbol: str,

    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)

    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        symbol,

        _ARGTYPES_ROUTER_LOGITS,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_logits_bf16_f32w_token_tile_8(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact F32-weight router logits with eight-token weight reuse."""

    _qwen35_router_logits_bf16_f32w_token_tile(
        _SYMBOL_LOGITS_F32W_TOKEN_TILE_8,
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_router_logits_bf16_f32w_token_tile_16(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact F32-weight router logits with sixteen-token weight reuse."""

    _qwen35_router_logits_bf16_f32w_token_tile(
        _SYMBOL_LOGITS_F32W_TOKEN_TILE_16,
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen35_router_logits_bf16_f32w_wave0_tree(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the exact c=1 F32-weight router wave-0 reduction tree."""

    if tokens != 1:
        raise ValueError("router wave-0 tree requires tokens == 1")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    if threads != 256:
        raise ValueError("router wave-0 tree requires threads == 256")
    for pointer, name in (
        (hidden_ptr, "hidden_ptr"),
        (weight_ptr, "weight_ptr"),
        (logits_ptr, "logits_ptr"),
    ):
        _check_nonzero_pointer(pointer, name)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_LOGITS_F32W_WAVE0_TREE,
        _ARGTYPES_ROUTER_LOGITS,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_logits_bf16_f32w_wave0_tree_anyorder(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    completion_counter_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the gfx11 any-order router continuation."""

    if tokens != 1:
        raise ValueError("router wave-0 tree requires tokens == 1")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    if threads != 256:
        raise ValueError("router wave-0 tree requires threads == 256")
    for pointer, name in (
        (hidden_ptr, "hidden_ptr"),
        (weight_ptr, "weight_ptr"),
        (logits_ptr, "logits_ptr"),
        (completion_counter_ptr, "completion_counter_ptr"),
    ):
        _check_nonzero_pointer(pointer, name)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_LOGITS_F32W_WAVE0_TREE_ANYORDER,
        _ARGTYPES_ROUTER_LOGITS_ANYORDER,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        completion_counter_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_logits_fp16_f32w(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch router logits for FP16 hidden, F32 weights, and F32 logits."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_LOGITS_FP16_F32W, _ARGTYPES_ROUTER_LOGITS, ctypes.c_int)
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size, num_rows, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_logits_f32_f32w(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch router logits for F32 hidden, F32 weights, and F32 logits."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_LOGITS_F32_F32W, _ARGTYPES_ROUTER_LOGITS, ctypes.c_int)
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size, num_rows, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_logits_f32_f32w_token_tile4_dense_exact(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact dense-reduction F32 router logits in four-token tiles."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    if threads != 256:
        raise ValueError("dense-exact F32 router token tile requires 256 threads")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_LOGITS_F32_F32W_TILE4_DENSE_EXACT,
        _ARGTYPES_ROUTER_LOGITS,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_logits_f32_f32w_token_tile4_dpp_exact(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the tile4 parent FMA/tree with one barrier and ordered wave DPP."""
    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    if threads != 256:
        raise ValueError("DPP-exact F32 router token tile requires 256 threads")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, _SYMBOL_LOGITS_F32_F32W_TILE4_DPP_EXACT,
        _ARGTYPES_ROUTER_LOGITS, ctypes.c_int,
    )
    err = fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size,
             num_rows, threads, stream)
    _check_launch(runtime, err)


QWEN4_ROUTER_FIXED_VARIANT = "f32_hidden_k2048_e256_vector_dpp_exact"


def qwen4_router_logits_f32_k2048_e256_vector_dpp_exact(
    hidden_ptr: int, weight_ptr: int, logits_ptr: int, tokens: int,
    hidden_size: int, num_rows: int, *, threads: int = 256, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Project the 256-expert router with the tile4 parent's exact FP32 tree."""
    if not 33 <= tokens <= 4096 or (hidden_size, num_rows, threads) != (2048, 256, 256):
        raise ValueError("fixed Qwen4 router requires K2048/E256, 256 threads and 33–4096 tokens")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_router_logits_f32_k2048_e256_vector_dpp_exact",
        _ARGTYPES_ROUTER_LOGITS, ctypes.c_int,
    )
    _check_launch(runtime, fn(hidden_ptr, weight_ptr, logits_ptr, tokens, hidden_size,
                              num_rows, threads, stream))


def qwen35_router_logits_f32_f32w_warp_reduce_dense_exact(
    hidden_ptr: int,
    weight_ptr: int,
    logits_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the warp-per-token router logits reduction.

    Each warp owns one token, so the reduction is a 32-lane shuffle instead of
    the exact parent's 256-thread LDS tree, and the expert row is staged once per
    block in LDS. This is a distinct production arithmetic: it is not
    bit-identical to ``qwen35_router_logits_f32_f32w_token_tile4_dense_exact``
    and needs the execution-profile gate.
    """

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    if threads != 512:
        raise ValueError("warp-reduce router logits requires 512 threads")
    if hidden_size * 4 > 64 * 1024:
        raise ValueError("warp-reduce router logits requires hidden_size * 4 <= 64 KiB")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_LOGITS_F32_F32W_WARP_REDUCE_DENSE_EXACT,
        _ARGTYPES_ROUTER_LOGITS,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        weight_ptr,
        logits_ptr,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_select(
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    logits_stride: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch block-parallel top-k + softmax for precomputed router logits."""

    _check_router_select_shape(tokens, logits_stride, num_experts, top_k)
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_SELECT, _ARGTYPES_ROUTER_SELECT, ctypes.c_int)
    err = fn(logits_ptr, selected_ptr, routing_ptr, tokens, logits_stride, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_select_cast_bf16(
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    hidden_f32_ptr: int,
    hidden_bf16_ptr: int,
    tokens: int,
    logits_stride: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the fused router select plus f32->bf16 activation cast.

    One block per token runs the same block-parallel top-k/softmax selection
    as :func:`qwen35_router_select` (the identical device function), then casts
    the same token's ``hidden_size`` activation values with the same
    round-to-nearest-even bf16 conversion the standalone cast kernel uses.
    Selection indices, routing weights and cast bits are bit-identical to the
    unfused pair; the launch boundary between them is the only thing removed.
    """

    _check_router_select_shape(tokens, logits_stride, num_experts, top_k)
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, _SYMBOL_SELECT_CAST_BF16, _ARGTYPES_ROUTER_SELECT_CAST, ctypes.c_int
    )
    err = fn(
        logits_ptr, selected_ptr, routing_ptr, hidden_f32_ptr, hidden_bf16_ptr,
        tokens, logits_stride, num_experts, top_k, hidden_size, threads, stream,
    )
    _check_launch(runtime, err)


def qwen35_router_select_cast_bf16_unfused(
    logits_ptr: int, selected_ptr: int, routing_ptr: int,
    hidden_f32_ptr: int, hidden_bf16_ptr: int,
    tokens: int, logits_stride: int, num_experts: int, top_k: int, hidden_size: int,
    *, threads: int = 512, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Strict select/cast chain; library denotes only the router library."""
    from hipengine.kernels.hip_gfx1100.convert.cast import f32_to_bf16

    _check_router_select_shape(tokens, logits_stride, num_experts, top_k)
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    _check_threads(threads)
    qwen35_router_select(
        logits_ptr, selected_ptr, routing_ptr, tokens, logits_stride,
        num_experts, top_k, threads=threads, stream=stream, library=library,
        runtime=runtime,
    )
    f32_to_bf16(hidden_f32_ptr, hidden_bf16_ptr, tokens * hidden_size,
                stream=stream, runtime=runtime)


def qwen35_router_topk_shared_out_bf16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch combined router/shared-gate logits and top-k into caller-owned buffers.

    ``combined_weight`` has ``num_rows`` rows, with the first ``num_experts`` rows used for
    top-k selection and the remaining row(s) available as shared-gate logits.
    """

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_router_select_shape(tokens, num_rows, num_experts, top_k)
    if num_experts >= num_rows:
        raise ValueError("num_experts must be smaller than num_rows for shared-gate routing")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_OUT, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_shared_out_fp16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch combined router/shared-gate logits for FP16 hidden and BF16 weights."""

    _check_positive(tokens, "tokens")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_router_select_shape(tokens, num_rows, num_experts, top_k)
    if num_experts >= num_rows:
        raise ValueError("num_experts must be smaller than num_rows for shared-gate routing")
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_OUT_FP16, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_shared_sigmoid_out_bf16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch prefill router top-k and overwrite shared-gate logits with sigmoid values."""

    _check_prefill_sigmoid_shape(tokens, hidden_size, num_rows, num_experts, top_k)
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_SIGMOID_OUT, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_shared_sigmoid_out_fp16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch prefill router top-k with FP16 hidden and fused shared-gate sigmoid."""

    _check_prefill_sigmoid_shape(tokens, hidden_size, num_rows, num_experts, top_k)
    _check_threads(threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_SIGMOID_OUT_FP16, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_shared_coop_out_bf16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch decode-only cooperative router logits + top-k in one kernel."""

    _check_decode_coop_shape(tokens, hidden_size, num_rows, num_experts, top_k, threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_COOP_OUT, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_shared_coop_out_fp16(
    hidden_ptr: int,
    combined_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch decode-only cooperative router logits + top-k for FP16 hidden."""

    _check_decode_coop_shape(tokens, hidden_size, num_rows, num_experts, top_k, threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_TOPK_SHARED_COOP_OUT_FP16, _ARGTYPES_TOPK_SHARED, ctypes.c_int)
    err = fn(hidden_ptr, combined_weight_ptr, logits_ptr, selected_ptr, routing_ptr,
             tokens, hidden_size, num_rows, num_experts, top_k, threads, stream)
    _check_launch(runtime, err)


def qwen35_router_topk_split_shared_coop_out_bf16(
    hidden_ptr: int,
    expert_weight_ptr: int,
    shared_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch decode-only router logits + top-k for split expert/shared weights."""

    _check_split_decode_coop_shape(tokens, hidden_size, num_experts, top_k, threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(hidden_ptr),
        ctypes.c_void_p(expert_weight_ptr),
        ctypes.c_void_p(shared_weight_ptr),
        ctypes.c_void_p(logits_ptr),
        ctypes.c_void_p(selected_ptr),
        ctypes.c_void_p(routing_ptr),
        ctypes.c_int64(tokens),
        ctypes.c_int64(hidden_size),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(top_k),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def qwen35_router_topk_split_shared_coop_out_bf16_f32w(
    hidden_ptr: int,
    expert_weight_ptr: int,
    shared_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact c=1 cooperative routing for BF16 hidden and split F32 weights."""

    _check_split_decode_coop_shape(tokens, hidden_size, num_experts, top_k, threads)
    if threads != 256:
        raise ValueError("F32-weight cooperative router requires 256 threads")
    if hidden_size > 2048:
        raise ValueError("F32-weight cooperative router requires hidden_size <= 2048")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_BF16_F32W,
        _ARGTYPES_TOPK_SPLIT_SHARED,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        expert_weight_ptr,
        shared_weight_ptr,
        logits_ptr,
        selected_ptr,
        routing_ptr,
        tokens,
        hidden_size,
        num_experts,
        top_k,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_topk_split_shared_coop_out_bf16_f32w_persistent(
    hidden_ptr: int,
    expert_weight_ptr: int,
    shared_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    completion_counter_ptr: int,
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact c=1 F32-weight routing with a self-resetting counter."""

    _check_split_decode_coop_shape(tokens, hidden_size, num_experts, top_k, threads)
    if threads != 256:
        raise ValueError("F32-weight cooperative router requires 256 threads")
    if hidden_size > 2048:
        raise ValueError("F32-weight cooperative router requires hidden_size <= 2048")
    if completion_counter_ptr == 0:
        raise ValueError("completion_counter_ptr must be nonzero")
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        _SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_BF16_F32W_PERSISTENT,
        _ARGTYPES_TOPK_SPLIT_SHARED_PERSISTENT,
        ctypes.c_int,
    )
    err = fn(
        hidden_ptr,
        expert_weight_ptr,
        shared_weight_ptr,
        logits_ptr,
        selected_ptr,
        routing_ptr,
        completion_counter_ptr,
        tokens,
        hidden_size,
        num_experts,
        top_k,
        threads,
        stream,
    )
    _check_launch(runtime, err)


def qwen35_router_topk_split_shared_coop_out_fp16(
    hidden_ptr: int,
    expert_weight_ptr: int,
    shared_weight_ptr: int,
    logits_ptr: int,
    selected_ptr: int,
    routing_ptr: int,
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    threads: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch decode-only split-weight router top-k for FP16 hidden."""

    _check_split_decode_coop_shape(tokens, hidden_size, num_experts, top_k, threads)
    library = library or _router_library()
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_TOPK_SPLIT_SHARED_COOP_OUT_FP16)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(hidden_ptr),
        ctypes.c_void_p(expert_weight_ptr),
        ctypes.c_void_p(shared_weight_ptr),
        ctypes.c_void_p(logits_ptr),
        ctypes.c_void_p(selected_ptr),
        ctypes.c_void_p(routing_ptr),
        ctypes.c_int64(tokens),
        ctypes.c_int64(hidden_size),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(top_k),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def register_qwen35_router_kernels(*, replace: bool = True) -> None:
    register(
        KernelKey("hip_gfx1100", "router_select+cast", "fp32"),
        qwen35_router_select_cast_bf16, replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_select+cast", "fp32", "strict_unfused"),
        qwen35_router_select_cast_bf16_unfused, replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "bf16"),
        qwen35_router_logits_bf16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "bf16", "bf16_hidden"),
        qwen35_router_logits_bf16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "fp16"),
        qwen35_router_logits_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", "bf16_hidden"),
        qwen35_router_logits_bf16_f32w,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "bf16_hidden_token_tile_8",
        ),
        qwen35_router_logits_bf16_f32w_token_tile_8,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "bf16_hidden_token_tile_16",
        ),
        qwen35_router_logits_bf16_f32w_token_tile_16,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "bf16_hidden_wave0_tree",
        ),
        qwen35_router_logits_bf16_f32w_wave0_tree,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "bf16_hidden_wave0_tree_anyorder",
        ),
        qwen35_router_logits_bf16_f32w_wave0_tree_anyorder,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", "fp16_hidden"),
        qwen35_router_logits_fp16_f32w,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", "f32_hidden"),
        qwen35_router_logits_f32_f32w,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "f32_hidden_token_tile4_dense_exact",
        ),
        qwen35_router_logits_f32_f32w_token_tile4_dense_exact,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "f32_hidden_token_tile4_dpp_exact",
        ),
        qwen35_router_logits_f32_f32w_token_tile4_dpp_exact,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_logits",
            "f32",
            "f32_hidden_warp_reduce_dense_exact",
        ),
        qwen35_router_logits_f32_f32w_warp_reduce_dense_exact,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "w4_paro", "fp16_hidden"),
        qwen35_router_logits_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_select", "fp32"),
        qwen35_router_select,
        replace=replace,
    )
    for quant in ("bf16", "w4_paro"):
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "out"),
            qwen35_router_topk_shared_out_bf16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "out_fp16_hidden"),
            qwen35_router_topk_shared_out_fp16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "prefill_sigmoid_out"),
            qwen35_router_topk_shared_sigmoid_out_bf16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "prefill_sigmoid_out_fp16_hidden"),
            qwen35_router_topk_shared_sigmoid_out_fp16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "coop_out"),
            qwen35_router_topk_shared_coop_out_bf16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_shared", quant, "coop_out_fp16_hidden"),
            qwen35_router_topk_shared_coop_out_fp16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_split_shared", quant, "coop_out"),
            qwen35_router_topk_split_shared_coop_out_bf16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "router_topk_split_shared", quant, "coop_out_fp16_hidden"),
            qwen35_router_topk_split_shared_coop_out_fp16,
            replace=replace,
        )
    register(
        KernelKey("hip_gfx1100", "router_topk_shared", "fp16", "out"),
        qwen35_router_topk_shared_out_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_topk_shared", "fp16", "prefill_sigmoid_out"),
        qwen35_router_topk_shared_sigmoid_out_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_topk_shared", "fp16", "coop_out"),
        qwen35_router_topk_shared_coop_out_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_topk_split_shared", "fp16", "coop_out"),
        qwen35_router_topk_split_shared_coop_out_fp16,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_topk_split_shared", "f32", "coop_out_bf16_hidden"),
        qwen35_router_topk_split_shared_coop_out_bf16_f32w,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "router_topk_split_shared",
            "f32",
            "coop_out_bf16_hidden_persistent",
        ),
        qwen35_router_topk_split_shared_coop_out_bf16_f32w_persistent,
        replace=replace,
    )


def _check_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _check_nonzero_pointer(pointer: int, name: str) -> None:
    if not isinstance(pointer, int) or pointer == 0:
        raise ValueError(f"{name} must be a non-zero device pointer")


def _check_threads(threads: int) -> None:
    if threads not in _ALLOWED_THREADS:
        raise ValueError("threads must be one of 64, 128, 256, or 512")


def _check_router_select_shape(
    tokens: int,
    logits_stride: int,
    num_experts: int,
    top_k: int,
) -> None:
    _check_positive(tokens, "tokens")
    _check_positive(logits_stride, "logits_stride")
    _check_positive(num_experts, "num_experts")
    _check_positive(top_k, "top_k")
    if top_k > 16:
        raise ValueError("top_k must be <= 16")
    if top_k > num_experts:
        raise ValueError("top_k must be <= num_experts")
    if num_experts > logits_stride:
        raise ValueError("num_experts must be <= logits_stride")


def _check_prefill_sigmoid_shape(
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
) -> None:
    if tokens <= 1:
        raise ValueError("prefill shared-gate sigmoid router requires tokens > 1")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_router_select_shape(tokens, num_rows, num_experts, top_k)
    if num_experts >= num_rows:
        raise ValueError("num_experts must be smaller than num_rows for shared-gate routing")


def _check_decode_coop_shape(
    tokens: int,
    hidden_size: int,
    num_rows: int,
    num_experts: int,
    top_k: int,
    threads: int,
) -> None:
    if tokens != 1:
        raise ValueError("cooperative router is decode-only and requires tokens == 1")
    _check_positive(hidden_size, "hidden_size")
    _check_positive(num_rows, "num_rows")
    _check_router_select_shape(tokens, num_rows, num_experts, top_k)
    if num_experts >= num_rows:
        raise ValueError("num_experts must be smaller than num_rows for shared-gate routing")
    _check_threads(threads)


def _check_split_decode_coop_shape(
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    threads: int,
) -> None:
    if tokens != 1:
        raise ValueError("split cooperative router is decode-only and requires tokens == 1")
    _check_positive(hidden_size, "hidden_size")
    _check_router_select_shape(tokens, num_experts + 1, num_experts, top_k)
    _check_threads(threads)


def _check_launch(runtime: HipRuntime, err: int) -> None:
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


register_qwen35_router_kernels()
