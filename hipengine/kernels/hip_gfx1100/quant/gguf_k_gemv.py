"""Raw GGUF Q8_0/Q5_K/Q6_K GEMV and exact tiled-prefill wrappers."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime, capture_stream
from hipengine.kernels import launch_census
from hipengine.kernels.registry import KernelKey, register


def _ambient(stream):
    """Resolve a launch stream: 0/None means the ambient (capture) stream, else the caller's."""
    return capture_stream() if not stream else stream


_SOURCE = Path(__file__).with_name("gguf_k_gemv.hip")

# Cached configured extern-C handles. Setting ``fn.argtypes`` and rebuilding
# ``ctypes.c_void_p``/``c_int64`` per call dominates the host launch cost
# (~88 us full vs ~1.4 us lean; see WORKLOG 2026-06-28). Configure each
# (library, symbol) once and call with raw ints thereafter.
_VOID = ctypes.c_void_p
_I64 = ctypes.c_int64
_CACHED_FNS: dict[tuple[int, str], ctypes._CFuncPtr] = {}


def _cached_fn(library: ctypes.CDLL, symbol: str, argtypes: list) -> ctypes._CFuncPtr:
    key = (id(library), symbol)
    fn = _CACHED_FNS.get(key)
    if fn is None:
        fn = getattr(library, symbol)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
        _CACHED_FNS[key] = fn
    return fn

_OUTPUT_NAME = "gguf_k_gemv.so"
_ALLOWED_THREADS = {64, 128, 256}
_QTYPE_BLOCK_SIZE = {"gguf_q8_0": 32, "gguf_q5_k": 256, "gguf_q6_k": 256}
_MIXED_ATTENTION_VARIANT = "mixed_pack8_gemv_decode_bf16_f32_out"
_MIXED_ATTENTION_Q6_FIXED_META_VARIANT = (
    "mixed_q6_fixed_meta_pack8_gemv_decode_bf16_f32_out"
)
_MIXED_ATTENTION_LOCAL32_FIXED_META_VARIANT = (
    "mixed_local32_fixed_meta_pack8_gemv_decode_bf16_f32_out"
)
_MIXED_ATTENTION_PAIR_REUSE_LOCAL32_FIXED_META_VARIANT = (
    "mixed_pair_reuse_local32_fixed_meta_pack8_gemv_decode_bf16_f32_out"
)
_MIXED_ATTENTION_LOCAL32_Q5_SWAR_PAIR_FIXED_META_VARIANT = (
    "mixed_local32_q5_swar_pair_fixed_meta_gemv_decode_bf16_f32_out"
)
_MIXED_ATTENTION_Q5_QG_QUANT = (
    "gguf_q5_k+gguf_q6_k+gguf_q6_k+gguf_q5_k"
)
_MIXED_ATTENTION_Q6_QG_Q8_KV_QUANT = (
    "gguf_q6_k+gguf_q8_0+gguf_q8_0+gguf_q6_k"
)


def plan_gguf_k_gemv_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gguf_k_gemv",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_gguf_k_gemv(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    target_arch: str | None = None,
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="gguf_k_gemv",
        profile=profile,
        target_arch=target_arch,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def _make_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch(quant, symbol, *args, **kwargs)

    return wrapper


def _make_selected_raw_f32(quant):
    def launch(x, weight, output, ids, scales, rows, experts, in_features, out_features, *,
               threads=128, stream=0, library=None, runtime=None):
        _validate(quant, rows, in_features, out_features, threads)
        if not ids or not 1 <= rows <= 65535 or not 1 <= experts <= 2**31 - 1:
            raise ValueError("invalid GGUF K selected route geometry")
        library = library or build_gguf_k_gemv(load=True)
        runtime = runtime or get_hip_runtime()
        symbol = f"hipengine_{quant}_selected_raw_f32_f32_out"
        fn = _cached_fn(library, symbol, [_VOID] * 5 + [_I64, ctypes.c_int, _I64, _I64, _I64, _VOID])
        launch_census.record_launch(quant, symbol, rows, in_features, out_features)
        _check_launch(runtime, fn(x, weight, output, ids, scales, rows, experts,
                                  in_features, out_features, threads, _ambient(stream)))
    return launch


def _make_selected_tile4_raw_f32(quant, *, shared_input=False):
    layout = "shared_input_" if shared_input else ""
    symbol = f"hipengine_{quant}_selected_tile4_{layout}raw_f32_f32_out"

    def launch(x, weight, output, records, scales, tiles, rows, experts, in_features, out_features, *,
               routes_per_input=1, stream=0, library=None, runtime=None):
        _validate(quant, rows, in_features, out_features, 128)
        if not records or not 1 <= tiles <= min(rows, 65535) or not 1 <= experts <= 2**31 - 1:
            raise ValueError("invalid GGUF K tiled route geometry")
        if routes_per_input <= 0 or rows % routes_per_input or (not shared_input and routes_per_input != 1):
            raise ValueError("invalid GGUF K routes per input")
        library = library or build_gguf_k_gemv(load=True)
        runtime = runtime or get_hip_runtime()
        fn = _cached_fn(library, symbol, [_VOID] * 5 + [ctypes.c_int] * (6 if shared_input else 5) + [_VOID])
        extra = (routes_per_input,) if shared_input else ()
        launch_census.record_launch(quant, symbol, rows, in_features, out_features)
        _check_launch(runtime, fn(x, weight, output, records, scales, tiles, rows, experts,
                                  in_features, out_features, *extra, _ambient(stream)))
    return launch


def _validate_h7c_raw_q6_role(
    output_dtype: str,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
) -> None:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if output_dtype == "bf16":
        if in_features not in {9_216, 12_288}:
            raise ValueError("in_features must be exactly 9216 or 12288")
        if out_features != 3_072:
            raise ValueError("out_features must be exactly 3072")
    elif output_dtype == "f32":
        if in_features != 3_072:
            raise ValueError("in_features must be exactly 3072")
        if out_features != 9_216:
            raise ValueError("out_features must be exactly 9216")
    else:
        raise ValueError("H7C output dtype must be 'bf16' or 'f32'")
    if threads != 128:
        raise ValueError("threads must be exactly 128")


def _launch_h7c_raw_q6(
    output_dtype: str,
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_h7c_raw_q6_role(
        output_dtype,
        rows,
        in_features,
        out_features,
        threads,
    )
    _launch(
        "gguf_q6_k",
        symbol,
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _validate_h7i_raw_q6_full_group_role(
    output_dtype: str,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
) -> None:
    if rows != 512:
        raise ValueError("rows must be exactly 512")
    _validate_h7c_raw_q6_role(
        output_dtype,
        rows,
        in_features,
        out_features,
        threads,
    )


def _launch_h7i_raw_q6_full_group(
    output_dtype: str,
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_h7i_raw_q6_full_group_role(
        output_dtype,
        rows,
        in_features,
        out_features,
        threads,
    )
    _launch(
        "gguf_q6_k",
        symbol,
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _make_selected_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_selected(quant, symbol, *args, **kwargs)

    return wrapper


def _make_selected_silu_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_selected_silu(quant, symbol, *args, **kwargs)

    return wrapper


def _make_dual_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_dual(quant, symbol, *args, **kwargs)

    return wrapper


def _make_dual_pack8_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_dual(quant, symbol, *args, require_pack8=True, **kwargs)

    return wrapper


def _make_unequal_dual_pack8_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_unequal_dual(quant, symbol, *args, require_pack8=True, **kwargs)

    return wrapper


def _make_wave32x2_wrapper(symbol: str, *, require_non_null: bool = False):
    def wrapper(*args, **kwargs) -> None:
        kwargs.setdefault("threads", 32)
        _launch_wave32x2(
            symbol, *args, require_non_null=require_non_null, **kwargs
        )

    return wrapper


def _make_unequal_wave32x2_wrapper(
    symbol: str,
    *,
    require_non_null: bool = False,
):
    def wrapper(*args, **kwargs) -> None:
        kwargs.setdefault("threads", 32)
        _launch_unequal_wave32x2(
            symbol, *args, require_non_null=require_non_null, **kwargs
        )

    return wrapper


def gguf_q8_0_pack8_conv_f32_f32_out(x, weight, out, history, taps, n, m, width, scale, *, library, runtime, stream=0):
    """Project a single row and advance its channel-wise convolution history."""
    fn = _cached_fn(library, 'hipengine_gguf_q8_0_pack8_conv_f32_f32_out',
                    [_VOID] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, _VOID])
    _check_launch(runtime, fn(x, weight, out, history, taps, n, m, width, scale, _ambient(stream)))


def gguf_q8_0_group4_pack8_f32_f32_out(projections, width, *, library, runtime, stream=0):
    """Four independent single-row projections with the same reduction as pack8."""
    if len(projections) != 4 or width <= 0 or width % 32:
        raise ValueError('group4 requires four Q8_0 projections and block-aligned input')
    if any(not (x and w and y) or m <= 0 or m % 8 for x, w, y, m in projections):
        raise ValueError('group4 requires valid pointers and complete output packs')
    fn = _cached_fn(library, 'hipengine_gguf_q8_0_group4_pack8_f32_f32_out',
                    [_VOID, _VOID, _VOID, ctypes.c_int] * 4 + [ctypes.c_int, _VOID])
    _check_launch(runtime, fn(*(arg for group in projections for arg in group), width, _ambient(stream)))


def gguf_q8_0_group5_pack8_f32_f32_out(projections, width, *, library, runtime, stream=0):
    if len(projections) != 5 or width <= 0 or width % 32:
        raise ValueError('group5 requires five Q8_0 projections and block-aligned input')
    if any(not (x and w and y) or m <= 0 or m % 8 for x, w, y, m in projections):
        raise ValueError('group5 requires valid pointers and complete output packs')
    fn = _cached_fn(library, 'hipengine_gguf_q8_0_group5_pack8_f32_f32_out',
                    [_VOID, _VOID, _VOID, ctypes.c_int] * 5 + [ctypes.c_int, _VOID])
    _check_launch(runtime, fn(*(arg for group in projections for arg in group), width, _ambient(stream)))


def _make_pack8_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch(quant, symbol, *args, require_pack8=True, **kwargs)

    return wrapper


def _make_mixed_attention_wrapper(
    symbol: str,
    primary_roles: tuple[int, int],
    *,
    require_non_null: bool = False,
    require_primary_total_at_least_secondary: bool = False,
):
    def wrapper(*args, **kwargs) -> None:
        _launch_mixed_attention(
            symbol,
            *args,
            primary_roles=primary_roles,
            require_non_null=require_non_null,
            require_primary_total_at_least_secondary=require_primary_total_at_least_secondary,
            **kwargs,
        )

    return wrapper


def _make_selected_pack8_wrapper(quant: str, symbol: str):
    def wrapper(*args, **kwargs) -> None:
        _launch_selected(quant, symbol, *args, require_pack8=True, **kwargs)

    return wrapper


def _symbol(quant: str, variant: str) -> str:
    return f"hipengine_{quant}_{variant}"


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
    x_ptr: int,
    qweight_ptr: int,
    normalized_ptr: int,
    gate_ptr: int,
    mixed_ptr: int,
    rows: int,
    in_features: int,
    branches: int,
    hidden: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    _wave_scale: bool = False,
    _no_gate: bool = False,
    _row_batch: int = 4,
    _dpp: bool = False,
    _k320_full_rows: bool = False,
    _k256_full_rows: bool = False,
    _parallel_gate: bool = False,
) -> None:
    """Launch exact raw-Q8 GR up, sigmoid gate, and branch mean.

    ``_no_gate`` selects the strict variant that omits the ``gate`` store. The
    gate values are already in registers and already feed ``mixed``, so ``mixed``
    is bit-identical and ``gate_ptr`` may be 0. See
    :func:`gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_no_gate_f32`.

    ``_row_batch`` selects the row-reuse width of the same kernel body: 4 is the
    production value. It is a strict retile, not an arithmetic change, so every
    value is bit-identical to 4 at every shape. **8 and 16 are measured dead**
    (0.833-0.844x and 0.430-0.437x against the production wave-scale parent on two
    real Q8_0 banks, occupancy-bound: 130 and 256 VGPR against the parent's 72) and
    exist only so the screen and a wider-register-file machine class can name them;
    they are not registered for dispatch. See
    ``benchmarks/results/2026-10-04-qwen4exp-gr-row-batch-width/``.
    """

    _validate("gguf_q8_0", rows, in_features, branches * hidden, threads)
    if branches != 4:
        raise ValueError("branches must equal 4")
    if hidden <= 0 or hidden % 2:
        raise ValueError("hidden must be a positive multiple of 2")
    if _row_batch not in (4, 8, 16):
        raise ValueError("row_batch must be one of 4, 8, 16")
    if _no_gate and _row_batch != 4:
        raise ValueError("no_gate exists only for row_batch 4")
    if _dpp and (not _wave_scale or _no_gate or _row_batch != 4):
        raise ValueError("DPP requires wave_scale, gate writes, and row_batch 4")
    if _k320_full_rows and (_dpp is not True or _wave_scale is not True or
                             _row_batch != 4 or in_features != 320 or
                             hidden != 2560 or rows % 4 != 0):
        raise ValueError("K320 full-row requires DPP, K320, H2560, and rows divisible by 4")
    if _k256_full_rows and (not _dpp or _k320_full_rows or in_features != 256 or
                            hidden != 2048 or rows > 4096 or rows % 4 != 0):
        raise ValueError("K256 full-row requires DPP, K256, H2048, and complete row groups through 4096")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    if _parallel_gate and not _k256_full_rows:
        raise ValueError("parallel gate requires the K256 full-row kernel")
    if _k256_full_rows:
        tail = "wave_scale_dpp_k256_full_rows_parallel_f32" if _parallel_gate else "wave_scale_dpp_k256_full_rows_f32"
    elif _dpp:
        tail = "wave_scale_dpp_k320_full_rows_f32" if _k320_full_rows else "wave_scale_dpp_f32"
    elif _no_gate:
        tail = "no_gate_f32"
    elif _wave_scale:
        tail = "wave_scale_f32"
    else:
        tail = "f32"
    symbol = (
        "hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_"
        f"rowbatch{_row_batch}_{tail}"
    )
    fn = _cached_fn(
        library,
        symbol,
        [_VOID, _VOID, _VOID, _VOID, _VOID,
         _I64, _I64, _I64, _I64, _I64, _VOID],
    )
    err = fn(
        x_ptr,
        qweight_ptr,
        normalized_ptr,
        gate_ptr,
        mixed_ptr,
        rows,
        in_features,
        branches,
        hidden,
        threads,
        _ambient(stream),
    )
    _check_launch(runtime, err)


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32(*args, **kwargs):
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(*args, **kwargs, _wave_scale=True)

def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_f32(*args, **kwargs):
    """Preserve the parent lane-zero sum with a VALU-only DPP wave reduction."""
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _wave_scale=True, _dpp=True
    )


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32(
    *args, **kwargs
):
    """K320/full-row DPP screen arm; parent arithmetic and ABI are unchanged."""
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _wave_scale=True, _dpp=True, _k320_full_rows=True
    )


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32(
    *args, **kwargs
):
    """Launch the complete-row rank-256 DPP sibling with ordered parent arithmetic."""
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _wave_scale=True, _dpp=True, _k256_full_rows=True
    )


GR_UP_K256_PARALLEL_PREFILL_VARIANT = "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32_exact"


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32(
    *args, **kwargs
):
    """Evaluate the rank-256 sigmoid gates in parallel before the ordered branch fold."""
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _wave_scale=True, _dpp=True, _k256_full_rows=True, _parallel_gate=True
    )


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_f32(*args, **kwargs):
    """Widened row reuse (ROW_BATCH 8, HIDDEN_TILE 2); bit-identical and measured slower."""

    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(*args, **kwargs, _row_batch=8)


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_wave_scale_f32(*args, **kwargs):
    """Wave-scale decode with widened row reuse; bit-identical and measured slower."""

    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _row_batch=8, _wave_scale=True
    )


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch16_wave_scale_f32(*args, **kwargs):
    """ROW_BATCH 16 screen arm; bit-identical and measured slower."""

    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        *args, **kwargs, _row_batch=16, _wave_scale=True
    )


def gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_no_gate_f32(
    x_ptr: int,
    qweight_ptr: int,
    normalized_ptr: int,
    mixed_ptr: int,
    rows: int,
    in_features: int,
    branches: int,
    hidden: int,
    **kwargs,
) -> None:
    """Strict GR up + sigmoid + branch mean with the dead ``gate`` store removed.

    Produces a bit-identical ``mixed`` to the gate-writing variant. The gate
    tensor is a documented dead write: ``run_qwen4_exp_gr_read`` returns it but
    no production consumer reads it (ledger HC-3 census).
    """

    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
        x_ptr, qweight_ptr, normalized_ptr, 0, mixed_ptr, rows, in_features,
        branches, hidden, _no_gate=True, **kwargs,
    )


gguf_q8_0_gemv_f32_f32_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_f32_f32_out"))
gguf_q8_0_gemv_f32_fp16_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_f32_fp16_out"))
gguf_q8_0_gemv_fp16_f32_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_fp16_f32_out"))
gguf_q8_0_gemv_fp16_fp16_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_fp16_fp16_out"))
gguf_q8_0_gemv_bf16_f32_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_bf16_f32_out"))
gguf_q8_0_gemv_bf16_fp16_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_bf16_fp16_out"))
gguf_q8_0_gemv_bf16_bf16_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_bf16_bf16_out"))
gguf_q8_0_dual_gemv_f32_f32_out = _make_dual_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "dual_gemv_f32_f32_out"))
gguf_q8_0_dual_gemv_bf16_bf16_out = _make_dual_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "dual_gemv_bf16_bf16_out"))
gguf_q8_0_pack8_gemv_f32_f32_out = _make_pack8_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "pack8_gemv_f32_f32_out"))
gguf_q8_0_pack8_gemv_bf16_f32_out = _make_pack8_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "pack8_gemv_bf16_f32_out"))
gguf_q8_0_pack8_gemv_bf16_bf16_out = _make_pack8_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "pack8_gemv_bf16_bf16_out"))
gguf_q8_0_exact_prefill_tile8x2_bf16_bf16_out = _make_pack8_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "exact_prefill_tile8x2_bf16_bf16_out")
)
gguf_q8_0_exact_prefill_tile8x4_bf16_bf16_out = _make_pack8_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "exact_prefill_tile8x4_bf16_bf16_out")
)
gguf_q8_0_exact_prefill_tile16x4_bf16_bf16_out = _make_pack8_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "exact_prefill_tile16x4_bf16_bf16_out")
)
gguf_q8_0_exact_prefill_tile4x16_bf16_bf16_out = _make_pack8_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "exact_prefill_tile4x16_bf16_bf16_out")
)
gguf_q8_0_selected_gemv_f32_f32_out = _make_selected_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_gemv_f32_f32_out")
)
gguf_q8_0_selected_gemv_bf16_bf16_out = _make_selected_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "selected_gemv_bf16_bf16_out"))


def _make_selected_grouped_wrapper(quant: str, symbol: str, *, required_geometry=None):
    def wrapper(
        x_ptr: int,
        expert_start_ptr: int,
        lane_to_row_ptr: int | None,
        qweight_ptr: int,
        out_ptr: int,
        x_rows: int,
        rows: int,
        num_experts: int,
        in_features: int,
        out_features: int,
        *,
        threads: int = 128,
        stream: int = 0,
        library: ctypes.CDLL | None = None,
        runtime: "HipRuntime | None" = None,
    ) -> None:
        if required_geometry is not None and (in_features,threads) != required_geometry:
            raise ValueError(f"grouped kernel requires K/threads={required_geometry}")
        _launch_selected_grouped(
            quant,
            symbol,
            x_ptr,
            expert_start_ptr,
            lane_to_row_ptr,
            qweight_ptr,
            out_ptr,
            x_rows,
            rows,
            num_experts,
            in_features,
            out_features,
            threads=threads,
            stream=stream,
            library=library,
            runtime=runtime,
        )

    return wrapper


def _launch_selected_grouped(
    quant: str,
    symbol: str,
    x_ptr: int,
    expert_start_ptr: int,
    lane_to_row_ptr: int | None,
    qweight_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: "HipRuntime | None" = None,
) -> None:
    if x_rows <= 0:
        raise ValueError("x_rows must be positive")
    if rows <= 0 or rows % x_rows != 0:
        raise ValueError("rows must be positive and divisible by x_rows")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    _validate(quant, rows, in_features, out_features, threads)
    launch_census.record_launch(
        quant, symbol, rows, in_features, out_features, num_experts
    )
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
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
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_ptr),
        ctypes.c_void_p(lane_to_row_ptr) if lane_to_row_ptr else None,
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(x_rows),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(capture_stream() if not stream else stream),
    )
    _check_launch(runtime, err)


gguf_q8_0_selected_grouped_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_grouped_gemv_bf16_bf16_out")
)
gguf_q8_0_selected_grouped_row4_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_grouped_row4_gemv_bf16_bf16_out")
)
gguf_q8_0_selected_grouped_row4_bundle_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_grouped_row4_bundle_gemv_bf16_bf16_out")
)
gguf_q8_0_selected_grouped_row4_register_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_grouped_row4_register_gemv_bf16_bf16_out"),
    required_geometry=(640,128),
)
gguf_q5_k_selected_grouped_row4_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_grouped_row4_gemv_bf16_bf16_out")
)
gguf_q6_k_selected_grouped_row4_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_grouped_row4_gemv_bf16_bf16_out")
)
gguf_q5_k_selected_grouped_k512_reuse_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_grouped_k512_reuse_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)
gguf_q6_k_selected_grouped_k512_reuse_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_grouped_k512_reuse_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)


gguf_q5_k_selected_grouped_k512_col4_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_grouped_k512_col4_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)
gguf_q6_k_selected_grouped_k512_col4_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_grouped_k512_col4_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)


gguf_q5_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)
gguf_q6_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out"),
    required_geometry=(512, 128),
)


Q5_GROUPED_K512_PINGPONG_VARIANT = "selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out"
gguf_q5_k_selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", Q5_GROUPED_K512_PINGPONG_VARIANT),
    required_geometry=(512, 128),
)


Q6_GROUPED_K512_COL8_DPP_VARIANT = "selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out"
gguf_q6_k_selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", Q6_GROUPED_K512_COL8_DPP_VARIANT),
    required_geometry=(512, 128),
)


Q6_GROUPED_K512_COL8_COALESCED_VARIANT = "selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out"
gguf_q6_k_selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out = _make_selected_grouped_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", Q6_GROUPED_K512_COL8_COALESCED_VARIANT),
    required_geometry=(512, 128),
)


def gguf_q8_0_head_pairrows_f32(
    x_ptr: int, qweight_ptr: int, out_ptr: int, tokens: int, heads: int,
    in_features: int, out_features: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Project all heads of each token, with token-major input and output."""
    symbol = 'hipengine_gguf_q8_0_head_pairrows_f32'
    launch_census.record_launch('gguf_q8_0', symbol, tokens * heads, in_features, out_features, heads)
    lib = library or build_gguf_k_gemv()
    fn = _cached_fn(lib, symbol, [_VOID] * 3 + [_I64] * 4 + [_VOID])
    err = fn(x_ptr, qweight_ptr, out_ptr, tokens, heads, in_features, out_features, stream)
    _check_launch(runtime or get_hip_runtime(), err)


def gguf_q8_0_head_fourrows_f32(
    x_ptr: int, qweight_ptr: int, out_ptr: int, tokens: int, heads: int,
    in_features: int, out_features: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Project all heads in complete four-token tiles, in token-major order."""
    symbol = 'hipengine_gguf_q8_0_head_fourrows_f32'
    launch_census.record_launch('gguf_q8_0', symbol, tokens * heads, in_features, out_features, heads)
    lib = library or build_gguf_k_gemv()
    fn = _cached_fn(lib, symbol, [_VOID] * 3 + [_I64] * 4 + [_VOID])
    err = fn(x_ptr, qweight_ptr, out_ptr, tokens, heads, in_features, out_features, stream)
    _check_launch(runtime or get_hip_runtime(), err)


gguf_q8_0_selected_pack8_gemv_f32_f32_out = _make_selected_pack8_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "selected_pack8_gemv_f32_f32_out")
)
gguf_q8_0_selected_pack8_gemv_bf16_bf16_out = _make_selected_pack8_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "selected_pack8_gemv_bf16_bf16_out"))
gguf_q8_0_prefill_f32_f32_out = gguf_q8_0_gemv_f32_f32_out
gguf_q8_0_prefill_f32_fp16_out = gguf_q8_0_gemv_f32_fp16_out
gguf_q8_0_prefill_fp16_f32_out = gguf_q8_0_gemv_fp16_f32_out
gguf_q8_0_prefill_fp16_fp16_out = gguf_q8_0_gemv_fp16_fp16_out
gguf_q8_0_prefill_bf16_f32_out = gguf_q8_0_gemv_bf16_f32_out
gguf_q8_0_prefill_bf16_fp16_out = gguf_q8_0_gemv_bf16_fp16_out
gguf_q8_0_prefill_bf16_bf16_out = gguf_q8_0_gemv_bf16_bf16_out

gguf_q5_k_gemv_f32_f32_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_f32_f32_out"))
gguf_q5_k_gemv_f32_fp16_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_f32_fp16_out"))
gguf_q5_k_gemv_fp16_f32_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_fp16_f32_out"))
gguf_q5_k_gemv_fp16_fp16_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_fp16_fp16_out"))
gguf_q5_k_gemv_bf16_f32_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_bf16_f32_out"))
gguf_q5_k_gemv_bf16_fp16_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_bf16_fp16_out"))
gguf_q5_k_gemv_bf16_bf16_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_bf16_bf16_out"))
gguf_q5_k_pack8_gemv_bf16_f32_out = _make_pack8_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "pack8_gemv_bf16_f32_out"))
gguf_q5_k_pack8_gemv_bf16_bf16_out = _make_pack8_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "pack8_gemv_bf16_bf16_out"))
gguf_q5_k_pack8_gemv_decode_bf16_f32_out = _make_pack8_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "pack8_gemv_decode_bf16_f32_out")
)
gguf_q5_k_pack8_gemv_decode_bf16_bf16_out = _make_pack8_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "pack8_gemv_decode_bf16_bf16_out")
)
gguf_q5_k_pair_pack8_gemv_decode_bf16_bf16_out = _make_dual_pack8_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "pair_pack8_gemv_decode_bf16_bf16_out")
)
gguf_q5_k_pair_pack8_gemv_decode_bf16_f32_out = _make_unequal_dual_pack8_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "pair_pack8_gemv_decode_bf16_f32_out")
)
gguf_q5_k_wave32x2_gemv_decode_bf16_bf16_out = _make_wave32x2_wrapper(
    _symbol("gguf_q5_k", "wave32x2_gemv_decode_bf16_bf16_out")
)
gguf_q5_k_wave32x2_gemv_decode_bf16_f32_out = _make_wave32x2_wrapper(
    _symbol("gguf_q5_k", "wave32x2_gemv_decode_bf16_f32_out")
)
gguf_q5_k_pair_wave32x2_gemv_decode_bf16_f32_out = _make_unequal_wave32x2_wrapper(
    _symbol("gguf_q5_k", "pair_wave32x2_gemv_decode_bf16_f32_out")
)
gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out = _make_wave32x2_wrapper(
    _symbol("gguf_q5_k", "wave32x2_fixed_meta_gemv_decode_bf16_bf16_out")
)
gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_f32_out = _make_wave32x2_wrapper(
    _symbol("gguf_q5_k", "wave32x2_fixed_meta_gemv_decode_bf16_f32_out")
)
gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out = (
    _make_unequal_wave32x2_wrapper(
        _symbol("gguf_q5_k", "pair_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out")
    )
)
gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_unequal_wave32x2_wrapper(
        _symbol("gguf_q5_k", "pair_wave32x2_fixed_meta_gemv_decode_bf16_f32_out")
    )
)
gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out = (
    _make_wave32x2_wrapper(
        _symbol(
            "gguf_q5_k",
            "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        require_non_null=True,
    )
)
gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_wave32x2_wrapper(
        _symbol(
            "gguf_q5_k",
            "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
        ),
        require_non_null=True,
    )
)
gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out = (
    _make_unequal_wave32x2_wrapper(
        _symbol(
            "gguf_q5_k",
            "pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        require_non_null=True,
    )
)
gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_unequal_wave32x2_wrapper(
        _symbol(
            "gguf_q5_k",
            "pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
        ),
        require_non_null=True,
    )
)
gguf_q5_k_selected_gemv_bf16_bf16_out = _make_selected_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "selected_gemv_bf16_bf16_out"))
gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out = _make_selected_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_k2048_dpp_decode_bf16_bf16_out"),
)
DOWN_K512_DECODE_BLOCK_VARIANT = "selected_k512_block_t32_decode_bf16_bf16_out"
gguf_q5_k_selected_k512_block_t32_decode_bf16_bf16_out = _make_selected_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", DOWN_K512_DECODE_BLOCK_VARIANT),
)
gguf_q6_k_selected_k512_block_t32_decode_bf16_bf16_out = _make_selected_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", DOWN_K512_DECODE_BLOCK_VARIANT),
)
Q5_GATE_DECODE_BLOCK_VARIANT = "selected_k2048_block_t32_decode_bf16_bf16_out"
gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out = _make_selected_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", Q5_GATE_DECODE_BLOCK_VARIANT),
)
gguf_q5_k_selected_silu_gemv_bf16_bf16_out = _make_selected_silu_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_silu_gemv_bf16_bf16_out")
)
gguf_q5_k_selected_pack8_gemv_bf16_bf16_out = _make_selected_pack8_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "selected_pack8_gemv_bf16_bf16_out"))
gguf_q5_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out = _make_selected_pack8_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "selected_pack8_gemv_q8_1_dp4a_bf16_bf16_out")
)
gguf_q5_k_prefill_f32_f32_out = gguf_q5_k_gemv_f32_f32_out
gguf_q5_k_prefill_f32_fp16_out = gguf_q5_k_gemv_f32_fp16_out
gguf_q5_k_prefill_fp16_f32_out = gguf_q5_k_gemv_fp16_f32_out
gguf_q5_k_prefill_fp16_fp16_out = gguf_q5_k_gemv_fp16_fp16_out
gguf_q5_k_prefill_bf16_f32_out = gguf_q5_k_gemv_bf16_f32_out
gguf_q5_k_prefill_bf16_fp16_out = gguf_q5_k_gemv_bf16_fp16_out
gguf_q5_k_prefill_bf16_bf16_out = gguf_q5_k_gemv_bf16_bf16_out

gguf_q6_k_gemv_f32_f32_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_f32_f32_out"))
gguf_q6_k_gemv_f32_fp16_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_f32_fp16_out"))
gguf_q6_k_gemv_fp16_f32_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_fp16_f32_out"))
gguf_q6_k_gemv_fp16_fp16_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_fp16_fp16_out"))
gguf_q6_k_gemv_bf16_f32_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_bf16_f32_out"))
gguf_q6_k_gemv_bf16_fp16_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_bf16_fp16_out"))
gguf_q6_k_gemv_bf16_bf16_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_bf16_bf16_out"))
gguf_q6_k_vocab_pack8_gemv_f32_f32_out = _make_pack8_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "pack8_gemv_f32_f32_out")
)
Q6_VOCAB_VERIFY_VARIANT = "vocab_verify_pair_dpp_f32_f32_out"
gguf_q6_k_vocab_verify_pair_dpp_f32_f32_out = _make_pack8_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", Q6_VOCAB_VERIFY_VARIANT)
)
Q6_VOCAB_FIXED_DECODE_VARIANT = "vocab_pack8_k2048_pair_dpp_f32_f32_out"
gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out = _make_pack8_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", Q6_VOCAB_FIXED_DECODE_VARIANT)
)
gguf_q6_k_pack8_gemv_bf16_f32_out = _make_pack8_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "pack8_gemv_bf16_f32_out"))
gguf_q6_k_pack8_gemv_bf16_bf16_out = _make_pack8_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "pack8_gemv_bf16_bf16_out"))
gguf_q6_k_pair_pack8_gemv_decode_bf16_f32_out = _make_unequal_dual_pack8_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "pair_pack8_gemv_decode_bf16_f32_out")
)
gguf_q6_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out = _make_wave32x2_wrapper(
    _symbol("gguf_q6_k", "wave32x2_fixed_meta_gemv_decode_bf16_bf16_out")
)
_MIXED_ATTENTION_SYMBOL = (
    "hipengine_gguf_q5_q6_mixed_attention_pack8_gemv_decode_bf16_f32_out"
)
gguf_q5_q6_attention_q5_qg_mixed_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(_MIXED_ATTENTION_SYMBOL, (0, 3))
)
gguf_q5_q6_attention_q5_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q5_q6_mixed_q6_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out",
        (0, 3),
    )
)
gguf_q5_q6_attention_q5_qg_mixed_local32_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q5_q6_mixed_local32_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out",
        (0, 3),
    )
)
gguf_q5_q6_attention_q5_qg_mixed_local32_q5_swar_pair_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_gemv_decode_bf16_f32_out",
        (0, 3),
        require_non_null=True,
    )
)
gguf_q5_q6_attention_q5_qg_mixed_pair_reuse_local32_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out",
        (0, 3),
        require_non_null=True,
        require_primary_total_at_least_secondary=True,
    )
)
gguf_q6_q8_attention_q6_qg_mixed_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q6_q8_mixed_attention_pack8_gemv_decode_bf16_f32_out",
        (0, 3),
    )
)
gguf_q6_q8_attention_q6_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out = (
    _make_mixed_attention_wrapper(
        "hipengine_gguf_q6_q8_mixed_q6_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out",
        (0, 3),
    )
)
gguf_q6_k_selected_gemv_bf16_bf16_out = _make_selected_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "selected_gemv_bf16_bf16_out"))
gguf_q6_k_selected_silu_gemv_bf16_bf16_out = _make_selected_silu_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_silu_gemv_bf16_bf16_out")
)
gguf_q6_k_selected_pack8_gemv_bf16_bf16_out = _make_selected_pack8_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "selected_pack8_gemv_bf16_bf16_out"))
gguf_q6_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out = _make_selected_pack8_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "selected_pack8_gemv_q8_1_dp4a_bf16_bf16_out")
)
gguf_q6_k_prefill_f32_f32_out = gguf_q6_k_gemv_f32_f32_out
gguf_q6_k_prefill_f32_fp16_out = gguf_q6_k_gemv_f32_fp16_out
gguf_q6_k_prefill_fp16_f32_out = gguf_q6_k_gemv_fp16_f32_out
gguf_q6_k_prefill_fp16_fp16_out = gguf_q6_k_gemv_fp16_fp16_out
gguf_q6_k_prefill_bf16_f32_out = gguf_q6_k_gemv_bf16_f32_out
gguf_q6_k_prefill_bf16_fp16_out = gguf_q6_k_gemv_bf16_fp16_out
gguf_q6_k_prefill_bf16_bf16_out = gguf_q6_k_gemv_bf16_bf16_out

# Small-B weight-amortized row-tile variants (rows in [2, 8]); same launch ABI.
gguf_q8_0_gemv_rowtile_bf16_bf16_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowtile_bf16_bf16_out"))
gguf_q8_0_gemv_rowtile_bf16_f32_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowtile_bf16_f32_out"))
gguf_q8_0_gemv_rowtile_f32_f32_out = _make_wrapper("gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowtile_f32_f32_out"))
gguf_q5_k_gemv_rowtile_bf16_bf16_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowtile_bf16_bf16_out"))
gguf_q5_k_gemv_rowtile_bf16_f32_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowtile_bf16_f32_out"))
gguf_q5_k_gemv_rowtile_f32_f32_out = _make_wrapper("gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowtile_f32_f32_out"))
gguf_q6_k_gemv_rowtile_bf16_bf16_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowtile_bf16_bf16_out"))
gguf_q6_k_gemv_rowtile_bf16_f32_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowtile_bf16_f32_out"))
gguf_q6_k_gemv_rowtile_f32_f32_out = _make_wrapper("gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowtile_f32_f32_out"))

# WPF-1 fixed-grid-Y weight-amortized variants for arbitrary prefill rows.
gguf_q8_0_gemv_rowbatch4_f32_f32_out = _make_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowbatch4_f32_f32_out")
)
gguf_q8_0_gemv_rowbatch8_f32_f32_out = _make_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowbatch8_f32_f32_out")
)
gguf_q8_0_gemv_rowbatch16_f32_f32_out = _make_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowbatch16_f32_f32_out")
)
gguf_q8_0_gemv_rowbatch32_f32_f32_out = _make_wrapper(
    "gguf_q8_0", _symbol("gguf_q8_0", "gemv_rowbatch32_f32_f32_out")
)
gguf_q8_0_gemv_coltile4_rowbatch8_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile4_rowbatch8_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch4_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch4_wave_scale_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch8_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch8_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out"),
)
gguf_q8_0_gemv_coltile8_rowbatch4_pipelined_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile8_rowbatch4_pipelined_f32_f32_out"),
)
gguf_q8_0_gemv_coltile4_rowbatch8_pipelined_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile4_rowbatch8_pipelined_f32_f32_out"),
)
gguf_q8_0_gemv_coltile16_rowbatch2_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile16_rowbatch2_f32_f32_out"),
)
gguf_q8_0_gemv_coltile16_rowbatch4_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile16_rowbatch4_f32_f32_out"),
)
gguf_q8_0_gemv_coltile32_rowbatch1_f32_f32_out = _make_wrapper(
    "gguf_q8_0",
    _symbol("gguf_q8_0", "gemv_coltile32_rowbatch1_f32_f32_out"),
)
gguf_q5_k_wmma128_bf16_bf16_out = _make_wrapper(
    "gguf_q5_k", "hipengine_gguf_q5_k_wmma128_bf16_bf16_out"
)
gguf_q5_k_gemv_rowbatch8_bf16_bf16_out = _make_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowbatch8_bf16_bf16_out")
)
gguf_q5_k_gemv_rowbatch8_bf16_f32_out = _make_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowbatch8_bf16_f32_out")
)
gguf_q5_k_gemv_rowbatch32_bf16_bf16_out = _make_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowbatch32_bf16_bf16_out")
)
gguf_q5_k_gemv_rowbatch32_bf16_f32_out = _make_wrapper(
    "gguf_q5_k", _symbol("gguf_q5_k", "gemv_rowbatch32_bf16_f32_out")
)
gguf_q6_k_gemv_rowbatch8_bf16_bf16_out = _make_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowbatch8_bf16_bf16_out")
)
gguf_q6_k_gemv_rowbatch8_bf16_f32_out = _make_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowbatch8_bf16_f32_out")
)
gguf_q6_k_gemv_rowbatch32_bf16_bf16_out = _make_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowbatch32_bf16_bf16_out")
)
gguf_q6_k_gemv_rowbatch32_bf16_f32_out = _make_wrapper(
    "gguf_q6_k", _symbol("gguf_q6_k", "gemv_rowbatch32_bf16_f32_out")
)

# WPF-1T constant-32-accumulator Q5/Q6 output-column candidates.
gguf_q5_k_gemv_coltile2_rowbatch16_bf16_bf16_out = _make_wrapper(
    "gguf_q5_k",
    _symbol("gguf_q5_k", "gemv_coltile2_rowbatch16_bf16_bf16_out"),
)
gguf_q5_k_gemv_coltile2_rowbatch16_bf16_f32_out = _make_wrapper(
    "gguf_q5_k",
    _symbol("gguf_q5_k", "gemv_coltile2_rowbatch16_bf16_f32_out"),
)
gguf_q5_k_gemv_coltile4_rowbatch8_bf16_bf16_out = _make_wrapper(
    "gguf_q5_k",
    _symbol("gguf_q5_k", "gemv_coltile4_rowbatch8_bf16_bf16_out"),
)
gguf_q5_k_gemv_coltile4_rowbatch8_bf16_f32_out = _make_wrapper(
    "gguf_q5_k",
    _symbol("gguf_q5_k", "gemv_coltile4_rowbatch8_bf16_f32_out"),
)
gguf_q6_k_gemv_coltile2_rowbatch16_bf16_bf16_out = _make_wrapper(
    "gguf_q6_k",
    _symbol("gguf_q6_k", "gemv_coltile2_rowbatch16_bf16_bf16_out"),
)
gguf_q6_k_gemv_coltile2_rowbatch16_bf16_f32_out = _make_wrapper(
    "gguf_q6_k",
    _symbol("gguf_q6_k", "gemv_coltile2_rowbatch16_bf16_f32_out"),
)
gguf_q6_k_gemv_coltile4_rowbatch8_bf16_bf16_out = _make_wrapper(
    "gguf_q6_k",
    _symbol("gguf_q6_k", "gemv_coltile4_rowbatch8_bf16_bf16_out"),
)
gguf_q6_k_gemv_coltile4_rowbatch8_bf16_f32_out = _make_wrapper(
    "gguf_q6_k",
    _symbol("gguf_q6_k", "gemv_coltile4_rowbatch8_bf16_f32_out"),
)


def gguf_q6_k_gemv_dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _launch_h7c_raw_q6(
        "bf16",
        _symbol(
            "gguf_q6_k",
            "gemv_dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out",
        ),
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q6_k_gemv_dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _launch_h7c_raw_q6(
        "f32",
        _symbol(
            "gguf_q6_k",
            "gemv_dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out",
        ),
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile4_rowbatch8_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _launch_h7i_raw_q6_full_group(
        "bf16",
        _symbol(
            "gguf_q6_k",
            "gemv_dpp_wave_reduction_full_group_compute_"
            "coltile4_rowbatch8_bf16_bf16_out",
        ),
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile2_rowbatch16_bf16_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _launch_h7i_raw_q6_full_group(
        "f32",
        _symbol(
            "gguf_q6_k",
            "gemv_dpp_wave_reduction_full_group_compute_"
            "coltile2_rowbatch16_bf16_f32_out",
        ),
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def register_gguf_k_gemv_kernels(*, replace: bool = True) -> None:
    for quant in ("gguf_q8_0", "gguf_q5_k", "gguf_q6_k"):
        for variant, fn in _WRAPPERS[quant].items():
            register(KernelKey("hip_gfx1100", "linear", quant, variant), fn, replace=replace)
    for quant in ("gguf_q8_0", "gguf_q5_k"):
        register(KernelKey("hip_gfx1100", "moe_linear", quant, "selected_f32_f32_out"),
                 _make_selected_raw_f32(quant), replace=replace)
        register(KernelKey("hip_gfx1100", "moe_linear", quant, "selected_tile4_f32_f32_out"),
                 _make_selected_tile4_raw_f32(quant), replace=replace)
        register(KernelKey("hip_gfx1100", "moe_linear", quant, "selected_tile4_shared_input_f32_f32_out"),
                 _make_selected_tile4_raw_f32(quant, shared_input=True), replace=replace)
    # The grouped row4 GEMV is also reachable through the MoE expert route,
    # which resolves `moe_linear`. A dynamic quant can carry Q5_K experts in
    # one layer while the rest of the model is Q4_K.
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q5_k",
            "selected_grouped_row4_gemv_bf16_bf16_out",
        ),
        gguf_q5_k_selected_grouped_row4_gemv_bf16_bf16_out,
        replace=replace,
    )
    register(KernelKey("hip_gfx1100", "linear+gr_gated_mean", "gguf_q8_0",
                       "coltile2_branch4_rowbatch4_wave_scale_f32_exact"),
             gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32,
             replace=replace)
    register(KernelKey("hip_gfx1100", "linear+gr_gated_mean", "gguf_q8_0",
                       "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"),
             gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_f32,
             replace=replace)
    register(KernelKey("hip_gfx1100", "linear+gr_gated_mean", "gguf_q8_0",
                       "coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32_exact"),
             gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32,
             replace=replace)
    register(KernelKey("hip_gfx1100", "linear+gr_gated_mean", "gguf_q8_0",
                       "coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32_exact"),
             gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32,
             replace=replace)
    # ROW_BATCH 8/16 are deliberately NOT registered. They are bit-exact and measured
    # slower at every shape (0.833-0.844x / 0.430-0.437x, occupancy-bound: 130 and 256
    # VGPR against the parent's 72), so they are a rejected lever, not a selectable
    # variant, and a registry key would make a dead path reachable from dispatch. They
    # stay exported because the screen names them and a wider-register-file machine
    # class may want to re-measure them. Retention decision:
    # worklog/entries/20261031T200910.873594Z-cleanup-refactor-r0034-gr-row-reuse-retention-2cec4e.md
    register(
        KernelKey(
            "hip_gfx1100",
            "linear+gr_gated_mean",
            "gguf_q8_0",
            "coltile2_branch4_rowbatch4_f32_exact",
        ),
        gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear+gr_gated_mean",
            "gguf_q8_0",
            "coltile8_rowbatch4_f32_f32_out",
        ),
        gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "pack8_gemv_decode_bf16_bf16_out",
        ),
        gguf_q5_k_pair_pack8_gemv_decode_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "pack8_gemv_decode_bf16_f32_out",
        ),
        gguf_q5_k_pair_pack8_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q6_k",
            "pack8_gemv_decode_bf16_f32_out",
        ),
        gguf_q6_k_pair_pack8_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "wave32x2_gemv_decode_bf16_f32_out",
        ),
        gguf_q5_k_pair_wave32x2_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "wave32x2_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "wave32x2_fixed_meta_gemv_decode_bf16_f32_out",
        ),
        gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair",
            "gguf_q5_k",
            "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q5_QG_QUANT,
            _MIXED_ATTENTION_VARIANT,
        ),
        gguf_q5_q6_attention_q5_qg_mixed_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q5_QG_QUANT,
            _MIXED_ATTENTION_Q6_FIXED_META_VARIANT,
        ),
        gguf_q5_q6_attention_q5_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q5_QG_QUANT,
            _MIXED_ATTENTION_LOCAL32_FIXED_META_VARIANT,
        ),
        gguf_q5_q6_attention_q5_qg_mixed_local32_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q5_QG_QUANT,
            _MIXED_ATTENTION_PAIR_REUSE_LOCAL32_FIXED_META_VARIANT,
        ),
        gguf_q5_q6_attention_q5_qg_mixed_pair_reuse_local32_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q5_QG_QUANT,
            _MIXED_ATTENTION_LOCAL32_Q5_SWAR_PAIR_FIXED_META_VARIANT,
        ),
        gguf_q5_q6_attention_q5_qg_mixed_local32_q5_swar_pair_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q6_QG_Q8_KV_QUANT,
            _MIXED_ATTENTION_VARIANT,
        ),
        gguf_q6_q8_attention_q6_qg_mixed_gemv_decode_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "attention_projection_quad",
            _MIXED_ATTENTION_Q6_QG_Q8_KV_QUANT,
            _MIXED_ATTENTION_Q6_FIXED_META_VARIANT,
        ),
        gguf_q6_q8_attention_q6_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out,
        replace=replace,
    )


def _launch(
    quant: str,
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_pack8: bool = False,
) -> None:
    _validate(quant, rows, in_features, out_features, threads, require_pack8=require_pack8)
    launch_census.record_launch(quant, symbol, rows, in_features, out_features)
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, symbol, [_VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _VOID])
    err = fn(x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features, threads,
              capture_stream() if not stream else stream)
    _check_launch(runtime, err)


def _launch_dual(
    quant: str,
    symbol: str,
    x_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_pack8: bool = False,
) -> None:
    _validate(quant, rows, in_features, out_features, threads, require_pack8=require_pack8)
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, symbol, [_VOID, _VOID, _VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _VOID])
    err = fn(
        x_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features,
        threads,
        _ambient(stream),
    )
    _check_launch(runtime, err)


def _launch_unequal_dual(
    quant: str,
    symbol: str,
    x_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_pack8: bool = False,
) -> None:
    _validate(
        quant,
        rows,
        in_features,
        out_features,
        threads,
        require_pack8=require_pack8,
    )
    _validate(
        quant,
        rows,
        in_features,
        out_features_b,
        threads,
        require_pack8=require_pack8,
    )
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library,
        symbol,
        [_VOID, _VOID, _VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _I64, _VOID],
    )
    err = fn(
        x_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features,
        out_features_b,
        threads,
        _ambient(stream),
    )
    _check_launch(runtime, err)


def _launch_wave32x2(
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 32,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_non_null: bool = False,
) -> None:
    if require_non_null and not all((x_ptr, qweight_ptr, out_ptr)):
        raise ValueError("GGUF Q5_K SWAR pair pointers must be non-zero")
    _validate_wave32x2(rows, in_features, out_features, threads)
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, symbol, [_VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _VOID])
    err = fn(x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features, threads,
              capture_stream() if not stream else stream)
    _check_launch(runtime, err)


def _launch_unequal_wave32x2(
    symbol: str,
    x_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int,
    *,
    threads: int = 32,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_non_null: bool = False,
) -> None:
    if require_non_null and not all(
        (x_ptr, qweight_a_ptr, qweight_b_ptr, out_a_ptr, out_b_ptr)
    ):
        raise ValueError("GGUF Q5_K SWAR pair pointers must be non-zero")
    _validate_wave32x2(rows, in_features, out_features, threads)
    _validate_wave32x2(rows, in_features, out_features_b, threads)
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library,
        symbol,
        [_VOID, _VOID, _VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _I64, _VOID],
    )
    err = fn(
        x_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features,
        out_features_b,
        threads,
        _ambient(stream),
    )
    _check_launch(runtime, err)


def _launch_mixed_attention(
    symbol: str,
    x_ptr: int,
    qweight_q_ptr: int,
    qweight_k_ptr: int,
    qweight_v_ptr: int,
    qweight_gate_ptr: int,
    out_q_ptr: int,
    out_k_ptr: int,
    out_v_ptr: int,
    out_gate_ptr: int,
    rows: int,
    in_features: int,
    q_features: int,
    k_features: int,
    v_features: int,
    gate_features: int,
    *,
    primary_roles: tuple[int, int],
    require_non_null: bool = False,
    require_primary_total_at_least_secondary: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    pointers = (
        x_ptr,
        qweight_q_ptr,
        qweight_k_ptr,
        qweight_v_ptr,
        qweight_gate_ptr,
        out_q_ptr,
        out_k_ptr,
        out_v_ptr,
        out_gate_ptr,
    )
    if require_non_null and any(not pointer for pointer in pointers):
        raise ValueError("mixed GGUF K attention pointers must be non-zero")
    if rows != 1:
        raise ValueError("rows must be exactly 1 for mixed GGUF K attention decode")
    if in_features <= 0 or in_features % _QTYPE_BLOCK_SIZE["gguf_q5_k"] != 0:
        raise ValueError("in_features must be positive and divisible by GGUF K block size 256")
    features = (q_features, k_features, v_features, gate_features)
    if any(value <= 0 or value % 8 != 0 for value in features):
        raise ValueError("all mixed GGUF K attention output features must be positive and divisible by 8")
    qweights = (qweight_q_ptr, qweight_k_ptr, qweight_v_ptr, qweight_gate_ptr)
    outputs = (out_q_ptr, out_k_ptr, out_v_ptr, out_gate_ptr)
    secondary_roles = tuple(index for index in range(4) if index not in primary_roles)
    if require_primary_total_at_least_secondary and sum(
        features[index] for index in primary_roles
    ) < sum(features[index] for index in secondary_roles):
        raise ValueError("Q5 total output features must be at least Q6 total output features")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library,
        symbol,
        [_VOID] * 9 + [_I64] * 6 + [_VOID],
    )
    err = fn(
        x_ptr,
        *(qweights[index] for index in (*primary_roles, *secondary_roles)),
        *(outputs[index] for index in (*primary_roles, *secondary_roles)),
        rows,
        in_features,
        *(features[index] for index in (*primary_roles, *secondary_roles)),
        _ambient(stream),
    )
    _check_launch(runtime, err)


def _launch_selected(
    quant: str,
    symbol: str,
    x_ptr: int,
    selected_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    require_pack8: bool = False,
) -> None:
    if x_rows <= 0:
        raise ValueError("x_rows must be positive")
    if rows <= 0 or rows % x_rows != 0:
        raise ValueError("rows must be positive and divisible by x_rows")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    _validate(quant, rows, in_features, out_features, threads, require_pack8=require_pack8)
    launch_census.record_launch(
        quant, symbol, rows, in_features, out_features, num_experts
    )
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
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
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(selected_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(x_rows),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(capture_stream() if not stream else stream),
    )
    _check_launch(runtime, err)


def _launch_selected_silu(
    quant: str,
    symbol: str,
    gate_ptr: int,
    up_ptr: int,
    selected_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if x_rows <= 0:
        raise ValueError("x_rows must be positive")
    if rows <= 0 or rows % x_rows != 0:
        raise ValueError("rows must be positive and divisible by x_rows")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    _validate(quant, rows, in_features, out_features, threads)
    launch_census.record_launch(
        quant, symbol, rows, in_features, out_features, num_experts
    )
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library,
        symbol,
        [_VOID, _VOID, _VOID, _VOID, _VOID, _I64, _I64, _I64, _I64, _I64, _I64, _VOID],
    )
    err = fn(
        gate_ptr,
        up_ptr,
        selected_ptr,
        qweight_ptr,
        out_ptr,
        x_rows,
        rows,
        num_experts,
        in_features,
        out_features,
        threads,
        _ambient(stream),
    )
    _check_launch(runtime, err)


def _validate(
    quant: str,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
    *,
    require_pack8: bool = False,
) -> None:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0:
        raise ValueError("in_features must be positive")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    block_size = _QTYPE_BLOCK_SIZE[quant]
    if in_features % block_size != 0:
        raise ValueError(f"in_features must be divisible by GGUF {quant} block size {block_size}")
    if require_pack8 and out_features % 8 != 0:
        raise ValueError("out_features must be divisible by 8 for GGUF K pack8")
    if threads not in _ALLOWED_THREADS:
        allowed = ", ".join(str(value) for value in sorted(_ALLOWED_THREADS))
        raise ValueError(f"threads must be one of {allowed}")


def _validate_wave32x2(
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
) -> None:
    if rows != 1:
        raise ValueError("rows must be exactly 1 for GGUF Q5_K wave32x2 decode")
    if in_features <= 0 or in_features % _QTYPE_BLOCK_SIZE["gguf_q5_k"] != 0:
        raise ValueError("in_features must be positive and divisible by GGUF Q5_K block size 256")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    if out_features % 2 != 0:
        raise ValueError("out_features must be divisible by 2 for GGUF Q5_K wave32x2")
    if threads != 32:
        raise ValueError("threads must be 32 for GGUF Q5_K wave32x2")


def _check_launch(runtime: HipRuntime, err: int) -> None:
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


_F32 = ctypes.c_float


def qwen4_exp_gr_down_pack8_decode(
    normalized_ptr: int,
    down_q8_ptr: int,
    inject_weight_ptr: int,
    low_rank_ptr: int,
    inject_ptr: int,
    rows: int,
    width: int,
    low_rank: int,
    silu_scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode-shaped hyper-connection down projection with its epilogues.

    From the FP32 normalized plane ``[rows, width]``: the raw Q8_0 down
    projection with ``silu(x * silu_scale)`` applied, and the inject logits
    ``[rows, 4]`` (zeros when ``inject_weight_ptr`` is 0). Bit-identical to
    the 256-thread pack8 GEMV, the scaled SiLU and the scalar FP32 GEMV run
    one after another.
    """

    if rows <= 0 or width <= 0 or width % 32:
        raise ValueError("decode read needs positive rows and width % 32 == 0")
    if low_rank <= 0 or low_rank % 8:
        raise ValueError("decode read needs low_rank % 8 == 0")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_gr_down_pack8_decode",
        [_VOID] * 5 + [_I64] * 3 + [_F32, _VOID],
    )
    _check_launch(runtime, fn(
        normalized_ptr, down_q8_ptr, inject_weight_ptr or None, low_rank_ptr,
        inject_ptr, rows, width, low_rank, float(silu_scale), _ambient(stream),
    ))


GDN_VERIFY_INPUTS_VARIANT = "gdn_verify_inputs_k2048_qkv8192_gate4096_f32"


def qwen4_exp_gdn_verify_inputs(
    x_ptr: int, qkv_ptr: int, gate_ptr: int, qkv_out: int, gate_out: int,
    alpha_ptr: int, beta_ptr: int, alpha_out: int, beta_out: int, rows: int,
    *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project K=2048 into raw Q8 QKV/gate and two 32-head F32 coefficients."""
    if not 1 <= rows <= 4:
        raise ValueError("GDN input projections require 1..4 rows")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, "hipengine_qwen4_exp_gdn_verify_inputs",
                    [_VOID] * 9 + [_I64, _VOID])
    _check_launch(runtime, fn(x_ptr, qkv_ptr, gate_ptr, qkv_out, gate_out,
                              alpha_ptr, beta_ptr, alpha_out, beta_out, rows, stream))


GDN_VERIFY_INPUTS_CONV_VARIANT = (
    "gdn_verify_inputs_conv_k2048_qkv8192_gate4096_f32"
)


def qwen4_exp_gdn_verify_inputs_conv(
    x_ptr: int, qkv_ptr: int, gate_ptr: int, gate_out: int,
    alpha_ptr: int, beta_ptr: int, alpha_out: int, beta_out: int,
    conv_state_ptr: int, conv_weight_ptr: int, conv_out: int,
    state_rows_ptr: int, rows: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Project GDN inputs and run the exact K4 verify conv in one launch."""
    if not 2 <= rows <= 4:
        raise ValueError("fused GDN verify inputs require 2..4 rows")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_gdn_verify_inputs_conv",
        [_VOID] * 12 + [_I64, _VOID],
    )
    _check_launch(runtime, fn(
        x_ptr, qkv_ptr, gate_ptr, gate_out, alpha_ptr, beta_ptr, alpha_out,
        beta_out, conv_state_ptr, conv_weight_ptr, conv_out, state_rows_ptr,
        rows, stream,
    ))


SHARED_DOWN_COMBINE_VARIANT = "shared_down_combine_k512_n2048_f32_bf16"


def qwen4_exp_shared_down_combine(
    x_ptr: int, weight_ptr: int, routed_values_ptr: int,
    routing_weights_ptr: int, sorted_lanes_ptr: int, gate_logits_ptr: int,
    output_ptr: int, rows: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Project shared-expert down and combine routed/shared outputs."""
    if not 2 <= rows <= 4:
        raise ValueError("fused shared down combine requires 2..4 rows")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_shared_down_combine",
        [_VOID] * 7 + [_I64, _VOID],
    )
    _check_launch(runtime, fn(
        x_ptr, weight_ptr, routed_values_ptr, routing_weights_ptr,
        sorted_lanes_ptr, gate_logits_ptr, output_ptr, rows, stream,
    ))


SHARED_VERIFY_GATE_VARIANT = "shared_verify_gate_k2048_n512_f32"


def qwen4_exp_shared_verify_gate(
    x_ptr: int, gate_ptr: int, up_ptr: int, output_ptr: int, rows: int,
    *, scalar_ptr: int = 0, logits_ptr: int = 0, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Apply Q8_0 SiLU(gate) * up and optionally project a dense F32 gate vector."""
    if bool(scalar_ptr) != bool(logits_ptr):
        raise ValueError('shared scalar weight and logits must be supplied together')
    if not 1 <= rows <= 4:
        raise ValueError("shared gate requires 1..4 rows")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, "hipengine_qwen4_exp_shared_verify_gate",
                    [_VOID] * 6 + [_I64, _VOID])
    _check_launch(runtime, fn(x_ptr, gate_ptr, up_ptr, output_ptr, scalar_ptr,
                              logits_ptr, rows, stream))


GR_DOWN_K256_COL2_DPP_VARIANT = "gr_down_k256_col2_dpp_decode"
GR_UP_K256_DPP_VARIANT = "gr_up_mean_k256_dpp_decode"
GR_DECODE_FUSED_VARIANT = "gr_decode_fused_write_norm_down_up"
GR_DOWN_WMMA_SMALL_M_VARIANT = "gr_down_inject_wmma_small_m"
GR_UP_WMMA_SMALL_M_VARIANT = "gr_up_mean_wmma_small_m"


def qwen4_exp_gr_decode_fused(
    residual_ptr: int, block_ptr: int, logits_ptr: int, next_ptr: int,
    norm_weight_ptr: int, normalized_ptr: int, eps: float,
    down_q8_ptr: int, inject_weight_ptr: int, low_rank_ptr: int,
    inject_ptr: int, up_q8_ptr: int, mixed_ptr: int, barrier_ptr: int,
    rows: int, block_bf16: bool, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Fuse GR write+norm, rank-256 down+inject and up+gated-mean."""
    if not 1 <= rows <= 4:
        raise ValueError("fused GR decode requires 1..4 rows")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_gr_decode_fused",
        [_VOID] * 6 + [_F32] + [_VOID] * 7 + [_I64, _I64, _VOID],
    )
    _check_launch(runtime, fn(
        residual_ptr, block_ptr, logits_ptr, next_ptr, norm_weight_ptr,
        normalized_ptr, float(eps), down_q8_ptr, inject_weight_ptr or None,
        low_rank_ptr, inject_ptr, up_q8_ptr, mixed_ptr, barrier_ptr,
        rows, int(bool(block_bf16)), stream,
    ))


def qwen4_exp_gr_down_k256_col2_dpp_decode(
    normalized_ptr: int, down_q8_ptr: int, inject_weight_ptr: int,
    low_rank_ptr: int, inject_ptr: int, rows: int, width: int, low_rank: int,
    silu_scale: float, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Exact rank-256 GR down and inject, with two output columns per block."""
    if not 1 <= rows <= 65535 or (width, low_rank, silu_scale) != (8192, 256, 0.25):
        raise ValueError("tiled GR down requires 1..65535 rows, width 8192, rank 256 and scale 0.25")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, "hipengine_qwen4_exp_gr_down_k256_col2_dpp_decode",
                    [_VOID] * 5 + [_I64] * 3 + [_F32, _VOID])
    _check_launch(runtime, fn(
        normalized_ptr, down_q8_ptr, inject_weight_ptr or None, low_rank_ptr,
        inject_ptr, rows, width, low_rank, float(silu_scale), stream,
    ))


def qwen4_exp_gr_up_mean_k256_dpp_decode(
    low_rank_ptr: int, up_q8_ptr: int, normalized_ptr: int, mixed_ptr: int,
    rows: int, branches: int, hidden: int, low_rank: int, *, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Exact rank-256 GR up with an ordered wave reduction."""
    if not 1 <= rows <= 65535 or (branches, hidden, low_rank) != (4, 2048, 256):
        raise ValueError("tiled GR up requires 1..65535 rows, four branches, hidden 2048 and rank 256")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(library, "hipengine_qwen4_exp_gr_up_mean_k256_dpp_decode",
                    [_VOID] * 4 + [_I64] * 4 + [_VOID])
    _check_launch(runtime, fn(
        low_rank_ptr, up_q8_ptr, normalized_ptr, mixed_ptr, rows, branches,
        hidden, low_rank, stream,
    ))


def qwen4_exp_gr_down_inject_wmma_small_m(
    normalized_ptr: int, down_q8_ptr: int, inject_weight_ptr: int,
    low_rank_ptr: int, inject_ptr: int, partial_ptr: int, rows: int,
    width: int, low_rank: int, split_k: int, silu_scale: float, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Small-M GR down+inject: WMMA split-K down plus shared FP32 inject GEMV."""
    if not 2 <= rows <= 8 or width <= 0 or width % 32 or low_rank <= 0 or low_rank % 16:
        raise ValueError("small-M GR down WMMA requires rows 2..8, width % 32, low_rank % 16")
    if not 1 <= split_k <= 32 or split_k > width // 32:
        raise ValueError("small-M GR down WMMA split_k is outside the K block range")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_gr_down_wmma_small_m",
        [_VOID] * 4 + [_I64] * 4 + [_F32, _VOID],
    )
    launch_census.record_launch("gguf_q8_0", "gr_down_wmma_small_m",
                                rows, width, low_rank)
    _check_launch(runtime, fn(
        normalized_ptr, down_q8_ptr, low_rank_ptr, partial_ptr, rows, width,
        low_rank, split_k, float(silu_scale), _ambient(stream),
    ))
    if inject_weight_ptr:
        from hipengine.kernels.hip_gfx1100.linear.dense_gemv import dense_gemv_out_f32

        dense_gemv_out_f32(
            normalized_ptr, inject_weight_ptr, inject_ptr, rows, width, 4,
            threads=256, stream=stream, runtime=runtime,
        )
    elif stream:
        runtime.memset_async(inject_ptr, 0, rows * 4 * 4, stream)
    else:
        runtime.memset(inject_ptr, 0, rows * 4 * 4)


def qwen4_exp_gr_up_mean_wmma_small_m(
    low_rank_ptr: int, up_q8_ptr: int, normalized_ptr: int, gate_ptr: int,
    mixed_ptr: int, rows: int, branches: int, hidden: int, low_rank: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Small-M GR up+mix: WMMA up projection followed by the exact gated-mean epilogue."""
    if not 2 <= rows <= 8 or branches != 4 or hidden <= 0 or hidden % 16:
        raise ValueError("small-M GR up WMMA requires rows 2..8, four branches, hidden % 16")
    if low_rank <= 0 or low_rank % 32:
        raise ValueError("small-M GR up WMMA requires low_rank % 32 == 0")
    runtime = runtime or get_hip_runtime()
    from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
        qwen4_exp_gated_mean_sigmoid_f32,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_prefill import (
        gguf_q8_0_wmma_prefill_f32_f32_out,
    )

    launch_census.record_launch("gguf_q8_0", "gr_up_wmma_small_m",
                                rows, low_rank, hidden * branches)
    gguf_q8_0_wmma_prefill_f32_f32_out(
        low_rank_ptr, up_q8_ptr, gate_ptr, rows, low_rank, hidden * branches,
        tile_m=16, tile_n=16, stream=stream, runtime=runtime,
    )
    qwen4_exp_gated_mean_sigmoid_f32(
        normalized_ptr, gate_ptr, mixed_ptr, rows, branches, hidden,
        stream=stream, runtime=runtime,
    )


def qwen4_exp_gr_up_mean_pack8_decode(
    low_rank_ptr: int,
    up_q8_ptr: int,
    normalized_ptr: int,
    mixed_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    low_rank: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Decode-shaped hyper-connection up projection with the gated mean.

    ``mixed[rows, hidden] = mean_b(normalized_b * sigmoid(up(low_rank))_b)``
    from the raw Q8_0 up weight. Bit-identical to the 128-thread pack8 GEMV
    followed by the sigmoid gated-mean kernel; the gate logits are not stored.
    """

    if rows <= 0 or branches != 4 or hidden <= 0 or hidden % 2:
        raise ValueError("decode read needs positive rows, even hidden, four branches")
    if low_rank <= 0 or low_rank % 32:
        raise ValueError("decode read needs low_rank % 32 == 0")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_qwen4_exp_gr_up_mean_pack8_decode",
        [_VOID] * 4 + [_I64] * 4 + [_VOID],
    )
    _check_launch(runtime, fn(
        low_rank_ptr, up_q8_ptr, normalized_ptr, mixed_ptr, rows, branches,
        hidden, low_rank, _ambient(stream),
    ))


_Q8_0_BLOCK_BYTES = 34
_INT32_MAX = 2**31 - 1


def q8_0_coltile_checked_int32_admissible(
    rows: int,
    in_features: int,
    out_features: int,
    col_tile: int = 8,
    row_batch: int = 4,
) -> bool:
    """Complete int32 range admission for the checked dense coltile sibling.

    The checked sibling narrows the weight/activation/output offsets of the
    pipelined DPP leaf to int32 and removes per-row validity control for complete
    four-row groups. It is only safe when every product that forms one of those
    offsets, and the grid product, fits signed int32:

    * float activation byte range ``rows * in_features * 4``;
    * float output byte range ``rows * out_features * 4``;
    * raw weight byte range ``out_features * row_bytes`` where
      ``row_bytes = (in_features // 32) * 34`` for Q8_0;
    * the ``rows + row_batch - 1`` grid product.

    All products are bounded division-first, and the packed row byte count is
    only formed after the scalar dimensions are known to fit int32, so a
    block-aligned near-INT64_MAX ``in_features`` cannot overflow. It also
    requires ``in_features`` to be a Q8_0 block multiple and
    ``out_features``/``rows`` to be whole ``col_tile``/``row_batch`` groups. Host
    dimensions stay int64 on the public ABI.
    """
    if rows <= 0 or in_features <= 0 or out_features <= 0:
        return False
    if col_tile <= 0 or row_batch <= 0:
        return False
    if in_features % 32 != 0 or out_features % col_tile != 0 or rows % row_batch != 0:
        return False
    if rows > _INT32_MAX or in_features > _INT32_MAX or out_features > _INT32_MAX:
        return False
    if rows > _INT32_MAX - (row_batch - 1):
        return False
    # Float activation and output byte ranges (element count times 4 bytes).
    # in_features/out_features are already <= INT32_MAX, so the *4 is safe.
    if rows > _INT32_MAX // (in_features * 4):
        return False
    if rows > _INT32_MAX // (out_features * 4):
        return False
    # Packed raw-weight byte range, division-first so the product cannot
    # overflow before it is bounded.
    blocks_per_row = in_features // 32
    if blocks_per_row > _INT32_MAX // _Q8_0_BLOCK_BYTES:
        return False
    row_bytes = blocks_per_row * _Q8_0_BLOCK_BYTES
    if out_features > _INT32_MAX // row_bytes:
        return False
    return True


# The dense Q8_0 geometries the checked full-row sibling was qualified on by the
# natural-input, full model-state and complete-engine gates. They are the
# Qwen4Exp lane's dense Q8_0 projections; every other Q8_0 dense shape keeps the
# generic DPP parent. Evidence:
# benchmarks/results/2026-10-07-qwen4exp-dense-dpp-checked-full-rows-engine-ab/
Q8_0_DPP_CHECKED_FULL_ROWS_DECLARED_SHAPES = frozenset({
    (2560, 10240),  # attn_qkv
    (2560, 6144),   # attn_gate
    (6144, 2560),   # ssm_out
    (2560, 640),    # shared-expert gate/up
    (640, 2560),    # shared-expert down
    (10240, 320),   # HC down
})
Q8_0_DPP_CHECKED_FULL_ROWS_MIN_ROWS = 512
Q8_0_DPP_CHECKED_FULL_ROWS_MAX_ROWS = 4096


def q8_0_coltile_dpp_checked_full_rows_qualified(
    rows: int,
    in_features: int,
    out_features: int,
) -> bool:
    """Production shape qualification for the checked full-row DPP sibling.

    The complete-engine A/B engaged the sibling on exactly these shapes: the
    six declared dense Q8_0 geometries between 512 and 4096 rows, each also
    passing complete-int32 admission. Outside the qualified window the generic
    DPP parent remains the owner - it covers decode rows, prefill tails and
    every other Q8_0 dense shape with the same bit-exact arithmetic.
    """

    rows, in_features, out_features = map(int, (rows, in_features, out_features))
    if not (
        Q8_0_DPP_CHECKED_FULL_ROWS_MIN_ROWS
        <= rows
        <= Q8_0_DPP_CHECKED_FULL_ROWS_MAX_ROWS
    ):
        return False
    if (in_features, out_features) not in Q8_0_DPP_CHECKED_FULL_ROWS_DECLARED_SHAPES:
        return False
    return q8_0_coltile_checked_int32_admissible(rows, in_features, out_features)


def gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Diagnostic checked-int32/full-four-row sibling of the DPP leaf.

    A separate registered variant; the generic DPP parent
    ``gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out``
    remains the fallback for tails, overflows and unsupported shapes. Raises
    ``ValueError`` before loading the library when the shape is not admissible.
    """
    if not q8_0_coltile_checked_int32_admissible(rows, in_features, out_features):
        raise ValueError(
            "checked full-row sibling requires complete int32 ranges, a Q8_0 "
            "block-aligned in_features, out_features divisible by 8 and rows "
            "divisible by 4"
        )
    _launch(
        "gguf_q8_0",
        _symbol(
            "gguf_q8_0",
            "gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out",
        ),
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 128,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project complete eight-row groups with checked signed 32-bit offsets."""
    if not q8_0_coltile_checked_int32_admissible(rows, in_features, out_features, 8, 8):
        raise ValueError("checked eight-row tile requires complete tiles and signed int32 ranges")
    _launch(
        "gguf_q8_0",
        _symbol("gguf_q8_0", "gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"),
        x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features,
        threads=threads, stream=stream, library=library, runtime=runtime,
    )


Q8_FIXED_DECODE_VARIANT = "pack8_gemv_fixed_dpp_f32_f32_out"
Q8_FIXED_DECODE_THREADS = {
    (2048, 8192): 128,
    (2048, 4096): 128,
    (4096, 2048): 128,
    (2048, 512): 256,
    (512, 2048): 128,
}


def gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out(
    x_ptr: int, qweight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int,
    *, threads: int = 128, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if rows != 1 or threads != Q8_FIXED_DECODE_THREADS.get((in_features, out_features)):
        raise ValueError("fixed Q8 decode requires one row and a supported (K, N, threads) tuple")
    _launch(
        "gguf_q8_0", _symbol("gguf_q8_0", Q8_FIXED_DECODE_VARIANT),
        x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features,
        threads=threads, stream=stream, library=library, runtime=runtime,
    )


Q8_FIXED_PREFILL_VARIANT = "coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out"


def q8_0_fixed_prefill_admissible(rows: int, k: int, n: int) -> bool:
    return 512 <= rows <= 4096 and rows % 8 == 0 and k in (512, 4096) and n == 2048


def gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out(
    x_ptr: int, qweight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int,
    *, threads: int = 128, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Use the checked eight-row parent arithmetic without K-tail checks."""
    if not q8_0_fixed_prefill_admissible(rows, in_features, out_features) or threads != 128:
        raise ValueError("fixed Q8 requires K=512 or 4096, N=2048, complete 8-row tiles in 512–4096 rows and 128 threads")
    _launch(
        "gguf_q8_0", _symbol("gguf_q8_0", f"gemv_{Q8_FIXED_PREFILL_VARIANT}"),
        x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features,
        threads=threads, stream=stream, library=library, runtime=runtime,
    )


Q8_GROUP4_PREFILL_VARIANT = "coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out"


def q8_0_group4_prefill_admissible(rows: int, k: int, n: int) -> bool:
    return 2048 <= rows <= 4096 and rows % 8 == 0 and k == 2048 and n == 8192


def gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out(
    x_ptr: int, qweight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int,
    *, threads: int = 128, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Group workgroups over four row tiles without changing their arithmetic."""
    if not q8_0_group4_prefill_admissible(rows, in_features, out_features) or threads != 128:
        raise ValueError("grouped Q8 requires K=2048, N=8192, complete 8-row tiles in 2048–4096 rows and 128 threads")
    _launch(
        "gguf_q8_0", _symbol("gguf_q8_0", f"gemv_{Q8_GROUP4_PREFILL_VARIANT}"),
        x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features,
        threads=threads, stream=stream, library=library, runtime=runtime,
    )


Q8_BLOCK_STAGE_PREFILL_VARIANT = "coltile8_rowbatch8_dpp_block_stage4_f32_f32_out"


def q8_0_block_stage_prefill_admissible(rows: int, k: int, n: int) -> bool:
    return 1024 <= rows <= 4096 and rows % 32 == 0 and k == 2048 and n in (4096, 8192)


def gguf_q8_0_gemv_coltile8_rowbatch8_dpp_block_stage4_f32_f32_out(
    x_ptr: int, qweight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int,
    *, threads: int = 128, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Reuse a raw Q8 tile across six ordered eight-row output groups."""
    if not q8_0_block_stage_prefill_admissible(rows, in_features, out_features) or threads != 128:
        raise ValueError("block-staged Q8 requires K=2048, N=4096 or 8192, 1024–4096 rows divisible by 32, and 128 logical threads")
    _launch(
        "gguf_q8_0", _symbol("gguf_q8_0", f"gemv_{Q8_BLOCK_STAGE_PREFILL_VARIANT}"),
        x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features,
        threads=threads, stream=stream, library=library, runtime=runtime,
    )


gguf_q8_0_iu8_wmma_prefill_f32_f32_t = _make_wrapper(
    "gguf_q8_0",
    "hipengine_gguf_q8_0_iu8_wmma_prefill_f32_f32_t",
)


_WRAPPERS = {
    "gguf_q8_0": {
        "gemv_f32_f32_out": gguf_q8_0_gemv_f32_f32_out,
        "gemv_f32_fp16_out": gguf_q8_0_gemv_f32_fp16_out,
        "gemv_fp16_f32_out": gguf_q8_0_gemv_fp16_f32_out,
        "gemv_fp16_fp16_out": gguf_q8_0_gemv_fp16_fp16_out,
        "gemv_bf16_f32_out": gguf_q8_0_gemv_bf16_f32_out,
        "gemv_bf16_fp16_out": gguf_q8_0_gemv_bf16_fp16_out,
        "gemv_bf16_bf16_out": gguf_q8_0_gemv_bf16_bf16_out,
        "dual_gemv_f32_f32_out": gguf_q8_0_dual_gemv_f32_f32_out,
        "dual_gemv_bf16_bf16_out": gguf_q8_0_dual_gemv_bf16_bf16_out,
        "pack8_gemv_f32_f32_out": gguf_q8_0_pack8_gemv_f32_f32_out,
        "group4_pack8_f32_f32_out": gguf_q8_0_group4_pack8_f32_f32_out,
        "pack8_conv_f32_f32_out": gguf_q8_0_pack8_conv_f32_f32_out,
        "pack8_gemv_bf16_f32_out": gguf_q8_0_pack8_gemv_bf16_f32_out,
        "pack8_gemv_bf16_bf16_out": gguf_q8_0_pack8_gemv_bf16_bf16_out,
        "exact_prefill_tile8x2_bf16_bf16_out": gguf_q8_0_exact_prefill_tile8x2_bf16_bf16_out,
        "exact_prefill_tile8x4_bf16_bf16_out": gguf_q8_0_exact_prefill_tile8x4_bf16_bf16_out,
        "exact_prefill_tile16x4_bf16_bf16_out": gguf_q8_0_exact_prefill_tile16x4_bf16_bf16_out,
        "exact_prefill_tile4x16_bf16_bf16_out": gguf_q8_0_exact_prefill_tile4x16_bf16_bf16_out,
        "selected_gemv_f32_f32_out": gguf_q8_0_selected_gemv_f32_f32_out,
        "selected_gemv_bf16_bf16_out": gguf_q8_0_selected_gemv_bf16_bf16_out,
        "selected_grouped_gemv_bf16_bf16_out": gguf_q8_0_selected_grouped_gemv_bf16_bf16_out,
        "selected_grouped_row4_gemv_bf16_bf16_out": gguf_q8_0_selected_grouped_row4_gemv_bf16_bf16_out,
        "selected_grouped_row4_bundle_gemv_bf16_bf16_out": gguf_q8_0_selected_grouped_row4_bundle_gemv_bf16_bf16_out,
        "selected_grouped_row4_register_gemv_bf16_bf16_out": gguf_q8_0_selected_grouped_row4_register_gemv_bf16_bf16_out,
        "selected_pack8_gemv_f32_f32_out": gguf_q8_0_selected_pack8_gemv_f32_f32_out,
        "selected_pack8_gemv_bf16_bf16_out": gguf_q8_0_selected_pack8_gemv_bf16_bf16_out,
        "prefill_f32_f32_out": gguf_q8_0_prefill_f32_f32_out,
        "prefill_f32_fp16_out": gguf_q8_0_prefill_f32_fp16_out,
        "prefill_fp16_f32_out": gguf_q8_0_prefill_fp16_f32_out,
        "prefill_fp16_fp16_out": gguf_q8_0_prefill_fp16_fp16_out,
        "prefill_bf16_f32_out": gguf_q8_0_prefill_bf16_f32_out,
        "prefill_bf16_fp16_out": gguf_q8_0_prefill_bf16_fp16_out,
        "prefill_bf16_bf16_out": gguf_q8_0_prefill_bf16_bf16_out,
        "rowtile_bf16_bf16_out": gguf_q8_0_gemv_rowtile_bf16_bf16_out,
        "rowtile_bf16_f32_out": gguf_q8_0_gemv_rowtile_bf16_f32_out,
        "rowtile_f32_f32_out": gguf_q8_0_gemv_rowtile_f32_f32_out,
        "rowbatch4_f32_f32_out": gguf_q8_0_gemv_rowbatch4_f32_f32_out,
        "rowbatch8_f32_f32_out": gguf_q8_0_gemv_rowbatch8_f32_f32_out,
        "rowbatch16_f32_f32_out": gguf_q8_0_gemv_rowbatch16_f32_f32_out,
        "rowbatch32_f32_f32_out": gguf_q8_0_gemv_rowbatch32_f32_f32_out,
        "coltile4_rowbatch8_f32_f32_out": gguf_q8_0_gemv_coltile4_rowbatch8_f32_f32_out,
        "coltile8_rowbatch4_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out,
        "iu8_wmma_prefill_f32_f32_out": gguf_q8_0_iu8_wmma_prefill_f32_f32_t,
        "coltile8_rowbatch4_wave_scale_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_f32_f32_out,
        "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out,
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out,
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out,
        "coltile8_rowbatch4_pipelined_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch4_pipelined_f32_f32_out,
        "coltile4_rowbatch8_pipelined_f32_f32_out": gguf_q8_0_gemv_coltile4_rowbatch8_pipelined_f32_f32_out,
        "coltile8_rowbatch8_f32_f32_out": gguf_q8_0_gemv_coltile8_rowbatch8_f32_f32_out,
        "coltile16_rowbatch2_f32_f32_out": gguf_q8_0_gemv_coltile16_rowbatch2_f32_f32_out,
        "coltile16_rowbatch4_f32_f32_out": gguf_q8_0_gemv_coltile16_rowbatch4_f32_f32_out,
        "coltile32_rowbatch1_f32_f32_out": gguf_q8_0_gemv_coltile32_rowbatch1_f32_f32_out,
    },
    "gguf_q5_k": {
        "gemv_f32_f32_out": gguf_q5_k_gemv_f32_f32_out,
        "gemv_f32_fp16_out": gguf_q5_k_gemv_f32_fp16_out,
        "gemv_fp16_f32_out": gguf_q5_k_gemv_fp16_f32_out,
        "gemv_fp16_fp16_out": gguf_q5_k_gemv_fp16_fp16_out,
        "gemv_bf16_f32_out": gguf_q5_k_gemv_bf16_f32_out,
        "gemv_bf16_fp16_out": gguf_q5_k_gemv_bf16_fp16_out,
        "gemv_bf16_bf16_out": gguf_q5_k_gemv_bf16_bf16_out,
        "pack8_gemv_bf16_f32_out": gguf_q5_k_pack8_gemv_bf16_f32_out,
        "pack8_gemv_bf16_bf16_out": gguf_q5_k_pack8_gemv_bf16_bf16_out,
        "pack8_gemv_decode_bf16_f32_out": gguf_q5_k_pack8_gemv_decode_bf16_f32_out,
        "pack8_gemv_decode_bf16_bf16_out": gguf_q5_k_pack8_gemv_decode_bf16_bf16_out,
        "wave32x2_gemv_decode_bf16_bf16_out": gguf_q5_k_wave32x2_gemv_decode_bf16_bf16_out,
        "wave32x2_fixed_meta_gemv_decode_bf16_bf16_out": gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out,
        "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out": gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out,
        "selected_gemv_bf16_bf16_out": gguf_q5_k_selected_gemv_bf16_bf16_out,
        "selected_grouped_row4_gemv_bf16_bf16_out": gguf_q5_k_selected_grouped_row4_gemv_bf16_bf16_out,
        "selected_grouped_k512_reuse_gemv_bf16_bf16_out": gguf_q5_k_selected_grouped_k512_reuse_gemv_bf16_bf16_out,
        "selected_silu_gemv_bf16_bf16_out": gguf_q5_k_selected_silu_gemv_bf16_bf16_out,
        "selected_pack8_gemv_bf16_bf16_out": gguf_q5_k_selected_pack8_gemv_bf16_bf16_out,
        "selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out": gguf_q5_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out,
        "prefill_f32_f32_out": gguf_q5_k_prefill_f32_f32_out,
        "prefill_f32_fp16_out": gguf_q5_k_prefill_f32_fp16_out,
        "prefill_fp16_f32_out": gguf_q5_k_prefill_fp16_f32_out,
        "prefill_fp16_fp16_out": gguf_q5_k_prefill_fp16_fp16_out,
        "prefill_bf16_f32_out": gguf_q5_k_prefill_bf16_f32_out,
        "prefill_bf16_fp16_out": gguf_q5_k_prefill_bf16_fp16_out,
        "prefill_bf16_bf16_out": gguf_q5_k_prefill_bf16_bf16_out,
        "rowtile_bf16_bf16_out": gguf_q5_k_gemv_rowtile_bf16_bf16_out,
        "rowtile_bf16_f32_out": gguf_q5_k_gemv_rowtile_bf16_f32_out,
        "rowtile_f32_f32_out": gguf_q5_k_gemv_rowtile_f32_f32_out,
        "rowbatch8_bf16_bf16_out": gguf_q5_k_gemv_rowbatch8_bf16_bf16_out,
        "rowbatch8_bf16_f32_out": gguf_q5_k_gemv_rowbatch8_bf16_f32_out,
        "rowbatch32_bf16_bf16_out": gguf_q5_k_gemv_rowbatch32_bf16_bf16_out,
        "rowbatch32_bf16_f32_out": gguf_q5_k_gemv_rowbatch32_bf16_f32_out,
        "coltile2_rowbatch16_bf16_bf16_out": gguf_q5_k_gemv_coltile2_rowbatch16_bf16_bf16_out,
        "coltile2_rowbatch16_bf16_f32_out": gguf_q5_k_gemv_coltile2_rowbatch16_bf16_f32_out,
        "coltile4_rowbatch8_bf16_bf16_out": gguf_q5_k_gemv_coltile4_rowbatch8_bf16_bf16_out,
        "coltile4_rowbatch8_bf16_f32_out": gguf_q5_k_gemv_coltile4_rowbatch8_bf16_f32_out,
    },
    "gguf_q6_k": {
        "gemv_f32_f32_out": gguf_q6_k_gemv_f32_f32_out,
        "gemv_f32_fp16_out": gguf_q6_k_gemv_f32_fp16_out,
        "gemv_fp16_f32_out": gguf_q6_k_gemv_fp16_f32_out,
        "gemv_fp16_fp16_out": gguf_q6_k_gemv_fp16_fp16_out,
        "gemv_bf16_f32_out": gguf_q6_k_gemv_bf16_f32_out,
        "gemv_bf16_fp16_out": gguf_q6_k_gemv_bf16_fp16_out,
        "gemv_bf16_bf16_out": gguf_q6_k_gemv_bf16_bf16_out,
        "vocab_pack8_gemv_f32_f32_out": gguf_q6_k_vocab_pack8_gemv_f32_f32_out,
        "pack8_gemv_bf16_f32_out": gguf_q6_k_pack8_gemv_bf16_f32_out,
        "pack8_gemv_bf16_bf16_out": gguf_q6_k_pack8_gemv_bf16_bf16_out,
        "standalone_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out": gguf_q6_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out,
        "selected_gemv_bf16_bf16_out": gguf_q6_k_selected_gemv_bf16_bf16_out,
        "selected_grouped_row4_gemv_bf16_bf16_out": gguf_q6_k_selected_grouped_row4_gemv_bf16_bf16_out,
        "selected_grouped_k512_reuse_gemv_bf16_bf16_out": gguf_q6_k_selected_grouped_k512_reuse_gemv_bf16_bf16_out,
        "selected_silu_gemv_bf16_bf16_out": gguf_q6_k_selected_silu_gemv_bf16_bf16_out,
        "selected_pack8_gemv_bf16_bf16_out": gguf_q6_k_selected_pack8_gemv_bf16_bf16_out,
        "selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out": gguf_q6_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out,
        "prefill_f32_f32_out": gguf_q6_k_prefill_f32_f32_out,
        "prefill_f32_fp16_out": gguf_q6_k_prefill_f32_fp16_out,
        "prefill_fp16_f32_out": gguf_q6_k_prefill_fp16_f32_out,
        "prefill_fp16_fp16_out": gguf_q6_k_prefill_fp16_fp16_out,
        "prefill_bf16_f32_out": gguf_q6_k_prefill_bf16_f32_out,
        "prefill_bf16_fp16_out": gguf_q6_k_prefill_bf16_fp16_out,
        "prefill_bf16_bf16_out": gguf_q6_k_prefill_bf16_bf16_out,
        "rowtile_bf16_bf16_out": gguf_q6_k_gemv_rowtile_bf16_bf16_out,
        "rowtile_bf16_f32_out": gguf_q6_k_gemv_rowtile_bf16_f32_out,
        "rowtile_f32_f32_out": gguf_q6_k_gemv_rowtile_f32_f32_out,
        "rowbatch8_bf16_bf16_out": gguf_q6_k_gemv_rowbatch8_bf16_bf16_out,
        "rowbatch8_bf16_f32_out": gguf_q6_k_gemv_rowbatch8_bf16_f32_out,
        "rowbatch32_bf16_bf16_out": gguf_q6_k_gemv_rowbatch32_bf16_bf16_out,
        "rowbatch32_bf16_f32_out": gguf_q6_k_gemv_rowbatch32_bf16_f32_out,
        "coltile2_rowbatch16_bf16_bf16_out": gguf_q6_k_gemv_coltile2_rowbatch16_bf16_bf16_out,
        "coltile2_rowbatch16_bf16_f32_out": gguf_q6_k_gemv_coltile2_rowbatch16_bf16_f32_out,
        "coltile4_rowbatch8_bf16_bf16_out": gguf_q6_k_gemv_coltile4_rowbatch8_bf16_bf16_out,
        "coltile4_rowbatch8_bf16_f32_out": gguf_q6_k_gemv_coltile4_rowbatch8_bf16_f32_out,
        "dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out": gguf_q6_k_gemv_dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out,
        "dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out": gguf_q6_k_gemv_dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out,
        "dpp_wave_reduction_full_group_compute_coltile4_rowbatch8_bf16_bf16_out": gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile4_rowbatch8_bf16_bf16_out,
        "dpp_wave_reduction_full_group_compute_coltile2_rowbatch16_bf16_f32_out": gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile2_rowbatch16_bf16_f32_out,
    },
}

register_gguf_k_gemv_kernels()


__all__ = [
    "build_gguf_k_gemv",
    "gguf_q8_0_selected_grouped_gemv_bf16_bf16_out",
    "gguf_q8_0_selected_grouped_row4_gemv_bf16_bf16_out",
    "gguf_q8_0_selected_grouped_row4_bundle_gemv_bf16_bf16_out",
    "gguf_q8_0_selected_grouped_row4_register_gemv_bf16_bf16_out",
    "gguf_q8_0_gemv_rowbatch4_f32_f32_out",
    "gguf_q8_0_gemv_rowbatch8_f32_f32_out",
    "gguf_q8_0_gemv_rowbatch16_f32_f32_out",
    "gguf_q8_0_gemv_rowbatch32_f32_f32_out",
    "gguf_q8_0_gemv_coltile4_rowbatch8_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out",
    "gguf_q8_0_gemv_coltile8_rowbatch4_pipelined_f32_f32_out",
    "gguf_q8_0_gemv_coltile4_rowbatch8_pipelined_f32_f32_out",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_no_gate_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_wave_scale_f32",
    "gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch16_wave_scale_f32",
    "gguf_q8_0_gemv_coltile8_rowbatch8_f32_f32_out",
    "gguf_q8_0_gemv_coltile16_rowbatch2_f32_f32_out",
    "gguf_q8_0_gemv_coltile16_rowbatch4_f32_f32_out",
    "gguf_q8_0_gemv_coltile32_rowbatch1_f32_f32_out",
    "gguf_q5_k_gemv_f32_f32_out",
    "gguf_q5_q6_attention_q5_qg_mixed_gemv_decode_bf16_f32_out",
    "gguf_q5_q6_attention_q5_qg_mixed_local32_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_q6_attention_q5_qg_mixed_local32_q5_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_q6_attention_q5_qg_mixed_pair_reuse_local32_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_q6_attention_q5_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q6_q8_attention_q6_qg_mixed_gemv_decode_bf16_f32_out",
    "gguf_q6_q8_attention_q6_qg_mixed_q6_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_k_gemv_f32_fp16_out",
    "gguf_q5_k_gemv_fp16_f32_out",
    "gguf_q5_k_gemv_fp16_fp16_out",
    "gguf_q5_k_gemv_bf16_f32_out",
    "gguf_q5_k_gemv_bf16_fp16_out",
    "gguf_q5_k_gemv_bf16_bf16_out",
    "gguf_q5_k_gemv_rowbatch8_bf16_bf16_out",
    "gguf_q5_k_gemv_rowbatch8_bf16_f32_out",
    "gguf_q5_k_gemv_rowbatch32_bf16_bf16_out",
    "gguf_q5_k_gemv_rowbatch32_bf16_f32_out",
    "gguf_q5_k_gemv_coltile2_rowbatch16_bf16_bf16_out",
    "gguf_q5_k_gemv_coltile2_rowbatch16_bf16_f32_out",
    "gguf_q5_k_gemv_coltile4_rowbatch8_bf16_bf16_out",
    "gguf_q5_k_gemv_coltile4_rowbatch8_bf16_f32_out",
    "gguf_q5_k_pack8_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_pack8_gemv_decode_bf16_f32_out",
    "gguf_q5_k_pair_pack8_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_pair_pack8_gemv_decode_bf16_f32_out",
    "gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_k_pair_wave32x2_gemv_decode_bf16_f32_out",
    "gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
    "gguf_q5_k_wave32x2_gemv_decode_bf16_bf16_out",
    "gguf_q5_k_wave32x2_gemv_decode_bf16_f32_out",
    "gguf_q5_k_selected_gemv_bf16_bf16_out",
    "gguf_q5_k_selected_grouped_row4_gemv_bf16_bf16_out",
    "gguf_q5_k_selected_silu_gemv_bf16_bf16_out",
    "gguf_q5_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out",
    "gguf_q5_k_prefill_f32_f32_out",
    "gguf_q5_k_prefill_f32_fp16_out",
    "gguf_q5_k_prefill_fp16_f32_out",
    "gguf_q5_k_prefill_fp16_fp16_out",
    "gguf_q5_k_prefill_bf16_f32_out",
    "gguf_q5_k_prefill_bf16_fp16_out",
    "gguf_q5_k_prefill_bf16_bf16_out",
    "gguf_q6_k_gemv_f32_f32_out",
    "gguf_q6_k_gemv_f32_fp16_out",
    "gguf_q6_k_gemv_fp16_f32_out",
    "gguf_q6_k_gemv_fp16_fp16_out",
    "gguf_q6_k_gemv_bf16_f32_out",
    "gguf_q6_k_gemv_bf16_fp16_out",
    "gguf_q6_k_gemv_bf16_bf16_out",
    "gguf_q6_k_gemv_rowbatch8_bf16_bf16_out",
    "gguf_q6_k_gemv_rowbatch8_bf16_f32_out",
    "gguf_q6_k_gemv_rowbatch32_bf16_bf16_out",
    "gguf_q6_k_gemv_rowbatch32_bf16_f32_out",
    "gguf_q6_k_gemv_coltile2_rowbatch16_bf16_bf16_out",
    "gguf_q6_k_gemv_coltile2_rowbatch16_bf16_f32_out",
    "gguf_q6_k_gemv_coltile4_rowbatch8_bf16_bf16_out",
    "gguf_q6_k_gemv_coltile4_rowbatch8_bf16_f32_out",
    "gguf_q6_k_gemv_dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out",
    "gguf_q6_k_gemv_dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out",
    "gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile2_rowbatch16_bf16_f32_out",
    "gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile4_rowbatch8_bf16_bf16_out",
    "gguf_q6_k_pair_pack8_gemv_decode_bf16_f32_out",
    "gguf_q6_k_vocab_pack8_gemv_f32_f32_out",
    "gguf_q6_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out",
    "gguf_q6_k_selected_gemv_bf16_bf16_out",
    "gguf_q6_k_selected_grouped_row4_gemv_bf16_bf16_out",
    "gguf_q6_k_selected_silu_gemv_bf16_bf16_out",
    "gguf_q6_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out",
    "gguf_q6_k_prefill_f32_f32_out",
    "gguf_q6_k_prefill_f32_fp16_out",
    "gguf_q6_k_prefill_fp16_f32_out",
    "gguf_q6_k_prefill_fp16_fp16_out",
    "gguf_q6_k_prefill_bf16_f32_out",
    "gguf_q6_k_prefill_bf16_fp16_out",
    "gguf_q6_k_prefill_bf16_bf16_out",
    "gguf_q8_0_gemv_f32_f32_out",
    "gguf_q8_0_gemv_f32_fp16_out",
    "gguf_q8_0_gemv_fp16_f32_out",
    "gguf_q8_0_gemv_fp16_fp16_out",
    "gguf_q8_0_gemv_bf16_f32_out",
    "gguf_q8_0_gemv_bf16_fp16_out",
    "gguf_q8_0_gemv_bf16_bf16_out",
    "gguf_q8_0_dual_gemv_f32_f32_out",
    "gguf_q8_0_dual_gemv_bf16_bf16_out",
    "gguf_q8_0_exact_prefill_tile16x4_bf16_bf16_out",
    "gguf_q8_0_exact_prefill_tile8x2_bf16_bf16_out",
    "gguf_q8_0_exact_prefill_tile8x4_bf16_bf16_out",
    "gguf_q8_0_prefill_f32_f32_out",
    "gguf_q8_0_prefill_f32_fp16_out",
    "gguf_q8_0_prefill_fp16_f32_out",
    "gguf_q8_0_prefill_fp16_fp16_out",
    "gguf_q8_0_prefill_bf16_f32_out",
    "gguf_q8_0_prefill_bf16_fp16_out",
    "gguf_q8_0_prefill_bf16_bf16_out",
    "plan_gguf_k_gemv_build",
    "register_gguf_k_gemv_kernels",
]


_ARGS_Q8_0_IU8_WMMA = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)


def gguf_q8_0_iu8_wmma_prefill_f32_f32(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Dense iu8-WMMA Q8_0 projection (three-plane fp32 staging, T1).

    Weight-exact on the Q8_0 codes; the activation-side three-plane residual
    quantization is bounded implementation drift gated by the production
    numerical envelope, not a bit-identity contract.
    """

    if rows <= 0 or in_features <= 0 or in_features % 32 or out_features <= 0:
        raise ValueError("iu8 WMMA projection has invalid geometry")
    library = library or build_gguf_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = _cached_fn(
        library, "hipengine_gguf_q8_0_iu8_wmma_prefill_f32_f32",
        list(_ARGS_Q8_0_IU8_WMMA))
    err = fn(
        x_ptr, qweight_ptr, out_ptr,
        rows, in_features, out_features,
        _ambient(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))
