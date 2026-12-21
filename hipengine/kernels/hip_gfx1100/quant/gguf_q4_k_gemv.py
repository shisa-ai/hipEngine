"""Raw-pointer wrappers for GGUF Q4_K GEMV kernels."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gguf_q4_k_gemv.hip")
_OUTPUT_NAME = "gguf_q4_k_gemv.so"
_SYMBOL_F32_F32_OUT = "hipengine_gguf_q4_k_gemv_f32_f32_out"
_SYMBOL_F32_FP16_OUT = "hipengine_gguf_q4_k_gemv_f32_fp16_out"
_SYMBOL_FP16_F32_OUT = "hipengine_gguf_q4_k_gemv_fp16_f32_out"
_SYMBOL_FP16_FP16_OUT = "hipengine_gguf_q4_k_gemv_fp16_fp16_out"
_SYMBOL_BF16_F32_OUT = "hipengine_gguf_q4_k_gemv_bf16_f32_out"
_SYMBOL_BF16_FP16_OUT = "hipengine_gguf_q4_k_gemv_bf16_fp16_out"
_SYMBOL_BF16_BF16_OUT = "hipengine_gguf_q4_k_gemv_bf16_bf16_out"
_SYMBOL_ROWTILE_F32_F32_OUT = "hipengine_gguf_q4_k_gemv_rowtile_f32_f32_out"
_SYMBOL_ROWTILE_BF16_F32_OUT = "hipengine_gguf_q4_k_gemv_rowtile_bf16_f32_out"
_SYMBOL_ROWTILE_BF16_BF16_OUT = "hipengine_gguf_q4_k_gemv_rowtile_bf16_bf16_out"
_SYMBOL_SELECTED_BF16_BF16_OUT = "hipengine_gguf_q4_k_selected_gemv_bf16_bf16_out"
_SYMBOL_SELECTED_GROUPED_PREFILL_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out"
)
_SYMBOL_SELECTED_GROUPED_PREFILL_STAGED_OUT8_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_grouped_prefill_staged_out8_bf16_bf16_out"
)
_SYMBOL_SELECTED_DUAL_BF16_BF16_OUT = "hipengine_gguf_q4_k_selected_dual_gemv_bf16_bf16_out"
_SYMBOL_SELECTED_DUAL_SILU_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_dual_silu_gemv_bf16_bf16_out"
)
Q4_GATE_DECODE_NATIVE_VARIANT = "selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out"
_SYMBOL_SELECTED_DUAL_SILU_LOGICAL128_T64_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out"
)
_SYMBOL_SELECTED_DUAL_Q8_1_DP4A_SILU_LOGICAL128_T64_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out"
)
_SYMBOL_QUANTIZE_BF16_Q8_1 = "hipengine_gguf_q4_k_quantize_bf16_q8_1"
_SYMBOL_QUANTIZE_BF16_Q8_1X2 = "hipengine_gguf_q4_k_quantize_bf16_q8_1x2"
_SYMBOL_QUANTIZE_BF16_Q8_1X2_INTERLEAVED = (
    "hipengine_gguf_q4_k_quantize_bf16_q8_1x2_interleaved"
)
_SYMBOL_QUANTIZE_F32_Q8_1 = "hipengine_gguf_q4_k_quantize_f32_q8_1"
_SYMBOL_SELECTED_DUAL_Q8_1_DP4A_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_selected_dual_gemv_q8_1_dp4a_bf16_bf16_out"
)
_SYMBOL_SELECTED_PACK8_BF16_BF16_OUT = "hipengine_gguf_q4_k_selected_pack8_gemv_bf16_bf16_out"
_SYMBOL_PACK8_F32_F32_OUT = "hipengine_gguf_q4_k_pack8_gemv_f32_f32_out"
_SYMBOL_PACK8_F32_FP16_OUT = "hipengine_gguf_q4_k_pack8_gemv_f32_fp16_out"
_SYMBOL_PACK8_FP16_F32_OUT = "hipengine_gguf_q4_k_pack8_gemv_fp16_f32_out"
_SYMBOL_PACK8_FP16_FP16_OUT = "hipengine_gguf_q4_k_pack8_gemv_fp16_fp16_out"
_SYMBOL_PACK8_BF16_F32_OUT = "hipengine_gguf_q4_k_pack8_gemv_bf16_f32_out"
_SYMBOL_PACK8_BF16_FP16_OUT = "hipengine_gguf_q4_k_pack8_gemv_bf16_fp16_out"
_SYMBOL_PACK8_BF16_BF16_OUT = "hipengine_gguf_q4_k_pack8_gemv_bf16_bf16_out"
_SYMBOL_PACK8_PRELOAD_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_preload_bf16_bf16_out"
)
_SYMBOL_PACK8_BF16_RESIDUAL_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_gemv_bf16_residual_bf16_out"
)
_SYMBOL_PACK8_ROWTILE_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_rowtile_bf16_bf16_out"
)
_SYMBOL_PACK8_EXACT_PREFILL_TILE8X8_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_exact_prefill_tile8x8_bf16_bf16_out"
)
_SYMBOL_PACK8_DUAL_BF16_BF16_OUT = "hipengine_gguf_q4_k_pack8_dual_gemv_bf16_bf16_out"
_SYMBOL_PACK8_DUAL_SILU_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_dual_silu_gemv_bf16_bf16_out"
)
_SYMBOL_PACK8_DUAL_ROWTILE_SILU_BF16_BF16_OUT = (
    "hipengine_gguf_q4_k_pack8_dual_rowtile_silu_bf16_bf16_out"
)
_ALLOWED_THREADS = {64, 128, 256}
_Q4_K_BLOCK = 256
_Q8_1_BLOCK = 32
_Q8_1_BLOCK_BYTES = 36


def plan_gguf_q4_k_gemv_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gguf_q4_k_gemv",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_gguf_q4_k_gemv(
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
        family="gguf_q4_k_gemv",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def gguf_q4_k_gemv_f32_f32_out(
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
    """Launch GGUF Q4_K GEMV with FP32 activation and FP32 output."""

    _launch(
        _SYMBOL_F32_F32_OUT,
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


def gguf_q4_k_gemv_fp16_f32_out(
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
    """Launch GGUF Q4_K GEMV with FP16 activation and FP32 output."""

    _launch(
        _SYMBOL_FP16_F32_OUT,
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


def gguf_q4_k_gemv_bf16_f32_out(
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
    """Launch GGUF Q4_K GEMV with BF16-bit activation and FP32 output."""

    _launch(
        _SYMBOL_BF16_F32_OUT,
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


def gguf_q4_k_gemv_bf16_bf16_out(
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
    """Launch GGUF Q4_K GEMV with BF16-bit activation and BF16 output."""

    _launch(
        _SYMBOL_BF16_BF16_OUT,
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


def gguf_q4_k_pack8_gemv_f32_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch repacked GGUF Q4_K GEMV with FP32 activation and FP32 output."""

    _launch_pack8(
        _SYMBOL_PACK8_F32_F32_OUT,
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_gemv_fp16_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch repacked GGUF Q4_K GEMV with FP16 activation and FP32 output."""

    _launch_pack8(
        _SYMBOL_PACK8_FP16_F32_OUT,
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_gemv_bf16_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch repacked GGUF Q4_K GEMV with BF16-bit activation and FP32 output."""

    _launch_pack8(
        _SYMBOL_PACK8_BF16_F32_OUT,
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_gemv_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch repacked GGUF Q4_K GEMV with BF16-bit activation and BF16 output."""

    _launch_pack8(
        _SYMBOL_PACK8_BF16_BF16_OUT,
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_preload_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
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
    """Single-row pack8 decode with block-staged scales/mins; other rows fall back."""

    launch_threads = 128 if threads == 0 else int(threads)
    if rows == 1 and launch_threads == 128 and in_features <= 16384:
        _launch_pack8(
            _SYMBOL_PACK8_PRELOAD_BF16_BF16_OUT,
            x_ptr,
            qweight_ptr,
            scales_ptr,
            mins_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            threads=128,
            stream=stream,
            library=library,
            runtime=runtime,
        )
        return
    gguf_q4_k_pack8_gemv_bf16_bf16_out(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=launch_threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_prefill_bf16_residual_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    residual_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run resident-pack8 Q4_K plus an exact rounded-BF16 residual."""

    launch_threads = _pack8_threads(in_features, threads, rows=rows)
    _validate(rows, in_features, out_features, launch_threads, require_pack8=True)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PACK8_BF16_RESIDUAL_BF16_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(scales_ptr),
        ctypes.c_void_p(mins_ptr),
        ctypes.c_void_p(residual_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(launch_threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_pack8_rowtile_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Reuse one resident Q4_K pack8 weight stream across 2-4 exact rows."""

    if rows not in (2, 3, 4):
        raise ValueError("pack8 rowtile rows must be 2, 3, or 4")
    if threads not in (0, 32):
        raise ValueError("pack8 rowtile threads must be 0 or 32")
    _launch_pack8(
        _SYMBOL_PACK8_ROWTILE_BF16_BF16_OUT,
        x_ptr,
        qweight_ptr,
        scales_ptr,
        mins_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads=32,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_pack8_dual_rowtile_silu_bf16_bf16_out(
    x_ptr: int,
    qweight_a_ptr: int,
    scales_a_ptr: int,
    mins_a_ptr: int,
    qweight_b_ptr: int,
    scales_b_ptr: int,
    mins_b_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Fuse two exact 2-4-row resident Q4_K projections with BF16 SiLU."""

    if rows not in (2, 3, 4):
        raise ValueError("pack8 dual rowtile SiLU rows must be 2, 3, or 4")
    if threads not in (0, 64):
        raise ValueError("pack8 dual rowtile SiLU threads must be 0 or 64")
    _validate(rows, in_features, out_features, 64, require_pack8=True)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PACK8_DUAL_ROWTILE_SILU_BF16_BF16_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(scales_a_ptr),
        ctypes.c_void_p(mins_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(scales_b_ptr),
        ctypes.c_void_p(mins_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(64),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def register_gguf_q4_k_gemv_kernels(*, replace: bool = True) -> None:
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "gemv_f32_f32_out"),
        gguf_q4_k_gemv_f32_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "gemv_fp16_f32_out"),
        gguf_q4_k_gemv_fp16_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "gemv_bf16_f32_out"),
        gguf_q4_k_gemv_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "gemv_bf16_bf16_out"),
        gguf_q4_k_gemv_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "pack8_f32_f32_out"),
        gguf_q4_k_pack8_gemv_f32_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "pack8_fp16_f32_out"),
        gguf_q4_k_pack8_gemv_fp16_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "pack8_bf16_f32_out"),
        gguf_q4_k_pack8_gemv_bf16_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "linear", "gguf_q4_k", "pack8_bf16_bf16_out"),
        gguf_q4_k_pack8_gemv_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q4_k_m",
            "pack8_full_k_grid_y_native_exact_bf16_bf16_out",
        ),
        gguf_q4_k_pack8_gemv_bf16_bf16_out,
        replace=replace,
    )
    for variant, fn in _EXTRA_Q4_K_WRAPPERS.items():
        register(KernelKey("hip_gfx1100", "linear", "gguf_q4_k", variant), fn, replace=replace)
    for variant in (
        "pack8_bf16_residual_bf16_out",
        "pack8_prefill_bf16_residual_bf16_out",
    ):
        register(
            KernelKey(
                "hip_gfx1100",
                "linear+residual",
                "gguf_q4_k",
                variant,
            ),
            gguf_q4_k_pack8_prefill_bf16_residual_bf16_out,
            replace=replace,
        )
    register(
        KernelKey(
            "hip_gfx1100",
            "linear_pair_silu",
            "gguf_q4_k",
            "pack8_dual_rowtile_bf16_bf16_out",
        ),
        gguf_q4_k_pack8_dual_rowtile_silu_bf16_bf16_out,
        replace=replace,
    )


    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out",
        ),
        gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_grouped_prefill_staged_out8_bf16_bf16_out",
        ),
        gguf_q4_k_selected_grouped_prefill_staged_out8_bf16_bf16_out,
        replace=replace,
    )


def _launch(
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _validate(rows, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_selected(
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
    threads: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _validate_selected(x_rows, rows, num_experts, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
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
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def _launch_pack8(
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    scales_ptr: int,
    mins_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    launch_threads = _pack8_threads(in_features, threads, rows=rows)
    _validate(rows, in_features, out_features, launch_threads, require_pack8=True)
    library = library or build_gguf_q4_k_gemv(load=True)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(scales_ptr),
        ctypes.c_void_p(mins_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(launch_threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_pack8_dual_prefill_bf16_bf16_out(
    x_ptr: int,
    qweight_a_ptr: int,
    scales_a_ptr: int,
    mins_a_ptr: int,
    qweight_b_ptr: int,
    scales_b_ptr: int,
    mins_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    launch_threads = _pack8_threads(in_features, threads)
    _validate(rows, in_features, out_features, launch_threads, require_pack8=True)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PACK8_DUAL_BF16_BF16_OUT)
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
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(scales_a_ptr),
        ctypes.c_void_p(mins_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(scales_b_ptr),
        ctypes.c_void_p(mins_b_ptr),
        ctypes.c_void_p(out_a_ptr),
        ctypes.c_void_p(out_b_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(launch_threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_pack8_dual_silu_bf16_bf16_out(
    x_ptr: int,
    qweight_a_ptr: int,
    scales_a_ptr: int,
    mins_a_ptr: int,
    qweight_b_ptr: int,
    scales_b_ptr: int,
    mins_b_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    launch_threads = _pack8_threads(in_features, threads)
    _validate(rows, in_features, out_features, launch_threads, require_pack8=True)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_PACK8_DUAL_SILU_BF16_BF16_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(scales_a_ptr),
        ctypes.c_void_p(mins_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(scales_b_ptr),
        ctypes.c_void_p(mins_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(launch_threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _pack8_threads(in_features: int, threads: int, *, rows: int = 0) -> int:
    # Wider reductions are explicit registered schedules, never the reference.
    return threads or 32


def _validate_selected(
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    threads: int,
) -> None:
    if x_rows <= 0:
        raise ValueError("x_rows must be positive")
    if rows <= 0 or rows % x_rows != 0:
        raise ValueError("rows must be positive and divisible by x_rows")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    _validate(rows, in_features, out_features, threads)


def _validate(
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
    if in_features % _Q4_K_BLOCK != 0:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    if require_pack8 and out_features % 8 != 0:
        raise ValueError("out_features must be divisible by 8 for GGUF Q4_K pack8")
    allowed_threads = {32, 64, 128} if require_pack8 else _ALLOWED_THREADS
    if threads not in allowed_threads:
        allowed = ", ".join(str(value) for value in sorted(allowed_threads))
        raise ValueError(f"threads must be one of {allowed}")


def _check_launch(runtime: HipRuntime, err: int) -> None:
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _make_raw_wrapper(symbol: str):
    def wrapper(*args, **kwargs) -> None:
        kwargs.setdefault("threads", 128)
        kwargs.setdefault("stream", 0)
        kwargs.setdefault("library", None)
        kwargs.setdefault("runtime", None)
        _launch(symbol, *args, **kwargs)

    return wrapper


def _make_pack8_wrapper(symbol: str):
    def wrapper(*args, **kwargs) -> None:
        kwargs.setdefault("threads", 0)
        kwargs.setdefault("stream", 0)
        kwargs.setdefault("library", None)
        kwargs.setdefault("runtime", None)
        _launch_pack8(symbol, *args, **kwargs)

    return wrapper


def gguf_q4_k_selected_dual_gemv_bf16_bf16_out(
    x_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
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
    _validate_selected(x_rows, rows, num_experts, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTED_DUAL_BF16_BF16_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(selected_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_a_ptr),
        ctypes.c_void_p(out_b_ptr),
        ctypes.c_int64(x_rows),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_silu_gemv_bf16_bf16_out(
    x_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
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
    """Run exact raw-Q4 dual gate/up plus BF16-boundary SiLU product."""

    _validate_selected(x_rows, rows, num_experts, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTED_DUAL_SILU_BF16_BF16_OUT)
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr, selected_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        x_rows, rows, num_experts, in_features, out_features, threads, stream,
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out(
    xq_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run one-plane Q8_1 DP4A Q4 dual+SiLU with exact logical128/t64."""

    _validate_selected(x_rows, rows, num_experts, in_features, out_features, 128)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(
        library,
        _SYMBOL_SELECTED_DUAL_Q8_1_DP4A_SILU_LOGICAL128_T64_BF16_BF16_OUT,
    )
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        xq_ptr, selected_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        x_rows, rows, num_experts, in_features, out_features, stream,
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out(
    xq_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the #22 R11 warp-per-expert Q8_1 DP4A Q4 dual+SiLU.

    One block per output column with 32*rows threads; warp w serves
    expert row w (rows <= 12); lanes stride the 4-element groups by 32 with the same
    per-group DP4A arithmetic as the logical128/t64 incumbent. Warp
    shuffle reductions, no barriers. T1 versus the incumbent (reduction
    order differs; per-group expression preserved).
    """

    if rows > 12:
        raise ValueError("warp256 dual+SiLU requires rows <= 12")
    _validate_selected(x_rows, rows, num_experts, in_features, out_features, 256)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(
        library,
        "hipengine_gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out",
    )
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        xq_ptr, selected_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        x_rows, rows, num_experts, in_features, out_features, stream,
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out(
    x_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    x_rows: int,
    rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run exact logical-128 selected Q4 dual+SiLU with 64 physical threads."""

    _validate_selected(x_rows, rows, num_experts, in_features, out_features, 128)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(
        library, _SYMBOL_SELECTED_DUAL_SILU_LOGICAL128_T64_BF16_BF16_OUT
    )
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr, selected_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        x_rows, rows, num_experts, in_features, out_features, stream,
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out(
    x_ptr: int, selected_ptr: int, qweight_a_ptr: int, qweight_b_ptr: int, out_ptr: int,
    x_rows: int, rows: int, num_experts: int, in_features: int, out_features: int,
    *, stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Run exact fused Q4_K gate/up on one physical wave per output."""
    if (x_rows, rows, num_experts, in_features, out_features) != (1, 8, 256, 2048, 512):
        raise ValueError("fixed Q4_K gate/up requires one input, eight routes, E256/K2048/N512")
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, f"hipengine_gguf_q4_k_{Q4_GATE_DECODE_NATIVE_VARIANT}")
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    _check_launch(runtime, fn(
        x_ptr, selected_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        x_rows, rows, num_experts, in_features, out_features, stream,
    ))


def gguf_q4_k_quantize_bf16_q8_1(
    x_ptr: int,
    xq_ptr: int,
    rows: int,
    in_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Quantize BF16 activation rows to GGML-compatible q8_1 blocks."""

    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or in_features % _Q8_1_BLOCK != 0:
        raise ValueError("in_features must be positive and divisible by q8_1 block size 32")
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_QUANTIZE_BF16_Q8_1)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(xq_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_quantize_bf16_q8_1x2(
    x_ptr: int,
    xq_ptr: int,
    rows: int,
    in_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Quantize BF16 rows to primary plus residual Q8_1 planes."""

    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or in_features % _Q8_1_BLOCK != 0:
        raise ValueError(
            "in_features must be positive and divisible by q8_1 block size 32"
        )
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_QUANTIZE_BF16_Q8_1X2)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(xq_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_quantize_bf16_q8_1x2_interleaved(
    x_ptr: int,
    xq_ptr: int,
    rows: int,
    layout_rows: int,
    in_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Quantize BF16 rows to the interleaved Q8_1x2 activation layout."""

    if rows <= 0:
        raise ValueError("rows must be positive")
    if layout_rows not in (4, 8) or rows > layout_rows:
        raise ValueError(
            "layout_rows must be 4 or 8 and at least rows"
        )
    if in_features <= 0 or in_features % _Q8_1_BLOCK != 0:
        raise ValueError(
            "in_features must be positive and divisible by q8_1 block size 32"
        )
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_QUANTIZE_BF16_Q8_1X2_INTERLEAVED)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(xq_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(layout_rows),
        ctypes.c_int64(in_features),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_quantize_f32_q8_1(
    x_ptr: int,
    xq_ptr: int,
    rows: int,
    in_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Quantize F32 activation rows to GGML-compatible q8_1 blocks."""

    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or in_features % _Q8_1_BLOCK != 0:
        raise ValueError("in_features must be positive and divisible by q8_1 block size 32")
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_QUANTIZE_F32_Q8_1)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(xq_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out(
    xq_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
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
    """Launch selected-dual Q4_K GEMV against prequantized q8_1 activation rows."""

    _validate_selected(x_rows, rows, num_experts, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTED_DUAL_Q8_1_DP4A_BF16_BF16_OUT)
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(xq_ptr),
        ctypes.c_void_p(selected_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_a_ptr),
        ctypes.c_void_p(out_b_ptr),
        ctypes.c_int64(x_rows),
        ctypes.c_int64(rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    _check_launch(runtime, err)


def gguf_q4_k_selected_dual_dp4a_gemv_bf16_bf16_out(
    x_ptr: int,
    selected_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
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
    """Diagnostic q8_1+sudot4 POC with the same ABI as selected-dual GEMV."""

    _validate_selected(x_rows, rows, num_experts, in_features, out_features, threads)
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()

    from hipengine.core.memory import free, malloc

    q8_blocks = x_rows * (in_features // _Q8_1_BLOCK)
    xq = malloc(q8_blocks * _Q8_1_BLOCK_BYTES, runtime=runtime)
    try:
        gguf_q4_k_quantize_bf16_q8_1(
            x_ptr,
            xq.ptr,
            x_rows,
            in_features,
            stream=stream,
            library=library,
            runtime=runtime,
        )
        gguf_q4_k_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out(
            xq.ptr,
            selected_ptr,
            qweight_a_ptr,
            qweight_b_ptr,
            out_a_ptr,
            out_b_ptr,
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
        if stream:
            runtime.stream_synchronize(stream)
        else:
            runtime.device_synchronize()
    finally:
        free(xq, runtime=runtime)


def _make_selected_wrapper(symbol: str):
    def wrapper(*args, **kwargs) -> None:
        kwargs.setdefault("threads", 128)
        kwargs.setdefault("stream", 0)
        kwargs.setdefault("library", None)
        kwargs.setdefault("runtime", None)
        _launch_selected(symbol, *args, **kwargs)

    return wrapper


gguf_q4_k_selected_gemv_f32_f32_out = _make_selected_wrapper(
    "hipengine_gguf_q4_k_selected_gemv_f32_f32_out"
)
gguf_q4_k_selected_gemv_bf16_bf16_out = _make_selected_wrapper(_SYMBOL_SELECTED_BF16_BF16_OUT)
gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out = _make_selected_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out"
)
gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out = _make_selected_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out"
)
gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out = _make_selected_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out"
)


def _make_pairrows_f32_wrapper(symbol):
    def launch(
        x_ptr: int, pairs_ptr: int, qweight_ptr: int, out_ptr: int,
        x_rows: int, rows: int, num_experts: int, in_features: int, out_features: int,
        *, pair_count: int, stream: int = 0, library=None, runtime=None,
    ) -> None:
        """Project paired FP32 routes. The int32 map must cover each route once."""
        library = library or build_gguf_q4_k_gemv()
        runtime = runtime or get_hip_runtime()
        fn = getattr(library, symbol)
        fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        status = fn(x_ptr, pairs_ptr, qweight_ptr, out_ptr, x_rows, rows, num_experts,
                    in_features, out_features, pair_count, stream)
        if status:
            runtime.check(status)

    return launch


gguf_q4_k_selected_wavecol_pairrows_f32 = _make_pairrows_f32_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_pairrows_f32"
)
gguf_q4_k_selected_wavecol_pairrows_uniform_f32 = _make_pairrows_f32_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_f32"
)
gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32 = _make_pairrows_f32_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32"
)
gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32 = _make_pairrows_f32_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32"
)
gguf_q4_k_selected_wavecol_pairrows_routebranch_f32 = _make_pairrows_f32_wrapper(
    "hipengine_gguf_q4_k_selected_wavecol_pairrows_routebranch_f32"
)


def gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project one block's compact rows with eight-way expert-weight reuse.

    One block per (expert, out_col) walks that expert's own compact rows, so a
    prefill block dequantizes each weight element once per column instead of
    once per row that selected the expert. Outputs are bit-identical to
    ``gguf_q4_k_selected_gemv_bf16_bf16_out`` at the same block size, which the
    kernel's k-stride is, so the two are interchangeable and the choice between
    them is a cost decision (``tests/test_unit_gemma4_expert_route.py``).
    """

    if compact_rows <= 0 or num_experts <= 0:
        raise ValueError("compact_rows and num_experts must be positive")
    if in_features <= 0 or in_features % 256 or out_features <= 0:
        raise ValueError("Q4_K grouped projection has invalid feature geometry")
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTED_GROUPED_PREFILL_BF16_BF16_OUT)
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_grouped_prefill_staged_out8_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project one block's compact rows with staged activations and hoisted metadata.

    Same ABI, same reduction and therefore the same bits as
    ``gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out``; it
    differs in how the bytes are fetched. The block's expert rows are staged in
    shared memory so they are read from L2 once per eight output columns instead
    of once per column, and each column's ``d * scale`` / ``dmin * min`` pairs are
    hoisted into shared memory per 32-element sub-block so the inner loop does one
    byte load and two flops instead of re-extracting the metadata per element.
    """

    if compact_rows <= 0 or num_experts <= 0:
        raise ValueError("compact_rows and num_experts must be positive")
    if in_features <= 0 or in_features % 256 or out_features <= 0:
        raise ValueError("Q4_K grouped projection has invalid feature geometry")
    library = library or build_gguf_q4_k_gemv(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_SELECTED_GROUPED_PREFILL_STAGED_OUT8_BF16_BF16_OUT)
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_ptr),
        ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


gguf_q4_k_selected_pack8_gemv_f32_f32_out = _make_selected_wrapper(
    "hipengine_gguf_q4_k_selected_pack8_gemv_f32_f32_out"
)
gguf_q4_k_selected_pack8_gemv_bf16_bf16_out = _make_selected_wrapper(
    _SYMBOL_SELECTED_PACK8_BF16_BF16_OUT
)
gguf_q4_k_gemv_f32_fp16_out = _make_raw_wrapper(_SYMBOL_F32_FP16_OUT)
gguf_q4_k_gemv_fp16_fp16_out = _make_raw_wrapper(_SYMBOL_FP16_FP16_OUT)
gguf_q4_k_gemv_bf16_fp16_out = _make_raw_wrapper(_SYMBOL_BF16_FP16_OUT)
gguf_q4_k_prefill_f32_f32_out = _make_raw_wrapper(_SYMBOL_F32_F32_OUT)
gguf_q4_k_prefill_f32_fp16_out = _make_raw_wrapper(_SYMBOL_F32_FP16_OUT)
gguf_q4_k_prefill_fp16_f32_out = _make_raw_wrapper(_SYMBOL_FP16_F32_OUT)
gguf_q4_k_prefill_fp16_fp16_out = _make_raw_wrapper(_SYMBOL_FP16_FP16_OUT)
gguf_q4_k_prefill_bf16_f32_out = _make_raw_wrapper(_SYMBOL_BF16_F32_OUT)
gguf_q4_k_prefill_bf16_fp16_out = _make_raw_wrapper(_SYMBOL_BF16_FP16_OUT)
gguf_q4_k_prefill_bf16_bf16_out = _make_raw_wrapper(_SYMBOL_BF16_BF16_OUT)
# Small-B weight-amortized verifier variant (rows in [2, 8]); same launch ABI.
gguf_q4_k_gemv_rowtile_f32_f32_out = _make_raw_wrapper(_SYMBOL_ROWTILE_F32_F32_OUT)
gguf_q4_k_gemv_rowtile_bf16_f32_out = _make_raw_wrapper(_SYMBOL_ROWTILE_BF16_F32_OUT)
gguf_q4_k_gemv_rowtile_bf16_bf16_out = _make_raw_wrapper(_SYMBOL_ROWTILE_BF16_BF16_OUT)
gguf_q4_k_pack8_gemv_f32_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_F32_FP16_OUT)
gguf_q4_k_pack8_gemv_fp16_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_FP16_FP16_OUT)
gguf_q4_k_pack8_gemv_bf16_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_BF16_FP16_OUT)
gguf_q4_k_pack8_prefill_f32_f32_out = _make_pack8_wrapper(_SYMBOL_PACK8_F32_F32_OUT)
gguf_q4_k_pack8_prefill_f32_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_F32_FP16_OUT)
gguf_q4_k_pack8_prefill_fp16_f32_out = _make_pack8_wrapper(_SYMBOL_PACK8_FP16_F32_OUT)
gguf_q4_k_pack8_prefill_fp16_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_FP16_FP16_OUT)
gguf_q4_k_pack8_prefill_bf16_f32_out = _make_pack8_wrapper(_SYMBOL_PACK8_BF16_F32_OUT)
gguf_q4_k_pack8_prefill_bf16_fp16_out = _make_pack8_wrapper(_SYMBOL_PACK8_BF16_FP16_OUT)
gguf_q4_k_pack8_prefill_bf16_bf16_out = _make_pack8_wrapper(_SYMBOL_PACK8_BF16_BF16_OUT)
gguf_q4_k_pack8_exact_prefill_tile8x8_bf16_bf16_out = _make_pack8_wrapper(
    _SYMBOL_PACK8_EXACT_PREFILL_TILE8X8_BF16_BF16_OUT
)

_EXTRA_Q4_K_WRAPPERS = {
    "gemv_f32_fp16_out": gguf_q4_k_gemv_f32_fp16_out,
    "gemv_fp16_fp16_out": gguf_q4_k_gemv_fp16_fp16_out,
    "gemv_bf16_fp16_out": gguf_q4_k_gemv_bf16_fp16_out,
    "selected_gemv_f32_f32_out": gguf_q4_k_selected_gemv_f32_f32_out,
    "selected_gemv_bf16_bf16_out": gguf_q4_k_selected_gemv_bf16_bf16_out,
    "selected_dual_gemv_bf16_bf16_out": gguf_q4_k_selected_dual_gemv_bf16_bf16_out,
    "selected_dual_silu_gemv_bf16_bf16_out": gguf_q4_k_selected_dual_silu_gemv_bf16_bf16_out,
    "selected_dual_silu_logical128_t64_gemv_bf16_bf16_out": gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out,
    "selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out": gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out,
    "selected_dual_dp4a_gemv_bf16_bf16_out": gguf_q4_k_selected_dual_dp4a_gemv_bf16_bf16_out,
    "selected_pack8_gemv_f32_f32_out": gguf_q4_k_selected_pack8_gemv_f32_f32_out,
    "selected_wavecol_gemv_f32_f32_out": _make_selected_wrapper(
        "hipengine_gguf_q4_k_selected_wavecol_gemv_f32_f32_out"
    ),
    "selected_pack8_gemv_bf16_bf16_out": gguf_q4_k_selected_pack8_gemv_bf16_bf16_out,
    "prefill_f32_f32_out": gguf_q4_k_prefill_f32_f32_out,
    "prefill_f32_fp16_out": gguf_q4_k_prefill_f32_fp16_out,
    "prefill_fp16_f32_out": gguf_q4_k_prefill_fp16_f32_out,
    "prefill_fp16_fp16_out": gguf_q4_k_prefill_fp16_fp16_out,
    "prefill_bf16_f32_out": gguf_q4_k_prefill_bf16_f32_out,
    "prefill_bf16_fp16_out": gguf_q4_k_prefill_bf16_fp16_out,
    "prefill_bf16_bf16_out": gguf_q4_k_prefill_bf16_bf16_out,
    "rowtile_f32_f32_out": gguf_q4_k_gemv_rowtile_f32_f32_out,
    "rowtile_bf16_f32_out": gguf_q4_k_gemv_rowtile_bf16_f32_out,
    "rowtile_bf16_bf16_out": gguf_q4_k_gemv_rowtile_bf16_bf16_out,
    "pack8_f32_fp16_out": gguf_q4_k_pack8_gemv_f32_fp16_out,
    "pack8_fp16_fp16_out": gguf_q4_k_pack8_gemv_fp16_fp16_out,
    "pack8_bf16_fp16_out": gguf_q4_k_pack8_gemv_bf16_fp16_out,
    "pack8_prefill_f32_f32_out": gguf_q4_k_pack8_prefill_f32_f32_out,
    "pack8_prefill_f32_fp16_out": gguf_q4_k_pack8_prefill_f32_fp16_out,
    "pack8_prefill_fp16_f32_out": gguf_q4_k_pack8_prefill_fp16_f32_out,
    "pack8_prefill_fp16_fp16_out": gguf_q4_k_pack8_prefill_fp16_fp16_out,
    "pack8_prefill_bf16_f32_out": gguf_q4_k_pack8_prefill_bf16_f32_out,
    "pack8_prefill_bf16_fp16_out": gguf_q4_k_pack8_prefill_bf16_fp16_out,
    "pack8_prefill_bf16_bf16_out": gguf_q4_k_pack8_prefill_bf16_bf16_out,
    "pack8_rowtile_bf16_bf16_out": gguf_q4_k_pack8_rowtile_bf16_bf16_out,
    "pack8_exact_prefill_tile8x8_bf16_bf16_out": gguf_q4_k_pack8_exact_prefill_tile8x8_bf16_bf16_out,
}

register_gguf_q4_k_gemv_kernels()


__all__ = [
    "build_gguf_q4_k_gemv",
    "gguf_q4_k_gemv_bf16_bf16_out",
    "gguf_q4_k_gemv_bf16_f32_out",
    "gguf_q4_k_gemv_bf16_fp16_out",
    "gguf_q4_k_quantize_bf16_q8_1",
    "gguf_q4_k_quantize_bf16_q8_1x2",
    "gguf_q4_k_quantize_bf16_q8_1x2_interleaved",
    "gguf_q4_k_quantize_f32_q8_1",
    "gguf_q4_k_selected_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out",
    "gguf_q4_k_selected_dual_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_dual_silu_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_dual_dp4a_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out",
    "gguf_q4_k_selected_pack8_gemv_bf16_bf16_out",
    "gguf_q4_k_gemv_f32_f32_out",
    "gguf_q4_k_gemv_f32_fp16_out",
    "gguf_q4_k_gemv_fp16_f32_out",
    "gguf_q4_k_gemv_fp16_fp16_out",
    "gguf_q4_k_gemv_rowtile_f32_f32_out",
    "gguf_q4_k_gemv_rowtile_bf16_f32_out",
    "gguf_q4_k_gemv_rowtile_bf16_bf16_out",
    "gguf_q4_k_pack8_dual_prefill_bf16_bf16_out",
    "gguf_q4_k_pack8_dual_silu_bf16_bf16_out",
    "gguf_q4_k_pack8_dual_rowtile_silu_bf16_bf16_out",
    "gguf_q4_k_pack8_gemv_bf16_bf16_out",
    "gguf_q4_k_pack8_gemv_bf16_f32_out",
    "gguf_q4_k_pack8_gemv_bf16_fp16_out",
    "gguf_q4_k_pack8_gemv_f32_f32_out",
    "gguf_q4_k_pack8_gemv_f32_fp16_out",
    "gguf_q4_k_pack8_gemv_fp16_f32_out",
    "gguf_q4_k_pack8_gemv_fp16_fp16_out",
    "gguf_q4_k_pack8_rowtile_bf16_bf16_out",
    "gguf_q4_k_pack8_exact_prefill_tile8x8_bf16_bf16_out",
    "gguf_q4_k_pack8_preload_bf16_bf16_out",
    "gguf_q4_k_pack8_prefill_bf16_bf16_out",
    "gguf_q4_k_pack8_prefill_bf16_residual_bf16_out",
    "gguf_q4_k_pack8_prefill_bf16_f32_out",
    "gguf_q4_k_pack8_prefill_bf16_fp16_out",
    "gguf_q4_k_pack8_prefill_f32_f32_out",
    "gguf_q4_k_pack8_prefill_f32_fp16_out",
    "gguf_q4_k_pack8_prefill_fp16_f32_out",
    "gguf_q4_k_pack8_prefill_fp16_fp16_out",
    "gguf_q4_k_prefill_bf16_bf16_out",
    "gguf_q4_k_prefill_bf16_f32_out",
    "gguf_q4_k_prefill_bf16_fp16_out",
    "gguf_q4_k_prefill_f32_f32_out",
    "gguf_q4_k_prefill_f32_fp16_out",
    "gguf_q4_k_prefill_fp16_f32_out",
    "gguf_q4_k_prefill_fp16_fp16_out",
    "plan_gguf_q4_k_gemv_build",
    "register_gguf_q4_k_gemv_kernels",
]
