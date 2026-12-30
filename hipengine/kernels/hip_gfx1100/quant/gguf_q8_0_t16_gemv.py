"""Raw-pointer wrappers for GGUF Q8_0 T16 GEMV decode kernels.

P9.H3 Q8T16 implementation slice.  These wrappers consume the replacement
layout produced by :func:`hipengine.quant.gguf_t16.repack_gguf_q8_0_tile16`:
``tiles[out_tiles16, blocks_per_row, 544]``.  The dense single-output kernel is
for ordinary Q8_0 projections; the dual variant emits concatenated gate/up
outputs for shared-expert decode once runtime dispatch is wired.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gguf_q8_0_t16_gemv.hip")
_OUTPUT_NAME = "gguf_q8_0_t16_gemv.so"
_Q8_0_SINGLE_BF16 = "hipengine_gguf_q8_0_t16_gemv_decode_bf16_bf16_out"
_Q8_0_SINGLE_ROWTILE4_BF16 = "hipengine_gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out"
_Q8_0_SINGLE_ROWTILE4_F32_BF16 = (
    "hipengine_gguf_q8_0_t16_gemv_decode_rowtile4_f32_bf16_out"
)
_Q8_0_SINGLE_FP16 = "hipengine_gguf_q8_0_t16_gemv_decode_fp16_fp16_out"
_Q8_0_SINGLE_F32_BF16 = "hipengine_gguf_q8_0_t16_gemv_decode_f32_bf16_out"
_Q8_0_DUAL_BF16 = "hipengine_gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out"
_Q8_0_DUAL_FP16 = "hipengine_gguf_q8_0_t16_dual_gate_up_gemv_decode_fp16_fp16_out"
_Q8_0_DUAL_SPLIT_BF16 = "hipengine_gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out"
_Q8_0_DUAL_SPLIT_FP16 = "hipengine_gguf_q8_0_t16_dual_gemv_decode_fp16_fp16_out"
_Q8_0_DUAL_SPLIT_ROWTILE2_BF16 = "hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile2_bf16_bf16_out"
_Q8_0_DUAL_SPLIT_ROWTILE4_BF16 = "hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out"
_Q8_0_DUAL_SPLIT_ROWTILE4_COL8_BF16 = "hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out"
_Q8_0_TRIPLE_SPLIT_BF16 = "hipengine_gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out"
_Q8_0_TRIPLE_SPLIT_ROWTILE4_BF16 = "hipengine_gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out"
_Q8_0_TRIPLE_SPLIT_FP16 = "hipengine_gguf_q8_0_t16_triple_gemv_decode_fp16_fp16_out"
_Q8_0_BLOCK = 32
_T16_COLS = 16
_DEFAULT_THREADS = 128
_ALLOWED_THREADS = frozenset({64, 128})
# The dual_split owner is the only member of this family that takes a wider
# block; see valid_split_threads in the .hip.
_ALLOWED_SPLIT_THREADS = frozenset({64, 128, 256, 512, 1024})
# Preserve the reference wrapper default. The runtime's backend/row/shape
# capability selects 256 explicitly for the qualified gfx1100 SSM pair.
# Other shapes, peer backends and standalone reference calls retain 128.
_DUAL_SPLIT_DEFAULT_THREADS = 128
# Only the two plain dual_split entry points drive q8_0_t16_dual_split_gemv_
# kernel, whose block size only sets how many waves share the k chain. The
# rowtile entry points share this Python launcher but drive kernels with
# narrower launch bounds, so they keep the family default.
_WIDE_SPLIT_SYMBOLS = frozenset({_Q8_0_DUAL_SPLIT_BF16, _Q8_0_DUAL_SPLIT_FP16})


def plan_gguf_q8_0_t16_gemv_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gguf_q8_0_t16_gemv",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=("-mcumode",),
        output_name=_OUTPUT_NAME,
    )


def build_gguf_q8_0_t16_gemv(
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
        family="gguf_q8_0_t16_gemv",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=("-mcumode",),
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


_Q8_0_T16_GEMV_LIBRARY: ctypes.CDLL | None = None


def _q8_0_t16_gemv_library() -> ctypes.CDLL:
    """Memoized default build so per-call launches skip build_hip entirely.

    The per-call launch path calls ``build_gguf_q8_0_t16_gemv(load=True)`` on
    every launch (~19 us/call of build_hip fast-path overhead even on a cache
    hit); at 141 launches/step that is ~2.6 ms/step of host CPU that lands on
    the critical path. Hoist it once, mirroring the router library pattern.
    """

    global _Q8_0_T16_GEMV_LIBRARY
    if _Q8_0_T16_GEMV_LIBRARY is None:
        _Q8_0_T16_GEMV_LIBRARY = build_gguf_q8_0_t16_gemv(load=True)
    return _Q8_0_T16_GEMV_LIBRARY


def gguf_q8_0_t16_gemv_decode_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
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
    """Launch BF16 dense single-output Q8T16 GEMV decode."""

    _launch_single(
        _Q8_0_SINGLE_BF16,
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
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
    """Launch BF16 dense Q8T16 GEMV with four verifier rows per block."""

    _launch_single(
        _Q8_0_SINGLE_ROWTILE4_BF16,
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_gemv_decode_rowtile4_f32_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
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
    """Launch exact rowtile Q8T16 GEMV with FP32 input and BF16 output."""

    _launch_single(
        _Q8_0_SINGLE_ROWTILE4_F32_BF16,
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_gemv_decode_fp16_fp16_out(
    x_ptr: int,
    tiles_ptr: int,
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
    """Launch FP16 dense single-output Q8T16 GEMV decode."""

    _launch_single(
        _Q8_0_SINGLE_FP16,
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_gemv_decode_f32_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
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
    """Launch F32-input, BF16-output dense single Q8T16 GEMV decode."""

    _launch_single(
        _Q8_0_SINGLE_F32_BF16,
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 dense fused gate+up Q8T16 GEMV decode."""

    _launch_dual(
        _Q8_0_DUAL_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gate_up_gemv_decode_fp16_fp16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch FP16 dense fused gate+up Q8T16 GEMV decode."""

    _launch_dual(
        _Q8_0_DUAL_FP16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 dense dual Q8T16 GEMV decode into separate outputs."""

    _launch_dual_split(
        _Q8_0_DUAL_SPLIT_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_fp16_fp16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch FP16 dense dual Q8T16 GEMV decode into separate outputs."""

    _launch_dual_split(
        _Q8_0_DUAL_SPLIT_FP16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_rowtile2_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 exact dual Q8T16 GEMV with two verifier rows per block."""

    _launch_dual_split(
        _Q8_0_DUAL_SPLIT_ROWTILE2_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 exact dual Q8T16 GEMV with four verifier rows per block."""

    _launch_dual_split(
        _Q8_0_DUAL_SPLIT_ROWTILE4_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_rowtile8_bf16_bf16_out(
    x_ptr: int, tiles_a_ptr: int, tiles_b_ptr: int, out_a_ptr: int, out_b_ptr: int,
    rows: int, in_features: int, out_features_a: int, out_features_b: int,
    *, threads: int = 0, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project eight BF16 QKV and gate rows with decode reductions."""
    if (rows, in_features, out_features_a, out_features_b) != (8, 2048, 8192, 4096) or threads not in (0, 128):
        raise ValueError('Q8 dual rowtile8 requires eight 2048→8192+4096 rows and 128 threads')
    _launch_dual_split(
        'hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile8_bf16_bf16_out',
        x_ptr, tiles_a_ptr, tiles_b_ptr, out_a_ptr, out_b_ptr,
        rows, in_features, out_features_a, out_features_b, threads,
        stream=stream, library=library, runtime=runtime,
    )


def gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch rowtile4 Q8T16 pair with eight output columns per block."""

    _launch_dual_split(
        _Q8_0_DUAL_SPLIT_ROWTILE4_COL8_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        out_a_ptr,
        out_b_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    tiles_c_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    out_features_c: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 dense triple Q8T16 GEMV decode into separate outputs."""

    _launch_triple_split(
        _Q8_0_TRIPLE_SPLIT_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        tiles_c_ptr,
        out_a_ptr,
        out_b_ptr,
        out_c_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        out_features_c,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_triple_gemv_decode_rowtile8_bf16_bf16_out(
    x_ptr: int, tiles_a_ptr: int, tiles_b_ptr: int, tiles_c_ptr: int,
    out_a_ptr: int, out_b_ptr: int, out_c_ptr: int, rows: int, in_features: int,
    out_features_a: int, out_features_b: int, out_features_c: int,
    *, threads: int = 0, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Project eight BF16 Q/K/V rows with decode reductions."""
    shape = (rows, in_features, out_features_a, out_features_b, out_features_c)
    if shape != (8, 2048, 8192, 512, 512) or threads not in (0, 128):
        raise ValueError('Q8 triple rowtile8 requires eight 2048→8192+512+512 rows and 128 threads')
    _launch_triple_split(
        'hipengine_gguf_q8_0_t16_triple_gemv_decode_rowtile8_bf16_bf16_out',
        x_ptr, tiles_a_ptr, tiles_b_ptr, tiles_c_ptr, out_a_ptr, out_b_ptr, out_c_ptr,
        rows, in_features, out_features_a, out_features_b, out_features_c, threads,
        stream=stream, library=library, runtime=runtime,
    )


def gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    tiles_c_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    out_features_c: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 dense triple Q8T16 GEMV with four verifier rows per block."""

    _launch_triple_split(
        _Q8_0_TRIPLE_SPLIT_ROWTILE4_BF16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        tiles_c_ptr,
        out_a_ptr,
        out_b_ptr,
        out_c_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        out_features_c,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q8_0_t16_triple_gemv_decode_fp16_fp16_out(
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    tiles_c_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    out_features_c: int,
    *,
    threads: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch FP16 dense triple Q8T16 GEMV decode into separate outputs."""

    _launch_triple_split(
        _Q8_0_TRIPLE_SPLIT_FP16,
        x_ptr,
        tiles_a_ptr,
        tiles_b_ptr,
        tiles_c_ptr,
        out_a_ptr,
        out_b_ptr,
        out_c_ptr,
        rows,
        in_features,
        out_features_a,
        out_features_b,
        out_features_c,
        threads,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _launch_single(
    symbol: str,
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(rows, in_features)
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    if out_features % _T16_COLS != 0:
        raise ValueError("out_features must be a multiple of 16 (T16 tile)")
    threads = _resolve_threads(threads)
    library = library or _q8_0_t16_gemv_library()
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
        ctypes.c_void_p(tiles_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_dual(
    symbol: str,
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    threads: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(rows, in_features)
    if out_features_a <= 0 or out_features_b <= 0:
        raise ValueError("out_features_a/out_features_b must be positive")
    if out_features_a % _T16_COLS != 0 or out_features_b % _T16_COLS != 0:
        raise ValueError("out_features_a/out_features_b must be multiples of 16 (T16 tile)")
    threads = _resolve_threads(threads)
    library = library or _q8_0_t16_gemv_library()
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(tiles_a_ptr),
        ctypes.c_void_p(tiles_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_dual_split(
    symbol: str,
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    threads: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(rows, in_features)
    if out_features_a <= 0 or out_features_b <= 0:
        raise ValueError("out_features_a/out_features_b must be positive")
    if out_features_a % _T16_COLS != 0 or out_features_b % _T16_COLS != 0:
        raise ValueError("out_features_a/out_features_b must be multiples of 16 (T16 tile)")
    wide = symbol in _WIDE_SPLIT_SYMBOLS
    threads = _resolve_threads(
        threads,
        default=_DUAL_SPLIT_DEFAULT_THREADS if wide else _DEFAULT_THREADS,
        allowed=_ALLOWED_SPLIT_THREADS if wide else _ALLOWED_THREADS,
    )
    library = library or _q8_0_t16_gemv_library()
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(tiles_a_ptr),
        ctypes.c_void_p(tiles_b_ptr),
        ctypes.c_void_p(out_a_ptr),
        ctypes.c_void_p(out_b_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_triple_split(
    symbol: str,
    x_ptr: int,
    tiles_a_ptr: int,
    tiles_b_ptr: int,
    tiles_c_ptr: int,
    out_a_ptr: int,
    out_b_ptr: int,
    out_c_ptr: int,
    rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    out_features_c: int,
    threads: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(rows, in_features)
    if out_features_a <= 0 or out_features_b <= 0 or out_features_c <= 0:
        raise ValueError("out_features_a/out_features_b/out_features_c must be positive")
    if out_features_a % _T16_COLS != 0 or out_features_b % _T16_COLS != 0 or out_features_c % _T16_COLS != 0:
        raise ValueError("out_features_a/out_features_b/out_features_c must be multiples of 16 (T16 tile)")
    threads = _resolve_threads(threads)
    library = library or _q8_0_t16_gemv_library()
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(tiles_a_ptr),
        ctypes.c_void_p(tiles_b_ptr),
        ctypes.c_void_p(tiles_c_ptr),
        ctypes.c_void_p(out_a_ptr),
        ctypes.c_void_p(out_b_ptr),
        ctypes.c_void_p(out_c_ptr),
        ctypes.c_int64(rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(out_features_c),
        ctypes.c_int64(threads),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _check_common(rows: int, in_features: int) -> None:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0:
        raise ValueError("in_features must be positive")
    if in_features % _Q8_0_BLOCK != 0:
        raise ValueError("in_features must be divisible by GGUF Q8_0 block size 32")


def _resolve_threads(
    threads: int,
    *,
    default: int = _DEFAULT_THREADS,
    allowed: frozenset[int] = _ALLOWED_THREADS,
) -> int:
    threads = default if int(threads) == 0 else int(threads)
    if threads not in allowed:
        values = ", ".join(str(value) for value in sorted(allowed))
        raise ValueError(f"threads must be one of {values} or 0 for default")
    return threads


def register_gguf_q8_0_t16_gemv_kernels(*, replace: bool = True) -> None:
    """Register P9.H3 Q8T16 GEMV decode kernels."""

    for variant, fn in (
        ("t16_gemv_decode_bf16_bf16_out", gguf_q8_0_t16_gemv_decode_bf16_bf16_out),
        ("t16_gemv_decode_rowtile4_bf16_bf16_out", gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out),
        ("t16_gemv_decode_fp16_fp16_out", gguf_q8_0_t16_gemv_decode_fp16_fp16_out),
        ("t16_gemv_decode_f32_bf16_out", gguf_q8_0_t16_gemv_decode_f32_bf16_out),
        ("t16_dual_gate_up_gemv_decode_bf16_bf16_out", gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out),
        ("t16_dual_gate_up_gemv_decode_fp16_fp16_out", gguf_q8_0_t16_dual_gate_up_gemv_decode_fp16_fp16_out),
        ("t16_dual_gemv_decode_bf16_bf16_out", gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out),
        ("t16_dual_gemv_decode_fp16_fp16_out", gguf_q8_0_t16_dual_gemv_decode_fp16_fp16_out),
        ("t16_dual_gemv_decode_rowtile2_bf16_bf16_out", gguf_q8_0_t16_dual_gemv_decode_rowtile2_bf16_bf16_out),
        ("t16_dual_gemv_decode_rowtile4_bf16_bf16_out", gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out),
        ("t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out", gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out),
        ("t16_dual_gemv_decode_rowtile8_bf16_bf16_out", gguf_q8_0_t16_dual_gemv_decode_rowtile8_bf16_bf16_out),
        ("t16_triple_gemv_decode_rowtile8_bf16_bf16_out", gguf_q8_0_t16_triple_gemv_decode_rowtile8_bf16_bf16_out),
        ("t16_triple_gemv_decode_bf16_bf16_out", gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out),
        ("t16_triple_gemv_decode_rowtile4_bf16_bf16_out", gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out),
        ("t16_triple_gemv_decode_fp16_fp16_out", gguf_q8_0_t16_triple_gemv_decode_fp16_fp16_out),
    ):
        register(
            KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1", variant),
            fn,
            replace=replace,
        )


register_gguf_q8_0_t16_gemv_kernels()


__all__ = [
    "build_gguf_q8_0_t16_gemv",
    "gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out",
    "gguf_q8_0_t16_dual_gate_up_gemv_decode_fp16_fp16_out",
    "gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out",
    "gguf_q8_0_t16_dual_gemv_decode_fp16_fp16_out",
    "gguf_q8_0_t16_dual_gemv_decode_rowtile2_bf16_bf16_out",
    "gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out",
    "gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out",
    "gguf_q8_0_t16_dual_gemv_decode_rowtile8_bf16_bf16_out",
    "gguf_q8_0_t16_triple_gemv_decode_rowtile8_bf16_bf16_out",
    "gguf_q8_0_t16_gemv_decode_bf16_bf16_out",
    "gguf_q8_0_t16_gemv_decode_f32_bf16_out",
    "gguf_q8_0_t16_gemv_decode_fp16_fp16_out",
    "gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out",
    "gguf_q8_0_t16_gemv_decode_rowtile4_f32_bf16_out",
    "gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out",
    "gguf_q8_0_t16_triple_gemv_decode_fp16_fp16_out",
    "gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out",
    "plan_gguf_q8_0_t16_gemv_build",
    "register_gguf_q8_0_t16_gemv_kernels",
]
