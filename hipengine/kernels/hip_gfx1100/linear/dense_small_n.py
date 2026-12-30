"""Small-N BF16 WMMA projections for 2-8 token blocks and full 16-row tiles."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, is_registered, register

_SOURCE = Path(__file__).with_name("dense_small_n.hip")
_OUTPUT_NAME = "dense_small_n.so"
_SYMBOL_16_BF16_OUT = "hipengine_dense_16_split_k_bf16_out"
_SYMBOL_BF16_BF16_OUT = "hipengine_dense_small_n_bf16_bf16_out"
_SYMBOL_BF16_F32_OUT = "hipengine_dense_small_n_bf16_f32_out"
_SYMBOL_F32_BF16W_F32_OUT = "hipengine_dense_small_n_f32_bf16w_f32_out"
_ARGTYPES = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_void_p,
)

DENSE_16_VARIANT = "wmma16_split_k_bf16_out"
SMALL_N_VARIANT_BF16_BF16 = "small_n_w8_bf16_bf16_out"
SMALL_N_VARIANT_BF16_F32 = "small_n_w8_bf16_f32_out"
SMALL_N_VARIANT_F32_BF16W_F32 = "small_n_w8_f32_bf16w_f32_out"
SMALL_N_MIN_ROWS = 2
SMALL_N_MAX_ROWS = 8
SMALL_N_K_MULTIPLE = 64
SMALL_N_OUT_MULTIPLE = 16


def plan_dense_small_n_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="dense_small_n",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_dense_small_n(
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
        family="dense_small_n",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


@lru_cache(maxsize=2)
def _library(profile: ProfileName) -> ctypes.CDLL:
    return build_dense_small_n(profile=profile, load=True)


def _validate(rows: int, in_features: int, out_features: int, *, full_tile: bool) -> None:
    if full_tile:
        if rows != 16:
            raise ValueError("split-K BF16 WMMA requires exactly 16 rows")
    elif not SMALL_N_MIN_ROWS <= int(rows) <= SMALL_N_MAX_ROWS:
        raise ValueError("small-N BF16 WMMA requires rows between 2 and 8")
    if in_features <= 0 or int(in_features) % SMALL_N_K_MULTIPLE != 0:
        raise ValueError("small-N BF16 WMMA requires in_features a positive multiple of 64")
    if out_features <= 0 or int(out_features) % SMALL_N_OUT_MULTIPLE != 0:
        raise ValueError("small-N BF16 WMMA requires out_features a positive multiple of 16")


def _launch(symbol, x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
            *, stream=0, library=None, runtime=None, threads=None) -> None:
    full_tile = symbol == _SYMBOL_16_BF16_OUT
    _validate(rows, in_features, out_features, full_tile=full_tile)
    if threads not in (None, 0):
        raise ValueError("small-N BF16 WMMA does not accept an explicit thread override")
    # Only the full tile spans paired compute units; keep 2–8 rows on one.
    library = library or _library("prefill" if full_tile else "decode")
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, symbol, _ARGTYPES, ctypes.c_int)
    err = fn(x_ptr, weight_ptr, out_ptr, rows, in_features, out_features, stream)
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def dense_16_split_k_bf16_out(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _launch(_SYMBOL_16_BF16_OUT, x_ptr, weight_ptr, out_ptr, rows,
            in_features, out_features, stream=stream, library=library, runtime=runtime)


def dense_small_n_bf16_bf16_out(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None, threads: int | None = None,
) -> None:
    _launch(_SYMBOL_BF16_BF16_OUT, x_ptr, weight_ptr, out_ptr, rows,
            in_features, out_features, stream=stream, library=library,
            runtime=runtime, threads=threads)


def dense_small_n_bf16_f32_out(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None, threads: int | None = None,
) -> None:
    _launch(_SYMBOL_BF16_F32_OUT, x_ptr, weight_ptr, out_ptr, rows,
            in_features, out_features, stream=stream, library=library,
            runtime=runtime, threads=threads)


def dense_small_n_f32_bf16w_f32_out(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None, threads: int | None = None,
) -> None:
    """Any number of rows from two on. More than eight take several launches."""

    for first, count in small_n_parts(rows):
        _launch(_SYMBOL_F32_BF16W_F32_OUT, x_ptr + first * in_features * 4, weight_ptr, out_ptr + first * out_features * 4,
                count, in_features, out_features, stream=stream, library=library,
                runtime=runtime, threads=threads)


def small_n_parts(rows: int) -> list[tuple[int, int]]:
    """First row and number of rows of each launch: eight at a time, and never one alone."""

    if rows <= SMALL_N_MAX_ROWS:
        return [(0, rows)]
    parts = [(first, min(SMALL_N_MAX_ROWS, rows - first)) for first in range(0, rows, SMALL_N_MAX_ROWS)]
    if parts[-1][1] < SMALL_N_MIN_ROWS:
        first = parts[-2][0]
        parts[-2:] = [(first, SMALL_N_MAX_ROWS - 1), (first + SMALL_N_MAX_ROWS - 1, 2)]
    return parts


def small_n_eligible(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int | None = None,
) -> bool:
    if threads not in (None, 0):
        return False
    return (
        SMALL_N_MIN_ROWS <= int(rows) <= SMALL_N_MAX_ROWS
        and int(in_features) > 0
        and int(in_features) % SMALL_N_K_MULTIPLE == 0
        and int(out_features) > 0
        and int(out_features) % SMALL_N_OUT_MULTIPLE == 0
    )


def register_dense_small_n_kernels(*, replace: bool = True) -> None:
    key = KernelKey("hip_gfx1100", "dense_gemv", "bf16", DENSE_16_VARIANT)
    if replace or not is_registered(key):
        register(key, dense_16_split_k_bf16_out, replace=replace)
    for backend in ("hip_gfx1100", "hip_gfx1151"):
        for quant, variant, fn in (
            ("bf16", SMALL_N_VARIANT_BF16_BF16, dense_small_n_bf16_bf16_out),
            ("bf16", SMALL_N_VARIANT_BF16_F32, dense_small_n_bf16_f32_out),
            ("bf16", SMALL_N_VARIANT_F32_BF16W_F32, dense_small_n_f32_bf16w_f32_out),
        ):
            key = KernelKey(backend, "dense_gemv", quant, variant)
            if replace or not is_registered(key):
                register(key, fn, replace=replace)
        key = KernelKey(backend, "router_logits", "bf16", "small_n_w8_bf16_hidden")
        if replace or not is_registered(key):
            register(key, dense_small_n_bf16_f32_out, replace=replace)


register_dense_small_n_kernels()

__all__ = [
    "DENSE_16_VARIANT",
    "dense_16_split_k_bf16_out",
    "SMALL_N_VARIANT_BF16_BF16",
    "SMALL_N_VARIANT_BF16_F32",
    "SMALL_N_VARIANT_F32_BF16W_F32",
    "build_dense_small_n",
    "dense_small_n_bf16_bf16_out",
    "dense_small_n_bf16_f32_out",
    "dense_small_n_f32_bf16w_f32_out",
    "plan_dense_small_n_build",
    "register_dense_small_n_kernels",
    "small_n_eligible",
]
