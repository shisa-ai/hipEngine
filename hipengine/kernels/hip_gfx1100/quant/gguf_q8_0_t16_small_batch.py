"""Small-batch dense Q8_0 T16 iu8-WMMA wrappers (2-16 tokens)."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gguf_q8_0_t16_small_batch.hip")
_OUTPUT_NAME = "gguf_q8_0_t16_small_batch.so"
_VARIANT_W8_BF16_BF16 = "small_batch_iu8_wmma_w8_bf16_bf16_out"
_VARIANT_W8_DUAL_BF16_BF16 = "small_batch_iu8_wmma_w8_dual_bf16_bf16_out"
_VARIANT_W8_TRIPLE_BF16_BF16 = "small_batch_iu8_wmma_w8_triple_bf16_bf16_out"
_VARIANT_W8_DUAL_CONCAT_BF16_BF16 = "small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out"


def plan_gguf_q8_0_t16_small_batch_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gguf_q8_0_t16_small_batch",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=("-mcumode",),
        output_name=_OUTPUT_NAME,
    )


def build_gguf_q8_0_t16_small_batch(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="gguf_q8_0_t16_small_batch",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=("-mcumode",),
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def _launch(
    symbol: str,
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    runtime = runtime or get_hip_runtime()
    library = library or build_gguf_q8_0_t16_small_batch(load=True)
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                   ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64]
    fn.restype = ctypes.c_int
    err = fn(x_ptr, tiles_ptr, out_ptr, rows, in_features, out_features, stream)
    if err != 0:
        raise RuntimeError(f"q8_0 T16 small-batch iu8 WMMA launch failed: {err}")


def _validate_launch(
    rows: int,
    in_features: int,
    out_features: tuple[int, ...],
) -> None:
    if not 1 <= rows <= 8:
        raise ValueError("rows must be between 1 and 8")
    if in_features <= 0 or in_features % 32 != 0:
        raise ValueError("in_features must be a positive multiple of 32")
    for out in out_features:
        if out <= 0 or out % 16 != 0:
            raise ValueError("out_features must be positive multiples of 16")


def gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(
    x_ptr: int, tiles_ptr: int, out_ptr: int, rows: int, in_features: int,
    out_features: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_launch(rows, in_features, (out_features,))
    _launch("hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out",
            x_ptr, tiles_ptr, out_ptr, rows, in_features, out_features,
            stream=stream, library=library, runtime=runtime)


def gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out(
    x_ptr: int, tiles_a_ptr: int, tiles_b_ptr: int, out_a_ptr: int,
    out_b_ptr: int, rows: int, in_features: int, out_features_a: int,
    out_features_b: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_launch(rows, in_features, (out_features_a, out_features_b))
    runtime = runtime or get_hip_runtime()
    library = library or build_gguf_q8_0_t16_small_batch(load=True)
    fn = library.hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out
    fn.argtypes = [ctypes.c_uint64] * 5 + [ctypes.c_int64] * 4 + [ctypes.c_uint64]
    fn.restype = ctypes.c_int
    err = fn(x_ptr, tiles_a_ptr, tiles_b_ptr, out_a_ptr, out_b_ptr, rows,
             in_features, out_features_a, out_features_b, stream)
    if err != 0:
        raise RuntimeError(f"q8_0 T16 small-batch dual iu8 WMMA launch failed: {err}")


def gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out(
    x_ptr: int, tiles_a_ptr: int, tiles_b_ptr: int, tiles_c_ptr: int,
    out_a_ptr: int, out_b_ptr: int, out_c_ptr: int, rows: int, in_features: int,
    out_features_a: int, out_features_b: int, out_features_c: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_launch(rows, in_features, (out_features_a, out_features_b, out_features_c))
    runtime = runtime or get_hip_runtime()
    library = library or build_gguf_q8_0_t16_small_batch(load=True)
    fn = library.hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out
    fn.argtypes = [ctypes.c_uint64] * 7 + [ctypes.c_int64] * 5 + [ctypes.c_uint64]
    fn.restype = ctypes.c_int
    err = fn(x_ptr, tiles_a_ptr, tiles_b_ptr, tiles_c_ptr, out_a_ptr, out_b_ptr,
             out_c_ptr, rows, in_features, out_features_a, out_features_b,
             out_features_c, stream)
    if err != 0:
        raise RuntimeError(f"q8_0 T16 small-batch triple iu8 WMMA launch failed: {err}")


def gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out(
    x_ptr: int, tiles_a_ptr: int, tiles_b_ptr: int, out_ptr: int, rows: int,
    in_features: int, out_features_a: int, out_features_b: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _validate_launch(rows, in_features, (out_features_a, out_features_b))
    runtime = runtime or get_hip_runtime()
    library = library or build_gguf_q8_0_t16_small_batch(load=True)
    fn = library.hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out
    fn.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int64] * 4 + [ctypes.c_uint64]
    fn.restype = ctypes.c_int
    err = fn(x_ptr, tiles_a_ptr, tiles_b_ptr, out_ptr, rows, in_features,
             out_features_a, out_features_b, stream)
    if err != 0:
        raise RuntimeError(f"q8_0 T16 small-batch dual concat iu8 WMMA launch failed: {err}")


def register_gguf_q8_0_t16_small_batch_kernels(*, replace: bool = True) -> None:
    for variant, fn in (
        (_VARIANT_W8_BF16_BF16, gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out),
        (_VARIANT_W8_DUAL_BF16_BF16, gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out),
        (_VARIANT_W8_TRIPLE_BF16_BF16, gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out),
        (_VARIANT_W8_DUAL_CONCAT_BF16_BF16, gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out),
    ):
        register(
            KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1", variant),
            fn,
            replace=replace,
        )


register_gguf_q8_0_t16_small_batch_kernels()

__all__ = [
    "build_gguf_q8_0_t16_small_batch",
    "gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out",
    "gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out",
    "gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out",
    "gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out",
    "plan_gguf_q8_0_t16_small_batch_build",
    "register_gguf_q8_0_t16_small_batch_kernels",
]
