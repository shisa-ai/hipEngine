"""F16-operand WMMA GEMM for small dense F32/BF16 weight matrices.

FP32 activations and FP32 or BF16 weights are rounded to F16 while staged,
multiplied with F16 WMMA and F32 accumulation, and written as unrounded FP32.
It replaces the scalar FP32 GEMV owners for multi-row prefill projections
whose weights are stored uncompressed (the indexer projections, the GDN gate
projections, and the hyper-connection inject), where a row-at-a-time GEMV
leaves the matrix units idle.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import lookup_f16_rows
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("dense_f16_gemm.hip")
_FAMILY = "dense_f16_gemm"
_OUTPUT_NAME = "dense_f16_gemm.so"
_SYMBOLS = {
    "f32": "hipengine_dense_f16_gemm_f32_f32w_f32_out",
    "bf16": "hipengine_dense_f16_gemm_f32_bf16w_f32_out",
    "f16": "hipengine_dense_f16_gemm_f32_f16w_f32_out",
}
_F16_ACT_SYMBOLS = {
    "f32": "hipengine_dense_f16_gemm_f16_f32w_f32_out",
    "bf16": "hipengine_dense_f16_gemm_f16_bf16w_f32_out",
}
_HILO_SYMBOLS = {
    ("bf16", "f32"): "hipengine_dense_bf16_hilo_gemm_bf16h_f32w_f32_out",
    ("f32", "f32"): "hipengine_dense_bf16_hilo_gemm_f32h_f32w_f32_out",
    ("f32", "bf16"): "hipengine_dense_bf16_hilo_gemm_f32h_bf16w_f32_out",
}
DENSE_F16_GEMM_VARIANT = "f16_wmma_f32_hidden_f32_out"
DENSE_F16_GEMM_K_MULTIPLE = 32
# The same FP32-weight GEMM as a multi-row router-logits producer: the launch
# ABI (hidden rows, router weight, logits, rows, hidden, experts) is identical.
ROUTER_F16_GEMM_VARIANT = "f32_hidden_f16_wmma_gemm"
DENSE_F16_PAIR_VARIANT = "f16_wmma_pair_f32w_f32_out"
ROUTER_BF16_HILO_VARIANT = "bf16_hidden_bf16_hilo_wmma_gemm"
ROUTER_F32_HILO_VARIANT = "f32_hidden_bf16_hilo_wmma_gemm"


def plan_dense_f16_gemm_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family=_FAMILY,
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_dense_f16_gemm(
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
        family=_FAMILY,
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def _make(weight_dtype: str):
    symbol = _SYMBOLS[weight_dtype]

    def gemm(
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        threads: int = 256,
        stream: int = 0,
        library: ctypes.CDLL | None = None,
        runtime: HipRuntime | None = None,
    ) -> None:
        """out[rows, out_features] (FP32) = x[rows, in_features] @ weight.T."""

        del threads  # launch geometry is fixed; accepted for ABI parity
        if rows <= 0 or out_features <= 0 or in_features <= 0:
            raise ValueError("dense F16 GEMM needs positive sizes")
        if in_features % DENSE_F16_GEMM_K_MULTIPLE:
            raise ValueError("dense F16 GEMM needs in_features % 32 == 0")
        lib = library or build_dense_f16_gemm(load=True)
        active = runtime or get_hip_runtime()
        # A declared F16 image of this exact activation buffer replaces the
        # in-kernel conversion; the kernel then stages the same F16 bytes.
        launch_symbol, stride = symbol, ()
        if in_features % 64 == 0 and weight_dtype in _F16_ACT_SYMBOLS:
            mirror_ptr, x_stride = lookup_f16_rows(x_ptr, rows, in_features)
            if mirror_ptr:
                x_ptr, launch_symbol = mirror_ptr, _F16_ACT_SYMBOLS[weight_dtype]
                stride = (ctypes.c_int64(x_stride),)
        fn = getattr(lib, launch_symbol)
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * (3 + len(stride)) + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        err = fn(
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(weight_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_int64(rows),
            ctypes.c_int64(in_features),
            ctypes.c_int64(out_features),
            *stride,
            ctypes.c_void_p(stream),
        )
        if err != HIP_SUCCESS:
            raise HipError(err, f"{launch_symbol} failed: {active.error_string(err)}")

    gemm.__name__ = f"dense_f16_gemm_f32_{weight_dtype}w_f32_out"
    return gemm


dense_f16_gemm_f32_f32w_f32_out = _make("f32")
dense_f16_gemm_f32_bf16w_f32_out = _make("bf16")
dense_f16_gemm_f32_f16w_f32_out = _make("f16")  # K must be a multiple of 64


def dense_f16_gemm_pair(
    x_f16_ptr: int, weight_a_ptr: int, weight_b_ptr: int, out_a_ptr: int, out_b_ptr: int, rows: int,
    in_features: int, out_features: int, x_stride: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """The products of FP16 rows, ``x_stride`` values apart, with two FP32 matrices of ``out_features`` rows each."""

    fn = (library or build_dense_f16_gemm(load=True)).hipengine_dense_f16_gemm_f16_f32w_pair
    fn.argtypes, fn.restype = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 4 + [ctypes.c_void_p], ctypes.c_int
    (runtime or get_hip_runtime()).check(int(fn(
        x_f16_ptr, weight_a_ptr, weight_b_ptr, out_a_ptr, out_b_ptr, rows, in_features, out_features, x_stride, stream)))


def _make_hilo(act_dtype: str, weight_dtype: str):
    symbol = _HILO_SYMBOLS[(act_dtype, weight_dtype)]

    def gemm(
        x_ptr: int,
        weight_ptr: int,
        out_ptr: int,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        stream: int = 0,
        library: ctypes.CDLL | None = None,
        runtime: HipRuntime | None = None,
    ) -> None:
        """out[rows, out_features] (FP32) = x @ weight.T on BF16 hi/lo WMMA."""

        if rows <= 0 or out_features <= 0 or in_features <= 0:
            raise ValueError("dense BF16 hi/lo GEMM needs positive sizes")
        if in_features % 64:
            raise ValueError("dense BF16 hi/lo GEMM needs in_features % 64 == 0")
        lib = library or build_dense_f16_gemm(load=True)
        active = runtime or get_hip_runtime()
        fn = getattr(lib, symbol)
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        err = fn(
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(weight_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_int64(rows),
            ctypes.c_int64(in_features),
            ctypes.c_int64(out_features),
            ctypes.c_void_p(stream),
        )
        if err != HIP_SUCCESS:
            raise HipError(err, f"{symbol} failed: {active.error_string(err)}")

    gemm.__name__ = f"dense_bf16_hilo_gemm_{act_dtype}h_{weight_dtype}w_f32_out"
    return gemm


dense_bf16_hilo_gemm_bf16h_f32w_f32_out = _make_hilo("bf16", "f32")
dense_bf16_hilo_gemm_f32h_f32w_f32_out = _make_hilo("f32", "f32")
dense_bf16_hilo_gemm_f32h_bf16w_f32_out = _make_hilo("f32", "bf16")


# Shape/row gate for the hi/lo BF16 router producers.  A BF16 activation or
# weight needs one split operand (two WMMA products); when both operands are
# FP32 the four-term split is slower than the existing single-term F16 WMMA
# owner, so that combination stays on the existing producer.  The 128-row and
# 64-output floors keep tiny decode rows and the one-column shared-gate vector
# on the exact scalar owner, where the WMMA tiles are mostly empty.
ROUTER_HILO_MIN_ROWS = 128
ROUTER_HILO_MIN_OUTPUTS = 64
ROUTER_HILO_K_MULTIPLE = 64


def plan_router_hilo(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    activation_dtype: str,
    weight_dtype: str,
) -> str | None:
    """Return the registered hi/lo router variant for this shape, or ``None``.

    ``activation_dtype`` and ``weight_dtype`` are the stored operand dtypes
    (``"bf16"`` or ``"f32"``).  Only the one-split combinations are selected;
    a caller that gets ``None`` keeps its existing producer.
    """

    rows = int(rows)
    in_features = int(in_features)
    out_features = int(out_features)
    if rows <= 0 or in_features <= 0 or out_features <= 0:
        raise ValueError("rows, in_features and out_features must be positive")
    if rows < ROUTER_HILO_MIN_ROWS or out_features < ROUTER_HILO_MIN_OUTPUTS:
        return None
    if in_features % ROUTER_HILO_K_MULTIPLE:
        return None
    if activation_dtype == "bf16" and weight_dtype == "f32":
        return ROUTER_BF16_HILO_VARIANT
    if activation_dtype == "f32" and weight_dtype == "bf16":
        return ROUTER_F32_HILO_VARIANT
    return None


def register_dense_f16_gemm_kernels(*, replace: bool = True) -> None:
    for quant, fn in (
        ("f32", dense_f16_gemm_f32_f32w_f32_out),
        ("bf16", dense_f16_gemm_f32_bf16w_f32_out),
    ):
        register(
            KernelKey("hip_gfx1100", "dense_gemv", quant, DENSE_F16_GEMM_VARIANT),
            fn,
            replace=replace,
        )
    register(KernelKey("hip_gfx1100", "linear_pair", "f32", DENSE_F16_PAIR_VARIANT), dense_f16_gemm_pair, replace=replace)
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", ROUTER_F16_GEMM_VARIANT),
        dense_f16_gemm_f32_f32w_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", ROUTER_BF16_HILO_VARIANT),
        dense_bf16_hilo_gemm_bf16h_f32w_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "f32", ROUTER_F32_HILO_VARIANT),
        dense_bf16_hilo_gemm_f32h_f32w_f32_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "router_logits", "bf16", ROUTER_F32_HILO_VARIANT),
        dense_bf16_hilo_gemm_f32h_bf16w_f32_out,
        replace=replace,
    )


register_dense_f16_gemm_kernels()

__all__ = [
    "DENSE_F16_GEMM_K_MULTIPLE",
    "DENSE_F16_GEMM_VARIANT",
    "DENSE_F16_PAIR_VARIANT",
    "ROUTER_BF16_HILO_VARIANT",
    "ROUTER_HILO_K_MULTIPLE",
    "ROUTER_HILO_MIN_OUTPUTS",
    "ROUTER_HILO_MIN_ROWS",
    "ROUTER_F32_HILO_VARIANT",
    "ROUTER_F16_GEMM_VARIANT",
    "dense_bf16_hilo_gemm_bf16h_f32w_f32_out",
    "dense_bf16_hilo_gemm_f32h_bf16w_f32_out",
    "dense_bf16_hilo_gemm_f32h_f32w_f32_out",
    "build_dense_f16_gemm",
    "dense_f16_gemm_f32_bf16w_f32_out",
    "dense_f16_gemm_f32_f16w_f32_out",
    "dense_f16_gemm_f32_f32w_f32_out",
    "dense_f16_gemm_pair",
    "plan_dense_f16_gemm_build",
    "plan_router_hilo",
    "register_dense_f16_gemm_kernels",
]
