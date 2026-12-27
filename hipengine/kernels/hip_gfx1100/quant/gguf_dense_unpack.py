"""Dense prefill through a transient FP16 copy of a packed GGUF matrix.

The weight is unpacked once per launch into caller-owned storage and multiplied
with FP16 WMMA and FP32 accumulation. The cost barely depends on the row count,
where the per-row kernels read the whole weight again for every few rows.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm import dense_f16_gemm_f32_f16w_f32_out
from hipengine.kernels.registry import KernelKey, register

SOURCE = Path(__file__).with_suffix(".hip")
DENSE_UNPACK_QUANTS = {"gguf_q4_k": 0, "gguf_q5_k": 1, "gguf_q6_k": 2, "gguf_q8_0": 3}
DENSE_UNPACK_VARIANT = "unpack_f16_wmma_f32_f32_out"
# Rows times columns from which unpacking wins on an RX 7900 XTX: 2048x8192 from
# 2 rows (Q5_K 195 us before, 91 after), 2048x512 from 16, 8192x256 from 32. At
# 1024 rows the first of these takes 0.7 ms instead of 84.
DENSE_UNPACK_MIN_OUTPUTS = 8192
_LIBRARY: ctypes.CDLL | None = None


def build_gguf_dense_unpack(**kwargs) -> ctypes.CDLL:
    return build_hip(sources=[SOURCE], family="gguf_dense_unpack", profile="prefill",
                     output_name="gguf_dense_unpack.so", **kwargs)


def dense_unpack_supported(in_features: int, out_features: int, nbytes: int) -> bool:
    """Whether a matrix has whole 256-value rows and fits in ``nbytes`` as FP16."""

    return (in_features > 0 and out_features > 0 and in_features % 256 == 0
            and 2 * in_features * out_features <= nbytes)


def _make(quant: str):
    def unpack_gemm(x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int,
                    out_features: int, *, workspace_ptr: int, workspace_nbytes: int,
                    stream: int = 0, library: ctypes.CDLL | None = None,
                    runtime: HipRuntime | None = None) -> None:
        """out[rows, N] (FP32) = x[rows, K] (FP32) @ weight[N, K].T."""

        global _LIBRARY
        if not dense_unpack_supported(in_features, out_features, workspace_nbytes):
            raise ValueError("dense unpack needs K divisible by 256 and a workspace of 2*K*N bytes")
        if library is None:
            if _LIBRARY is None:
                _LIBRARY = build_gguf_dense_unpack(load=True)
            library = _LIBRARY
        fn = library.hipengine_gguf_dense_unpack_f16
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        active = runtime or get_hip_runtime()
        error = fn(DENSE_UNPACK_QUANTS[quant], weight_ptr, workspace_ptr,
                   in_features * out_features, stream or None)
        if error != HIP_SUCCESS:
            active.check(int(error))
        dense_f16_gemm_f32_f16w_f32_out(x_ptr, workspace_ptr, out_ptr, rows, in_features,
                                        out_features, stream=stream, runtime=active)

    unpack_gemm.__name__ = f"{quant}_unpack_f16_gemm_f32_f32_out"
    return unpack_gemm


def register_gguf_dense_unpack_kernels(*, replace: bool = True) -> None:
    for quant in DENSE_UNPACK_QUANTS:
        register(KernelKey("hip_gfx1100", "linear", quant, DENSE_UNPACK_VARIANT), _make(quant),
                 replace=replace)


register_gguf_dense_unpack_kernels()
