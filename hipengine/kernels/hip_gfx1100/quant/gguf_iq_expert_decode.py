"""Decode kernels that read raw GGUF blocks in eight-value windows.

Selected experts in IQ4_XS, IQ3_S, IQ3_XXS and Q4_K, and one dense row in Q5_K
and Q6_K. The expert kernels serve any row count: lane ``i`` of ``rows`` selected experts reads
activation row ``i // (rows // x_rows)``. Accumulation runs over eight-value
windows, so results differ from the strict per-element GEMV in the last bits;
the strict profile keeps that GEMV.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

SOURCE = Path(__file__).with_suffix(".hip")
QUANTS = {"gguf_iq4_xs": 0, "gguf_iq3_s": 1, "gguf_iq3_xxs": 2, "gguf_q4_k": 3}
IQ_EXPERT_GATE_UP_VARIANT = "selected_dual_silu_window8_t32_gemv_bf16_bf16_out"
IQ_EXPERT_GEMV_VARIANT = "selected_window8_t32_gemv_bf16_bf16_out"
WINDOW_DENSE_QUANTS = {"gguf_q5_k": 4, "gguf_q6_k": 5}
WINDOW_DENSE_MAX_ROWS = 8
WINDOW_DENSE_VARIANT = "window8_t32_gemv_f32_f32_out"
_LIBRARY: ctypes.CDLL | None = None


def iq_window_flag() -> str:
    """A define that puts the shared decoder and its tables into the build key."""

    digest = hashlib.sha256(b"".join(
        SOURCE.with_name(name).read_bytes()
        for name in ("gguf_iq_window.h", "gguf_iq_dense_tables.h", "gguf_iq3_s_grid.h")
    )).hexdigest()
    return f"-DGGUF_IQ_WINDOW_HASH={digest}"


def build_gguf_iq_expert_decode(**kwargs) -> ctypes.CDLL:
    return build_hip(
        sources=[SOURCE], family="gguf_iq_expert_decode", profile="decode",
        extra_flags=["-ffp-contract=fast", iq_window_flag()],
        output_name="gguf_iq_expert_decode.so", **kwargs,
    )


def _library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = build_gguf_iq_expert_decode(load=True)
    return _LIBRARY


def _launch(symbol, quant, pointers, x_rows, rows, experts, in_features, out_features,
            stream, library, runtime) -> None:
    if x_rows <= 0 or rows <= 0 or rows % x_rows:
        raise ValueError("rows must be a positive multiple of x_rows")
    if in_features <= 0 or in_features % 256 or out_features <= 0 or out_features % 8:
        raise ValueError("expert decode needs K divisible by 256 and N divisible by 8")
    if experts <= 0 or not all(pointers):
        raise ValueError("expert decode needs experts and nonzero pointers")
    fn = getattr(library or _library(), symbol)
    fn.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * len(pointers) + [ctypes.c_int] * 5
        + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    error = fn(QUANTS[quant], *pointers, rows // x_rows, rows, experts, in_features,
               out_features, stream or None)
    if error != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


def _make_gate_up(quant: str):
    def gate_up(x_ptr, selected_ptr, gate_ptr, up_ptr, out_ptr, x_rows, rows, num_experts,
                in_features, out_features, *, stream: int = 0,
                library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None) -> None:
        _launch("hipengine_gguf_iq_expert_gate_up_silu", quant,
                (x_ptr, selected_ptr, gate_ptr, up_ptr, out_ptr), x_rows, rows, num_experts,
                in_features, out_features, stream, library, runtime)

    gate_up.__name__ = f"{quant}_expert_gate_up_silu"
    return gate_up


def _make_gemv(quant: str):
    def gemv(x_ptr, selected_ptr, weight_ptr, out_ptr, x_rows, rows, num_experts,
             in_features, out_features, *, stream: int = 0,
             library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None) -> None:
        _launch("hipengine_gguf_iq_expert_gemv", quant,
                (x_ptr, selected_ptr, weight_ptr, out_ptr), x_rows, rows, num_experts,
                in_features, out_features, stream, library, runtime)

    gemv.__name__ = f"{quant}_expert_gemv"
    return gemv


def _make_dense(quant: str):
    def gemv(x_ptr, weight_ptr, out_ptr, rows, in_features, out_features, *, stream: int = 0,
             library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None) -> None:
        """out[rows, N] (FP32) = x[rows, K] (FP32) @ weight[N, K].T for a few rows."""

        if rows <= 0 or in_features <= 0 or in_features % 256 or out_features <= 0 or out_features % 8:
            raise ValueError("window GEMV needs rows, K % 256 == 0 and N % 8 == 0")
        fn = (library or _library()).hipengine_gguf_window_dense_gemv
        fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        error = fn(WINDOW_DENSE_QUANTS[quant], x_ptr, weight_ptr, out_ptr, rows, in_features,
                   out_features, stream or None)
        if error != HIP_SUCCESS:
            (runtime or get_hip_runtime()).check(int(error))

    gemv.__name__ = f"{quant}_window_gemv_f32_f32_out"
    return gemv


def register_gguf_iq_expert_decode_kernels(*, replace: bool = True) -> None:
    for quant in QUANTS:
        register(KernelKey("hip_gfx1100", "linear", quant, IQ_EXPERT_GATE_UP_VARIANT),
                 _make_gate_up(quant), replace=replace)
        register(KernelKey("hip_gfx1100", "linear", quant, IQ_EXPERT_GEMV_VARIANT),
                 _make_gemv(quant), replace=replace)
    for quant in WINDOW_DENSE_QUANTS:
        register(KernelKey("hip_gfx1100", "linear", quant, WINDOW_DENSE_VARIANT),
                 _make_dense(quant), replace=replace)
    # IQ3_S has no per-element GEMV here, so this kernel is also its generic owner.
    register(KernelKey("hip_gfx1100", "linear", "gguf_iq3_s", "selected_gemv_bf16_bf16_out"),
             _make_gemv("gguf_iq3_s"), replace=replace)


register_gguf_iq_expert_decode_kernels()
