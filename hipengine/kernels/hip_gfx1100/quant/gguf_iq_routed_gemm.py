"""Routed expert prefill for raw IQ4_XS, IQ3_S and IQ3_XXS weights.

The kernels take the grouped rows and tile map of ``qwen4_exp_routed_f16`` and
register under its variants. Their tiles always hold 64 rows.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import QUANTS, iq_window_flag
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16 import (
    ROUTED_F16_GATE_UP_VARIANT,
    ROUTED_F16_LINEAR_VARIANT,
)
from hipengine.kernels.registry import KernelKey, register

SOURCE = Path(__file__).with_suffix(".hip")
IQ_ROUTED_QUANTS = ("gguf_iq4_xs", "gguf_iq3_s", "gguf_iq3_xxs")
IQ_ROUTED_TILE_ROWS = 64
_LIBRARY: ctypes.CDLL | None = None


def build_gguf_iq_routed_gemm(**kwargs) -> ctypes.CDLL:
    return build_hip(sources=[SOURCE], family="gguf_iq_routed_gemm", profile="prefill",
                     extra_flags=[iq_window_flag()], output_name="gguf_iq_routed_gemm.so", **kwargs)


def _launch(quant, weight, up, x, tiles, tile_count, bounds, lanes, out, in_features,
            out_features, tile_rows, tile_capacity, top_k, stream, library, runtime) -> None:
    global _LIBRARY
    columns = 64 if up else 128
    if tile_rows != IQ_ROUTED_TILE_ROWS:
        raise ValueError(f"routed IQ tiles hold {IQ_ROUTED_TILE_ROWS} rows")
    if (in_features <= 0 or in_features % 256 or out_features <= 0 or out_features % columns
            or tile_capacity <= 0 or top_k <= 0):
        raise ValueError(f"routed IQ products need K % 256 == 0 and N % {columns} == 0")
    if library is None:
        if _LIBRARY is None:
            _LIBRARY = build_gguf_iq_routed_gemm(load=True)
        library = _LIBRARY
    fn = library.hipengine_gguf_iq_routed_gemm
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    error = fn(QUANTS[quant], weight, up or None, x, tiles, tile_count, bounds, lanes or None,
               out, out_features, in_features, tile_capacity, top_k, stream or None)
    if error != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


def _make_gate_up(quant: str):
    def gate_up(x_ptr, expert_start_ptr, tiles_ptr, tile_count_ptr, gate_ptr, up_ptr, out_ptr,
                in_features, out_features, *, tile_rows, tile_capacity, row_lanes_ptr=0,
                top_k=1, stream=0, library=None, runtime: HipRuntime | None = None) -> None:
        """out[row] = silu(gate[e] x[row]) * (up[e] x[row]) over grouped rows."""

        if not up_ptr:
            raise ValueError("routed IQ gate/up needs both weights")
        _launch(quant, gate_ptr, up_ptr, x_ptr, tiles_ptr, tile_count_ptr, expert_start_ptr,
                row_lanes_ptr, out_ptr, in_features, out_features, tile_rows, tile_capacity,
                top_k, stream, library, runtime)

    gate_up.__name__ = f"{quant}_routed_gate_up_silu"
    return gate_up


def _make_linear(quant: str):
    def linear(x_ptr, expert_start_ptr, tiles_ptr, tile_count_ptr, weights_ptr, out_ptr,
               in_features, out_features, *, tile_rows, tile_capacity, stream=0,
               library=None, runtime: HipRuntime | None = None) -> None:
        """out[row] = w[e] x[row] over grouped rows."""

        _launch(quant, weights_ptr, 0, x_ptr, tiles_ptr, tile_count_ptr, expert_start_ptr, 0,
                out_ptr, in_features, out_features, tile_rows, tile_capacity, 1, stream,
                library, runtime)

    linear.__name__ = f"{quant}_routed_linear"
    return linear


def register_gguf_iq_routed_gemm_kernels(*, replace: bool = True) -> None:
    for quant in IQ_ROUTED_QUANTS:
        register(KernelKey("hip_gfx1100", "moe_linear", quant, ROUTED_F16_GATE_UP_VARIANT),
                 _make_gate_up(quant), replace=replace)
        register(KernelKey("hip_gfx1100", "moe_linear", quant, ROUTED_F16_LINEAR_VARIANT),
                 _make_linear(quant), replace=replace)


register_gguf_iq_routed_gemm_kernels()
