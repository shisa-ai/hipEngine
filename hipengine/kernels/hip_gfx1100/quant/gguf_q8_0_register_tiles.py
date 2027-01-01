"""Products of long prompt pieces with raw GGUF Q8_0 matrices, from FP16 rows to FP32. See the ``.hip`` file.

Every argument is a raw device pointer. Registered for gfx1151, where it was measured.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels import launch_census
from hipengine.kernels.registry import KernelKey, register

REGISTER_TILES_VARIANT = "f16_register_tiles_f32_out"
CONVOLVE_VARIANT = "f16_register_tiles_convolve_f32_out"
ROWS_VARIANT = "padded_f16_rows"
LEAST_ROWS = 40  # Below it the kernels that read each weight block once are faster. 64 tokens: 84 against 96 ms.
WIDEST_REGISTER_K = 2560
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="gguf_q8_0_register_tiles", load=True)


def supports(rows: int, in_features: int, out_features: int) -> bool:
    return (rows >= LEAST_ROWS and out_features >= 512 and out_features % 256 == 0
            and in_features >= 64 and in_features % 64 == 0)


def gguf_q8_0_register_tiles(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int, *,
    x_stride: int = 0, bf16_out: bool = False, scales_ptr: int = 0, stream: int = 0, library=None, runtime=None,
) -> None:
    """``out[rows, out_features] = x @ weight.T`` for FP16 rows and a raw Q8_0 weight of ``out_features`` rows.

    The rows of ``x`` are ``x_stride`` values apart, by default as many as they have. ``scales`` is what
    ``bf16_rows_to_f16`` divided them by. The output is FP32, or BF16 with ``bf16_out``.
    """

    if not supports(rows, in_features, out_features):
        raise ValueError(f"no register tiles for {rows} rows of {in_features} to {out_features}")
    launch_census.record_launch("gguf_q8_0", REGISTER_TILES_VARIANT, rows, in_features, out_features)
    name = "register" if in_features <= WIDEST_REGISTER_K else "staged"
    fn = signed_kernel_fn(library or _library(), f"hipengine_gguf_q8_0_{name}_tiles",
                          (_P,) * 3 + (_I,) * 5 + (_P,) * 2, _I)
    (runtime or get_hip_runtime()).check(int(fn(
        x_ptr, weight_ptr, out_ptr, rows, in_features, out_features, x_stride or in_features, int(bf16_out),
        scales_ptr or None, stream)))


def bf16_rows_to_f16(
    x_ptr: int, out_ptr: int, scales_ptr: int, rows: int, width: int, stride: int, *, stream: int = 0, library=None,
    runtime=None,
) -> None:
    """BF16 rows as FP16, ``stride`` values apart. A row that would not fit is divided by a power of two, its FP32 scale."""

    if rows <= 0 or width <= 0 or width % 8 or stride < width or stride % 8:
        raise ValueError("rows need a multiple of eight values and a stride that holds them")
    fn = signed_kernel_fn(library or _library(), "hipengine_bf16_rows_to_f16", (_P,) * 3 + (_I,) * 3 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(x_ptr, out_ptr, scales_ptr, rows, width, stride, stream)))


def gguf_q8_0_register_tiles_convolve(
    x_ptr: int, weight_ptr: int, taps_ptr: int, history_ptr: int, raw_ptr: int, out_ptr: int, rows: int,
    in_features: int, out_features: int, *, x_stride: int = 0, stream: int = 0, library=None, runtime=None,
) -> None:
    """The product, then each output feature's four-tap convolution over the rows and its SiLU, to ``out``.

    ``history[out_features, 4]`` holds the products of the last four rows before these, and then of the last four of
    these. ``raw`` gets those of the first and last three rows of every 128 and of the last four; its other rows stay
    as they are.
    """

    if not supports(rows, in_features, out_features) or in_features > WIDEST_REGISTER_K:
        raise ValueError(f"no register tiles for {rows} rows of {in_features} to {out_features}")
    launch_census.record_launch("gguf_q8_0", CONVOLVE_VARIANT, rows, in_features, out_features)
    fn = signed_kernel_fn(library or _library(), "hipengine_gguf_q8_0_register_tiles_convolve",
                          (_P,) * 6 + (_I,) * 4 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        x_ptr, weight_ptr, taps_ptr, history_ptr, raw_ptr, out_ptr, rows, in_features, out_features,
        x_stride or in_features, stream)))


def register_gguf_q8_0_register_tiles(*, replace: bool = True) -> None:
    for layer, variant, function in (
            ("linear", REGISTER_TILES_VARIANT, gguf_q8_0_register_tiles),
            ("linear_conv", CONVOLVE_VARIANT, gguf_q8_0_register_tiles_convolve),
            ("activation_rows", ROWS_VARIANT, bf16_rows_to_f16)):
        register(KernelKey("hip_gfx1151", layer, "gguf_q8_0", variant), function, replace=replace)


register_gguf_q8_0_register_tiles()
