"""Products of one to eight rows with a raw GGUF Q8_0 matrix, one output feature per wave.

Every argument is a raw device pointer. Registered for gfx1151, where it was measured.
"""
from __future__ import annotations

import ctypes
from collections.abc import Sequence
from functools import lru_cache, partial
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

FORMS = ("f32_f32", "f16_f32", "bf16_f32", "bf16_bf16", "f32_bf16")  # Of the activations and the output.
MOST_ROWS = 8
MOST_PARTS = 4
SET_VARIANT = "wave_set_f32_out"
BF16_SET_VARIANT = "wave_set_bf16_bf16_out"
_SET_FORMS = {"f32_f32": 0, "f16_f32": 1, "bf16_bf16": 2}
SELECTED_VARIANT = "selected_wave_bf16_bf16_out"
_P, _I = ctypes.c_void_p, ctypes.c_int


def variant(form: str) -> str:
    return f"wave_rows_{form}"


def supports(rows: int, width: int) -> bool:
    return 1 <= rows <= MOST_ROWS and width > 0 and width % 256 == 0


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="gguf_q8_0_wave_rows", load=True)


def gguf_q8_0_wave_rows(
    x_ptr: int, weight_ptr: int, out_ptr: int, rows: int, in_features: int, out_features: int, *,
    form: str = "f32_f32", stream: int = 0, library=None, runtime=None,
) -> None:
    """``out[rows, out_features] = x @ weight.T`` for a raw Q8_0 weight of ``out_features`` rows."""

    if form not in FORMS:
        raise ValueError(f"no product from and to {form!r}")
    if not supports(rows, in_features) or out_features <= 0:
        raise ValueError("wave rows take 1 to 8 rows of a multiple of 256 features")
    fn = signed_kernel_fn(library or _library(), f"hipengine_gguf_q8_0_wave_rows_{form}",
                          (_P,) * 3 + (_I,) * 3 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        x_ptr, weight_ptr, out_ptr, rows, in_features, out_features, stream)))


def gguf_q8_0_wave_set(
    x_ptr: int, parts: Sequence[tuple[int, int, int, bool]], *, rows: int, in_features: int, f16: bool = False,
    form: str | None = None, stream: int = 0, library=None, runtime=None,
) -> None:
    """Up to four matrices times the same rows in one launch: FP32 or half precision (``f16``) to FP32, or another ``form``.

    A part is ``(weight, out, out_features, dense)``: raw Q8_0, or FP32 where ``dense`` is set.
    """

    number = _SET_FORMS.get(form or ("f16_f32" if f16 else "f32_f32"))
    if number is None:
        raise ValueError(f"no set of products from and to {form!r}")

    if not supports(rows, in_features) or not 1 <= len(parts) <= MOST_PARTS or any(part[2] <= 0 for part in parts):
        raise ValueError("a set has 1 to 4 matrices for 1 to 8 rows of a multiple of 256 features")
    fn = signed_kernel_fn(library or _library(), "hipengine_gguf_q8_0_wave_set",
                          (_P, ctypes.POINTER(_P), ctypes.POINTER(_P), ctypes.POINTER(_I), ctypes.POINTER(_I))
                          + (_I,) * 4 + (_P,), _I)
    weights, outs, features, dense = zip(*parts, strict=True)
    n = len(parts)
    (runtime or get_hip_runtime()).check(int(fn(
        x_ptr, (_P * n)(*weights), (_P * n)(*outs), (_I * n)(*features), (_I * n)(*map(int, dense)), n, rows,
        in_features, number, stream)))


def gguf_q8_0_wave_selected(
    x_ptr: int, selected_ptr: int, weight_ptr: int, out_ptr: int, x_rows: int, selected_rows: int, experts: int,
    in_features: int, out_features: int, *, stream: int = 0, library=None, runtime=None,
) -> None:
    """The products of ``selected`` experts (int64) of a few tokens, from BF16 to BF16: ``[selected_rows, out_features]``.

    The output rows share the rows of ``x`` evenly: each row of ``x`` is read by the next ``selected_rows / x_rows`` of
    them. ``weight`` holds the raw Q8_0 matrices of all ``experts``.
    """

    if min(x_rows, selected_rows, experts, out_features, in_features) < 1 or selected_rows % x_rows or in_features % 256:
        raise ValueError("selected experts share rows of a multiple of 256 features evenly")
    fn = signed_kernel_fn(library or _library(), "hipengine_gguf_q8_0_wave_selected",
                          (_P,) * 4 + (_I,) * 4 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        x_ptr, selected_ptr, weight_ptr, out_ptr, x_rows, selected_rows, in_features, out_features, stream)))


def register_gguf_q8_0_wave_rows(*, replace: bool = True) -> None:
    for form in FORMS:
        register(KernelKey("hip_gfx1151", "linear", "gguf_q8_0", variant(form)),
                 partial(gguf_q8_0_wave_rows, form=form), replace=replace)
    register(KernelKey("hip_gfx1151", "linear_set", "gguf_q8_0", SET_VARIANT), gguf_q8_0_wave_set, replace=replace)
    register(KernelKey("hip_gfx1151", "linear_set", "gguf_q8_0", BF16_SET_VARIANT),
             partial(gguf_q8_0_wave_set, form="bf16_bf16"), replace=replace)
    register(KernelKey("hip_gfx1151", "linear", "gguf_q8_0", SELECTED_VARIANT), gguf_q8_0_wave_selected, replace=replace)


register_gguf_q8_0_wave_rows()
