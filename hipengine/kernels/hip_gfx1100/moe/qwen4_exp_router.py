"""The router of one to eight rows in one launch. See ``qwen4_exp_router.hip``.

Registered for gfx1151, where it was measured. Every argument is a raw device pointer.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

ROUTER_VARIANT = "one_launch"
MOST_ROWS = 8
SHAPES = ((2048, 256), (2560, 512))  # Of the hidden rows and the experts.
MOST_CHOSEN = 16
COUNTER_BYTES = 16
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="qwen4_exp_router", load=True)


def supports(rows: int, hidden: int, experts: int, top_k: int) -> bool:
    return 1 <= rows <= MOST_ROWS and (hidden, experts) in SHAPES and 1 <= top_k <= MOST_CHOSEN


def qwen4_exp_router(
    rows_ptr: int, half_ptr: int, weight_ptr: int, logits_ptr: int, selected_ptr: int, routing_ptr: int, bf16_ptr: int,
    counters_ptr: int, *, rows: int, hidden: int, experts: int, top_k: int, weight_bf16: bool, stream: int = 0,
    library=None, runtime=None,
) -> None:
    """The logits, the ``top_k`` likeliest experts of each row with their weights, and the rows in BF16.

    ``half`` has the FP32 rows in half precision, or is null. The weight is BF16 or FP32. ``counters`` has
    ``COUNTER_BYTES``, all zero before its first launch. Launches with the same ones have to follow each other.
    """

    if not supports(rows, hidden, experts, top_k):
        raise ValueError(f"no router for {rows} rows of {hidden} and {top_k} of {experts} experts")
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_router", (_P,) * 8 + (_I,) * 5 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        rows_ptr, half_ptr, weight_ptr, logits_ptr, selected_ptr, routing_ptr, bf16_ptr, counters_ptr, rows, hidden,
        experts, top_k, int(weight_bf16), stream)))


def register_qwen4_exp_router(*, replace: bool = True) -> None:
    register(KernelKey("hip_gfx1151", "router", "f32", ROUTER_VARIANT), qwen4_exp_router, replace=replace)


register_qwen4_exp_router()
