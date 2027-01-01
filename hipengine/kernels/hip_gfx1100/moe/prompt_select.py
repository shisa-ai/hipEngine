"""The eight experts of each prompt token from 256 router logits, one wave per token. See the ``.hip`` file."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

SELECT_VARIANT = "one_wave_per_token"
EXPERTS, TOP_K = 256, 8
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="prompt_select", load=True)


def prompt_select(logits_ptr: int, selected_ptr: int, routing_ptr: int, *, tokens: int, stream: int = 0, library=None,
                  runtime=None) -> None:
    """Write the experts (int64) and their softmax (FP32), ``[tokens][8]``, by falling logit; the lower number first."""

    fn = signed_kernel_fn(library or _library(), "hipengine_prompt_select", (_P,) * 3 + (_I,) * 2 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(logits_ptr, selected_ptr, routing_ptr, tokens, TOP_K, stream)))


def register_prompt_select(*, replace: bool = True) -> None:
    for backend in ("hip_gfx1100", "hip_gfx1151"):
        register(KernelKey(backend, "router_select", "fp32", SELECT_VARIANT), prompt_select, replace=replace)


register_prompt_select()
