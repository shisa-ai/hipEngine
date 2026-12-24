"""Decode-time products with balanced-ternary GGUF weights (gfx1151). See ``ternary_g128.hip``."""
from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_P, _I = ctypes.c_void_p, ctypes.c_int


def build_ternary_g128():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='ternary_g128', target_arch='gfx1151')


def _call(symbol, argtypes, args, stream, library, runtime):
    fn = signed_kernel_fn(library or build_ternary_g128(), symbol, (*argtypes, _P), _I)
    status = fn(*args, stream)
    if status:
        (runtime or get_hip_runtime()).check(status)


def staged_bytes(k):
    """Bytes of one staged row: int8 values, an FP32 scale per 128, an int32 sum per 32."""
    return k + k // 128 * 4 + k // 32 * 4


def ternary_stage(x, signs, out, rows, k, block, *, stream=0, library=None, runtime=None):
    """Rotate FP32 rows (``signs`` null: no rotation) and quantize them to int8."""
    _call('hipengine_ternary_stage', (_P,) * 3 + (_I,) * 3, (x, signs or 0, out, rows, k, block),
          stream, library, runtime)


def ternary_product(ggml_type, x, weights, out, n, k, *, row_scale=0, ids=0, jobs=1, x_per_job=False,
                    stream=0, library=None, runtime=None):
    """``out[j] = W[ids[j]] x`` in FP32, for staged ``x`` shared by all jobs or one row per job.

    Negative ids leave their output rows alone, so two tiers can share ``out``.
    """
    _call('hipengine_ternary_product', (_I,) + (_P,) * 5 + (_I,) * 4,
          (int(ggml_type), x, weights, row_scale or 0, ids or 0, out, n, k, jobs, int(x_per_job)),
          stream, library, runtime)
