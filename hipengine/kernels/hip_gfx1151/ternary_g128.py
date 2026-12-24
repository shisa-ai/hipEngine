"""Decode-time products with balanced-ternary GGUF weights (gfx1151). See ``ternary_g128.hip``."""
from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_P, _I = ctypes.c_void_p, ctypes.c_int
FORMATS = frozenset((66, 67, 73))  # U27_1, T3_2, U9_2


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


def ternary_stage(x, signs, out, rows, k, block, *, bf16=False, stream=0, library=None, runtime=None):
    """Rotate FP32 or BF16 rows (``signs`` null: no rotation) and quantize them to int8."""
    _call('hipengine_ternary_stage', (_P,) * 3 + (_I,) * 4, (x, signs or 0, out, rows, k, block, int(bf16)),
          stream, library, runtime)


def ternary_product(ggml_type, x, weights, out, n, k, *, row_scale=0, ids=0, id_map=0, job_weight=0, jobs=1,
                    jobs_per_x=1, bf16_out=False, clamp=0., stream=0, library=None, runtime=None):
    """``out[j] = W[id_map[ids[j]]] x[j // jobs_per_x] * job_weight[j]`` for staged ``x``.

    Jobs with a negative matrix leave their output rows alone, so two tiers can
    share ``out``. The output is FP32, or BF16 with ``bf16_out``; ``clamp`` applies
    ``relu(clamp * tanh(y / clamp))^2`` to it.
    """
    if bf16_out and clamp:
        raise ValueError('the activation has FP32 output only')
    mode = 2 if clamp else int(bf16_out)
    _call('hipengine_ternary_product', (_I,) + (_P,) * 7 + (_I,) * 5 + (ctypes.c_float,),
          (int(ggml_type), x, weights, row_scale or 0, ids or 0, id_map or 0, job_weight or 0, out, n, k, jobs,
           jobs_per_x, mode, clamp), stream, library, runtime)
