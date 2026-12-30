"""Products with balanced-ternary GGUF weights (gfx1151). See ``ternary_g128.hip``."""
from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_P, _I = ctypes.c_void_p, ctypes.c_int
QUANT_NAMES = {66: "gguf_u27_1", 67: "gguf_t3_2", 73: "gguf_u9_2"}
FORMATS = frozenset(QUANT_NAMES)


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


def ternary_share_jobs(ids, groups, jobs, *, stream=0, library=None, runtime=None):
    """Find the jobs of a product with equal ids. ``groups`` takes 4 int32 per job."""
    _call('hipengine_ternary_share_jobs', (_P, _P, _I), (ids, groups, jobs), stream, library, runtime)


def ternary_product(ggml_type, x, weights, out, n, k, *, row_scale=0, ids=0, id_map=0, job_weight=0, jobs=1,
                    jobs_per_x=1, bf16_out=False, clamp=0., groups=0, jobs_per_row=1, stream=0, library=None, runtime=None):
    """``out[j] = W[id_map[ids[j]]] x[j // jobs_per_x] * job_weight[j]`` for staged ``x``.

    Jobs with a negative matrix leave their output rows alone, so two tiers can
    share ``out``. The output is FP32, or BF16 with ``bf16_out``; ``clamp`` applies
    ``relu(clamp * tanh(y / clamp))^2`` to it. With ``groups`` from ``ternary_share_jobs``
    up to four jobs of one matrix read it together, with the same results (T3_2 and U9_2).
    Of ``jobs_per_row`` jobs in a row no two may have the same id.
    """
    mode = int(bf16_out) | 2 * bool(clamp)
    _call('hipengine_ternary_product', (_I,) + (_P,) * 7 + (_I,) * 5 + (ctypes.c_float, _P, _I),
          (int(ggml_type), x, weights, row_scale or 0, ids or 0, id_map or 0, job_weight or 0, out, n, k, jobs,
           jobs_per_x, mode, clamp, groups or 0, jobs_per_row), stream, library, runtime)


def ternary_dense_rows(ggml_type, x, weights, out, rows, n, k, *, bf16_out=False, clamp=0., stream=0, library=None,
                       runtime=None):
    """``out[r] = W x[r]`` for 2 to 8 staged rows, which share each unpacked weight. Seven need room for eight."""
    _call('hipengine_ternary_dense_rows', (_I,) + (_P,) * 3 + (_I,) * 4 + (ctypes.c_float,),
          (int(ggml_type), x, weights, out, rows, n, k, int(bf16_out) | 2 * bool(clamp), clamp),
          stream, library, runtime)


def ternary_dense_panel(ggml_type, x, weights, out, rows, n, k, *, bf16_out=False, clamp=0., stream=0, library=None,
                        runtime=None):
    """``out[r] = W x[r]`` for many staged rows, 128 per weight read."""
    _call('hipengine_ternary_dense_panel', (_I,) + (_P,) * 3 + (_I,) * 4 + (ctypes.c_float,),
          (int(ggml_type), x, weights, out, rows, n, k, int(bf16_out) | 2 * bool(clamp), clamp),
          stream, library, runtime)


def ternary_routed_panel(ggml_type, x, weights, out, n, k, *, tiles, max_tiles, row_scale=0, id_map=0, x_row=0,
                         out_row=0, row_weight=0, bf16_out=False, clamp=0., stream=0, library=None, runtime=None):
    """Products of rows sorted by expert.

    ``tiles`` is ``(expert, start, count, total)``: device tables of runs of at
    most 128 sorted rows, and their number. ``x_row`` and ``out_row`` map a sorted
    row to its activations and output row (null: itself).
    """
    _call('hipengine_ternary_routed_panel', (_I,) + (_P,) * 12 + (_I,) * 4 + (ctypes.c_float,),
          (int(ggml_type), x, weights, row_scale or 0, id_map or 0, *tiles, x_row or 0, out_row or 0, row_weight or 0,
           out, max_tiles, n, k, int(bf16_out) | 2 * bool(clamp), clamp), stream, library, runtime)


def ternary_rotate_panel(x, signs, out, rows, k, block, *, stream=0, library=None, runtime=None):
    """Rotate BF16 rows into the input panels of ``nemochonk_bf16_tile_product_packed`` (rows padded to 128)."""
    _call('hipengine_ternary_rotate_panel', (_P,) * 3 + (_I,) * 3, (x, signs or 0, out, rows, k, block),
          stream, library, runtime)


def ternary_expand_panel(ggml_type, weights, out, n, k, *, stream=0, library=None, runtime=None):
    """Unpack ``[n, k]`` weights to the BF16 weight panels of the same product; ``n`` in multiples of 128."""
    _call('hipengine_ternary_expand_panel', (_I, _P, _P, _I, _I), (int(ggml_type), weights, out, n, k),
          stream, library, runtime)


VARIANTS = {
    "selected_gemv_i8_f32": ternary_product,
    "dense_rows_i8_f32": ternary_dense_rows,
    "dense_i8_wmma_prefill_f32": ternary_dense_panel,
    "grouped_i8_wmma_prefill_f32": ternary_routed_panel,
    "expand_bf16_panel": ternary_expand_panel,
}
