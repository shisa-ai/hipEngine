"""Routed experts on symmetric INT4 group-128 weights (gfx1151).

Prefill stages FP16 activations once and runs tiles of compact rows on the FP16
matrix unit. Decode projects selected experts column by column, with FP32 or
int8 activations. See ``int4_g128_expert.hip`` for the layouts.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_P, _I = ctypes.c_void_p, ctypes.c_int


def build_int4_g128_expert():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='int4_g128_expert', target_arch='gfx1151')


def _call(symbol, argtypes, args, stream, library, runtime):
    fn = signed_kernel_fn(library or build_int4_g128_expert(), symbol, (*argtypes, _P), _I)
    status = fn(*args, stream)
    if status:
        (runtime or get_hip_runtime()).check(status)


def int4_g128_stage(x, rowmask, parts, scale, rows, k, *, by_row=False, stream=0, library=None, runtime=None):
    """Stage rows: two bytes per value, one FP32 scale per 256 values.

    Rows that a mask excludes are not read. Compact rows can be picked from the order ``by_row``, in which a row takes
    64 values more; ``int4_g128_gemm`` takes the other.
    """
    _call('hipengine_int4_g128_stage', (_P,) * 4 + (_I,) * 3,
          (x, rowmask or 0, parts, scale, rows, k, int(by_row)), stream, library, runtime)


def int4_g128_gather(parts, scale, row_src, out, out_scale, tokens, rows, k, *, stream=0, library=None, runtime=None):
    """Compact row ``r`` from row ``row_src[r]`` of ``tokens`` rows staged ``by_row``."""
    _call('hipengine_int4_g128_gather', (_P,) * 5 + (_I,) * 3, (parts, scale, row_src, out, out_scale, tokens, rows, k),
          stream, library, runtime)


def int4_g128_gemm(parts, scale, weights, tile_expert, units, tile_cnt, out_row, out, rows, n, k, count, *,
                   half=False, stream=0, library=None, runtime=None):
    """Project the ``count`` ``units`` of ``expert_tile_plan``; ``out_row`` scatters compact rows, negative entries are skipped.

    ``half`` writes FP16, which ``int4_g128_weighted_sum`` reads.
    """
    _call('hipengine_int4_g128_gemm', (_P,) * 8 + (_I,) * 5,
          (parts, scale, weights, tile_expert, units, tile_cnt, out_row or 0, out, rows, n, k, count, int(half)),
          stream, library, runtime)


def int4_g128_gate_up(parts, scale, gate, up, tile_expert, units, tile_cnt, out, rows, n, k, count, limit, *,
                      row_src=0, tokens=0, packed_scale=0, stream=0, library=None, runtime=None):
    """Both input projections and the clamped SwiGLU, written to live compact rows only.

    With ``row_src``, ``parts`` has ``tokens`` rows staged ``by_row``, and compact row ``r`` is row ``row_src[r]`` of them.
    With ``packed_scale``, ``out`` and it get what ``int4_g128_stage`` makes of the rows: FP16 parts and scales.
    """
    _call('hipengine_int4_g128_gate_up', (_P,) * 9 + (_I,) * 5 + (ctypes.c_float, _P),
          (parts, scale, gate, up, tile_expert, units, tile_cnt, row_src, out, tokens, rows, n, k, count, limit, packed_scale),
          stream, library, runtime)


def int4_g128_route_tiles(ids, tile_expert, routes, *, stream=0, library=None, runtime=None):
    """``tile_expert`` of a plan where each of at most 1,024 routes has a tile of its own, from the int64 routes."""
    _call('hipengine_int4_g128_route_tiles', (_P,) * 2 + (_I,), (ids, tile_expert, routes), stream, library, runtime)


def int4_g128_weighted_sum(values, weights, out, tokens, routes, n, *, stream=0, library=None, runtime=None):
    """Sum FP16 ``[tokens, routes, n]`` with FP32 weights ``[tokens, routes]`` into FP32 rows."""
    _call('hipengine_int4_g128_weighted_sum', (_P,) * 3 + (_I,) * 3, (values, weights, out, tokens, routes, n),
          stream, library, runtime)


def int4_g128_selected(x, ids, weights, out, rows, routes, experts, k, n, *, scratch=0, up=None, limit=0.,
                       stream=0, library=None, runtime=None):
    """Project ``routes / rows`` selected experts per input row.

    ``scratch`` (``rows * k * 9 / 8`` bytes) selects int8 activations with one
    scale per 32 values; without it activations stay FP32. ``up`` fuses the
    second projection and the clamped SwiGLU.
    """
    _call('hipengine_int4_g128_selected', (_P,) * 6 + (_I,) * 5 + (ctypes.c_float,),
          (x, ids, weights, up or 0, out, scratch or 0, rows, routes, experts, n, k, limit),
          stream, library, runtime)


def int4_g128_selected_shared(x, ids, weights, out, rows, routes, experts, k, n, *, tokens, scratch, members, up=None,
                              limit=0., stream=0, library=None, runtime=None):
    """``int4_g128_selected`` with int8 activations for up to 8 tokens, reading each distinct expert once.

    A call with ``up`` also fills ``members`` (36 bytes per route); the down
    projection of the same routes must follow it.
    """
    _call('hipengine_int4_g128_selected_shared', (_P,) * 7 + (_I,) * 6 + (ctypes.c_float,),
          (x, ids, weights, up or 0, out, scratch, members, tokens, rows, routes, experts, n, k, limit),
          stream, library, runtime)
