"""Grouped expert projection on Q4_K weights with exact int8 weights (gfx1151).

Stage: float activations are split into int8 planes per 32-element block.
GEMM: tiles of 16 rows of one expert against the raw Q4_K nibbles on the
wave32 int8 WMMA unit. See ``hy4_expert_i8.hip`` for the arithmetic and the
fragment layout.
"""
import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_STAGE_ARGS = (ctypes.c_void_p,) * 6 + (ctypes.c_int,) * 3 + (ctypes.c_void_p,)
_GEMM_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 5 + (ctypes.c_void_p,)
EXPERT_I8_PLANES = 3


def build_hy4_expert_i8():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_expert_i8', target_arch='gfx1151')


def hy4_expert_stage_i8(x, row_map, rowmask, planes, da, xsum, rows, k, planes_n, *, stream=0, library=None,
                        runtime=None):
    """Split ``rows`` rows of ``x`` into ``planes_n`` int8 planes per 32-element block.

    ``row_map[r]`` is the source row of compact row ``r`` (identity when null);
    a zero ``rowmask[r]`` yields zero planes and scales. ``planes`` is
    ``[plane][block][row][32]`` int8, ``da`` is ``[row][block][plane]`` and
    ``xsum`` is ``[row][block]``.
    """
    library = library or build_hy4_expert_i8()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, 'hipengine_hy4_expert_stage_i8', _STAGE_ARGS, ctypes.c_int)
    status = fn(x, row_map or 0, rowmask, planes, da, xsum, rows, k, planes_n, stream)
    if status:
        runtime.check(status)


def hy4_expert_gemm_q4k_i8(planes, da, xsum, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles,
                           planes_n, *, stream=0, library=None, runtime=None):
    """Project staged rows through per-expert Q4_K matrices.

    Tile ``t`` holds expert ``tile_expert[t]`` over the ``tile_cnt[t]`` compact
    rows from ``tile_row0[t]``; ``tiles`` is even. ``out_row`` maps a compact
    row to its output row (negative rows are skipped); without it compact rows
    map to themselves. ``k`` is a multiple of 64.
    """
    library = library or build_hy4_expert_i8()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, 'hipengine_hy4_expert_gemm_q4k_i8', _GEMM_ARGS, ctypes.c_int)
    status = fn(planes, da, xsum, qweight, tile_expert, tile_row0, tile_cnt, out_row or 0, out, rows, n, k, tiles,
                planes_n, stream)
    if status:
        runtime.check(status)
