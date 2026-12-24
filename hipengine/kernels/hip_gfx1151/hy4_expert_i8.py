"""Grouped projection on raw Q4_K or Q8_0 weights with exact int8 weights (gfx1151).

Stage: float activations are split into int8 planes per 32-element block.
GEMM: tiles of 16 rows of one expert or head against the raw weights on the
wave32 int8 WMMA unit. See ``hy4_expert_i8.hip`` for the arithmetic and the
fragment layout.
"""
import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_STAGE_ARGS = (ctypes.c_void_p,) * 7 + (ctypes.c_int,) * 4 + (ctypes.c_void_p,)
_GEMM_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 5 + (ctypes.c_void_p,)
_GEMM_Q8_ARGS = (ctypes.c_void_p,) * 8 + (ctypes.c_int,) * 5 + (ctypes.c_void_p,)
_PACK_ARGS = (ctypes.c_void_p,) * 2 + (ctypes.c_int,) * 2 + (ctypes.c_void_p,)
EXPERT_I8_PLANES = 3


def build_hy4_expert_i8():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_expert_i8', target_arch='gfx1151')


def hy4_expert_stage_i8(x, row_map, rowmask, planes, da, xsum, rows, k, planes_n, *, col_map=None, pitch=None,
                        shared_scale=False, stream=0, library=None, runtime=None):
    """Split ``rows`` source rows of ``x`` into ``planes_n`` int8 planes per 32-element block.

    Source row ``r`` starts at ``x + row_map[r] * pitch + col_map[r]`` (identity
    rows and no offset when the maps are null; ``pitch`` defaults to ``k``). A
    zero ``rowmask[r]`` yields zero planes and scales. ``planes`` is
    ``[plane][block][row][32]`` int8, ``da`` is ``[row][block][plane]`` and
    ``xsum`` is ``[row][block]``. With ``shared_scale=True`` the three planes
    are signed base-256 digits, ``da`` is ``[row][block]``, and ``xsum`` is unused.
    Only a shared-scale dense panel projection can consume that representation.
    """
    library = library or build_hy4_expert_i8()
    runtime = runtime or get_hip_runtime()
    symbol = 'hipengine_hy4_dense_stage_shared_scale' if shared_scale else 'hipengine_hy4_expert_stage_i8'
    fn = signed_kernel_fn(library, symbol, _STAGE_ARGS, ctypes.c_int)
    status = fn(x, row_map or 0, rowmask, col_map or 0, planes, da, xsum, rows, k, pitch or k, planes_n, stream)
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

def hy4_decode_q4(x, ids, w, out, rows, routes, experts, k, n, *, scratch, up=None, limit=0.,
                  stream=0, library=None, runtime=None):
    """Project a shared row or one row per route. Scratch holds 48 blocks of 36 bytes per row."""
    if k != 1536:
        raise ValueError('Hy4 routed dot4 requires 1536 input features')
    args = (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 4 + (ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p)
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_decode_q4', args, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(x, ids, w, out, scratch, rows, routes, experts, n, up, limit, stream))


def hy4_decode_panel_q8(x, packed, scratch, out, n, k, *, pair=None, stream=0, library=None, runtime=None):
    """Use 20 scratch bytes per 16 inputs, optionally sharing codes with a second (panel, output, width)."""
    second, other, m = (None, None, 0) if pair is None else pair
    args = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 2 + (ctypes.c_void_p,) * 2 + (ctypes.c_int, ctypes.c_void_p)
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_decode_panel_q8', args, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(x, packed, scratch, out, n, k, second, other, m, stream))


def hy4_decode_panel_q8_rows(x, packed, scratch, out, rows, n, k, *, pair=None, stream=0, library=None, runtime=None):
    """``hy4_decode_panel_q8`` for 2 to 8 rows that share every weight read; 20 scratch bytes per 16 inputs."""
    second, other, m = (None, None, 0) if pair is None else pair
    args = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 3 + (ctypes.c_void_p,) * 2 + (ctypes.c_int, ctypes.c_void_p)
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_decode_panel_q8_rows', args, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(x, packed, scratch, out, rows, n, k, second, other, m, stream))


def hy4_decode_heads_q8_rows(x, packed, scratch, out, rows, heads, k, n, *, stream=0, library=None, runtime=None):
    """Per-head projection of [rows, heads, k] by head panels [heads, n, k], for up to 8 rows."""
    args = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 4 + (ctypes.c_void_p,)
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_decode_heads_q8_rows', args, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(x, packed, scratch, out, rows, heads, n, k, stream))


def hy4_pack_dense_panel(src, dst, n, k, *, stream=0, library=None, runtime=None):
    """Pack one resident Q8 matrix; complete panels occupy exactly the raw byte count."""
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_pack_dense_panel', _PACK_ARGS, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(src, dst, n, k, stream))


def hy4_dense_panel_q8_i8(planes, da, qweight, te, tr, tc, out_row, out, rows, n, k, tiles, planes_n,
                          *, shared_scale=False, stream=0, library=None, runtime=None):
    """Multiply by one dense panel-packed Q8 matrix using the staging format specified."""
    # Long reductions reuse input panels between waves. For small row counts the
    # extra output traffic costs more than those reads save.
    sliced = (rows >= 384 and rows % 32 == 0 and n == 3072 and k >= 13824
              and not out_row and tiles == rows // 16 and planes_n == 3)
    symbol = 'hipengine_hy4_dense_panel_q8_shared_scale' if shared_scale else 'hipengine_hy4_dense_panel_q8_i8'
    if sliced:
        symbol += '_sliced'
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), symbol, _GEMM_Q8_ARGS, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(planes, da, qweight, te, tr, tc, out_row or 0, out, rows, n, k, tiles, planes_n, stream))


def hy4_dense_panel_q8_single(planes, da, qweight, te, tr, tc, out_row, out, rows, n, k, tiles, planes_n,
                              *, stream=0, library=None, runtime=None):
    """Dense Q8_0 with symmetric int8 activations and one FP32 scale per 32 inputs."""
    if planes_n != 1:
        raise ValueError('single-plane Q8 requires exactly one activation plane')
    hy4_dense_panel_q8_i8(planes, da, qweight, te, tr, tc, out_row, out, rows, n, k, tiles, planes_n,
                          stream=stream, library=library, runtime=runtime)


def hy4_head_panel_q8_i8(planes, da, qweight, te, tr, tc, out_row, out, rows, n, k, tiles, planes_n,
                         *, stream=0, library=None, runtime=None):
    """Project rows through panel-packed Q8 matrices indexed by the tile's head."""
    fn = signed_kernel_fn(library or build_hy4_expert_i8(), 'hipengine_hy4_head_panel_q8_i8', _GEMM_Q8_ARGS, ctypes.c_int)
    (runtime or get_hip_runtime()).check(fn(planes, da, qweight, te, tr, tc, out_row or 0, out, rows, n, k, tiles, planes_n, stream))


def hy4_expert_gemm_q8_i8(planes, da, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles,
                          planes_n, *, stream=0, library=None, runtime=None):
    """Project staged rows through per-tile raw Q8_0 matrices (``[expert][n][k]``).

    Same tiling and output mapping as ``hy4_expert_gemm_q4k_i8``; the weight of
    a 32-element block is its fp16 scale times the raw int8 codes.
    """
    library = library or build_hy4_expert_i8()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, 'hipengine_hy4_expert_gemm_q8_i8', _GEMM_Q8_ARGS, ctypes.c_int)
    status = fn(planes, da, qweight, tile_expert, tile_row0, tile_cnt, out_row or 0, out, rows, n, k, tiles, planes_n,
                stream)
    if status:
        runtime.check(status)
