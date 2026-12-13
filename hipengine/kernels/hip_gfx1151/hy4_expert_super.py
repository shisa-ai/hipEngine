"""Q4_K expert projections over 256-value superblocks on gfx1151."""
from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_STAGE_ARGS = (ctypes.c_void_p,) * 6 + (ctypes.c_int,) * 2 + (ctypes.c_void_p,)
_GEMM_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 5 + (ctypes.c_void_p,)
_GATE_UP_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 4 + (ctypes.c_float, ctypes.c_void_p)


def build_hy4_expert_super(*, single_part=False):
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_expert_super', target_arch='gfx1151',
                     extra_flags=('-DHY4_SINGLE_PART',) if single_part else ())


def hy4_expert_stage_super(x, row_map, rowmask, parts, scale, sums, rows, k, *, stream=0, library=None, runtime=None):
    """Stage one or two FP16 parts with one power-of-two scale per 256 values.

    Pass the same library to staging and projection. Single-part builds need
    only two bytes per input for parts; both builds keep the split sums.

    For ``rows`` padded rows and ``k`` input columns (a multiple of 256),
    ``parts``, ``scale``, ``sums`` take 4, 4/256 and 32/256 bytes per element.
    A null row map means identity; masked rows never read their source.
    """
    fn = signed_kernel_fn(library or build_hy4_expert_super(), 'hipengine_hy4_expert_stage_super',
                          _STAGE_ARGS, ctypes.c_int)
    status = fn(x, row_map or 0, rowmask, parts, scale, sums, rows, k, stream)
    if status:
        (runtime or get_hip_runtime()).check(status)


def hy4_expert_gemm_super(parts, scale, sums, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k,
                          tiles, *, pair_tiles=False, stream=0, library=None, runtime=None):
    """Project compact tiles through raw Q4_K weights, optionally sharing weights across adjacent tiles."""
    fn = signed_kernel_fn(library or build_hy4_expert_super(), 'hipengine_hy4_expert_gemm_super_dispatch',
                          _GEMM_ARGS, ctypes.c_int)
    status = fn(parts, scale, sums, qweight, tile_expert, tile_row0, tile_cnt, out_row or 0, out, rows, n, k,
                tiles, pair_tiles, stream)
    if status:
        (runtime or get_hip_runtime()).check(status)


def hy4_expert_gate_up_super(parts, scale, sums, gate, up, tile_expert, tile_row0, tile_cnt, out, rows, n, k,
                             tiles, limit, *, stream=0, library=None, runtime=None):
    """Compute both Q4_K projections and write clamped SwiGLU to live compact rows only."""
    fn = signed_kernel_fn(library or build_hy4_expert_super(), 'hipengine_hy4_expert_gate_up_super',
                          _GATE_UP_ARGS, ctypes.c_int)
    status = fn(parts, scale, sums, gate, up, tile_expert, tile_row0, tile_cnt, out, rows, n, k, tiles, limit, stream)
    if status:
        (runtime or get_hip_runtime()).check(status)
