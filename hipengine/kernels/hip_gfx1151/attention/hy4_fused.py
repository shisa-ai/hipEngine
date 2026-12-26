"""Hy4 prefill attention in one pass over a history that the queries of a chunk share (gfx1151)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import row_pitch

KEY_DIM, KV_RANK = 576, 512


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="hy4_fused", target_arch="gfx1151")


@lru_cache(maxsize=1)
def _rope():
    return signed_kernel_fn(_library(), "hipengine_hy4_rope_queries",
                            (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 6 + (ctypes.c_void_p,), ctypes.c_int)


@lru_cache(maxsize=1)
def _kernel():
    return signed_kernel_fn(_library(), "hipengine_hy4_fused_attention",
                            (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 5 + (ctypes.c_float, ctypes.c_int, ctypes.c_void_p),
                            ctypes.c_int)


def fused_scratch_bytes(tokens, heads, keys):
    """FP16 query rows, and key rows and value columns of ``keys`` positions plus the tiles at both ends."""
    return 2 * ((tokens + 63) // 64 * 64 * heads * KEY_DIM + (keys + 32) * (KEY_DIM + KV_RANK))


def fused_attention(query, keys, sinks, out, scratch, tokens, heads, pos0, window, ring_rows, scale, *,
                    packed=False, pitch=None, runtime=None):
    """Attention of ``tokens`` queries from ``pos0`` over every earlier key, or those inside ``window``.

    ``query`` is token-major [tokens, heads, 576], ``keys`` [rows, 576] with row ``pos % ring_rows``
    (or ``pos``), and ``out`` token-major [tokens, heads, 512], all FP32. With ``packed``, ``query``
    and ``out`` are FP16 [heads, 16 values, rows], as ``hy4_dense_fp16.dense_packed`` writes and reads them.
    Part of a larger packed batch starts at a multiple of 64 rows and names the ``pitch`` of the batch.
    """
    pitch = (pitch or row_pitch(tokens)) if packed else 0
    status = _kernel()(query, keys, sinks, out, scratch, tokens, heads, pos0, window, ring_rows, scale, pitch, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


def rope_queries(q, query, cos, sin, rows, heads, qk, rope, pos0, *, pitch=None, runtime=None):
    """Rotate the last ``rope`` of each head's ``qk`` values into packed ``query``, both packed FP16."""
    status = _rope()(q, query, cos, sin, rows, pitch or row_pitch(rows), heads, qk, rope, pos0, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


@lru_cache(maxsize=1)
def _selected():
    return signed_kernel_fn(_library(), "hipengine_hy4_fused_selected",
                            (ctypes.c_void_p,) * 6 + (ctypes.c_int,) * 6 + (ctypes.c_float, ctypes.c_void_p), ctypes.c_int)


def selected_scratch_bytes(keys):
    """FP16 score rows and value columns of ``keys`` positions in whole groups of four."""
    return (keys + 3) // 4 * 4 * 2 * (KEY_DIM + KV_RANK)


def fused_selected_attention(query, keys, active, sinks, out, scratch, tokens, pos0, stride, scale, *, pitch=None,
                             packed=0, room=None, runtime=None):
    """32 heads over the 511 groups of four positions that each token selected, and its own group up to itself.

    ``active`` is int32 [tokens, stride]; ``query`` and ``out`` are packed FP16 as in ``fused_attention``.
    ``scratch`` is laid out for ``room`` positions, by default up to the last token. The first ``packed`` of them are
    there already, from an earlier call with the same keys and room. -1 packs only the groups that these tokens read,
    and leaves nothing for a later call.
    """
    status = _selected()(query, keys, active, sinks, out, scratch, tokens, pitch or row_pitch(tokens), pos0, stride,
                         packed, room or pos0 + tokens, scale, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


@lru_cache(maxsize=1)
def _index():
    return signed_kernel_fn(_library(), "hipengine_hy4_index_history",
                            (ctypes.c_void_p,) * 6 + (ctypes.c_int,) * 2 + (ctypes.c_void_p,), ctypes.c_int)


def index_scratch_bytes(tokens, end):
    """FP16 copies of the 16 queries of each token and of the groups before ``end``."""
    return 256 * (16 * tokens + (end - 1) // 4)


def index_history(query, weights, pools, scores, active, scratch, tokens, pos0, *, runtime=None):
    """``hy4_sparse_history`` with FP16 products. Each row lists its 511 groups by position, not by score.

    ``scratch`` takes ``index_scratch_bytes(tokens, pos0 + tokens)``.
    """
    status = _index()(query, weights, pools, scores, active, scratch, pos0, tokens, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)
