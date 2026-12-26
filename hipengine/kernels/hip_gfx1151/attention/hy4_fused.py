"""Hy4 prefill attention in one pass over a history that the queries of a chunk share (gfx1151)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

KEY_DIM, KV_RANK = 576, 512


@lru_cache(maxsize=1)
def _kernel():
    library = build_hip(sources=[Path(__file__).with_suffix(".hip")], family="hy4_fused", target_arch="gfx1151")
    return signed_kernel_fn(library, "hipengine_hy4_fused_attention",
                            (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 5 + (ctypes.c_float, ctypes.c_void_p),
                            ctypes.c_int)


def fused_scratch_bytes(tokens, heads, keys):
    """FP16 query rows, and key rows and value columns of ``keys`` positions plus the tiles at both ends."""
    return 2 * ((tokens + 63) // 64 * 64 * heads * KEY_DIM + (keys + 32) * (KEY_DIM + KV_RANK))


def fused_attention(query, keys, sinks, out, scratch, tokens, heads, pos0, window, ring_rows, scale, *, runtime=None):
    """Attention of ``tokens`` queries from ``pos0`` over every earlier key, or those inside ``window``.

    ``query`` is token-major [tokens, heads, 576], ``keys`` [rows, 576] with row ``pos % ring_rows``
    (or ``pos``), and ``out`` token-major [tokens, heads, 512], all FP32.
    """
    status = _kernel()(query, keys, sinks, out, scratch, tokens, heads, pos0, window, ring_rows, scale, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)
