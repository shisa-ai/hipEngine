"""FP16 matrix products on Q8_0 weight panels for Hy4 prefill (gfx1151)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime


@lru_cache(maxsize=1)
def _kernel():
    library = build_hip(sources=[Path(__file__).with_suffix(".hip")], family="hy4_dense_fp16", target_arch="gfx1151")
    return signed_kernel_fn(library, "hipengine_hy4_dense_fp16",
                            (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 4 + (ctypes.c_void_p,), ctypes.c_int)


def dense_scratch_bytes(rows, heads, k):
    return rows * heads * (2 * k + 4)


def dense_fp16(x, panels, out, scratch, rows, n, k, *, heads=1, runtime=None):
    """``out[r, h] = panels[h] @ x[r, h]`` for FP32 rows and the panels of ``hy4_pack_dense_panel``.

    ``n`` is a multiple of 16 and ``k`` of 32. The heads' matrices follow each other in ``panels``.
    """
    status = _kernel()(x, panels, out, scratch, rows, heads, n, k, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)
