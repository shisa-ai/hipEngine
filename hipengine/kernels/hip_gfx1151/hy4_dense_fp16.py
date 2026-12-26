"""FP16 matrix products on Q8_0 weight panels for Hy4 prefill (gfx1151)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

PANELS, FLOATS, BLOCKS = range(3)


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="hy4_dense_fp16", target_arch="gfx1151")


@lru_cache(maxsize=None)
def _kernel(name="", pointers=4, sizes=4):
    return signed_kernel_fn(_library(), "hipengine_hy4_dense_fp16" + name,
                            (ctypes.c_void_p,) * pointers + (ctypes.c_int,) * sizes + (ctypes.c_void_p,), ctypes.c_int)


def dense_scratch_bytes(rows, heads, k):
    return rows * heads * (2 * k + 4)


def row_pitch(rows):
    """Rows of packed activations, ``[head][16 values][row]``."""
    return (rows + 63) // 64 * 64


def dense_stage(x, out, scale, rows, k, *, heads=1, runtime=None):
    """Pack FP32 rows ``[rows][heads][k]``, with one FP32 scale per row and head."""
    status = _kernel("_stage", 3, 4)(x, out, scale, rows, row_pitch(rows), heads, k, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


def dense_packed(x, scale, panels, out, rows, n, k, *, heads=1, steps=None, out_steps=None, gate=0, packed=True,
                 weights=PANELS, spare=0, pitch=None, runtime=None):
    """``dense_fp16`` for packed input, whose heads are ``steps`` blocks of 16 apart (``out_steps`` in packed output).

    The output is packed FP16, times ``sigmoid(gate)`` if there is one, or FP32 rows.
    Rows of the input are ``pitch`` apart, by default ``row_pitch(rows)`` as in the output.
    ``weights`` says what ``panels`` holds. The other two layouts, ``[heads * n, k]`` in FP32 or as
    Q8_0 blocks, are for FP32 output only. FP32 weights need ``spare`` above 32 rows: room for their copy in FP16.
    """
    status = _kernel("_gemm", 6, 10)(x, scale, gate, panels, out, spare, rows, pitch or row_pitch(rows), row_pitch(rows),
                                     heads, n, k, steps or k // 16, out_steps or n // 16, int(packed), weights, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


def dense_fp16(x, panels, out, scratch, rows, n, k, *, heads=1, runtime=None):
    """``out[r, h] = panels[h] @ x[r, h]`` for FP32 rows and the panels of ``hy4_pack_dense_panel``.

    ``n`` is a multiple of 16 and ``k`` of 32. The heads' matrices follow each other in ``panels``.
    """
    status = _kernel()(x, panels, out, scratch, rows, heads, n, k, 0)
    if status:
        (runtime or get_hip_runtime()).check(status)
