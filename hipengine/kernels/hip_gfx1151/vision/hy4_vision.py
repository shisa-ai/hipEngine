"""Vision transformer kernels with FP16 WMMA operands. Every argument is a raw device pointer.

Measured on gfx1151 and gfx1100.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache, partial
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
VARIANT = "wmma_fp16_acc32"
HEAD_TILES = (5, 8)  # The attention kernel serves heads of 65 to 80 and 113 to 128 channels, in tiles of 16.


@lru_cache(maxsize=2)
def _library(arch):
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="hy4_vision", target_arch=arch)


def _launch(name, types, args, runtime, stream, arch):
    fn = signed_kernel_fn(_library(arch), "hipengine_hy4_vision_" + name, (*types, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(*args, stream)))


def vision_pack(x, packed, rows, cols, *, runtime=None, stream=0, arch="gfx1151"):
    """FP32 ``x[rows, cols]`` to the FP16 operand layout of :func:`vision_linear`."""
    _launch("pack", (_P, _P, _I, _I), (x, packed, rows, cols), runtime, stream, arch)


def vision_linear(x, weight, bias, y, scratch, rows, width, out, *, gelu=False, runtime=None, stream=0, arch="gfx1151"):
    """``y = x @ weight.T + bias``, then exact GELU. ``scratch`` holds ``rows * width`` FP16 values."""
    _launch("linear", (_P,) * 5 + (_I,) * 4, (x, weight, bias, y, scratch, rows, width, out, gelu), runtime, stream, arch)


def vision_product(x, weight, y, rows, width, out, *, scale=1.0, add=False, runtime=None, stream=0, arch="gfx1151"):
    """``y = x @ weight.T * scale``, or that added to ``y``, for operands of :func:`vision_pack`."""
    _launch("product", (_P,) * 3 + (_I,) * 3 + (_F, _I), (x, weight, y, rows, width, out, scale, add), runtime, stream, arch)


def vision_gated(x, gate, up, packed, rows, width, out, *, scale=1.0, gelu=False, runtime=None, stream=0, arch="gfx1151"):
    """``act(x @ gate.T) * (x @ up.T) * scale`` as an operand of :func:`vision_product`, all operands packed.

    ``act`` is SiLU, or exact tanh-approximate GELU when ``gelu`` is true.
    """
    _launch("gated", (_P,) * 4 + (_I,) * 3 + (_F, _I), (x, gate, up, packed, rows, width, out, scale, int(gelu)),
            runtime, stream, arch)


def attention_supports(dim):
    return (dim + 15) // 16 in HEAD_TILES


def attention_scratch_bytes(tokens, heads, dim):
    return 2 * heads * ((dim + 15) // 16 * 16) * (tokens + (tokens + 15) // 16 * 16)


def vision_attention(q, k, v, out, scratch, tokens, heads, dim, *, runtime=None, stream=0, arch="gfx1151"):
    """Bidirectional softmax attention of token-major projections, without a stored score matrix."""
    _launch("attention", (_P,) * 5 + (_I,) * 3, (q, k, v, out, scratch, tokens, heads, dim), runtime, stream, arch)


def vision_norm(x, weight, bias, y, rows, cols, eps, *, runtime=None, stream=0, arch="gfx1151"):
    """LayerNorm, or RMSNorm when ``bias`` is null."""
    _launch("norm", (_P,) * 4 + (_I, _I, _F), (x, weight, bias, y, rows, cols, eps), runtime, stream, arch)


def vision_add(x, y, rows, cols, *, runtime=None, stream=0, arch="gfx1151"):
    _launch("add", (_P, _P, _I, _I), (x, y, rows, cols), runtime, stream, arch)


def vision_merge(x, y, height, width, hidden, merge, *, runtime=None, stream=0, arch="gfx1151"):
    """Gather each merge-by-merge patch block of a raster grid into one row."""
    _launch("merge", (_P, _P) + (_I,) * 4, (x, y, height, width, hidden, merge), runtime, stream, arch)


KERNELS = dict(pack=vision_pack, linear=vision_linear, product=vision_product, gated=vision_gated,
               attention=vision_attention, norm=vision_norm, add=vision_add, merge=vision_merge)


def register_hy4_vision_kernels():
    for name, fn in KERNELS.items():
        register(KernelKey("hip_gfx1151", "vision_" + name, "fp16", VARIANT), fn, replace=True)
        register(KernelKey("hip_gfx1100", "vision_" + name, "fp16", VARIANT), partial(fn, arch="gfx1100"), replace=True)


register_hy4_vision_kernels()
