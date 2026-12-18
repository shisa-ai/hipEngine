"""Raw-pointer FP32 Pixtral vision primitives for the gfx11 backends."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_suffix('.hip')
_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float


def build_pixtral_vision(*, load=True, require_cached=False, compiler_version=None):
    return build_hip(sources=[_SOURCE], family='pixtral_vision', profile='prefill',
                     output_name='pixtral_vision.so', load=load,
                     require_cached=require_cached, compiler_version=compiler_version)


def plan_pixtral_vision_build(**kwargs):
    return plan_hip_build(sources=[_SOURCE], family='pixtral_vision', profile='prefill',
                          output_name='pixtral_vision.so', **kwargs)


@lru_cache(maxsize=1)
def _library():
    return build_pixtral_vision()


def _launch(name, types, args, stream):
    fn = signed_kernel_fn(_library(), 'hipengine_pixtral_vision_' + name,
                          (*types, _P), ctypes.c_int)
    get_hip_runtime().check(int(fn(*args, stream)))


def pixtral_vision_norm(x, w, y, rows, width, eps, *, stream=0):
    _launch('norm', (_P, _P, _P, _I, _I, _F), (x, w, y, rows, width, eps), stream)


def pixtral_vision_elementwise(x, b, y, n, op, lo=0.0, hi=0.0, *, stream=0):
    _launch('elementwise', (_P, _P, _P, _I, _I, _F, _F),
            (x, b, y, n, op, lo, hi), stream)


def pixtral_vision_rope2d(x, pos_h, pos_w, y, tokens, heads, dim, theta, *, stream=0):
    _launch('rope2d', (_P, _P, _P, _P, _I, _I, _I, _F),
            (x, pos_h, pos_w, y, tokens, heads, dim, theta), stream)


def pixtral_vision_transpose(x, y, tokens, heads, dim, direction, *, stream=0):
    _launch('transpose', (_P, _P, _I, _I, _I, _I),
            (x, y, tokens, heads, dim, direction), stream)


def pixtral_vision_softmax(x, rows, cols, *, stream=0):
    _launch('softmax', (_P, _I, _I), (x, rows, cols), stream)


def pixtral_vision_merge(x, y, gh, gw, hidden, merge, *, stream=0):
    _launch('merge', (_P, _P, _I, _I, _I, _I),
            (x, y, gh, gw, hidden, merge), stream)


def register_pixtral_vision_kernels():
    for backend in ('hip_gfx1100', 'hip_gfx1151'):
        for layer, fn in (
            ('vision_rmsnorm', pixtral_vision_norm),
            ('vision_elementwise', pixtral_vision_elementwise),
            ('vision_rope2d', pixtral_vision_rope2d),
            ('vision_transpose', pixtral_vision_transpose),
            ('vision_softmax', pixtral_vision_softmax),
            ('vision_merge', pixtral_vision_merge),
        ):
            register(KernelKey(backend, layer, 'fp32', 'pixtral'), fn, replace=True)


register_pixtral_vision_kernels()
