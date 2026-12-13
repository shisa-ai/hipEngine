"""Noncausal ring attention and pointwise operations for resident draft rows."""

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, capture_stream
from hipengine.kernels.registry import KernelKey, register


@lru_cache(maxsize=2)
def _library(arch):
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='inkling2_draft',
                     profile='decode', target_arch=arch, output_name='inkling2_draft.so')


@lru_cache(maxsize=10)
def _symbol(arch, name, pointers, ints, floats):
    fn = getattr(_library(arch), 'hipengine_draft_' + name)
    fn.argtypes = ([ctypes.c_void_p] * pointers + [ctypes.c_int] * ints + [ctypes.c_float] * floats
                   + [ctypes.c_void_p])
    fn.restype = ctypes.c_int
    return fn


def _check(status, name):
    if status != HIP_SUCCESS:
        raise HipError(status, f'Draft {name} failed')


def launch_ring(q, k, v, kp, vp, out, rows, start, end, length, nq, nk, *, target_arch):
    """Attend to committed [start, end) in a dense ring and all proposal rows."""
    if not (0 < rows and 0 <= start <= end and end - start <= length and length > 0
            and nq > 0 and nk > 0 and nq % nk == 0 and end + rows + 8 < 2**31):
        raise ValueError('Invalid draft ring geometry')
    fn = _symbol(target_arch, 'ring', 6, 6, 0)
    _check(fn(q, k, v, kp, vp, out, rows, start, end, length, nq, nk, capture_stream()), 'ring attention')


def launch_rotate(x, gain, tables, rows, heads, eps, *, target_arch):
    """Apply RMS gain and NeoX rotation in place to 128-wide heads."""
    fn = _symbol(target_arch, 'rotate', 3, 2, 1)
    _check(fn(x, gain, tables, rows, heads, eps, capture_stream()), 'head normalization and rotation')


def launch_silu(gate, up, count, *, target_arch):
    fn = _symbol(target_arch, 'silu', 2, 1, 0)
    _check(fn(gate, up, count, capture_stream()), 'gated activation')


def launch_latent(x, bias, count, *, target_arch):
    fn = _symbol(target_arch, 'latent', 2, 1, 0)
    _check(fn(x, bias, count, capture_stream()), 'latent activation')


def launch_update(state, joint, bias, rank, *, target_arch):
    fn = _symbol(target_arch, 'update', 3, 1, 0)
    _check(fn(state, joint, bias, rank, capture_stream()), 'recurrent update')


for _backend in ('hip_gfx1100', 'hip_gfx1151'):
    register(KernelKey(_backend, 'inkling2_draft', 'inkling2_mixed', 'update'), launch_update)
    register(KernelKey(_backend, 'inkling2_draft', 'inkling2_mixed', 'latent'), launch_latent)
    for _variant, _fn in (('ring128', launch_ring), ('rotate128', launch_rotate), ('silu', launch_silu)):
        register(KernelKey(_backend, 'inkling2_draft', 'inkling2_mixed', _variant), _fn)
