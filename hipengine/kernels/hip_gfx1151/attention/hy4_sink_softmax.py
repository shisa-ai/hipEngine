"""Masked sink softmax for Hy4 MLA attention rows on gfx1151."""
import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime


_ARGTYPES = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int64, ctypes.c_float, ctypes.c_void_p,
)


def build_hy4_sink_softmax():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_sink_softmax',
                     target_arch='gfx1151', extra_flags=('-ffp-contract=off',))


def hy4_sink_softmax(scores, abspos, sinks, tokens, heads, seq, pos0, window, scale, *,
                     stream=0, library=None, runtime=None):
    """Normalize masked MLA score rows in place on the device."""
    library = library or build_hy4_sink_softmax()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, 'hipengine_hy4_sink_softmax_f32', _ARGTYPES, ctypes.c_int)
    status = fn(scores, abspos, sinks, tokens, heads, seq, pos0, window, float(scale), stream)
    if status:
        runtime.check(status)
