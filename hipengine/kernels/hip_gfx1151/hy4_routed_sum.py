"""Ordered FP32 reduction of Hy4 expert outputs on gfx1151."""
import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime


_ARGTYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int64,) * 3 + (ctypes.c_void_p,)


def build_hy4_routed_sum():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_routed_sum',
                     target_arch='gfx1151', extra_flags=('-ffp-contract=off',))


def hy4_routed_sum(values, weights, output, rows, routes, width, *, stream=0, library=None, runtime=None):
    """Reduce [rows, routes, width] with [rows, routes] weights into [rows, width]."""
    library = library or build_hy4_routed_sum()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, 'hipengine_hy4_routed_sum_f32', _ARGTYPES, ctypes.c_int)
    status = fn(values, weights, output, rows, routes, width, stream)
    if status:
        runtime.check(status)
