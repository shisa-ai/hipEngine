"""INT8 matrix projection for uniform 256-element GGUF Q4_K blocks."""
import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='gguf_q4_k_uniform',
                     profile='decode', output_name='gguf_q4_k_uniform.so', load=True)


def workspace_bytes(rows, hidden):
    if not 1 <= rows <= 65535 * 16 or hidden <= 0 or hidden % 256 or rows * hidden >= 2**31:
        raise ValueError('expected positive matrix sizes, 256-aligned hidden and signed 32-bit indices')
    return rows * (hidden + 8 * (hidden // 256))


def prepare(x, scratch, rows, hidden, *, stream=0, runtime=None):
    """Write signed codes, INT32 sums and FP32 scales into caller-owned scratch."""
    workspace_bytes(rows, hidden)
    fn = signed_kernel_fn(_library(), 'uniform_prepare', (_P, _P, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(x, scratch, rows, hidden, stream)))


def project(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Use prepared activations and try_pack_uniform_wmma tiles; write FP32 rows."""
    _project('uniform_project_f32', 544, scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def project_t16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Read standard row-major T16 tiles certified by is_uniform_t16 at upload."""
    _project('uniform_t16_project_f32', 592, scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def project_t16_bf16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Write rounded BF16 rows directly after the FP32 split reduction."""
    _project('uniform_t16_project_bf16', 592, scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def _project(symbol, words, scratch, tiles, out, rows, hidden, outputs, stream, runtime):
    workspace_bytes(rows, hidden)
    if (outputs <= 0 or outputs % 16 or rows * outputs >= 2**31
            or (outputs // 16) * (hidden // 256) * words >= 2**31):
        raise ValueError('expected 16-aligned outputs and signed 32-bit tile and result indices')
    fn = signed_kernel_fn(_library(), symbol, (_P, _P, _P, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(scratch, tiles, out, rows, hidden, outputs, stream)))


RESIDENT_VARIANT = 'uniform_int8_bf16'
register(KernelKey('hip_gfx1100', 'linear', 'gguf_q4_k_t16_v1', RESIDENT_VARIANT), project_t16_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear', 'gguf_q4_k_t16_v1', 'uniform_int8_f32'), project_t16, replace=True)
register(KernelKey('hip_gfx1100', 'quantize', 'gguf_q4_k_uniform', 'group_int8'), prepare, replace=True)
register(KernelKey('hip_gfx1100', 'linear', 'gguf_q4_k_uniform', 'wmma_int8_f32'), project, replace=True)
