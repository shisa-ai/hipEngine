"""Native Muse fractional Q4 × dynamic per-token INT8 projection."""
import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register


@lru_cache(maxsize=1)
def _library():
    # The decode profile's -mcumode spills both matrix kernels on gfx1100.
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='muse_fractional_q4',
                     profile='prefill', output_name='muse_fractional_q4.so', load=True)


def workspace_bytes(rows, hidden):
    return rows * (hidden + 4 * (hidden // 256 + 1))


def prepare(x, scratch, rows, hidden, *, stream=0, runtime=None):
    """Quantize FP32 rows once for all projections of this activation."""
    if min(rows, hidden) <= 0 or hidden % 256:
        raise ValueError('expected positive sizes and hidden % 256 == 0')
    rt = runtime or get_hip_runtime()
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(_library(), 'muse_fractional_prepare', (p, p, i, i, p), i)
    rt.check(int(fn(x, scratch, rows, hidden, stream)))


def project(scratch, tiles, out, rows, hidden, outputs, *, exact=False, stream=0, runtime=None):
    """Read a prepared INT8 workspace and write FP32 rows."""
    if min(rows, hidden, outputs) <= 0 or hidden % 256 or outputs % 16:
        raise ValueError('expected positive sizes, hidden % 256 == outputs % 16 == 0')
    rt = runtime or get_hip_runtime()
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(_library(), 'muse_fractional_project', (p, p, p, i, i, i, i, p), i)
    rt.check(int(fn(scratch, tiles, out, rows, hidden, outputs, int(exact), stream)))


def draft_product(x, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """BF16 input and output for weight-only assistant projections."""
    if min(rows, hidden, outputs) <= 0 or hidden % 256 or outputs % 16:
        raise ValueError('invalid fractional Q4 assistant projection shape')
    rt = runtime or get_hip_runtime()
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(_library(), 'muse_fractional_draft', (p, p, p, i, i, i, p), i)
    rt.check(int(fn(x, tiles, out, rows, hidden, outputs, stream)))


def pack(codes, scale, offset, tiles, outputs, hidden, *, stream=0, runtime=None):
    if min(outputs, hidden) <= 0 or hidden % 256 or outputs % 16:
        raise ValueError('invalid fractional Q4 packing shape')
    rt = runtime or get_hip_runtime()
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(_library(), 'muse_fractional_pack', (p, p, p, p, i, i, p), i)
    rt.check(int(fn(codes, scale, offset, tiles, outputs, hidden, stream)))


def embedding(ids, tiles, out, rows, hidden, vocab, *, stream=0, runtime=None):
    """Gather int64 token IDs into BF16 without expanding the vocabulary table."""
    if min(rows, hidden, vocab) <= 0 or hidden % 256 or vocab % 16:
        raise ValueError('invalid fractional Q4 embedding shape')
    rt = runtime or get_hip_runtime()
    p, i = ctypes.c_void_p, ctypes.c_int
    fn = signed_kernel_fn(_library(), 'muse_fractional_lookup', (p, p, p, i, i, i, p), i)
    rt.check(int(fn(ids, tiles, out, rows, hidden, vocab, stream)))


for backend in ('hip_gfx1100', 'hip_gfx1151'):
    register(KernelKey(backend, 'pack', 'fractional_q4', 'tile16'), pack, replace=True)
    register(KernelKey(backend, 'quantize', 'fractional_q4', 'per_token_int8'), prepare, replace=True)
    register(KernelKey(backend, 'linear', 'fractional_q4', 'wmma_int8_f32'), project, replace=True)
    register(KernelKey(backend, 'linear', 'fractional_q4', 'wmma_bf16'), draft_product, replace=True)
    register(KernelKey(backend, 'embedding', 'fractional_q4', 'lookup_bf16_out'), embedding, replace=True)
