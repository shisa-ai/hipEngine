"""INT8 matrix projection for uniform 256-element GGUF Q4_K blocks."""
import ctypes
import hashlib
from functools import lru_cache, partial
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register
from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA, wmma_strip_bytes

_P, _I = ctypes.c_void_p, ctypes.c_int


def uniform_group_flags():
    # The build cache keys translation units but not their local includes.
    tag = hashlib.sha256(Path(__file__).with_suffix('.h').read_bytes()).hexdigest()
    return (f'-DHIPENGINE_UNIFORM_GROUP_TAG=0x{tag[:16]}ULL',)


@lru_cache(maxsize=1)
def _library():
    # The prefill profile lets INT8 workgroups span both compute units.
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='gguf_q4_k_uniform',
                     profile='prefill', output_name='gguf_q4_k_uniform.so', load=True,
                     extra_flags=uniform_group_flags())


@lru_cache(maxsize=1)
def _dense_library():
    # Short FP16 slabs run faster within one compute unit (-mcumode).
    return build_hip(sources=[Path(__file__).with_name('gguf_q4_k_uniform_dense.hip')],
                     family='gguf_q4_k_uniform_dense', profile='decode',
                     output_name='gguf_q4_k_uniform_dense.so', load=True, extra_flags=uniform_group_flags())


def workspace_bytes(rows, hidden):
    if not 1 <= rows <= 65535 * 16 or hidden <= 0 or hidden % 256 or rows * hidden >= 2**31:
        raise ValueError('expected positive matrix sizes, 256-aligned hidden and signed 32-bit indices')
    return rows * (hidden + 8 * (hidden // 256))


def prepare(x, scratch, rows, hidden, *, stream=0, runtime=None):
    """Write signed codes, INT32 sums and FP32 scales into caller-owned scratch."""
    workspace_bytes(rows, hidden)
    fn = signed_kernel_fn(_library(), 'uniform_prepare', (_P, _P, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(x, scratch, rows, hidden, stream)))


def prepare_silu(gate, up, scratch, rows, hidden, *, stream=0, runtime=None):
    """Quantize rounded BF16 SwiGLU products without materializing the matrix."""
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import _library as glue

    workspace_bytes(rows, hidden)
    fn = signed_kernel_fn(glue(), 'glimmer_silu_int8', (_P, _P, _P, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(gate, up, scratch, rows, hidden, stream)))


def prepare_norm(branch, residual, post, pre, out, scratch, rows, hidden, post_eps, pre_eps,
                 *, stream=0, runtime=None):
    """Preserve the residual; prepare the following normalized projection input."""
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import _library as glue

    workspace_bytes(rows, hidden)
    if hidden > 8192 or out in (branch, residual, scratch) or scratch in (branch, residual):
        raise ValueError('expected disjoint outputs and at most 8192 columns')
    fn = signed_kernel_fn(glue(), 'glimmer_norm_int8',
                          (_P, _P, _P, _P, _P, _P, _I, _I, ctypes.c_float, ctypes.c_float, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(branch, residual, post, pre, out, scratch,
                                               rows, hidden, post_eps, pre_eps, stream)))


def project(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Use prepared activations and try_pack_uniform_wmma tiles; write FP32 rows."""
    _project(_library, 'uniform_project_f32', scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def project_t16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Read standard row-major T16 tiles certified by is_uniform_t16 at upload."""
    _project(_library, 'uniform_t16_project_f32', scratch, tiles, out, rows, hidden, outputs, stream, runtime,
             t16=True)


def project_t16_bf16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Write rounded BF16 rows directly after the FP32 split reduction."""
    _project(_library, 'uniform_t16_project_bf16', scratch, tiles, out, rows, hidden, outputs, stream, runtime,
             t16=True)


def project_bf16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Read matrix-ready tiles directly with the same split and rounding as T16."""
    _project(_library, 'uniform_project_bf16', scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def project_attention_bf16(scratch, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Stream packed weights for full attention outputs, not other users of the same shape."""
    _project(_library, 'uniform_attention_output_bf16', scratch, tiles, out, rows, hidden, outputs, stream, runtime)


def project_swiglu_bf16(scratch, gate, up, out, rows, hidden, outputs, *, stream=0, runtime=None):
    """Project two wide matrices and write only their rounded SwiGLU product."""
    _validate_projection(rows, hidden, outputs)
    if rows != 16 or outputs <= 1024 or out in (scratch, gate, up):
        raise ValueError('expected 16 rows, wide projections and a separate product buffer')
    fn = signed_kernel_fn(_library(), 'uniform_swiglu_bf16', (_P, _P, _P, _P, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(scratch, gate, up, out, hidden, outputs, stream)))


def project_narrow_batch_bf16(scratch, segments, rows, hidden, outputs, *, stream=0, runtime=None):
    """Project equal-width compact matrices with the single reader's sixteen partials."""
    _validate_projection(rows, hidden, outputs)
    count = len(segments)
    if rows > 16 or outputs > 1024 or not 2 <= count <= 16:
        raise ValueError('expected up to 16 rows and two to sixteen narrow projections')
    weights, dests = zip(*segments)
    if len(set(dests)) != count or not set(dests).isdisjoint((scratch, *weights)):
        raise ValueError('expected separate output planes')
    fn = signed_kernel_fn(_library(), 'uniform_narrow_batch_bf16', (_P, _P, _P, _I, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(scratch, (_P * count)(*weights), (_P * count)(*dests),
                                               count, rows, hidden, outputs, stream)))


def project_group_bf16(scratch, segments, rows, hidden, *, stream=0, runtime=None):
    """Project two to four compact matrices sharing a prepared 16-row input."""
    count = len(segments)
    if rows != 16 or not 2 <= count <= 4:
        raise ValueError('expected 16 rows and two to four projections')
    for _, _, n in segments:
        _validate_projection(rows, hidden, n)
    tiles, outs, widths = zip(*segments)
    if min(widths) <= 1024 and any(n > 1024 and n % 32 for n in widths):
        # A mixed group pairs wide tiles. Never pad past the final column.
        for w, y, n in segments:
            project_bf16(scratch, w, y, rows, hidden, n, stream=stream, runtime=runtime)
        return
    fn = signed_kernel_fn(_library(), 'uniform_group_bf16', (_P, _P, _P, _P, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(scratch, (_P * count)(*tiles), (_P * count)(*outs),
                                               (_I * count)(*widths), count, hidden, stream)))


def exact(x, tiles, out, rows, hidden, outputs, *, stream=0, runtime=None, library=None):
    if not 1 <= rows <= 8:
        raise ValueError('expected one to eight exact projection rows')
    _project(_dense_library, 'uniform_matrix_exact', x, tiles, out, rows, hidden, outputs,
             stream, runtime, library)


def prefill(x, tiles, out, rows, hidden, outputs, *, half_input=False, stream=0, runtime=None, library=None):
    _validate_projection(rows, hidden, outputs)
    fn = signed_kernel_fn(library or _dense_library(), 'uniform_matrix_prefill',
                          (_P, _P, _P, _I, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(x, tiles, out, rows, hidden, outputs, int(half_input), stream)))


def _validate_projection(rows, hidden, outputs, *, t16=False):
    workspace_bytes(rows, hidden)
    groups = hidden // 256
    strip_words = 592 * groups if t16 else wmma_strip_bytes(groups) // 4
    if (outputs <= 0 or outputs % 16 or rows * outputs >= 2**31
            or (outputs // 16) * strip_words >= 2**31):
        raise ValueError('expected 16-aligned outputs and signed 32-bit tile and result indices')


def _project(load, symbol, x, tiles, out, rows, hidden, outputs, stream, runtime, library=None, *, t16=False):
    _validate_projection(rows, hidden, outputs, t16=t16)
    fn = signed_kernel_fn(library or load(), symbol, (_P, _P, _P, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(x, tiles, out, rows, hidden, outputs, stream)))


RESIDENT_VARIANT = 'uniform_int8_bf16'
for variant, kernel in (
    (RESIDENT_VARIANT, project_bf16),
    ('wmma_int8_f32', project),
    ('dense_single_local32_bf16_bf16_out', exact),
    ('dense_rowtile_gemv_bf16_bf16_out', exact),
    ('t16_wmma_prefill_bf16_bf16_out', prefill),
    ('t16_wmma_prefill_fp16_in_bf16_out', partial(prefill, half_input=True)),
):
    register(KernelKey('hip_gfx1100', 'linear', UNIFORM_WMMA, variant), kernel, replace=True)
register(KernelKey('hip_gfx1100', 'linear_group', UNIFORM_WMMA, RESIDENT_VARIANT), project_group_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear_attention_output', UNIFORM_WMMA, RESIDENT_VARIANT),
         project_attention_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear_narrow_batch', UNIFORM_WMMA, RESIDENT_VARIANT),
         project_narrow_batch_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear_swiglu', UNIFORM_WMMA, RESIDENT_VARIANT), project_swiglu_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear', 'gguf_q4_k_t16_v1', RESIDENT_VARIANT), project_t16_bf16, replace=True)
register(KernelKey('hip_gfx1100', 'linear', 'gguf_q4_k_t16_v1', 'uniform_int8_f32'), project_t16, replace=True)
register(KernelKey('hip_gfx1100', 'quantize', UNIFORM_WMMA, 'group_int8'), prepare, replace=True)
register(KernelKey('hip_gfx1100', 'quantize', UNIFORM_WMMA, 'silu_group_int8'), prepare_silu, replace=True)
register(KernelKey('hip_gfx1100', 'quantize', UNIFORM_WMMA, 'norm_group_int8'), prepare_norm, replace=True)
