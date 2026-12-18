"""Qwen4 chunked recurrence. Only the HIP runner owns persistent state."""
from contextlib import ExitStack
import ctypes as ct
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.core.memory import free, malloc
from hipengine.kernels import launch_census
from hipengine.kernels.backends import hip_target_arch_for_backend
from ..convert.cast import bf16_to_f32, bf16_to_fp16
from . import qwen4_exp_gdn as native

VARIANT = 'loom_gdn_card_bf16'
_CAPACITY = 4096
_CHUNK = 32


def supports(rows, k_heads, v_heads, dim):
    return 512 <= rows <= _CAPACITY and (k_heads, v_heads, dim) == (16, 32, 128)


class LoomGDN:
    """Runner-local temporary storage shared across sequential GDN layers."""

    def __init__(self, *, backend, runtime):
        self.runtime = runtime
        self.backend = backend
        source = (Path(__file__).parents[1] / 'quant/loom_src/gdn_card.loom').read_text()
        arch = hip_target_arch_for_backend(backend)
        config = {'flash_next.span_capacity': 1, 'flash_next.token_count': _CAPACITY}
        self.library = build_hip(sources=[Path(__file__).with_suffix('.hip')],
                                 family='loom_gdn', profile='decode')
        with ExitStack() as stack:
            def alloc(size):
                buf = malloc(size, runtime=runtime)
                stack.callback(free, buf, runtime=runtime)
                return buf.ptr

            def load(root):
                path = compile_loom(source, arch=arch, root=root, config=config)
                return stack.enter_context(LoomKernel(path, root, runtime=runtime))

            self.prep = load('gdn_prep_card')
            self.split = load('gdn_split_card')
            self.x = alloc(_CAPACITY * 8192 * 2)
            self.z = alloc(_CAPACITY * 4096 * 2)
            self.inverse = alloc(_CAPACITY * 32 * 4)
            self.state = alloc(32 * 128 * 128 * 4)
            # Per chunk and value head: 1088 FP32 words, plus one spare chunk.
            self.tiles = alloc((_CAPACITY // _CHUNK + 1) * 32 * 1088 * 4)
            self.output = alloc(_CAPACITY * 4096 * 2)
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()


class _Prep(ct.Structure):
    _fields_ = [('rows', ct.c_int32)] + [(name, ct.c_void_p) for name in
        ('x', 'inverse', 'alpha', 'beta', 'a', 'bias', 'state', 'tiles')]


class _Split(_Prep):
    _fields_ = [('gate', ct.c_void_p), ('norm', ct.c_void_p), ('output', ct.c_void_p)]


def prefill(conv, gate, alpha, beta, bias, a, norm, state, core, rows, k_heads, v_heads,
            k_dim, v_dim, *, workspace, runtime, stream=0, core_f16_ptr=0, library=None):
    w = workspace
    if not supports(rows, k_heads, v_heads, k_dim) or v_dim != k_dim or runtime is not w.runtime:
        raise ValueError('incompatible Loom GDN shape or runtime')
    if not all((conv, gate, alpha, beta, bias, a, norm, state, core)):
        raise ValueError('missing Loom GDN operand')
    count = rows // _CHUNK * _CHUNK
    pack = signed_kernel_fn(w.library, 'hipengine_pack_gdn_card',
                            (ct.c_void_p,) * 5 + (ct.c_int, ct.c_void_p), ct.c_int)
    runtime.check(pack(conv, gate, w.x, w.z, w.inverse, count, stream))
    opts = dict(stream=stream, runtime=runtime)
    native.qwen4_exp_gdn_state_strict_to_transposed_f32(state, w.state, 32, 128, 128, **opts)
    args = (count, w.x, w.inverse, alpha, beta, a, bias, w.state, w.tiles)
    launch_census.record_launch('bf16', w.prep.root, count, 8192, 4096)
    w.prep.launch(_Prep(*args), grid=(32, 64, 1), block=(256, 1, 1), stream=stream)
    launch_census.record_launch('bf16', w.split.root, count, 8192, 4096)
    w.split.launch(_Split(*args, w.z, norm, w.output), grid=(32, 1, 1),
                   block=(256, 1, 1), stream=stream)
    native.qwen4_exp_gdn_state_transposed_to_strict_f32(w.state, state, 32, 128, 128, **opts)
    bf16_to_f32(w.output, core, count * 4096, **opts)
    if core_f16_ptr:
        bf16_to_fp16(w.output, core_f16_ptr, count * 4096, **opts)
    if count < rows:
        # Advance the same matrix over the tail; never pad with synthetic tokens.
        native.qwen4_exp_gdn_prefill_rowsplit_f32(
            conv + count * 8192 * 4, gate + count * 4096 * 4,
            alpha + count * 32 * 4, beta + count * 32 * 4, bias, a, norm, state,
            core + count * 4096 * 4, rows - count, k_heads, v_heads, k_dim, v_dim,
            core_f16_ptr=core_f16_ptr + count * 4096 * 2 if core_f16_ptr else 0,
            library=library, **opts)
