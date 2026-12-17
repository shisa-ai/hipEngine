"""Raw Q8_0 prefill with the bundled gfx11 Loom matrix tile and HIP casts."""
from contextlib import ExitStack
import ctypes as ct
from pathlib import Path

from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.core.memory import copy_host_to_device, free, malloc
from hipengine.kernels import launch_census
from hipengine.kernels.backends import hip_target_arch_for_backend
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, build_cast, f32_to_bf16
from hipengine.kernels.registry import KernelKey, register

VARIANT = 'loom_q8_128x256_f32_f32_out'
SHAPES = ((2048, 8192), (2048, 4096), (4096, 2048))
_CAPACITY = 4096


def prefer_loom_q8(rows: int, k: int, n: int) -> bool:
    """The native long-K tile wins at 1K; packed HIP wins from 2K."""
    return (k, n) in SHAPES and 128 <= rows < (1024 if k == 4096 else 2048)


class _Args(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('span', 'x', 'weight', 'output')]


def _source(k: int, n: int) -> str:
    directory = Path(__file__).with_name('loom_src')
    store = (directory / 'matrix_publication.loom').read_text()
    tile = (directory / 'q8_matrix_pfmoe.loom').read_text()
    body = '\n'.join(line for line in tile.splitlines()
                     if not line.startswith('template.decl @tensor.matrix.store_bf16_wave32'))
    return store + '\n' + body + f'''
amdgpu.target<gfx11-generic> @wave {{subgroup_size = 32}}
kernel.def target(@wave) @hipengine_q8(%groups: index) {{
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%span: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %split = scalar.constant false : i1
  %m = index.constant {_CAPACITY} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  template.apply<@pfmoe.q8_f16.tile_128x256>(%split, %m, %k, %n, %span, %input, %weight, %output) : (i1, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
'''


class LoomQ8:
    """One owner's staging area. Serialize uses on its prefill stream."""

    def __init__(self, *, backend: str, runtime):
        self.runtime = runtime
        self.backend = backend
        self.cast = build_cast(load=True)
        self.kernels = {}
        arch = hip_target_arch_for_backend(backend)
        with ExitStack() as stack:
            def alloc(size):
                buf = malloc(size, runtime=runtime)
                stack.callback(free, buf, runtime=runtime)
                return buf

            for k, n in SHAPES:
                path = compile_loom(_source(k, n), arch=arch, root='hipengine_q8')
                self.kernels[k, n] = stack.enter_context(LoomKernel(path, 'hipengine_q8', runtime=runtime))
            self.x = alloc(_CAPACITY * max(k for k, _ in SHAPES) * 2)
            self.y = alloc(_CAPACITY * max(n for _, n in SHAPES) * 2)
            spans = (ct.c_int32 * (3 * _CAPACITY))(*(
                v for i in range(1, _CAPACITY + 1) for v in (i, 1, i)))
            self.spans = alloc(ct.sizeof(spans))
            copy_host_to_device(self.spans, ct.addressof(spans), ct.sizeof(spans), runtime=runtime)
            self.resources = stack.pop_all()

    def close(self):
        self.kernels.clear()
        self.resources.close()


def loom_q8(x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features, *,
            library: LoomQ8, stream=0, runtime=None):
    k, n = in_features, out_features
    if runtime is not None and runtime is not library.runtime:
        raise ValueError('Loom Q8 runtime mismatch')
    if not (x_ptr and qweight_ptr and out_ptr and 1 <= rows <= _CAPACITY
            and (k, n) in library.kernels):
        raise ValueError('invalid Loom Q8 buffers, dimensions or closed workspace')
    launch_census.record_launch('gguf_q8_0', VARIANT, rows, k, n)
    f32_to_bf16(x_ptr, library.x.ptr, rows * k, stream=stream,
                runtime=library.runtime, library=library.cast)
    args = _Args(library.spans.ptr + (rows - 1) * 12, library.x.ptr, qweight_ptr, library.y.ptr)
    library.kernels[k, n].launch(args, grid=(((rows + 127) // 128) * (n // 256), 1, 1),
                                block=(256, 1, 1), stream=stream)
    bf16_to_f32(library.y.ptr, out_ptr, rows * n, stream=stream,
                runtime=library.runtime, library=library.cast)


register(KernelKey('hip_gfx1100', 'linear', 'gguf_q8_0', VARIANT), loom_q8)
