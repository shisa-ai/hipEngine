"""Raw Q8_0 projections for small draft blocks, independent of target layout."""
import ctypes as ct
from pathlib import Path
import shutil

from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.kernels import launch_census
from hipengine.kernels.backends import HIP_TARGET_ARCH_BACKEND, selected_device_arches
from hipengine.kernels.registry import KernelKey, is_registered, register, resolve

ROOT = 'dflash_linear_q8_wmma_le8'


class _Args(ct.Structure):
    _fields_ = [('capacity', ct.c_int32), ('k', ct.c_int32), ('n', ct.c_int32),
                ('epoch', ct.c_void_p), ('x', ct.c_void_p), ('w', ct.c_void_p), ('y', ct.c_void_p)]


def supports(rows, k, n):
    return (1 <= rows <= 8 and 128 <= k <= 16384 and k % 128 == 0
            and 8 <= n <= 262144 and n % 8 == 0)


def _launch(x, weight, output, rows, k, n, *, library, epoch, stream=0):
    if not supports(rows, k, n) or not all((x, weight, output, epoch)):
        raise ValueError('invalid raw Q8 draft geometry or pointer')
    launch_census.record_launch('gguf_q8_0', ROOT, rows, k, n)
    library.launch(_Args(rows, k, n, epoch, x, weight, output), grid=(n // 8, 1, 1),
                   block=(64, 1, 1), stream=stream)


register(KernelKey('hip_gfx1100', 'linear', 'gguf_q8_0', ROOT), _launch)


def prepare(runtime):
    if not shutil.which('loom-compile'):
        return None
    arches = selected_device_arches(current_device=runtime.current_device())
    if len(arches) != 1:
        return None
    backend = HIP_TARGET_ARCH_BACKEND.get(arches[0])
    if not backend or not is_registered(KernelKey(backend, 'linear', 'gguf_q8_0', ROOT)):
        return None
    op = resolve(backend=backend, layer='linear', quant='gguf_q8_0', variant=ROOT)
    source = Path(__file__).with_name('loom_src').joinpath('dflash_linear.loom').read_text()
    path = compile_loom(source, arch=arches[0], root=ROOT)
    return op, LoomKernel(path, ROOT, runtime=runtime)
