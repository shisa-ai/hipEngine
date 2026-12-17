"""First-party gfx11 Loom variant of the native BF16 expansion operation."""
import ctypes as ct
from pathlib import Path

from hipengine.core.hip import HipRuntime
from hipengine.core.loom import LoomKernel
from hipengine.kernels.loom import LoomSpec


class _CastArgs(ct.Structure):
    _fields_ = [('count', ct.c_uint32), ('src', ct.c_void_p), ('dst', ct.c_void_p)]


BF16_TO_F32 = LoomSpec(Path(__file__).with_name('bf16_to_f32.loom'),
                       'hipengine_bf16_to_f32', _CastArgs, (256, 1, 1))


def loom_bf16_to_f32(x_ptr: int, out_ptr: int, count: int, *, stream: int = 0,
                     library: LoomKernel | None = None, runtime: HipRuntime | None = None) -> None:
    """Use the same pointer contract as cast.bf16_to_f32 with a prepared module."""
    if not x_ptr or not out_ptr or not 0 < count <= 2**31 - 1:
        raise ValueError('expected non-null buffers and a positive int32 element count')
    if library is None or (runtime is not None and library.runtime is not runtime):
        raise ValueError('prepare BF16_TO_F32 with the same HIP runtime before launch')
    BF16_TO_F32.launch(library, _CastArgs(count, x_ptr, out_ptr),
                       grid=((count + 255) // 256, 1, 1), stream=stream)
