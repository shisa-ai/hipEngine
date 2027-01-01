"""The rows that the MTP layer's first product reads, in one launch. See ``qwen4_exp_mtp_inputs.hip``."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

MTP_INPUTS_VARIANT = "one_launch_bf16"
STREAMS = 4
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="qwen4_exp_mtp_inputs", load=True)


def supports(hidden: int, streams: int) -> bool:
    return streams == STREAMS and 0 < hidden <= 2560 and hidden % 256 == 0


def qwen4_exp_mtp_inputs(
    embedding_ptr: int, state_ptr: int, embedding_gamma_ptr: int, state_gamma_ptr: int, out_ptr: int, *, hidden: int,
    eps: float, rows: int = 1, places_ptr: int = 0, stream: int = 0, library=None, runtime=None,
) -> None:
    """``out[rows][4][2 * hidden]`` in BF16: the normed embedding, then that stream of the normed ``state[row][4][hidden]``.

    ``x * gamma / sqrt(mean(x ** 2) + eps)``, with one mean for the embedding and one for the whole state.
    With ``places``, int64, the state of row ``r`` is that of ``places[r]``.
    """

    if not supports(hidden, STREAMS) or rows < 1:
        raise ValueError("the streams have a multiple of 256 values, at most 2,560, and there is at least one row")
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_mtp_inputs", (_P,) * 6 + (_I, _I, ctypes.c_float, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        embedding_ptr, state_ptr, embedding_gamma_ptr, state_gamma_ptr, places_ptr or None, out_ptr, rows, hidden, eps, stream)))


def register_qwen4_exp_mtp_inputs(*, replace: bool = True) -> None:
    for backend in ("hip_gfx1100", "hip_gfx1151"):
        register(KernelKey(backend, "mtp_inputs", "bf16", MTP_INPUTS_VARIANT), qwen4_exp_mtp_inputs, replace=replace)


register_qwen4_exp_mtp_inputs()
