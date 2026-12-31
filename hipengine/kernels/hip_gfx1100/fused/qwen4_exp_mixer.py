"""The residual mixer of one to eight rows in one launch. See ``qwen4_exp_mixer.hip``.

Registered for gfx1151, where it was measured. Every argument is a raw device pointer.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

MIXER_VARIANT = "one_launch_f16"
MOST_ROWS = 8
SHAPES = ((2048, 256), (2560, 320))  # Of the hidden rows and the low rank, with four streams.
# Of the counters and what passes between the phases: eight words, then for 8 rows the low rank rows,
# the partial inject logits and the half-precision rows of four streams.
STATE_BYTES = 32 + 8 * 320 * 4 + 8 * 4 * 80 * 4 + 8 * 4 * 2560 * 2
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    library = build_hip(sources=[Path(__file__).with_suffix(".hip")], family="qwen4_exp_mixer", load=True)
    library.hipengine_qwen4_exp_mixer_state_bytes.restype = ctypes.c_int64
    if library.hipengine_qwen4_exp_mixer_state_bytes() != STATE_BYTES:
        raise RuntimeError("the state of the mixer has another size than STATE_BYTES")
    return library


def supports(rows: int, streams: int, hidden: int, rank: int) -> bool:
    return 1 <= rows <= MOST_ROWS and streams == 4 and (hidden, rank) in SHAPES


def qwen4_exp_mixer(
    source_ptr: int, block_ptr: int, logits_ptr: int, residual_ptr: int, norm_ptr: int, down_ptr: int,
    up_ptr: int, inject_ptr: int, normalized_ptr: int, mixed_ptr: int, mixed_half_ptr: int,
    inject_out_ptr: int, state_ptr: int, *, rows: int, hidden: int, rank: int, eps: float,
    block_bf16: bool = False, stream: int = 0, library=None, runtime=None,
) -> None:
    """Write ``block`` to the residual ``source``, if there is one, and mix the four streams of each row.

    ``state`` has ``STATE_BYTES``, all zero before its first launch. Launches with the same state have to
    follow each other. ``mixed_half`` may be null, and ``inject``: then the inject logits are zero.
    """

    if not supports(rows, 4, hidden, rank):
        raise ValueError(f"no mixer for {rows} rows of {hidden} with rank {rank}")
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_mixer",
                          (_P,) * 13 + (ctypes.c_float,) + (_I,) * 4 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        source_ptr, block_ptr, logits_ptr, residual_ptr, norm_ptr, down_ptr, up_ptr, inject_ptr, normalized_ptr,
        mixed_ptr, mixed_half_ptr, inject_out_ptr, state_ptr, eps, rows, hidden, rank, int(block_bf16), stream)))


def register_qwen4_exp_mixer(*, replace: bool = True) -> None:
    register(KernelKey("hip_gfx1151", "gr_mixer", "gguf_q8_0", MIXER_VARIANT), qwen4_exp_mixer, replace=replace)


register_qwen4_exp_mixer()
