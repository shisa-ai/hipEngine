"""LoRA deltas for the draft rows of a packed SoloSpec block."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

MAX_DRAFT_ROWS = 16
_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='solospec', profile='decode',
                     output_name='solospec.so', load=True)


def lora_down(work, a, h, *, block_rows, first, rows, hidden, rank, stream=0, runtime=None):
    """Write ``h[rows, rank]`` FP32 from the prepared INT8 workspace of a ``block_rows`` block."""
    fn = signed_kernel_fn(_library(), 'hipengine_solospec_down', (_P, _P, _P, _I, _I, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(work, a, h, block_rows, first, rows, hidden, rank, stream)))


def lora_up(h, segments, *, first, rows, rank, scale, stream=0, runtime=None):
    """Add ``scale * h @ B`` to BF16 rows ``first:first+rows`` of each ``(b, y, outputs)`` segment.

    One segment or three. Segment ``i`` reads ranks ``i*rank:(i+1)*rank`` of ``h``.
    """
    b, y, outputs = zip(*segments)
    n = len(segments)
    fn = signed_kernel_fn(_library(), 'hipengine_solospec_up', (_P, _P, _P, _P, _I, _I, _I, _I, _F, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        h, (_P * n)(*b), (_P * n)(*y), (_I * n)(*outputs), n, first, rows, rank, scale, stream)))


def drop_logit(logits, vocab, token, *, first, rows, stream=0, runtime=None):
    """Set one token's BF16 logit to -inf on some rows."""
    fn = signed_kernel_fn(_library(), 'hipengine_solospec_drop_logit', (_P, ctypes.c_int64, _I, _I, _I, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(logits, vocab, first, rows, token, stream)))


def register_solospec_kernels() -> None:
    for backend in ('hip_gfx1100', 'hip_gfx1151'):
        register(KernelKey(backend, 'solospec_lora_down', 'group_int8', 'fp16_factors'), lora_down, replace=True)
        register(KernelKey(backend, 'solospec_lora_up', 'bf16', 'fp16_factors'), lora_up, replace=True)
        register(KernelKey(backend, 'solospec_drop_logit', 'bf16'), drop_logit, replace=True)


register_solospec_kernels()
