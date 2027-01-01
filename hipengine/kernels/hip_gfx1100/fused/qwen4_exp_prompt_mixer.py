"""The residual mixer of prompts in three launches. See ``qwen4_exp_prompt_mixer.hip``.

Registered for gfx1151, where it was measured. Every argument is a raw device pointer.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels import launch_census
from hipengine.kernels.registry import KernelKey, register

SETTLE_VARIANT = "prompt_settle_codes"
COMBINE_VARIANT, DOWN_VARIANT, UP_MEAN_VARIANT = "prompt_combine_codes", "prompt_down_codes", "prompt_up_mean_f16"
LEAST_ROWS = 40
NORM_PAD = 128  # Halves between the norm rows, beyond their width.
_P, _I = ctypes.c_void_p, ctypes.c_int


class ExpertSum(NamedTuple):
    """An expert layer's output before it is summed: BF16 rows, ``used`` per token and ``stride`` values apart."""

    rows_ptr: int
    weights_ptr: int  # FP32 [tokens][used]
    shared_ptr: int  # FP32 [tokens][hidden], which takes sigmoid(gate).
    gate_ptr: int  # FP32 [tokens]
    used: int
    stride: int


EXPERTS_USED = 8  # What the kernel sums.


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="qwen4_exp_prompt_mixer", load=True)


def supports(rows: int, streams: int, hidden: int, rank: int) -> bool:
    return (rows >= LEAST_ROWS and streams == 4 and 512 <= hidden <= 2560 and hidden % 256 == 0
            and 0 < rank and rank % 64 == 0)


def norm_nbytes(rows: int, hidden: int) -> int:
    """Of the norm rows that ``prompt_combine`` writes."""

    return rows * (4 * hidden + NORM_PAD) * 2


def codes_nbytes(rows: int, hidden: int) -> int:
    """Of the norm as signed bytes: tiles of 16 rows and 32 columns, each with 16 scales."""

    return (rows + 15) // 16 * (hidden // 8) * 576


def qwen4_exp_prompt_combine(
    source_ptr: int, block_ptr: int, logits_ptr: int, residual_ptr: int, gamma_ptr: int, inject_ptr: int,
    norm_ptr: int, codes_ptr: int, inject_out_ptr: int, *, rows: int, hidden: int, eps: float,
    block_bf16: bool = False, stream: int = 0, library=None, runtime=None,
) -> None:
    """Write ``block`` to the four streams of ``source``, each times ``2 sigmoid(logits / 4)``, and norm the result.

    Without a ``block`` the norm is that of ``source``. Without ``residual`` the result of the write is not stored, only
    its norm. ``inject`` may be null, and then there are no new logits.
    """

    kind = 0 if not block_ptr else 2 if block_bf16 else 1
    launch_census.record_launch("gguf_q8_0", COMBINE_VARIANT, rows, hidden, 4 * hidden)
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_prompt_combine",
                          (_P,) * 9 + (_I,) * 4 + (ctypes.c_float, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        source_ptr, block_ptr, logits_ptr, residual_ptr, gamma_ptr, inject_ptr, norm_ptr, codes_ptr, inject_out_ptr,
        rows, hidden, NORM_PAD, kind, eps, stream)))


def qwen4_exp_prompt_settle(
    source_ptr: int, logits_ptr: int, residual_ptr: int, gamma_ptr: int = 0, inject_ptr: int = 0, norm_ptr: int = 0,
    codes_ptr: int = 0, inject_out_ptr: int = 0, *, rows: int, hidden: int, eps: float = 1e-6,
    block_ptr: int = 0, experts: ExpertSum | None = None, prior_ptr: int = 0, prior_logits_ptr: int = 0,
    stream: int = 0, library=None, runtime=None,
) -> None:
    """Write the block that ends a layer, after one that an earlier mixer held, and norm the result if ``norm`` is given.

    ``residual = source + 2 sigmoid(prior_logits / 4) * prior + 2 sigmoid(logits / 4) * block``: ``prior`` is FP32 and
    may be absent, and the block is either BF16 rows or the sum that ``experts`` describes.
    """

    if (block_ptr == 0) == (experts is None):
        raise ValueError("a layer ends with one block: rows, or a sum of experts")
    launch_census.record_launch("gguf_q8_0", SETTLE_VARIANT, rows, hidden, 4 * hidden)
    summed = experts or ExpertSum(0, 0, 0, 0, 0, 0)
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_prompt_settle",
                          (_P,) * 15 + (_I,) * 5 + (ctypes.c_float, _P), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        source_ptr, prior_ptr, prior_logits_ptr, block_ptr, summed.rows_ptr, summed.weights_ptr, summed.shared_ptr,
        summed.gate_ptr, logits_ptr, residual_ptr, gamma_ptr, inject_ptr, norm_ptr, codes_ptr, inject_out_ptr, rows,
        hidden, summed.used, summed.stride, NORM_PAD, eps, stream)))


def qwen4_exp_prompt_mixer_down(
    codes_ptr: int, weight_ptr: int, low_ptr: int, *, rows: int, width: int, rank: int, stream: int = 0, library=None,
    runtime=None,
) -> None:
    """``low[rows, rank] = SiLU(norm @ weight.T / 4)`` in FP16, from the norm's codes and a raw Q8_0 weight."""

    launch_census.record_launch("gguf_q8_0", DOWN_VARIANT, rows, width, rank)
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_prompt_mixer_down", (_P,) * 3 + (_I,) * 3 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(codes_ptr, weight_ptr, low_ptr, rows, width, rank, stream)))


def qwen4_exp_prompt_mixer_up_mean(
    low_ptr: int, weight_ptr: int, norm_ptr: int, mixed_ptr: int, mixed_half_ptr: int, *, rows: int, rank: int,
    hidden: int, half_stride: int = 0, stream: int = 0, library=None, runtime=None,
) -> None:
    """The mean over the streams of ``norm * sigmoid(low @ weight.T)``, in FP32, in FP16, or in both."""

    launch_census.record_launch("gguf_q8_0", UP_MEAN_VARIANT, rows, rank, 4 * hidden)
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_prompt_mixer_up_mean",
                          (_P,) * 5 + (_I,) * 5 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        low_ptr, weight_ptr, norm_ptr, mixed_ptr, mixed_half_ptr, rows, rank, hidden, NORM_PAD, half_stride or hidden,
        stream)))


def register_qwen4_exp_prompt_mixer(*, replace: bool = True) -> None:
    for layer, variant, function in (
            ("gr_write+gr_grouped_rmsnorm", COMBINE_VARIANT, qwen4_exp_prompt_combine),
            ("gr_write+gr_grouped_rmsnorm", SETTLE_VARIANT, qwen4_exp_prompt_settle),
            ("gr_down", DOWN_VARIANT, qwen4_exp_prompt_mixer_down),
            ("linear+gr_gated_mean", UP_MEAN_VARIANT, qwen4_exp_prompt_mixer_up_mean)):
        register(KernelKey("hip_gfx1151", layer, "gguf_q8_0", variant), function, replace=replace)


register_qwen4_exp_prompt_mixer()
