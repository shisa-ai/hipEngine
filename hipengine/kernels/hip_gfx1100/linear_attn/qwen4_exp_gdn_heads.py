"""The GDN recurrence of a prompt with its norms, gates and output stage in one launch. See the ``.hip`` file.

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

GDN_HEADS_VARIANT = "one_launch_per_head"
_P, _I = ctypes.c_void_p, ctypes.c_int


@lru_cache(maxsize=1)
def _library():
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="qwen4_exp_gdn_heads", load=True)


def qwen4_exp_gdn_heads_prefill(
    conv_ptr: int, output_gate_ptr: int, alpha_ptr: int, beta_logits_ptr: int, dt_bias_ptr: int, a_ptr: int,
    norm_weight_ptr: int, recurrent_state_ptr: int, core_ptr: int, tokens: int, num_k_heads: int, num_v_heads: int,
    head_k_dim: int, head_v_dim: int, *, core_f16_ptr: int = 0, f16_stride: int = 0, stream: int = 0, library=None, runtime=None,
) -> None:
    """Advance ``recurrent_state`` over ``tokens`` rows of a sigmoid-gated GDN and write the gated output.

    The operands of ``qwen4_exp_gdn_prefill_rowsplit_f32``, except that either output may be 0: FP32 rows to ``core``,
    FP16 ones to ``core_f16``, ``f16_stride`` values apart (by default as many as they have).
    """

    if min(tokens, num_k_heads, num_v_heads) < 1 or (head_k_dim, head_v_dim) != (128, 128):
        raise ValueError("the recurrence takes at least one token and heads of 128 x 128")
    fn = signed_kernel_fn(library or _library(), "hipengine_qwen4_exp_gdn_heads_prefill", (_P,) * 10 + (_I,) * 4 + (_P,), _I)
    (runtime or get_hip_runtime()).check(int(fn(
        conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr, a_ptr, norm_weight_ptr,
        recurrent_state_ptr, core_ptr, core_f16_ptr, tokens, num_k_heads, num_v_heads,
        f16_stride or num_v_heads * head_v_dim, stream)))


qwen4_exp_gdn_heads_prefill.publishes_f16_image = True
qwen4_exp_gdn_heads_prefill.pads_f16_rows = True
qwen4_exp_gdn_heads_prefill.supports_any_rows = True


def register_qwen4_exp_gdn_heads(*, replace: bool = True) -> None:
    register(KernelKey("hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state", GDN_HEADS_VARIANT),
             qwen4_exp_gdn_heads_prefill, replace=replace)


register_qwen4_exp_gdn_heads()
