"""Muse Glimmer flash-decoding attention (key-split, GQA-packed, BF16 KV).

Registered decode-attention owner for the Glimmer geometry (32:2, head_dim
128). The gemma4 strict decode kernel remains the registered fallback; this
variant is a different association (online softmax) gated by the CPU-reference
outer floor. See the .hip header for the layout and the campaign record for
the measured prize (llama.cpp flash decode 0.45 ms/step vs strict ~20-134).
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

DRAFT_ROPE_VARIANT = 'muse_glimmer_draft_kv'
_SOURCE = Path(__file__).with_suffix('.hip')
_P, _I64, _F = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float


def build_muse_glimmer_decode_attention(*, load=True, require_cached=False, compiler_version=None):
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import uniform_group_flags

    return build_hip(sources=[_SOURCE], family='muse_glimmer_decode_attention',
                     profile='decode', output_name='muse_glimmer_decode_attention.so',
                     extra_flags=uniform_group_flags(), load=load, require_cached=require_cached,
                     compiler_version=compiler_version)


def plan_muse_glimmer_decode_attention_build(**kwargs):
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import uniform_group_flags

    return plan_hip_build(sources=[_SOURCE], family='muse_glimmer_decode_attention',
                          profile='decode', output_name='muse_glimmer_decode_attention.so',
                          extra_flags=uniform_group_flags(), **kwargs)


@lru_cache(maxsize=1)
def _library():
    return build_muse_glimmer_decode_attention()


def muse_glimmer_decode_attention_shared(
    q_ptr: int, k_ptr: int, v_ptr: int, out_ptr: int, partials_ptr: int,
    *, n_q_heads: int, n_kv_heads: int, key_begin: int, key_end: int,
    split_keys: int, n_blocks: int, scale: float, tokens: int = 1, window: int = 0,
    key_end_dev: int = 0, gate_ptr: int = 0, paths_ptr: int = 0, stream: int = 0, prepared_ptr: int = 0,
    library: ctypes.CDLL | None = None, runtime=None,
) -> None:
    """Shared-row WMMA attention for decode (``tokens == 1``) and block verify.

    Rows occupy the last ``tokens`` positions ending at ``key_end`` and attend
    causally (``window > 0`` adds the sliding window). Keys are cut into
    absolute splits of ``split_keys`` (a multiple of 16), owned round-robin by
    ``n_blocks`` blocks per KV head, so a verify row is bit-identical to the
    decode step at its position when both use the same ``split_keys`` and
    ``n_blocks``. ``partials`` holds n_blocks * tokens * n_q_heads * 130
    float32 values. A nonzero ``gate_ptr`` fuses the Glimmer sigmoid gate into
    the combine, bit-identical to a following ``gguf_gate_mul_bf16``. For the
    INT8 variant, ``prepared_ptr`` replaces the BF16 output, not the partials.
    ``paths_ptr`` selects branch verification: each int32 row of stride
    tokens+1 contains its path length and root-to-self physical row indices
    relative to key_end-tokens. Requires 16 Q heads per KV head and head_dim 128.
    """

    if n_q_heads != 16 * n_kv_heads:
        raise ValueError("shared-row Glimmer attention requires 16 Q heads per KV head")
    if key_end <= key_begin or tokens <= 0:
        raise ValueError("key range and tokens must be non-empty")
    if split_keys <= 0 or split_keys % 16 or n_blocks <= 0:
        raise ValueError("split_keys must be a positive multiple of 16 and n_blocks positive")
    if prepared_ptr:
        from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import workspace_bytes

        if out_ptr or not gate_ptr or prepared_ptr % 4:
            raise ValueError('expected gated attention with an aligned INT8 workspace instead of BF16 output')
        workspace_bytes(tokens, n_q_heads * 128)
    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_muse_glimmer_decode_attn_shared",
        (_P, _P, _P, _P, _P, _P, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _F, _P, _P, _P, _P),
        ctypes.c_int,
    )
    runtime.check(int(fn(
        q_ptr, k_ptr, v_ptr, gate_ptr, out_ptr, partials_ptr, n_q_heads, n_kv_heads,
        key_begin, key_end, split_keys, n_blocks, tokens, window, float(scale),
        key_end_dev, paths_ptr, prepared_ptr, stream,
    )))


def muse_glimmer_attention_int8(q_ptr, k_ptr, v_ptr, scratch, partials_ptr, **kwargs):
    """Prepare the rounded gated attention directly for a uniform projection."""
    if not scratch:
        raise ValueError('expected a non-null INT8 workspace')
    muse_glimmer_decode_attention_shared(q_ptr, k_ptr, v_ptr, 0, partials_ptr, prepared_ptr=scratch, **kwargs)


def muse_glimmer_compact_path(cache_ptr, taps_ptr, path_ptr, prefix, buffers,
                              kv_width, tap_width, *, stream, runtime):
    """Gather selected tree rows in place across all K/V planes and BF16 taps."""
    fn = signed_kernel_fn(
        _library(), 'hipengine_glimmer_compact_path',
        (_P, _P, _P, _I64, ctypes.c_int, ctypes.c_int, ctypes.c_int, _P), ctypes.c_int,
    )
    runtime.check(int(fn(cache_ptr, taps_ptr, path_ptr, prefix, buffers, kv_width, tap_width, stream)))


def muse_glimmer_kv_append(dst_ptr: int, src_ptr: int, pos_ptr: int, *,
                           row_elems: int, n: int, stream: int = 0,
                           library: ctypes.CDLL | None = None, runtime=None) -> None:
    """Append n BF16 elements at row *pos (device int64) of a contiguous cache."""

    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_muse_glimmer_kv_append",
        (_P, _P, _P, _I64, _I64, _P), ctypes.c_int,
    )
    runtime.check(int(fn(dst_ptr, src_ptr, pos_ptr, row_elems, n, stream)))


def muse_glimmer_qk_norm_rope_kv_append(
    q_ptr: int, k_ptr: int, v_ptr: int, q_weight_ptr: int, k_weight_ptr: int,
    cos_ptr: int, sin_ptr: int, pos_ptr: int, q_out_ptr: int,
    k_cache_ptr: int, v_cache_ptr: int, *, eps: float, n_q_heads: int,
    n_kv_heads: int, head_dim: int, max_positions: int, tokens: int = 1, tree: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None, runtime=None,
) -> None:
    """Fused Q/K head RMSNorm + rotary + K/V cache append (BF16 I/O).

    Bit-identical to bf16_to_f32 x2 -> head-norm partial rotary (256 threads,
    rotary_dim == head_dim) -> f32_to_bf16 x2 -> K/V append. ``tokens==1`` is
    decode (K/V appended at row ``*pos``); ``tokens>1`` runs each block row at
    ``pos[row]`` with row-offset Q/K/V, bit-identical to the rows-1 kernel per
    row (the speculative block-verify glue).
    """

    library = library or _library()
    runtime = runtime or get_hip_runtime()
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    fn = signed_kernel_fn(
        library, "hipengine_muse_glimmer_qk_norm_rope_kv_append",
        (_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _F, _I64, _I64, _I64, _I64, _I64, ctypes.c_int, _P),
        ctypes.c_int,
    )
    runtime.check(int(fn(
        q_ptr, k_ptr, v_ptr, q_weight_ptr, k_weight_ptr, cos_ptr, sin_ptr, pos_ptr,
        q_out_ptr, k_cache_ptr, v_cache_ptr, float(eps), n_q_heads, n_kv_heads,
        head_dim, max_positions, tokens, int(tree), stream,
    )))


def muse_glimmer_draft_key_batch(k, planes, cos, sin, *, eps, n_kv_heads, head_dim, position_offset,
                                 max_positions, tokens, stream=0, runtime=None):
    """Normalize consecutive K planes into (weight, reserved cache slice) pairs."""
    count = len(planes)
    if not 1 <= count <= 8 or not 1 <= tokens <= 16 or not 0 <= position_offset <= max_positions - tokens:
        raise ValueError('invalid draft key batch or rotary positions')
    if n_kv_heads <= 0 or head_dim <= 0 or head_dim % 2 or n_kv_heads * head_dim > 1024:
        raise ValueError('expected narrow key planes with even head dimensions')
    weights, outputs = zip(*planes)
    if len(set(outputs)) != count or not set(outputs).isdisjoint((k, cos, sin, *weights)):
        raise ValueError('expected separate key cache slices')
    fn = signed_kernel_fn(_library(), 'hipengine_muse_glimmer_draft_key_batch',
                          (_P, _P, _P, ctypes.c_int, _P, _P, _F, _I64, _I64, _I64, _I64, _I64, _P), ctypes.c_int)
    (runtime or get_hip_runtime()).check(int(fn(
        k, (_P * count)(*weights), (_P * count)(*outputs), count, cos, sin, eps,
        n_kv_heads, head_dim, position_offset, max_positions, tokens, stream,
    )))


def muse_glimmer_draft_rope_kv_append(
    q_ptr: int, k_ptr: int, v_ptr: int, q_weight_ptr: int, k_weight_ptr: int,
    cos_ptr: int, sin_ptr: int, q_out_ptr: int, k_cache_ptr: int, v_cache_ptr: int,
    *, eps: float, n_q_heads: int, n_kv_heads: int, head_dim: int,
    position_offset: int, max_positions: int, tokens: int, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime=None,
) -> None:
    """Normalize and rotate a draft block, writing into already reserved K/V slices.

    ``position_offset`` selects absolute table rows, even after cache compaction.
    Injection supplies zero Q heads and null query pointers. Otherwise ``q_out_ptr``
    must be disjoint from the input: each thread reads its rotary partner too.
    """
    if tokens <= 0 or not 0 <= position_offset <= max_positions - tokens:
        raise ValueError('draft rotary positions exceed the table')
    if n_q_heads < 0 or (n_q_heads and (not q_ptr or not q_weight_ptr or not q_out_ptr or q_ptr == q_out_ptr)):
        raise ValueError('expected separate draft query input and output or zero query heads')
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library or _library(), 'hipengine_muse_glimmer_draft_rope_kv_append',
        (_P,) * 10 + (_F,) + (_I64,) * 6 + (_P,), ctypes.c_int,
    )
    runtime.check(int(fn(
        q_ptr, k_ptr, v_ptr, q_weight_ptr, k_weight_ptr, cos_ptr, sin_ptr, q_out_ptr,
        k_cache_ptr, v_cache_ptr, float(eps), n_q_heads, n_kv_heads, head_dim,
        position_offset, max_positions, tokens, stream,
    )))


def muse_glimmer_add_rmsnorm_rmsnorm(
    branch_ptr: int, residual_ptr: int, post_weight_ptr: int, pre_weight_ptr: int,
    residual_out_ptr: int, normed_out_ptr: int, *, rows: int, hidden_size: int,
    post_eps: float, pre_eps: float, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime=None,
) -> None:
    """Post-norm + residual add, then the next pre-norm, in one launch.

    Bit-identical to gemma4_add_rmsnorm_scale_bf16 (layer scalar 1) followed
    by gemma4_rmsnorm_f32w_bf16 on its output. ``residual_out`` must not alias
    the inputs.
    """

    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_muse_glimmer_add_rmsnorm_rmsnorm",
        (_P, _P, _P, _P, _P, _P, _I64, _I64, _F, _F, _P), ctypes.c_int,
    )
    runtime.check(int(fn(
        branch_ptr, residual_ptr, post_weight_ptr, pre_weight_ptr, residual_out_ptr,
        normed_out_ptr, rows, hidden_size, float(post_eps), float(pre_eps), stream,
    )))


def register_muse_glimmer_decode_attention_kernels():
    register(KernelKey('hip_gfx1100', 'attention_decode', 'bf16', 'muse_glimmer_gated_int8'),
             muse_glimmer_attention_int8, replace=True)
    register(KernelKey('hip_gfx1100', 'dflash_head_rmsnorm_rotary', 'bf16', 'muse_glimmer_draft_keys'),
             muse_glimmer_draft_key_batch, replace=True)
    for backend in ('hip_gfx1100', 'hip_gfx1151'):
        register(KernelKey(backend, 'dflash_head_rmsnorm_rotary', 'bf16', DRAFT_ROPE_VARIANT),
                 muse_glimmer_draft_rope_kv_append, replace=True)
        register(KernelKey(backend, 'attention_decode', 'bf16', 'muse_glimmer_shared'),
                 muse_glimmer_decode_attention_shared, replace=True)


register_muse_glimmer_decode_attention_kernels()