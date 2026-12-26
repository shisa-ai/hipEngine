"""Device-resident FP32 glue kernels for the Hy4 forward on gfx1151.

Every launcher takes raw device pointers and returns nothing: operands stay on
the device and the caller owns synchronization. The kernels reproduce the NumPy
reference expression order where it is visible; block reductions reorder FP32
sums, so callers compare reduced results with a tolerance.
"""
import ctypes
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_V = ctypes.c_void_p
_I = ctypes.c_int
_I64 = ctypes.c_int64
_F = ctypes.c_float
_S = ctypes.c_void_p  # stream

FP32_EPS = float(np.finfo(np.float32).eps)


def build_hy4_glue():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_glue',
                     target_arch='gfx1151', extra_flags=('-ffp-contract=off',))


# Resolved launcher functions, keyed by symbol: the default library is shared and
# every launcher runs thousands of times per second on the decode hot path.
_FUNCTIONS: dict[str, object] = {}


def _fn(library, symbol, argtypes):
    if library is not None:
        return signed_kernel_fn(library, symbol, (*argtypes, _S), ctypes.c_int)
    fn = _FUNCTIONS.get(symbol)
    if fn is None:
        fn = _FUNCTIONS[symbol] = signed_kernel_fn(build_hy4_glue(), symbol, (*argtypes, _S), ctypes.c_int)
    return fn


_HIP = None


def _launch(fn, args, runtime):
    status = fn(*args, 0)
    if status:
        global _HIP
        if runtime is None:
            runtime = _HIP = _HIP or get_hip_runtime()
        runtime.check(status)


def rope_tables(base: float, rope: int, positions) -> tuple[np.ndarray, np.ndarray]:
    """Cos/sin tables [positions, rope / 2] with the reference's FP64 angles."""
    angles = np.power(base, -np.arange(0, rope, 2, dtype=np.float64) / rope)
    angle = np.arange(positions, dtype=np.float64)[:, None] * angles[None, :]
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def hy4_rms_rows(x, x_stride, weight, out, out_stride, rows, width, eps, *, weight_rows=1, stream=0,
                 library=None, runtime=None):
    """y[r] = x[r] * (weight[r % weight_rows] / sqrt(mean(x[r]^2) + eps)); weight 0 uses unit scale."""
    _launch(_fn(library, 'hipengine_hy4_rms_rows_f32', (_V, _I64, _V, _I, _V, _I64, _I, _I, _F)),
            (x, x_stride, weight, weight_rows, out, out_stride, rows, width, eps), runtime)


def hy4_rms_residual(x, out, post, norm, tokens, hidden, hc, eps, *, stream=0, library=None, runtime=None):
    """x[t, h] += rms(out[t], eps, norm) * post[t, h]."""
    _launch(_fn(library, 'hipengine_hy4_rms_residual_f32', (_V,) * 4 + (_I, _I, _I, _F)),
            (x, out, post, norm, tokens, hidden, hc, eps), runtime)


def hy4_build_query(nope, q, cos, sin, query, tokens, heads, qk, rope, nope_width, pos0, *, stream=0,
                    library=None, runtime=None):
    """query[t, h] = [nope[t, h], rope(q[t, h, tail], pos0 + t)].

    q rows are qk wide with the last `rope` values rotated; nope rows and the written
    query rows are nope_width + rope wide.
    """
    _launch(_fn(library, 'hipengine_hy4_build_query_f32', (_V,) * 5 + (_I,) * 6),
            (nope, q, cos, sin, query, tokens, heads, qk, rope, nope_width, pos0), runtime)


def hy4_decode_query_key(nope, q, kv, cos, sin, query, keys, heads, qk, rope, rank, pos, ring, *,
                         library=None, runtime=None):
    """Build one token's queries and write its contiguous [rank, rope] key row."""
    _launch(_fn(library, 'hipengine_hy4_decode_query_key_f32', (_V,) * 7 + (_I,) * 6),
            (nope, q, kv, cos, sin, query, keys, heads, qk, rope, rank, pos, ring), runtime)


def hy4_write_keys(latent, latent_stride, kr, kr_stride, keys, head_dim, ring_rows, kv_rank, rope, pos0, cos, sin,
                   tokens, *, stream=0, library=None, runtime=None):
    """Store key rows `pos` (or `pos % ring_rows`): latent prefix, rotated `kr` tail."""
    _launch(_fn(library, 'hipengine_hy4_write_keys_f32',
                (_V, _I64, _V, _I64, _V, _I64, _I, _I, _I, _I, _V, _V, _I)),
            (latent, latent_stride, kr, kr_stride, keys, head_dim, ring_rows, kv_rank, rope, pos0, cos, sin,
             tokens), runtime)


def hy4_swiglu(gate, up, out, count, limit, *, stream=0, library=None, runtime=None):
    """out = min(g, limit) * sigmoid(min(g, limit)) * clip(u); limit 0 skips the clamp."""
    _launch(_fn(library, 'hipengine_hy4_swiglu_f32', (_V, _V, _V, _I64, _F)), (gate, up, out, count, limit), runtime)


def hy4_router_topk(logits, bias, ids, weights, rows, experts, k, scale, *, stream=0, library=None, runtime=None):
    """Stable top-k of sigmoid(logits) + bias per row, with NumPy-ordered normalized weights."""
    _launch(_fn(library, 'hipengine_hy4_router_topk_f32', (_V, _V, _V, _V, _I, _I, _I, _F)),
            (logits, bias, ids, weights, rows, experts, k, scale), runtime)


def hy4_engram_delta(x, kv, kv_bias, token_of_row, gate, gamma, hc_scale, rows, hidden, hc, *, eps=FP32_EPS,
                     sqrt_hidden=None, stream=0, library=None, runtime=None):
    """Apply each looked-up Engram row to its token's streams (one row per token).

    kv is the raw [rows, hc + 1, hidden] projection; kv_bias [hc + 1, hidden] is added on the fly.
    gate and hc_scale are per (stream, hidden) and gamma is per hidden element.
    """
    if sqrt_hidden is None:
        sqrt_hidden = float(np.float32(np.sqrt(hidden)))
    _launch(_fn(library, 'hipengine_hy4_engram_delta_f32', (_V,) * 7 + (_I, _I, _I, _F, _F)),
            (x, kv, kv_bias, token_of_row, gate, gamma, hc_scale, rows, hidden, hc, eps, sqrt_hidden), runtime)


def hy4_indexer_project(k, w_value, w_gate, values, gates, tokens, width, *, stream=0, library=None, runtime=None):
    """values[t] = w_value . k[t]; gates[t] = w_gate . k[t]."""
    _launch(_fn(library, 'hipengine_hy4_indexer_project_f32', (_V,) * 5 + (_I, _I)),
            (k, w_value, w_gate, values, gates, tokens, width), runtime)


def hy4_indexer_slots(values, gates, slots, tokens, width, pool, pos0, *, stream=0, library=None, runtime=None):
    """Record the chunk's compressor rows in the persistent [values; gates] pool slots."""
    _launch(_fn(library, 'hipengine_hy4_indexer_slots_f32', (_V, _V, _V, _I, _I, _I, _I)),
            (values, gates, slots, tokens, width, pool, pos0), runtime)


def hy4_pool_keys(values, gates, slots, pools, ape, norm, cos, sin, tokens, width, pool, rope, pos0, *, eps=1e-5,
                  stream=0, library=None, runtime=None):
    """Pool every compressor group completed inside the chunk into `pools`.

    Rows before the chunk start come from the persistent `slots`; rows inside the
    chunk come from `values`/`gates`, since later positions replace the slots.
    Launch this before :func:`hy4_indexer_slots`, or the new rows will be pooled
    into the groups that completed before them. :func:`hy4_indexer_pool` orders them.
    """
    _launch(_fn(library, 'hipengine_hy4_pool_keys_f32', (_V,) * 8 + (_I,) * 5 + (_F,)),
            (values, gates, slots, pools, ape, norm, cos, sin, tokens, width, pool, rope, pos0, eps), runtime)


def hy4_indexer_pool(values, gates, slots, pools, ape, norm, cos, sin, tokens, width, pool, rope, pos0, *, eps=1e-5,
                     stream=0, library=None, runtime=None):
    """Advance the sparse indexer for one chunk: pool completed groups, then record slots."""
    hy4_pool_keys(values, gates, slots, pools, ape, norm, cos, sin, tokens, width, pool, rope, pos0, eps=eps,
                  stream=stream, library=library, runtime=runtime)
    hy4_indexer_slots(values, gates, slots, tokens, width, pool, pos0, stream=stream, library=library,
                      runtime=runtime)


def hy4_sparse_history(query, weights, pools, scores, active, pos, count, *, runtime=None):
    """Select 511 completed four-token groups per row, using 16 heads of width 128.

    Both scratch matrices have stride (pos + count - 1) // 4. The omitted
    positive normalization of all head weights does not affect ordering.
    """
    _launch(_fn(None, 'hipengine_hy4_history', (_V,) * 5 + (_I,) * 2),
            (query, weights, pools, scores, active, pos, count), runtime)


def hy4_sparse_mask(scores, active, pos, count, heads, *, stride=None, runtime=None):
    """Exclude unselected and future positions before prefill sink softmax.

    ``stride`` is the row pitch of ``active`` when these rows are part of a longer selection.
    """
    _launch(_fn(None, 'hipengine_hy4_mask_history', (_V,) * 2 + (_I,) * 4),
            (scores, active, pos, count, heads, (pos + count - 1) // 4 if stride is None else stride), runtime)


def hy4_sparse_gather(keys, active, compact, pos, *, runtime=None):
    """Gather selected 576-wide keys and the live tail for one decode step."""
    _launch(_fn(None, 'hipengine_hy4_gather_history', (_V,) * 3 + (_I,)), (keys, active, compact, pos), runtime)


def hy4_sink_softmax_rows(scores, sinks, tokens, heads, seq, pos0, window, ring_rows, scale, *, stream=0,
                          library=None, runtime=None):
    """Normalize masked sink-softmax rows of scores [heads, tokens, seq] in place."""
    _launch(_fn(library, 'hipengine_hy4_sink_softmax_rows_f32', (_V, _V, _I, _I, _I, _I, _I, _I, _F)),
            (scores, sinks, heads, tokens, seq, pos0, window, ring_rows, scale), runtime)


def hy4_embed_q8_0(table, tokens, x, count, hc, hidden, *, stream=0, library=None, runtime=None):
    """x[t, h] = dequantize_q8_0(table[tokens[t]]) for every stream h."""
    _launch(_fn(library, 'hipengine_hy4_embed_q8_0_f32', (_V, _V, _V, _I, _I, _I)),
            (table, tokens, x, count, hc, hidden), runtime)


def hy4_embed_bf16(table, tokens, x, count, hc, hidden, *, stream=0, library=None, runtime=None):
    """x[t, h] = table[tokens[t]] for every stream h, from a BF16 table."""
    _launch(_fn(library, 'hipengine_hy4_embed_bf16_f32', (_V, _V, _V, _I, _I, _I)),
            (table, tokens, x, count, hc, hidden), runtime)


def hy4_add(a, b, out, count, *, stream=0, library=None, runtime=None):
    """out = a + b."""
    _launch(_fn(library, 'hipengine_hy4_add_f32', (_V, _V, _V, _I64)), (a, b, out, count), runtime)


def hy4_bf16_rows(x, w, out, rows, k, n, *, stream=0, library=None, runtime=None):
    """out[r] = w @ x[r] for a BF16 matrix [n, k] and up to 8 rows that share every weight read."""
    _launch(_fn(library, 'hipengine_hy4_bf16_rows_f32', (_V, _V, _V, _I, _I, _I)), (x, w, out, rows, n, k), runtime)


def hy4_muladd(x, w, y, count, *, stream=0, library=None, runtime=None):
    """x += w * y."""
    _launch(_fn(library, 'hipengine_hy4_muladd_f32', (_V, _V, _V, _I64)), (x, w, y, count), runtime)


def hy4_argmax_sum(logits, delta, scale, scratch, token, vocab, *, stream=0, library=None, runtime=None):
    """token[0] = argmax(logits + scale * delta) as int32; scratch holds vocab / 32 + 64 floats."""
    _launch(_fn(library, 'hipengine_hy4_argmax_sum_f32', (_V, _V, _F, _V, _V, _I)),
            (logits, delta, scale, scratch, token, vocab), runtime)


def hy4_copy_rows(src, src_stride, dst, dst_stride, rows, width, *, stream=0, library=None, runtime=None):
    """Copy `rows` rows of `width` floats between row strides (compacts a strided slice)."""
    _launch(_fn(library, 'hipengine_hy4_copy_rows_f32', (_V, _I64, _V, _I64, _I, _I64)),
            (src, src_stride, dst, dst_stride, width, rows), runtime)


def hy4_gate_mul(x, gate, out, count, *, stream=0, library=None, runtime=None):
    """out = x * sigmoid(gate), the attention output gate."""
    _launch(_fn(library, 'hipengine_hy4_gate_mul_f32', (_V, _V, _V, _I64)), (x, gate, out, count), runtime)


def hy4_hc_gate(x, out, post_prev, norm_prev, fn, scale, base, stream_norm, y, post, tokens, hidden, hc, mode, eps,
                hc_eps, magnitude, *, more=0, packed=0, packed_scale=0, pitch=0, halves=0, stream=0, library=None, runtime=None):
    """Fused residual update and hyper-connection gate, one block per token.

    With `out` nonzero, x[t, h] += rms(out[t], eps, norm_prev) * post_prev[t, h] first.
    Mode 0 publishes the block's pre weights through `y` and its post weights through
    `post`; mode 1 is the output gate and leaves `post` alone.

    Where `hc_gate_packs` holds, `out` may have a second part `more` to add first, and the result may go to `packed`
    and `packed_scale` as `dense_stage` would make it, with rows `pitch` apart; `y` may then be zero. The streams
    may be FP16, in the first half of the token's place in `x`: `halves` & 1 says so of those it reads, & 2 of those
    it writes.
    """
    _launch(_fn(library, 'hipengine_hy4_hc_gate_f32', (_V,) * 13 + (_I,) * 6 + (_F,) * 3),
            (x, out, post_prev, norm_prev, fn, scale, base, stream_norm, y, post, more, packed, packed_scale, tokens,
             hidden, hc, mode, pitch, halves, eps, hc_eps, magnitude), runtime)


def hc_gate_packs(out, hidden, hc):
    """Whether a mode 0 gate takes a residual in two parts, packs its result and knows FP16 streams."""
    return bool(out) and (hidden, hc) == (3072, 4)


def hy4_f32_gemv(x, w, out, rows, k, n, *, stream=0, library=None, runtime=None):
    """out[t, e] = sum_j w[e, j] * x[t, j] for an FP32 weight and up to 32 rows."""
    _launch(_fn(library, 'hipengine_hy4_f32_gemv_f32', (_V, _V, _V, _I, _I, _I)), (x, w, out, rows, k, n), runtime)


def hy4_decode_attention(q, keys, sinks, v, heads, seq, pos, window, ring_rows, kv_rank, head_dim, scale, *,
                         stream=0, library=None, runtime=None):
    """Single-token sink attention: q [heads, head_dim], keys [rows, head_dim] -> v [heads, kv_rank]."""
    _launch(_fn(library, 'hipengine_hy4_decode_attention_f32', (_V,) * 4 + (_I,) * 7 + (_F,)),
            (q, keys, sinks, v, heads, seq, pos, window, ring_rows, kv_rank, head_dim, scale), runtime)
