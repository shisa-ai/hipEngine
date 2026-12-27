"""Hy4 device-resident glue kernels match the NumPy reference on gfx1151.

Each test drives one kernel from ``hipengine.kernels.hip_gfx1151.hy4_glue`` with
random FP32 inputs and compares against the reference expressions in
``hipengine/kernels/cpu_reference/hy4.py`` and ``runtime/hy4_runner.py``.
Block reductions reorder FP32 sums, so reductions use tolerances; per-element
expressions are compared bitwise where the reference order is reproduced.
"""

import ctypes

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


def _upload(array, runtime):
    array = np.ascontiguousarray(array)
    ptr = runtime.malloc(array.nbytes)
    runtime.memcpy(ptr, array.ctypes.data, array.nbytes, 1)
    return ptr, array


def _download(ptr, shape, dtype, runtime):
    out = np.empty(shape, dtype=dtype)
    runtime.memcpy(out.ctypes.data, ptr, out.nbytes, 2)
    return out


def _release(runtime, *ptrs):
    for ptr in ptrs:
        runtime.free(ptr)


def _rng():
    return np.random.default_rng(20261124)


# ---------------------------------------------------------------- rms rows

@pytest.mark.parametrize("width,stride", [(3072, 3072), (512, 576), (768, 768), (1024, 1024)])
@pytest.mark.parametrize("weighted", [False, True])
def test_rms_rows_matches_reference(width, stride, weighted):
    from hipengine.kernels.cpu_reference.hy4 import rms
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_rms_rows
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    rows = 7
    x = rng.standard_normal((rows, stride), dtype=np.float32) * 3
    weight = rng.uniform(.5, 1.5, width).astype(np.float32) if weighted else None
    x_ptr, _ = _upload(x, runtime)
    w_ptr = _upload(weight, runtime)[0] if weighted else 0
    hy4_rms_rows(x_ptr, stride, w_ptr, x_ptr, stride, rows, width, 1e-5, runtime=runtime)
    actual = _download(x_ptr, x.shape, np.float32, runtime)
    expected = x.copy()
    for r in range(rows):
        expected[r, :width] = rms(x[r, :width], 1e-5, weight if weighted else 1.0)
    # A per-group weight (Engram's [heads, width] lookup norm) cycles with the row index.
    grouped = rng.uniform(.5, 1.5, (3, width)).astype(np.float32)
    grouped_ptr, _ = _upload(grouped, runtime)
    runtime.memcpy(x_ptr, x.ctypes.data, x.nbytes, 1)
    hy4_rms_rows(x_ptr, stride, grouped_ptr, x_ptr, stride, rows, width, 1e-5, weight_rows=3, runtime=runtime)
    grouped_actual = _download(x_ptr, x.shape, np.float32, runtime)
    for r in range(rows):
        np.testing.assert_allclose(grouped_actual[r, :width], rms(x[r, :width], 1e-5, grouped[r % 3]),
                                   rtol=2e-5, atol=1e-5)
    _release(runtime, grouped_ptr)
    np.testing.assert_allclose(actual[:, :width], expected[:, :width], rtol=2e-5, atol=1e-5)
    np.testing.assert_array_equal(actual[:, width:], x[:, width:])
    _release(runtime, x_ptr, w_ptr)


# ---------------------------------------------------------------- hc mix

# ------------------------------------------------------- residual rms add

def test_rms_residual_add_matches_reference():
    from hipengine.kernels.cpu_reference.hy4 import rms
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_rms_residual
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    hidden, hc, tokens = 3072, 4, 6
    x = rng.standard_normal((tokens, hc, hidden), dtype=np.float32)
    out = rng.standard_normal((tokens, hidden), dtype=np.float32)
    post = rng.uniform(-1, 3, (tokens, hc)).astype(np.float32)
    norm = rng.uniform(.5, 1.5, hidden).astype(np.float32)
    x_ptr, _ = _upload(x, runtime)
    out_ptr, _ = _upload(out, runtime)
    post_ptr, _ = _upload(post, runtime)
    norm_ptr, _ = _upload(norm, runtime)
    hy4_rms_residual(x_ptr, out_ptr, post_ptr, norm_ptr, tokens, hidden, hc, 1e-5, runtime=runtime)
    actual = _download(x_ptr, x.shape, np.float32, runtime)
    expected = x + rms(out, 1e-5, norm)[:, None, :] * post[..., None]
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    _release(runtime, x_ptr, out_ptr, post_ptr, norm_ptr)


# ------------------------------------------------------------------- rope

def _tables(base, rope, count):
    angles = np.power(base, -np.arange(0, rope, 2, dtype=np.float64) / rope)
    angle = np.arange(count, dtype=np.float64)[:, None] * angles[None, :]
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def test_build_query_and_write_keys_match_reference():
    from hipengine.kernels.cpu_reference.hy4 import rope
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_build_query, hy4_write_keys
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    # The projected nope part (kv_rank wide) need not match q's nope part (qk - rope wide).
    tokens, heads, qk, rope_width, kv_rank, head_dim, cache_rows, pos0 = 9, 8, 256, 64, 384, 448, 16, 21
    base = 10000.
    nope = rng.standard_normal((tokens, heads, kv_rank), dtype=np.float32)
    q = rng.standard_normal((tokens, heads, qk), dtype=np.float32)
    kv = rng.standard_normal((tokens, head_dim), dtype=np.float32)
    kv_ptr, _ = _upload(kv, runtime)
    cos, sin = _tables(base, rope_width, pos0 + tokens + 8)
    cos_ptr, _ = _upload(cos, runtime)
    sin_ptr, _ = _upload(sin, runtime)
    nope_ptr, _ = _upload(nope, runtime)
    q_ptr, _ = _upload(q, runtime)
    query = np.full((tokens, heads, kv_rank + rope_width), np.nan, np.float32)
    query_ptr, _ = _upload(query, runtime)
    hy4_build_query(nope_ptr, q_ptr, cos_ptr, sin_ptr, query_ptr, tokens, heads, qk, rope_width, kv_rank, pos0,
                    runtime=runtime)
    actual_query = _download(query_ptr, query.shape, np.float32, runtime)
    positions = np.arange(pos0, pos0 + tokens)
    expected_query = np.concatenate((nope, rope(q[..., -rope_width:], positions[:, None], base)), axis=-1)
    np.testing.assert_array_equal(actual_query.view("u4"), expected_query.view("u4"))

    # Keys: latent prefix plus rotated tail, written into ring rows pos % cache_rows.
    keys = np.zeros((cache_rows, head_dim), np.float32)
    keys_ptr, _ = _upload(keys, runtime)
    hy4_write_keys(kv_ptr, head_dim, kv_ptr + kv_rank * 4, head_dim, keys_ptr, head_dim, cache_rows, kv_rank,
                   rope_width, pos0, cos_ptr, sin_ptr, tokens, runtime=runtime)
    actual_keys = _download(keys_ptr, keys.shape, np.float32, runtime)
    expected_keys = keys.copy()
    for t, pos in enumerate(positions):
        row = expected_keys[pos % cache_rows]
        row[:kv_rank] = kv[t, :kv_rank]
        row[kv_rank:] = rope(kv[t, kv_rank:], pos, base)
    np.testing.assert_array_equal(actual_keys.view("u4"), expected_keys.view("u4"))
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_decode_query_key

    for ring in (0, cache_rows):
        cache = np.zeros((pos0 + tokens, head_dim), np.float32)
        cache_ptr, _ = _upload(cache, runtime)
        fused_ptr, _ = _upload(query, runtime)
        for t, pos in enumerate(positions):
            hy4_decode_query_key(nope_ptr + t * nope.strides[0], q_ptr + t * q.strides[0],
                                 kv_ptr + t * kv.strides[0], cos_ptr, sin_ptr, fused_ptr + t * query.strides[0],
                                 cache_ptr, heads, qk, rope_width, kv_rank, int(pos), ring, runtime=runtime)
            cache[pos % ring if ring else pos] = actual_keys[pos % cache_rows]
        np.testing.assert_array_equal(_download(fused_ptr, query.shape, np.float32, runtime).view('u4'),
                                      actual_query.view('u4'))
        np.testing.assert_array_equal(_download(cache_ptr, cache.shape, np.float32, runtime).view('u4'),
                                      cache.view('u4'))
        _release(runtime, fused_ptr, cache_ptr)
    _release(runtime, cos_ptr, sin_ptr, nope_ptr, q_ptr, query_ptr, kv_ptr, keys_ptr)


# ----------------------------------------------------------------- swiglu

@pytest.mark.parametrize("clamp", [False, True])
def test_swiglu_matches_reference(clamp):
    from hipengine.kernels.cpu_reference.hy4 import sigmoid
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_swiglu
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    shape = (37, 1536)
    gate = (rng.standard_normal(shape) * 6).astype(np.float32)
    up = (rng.standard_normal(shape) * 6).astype(np.float32)
    gate[0, :6] = [-120., -7., -0., 0., 7., 120.]
    limit = 10.
    gate_ptr, _ = _upload(gate, runtime)
    up_ptr, _ = _upload(up, runtime)
    out_ptr = runtime.malloc(gate.nbytes)
    hy4_swiglu(gate_ptr, up_ptr, out_ptr, gate.size, limit if clamp else 0., runtime=runtime)
    actual = _download(out_ptr, shape, np.float32, runtime)
    g = np.minimum(gate, limit) if clamp else gate
    u = np.clip(up, -limit, limit) if clamp else up
    expected = g * sigmoid(g) * u
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert np.isfinite(actual).all()
    _release(runtime, gate_ptr, up_ptr, out_ptr)


# ------------------------------------------------------------------ router

@pytest.mark.parametrize("rows,k", [(1, 16), (3, 16), (32, 16), (2, 8), (5, 16)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_router_topk_matches_scalar_reference(rows, k, with_bias):
    from hipengine.kernels.cpu_reference.hy4 import select_experts
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_router_topk
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    experts = 512
    logits = rng.standard_normal((rows, experts), dtype=np.float32) * 2
    # Spread ties across waves, including the last one. Keep singleton input nontrivial.
    logits[0, 1::16] = 10.
    if rows > 1:
        logits[-1] = -120.       # every weight floors the normalization
    if rows > 2:
        logits[1, 480:] = 10.    # all winners may come from one wave
    bias = (rng.uniform(-.2, .2, experts)).astype(np.float32) if with_bias else None
    expected_ids, expected_weights = map(
        np.stack, zip(*(select_experts(row, bias if with_bias else 0, k, 3.125) for row in logits)))
    logits_ptr, _ = _upload(logits, runtime)
    bias_ptr, _ = _upload(bias, runtime) if with_bias else (0, None)
    ids = np.empty((rows, k), np.int64)
    weights = np.empty((rows, k), np.float32)
    ids_ptr, _ = _upload(ids, runtime)
    weights_ptr, _ = _upload(weights, runtime)
    hy4_router_topk(logits_ptr, bias_ptr, ids_ptr, weights_ptr, rows, experts, k, 3.125, runtime=runtime)
    actual_ids = _download(ids_ptr, ids.shape, np.int64, runtime)
    actual_weights = _download(weights_ptr, weights.shape, np.float32, runtime)
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_allclose(actual_weights, expected_weights, rtol=2e-6, atol=1e-7)
    _release(runtime, logits_ptr, bias_ptr, ids_ptr, weights_ptr)


# ----------------------------------------------------------------- engram

def test_engram_delta_matches_reference():
    from hipengine.kernels.cpu_reference.hy4 import engram_delta
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_engram_delta
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    tokens, rows, hidden, hc = 6, 4, 3072, 4
    x = rng.standard_normal((tokens, hc, hidden), dtype=np.float32)
    x_copy = x.copy()
    projection = rng.standard_normal((rows, hc + 1, hidden), dtype=np.float32)
    kv_bias = rng.standard_normal((hc + 1, hidden)).astype(np.float32)
    token_of_row = np.array([5, 1, 3, 0], dtype=np.int32)  # the layout gives each token at most one row
    gate = rng.uniform(.5, 2, (hc, hidden)).astype(np.float32)
    gamma = rng.uniform(.5, 2, hidden).astype(np.float32)
    hc_scale = rng.standard_normal((hc, hidden)).astype(np.float32)
    kv = projection + kv_bias[None]
    expected = x_copy.copy()
    for n, t in enumerate(token_of_row):
        expected[t] += engram_delta(expected[t], kv[n], gate, gamma, hc_scale)
    x_ptr, _ = _upload(x, runtime)
    kv_ptr, _ = _upload(projection, runtime)
    bias_ptr, _ = _upload(kv_bias, runtime)
    tor_ptr, _ = _upload(token_of_row, runtime)
    gate_ptr, _ = _upload(gate, runtime)
    gamma_ptr, _ = _upload(gamma, runtime)
    scale_ptr, _ = _upload(hc_scale, runtime)
    hy4_engram_delta(x_ptr, kv_ptr, bias_ptr, tor_ptr, gate_ptr, gamma_ptr, scale_ptr, rows, hidden, hc,
                     runtime=runtime)
    actual = _download(x_ptr, x.shape, np.float32, runtime)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    untouched = [t for t in range(tokens) if t not in token_of_row]
    np.testing.assert_array_equal(actual[untouched].view("u4"), x_copy[untouched].view("u4"))
    _release(runtime, x_ptr, kv_ptr, bias_ptr, tor_ptr, gate_ptr, gamma_ptr, scale_ptr)


# --------------------------------------------------------------- indexer

def test_indexer_projection_and_pooling_match_reference():
    from hipengine.kernels.cpu_reference.hy4 import pool_key, rope
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_indexer_pool, hy4_indexer_project
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    width, pool, rope_width, pos0, tokens = 128, 4, 64, 6, 13
    base = 8000.
    k = rng.standard_normal((tokens, width), dtype=np.float32)
    wv = (rng.standard_normal((width, width)) * .1).astype(np.float32)
    wg = (rng.standard_normal((width, width)) * .1).astype(np.float32)
    values = np.einsum("ij,tj->ti", wv, k).astype(np.float32)
    gates = np.einsum("ij,tj->ti", wg, k).astype(np.float32)
    ape = rng.standard_normal((pool, width)).astype(np.float32)
    norm = rng.uniform(.5, 1.5, width).astype(np.float32)
    cos, sin = _tables(base, rope_width, 64)

    # Reference: per-position slot buffer, pooled when the fourth slot fills.
    slot_values = np.zeros((pool, width), np.float32)
    slot_gates = np.zeros((pool, width), np.float32)
    pools = {}
    for j, pos in enumerate(range(pos0, pos0 + tokens)):
        slot_values[pos % pool], slot_gates[pos % pool] = values[j], gates[j]
        if pos % pool == pool - 1:
            pooled = pool_key(slot_values, slot_gates, ape, norm, 1e-5)
            pooled[-rope_width:] = rope(pooled[-rope_width:], (pos // pool) * pool, base)
            pools[pos // pool] = pooled

    k_ptr, _ = _upload(k, runtime)
    wv_ptr, _ = _upload(wv, runtime)
    wg_ptr, _ = _upload(wg, runtime)
    values_dev = np.empty_like(values)
    gates_dev = np.empty_like(gates)
    values_ptr, _ = _upload(values_dev, runtime)
    gates_ptr, _ = _upload(gates_dev, runtime)
    hy4_indexer_project(k_ptr, wv_ptr, wg_ptr, values_ptr, gates_ptr, tokens, width, runtime=runtime)
    device_values = _download(values_ptr, values.shape, np.float32, runtime)
    np.testing.assert_allclose(device_values, values, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(_download(gates_ptr, gates.shape, np.float32, runtime), gates, rtol=2e-6, atol=2e-6)

    slots = np.zeros((2, pool, width), np.float32)
    pools_dev = np.full((8, width), np.nan, np.float32)
    slots_ptr, _ = _upload(slots, runtime)
    pools_ptr, _ = _upload(pools_dev, runtime)
    ape_ptr, _ = _upload(ape, runtime)
    norm_ptr, _ = _upload(norm, runtime)
    cos_ptr, _ = _upload(cos, runtime)
    sin_ptr, _ = _upload(sin, runtime)
    hy4_indexer_pool(values_ptr, gates_ptr, slots_ptr, pools_ptr, ape_ptr, norm_ptr, cos_ptr, sin_ptr, tokens,
                     width, pool, rope_width, pos0, runtime=runtime)
    actual_slots = _download(slots_ptr, slots.shape, np.float32, runtime)
    actual_pools = _download(pools_ptr, pools_dev.shape, np.float32, runtime)
    # The last position of each slot in the chunk owns it.
    for slot in range(pool):
        owners = [j for j, pos in enumerate(range(pos0, pos0 + tokens)) if pos % pool == slot]
        if owners:
            np.testing.assert_array_equal(actual_slots[0, slot].view("u4"), device_values[owners[-1]].view("u4"))
    for group, pooled in pools.items():
        np.testing.assert_allclose(actual_pools[group], pooled, rtol=2e-5, atol=2e-6)
    written = [g for g in range(8) if not np.isnan(actual_pools[g]).any()]
    assert written == sorted(pools)
    assert sorted(pools) == [1, 2, 3]  # the chunk starts inside group 1 and completes three groups
    _release(runtime, k_ptr, wv_ptr, wg_ptr, values_ptr, gates_ptr, slots_ptr, pools_ptr, ape_ptr,
             norm_ptr, cos_ptr, sin_ptr)


# -------------------------------------------------------------- embedding

def test_embedding_gather_matches_dequantize():
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_embed_q8_0
    from hipengine.quant.gguf import dequantize_gguf_data
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    vocab, hidden, hc, tokens = 19, 64, 4, 5
    raw = rng.integers(0, 256, (vocab, hidden // 32 * 34), dtype=np.uint8)
    raw[:, ::34] = 0x00            # fp16 0x3c00 == 1.0, little-endian: scale every block by one
    raw[:, 1::34] = 0x3c
    table = dequantize_gguf_data(raw, 8)
    assert table.shape == (vocab, hidden)
    token_ids = np.array([3, 0, 18, 7, 3], dtype=np.int32)
    x = np.full((tokens, hc, hidden), np.nan, np.float32)
    raw_ptr, _ = _upload(raw, runtime)
    ids_ptr, _ = _upload(token_ids, runtime)
    x_ptr, _ = _upload(x, runtime)
    hy4_embed_q8_0(raw_ptr, ids_ptr, x_ptr, tokens, hc, hidden, runtime=runtime)
    actual = _download(x_ptr, x.shape, np.float32, runtime)
    expected = np.repeat(table[token_ids][:, None, :], hc, axis=1)
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
    _release(runtime, raw_ptr, ids_ptr, x_ptr)


def test_bf16_embedding_gather_is_exact():
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_embed_bf16

    runtime = get_hip_runtime()
    vocab, hidden, hc = 19, 200, 4  # Hidden is neither a power of two nor a workgroup multiple.
    table = _rng().standard_normal((vocab, hidden)).astype("<f4").view("<u4") >> 16
    token_ids = np.array([3, 0, 18, 7, 3], dtype=np.int32)
    x = np.full((len(token_ids), hc, hidden), np.nan, np.float32)
    raw_ptr, _ = _upload(table.astype("<u2"), runtime)
    ids_ptr, _ = _upload(token_ids, runtime)
    x_ptr, _ = _upload(x, runtime)
    hy4_embed_bf16(raw_ptr, ids_ptr, x_ptr, len(token_ids), hc, hidden, runtime=runtime)
    actual = _download(x_ptr, x.shape, np.float32, runtime)
    np.testing.assert_array_equal(actual.view("u4"), np.repeat((table << 16)[token_ids][:, None], hc, axis=1))
    _release(runtime, raw_ptr, ids_ptr, x_ptr)


# -------------------------------------------------------------- softmax

def _softmax_reference(scores, sinks, positions, window, rows, scale):
    """Apply the reference mask/sink normalization row by row."""
    tokens, heads, seq = scores.shape[1], scores.shape[0], scores.shape[2]
    pos_last = int(positions[-1])
    if window and pos_last + 1 >= rows:
        abspos = pos_last - (pos_last - np.arange(rows)) % rows
    else:
        abspos = np.arange(seq)
    out = np.empty_like(scores)
    for h in range(heads):
        sink = sinks[h]
        for j, pos in enumerate(positions):
            ok = (abspos <= pos) & ((pos - abspos < window) if window else True)
            row = scores[h, j].copy()
            row[~ok] = -np.inf
            maximum = max(row[ok].max() * scale, sink)
            p = np.where(ok, np.exp(row * scale - maximum), 0.)
            out[h, j] = p / (p[ok].sum() + np.exp(sink - maximum))
    return out


@pytest.mark.parametrize("pos0,tokens,window,rows", [(0, 8, 0, 300), (100, 32, 0, 300), (0, 8, 64, 64),
                                                     (700, 32, 64, 64), (61, 5, 64, 64)])
def test_sink_softmax_rows_matches_reference(pos0, tokens, window, rows):
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_sink_softmax_rows
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    heads = 5
    seq = min(pos0 + tokens, rows) if window else pos0 + tokens
    scores = rng.standard_normal((heads, tokens, seq), dtype=np.float32)
    sinks = rng.standard_normal(heads).astype(np.float32)
    scale = np.float32(1 / np.sqrt(192))
    positions = np.arange(pos0, pos0 + tokens)
    expected = _softmax_reference(scores, sinks, positions, window, rows, scale)
    ptr, _ = _upload(scores, runtime)
    sinks_ptr, _ = _upload(sinks, runtime)
    hy4_sink_softmax_rows(ptr, sinks_ptr, tokens, heads, seq, pos0, window if window else 0, rows,
                          float(scale), runtime=runtime)
    actual = _download(ptr, scores.shape, np.float32, runtime)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    _release(runtime, ptr, sinks_ptr)


# ---------------------------------------------------- strided attention

@pytest.mark.parametrize('tokens,seq', [(1, 17), (7, 63), (33, 64), (127, 65), (128, 512), (129, 1023),
                                        (17, 8192), (4096, 33), (1, 1 << 20)])
def test_hy4_half_values(tokens, seq):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.attention.hy4_value import half_values, value_scratch_bytes

    rt = get_hip_runtime()
    rng = _rng()
    heads, dim, rank = 3, 576, 512
    keys = rng.standard_normal((seq, dim), dtype=np.float32)
    keys[:, rank:] = np.nan
    prob = rng.random((heads, tokens, seq), dtype=np.float32)
    prob[:, :, ::4] = 0
    prob /= prob.sum(axis=-1, keepdims=True)
    prob[:, 0, :] = 0
    prob[:, 0, -1] = 1
    out = np.full((tokens, heads, rank), np.nan, np.float32)
    ptrs = []
    try:
        for array in (keys, prob, out):
            ptrs.append(_upload(array, rt)[0])
        ptrs.append(rt.malloc(value_scratch_bytes(tokens, heads, rank, seq)))
        k, p, v, scratch = ptrs
        assert half_values(None, k, p, v, tokens, heads, dim, rank, seq, scratch=scratch)
        got = _download(v, out.shape, out.dtype, rt)
        ref = (prob.astype(np.float64) @ keys[:, :rank].astype(np.float64)).transpose(1, 0, 2)
        delta = got - ref
        rel = np.linalg.norm(delta) / np.linalg.norm(ref)
        print(tokens, seq, 'relative L2', rel, 'max abs', np.max(np.abs(delta)))
        assert np.isfinite(got).all() and rel <= 2e-3
    finally:
        _release(rt, *ptrs)


@pytest.mark.parametrize('product', ['half_scores', 'wmma_scores'])
@pytest.mark.parametrize('tokens', [1, 7, 33, 63, 64, 65, 127, 128, 129, 512, 4096])
def test_hy4_half_scores(tokens, product):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.rocblas import get_rocblas
    from hipengine.kernels.hip_gfx1151.attention import hy4_value
    from hipengine.runtime.hy4_attention import _score_rectangles

    runtime = get_hip_runtime()
    rng = _rng()
    heads, dim = 3, 576
    seq = tokens if tokens <= 512 else 97
    query = rng.standard_normal((tokens, heads, dim), dtype=np.float32)
    keys = rng.standard_normal((seq, dim), dtype=np.float32)
    scores = np.full((heads, tokens, seq), np.nan, np.float32)
    ptrs = []
    try:
        for array in (query, keys, scores, np.empty(query.size + keys.size, np.float16)):
            ptrs.append(_upload(array, runtime)[0])
        q, k, out, scratch = ptrs
        rectangles = list(_score_rectangles(tokens, seq, 0, 0))
        getattr(hy4_value, product)(get_rocblas(), q, k, out, tokens, heads, dim, seq, rectangles, scratch, runtime,
                                    view=(0, 0, 0))
        got = _download(out, scores.shape, np.float32, runtime)
        ref = query.astype(np.float64).transpose(1, 0, 2) @ keys.astype(np.float64).T
        # Future keys may be skipped, never the causal ones.
        future = np.broadcast_to(np.arange(seq) > np.arange(tokens)[:, None], got.shape)
        assert np.isfinite(got[~future]).all()
        got[future] = ref[future] = 0
        delta = got - ref
        rel = np.linalg.norm(delta) / np.linalg.norm(ref)
        print(tokens, 'relative L2', rel, 'max abs', np.max(np.abs(delta)))
        assert rel <= 2e-3
    finally:
        _release(runtime, *ptrs)


@pytest.mark.parametrize('tokens,pos0,window,ring', [
    (512, 0, 512, 1023), (512, 512, 512, 1023), (512, 513, 512, 1023), (512, 4096, 512, 1023),
    (300, 1000, 512, 1023), (129, 895, 512, 1023), (128, 777, 100, 640), (512, 1536, 512, 1024),
    (100, 924, 512, 1023), (8, 1020, 512, 1023), (2, 5000, 512, 519), (512, 0, 0, 0), (512, 1536, 0, 0),
    (200, 77, 0, 0),
])
def test_hidden_tiles_never_reach_the_result(tokens, pos0, window, ring):
    """Score, softmax and value kernels against float64 with every unwritten score poisoned."""
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.rocblas import get_rocblas
    from hipengine.kernels.hip_gfx1151.attention.hy4_value import half_values, value_scratch_bytes, wmma_scores
    from hipengine.runtime.hy4_attention import strided_attention

    rt, rng = get_hip_runtime(), _rng()
    heads, dim, rank = 3, 576, 512
    end = pos0 + tokens
    seq = min(end, ring) if ring else end
    query = rng.standard_normal((tokens, heads, dim), dtype=np.float32)
    keys = rng.standard_normal((seq, dim), dtype=np.float32)
    sinks = rng.standard_normal(heads).astype(np.float32)
    scale = float(np.float32(1 / np.sqrt(dim)))
    slots = np.arange(seq)
    where = end - 1 - (end - 1 - slots) % ring if ring and end > ring else slots
    target = np.arange(pos0, end)[:, None]
    seen = (where <= target) & ((target - where < window) if window else True)
    ref = query.astype(np.float64).transpose(1, 0, 2) @ keys.astype(np.float64).T * scale
    ref = np.where(seen, ref, -np.inf)
    top = np.maximum(ref.max(axis=-1, keepdims=True), sinks[:, None, None])
    prob = np.exp(ref - top)
    prob /= prob.sum(axis=-1, keepdims=True) + np.exp(sinks[:, None, None] - top)
    ref = (prob @ keys[:, :rank].astype(np.float64)).transpose(1, 0, 2)
    ptrs = []
    try:
        for array in (query, keys, np.full((heads, tokens, seq), np.nan, np.float32), sinks,
                      np.full((tokens, heads, rank), np.nan, np.float32)):
            ptrs.append(_upload(array, rt)[0])
        ptrs.append(rt.malloc(max(value_scratch_bytes(tokens, heads, rank, seq), 2 * dim * (tokens * heads + seq))))
        q, k, s, sink, v, scratch = ptrs
        strided_attention(get_rocblas(), q, k, s, v, sink, tokens, heads, dim, rank, seq, pos0, window, ring, scale,
                          runtime=rt, value_product=half_values, score_product=wmma_scores, score_scratch=scratch)
        got = _download(v, ref.shape, np.float32, rt)
        assert np.isfinite(got).all()
        assert np.linalg.norm(got - ref) <= 2e-3 * np.linalg.norm(ref)
        # A restored ring lacks the keys that no query sees. They must not even change the rounding.
        ptrs.append(_upload(np.where(seen.any(0)[:, None], keys, np.float32(np.nan)), rt)[0])
        strided_attention(get_rocblas(), q, ptrs[-1], s, v, sink, tokens, heads, dim, rank, seq, pos0, window, ring,
                          scale, runtime=rt, value_product=half_values, score_product=wmma_scores,
                          score_scratch=scratch)
        np.testing.assert_array_equal(_download(v, ref.shape, np.float32, rt), got)
    finally:
        _release(rt, *ptrs)


@pytest.mark.parametrize("tokens,pos0,ring", [(9, 141, 0), (128, 0, 128), (193, 11, 0), (129, 150, 256)])
def test_strided_batched_attention_matches_reference(tokens, pos0, ring):
    """The rocBLAS strided call reads token-major queries and writes token-major values."""
    from hipengine.kernels.cpu_reference.hy4 import mla_attend
    from hipengine.runtime.hy4_attention import strided_attention
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.rocblas import get_rocblas

    runtime = get_hip_runtime()
    rng = _rng()
    heads, head_dim, kv_rank = 8, 128, 96
    end = pos0 + tokens
    seq = min(end, ring) if ring else end
    query = rng.standard_normal((tokens, heads, head_dim), dtype=np.float32)
    keys = rng.standard_normal((seq, head_dim), dtype=np.float32)
    sinks = rng.standard_normal(heads).astype(np.float32)
    scale = float(np.float32(1 / np.sqrt(head_dim)))
    # Skipped future scores are uninitialized in production. Poison them to
    # prove the mask excludes them before normalization and value aggregation.
    scores = np.full((heads, tokens, seq), np.nan, np.float32)
    values = np.empty((tokens, heads, kv_rank), np.float32)
    query_ptr, _ = _upload(query, runtime)
    keys_ptr, _ = _upload(keys, runtime)
    sinks_ptr, _ = _upload(sinks, runtime)
    scores_ptr, _ = _upload(scores, runtime)
    values_ptr, _ = _upload(values, runtime)
    strided_attention(get_rocblas(), query_ptr, keys_ptr, scores_ptr, values_ptr, sinks_ptr,
                      tokens, heads, head_dim, kv_rank, seq, pos0, ring, ring, scale, runtime=runtime)
    actual = _download(values_ptr, values.shape, np.float32, runtime)
    probabilities = _download(scores_ptr, scores.shape, np.float32, runtime)
    physical = np.arange(seq)
    absolute = end - 1 - (end - 1 - physical) % ring if ring and end > ring else physical
    for j, pos in enumerate(range(pos0, end)):
        valid = (absolute <= pos) & ((pos - absolute < ring) if ring else True)
        assert np.isfinite(probabilities[:, j]).all() and not probabilities[:, j, ~valid].any()
        active = keys[valid]
        expected = mla_attend(query[j], active, active[:, :kv_rank], sinks, np.float32(scale))
        np.testing.assert_allclose(actual[j], expected, rtol=3e-5, atol=3e-5)
    _release(runtime, query_ptr, keys_ptr, sinks_ptr, scores_ptr, values_ptr)


def test_copy_rows_and_gate_mul_match_reference():
    from hipengine.kernels.cpu_reference.hy4 import sigmoid
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_copy_rows, hy4_gate_mul
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    rows, src_stride, width = 70, 256, 192
    src = rng.standard_normal((rows, src_stride), dtype=np.float32)
    dst = np.full((rows, width + 8), np.nan, dtype=np.float32)
    src_ptr, _ = _upload(src, runtime)
    dst_ptr, _ = _upload(dst, runtime)
    # The slice is the first 192 floats of every 256-float row, like q[..., :-rope].
    hy4_copy_rows(src_ptr, src_stride, dst_ptr, width + 8, rows, width, runtime=runtime)
    actual = _download(dst_ptr, dst.shape, np.float32, runtime)
    np.testing.assert_array_equal(actual[:, :width].view("u4"), src[:, :width].view("u4"))
    assert np.isnan(actual[:, width:]).all()

    gate = (rng.standard_normal((rows, 16)) * 4).astype(np.float32)
    x = rng.standard_normal((rows, 16), dtype=np.float32)
    gate_ptr, _ = _upload(gate, runtime)
    x_ptr, _ = _upload(x, runtime)
    hy4_gate_mul(x_ptr, gate_ptr, x_ptr, x.size, runtime=runtime)
    np.testing.assert_allclose(_download(x_ptr, x.shape, np.float32, runtime), x * sigmoid(gate),
                               rtol=2e-6, atol=2e-6)
    _release(runtime, src_ptr, dst_ptr, gate_ptr, x_ptr)


# ------------------------------------------- fused residual + hyper-connection gate

@pytest.mark.parametrize("tokens,alias", [(1, False), (1, True), (2, True), (32, False)])
@pytest.mark.parametrize("mode", [0, 1])
def test_fused_hc_gate_matches_residual_then_mix(tokens, alias, mode):
    from hipengine.kernels.cpu_reference.hy4 import rms, sigmoid
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_hc_gate
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    hidden, hc = 3072, 4
    x = rng.standard_normal((tokens, hc, hidden), dtype=np.float32)
    out = rng.standard_normal((tokens, hidden), dtype=np.float32)
    post_prev = rng.uniform(-1, 3, (tokens, hc)).astype(np.float32)
    norm_prev = rng.uniform(.5, 1.5, hidden).astype(np.float32)
    mix_out = 2 * hc if mode == 0 else hc
    fn = (rng.standard_normal((mix_out, hc * hidden)) * .05).astype(np.float32)
    scale = rng.uniform(.5, 2, 2 if mode == 0 else 1).astype(np.float32)
    base = rng.standard_normal(mix_out).astype(np.float32)
    stream_norm = rng.uniform(.5, 1.5, hidden).astype(np.float32)
    updated = x + rms(out, 1e-5, norm_prev)[:, None, :] * post_prev[..., None]
    flat = updated.reshape(tokens, hc * hidden)
    mixes = np.einsum("ij,...j->...i", fn, rms(flat, 1e-5))
    if mode == 0:
        gates = sigmoid(mixes.reshape(tokens, 2, hc) * scale[:, None] + base.reshape(2, hc))
        pre, expected_post = gates[:, 0] + 1e-6, gates[:, 1] * 2. + 1e-6
    else:
        pre, expected_post = sigmoid(mixes * scale + base) + 1e-6, None
    expected_y = rms(np.sum(updated * pre[:, :, None], axis=1), 1e-5, stream_norm)
    ptrs = [_upload(a, runtime)[0] for a in (x, out, post_prev, norm_prev, fn, scale, base, stream_norm)]
    y = np.full((tokens, hidden), np.nan, np.float32)
    post = np.full((tokens, hc), np.nan, np.float32)
    y_ptr, _ = _upload(y, runtime)
    post_ptr = ptrs[2] if alias else _upload(post, runtime)[0]
    x_ptr = ptrs[0]
    hy4_hc_gate(x_ptr, ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7], y_ptr, post_ptr,
                tokens, hidden, hc, mode, 1e-5, 1e-6, 2., runtime=runtime)
    np.testing.assert_allclose(_download(x_ptr, x.shape, np.float32, runtime), updated, rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(_download(y_ptr, y.shape, np.float32, runtime), expected_y, rtol=2e-5, atol=1e-4)
    actual_post = _download(post_ptr, post.shape, np.float32, runtime)
    if mode == 0:
        np.testing.assert_allclose(actual_post, expected_post, rtol=2e-5, atol=2e-6)
    else:
        np.testing.assert_array_equal(actual_post, post_prev if alias else post)
    _release(runtime, *ptrs, y_ptr)
    if not alias:
        _release(runtime, post_ptr)


@pytest.mark.parametrize("tokens", [1, 9, 70])
def test_hc_gate_adds_two_residuals_and_packs_its_result(tokens):
    """The same bits as adding them first and staging the FP32 result afterwards."""
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import dense_scratch_bytes, dense_stage, row_pitch
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_add, hy4_hc_gate

    runtime, rng, hidden, hc, pitch = get_hip_runtime(), _rng(), 3072, 4, row_pitch(tokens) + 64
    draw = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
    streams, out, more, post = draw(tokens, hc, hidden), draw(tokens, hidden), draw(tokens, hidden), draw(tokens, hc)
    weights = [_upload(a, runtime)[0] for a in (draw(2 * hc, hc * hidden) * .05, draw(2), draw(2 * hc), draw(hidden) * 900)]
    norm, first, second, before = (_upload(a, runtime)[0] for a in (draw(hidden), out, more, post))
    results, pointers = [], [*weights, norm, first, second, before]
    size = dense_scratch_bytes(row_pitch(tokens), 1, hidden)
    for fused in (False, True):
        x, y, after = (_upload(a, runtime)[0] for a in (streams, np.full_like(out, np.nan), np.full_like(post, np.nan)))
        packed, scale = (_upload(np.full(n, np.nan, t), runtime)[0] for n, t in ((pitch * hidden, np.float16), (tokens, np.float32)))
        args = (weights[0], weights[1], weights[2], weights[3])
        if fused:
            hy4_hc_gate(x, first, before, norm, *args, 0, after, tokens, hidden, hc, 0, 1e-5, 1e-6, 2., more=second,
                        packed=packed, packed_scale=scale, pitch=pitch, runtime=runtime)
            apart = pitch
        else:
            total = _upload(np.empty_like(out), runtime)[0]
            pointers.append(total)
            hy4_add(first, second, total, tokens * hidden, runtime=runtime)
            hy4_hc_gate(x, total, before, norm, *args, y, after, tokens, hidden, hc, 0, 1e-5, 1e-6, 2., runtime=runtime)
            assert size <= pitch * hidden * 2
            dense_stage(y, packed, scale, tokens, hidden, runtime=runtime)
            apart = row_pitch(tokens)
        blocks = _download(packed, (pitch * hidden,), np.uint16, runtime)[:apart * hidden].reshape(-1, apart, 16)
        results.append((blocks[:, :tokens], *(_download(p, a.shape, np.float32, runtime) for p, a in (
            (x, streams), (after, post))), _download(scale, (tokens,), np.float32, runtime)))
        if fused:
            assert np.isnan(_download(y, out.shape, np.float32, runtime)).all()
        pointers += x, y, after, packed, scale
    for plain, fused in zip(*results, strict=True):
        np.testing.assert_array_equal(fused, plain)
    _release(runtime, *pointers)


@pytest.mark.parametrize("halves", [1, 2, 3])
def test_hc_gate_with_fp16_streams_matches_float64(halves):
    from hipengine.kernels.cpu_reference.hy4 import rms, sigmoid
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_hc_gate

    runtime, rng, tokens, hidden, hc = get_hip_runtime(), _rng(), 40, 3072, 4
    draw = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
    streams, out, post, norm = draw(tokens, hc, hidden) * 9, draw(tokens, hidden), draw(tokens, hc), draw(hidden)
    fn, scale, base, stream_norm = draw(2 * hc, hc * hidden) * .05, draw(2), draw(2 * hc), draw(hidden)
    held = streams.copy()
    if halves & 1:  # In the first half of each token's place; the rest must not matter.
        held[:] = np.nan
        held.reshape(tokens, -1).view(np.float16)[:, :hc * hidden] = streams.reshape(tokens, -1)
    x, *inputs = (_upload(a, runtime)[0] for a in (held, out, post, norm, fn, scale, base, stream_norm))
    y, after = (_upload(np.empty_like(a), runtime)[0] for a in (out, post))
    hy4_hc_gate(x, *inputs, y, after, tokens, hidden, hc, 0, 1e-5, 1e-6, 2., halves=halves, runtime=runtime)
    updated = streams + rms(out.astype(np.float64), 1e-5, norm)[:, None] * post[..., None]
    mixes = np.einsum("ij,tj->ti", fn, rms(updated.reshape(tokens, -1), 1e-5)).reshape(tokens, 2, hc)
    gates = sigmoid(mixes * scale[:, None] + base.reshape(2, hc)) * [[1.], [2.]] + 1e-6
    want = rms(np.sum(updated * gates[:, 0, :, None], 1), 1e-5, stream_norm)
    got = _download(x, streams.shape, np.float32, runtime)
    if halves & 2:
        got = got.reshape(tokens, -1).view(np.float16)[:, :hc * hidden].reshape(streams.shape).astype(np.float64)
    for value, expected in ((got, updated), (_download(y, out.shape, np.float32, runtime), want),
                            (_download(after, post.shape, np.float32, runtime), gates[:, 1])):
        assert np.linalg.norm(value - expected) < 5e-4 * np.linalg.norm(expected)
    _release(runtime, x, *inputs, y, after)


def test_fused_hc_gate_first_block_has_no_residual():
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_hc_gate
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    hidden, hc = 3072, 4
    x = rng.standard_normal((1, hc, hidden), dtype=np.float32)
    fn = np.zeros((2 * hc, hc * hidden), np.float32)  # zero mixes give sigmoid(0) == 1/2 gates
    ptrs = [_upload(a, runtime)[0] for a in (x, fn, np.ones(2, np.float32), np.zeros(2 * hc, np.float32),
                                            np.ones(hidden, np.float32))]
    y_ptr, _ = _upload(np.zeros((1, hidden), np.float32), runtime)
    post_ptr, _ = _upload(np.zeros((1, hc), np.float32), runtime)
    hy4_hc_gate(ptrs[0], 0, 0, 0, ptrs[1], ptrs[2], ptrs[3], ptrs[4], y_ptr, post_ptr, 1, hidden, hc, 0, 1e-5,
                1e-6, 2., runtime=runtime)
    # With every mix output zero the gates are exactly one half.
    np.testing.assert_allclose(_download(post_ptr, (1, hc), np.float32, runtime), 1. + 1e-6, rtol=1e-6)
    np.testing.assert_array_equal(_download(ptrs[0], x.shape, np.float32, runtime).view("u4"), x.view("u4"))
    _release(runtime, *ptrs, y_ptr, post_ptr)


# ------------------------------------------------------------- FP32 router GEMV

@pytest.mark.parametrize("rows,n", [(1, 16), (1, 511), (1, 512), (2, 511), (2, 512), (5, 509), (5, 512), (32, 512)])
def test_f32_gemv_matches_einsum(rows, n):
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_f32_gemv
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    k = 3072
    x = rng.standard_normal((rows, k), dtype=np.float32)
    w = (rng.standard_normal((n, k)) * .02).astype(np.float32)
    expected = np.einsum("ij,tj->ti", w, x, dtype=np.float64)
    x_ptr, w_ptr, out_ptr = (_upload(a, runtime)[0] for a in (x, w, np.full((rows, n), np.nan, np.float32)))
    hy4_f32_gemv(x_ptr, w_ptr, out_ptr, rows, k, n, runtime=runtime)
    np.testing.assert_allclose(_download(out_ptr, (rows, n), np.float32, runtime), expected, rtol=2e-5, atol=2e-5)
    _release(runtime, x_ptr, w_ptr, out_ptr)


@pytest.mark.parametrize('count', [1, 7, 31, 32, 33, 4096])
def test_sparse_history_score_precision(count):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_sparse_history

    rt, rng = get_hip_runtime(), _rng()
    pos = 2048
    groups = (pos + count - 1) // 4
    q = rng.standard_normal((count, 16, 128), dtype=np.float32)
    w = rng.standard_normal((count, 16), dtype=np.float32)
    pools = rng.standard_normal((groups, 128), dtype=np.float32)
    ptrs = []
    try:
        for array in (q, w, pools, np.full((count, groups), np.nan, np.float32), np.zeros((count, groups), np.int32)):
            ptrs.append(_upload(array, rt)[0])
        hy4_sparse_history(*ptrs, pos, count, runtime=rt)
        got = _download(ptrs[3], (count, groups), np.float32, rt)
        ref = np.empty_like(got, dtype=np.float64)
        p = pools.astype(np.float64).T
        for first in range(0, count, 32):
            sl = slice(first, first + 32)
            dots = q[sl].astype(np.float64) @ p
            ref[sl] = (np.maximum(0, dots) * w[sl, :, None]).sum(axis=1)
        live = np.arange(groups) < (pos + np.arange(count)[:, None]) // 4
        assert np.isfinite(got[live]).all() and np.isnan(got[~live]).all()
        delta = got[live] - ref[live]
        error = np.linalg.norm(delta) / np.linalg.norm(ref[live])
        print(count, 'relative L2', error, 'max abs', np.max(np.abs(delta)))
        assert error <= 1e-5
    finally:
        _release(rt, *ptrs)


@pytest.mark.parametrize('pos,count', [(2047, 5), (2048, 1), (3127, 7), (8702, 1), (16383, 1), (16385, 1), (16390, 7),
                                       (40001, 3), (131071, 1), (131072, 1), (131070, 7), (147457, 1), (262143, 3),
                                       (600001, 2), ((1 << 20) - 1, 1), (1500001, 3)])
def test_sparse_history_selection(pos, count):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.cpu_reference.hy4 import selected_positions
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_sparse_history, hy4_sparse_mask, hy4_sparse_gather

    rt, rng = get_hip_runtime(), _rng()
    groups = (pos + count - 1) // 4
    q = rng.standard_normal((count, 16, 128), dtype=np.float32)
    weights = rng.standard_normal((count, 16), dtype=np.float32)
    pools = rng.standard_normal((groups, 128), dtype=np.float32)
    if count > 1:
        weights[-1] = 0  # all scores tie; lower group indices must win
    seq = pos + count
    allocations = []

    def put(x):
        ptr = _upload(x, rt)[0]
        allocations.append(ptr)
        return ptr

    try:
        scores = put(np.zeros((count, groups), np.float32))
        active = put(np.full((count, groups), -1, np.int32))
        hy4_sparse_history(put(q), put(weights), put(pools), scores, active, pos, count, runtime=rt)
        got = _download(active, (count, groups), np.int32, rt)
        logits = put(np.ones((2, count, seq), np.float32))
        hy4_sparse_mask(logits, active, pos, count, 2, runtime=rt)
        masked = _download(logits, (2, count, seq), np.float32, rt)
        for t in range(count):
            expected = np.arange(seq)[selected_positions(pos + t, 4, 2048, pools.astype(np.float64),
                                                        q[t].astype(np.float64), weights[t].astype(np.float64))]
            mask = np.zeros(seq, bool)
            mask[expected] = True
            np.testing.assert_array_equal(np.isfinite(masked[:, t]), np.tile(mask, (2, 1)))
            if pos + t >= 2048:
                np.testing.assert_array_equal(got[t, :511], expected[:2044:4] // 4)
            if count == 1:
                keys = rng.standard_normal((seq, 576), dtype=np.float32)
                out = put(np.full((2048, 576), np.nan, np.float32))
                hy4_sparse_gather(put(keys), active, out, pos, runtime=rt)
                rows = _download(out, (2048, 576), np.float32, rt)
                np.testing.assert_array_equal(rows[:len(expected)], keys[expected])
                assert np.isnan(rows[len(expected):]).all()
    finally:
        _release(rt, *allocations)


@pytest.mark.parametrize('tokens', [1, 7, 31, 32, 33, 4096])
def test_sparse_products(tokens):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.cpu_reference.hy4 import mla_attend
    from hipengine.kernels.hip_gfx1151.attention.hy4_value import half_values, sparse_products, wmma_scores
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_sink_softmax_rows
    from hipengine.runtime.hy4_attention import strided_attention

    rt, rng = get_hip_runtime(), _rng()
    pos = 16387
    keys = rng.standard_normal((pos + tokens, 576), dtype=np.float32)
    q = rng.standard_normal((tokens, 32, 576), dtype=np.float32)
    sinks = rng.standard_normal(32, dtype=np.float32)
    sinks[0] = 10
    groups = np.full((tokens, 517), -1, np.int32)
    for t in range(tokens):
        groups[t, :511] = rng.choice((pos + t) // 4, 511, replace=False)
    ptrs = []
    try:
        for array in (q, keys, sinks, groups):
            ptrs.append(_upload(array, rt)[0])
        query, cache, sink, active = ptrs
        ptrs.append(rt.malloc(tokens * 32 * 2048 * 4))
        ptrs.append(rt.malloc(tokens * 32 * 512 * 4))
        scores, out = ptrs[-2:]
        if tokens == 1:  # Single-token decode normally uses its own fused kernel.
            sparse_products(query, cache, scores, active, tokens, pos, groups.shape[1], runtime=rt)
            hy4_sink_softmax_rows(scores, sink, tokens, 32, 2048, pos, 0, 0, 1 / 16, runtime=rt)
            sparse_products(scores, cache, out, active, tokens, pos, groups.shape[1], value=True, runtime=rt)
        else:
            strided_attention(None, query, cache, scores, out, sink, tokens, 32, 576, 512, pos + tokens,
                              pos, 0, 0, 1 / 16, runtime=rt, score_product=wmma_scores, value_product=half_values,
                              active=active, active_stride=groups.shape[1])
        got = _download(out, (tokens, 32, 512), np.float32, rt)
        assert np.isfinite(got).all()
        for t in sorted({0, tokens // 2, *range(max(0, tokens - 4), tokens)}):
            selected = (groups[t, :511, None] * 4 + np.arange(4)).ravel()
            ids = np.r_[selected, np.arange((pos + t) // 4 * 4, pos + t + 1)]
            k = keys[ids].astype(np.float64)
            ref = mla_attend(q[t].astype(np.float64), k, k[:, :512], sinks.astype(np.float64), 1 / 16)
            delta = got[t] - ref
            rel = np.linalg.norm(delta) / np.linalg.norm(ref)
            print(tokens, t, 'relative L2', rel, 'max abs', np.max(np.abs(delta)))
            assert rel <= 2e-3
    finally:
        _release(rt, *ptrs)


# ------------------------------------------------------ fused single-token attention

@pytest.mark.parametrize("pos,window,rows", [(0, 0, 300), (37, 0, 300), (7, 64, 64), (700, 64, 64), (63, 64, 64),
                                            (510, 512, 512), (511, 512, 512), (512, 512, 512),
                                            (1773, 512, 512), (1023, 511, 512), (512, 512, 513),
                                            (512, 0, 513), (2047, 0, 2048), (3101, 512, 1024)])
def test_decode_attention_matches_reference(pos, window, rows):
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_decode_attention
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = _rng()
    heads, head_dim, kv_rank = (7, 576, 512) if rows >= 512 else (7, 192, 128)
    seq = min(pos + 1, rows) if window else pos + 1
    query = rng.standard_normal((heads, head_dim), dtype=np.float32)
    keys = rng.standard_normal((rows, head_dim), dtype=np.float32)
    sinks = rng.standard_normal(heads).astype(np.float32)
    scale = np.float32(1 / np.sqrt(head_dim))
    ptr, q_ptr, s_ptr, v_ptr = (_upload(a, runtime)[0] for a in (
        keys, query, sinks, np.full((heads, kv_rank), np.nan, np.float32)))
    hy4_decode_attention(q_ptr, ptr, s_ptr, v_ptr, heads, seq, pos, window, rows if window else 0, kv_rank,
                         head_dim, float(scale), runtime=runtime)
    actual = _download(v_ptr, (heads, kv_rank), np.float32, runtime)
    wrapped = window and pos >= rows
    for h in range(heads):
        active = [s for s in range(seq)
                  if ((pos - (pos - s) % rows) if wrapped else s) <= pos
                  and (not window or pos - ((pos - (pos - s) % rows) if wrapped else s) < window)]
        # Reference sink attention written for any key count, including the single key at position 0.
        chosen = keys[active].astype(np.float64)
        scores = (query[h].astype(np.float64) @ chosen.T) * scale
        maximum = max(float(scores.max()), float(sinks[h]))
        probabilities = np.exp(scores - maximum)
        expected = (probabilities @ chosen[:, :kv_rank]) / (probabilities.sum() + np.exp(sinks[h] - maximum))
        np.testing.assert_allclose(actual[h], expected, rtol=3e-5, atol=3e-5)
    _release(runtime, ptr, q_ptr, s_ptr, v_ptr)
