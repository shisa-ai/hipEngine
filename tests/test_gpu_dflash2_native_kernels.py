"""GPU RED tests for the native DFlash2 kernels (grouped dynamic conv, top-16,
candidate selector) against the D0 CPU-reference oracle.

Strict exact/parent-parity RED contract: kernels read BF16 inputs and
accumulate FP32; the CPU oracle runs on the BF16-rounded inputs (same
discipline as ``test_gpu_dflash_dense_wmma.py``) and the two must agree to a small
FP32 tolerance.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.dflash2 import (
    candidate_selector_select,
    grouped_dynamic_convolve,
)


def _has_gpu() -> bool:
    try:  # noqa: SIM105
        from hipengine.core.hip import get_hip_runtime
    except Exception:
        return False
    try:
        get_hip_runtime()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


def _to_bf16_bits(x_f32: np.ndarray) -> np.ndarray:
    bits = x_f32.view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _from_bf16_bits(x_u16: np.ndarray) -> np.ndarray:
    return (x_u16.astype(np.uint32) << 16).view(np.float32)


@pytest.fixture(scope="module")
def _dflash2_lib(hip_test_target_arch):
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import build_dflash2

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        return build_dflash2(load=True, compiler_version=compiler_version)


@pytest.fixture(scope="module")
def _runtime():
    from hipengine.core.hip import get_hip_runtime

    return get_hip_runtime()


def _upload(runtime, bufs, array, dtype=None):
    from hipengine.core.memory import copy_host_to_device, host_array_ptr, malloc

    arr = np.ascontiguousarray(array, dtype=dtype if dtype is not None else array.dtype)
    buf = malloc(arr.nbytes, runtime=runtime)
    bufs.append(buf)
    copy_host_to_device(buf, host_array_ptr(arr), runtime=runtime)
    return buf


def _download(runtime, buf, shape, dtype):
    from hipengine.core.memory import copy_device_to_host, host_array_ptr

    arr = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(arr), buf, runtime=runtime)
    return arr


def _free_all(runtime, bufs):
    from hipengine.core.memory import free

    for buf in reversed(bufs):
        free(buf, runtime=runtime)


# ---------------------------------------------------------------------------
# Grouped dynamic conv
# ---------------------------------------------------------------------------

def test_dflash2_grouped_conv_red(_dflash2_lib, _runtime):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_grouped_conv

    rng = np.random.default_rng(0xDF2A1)
    rows, hidden_size, group_size = 8, 5120, 16
    groups = hidden_size // group_size
    x_f32 = (rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.5)
    # base_kernel (2, hidden); dyn (rows, 2*groups)
    base_f32 = rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.2
    dyn_f32 = rng.standard_normal((rows, 2 * groups), dtype=np.float32) * 0.1
    x_bf = _to_bf16_bits(x_f32)
    base_bf = _to_bf16_bits(base_f32)
    dyn_bf = _to_bf16_bits(dyn_f32)

    # CPU oracle on the BF16-rounded inputs (oracle is rank-3, batch=1).
    oracle = grouped_dynamic_convolve(
        _from_bf16_bits(x_bf)[None],
        _from_bf16_bits(dyn_bf).reshape(1, rows, 2, groups),
        _from_bf16_bits(base_bf),
        group_size,
    )[0]

    bufs = []
    try:
        x_dev = _upload(_runtime, bufs, x_bf)
        dyn_dev = _upload(_runtime, bufs, dyn_bf)
        base_dev = _upload(_runtime, bufs, base_bf)
        out_dev = _upload(_runtime, bufs, np.zeros((rows, hidden_size), np.uint16))
        dflash2_grouped_conv(
            x_dev.ptr, dyn_dev.ptr, base_dev.ptr, out_dev.ptr,
            rows, hidden_size, group_size, library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got = _from_bf16_bits(_download(_runtime, out_dev, (rows, hidden_size), np.uint16))
        oracle_round = _from_bf16_bits(_to_bf16_bits(oracle))
        scale = max(float(np.max(np.abs(oracle_round))), 1.0)
        np.testing.assert_allclose(got, oracle_round, atol=1e-3 * scale, rtol=1e-3)
        # Zero-padded first row: tap-1 must not leak.
        assert np.abs(got[0] - oracle_round[0]).max() <= 1e-3 * scale
    finally:
        _free_all(_runtime, bufs)


@pytest.mark.parametrize("rows", [1, 7, 64])
def test_dflash2_grouped_conv_prepare_finish_red(
    _dflash2_lib,
    _runtime,
    rows,
    monkeypatch: pytest.MonkeyPatch,
):
    """Full prepare+finish against the oracle path (kernel_projection included).

    The native path keeps BF16 between ops: the projection output is BF16 and
    the conv output is BF16.  The oracle models those round-trips so the RED
    contract isolates the conv kernel math (projection reduction order is
    covered separately by test_dflash_dense_wmma).
    """
    from hipengine.kernels.cpu_reference.ops import linear
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_grouped_conv
    from hipengine.kernels.hip_gfx1100.speculative.dflash_drafter import (
        dflash_dense_bf16_to_bf16,
    )

    # The WMMA dense path has a pre-existing rows<16 gfx1151 precision quirk
    # (~0.3% max on a few elements); the naive path is exact.  The conv
    # projection is tiny (5120->1280) and uses the naive path for exact RED.
    monkeypatch.setenv("HIPENGINE_DFLASH_DRAFTER_DENSE", "naive")

    rng = np.random.default_rng(0xDF2A2 + rows)
    hidden_size, group_size = 5120, 16
    groups = hidden_size // group_size
    kernel_size = 2
    # kernel_projection (2*kernel_size*groups, hidden) = (1280, 5120)
    proj_f32 = rng.standard_normal((2 * kernel_size * groups, hidden_size), dtype=np.float32) * 0.05
    base_f32 = rng.standard_normal((kernel_size, kernel_size, hidden_size), dtype=np.float32) * 0.2
    h_f32 = rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.5
    h_bf = _to_bf16_bits(h_f32)
    proj_bf = _to_bf16_bits(proj_f32)
    base_bf = _to_bf16_bits(base_f32)

    # Oracle with native BF16 round-trips.
    hidden_f32 = _from_bf16_bits(h_bf)
    proj_f32 = _from_bf16_bits(proj_bf)
    proj_oracle = linear(hidden_f32, proj_f32)  # (rows, 1280) f32
    proj_oracle_bf = _from_bf16_bits(_to_bf16_bits(proj_oracle))  # bf16 round-trip
    dyn_in = proj_oracle_bf[:, : 2 * groups].reshape(1, rows, 2, groups)
    dyn_out = proj_oracle_bf[:, 2 * groups :].reshape(1, rows, 2, groups)
    oracle_h = grouped_dynamic_convolve(
        hidden_f32[None], dyn_in, _from_bf16_bits(base_bf)[0], group_size
    )[0]
    oracle_h_bf = _from_bf16_bits(_to_bf16_bits(oracle_h))
    oracle_finish = grouped_dynamic_convolve(
        oracle_h_bf[None], dyn_out, _from_bf16_bits(base_bf)[1], group_size
    )[0]

    bufs = []
    try:
        h_dev = _upload(_runtime, bufs, h_bf)
        proj_dev = _upload(_runtime, bufs, proj_bf)
        proj_out = _upload(_runtime, bufs, np.zeros((rows, 2 * kernel_size * groups), np.uint16))
        dflash_dense_bf16_to_bf16(
            h_dev.ptr, proj_dev.ptr, proj_out.ptr, rows, hidden_size,
            2 * kernel_size * groups, runtime=_runtime,
        )
        # input-side conv: base[0], dyn = proj[:, :2*groups] (stride 1280)
        convolved_dev = _upload(_runtime, bufs, np.zeros((rows, hidden_size), np.uint16))
        base_side0 = _upload(_runtime, bufs, base_bf[0].copy())
        dflash2_grouped_conv(
            h_dev.ptr, proj_out.ptr, base_side0.ptr, convolved_dev.ptr,
            rows, hidden_size, group_size,
            dyn_offset=0, dyn_stride=2 * kernel_size * groups,
            library=_dflash2_lib, runtime=_runtime,
        )
        # output-side conv: base[1], dyn = proj[:, 2*groups:] (stride 1280)
        finish_dev = _upload(_runtime, bufs, np.zeros((rows, hidden_size), np.uint16))
        base_side1 = _upload(_runtime, bufs, base_bf[1].copy())
        dflash2_grouped_conv(
            convolved_dev.ptr, proj_out.ptr, base_side1.ptr, finish_dev.ptr,
            rows, hidden_size, group_size,
            dyn_offset=2 * groups, dyn_stride=2 * kernel_size * groups,
            library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got_h = _from_bf16_bits(_download(_runtime, convolved_dev, (rows, hidden_size), np.uint16))
        got_finish = _from_bf16_bits(_download(_runtime, finish_dev, (rows, hidden_size), np.uint16))
        # Kernel outputs round to BF16; round the oracle outputs to match.
        oracle_h_round = _from_bf16_bits(_to_bf16_bits(oracle_h))
        oracle_finish_round = _from_bf16_bits(_to_bf16_bits(oracle_finish))
        scale_h = max(float(np.max(np.abs(oracle_h_round))), 1.0)
        scale_f = max(float(np.max(np.abs(oracle_finish_round))), 1.0)
        np.testing.assert_allclose(got_h, oracle_h_round, atol=1e-3 * scale_h, rtol=1e-3)
        np.testing.assert_allclose(got_finish, oracle_finish_round, atol=1e-3 * scale_f, rtol=1e-3)
    finally:
        _free_all(_runtime, bufs)


# ---------------------------------------------------------------------------
# Top-16 rows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('vocab,top_k', [(4095, 16), (4096, 16), (4097, 16), (248320, 16), (8193, 7)])
def test_top16_preserves_thread_order_on_ties(_dflash2_lib, _runtime, vocab, top_k):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_top16_rows

    rng = np.random.default_rng(31)
    logits = rng.integers(-12, 13, (3, vocab)).astype(np.float32)
    logits[0] = 0
    logits[1, ::256] = 50
    logits[1, -1] = 100
    logits[2, ::7] = -np.inf
    # The original merge consumes each thread's sorted list in thread order.
    ids = np.arange(vocab)
    expected = np.stack([np.lexsort((ids, ids % 256, -row))[:top_k] for row in logits])
    bufs = []
    try:
        src = _upload(_runtime, bufs, logits)
        out = _upload(_runtime, bufs, np.zeros(expected.shape, np.int32))
        values = _upload(_runtime, bufs, np.zeros(expected.shape, np.float32))
        dflash2_top16_rows(src.ptr, out.ptr, values.ptr, len(logits), vocab, top_k,
                           library=_dflash2_lib, runtime=_runtime)
        _runtime.device_synchronize()
        np.testing.assert_array_equal(_download(_runtime, out, expected.shape, np.int32), expected)
        np.testing.assert_array_equal(_download(_runtime, values, expected.shape, np.float32),
                                      np.take_along_axis(logits, expected, axis=1))
    finally:
        _free_all(_runtime, bufs)


@pytest.mark.parametrize('vocab', [4096, 8191, 8192, 8193, 202048, 262144])
def test_bf16_candidates_preserve_ties_across_chunks(hip_test_target_arch, _dflash2_lib, _runtime, vocab):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('requires the gfx1100 compact drafter')
    from hipengine.kernels.registry import resolve

    candidates = resolve(backend='hip_gfx1100', layer='dflash2_selector', quant='bf16', variant='bf16_candidates')
    rng = np.random.default_rng(3427)
    rows, width, rank = 5, 256, 8
    x = rng.integers(-4, 5, (rows, vocab)).astype('f')
    x[0, 253::256] = 15
    x[1] = -0.
    x[1, ::512] = 0.
    x[2, ::3] = -np.inf
    x[2, 1::7] = np.nan
    x[4, -16:] = 11
    x[3] = -np.inf
    x[3, -9:] = 1
    ids = np.arange(vocab)
    expected = np.full((rows, 16), np.iinfo(np.int32).max, np.int32)
    unary = np.full((rows, 16), -np.finfo('f').max, 'f')
    for i, row in enumerate(x):
        live = ids[row > -np.finfo('f').max]
        best = live[np.lexsort((live, live % 256, -row[live]))[:16]]
        expected[i, :len(best)] = best
        unary[i, :len(best)] = row[best]
    bufs = []
    try:
        def upload(a):
            return _upload(_runtime, bufs, a)

        h, w = [_to_bf16_bits(rng.normal(size=(n, width)).astype('f')) for n in (rows, rank)]
        out = upload(np.zeros_like(expected))
        scores = upload(np.zeros_like(unary))
        projection = upload(np.zeros((rows, rank), 'f'))
        scratch = upload(np.full(rows * ((vocab + 8191) // 8192) * 16, -1, np.int32))
        candidates(upload(_to_bf16_bits(x)).ptr, upload(h).ptr, upload(w).ptr, out.ptr, scores.ptr,
                   projection.ptr, scratch.ptr, rows, vocab, width, rank, library=_dflash2_lib, runtime=_runtime)
        np.testing.assert_array_equal(_download(_runtime, out, expected.shape, np.int32), expected)
        got = _download(_runtime, scores, unary.shape, np.float32)
        np.testing.assert_array_equal(got.view('u4'), unary.view('u4'))
        ref = _from_bf16_bits(h).astype('d') @ _from_bf16_bits(w).astype('d').T
        actual = _download(_runtime, projection, ref.shape, np.float32)
        assert np.linalg.norm(actual - ref) <= 1e-5 * np.linalg.norm(ref)
        # An empty slot must not become a successor or predecessor codebook address.
        from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_transition_scores

        codebook = upload(np.zeros((vocab, rank), 'u2'))
        edges = upload(np.zeros((rows, 16, 16), 'f'))
        dflash2_transition_scores(projection.ptr, out.ptr, scores.ptr, upload(np.zeros(1, 'i')).ptr,
                                  codebook.ptr, codebook.ptr, edges.ptr, rows, rank, 16, runtime=_runtime)
        result = _download(_runtime, edges, (rows, 16, 16), np.float32)
        assert np.isneginf(result[3, :, 9:]).all()
        assert np.isneginf(result[4, 9:, :]).all()
        np.testing.assert_array_equal(result[3, :, :9], 1.)
        np.testing.assert_array_equal(result[4, :9, :], 11.)
    finally:
        _free_all(_runtime, bufs)


def test_dflash2_top16_rows_red(_dflash2_lib, _runtime):
    from hipengine.kernels.cpu_reference.dflash2 import dflash2_topk
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_top16_rows

    rng = np.random.default_rng(0xDF2A3)
    rows, vocab, top_k = 7, 4096, 16
    logits = rng.standard_normal((rows, vocab), dtype=np.float32)
    oracle_vals, oracle_ids = dflash2_topk(logits, top_k)

    bufs = []
    try:
        logits_dev = _upload(_runtime, bufs, np.ascontiguousarray(logits, dtype=np.float32))
        ids_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.int32))
        vals_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_top16_rows(
            logits_dev.ptr, ids_dev.ptr, vals_dev.ptr, rows, vocab, top_k,
            library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got_ids = _download(_runtime, ids_dev, (rows, top_k), np.int32)
        got_vals = _download(_runtime, vals_dev, (rows, top_k), np.float32)
        for r in range(rows):
            assert set(got_ids[r].tolist()) == set(int(i) for i in oracle_ids[r].tolist())
            # values must match descending (order-independent ids, value alignment)
            val_by_id = {int(i): float(v) for i, v in zip(got_ids[r].tolist(), got_vals[r].tolist())}
            for i, v in zip(oracle_ids[r].tolist(), oracle_vals[r].tolist()):
                assert val_by_id[int(i)] == pytest.approx(float(v), rel=1e-6)
    finally:
        _free_all(_runtime, bufs)


# ---------------------------------------------------------------------------
# Sliding-window attention
# ---------------------------------------------------------------------------

def _cpu_sliding_attention(q, k, v, qpos, kpos, *, window, is_causal):
    """Masked GQA attention mirroring dflash2_sliding_attention kernel."""
    b, ql, qh, hd = q.shape
    kv = k.shape[2]
    scale = hd ** -0.5
    groups = qh // kv
    out = np.zeros((b, ql, qh, hd), dtype=np.float32)
    for bi in range(b):
        for qi in range(ql):
            for h in range(qh):
                kvh = h // groups
                scores = np.empty((k.shape[1],), dtype=np.float32)
                for ki in range(k.shape[1]):
                    dist = abs(int(qpos[bi * ql + qi]) - int(kpos[bi * k.shape[1] + ki]))
                    masked = (window > 0 and dist >= window) or (is_causal and int(kpos[bi * k.shape[1] + ki]) > int(qpos[bi * ql + qi]))
                    if masked:
                        scores[ki] = -np.inf
                    else:
                        scores[ki] = float(np.dot(q[bi, qi, h], k[bi, ki, kvh])) * scale
                m = scores.max()
                p = np.exp(scores - m)
                p /= p.sum()
                out[bi, qi, h] = np.sum(p[:, None] * v[bi, :, kvh, :].astype(np.float32), axis=0)
    return out


@pytest.mark.parametrize('length,causal', [(31, True), (129, False), (520, True), (2056, True)])
def test_sliding_attention_h128_matches_full_block_tree(_dflash2_lib, _runtime, length, causal):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_sliding_attention_f32_bf16

    rng = np.random.default_rng(length)
    b, ql, qh, kvh, hd = 2, 8, 4, 2, 128
    q = rng.standard_normal((b, ql, qh, hd), dtype=np.float32)
    k = rng.standard_normal((b, length, kvh, hd), dtype=np.float32)
    v = _to_bf16_bits(rng.standard_normal(k.shape, dtype=np.float32))
    kp = np.arange(b * length, dtype=np.int32).reshape(b, length)
    qp = np.ascontiguousarray(kp[:, -ql:])
    bufs = []
    try:
        inputs = [_upload(_runtime, bufs, x).ptr for x in (q, k, v, qp, kp)]
        out = _upload(_runtime, bufs, np.zeros(q.shape, np.uint16))
        results = []
        for threads in (256, 128):
            dflash2_sliding_attention_f32_bf16(
                *inputs, out.ptr, b, ql, length, qh, kvh, hd, threads=threads,
                sliding_window=min(length - 3, 2048), is_causal=causal,
                library=_dflash2_lib, runtime=_runtime)
            _runtime.device_synchronize()
            results.append(_download(_runtime, out, q.shape, np.uint16))
        np.testing.assert_array_equal(*results)
    finally:
        _free_all(_runtime, bufs)


@pytest.mark.parametrize('length,window,causal', [(8, 2048, True), (129, 126, False), (520, 2048, True), (2056, 2048, True), (2056, 2048, False)])
@pytest.mark.parametrize('heads', [(32, 8), (16, 8), (16, 2)])
def test_window_attention_matches_the_reference(_dflash2_lib, _runtime, length, window, causal, heads):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
        dflash2_sliding_attention_f32_bf16, dflash2_window_attention, dflash2_window_attention_parts_nbytes)

    rng, (qh, kvh) = np.random.default_rng(length), heads
    q = rng.standard_normal((1, 8, qh, 128), dtype=np.float32) * 2
    k = rng.standard_normal((1, length, kvh, 128), dtype=np.float32)
    # The kernel rounds queries and keys to BF16. Rounded ones leave only its own errors.
    q, k = (_from_bf16_bits(_to_bf16_bits(x)) for x in (q, k))
    v = _to_bf16_bits(rng.standard_normal(k.shape, dtype=np.float32))
    kp = np.arange(100, 100 + length, dtype=np.int32)
    bufs, errors = [], []
    try:
        inputs = [_upload(_runtime, bufs, x).ptr for x in (q, k, v, np.ascontiguousarray(kp[-8:]), kp)]
        parts = _upload(_runtime, bufs, np.zeros(dflash2_window_attention_parts_nbytes(length, qh, kvh) // 4, np.float32))
        # Float64, with the mask of every query.
        distance = np.abs(kp[-8:, None] - kp[None])
        masked = (distance >= window) | (causal & (kp[None] > kp[-8:, None]))
        keys, values = (np.repeat(x[0].astype(np.float64), qh // kvh, axis=1) for x in (k, _from_bf16_bits(v)))
        scores = np.einsum('rhd,khd->rhk', q[0].astype(np.float64), keys) / 128 ** 0.5
        scores = np.where(masked[:, None], -np.inf, scores)
        weights = np.exp(scores - scores.max(axis=2, keepdims=True))
        want = np.einsum('rhk,khd->rhd', weights / weights.sum(axis=2, keepdims=True), values)
        for run in ('window', 'plain'):
            out = _upload(_runtime, bufs, np.zeros(q.shape, np.uint16))
            if run == 'window':
                dflash2_window_attention(*inputs, out.ptr, parts.ptr, length, qh, kvh, sliding_window=window,
                                         is_causal=causal, library=_dflash2_lib, runtime=_runtime)
            else:
                dflash2_sliding_attention_f32_bf16(*inputs, out.ptr, 1, 8, length, qh, kvh, 128, sliding_window=window,
                                                   is_causal=causal, library=_dflash2_lib, runtime=_runtime)
            _runtime.device_synchronize()
            got = _from_bf16_bits(_download(_runtime, out, q.shape, np.uint16))[0]
            errors.append(np.sqrt(np.mean((got - want) ** 2)))
        assert errors[0] <= 1.05 * errors[1] and errors[0] < 2e-3 * np.sqrt(np.mean(want ** 2))
    finally:
        _free_all(_runtime, bufs)


def test_dflash2_sliding_attention_red(_dflash2_lib, _runtime):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
        dflash2_sliding_attention_f32_bf16,
    )

    rng = np.random.default_rng(0xDF2A5)
    b, ql, kv_len, qh, kvh, hd = 1, 7, 40, 32, 8, 128
    window = 16
    q = (rng.standard_normal((b, ql, qh, hd), dtype=np.float32) * 0.5)
    k = (rng.standard_normal((b, kv_len, kvh, hd), dtype=np.float32) * 0.5)
    v_f32 = rng.standard_normal((b, kv_len, kvh, hd), dtype=np.float32) * 0.5
    v_bf = _to_bf16_bits(v_f32)
    qpos = np.asarray([20 + i for i in range(ql)], dtype=np.int32)
    kpos = np.arange(kv_len, dtype=np.int32)

    oracle = _cpu_sliding_attention(q, k, v_f32, qpos, kpos, window=window, is_causal=False)
    oracle_round = _from_bf16_bits(_to_bf16_bits(oracle))

    bufs = []
    try:
        q_dev = _upload(_runtime, bufs, np.ascontiguousarray(q, dtype=np.float32))
        k_dev = _upload(_runtime, bufs, np.ascontiguousarray(k, dtype=np.float32))
        v_dev = _upload(_runtime, bufs, v_bf)
        qp_dev = _upload(_runtime, bufs, qpos)
        kp_dev = _upload(_runtime, bufs, kpos)
        out_dev = _upload(_runtime, bufs, np.zeros((b, ql, qh, hd), np.uint16))
        dflash2_sliding_attention_f32_bf16(
            q_dev.ptr, k_dev.ptr, v_dev.ptr, qp_dev.ptr, kp_dev.ptr, out_dev.ptr,
            b, ql, kv_len, qh, kvh, hd,
            sliding_window=window, is_causal=False, library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got = _from_bf16_bits(_download(_runtime, out_dev, (b, ql, qh, hd), np.uint16))
        scale = max(float(np.max(np.abs(oracle_round))), 1.0)
        np.testing.assert_allclose(got, oracle_round, atol=2e-3 * scale, rtol=2e-3)
    finally:
        _free_all(_runtime, bufs)


# ---------------------------------------------------------------------------
# Candidate selector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('top_k,rank', [(1, 1), (7, 33), (15, 255), (16, 256)])
def test_selector_scores_and_first_tie(_dflash2_lib, _runtime, top_k, rank):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_selector

    rows, width, vocab = 7, 32, 64
    rng = np.random.default_rng(17)
    hidden, proj, a, b = [rng.integers(-2, 3, shape).astype(np.float64)
                          for shape in ((rows, width), (rank, width), (vocab, rank), (vocab, rank))]
    ids = np.array([rng.permutation(vocab)[:top_k] for _ in range(rows)], dtype=np.int32)
    unary = rng.integers(-3, 4, (rows, top_k)).astype(np.float32)
    unary[0] = 0
    hidden[0] = 0  # Equal scores: choose candidate zero, not the smallest token ID.
    pred = 5
    anchor = np.array([pred], dtype=np.int32)
    expected, path = [], []
    for h, candidates, values in zip(hidden @ proj.T, ids, unary):
        scores = values + b[candidates] @ (a[pred] * h)
        expected.append(scores)
        pred = candidates[np.argmax(scores)]
        path.append(pred)
    bufs = []
    try:
        def upload(x):
            return _upload(_runtime, bufs, x).ptr

        h, w, ca, cb = [upload(_to_bf16_bits(x.astype(np.float32))) for x in (hidden, proj, a, b)]
        out = _upload(_runtime, bufs, np.zeros(rows, np.int32))
        scores = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_selector(h, w, upload(ids), upload(unary), upload(anchor), ca, cb,
                         upload(np.zeros((rows, rank), np.float32)), out.ptr, scores.ptr,
                         rows, width, rank, top_k, vocab, library=_dflash2_lib, runtime=_runtime)
        np.testing.assert_array_equal(_download(_runtime, out, (rows,), np.int32), path)
        np.testing.assert_array_equal(_download(_runtime, scores, (rows, top_k), np.float32), expected)
    finally:
        _free_all(_runtime, bufs)


def test_dflash2_selector_red(_dflash2_lib, _runtime):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
        dflash2_selector,
        dflash2_top16_rows,
    )

    rng = np.random.default_rng(0xDF2A4)
    rows, hidden_size, rank, top_k, vocab = 7, 5120, 256, 16, 4096
    hidden_f32 = (rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.5)
    hp_f32 = rng.standard_normal((rank, hidden_size), dtype=np.float32) * 0.05
    ca_f32 = rng.standard_normal((vocab, rank), dtype=np.float32) * 0.1
    cb_f32 = rng.standard_normal((vocab, rank), dtype=np.float32) * 0.1
    logits = rng.standard_normal((rows, vocab), dtype=np.float32)
    anchor = np.asarray([rng.integers(0, vocab)], dtype=np.int32)

    hidden_bf = _to_bf16_bits(hidden_f32)
    hp_bf = _to_bf16_bits(hp_f32)
    ca_bf = _to_bf16_bits(ca_f32)
    cb_bf = _to_bf16_bits(cb_f32)

    # Oracle (on bf16-rounded inputs for exact parity; rank-3 batch=1).
    oracle = candidate_selector_select(
        _from_bf16_bits(hidden_bf)[None],
        logits[None],
        anchor.astype(np.int64),
        _from_bf16_bits(ca_bf),
        _from_bf16_bits(cb_bf),
        _from_bf16_bits(hp_bf),
        top_k=top_k,
    )

    bufs = []
    try:
        hidden_dev = _upload(_runtime, bufs, hidden_bf)
        hp_dev = _upload(_runtime, bufs, hp_bf)
        ca_dev = _upload(_runtime, bufs, ca_bf)
        cb_dev = _upload(_runtime, bufs, cb_bf)
        anchor_dev = _upload(_runtime, bufs, anchor)
        logits_dev = _upload(_runtime, bufs, np.ascontiguousarray(logits, dtype=np.float32))
        ids_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.int32))
        vals_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_top16_rows(
            logits_dev.ptr, ids_dev.ptr, vals_dev.ptr, rows, vocab, top_k,
            library=_dflash2_lib, runtime=_runtime,
        )
        h_scratch = _upload(_runtime, bufs, np.zeros((rows, rank), np.float32))
        path_dev = _upload(_runtime, bufs, np.zeros((rows,), np.int32))
        scores_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_selector(
            hidden_dev.ptr, hp_dev.ptr, ids_dev.ptr, vals_dev.ptr, anchor_dev.ptr,
            ca_dev.ptr, cb_dev.ptr, h_scratch.ptr, path_dev.ptr, scores_dev.ptr,
            rows, hidden_size, rank, top_k, vocab,
            library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got_path = _download(_runtime, path_dev, (rows,), np.int32)
        got_scores = _download(_runtime, scores_dev, (rows, top_k), np.float32)
        # Greedy path must match exactly (deterministic argmax chain).
        np.testing.assert_array_equal(got_path, oracle.path[0])
        # Compare each position's best score (order-independent of the
        # candidate table ordering).
        for i in range(rows):
            oracle_best = float(np.max(oracle.scores[0, i]))
            got_best = float(np.max(got_scores[i]))
            assert got_best == pytest.approx(oracle_best, rel=1e-4, abs=1e-3)
    finally:
        _free_all(_runtime, bufs)
