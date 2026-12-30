"""GPU tier: fused Glimmer decode glue is bit-identical to the launch chain it
replaces.

Strict parent-parity contract: ``muse_glimmer_qk_norm_rope_kv_append`` equals
bf16_to_f32 x2 -> gguf head-norm partial rotary (256 threads, rotary_dim ==
head_dim) -> f32_to_bf16 x2 -> K/V append, bit for bit, for RoPE tables and
identity (NoPE) tables at several positions.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP = True
except OSError:
    _HIP = False

pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm runtime not available")

N_Q, N_KV, D, MAX_POS = 32, 2, 128, 64


def _bf16(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


@pytest.mark.parametrize("position", [0, 7, 63])
@pytest.mark.parametrize("nope", [False, True])
def test_fused_qk_rope_append_matches_chain(position: int, nope: bool) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_array_to_device,
        free,
        malloc,
    )
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_kv_append,
        muse_glimmer_qk_norm_rope_kv_append,
    )
    from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, f32_to_bf16
    from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
        gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight,
    )

    rt = get_hip_runtime()
    rng = np.random.default_rng(position * 2 + int(nope))
    q_dim, kv_dim = N_Q * D, N_KV * D
    q = _bf16(rng.standard_normal(q_dim) * 3)
    k = _bf16(rng.standard_normal(kv_dim) * 3)
    v = _bf16(rng.standard_normal(kv_dim))
    qw = (rng.random(D) + 0.5).astype(np.float32)
    kw = np.ones(D, dtype=np.float32)
    if nope:
        cos = np.ones((MAX_POS, D), dtype=np.float32)
        sin = np.zeros((MAX_POS, D), dtype=np.float32)
    else:
        ang = rng.random((MAX_POS, D)).astype(np.float32) * 6.0
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    bufs = []

    def up(a):
        b = malloc(a.nbytes, runtime=rt)
        copy_host_array_to_device(b, np.ascontiguousarray(a), runtime=rt)
        bufs.append(b)
        return b

    def zeros(nbytes):
        return up(np.zeros(nbytes, dtype=np.uint8))

    def read(b, n, dtype=np.uint16):
        out = np.empty(n, dtype=dtype)
        rt.device_synchronize()
        copy_device_to_host(out.ctypes.data, b, runtime=rt)
        return out

    try:
        dq, dk, dv = up(q), up(k), up(v)
        dqw, dkw, dcos, dsin = up(qw), up(kw), up(cos), up(sin)
        dpos = up(np.asarray([position], dtype=np.int64))
        # Reference chain.
        qf, kf, qr, kr = zeros(q_dim * 4), zeros(kv_dim * 4), zeros(q_dim * 4), zeros(kv_dim * 4)
        q_ref, k_ref = zeros(q_dim * 2), zeros(kv_dim * 2)
        kc_ref, vc_ref = zeros(MAX_POS * kv_dim * 2), zeros(MAX_POS * kv_dim * 2)
        bf16_to_f32(dq.ptr, qf.ptr, q_dim, runtime=rt)
        bf16_to_f32(dk.ptr, kf.ptr, kv_dim, runtime=rt)
        gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight(
            qf.ptr, kf.ptr, dqw.ptr, dkw.ptr, dcos.ptr, dsin.ptr, dpos.ptr,
            qr.ptr, kr.ptr, 1e-5, 1, N_Q, N_KV, D, D, MAX_POS, runtime=rt,
        )
        f32_to_bf16(qr.ptr, q_ref.ptr, q_dim, runtime=rt)
        f32_to_bf16(kr.ptr, k_ref.ptr, kv_dim, runtime=rt)
        muse_glimmer_kv_append(kc_ref.ptr, k_ref.ptr, dpos.ptr, row_elems=kv_dim, n=kv_dim, runtime=rt)
        muse_glimmer_kv_append(vc_ref.ptr, dv.ptr, dpos.ptr, row_elems=kv_dim, n=kv_dim, runtime=rt)
        # Fused.
        q_out = zeros(q_dim * 2)
        kc, vc = zeros(MAX_POS * kv_dim * 2), zeros(MAX_POS * kv_dim * 2)
        muse_glimmer_qk_norm_rope_kv_append(
            dq.ptr, dk.ptr, dv.ptr, dqw.ptr, dkw.ptr, dcos.ptr, dsin.ptr, dpos.ptr,
            q_out.ptr, kc.ptr, vc.ptr, eps=1e-5, n_q_heads=N_Q, n_kv_heads=N_KV,
            head_dim=D, max_positions=MAX_POS, runtime=rt,
        )
        np.testing.assert_array_equal(read(q_out, q_dim), read(q_ref, q_dim))
        np.testing.assert_array_equal(read(kc, MAX_POS * kv_dim), read(kc_ref, MAX_POS * kv_dim))
        np.testing.assert_array_equal(read(vc, MAX_POS * kv_dim), read(vc_ref, MAX_POS * kv_dim))
    finally:
        for b in bufs:
            free(b, runtime=rt)


@pytest.mark.parametrize("tokens", [2, 5, 8])
@pytest.mark.parametrize("nope", [False, True])
def test_fused_qk_rope_append_multirow_matches_per_row_chain(tokens: int, nope: bool) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_array_to_device,
        free,
        malloc,
    )
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_kv_append,
        muse_glimmer_qk_norm_rope_kv_append,
    )
    from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, f32_to_bf16
    from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
        gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight,
    )

    rt = get_hip_runtime()
    rng = np.random.default_rng(tokens * 3 + int(nope))
    q_dim, kv_dim = N_Q * D, N_KV * D
    q = _bf16(rng.standard_normal(tokens * q_dim) * 3)
    k = _bf16(rng.standard_normal(tokens * kv_dim) * 3)
    v = _bf16(rng.standard_normal(tokens * kv_dim))
    qw = (rng.random(D) + 0.5).astype(np.float32)
    kw = np.ones(D, dtype=np.float32)
    positions = np.asarray([3, 11, 0, 47, 29, 8, 63, 1][:tokens], dtype=np.int64)
    if nope:
        cos = np.ones((MAX_POS, D), dtype=np.float32)
        sin = np.zeros((MAX_POS, D), dtype=np.float32)
    else:
        ang = rng.random((MAX_POS, D)).astype(np.float32) * 6.0
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    bufs = []

    def up(a):
        b = malloc(a.nbytes, runtime=rt)
        copy_host_array_to_device(b, np.ascontiguousarray(a), runtime=rt)
        bufs.append(b)
        return b

    def zeros(nbytes):
        return up(np.zeros(nbytes, dtype=np.uint8))

    def read(b, n, dtype=np.uint16):
        out = np.empty(n, dtype=dtype)
        rt.device_synchronize()
        copy_device_to_host(out.ctypes.data, b, runtime=rt)
        return out

    try:
        dq, dk, dv = up(q), up(k), up(v)
        dqw, dkw, dcos, dsin = up(qw), up(kw), up(cos), up(sin)
        dpos = up(positions)
        # Per-row reference chain, appended into shared caches.
        kc_ref, vc_ref = zeros(MAX_POS * kv_dim * 2), zeros(MAX_POS * kv_dim * 2)
        q_ref_rows = []
        for row in range(tokens):
            pos1 = up(np.asarray([positions[row]], dtype=np.int64))
            qf, kf = zeros(q_dim * 4), zeros(kv_dim * 4)
            qr, kr = zeros(q_dim * 4), zeros(kv_dim * 4)
            q_ref, k_ref = zeros(q_dim * 2), zeros(kv_dim * 2)
            bf16_to_f32(dq.ptr + row * q_dim * 2, qf.ptr, q_dim, runtime=rt)
            bf16_to_f32(dk.ptr + row * kv_dim * 2, kf.ptr, kv_dim, runtime=rt)
            gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight(
                qf.ptr, kf.ptr, dqw.ptr, dkw.ptr, dcos.ptr, dsin.ptr, pos1.ptr,
                qr.ptr, kr.ptr, 1e-5, 1, N_Q, N_KV, D, D, MAX_POS, runtime=rt,
            )
            f32_to_bf16(qr.ptr, q_ref.ptr, q_dim, runtime=rt)
            f32_to_bf16(kr.ptr, k_ref.ptr, kv_dim, runtime=rt)
            muse_glimmer_kv_append(kc_ref.ptr, k_ref.ptr, pos1.ptr, row_elems=kv_dim, n=kv_dim, runtime=rt)
            muse_glimmer_kv_append(vc_ref.ptr, dv.ptr + row * kv_dim * 2, pos1.ptr,
                                   row_elems=kv_dim, n=kv_dim, runtime=rt)
            q_ref_rows.append(read(q_ref, q_dim))
        # Fused multi-row.
        q_out = zeros(tokens * q_dim * 2)
        kc, vc = zeros(MAX_POS * kv_dim * 2), zeros(MAX_POS * kv_dim * 2)
        muse_glimmer_qk_norm_rope_kv_append(
            dq.ptr, dk.ptr, dv.ptr, dqw.ptr, dkw.ptr, dcos.ptr, dsin.ptr, dpos.ptr,
            q_out.ptr, kc.ptr, vc.ptr, eps=1e-5, n_q_heads=N_Q, n_kv_heads=N_KV,
            head_dim=D, max_positions=MAX_POS, tokens=tokens, runtime=rt,
        )
        np.testing.assert_array_equal(read(q_out, tokens * q_dim), np.concatenate(q_ref_rows))
        np.testing.assert_array_equal(read(kc, MAX_POS * kv_dim), read(kc_ref, MAX_POS * kv_dim))
        np.testing.assert_array_equal(read(vc, MAX_POS * kv_dim), read(vc_ref, MAX_POS * kv_dim))
    finally:
        for b in bufs:
            free(b, runtime=rt)


@pytest.mark.parametrize('queries', [0, 32])
@pytest.mark.parametrize('tokens,start,slot', [(1, 0, 0), (7, 31, 2), (16, 48, 17), (17, 47, 0)])
def test_draft_rope_appends_to_reserved_rows(hip_test_target_arch, queries, tokens, start, slot):
    """A cache slide changes the physical slot, never the rotary position."""
    from contextlib import ExitStack
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_qk_norm_rope_kv_append,
    )
    from hipengine.kernels.registry import resolve

    if hip_test_target_arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a Glimmer draft backend')
    append = resolve(backend=f'hip_{hip_test_target_arch}', layer='dflash_head_rmsnorm_rotary',
                     quant='bf16', variant='muse_glimmer_draft_kv')
    rng = np.random.default_rng(start + tokens)
    kv_heads = 8
    stride = kv_heads * D
    with ExitStack() as stack:
        def up(a):
            buf = malloc(a.nbytes)
            stack.callback(free, buf)
            copy_host_array_to_device(buf, np.ascontiguousarray(a))
            return buf

        def read(buf):
            values = np.empty(buf.nbytes // 2, dtype=np.uint16)
            copy_device_to_host(values.ctypes.data, buf)
            return values

        q, k, v = [up(_bf16(rng.standard_normal((tokens, h, D)))) for h in (N_Q, kv_heads, kv_heads)]
        qw, kw = [up(rng.uniform(.3, 1.7, D).astype('f')) for _ in range(2)]
        angles = rng.uniform(-3, 3, (MAX_POS, D)).astype('f')
        cos, sin = up(np.cos(angles)), up(np.sin(angles))
        pos = up(np.arange(start, start + tokens, dtype=np.int64))
        ref_q, dst_q = [up(np.zeros(tokens * N_Q * D, np.uint16)) for _ in range(2)]
        ref_k, ref_v = [up(np.zeros((MAX_POS, stride), np.uint16)) for _ in range(2)]
        args = dict(eps=1e-6, n_kv_heads=kv_heads, head_dim=D, max_positions=MAX_POS, tokens=tokens)
        muse_glimmer_qk_norm_rope_kv_append(
            q.ptr, k.ptr, v.ptr, qw.ptr, kw.ptr, cos.ptr, sin.ptr, pos.ptr,
            ref_q.ptr, ref_k.ptr, ref_v.ptr, n_q_heads=N_Q, **args,
        )
        poison = np.full((slot + tokens + 2, stride), 0x7FC0, np.uint16)
        dst_k, dst_v = up(poison), up(poison)
        offset = slot * stride * 2
        append(q.ptr if queries else 0, k.ptr, v.ptr, qw.ptr if queries else 0, kw.ptr,
               cos.ptr, sin.ptr, dst_q.ptr if queries else 0, dst_k.ptr + offset, dst_v.ptr + offset,
               n_q_heads=queries, position_offset=start, **args)
        for ref, dst in ((ref_k, dst_k), (ref_v, dst_v)):
            expected = poison.copy()
            expected[slot:slot + tokens] = read(ref).reshape(-1, stride)[start:start + tokens]
            np.testing.assert_array_equal(read(dst), expected.ravel())
        if queries:
            np.testing.assert_array_equal(read(dst_q), read(ref_q))
        elif hip_test_target_arch == 'gfx1100' and tokens <= 16:
            batch = resolve(backend='hip_gfx1100', layer='dflash_head_rmsnorm_rotary',
                            quant='bf16', variant='muse_glimmer_draft_keys')
            # Three consecutive input planes feed separate cache allocations.
            sources = _bf16(rng.standard_normal((3, tokens, kv_heads, D)))
            planes, checks = [], []
            for source in sources:
                weight = up(rng.uniform(.3, 1.7, D).astype('f'))
                target = up(poison)
                append(0, up(source).ptr, v.ptr, 0, weight.ptr, cos.ptr, sin.ptr, 0,
                       dst_k.ptr + offset, dst_v.ptr + offset, n_q_heads=0, position_offset=start, **args)
                planes.append((weight.ptr, target.ptr + offset))
                checks.append((target, read(dst_k)))
            batch(up(sources).ptr, planes, cos.ptr, sin.ptr, position_offset=start, **args)
            for target, expected in checks:
                np.testing.assert_array_equal(read(target), expected)


@pytest.mark.parametrize("hidden", [6656, 4096, 300, 9000])
def test_fused_add_rmsnorm_rmsnorm_matches_chain(hidden: int) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_add_rmsnorm_rmsnorm,
    )
    from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import (
        gemma4_add_rmsnorm_scale_bf16,
        gemma4_rmsnorm_f32w_bf16,
    )

    rt = get_hip_runtime()
    rng = np.random.default_rng(hidden)
    branch = _bf16(rng.standard_normal(hidden) * 4)
    resid = _bf16(rng.standard_normal(hidden) * 20)
    w1 = (rng.random(hidden) * 2).astype(np.float32)
    w2 = (rng.random(hidden) + 0.5).astype(np.float32)
    bufs = []

    def up(a):
        b = malloc(a.nbytes, runtime=rt)
        copy_host_array_to_device(b, np.ascontiguousarray(a), runtime=rt)
        bufs.append(b)
        return b

    def read(b):
        out = np.empty(hidden, dtype=np.uint16)
        rt.device_synchronize()
        copy_device_to_host(out.ctypes.data, b, runtime=rt)
        return out

    try:
        db, dr, dw1, dw2 = up(branch), up(resid), up(w1), up(w2)
        z = np.zeros(hidden, dtype=np.uint16)
        r_ref, n_ref, r_out, n_out = up(z), up(z), up(z), up(z)
        gemma4_add_rmsnorm_scale_bf16(db.ptr, dr.ptr, dw1.ptr, 0, r_ref.ptr, 1, hidden, 1e-8, runtime=rt)
        gemma4_rmsnorm_f32w_bf16(r_ref.ptr, dw2.ptr, n_ref.ptr, 1, hidden, 1e-5, runtime=rt)
        muse_glimmer_add_rmsnorm_rmsnorm(
            db.ptr, dr.ptr, dw1.ptr, dw2.ptr, r_out.ptr, n_out.ptr,
            rows=1, hidden_size=hidden, post_eps=1e-8, pre_eps=1e-5, runtime=rt,
        )
        np.testing.assert_array_equal(read(r_out), read(r_ref))
        np.testing.assert_array_equal(read(n_out), read(n_ref))
    finally:
        for b in bufs:
            free(b, runtime=rt)
