"""Experts on the CPU against the GPU kernels they stand in for."""

import ctypes
import time

import numpy as np
import pytest

from hipengine.kernels.host_x86.mxfp4_experts import HostExperts, flip_down, host_supports_experts

pytestmark = pytest.mark.skipif(not host_supports_experts(), reason='needs an x86 host with AVX2')


@pytest.mark.parametrize('latent, hidden, tokens, threads', [
    (128, 256, 1, 1), (256, 512, 3, 4), (768, 4096, 1, 16), (768, 4096, 2, 7), (768, 4096, 8, 16),
    (768, 4096, 30, 16), (128, 256, 30, 3),
])
def test_cpu_experts_give_the_bits_of_the_gpu(latent, hidden, tokens, threads):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    runtime, rng = get_hip_runtime(), np.random.default_rng(latent + tokens)
    alloc, glue = DeviceAllocator(runtime), NemochonkGlue(arch)
    experts, top_k, clamp = 12, 10, 16.0

    def up(a):
        ptr = alloc.alloc(a.nbytes)
        runtime.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def down(ptr, shape, dtype):
        out = np.empty(shape, dtype)
        runtime.memcpy(out.ctypes.data, ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return out

    w1 = rng.integers(0, 256, (experts, latent // 32, hidden, 16), np.uint8)
    w2 = rng.integers(0, 256, (experts, hidden // 32, latent, 16), np.uint8)
    # Mostly the scales of real experts, and a few at the ends of the range.
    s1 = rng.integers(118, 123, (experts, latent // 32, hidden), np.uint8)
    s2 = rng.integers(112, 120, (experts, hidden // 32, latent), np.uint8)
    s1[:, 0, ::97] = 0
    s2[:, 0, ::89] = 0
    x = rng.normal(size=(tokens, latent)).astype(np.float32)
    bits = (x.view(np.uint32) >> 16).astype(np.uint16)
    ids = np.stack([rng.permutation(experts)[:top_k] for _ in range(tokens)]).astype(np.int32)
    weights = rng.random((tokens, top_k)).astype(np.float32)
    pairs = tokens * top_k
    try:
        mid, out, table = alloc.alloc(pairs * hidden * 2), alloc.alloc(pairs * latent * 4), alloc.alloc(131072)
        glue.init_moe_activation(table, clamp)
        args = up(bits), up(w1), up(s1), up(ids)
        glue.mxfp4_grouped_relu2(*args, mid, tokens, top_k, latent, hidden, clamp)
        glue.mxfp4_grouped_accum(mid, up(w2), up(s2), args[3], up(weights), out, tokens, top_k, hidden, latent)
        activation, expected = down(table, 65536, np.uint16), down(out, (pairs, latent), np.float32)
        middle = down(mid, (pairs, hidden), np.uint16)
    finally:
        alloc.free_all()
    assert .2 < (middle == 0).mean() < .8

    original = w2.copy()
    flip_down(w2.ctypes.data, experts, latent, hidden, pack=True)
    assert not np.array_equal(w2, original)
    bank = tuple(a.ctypes.data for a in (w1, s1, w2, s2))
    cpu = HostExperts(latent=latent, hidden=hidden, top_k=top_k, activation=activation, threads=threads)
    try:
        # A prompt's pairs, grouped by expert.
        order = np.argsort(ids.ravel(), kind='stable').astype(np.int32)
        jobs, start = np.unique(ids.ravel()[order], return_index=True)
        arrays = (jobs.astype(np.int32), np.append(start, pairs).astype(np.int32), (order // top_k).astype(np.int32),
                  weights.ravel()[order])
        mail, got = np.zeros(16, np.uint32), np.full_like(expected, np.nan)
        cpu.submit_pairs(mail.ctypes.data, bank, *arrays, bits.ctypes.data, got.ctypes.data, 7)
        limit = time.monotonic() + 10
        while mail[1] != 7:
            assert time.monotonic() < limit
        np.testing.assert_array_equal(got.view(np.uint32), expected[order].view(np.uint32))
        if tokens <= 8:
            for _ in range(3):
                got = np.full_like(expected, np.nan)
                cpu.compute(bank, ids, weights, bits, tokens, got)
                np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
            # Pairs that the GPU keeps are left alone.
            some = np.where(rng.random(ids.shape) < .5, ids, -1).astype(np.int32)
            got = np.full_like(expected, np.nan)
            cpu.compute(bank, some, weights, bits, tokens, got)
            mine = some.ravel() >= 0
            np.testing.assert_array_equal(got[mine], expected[mine])
            assert np.isnan(got[~mine]).all()
    finally:
        cpu.close()
    flip_down(w2.ctypes.data, experts, latent, hidden, pack=False)
    np.testing.assert_array_equal(w2, original)


def test_cpu_experts_stay_close_to_float64():
    """The operator gate for BF16 inputs with FP32 sums: 8e-3 relative L2 (docs/EXECUTION-PROFILES.md)."""
    latent, hidden, experts, rows, clamp = 768, 4096, 3, 6, 16.0
    rng = np.random.default_rng(5)
    w1 = rng.integers(0, 256, (experts, latent // 32, hidden, 16), np.uint8)
    w2 = rng.integers(0, 256, (experts, hidden // 32, latent, 16), np.uint8)
    s1 = rng.integers(118, 123, (experts, latent // 32, hidden), np.uint8)
    s2 = rng.integers(112, 120, (experts, hidden // 32, latent), np.uint8)
    bits = (rng.normal(size=(rows, latent)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    x = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    weights = rng.random((rows, experts)).astype(np.float32)
    magnitude = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = np.concatenate((magnitude, -magnitude))

    def times(w, s, v):
        """Product with strips of 32 columns: 16 bytes for each row, the lower half first."""
        codes = np.stack((w & 15, w >> 4), -1).reshape(*w.shape[:2], 32)
        matrix = values[codes] * np.exp2(s.astype(np.float64) - 127)[..., None]
        return v @ matrix.transpose(1, 0, 2).reshape(w.shape[1], -1).T

    def relu2(v):
        return np.maximum(clamp * np.tanh(v / clamp), 0) ** 2

    with np.errstate(invalid='ignore', over='ignore'):
        every = (np.arange(1 << 16, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)
        table = relu2(every).astype(np.float32).view(np.uint32)
    activation = ((table + 0x7fff + (table >> 16 & 1)) >> 16).astype(np.uint16)
    expected = np.stack([times(w2[e], s2[e], relu2(times(w1[e], s1[e], x))) * weights[:, e:e + 1].astype(np.float64)
                         for e in range(experts)], 1).reshape(rows * experts, latent)
    flip_down(w2.ctypes.data, experts, latent, hidden, pack=True)
    cpu = HostExperts(latent=latent, hidden=hidden, top_k=experts, activation=activation, threads=4)
    try:
        ids = np.tile(np.arange(experts, dtype=np.int32), (rows, 1))
        got = np.empty((rows * experts, latent), np.float32)
        cpu.compute(tuple(a.ctypes.data for a in (w1, s1, w2, s2)), ids, weights, bits, rows, got)
    finally:
        cpu.close()
    error = np.linalg.norm(got - expected, axis=1) / np.linalg.norm(expected, axis=1)
    print('relative L2', error.max())
    assert error.max() <= 8e-3
