"""Experts on the CPU against the GPU kernels they stand in for."""

import ctypes

import numpy as np
import pytest

from hipengine.kernels.host_x86.mxfp4_experts import HostExperts, flip_down, host_supports_experts

pytestmark = pytest.mark.skipif(not host_supports_experts(), reason='needs an x86 host with AVX2')


@pytest.mark.parametrize('latent, hidden, tokens, threads', [
    (128, 256, 1, 1), (256, 512, 3, 4), (768, 4096, 1, 16), (768, 4096, 2, 7), (768, 4096, 8, 16),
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
