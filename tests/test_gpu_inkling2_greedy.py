"""Guarded greedy decisions must respect NumPy softcap ties and vocabulary limits."""
import ctypes

import numpy as np
import pytest


def test_draft_latent_bias_matches_float64():
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP required')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1100.attention.inkling2_draft import launch_latent

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('RDNA3 required')
    rt = get_hip_runtime()
    for rank in (127, 256, 513):
        x, bias = np.random.default_rng(rank).normal(size=(2, rank)).astype('f')
        expected = np.tanh(x.astype('d') + bias)
        buf = rt.malloc(2 * x.nbytes)
        try:
            rt.memcpy(buf, x.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            rt.memcpy(buf + x.nbytes, bias.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            launch_latent(buf, buf + x.nbytes, rank, target_arch=hip_target_arch_for_backend(backend))
            rt.memcpy(x.ctypes.data, buf, x.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_allclose(x, expected, atol=2e-7, rtol=1e-6)
        finally:
            rt.free(buf)


def test_draft_recurrent_state_matches_float64():
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP required')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1100.attention.inkling2_draft import launch_update

    backend = resolve_backend('auto', execution_device=True)
    if backend not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('RDNA3 required')
    rt = get_hip_runtime()
    rng = np.random.default_rng(491)
    for rank in (127, 256, 513):
        data = rng.normal(size=(5, rank)).astype('f')
        state, gate, candidate, bg, bc = data.astype('d')
        buf = rt.malloc(data.nbytes)
        try:
            rt.memcpy(buf, data.ctypes.data, data.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            for _ in range(7):
                launch_update(buf, buf + rank * 4, buf + rank * 12, rank,
                              target_arch=hip_target_arch_for_backend(backend))
                c = np.tanh(candidate + bc)
                state = c + (state - c) / (1 + np.exp(-gate - bg))
            rt.memcpy(data.ctypes.data, buf, rank * 4, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_allclose(data[0], state, atol=1e-6, rtol=2e-6)
        finally:
            rt.free(buf)


def test_guarded_greedy():
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP required')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import resolve_backend
    from hipengine.kernels.hip_gfx1100.norm.inkling2_residual import launch_greedy

    if resolve_backend('auto', execution_device=True) not in ('hip_gfx1100', 'hip_gfx1151'):
        pytest.skip('RDNA3 required')
    rt = get_hip_runtime()
    x = np.full(520, -1, np.float32)
    x[513:] = 1000
    token = np.empty(1, np.int32)
    inp, scratch = rt.malloc(x.nbytes), rt.malloc(3 * 16 + 4)
    try:
        for i, value in enumerate(np.linspace(.01, 310, 2048, dtype=np.float32)):
            x[0], x[512] = value, np.nextafter(value, np.float32(np.inf))
            x[253] = 20 if i % 2 and value < 15 else -1
            rt.memcpy(inp, x.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            launch_greedy(inp, scratch, 513, 30.)
            rt.memcpy(token.ctypes.data, scratch, 4, HipMemcpyKind.DEVICE_TO_HOST)
            expected = np.argmax(30 * np.tanh(x[:513] / 30))
            if x[253] == 20:
                assert token[0] == expected == 253
            else:
                assert token[0] == -1
                raw = np.empty(513, np.float32)
                rt.memcpy(raw.ctypes.data, inp, raw.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
                assert np.argmax(30 * np.tanh(raw / 30)) == expected
    finally:
        rt.free(inp)
        rt.free(scratch)
