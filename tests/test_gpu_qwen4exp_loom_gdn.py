"""Check chunked GDN against an independent float64 recurrence."""
from functools import partial

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.kernels.hip_gfx1100.linear_attn import loom_gdn
from tests.test_gpu_qwen4exp_gdn_rowsplit_prefill import _run


def _reference(host, state):
    x, gate, alpha, beta, bias, a, norm = host
    state = state.astype(np.float64)
    out = np.empty((len(x), 32, 128), np.float64)
    for i, row in enumerate(x.reshape(-1, 64, 128)):
        qk = row[:32].astype(np.float64)
        qk /= np.sqrt(np.sum(qk * qk, axis=1, keepdims=True) + 1e-6)
        q, k = (np.tile(t, (2, 1)) for t in np.split(qk, 2))
        state *= np.exp(a * np.logaddexp(0., alpha[i].astype(np.float64) + bias))[:, None, None]
        delta = (row[32:] - np.einsum('hi,hij->hj', k, state)) / (
            1 + np.exp(-beta[i].astype(np.float64)))[:, None]
        state += k[:, :, None] * delta[:, None, :]
        v = np.einsum('hi,hij->hj', q, state) / np.sqrt(128)
        v /= np.sqrt(np.mean(v * v, axis=1, keepdims=True) + 1e-6)
        out[i] = norm * v / (1 + np.exp(-gate[i].reshape(32, 128).astype(np.float64)))
    return out.reshape(len(x), -1), state


def test_loom_gdn_state_and_tail(hip_test_target_arch):
    if hip_test_target_arch != 'gfx1100' or not find_loom_compiler():
        pytest.skip('requires gfx1100 and loom-compile')
    runtime = get_hip_runtime()
    rng = np.random.default_rng(923)
    workspace = loom_gdn.LoomGDN(backend='hip_gfx1100', runtime=runtime)
    try:
        op = partial(loom_gdn.prefill, workspace=workspace)
        for n in (512, 513, 777, 4096):
            host = [rng.normal(mu, sd, (n, d)).astype('f') for mu, sd, d in (
                (0, .05, 8192), (0, .5, 4096), (-.2, .1, 32), (0, .2, 32))]
            host.extend([rng.normal(-1, .1, 32).astype('f'),
                         -np.exp(rng.normal(-.5, .1, 32)).astype('f'),
                         rng.normal(1, .05, 128).astype('f')])
            state = rng.normal(0, .01, (32, 128, 128)).astype('f')
            expected = _reference(host, state)
            actual = _run(op, host, state, n, 32, None, runtime)
            repeat = _run(op, host, state, n, 32, None, runtime)
            for ref, got, again in zip(expected, actual, repeat):
                np.testing.assert_array_equal(got, again)
                assert np.isfinite(got).all()
                assert np.linalg.norm(got - ref) <= .008 * np.linalg.norm(ref)
    finally:
        workspace.close()
