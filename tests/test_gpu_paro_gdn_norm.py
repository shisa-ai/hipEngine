"""Check per-head FP16 GDN gating against independent FP64 math."""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, malloc
from hipengine.kernels.hip_gfx1100.linear_attn.gdn import qwen35_gdn_prefill_rmsnorm_gate_fp16


@pytest.mark.parametrize('tokens,width', [(1, 128), (7, 127), (33, 129), (512, 128), (5, 64)])
def test_prefill_gate(tokens, width, hip_test_target_arch):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    if hip_test_target_arch != 'gfx1151':
        pytest.skip('PARO wave-local normalization targets gfx1151')
    rt = get_hip_runtime()
    rng = np.random.default_rng(181 + width)
    x = rng.normal(size=(tokens, 32, width)).astype(np.float32)
    x[0, 0] = 0
    gate = rng.normal(size=x.shape).astype(np.float16)
    weight = rng.normal(size=width).astype(np.float32)
    out = np.full_like(gate, np.nan)
    eps = 1e-6
    inputs, z = x.astype(np.float64), gate.astype(np.float64)
    ref = inputs / np.sqrt(np.mean(inputs**2, axis=-1, keepdims=True) + eps)
    ref *= weight * z / (1 + np.exp(-z))
    buffers = []
    try:
        for a in (x, gate, weight, out):
            buf = malloc(a.nbytes, runtime=rt)
            buffers.append(buf)
            copy_host_to_device(buf, a.ctypes.data, a.nbytes, runtime=rt)
        qwen35_gdn_prefill_rmsnorm_gate_fp16(*(b.ptr for b in buffers), eps, *x.shape, runtime=rt)
        copy_device_to_host(out.ctypes.data, buffers[-1], out.nbytes, runtime=rt)
        assert np.isfinite(out).all()
        assert np.linalg.norm((out - ref).ravel()) / np.linalg.norm(ref.ravel()) < 1e-3
    finally:
        for buf in buffers:
            free(buf, runtime=rt)
