"""Check the one-wave Q4_K gate/up kernel against its parent and a CPU oracle."""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_gemv as q4
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests.test_gpu_qwen4exp_q5k_grouped_row4 import bf16, f32


def _hip_available():
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        return False
    return True


@pytest.mark.skipif(not _hip_available(), reason='HIP unavailable')
def test_fixed_q4_gate_decode_matches_parent_and_cpu():
    rt = get_hip_runtime()
    rng = np.random.default_rng(551)
    allocations = []

    def weights():
        raw = rng.integers(0, 256, (3, 512, 8, 144), dtype=np.uint8)
        d = rng.uniform(0.0002, 0.004, (3, 512, 8, 2)).astype(np.float16)
        raw[..., :4] = d.view(np.uint8)
        return raw.reshape(3, 512, -1)

    def upload(host):
        dev = malloc(host.nbytes, runtime=rt)
        allocations.append(dev)
        copy_host_to_device(dev, host_array_ptr(host), runtime=rt)
        return dev

    gate, up = weights(), weights()
    x = bf16(rng.normal(0, 0.1, (1, 2048)))
    selected = np.array([2, 0, 1, 0, 2, 1, -1, 256], np.int64)
    sentinel = np.full((8, 512), 0x7FC1, np.uint16)
    try:
        dx, ds, dg, du = map(upload, (x, selected, gate, up))
        results = []
        for fn in (q4.gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out,
                   q4.gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out):
            dy = upload(sentinel)
            fn(dx.ptr, ds.ptr, dg.ptr, du.ptr, dy.ptr, 1, 8, 256, 2048, 512, runtime=rt)
            rt.device_synchronize()
            got = np.empty_like(sentinel)
            copy_device_to_host(host_array_ptr(got), dy, runtime=rt)
            results.append(got)
        np.testing.assert_array_equal(*results)
        np.testing.assert_array_equal(results[1][6:], sentinel[6:])
        a, b = [f32(bf16(np.stack([
            dequantize_gguf_data(raw[i], GGMLQuantizationType.Q4_K).astype(np.float64) @ f32(x[0])
            for i in selected[:6]]))) for raw in (gate, up)]
        want = f32(bf16(a / (1.0 + np.exp(-a)) * b)).astype(np.float64)
        actual = f32(results[1][:6]).astype(np.float64)
        np.testing.assert_allclose(actual, want, atol=0.005, rtol=0.01)
        p = want - np.logaddexp.reduce(want, axis=1, keepdims=True)
        q = actual - np.logaddexp.reduce(actual, axis=1, keepdims=True)
        assert np.max(np.sum(np.exp(p) * (p - q), axis=1)) <= 0.05
        assert np.mean(actual.argmax(axis=1) == want.argmax(axis=1)) >= 0.9
    finally:
        for dev in reversed(allocations):
            free(dev, runtime=rt)


def test_fixed_q4_gate_decode_rejects_other_geometry_before_launch():
    with pytest.raises(ValueError, match='fixed Q4_K'):
        q4.gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out(
            1, 2, 3, 4, 5, 1, 8, 256, 4096, 512)
