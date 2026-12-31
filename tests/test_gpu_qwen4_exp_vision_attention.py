"""The attention of the Qwen4Exp vision tower, rotated once and then on the matrix units, against float64."""
import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.vision.qwen4_exp_vision import qwen4_exp_vision_rotate_f32
from hipengine.kernels.hip_gfx1151.vision.hy4_vision import attention_scratch_bytes, vision_attention
from tests.test_gpu_dflash2_native_forward import _has_gpu

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
HEADS, DIM = 16, 72


def _reference(qkv, bias, rows, columns):
    x = (qkv.astype(np.float64) + bias).reshape(len(qkv), 3, HEADS, DIM)
    rate = 10000.0 ** (-2.0 * np.arange(18) / 36.0)
    angle = np.concatenate([rows[:, None] * rate, columns[:, None] * rate], axis=1)[:, None]

    def turned(part):
        a, b = part[..., :36], part[..., 36:]
        return np.concatenate([a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)], axis=-1)

    q, k, v = turned(x[:, 0]), turned(x[:, 1]), x[:, 2]
    score = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(DIM)
    weight = np.exp(score - score.max(-1, keepdims=True))
    weight /= weight.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", weight, v).reshape(len(qkv), -1)


@pytest.mark.parametrize("grid", [(2, 2), (2, 6), (8, 8), (6, 22), (16, 16), (2, 66), (30, 34)])
@pytest.mark.parametrize("spread", [0.3, 3.0])
def test_the_attention_matches_float64_at_every_size(grid, spread):
    height, width = grid
    tokens, runtime = height * width, get_hip_runtime()
    rng = np.random.default_rng(tokens)
    qkv = rng.normal(0, spread, (tokens, 3 * HEADS * DIM)).astype(np.float32)
    bias = rng.normal(0, 0.2, 3 * HEADS * DIM).astype(np.float32)
    rows, columns = (part.reshape(-1).astype(np.int32) for part in np.mgrid[:height, :width])
    out, guard = np.full((tokens + 1, HEADS * DIM), 7, np.float32), 64
    turned = np.zeros((3, tokens, HEADS * DIM), np.float32)
    packed = np.full(attention_scratch_bytes(tokens, HEADS, DIM) + guard, 77, np.uint8)
    arrays = (qkv, bias, rows, columns, turned, out, packed)
    buffers = [malloc(array.nbytes, runtime=runtime) for array in arrays]
    try:
        for buffer, array in zip(buffers, arrays, strict=True):
            copy_host_to_device(buffer, host_array_ptr(array), runtime=runtime)
        parts = [buffers[4].ptr + part * turned[0].nbytes for part in range(3)]
        qwen4_exp_vision_rotate_f32(*(buffer.ptr for buffer in buffers[:4]), *parts, tokens, HEADS, runtime=runtime)
        from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
        arch = hip_target_arch_for_backend(resolve_backend("auto"))
        vision_attention(*parts, buffers[5].ptr, buffers[6].ptr, tokens, HEADS, DIM, runtime=runtime, arch=arch)
        runtime.device_synchronize()
        got, behind = np.empty_like(out), np.empty_like(packed)
        for array, buffer in ((got, buffers[5]), (behind, buffers[6])):
            copy_device_to_host(host_array_ptr(array), buffer, runtime=runtime)
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)
    assert (got[tokens:] == 7).all() and (behind[-guard:] == 77).all(), "wrote past its rows"
    expected = _reference(qkv, bias, rows, columns)
    assert np.linalg.norm(got[:tokens] - expected) <= 2e-3 * np.linalg.norm(expected)
