"""The recurrence of a prompt in one launch, against float64 and over pieces."""
import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn_heads import qwen4_exp_gdn_heads_prefill
from tests.test_gpu_dflash2_native_forward import _has_gpu

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
K_HEADS, DIM = 16, 128


def _reference(host, state):
    x, gate, alpha, beta, bias, a, norm = (part.astype(np.float64) for part in host)
    state, v_heads = state.astype(np.float64), alpha.shape[1]
    out = np.empty((len(x), v_heads, DIM))
    for i, row in enumerate(x.reshape(len(x), -1, DIM)):
        qk = row[:2 * K_HEADS] / np.sqrt(np.sum(row[:2 * K_HEADS] ** 2, axis=1, keepdims=True) + 1e-6)
        q, k = (part[np.arange(v_heads) % K_HEADS] for part in np.split(qk, 2))
        state *= np.exp(a * np.logaddexp(0.0, alpha[i] + bias))[:, None, None]
        delta = (row[2 * K_HEADS:] - np.einsum("hi,hij->hj", k, state)) / (1 + np.exp(-beta[i]))[:, None]
        state += k[:, :, None] * delta[:, None, :]
        v = np.einsum("hi,hij->hj", q, state) / np.sqrt(DIM)
        v /= np.sqrt(np.mean(v * v, axis=1, keepdims=True) + 1e-6)
        out[i] = norm * v / (1 + np.exp(-gate[i].reshape(v_heads, DIM)))
    return out.reshape(len(x), -1), state


def _operands(rng, rows, v_heads):
    host = [rng.normal(mean, spread, shape) for mean, spread, shape in (
        (0, 0.05, (rows, (2 * K_HEADS + v_heads) * DIM)), (0, 0.5, (rows, v_heads * DIM)), (-0.2, 0.1, (rows, v_heads)),
        (0, 0.2, (rows, v_heads)), (-1, 0.1, v_heads))]
    host += [-np.exp(rng.normal(-0.5, 0.1, v_heads)), rng.normal(1, 0.05, DIM)]
    return [part.astype(np.float32) for part in host], rng.normal(0, 0.01, (v_heads, DIM, DIM)).astype(np.float32)


def _run(host, state, pieces, *, full=True, half=True, pad=0):
    runtime, rows, v_heads = get_hip_runtime(), len(host[0]), host[2].shape[1]
    width, guard = v_heads * DIM, 64
    stride = width + pad
    out, small = np.full(rows * width + guard, 7, np.float32), np.full(rows * stride + guard, 7, np.float16)
    arrays = [*host, state, out, small]
    buffers = [malloc(array.nbytes, runtime=runtime) for array in arrays]
    try:
        for buffer, array in zip(buffers, arrays, strict=True):
            copy_host_to_device(buffer, host_array_ptr(array), runtime=runtime)
        first = 0
        for count in pieces:
            moving = [buffer.ptr + first * array[0].nbytes for buffer, array in zip(buffers[:4], host[:4], strict=True)]
            qwen4_exp_gdn_heads_prefill(
                *moving, *(buffer.ptr for buffer in buffers[4:8]), buffers[8].ptr + first * width * 4 if full else 0,
                count, K_HEADS, v_heads, DIM, DIM, core_f16_ptr=buffers[9].ptr + first * stride * 2 if half else 0,
                f16_stride=stride, runtime=runtime)
            first += count
        assert first == rows
        runtime.device_synchronize()
        got = [np.empty_like(array) for array in (state, out, small)]
        for array, buffer in zip(got, buffers[7:], strict=True):
            copy_device_to_host(host_array_ptr(array), buffer, runtime=runtime)
        assert (got[1][-guard:] == 7).all() and (got[2][-guard:] == 7).all(), "wrote past the rows"
        small = got[2][:-guard].reshape(rows, stride)
        assert (small[:, width:] == 7).all(), "wrote into the padding"
        return got[1][:-guard].reshape(rows, width), small[:, :width], got[0]
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)


@pytest.mark.parametrize("v_heads", [32, 48])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 129, 513])
def test_the_recurrence_matches_float64_and_is_the_same_in_pieces(v_heads, rows):
    host, state = _operands(np.random.default_rng(100 * v_heads + rows), rows, v_heads)
    expected, final = _reference(host, state)
    out, half, after = _run(host, state, [rows])
    assert np.linalg.norm(out - expected) <= 1e-6 * np.linalg.norm(expected)
    assert np.linalg.norm(after - final) <= 1e-6 * np.linalg.norm(final)
    np.testing.assert_array_equal(half, out.astype(np.float16))
    if rows > 1:
        first = max(1, rows // 3)
        for part, whole in zip(_run(host, state, [first, rows - first]), (out, half, after), strict=True):
            np.testing.assert_array_equal(part, whole)


def test_either_output_may_be_left_out():
    host, state = _operands(np.random.default_rng(3), 21, 32)
    out, half, after = _run(host, state, [21])
    only_out, untouched, state_out = _run(host, state, [21], half=False)
    np.testing.assert_array_equal(only_out, out)
    assert (untouched == 7).all()
    untouched, only_half, state_half = _run(host, state, [8, 13], full=False, pad=64)
    np.testing.assert_array_equal(only_half, half)
    assert (untouched == 7).all()
    np.testing.assert_array_equal(state_out, after)
    np.testing.assert_array_equal(state_half, after)
    with pytest.raises(ValueError, match="at least one token"):
        qwen4_exp_gdn_heads_prefill(*(1,) * 9, 0, K_HEADS, 32, DIM, DIM)
