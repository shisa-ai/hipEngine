"""Successive rows of several requests in one GDN launch against each request alone, bit for bit."""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear_attn.conv import (
    qwen4_exp_linear_attn_conv_chains_f32,
    qwen4_exp_linear_attn_conv_decode_indexed_f32,
)
from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
    QWEN4_EXP_GDN_COMMIT_JOB,
    qwen4_exp_gdn_commit_chains_f32,
    qwen4_exp_gdn_prefill_rowsplit_f32,
    qwen4_exp_gdn_rowsplit_chains_f32,
)


def _hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")

K, D, SLOTS, KERNEL = 16, 128, 6, 4
# The slot of each request, and its rows. One is longer than a window of the recurrence and than the history.
CHAINS = ((5, 1), (0, 3), (3, 8), (1, 2))


class _Device:
    def __init__(self):
        self.runtime, self.buffers = get_hip_runtime(), []

    def put(self, array):
        buffer = malloc(array.nbytes, runtime=self.runtime)
        self.buffers.append(buffer)
        copy_host_to_device(buffer, host_array_ptr(array), runtime=self.runtime)
        return buffer

    def get(self, buffer, like):
        self.runtime.device_synchronize()
        out = np.empty_like(like)
        copy_device_to_host(host_array_ptr(out), buffer, runtime=self.runtime)
        return out

    def close(self):
        for buffer in self.buffers:
            free(buffer, runtime=self.runtime)


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    owner.close()


def _same(got, expected):
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("v_heads", [32, 48])
def test_requests_together_leave_what_each_leaves_alone(device, v_heads):
    rng = np.random.default_rng(83)
    rows, layers = sum(count for _, count in CHAINS), 2
    channels, core_width = (2 * K + v_heads) * D, v_heads * D
    record = (K + v_heads) * D + 3 * v_heads
    firsts = np.cumsum([0, *(count for _, count in CHAINS)])[:-1].tolist()
    chain_table = np.array([(f, n, slot, 0) for f, (slot, n) in zip(firsts, CHAINS)], np.int32)
    row_table = np.array([(f, slot, 0, 0) for f, (slot, n) in zip(firsts, CHAINS) for _ in range(n)], np.int32)
    chains_ptr, row_table_ptr = device.put(chain_table).ptr, device.put(row_table).ptr
    normal = lambda mean, spread, *shape: rng.normal(mean, spread, shape).astype(np.float32)  # noqa: E731

    layer_state = []
    for _ in range(layers):
        qkv, gate = normal(0, 0.5, rows, channels), normal(0, 0.5, rows, core_width)
        alpha, beta = normal(-0.2, 0.1, rows, v_heads), normal(0, 0.2, rows, v_heads)
        bias, a = normal(-1, 0.1, v_heads), -np.exp(normal(-0.5, 0.1, v_heads))
        norm, weight = normal(1, 0.05, D), normal(0, 0.3, channels, KERNEL)
        history, state = normal(0, 0.5, SLOTS, channels, KERNEL), normal(0, 0.01, SLOTS, v_heads, D, D)
        dev = [device.put(x).ptr for x in (gate, alpha, beta, bias, a, norm)]
        x, w, conv_state, live = (device.put(v) for v in (qkv, weight, history, state))
        conv, core = device.put(np.zeros_like(qkv)), device.put(np.zeros_like(gate))
        inputs, records = device.put(np.zeros_like(qkv)), device.put(np.zeros((rows, record), np.float32))
        qwen4_exp_linear_attn_conv_chains_f32(
            x.ptr, conv_state.ptr, w.ptr, conv.ptr, inputs.ptr, row_table_ptr, rows, channels, KERNEL)
        qwen4_exp_gdn_rowsplit_chains_f32(
            conv.ptr, *dev, live.ptr, core.ptr, records.ptr, chains_ptr, len(CHAINS), rows, K, v_heads)
        _same(device.get(conv_state, history), history)
        _same(device.get(live, state), state)
        layer_state.append((qkv, history, state, dev, w, conv, core, conv_state, live, inputs, records))

    # Each request alone: the convolution one token at a time, then its rows through the prefill recurrence.
    def alone(qkv, history, state, dev, w, first, count, slot):
        own_history = device.put(history[slot][None].copy())
        index = device.put(np.zeros(1, np.int64))
        convolved = np.empty((count, channels), np.float32)
        for row in range(count):
            out = device.put(np.empty(channels, np.float32))
            qwen4_exp_linear_attn_conv_decode_indexed_f32(
                device.put(qkv[first + row].copy()).ptr, own_history.ptr, w.ptr, out.ptr, index.ptr,
                rows=1, state_slots=1, channels=channels, kernel_size=KERNEL)
            convolved[row] = device.get(out, convolved[row])
        gate, alpha, beta, bias, a, norm = dev
        own_state, own_core = device.put(state[slot].copy()), device.put(np.empty((count, core_width), np.float32))
        qwen4_exp_gdn_prefill_rowsplit_f32(
            device.put(convolved).ptr, gate + first * core_width * 4, alpha + first * v_heads * 4,
            beta + first * v_heads * 4, bias, a, norm, own_state.ptr, own_core.ptr, count, K, v_heads, D, D)
        return (convolved, device.get(own_core, np.empty((count, core_width), np.float32)),
                device.get(own_history, history[:1])[0], device.get(own_state, state[slot]))

    kept = (1, 2, 5, 2)
    jobs = np.zeros((layers * len(CHAINS), QWEN4_EXP_GDN_COMMIT_JOB), np.int64)
    for layer, (*_, conv_state, live, inputs, records) in enumerate(layer_state):
        for c, (first, (slot, _), keep) in enumerate(zip(firsts, CHAINS, kept)):
            jobs[layer * len(CHAINS) + c] = (
                live.ptr + slot * v_heads * D * D * 4, records.ptr + first * record * 4,
                conv_state.ptr + slot * channels * KERNEL * 4, inputs.ptr + first * channels * 4, keep)
    qwen4_exp_gdn_commit_chains_f32(device.put(jobs).ptr, len(jobs), K, v_heads, channels, KERNEL)

    for qkv, history, state, dev, w, conv, core, conv_state, live, *_ in layer_state:
        got_conv, got_core = device.get(conv, qkv), device.get(core, np.empty((rows, core_width), np.float32))
        got_history, got_state = device.get(conv_state, history), device.get(live, state)
        untouched = [slot for slot in range(SLOTS) if slot not in {slot for slot, _ in CHAINS}]
        _same(got_history[untouched], history[untouched])
        _same(got_state[untouched], state[untouched])
        for first, (slot, count), keep in zip(firsts, CHAINS, kept):
            convolved, cores, _, _ = alone(qkv, history, state, dev, w, first, count, slot)
            _same(got_conv[first:first + count], convolved)
            _same(got_core[first:first + count], cores)
            _, _, own_history, own_state = alone(qkv, history, state, dev, w, first, keep, slot)
            _same(got_history[slot], own_history)
            _same(got_state[slot], own_state)
