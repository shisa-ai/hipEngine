"""Rows of several requests in one GDN launch, whose states follow later, against each request alone, bit for bit."""
import ctypes
from types import SimpleNamespace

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
    qwen4_exp_gdn_decode_rowsplit_indexed_f32,
    qwen4_exp_gdn_prefill_rowsplit_f32,
    qwen4_exp_gdn_rowsplit_chains_f32,
)
from hipengine.runtime.qwen4_exp_batch_updates import RecurrentUpdates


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


def _updates(device, states, v_heads, rows, backend="hip_gfx1100"):
    layers = [SimpleNamespace(num_k_heads=K, num_v_heads=v_heads, recurrent_state=state) for state in states]
    owner = RecurrentUpdates(layers, backend=backend, slots=SLOTS, rows=rows, runtime=device.runtime)
    device.buffers += owner._buffers
    return owner


def _weights(rng, v_heads):
    normal = lambda mean, spread, *shape: rng.normal(mean, spread, shape).astype(np.float32)  # noqa: E731
    return normal, (normal(-1, 0.1, v_heads), -np.exp(normal(-0.5, 0.1, v_heads)), normal(1, 0.05, D))


# With room for 8 rows, one pass does not fit behind the noted updates, and the states are written before it.
@pytest.mark.parametrize("v_heads,room", [(32, 16), (48, 16), (32, 8)])
def test_requests_together_leave_what_each_leaves_alone(device, v_heads, room):
    """Passes that keep a part of their rows, until every ring of updates has gone round."""

    rng = np.random.default_rng(83)
    rows, layers = sum(count for _, count in CHAINS), 2
    channels, core_width = (2 * K + v_heads) * D, v_heads * D
    firsts = np.cumsum([0, *(count for _, count in CHAINS)])[:-1].tolist()
    row_table = np.array([(f, slot, 0, 0) for f, (slot, n) in zip(firsts, CHAINS) for _ in range(n)], np.int32)
    row_table_ptr = device.put(row_table).ptr
    normal, _ = _weights(rng, v_heads)
    model = []
    for _ in range(layers):
        _, (bias, a, norm) = _weights(rng, v_heads)
        weight = normal(0, 0.3, channels, KERNEL)
        history, state = normal(0, 0.5, SLOTS, channels, KERNEL), normal(0, 0.01, SLOTS, v_heads, D, D)
        model.append(SimpleNamespace(
            fixed=[device.put(x).ptr for x in (bias, a, norm)], w=device.put(weight), history=history, state=state,
            conv_state=device.put(history), live=device.put(state)))
    updates = _updates(device, [layer.live for layer in model], v_heads, room)

    # A request alone: the convolution one token at a time, then its rows through the prefill recurrence.
    def alone(layer, first, count, slot):
        own_history = device.put(layer.history[slot][None].copy())
        index = device.put(np.zeros(1, np.int64))
        convolved = np.empty((count, channels), np.float32)
        for row in range(count):
            out = device.put(np.empty(channels, np.float32))
            qwen4_exp_linear_attn_conv_decode_indexed_f32(
                device.put(layer.qkv[first + row].copy()).ptr, own_history.ptr, layer.w.ptr, out.ptr, index.ptr,
                rows=1, state_slots=1, channels=channels, kernel_size=KERNEL)
            convolved[row] = device.get(out, convolved[row])
        gate, alpha, beta = layer.scalars
        own_state = device.put(layer.state[slot].copy())
        own_core = device.put(np.empty((count, core_width), np.float32))
        qwen4_exp_gdn_prefill_rowsplit_f32(
            device.put(convolved).ptr, gate + first * core_width * 4, alpha + first * v_heads * 4,
            beta + first * v_heads * 4, *layer.fixed, own_state.ptr, own_core.ptr, count, K, v_heads, D, D)
        return (convolved, device.get(own_core, np.empty((count, core_width), np.float32)),
                device.get(own_history, layer.history[:1])[0], device.get(own_state, layer.state[slot]))

    writes = 0
    for kept in ((1, 2, 5, 2), (1, 3, 8, 1), (1, 1, 4, 2), (1, 0, 8, 0), (1, 3, 1, 2), (1, 3, 8, 2)):
        words = updates.plan([(slot, count) for slot, count in CHAINS])
        writes += sum(word >> 16 for word in words.values())
        chains_ptr = device.put(np.array(
            [(f, n, slot, words[slot]) for f, (slot, n) in zip(firsts, CHAINS)], np.int32)).ptr
        jobs = []
        for index, layer in enumerate(model):
            layer.qkv, gate = normal(0, 0.5, rows, channels), normal(0, 0.5, rows, core_width)
            layer.scalars = [device.put(x).ptr for x in (
                gate, normal(-0.2, 0.1, rows, v_heads), normal(0, 0.2, rows, v_heads))]
            layer.conv, layer.core = device.put(np.zeros_like(layer.qkv)), device.put(np.zeros_like(gate))
            inputs = device.put(np.zeros_like(layer.qkv))
            qwen4_exp_linear_attn_conv_chains_f32(
                device.put(layer.qkv).ptr, layer.conv_state.ptr, layer.w.ptr, layer.conv.ptr, inputs.ptr,
                row_table_ptr, rows, channels, KERNEL)
            qwen4_exp_gdn_rowsplit_chains_f32(
                layer.conv.ptr, *layer.scalars, *layer.fixed, layer.live.ptr, layer.core.ptr, updates.ring_ptr(index),
                chains_ptr, len(CHAINS), rows, K, v_heads, updates.places)
            _same(device.get(layer.conv_state, layer.history), layer.history)
            jobs += [(layer.conv_state.ptr + slot * channels * KERNEL * 4, inputs.ptr + first * channels * 4, keep)
                     for first, (slot, _), keep in zip(firsts, CHAINS, kept) if keep]
        for (slot, _), keep in zip(CHAINS, kept):
            updates.keep(slot, keep)
        assert len(jobs[0]) == QWEN4_EXP_GDN_COMMIT_JOB
        qwen4_exp_gdn_commit_chains_f32(device.put(np.array(jobs, np.int64)).ptr, len(jobs), channels, KERNEL)
        for layer in model:
            got_conv = device.get(layer.conv, layer.qkv)
            got_core = device.get(layer.core, np.empty((rows, core_width), np.float32))
            for first, (slot, count), keep in zip(firsts, CHAINS, kept):
                convolved, cores, _, _ = alone(layer, first, count, slot)
                _same(got_conv[first:first + count], convolved)
                _same(got_core[first:first + count], cores)
                if keep:
                    _, _, layer.history[slot], layer.state[slot] = alone(layer, first, keep, slot)
            # Slots outside the pass, too, are as they were.
            _same(device.get(layer.conv_state, layer.history), layer.history)
    assert writes
    updates.settle(range(SLOTS))
    for layer in model:
        _same(device.get(layer.live, layer.state), layer.state)


@pytest.mark.parametrize("v_heads", [32, 48])
def test_steps_that_note_their_updates_match_steps_that_write_the_state(device, v_heads):
    """Two and a half rounds of the ring, with rows that come and go."""

    rng = np.random.default_rng(17)
    channels, core_width = (2 * K + v_heads) * D, v_heads * D
    normal, fixed = _weights(rng, v_heads)
    fixed = [device.put(x).ptr for x in fixed]
    state = normal(0, 0.01, SLOTS, v_heads, D, D)
    written, noted = device.put(state), device.put(state)
    updates = _updates(device, [noted], v_heads, 1)
    writes = 0
    for step in range(22):
        slots = rng.permutation(SLOTS)[:int(rng.integers(1, 5))].astype(np.int64)
        rows, index = len(slots), device.put(slots).ptr
        operands = [device.put(x).ptr for x in (
            normal(0, 0.5, rows, channels), normal(0, 0.5, rows, core_width), normal(-0.2, 0.1, rows, v_heads),
            normal(0, 0.2, rows, v_heads))] + fixed
        want, got = (device.put(np.zeros((rows, core_width), np.float32)) for _ in range(2))
        qwen4_exp_gdn_decode_rowsplit_indexed_f32(
            *operands, written.ptr, want.ptr, index, rows=rows, state_slots=SLOTS, num_k_heads=K,
            num_v_heads=v_heads, head_k_dim=D, head_v_dim=D)
        words = updates.plan([(slot, 1) for slot in slots.tolist()])
        writes += sum(word >> 16 for word in words.values())
        updates.decode(
            *operands, noted.ptr, got.ptr, index, updates.ring_ptr(0),
            device.put(np.array([words[slot] for slot in slots.tolist()], np.int64)).ptr, rows=rows,
            state_slots=SLOTS, num_k_heads=K, num_v_heads=v_heads, places=updates.places)
        for slot in slots.tolist():
            updates.keep(slot, 1)
        like = np.empty((rows, core_width), np.float32)
        _same(device.get(got, like), device.get(want, like))
    assert writes
    updates.settle(range(SLOTS))
    _same(device.get(noted, state), device.get(written, state))
