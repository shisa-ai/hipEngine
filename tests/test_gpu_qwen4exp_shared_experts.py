"""Expert kernels that read shared experts once: close to float64, and the same bits in any company."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import qwen4_exp_shared_experts as shared
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

HIDDEN, WIDTH, EXPERTS, TOP_K = 2048, 512, 256, 8
BLOCK_BYTES = {4: 144, 5: 176, 6: 210}
TYPES = {4: GGMLQuantizationType.Q4_K, 5: GGMLQuantizationType.Q5_K, 6: GGMLQuantizationType.Q6_K}
IN_USE = np.array([0, 3, 17, 31, 32, 63, 100, 128, 200, 254, 255, 77, 78, 79, 140, 9, 45, 222, 223, 11])


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _experts(rng, bits, rows, features):
    """Random blocks for the experts in use. The others hold infinite scales, so that reading one shows."""

    blocks = rows * features // 256
    weights = np.full((EXPERTS, blocks, BLOCK_BYTES[bits]), 0xFF, dtype=np.uint8)
    used = rng.integers(0, 256, size=(len(IN_USE), blocks, BLOCK_BYTES[bits]), dtype=np.uint8)
    scales = rng.uniform(1e-4, 4e-4, size=(len(IN_USE), blocks, 2)).astype(np.float16).view(np.uint8)
    if bits == 6:
        used[..., 208:] = scales[..., :2]
        used[..., 192:208] = rng.integers(-60, 60, size=(len(IN_USE), blocks, 16), dtype=np.int8).view(np.uint8)
    else:
        used[..., :4] = scales
    weights[IN_USE] = used
    return weights.reshape(EXPERTS, rows, features // 256 * BLOCK_BYTES[bits])


def _bf16(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


class _Device:
    def __init__(self):
        self.runtime, self.buffers = get_hip_runtime(), []

    def empty(self, nbytes):
        self.buffers.append(malloc(nbytes, runtime=self.runtime))
        return self.buffers[-1]

    def put(self, array):
        array = np.ascontiguousarray(array)
        buffer = self.empty(array.nbytes)
        copy_host_to_device(buffer, host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return buffer.ptr

    def get(self, buffer, shape, dtype):
        self.runtime.device_synchronize()
        out = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=self.runtime)
        return out


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


@pytest.mark.parametrize("gate_bits,down_bits", [(4, 5), (4, 6), (5, 6)])
def test_every_row_is_close_to_float64_and_has_the_same_bits_alone(device, gate_bits, down_bits):
    rng, runtime = np.random.default_rng(gate_bits * 10 + down_bits), device.runtime
    gate, up = (_experts(rng, gate_bits, WIDTH, HIDDEN) for _ in range(2))
    down = _experts(rng, down_bits, HIDDEN, WIDTH)
    gate_ptr, up_ptr, down_ptr = map(device.put, (gate, up, down))
    gate_up = {4: shared.qwen4_exp_q4_k_shared_gate_up, 5: shared.qwen4_exp_q5_k_shared_gate_up}[gate_bits]
    project = {5: shared.qwen4_exp_q5_k_shared_down, 6: shared.qwen4_exp_q6_k_shared_down}[down_bits]
    most = shared.SHARED_EXPERTS_ROWS[-1] * TOP_K
    names = dict(bounds=257 * 8, lanes=most * 8, ids=most * 8, weights=most * 4, experts=most * 4, count=4,
                 middle=most * WIDTH * 2, out=most * HIDDEN * 2)
    b = {name: device.empty(nbytes) for name, nbytes in names.items()}
    p = {name: buffer.ptr for name, buffer in b.items()}
    for rows in (1, 2, 3, 4, 5, 8, 13, 16, 33, 56):
        # From everybody choosing the same experts to nearly nobody sharing one.
        pool = IN_USE[:8] if rows == 5 else IN_USE
        selected = np.stack([rng.permutation(pool)[:TOP_K] for _ in range(rows)]).astype(np.int64)
        routing = rng.random(rows * TOP_K).astype(np.float32)
        x = _bf16(rng.normal(size=(rows, HIDDEN)))
        selected_ptr, routing_ptr, x_ptr = map(device.put, (selected, routing, x))
        lanes = rows * TOP_K
        shared.shared_experts_map(selected_ptr, routing_ptr, p["bounds"], p["lanes"], p["ids"], p["weights"],
                                  p["experts"], p["count"], lanes, runtime=runtime)
        order = np.argsort(selected.ravel(), kind="stable")
        chosen = selected.ravel()[order]
        distinct = np.unique(chosen)
        assert device.get(b["count"], 1, np.int32)[0] == len(distinct)
        np.testing.assert_array_equal(device.get(b["experts"], len(distinct), np.int32), distinct)
        np.testing.assert_array_equal(device.get(b["bounds"], 257, np.int64), np.searchsorted(chosen, np.arange(257)))
        np.testing.assert_array_equal(device.get(b["lanes"], lanes, np.int64), order)
        np.testing.assert_array_equal(device.get(b["ids"], lanes, np.int64), chosen)
        np.testing.assert_array_equal(device.get(b["weights"], lanes, np.float32), routing[order])
        lists = p["experts"], p["count"]

        def run(first_ptr, count):
            gate_up(first_ptr, p["bounds"], p["lanes"], *lists, gate_ptr, up_ptr, p["middle"], runtime=runtime)
            project(p["middle"], p["bounds"], *lists, down_ptr, p["out"], runtime=runtime)
            return device.get(b["middle"], (count, WIDTH), np.uint16), device.get(b["out"], (count, HIDDEN), np.uint16)

        middle, out = run(x_ptr, lanes)
        exact = {name: dequantize_gguf_data(tensor[distinct], TYPES[bits]).astype(np.float64)
                 for name, tensor, bits in (("gate", gate, gate_bits), ("up", up, gate_bits), ("down", down, down_bits))}
        place, source = np.searchsorted(distinct, chosen), _float(x)[order // TOP_K]
        g, u = (np.einsum("lnk,lk->ln", exact[name][place], source) for name in ("gate", "up"))
        want = g / (1 + np.exp(-g)) * u
        # One rounding to BF16 of 2^-9.
        assert np.max(np.abs(_float(middle) - want) / (np.abs(want) + 1e-3 * np.abs(want).max())) < 2.0**-8
        want = np.einsum("lnk,lk->ln", exact["down"][place], _float(middle))
        assert np.max(np.abs(_float(out) - want) / (np.abs(want) + 1e-3 * np.abs(want).max())) < 2.0**-8
        for row in {0, rows - 1} if rows > 1 else ():
            shared.shared_experts_map(
                selected_ptr + row * TOP_K * 8, routing_ptr, p["bounds"], p["lanes"], p["ids"], p["weights"],
                p["experts"], p["count"], TOP_K, runtime=runtime)
            shift = device.get(b["lanes"], TOP_K, np.int64)
            mine = [int(np.flatnonzero(order == row * TOP_K + lane)[0]) for lane in shift]
            for alone, together in zip(run(x_ptr + row * HIDDEN * 2, TOP_K), (middle, out), strict=True):
                np.testing.assert_array_equal(alone, together[mine])


def test_wrappers_refuse_what_the_kernels_cannot_hold():
    for lanes in (0, 449):
        with pytest.raises(ValueError, match="1 to 448"):
            shared.shared_experts_map(*[8] * 8, lanes)
    with pytest.raises(ValueError, match="non-null"):
        shared.qwen4_exp_q4_k_shared_gate_up(*[8] * 7, 0)
