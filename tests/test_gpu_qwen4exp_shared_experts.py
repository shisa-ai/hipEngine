"""Expert kernels that read shared experts once: the bits of the one-row kernels, close to float64."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as k_quants
from hipengine.kernels.hip_gfx1100.quant import qwen4_exp_shared_experts as shared
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out as one_row_q4_gate_up,
)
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
def test_every_row_gets_the_bits_of_the_one_row_kernels(device, gate_bits, down_bits):
    rng, runtime = np.random.default_rng(gate_bits * 10 + down_bits), device.runtime
    gate, up = (_experts(rng, gate_bits, WIDTH, HIDDEN) for _ in range(2))
    down = _experts(rng, down_bits, HIDDEN, WIDTH)
    gate_ptr, up_ptr, down_ptr = map(device.put, (gate, up, down))
    gate_up = {4: shared.qwen4_exp_q4_k_shared_gate_up, 5: shared.qwen4_exp_q5_k_shared_gate_up}[gate_bits]
    project = {5: shared.qwen4_exp_q5_k_shared_down, 6: shared.qwen4_exp_q6_k_shared_down}[down_bits]
    one_row_down = {5: k_quants.gguf_q5_k_selected_k512_block_t32_decode_bf16_bf16_out,
                    6: k_quants.gguf_q6_k_selected_k512_block_t32_decode_bf16_bf16_out}[down_bits]
    most = 16 * TOP_K
    names = dict(bounds=257 * 8, lanes=most * 8, ids=most * 8, weights=most * 4, experts=most * 4, count=4,
                 middle=most * WIDTH * 2, out=most * HIDDEN * 2, a=most * WIDTH * 2, b=most * WIDTH * 2,
                 one_middle=most * WIDTH * 2, one_out=most * HIDDEN * 2)
    b = {name: device.empty(nbytes) for name, nbytes in names.items()}
    p = {name: buffer.ptr for name, buffer in b.items()}
    for rows in (1, 2, 3, 4, 5, 8, 13, 16):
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
        for row in range(rows):
            x_row, ids = x_ptr + row * HIDDEN * 2, selected_ptr + row * TOP_K * 8
            to = {name: p[name] + row * TOP_K * WIDTH * 2 for name in ("a", "b", "one_middle")}
            shape = (1, TOP_K, EXPERTS, HIDDEN, WIDTH)
            if gate_bits == 4:
                one_row_q4_gate_up(x_row, ids, gate_ptr, up_ptr, to["one_middle"], *shape, runtime=runtime)
            else:
                one_gate = k_quants.gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out
                one_gate(x_row, ids, gate_ptr, to["a"], *shape, runtime=runtime)
                one_gate(x_row, ids, up_ptr, to["b"], *shape, runtime=runtime)
                silu_mul_separate_out_bf16(to["a"], to["b"], to["one_middle"], TOP_K, WIDTH, runtime=runtime)
            one_row_down(to["one_middle"], ids, down_ptr, p["one_out"] + row * TOP_K * HIDDEN * 2,
                         TOP_K, TOP_K, EXPERTS, WIDTH, HIDDEN, runtime=runtime)
        middle = device.get(b["one_middle"], (lanes, WIDTH), np.uint16)[order]
        out = device.get(b["one_out"], (lanes, HIDDEN), np.uint16)[order]
        for groups, columns in ((shared.shared_experts_groups(rows), 2), (1, 1), (7, 4), (100, 2)):
            lists = p["experts"], p["count"]
            gate_up(x_ptr, p["bounds"], p["lanes"], *lists, gate_ptr, up_ptr, p["middle"], groups=groups, runtime=runtime)
            project(p["middle"], p["bounds"], *lists, down_ptr, p["out"], groups=groups, columns=columns, runtime=runtime)
            np.testing.assert_array_equal(device.get(b["middle"], (lanes, WIDTH), np.uint16), middle)
            np.testing.assert_array_equal(device.get(b["out"], (lanes, HIDDEN), np.uint16), out)
        if rows != 3:
            continue
        exact = {name: dequantize_gguf_data(tensor[distinct], TYPES[bits]).astype(np.float64)
                 for name, tensor, bits in (("gate", gate, gate_bits), ("up", up, gate_bits), ("down", down, down_bits))}
        place, source = np.searchsorted(distinct, chosen), _float(x)[order // TOP_K]
        g, u = (np.einsum("lnk,lk->ln", exact[name][place], source) for name in ("gate", "up"))
        want = g / (1 + np.exp(-g)) * u
        # Three roundings to BF16 of 2^-9 each, and the gate's own through its slope.
        assert np.max(np.abs(_float(middle) - want) / (np.abs(want) + 1e-3 * np.abs(want).max())) < 0.02
        want = np.einsum("lnk,lk->ln", exact["down"][place], _float(middle))
        assert np.max(np.abs(_float(out) - want)) < 2**-8 * np.abs(want).max()


def test_wrappers_refuse_what_the_kernels_cannot_hold():
    for lanes in (0, 129):
        with pytest.raises(ValueError, match="1 to 128"):
            shared.shared_experts_map(*[8] * 8, lanes)
    with pytest.raises(ValueError, match="non-null"):
        shared.qwen4_exp_q4_k_shared_gate_up(*[8] * 7, 0, groups=8)
