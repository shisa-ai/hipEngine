"""Selected-expert decode kernels against a float64 reference."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import (
    IQ_EXPERT_GATE_UP_VARIANT, IQ_EXPERT_GEMV_VARIANT, QUANTS)
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

_TYPES = {
    "gguf_iq4_xs": (GGMLQuantizationType.IQ4_XS, 136),
    "gguf_iq3_s": (GGMLQuantizationType.IQ3_S, 110),
    "gguf_iq3_xxs": (GGMLQuantizationType.IQ3_XXS, 98),
    "gguf_q4_k": (GGMLQuantizationType.Q4_K, 144),
}
_EXPERTS = 5


def _weights(quant: str, columns: int, features: int, seed: int):
    """Random blocks: every payload byte is legal, so only the F16 scales are set."""

    kind, block = _TYPES[quant]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (_EXPERTS * columns, features // 256, block), dtype=np.uint8)
    for at in (0, 2) if quant == "gguf_q4_k" else (0,):
        scale = rng.uniform(1e-4, 3e-4, raw.shape[:2]).astype(np.float16)
        raw[..., at:at + 2] = scale[..., None].view(np.uint8)
    raw = np.ascontiguousarray(raw.reshape(_EXPERTS * columns, -1))
    dense = np.asarray(dequantize_gguf_data(raw, kind), dtype=np.float64)
    return raw, dense.reshape(_EXPERTS, columns, features)


def _bf16(values) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _wide(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


@pytest.fixture
def device():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")
    buffers = []

    def put(array):
        buffer = malloc(array.nbytes)
        buffers.append(buffer)
        copy_host_array_to_device(buffer, np.ascontiguousarray(array))
        return buffer

    yield put
    for buffer in buffers:
        free(buffer)


def _read(buffer, shape) -> np.ndarray:
    out = np.empty(shape, dtype=np.uint16)
    copy_device_to_host(host_array_ptr(out), buffer, out.nbytes)
    return out


@pytest.mark.parametrize("quant", sorted(QUANTS))
@pytest.mark.parametrize("prompt_rows", (1, 3))
@pytest.mark.parametrize(("features", "columns"), ((2048, 512), (512, 2048), (256, 8)))
def test_selected_experts_match_the_float64_reference(
    device, quant, prompt_rows, features, columns
) -> None:
    per_row = 8
    rows = prompt_rows * per_row
    rng = np.random.default_rng(3)
    x = _bf16(rng.normal(0, 1, (prompt_rows, features)))
    selected = rng.integers(0, _EXPERTS, rows)
    selected[-1] = _EXPERTS  # out of range: its output stays untouched
    gate_raw, gate = _weights(quant, columns, features, 11)
    up_raw, up = _weights(quant, columns, features, 12)
    x_ptr, selected_ptr = device(x), device(selected.astype(np.int64))
    gate_ptr, up_ptr = device(gate_raw), device(up_raw)
    canary = np.full((rows, columns), 0x7FC1, dtype=np.uint16)
    single, fused = device(canary), device(canary)

    def kernel(variant):
        return resolve(backend="hip_gfx1100", layer="linear", quant=quant, variant=variant)

    shape = (prompt_rows, rows, _EXPERTS, features, columns)
    kernel(IQ_EXPERT_GEMV_VARIANT)(
        x_ptr.ptr, selected_ptr.ptr, gate_ptr.ptr, single.ptr, *shape)
    kernel(IQ_EXPERT_GATE_UP_VARIANT)(
        x_ptr.ptr, selected_ptr.ptr, gate_ptr.ptr, up_ptr.ptr, fused.ptr, *shape)
    single_bits = _read(single, canary.shape)
    fused_bits = _read(fused, canary.shape)
    assert np.all(single_bits[-1] == 0x7FC1)
    assert np.all(fused_bits[-1] == 0x7FC1)

    inputs = np.repeat(_wide(x), per_row, axis=0)[:-1]
    chosen = selected[:-1]
    want_gate = np.einsum("rcf,rf->rc", gate[chosen], inputs)
    want_up = np.einsum("rcf,rf->rc", up[chosen], inputs)
    magnitude = np.einsum("rcf,rf->rc", np.abs(gate[chosen]), np.abs(inputs))
    # One BF16 rounding (2**-9 relative) plus FP32 accumulation over the terms.
    limit = np.abs(want_gate) * 2.0**-8 + magnitude * 2.0**-20
    assert np.all(np.abs(_wide(single_bits[:-1]) - want_gate) <= limit)

    want = want_gate * want_up / (1.0 + np.exp(-want_gate))
    error = np.abs(_wide(fused_bits[:-1]) - want)
    assert error.max() <= np.abs(want).max() * 2.0**-6
    assert np.sqrt(np.mean(error**2)) <= np.sqrt(np.mean(want**2)) * 2.0**-7


@pytest.mark.parametrize("quant", ("gguf_iq4_xs", "gguf_iq3_s", "gguf_iq3_xxs"))
@pytest.mark.parametrize(("prompt_rows", "features", "columns"), (
    (200, 2048, 512), (3, 512, 2048), (150, 256, 128)))
def test_routed_products_match_the_float64_reference(
    device, quant, prompt_rows, features, columns
) -> None:
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_routed_gemm as routed

    top_k = 2
    rng = np.random.default_rng(9)
    # Expert 2 stays empty and expert 0 needs more than one 64-row tile.
    lanes = rng.permutation(prompt_rows * top_k)
    experts = np.sort(rng.choice([0, 1, 3, 4], lanes.size, p=[0.7, 0.1, 0.1, 0.1]))
    bounds = np.searchsorted(experts, np.arange(_EXPERTS + 1)).astype(np.int64)
    tiles = np.array([e | (j << 16) for e in range(_EXPERTS)
                      for j in range(-(-(bounds[e + 1] - bounds[e]) // 64))], dtype=np.int32)
    capacity = tiles.size + 3  # the static bound launches unused tiles too
    padded = np.concatenate([tiles, np.full(3, 0x7FFFFFFF, dtype=np.int32)])
    x = _bf16(rng.normal(0, 1, (prompt_rows, features)))
    gate_raw, gate = _weights(quant, columns, features, 11)
    up_raw, up = _weights(quant, columns, features, 12)
    grouped = np.ascontiguousarray(x[lanes // top_k])
    canary = np.full((lanes.size + 1, columns), 0x7FC1, dtype=np.uint16)
    fused, single = device(canary), device(canary)
    maps = device(bounds), device(padded), device(np.array([tiles.size], dtype=np.int32))
    gate_ptr = device(gate_raw)

    def kernel(variant):
        return resolve(backend="hip_gfx1100", layer="moe_linear", quant=quant, variant=variant)

    kernel(routed.ROUTED_F16_GATE_UP_VARIANT)(
        device(x).ptr, *(m.ptr for m in maps), gate_ptr.ptr, device(up_raw).ptr, fused.ptr,
        features, columns, tile_rows=64, tile_capacity=capacity,
        row_lanes_ptr=device(lanes.astype(np.int64)).ptr, top_k=top_k)
    kernel(routed.ROUTED_F16_LINEAR_VARIANT)(
        device(grouped).ptr, *(m.ptr for m in maps), gate_ptr.ptr, single.ptr,
        features, columns, tile_rows=64, tile_capacity=capacity)
    fused_bits, single_bits = _read(fused, canary.shape), _read(single, canary.shape)
    assert np.all(fused_bits[-1] == 0x7FC1) and np.all(single_bits[-1] == 0x7FC1)

    inputs = _wide(grouped)
    want_gate = np.einsum("rcf,rf->rc", gate[experts], inputs, optimize=True)
    want_up = np.einsum("rcf,rf->rc", up[experts], inputs, optimize=True)
    magnitude = np.einsum("rcf,rf->rc", np.abs(gate[experts]), np.abs(inputs), optimize=True)
    # One BF16 rounding, plus one FP16 rounding of each weight.
    limit = np.abs(want_gate) * 2.0**-8 + magnitude * 2.0**-11
    assert np.all(np.abs(_wide(single_bits[:-1]) - want_gate) <= limit)
    want = want_gate * want_up / (1.0 + np.exp(-want_gate))
    error = np.abs(_wide(fused_bits[:-1]) - want)
    assert error.max() <= np.abs(want).max() * 2.0**-6
    assert np.sqrt(np.mean(error**2)) <= np.sqrt(np.mean(want**2)) * 2.0**-7


@pytest.mark.parametrize("quant", ("gguf_q5_k", "gguf_q6_k"))
@pytest.mark.parametrize("rows", (1, 2, 3, 4, 7))
@pytest.mark.parametrize(("features", "columns"), ((2048, 4096), (256, 8), (8192, 256)))
def test_dense_window_rows_match_the_float64_reference(
    device, quant, rows, features, columns
) -> None:
    kind, block, scales = {
        "gguf_q5_k": (GGMLQuantizationType.Q5_K, 176, (0, 2)),
        "gguf_q6_k": (GGMLQuantizationType.Q6_K, 210, (208,)),
    }[quant]
    rng = np.random.default_rng(4)
    raw = rng.integers(0, 256, (columns, features // 256, block), dtype=np.uint8)
    for at in scales:
        raw[..., at:at + 2] = rng.uniform(1e-4, 3e-4, raw.shape[:2]).astype(np.float16)[
            ..., None].view(np.uint8)
    raw = np.ascontiguousarray(raw.reshape(columns, -1))
    weight = np.asarray(dequantize_gguf_data(raw, kind), dtype=np.float64)
    x = rng.normal(0, 1, (rows, features)).astype(np.float32)
    size = rows * columns
    out = device(np.full(size + 1, 7.0, dtype=np.float32))
    resolve(backend="hip_gfx1100", layer="linear", quant=quant,
            variant="window8_t32_gemv_f32_f32_out")(
        device(x).ptr, device(raw).ptr, out.ptr, rows, features, columns)
    got = np.empty(size + 1, dtype=np.float32)
    copy_device_to_host(host_array_ptr(got), out, got.nbytes)
    assert got[-1] == 7.0
    limit = np.abs(x) @ np.abs(weight).T * 2.0**-20
    want = x.astype(np.float64) @ weight.T
    assert np.all(np.abs(got[:-1].reshape(rows, columns) - want) <= limit)
