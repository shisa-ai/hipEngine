"""The 256-tile prefill owner equals the owners it replaces, bit for bit."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.backends import detect_hip_target_arches
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import gguf_cast_bf16_to_f16
from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_wmma_prefill import launch_coop64
from hipengine.kernels.hip_gfx1100.quant.gguf_k_t16_selected_prefill import (
    gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_fp16_in_bf16_out,
)
from hipengine.kernels.hip_gfx1151.gguf_tile256_prefill import LAUNCHERS, PAIR_LAUNCHERS


def _gfx1151_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return "gfx1151" in detect_hip_target_arches()


pytestmark = pytest.mark.skipif(
    not _gfx1151_available(), reason="a gfx1151 HIP device is not available"
)


class _Device:
    def __init__(self) -> None:
        self.runtime = get_hip_runtime()
        self.buffers = []

    def empty(self, nbytes: int):
        buffer = malloc(nbytes, runtime=self.runtime)
        self.buffers.append(buffer)
        return buffer

    def upload(self, array: np.ndarray):
        array = np.ascontiguousarray(array)
        buffer = self.empty(array.nbytes)
        copy_host_array_to_device(buffer, array, array.nbytes, runtime=self.runtime)
        return buffer

    def download(self, buffer, count: int) -> np.ndarray:
        self.runtime.device_synchronize()
        host = np.empty((count,), dtype=np.uint16)
        copy_device_to_host(host_array_ptr(host), buffer, host.nbytes, runtime=self.runtime)
        return host


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for buffer in reversed(owner.buffers):
        free(buffer, runtime=owner.runtime)


def _weights(rng, quant: str, n: int, k: int) -> np.ndarray:
    def scales(shape):
        values = np.abs(rng.standard_normal(shape)) * 0.002 + 1e-4
        return values.astype(np.float16).view(np.uint8)

    if quant.endswith("t16_v1"):
        nbytes = 2368 if quant == "gguf_q4_k_t16_v1" else 2880
        blocks = rng.integers(0, 256, (n // 16, k // 256, nbytes), dtype=np.uint8)
        blocks[..., :64] = scales((n // 16, k // 256, 32))
        blocks[..., 64:320] &= 63
        return blocks
    elements, nbytes = (256, 136) if quant == "gguf_iq4_xs" else (32, 18)
    blocks = rng.integers(0, 256, (n, k // elements, nbytes), dtype=np.uint8)
    blocks[..., :2] = scales((n, k // elements, 1))
    return blocks


def _reference(quant: str, x_bf16: int, x_fp16: int, *args, **kwargs) -> None:
    if quant == "gguf_q4_k_t16_v1":
        gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out(x_fp16, *args, **kwargs)
    elif quant == "gguf_q5_k_t16_v1":
        gguf_q5_k_t16_wmma_prefill_fp16_in_bf16_out(x_fp16, *args, **kwargs)
    else:
        launch_coop64(x_bf16, *args, quant=quant, **kwargs)


def _activations(device, rng, rows: int, k: int):
    values = rng.standard_normal((rows, k), dtype=np.float32)
    bf16 = device.upload((values.view(np.uint32) >> 16).astype(np.uint16))
    fp16 = device.empty(rows * k * 2)
    gguf_cast_bf16_to_f16(bf16.ptr, fp16.ptr, rows * k, runtime=device.runtime)
    return bf16, fp16


@pytest.mark.parametrize("quant", sorted(LAUNCHERS))
@pytest.mark.parametrize("rows", (1, 200, 256, 300))
def test_single_projection_matches_the_smaller_tile_owner(device, quant, rows) -> None:
    rng = np.random.default_rng(rows)
    n, k = 2_560 + 64, 1_024  # A partial last output tile.
    weights = device.upload(_weights(rng, quant, n, k))
    x_bf16, x_fp16 = _activations(device, rng, rows, k)
    expected, actual = device.empty(rows * n * 2), device.empty(rows * n * 2)
    _reference(
        quant, x_bf16.ptr, x_fp16.ptr, weights.ptr, expected.ptr, rows, k, n,
        runtime=device.runtime,
    )
    LAUNCHERS[quant](
        x_fp16.ptr, weights.ptr, actual.ptr, rows, k, n, runtime=device.runtime
    )
    expected_host = device.download(expected, rows * n)
    assert np.any(expected_host)
    np.testing.assert_array_equal(device.download(actual, rows * n), expected_host)


@pytest.mark.parametrize("pair", sorted(PAIR_LAUNCHERS))
def test_gate_up_pair_matches_two_projections_and_silu(device, pair) -> None:
    rng = np.random.default_rng(5)
    rows, n, k = 270, 2_560 + 64, 1_024
    gate_quant, up_quant = pair.split("+")
    gate = device.upload(_weights(rng, gate_quant, n, k))
    up = device.upload(_weights(rng, up_quant, n, k))
    _x_bf16, x_fp16 = _activations(device, rng, rows, k)
    gate_out, up_out = device.empty(rows * n * 2), device.empty(rows * n * 2)
    expected, actual = device.empty(rows * n * 2), device.empty(rows * n * 2)
    for quant, weights, out in ((gate_quant, gate, gate_out), (up_quant, up, up_out)):
        LAUNCHERS[quant](
            x_fp16.ptr, weights.ptr, out.ptr, rows, k, n, runtime=device.runtime
        )
    silu_mul_separate_out_bf16(
        gate_out.ptr, up_out.ptr, expected.ptr, rows, n, runtime=device.runtime
    )
    PAIR_LAUNCHERS[pair](
        x_fp16.ptr, gate.ptr, up.ptr, actual.ptr, rows, k, n, runtime=device.runtime
    )
    np.testing.assert_array_equal(
        device.download(actual, rows * n), device.download(expected, rows * n)
    )
