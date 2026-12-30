"""GPU correctness and determinism for the two-kernel dense-wide stream-K path."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc,
)
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_dense_wide as dw


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


def _random_q8_0_weight(out_features: int, in_features: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = in_features // 32
    raw = np.zeros((out_features, blocks, 34), dtype=np.uint8)
    scales = (rng.random((out_features, blocks), dtype=np.float32) * 0.04 + 0.01).astype(np.float16)
    raw[:, :, :2] = scales.view(np.uint8).reshape(out_features, blocks, 2)
    codes = rng.integers(-127, 128, size=(out_features, blocks, 32), dtype=np.int8)
    raw[:, :, 2:] = codes.view(np.uint8).reshape(out_features, blocks, 32)
    return raw.reshape(out_features, blocks * 34)


def _dequantize_weight(qweight: np.ndarray, in_features: int) -> np.ndarray:
    out_features = qweight.shape[0]
    blocks = qweight.reshape(out_features, in_features // 32, 34)
    scales = (np.ascontiguousarray(blocks[:, :, :2]).view(np.float16)
              .reshape(out_features, in_features // 32).astype(np.float64))
    codes = blocks[:, :, 2:].view(np.int8).astype(np.float64)
    return (scales[:, :, None] * codes).reshape(out_features, in_features)


def _f16_reference(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    xh = x.astype(np.float16).astype(np.float64)
    wh = weight.astype(np.float16).astype(np.float64)
    return xh @ wh.T


def _run(fn, x: np.ndarray, weight: np.ndarray, rows: int, k: int, n: int,
         runtime, library, *, slots=None, slots_nbytes: int = 0) -> np.ndarray:
    out = np.full((rows, n), np.float32(-7.25), dtype=np.float32)
    x_dev = malloc(x.nbytes, runtime=runtime)
    w_dev = malloc(weight.nbytes, runtime=runtime)
    out_dev = malloc(out.nbytes, runtime=runtime)
    try:
        copy_host_to_device(x_dev, host_array_ptr(x), runtime=runtime)
        copy_host_to_device(w_dev, host_array_ptr(weight), runtime=runtime)
        kwargs = {}
        if slots is not None:
            kwargs = dict(streamk_ptr=slots.ptr, streamk_nbytes=slots_nbytes)
        fn(x_dev.ptr, w_dev.ptr, out_dev.ptr, rows, k, n,
           library=library, runtime=runtime, **kwargs)
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), out_dev, runtime=runtime)
        return out
    finally:
        for buffer in (x_dev, w_dev, out_dev):
            free(buffer, runtime=runtime)


@pytest.mark.parametrize(("rows", "k", "n"), [
    (512, 10240, 320),  # production GR-down shape, ragged output columns
    (300, 4096, 320),   # ragged rows and output columns
    (256, 4096, 512),   # full tiles, underfilled grid
    (9, 8192, 256), (33, 8192, 256), (127, 8192, 256),  # short pieces of a prompt
])
def test_streamk_matches_baseline_and_float64_operator_gate(rows, k, n):
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    library = dw.build_gguf_q8_0_dense_wide(load=True, profile="prefill")
    rng = np.random.default_rng(4100 + rows)
    x = rng.normal(0.0, 0.1, (rows, k)).astype(np.float16)
    weight = _random_q8_0_weight(n, k, 4200 + rows)
    slots_nbytes = dw.dense_wide_streamk_slots_needed(rows, k, n)
    assert slots_nbytes > 0
    slots = malloc(slots_nbytes, runtime=runtime)
    try:
        base = _run(dw._WRAPPERS["dense_wide128x128_f16in_f32_f32_out"],
                    x, weight, rows, k, n, runtime, library)
        first = _run(dw._WRAPPERS["dense_wide128x128_f16in_f32_f32_out"],
                     x, weight, rows, k, n, runtime, library,
                     slots=slots, slots_nbytes=slots_nbytes)
        second = _run(dw._WRAPPERS["dense_wide128x128_f16in_f32_f32_out"],
                      x, weight, rows, k, n, runtime, library,
                      slots=slots, slots_nbytes=slots_nbytes)
    finally:
        free(slots, runtime=runtime)

    np.testing.assert_array_equal(first.view(np.uint32), second.view(np.uint32))
    diff = first.astype(np.float64) - base.astype(np.float64)
    base_norm = float(np.linalg.norm(base.astype(np.float64)))
    assert float(np.linalg.norm(diff)) <= 1e-4 * max(base_norm, 1.0)

    weight_f = _dequantize_weight(weight, k)
    f16_ref = _f16_reference(x, weight_f)
    f16_scale = float(np.max(np.abs(f16_ref)))
    assert float(np.max(np.abs(first - f16_ref))) <= 1e-3 * f16_scale

    exact_ref = x.astype(np.float64) @ weight_f.T
    exact_scale = float(np.max(np.abs(exact_ref)))
    rel_l2 = float(np.linalg.norm(first.astype(np.float64) - exact_ref)) / max(
        float(np.linalg.norm(exact_ref)), 1e-12)
    assert rel_l2 <= 2e-3  # operator gate: F16 operands, FP32 accumulate
    assert float(np.max(np.abs(first - exact_ref))) <= 1e-2 * exact_scale
