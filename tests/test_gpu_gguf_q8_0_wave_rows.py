"""Products of one to eight rows with a raw Q8_0 matrix, against float64 and against each other."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as wave
from hipengine.kernels.registry import resolve
from hipengine.speculative.dflash2_native import _quantize_q8_0_raw, _to_bf16_bits
from tests.test_gpu_dflash2_native_forward import _from_bf16_bits, _has_gpu

GUARD = 7


def _run(runtime, x: np.ndarray, raw: np.ndarray, features: int, form: str) -> np.ndarray:
    rows, width = x.shape
    out = np.full(rows * features + GUARD, 12345, np.float32 if form.endswith("_f32") else np.uint16)
    buffers = []
    try:
        for array in (np.ascontiguousarray(x), raw, out):
            buffers.append(malloc(array.nbytes, runtime=runtime))
            copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes, runtime=runtime)
        wave.gguf_q8_0_wave_rows(*(b.ptr for b in buffers), rows, width, features, form=form, runtime=runtime)
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), buffers[2], out.nbytes, runtime=runtime)
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)
    assert (out[rows * features:] == 12345).all()
    return out[:rows * features].reshape(rows, features)


@pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
@pytest.mark.parametrize("form", wave.FORMS)
@pytest.mark.parametrize("width,features", [(256, 16), (2048, 64), (2816, 48)])
def test_products_match_float64_and_do_not_depend_on_the_number_of_rows(form, width, features):
    from hipengine.core.hip import get_hip_runtime

    rng = np.random.default_rng(width)
    raw = _quantize_q8_0_raw(rng.normal(0, 0.05, (features, width)).astype(np.float32))
    blocks = raw.reshape(features, width // 32, 34)
    scale = blocks[..., :2].copy().view(np.float16).astype(np.float64)
    weight = (blocks[..., 2:].copy().view(np.int8) * scale).reshape(features, width)
    x = rng.normal(0, 1, (wave.MOST_ROWS, width)).astype(np.float32)
    source, _, target = form.partition("_")
    given = {"f32": x, "f16": x.astype(np.float16), "bf16": _to_bf16_bits(x)}[source]
    seen = (_from_bf16_bits(given) if source == "bf16" else given).astype(np.float64)
    runtime = get_hip_runtime()
    full = _run(runtime, given, raw, features, form)
    for rows in range(1, wave.MOST_ROWS):
        np.testing.assert_array_equal(_run(runtime, given[:rows], raw, features, form), full[:rows])
    exact, size = seen @ weight.T, np.abs(seen) @ np.abs(weight).T
    if target == "f32":
        assert (np.abs(full - exact) <= 2.0**-20 * size).all()
    else:
        assert (np.abs(_from_bf16_bits(full) - exact) <= 2.0**-8 * np.abs(exact) + 2.0**-20 * size).all()


@pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
@pytest.mark.parametrize("f16", (False, True))
def test_several_matrices_in_one_launch_match_float64_at_every_width(f16):
    from hipengine.core.hip import get_hip_runtime

    runtime, rng, width = get_hip_runtime(), np.random.default_rng(7), 2048
    x = rng.normal(0, 1, (wave.MOST_ROWS, width)).astype(np.float32)
    given = x.astype(np.float16) if f16 else x
    dense = rng.normal(0, 0.05, (32, width)).astype(np.float32)
    parts = [(dense, dense.astype(np.float64), True)]
    for features in (512, 48):
        raw = _quantize_q8_0_raw(rng.normal(0, 0.05, (features, width)).astype(np.float32))
        blocks = raw.reshape(features, width // 32, 34)
        scale = blocks[..., :2].copy().view(np.float16).astype(np.float64)
        parts.append((raw, (blocks[..., 2:].copy().view(np.int8) * scale).reshape(features, width), False))
    full = None
    for rows in range(wave.MOST_ROWS, 0, -1):
        buffers = []

        def put(array):
            array = np.ascontiguousarray(array)
            buffers.append(malloc(array.nbytes, runtime=runtime))
            copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes, runtime=runtime)
            return buffers[-1]

        try:
            outs = [put(np.full(rows * len(exact) + GUARD, 7, np.float32)) for _, exact, _ in parts]
            wave.gguf_q8_0_wave_set(
                put(given[:rows]).ptr,
                [(put(stored).ptr, out.ptr, len(exact), flat) for (stored, exact, flat), out in zip(parts, outs, strict=True)],
                rows=rows, in_features=width, f16=f16, runtime=runtime)
            runtime.device_synchronize()
            got = []
            for (_, exact, _), out in zip(parts, outs, strict=True):
                values = np.empty(rows * len(exact) + GUARD, np.float32)
                copy_device_to_host(host_array_ptr(values), out, values.nbytes, runtime=runtime)
                assert (values[rows * len(exact):] == 7).all()
                got.append(values[:rows * len(exact)].reshape(rows, -1))
        finally:
            for buffer in buffers:
                free(buffer, runtime=runtime)
        full = got if full is None else full
        for (_, exact, _), some, every in zip(parts, got, full, strict=True):
            np.testing.assert_array_equal(some, every[:rows])
            seen = given[:rows].astype(np.float64)
            assert (np.abs(some - seen @ exact.T) <= 2.0**-20 * (np.abs(seen) @ np.abs(exact).T)).all()


def test_what_it_cannot_do_is_refused_before_a_launch():
    for rows, width, features in ((0, 256, 8), (9, 256, 8), (2, 128, 8), (2, 256, 0)):
        with pytest.raises(ValueError):
            wave.gguf_q8_0_wave_rows(1, 1, 1, rows, width, features)
    with pytest.raises(ValueError):
        wave.gguf_q8_0_wave_rows(1, 1, 1, 2, 256, 8, form="f16_bf16")
    for parts in ([], [(1, 1, 8, False)] * 5, [(1, 1, 0, False)]):
        with pytest.raises(ValueError):
            wave.gguf_q8_0_wave_set(1, parts, rows=2, in_features=256)
    with pytest.raises(ValueError, match="no set"):
        wave.gguf_q8_0_wave_set(1, [(1, 1, 8, False)], rows=2, in_features=256, form="f32_bf16")


@pytest.mark.parametrize("rows", (1, 3, 8))
def test_a_set_from_bf16_to_bf16_has_the_bits_of_its_products_alone(rows):
    from hipengine.core.hip import get_hip_runtime

    runtime, buffers, rng = get_hip_runtime(), [], np.random.default_rng(rows)

    def put(array):
        array = np.ascontiguousarray(array)
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes, runtime=runtime)
        return buffers[-1]

    def get(buffer, count):
        out = np.empty(count, np.uint16)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=runtime)
        return out

    width, sizes = 512, (48, 16, 32)
    try:
        x = put((rng.normal(0, 1, (rows, width)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
        weights = []
        for size in sizes:
            raw = rng.integers(0, 256, (size, width // 32, 34), dtype=np.uint8)
            raw[..., :2] = rng.uniform(1e-3, 1e-2, (size, width // 32)).astype(np.float16)[..., None].view(np.uint8)
            weights.append(put(raw))
        alone, together = ([put(np.full(rows * size + GUARD, 7, np.uint16)) for size in sizes] for _ in range(2))
        for weight, out, size in zip(weights, alone, sizes, strict=True):
            wave.gguf_q8_0_wave_rows(x.ptr, weight.ptr, out.ptr, rows, width, size, form="bf16_bf16", runtime=runtime)
        wave.gguf_q8_0_wave_set(
            x.ptr, [(weight.ptr, out.ptr, size, False) for weight, out, size in zip(weights, together, sizes, strict=True)],
            rows=rows, in_features=width, form="bf16_bf16", runtime=runtime)
        runtime.device_synchronize()
        for left, right, size in zip(alone, together, sizes, strict=True):
            left, right = get(left, rows * size + GUARD), get(right, rows * size + GUARD)
            assert (right[rows * size:] == 7).all() and right[:rows * size].any()
            np.testing.assert_array_equal(left, right)
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)


def test_every_form_is_registered_for_gfx1151():
    assert resolve(backend="hip_gfx1151", layer="linear_set", quant="gguf_q8_0", variant=wave.SET_VARIANT)
    assert resolve(backend="hip_gfx1151", layer="linear_set", quant="gguf_q8_0", variant=wave.BF16_SET_VARIANT)
    for form in wave.FORMS:
        assert resolve(backend="hip_gfx1151", layer="linear", quant="gguf_q8_0", variant=wave.variant(form))
