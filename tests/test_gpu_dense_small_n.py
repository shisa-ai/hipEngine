"""GPU correctness tests for the 2-8 row BF16 WMMA projection owner."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.linear.dense_small_n import (
    build_dense_small_n,
    dense_small_n_bf16_bf16_out,
    dense_small_n_bf16_f32_out,
    dense_small_n_f32_bf16w_f32_out,
    plan_dense_small_n_build,
)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


HIP_AVAILABLE = _hip_available()


@pytest.fixture(scope="module")
def library():
    if not HIP_AVAILABLE:
        pytest.skip("HIP runtime is not available")
    return build_dense_small_n(load=True)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    u32 += 0x7FFF + ((u32 >> 16) & 1)
    return (u32 >> 16).astype(np.uint16).reshape(f32.shape)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(u16.shape).copy()


def _rel_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9))


def _upload(array: np.ndarray):
    contiguous = np.ascontiguousarray(array)
    buffer = malloc(contiguous.nbytes)
    copy_host_to_device(buffer, host_array_ptr(contiguous), contiguous.nbytes)
    return buffer


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
@pytest.mark.parametrize("rows,in_features,out_features", [
    (2, 2560, 512),
    (4, 2560, 512),
    (8, 2560, 128),
    (3, 2048, 256),
    (7, 64, 16),
])
def test_small_n_bf16_output_matches_reference(rows, in_features, out_features, library) -> None:
    rng = np.random.default_rng(rows * 1000 + in_features + out_features)
    x = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32))
    weight = _f32_to_bf16_u16(
        rng.normal(0.0, 0.5, size=(out_features, in_features)).astype(np.float32)
    )
    x_buf = _upload(x)
    w_buf = _upload(weight)
    out_buf = malloc(rows * out_features * 2)
    try:
        dense_small_n_bf16_bf16_out(
            x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, in_features, out_features,
            library=library,
        )
        actual = np.empty((rows, out_features), dtype=np.uint16)
        copy_device_to_host(host_array_ptr(actual), out_buf, actual.nbytes)
        expected = _bf16_u16_to_f32(x) @ _bf16_u16_to_f32(weight).T
        assert np.all(np.isfinite(_bf16_u16_to_f32(actual)))
        assert _rel_l2(_bf16_u16_to_f32(actual), expected) < 5e-3
    finally:
        for buf in (x_buf, w_buf, out_buf):
            free(buf)


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
@pytest.mark.parametrize("rows,in_features,out_features", [
    (2, 2560, 512),
    (4, 2560, 512),
    (8, 2560, 128),
    (5, 2048, 256),
])
def test_small_n_bf16_hidden_f32_output_matches_reference(rows, in_features, out_features, library) -> None:
    rng = np.random.default_rng(rows * 3000 + in_features + out_features)
    x = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32))
    weight = _f32_to_bf16_u16(
        rng.normal(0.0, 0.5, size=(out_features, in_features)).astype(np.float32)
    )
    x_buf = _upload(x)
    w_buf = _upload(weight)
    out_buf = malloc(rows * out_features * 4)
    try:
        dense_small_n_bf16_f32_out(
            x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, in_features, out_features,
            library=library,
        )
        actual = np.empty((rows, out_features), dtype=np.float32)
        copy_device_to_host(host_array_ptr(actual), out_buf, actual.nbytes)
        expected = _bf16_u16_to_f32(x) @ _bf16_u16_to_f32(weight).T
        assert np.all(np.isfinite(actual))
        assert _rel_l2(actual, expected) < 2e-3
    finally:
        for buf in (x_buf, w_buf, out_buf):
            free(buf)


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
@pytest.mark.parametrize("rows,in_features,out_features", [
    (2, 2560, 512),
    (4, 2560, 512),
    (8, 2560, 128),
    (6, 2048, 256),
])
def test_small_n_f32_hidden_f32_output_matches_reference(rows, in_features, out_features, library) -> None:
    rng = np.random.default_rng(rows * 5000 + in_features + out_features)
    x = np.ascontiguousarray(
        rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32)
    )
    weight = _f32_to_bf16_u16(
        rng.normal(0.0, 0.5, size=(out_features, in_features)).astype(np.float32)
    )
    x_buf = _upload(x)
    w_buf = _upload(weight)
    out_buf = malloc(rows * out_features * 4)
    try:
        dense_small_n_f32_bf16w_f32_out(
            x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, in_features, out_features,
            library=library,
        )
        actual = np.empty((rows, out_features), dtype=np.float32)
        copy_device_to_host(host_array_ptr(actual), out_buf, actual.nbytes)
        expected = x @ _bf16_u16_to_f32(weight).T
        assert np.all(np.isfinite(actual))
        assert _rel_l2(actual, expected) < 5e-3
    finally:
        for buf in (x_buf, w_buf, out_buf):
            free(buf)


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
def test_small_n_repeated_launches_are_bit_identical(library) -> None:
    rows, in_features, out_features = 5, 2560, 512
    rng = np.random.default_rng(11)
    x = _f32_to_bf16_u16(
        rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32)
    )
    weight = _f32_to_bf16_u16(
        rng.normal(0.0, 0.5, size=(out_features, in_features)).astype(np.float32)
    )
    x_buf = _upload(x)
    w_buf = _upload(weight)
    out_bufs = [malloc(rows * out_features * 2) for _ in range(2)]
    try:
        for out_buf in out_bufs:
            dense_small_n_bf16_bf16_out(
                x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, in_features,
                out_features, library=library,
            )
        outputs = []
        for out_buf in out_bufs:
            out = np.empty((rows, out_features), dtype=np.uint16)
            copy_device_to_host(host_array_ptr(out), out_buf, out.nbytes)
            outputs.append(out)
        assert np.array_equal(outputs[0], outputs[1])
    finally:
        for buf in (x_buf, w_buf, *out_bufs):
            free(buf)


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
def test_small_n_rejects_unsupported_geometry(library) -> None:
    with pytest.raises(ValueError, match="rows between 2 and 8"):
        dense_small_n_bf16_bf16_out(1, 1, 1, 1, 2560, 512, library=library)
    with pytest.raises(ValueError, match="multiple of 64"):
        dense_small_n_bf16_bf16_out(1, 1, 1, 4, 2559, 512, library=library)
    with pytest.raises(ValueError, match="multiple of 16"):
        dense_small_n_bf16_bf16_out(1, 1, 1, 4, 2560, 511, library=library)


def test_small_n_build_plan_is_dry_runable() -> None:
    artifact = plan_dense_small_n_build()
    assert artifact.output_path.name == "dense_small_n.so"
    assert artifact.sources
