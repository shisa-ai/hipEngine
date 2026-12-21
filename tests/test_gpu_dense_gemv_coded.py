"""Lossless 12-bit coded BF16 GEMV: exactness and exception paths."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear import (
    dense_gemv_bf16_f32_out,
    dense_gemv_coded_out_bf16,
    dense_gemv_coded_out_f32,
    dense_gemv_out_bf16,
)
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.bf16_12bit import encode_bf16_12bit
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


def _clustered_bits(rows: int, cols: int, *, base: int = 60, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sign = rng.integers(0, 2, size=(rows, cols), dtype=np.uint16)
    exponent_high = (base + rng.integers(0, 8, size=(rows, cols))).astype(np.uint16)
    exponent_low = rng.integers(0, 2, size=(rows, cols), dtype=np.uint16)
    mantissa = rng.integers(0, 128, size=(rows, cols), dtype=np.uint16)
    return ((sign << 15) | (exponent_high << 8) | (exponent_low << 7) | mantissa).astype(
        np.uint16
    )


def _run_pair(
    runtime,
    x_bits: np.ndarray,
    bits: np.ndarray,
    coded,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    threads: int = 256,
):
    out_bf16 = np.empty((rows, out_features), dtype=np.uint16)
    out_coded_bf16 = np.empty((rows, out_features), dtype=np.uint16)
    out_f32 = np.empty((rows, out_features), dtype=np.float32)
    out_coded_f32 = np.empty((rows, out_features), dtype=np.float32)
    buffers = []

    def alloc(array, upload=False):
        buf = malloc(array.nbytes, runtime=runtime)
        buffers.append(buf)
        if upload:
            copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
        return buf

    try:
        dx = alloc(x_bits, True)
        dw = alloc(bits, True)
        dp = alloc(coded.packed, True)
        deo = alloc(coded.exception_offsets, True)
        dep = alloc(coded.exception_positions, True) if coded.exception_count else None
        deb = alloc(coded.exception_bits, True) if coded.exception_count else None
        dbm = alloc(coded.chunk_bitmap, True) if coded.exception_count else None
        dob = alloc(out_bf16)
        doc = alloc(out_coded_bf16)
        dof = alloc(out_f32)
        docf = alloc(out_coded_f32)
        bitmap_bytes = int(coded.chunk_bitmap.shape[1]) if dbm is not None else 0
        dense_gemv_out_bf16(
            dx.ptr, dw.ptr, dob.ptr,
            rows=rows, in_features=in_features, out_features=out_features,
            threads=threads, runtime=runtime,
        )
        dense_gemv_bf16_f32_out(
            dx.ptr, dw.ptr, dof.ptr,
            rows=rows, in_features=in_features, out_features=out_features,
            threads=threads, runtime=runtime,
        )
        dense_gemv_coded_out_bf16(
            dx.ptr, dp.ptr, coded.base,
            deo.ptr, dep.ptr if dep is not None else 0, deb.ptr if deb is not None else 0,
            dbm.ptr if dbm is not None else 0, bitmap_bytes, coded.exception_count,
            doc.ptr, rows=rows, in_features=in_features, out_features=out_features,
            threads=threads, runtime=runtime,
        )
        dense_gemv_coded_out_f32(
            dx.ptr, dp.ptr, coded.base,
            deo.ptr, dep.ptr if dep is not None else 0, deb.ptr if deb is not None else 0,
            dbm.ptr if dbm is not None else 0, bitmap_bytes, coded.exception_count,
            docf.ptr, rows=rows, in_features=in_features, out_features=out_features,
            threads=threads, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out_bf16), dob, runtime=runtime)
        copy_device_to_host(host_array_ptr(out_coded_bf16), doc, runtime=runtime)
        copy_device_to_host(host_array_ptr(out_f32), dof, runtime=runtime)
        copy_device_to_host(host_array_ptr(out_coded_f32), docf, runtime=runtime)
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=runtime)
    return out_bf16, out_coded_bf16, out_f32, out_coded_f32


@pytest.mark.parametrize("rows", (1, 2, 3, 4))
@pytest.mark.parametrize("in_features", (256, 2048, 2056, 4096))
def test_coded_gemv_is_bit_identical_to_bf16_with_exceptions(
    rows: int, in_features: int
) -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rng = np.random.default_rng(0xC0DE + rows + in_features)
    out_features = 64
    bits = _clustered_bits(out_features, in_features, seed=rows + in_features)
    bits[0, 1] = np.uint16(0x2000)
    bits[out_features - 1, in_features - 1] = np.uint16(0x5001)
    coded = encode_bf16_12bit(bits)
    assert coded is not None
    assert coded.exception_count == 2
    x_bits = float_array_to_bf16_bits(
        rng.standard_normal((rows, in_features), dtype=np.float32).astype(np.float32)
    )
    out_bf16, out_coded_bf16, out_f32, out_coded_f32 = _run_pair(
        runtime, x_bits, bits, coded,
        rows=rows, in_features=in_features, out_features=out_features,
    )
    np.testing.assert_array_equal(out_coded_bf16, out_bf16)
    np.testing.assert_array_equal(out_coded_f32.view(np.uint32), out_f32.view(np.uint32))


def test_coded_gemv_handles_zero_exceptions_and_tail_path() -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    in_features, out_features = 512, 32
    bits = _clustered_bits(out_features, in_features, seed=99)
    coded = encode_bf16_12bit(bits)
    assert coded is not None and coded.exception_count == 0
    x_bits = float_array_to_bf16_bits(
        np.random.default_rng(5).standard_normal((2, in_features)).astype(np.float32)
    )
    out_bf16, out_coded_bf16, out_f32, out_coded_f32 = _run_pair(
        runtime, x_bits, bits, coded,
        rows=2, in_features=in_features, out_features=out_features,
    )
    np.testing.assert_array_equal(out_coded_bf16, out_bf16)
    np.testing.assert_array_equal(out_coded_f32.view(np.uint32), out_f32.view(np.uint32))


def test_coded_gemv_decodes_all_bf16_bit_patterns() -> None:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    bits = np.arange(65536, dtype=np.uint32).astype(np.uint16).reshape(256, 256)
    coded = encode_bf16_12bit(bits, max_escape_fraction=1.0)
    assert coded is not None
    x_bits = float_array_to_bf16_bits(np.ones((1, 256), dtype=np.float32))
    out_bf16, out_coded_bf16, out_f32, out_coded_f32 = _run_pair(
        runtime, x_bits, bits, coded,
        rows=1, in_features=256, out_features=256,
    )
    np.testing.assert_array_equal(out_coded_bf16, out_bf16)
    np.testing.assert_array_equal(out_coded_f32.view(np.uint32), out_f32.view(np.uint32))
