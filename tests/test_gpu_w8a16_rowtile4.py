"""GPU operator gate for the W8A16 four-row row-tile linear kernel."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def test_w8a16_rowtile4_matches_lowp_bitwise_and_reference():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_linear_bf16_lowp_out,
        w8a16_rowtile4_out_bf16,
    )
    from hipengine.quant.w8a16 import dequantize_w8a16_per_output

    runtime = get_hip_runtime()
    rng = np.random.default_rng(11)
    for hidden, out_features in ((35, 17), (3074, 300), (768, 3072)):
        qweight = rng.integers(-127, 128, size=(out_features, hidden), dtype=np.int8)
        scales = (rng.random(out_features, dtype=np.float32) * 0.02 + 0.001).astype(
            np.float32
        )
        reference_weight = dequantize_w8a16_per_output(qweight, scales).astype(np.float64)
        for rows in (1, 2, 3, 4):
            x = rng.standard_normal(rows * hidden).astype(np.float32)
            xb = (x.view(np.uint32) >> 16).astype(np.uint16)
            x_ptr = runtime.malloc(xb.nbytes)
            w_ptr = runtime.malloc(qweight.nbytes)
            s_ptr = runtime.malloc(scales.nbytes)
            lowp_ptr = runtime.malloc(rows * out_features * 2)
            tile_ptr = runtime.malloc(rows * out_features * 2)
            try:
                runtime.memcpy(
                    x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE
                )
                runtime.memcpy(
                    w_ptr, qweight.ctypes.data, qweight.nbytes, HipMemcpyKind.HOST_TO_DEVICE
                )
                runtime.memcpy(
                    s_ptr, scales.ctypes.data, scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE
                )
                for row in range(rows):
                    w8a16_linear_bf16_lowp_out(
                        x_ptr + row * hidden * 2,
                        w_ptr,
                        s_ptr,
                        lowp_ptr + row * out_features * 2,
                        1,
                        hidden,
                        out_features,
                        threads=128,
                        runtime=runtime,
                    )
                w8a16_rowtile4_out_bf16(
                    x_ptr,
                    w_ptr,
                    s_ptr,
                    tile_ptr,
                    rows,
                    hidden,
                    out_features,
                    runtime=runtime,
                )
                runtime.stream_synchronize(0)
                lowp = np.empty((rows, out_features), dtype=np.uint16)
                tile = np.empty_like(lowp)
                runtime.memcpy(
                    lowp.ctypes.data, lowp_ptr, lowp.nbytes, HipMemcpyKind.DEVICE_TO_HOST
                )
                runtime.memcpy(
                    tile.ctypes.data, tile_ptr, tile.nbytes, HipMemcpyKind.DEVICE_TO_HOST
                )
                np.testing.assert_array_equal(tile, lowp)
                actual = (tile.astype(np.uint32) << 16).view(np.float32).reshape(rows, out_features)
                x_bf16 = (xb.astype(np.uint32) << 16).view(np.float32).reshape(rows, hidden)
                expected = x_bf16.astype(np.float64) @ reference_weight.T
                rel_l2 = float(
                    np.linalg.norm(actual.astype(np.float64) - expected)
                    / max(np.linalg.norm(expected), 1e-12)
                )
                assert rel_l2 <= 8e-3
            finally:
                for ptr in (x_ptr, w_ptr, s_ptr, lowp_ptr, tile_ptr):
                    runtime.free(ptr)


def test_w8a16_rowtile4_rejects_rows_above_four():
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import w8a16_rowtile4_out_bf16

    with pytest.raises(ValueError, match="rows must be between 1 and 4"):
        w8a16_rowtile4_out_bf16(0, 0, 0, 0, 5, 8, 8)


@pytest.mark.parametrize(
    ("width", "max_rows", "kernel_name"),
    [(8, 8, "w8a16_rowtile8_out_bf16"), (16, 16, "w8a16_rowtile16_out_bf16")],
)
def test_w8a16_wide_rowtiles_match_lowp_bitwise(
    width: int, max_rows: int, kernel_name: str
):
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant import w8a16_linear
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_linear_bf16_lowp_out,
    )

    kernel = getattr(w8a16_linear, kernel_name)
    runtime = get_hip_runtime()
    rng = np.random.default_rng(19)
    hidden, out_features = 3074, 67
    qweight = rng.integers(-127, 128, size=(out_features, hidden), dtype=np.int8)
    scales = (rng.random(out_features, dtype=np.float32) * 0.02 + 0.001).astype(
        np.float32
    )
    for rows in (1, 3, 4, 5, 7, 8, 9, max_rows):
        if rows > max_rows:
            continue
        x = rng.standard_normal(rows * hidden).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(qweight.nbytes)
        s_ptr = runtime.malloc(scales.nbytes)
        lowp_ptr = runtime.malloc(rows * out_features * 2)
        tile_ptr = runtime.malloc(rows * out_features * 2)
        try:
            runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(w_ptr, qweight.ctypes.data, qweight.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(s_ptr, scales.ctypes.data, scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            for row in range(rows):
                w8a16_linear_bf16_lowp_out(
                    x_ptr + row * hidden * 2,
                    w_ptr,
                    s_ptr,
                    lowp_ptr + row * out_features * 2,
                    1,
                    hidden,
                    out_features,
                    threads=128,
                    runtime=runtime,
                )
            kernel(
                x_ptr,
                w_ptr,
                s_ptr,
                tile_ptr,
                rows,
                hidden,
                out_features,
                runtime=runtime,
            )
            runtime.stream_synchronize(0)
            lowp = np.empty((rows, out_features), dtype=np.uint16)
            tile = np.empty_like(lowp)
            runtime.memcpy(lowp.ctypes.data, lowp_ptr, lowp.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(tile.ctypes.data, tile_ptr, tile.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(tile, lowp)
        finally:
            for ptr in (x_ptr, w_ptr, s_ptr, lowp_ptr, tile_ptr):
                runtime.free(ptr)


def test_w8a16_wide_rowtiles_match_lowp_aligned_bitwise():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant import w8a16_linear
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_linear_bf16_lowp_out,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(31)
    hidden, out_features = 768, 33
    qweight = rng.integers(-127, 128, size=(out_features, hidden), dtype=np.int8)
    scales = (rng.random(out_features, dtype=np.float32) * 0.02 + 0.001).astype(
        np.float32
    )
    for kernel_name, max_rows in (
        ("w8a16_rowtile8_out_bf16", 8),
        ("w8a16_rowtile16_out_bf16", 16),
    ):
        kernel = getattr(w8a16_linear, kernel_name)
        for rows in (max_rows - 1, max_rows):
            x = rng.standard_normal(rows * hidden).astype(np.float32)
            xb = (x.view(np.uint32) >> 16).astype(np.uint16)
            x_ptr = runtime.malloc(xb.nbytes)
            w_ptr = runtime.malloc(qweight.nbytes)
            s_ptr = runtime.malloc(scales.nbytes)
            lowp_ptr = runtime.malloc(rows * out_features * 2)
            tile_ptr = runtime.malloc(rows * out_features * 2)
            try:
                runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                runtime.memcpy(w_ptr, qweight.ctypes.data, qweight.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                runtime.memcpy(s_ptr, scales.ctypes.data, scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                for row in range(rows):
                    w8a16_linear_bf16_lowp_out(
                        x_ptr + row * hidden * 2,
                        w_ptr,
                        s_ptr,
                        lowp_ptr + row * out_features * 2,
                        1,
                        hidden,
                        out_features,
                        threads=128,
                        runtime=runtime,
                    )
                kernel(
                    x_ptr, w_ptr, s_ptr, tile_ptr, rows, hidden, out_features,
                    runtime=runtime,
                )
                runtime.stream_synchronize(0)
                lowp = np.empty((rows, out_features), dtype=np.uint16)
                tile = np.empty_like(lowp)
                runtime.memcpy(lowp.ctypes.data, lowp_ptr, lowp.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
                runtime.memcpy(tile.ctypes.data, tile_ptr, tile.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
                np.testing.assert_array_equal(tile, lowp)
            finally:
                for ptr in (x_ptr, w_ptr, s_ptr, lowp_ptr, tile_ptr):
                    runtime.free(ptr)


def test_w8a16_wide_rowtiles_reject_rows_above_width():
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_rowtile16_out_bf16,
        w8a16_rowtile8_out_bf16,
    )

    with pytest.raises(ValueError, match="rows must be between 1 and 8"):
        w8a16_rowtile8_out_bf16(0, 0, 0, 0, 9, 8, 8)
    with pytest.raises(ValueError, match="rows must be between 1 and 16"):
        w8a16_rowtile16_out_bf16(0, 0, 0, 0, 17, 8, 8)


def test_w8a16_prefill_wmma128_matches_reference_and_edge_shapes():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_prefill_wmma128_out_bf16,
    )
    from hipengine.quant.w8a16 import dequantize_w8a16_per_output

    runtime = get_hip_runtime()
    rng = np.random.default_rng(23)
    cases = (
        (1, 32, 1),
        (7, 96, 63),
        (65, 128, 64),
        (129, 160, 130),
        (257, 64, 129),
        (33, 3072, 128),
    )
    for rows, hidden, out_features in cases:
        qweight = rng.integers(-127, 128, size=(out_features, hidden), dtype=np.int8)
        scales = (rng.random(out_features, dtype=np.float32) * 0.02 + 0.001).astype(
            np.float32
        )
        reference_weight = dequantize_w8a16_per_output(qweight, scales).astype(np.float64)
        x = rng.standard_normal(rows * hidden).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(qweight.nbytes)
        s_ptr = runtime.malloc(scales.nbytes)
        out_ptr = runtime.malloc(rows * out_features * 2)
        try:
            runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(w_ptr, qweight.ctypes.data, qweight.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(s_ptr, scales.ctypes.data, scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            w8a16_prefill_wmma128_out_bf16(
                x_ptr,
                w_ptr,
                s_ptr,
                out_ptr,
                rows,
                hidden,
                out_features,
                runtime=runtime,
            )
            runtime.stream_synchronize(0)
            actual_bits = np.empty((rows, out_features), dtype=np.uint16)
            runtime.memcpy(
                actual_bits.ctypes.data,
                out_ptr,
                actual_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            actual = (
                (actual_bits.astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(rows, out_features)
            )
            x_bf16 = (xb.astype(np.uint32) << 16).view(np.float32).reshape(rows, hidden)
            expected = x_bf16.astype(np.float64) @ reference_weight.T
            rel_l2 = float(
                np.linalg.norm(actual.astype(np.float64) - expected)
                / max(np.linalg.norm(expected), 1e-12)
            )
            assert rel_l2 <= 1.0e-2
        finally:
            for ptr in (x_ptr, w_ptr, s_ptr, out_ptr):
                runtime.free(ptr)


def test_w8a16_prefill_wmma256x64_matches_wmma128_bitwise():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_prefill_wmma128_out_bf16,
        w8a16_prefill_wmma256x64_out_bf16,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(29)
    cases = (
        (1, 32, 1),
        (17, 64, 64),
        (255, 128, 128),
        (257, 192, 130),
        (512, 384, 320),
        (513, 64, 129),
    )
    for rows, hidden, out_features in cases:
        qweight = rng.integers(-127, 128, size=(out_features, hidden), dtype=np.int8)
        scales = (rng.random(out_features, dtype=np.float32) * 0.02 + 0.001).astype(
            np.float32
        )
        x = rng.standard_normal(rows * hidden).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(qweight.nbytes)
        s_ptr = runtime.malloc(scales.nbytes)
        ref_ptr = runtime.malloc(rows * out_features * 2)
        out_ptr = runtime.malloc(rows * out_features * 2)
        try:
            runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(w_ptr, qweight.ctypes.data, qweight.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(s_ptr, scales.ctypes.data, scales.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            w8a16_prefill_wmma128_out_bf16(
                x_ptr, w_ptr, s_ptr, ref_ptr, rows, hidden, out_features,
                runtime=runtime,
            )
            w8a16_prefill_wmma256x64_out_bf16(
                x_ptr, w_ptr, s_ptr, out_ptr, rows, hidden, out_features,
                runtime=runtime,
            )
            runtime.stream_synchronize(0)
            ref_bits = np.empty((rows, out_features), dtype=np.uint16)
            out_bits = np.empty((rows, out_features), dtype=np.uint16)
            runtime.memcpy(ref_bits.ctypes.data, ref_ptr, ref_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(out_bits.ctypes.data, out_ptr, out_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            assert np.array_equal(out_bits, ref_bits)
        finally:
            for ptr in (x_ptr, w_ptr, s_ptr, ref_ptr, out_ptr):
                runtime.free(ptr)


def test_w8a16_prefill_wmma128_rejects_unaligned_hidden():
    from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
        w8a16_prefill_wmma128_out_bf16,
    )

    with pytest.raises(ValueError, match="divisible by 32"):
        w8a16_prefill_wmma128_out_bf16(0, 0, 0, 0, 16, 40, 64)
