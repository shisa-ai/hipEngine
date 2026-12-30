"""D08-X2-K5 dense BF16 WMMA bulk prefill correctness fixtures."""

from __future__ import annotations

import numpy as np
import pytest


def _hip_available() -> bool:
    import ctypes

    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


requires_rocm = pytest.mark.skipif(not _hip_available(), reason="ROCm/HIP runtime unavailable")

from hipengine.core.hip import get_hip_runtime  # noqa: E402
from hipengine.core.memory import (  # noqa: E402
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (  # noqa: E402
    build_dense_gemv,
    dense_prefill_gemm_out_bf16,
    dense_prefill_wmma_out_bf16,
    dense_prefill_wmma_out_bf16_residual_bf16_out,
    register_dense_gemv_kernels,
)
from hipengine.loading.materialize import float_array_to_bf16_bits  # noqa: E402
from hipengine.quant.gguf import bf16_to_float32  # noqa: E402
from hipengine.kernels.registry import resolve  # noqa: E402


def test_dense_prefill_wmma_residual_sibling_is_registered() -> None:
    register_dense_gemv_kernels()
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="linear+residual",
            quant="bf16",
            variant="prefill_wmma_out_bf16_residual_bf16_out",
        )
        is dense_prefill_wmma_out_bf16_residual_bf16_out
    )


def test_dense_prefill_wmma_rejects_unaligned_k_before_launch() -> None:
    """The BK32 kernel cannot safely consume a partial final K tile."""

    with pytest.raises(ValueError, match="in_features % 32"):
        dense_prefill_wmma_out_bf16(
            1,
            2,
            3,
            16,
            1000,
            128,
            library=object(),
            runtime=object(),
        )


@requires_rocm
def test_dense_prefill_wmma_residual_preserves_rounded_bf16_boundary() -> None:
    rng = np.random.default_rng(20260816)
    rows, k, n = 16, 256, 128
    weights = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.08, size=(n, k)).astype(np.float32))
    )
    x = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.35, size=(rows, k)).astype(np.float32))
    )
    residual = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.2, size=(rows, n)).astype(np.float32))
    )
    projection = np.empty((rows, n), dtype=np.uint16)
    candidate = np.empty((rows, n), dtype=np.uint16)
    runtime = get_hip_runtime()
    library = build_dense_gemv(load=True)
    buffers = []

    def upload(array):
        buf = malloc(array.nbytes, runtime=runtime)
        buffers.append(buf)
        copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
        return buf

    try:
        x_dev = upload(x)
        weight_dev = upload(weights)
        residual_dev = upload(residual)
        projection_dev = malloc(projection.nbytes, runtime=runtime)
        candidate_dev = malloc(candidate.nbytes, runtime=runtime)
        buffers.extend((projection_dev, candidate_dev))
        dense_prefill_wmma_out_bf16(
            x_dev.ptr,
            weight_dev.ptr,
            projection_dev.ptr,
            rows,
            k,
            n,
            library=library,
            runtime=runtime,
        )
        dense_prefill_wmma_out_bf16_residual_bf16_out(
            x_dev.ptr,
            weight_dev.ptr,
            residual_dev.ptr,
            candidate_dev.ptr,
            rows,
            k,
            n,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(projection), projection_dev, runtime=runtime)
        copy_device_to_host(host_array_ptr(candidate), candidate_dev, runtime=runtime)
    finally:
        for buf in buffers:
            free(buf, runtime=runtime)

    expected = float_array_to_bf16_bits(
        bf16_to_float32(projection) + bf16_to_float32(residual)
    )
    assert np.array_equal(candidate, expected)


@pytest.mark.parametrize(
    ("n", "k", "rows"),
    [
        (128, 256, 16),
        (128, 512, 64),
        (256, 512, 20),   # non-multiple rows guard
        (384, 768, 33),   # multiple column blocks plus odd rows
    ],
)
@requires_rocm
def test_dense_prefill_wmma_matches_reference(n: int, k: int, rows: int) -> None:
    rng = np.random.default_rng(20260815)
    weights = rng.normal(0, 0.08, size=(n, k)).astype(np.float32)
    x = rng.normal(0, 0.35, size=(rows, k)).astype(np.float32)
    # Independent CPU oracle for the candidate's arithmetic contract: both BF16
    # inputs are narrowed to F16 before F32-accumulating WMMA. Use float64 for
    # the host contraction so the GPU candidate is not its own oracle.
    weights_bf16 = np.ascontiguousarray(float_array_to_bf16_bits(weights))
    x_bf16 = np.ascontiguousarray(float_array_to_bf16_bits(x))
    cpu_weights = bf16_to_float32(weights_bf16).astype(np.float16).astype(np.float64)
    cpu_x = bf16_to_float32(x_bf16).astype(np.float16).astype(np.float64)
    expected = cpu_x @ cpu_weights.T

    runtime = get_hip_runtime()
    library = build_dense_gemv(load=True)
    host_ref = np.empty((rows, n), dtype=np.uint16)
    host_got = np.empty((rows, n), dtype=np.uint16)
    buffers = []

    def upload(array):
        buf = malloc(array.nbytes, runtime=runtime)
        buffers.append(buf)
        copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
        return buf

    try:
        weights_dev = upload(weights_bf16)
        x_dev = upload(x_bf16)
        ref_out = malloc(host_ref.nbytes, runtime=runtime)
        got_out = malloc(host_got.nbytes, runtime=runtime)
        buffers.extend((ref_out, got_out))
        dense_prefill_gemm_out_bf16(
            x_dev.ptr, weights_dev.ptr, ref_out.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        dense_prefill_wmma_out_bf16(
            x_dev.ptr, weights_dev.ptr, got_out.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_ref), ref_out, runtime=runtime)
        copy_device_to_host(host_array_ptr(host_got), got_out, runtime=runtime)
    finally:
        for buf in buffers:
            free(buf, runtime=runtime)

    ref = bf16_to_float32(host_ref)
    got = bf16_to_float32(host_got)
    assert np.isfinite(got).all()
    # f16 WMMA operands round both inputs; scale-aware tolerance matches the
    # accepted quant WMMA prefill class.
    scale = max(float(np.abs(expected).max()), 1e-6)
    candidate_error = np.abs(got.astype(np.float64) - expected)
    assert candidate_error.max() <= 0.035 * scale
    assert float(np.mean(np.argmax(expected, 1) == np.argmax(got, 1))) >= 0.90
    assert np.abs(got.astype(np.float64) - ref.astype(np.float64)).max() <= 0.035 * scale
    assert float(np.mean(np.argmax(ref, 1) == np.argmax(got, 1))) >= 0.99


@pytest.mark.parametrize(
    ("rows", "k", "n"),
    [
        (17, 64, 64),
        (255, 128, 128),
        (256, 192, 200),
        (257, 256, 128),
        (512, 384, 320),
    ],
)
@requires_rocm
def test_dense_prefill_bf16_wmma256x64_matches_128_tile(
    rows: int, k: int, n: int
) -> None:
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        dense_prefill_bf16_wmma256x64_out_bf16,
        dense_prefill_bf16_wmma_out_bf16,
    )

    rng = np.random.default_rng(20261219)
    weights = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.08, size=(n, k)).astype(np.float32))
    )
    x = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.35, size=(rows, k)).astype(np.float32))
    )
    runtime = get_hip_runtime()
    library = build_dense_gemv(load=True)
    host_ref = np.empty((rows, n), dtype=np.uint16)
    host_64 = np.empty((rows, n), dtype=np.uint16)
    buffers = []

    def upload(array):
        buf = malloc(array.nbytes, runtime=runtime)
        buffers.append(buf)
        copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
        return buf

    try:
        x_dev = upload(x)
        w_dev = upload(weights)
        ref_dev = malloc(host_ref.nbytes, runtime=runtime)
        out64_dev = malloc(host_64.nbytes, runtime=runtime)
        buffers.extend((ref_dev, out64_dev))
        dense_prefill_bf16_wmma_out_bf16(
            x_dev.ptr, w_dev.ptr, ref_dev.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        dense_prefill_bf16_wmma256x64_out_bf16(
            x_dev.ptr, w_dev.ptr, out64_dev.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_ref), ref_dev, runtime=runtime)
        copy_device_to_host(host_array_ptr(host_64), out64_dev, runtime=runtime)
    finally:
        for buf in buffers:
            free(buf, runtime=runtime)

    assert np.array_equal(host_64, host_ref)
    assert np.isfinite(bf16_to_float32(host_64)).all()
    expected = (
        bf16_to_float32(x).astype(np.float64)
        @ bf16_to_float32(weights).astype(np.float64).T
    )
    got = bf16_to_float32(host_64).astype(np.float64)
    scale = max(float(np.abs(expected).max()), 1e-6)
    assert float(np.abs(got - expected).max()) <= 1.0e-2 * scale


@requires_rocm
def test_dense_prefill_bf16_wmma256_rejects_unaligned_k() -> None:
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        dense_prefill_bf16_wmma256x64_out_bf16,
    )

    with pytest.raises(ValueError, match="in_features % 32"):
        dense_prefill_bf16_wmma256x64_out_bf16(
            1, 2, 3, 16, 40, 128, library=object(), runtime=object()
        )


@pytest.mark.parametrize(
    ("rows", "k", "n"),
    [
        (1, 32, 1),
        (31, 64, 63),
        (32, 96, 64),
        (33, 128, 65),
        (129, 256, 130),
        (16, 6656, 1664),  # Glimmer DFlash2 convolution coefficients.
    ],
)
@requires_rocm
def test_dense_prefill_bf16_wmma_small_tiles_match_reference(
    rows: int, k: int, n: int
) -> None:
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        dense_prefill_bf16_wmma_bf16_out,
        dense_prefill_bf16_wmma_f32_out,
    )

    rng = np.random.default_rng(20261218)
    weights = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.08, size=(n, k)).astype(np.float32))
    )
    x = np.ascontiguousarray(
        float_array_to_bf16_bits(rng.normal(0, 0.35, size=(rows, k)).astype(np.float32))
    )
    expected = (
        bf16_to_float32(x).astype(np.float64)
        @ bf16_to_float32(weights).astype(np.float64).T
    )
    runtime = get_hip_runtime()
    library = build_dense_gemv(load=True)
    host_f32 = np.empty((rows, n), dtype=np.float32)
    host_bf16 = np.empty((rows, n), dtype=np.uint16)
    buffers = []

    def upload(array):
        buf = malloc(array.nbytes, runtime=runtime)
        buffers.append(buf)
        copy_host_to_device(buf, host_array_ptr(array), runtime=runtime)
        return buf

    try:
        x_dev = upload(x)
        w_dev = upload(weights)
        f32_dev = malloc(host_f32.nbytes, runtime=runtime)
        bf16_dev = malloc(host_bf16.nbytes, runtime=runtime)
        buffers.extend((f32_dev, bf16_dev))
        dense_prefill_bf16_wmma_f32_out(
            x_dev.ptr, w_dev.ptr, f32_dev.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        dense_prefill_bf16_wmma_bf16_out(
            x_dev.ptr, w_dev.ptr, bf16_dev.ptr, rows, k, n,
            library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_f32), f32_dev, runtime=runtime)
        copy_device_to_host(host_array_ptr(host_bf16), bf16_dev, runtime=runtime)
    finally:
        for buf in buffers:
            free(buf, runtime=runtime)

    scale = max(float(np.abs(expected).max()), 1e-6)
    assert np.isfinite(host_f32).all()
    assert np.isfinite(bf16_to_float32(host_bf16)).all()
    assert float(np.abs(host_f32.astype(np.float64) - expected).max()) <= 2.0e-3 * scale
    bf16_vals = bf16_to_float32(host_bf16).astype(np.float64)
    assert float(np.abs(bf16_vals - expected).max()) <= 1.0e-2 * scale
    assert np.array_equal(
        host_bf16, float_array_to_bf16_bits(host_f32.astype(np.float32))
    )
