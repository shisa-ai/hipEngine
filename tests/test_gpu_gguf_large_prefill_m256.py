"""Correctness and operator-gate checks for the dense GGUF prefill owners.

The 256x128 kernels serve Q4_K pack8, Q6_K raw, Q8_0 T16 and raw Q5_K full
prefill chunks; gfx1151 routes Q8_0 chunks up to 1024 rows to the 128x64
occupancy owner and Q5_K to the pipelined vector-staged kernel. Q4_K pack8,
Q6_K raw and Q8_0 T16 stay bit-exact to their registered rollback kernels;
the exact Q5_K 256x128 owner stays bit-exact to its 128x64 owner, while the
pipelined FP16-staged Q5_K owner is gated against the float64 reference.
"""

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
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    build_gguf_k_gemv,
    gguf_q5_k_wmma128_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_prefill import (
    build_gguf_q4_k_prefill,
    gguf_q4_k_pack8_wmma_m256_bf16_bf16_out,
    gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out,
    gguf_q5_k_wmma_m256_bf16_bf16_out,
    gguf_q5_k_wmma_m256_vec_bf16_bf16_out,
    gguf_q6_k_wmma_m256_bf16_bf16_out,
    gguf_q6_k_wmma_m256x64_bf16_bf16_out,
    gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m256_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m256x64_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
    build_gguf_q8_0_t16_prefill,
    gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out,
)
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from hipengine.quant.gguf_q4_k import repack_gguf_q4_k_pack8
from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16
from tests._gguf_synthetic_weights import make_q6_k_weight
from tests.test_gpu_gguf_k_gemv import make_q5_k_weight, make_q8_0_weight
from tests.test_gpu_gguf_q4_k_gemv import make_q4_k_weight

_ROWS = (1, 7, 33, 255, 256, 257, 1025)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    u32 = u32 + 0x7FFF + ((u32 >> 16) & 1)
    return (u32 >> 16).astype(np.uint16)


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _activation(rows: int, in_features: int, *, seed: int, large_row: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 0.1, (rows, in_features)).astype(np.float32)
    if large_row:
        values[0] = 131072.0
    return _bf16_bits(values)


def _reference(
    activation_bits: np.ndarray,
    weight: np.ndarray,
    quant: GGMLQuantizationType,
    out_features: int,
    in_features: int,
) -> np.ndarray:
    x = _bf16_to_f32(activation_bits).astype(np.float64)
    w = dequantize_gguf_data(weight, quant).reshape(out_features, in_features)
    return x @ w.astype(np.float64).T


class _DeviceBuffers:
    def __init__(self) -> None:
        self._buffers = []
        from hipengine.core.hip import get_hip_runtime

        self.runtime = get_hip_runtime()

    def upload(self, array: np.ndarray):
        host = np.ascontiguousarray(array)
        buffer = malloc(host.nbytes, runtime=self.runtime)
        copy_host_to_device(
            buffer,
            host_array_ptr(host),
            runtime=self.runtime,
        )
        self._buffers.append(buffer)
        return buffer

    def allocate(self, nbytes: int):
        buffer = malloc(nbytes, runtime=self.runtime)
        self._buffers.append(buffer)
        return buffer

    def download(self, buffer, shape: tuple[int, int], dtype=np.uint16) -> np.ndarray:
        host = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(host), buffer, host.nbytes, runtime=self.runtime)
        return host

    def close(self) -> None:
        for buffer in reversed(self._buffers):
            free(buffer, runtime=self.runtime)
        self._buffers.clear()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q4_k_pack8_m256_is_exact_to_rollback_and_reference() -> None:
    in_features, out_features = 512, 256
    raw = make_q4_k_weight(out_features, in_features)
    packed = repack_gguf_q4_k_pack8(raw)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        qweight = buffers.upload(packed.qweight)
        scales = buffers.upload(packed.scales)
        mins = buffers.upload(packed.mins)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows)
            x_dev = buffers.upload(x)
            gguf_q4_k_pack8_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                qweight.ptr,
                scales.ptr,
                mins.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out(
                x_dev.ptr,
                qweight.ptr,
                scales.ptr,
                mins.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                tile_m=64,
                tile_n=16,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            rollback = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, rollback)
            reference = _reference(
                x, raw, GGMLQuantizationType.Q4_K, out_features, in_features
            )
            diff = _bf16_to_f32(candidate).astype(np.float64) - reference
            assert np.isfinite(diff).all()
            rel_l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
            assert rel_l2 <= 2e-3
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q5_k_m256_is_exact_to_rollback_and_reference() -> None:
    in_features, out_features = 512, 71
    raw = make_q5_k_weight(out_features, in_features)
    library = build_gguf_q4_k_prefill(load=True)
    rollback_library = build_gguf_k_gemv(load=True)
    buffers = _DeviceBuffers()
    try:
        weight_dev = buffers.upload(raw)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 1)
            x_dev = buffers.upload(x)
            gguf_q5_k_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            gguf_q5_k_wmma128_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                threads=128,
                library=rollback_library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            rollback = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, rollback)
            reference = _reference(
                x, raw, GGMLQuantizationType.Q5_K, out_features, in_features
            )
            diff = _bf16_to_f32(candidate).astype(np.float64) - reference
            assert np.isfinite(diff).all()
            rel_l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
            assert rel_l2 <= 8e-3
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q5_k_m256_retains_bf16_exponent_range() -> None:
    in_features, out_features, rows = 512, 71, 7
    raw = make_q5_k_weight(out_features, in_features)
    x = _activation(rows, in_features, seed=7, large_row=True)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        x_dev = buffers.upload(x)
        weight_dev = buffers.upload(raw)
        out_dev = buffers.allocate(rows * out_features * 2)
        gguf_q5_k_wmma_m256_bf16_bf16_out(
            x_dev.ptr,
            weight_dev.ptr,
            out_dev.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=buffers.runtime,
        )
        buffers.runtime.device_synchronize()
        out = buffers.download(out_dev, (rows, out_features))
        assert np.isfinite(_bf16_to_f32(out)).all()
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q5_k_m256_vec_matches_reference_and_retains_range() -> None:
    in_features, out_features = 512, 71
    raw = make_q5_k_weight(out_features, in_features)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        weight_dev = buffers.upload(raw)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 11)
            x_dev = buffers.upload(x)
            gguf_q5_k_wmma_m256_vec_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            reference = _reference(
                x, raw, GGMLQuantizationType.Q5_K, out_features, in_features
            )
            diff = _bf16_to_f32(candidate).astype(np.float64) - reference
            assert np.isfinite(diff).all()
            rel_l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
            assert rel_l2 <= 8e-3
        rows = 7
        x = _activation(rows, in_features, seed=7, large_row=True)
        x_dev = buffers.upload(x)
        gguf_q5_k_wmma_m256_vec_bf16_bf16_out(
            x_dev.ptr,
            weight_dev.ptr,
            out_dev.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=buffers.runtime,
        )
        buffers.runtime.device_synchronize()
        out = buffers.download(out_dev, (rows, out_features))
        assert np.isfinite(_bf16_to_f32(out)).all()
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q6_k_m256_is_exact_to_rollback_and_reference() -> None:
    in_features, out_features = 512, 128
    raw = make_q6_k_weight(out_features, in_features)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        weight_dev = buffers.upload(raw)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 2)
            x_dev = buffers.upload(x)
            gguf_q6_k_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            rollback = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, rollback)
            reference = _reference(
                x, raw, GGMLQuantizationType.Q6_K, out_features, in_features
            )
            diff = _bf16_to_f32(candidate).astype(np.float64) - reference
            assert np.isfinite(diff).all()
            rel_l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
            assert rel_l2 <= 2e-3
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q8_0_t16_m256_is_exact_to_rollback_and_reference() -> None:
    in_features, out_features = 256, 128
    raw = make_q8_0_weight(out_features, in_features)
    packed = repack_gguf_q8_0_tile16(raw)
    library = build_gguf_q4_k_prefill(load=True)
    rollback_library = build_gguf_q8_0_t16_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        tiles_dev = buffers.upload(packed.tiles)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 3)
            x_dev = buffers.upload(x)
            gguf_q8_0_t16_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=rollback_library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            rollback = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, rollback)
            reference = _reference(
                x, raw, GGMLQuantizationType.Q8_0, out_features, in_features
            )
            diff = _bf16_to_f32(candidate).astype(np.float64) - reference
            assert np.isfinite(diff).all()
            rel_l2 = np.linalg.norm(diff) / np.linalg.norm(reference)
            assert rel_l2 <= 2e-3
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q6_k_m256x64_is_exact_to_m256() -> None:
    in_features, out_features = 2048, 512
    raw = make_q6_k_weight(out_features, in_features)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        weight_dev = buffers.upload(raw)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 5)
            x_dev = buffers.upload(x)
            gguf_q6_k_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            expected = buffers.download(out_dev, (rows, out_features))
            gguf_q6_k_wmma_m256x64_bf16_bf16_out(
                x_dev.ptr,
                weight_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, expected)
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q8_0_t16_m256x64_is_exact_to_m256() -> None:
    in_features, out_features = 2048, 512
    raw = make_q8_0_weight(out_features, in_features)
    packed = repack_gguf_q8_0_tile16(raw)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        tiles_dev = buffers.upload(packed.tiles)
        out_dev = buffers.allocate(_ROWS[-1] * out_features * 2)
        for rows in _ROWS:
            x = _activation(rows, in_features, seed=rows + 6)
            x_dev = buffers.upload(x)
            gguf_q8_0_t16_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            expected = buffers.download(out_dev, (rows, out_features))
            gguf_q8_0_t16_wmma_m256x64_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, expected)
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q8_0_t16_m128x64_is_exact_to_m256() -> None:
    in_features, out_features = 2048, 512
    raw = make_q8_0_weight(out_features, in_features)
    packed = repack_gguf_q8_0_tile16(raw)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        tiles_dev = buffers.upload(packed.tiles)
        out_dev = buffers.allocate(1024 * out_features * 2)
        for rows in (1, 7, 33, 127, 128, 129, 255, 256, 257, 1024):
            x = _activation(rows, in_features, seed=rows + 21)
            x_dev = buffers.upload(x)
            gguf_q8_0_t16_wmma_m256_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            expected = buffers.download(out_dev, (rows, out_features))
            gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out(
                x_dev.ptr,
                tiles_dev.ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=library,
                runtime=buffers.runtime,
            )
            buffers.runtime.device_synchronize()
            candidate = buffers.download(out_dev, (rows, out_features))
            np.testing.assert_array_equal(candidate, expected)
        rows = 7
        x = _activation(rows, in_features, seed=9, large_row=True)
        x_dev = buffers.upload(x)
        gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out(
            x_dev.ptr,
            tiles_dev.ptr,
            out_dev.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=buffers.runtime,
        )
        buffers.runtime.device_synchronize()
        out = buffers.download(out_dev, (rows, out_features))
        assert np.isfinite(_bf16_to_f32(out)).all()
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("quant", [GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q6_K])
def test_laguna_shared_down_retains_large_bf16_activations(quant) -> None:
    """A single large channel in a prompt row must not poison its draft context."""
    in_features, out_features = 512, 136
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        if quant == GGMLQuantizationType.Q4_K:
            raw = make_q4_k_weight(out_features, in_features)
            packed = repack_gguf_q4_k_pack8(raw)
            weights = [buffers.upload(a).ptr for a in (packed.qweight, packed.scales, packed.mins)]
            kernels = (
                gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out,
                gguf_q4_k_pack8_wmma_m256_bf16_bf16_out,
            )
        else:
            raw = make_q6_k_weight(out_features, in_features)
            weights = [buffers.upload(raw).ptr]
            kernels = (
                gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out,
                gguf_q6_k_wmma_m256_bf16_bf16_out,
                gguf_q6_k_wmma_m256x64_bf16_bf16_out,
            )
        out_dev = buffers.allocate(4096 * out_features * 2)
        for rows in (1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4096):
            x = _activation(rows, in_features, seed=rows)
            x[0, 17], x[-1, -1] = _bf16_bits(np.array([65_536, -4_849_664]))
            x_dev = buffers.upload(x)
            ref = _reference(x, raw, quant, out_features, in_features)
            for kernel in kernels:
                kernel(
                    x_dev.ptr, *weights, out_dev.ptr, rows, in_features, out_features,
                    library=library, runtime=buffers.runtime,
                )
                buffers.runtime.device_synchronize()
                out = _bf16_to_f32(buffers.download(out_dev, (rows, out_features)))
                assert np.isfinite(out).all(), (kernel.__name__, rows)
                error = out - ref
                relative = np.linalg.norm(error, axis=1) / np.linalg.norm(ref, axis=1)
                assert relative.max() <= 8e-3, (
                    kernel.__name__, rows, relative.max(), np.abs(error).max(),
                )
    finally:
        buffers.close()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_gguf_q8_0_t16_m256_repairs_nonfinite_fp16_operands() -> None:
    in_features, out_features, rows = 256, 128, 7
    raw = make_q8_0_weight(out_features, in_features)
    packed = repack_gguf_q8_0_tile16(raw)
    x = _activation(rows, in_features, seed=9, large_row=True)
    library = build_gguf_q4_k_prefill(load=True)
    buffers = _DeviceBuffers()
    try:
        x_dev = buffers.upload(x)
        tiles_dev = buffers.upload(packed.tiles)
        out_dev = buffers.allocate(rows * out_features * 2)
        gguf_q8_0_t16_wmma_m256_bf16_bf16_out(
            x_dev.ptr,
            tiles_dev.ptr,
            out_dev.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=buffers.runtime,
        )
        buffers.runtime.device_synchronize()
        out = buffers.download(out_dev, (rows, out_features))
        assert np.isfinite(_bf16_to_f32(out)).all()
    finally:
        buffers.close()
