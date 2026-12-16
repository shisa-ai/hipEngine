"""GPU checks for the Inkling selected Q5_K/Q8_0 pack8 raw F32 projection."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.kernels.backends import hip_target_arch_for_backend, load_backend_kernel_package, resolve_backend
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf import GGMLQuantizationType as Q


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


@pytest.mark.parametrize(
    ("quant", "in_features", "block_bytes"),
    [("gguf_q5_k", 512, 176), ("gguf_q8_0", 256, 34)],
)
def test_selected_pack8_raw_f32_matches_selected_raw_bitwise(quant, in_features, block_bytes):
    if not _hip_available():
        pytest.skip("HIP unavailable")
    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    load_backend_kernel_package(backend)
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime

    runtime = get_hip_runtime()
    rng = np.random.default_rng(20261216)
    experts, out_features, rows = 3, 24, 5
    block_size = 256 if quant == "gguf_q5_k" else 32
    weights = rng.integers(0, 256, (experts, out_features, in_features // block_size, block_bytes), dtype=np.uint8)
    params = np.array([0.003, 0.001] if quant == "gguf_q5_k" else [0.003], dtype="<f2").view(np.uint8)
    weights[..., :params.size] = params
    x = rng.standard_normal((rows, in_features)).astype(np.float32) * 0.2
    ids = np.array([2, 0, 1, 2, 0], dtype=np.int32)
    scales = rng.uniform(0.25, 1.5, rows).astype(np.float32)

    def upload(array):
        array = np.ascontiguousarray(array)
        buf = runtime.malloc(array.nbytes)
        runtime.memcpy(buf, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return buf, array

    bufs = []
    try:
        wbuf, _ = upload(weights)
        xbuf, _ = upload(x)
        idbuf, _ = upload(ids)
        sbuf, _ = upload(scales)
        bufs.extend((wbuf, xbuf, idbuf, sbuf))
        out_bytes = rows * out_features * 4
        ref_buf = runtime.malloc(out_bytes)
        new_buf = runtime.malloc(out_bytes)
        bufs.extend((ref_buf, new_buf))
        expected = np.zeros((rows, out_features), np.float32)
        actual = np.zeros_like(expected)
        ref = resolve(backend=backend, layer="moe_linear", quant=quant, variant="selected_f32_f32_out")
        new = resolve(backend=backend, layer="moe_linear", quant=quant, variant="selected_pack8_f32_f32_out")
        ref(xbuf, wbuf, ref_buf, idbuf, sbuf, rows, experts, in_features, out_features,
            runtime=runtime, library=_library(backend))
        new(xbuf, wbuf, new_buf, idbuf, sbuf, rows, experts, in_features, out_features,
            runtime=runtime, library=_library(backend))
        runtime.stream_synchronize(0)
        runtime.memcpy(expected.ctypes.data, ref_buf, out_bytes, HipMemcpyKind.DEVICE_TO_HOST)
        runtime.memcpy(actual.ctypes.data, new_buf, out_bytes, HipMemcpyKind.DEVICE_TO_HOST)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        with pytest.raises(ValueError, match="threads"):
            new(xbuf, wbuf, new_buf, idbuf, sbuf, rows, experts, in_features, out_features,
                threads=64, runtime=runtime, library=_library(backend))
        with pytest.raises(ValueError, match="divisible by 8"):
            new(xbuf, wbuf, new_buf, idbuf, sbuf, rows, experts, in_features, out_features - 1,
                runtime=runtime, library=_library(backend))
    finally:
        for buf in reversed(bufs):
            runtime.free(buf)


def _library(backend):
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import build_gguf_k_gemv

    return build_gguf_k_gemv(target_arch=hip_target_arch_for_backend(backend))


def test_selected_route_launch_prefers_pack8_when_shape_is_admissible():
    from hipengine.loading.inkling2_gguf_device import Inkling2GGUFDeviceProjections

    raw_q5, raw_q8, pack_q5, pack_q8 = object(), object(), object(), object()
    owner = Inkling2GGUFDeviceProjections.__new__(Inkling2GGUFDeviceProjections)
    owner._selected_launches = {Q.Q5_K: raw_q5, Q.Q8_0: raw_q8}
    owner._selected_pack8_launches = {Q.Q5_K: pack_q5, Q.Q8_0: pack_q8}
    assert owner._selected_route_launch(Q.Q5_K, 2304, 2304) is pack_q5
    assert owner._selected_route_launch(Q.Q8_0, 2304, 1152) is pack_q8
    assert owner._selected_route_launch(Q.Q5_K, 2303, 2304) is raw_q5
    assert owner._selected_route_launch(Q.Q5_K, 2304, 2305) is raw_q5
