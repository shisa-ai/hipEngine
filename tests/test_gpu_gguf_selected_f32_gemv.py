"""Selected FP32 GEMV must preserve independent raw-GGUF projections."""
from contextlib import ExitStack
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment, load_backend_kernel_package, selected_device_arches
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import build_gguf_k_gemv
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import build_gguf_q4_k_gemv
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._gguf_synthetic_weights import make_q4_k_weight, make_q8_0_weight


@pytest.mark.parametrize("qtype,builder,make_weight,k,variant,n", [
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 768,
     "selected_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 768,
     "selected_pack8_gemv_f32_f32_out", 64),
    (GGMLQuantizationType.Q4_K, build_gguf_q4_k_gemv, make_q4_k_weight, 1536,
     "selected_wavecol_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q8_0, build_gguf_k_gemv, make_q8_0_weight, 192,
     "selected_gemv_f32_f32_out", 13),
    (GGMLQuantizationType.Q8_0, build_gguf_k_gemv, make_q8_0_weight, 192,
     "selected_pack8_gemv_f32_f32_out", 64),
])
def test_selected_f32_gemv_matches_independent_launches(qtype, builder, make_weight, k, variant, n):
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    arches = selected_device_arches()
    arch = next((a for a in arches if a in ("gfx1151", "gfx1100")), None)
    if arch is None:
        pytest.skip("requires gfx1151 or gfx1100 HIP device")
    backend = f"hip_{arch}"
    load_backend_kernel_package(backend)
    dtype = f"gguf_{qtype.name.lower()}"
    scalar = resolve(backend=backend, layer="linear", quant=dtype, variant="gemv_f32_f32_out")
    assert is_registered(KernelKey(backend, "linear", dtype, variant))
    selected = resolve(backend=backend, layer="linear", quant=dtype, variant=variant)
    runtime = get_hip_runtime()
    ids = np.array([3, 1, 3, 0], dtype=np.int64)
    raw = make_weight(4 * n, k).reshape(4, n, -1)
    x = np.random.default_rng(412).standard_normal((len(ids), k), dtype=np.float32)
    with hip_target_arch_environment(arch):
        lib = builder()
    opts = dict(library=lib, runtime=runtime)
    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(raw.nbytes + x.nbytes + 6 * 4096, runtime=runtime)
        stack.callback(arena.close)

        def upload(a):
            buf = arena.allocate(a.nbytes)
            runtime.memcpy(buf.ptr, a.ctypes.data, a.nbytes, MemcpyKind.HOST_TO_DEVICE)
            return buf.ptr

        wp, xp, ip = upload(raw), upload(x), upload(ids)
        ref = np.empty((len(ids), n), dtype=np.float32)
        out = np.empty_like(ref)
        rp, op = arena.allocate(ref.nbytes).ptr, arena.allocate(out.nbytes).ptr
        for x_rows in (1, 2, len(ids)):
            lanes = len(ids) // x_rows
            for i, idx in enumerate(ids):
                scalar(xp + (i // lanes) * 4 * k, wp + int(idx) * raw[0].nbytes,
                       rp + i * 4 * n, 1, k, n, **opts)
            selected(xp, ip, wp, op, x_rows, len(ids), len(raw), k, n, **opts)
            runtime.memcpy(ref.ctypes.data, rp, ref.nbytes, MemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(out.ctypes.data, op, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
            dense = dequantize_gguf_data(raw[ids], qtype)
            # Use a higher-precision oracle so NumPy's reduction order cannot
            # dominate this tolerance. The GPU-to-GPU check above stays exact.
            expect = np.einsum("rnk,rk->rn", dense, np.repeat(x[:x_rows], lanes, axis=0), dtype=np.float64)
            np.testing.assert_allclose(out, expect, atol=2e-4, rtol=2e-5)
