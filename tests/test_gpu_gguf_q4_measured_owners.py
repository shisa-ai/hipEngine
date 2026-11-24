"""Measured owners of the F16-staged Q4T16 prefill kernel on gfx1151.

The owners the gfx1151 router picks from its measured table
(``shared_b2t2``, ``shared_b2r1``, ``shared_b2w2``, ``lowvgpr48``) differ
from the five-tile ``shared_b`` owner only in how work is split across
blocks, waves and registers. The weight decode, K order and WMMA arithmetic
per output are the same, so every row must be bit-identical.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest

from tests.test_gpu_gguf_k_t16_dense_f16_activation_prefill import (
    _bf16_bits_to_float,
    _hip_available,
)

PREFIX = "gguf_q4_k_t16_wmma_prefill_"
SUFFIX = "_fp16_in_bf16_out"
OWNERS = ("shared_b2t2", "shared_b2r1", "shared_b2w2", "lowvgpr48")
# (rows, k, n): the 256-row chunk, mid and low row counts, the narrow
# 1,024-output shape at the owner's split, and a wide ragged case.
CASES = (
    (256, 512, 2080),
    (128, 256, 2080),
    (56, 1024, 1024),
    (100, 768, 1024),
    (16, 512, 1024),
    (512, 512, 2080),
)


@pytest.mark.skipif(not _hip_available(), reason="ROCm/HIP runtime unavailable")
@pytest.mark.parametrize("owner", OWNERS)
@pytest.mark.parametrize(("rows", "k", "n"), CASES)
def test_measured_q4_owners_match_shared_b_bit_for_bit(owner, rows, k, n) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.cpu_reference import gguf_quant_gemv
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_t16_selected_prefill as module
    from hipengine.quant.gguf import GGMLQuantizationType
    from hipengine.quant.gguf_q4_k import repack_gguf_q4_k_tile16
    from tests._gguf_synthetic_weights import make_q4_k_weight

    reference = getattr(module, f"{PREFIX}shared_b{SUFFIX}")
    candidate = getattr(module, f"{PREFIX}{owner}{SUFFIX}")
    weights = make_q4_k_weight(n, k)
    tiles = repack_gguf_q4_k_tile16(weights[np.newaxis, :, :]).tiles
    x = np.random.default_rng(67 + rows).standard_normal((rows, k)).astype(np.float16)
    runtime = get_hip_runtime()
    with ExitStack() as stack:

        def alloc(size):
            buf = malloc(size, runtime=runtime)
            stack.callback(free, buf, runtime=runtime)
            return buf

        x_dev, w_dev, out_dev = alloc(x.nbytes), alloc(tiles.nbytes), alloc(rows * n * 2)
        stream = runtime.stream_create()
        stack.callback(runtime.stream_destroy, stream)
        copy_host_to_device(x_dev, host_array_ptr(x), runtime=runtime)
        copy_host_to_device(w_dev, host_array_ptr(tiles), runtime=runtime)
        outputs = []
        for launch in (reference, candidate):
            bits = np.full((rows, n), 0x7FC0, dtype=np.uint16)
            copy_host_to_device(out_dev, host_array_ptr(bits), runtime=runtime)
            launch(x_dev.ptr, w_dev.ptr, out_dev.ptr, rows, k, n, runtime=runtime, stream=stream)
            runtime.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(bits), out_dev, runtime=runtime)
            outputs.append(bits)

    np.testing.assert_array_equal(outputs[1], outputs[0])
    ref = gguf_quant_gemv(x.astype(np.float32), weights, GGMLQuantizationType.Q4_K)
    actual = _bf16_bits_to_float(outputs[1])
    # The CPU oracle uses FP32 weights, before the kernel's FP16 weight
    # staging; bound the total rounding by the output scale.
    np.testing.assert_allclose(actual, ref, rtol=0.0, atol=0.02 * float(np.abs(ref).max()))
