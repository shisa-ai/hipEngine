"""One-row-tile-per-wave owner for the F16-staged shared Q5T16 prefill kernel.

``shared8r1_pair`` differs from the pair-column ``shared8r3`` owner only in
how many M16 row tiles a wave accumulates: the weight decode, K order and
WMMA arithmetic per output are the same, so every row must be bit-identical.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest

from tests.test_gpu_gguf_k_t16_dense_f16_activation_prefill import (
    _bf16_bits_to_float,
    _hip_available,
)

# (rows, k, n): the 256-row serving chunk, both band edges, a ragged tail and
# more than one 32-column slab.
CASES = ((256, 512, 48), (240, 768, 80), (272, 768, 80), (129, 512, 48), (256, 1024, 112))


@pytest.mark.skipif(not _hip_available(), reason="ROCm/HIP runtime unavailable")
@pytest.mark.parametrize(("rows", "k", "n"), CASES)
def test_shared8r1_pair_matches_shared8r3_pair_bit_for_bit(rows, k, n) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.cpu_reference import gguf_quant_gemv
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_t16_selected_prefill import (
        gguf_q5_k_t16_wmma_prefill_shared8r1_pair_fp16_in_bf16_out as single,
        gguf_q5_k_t16_wmma_prefill_shared8r3_pair_fp16_in_bf16_out as triple,
    )
    from hipengine.quant.gguf import GGMLQuantizationType
    from hipengine.quant.gguf_t16 import repack_gguf_q5_k_tile16
    from tests._gguf_synthetic_weights import make_q5_k_weight

    weights = make_q5_k_weight(n, k)
    tiles = repack_gguf_q5_k_tile16(weights[np.newaxis, :, :]).tiles
    x = np.random.default_rng(61 + rows).standard_normal((rows, k)).astype(np.float16)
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
        for launch in (triple, single):
            bits = np.full((rows, n), 0x7FC0, dtype=np.uint16)
            copy_host_to_device(out_dev, host_array_ptr(bits), runtime=runtime)
            launch(x_dev.ptr, w_dev.ptr, out_dev.ptr, rows, k, n, runtime=runtime, stream=stream)
            runtime.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(bits), out_dev, runtime=runtime)
            outputs.append(bits)

    np.testing.assert_array_equal(outputs[1], outputs[0])
    ref = gguf_quant_gemv(x.astype(np.float32), weights, GGMLQuantizationType.Q5_K)
    actual = _bf16_bits_to_float(outputs[1])
    # The CPU oracle uses FP32 weights, before the kernel's FP16 weight
    # staging; with standard-normal inputs a few cancelled outputs miss a
    # fixed absolute tolerance, so bound the total rounding by the output scale.
    np.testing.assert_allclose(actual, ref, rtol=0.0, atol=0.02 * float(np.abs(ref).max()))
    from scripts.qwen38_wmma_reference import compare_wmma
    result = compare_wmma(x, weights, GGMLQuantizationType.Q5_K, actual)
    assert result['operator_passed'], result
