"""Small-block Q4T16 and Q5T16 prefill kernels for the row counts of target checks.

They differ from the kernels they replace only in how many output and row tiles a block holds, so
every output must be bit-identical.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.kernels.hip_gfx1100.quant import gguf_k_t16_selected_prefill as kernels
from tests.test_gpu_gguf_k_t16_dense_f16_activation_prefill import _hip_available

PREFIX = "t16_wmma_prefill_"


@pytest.mark.skipif(not _hip_available(), reason="ROCm/HIP runtime unavailable")
@pytest.mark.parametrize(
    ("bits", "owner"),
    [(4, "shared_b1r1"), (4, "shared_b2r1"), (4, "shared_b_row64"),
     (5, "shared2r1n1"), (5, "shared4r1")],
)
@pytest.mark.parametrize("rows", [1, 9, 16, 17, 20, 33, 64, 65])
def test_small_block_owner_matches_the_plain_kernel_bit_for_bit(bits, owner, rows) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc)
    from hipengine.quant.gguf_q4_k import repack_gguf_q4_k_tile16
    from hipengine.quant.gguf_t16 import repack_gguf_q5_k_tile16
    from tests import _gguf_synthetic_weights as synthetic

    k, n = 768, 80
    weights = getattr(synthetic, f"make_q{bits}_k_weight")(n, k)
    repack = repack_gguf_q4_k_tile16 if bits == 4 else repack_gguf_q5_k_tile16
    tiles = repack(weights[np.newaxis]).tiles
    x = np.random.default_rng(rows).standard_normal((rows, k), dtype=np.float32)
    x_bits = (x.view(np.uint32) >> 16).astype(np.uint16)
    plain = "shared_b_" if bits == 4 else ""
    runtime = get_hip_runtime()
    with ExitStack() as stack:

        def alloc(size):
            buf = malloc(size, runtime=runtime)
            stack.callback(free, buf, runtime=runtime)
            return buf

        x_dev, w_dev, out_dev = alloc(x_bits.nbytes), alloc(tiles.nbytes), alloc((rows + 1) * n * 2)
        copy_host_to_device(x_dev, host_array_ptr(x_bits), runtime=runtime)
        copy_host_to_device(w_dev, host_array_ptr(tiles), runtime=runtime)
        outputs = []
        for name in (plain, owner + "_"):
            out = np.full((rows + 1, n), 0x7FC0, dtype=np.uint16)
            copy_host_to_device(out_dev, host_array_ptr(out), runtime=runtime)
            launch = getattr(kernels, f"gguf_q{bits}_k_{PREFIX}{name}bf16_bf16_out")
            launch(x_dev.ptr, w_dev.ptr, out_dev.ptr, rows, k, n, runtime=runtime)
            runtime.device_synchronize()
            copy_device_to_host(host_array_ptr(out), out_dev, runtime=runtime)
            outputs.append(out)

    np.testing.assert_array_equal(outputs[1], outputs[0])
    assert np.isfinite((outputs[1][:rows].astype(np.uint32) << 16).view(np.float32)).all()
    assert (outputs[1][rows] == 0x7FC0).all(), "the kernel wrote past the last row"
