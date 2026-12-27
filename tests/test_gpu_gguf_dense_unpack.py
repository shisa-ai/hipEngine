"""Dense products through a transient FP16 weight, against a float64 reference."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.hip_gfx1100.quant.gguf_dense_unpack import (
    DENSE_UNPACK_QUANTS, DENSE_UNPACK_VARIANT)
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

# Quant type, bytes and values per block, and the offsets of its FP16 scales.
_LAYOUTS = {
    "gguf_q4_k": (GGMLQuantizationType.Q4_K, 144, 256, (0, 2)),
    "gguf_q5_k": (GGMLQuantizationType.Q5_K, 176, 256, (0, 2)),
    "gguf_q6_k": (GGMLQuantizationType.Q6_K, 210, 256, (208,)),
    "gguf_q8_0": (GGMLQuantizationType.Q8_0, 34, 32, (0,)),
}


@pytest.mark.parametrize("quant", sorted(DENSE_UNPACK_QUANTS))
@pytest.mark.parametrize(("rows", "features", "columns"), (
    (98, 2048, 520), (130, 256, 8192), (17, 512, 2048), (1, 256, 8),
    *((rows, 512, 64) for rows in range(2, 9))))
def test_unpacked_product_matches_the_float64_reference(quant, rows, features, columns) -> None:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")
    kind, block_bytes, block_values, scales = _LAYOUTS[quant]
    rng = np.random.default_rng(5)
    raw = rng.integers(0, 256, (columns, features // block_values, block_bytes), dtype=np.uint8)
    for at in scales:
        raw[..., at:at + 2] = rng.uniform(1e-4, 3e-4, raw.shape[:2]).astype(np.float16)[
            ..., None].view(np.uint8)
    raw = np.ascontiguousarray(raw.reshape(columns, -1))
    dense = np.asarray(dequantize_gguf_data(raw, kind), dtype=np.float64)
    x = rng.normal(0, 1, (rows, features)).astype(np.float32)
    nbytes = 2 * features * columns
    out = np.empty((rows, columns), dtype=np.float32)
    guard = np.full(64, 0xA5, dtype=np.uint8)
    buffers = [malloc(n) for n in (x.nbytes, raw.nbytes, out.nbytes, nbytes + guard.nbytes)]
    try:
        x_buf, w_buf, out_buf, work = buffers
        copy_host_array_to_device(x_buf, x)
        copy_host_array_to_device(w_buf, raw)
        copy_host_array_to_device(work, np.full(nbytes + guard.nbytes, 0xA5, dtype=np.uint8))
        kernel = resolve(backend="hip_gfx1100", layer="linear", quant=quant,
                         variant=DENSE_UNPACK_VARIANT)
        kernel(x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, features, columns,
               workspace_ptr=work.ptr, workspace_nbytes=nbytes)
        copy_device_to_host(host_array_ptr(out), out_buf, out.nbytes)
        after = np.empty(nbytes + guard.nbytes, dtype=np.uint8)
        copy_device_to_host(host_array_ptr(after), work, after.nbytes)
        with pytest.raises(ValueError, match="workspace"):
            kernel(x_buf.ptr, w_buf.ptr, out_buf.ptr, rows, features, columns,
                   workspace_ptr=work.ptr, workspace_nbytes=nbytes - 1)
    finally:
        for buffer in buffers:
            free(buffer)
    np.testing.assert_array_equal(after[nbytes:], guard)
    unpacked = after[:nbytes].view(np.float16).reshape(columns, features)
    np.testing.assert_array_equal(unpacked, dense.astype(np.float32).astype(np.float16))
    want = x.astype(np.float64) @ dense.T
    magnitude = np.abs(x).astype(np.float64) @ np.abs(dense).T
    # Two FP16 operand roundings of 2**-11 each, plus FP16 subnormal weights.
    limit = magnitude * 2.0**-10 + np.abs(x).sum(1, dtype=np.float64)[:, None] * 2.0**-25
    assert np.all(np.abs(out - want) <= limit)
