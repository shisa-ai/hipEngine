"""Dense IQ2_XXS/IQ1_M kernels and IQ3_XXS/IQ2_XXS/IQ1_M embedding lookups.

Uses the synthetic llama.cpp C-oracle blocks in the UD fixture. Only blocks
whose decoded magnitude fits fp16 are used for the W4A16 prefill checks: the
fixture deliberately includes extreme fp16 super-scale corners (up to 0x7bff)
to exercise the CPU codec, and those weights overflow fp16 by construction.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.quant.gguf import bf16_to_float32

FIXTURE = Path(__file__).parent / "fixtures/gguf_ud"
QUANTS = {
    "IQ2_XXS": "gguf_iq2_xxs",
    "IQ1_M": "gguf_iq1_m",
}
EMBEDDING_QUANTS = {
    "IQ3_XXS": "gguf_iq3_xxs",
    **QUANTS,
}


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def bf16(x) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _scale_error(a_bits, b_bits) -> float:
    """Max absolute error normalised by the reference's largest magnitude."""
    a = bf16_to_float32(a_bits)
    b = bf16_to_float32(b_bits)
    scale = max(float(np.max(np.abs(b))), 1.0)
    return float(np.max(np.abs(a - b))) / scale


@pytest.fixture(scope="module")
def dense_library():
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_dense import build_gguf_iq_dense

    return build_gguf_iq_dense(
        compiler_version=(
            Path(os.environ["HIPENGINE_COMPILER_VERSION_FILE"]).read_text()
            if os.environ.get("HIPENGINE_COMPILER_VERSION_FILE") else None
        ),
        require_cached=os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1",
    )


@pytest.fixture(scope="module")
def wmma_library():
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_wmma_prefill import (
        build_gguf_iq_wmma_prefill,
    )

    return build_gguf_iq_wmma_prefill(
        load=True,
        compiler_version=(
            Path(os.environ["HIPENGINE_COMPILER_VERSION_FILE"]).read_text()
            if os.environ.get("HIPENGINE_COMPILER_VERSION_FILE") else None
        ),
        require_cached=os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1",
    )


def _synthetic_matrix(name: str):
    with np.load(FIXTURE / "synthetic.npz") as fixture:
        raw, decoded = fixture[name + "_raw"], fixture[name + "_f32"]
    keep = np.max(np.abs(decoded), axis=1) < 50000
    raw, decoded = raw[keep], decoded[keep]
    n, blocks_per_row = 16, 3
    k = blocks_per_row * 256
    blocks = raw[:n * blocks_per_row].reshape(n, blocks_per_row, raw.shape[1])
    weights = decoded[:n * blocks_per_row].reshape(n, k).astype(np.float64)
    return blocks, weights


def _upload(array: np.ndarray):
    array = np.ascontiguousarray(array)
    buffer = malloc(array.nbytes)
    copy_host_to_device(buffer, host_array_ptr(array), array.nbytes)
    return buffer


def _download(buffer, shape, dtype):
    out = np.zeros(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(out), buffer, out.nbytes)
    return out


@pytest.mark.parametrize("name,quant", sorted(QUANTS.items()))
def test_strict_local32_rows_residual_and_prefill(dense_library, wmma_library, name, quant):
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_dense as dense
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_wmma_prefill as wmma

    blocks, weights = _synthetic_matrix(name)
    n, k = weights.shape
    rng = np.random.default_rng(0)
    x = bf16(rng.standard_normal((16, k)).astype(np.float32))
    reference = (
        bf16_to_float32(x).astype(np.float64) @ weights.T
    ).astype(np.float32)

    buffers = []
    try:
        xbuf, wbuf = _upload(x), _upload(blocks.reshape(-1))
        buffers += [xbuf, wbuf]
        outbuf = malloc(16 * n * 4)
        buffers.append(outbuf)

        # Strict F32: fixed reduction order against the float64 reference.
        dense.launch(xbuf.ptr, wbuf.ptr, outbuf.ptr, 9, k, n,
                     quant=quant, output="f32", library=dense_library)
        actual = _download(outbuf, (9, n), np.float32)
        rel = np.max(np.abs(actual - reference[:9]) / np.maximum(np.abs(reference[:9]), 1e-6))
        assert rel < 1e-4

        # Strict BF16 parent for the local32/residual comparisons.
        dense.launch(xbuf.ptr, wbuf.ptr, outbuf.ptr, 9, k, n,
                     quant=quant, output="bf16", library=dense_library)
        strict_bf16 = _download(outbuf, (9, n), np.uint16)

        # Rows=1 local32 decode.
        dense.launch_local32(xbuf.ptr, wbuf.ptr, outbuf.ptr, 1, k, n,
                             quant=quant, library=dense_library)
        row0 = _download(outbuf, (1, n), np.uint16)
        assert _scale_error(row0[0], strict_bf16[0]) < 1e-2

        # Rows 2-6 verifier sibling: every row bit-identical to rows=1 on
        # that row, including shapes whose wave count is one.
        for rows in (2, 4, 5, 6):
            dense.launch_local32_rows(xbuf.ptr, wbuf.ptr, outbuf.ptr, rows, k, n,
                                      quant=quant, library=dense_library)
            got = _download(outbuf, (rows, n), np.uint16)
            for row in range(rows):
                dense.launch_local32(xbuf.ptr + row * k * 2, wbuf.ptr, outbuf.ptr,
                                     1, k, n, quant=quant, library=dense_library)
                one = _download(outbuf, (1, n), np.uint16)
                np.testing.assert_array_equal(got[row], one[0])

        # Rows-1 strict residual composite: exactly parent bf16 + residual.
        residual = bf16(rng.standard_normal((1, n)).astype(np.float32))
        rbuf = _upload(residual)
        buffers.append(rbuf)
        dense.launch_dense_residual(xbuf.ptr, wbuf.ptr, rbuf.ptr, outbuf.ptr,
                                    1, k, n, quant=quant, library=dense_library)
        got = _download(outbuf, (1, n), np.uint16)
        expected = bf16(bf16_to_float32(strict_bf16[:1]) + bf16_to_float32(residual))
        np.testing.assert_array_equal(got, expected)

        # W4A16 prefill: one-wave and cooperative owners agree bit-for-bit,
        # and both stay inside the fp16-weight rounding envelope of the bf16
        # reference output.
        for rows in (8, 16):
            xrows = _upload(x[:rows])
            buffers.append(xrows)
            wmma.launch(xrows.ptr, wbuf.ptr, outbuf.ptr, rows, k, n,
                        quant=quant, library=wmma_library)
            single = _download(outbuf, (rows, n), np.uint16)
            wmma.launch_coop(xrows.ptr, wbuf.ptr, outbuf.ptr, rows, k, n,
                             quant=quant, library=wmma_library)
            coop = _download(outbuf, (rows, n), np.uint16)
            np.testing.assert_array_equal(coop, single)
            want = bf16(reference[:rows])
            assert _scale_error(single, want) < 1e-2
    finally:
        for buffer in reversed(buffers):
            free(buffer)


@pytest.mark.parametrize("name,quant", sorted(EMBEDDING_QUANTS.items()))
def test_iq_embedding_lookup(dense_library, name, quant):
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_dense as dense

    blocks, weights = _synthetic_matrix(name)
    n, k = weights.shape
    ids = np.array([0, 3, n - 1, -1, n, 3], dtype=np.int64)
    buffers = []
    try:
        idbuf, wbuf = _upload(ids), _upload(blocks.reshape(-1))
        buffers += [idbuf, wbuf]
        out = np.full((len(ids) + 2, k), 0x5a5a, dtype=np.uint16)
        outbuf = _upload(out)
        buffers.append(outbuf)
        dense.embedding(idbuf.ptr, wbuf.ptr, outbuf.ptr + out.strides[0],
                        len(ids), k, n, quant=quant, library=dense_library)
        got = _download(outbuf, out.shape, np.uint16)
        expected = out.copy()
        for row, token in enumerate(ids):
            if 0 <= token < n:
                expected[row + 1] = bf16(weights[token].astype(np.float32))
        np.testing.assert_array_equal(got, expected)
    finally:
        for buffer in reversed(buffers):
            free(buffer)


@pytest.mark.parametrize("backend", ("hip_gfx1100", "hip_gfx1151"))
@pytest.mark.parametrize("quant", sorted(QUANTS.values()))
def test_new_quant_policy_routes(backend, quant):
    from hipengine.kernels.backends import load_backend_kernel_package
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_source_mmq_prefill as iq_mmq
    from hipengine.kernels.registry import KernelKey
    from hipengine.runtime.gguf_linear import (
        GGUFLinearDispatch,
        _iq_dense_decode_dispatch,
        _iq_dense_prefill_dispatch,
    )

    load_backend_kernel_package(backend)
    decode_base = GGUFLinearDispatch(
        KernelKey(backend, "linear", quant, "gemv_bf16_bf16_out"), "raw")
    prefill_base = GGUFLinearDispatch(
        KernelKey(backend, "linear", quant, "prefill_bf16_bf16_out"), "raw")
    # Unbound sessions keep the strict per-row GEMV.
    assert _iq_dense_decode_dispatch(
        decode_base, rows=1, out_features=17408).key.variant == "gemv_bf16_bf16_out"
    with iq_mmq.iq_dense_mmq_session(True):
        assert _iq_dense_decode_dispatch(
            decode_base, rows=1, out_features=17408
        ).key.variant == "local32_gemv_bf16_bf16_out"
        assert _iq_dense_decode_dispatch(
            prefill_base, rows=4, out_features=17408
        ).key.variant == "local32_rows_gemv_bf16_bf16_out"
        assert _iq_dense_prefill_dispatch(
            prefill_base, rows=16, in_features=5120, out_features=17408
        ).key.variant == "dense_wmma_w4a16_prefill_bf16_bf16_out"


@pytest.mark.parametrize("quant", sorted(EMBEDDING_QUANTS.values()))
def test_embedding_consumer_contract(quant):
    from hipengine.loading.qwen35_gguf_consumer_surface import (
        resolve_embedding_consumer_contract,
    )
    from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF

    contract = resolve_embedding_consumer_contract(LAYOUT_RAW_GGUF, quant)
    assert contract.quant == quant
    assert contract.variant == "lookup_bf16_out"
    assert contract.abi == "raw"
