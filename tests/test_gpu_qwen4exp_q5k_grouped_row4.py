"""Exact Q5_K/Q6_K grouped row4: parent bits and row ownership."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc,
)
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as gemv
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._gguf_synthetic_weights import make_q6_k_weight


def _hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


def make_weights(experts, outputs, inputs, seed=903):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (experts, outputs, inputs // 256, 176), dtype=np.uint8)
    scales = rng.uniform(0.0002, 0.002, (*raw.shape[:-1], 2)).astype(np.float16)
    raw[..., :4] = scales.view(np.uint8).reshape(*raw.shape[:-1], 4)
    return np.ascontiguousarray(raw.reshape(experts, outputs, -1))


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def f32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


@pytest.mark.skipif(not _hip_available(), reason="HIP unavailable")
def test_fixed_k2048_gate_decode_matches_generic_and_cpu():
    raw = make_weights(3, 512, 2048)
    x = bf16(np.random.default_rng(917).normal(0, 0.2, (1, 2048)))
    selected = np.array([2, 0, 1, 0, 2, 2, -1, 256], dtype=np.int64)
    sentinel = np.full((8, 512), 0x7FC1, np.uint16)
    rt = get_hip_runtime()
    allocations = []

    def upload(host):
        device = malloc(host.nbytes, runtime=rt)
        allocations.append(device)
        copy_host_to_device(device, host_array_ptr(host), runtime=rt)
        return device

    try:
        dx, ds, dw = map(upload, (x, selected, raw))
        outputs = []
        for launch in (gemv.gguf_q5_k_selected_gemv_bf16_bf16_out,
                       gemv.gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out,
                       gemv.gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out):
            dy = upload(sentinel)
            launch(dx.ptr, ds.ptr, dw.ptr, dy.ptr, 1, 8, 256, 2048, 512, runtime=rt)
            result = np.empty_like(sentinel)
            copy_device_to_host(host_array_ptr(result), dy, runtime=rt)
            outputs.append(result)
        for actual in outputs[1:]:
            np.testing.assert_array_equal(actual, outputs[0])
            np.testing.assert_array_equal(actual[6:], sentinel[6:])
        decoded = [dequantize_gguf_data(w, GGMLQuantizationType.Q5_K) for w in raw]
        want = np.stack([decoded[i].astype(np.float64) @ f32(x[0]) for i in selected[:6]])
        got = f32(outputs[-1][:6])
        np.testing.assert_allclose(got, want, rtol=0.005, atol=0.005)
        assert np.array_equal(got.argmax(-1), want.argmax(-1))
    finally:
        rt.device_synchronize()
        for device in reversed(allocations):
            free(device, runtime=rt)


@pytest.mark.skipif(not _hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("q,rows", [(5, 8), (6, 8), (6, 9), (6, 16), (6, 64), (6, 65), (6, 128), (6, 512)])
def test_fixed_k512_down_decode_matches_pack8_and_cpu(q, rows):
    k, n = 512, 2048
    if q == 5:
        raw = make_weights(2, n, k)
    else:
        raw = make_q6_k_weight(2 * n, k).reshape(2, n, -1)
    x = bf16(np.random.default_rng(512).normal(0, 0.2, (rows, k)))
    selected = np.resize(np.array([1, 0, 0, 1, 0, 1], dtype=np.int64), rows)
    selected[-2:] = -1, 256
    sentinel = np.full((rows, n), 0x7FC1, np.uint16)
    rt = get_hip_runtime()
    library = gemv.build_gguf_k_gemv(load=True)
    allocations = []

    def upload(host):
        device = malloc(host.nbytes, runtime=rt)
        allocations.append(device)
        copy_host_to_device(device, host_array_ptr(host), runtime=rt)
        return device

    try:
        dx, ds, dw = map(upload, (x, selected, raw))
        outputs = []
        candidate = gemv.DOWN_K512_DECODE_BLOCK_VARIANT if rows == 8 else "selected_gemv_bf16_bf16_out"
        for variant in ("selected_pack8_gemv_bf16_bf16_out", candidate):
            launch = getattr(gemv, f"gguf_q{q}_k_{variant}")
            dy = upload(sentinel)
            launch(dx.ptr, ds.ptr, dw.ptr, dy.ptr, rows, rows, 256, k, n, library=library, runtime=rt)
            output = np.empty_like(sentinel)
            copy_device_to_host(host_array_ptr(output), dy, runtime=rt)
            outputs.append(output)
        np.testing.assert_array_equal(outputs[1], outputs[0])
        np.testing.assert_array_equal(outputs[1][-2:], sentinel[-2:])
        qtype = GGMLQuantizationType.Q5_K if q == 5 else GGMLQuantizationType.Q6_K
        weights = [dequantize_gguf_data(matrix, qtype).astype(np.float64) for matrix in raw]
        expected = np.stack([weights[expert] @ f32(x[i]) for i, expert in enumerate(selected[:-2])])
        actual = f32(outputs[1][:-2])
        np.testing.assert_allclose(actual, expected, rtol=0.005, atol=0.005)
        # Keep the original singleton argmax gate. On longer inputs distinct
        # FP64 maxima can tie after BF16 storage (e.g. 95.80 and 95.77).
        np.testing.assert_array_equal(actual[:6].argmax(axis=-1), expected[:6].argmax(axis=-1))
        rounded = f32(bf16(expected.astype(np.float32)))
        np.testing.assert_array_equal(actual.argmax(axis=-1), rounded.argmax(axis=-1))
    finally:
        rt.device_synchronize()
        for device in reversed(allocations):
            free(device, runtime=rt)


def test_grouped_row4_registry_keeps_strict_parent():
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.registry import resolve

    register_gfx1151_kernels(replace=True)
    candidate = resolve(
        backend="hip_gfx1151", layer="linear", quant="gguf_q5_k",
        variant="selected_grouped_row4_gemv_bf16_bf16_out")
    parent = resolve(
        backend="hip_gfx1151", layer="linear", quant="gguf_q5_k",
        variant="selected_gemv_bf16_bf16_out")
    assert candidate is gemv.gguf_q5_k_selected_grouped_row4_gemv_bf16_bf16_out
    assert parent is gemv.gguf_q5_k_selected_gemv_bf16_bf16_out


@pytest.mark.skipif(not _hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("quant", ["q5_k", "q6_k"])
@pytest.mark.parametrize("threads", [64,128,256])
@pytest.mark.parametrize("x_rows,topk,experts,k,n,sorted_rows", [
    (1, 10, 16, 256, 7, False),
    (9, 3, 8, 512, 17, False),
    (27, 1, 8, 512, 17, True),
    (27, 1, 8, 512, 17, False),
    (27, 1, 8, 512, 20, False),
    (27, 1, 8, 512, 20, True),
    (29, 1, 8, 512, 24, False),
    (29, 1, 8, 512, 24, True),
    (39, 1, 8, 512, 24, True),
    (8203, 1, 8, 512, 20, True),
    (64, 10, 512, 2560, 640, False),
])
def test_grouped_row4_exact(x_rows, topk, experts, k, n, sorted_rows, threads, quant):
    if quant == "q6_k" and k > 512:
        pytest.skip("Q6_K down uses K=512")
    candidate = getattr(gemv, f"gguf_{quant}_selected_grouped_row4_gemv_bf16_bf16_out")
    parent_fn = getattr(gemv, f"gguf_{quant}_selected_gemv_bf16_bf16_out")
    qtype = GGMLQuantizationType[quant.upper()]
    rows = x_rows * topk
    rng = np.random.default_rng(403)
    selected = rng.integers(0, experts - 1, rows, dtype=np.int64)
    selected[:min(rows, 5)] = 0
    if x_rows == 39:
        # Exercise empty buckets, short tails, and multiple complete tiles.
        selected = np.repeat(np.arange(experts, dtype=np.int64), [0, 1, 2, 3, 4, 5, 8, 16])
    if x_rows == 8203:
        # The ping-pong wrapper admits this shape. Cover an empty bucket,
        # single and multiple tiles, and a partial tile after a full tile.
        selected = np.repeat(np.arange(experts, dtype=np.int64), [0, 1, 7, 8, 9, 15, 16, 8147])
    if sorted_rows:
        selected.sort()
    order = np.argsort(selected, kind="stable").astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(np.bincount(selected, minlength=experts)))).astype(np.int64)
    x = bf16(rng.normal(0, 0.2, (x_rows, k)))
    if k == 512 and threads == 128 and x_rows == rows:
        resident_reuse = getattr(
            gemv, f"gguf_{quant}_selected_grouped_k512_reuse_gemv_bf16_bf16_out"
        )
    else:
        resident_reuse = None
    if quant == "q6_k":
        base = make_q6_k_weight(n, k)
        raw = np.stack([np.roll(base, e, axis=0) for e in range(experts)])
    else:
        raw = make_weights(experts, n, k)
    runtime = get_hip_runtime()
    library = gemv.build_gguf_k_gemv(load=True)
    allocations = []

    def upload(value):
        value = np.ascontiguousarray(value)
        ptr = malloc(value.nbytes, runtime=runtime)
        allocations.append(ptr)
        copy_host_to_device(ptr, host_array_ptr(value), runtime=runtime)
        return ptr

    def download(ptr):
        result = np.empty((rows, n), dtype=np.uint16)
        copy_device_to_host(host_array_ptr(result), ptr, runtime=runtime)
        return result

    try:
        dx, dw, ds, dp, dm = map(upload, (x, raw, selected, starts, order))
        parent = upload(np.full((rows, n), 0x7FC1, np.uint16))
        output = upload(np.full((rows, n), 0x7FC1, np.uint16))
        parent_fn(
            dx.ptr, ds.ptr, dw.ptr, parent.ptr, x_rows, rows, experts, k, n,
            library=library, runtime=runtime, threads=threads,
        )
        expected = download(parent)
        for _ in range(2):
            candidate(
                dx.ptr, dp.ptr, None if sorted_rows else dm.ptr, dw.ptr, output.ptr,
                x_rows, rows, experts, k, n, library=library, runtime=runtime, threads=threads,
            )
            got = download(output)
            np.testing.assert_array_equal(got, expected)
        if resident_reuse is not None:
            sentinel = np.full_like(got, 0x7FC1)
            for _ in range(2):
                copy_host_to_device(output, host_array_ptr(sentinel), runtime=runtime)
                resident_reuse(
                    dx.ptr, dp.ptr, None if sorted_rows else dm.ptr, dw.ptr, output.ptr,
                    x_rows, rows, experts, k, n, library=library, runtime=runtime,
                )
                np.testing.assert_array_equal(download(output), expected)
        if resident_reuse is not None and n % 4 == 0:
            tiles = ("col4", "col4_dpp")
            if quant == "q6_k" and n % 8 == 0:
                tiles += ("col8_dpp", "col8_dpp_coalesced")
            if quant == "q5_k" and sorted_rows and rows >= 8192:
                tiles += ("col4_dpp_pingpong",)
            for tile in tiles:
                launch = getattr(gemv, f"gguf_{quant}_selected_grouped_k512_{tile}_gemv_bf16_bf16_out")
                copy_host_to_device(output, host_array_ptr(sentinel), runtime=runtime)
                launch(
                    dx.ptr, dp.ptr, None if sorted_rows else dm.ptr, dw.ptr, output.ptr,
                    x_rows, rows, experts, k, n, library=library, runtime=runtime,
                )
                np.testing.assert_array_equal(download(output), expected)
        # Check all columns of a small row sample against independent GGUF math.
        oracles = []
        for row in range(min(rows, 3)):
            weights = dequantize_gguf_data(raw[selected[row]], qtype)
            oracle = weights.astype(np.float64) @ f32(x[row // topk]).astype(np.float64)
            np.testing.assert_allclose(f32(got[row]), oracle, rtol=0.008, atol=0.005)
            oracles.append(oracle)
        def logsoftmax(v):
            v = np.asarray(v,dtype=np.float64)
            v -= v.max(axis=-1,keepdims=True)
            return v - np.log(np.exp(v).sum(axis=-1,keepdims=True))
        oracle = np.stack(oracles)
        actual = f32(got[:len(oracles)])
        lp,lq = logsoftmax(oracle),logsoftmax(actual)
        assert np.max(np.sum(np.exp(lp)*(lp-lq),axis=-1)) <= .05
        assert np.mean(oracle.argmax(-1)==actual.argmax(-1)) >= .9
    finally:
        runtime.device_synchronize()
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)
