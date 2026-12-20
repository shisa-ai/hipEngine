"""Operator parity and registration checks for INT8-WMMA GQA decode attention."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.tensor import Tensor
from hipengine.kernels.cpu_reference import (
    paged_attn_decode_int8_per_token_head,
    write_paged_kv_int8_per_token_head,
)
from hipengine.kernels.hip_gfx1100.attention import (
    build_qwen35_paged_attn_decode,
    qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans,
    qwen35_paged_attn_decode_int8_gqa_splitk_gate_fp16_spans,
    qwen35_paged_attn_decode_int8_gqa_splitk_spans,
    qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_bf16_spans,
    qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_fp16_spans,
    qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans,
    register_qwen35_paged_attn_decode_kernels,
)
from hipengine.kernels.registry import clear_registry_for_tests, resolve
from hipengine.kvcache import KVLiveSpans, KVScaleMetadata


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def setup_function() -> None:
    clear_registry_for_tests()


def test_int8_wmma_decode_variants_register_distinct_from_scalar_fallback() -> None:
    register_qwen35_paged_attn_decode_kernels()

    base = resolve(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="int8_per_token_head",
        variant="wmma_i8_gqa_splitk_spans",
    )
    gate_bf16 = resolve(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="int8_per_token_head",
        variant="wmma_i8_gqa_splitk_gate_bf16_spans",
    )
    gate_fp16 = resolve(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="int8_per_token_head",
        variant="wmma_i8_gqa_splitk_gate_fp16_spans",
    )
    scalar_base = resolve(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="int8_per_token_head",
        variant="gqa_splitk_spans",
    )
    scalar_gate = resolve(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="int8_per_token_head",
        variant="gqa_splitk_gate_bf16_spans",
    )

    assert base is qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans
    assert gate_bf16 is qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_bf16_spans
    assert gate_fp16 is qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_fp16_spans
    assert scalar_base is qwen35_paged_attn_decode_int8_gqa_splitk_spans
    assert scalar_gate is qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans
    assert base is not scalar_base
    assert gate_bf16 is not scalar_gate


def test_int8_wmma_decode_rejects_oversized_chunk_before_launch() -> None:
    metadata = KVScaleMetadata(
        k_scale=Tensor.from_handle(0x3000, (3, 256, 2), "fp32", Device("hip", 0)),
        v_scale=Tensor.from_handle(0x4000, (3, 256, 2), "fp32", Device("hip", 0)),
        scale_dtype="fp32",
    )
    spans = KVLiveSpans.paged_uniform(
        block_table=Tensor.from_handle(0x1000, (3,), "int32", Device("hip", 0)),
        live_counts=Tensor.from_handle(0x2000, (1,), "int64", Device("hip", 0)),
        max_live_count=1025,
        storage_dtype="int8_per_token_head",
        scale_metadata=metadata,
    )
    with pytest.raises(ValueError, match="chunk_size <= 512"):
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans(
            0, 0, 0, 0x3000, 0x4000, 0, 0, 0, 0, spans,
            513, 1, 256, 16, 2, 256, 1.0,
        )


def _upload(runtime, buffers, array: np.ndarray):
    host = np.ascontiguousarray(array)
    buf = malloc(max(host.nbytes, 4), runtime=runtime)
    buffers.append(buf)
    copy_host_to_device(buf, host_array_ptr(host), host.nbytes, runtime=runtime)
    return buf


def _download(runtime, buf, shape, dtype):
    out = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(out), buf, out.nbytes, runtime=runtime)
    return out


def _decode_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _relative_rms(actual: np.ndarray, expected: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    rms = float(np.sqrt(np.mean((actual - expected) ** 2)))
    ref = float(np.sqrt(np.mean(expected**2)))
    return rms / max(ref, 1e-12)


def _case_inputs(*, num_q_heads: int, num_kv_heads: int, context_len: int,
                 chunk_size: int, scale_dtype: np.dtype):
    block_size = 256
    head_dim = 256
    num_splits = (context_len + chunk_size - 1) // chunk_size
    rng = np.random.default_rng(20261220 + num_q_heads + context_len + chunk_size)
    query = rng.normal(0.0, 0.2, size=(num_q_heads, head_dim)).astype(np.float32)
    key_rows = rng.normal(0.0, 0.25, size=(context_len, num_kv_heads, head_dim)).astype(np.float32)
    value_rows = rng.normal(0.0, 0.25, size=(context_len, num_kv_heads, head_dim)).astype(np.float32)
    key_rows[0, 0] = 0.0
    value_rows[-1, -1] = 0.0
    block_table = np.arange(num_splits - 1, -1, -1, dtype=np.int32)
    cache = write_paged_kv_int8_per_token_head(
        key_rows,
        value_rows,
        np.arange(context_len, dtype=np.int64),
        block_table,
        block_size=block_size,
        scale_dtype=scale_dtype,
    )
    expected = paged_attn_decode_int8_per_token_head(
        query,
        *cache,
        np.asarray([context_len], dtype=np.int64),
        block_table=block_table,
        block_size=block_size,
        scale=head_dim**-0.5,
        output_dtype=np.float32,
    )
    return query, cache, block_table, expected, num_splits, head_dim, block_size


def _declared_quantization_reference(
    query: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    block_table: np.ndarray,
    context_len: int,
    chunk_size: int,
    scale: float,
) -> np.ndarray:
    """Float64 combination of the kernel's declared per-row Q/P INT8 codes."""

    key_cache, value_cache, k_scale, v_scale = cache
    num_q_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[2]
    q_per_kv = num_q_heads // num_kv_heads
    num_splits = (context_len + chunk_size - 1) // chunk_size
    f32 = np.float32
    partial_out = np.zeros((num_q_heads, num_splits, head_dim), dtype=np.float64)
    partial_m = np.zeros((num_q_heads, num_splits), dtype=np.float64)
    partial_l = np.zeros((num_q_heads, num_splits), dtype=np.float64)
    for kv_head in range(num_kv_heads):
        for split in range(num_splits):
            token_start = split * chunk_size
            if token_start >= context_len:
                continue
            tokens = np.arange(token_start, min(token_start + chunk_size, context_len))
            physical = block_table[tokens >> 8].astype(np.int64) * 256 + (tokens & 255)
            block_index = physical >> 8
            block_offset = physical & 255
            key = key_cache[block_index, block_offset, kv_head].astype(np.int64)
            value = value_cache[block_index, block_offset, kv_head].astype(np.int64)
            k_s = k_scale[block_index, block_offset, kv_head].astype(f32)
            v_s = v_scale[block_index, block_offset, kv_head].astype(f32)
            for local_row in range(q_per_kv):
                q_head = kv_head * q_per_kv + local_row
                q_row = query[q_head].astype(f32)
                q_scale = (np.max(np.abs(q_row)) / f32(127.0)).astype(f32)
                if q_scale > 0.0:
                    q_code = np.clip(
                        np.rint((q_row / q_scale).astype(f32)), -127, 127
                    ).astype(np.int64)
                else:
                    q_code = np.zeros_like(q_row, dtype=np.int64)
                dot = q_code @ key.T
                scores = (dot.astype(f32) * q_scale) * k_s * f32(scale)
                row_max = scores.max()
                exponentials = np.exp((scores - row_max).astype(f32)).astype(f32)
                scaled_p = (exponentials * v_s).astype(f32)
                row_sum = exponentials.sum(dtype=f32)
                p_scale = (np.max(np.abs(scaled_p)) / f32(127.0)).astype(f32)
                if p_scale > 0.0:
                    p_code = np.clip(
                        np.rint((scaled_p / p_scale).astype(f32)), 0, 127
                    ).astype(np.int64)
                else:
                    p_code = np.zeros_like(scaled_p, dtype=np.int64)
                partial_out[q_head, split] = (p_code @ value).astype(f32) * p_scale
                partial_m[q_head, split] = row_max
                partial_l[q_head, split] = row_sum
    global_max = np.max(partial_m, axis=1, keepdims=True)
    weights = np.where(partial_l > 0.0, np.exp(partial_m - global_max), 0.0)
    return (
        np.einsum("qsh,qs->qh", partial_out, weights)
        / np.maximum(np.sum(partial_l * weights, axis=1, keepdims=True), 1e-20)
    ).astype(np.float32)


def _spans_for(runtime, buffers, block_table, cache, context_len):
    device = Device("hip", 0)
    block_table_b = _upload(runtime, buffers, block_table)
    live_counts_b = _upload(runtime, buffers, np.asarray([context_len], dtype=np.int64))
    k_scale_b = _upload(runtime, buffers, cache[2])
    v_scale_b = _upload(runtime, buffers, cache[3])
    scale_dtype = DType.FP32 if cache[2].dtype == np.float32 else DType.FP16
    metadata = KVScaleMetadata(
        k_scale=Tensor.from_handle(k_scale_b.ptr, cache[2].shape, scale_dtype, device),
        v_scale=Tensor.from_handle(v_scale_b.ptr, cache[3].shape, scale_dtype, device),
        scale_dtype=scale_dtype,
    )
    spans = KVLiveSpans.paged_uniform(
        block_table=Tensor.from_handle(block_table_b.ptr, block_table.shape, DType.INT32, device),
        live_counts=Tensor.from_handle(live_counts_b.ptr, (1,), DType.INT64, device),
        max_live_count=context_len,
        storage_dtype=DType.INT8_PER_TOKEN_HEAD,
        scale_metadata=metadata,
    )
    return spans, k_scale_b, v_scale_b


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime not available")
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "context_len", "chunk_size", "scale_dtype"),
    (
        (16, 2, 515, 256, np.float16),
        (16, 2, 1025, 128, np.float32),
        (16, 2, 300, 192, np.float32),
        (24, 4, 515, 256, np.float16),
        (24, 4, 1025, 128, np.float32),
        (24, 4, 4097, 256, np.float16),
    ),
)
def test_int8_wmma_decode_matches_scalar_and_cpu(
    num_q_heads: int,
    num_kv_heads: int,
    context_len: int,
    chunk_size: int,
    scale_dtype: np.dtype,
) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_paged_attn_decode(load=True)
    query, cache, block_table, expected, num_splits, head_dim, block_size = _case_inputs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        context_len=context_len,
        chunk_size=chunk_size,
        scale_dtype=scale_dtype,
    )
    buffers = []
    try:
        query_b = _upload(runtime, buffers, query)
        key_b = _upload(runtime, buffers, cache[0])
        value_b = _upload(runtime, buffers, cache[1])
        spans, k_scale_b, v_scale_b = _spans_for(runtime, buffers, block_table, cache, context_len)
        out_scalar = np.zeros((num_q_heads, head_dim), dtype=np.float32)
        out_wmma = np.zeros_like(out_scalar)
        out_scalar_b = _upload(runtime, buffers, out_scalar)
        out_wmma_b = _upload(runtime, buffers, out_wmma)
        partial_out = np.zeros((num_q_heads, num_splits, head_dim), dtype=np.float32)
        partial_m = np.zeros((num_q_heads, num_splits), dtype=np.float32)
        partial_l = np.zeros_like(partial_m)
        po_s = _upload(runtime, buffers, partial_out)
        pm_s = _upload(runtime, buffers, partial_m)
        pl_s = _upload(runtime, buffers, partial_l)
        po_w = _upload(runtime, buffers, partial_out)
        pm_w = _upload(runtime, buffers, partial_m)
        pl_w = _upload(runtime, buffers, partial_l)

        common = (
            query_b.ptr, key_b.ptr, value_b.ptr, k_scale_b.ptr, v_scale_b.ptr,
            spans, chunk_size, num_splits, block_size,
            num_q_heads, num_kv_heads, head_dim, head_dim**-0.5,
        )
        qwen35_paged_attn_decode_int8_gqa_splitk_spans(
            *common[:5], out_scalar_b.ptr, po_s.ptr, pm_s.ptr, pl_s.ptr, *common[5:],
            library=library, runtime=runtime,
        )
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans(
            *common[:5], out_wmma_b.ptr, po_w.ptr, pm_w.ptr, pl_w.ptr, *common[5:],
            library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        out_scalar = _download(runtime, out_scalar_b, out_scalar.shape, np.float32)
        out_wmma = _download(runtime, out_wmma_b, out_wmma.shape, np.float32)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)

    assert np.all(np.isfinite(out_wmma))
    np.testing.assert_allclose(out_scalar, expected, rtol=3e-5, atol=3e-6)
    assert _relative_rms(out_wmma, out_scalar) < 0.035
    assert np.max(np.abs(out_wmma - out_scalar)) < 5e-3


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime not available")
@pytest.mark.parametrize(
    ("gate_variant", "scalar_gate", "wmma_gate", "gate_dtype"),
    (
        ("bf16", qwen35_paged_attn_decode_int8_gqa_splitk_gate_bf16_spans,
         qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_bf16_spans, np.uint16),
        ("fp16", qwen35_paged_attn_decode_int8_gqa_splitk_gate_fp16_spans,
         qwen35_paged_attn_decode_int8_wmma_gqa_splitk_gate_fp16_spans, np.float16),
    ),
    ids=("gate-bf16", "gate-fp16"),
)
def test_int8_wmma_decode_gate_matches_scalar_gate(
    gate_variant: str,
    scalar_gate,
    wmma_gate,
    gate_dtype: np.dtype,
) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_paged_attn_decode(load=True)
    num_q_heads, num_kv_heads = 24, 4
    context_len, chunk_size = 515, 256
    query, cache, block_table, _expected, num_splits, head_dim, block_size = _case_inputs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        context_len=context_len,
        chunk_size=chunk_size,
        scale_dtype=np.float16,
    )
    rng = np.random.default_rng(20261221)
    gate_f32 = rng.normal(0.0, 0.5, size=(num_q_heads, head_dim)).astype(np.float32)
    if gate_dtype == np.uint16:
        bits = gate_f32.view(np.uint32)
        gate = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    else:
        gate = gate_f32.astype(np.float16)
    buffers = []
    try:
        query_b = _upload(runtime, buffers, query)
        key_b = _upload(runtime, buffers, cache[0])
        value_b = _upload(runtime, buffers, cache[1])
        spans, k_scale_b, v_scale_b = _spans_for(runtime, buffers, block_table, cache, context_len)
        gate_b = _upload(runtime, buffers, gate)
        out_scalar = np.zeros((num_q_heads, head_dim), dtype=gate_dtype)
        out_wmma = np.zeros_like(out_scalar)
        out_scalar_b = _upload(runtime, buffers, out_scalar)
        out_wmma_b = _upload(runtime, buffers, out_wmma)
        partial_out = np.zeros((num_q_heads, num_splits, head_dim), dtype=np.float32)
        partial_m = np.zeros((num_q_heads, num_splits), dtype=np.float32)
        partial_l = np.zeros_like(partial_m)
        po_s = _upload(runtime, buffers, partial_out)
        pm_s = _upload(runtime, buffers, partial_m)
        pl_s = _upload(runtime, buffers, partial_l)
        po_w = _upload(runtime, buffers, partial_out)
        pm_w = _upload(runtime, buffers, partial_m)
        pl_w = _upload(runtime, buffers, partial_l)
        args = (
            query_b.ptr, key_b.ptr, value_b.ptr, k_scale_b.ptr, v_scale_b.ptr,
            gate_b.ptr,
        )
        tail = (
            spans, chunk_size, num_splits, block_size,
            num_q_heads, num_kv_heads, head_dim, head_dim, 1, head_dim**-0.5,
        )
        scalar_gate(
            *args, out_scalar_b.ptr, po_s.ptr, pm_s.ptr, pl_s.ptr, *tail,
            library=library, runtime=runtime,
        )
        wmma_gate(
            *args, out_wmma_b.ptr, po_w.ptr, pm_w.ptr, pl_w.ptr, *tail,
            library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        out_scalar = _download(runtime, out_scalar_b, out_scalar.shape, gate_dtype)
        out_wmma = _download(runtime, out_wmma_b, out_wmma.shape, gate_dtype)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)

    if gate_dtype == np.uint16:
        actual_f = _decode_bf16(out_wmma)
        expected_f = _decode_bf16(out_scalar)
    else:
        actual_f = out_wmma.astype(np.float32)
        expected_f = out_scalar.astype(np.float32)
    assert np.all(np.isfinite(actual_f))
    assert _relative_rms(actual_f, expected_f) < 0.035
    assert np.max(np.abs(actual_f - expected_f)) < 5e-3

@pytest.mark.skipif(not _hip_available(), reason="HIP runtime not available")
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "context_len", "chunk_size", "scale_dtype"),
    (
        (16, 2, 515, 256, np.float16),
        (24, 4, 1025, 128, np.float32),
    ),
)
def test_int8_wmma_decode_matches_declared_quantization_reference(
    num_q_heads: int,
    num_kv_heads: int,
    context_len: int,
    chunk_size: int,
    scale_dtype: np.dtype,
) -> None:
    """Operator gate: FP32 arithmetic against the same declared INT8 codes."""

    runtime = get_hip_runtime()
    library = build_qwen35_paged_attn_decode(load=True)
    query, cache, block_table, _expected, num_splits, head_dim, block_size = _case_inputs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        context_len=context_len,
        chunk_size=chunk_size,
        scale_dtype=scale_dtype,
    )
    reference = _declared_quantization_reference(
        query, cache, block_table, context_len, chunk_size, head_dim**-0.5
    )
    buffers = []
    try:
        query_b = _upload(runtime, buffers, query)
        key_b = _upload(runtime, buffers, cache[0])
        value_b = _upload(runtime, buffers, cache[1])
        spans, k_scale_b, v_scale_b = _spans_for(runtime, buffers, block_table, cache, context_len)
        out = np.zeros((num_q_heads, head_dim), dtype=np.float32)
        out_b = _upload(runtime, buffers, out)
        partial_out = np.zeros((num_q_heads, num_splits, head_dim), dtype=np.float32)
        partial_m = np.zeros((num_q_heads, num_splits), dtype=np.float32)
        partial_l = np.zeros_like(partial_m)
        po_b = _upload(runtime, buffers, partial_out)
        pm_b = _upload(runtime, buffers, partial_m)
        pl_b = _upload(runtime, buffers, partial_l)
        qwen35_paged_attn_decode_int8_wmma_gqa_splitk_spans(
            query_b.ptr,
            key_b.ptr,
            value_b.ptr,
            k_scale_b.ptr,
            v_scale_b.ptr,
            out_b.ptr,
            po_b.ptr,
            pm_b.ptr,
            pl_b.ptr,
            spans,
            chunk_size,
            num_splits,
            block_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            head_dim**-0.5,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        out = _download(runtime, out_b, out.shape, np.float32)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)
    assert np.all(np.isfinite(out))
    difference = out.astype(np.float64) - reference.astype(np.float64)
    relative_l2 = np.linalg.norm(difference) / max(np.linalg.norm(reference.astype(np.float64)), 1e-20)
    assert relative_l2 <= 1e-5, relative_l2
