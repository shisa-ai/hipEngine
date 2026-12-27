"""INT8 Qwen4 K/V cache: records, gather and attention against float64."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.memory import (
    copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.core.tensor import Tensor
from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa_int8 as int8
from hipengine.kvcache import KVLiveSpans

try:
    ctypes.CDLL("libamdhip64.so")
    HIP_AVAILABLE = True
except OSError:
    HIP_AVAILABLE = False
pytestmark = pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")

HEADS, KV, DIM, PAGE, RECORD = 16, 2, 256, 256, int8.KV_INT8_RECORD_BYTES


class Arena:
    def __init__(self):
        self.buffers = []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes))
        copy_host_array_to_device(self.buffers[-1], array)
        return self.buffers[-1]

    def get(self, buffer, shape, dtype):
        out = np.empty(shape, dtype)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes)
        return out

    def spans(self, table, counts):
        """One page table per row; ``counts`` are positions or live lengths."""
        rows = len(counts)
        tables = np.tile(np.asarray(table, np.int32), (rows, 1))
        counts = np.asarray(counts, np.int64)
        place = Device("hip", 0)
        return KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(self.put(tables).ptr, tables.shape, DType.INT32, place),
            live_counts=Tensor.from_handle(self.put(counts).ptr, counts.shape, DType.INT64, place),
            max_live_count=PAGE * len(table), storage_dtype=DType.INT8)


@pytest.fixture
def arena():
    made = Arena()
    yield made
    for buffer in made.buffers:
        free(buffer)


def filled(arena, tokens, table):
    """Write ``tokens`` positions through the kernel; return inputs and caches."""
    rng = np.random.default_rng(3)
    pool = (max(table) + 1) * PAGE
    size = pool * KV * RECORD
    caches = [arena.put(np.full(size, 0xA5, np.uint8)) for _ in range(2)]
    source = [rng.normal(0, 1 + 3 * i, (tokens, KV, DIM)).astype(np.float32) for i in range(2)]
    source[1][0, 0] = 0
    inputs = [arena.put(x) for x in source]
    int8.qwen4_exp_kv_int8_write(
        inputs[0].ptr, inputs[1].ptr, caches[0].ptr, caches[1].ptr,
        arena.spans(table, range(tokens)), tokens, PAGE, KV, DIM)
    decoded = []
    for buffer in caches:
        raw = arena.get(buffer, (pool, KV, RECORD), np.uint8)
        physical = [table[p // PAGE] * PAGE + p % PAGE for p in range(tokens)]
        rest = np.setdiff1d(np.arange(len(raw)), physical)
        assert (raw[rest] == 0xA5).all(), "a record outside the written positions changed"
        records = raw[physical]
        codes = records[..., :DIM].astype(np.int8).astype(np.float64)
        scales = np.ascontiguousarray(records[..., DIM:]).view(np.float32).astype(np.float64)
        decoded.append(codes * scales)
    return source, caches, decoded


def test_write_keeps_every_value_within_half_a_step(arena) -> None:
    source, _, decoded = filled(arena, 700, (2, 0, 3))
    for x, y in zip(source, decoded, strict=True):
        step = np.abs(x).max(-1, keepdims=True) / 127
        assert (np.abs(x - y) <= 0.5001 * step).all()


def test_gather_expands_the_stored_values(arena) -> None:
    _, caches, decoded = filled(arena, 700, (2, 0, 3))
    outputs = [arena.put(np.full((700, KV, DIM), np.nan, np.float16)) for _ in range(2)]
    int8.qwen4_exp_kv_int8_gather_f16(
        caches[0].ptr, caches[1].ptr, arena.spans((2, 0, 3), (1,)), outputs[0].ptr, outputs[1].ptr,
        block_size=PAGE, first_position=5, context_len=700)
    for buffer, reference in zip(outputs, decoded, strict=True):
        out = arena.get(buffer, (700, KV, DIM), np.float16)
        assert np.isnan(out[:5]).all()
        np.testing.assert_allclose(out[5:], reference[5:], rtol=1.1e-3, atol=1e-7)


@pytest.mark.parametrize("split", (False, True))
@pytest.mark.parametrize("dense", (False, True))
@pytest.mark.parametrize("live", ((1,), (700,), (3, 130, 129, 700), (697, 698, 699, 700, 1, 2, 3, 4)))
def test_attention_matches_float64(arena, live, dense, split) -> None:
    table, rows, stride = (2, 0, 3), len(live), 701
    _, caches, (keys, values) = filled(arena, 700, table)
    rng = np.random.default_rng(9)
    query = rng.normal(0, 1, (rows, HEADS, DIM)).astype(np.float32)
    chosen = np.full((rows, stride), -1, np.int64)
    for row, count in enumerate(live):
        chosen[row, :count] = np.arange(count) if dense else np.sort(rng.permutation(700)[:count])
    guard = 8
    out = arena.put(np.full((rows + guard, HEADS, DIM), 7, np.float32))
    parts = rows * HEADS * (stride // 128)
    work = (arena.put(np.zeros(parts * 2, np.float32)), arena.put(np.zeros(parts * DIM, np.float32)))
    int8.qwen4_exp_kv_int8_attention(
        arena.put(query).ptr, caches[0].ptr, caches[1].ptr,
        0 if dense else arena.put(chosen).ptr,
        0 if dense else arena.put(np.asarray(live, np.int32)).ptr,
        out.ptr, arena.spans(table, live), rows=rows, selected_stride=stride, block_size=PAGE,
        query_heads=HEADS, kv_heads=KV, head_dim=DIM,
        workspace=tuple(x for b in work for x in (b.ptr, b.nbytes)) if split else ())
    result = arena.get(out, (rows + guard, HEADS, DIM), np.float32)
    assert (result[rows:] == 7).all()
    for row, count in enumerate(live):
        at = chosen[row, :count]
        for head in range(HEADS):
            score = keys[at, head // 8] @ query[row, head].astype(np.float64) / 16
            weight = np.exp(score - score.max())
            reference = weight @ values[at, head // 8] / weight.sum()
            np.testing.assert_allclose(result[row, head], reference, atol=2e-5)


def test_mismatched_storage_is_refused(arena) -> None:
    spans = arena.spans((0,), (1,))
    with pytest.raises(ValueError, match="256-token pages"):
        int8.qwen4_exp_kv_int8_write(1, 1, 1, 1, spans, 1, 128, KV, DIM)
    with pytest.raises(ValueError, match="undersized"):
        int8.qwen4_exp_kv_int8_attention(
            1, 1, 1, 0, 0, 1, spans, rows=1, selected_stride=256, block_size=PAGE, query_heads=HEADS,
            kv_heads=KV, head_dim=DIM, workspace=(1, 8, 1, 8))
