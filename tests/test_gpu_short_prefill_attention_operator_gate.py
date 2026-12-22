"""Float64 operator gate for the two short-prompt prefill attention owners.

The native paged kernel and the WMMA flash kernel can both serve a short
Qwen-hybrid prompt. Each is compared with a float64 reference on identical
BF16 inputs, not with the other, and the native kernel must read the same
values through contiguous, shifted and gapped page tables.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.device import Device
from hipengine.core.tensor import Tensor
from hipengine.kvcache import KVLiveSpans

HEADS, KV_HEADS, DIM, BLOCK = 16, 2, 256, 256
BOUND = 8e-3  # BF16 operands, FP32 accumulate (docs/EXECUTION-PROFILES.md 4.1)


def _bf16(array):
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _reference(query, keys, values, gate):
    out = np.zeros(query.shape, np.float64)
    per_kv = HEADS // KV_HEADS
    for row in range(len(query)):
        for kv in range(KV_HEADS):
            heads = slice(kv * per_kv, (kv + 1) * per_kv)
            scores = query[row, heads] @ keys[: row + 1, kv].T * DIM ** -0.5
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            out[row, heads] = probs / probs.sum(axis=1, keepdims=True) @ values[: row + 1, kv]
    return out / (1.0 + np.exp(-gate))


@pytest.mark.parametrize("rows", [1, 7, 33, 120, 255, 256, 257, 511, 1100, 4096])
def test_short_prefill_owners_meet_the_float64_bound(rows, hip_test_target_arch):
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime unavailable")
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.attention.flash_prefill_wmma import (
        build_flash_prefill_wmma, qwen35_flash_prefill_wmma_bf16_head_major,
    )
    from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import (
        build_qwen35_paged_attn_decode, qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans,
    )

    runtime = get_hip_runtime()
    buffers = []

    def upload(array):
        array = np.ascontiguousarray(array)
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes, runtime=runtime)
        return buffers[-1]

    def download(buffer):
        bits = np.empty((rows, HEADS, DIM), np.uint16)
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(bits), buffer, bits.nbytes, runtime=runtime)
        return bits

    rng = np.random.default_rng(rows)
    query, gate = (_bf16(rng.normal(0, 1.0, (rows, HEADS, DIM))) for _ in range(2))
    keys, values = (_bf16(rng.normal(0, 1.0, (rows, KV_HEADS, DIM))) for _ in range(2))
    expected = _reference(*(_f32(x).astype(np.float64) for x in (query, keys, values, gate)))

    def check(actual, label):
        assert np.isfinite(actual).all(), label
        error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        print(f"{label} rows={rows} rel_l2={error:.3e} max_abs={np.abs(actual - expected).max():.3e}")
        assert error <= BOUND, (label, error)

    def tensor(buffer, shape, dtype):
        return Tensor.from_handle(buffer.ptr, shape, dtype, Device("hip", 0))

    blocks = (rows + BLOCK - 1) // BLOCK
    placements = {
        "contiguous": list(range(blocks)),
        "shifted": list(range(3, 3 + blocks)),
        "gapped": [2 * index + 1 for index in range(blocks)][::-1],
    }
    try:
        with hip_target_arch_environment(hip_test_target_arch):
            native_library = build_qwen35_paged_attn_decode(load=True)
            build_flash_prefill_wmma(load=True)
        query_f32, gate_buf = upload(_f32(query)), upload(gate)
        counts, positions = upload(np.arange(1, rows + 1)), upload(np.arange(rows))
        native = {}
        for name, pages in placements.items():
            # Unowned pages hold random bits: reading one changes the result.
            pool = [rng.integers(0, 65536, (2 * blocks + 3, BLOCK, KV_HEADS, DIM), dtype=np.uint16) for _ in range(2)]
            for plane, source in zip(pool, (keys, values), strict=True):
                for index, page in enumerate(pages):
                    part = source[index * BLOCK : (index + 1) * BLOCK]
                    plane[page, : len(part)] = part
            table = upload(np.tile(np.asarray(pages, np.int32), (rows, 1)))
            spans = KVLiveSpans.paged_uniform(
                block_table=tensor(table, (rows, blocks), "int32"),
                live_counts=tensor(counts, (rows,), "int64"), max_live_count=rows,
                storage_dtype="bf16", row_positions=tensor(positions, (rows,), "int64"),
                span_role="prefill",
            )
            out = upload(np.zeros_like(query))
            qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans(
                query_f32.ptr, upload(pool[0]).ptr, upload(pool[1]).ptr, gate_buf.ptr, out.ptr,
                spans, rows, rows, BLOCK, HEADS, KV_HEADS, DIM, DIM, 1, DIM ** -0.5,
                runtime=runtime, library=native_library,
            )
            native[name] = download(out)
            check(_f32(native[name]).astype(np.float64), f"native/{name}")
        assert all(np.array_equal(native["contiguous"], other) for other in native.values())

        out = upload(np.zeros_like(query))
        qwen35_flash_prefill_wmma_bf16_head_major(
            upload(query).ptr, upload(keys.swapaxes(0, 1)).ptr, upload(values.swapaxes(0, 1)).ptr, out.ptr,
            rows=rows, start=0, capacity=rows, num_q_heads=HEADS, num_kv_heads=KV_HEADS,
            head_dim=DIM, scale=DIM ** -0.5, runtime=runtime,
        )
        ungated = _f32(download(out)).astype(np.float64)
        check(ungated / (1.0 + np.exp(-_f32(gate).astype(np.float64))), "wmma")
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)
