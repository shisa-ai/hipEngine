"""Exact QSA decode gate fusion: fused epilogue matches context + gate launch.

Every sparse decode owner can write ``context / (1.0f + expf(-gate[index]))``
directly into the gated buffer. The fused output must be bit-identical to the
unfused two-launch chain (context kernel followed by
``qwen4_exp_qsa_gate_context_f32``), including nonfinite/edge gate values.
"""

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
from hipengine.kvcache import KVLiveSpans
from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa as qsa
from hipengine.loading.materialize import float_array_to_bf16_bits


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _hip_available(), reason="HIP runtime is not available"
)


class _Device:
    def __init__(self) -> None:
        self.runtime = get_hip_runtime()
        self.buffers = []

    def put(self, array):
        host = np.ascontiguousarray(array)
        device = malloc(max(host.nbytes, 4), runtime=self.runtime)
        copy_host_to_device(device, host_array_ptr(host), runtime=self.runtime)
        self.buffers.append(device)
        return device

    def get(self, device, like):
        out = np.empty_like(like)
        self.runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), device, out.nbytes, runtime=self.runtime)
        return out

    def close(self) -> None:
        for device in reversed(self.buffers):
            free(device, runtime=self.runtime)


def _gate_values(shape, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gate = rng.normal(0.0, 2.0, size=shape).astype(np.float32)
    flat = gate.reshape(-1)
    if flat.size >= 4:
        flat[0:4] = np.array([-40.0, 0.0, 40.0, -0.0], dtype=np.float32)
    return gate


@pytest.mark.parametrize("rows,edge", [(1, False), (3, True)])
def test_h256_head_pair_rows_gate_fusion_is_bit_exact(rows, edge):
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture

    fixture = Fixture(rows, 2051, edge=edge, page256=True, query_heads=16)
    device = _Device()
    try:
        gate = device.put(_gate_values(fixture.query.shape, 11 + rows))
        context = device.put(np.full_like(fixture.query, np.nan))
        gated = device.put(np.full_like(fixture.query, np.nan))
        kwargs = dict(
            rows=rows, selected_stride=2051, block_size=256, query_heads=16,
            kv_heads=2, head_dim=256, library=fixture.library,
            runtime=fixture.runtime,
        )
        fn = qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32
        args = (fixture.dq.ptr, fixture.dk.ptr, fixture.dv.ptr,
                fixture.ds.ptr, fixture.dc.ptr)
        fn(*args, context.ptr, fixture.spans, **kwargs)
        qsa.qwen4_exp_qsa_gate_context_f32(
            context.ptr, gate.ptr, gated.ptr, fixture.query.size,
            library=fixture.library, runtime=fixture.runtime)
        fixture.runtime.device_synchronize()
        want = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(want), gated, runtime=fixture.runtime)
        fn(*args, gated.ptr, fixture.spans, gate_ptr=gate.ptr, **kwargs)
        fixture.runtime.device_synchronize()
        got = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(got), gated, runtime=fixture.runtime)
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    finally:
        device.close()
        fixture.close()


@pytest.mark.parametrize("variant", ["wave", "page256", "head_quad"])
def test_h256_wave_rows_gate_fusion_is_bit_exact(variant):
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture

    query_heads = 16 if variant == "head_quad" else 24
    fixture = Fixture(2, 257, page256=variant != "wave", query_heads=query_heads)
    device = _Device()
    try:
        gate = device.put(_gate_values(fixture.query.shape, 23))
        context = device.put(np.zeros_like(fixture.query))
        gated = device.put(np.zeros_like(fixture.query))
        kwargs = dict(
            rows=2, selected_stride=257, block_size=256, query_heads=query_heads,
            kv_heads=2, head_dim=256, library=fixture.library,
            runtime=fixture.runtime,
        )
        fn = {
            "wave": qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32,
            "page256": qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32,
            "head_quad": qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32,
        }[variant]
        args = (fixture.dq.ptr, fixture.dk.ptr, fixture.dv.ptr,
                fixture.ds.ptr, fixture.dc.ptr)
        fn(*args, context.ptr, fixture.spans, **kwargs)
        qsa.qwen4_exp_qsa_gate_context_f32(
            context.ptr, gate.ptr, gated.ptr, fixture.query.size,
            library=fixture.library, runtime=fixture.runtime)
        fixture.runtime.device_synchronize()
        want = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(want), gated, runtime=fixture.runtime)
        fn(*args, gated.ptr, fixture.spans, gate_ptr=gate.ptr, **kwargs)
        fixture.runtime.device_synchronize()
        got = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(got), gated, runtime=fixture.runtime)
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    finally:
        device.close()
        fixture.close()


@pytest.mark.parametrize("selected,edge", [(33, False), (2051, True)])
def test_ordered_v1_and_v2_gate_fusion_is_bit_exact(selected, edge):
    from tests.test_gpu_qwen4exp_qsa_ordered_v2 import OrderedV2Fixture

    fixture = OrderedV2Fixture(selected, edge=edge)
    device = _Device()
    try:
        gate = device.put(_gate_values(fixture.query.shape, 31))
        context = device.put(np.full_like(fixture.query, np.nan))
        gated = device.put(np.full_like(fixture.query, np.nan))
        kwargs = dict(
            selected_count=selected, block_size=256, query_heads=24,
            kv_heads=2, head_dim=256, library=fixture.library,
            runtime=fixture.runtime,
        )
        for fn in (
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32,
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32,
        ):
            args = (fixture.dq.ptr, fixture.dk.ptr, fixture.dv.ptr,
                    fixture.ds.ptr, fixture.scores.ptr, fixture.coefficients.ptr)
            fn(*args, context.ptr, fixture.spans, **kwargs)
            qsa.qwen4_exp_qsa_gate_context_f32(
                context.ptr, gate.ptr, gated.ptr, fixture.query.size,
                library=fixture.library, runtime=fixture.runtime)
            fixture.runtime.device_synchronize()
            want = np.empty_like(fixture.query)
            copy_device_to_host(host_array_ptr(want), gated, runtime=fixture.runtime)
            fn(*args, gated.ptr, fixture.spans, gate_ptr=gate.ptr, **kwargs)
            fixture.runtime.device_synchronize()
            got = np.empty_like(fixture.query)
            copy_device_to_host(host_array_ptr(got), gated, runtime=fixture.runtime)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    finally:
        device.close()
        fixture.close()


def test_ordered_c1_dense_and_rows_gate_fusion_is_bit_exact():
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture

    fixture = Fixture(3, 2051, edge=True, page256=True, query_heads=16)
    device = _Device()
    try:
        gate = device.put(_gate_values(fixture.query.shape, 37))
        context = device.put(np.full_like(fixture.query, np.nan))
        gated = device.put(np.full_like(fixture.query, np.nan))
        # c1 ordered + dense ordered on row 0.
        row_query = fixture.upload(fixture.query[:1])
        row_positions = fixture.upload(fixture.selected[:1])
        row_counts = fixture.upload(fixture.counts[:1])
        row_tables = fixture.upload(fixture.tables[:1])
        live = fixture.upload(np.array([int(fixture.counts[0])], np.int64))
        c1_spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                row_tables.ptr, fixture.tables[:1].shape, DType.INT32,
                Device("hip", 0)),
            live_counts=Tensor.from_handle(
                live.ptr, (1,), DType.INT64, Device("hip", 0)),
            max_live_count=fixture.spans.max_live_count, storage_dtype=DType.BF16)
        workspace = fixture.upload(np.full((3, 16, 2051), np.nan, np.float32))
        c1_kwargs = dict(
            rows=1, selected_stride=2051, block_size=256, query_heads=16,
            kv_heads=2, head_dim=256, library=fixture.library,
            runtime=fixture.runtime, workspace_ptr=workspace.ptr,
            workspace_bytes=workspace.nbytes,
        )
        c1_args = (row_query.ptr, fixture.dk.ptr, fixture.dv.ptr,
                   row_positions.ptr, row_counts.ptr)
        for fn, args, spans in (
            (qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32,
             c1_args, c1_spans),
            (qsa.qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32,
             (row_query.ptr, fixture.dk.ptr, fixture.dv.ptr, 0, 0), c1_spans),
        ):
            fn(*args, context.ptr, spans, **c1_kwargs)
            qsa.qwen4_exp_qsa_gate_context_f32(
                context.ptr, gate.ptr, gated.ptr, 16 * 256,
                library=fixture.library, runtime=fixture.runtime)
            fixture.runtime.device_synchronize()
            want = np.empty((1, 16, 256), np.float32)
            copy_device_to_host(
                host_array_ptr(want), gated, want.nbytes, runtime=fixture.runtime)
            fn(*args, gated.ptr, spans, gate_ptr=gate.ptr, **c1_kwargs)
            fixture.runtime.device_synchronize()
            got = np.empty_like(want)
            copy_device_to_host(
                host_array_ptr(got), gated, got.nbytes, runtime=fixture.runtime)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

        # Multi-row ordered owner.
        workspace = tuple(
            fixture.upload(np.full((planes, 3, 16, 2051), np.nan, np.float32))
            for planes in (1, 2)
        )
        row_kwargs = dict(
            rows=3, selected_stride=2051, block_size=256, query_heads=16,
            kv_heads=2, head_dim=256, library=fixture.library,
            runtime=fixture.runtime, workspace=workspace,
        )
        fn = qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32
        fn(fixture.dq.ptr, fixture.dk.ptr, fixture.dv.ptr, fixture.ds.ptr,
           fixture.dc.ptr, context.ptr, fixture.spans, **row_kwargs)
        qsa.qwen4_exp_qsa_gate_context_f32(
            context.ptr, gate.ptr, gated.ptr, fixture.query.size,
            library=fixture.library, runtime=fixture.runtime)
        fixture.runtime.device_synchronize()
        want = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(want), gated, runtime=fixture.runtime)
        fn(fixture.dq.ptr, fixture.dk.ptr, fixture.dv.ptr, fixture.ds.ptr,
           fixture.dc.ptr, gated.ptr, fixture.spans, gate_ptr=gate.ptr, **row_kwargs)
        fixture.runtime.device_synchronize()
        got = np.empty_like(fixture.query)
        copy_device_to_host(host_array_ptr(got), gated, runtime=fixture.runtime)
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    finally:
        device.close()
        fixture.close()


def test_h128_rows_wave32_and_scalar_gate_fusion_is_bit_exact():
    runtime = get_hip_runtime()
    device = _Device()
    rng = np.random.default_rng(43)
    rows, capacity, block_size = 3, 512, 256
    q_heads, kv_heads, head_dim = 4, 2, 128
    stride = 129
    query = rng.normal(0.0, 0.1, (rows, q_heads, head_dim)).astype(np.float32)
    key = float_array_to_bf16_bits(
        rng.normal(0.0, 0.1, (capacity, kv_heads, head_dim)).astype(np.float32))
    value = float_array_to_bf16_bits(
        rng.normal(0.0, 0.1, (capacity, kv_heads, head_dim)).astype(np.float32))
    tables = np.stack([np.arange(2, dtype=np.int32)[::-1]] * rows)
    selected = np.stack([np.sort(rng.choice(capacity, stride, replace=False))
                         for _ in range(rows)]).astype(np.int64)
    counts = np.full(rows, stride, dtype=np.int32)
    try:
        d_query = device.put(query)
        d_key = device.put(key)
        d_value = device.put(value)
        d_tables = device.put(tables)
        d_live = device.put(np.full(rows, capacity, np.int64))
        d_selected = device.put(selected)
        d_counts = device.put(counts)
        spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                d_tables.ptr, tables.shape, DType.INT32, Device("hip", 0)),
            live_counts=Tensor.from_handle(
                d_live.ptr, (rows,), DType.INT64, Device("hip", 0)),
            max_live_count=capacity, storage_dtype=DType.BF16)
        gate = device.put(_gate_values(query.shape, 47))
        context = device.put(np.full_like(query, np.nan))
        gated = device.put(np.full_like(query, np.nan))
        kwargs = dict(
            rows=rows, selected_stride=stride, block_size=block_size,
            query_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim,
            runtime=runtime,
        )
        args = (d_query.ptr, d_key.ptr, d_value.ptr, d_selected.ptr,
                d_counts.ptr)
        for fn in (
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32,
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32,
        ):
            fn(*args, context.ptr, spans, **kwargs)
            qsa.qwen4_exp_qsa_gate_context_f32(
                context.ptr, gate.ptr, gated.ptr, query.size, runtime=runtime)
            runtime.device_synchronize()
            want = np.empty_like(query)
            copy_device_to_host(host_array_ptr(want), gated, runtime=runtime)
            fn(*args, gated.ptr, spans, gate_ptr=gate.ptr, **kwargs)
            runtime.device_synchronize()
            got = np.empty_like(query)
            copy_device_to_host(host_array_ptr(got), gated, runtime=runtime)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

        # Scalar base and wave32 owners on row 0.
        row_query = device.put(query[:1])
        row_selected = device.put(selected[0])
        scalar_kwargs = dict(
            selected_count=stride, block_size=block_size, query_heads=q_heads,
            kv_heads=kv_heads, head_dim=head_dim, runtime=runtime,
        )
        scalar_args = (row_query.ptr, d_key.ptr, d_value.ptr, row_selected.ptr)
        scalar_gate = device.put(_gate_values(query[:1].shape, 53))
        scalar_context = device.put(np.full((1, q_heads, head_dim), np.nan, np.float32))
        scalar_gated = device.put(np.full((1, q_heads, head_dim), np.nan, np.float32))
        for fn in (
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_f32,
            qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32,
        ):
            fn(*scalar_args, scalar_context.ptr, spans, **scalar_kwargs)
            qsa.qwen4_exp_qsa_gate_context_f32(
                scalar_context.ptr, scalar_gate.ptr, scalar_gated.ptr,
                q_heads * head_dim, runtime=runtime)
            runtime.device_synchronize()
            want = np.empty((1, q_heads, head_dim), np.float32)
            copy_device_to_host(host_array_ptr(want), scalar_gated, runtime=runtime)
            fn(*scalar_args, scalar_gated.ptr, spans,
               gate_ptr=scalar_gate.ptr, **scalar_kwargs)
            runtime.device_synchronize()
            got = np.empty_like(want)
            copy_device_to_host(host_array_ptr(got), scalar_gated, runtime=runtime)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    finally:
        device.close()
