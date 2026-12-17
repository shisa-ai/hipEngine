"""Ordered three-pass v2 decode preserves the parent's exact arithmetic."""

import ctypes

import numpy as np
import pytest

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.core.tensor import Tensor
from hipengine.kvcache import KVLiveSpans
from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa as qsa
from hipengine.loading.materialize import float_array_to_bf16_bits


def hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("stride,count,edge,query_scale", [
    (33, 0, False, 1.0), (33, 34, False, 1.0), (33, 1, True, 1.0),
    (33, 31, True, 1.0), (640, 639, True, 1.0),
    (2051, 2033, True, 40.0), (2051, 2051, False, 1e-3),
    (4096, 3073, True, 1.0),
])
def test_ordered_c1_device_count_matches_head_pair(stride, count, edge, query_scale):
    from hipengine.kernels.cpu_reference.qwen4_exp import qsa_sparse_gqa_attention
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture, bf16_to_float32

    f = Fixture(1, stride, edge=edge, page256=True, query_heads=16)
    try:
        f.query *= query_scale
        query = f.upload(f.query)
        counts = f.upload(np.array([count], np.int32))
        # Keep inactive selections and initial workspace explicitly poisoned.
        if 0 <= count <= stride:
            f.selected[0, count:] = np.iinfo(np.int64).max
        positions = f.upload(f.selected)
        workspace = f.upload(np.full((3, 16, stride), np.nan, np.float32))
        args = (query.ptr, f.dk.ptr, f.dv.ptr, positions.ptr, counts.ptr)
        kwargs = dict(rows=1, selected_stride=stride, block_size=256, query_heads=16,
                      kv_heads=2, head_dim=256, library=f.library, runtime=f.runtime)
        qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32(
            *args, f.parent.ptr, f.spans, **kwargs)
        qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32(
            *args, f.output.ptr, f.spans, workspace_ptr=workspace.ptr,
            workspace_bytes=workspace.nbytes, **kwargs)
        f.runtime.device_synchronize()
        parent = f.download(False)
        if count <= 0 or count > stride:
            np.testing.assert_array_equal(parent, np.full_like(parent, 23.0))
        got = f.download(True)
        np.testing.assert_array_equal(got.view(np.uint32), parent.view(np.uint32))
        if 1 <= count <= stride:
            selected = f.selected[0, :count]
            selected = selected[(selected >= 0) & (selected < 4352)]
            if selected.size:
                physical = f.tables[0, selected // 256] * 256 + selected % 256
                expected = qsa_sparse_gqa_attention(
                    f.query, bf16_to_float32(f.key[physical]), bf16_to_float32(f.value[physical]),
                    query_positions=[4351], key_positions=selected, selected_positions=[selected],
                )
                np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-5)
    finally:
        f.close()


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("stride,count", [(33, 0), (33, 34), (33, 1), (257, 256), (640, 639), (2051, 2049), (33, 2**32 + 1)])
def test_ordered_dense_c1_uses_i64_live_count(stride, count):
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture

    f = Fixture(1, stride, page256=True, query_heads=16)
    try:
        positions = f.upload(np.arange(stride, dtype=np.int64))
        explicit_count = f.upload(np.array([count if count <= stride else 0], np.int32))
        live = f.upload(np.array([count], np.int64))
        spans = KVLiveSpans.paged_uniform(
            block_table=f.spans.base_offsets,
            live_counts=Tensor.from_handle(live.ptr, (1,), DType.INT64, Device("hip", 0)),
            max_live_count=f.spans.max_live_count, storage_dtype=DType.BF16)
        workspace = f.upload(np.full((3, 16, stride), np.nan, np.float32))
        args = f.dq.ptr, f.dk.ptr, f.dv.ptr
        kwargs = dict(rows=1, selected_stride=stride, block_size=256, query_heads=16,
                      kv_heads=2, head_dim=256, library=f.library, runtime=f.runtime,
                      workspace_ptr=workspace.ptr, workspace_bytes=workspace.nbytes)
        qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32(
            *args, positions.ptr, explicit_count.ptr, f.parent.ptr, spans, **kwargs)
        qsa.qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32(
            *args, 0, 0, f.output.ptr, spans, **kwargs)
        f.runtime.device_synchronize()
        np.testing.assert_array_equal(f.download(True).view('u4'), f.download(False).view('u4'))
    finally:
        f.close()


@pytest.mark.skipif(not hip_available(), reason='HIP unavailable')
@pytest.mark.parametrize('rows,stride', [
    (3, 15), (3, 16), (3, 17), (4, 31), (4, 32), (2, 33), (4, 83),
    (3, 2051), (7, 640), (8, 4096), (9, 513), (11, 2),
])
def test_ordered_rows_reuses_scratch_with_distinct_page_tables(rows, stride):
    from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture

    f = Fixture(rows, stride, edge=True, page256=True, query_heads=16)
    try:
        # Invalid positions in both full packets and the scalar tail must
        # not change the recurrence or leak into the next row's page table.
        if stride == 83:
            f.selected[0, [15, 16, 31, 32, 79, 80]] = -1
            f.ds = f.upload(f.selected)
        f.run(False)
        workspace = tuple(f.upload(np.full((planes, rows, 16, stride), np.nan, np.float32))
                          for planes in (1, 2))
        qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32(
            f.dq.ptr, f.dk.ptr, f.dv.ptr, f.ds.ptr, f.dc.ptr, f.output.ptr, f.spans,
            rows=rows, selected_stride=stride, block_size=256, query_heads=16,
            kv_heads=2, head_dim=256, library=f.library, runtime=f.runtime, workspace=workspace)
        f.runtime.device_synchronize()
        got = f.download(True)
        np.testing.assert_array_equal(got.view('u4'), f.download(False).view('u4'))
        if rows <= 8:
            from tests.test_gpu_qwen4exp_qsa_h256_wave import bf16_to_float32

            selected = f.selected[0, :f.counts[0]]
            selected = selected[(selected >= 0) & (selected < 4352)]
            physical = f.tables[0, selected // 256] * 256 + selected % 256
            keys = bf16_to_float32(f.key[physical]).astype(np.float64)
            values = bf16_to_float32(f.value[physical]).astype(np.float64)
            for head, query in enumerate(f.query[0]):
                scores = keys[:, head // 8] @ query.astype(np.float64) / 16
                weights = np.exp(scores - scores.max())
                expected = weights @ values[:, head // 8] / weights.sum()
                np.testing.assert_allclose(got[0, head], expected, rtol=2e-4, atol=2e-5)
    finally:
        f.close()


class OrderedV2Fixture:
    """c1 decode fixture for the ordered parent and its v2 rewrite."""

    def __init__(self, selected, edge=False, query_scale=1.0, capacity=4352, query_heads=24):
        self.selected_count = selected
        self.query_heads = query_heads
        self.runtime = get_hip_runtime()
        self.allocations = []
        rng = np.random.default_rng(506)
        self.query = (rng.normal(0, 0.4, (1, query_heads, 256)) * query_scale).astype(np.float32)
        self.key = float_array_to_bf16_bits(
            rng.normal(0, 0.4, (capacity, 2, 256)).astype(np.float32))
        self.value = float_array_to_bf16_bits(
            rng.normal(0, 0.4, (capacity, 2, 256)).astype(np.float32))
        pages = 4352 // 256
        self.tables = rng.permutation(pages).astype(np.int32)[None, :]
        if selected <= capacity:
            self.positions = np.sort(rng.choice(capacity, size=selected, replace=False))
        else:
            self.positions = np.arange(selected) % capacity
        if edge and selected >= 4:
            self.positions = self.positions.copy()
            self.positions[0] = -1
            self.positions[1] = 10 ** 9
            self.positions[2] = 4352
        self.dq, self.dk, self.dv, self.ds = [
            self.upload(v) for v in
            (self.query, self.key, self.value, self.positions.astype(np.int64))]
        dt = self.upload(self.tables)
        dl = self.upload(np.array([capacity], dtype=np.int64))
        self.spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                dt.ptr, self.tables.shape, DType.INT32, Device("hip", 0)),
            live_counts=Tensor.from_handle(
                dl.ptr, (1,), DType.INT64, Device("hip", 0)),
            max_live_count=capacity, storage_dtype=DType.BF16)
        self.parent_out = self.upload(np.full(self.query.shape, 23.0, np.float32))
        self.candidate_out = self.upload(np.full(self.query.shape, 23.0, np.float32))
        self.scores = self.upload(np.zeros((query_heads, selected), np.float32))
        self.coefficients = self.upload(np.zeros((2, query_heads, selected), np.float32))
        self.library = qsa.build_qwen4_exp_qsa(load=True)

    def upload(self, values):
        values = np.ascontiguousarray(values)
        p = malloc(values.nbytes, runtime=self.runtime)
        self.allocations.append(p)
        copy_host_to_device(p, host_array_ptr(values), runtime=self.runtime)
        return p

    def run(self, candidate):
        target = self.candidate_out if candidate else self.parent_out
        fn = (qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32
              if candidate else
              qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32)
        fn(self.dq.ptr, self.dk.ptr, self.dv.ptr, self.ds.ptr,
           self.scores.ptr, self.coefficients.ptr, target.ptr, self.spans,
           selected_count=self.selected_count, block_size=256,
           query_heads=self.query_heads, kv_heads=2, head_dim=256,
           library=self.library, runtime=self.runtime)
        self.runtime.device_synchronize()

    def run_strict(self):
        qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_f32(
            self.dq.ptr, self.dk.ptr, self.dv.ptr, self.ds.ptr,
            self.parent_out.ptr, self.spans,
            selected_count=self.selected_count, block_size=256,
            query_heads=self.query_heads, kv_heads=2, head_dim=256,
            library=self.library, runtime=self.runtime,
        )
        self.runtime.device_synchronize()

    def download(self, candidate):
        out = np.empty_like(self.query)
        copy_device_to_host(
            host_array_ptr(out),
            self.candidate_out if candidate else self.parent_out,
            runtime=self.runtime)
        return out

    def close(self):
        for p in reversed(self.allocations):
            free(p, runtime=self.runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("selected,edge,query_scale", [
    (1, False, 1), (7, False, 1), (31, False, 1), (32, False, 1), (33, False, 1),
    (64, False, 1), (2048, False, 1), (2051, False, 1), (2051, True, 1),
    (2051, False, 40.0), (2051, False, 1e-3), (3000, False, 1), (4096, False, 1),
])
def test_ordered_v2_matches_parent_bitwise(selected, edge, query_scale):
    fixture = OrderedV2Fixture(selected, edge=edge, query_scale=query_scale)
    try:
        fixture.run(False)
        fixture.run(True)
        parent = fixture.download(False)
        candidate = fixture.download(True)
        assert np.array_equal(parent.view(np.uint32), candidate.view(np.uint32))
    finally:
        fixture.close()


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("selected,edge,query_scale", [
    (33, True, 1.0), (2051, False, 1.0), (2051, True, 40.0),
    (3000, False, 1e-3), (4096, False, 1.0),
])
def test_qwen4_ordered_v2_matches_single_pass_strict(selected, edge, query_scale):
    fixture = OrderedV2Fixture(selected, edge=edge, query_scale=query_scale, query_heads=16)
    try:
        fixture.run_strict()
        fixture.run(True)
        np.testing.assert_array_equal(
            fixture.download(True).view(np.uint32),
            fixture.download(False).view(np.uint32),
        )
    finally:
        fixture.close()


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
def test_ordered_v2_registration_and_guards():
    from types import SimpleNamespace
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.registry import resolve

    register_gfx1151_kernels(replace=True)
    candidate = resolve(
        backend="hip_gfx1151", layer="qsa_sparse_attention",
        quant="bf16_kv", variant="strict_ordered_three_pass_v2_spans")
    assert candidate is qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32
    spans = SimpleNamespace(spans_mode="uniform", storage_dtype=DType.BF16)
    with pytest.raises(ValueError, match="head_dim=256"):
        candidate(1, 1, 1, 1, 1, 1, 1, spans,
                  selected_count=4, block_size=256, query_heads=24,
                  kv_heads=2, head_dim=128)
    with pytest.raises(ValueError, match="selected_count <= 4096"):
        candidate(1, 1, 1, 1, 1, 1, 1, spans,
                  selected_count=4097, block_size=256, query_heads=24,
                  kv_heads=2, head_dim=256)
