"""FP32 split attention over remapped pages, including empty partitions."""
import numpy as np
import pytest

from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa as qsa
from tests.test_gpu_qwen4exp_qsa_h256_wave import Fixture, bf16_to_float32, hip_available


@pytest.mark.skipif(not hip_available(), reason='HIP unavailable')
@pytest.mark.parametrize('rows,stride,dense,heads', [
    (1, 128, False, 16), (1, 2051, False, 16), (3, 255, False, 16), (4, 2063, False, 16), (8, 4096, False, 16),
    (1, 128, True, 16), (1, 2051, True, 16), (1, 4096, True, 16),
    (1, 2051, False, 24), (1, 2051, True, 24), (7, 2051, False, 24), (64, 2051, False, 16), (64, 300, False, 24),
])
def test_split_sparse_attention(rows, stride, dense, heads):
    f = Fixture(rows, stride, page256=True, query_heads=heads)
    try:
        f.selected[0, :2] = [-1, 4352]
        if rows > 1:
            f.counts[-1] = 0
            f.counts[0] = 17
        positions, counts = f.upload(f.selected), f.upload(f.counts)
        if rows > 1:
            kwargs = dict(workspace=tuple(f.upload(np.full((i, rows, heads, stride), np.nan, np.float32))
                                          for i in (1, 2)))
        else:
            buf = f.upload(np.full((3, heads, stride), np.nan, np.float32))
            kwargs = dict(workspace_ptr=buf.ptr, workspace_bytes=buf.nbytes)
        spans = f.spans
        if dense:
            from dataclasses import replace
            from hipengine.core.tensor import Tensor
            f.selected[0] = np.arange(stride)
            f.counts[0] = stride - 3
            live = f.upload(f.counts.astype(np.int64))
            spans = replace(spans, live_counts=Tensor.from_handle(
                live.ptr, (1,), spans.live_counts.dtype, spans.live_counts.device))
        qsa.qwen4_exp_qsa_split_sparse_f32(
            f.dq.ptr, f.dk.ptr, f.dv.ptr, 0 if dense else positions.ptr,
            0 if dense else counts.ptr, f.output.ptr, spans,
            rows=rows, selected_stride=stride, block_size=256, query_heads=heads, kv_heads=2,
            head_dim=256, runtime=f.runtime, **kwargs)
        f.runtime.device_synchronize()
        got = f.download(True)
        for row, count in enumerate(f.counts):
            if not count:
                assert (got[row] == 23).all()
                continue
            pos = f.selected[row, :count]
            pos = pos[(pos >= 0) & (pos < 4352)]
            physical = f.tables[row, pos // 256] * 256 + pos % 256
            k, v = [bf16_to_float32(x[physical]).astype(np.float64) for x in (f.key, f.value)]
            for head in range(heads):
                scores = k[:, head // (heads // 2)] @ f.query[row, head].astype(np.float64) / 16
                weights = np.exp(scores - scores.max())
                ref = (weights / weights.sum()) @ v[:, head // (heads // 2)]
                assert np.linalg.norm(got[row, head] - ref) <= 1e-5 * np.linalg.norm(ref)
    finally:
        f.close()
