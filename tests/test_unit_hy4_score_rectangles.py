"""Check which score rows Hy4 asks rocBLAS to write, without loading HIP."""

import pytest

from hipengine.runtime import hy4_attention


@pytest.mark.parametrize(("tokens", "pos0", "seq", "ring", "rectangles"), [
    (127, 0, 127, 0, [(0, 127, 127)]),
    (128, 0, 128, 128, [(0, 64, 64), (64, 64, 128)]),  # exactly fills the ring
    (129, 0, 129, 0, [(0, 64, 64), (64, 64, 128), (128, 1, 129)]),
    (193, 53, 246, 512, [(0, 64, 128), (64, 64, 192), (128, 64, 246), (192, 1, 246)]),
    (128, 128, 256, 512, [(0, 64, 192), (64, 64, 256)]),
    (128, 129, 257, 0, [(0, 128, 257)]),  # the prefix is longer than the incoming chunk
    (193, 64, 256, 256, [(0, 193, 256)]),  # one overwritten ring slot
    (193, 350, 256, 256, [(0, 193, 256)]),
])
def test_prefill_scores_preserve_head_strides(monkeypatch, tokens, pos0, seq, ring, rectangles):
    query, keys, scores, values, sinks = 10000, 20000, 30000, 40000, 50000
    heads, dim, rank = 4, 96, 64
    calls = []

    class Blas:
        def sgemm_strided_batched(self, a, b, c, **kw):
            calls.append((a, b, c, kw))

    def softmax(*args, **kw):
        assert args == (scores, sinks, tokens, heads, seq, pos0, ring, ring, 0.125)
        calls.append('softmax')

    monkeypatch.setattr(hy4_attention, 'hy4_sink_softmax_rows', softmax)
    hy4_attention.strided_attention(Blas(), query, keys, scores, values, sinks, tokens, heads, dim, rank,
                                    seq, pos0, ring, ring, 0.125)
    expected = [(keys, query + start * heads * dim * 4, scores + start * seq * 4,
                 dict(m=extent, n=count, k=dim, lda=dim, ldb=heads * dim, ldc=seq,
                      stride_a=0, stride_b=dim, stride_c=tokens * seq, batch=heads, trans_a=True, trans_b=False))
                for start, count, extent in rectangles]
    assert calls == [*expected, 'softmax',
                     (keys, scores, values, dict(m=rank, n=tokens, k=seq, lda=dim, ldb=seq, ldc=heads * rank,
                                                stride_a=0, stride_b=tokens * seq, stride_c=rank,
                                                batch=heads, trans_a=False, trans_b=False))]
