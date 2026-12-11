"""Screen GPU value multiplication with the original Hy4 host scores and softmax."""
from unittest.mock import patch

import numpy as np

from hipengine.core.runtime import MemcpyKind
import rocblas_mla_screen as capture


def candidate(blas, rt, ptrs, query, keys, lengths, rank, sinks, scale):
    _, keys_ptr, p_ptr, out_ptr = ptrs
    tokens, heads, hidden = query.shape
    key_count = len(keys)
    p = np.zeros((tokens, heads, key_count), dtype=np.float32)
    denom = np.empty((tokens, heads), dtype=np.float32)
    out = np.empty((tokens, heads, rank), dtype=np.float32)
    for j, n in enumerate(lengths):
        # Match the individual NumPy operations and shapes in mla_attend.
        scores = (query[j] @ keys[:n].T) * scale
        maximum = np.maximum(scores.max(axis=1), sinks)
        active = np.exp(scores - maximum[:, None])
        denom[j] = active.sum(axis=1) + np.exp(sinks - maximum)
        p[j, :, :n] = active

    rt.memcpy(keys_ptr, keys.ctypes.data, keys.nbytes, MemcpyKind.HOST_TO_DEVICE)
    rt.memcpy(p_ptr, p.ctypes.data, p.nbytes, MemcpyKind.HOST_TO_DEVICE)
    # Interpret the contiguous prefix as column-major (hidden, key_count).
    # Use the first rank rows with the original leading dimension. Future
    # values have zero weight; no future scores are computed on the host.
    blas.sgemm_strided_batched(keys_ptr, p_ptr, out_ptr,
                              m=rank, n=heads, k=key_count, lda=hidden, ldb=key_count, ldc=rank,
                              stride_a=0, stride_b=heads * key_count, stride_c=heads * rank,
                              batch=tokens, trans_a=False, trans_b=False)
    rt.memcpy(out.ctypes.data, out_ptr, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
    return out / denom[:, :, None]


_measure = capture.measure


def measure(blas, rt, query, keys, lengths, rank, sinks, scale):
    # Same scratch geometry as the score+value screen; this arm doesn't use
    # the query buffer or transfer scores back to the host.
    result, stats = _measure(blas, rt, query, keys, lengths, rank, sinks, scale)
    stats['h2d_bytes'] = keys.nbytes + 4 * query.shape[0] * query.shape[1] * len(keys)
    stats['d2h_bytes'] = result.nbytes
    return result, stats


if __name__ == '__main__':
    with patch.object(capture, 'candidate', candidate), patch.object(capture, 'measure', measure):
        capture.main()
