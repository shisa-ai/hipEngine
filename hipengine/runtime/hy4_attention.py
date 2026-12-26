"""GPU-resident MLA attention core for Hy4 on gfx1151.

Scores and probabilities stay on the device between two rocBLAS strided
batched GEMMs with a masked sink-softmax kernel in between. The key cache
is mirrored once per session on the device; each call uploads only the key
rows written since the previous call. Only the query, freshly written key
rows, and the per-head value output cross the bus per chunk. This replaces
the per-token NumPy ``mla_attend`` loop, which moved the full
[heads, positions, kv_rank] score matrix through the host for every token.
"""
from __future__ import annotations

from collections import OrderedDict

import threading

import numpy as np

from hipengine.core.hip import MemcpyKind, get_hip_runtime
from hipengine.core.rocblas import get_rocblas
from hipengine.kernels.hip_gfx1151.attention.hy4_sink_softmax import hy4_sink_softmax
from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_sink_softmax_rows, hy4_sparse_mask


# Pinned staging buffers are shared process-wide and never unregistered:
# numpy reuses freed addresses, and re-registering a mapped range fails with
# HIP error 712, so superseded buffers stay referenced forever instead.
_PIN_LOCK = threading.Lock()
_PINNED: dict[str, np.ndarray] = {}
_PINNED_GRAVEYARD: list[np.ndarray] = []


def _pinned_stage(runtime, name: str, nbytes: int):
    with _PIN_LOCK:
        buf = _PINNED.get(name)
        if buf is None or buf.nbytes < nbytes:
            buf = np.empty(nbytes, dtype=np.uint8)
            runtime.host_register(buf.__array_interface__["data"][0], buf.nbytes)
            old = _PINNED.get(name)
            if old is not None:
                _PINNED_GRAVEYARD.append(old)
            _PINNED[name] = buf
        return buf[:nbytes], buf.__array_interface__["data"][0], nbytes


_SCORE_QUERY_ROWS = 64


def _score_rectangles(tokens, seq, pos0, ring_rows):
    """Yield (first query, query count, key prefix) for the score product."""
    end = pos0 + tokens
    # Too few queries or too much prior context: the work saved is small.
    # After a ring wraps, its physical rows are no longer a chronological prefix.
    if tokens < 2 * _SCORE_QUERY_ROWS or pos0 > tokens or seq != end or (ring_rows and end > ring_rows):
        yield 0, tokens, seq
        return
    for start in range(0, tokens, _SCORE_QUERY_ROWS):
        stop = min(start + _SCORE_QUERY_ROWS, tokens)
        # Round up for rocBLAS. The row mask still decides which keys are visible.
        prefix = min(seq, (pos0 + stop + 31) // 32 * 32)
        yield start, stop - start, prefix


def strided_attention(blas, query, keys, scores, values, sinks, tokens, heads, head_dim, kv_rank,
                      seq, pos0, window, ring_rows, scale, *, runtime=None, library=None, value_product=None,
                      score_product=None, score_scratch=None, active=None, active_stride=None):
    """Score, normalize and aggregate one chunk with every operand on the device.

    query is token-major [tokens, heads, head_dim]; the rocBLAS leading
    dimensions address each head's slice in place, so nothing is transposed.
    keys is [rows, head_dim] in cache order and the first `seq` rows take part
    (all ring rows once `ring_rows` has wrapped). values comes back token-major
    [tokens, heads, kv_rank]. scores needs heads * tokens * seq floats.
    """
    # Short histories still benefit from sharing the same packed keys across queries.
    if (active is not None and pos0 >= 6144 and not window and not ring_rows
            and (heads, head_dim, kv_rank) == (32, 576, 512)):
        from hipengine.kernels.hip_gfx1151.attention.hy4_value import half_values, sparse_products, wmma_scores

        if score_product is wmma_scores and value_product is half_values and tokens > 1:
            stride = (seq - 1) // 4 if active_stride is None else active_stride
            sparse_products(query, keys, scores, active, tokens, pos0, stride, runtime=runtime)
            # Every compact row already masks its own incomplete final group.
            hy4_sink_softmax_rows(scores, sinks, tokens, heads, 2048, pos0, 0, 0, scale,
                                  runtime=runtime, library=library)
            sparse_products(scores, keys, values, active, tokens, pos0, stride, value=True, runtime=runtime)
            return
    if tokens == 1:
        blas.sgemv_strided_batched(
            keys, query, scores,
            m=head_dim, n=seq, lda=head_dim, stride_a=0, stride_x=head_dim, stride_y=seq,
            trans_a=True, batch=heads,
        )
    else:
        # Tile only the output rectangle, not the dot-product reduction. Keep
        # the full score strides: the softmax overwrites skipped future keys.
        if score_product is None:
            from hipengine.kernels.hip_gfx1151.attention.hy4_value import full_scores
            score_product = full_scores
        score_product(blas, query, keys, scores, tokens, heads, head_dim, seq,
                      _score_rectangles(tokens, seq, pos0, ring_rows), score_scratch, runtime,
                      view=(pos0, window, ring_rows))
    if active is not None:
        hy4_sparse_mask(scores, active, pos0, tokens, heads, stride=active_stride, runtime=runtime)
    hy4_sink_softmax_rows(scores, sinks, tokens, heads, seq, pos0, window, ring_rows, scale,
                          runtime=runtime, library=library)
    if tokens == 1:
        blas.sgemv_strided_batched(
            keys, scores, values,
            m=kv_rank, n=seq, lda=head_dim, stride_a=0, stride_x=seq, stride_y=kv_rank,
            trans_a=False, batch=heads,
        )
    else:
        if value_product is not None and value_product(blas, keys, scores, values, tokens, heads, head_dim,
                                                       kv_rank, seq, scratch=score_scratch,
                                                       view=(pos0, window, ring_rows)):
            return
        # C[h] = K[:, :kv_rank]^T P[h]: ldc strides tokens, so values lands token-major.
        blas.sgemm_strided_batched(
            keys, scores, values,
            m=kv_rank, n=tokens, k=seq,
            lda=head_dim, ldb=seq, ldc=heads * kv_rank,
            stride_a=0, stride_b=tokens * seq, stride_c=kv_rank,
            batch=heads, trans_a=False, trans_b=False,
        )


class Hy4Attention:
    def __init__(self):
        self.runtime = get_hip_runtime()
        self.blas = get_rocblas()
        self._buffers: dict[str, list] = {}
        self._attend_lock = threading.Lock()
        self._kv: OrderedDict[tuple[int, int], dict] = OrderedDict()
        self._kv_limit = 96  # two 46-layer sessions; evict least-recently-used

    def _buffer(self, name: str, nbytes: int) -> int:
        entry = self._buffers.get(name)
        if entry is not None and entry[1] >= nbytes:
            return entry[0]
        if entry is not None:
            self.runtime.free(entry[0])
        ptr = self.runtime.malloc(nbytes)
        self._buffers[name] = [ptr, nbytes]
        return ptr

    def _upload(self, name: str, array: np.ndarray) -> int:
        contiguous = np.ascontiguousarray(array)
        ptr = self._buffer(name, contiguous.nbytes)
        stage, stage_ptr, _ = _pinned_stage(self.runtime, name, contiguous.nbytes)
        stage[:] = contiguous.view(np.uint8).ravel()
        self.runtime.memcpy_async(ptr, stage_ptr, contiguous.nbytes,
                                  MemcpyKind.HOST_TO_DEVICE, 0)
        return ptr

    def _key_buffer(self, cache_key, rows: int, head_dim: int):
        """Return (device ptr, next absolute position not yet uploaded)."""
        entry = self._kv.get(cache_key)
        if entry is not None:
            self._kv.move_to_end(cache_key)
        nbytes = rows * head_dim * 4
        if entry is not None and (entry["ptr"] == 0 or entry["rows"] * entry["head_dim"] * 4 != nbytes):
            self.runtime.free(entry["ptr"])
            entry = None
        if entry is None:
            while len(self._kv) >= self._kv_limit:
                _, evicted = self._kv.popitem(last=False)
                self.runtime.free(evicted["ptr"])
            entry = {"ptr": self.runtime.malloc(nbytes), "rows": rows, "head_dim": head_dim, "next": 0}
            self._kv[cache_key] = entry
        return entry

    def _sync_keys(self, cache, keys, positions, sliding_window):
        pos_last = int(positions[-1])
        rows = keys.shape[0]
        head_dim = keys.shape[1]
        if int(positions[0]) == 0:
            # A generation always starts at position 0; a nonzero watermark is
            # leftover from a dead session that reused this cache key.
            cache["next"] = 0
        elif int(positions[0]) < cache["next"] - len(positions):
            # Non-monotonic jump: re-upload from the current chunk onwards.
            cache["next"] = int(positions[0])
        start = max(int(positions[0]), cache["next"])
        if start > pos_last:
            return cache["ptr"]
        if sliding_window and pos_last >= rows:
            # Ring: positions start..pos_last map to rows pos % rows; upload the
            # affected contiguous row segments.
            pos = start
            while pos <= pos_last:
                row = pos % rows
                run = min(pos_last - pos + 1, rows - row)
                self.runtime.memcpy(cache["ptr"] + row * head_dim * 4,
                                    keys[row:row + run].__array_interface__["data"][0],
                                    run * head_dim * 4, MemcpyKind.HOST_TO_DEVICE)
                pos += run
        else:
            self.runtime.memcpy(cache["ptr"] + start * head_dim * 4,
                                keys[start:pos_last + 1].__array_interface__["data"][0],
                                (pos_last - start + 1) * head_dim * 4, MemcpyKind.HOST_TO_DEVICE)
        cache["next"] = pos_last + 1
        return cache["ptr"]

    def attend(self, query, keys, sinks, positions, *, sliding_window, kv_rank, scale,
               cache_key=None):
        with self._attend_lock:
            return self._attend(query, keys, sinks, positions,
                                sliding_window=sliding_window, kv_rank=kv_rank,
                                scale=scale, cache_key=cache_key)

    def _attend(self, query, keys, sinks, positions, *, sliding_window, kv_rank, scale,
                cache_key=None):
        """Attention for one chunk.

        query: float32 [tokens, heads, head_dim].
        keys:  the session's key cache rows [rows, head_dim]; the ring/chronological
               layout on the host is mirrored on the device.
        positions: absolute positions of the tokens.
        cache_key: hashable per (session, layer) key enabling the persistent
               device KV mirror; without it keys are uploaded per call.
        Returns float32 [tokens, heads, kv_rank].
        """
        query = np.ascontiguousarray(query, dtype=np.float32)
        tokens, heads, head_dim = query.shape
        pos0 = int(positions[0])
        pos_last = int(positions[-1])
        rows = keys.shape[0]
        if sliding_window:
            seq = min(pos_last + 1, rows)
            if seq < rows:
                abspos = np.arange(seq, dtype=np.int32)
            else:
                slots = np.arange(rows, dtype=np.int64)
                abspos = (pos_last - (pos_last - slots) % rows).astype(np.int32)
            window = int(sliding_window)
        else:
            seq = pos_last + 1
            abspos = np.arange(seq, dtype=np.int32)
            window = 0

        q_ptr = self._upload("q", query.transpose(1, 0, 2))
        if cache_key is not None:
            cache = self._key_buffer(cache_key, rows, head_dim)
            k_ptr = self._sync_keys(cache, keys, positions, sliding_window)
        else:
            key_view = keys[:seq] if not sliding_window or seq < rows else keys
            k_ptr = self._upload("k", np.ascontiguousarray(key_view))
        scores_ptr = self._buffer("scores", heads * tokens * seq * 4)
        v_ptr = self._buffer("v", heads * tokens * kv_rank * 4)
        abspos_ptr = self._upload("abspos", abspos)
        sinks_ptr = self._upload("sinks", np.ascontiguousarray(sinks, dtype=np.float32))

        if tokens == 1:
            self.blas.sgemv_strided_batched(
                k_ptr, q_ptr, scores_ptr,
                m=head_dim, n=seq, lda=head_dim,
                stride_a=0, stride_x=head_dim, stride_y=seq,
                trans_a=True, batch=heads,
            )
        else:
            self.blas.sgemm_strided_batched(
                k_ptr, q_ptr, scores_ptr,
                m=seq, n=tokens, k=head_dim,
                lda=head_dim, ldb=head_dim, ldc=seq,
                stride_a=0, stride_b=tokens * head_dim, stride_c=tokens * seq,
                batch=heads, trans_a=True, trans_b=False,
            )
        hy4_sink_softmax(scores_ptr, abspos_ptr, sinks_ptr,
                         tokens, heads, seq, pos0, window, float(scale))
        if tokens == 1:
            self.blas.sgemv_strided_batched(
                k_ptr, scores_ptr, v_ptr,
                m=kv_rank, n=seq, lda=head_dim,
                stride_a=0, stride_x=seq, stride_y=kv_rank,
                trans_a=False, batch=heads,
            )
        else:
            self.blas.sgemm_strided_batched(
                k_ptr, scores_ptr, v_ptr,
                m=kv_rank, n=tokens, k=seq,
                lda=head_dim, ldb=seq, ldc=kv_rank,
                stride_a=0, stride_b=tokens * seq, stride_c=tokens * kv_rank,
                batch=heads, trans_a=False, trans_b=False,
            )

        out_bytes = heads * tokens * kv_rank * 4
        stage, stage_ptr, _ = _pinned_stage(self.runtime, "out", out_bytes)
        self.runtime.memcpy_async(stage_ptr, v_ptr, out_bytes,
                                  MemcpyKind.DEVICE_TO_HOST, 0)
        self.runtime.stream_synchronize(0)
        out = np.frombuffer(stage, dtype=np.float32, count=heads * tokens * kv_rank)
        out = out.reshape(heads, tokens, kv_rank).transpose(1, 0, 2).copy()
        return out
