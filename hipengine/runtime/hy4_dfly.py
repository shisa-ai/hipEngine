"""Hy4.1 decoding with the checkpoint's DFly block drafter.

The drafter reads the target's own key caches. One pass over ``queries`` rows
(the last sampled token, then mask tokens) proposes that many tokens; a low-rank
correction conditions each on the one before it and a confidence head scores it.
The target then evaluates the sampled token and the proposals as one batch.

``step`` keeps the contract of :class:`Hy4DeviceSession`: one token in, the
target's logits for the next position out. Rows verified ahead of the caller are
served while the caller's tokens match them and are rolled back otherwise, so
sampling, penalties and stop rules see target logits only.

Ported from vLLM's Hy4 DFly (Apache-2.0), vllm-project/vllm@b432fda0676d.
"""
from __future__ import annotations

import numpy as np

from hipengine.core.hip import MemcpyKind
from hipengine.kernels.hip_gfx1151.hy4_glue import (
    hy4_add, hy4_argmax_sum, hy4_build_query, hy4_copy_rows, hy4_f32_gemv, hy4_gate_mul, hy4_indexer_pool,
    hy4_indexer_slots, hy4_muladd, hy4_pool_keys, hy4_rms_rows, hy4_sparse_gather, hy4_swiglu, hy4_write_keys,
)
from hipengine.runtime.hy4_attention import strided_attention
from hipengine.runtime.hy4_device import _EMBED, Hy4DeviceSession

# Cost of one more verified row, relative to a draft plus a one-row verify pass.
# The passes alone give 0.11 on Strix Halo, but the drafter's confidence runs
# about 0.1 above its real acceptance. Replaying 398 full-width drafts of the
# INT4 checkpoint is fastest at 0.3 and within 1.5% from 0.2 to 0.5.
# A constant keeps the schedule deterministic.
ROW_COST = 0.3


def verify_rows(confidence, limit: int, row_cost: float = ROW_COST) -> int:
    """Rows (sampled token plus proposals) with the most expected tokens per unit of time."""
    best, rows, expected, reach = 1., 1, 1., 1.
    for n, p in enumerate(confidence[:limit - 1], 2):
        reach *= float(p)
        expected += reach
        rate = expected / (1. + row_cost * (n - 1))
        if rate > best:
            best, rows = rate, n
    return rows


class Hy4DflySession(Hy4DeviceSession):
    def __init__(self, cfg, weights, engram, capacity, *, drafter, prompt_length=None, **options):
        self._dfly = drafter
        self._window = drafter.queries + 1
        self._ring_slack = self._window
        self._verifying = False
        self._ahead = ()      # Verified tokens after the last served one, with their logits.
        self._base = None     # (first position, rows) of the last verify pass.
        self._source = None   # Row of the last pass whose target state is the newest served one.
        self.stats = {"drafts": 0, "verified_rows": 0, "accepted": 0}
        super().__init__(cfg, weights, engram, capacity, prompt_length=prompt_length, **options)
        self._layer_of = {target: n for n, target in enumerate(drafter.target_layers)}
        bias = weights.host("dfly.confidence.bias")
        self._confidence_bias = float(bias[0])
        # The confidence head reads the correction after its per-slot scale.
        self._slot_scale = np.asarray(weights.host("dfly.lc_slot.weight"), np.float32)
        head = np.repeat(np.asarray(weights.host("dfly.confidence.weight"), np.float32), drafter.queries, axis=0)
        head[:, cfg.hidden:] *= self._slot_scale[:, None]
        self.runtime.memcpy(self._buf["d_conf_w"], head.ctypes.data, head.nbytes, MemcpyKind.HOST_TO_DEVICE)

    def _plan_buffers(self, float_counts, byte_counts):
        c, d, w = self.cfg, self._dfly, self._window
        indexed = sum(c.indexed)
        wide = max(d.ff, d.correction_ff)
        float_counts["logits"] = max(float_counts["logits"], w * c.vocab)
        for name, width in (("mlp_g", wide), ("mlp_u", wide), ("act", wide), ("gate", max(c.heads) * c.value)):
            float_counts[name] = max(float_counts[name], w * width)
        float_counts.update(
            d_values=indexed * w * c.index_key, d_gates=indexed * w * c.index_key,
            d_target=w * c.hidden, d_history=d.layers * w * (c.index_top_k // c.pool - 1),
            d_keys=(c.index_top_k + w) * self._rank, d_scores=max(c.heads) * d.queries * (self.capacity + w),
            d_h=d.queries * c.hidden, d_pair=2 * c.hidden, d_fused=c.hidden, d_prev=c.hidden,
            d_low=c.hidden + d.rank, d_logits=d.queries * c.vocab, d_delta=c.vocab, d_best=c.vocab // 32 + 64,
            d_conf=d.queries, d_conf_w=d.queries * (c.hidden + d.rank),
        )
        byte_counts["d_tokens"] = (d.queries + 1) * 4
        byte_counts["members"] = w * c.top_k * 36

    # ------------------------------------------------------- target state

    def _decodes(self, count, pos0):
        return pos0 >= self._prompt_length

    @property
    def _pool_launch(self):
        return hy4_pool_keys if self._verifying else hy4_indexer_pool

    def _indexer_rows(self, i):
        if not self._verifying:
            return super()._indexer_rows(i)
        offset = self._indexed.index(i) * self._window * self.cfg.index_key * 4
        return self._buf["d_values"] + offset, self._buf["d_gates"] + offset

    def _selected_history(self, i, count, pos0):
        n = self._layer_of.get(i)
        if n is None:
            return
        kept, stride = self.cfg.index_top_k // self.cfg.pool - 1, (pos0 + count - 1) // self.cfg.pool
        first = 0 if self._verifying else count - 1
        hy4_copy_rows(self._buf["idx_selected"] + first * stride * 4, stride,
                      self._buf["d_history"] + n * self._window * kept * 4, kept, count - first, kept,
                      runtime=self.runtime)

    def _output(self, count, pending):
        logits = self._output_rows(0, count, pending) if self._verifying else super()._output(count, pending)
        hy4_copy_rows(self._buf["y"], self.cfg.hidden, self._buf["d_target"], self.cfg.hidden,
                      count if self._verifying else 1, self.cfg.hidden, runtime=self.runtime)
        return logits

    def _settle(self):
        """Drop verified rows the caller did not take and publish the state of those it did."""
        if self._base is None:
            return
        first, rows = self._base
        self._base, self._ahead = None, ()
        taken, width = self.position - first, self.cfg.index_key * 4
        for n in range(len(self._indexed)):
            offset = n * self._window * width
            hy4_indexer_slots(self._buf["d_values"] + offset, self._buf["d_gates"] + offset,
                              self._buf["slots"] + n * 2 * self.cfg.pool * width, taken, self.cfg.index_key,
                              self.cfg.pool, first, runtime=self.runtime)

    # ------------------------------------------------------------ public

    def prefill_chunk(self, tokens, *, logits=True, check=None):
        self._settle()
        self._source = None
        result = super().prefill_chunk(tokens, logits=logits, check=check)
        self._source = 0 if logits else None
        return result

    def step(self, token, *, logits=True):
        if self.has_step(token):
            (_, row), self._ahead = self._ahead[0], self._ahead[1:]
            self.position += 1
            self._source += 1
            self.history = (*self.history, token)[-(self.cfg.engram.ngram_size - 1):]
            self.stats["accepted"] += 1
            return row if logits else None
        self._settle()
        source, self._source = self._source, None
        limit = min(self._window, self.capacity - self.position)
        if source is None or not logits or limit < 2 or self.position < self._prompt_length:
            result = super().step(token, logits=logits)
            self._source = 0 if logits else None
            return result
        if self._closed or self.failed or not 0 <= token < self.cfg.vocab:
            return super().step(token, logits=logits)  # Raises the reason.
        self.failed = True
        proposed, confidence = self._draft(token, source, limit - 1)
        rows = verify_rows(confidence, limit)
        tokens = (token, *proposed[:rows - 1])
        first, history = self.position, self.history
        self._verifying = True
        try:
            scores = self._forward(tokens, logits=True)
        finally:
            self._verifying = False
        self.position = first + 1
        self.history = (*history, token)[-(self.cfg.engram.ngram_size - 1):]
        self._base, self._source = (first, rows), 0
        self._ahead = tuple(zip(tokens[1:], scores[1:], strict=True))
        self.stats["drafts"] += 1
        self.stats["verified_rows"] += rows
        self.failed = False
        return scores[0]

    def has_step(self, token):
        """Whether ``step`` has checked this token already, so that it needs no pass."""
        return bool(self._ahead) and self._ahead[0][0] == token and not self.failed and not self._closed

    def begin_shared(self, token):
        super().begin_shared(token)
        self._settle()
        self._source = None

    def adopt_hidden(self, row):
        hy4_copy_rows(row, self.cfg.hidden, self._buf["d_target"], self.cfg.hidden, 1, self.cfg.hidden, runtime=self.runtime)
        self._source = 0

    # ------------------------------------------------------------- draft

    def _d(self, suffix):
        return self._const.ptr[f"dfly.{suffix}.weight"]

    def _embed(self, tokens, out, count):
        _EMBED[self.w.embedding_codec](self._const.embedding, tokens, out, count, 1, self.cfg.hidden,
                                       runtime=self.runtime)

    def _norm(self, src, weight, dst, rows, width=None):
        width = width or self.cfg.hidden
        hy4_rms_rows(src, width, self._d(weight), dst, width, rows, width, self._dfly.eps, runtime=self.runtime)

    def _draft(self, token, source, rows):
        """``rows`` tokens proposed after ``token`` and the probability that each is accepted."""
        c, d, buf, rt = self.cfg, self._dfly, self._buf, self.runtime
        hidden = c.hidden
        self._stage(np.array([token] + [d.mask_token] * (rows - 1) + [0], np.int32), buf["d_tokens"])
        h, pair = buf["d_h"], buf["d_pair"]
        self._embed(buf["d_tokens"], h, rows)
        self._norm(h, "fuse_embed_norm", pair, 1)
        self._norm(buf["d_target"] + source * hidden * 4, "fuse_hidden_norm", pair + hidden * 4, 1)
        self._dense("dfly.fuse.weight", pair, buf["d_fused"], 1)
        for s in range(min(3, rows)):
            hy4_muladd(h + s * hidden * 4, self._d(f"fuse_gate{s}"), buf["d_fused"], hidden, runtime=rt)
        for i in range(d.layers):
            self._draft_attention(i, source, rows)
            p = f"dfly.{i}."
            self._norm(h, f"{i}.ffn_norm", buf["y"], rows)
            self._dense_group((p + "ffn_gate.weight", p + "ffn_up.weight"), buf["y"], (buf["mlp_g"], buf["mlp_u"]), rows)
            hy4_swiglu(buf["mlp_g"], buf["mlp_u"], buf["act"], rows * d.ff, 0., runtime=rt)
            self._dense(p + "ffn_down.weight", buf["act"], buf["ffn_out"], rows)
            hy4_add(h, buf["ffn_out"], h, rows * hidden, runtime=rt)
        self._norm(h, "output_norm", h, rows)
        self._dense("dfly.output.weight", h, buf["d_logits"], rows)
        low = buf["d_low"] + hidden * 4
        for s in range(rows):
            row, out = h + s * hidden * 4, buf["d_tokens"] + s * 4
            self._embed(out, buf["d_prev"], 1)
            self._norm(row, "lc_hidden_norm", pair, 1)
            self._norm(buf["d_prev"], "lc_embed_norm", pair + hidden * 4, 1)
            self._dense_group(("dfly.lc_gate.weight", "dfly.lc_up.weight"), pair, (buf["mlp_g"], buf["mlp_u"]), 1)
            hy4_swiglu(buf["mlp_g"], buf["mlp_u"], buf["act"], d.correction_ff, 0., runtime=rt)
            self._dense("dfly.lc_down.weight", buf["act"], low, 1)
            self._dense("dfly.lc_out.weight", low, buf["d_delta"], 1)
            hy4_argmax_sum(buf["d_logits"] + s * c.vocab * 4, buf["d_delta"], float(self._slot_scale[s]),
                           buf["d_best"], out + 4, c.vocab, runtime=rt)
            hy4_copy_rows(row, hidden, buf["d_low"], hidden, 1, hidden, runtime=rt)
            hy4_f32_gemv(buf["d_low"], buf["d_conf_w"] + s * (hidden + d.rank) * 4, buf["d_conf"] + s * 4, 1,
                         hidden + d.rank, 1, runtime=rt)
        self._synchronize()
        tokens, confidence = np.empty(rows + 1, np.int32), np.empty(rows, np.float32)
        for name, array in (("d_tokens", tokens), ("d_conf", confidence)):
            rt.memcpy(array.ctypes.data, buf[name], array.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return tokens[1:].tolist(), 1. / (1. + np.exp(np.clip(-(confidence + self._confidence_bias), -60., 60.)))

    def _draft_attention(self, i, source, rows):
        """h += attention over the target layer's selected keys and the causal query block."""
        c, d, w, buf, rt = self.cfg, self._dfly, self.w, self._buf, self.runtime
        target, p = d.target_layers[i], f"dfly.{i}."
        heads, nope, pos0 = c.heads[target], c.qk - c.rope, self.position
        cos, sin = buf["cos_dense"], buf["sin_dense"]
        self._norm(buf["d_h"], f"{i}.attn_norm", buf["y"], rows)
        self._dense_group((p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight", p + "attn_gate.weight"), buf["y"],
                          (buf["q_a"], buf["kv"], buf["gate"]), rows)
        self._norm(buf["q_a"], f"{i}.attn_q_a_norm", buf["q_a"], rows, c.q_rank)
        self._dense(p + "attn_q_b.weight", buf["q_a"], buf["q"], rows)
        hy4_copy_rows(buf["q"], c.qk, buf["q_nope_in"], nope, rows * heads, nope, runtime=rt)
        self._heads(p + "attn_k_b.weight", buf["q_nope_in"], buf["q_nope"], rows, heads, nope, c.kv_rank)
        hy4_rms_rows(buf["kv"], self._rank, self._d(f"{i}.attn_kv_a_norm"), buf["kv"], self._rank, rows, c.kv_rank,
                     d.eps, runtime=rt)
        hy4_build_query(buf["q_nope"], buf["q"], cos, sin, buf["query"], rows, heads, c.qk, c.rope, c.kv_rank, pos0,
                        runtime=rt)
        # Keys the newest target row attended, then this block's own.
        last, kept = pos0 - 1, c.index_top_k // c.pool - 1
        if last >= c.index_top_k:
            keys, seen = buf["d_keys"], kept * c.pool + last % c.pool + 1
            hy4_sparse_gather(self._keys[target], buf["d_history"] + (i * self._window + source) * kept * 4, keys, last,
                              runtime=rt)
        else:
            # These rows lie past the cursor; the verify pass writes them again.
            keys, seen = self._keys[target], pos0
        hy4_write_keys(buf["kv"], self._rank, buf["kv"] + c.kv_rank * 4, self._rank,
                       keys + (seen - pos0) * self._rank * 4, self._rank, 0, c.kv_rank, c.rope, pos0, cos, sin, rows,
                       runtime=rt)
        strided_attention(self._blas, buf["query"], keys, buf["d_scores"], buf["v"], self._d(f"{i}.attn_sinks"), rows,
                          heads, self._rank, c.kv_rank, seen + rows, seen, 0, 0, float(np.float32(1 / np.sqrt(c.qk))),
                          runtime=rt, value_product=w._value_product, score_product=getattr(w, "_half_scores", None),
                          score_scratch=buf.get("score_scratch"))
        self._heads(p + "attn_v_b.weight", buf["v"], buf["vout"], rows, heads, c.kv_rank, c.value)
        hy4_gate_mul(buf["vout"], buf["gate"], buf["vout"], rows * heads * c.value, runtime=rt)
        self._dense(p + "attn_output.weight", buf["vout"], buf["attn_out"], rows)
        self._norm(buf["attn_out"], f"{i}.post_attention_norm", buf["attn_out"], rows)
        hy4_add(buf["d_h"], buf["attn_out"], buf["d_h"], rows * c.hidden, runtime=rt)
