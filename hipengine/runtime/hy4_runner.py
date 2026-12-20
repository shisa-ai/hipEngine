"""One request's Hy4 Flash autoregressive execution state."""
from __future__ import annotations

import numpy as np

from hipengine.kernels.cpu_reference.hy4 import (
    engram_delta, mla_attend, pool_key, rms, rope, select_experts, selected_positions, sigmoid,
)
from hipengine.loading.hy4_engram import engram_prefetch_tasks
from hipengine.loading.row_prefetch import ChunkRowPrefetcher
import sys

_GPU_ATTENTION = None


def _gpu_attention():
    """Lazily build the GPU attention path; fall back to NumPy when unavailable."""
    global _GPU_ATTENTION
    if _GPU_ATTENTION is None:
        try:
            from hipengine.runtime.hy4_attention import Hy4Attention
            _GPU_ATTENTION = Hy4Attention()
        except Exception as error:  # no GPU/ROCm on this host; NumPy path stays available
            print(f"hy4: GPU attention unavailable, using NumPy fallback ({error})", file=sys.stderr)
            _GPU_ATTENTION = False
    return _GPU_ATTENTION or None


def _select_experts_chunk_scalar(logits, bias, k, scale):
    return tuple(map(np.stack, zip(*(select_experts(row, bias, k, scale) for row in logits))))


def _select_experts_chunk(logits, bias, k, scale):
    """Select top routes without sorting every expert in the usual FP32 case."""
    bias_supported = (type(bias) is int and bias == 0) or (
        isinstance(bias, np.ndarray) and bias.dtype == np.float32 and bias.shape == logits.shape[1:]
    )
    if logits.dtype != np.float32 or len(logits) <= 1 or not 0 < k < logits.shape[1] or not bias_supported:
        return _select_experts_chunk_scalar(logits, bias, k, scale)

    prob = sigmoid(logits)
    scores = -(prob + bias)
    # Include one extra route so ties across the cutoff can use the full sort.
    indices = np.argpartition(scores, k, axis=1)[:, :k + 1].copy()
    indices.sort(axis=1)
    chosen = np.take_along_axis(scores, indices, axis=1)
    order = np.argsort(chosen, axis=1, kind="stable")
    ids = np.take_along_axis(indices, order[:, :k], axis=1)
    boundary = np.take_along_axis(chosen, order[:, k - 1:k + 1], axis=1)
    tied = ~(boundary[:, 0] < boundary[:, 1])
    if tied.any():
        ids[tied] = np.argsort(scores[tied], axis=1, kind="stable")[:, :k]
    weights = np.take_along_axis(prob, ids, axis=1)
    # Match the scalar Python-float divide before narrowing and multiplying.
    sums = weights.sum(axis=1).astype(np.float64)
    factors = (scale / np.maximum(sums, 6.103515625e-5)).astype(weights.dtype)
    return ids, weights * factors[:, None]


class Hy4Session:
    def __init__(self, cfg, weights, engram, capacity: int, *, prompt_length: int | None = None):
        if not 0 < capacity <= cfg.context:
            raise ValueError(f"Hy4 context must be between 1 and {cfg.context}")
        if prompt_length is not None and not 0 < prompt_length <= capacity:
            raise ValueError("Hy4 prompt length must fit the session capacity")
        self._prompt_length = capacity if prompt_length is None else prompt_length
        self.cfg, self.weights, self.engram = cfg, weights, engram
        self.capacity = capacity
        self.position = 0
        self.history = ()
        self.keys = [np.empty((min(cfg.window, capacity) if sw else capacity,
                               cfg.kv_rank + cfg.rope), dtype=np.float32) for sw in cfg.sliding]
        self.pools = {
            i: (np.empty((capacity // cfg.pool, cfg.index_key), dtype=np.float32),
                np.empty((cfg.pool, cfg.index_key), dtype=np.float32),
                np.empty((cfg.pool, cfg.index_key), dtype=np.float32))
            for i, indexed in enumerate(cfg.indexed) if indexed
        }
        self._activation_scratch = None
        self.failed = False

    def step(self, token: int, *, logits: bool = True) -> np.ndarray | None:
        if self.failed:
            raise RuntimeError("Hy4 session cannot be reused after an incomplete step")
        if not 0 <= token < self.cfg.vocab:
            raise ValueError(f"Hy4 token {token} is outside the vocabulary")
        if self.position >= self.capacity:
            raise ValueError(f"Hy4 context capacity of {self.capacity} tokens exhausted")
        self.failed = True
        c = self.cfg
        x = np.repeat(self.weights.embedding(token)[None, :], c.hc, axis=0)
        for i in range(c.layers):
            if i in c.engram.layers:
                x = self._engram(i, x, token)
            y, post = self._mix(i, "attn", x)
            x = x + self._attention(i, y)[None, :] * post[:, None]
            y, post = self._mix(i, "ffn", x)
            x = x + self._feedforward(i, y)[None, :] * post[:, None]
        result = self._logits(x) if logits else None
        self.history = (*self.history, token)[-(c.engram.ngram_size - 1):]
        self.position += 1
        self.failed = False
        return result

    def prefill_chunk(self, tokens, *, logits=True, check=None):
        """Evaluate prompt rows layer-first, committing the cursor only on success."""
        tokens = tuple(tokens)
        if self.failed:
            raise RuntimeError("Hy4 session cannot be reused after an incomplete step")
        if not tokens or self.position + len(tokens) > self.capacity:
            raise ValueError("Hy4 prefill chunk must be nonempty and fit the remaining context")
        if any(not 0 <= t < self.cfg.vocab for t in tokens):
            raise ValueError("Hy4 prefill chunk contains a token outside the vocabulary")
        if len(tokens) == 1:
            if check is not None:
                check()
            return self.step(tokens[0], logits=logits)
        self.failed = True
        c, w = self.cfg, self.weights
        prefetch = None
        if len(tokens) > 1 and c.engram.layers:
            tasks = engram_prefetch_tasks(
                c.engram, self.engram, c.engram.layers, tokens, history=self.history
            )
            prefetch = ChunkRowPrefetcher(tasks, name="hy4-engram-prefetch").start()
        try:
            x = np.repeat(np.stack([w.embedding(t) for t in tokens])[:, None, :], c.hc, axis=1)
            for i in range(c.layers):
                if check is not None:
                    check()
                if i in c.engram.layers:
                    if prefetch is not None:
                        valid, selected = prefetch.take(i)
                    else:
                        ids, valid = c.engram.hash_rows(i, tokens, history=self.history)
                        selected = self.engram.read_rows(ids, valid)[valid]
                    if valid.any():
                        p = f"blk.{i}.engram_"
                        eps = float(np.finfo(np.float32).eps)
                        rows = rms(selected, eps, w.host(p + "lookup_norm.weight"))
                        kv = w.linear(p + "kv.weight", rows.reshape(len(rows), -1)).reshape(-1, c.hc + 1, c.hidden)
                        kv += w.host(p + "kv_b.weight")
                        x[valid] += engram_delta(x[valid], kv, w.host(p + "gate.weight"),
                                                 w.host(p + "pre_gamma.weight"), w.host(p + "hc_scale.weight"))
                y, post = self._mix(i, "attn", x)
                x = x + self._attention_chunk(i, y)[:, None, :] * post[..., None]
                y, post = self._mix(i, "ffn", x)
                x = x + self._feedforward(i, y)[:, None, :] * post[..., None]
            if check is not None:
                check()
            result = self._logits(x[-1]) if logits else None
            self.history = (*self.history, *tokens)[-(c.engram.ngram_size - 1):]
            self.position += len(tokens)
            self.failed = False
            return result
        finally:
            if prefetch is not None:
                prefetch.close()

    def _logits(self, x):
        c, w = self.cfg, self.weights
        pre = w.linear("output_hc_fn.weight", rms(x.reshape(-1), c.eps))
        pre = sigmoid(pre * w.host("output_hc_scale.weight") + w.host("output_hc_base.weight")) + c.hc_eps
        y = rms(np.sum(x * pre[:, None], axis=0), c.eps, w.host("output_norm.weight"))
        return w.linear("output.weight", y)

    def _engram(self, i, x, token):
        cfg, w = self.cfg, self.weights
        ids, valid = cfg.engram.hash_rows(i, (token,), history=self.history)
        if not valid[0]:
            return x
        rows = self.engram.read_rows(ids, valid)[0]
        eps = float(np.finfo(np.float32).eps)
        p = f"blk.{i}.engram_"
        r = rms(rows, eps, w.host(p + "lookup_norm.weight"))
        kv = w.linear(p + "kv.weight", r.reshape(-1)).reshape(cfg.hc + 1, cfg.hidden)
        kv = kv + w.host(p + "kv_b.weight")
        return x + engram_delta(x, kv, w.host(p + "gate.weight"),
                                w.host(p + "pre_gamma.weight"), w.host(p + "hc_scale.weight"))

    def _mix(self, i, site, x):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        name = p + f"hc_{site}_"
        flat = x.reshape(*x.shape[:-2], c.hc * c.hidden)
        mixes = w.linear(name + "fn.weight", rms(flat, c.eps)).reshape(*x.shape[:-2], 2, c.hc)
        gates = sigmoid(mixes * w.host(name + "scale.weight")[:, None] + w.host(name + "base.weight").reshape(2, c.hc))
        pre = gates[..., 0, :] + c.hc_eps
        post = gates[..., 1, :] * c.hc_magnitude + c.hc_eps
        return rms(np.sum(x * pre[..., None], axis=-2), c.eps, w.host(p + site + "_norm.weight")), post

    def _attention(self, i, x):
        c, w, pos = self.cfg, self.weights, self.position
        p = f"blk.{i}."
        n_heads = c.heads[i]
        base = c.swa_rope_base if c.sliding[i] else c.rope_base
        qr, kv, gate = w.dense_group((p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight",
                                      p + "attn_gate.weight"), x)
        qr = rms(qr, c.eps, w.host(p + "attn_q_a_norm.weight"))
        q = w.linear(p + "attn_q_b.weight", qr).reshape(n_heads, c.qk)
        q_nope = w.project_heads(p + "attn_k_b.weight", q[None, :, :-c.rope])[0]
        query = np.concatenate((q_nope, rope(q[:, -c.rope:], pos, base)), axis=1)
        latent = rms(kv[:c.kv_rank], c.eps, w.host(p + "attn_kv_a_norm.weight"))
        keys = self.keys[i]
        row = keys[pos % len(keys)]
        row[:c.kv_rank] = latent
        row[c.kv_rank:] = rope(kv[c.kv_rank:], pos, base)
        sinks = w.host(p + "attn_sinks.weight")
        if i in self.pools:
            # Pools must advance even when the selection is not used.
            active_idx = self._update_indexer(i, x, qr, pos, base)
        else:
            active_idx = slice(0, pos + 1)
        # Single-token attention stays on the host: measured ~10% faster decode
        # (6.72 vs 6.10 tok/s at 512+33 tokens) because the per-call device sync
        # costs more than the host kernel saves. The GPU path serves chunked prefill.
        active = keys[active_idx]
        v = mla_attend(query, active, active[:, :c.kv_rank], sinks,
                       np.float32(1 / np.sqrt(c.qk)))
        v = w.project_heads(p + "attn_v_b.weight", v[None]).reshape(-1)
        out = w.linear(p + "attn_output.weight", v * sigmoid(gate))
        return rms(out, c.eps, w.host(p + "post_attention_norm.weight"))

    def _attention_chunk(self, i, x):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        heads = c.heads[i]
        base = c.swa_rope_base if c.sliding[i] else c.rope_base
        positions = np.arange(self.position, self.position + len(x))
        qr, kv, gate = w.dense_group((p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight",
                                      p + "attn_gate.weight"), x)
        qr = rms(qr, c.eps, w.host(p + "attn_q_a_norm.weight"))
        q = w.linear(p + "attn_q_b.weight", qr).reshape(len(x), heads, c.qk)
        q_nope = w.project_heads(p + "attn_k_b.weight", q[..., :-c.rope])
        query = np.concatenate((q_nope, rope(q[..., -c.rope:], positions[:, None], base)), axis=-1)
        latent = rms(kv[:, :c.kv_rank], c.eps, w.host(p + "attn_kv_a_norm.weight"))
        kr = rope(kv[:, c.kv_rank:], positions, base)
        index = self._indexer_operands(i, x, qr, positions, base) if i in self.pools else None
        sinks = w.host(p + "attn_sinks.weight")
        scale = np.float32(1 / np.sqrt(c.qk))
        v = self._attend_chunk(i, positions, query, latent, kr, index, sinks, scale, base)
        out = w.prefill_attention_output(p + "attn_v_b.weight", p + "attn_output.weight", v, gate)
        return rms(out, c.eps, w.host(p + "post_attention_norm.weight"))

    def _attend_chunk(self, i, positions, query, latent, kr, index, sinks, scale, base):
        c = self.cfg
        keys = self.keys[i]
        gpu = _gpu_attention()
        sparse_indexed = index is not None and int(positions[-1]) + 1 > c.index_top_k
        if gpu is not None and not sparse_indexed:
            # Write the chunk's rows first; the kernel masks future positions out.
            for j, pos in enumerate(positions):
                row = keys[pos % len(keys)]
                row[:c.kv_rank], row[c.kv_rank:] = latent[j], kr[j]
            if index is not None:
                values, gates, first, queries, weights = index
                for j in range(len(positions)):
                    iq, iw = (queries[j - first], weights[j - first]) if j >= first else (None, None)
                    self._indexer_select(i, int(positions[j]), base, values[j], gates[j], iq, iw)
            return gpu.attend(query, keys, sinks, positions,
                              sliding_window=c.window if c.sliding[i] else 0,
                              kv_rank=c.kv_rank, scale=float(scale),
                              cache_key=(id(self), i))
        v = np.empty((len(query), query.shape[1], c.kv_rank), dtype=np.float32)
        # Update each ring slot and pool in causal order before its attention.
        for j, pos in enumerate(positions):
            row = keys[pos % len(keys)]
            row[:c.kv_rank], row[c.kv_rank:] = latent[j], kr[j]
            active = keys[:pos + 1]
            if index is not None:
                values, gates, first, queries, weights = index
                iq, iw = (queries[j - first], weights[j - first]) if j >= first else (None, None)
                active = keys[self._indexer_select(i, int(pos), base, values[j], gates[j], iq, iw)]
            v[j] = mla_attend(query[j], active, active[:, :c.kv_rank], sinks, scale)
        return v

    def _indexer_operands(self, i, x, qr, positions, base):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        k = rms(w.linear(p + "indexer.attn_k.weight", x), c.eps, w.host(p + "indexer.k_norm.weight"))
        values = w.linear(p + "indexer_compressor_value.weight", k)
        gates = w.linear(p + "indexer_compressor_gate.weight", k)
        first_sparse = max(0, c.index_top_k - int(positions[0]))
        iq = iw = None
        if first_sparse < len(x):
            iq = w.linear(p + "indexer.attn_q_b.weight", qr[first_sparse:]).reshape(-1, c.index_heads, c.index_key)
            iq[..., -c.rope:] = rope(iq[..., -c.rope:], positions[first_sparse:, None], base)
            iw = w.linear(p + "indexer.proj.weight", x[first_sparse:]) * np.float32(1 / np.sqrt(c.index_key * c.index_heads))
        return values, gates, first_sparse, iq, iw

    def _indexer_select(self, i, pos, base, value, gate, query, weights):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        pools, values, gates = self.pools[i]
        group, slot = divmod(pos, c.pool)
        values[slot], gates[slot] = value, gate
        if slot == c.pool - 1:
            pooled = pool_key(values, gates, w.host(p + "indexer_compressor_ape.weight"),
                              w.host(p + "indexer_compressor_norm.weight"), c.eps)
            pooled[-c.rope:] = rope(pooled[-c.rope:], group * c.pool, base)
            pools[group] = pooled
        return selected_positions(pos, c.pool, c.index_top_k, pools, query, weights)

    def _update_indexer(self, i, x, qr, pos, base):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        k = rms(w.linear(p + "indexer.attn_k.weight", x), c.eps, w.host(p + "indexer.k_norm.weight"))
        v = w.linear(p + "indexer_compressor_value.weight", k)
        g = w.linear(p + "indexer_compressor_gate.weight", k)
        iq = iw = None
        if pos >= c.index_top_k:
            iq = w.linear(p + "indexer.attn_q_b.weight", qr).reshape(c.index_heads, c.index_key)
            iq[:, -c.rope:] = rope(iq[:, -c.rope:], pos, base)
            iw = w.linear(p + "indexer.proj.weight", x) * np.float32(1 / np.sqrt(c.index_key * c.index_heads))
        return self._indexer_select(i, pos, base, v, g, iq, iw)

    def _prefill_expert_activation(self, gate, up, limit):
        """Borrow request-local scratch until the blocking routed tail returns."""
        if gate.dtype != np.float32 or up.dtype != np.float32:
            gate = np.minimum(gate, limit)
            return gate * sigmoid(gate) * np.clip(up, -limit, limit)
        size = gate.size
        scratch = self._activation_scratch
        if scratch is None or scratch[0].size < size:
            scratch = tuple(np.empty(size, dtype=dtype) for dtype in (np.float32,) * 3 + (np.bool_,))
            self._activation_scratch = scratch
        out, numerator, denominator, positive = (buf[:size].reshape(gate.shape) for buf in scratch)
        np.minimum(gate, limit, out=out)
        np.abs(out, out=numerator)
        np.negative(numerator, out=numerator)
        np.exp(numerator, out=numerator)
        np.add(1, numerator, out=denominator)
        np.greater_equal(out, 0, out=positive)
        np.divide(np.where(positive, 1, numerator), denominator, out=numerator)
        np.multiply(out, numerator, out=out)
        np.clip(up, -limit, limit, out=numerator)
        np.multiply(out, numerator, out=out)
        return out

    def _feedforward(self, i, x):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."

        def ffn(suffix):
            gate, up = w.dense_group((p + f"ffn_gate{suffix}.weight", p + f"ffn_up{suffix}.weight"), x)
            return w.linear(p + f"ffn_down{suffix}.weight", gate * sigmoid(gate) * up)

        if i < c.dense_layers:
            out = ffn("")
        else:
            logits = w.linear(p + "ffn_gate_inp.weight", x)
            bias = w.optional_host(p + "exp_probs_b.bias", 0)
            if x.ndim == 1:
                ids, weights = select_experts(logits, bias, c.top_k, c.expert_scale)
            else:
                ids, weights = _select_experts_chunk(logits, bias, c.top_k, c.expert_scale)
            # A singleton prompt tail still uses the prefill schedule.
            decode = x.ndim == 1 and self.position >= self._prompt_length
            if decode:
                z, shared_gate, shared_up = w.dense_group((p + "ffn_routed_down.weight",
                                                          p + "ffn_gate_shexp.weight",
                                                          p + "ffn_up_shexp.weight"), x)
            else:
                z = w.linear(p + "ffn_routed_down.weight", x)
            limit = c.clamps[i]
            gate_name, up_name = p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight"
            down_name, final_name = p + "ffn_down_exps.weight", p + "ffn_routed_up.weight"
            if decode:
                routed = w.decode_routed_experts(gate_name, up_name, down_name, final_name, z, ids, weights, limit)
                shared = w.linear(p + "ffn_down_shexp.weight", shared_gate * sigmoid(shared_gate) * shared_up)
            else:
                gate, up = w.selected_pair(gate_name, up_name, z, ids)
                if x.ndim == 2:
                    activation = self._prefill_expert_activation(gate, up, limit)
                else:
                    gate = np.minimum(gate, limit)
                    activation = gate * sigmoid(gate) * np.clip(up, -limit, limit)
                routed = w.routed_tail(down_name, final_name, activation, ids, weights)
                shared = ffn("_shexp")
            out = routed + shared
        return rms(out, c.eps, w.host(p + "post_ffw_norm.weight"))
