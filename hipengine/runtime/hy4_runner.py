"""One request's Hy4 Flash autoregressive execution state."""
from __future__ import annotations

import numpy as np

from hipengine.kernels.cpu_reference.hy4 import (
    engram_delta, mla_attend, pool_key, rms, rope, select_experts, selected_positions, sigmoid,
)


class Hy4Session:
    def __init__(self, cfg, weights, engram, capacity: int):
        if not 0 < capacity <= cfg.context:
            raise ValueError(f"Hy4 context must be between 1 and {cfg.context}")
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
        result = None
        if logits:
            w = self.weights
            pre = w.linear("output_hc_fn.weight", rms(x.reshape(-1), c.eps))
            pre = sigmoid(pre * w.host("output_hc_scale.weight") + w.host("output_hc_base.weight")) + c.hc_eps
            y = rms(np.sum(x * pre[:, None], axis=0), c.eps, w.host("output_norm.weight"))
            result = w.linear("output.weight", y)
        self.history = (*self.history, token)[-(c.engram.ngram_size - 1):]
        self.position += 1
        self.failed = False
        return result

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
        mixes = w.linear(name + "fn.weight", rms(x.reshape(-1), c.eps)).reshape(2, c.hc)
        gates = sigmoid(mixes * w.host(name + "scale.weight")[:, None] + w.host(name + "base.weight").reshape(2, c.hc))
        pre = gates[0] + c.hc_eps
        post = gates[1] * c.hc_magnitude + c.hc_eps
        return rms(np.sum(x * pre[:, None], axis=0), c.eps, w.host(p + site + "_norm.weight")), post

    def _attention(self, i, x):
        c, w, pos = self.cfg, self.weights, self.position
        p = f"blk.{i}."
        n_heads = c.heads[i]
        base = c.swa_rope_base if c.sliding[i] else c.rope_base
        qr = rms(w.linear(p + "attn_q_a.weight", x), c.eps, w.host(p + "attn_q_a_norm.weight"))
        q = w.linear(p + "attn_q_b.weight", qr).reshape(n_heads, c.qk)
        q_nope = w.linear(p + "attn_k_b.weight", q[:, :-c.rope], np.arange(n_heads))
        query = np.concatenate((q_nope, rope(q[:, -c.rope:], pos, base)), axis=1)
        kv = w.linear(p + "attn_kv_a_mqa.weight", x)
        latent = rms(kv[:c.kv_rank], c.eps, w.host(p + "attn_kv_a_norm.weight"))
        keys = self.keys[i]
        row = keys[pos % len(keys)]
        row[:c.kv_rank] = latent
        row[c.kv_rank:] = rope(kv[c.kv_rank:], pos, base)
        if i in self.pools:
            active = keys[self._update_indexer(i, x, qr, pos, base)]
        else:
            active = keys[:pos + 1]
        v = mla_attend(query, active, active[:, :c.kv_rank], w.host(p + "attn_sinks.weight"),
                       np.float32(1 / np.sqrt(c.qk)))
        v = w.linear(p + "attn_v_b.weight", v, np.arange(n_heads)).reshape(-1)
        gate = sigmoid(w.linear(p + "attn_gate.weight", x))
        out = w.linear(p + "attn_output.weight", v * gate)
        return rms(out, c.eps, w.host(p + "post_attention_norm.weight"))

    def _update_indexer(self, i, x, qr, pos, base):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."
        pools, values, gates = self.pools[i]
        group, slot = divmod(pos, c.pool)
        k = rms(w.linear(p + "indexer.attn_k.weight", x), c.eps, w.host(p + "indexer.k_norm.weight"))
        values[slot] = w.linear(p + "indexer_compressor_value.weight", k)
        gates[slot] = w.linear(p + "indexer_compressor_gate.weight", k)
        if slot == c.pool - 1:
            pooled = pool_key(values, gates, w.host(p + "indexer_compressor_ape.weight"),
                              w.host(p + "indexer_compressor_norm.weight"), c.eps)
            pooled[-c.rope:] = rope(pooled[-c.rope:], group * c.pool, base)
            pools[group] = pooled
        if group <= c.index_top_k // c.pool - 1:
            return slice(0, pos + 1)
        iq = w.linear(p + "indexer.attn_q_b.weight", qr).reshape(c.index_heads, c.index_key)
        iq[:, -c.rope:] = rope(iq[:, -c.rope:], pos, base)
        iw = w.linear(p + "indexer.proj.weight", x) * np.float32(1 / np.sqrt(c.index_key * c.index_heads))
        return selected_positions(pos, c.pool, c.index_top_k, pools, iq, iw)

    def _feedforward(self, i, x):
        c, w = self.cfg, self.weights
        p = f"blk.{i}."

        def ffn(suffix):
            gate = w.linear(p + f"ffn_gate{suffix}.weight", x)
            up = w.linear(p + f"ffn_up{suffix}.weight", x)
            return w.linear(p + f"ffn_down{suffix}.weight", gate * sigmoid(gate) * up)

        if i < c.dense_layers:
            out = ffn("")
        else:
            logits = w.linear(p + "ffn_gate_inp.weight", x)
            ids, weights = select_experts(logits, w.optional_host(p + "exp_probs_b.bias", 0), c.top_k, c.expert_scale)
            z = w.linear(p + "ffn_routed_down.weight", x)
            limit = c.clamps[i]
            gate = np.minimum(w.linear(p + "ffn_gate_exps.weight", z, ids), limit)
            up = np.clip(w.linear(p + "ffn_up_exps.weight", z, ids), -limit, limit)
            y = w.linear(p + "ffn_down_exps.weight", gate * sigmoid(gate) * up, ids)
            out = w.linear(p + "ffn_routed_up.weight", np.sum(y * weights[:, None], axis=0)) + ffn("_shexp")
        return rms(out, c.eps, w.host(p + "post_ffw_norm.weight"))
