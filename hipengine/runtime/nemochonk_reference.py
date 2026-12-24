"""NumPy reference for the NemoChonk / Mistral Large 5 text model.

The reference mirrors the BF16 activation boundaries of the runtime while
accumulating projections in FP32.  It is the oracle for the tiny synthetic
checkpoint tests; it also simulates the checkpoint FP8 indexer and FP8 KV
cache contracts.  MXFP8 trunk weight quantization is not simulated (the
loader keeps the BF16 trunk weights).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from hipengine.loading.nemochonk import NemochonkHostWeights, round_bf16
from hipengine.models.nemochonk import NemochonkSpec
from hipengine.quant.mxfp import (
    E4M3_VALUES,
    quantize_e4m3_dequant_blocks,
    quantize_e4m3_rows,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    variance = np.sum(values * values, axis=-1, keepdims=True) / np.float32(values.shape[-1])
    out = values * 1.0 / np.sqrt(variance + np.float32(eps)) * np.asarray(weight, dtype=np.float32)
    return round_bf16(out)


def _group_rms_norm_gated(
    x: np.ndarray,
    gate: np.ndarray,
    weight: np.ndarray,
    eps: float,
    *,
    groups: int,
) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    gated = values * _silu(np.asarray(gate, dtype=np.float32))
    width = gated.shape[-1] // groups
    reshaped = gated.reshape(*gated.shape[:-1], groups, width)
    variance = np.sum(reshaped * reshaped, axis=-1, keepdims=True) / np.float32(width)
    normed = reshaped * 1.0 / np.sqrt(variance + np.float32(eps))
    normed = normed.reshape(*gated.shape)
    return round_bf16(normed * np.asarray(weight, dtype=np.float32))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    mean = np.mean(values, axis=-1, keepdims=True)
    variance = np.mean((values - mean) ** 2, axis=-1, keepdims=True)
    out = (values - mean) * 1.0 / np.sqrt(variance + np.float32(eps))
    out = out * np.asarray(weight, dtype=np.float32) + np.asarray(bias, dtype=np.float32)
    return round_bf16(out)


def _linear(x: np.ndarray, weight: np.ndarray, *, bf16_out: bool = True) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32) @ np.asarray(weight, dtype=np.float32).T
    return round_bf16(out) if bf16_out else out.astype(np.float32)


def _clamped_relu2(x: np.ndarray, clamp_scale: float) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    clamped = clamp_scale * np.tanh(values / np.float32(clamp_scale))
    relu = np.maximum(clamped, 0.0)
    return round_bf16(relu * relu)


@dataclass
class NemochonkReferenceState:
    gdp_conv: dict[int, np.ndarray] = field(default_factory=dict)
    gdp_state: dict[int, np.ndarray] = field(default_factory=dict)
    mqa_k: dict[int, np.ndarray] = field(default_factory=dict)
    mqa_v: dict[int, np.ndarray] = field(default_factory=dict)
    indexer_k: dict[int, np.ndarray] = field(default_factory=dict)
    position: int = 0
    capacity: int = 0
    mtp_k: np.ndarray | None = None
    mtp_v: np.ndarray | None = None
    mtp_indexer_k: np.ndarray | None = None
    mtp_position: int = 0

    def copy(self) -> "NemochonkReferenceState":
        """Return an independent copy of every mutable cache and position."""
        return NemochonkReferenceState(
            gdp_conv={k: v.copy() for k, v in self.gdp_conv.items()},
            gdp_state={k: v.copy() for k, v in self.gdp_state.items()},
            mqa_k={k: v.copy() for k, v in self.mqa_k.items()},
            mqa_v={k: v.copy() for k, v in self.mqa_v.items()},
            indexer_k={k: v.copy() for k, v in self.indexer_k.items()},
            position=self.position,
            capacity=self.capacity,
            mtp_k=None if self.mtp_k is None else self.mtp_k.copy(),
            mtp_v=None if self.mtp_v is None else self.mtp_v.copy(),
            mtp_indexer_k=(
                None if self.mtp_indexer_k is None else self.mtp_indexer_k.copy()
            ),
            mtp_position=self.mtp_position,
        )


class NemochonkReference:
    """Single-sequence NumPy reference over the NemoChonk text model."""

    def __init__(
        self,
        spec: NemochonkSpec,
        weights: NemochonkHostWeights,
        *,
        capacity: int = 4096,
        fp8_indexer: bool | None = None,
        fp8_kv_cache: bool | None = None,
        mtp_fp8_indexer: bool | None = None,
        mtp_fp8_kv_cache: bool | None = None,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.capacity = int(capacity)
        self.fp8_indexer = (
            spec.dsa_fp8_indexer if fp8_indexer is None else bool(fp8_indexer)
        )
        self.fp8_kv_cache = (
            spec.dsa_fp8_kv_cache if fp8_kv_cache is None else bool(fp8_kv_cache)
        )
        if spec.mtp is not None:
            self.mtp_fp8_indexer = (
                spec.mtp.dsa_fp8_indexer
                if mtp_fp8_indexer is None
                else bool(mtp_fp8_indexer)
            )
            self.mtp_fp8_kv_cache = (
                spec.mtp.dsa_fp8_kv_cache
                if mtp_fp8_kv_cache is None
                else bool(mtp_fp8_kv_cache)
            )
        else:
            self.mtp_fp8_indexer = bool(mtp_fp8_indexer)
            self.mtp_fp8_kv_cache = bool(mtp_fp8_kv_cache)
        self._expert_cache: dict[tuple[int, str, int], np.ndarray] = {}
        self.state = NemochonkReferenceState(capacity=self.capacity)

    @staticmethod
    def _quantize_indexer_q(
        values: np.ndarray, amax_floor: float
    ) -> tuple[np.ndarray, np.ndarray]:
        codes, scales = quantize_e4m3_rows(values, amax_floor=amax_floor)
        return E4M3_VALUES[codes].astype(np.float32), scales

    @staticmethod
    def _quantize_indexer_k(
        values: np.ndarray, amax_floor: float
    ) -> np.ndarray:
        codes, scales = quantize_e4m3_rows(values, amax_floor=amax_floor)
        return (E4M3_VALUES[codes].astype(np.float32) * scales[..., None]).astype(
            np.float32
        )

    @staticmethod
    def _quantize_kv(values: np.ndarray, amax_floor: float) -> np.ndarray:
        width = int(values.shape[-1])
        block_size = min(128, width) if width > 0 else 1
        return quantize_e4m3_dequant_blocks(
            values, block_size, amax_floor=amax_floor
        )

    # -- state -------------------------------------------------------------
    def reset(self, *, capacity: int | None = None) -> None:
        if capacity is not None:
            self.capacity = int(capacity)
        self._expert_cache.clear()
        self.state = NemochonkReferenceState(capacity=self.capacity)

    def _expert(self, block: int | str, projection: str, expert: int) -> np.ndarray:
        key = (block, projection, expert)
        cached = self._expert_cache.get(key)
        if cached is None:
            cached = self.weights.expert_matrix(block, projection, expert)
            self._expert_cache[key] = cached
        return cached

    def _wide_read(self, streams: np.ndarray, prefix: str, norm_weight: np.ndarray) -> np.ndarray:
        read_logit = self.weights[f"{prefix}.read_logit"]
        factors = round_bf16(_sigmoid(np.asarray(read_logit, dtype=np.float32)))
        mixed = round_bf16(
            np.sum(factors[None, :, None] * streams.reshape(streams.shape[0], -1, self.spec.hidden_size), axis=1)
        )
        return _rms_norm(mixed, norm_weight, self.spec.rms_norm_eps)

    def _wide_write(
        self,
        streams: np.ndarray,
        update: np.ndarray,
        prefix: str,
        *,
        extra_update: np.ndarray | None = None,
    ) -> np.ndarray:
        spec = self.spec
        rows = streams.shape[0]
        residual = streams.reshape(rows, spec.num_residual_streams, spec.hidden_size)
        write_logit = np.asarray(self.weights[f"{prefix}.write_logit"], dtype=np.float32)
        retention_logit = np.asarray(self.weights[f"{prefix}.retention_logit"], dtype=np.float32)
        write = 2.0 * _sigmoid(write_logit)
        retention = 1.0 - spec.wide_residual_max_forget * _sigmoid(-retention_logit)
        combined = np.asarray(update, dtype=np.float32)
        if extra_update is not None:
            combined = combined + np.asarray(extra_update, dtype=np.float32)
        out = (
            residual * retention[None, :, None]
            + combined[:, None, :] * write[None, :, None]
        )
        return round_bf16(out).reshape(rows, spec.hidden_size * spec.num_residual_streams)

    # -- mixers ------------------------------------------------------------
    def _gdp_mixer(self, normed: np.ndarray, block: int) -> np.ndarray:
        spec = self.spec
        prefix = f"model.layers.{block}.self_attn"
        w = self.weights
        tokens = normed.shape[0]
        q_dim, k_dim, v_dim = spec.gdp_q_dim, spec.gdp_k_dim, spec.gdp_v_dim
        out_dim = spec.gdp_output_dim
        heads, householder = spec.gdp_v_heads, spec.gdp_num_householder
        qk_dim, v_head_dim = spec.gdp_qk_head_dim, spec.gdp_v_head_dim

        q = _linear(normed, w[f"{prefix}.wq.weight"])
        k = _linear(normed, w[f"{prefix}.wk.weight"])
        v = _linear(normed, w[f"{prefix}.wv.weight"])
        gate = _linear(normed, w[f"{prefix}.wo_gate.weight"])
        decay_logits = _linear(normed, w[f"{prefix}.w_decay.weight"])
        beta_logits = _linear(normed, w[f"{prefix}.w_beta.weight"])
        mixed = np.concatenate((q, k, v), axis=-1)

        conv_weight = np.concatenate(
            (
                w[f"{prefix}.q_conv1d.weight"],
                w[f"{prefix}.k_conv1d.weight"],
                w[f"{prefix}.v_conv1d.weight"],
            ),
            axis=0,
        ).astype(np.float32)
        history = self.state.gdp_conv.get(block)
        if history is None:
            history = np.zeros((spec.gdp_conv_kernel - 1, spec.gdp_conv_dim), dtype=np.float32)
        convolved = np.empty_like(mixed)
        state = self.state.gdp_state.get(block)
        if state is None:
            state = np.zeros((heads, v_head_dim, qk_dim), dtype=np.float32)
        a_log = np.asarray(w[f"{prefix}.A_log"], dtype=np.float32)
        dt_bias = np.asarray(w[f"{prefix}.dt_bias"], dtype=np.float32)
        o_norm_weight = np.asarray(w[f"{prefix}.o_norm.weight"], dtype=np.float32)
        log_decay_base = -np.exp(a_log)

        output = np.empty((tokens, out_dim), dtype=np.float32)
        for t in range(tokens):
            window = np.concatenate((history, mixed[t : t + 1]), axis=0)
            raw = np.sum(window * conv_weight.T, axis=0)
            convolved[t] = round_bf16(_silu(raw))
            history = window[1:]
            q_t = convolved[t, :q_dim].reshape(heads, qk_dim).astype(np.float32)
            k_t = convolved[t, q_dim : q_dim + k_dim].reshape(heads, householder, qk_dim).astype(np.float32)
            v_t = convolved[t, q_dim + k_dim :].reshape(heads, householder, v_head_dim).astype(np.float32)
            q_scale = 1.0 / np.sqrt(np.sum(q_t * q_t, axis=-1, keepdims=True) + np.float32(1e-6)) * np.float32(qk_dim ** -0.5)
            q_normed = q_t * q_scale
            k_scale = 1.0 / np.sqrt(np.sum(k_t * k_t, axis=-1, keepdims=True) + np.float32(1e-6))
            k_normed = k_t * k_scale
            log_decay = log_decay_base * _softplus(decay_logits[t].astype(np.float32) + dt_bias)
            if spec.gdp_decay_lower_bound is not None:
                log_decay = np.maximum(log_decay, np.float32(spec.gdp_decay_lower_bound))
            decay = np.exp(log_decay)
            beta = _sigmoid(beta_logits[t].reshape(heads, householder).astype(np.float32))
            for head in range(heads):
                head_state = state[head]
                head_state *= decay[head]
                for step in range(householder):
                    key = k_normed[head, step]
                    memory = head_state @ key
                    delta = (v_t[head, step] - memory) * beta[head, step]
                    head_state += np.outer(delta, key)
                core = head_state @ q_normed[head]
                output[t, head * v_head_dim : (head + 1) * v_head_dim] = round_bf16(core)
        self.state.gdp_conv[block] = history
        self.state.gdp_state[block] = state
        gated = _group_rms_norm_gated(
            output, gate, o_norm_weight, spec.rms_norm_eps, groups=heads
        )
        return _linear(gated, w[f"{prefix}.o_proj.weight"])

    def _indexer_scores(
        self,
        normed: np.ndarray,
        block: int,
        positions: np.ndarray,
    ) -> list[np.ndarray]:
        spec = self.spec
        prefix = f"model.layers.{block}.self_attn.indexer"
        w = self.weights
        q_in = _layer_norm(
            normed,
            w[f"{prefix}.q_input_norm.weight"],
            w[f"{prefix}.q_input_norm.bias"],
            spec.indexer_norm_eps,
        )
        q = _linear(q_in, w[f"{prefix}.wq_b.weight"]).reshape(
            normed.shape[0], spec.index_n_heads, spec.index_head_dim
        )
        k_raw = _linear(normed, w[f"{prefix}.wk.weight"])
        k = _layer_norm(
            k_raw,
            w[f"{prefix}.k_norm.weight"],
            w[f"{prefix}.k_norm.bias"],
            spec.indexer_norm_eps,
        )
        weights = _linear(normed, w[f"{prefix}.weights_proj.weight"])
        weights_scale = np.float32(
            (spec.index_head_dim ** -0.5) * (spec.index_n_heads ** -0.5)
        )
        if self.fp8_indexer:
            q_values, q_scales = self._quantize_indexer_q(
                q.astype(np.float32), spec.dsa_fp8_indexer_q_amax_floor
            )
            weights_scaled = (
                weights.astype(np.float32) * q_scales * weights_scale
            )
            k_values = self._quantize_indexer_k(
                k.astype(np.float32), spec.dsa_fp8_indexer_k_amax_floor
            )
        else:
            q_values = q.astype(np.float32)
            weights_scaled = weights.astype(np.float32) * weights_scale
            k_values = k.astype(np.float32)
        required = int(np.max(positions)) + 1
        cache = self.state.indexer_k.get(block)
        if cache is None or cache.shape[0] < required:
            new_cache = np.zeros(
                (max(self.capacity, required), spec.index_head_dim),
                dtype=np.float32,
            )
            if cache is not None:
                new_cache[: cache.shape[0]] = cache
            cache = new_cache
        for t in range(normed.shape[0]):
            cache[positions[t]] = k_values[t]
        self.state.indexer_k[block] = cache

        results: list[np.ndarray] = []
        for t in range(normed.shape[0]):
            end = int(positions[t]) + 1
            keys = cache[:end].astype(np.float32)
            # dots: [heads, end]
            dots = np.einsum("hd,sd->hs", q_values[t], keys)
            dots = np.maximum(dots, 0.0)
            score = np.sum(dots * weights_scaled[t][:, None], axis=0)
            results.append(score)
        return results

    def _sparse_mqa_mixer(
        self,
        normed: np.ndarray,
        block: int,
        positions: np.ndarray,
    ) -> np.ndarray:
        spec = self.spec
        prefix = f"model.layers.{block}.self_attn"
        w = self.weights
        tokens = normed.shape[0]
        q = _linear(normed, w[f"{prefix}.wq.weight"]).reshape(
            tokens, spec.num_attention_heads, spec.head_dim
        )
        k = _linear(normed, w[f"{prefix}.wk.weight"]).reshape(tokens, spec.kv_width)
        v = _linear(normed, w[f"{prefix}.wv.weight"]).reshape(tokens, spec.kv_width)
        if self.fp8_kv_cache:
            k = self._quantize_kv(k, spec.dsa_fp8_kv_cache_scale_floor)
            v = self._quantize_kv(v, spec.dsa_fp8_kv_cache_scale_floor)
        cache_len = max(self.capacity, int(positions.max()) + 1)
        k_cache = self.state.mqa_k.get(block)
        if k_cache is None or k_cache.shape[0] < cache_len:
            new_k = np.zeros((cache_len, spec.kv_width), dtype=np.float32)
            new_v = np.zeros((cache_len, spec.kv_width), dtype=np.float32)
            if k_cache is not None:
                new_k[: k_cache.shape[0]] = k_cache
                new_v[: self.state.mqa_v[block].shape[0]] = self.state.mqa_v[block]
            k_cache, v_cache = new_k, new_v
        else:
            v_cache = self.state.mqa_v[block]
        for t in range(tokens):
            k_cache[positions[t]] = k[t]
            v_cache[positions[t]] = v[t]
        self.state.mqa_k[block] = k_cache
        self.state.mqa_v[block] = v_cache

        topk = min(spec.index_topk, cache_len)
        selections: list[np.ndarray] = []
        if block_has_indexer := any(
            b.index == block and b.has_indexer for b in spec.blocks
        ):
            scores = self._indexer_scores(normed, block, positions)
            for t in range(tokens):
                row = scores[t]
                if row.shape[0] <= topk:
                    selections.append(np.arange(row.shape[0], dtype=np.int64))
                else:
                    # Stable descending selection: higher score wins, lower
                    # position breaks ties.
                    order = np.argsort(-row, kind="stable")[:topk]
                    selections.append(np.sort(order))
        else:
            del block_has_indexer
            for t in range(tokens):
                selections.append(np.arange(int(positions[t]) + 1, dtype=np.int64))

        scale = np.float32(spec.head_dim ** -0.5)
        out = np.empty((tokens, spec.num_attention_heads, spec.head_dim), dtype=np.float32)
        for t in range(tokens):
            indices = selections[t]
            keys = k_cache[indices].astype(np.float32)  # [S, 256]
            values = v_cache[indices].astype(np.float32)
            # Single KV head shared by every query head.
            logits = (q[t].astype(np.float32) @ keys.T) * scale
            logits -= np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            out[t] = probs @ values
        out = round_bf16(out).reshape(tokens, spec.q_width)
        return _linear(out, w[f"{prefix}.o_proj.weight"])

    # -- feed-forward ------------------------------------------------------
    def _dense_ffn(self, normed: np.ndarray, prefix: str) -> np.ndarray:
        w = self.weights
        hidden = _linear(normed, w[f"{prefix}.w1.weight"])
        activated = _clamped_relu2(hidden, self.spec.activation_clamp_scale)
        return _linear(activated, w[f"{prefix}.w2.weight"])

    def _latent_moe_parts(
        self,
        ffn_input: np.ndarray,
        shortcut_normed: np.ndarray,
        block: int | str,
    ) -> tuple[np.ndarray, np.ndarray]:
        spec = self.spec
        prefix = f"{block}.mlp" if isinstance(block, str) else f"model.layers.{block}.mlp"
        w = self.weights
        tokens = ffn_input.shape[0]
        logits = np.asarray(shortcut_normed, dtype=np.float32) @ np.asarray(
            w[f"{prefix}.gate.weight"], dtype=np.float32
        ).T
        if spec.scoring_func == "softmax":
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            scores = exp / np.sum(exp, axis=-1, keepdims=True)
        else:
            scores = _sigmoid(logits)
        if spec.use_load_balancing_bias:
            bias = np.asarray(w[f"{prefix}.router_biases"], dtype=np.float32)
            keys = logits + bias if spec.router_bias_space == "logit" else scores + bias
        else:
            keys = scores
        top_k = spec.num_experts_per_tok
        order = np.argsort(-keys, axis=-1, kind="stable")[:, :top_k]
        selected_scores = np.take_along_axis(scores, order, axis=-1)
        selected_scores = selected_scores / np.sum(selected_scores, axis=-1, keepdims=True)
        selected_scores = selected_scores * np.float32(spec.routed_scale)

        routed_input = _linear(
            shortcut_normed, w[f"{prefix}.routed_expert_down_proj.weight"]
        )
        routed_output = np.zeros((tokens, spec.expert_latent_dim), dtype=np.float32)
        for t in range(tokens):
            accumulator = np.zeros(spec.expert_latent_dim, dtype=np.float32)
            for slot in range(top_k):
                expert = int(order[t, slot])
                weight = float(selected_scores[t, slot])
                w1 = self._expert(block, "w1", expert)
                w2 = self._expert(block, "w2", expert)
                hidden = _linear(routed_input[t : t + 1], w1)
                activated = _clamped_relu2(hidden, spec.activation_clamp_scale)
                y = _linear(activated, w2)
                accumulator += weight * y[0]
            routed_output[t] = accumulator
        routed_output = round_bf16(routed_output)
        routed_output = _rms_norm(
            routed_output, w[f"{prefix}.routed_expert_norm.weight"], spec.rms_norm_eps
        )
        routed_output = _linear(
            routed_output, w[f"{prefix}.routed_expert_up_proj.weight"]
        )
        shared = self._dense_ffn(ffn_input, f"{prefix}.shared_experts")
        return routed_output, shared

    def _latent_moe(
        self,
        ffn_input: np.ndarray,
        shortcut_normed: np.ndarray,
        block: int | str,
    ) -> np.ndarray:
        routed_output, shared = self._latent_moe_parts(
            ffn_input, shortcut_normed, block
        )
        return round_bf16(routed_output + shared)

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
        return_hidden: bool = False,
        update_state: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run the target model, optionally without committing any state."""
        saved_state = None if update_state else self.state.copy()
        try:
            return self._forward_impl(
                token_ids,
                positions=positions,
                return_hidden=return_hidden,
                update_state=update_state,
            )
        finally:
            if saved_state is not None:
                self.state = saved_state

    def _forward_impl(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
        return_hidden: bool = False,
        update_state: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        spec = self.spec
        w = self.weights
        ids = np.asarray(token_ids, dtype=np.int64)
        tokens = ids.size
        if tokens == 0:
            raise ValueError("forward needs at least one token")
        if positions is None:
            pos = np.arange(self.state.position, self.state.position + tokens, dtype=np.int64)
        else:
            pos = np.asarray(positions, dtype=np.int64)
            if pos.shape != (tokens,):
                raise ValueError("positions must match token_ids length")
        embed_table = np.asarray(w["model.embed_tokens.weight"], dtype=np.float32)
        hidden = embed_table[ids]
        streams = np.repeat(hidden[:, None, :], spec.num_residual_streams, axis=1).reshape(
            tokens, spec.hidden_size * spec.num_residual_streams
        )
        streams = round_bf16(streams)
        for block in spec.blocks:
            b = block.index
            prefix = f"model.layers.{b}"
            mixer_normed = self._wide_read(
                streams, f"{prefix}.attention_wide_residual", w[f"{prefix}.input_layernorm.weight"]
            )
            shortcut_normed = None
            if block.is_moe:
                shortcut_normed = self._wide_read(
                    streams,
                    f"{prefix}.mlp.shortcut_wide_residual",
                    w[f"{prefix}.mlp.shortcut_norm.weight"],
                )
            if block.is_gdp:
                update = self._gdp_mixer(mixer_normed, b)
            else:
                update = self._sparse_mqa_mixer(mixer_normed, b, pos)
            streams = self._wide_write(
                streams, update, f"{prefix}.attention_wide_residual"
            )
            if block.has_ffn:
                ffn_input = self._wide_read(
                    streams,
                    f"{prefix}.ffn_wide_residual",
                    w[f"{prefix}.post_attention_layernorm.weight"],
                )
                if block.ffn == "dense":
                    update2 = self._dense_ffn(ffn_input, f"{prefix}.mlp")
                    streams = self._wide_write(
                        streams, update2, f"{prefix}.ffn_wide_residual"
                    )
                else:
                    assert shortcut_normed is not None
                    routed_update, shared_update = self._latent_moe_parts(
                        ffn_input, shortcut_normed, b
                    )
                    streams = self._wide_write(
                        streams,
                        routed_update,
                        f"{prefix}.ffn_wide_residual",
                        extra_update=shared_update,
                    )
        final_hidden = self._wide_read(
            streams, "model.wide_residual_readout", w["model.norm.weight"]
        )
        logits = _linear(final_hidden, w["lm_head.weight"], bf16_out=False)
        if update_state:
            self.state.position = int(pos[-1]) + 1
        if return_hidden:
            return logits, final_hidden
        return logits


    # -- MTP drafter -------------------------------------------------------
    def _mtp_indexer_scores(
        self,
        normed: np.ndarray,
        positions: np.ndarray,
        mtp: Any,
    ) -> list[np.ndarray]:
        spec = self.spec
        prefix = "mtp.layers.0.self_attn.indexer"
        w = self.weights
        q_in = _layer_norm(
            normed,
            w[f"{prefix}.q_input_norm.weight"],
            w[f"{prefix}.q_input_norm.bias"],
            mtp.dsa_norm_eps,
        )
        q = _linear(q_in, w[f"{prefix}.wq_b.weight"]).reshape(
            normed.shape[0], mtp.dsa_n_heads, mtp.dsa_head_dim
        )
        k_raw = _linear(normed, w[f"{prefix}.wk.weight"])
        k = _layer_norm(
            k_raw,
            w[f"{prefix}.k_norm.weight"],
            w[f"{prefix}.k_norm.bias"],
            mtp.dsa_norm_eps,
        )
        weights = _linear(normed, w[f"{prefix}.weights_proj.weight"])
        weights_scale = np.float32(
            (mtp.dsa_head_dim ** -0.5) * (mtp.dsa_n_heads ** -0.5)
        )
        if self.mtp_fp8_indexer:
            q_values, q_scales = self._quantize_indexer_q(
                q.astype(np.float32), mtp.dsa_q_amax_floor
            )
            weights_scaled = (
                weights.astype(np.float32) * q_scales * weights_scale
            )
            k_values = self._quantize_indexer_k(
                k.astype(np.float32), mtp.dsa_k_amax_floor
            )
        else:
            q_values = q.astype(np.float32)
            weights_scaled = weights.astype(np.float32) * weights_scale
            k_values = k.astype(np.float32)
        required = int(np.max(positions)) + 1
        cache = self.state.mtp_indexer_k
        if cache is None or cache.shape[0] < required:
            new_cache = np.zeros(
                (max(self.capacity, required), mtp.dsa_head_dim), dtype=np.float32
            )
            if cache is not None:
                new_cache[: cache.shape[0]] = cache
            cache = new_cache
        for t in range(normed.shape[0]):
            cache[positions[t]] = k_values[t]
        self.state.mtp_indexer_k = cache
        results: list[np.ndarray] = []
        for t in range(normed.shape[0]):
            end = int(positions[t]) + 1
            keys = cache[:end].astype(np.float32)
            dots = np.einsum("hd,sd->hs", q_values[t], keys)
            dots = np.maximum(dots, 0.0)
            score = np.sum(dots * weights_scaled[t][:, None], axis=0)
            results.append(score)
        return results

    def mtp_forward(
        self,
        token_ids: Sequence[int],
        target_hidden: np.ndarray,
        *,
        positions: Sequence[int] | None = None,
        return_hidden: bool = False,
        update_state: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run one MTP layer, optionally without committing its cache state."""
        saved_state = None if update_state else self.state.copy()
        try:
            return self._mtp_forward_impl(
                token_ids,
                target_hidden,
                positions=positions,
                return_hidden=return_hidden,
            )
        finally:
            if saved_state is not None:
                self.state = saved_state

    def _mtp_forward_impl(
        self,
        token_ids: Sequence[int],
        target_hidden: np.ndarray,
        *,
        positions: Sequence[int] | None = None,
        return_hidden: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """One MTP layer over tokens paired with target final hidden rows."""

        mtp = self.spec.mtp
        if mtp is None:
            raise ValueError("checkpoint declares no MTP head")
        if mtp.n_layers != 1:
            raise ValueError("only a single shared MTP layer is implemented")
        spec = self.spec
        w = self.weights
        ids = np.asarray(token_ids, dtype=np.int64)
        tokens = ids.size
        hidden = round_bf16(np.asarray(target_hidden, dtype=np.float32))
        if hidden.shape != (tokens, spec.hidden_size):
            raise ValueError(
                f"target_hidden must have shape {(tokens, spec.hidden_size)}, got {hidden.shape}"
            )
        if positions is None:
            pos = np.arange(
                self.state.mtp_position, self.state.mtp_position + tokens, dtype=np.int64
            )
        else:
            pos = np.asarray(positions, dtype=np.int64)
        embed = np.asarray(w["model.embed_tokens.weight"], dtype=np.float32)[ids]
        if mtp.norm_strategy == "megatron":
            embed = _rms_norm(embed, w["mtp.norm_e.weight"], spec.rms_norm_eps)
            hidden = _rms_norm(hidden, w["mtp.norm_h.weight"], spec.rms_norm_eps)
        concat = np.concatenate((embed, hidden), axis=-1)
        x = _linear(concat, w["mtp.linear.weight"])
        prefix = "mtp.layers.0"
        normed = _rms_norm(x, w[f"{prefix}.input_layernorm.weight"], spec.rms_norm_eps)
        attn_prefix = f"{prefix}.self_attn"
        q = _linear(normed, w[f"{attn_prefix}.wq.weight"]).reshape(
            tokens, spec.num_attention_heads, spec.head_dim
        )
        k = _linear(normed, w[f"{attn_prefix}.wk.weight"]).reshape(tokens, spec.kv_width)
        v = _linear(normed, w[f"{attn_prefix}.wv.weight"]).reshape(tokens, spec.kv_width)
        if self.mtp_fp8_kv_cache:
            k = self._quantize_kv(k, mtp.dsa_fp8_kv_cache_scale_floor)
            v = self._quantize_kv(v, mtp.dsa_fp8_kv_cache_scale_floor)
        cache_len = max(self.capacity, int(pos.max()) + 1)
        k_cache = self.state.mtp_k
        if k_cache is None or k_cache.shape[0] < cache_len:
            new_k = np.zeros((cache_len, spec.kv_width), dtype=np.float32)
            new_v = np.zeros((cache_len, spec.kv_width), dtype=np.float32)
            if k_cache is not None:
                new_k[: k_cache.shape[0]] = k_cache
                new_v[: self.state.mtp_v.shape[0]] = self.state.mtp_v
            k_cache, v_cache = new_k, new_v
        else:
            v_cache = self.state.mtp_v
        for t in range(tokens):
            k_cache[pos[t]] = k[t]
            v_cache[pos[t]] = v[t]
        self.state.mtp_k = k_cache
        self.state.mtp_v = v_cache
        topk = min(mtp.dsa_topk, cache_len)
        selections: list[np.ndarray] = []
        scores = self._mtp_indexer_scores(normed, pos, mtp)
        for t in range(tokens):
            row = scores[t]
            if row.shape[0] <= topk:
                selections.append(np.arange(row.shape[0], dtype=np.int64))
            else:
                order = np.argsort(-row, kind="stable")[:topk]
                selections.append(np.sort(order))
        scale = np.float32(spec.head_dim ** -0.5)
        attn_out = np.empty((tokens, spec.num_attention_heads, spec.head_dim), dtype=np.float32)
        for t in range(tokens):
            indices = selections[t]
            keys = k_cache[indices].astype(np.float32)
            values = v_cache[indices].astype(np.float32)
            logits = (q[t].astype(np.float32) @ keys.T) * scale
            logits -= np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out[t] = probs @ values
        attn_out = round_bf16(attn_out).reshape(tokens, spec.q_width)
        attn_update = _linear(attn_out, w[f"{attn_prefix}.o_proj.weight"])
        residual = round_bf16(x + attn_update)
        normed_ffn = _rms_norm(
            residual, w[f"{prefix}.post_attention_layernorm.weight"], spec.rms_norm_eps
        )
        if mtp.is_moe:
            if mtp.shortcut_moe:
                shortcut_normed = _rms_norm(
                    x, w[f"{prefix}.mlp.shortcut_norm.weight"], spec.rms_norm_eps
                )
            else:
                shortcut_normed = normed_ffn
            ffn_out = self._latent_moe(normed_ffn, shortcut_normed, "mtp.layers.0")
        else:
            ffn_out = self._dense_ffn(normed_ffn, f"{prefix}.mlp")
        final_hidden = _rms_norm(
            round_bf16(ffn_out + residual), w["mtp.norm.weight"], spec.rms_norm_eps
        )
        logits = _linear(final_hidden, w["lm_head.weight"], bf16_out=False)
        self.state.mtp_position = int(pos[-1]) + 1
        if return_hidden:
            return logits, final_hidden
        return logits


__all__ = ["NemochonkReference", "NemochonkReferenceState"]
