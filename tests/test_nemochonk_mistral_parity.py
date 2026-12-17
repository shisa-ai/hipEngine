"""Independent NumPy parity checks against Mistral's vLLM ML5 reference.

Each helper below is written directly from the Mistral reference formulas in
``~/Mistral5-NemoChonk-Preview/ref/vllm/models/mistral/mistral_large5/nvidia``
(wide_residual.py, gdp.py, moe.py, mlp.py, indexer.py, sparse_mqa.py, mtp.py)
and compared with hipEngine's ``NemochonkReference`` on tiny checkpoints.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.nemochonk import (
    NemochonkHostWeights,
    load_nemochonk_spec,
    round_bf16,
)
from hipengine.loading.safetensors import load_weight_index
from hipengine.runtime.nemochonk_reference import NemochonkReference
from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint


def _f32(x):
    return np.asarray(x, dtype=np.float32)


def _bf16(x):
    return round_bf16(_f32(x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-_f32(x)))


def _silu(x):
    x = _f32(x)
    return x * _sigmoid(x)


def _softplus(x):
    x = _f32(x)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _linear(x, weight, *, bf16_out=True):
    out = _f32(x) @ _f32(weight).T
    return _bf16(out) if bf16_out else out.astype(np.float32)


def _rms_norm(x, weight, eps):
    x = _f32(x)
    variance = np.sum(x * x, axis=-1, keepdims=True) / np.float32(x.shape[-1])
    out = x / np.sqrt(variance + np.float32(eps)) * _f32(weight)
    return _bf16(out)


def _layer_norm(x, weight, bias, eps):
    x = _f32(x)
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    out = (x - mean) / np.sqrt(variance + np.float32(eps))
    return _bf16(out * _f32(weight) + _f32(bias))


def _group_rms_norm_gated(x, gate, weight, eps, *, groups):
    x = _f32(x)
    gated = x * _silu(gate)
    width = gated.shape[-1] // groups
    reshaped = gated.reshape(*gated.shape[:-1], groups, width)
    variance = np.sum(reshaped * reshaped, axis=-1, keepdims=True) / np.float32(width)
    normed = reshaped / np.sqrt(variance + np.float32(eps))
    return _bf16(normed.reshape(*gated.shape) * _f32(weight))


def _clamped_relu2(x, clamp_scale):
    # mlp.py fused kernel: relu(scale*tanh(x/scale))**2 -> bf16.
    x = _f32(x)
    clamped = np.float32(clamp_scale) * np.tanh(x / np.float32(clamp_scale))
    relu = np.maximum(clamped, np.float32(0.0))
    return _bf16(relu * relu)


def _wide_read_ind(host, spec, streams, prefix, norm_weight):
    logit = _f32(host[f"{prefix}.read_logit"])
    factors = _bf16(_sigmoid(logit))
    residual = _f32(streams).reshape(streams.shape[0], spec.num_residual_streams, spec.hidden_size)
    mixed = np.zeros((streams.shape[0], spec.hidden_size), dtype=np.float32)
    for s in range(spec.num_residual_streams):
        # wide_residual.py fused kernel: factor is rounded to x.dtype first.
        mixed = mixed + factors[s] * residual[:, s, :]
    mixed = _bf16(mixed)
    return _rms_norm(mixed, norm_weight, spec.rms_norm_eps)


def _wide_write_ind(host, spec, streams, update, prefix, extra_update=None):
    rows = streams.shape[0]
    residual = _f32(streams).reshape(rows, spec.num_residual_streams, spec.hidden_size)
    write = 2.0 * _sigmoid(_f32(host[f"{prefix}.write_logit"]))
    retention = 1.0 - spec.wide_residual_max_forget * _sigmoid(
        -_f32(host[f"{prefix}.retention_logit"])
    )
    combined = _f32(update)
    if extra_update is not None:
        combined = combined + _f32(extra_update)
    out = np.empty_like(residual)
    for s in range(spec.num_residual_streams):
        out[:, s, :] = _bf16(
            combined * write[s] + residual[:, s, :] * retention[s]
        )
    return out.reshape(rows, spec.hidden_size * spec.num_residual_streams)


def _gdp_ind(host, spec, normed, block):
    prefix = f"model.layers.{block}.self_attn"
    tokens = normed.shape[0]
    q_dim, k_dim, v_dim = spec.gdp_q_dim, spec.gdp_k_dim, spec.gdp_v_dim
    heads, householder = spec.gdp_v_heads, spec.gdp_num_householder
    qk_dim, v_head_dim = spec.gdp_qk_head_dim, spec.gdp_v_head_dim
    q = _linear(normed, host[f"{prefix}.wq.weight"])
    k = _linear(normed, host[f"{prefix}.wk.weight"])
    v = _linear(normed, host[f"{prefix}.wv.weight"])
    gate = _linear(normed, host[f"{prefix}.wo_gate.weight"])
    decay_logits = _linear(normed, host[f"{prefix}.w_decay.weight"])
    beta_logits = _linear(normed, host[f"{prefix}.w_beta.weight"])
    mixed = np.concatenate((q, k, v), axis=-1)
    conv_weight = np.concatenate(
        (
            _f32(host[f"{prefix}.q_conv1d.weight"]),
            _f32(host[f"{prefix}.k_conv1d.weight"]),
            _f32(host[f"{prefix}.v_conv1d.weight"]),
        ),
        axis=0,
    )
    history = np.zeros((spec.gdp_conv_kernel - 1, spec.gdp_conv_dim), dtype=np.float32)
    state = np.zeros((heads, v_head_dim, qk_dim), dtype=np.float32)
    a_log = _f32(host[f"{prefix}.A_log"])
    dt_bias = _f32(host[f"{prefix}.dt_bias"])
    output = np.empty((tokens, spec.gdp_output_dim), dtype=np.float32)
    for t in range(tokens):
        window = np.concatenate((history, mixed[t : t + 1]), axis=0)
        raw = np.sum(window * conv_weight.T, axis=0)
        conv = _bf16(_silu(raw))
        history = window[1:]
        q_t = conv[:q_dim].reshape(heads, qk_dim)
        k_t = conv[q_dim : q_dim + k_dim].reshape(heads, householder, qk_dim)
        v_t = conv[q_dim + k_dim :].reshape(heads, householder, v_head_dim)
        q_norm = q_t / np.sqrt(np.sum(q_t * q_t, axis=-1, keepdims=True) + np.float32(1e-6))
        q_norm = q_norm * np.float32(qk_dim ** -0.5)
        k_norm = k_t / np.sqrt(np.sum(k_t * k_t, axis=-1, keepdims=True) + np.float32(1e-6))
        decay = np.exp(
            -np.exp(a_log)
            * _softplus(decay_logits[t].astype(np.float32) + dt_bias)
        )
        beta = _sigmoid(beta_logits[t].reshape(heads, householder).astype(np.float32))
        for head in range(heads):
            state[head] *= decay[head]
            for step in range(householder):
                key = k_norm[head, step]
                memory = state[head] @ key
                delta = (v_t[head, step] - memory) * beta[head, step]
                state[head] += np.outer(delta, key)
            core = state[head] @ q_norm[head]
            output[t, head * v_head_dim : (head + 1) * v_head_dim] = _bf16(core)
    gated = _group_rms_norm_gated(
        output, gate, host[f"{prefix}.o_norm.weight"], spec.rms_norm_eps, groups=heads
    )
    return _linear(gated, host[f"{prefix}.o_proj.weight"])


def _sparse_mqa_ind(
    host,
    spec,
    normed,
    positions,
    *,
    prefix,
    indexer_prefix,
    n_heads,
    head_dim,
    kv_width,
    index_n_heads,
    index_head_dim,
    index_eps,
    index_topk,
    capacity,
):
    tokens = normed.shape[0]
    q = _linear(normed, host[f"{prefix}.wq.weight"]).reshape(tokens, n_heads, head_dim)
    k = _linear(normed, host[f"{prefix}.wk.weight"]).reshape(tokens, kv_width)
    v = _linear(normed, host[f"{prefix}.wv.weight"]).reshape(tokens, kv_width)
    cache_len = max(capacity, int(np.max(positions)) + 1)
    k_cache = np.zeros((cache_len, kv_width), dtype=np.float32)
    v_cache = np.zeros((cache_len, kv_width), dtype=np.float32)
    idx_cache = np.zeros((cache_len, index_head_dim), dtype=np.float32)
    for t, pos in enumerate(positions):
        k_cache[pos] = k[t]
        v_cache[pos] = v[t]
    # indexer.py: LayerNorm(q_input) -> wq_b; LayerNorm(wk); weights_proj.
    q_in = _layer_norm(
        normed,
        host[f"{indexer_prefix}.q_input_norm.weight"],
        host[f"{indexer_prefix}.q_input_norm.bias"],
        index_eps,
    )
    q_idx = _linear(q_in, host[f"{indexer_prefix}.wq_b.weight"]).reshape(
        tokens, index_n_heads, index_head_dim
    )
    k_raw = _linear(normed, host[f"{indexer_prefix}.wk.weight"])
    k_idx = _layer_norm(
        k_raw,
        host[f"{indexer_prefix}.k_norm.weight"],
        host[f"{indexer_prefix}.k_norm.bias"],
        index_eps,
    )
    weights = _linear(normed, host[f"{indexer_prefix}.weights_proj.weight"])
    weights_scale = np.float32((index_head_dim ** -0.5) * (index_n_heads ** -0.5))
    for t, pos in enumerate(positions):
        idx_cache[pos] = k_idx[t]
    scores = []
    for t, pos in enumerate(positions):
        end = int(pos) + 1
        keys = idx_cache[:end]
        dots = q_idx[t].astype(np.float32) @ keys.T
        dots = np.maximum(dots, np.float32(0.0))
        score = np.sum(
            dots * (weights[t].astype(np.float32) * weights_scale)[:, None], axis=0
        )
        scores.append(score)
    topk = min(index_topk, cache_len)
    out = np.empty((tokens, n_heads, head_dim), dtype=np.float32)
    for t in range(tokens):
        row = scores[t]
        if row.shape[0] <= topk:
            indices = np.arange(row.shape[0], dtype=np.int64)
        else:
            indices = np.sort(np.argsort(-row, kind="stable")[:topk])
        keys = k_cache[indices]
        values = v_cache[indices]
        logits = (q[t].astype(np.float32) @ keys.T) * np.float32(head_dim ** -0.5)
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[t] = probs @ values
    out = _bf16(out).reshape(tokens, n_heads * head_dim)
    return _linear(out, host[f"{prefix}.o_proj.weight"])


def _latent_moe_ind(host, spec, ffn_input, shortcut_normed, block):
    prefix = f"{block}.mlp" if isinstance(block, str) else f"model.layers.{block}.mlp"
    tokens = ffn_input.shape[0]
    logits = _f32(shortcut_normed) @ _f32(host[f"{prefix}.gate.weight"]).T
    scores = _sigmoid(logits)
    bias = _f32(host[f"{prefix}.router_biases"])
    keys = scores + bias if spec.router_bias_space == "score" else logits + bias
    order = np.argsort(-keys, axis=-1, kind="stable")[:, : spec.num_experts_per_tok]
    selected = np.take_along_axis(scores, order, axis=-1)
    selected = selected / np.sum(selected, axis=-1, keepdims=True) * np.float32(
        spec.routed_scale
    )
    routed_input = _linear(shortcut_normed, host[f"{prefix}.routed_expert_down_proj.weight"])
    routed_output = np.zeros((tokens, spec.expert_latent_dim), dtype=np.float32)
    for t in range(tokens):
        acc = np.zeros(spec.expert_latent_dim, dtype=np.float32)
        for slot in range(spec.num_experts_per_tok):
            expert = int(order[t, slot])
            w1 = host.expert_matrix(block, "w1", expert)
            w2 = host.expert_matrix(block, "w2", expert)
            hidden = _linear(routed_input[t : t + 1], w1)
            activated = _clamped_relu2(hidden, spec.activation_clamp_scale)
            y = _linear(activated, w2)
            acc += np.float32(selected[t, slot]) * y[0]
        routed_output[t] = acc
    routed_output = _rms_norm(
        _bf16(routed_output),
        host[f"{prefix}.routed_expert_norm.weight"],
        spec.rms_norm_eps,
    )
    routed_output = _linear(
        routed_output, host[f"{prefix}.routed_expert_up_proj.weight"]
    )
    hidden = _linear(ffn_input, host[f"{prefix}.shared_experts.w1.weight"])
    activated = _clamped_relu2(hidden, spec.activation_clamp_scale)
    shared = _linear(activated, host[f"{prefix}.shared_experts.w2.weight"])
    return routed_output, shared


def _mtp_ind(host, spec, ids, target_hidden, positions, *, capacity):
    mtp = spec.mtp
    ids = np.asarray(ids, dtype=np.int64)
    hidden = _bf16(target_hidden)
    embed = _f32(host["model.embed_tokens.weight"])[ids]
    if mtp.norm_strategy == "megatron":
        embed = _rms_norm(embed, host["mtp.norm_e.weight"], spec.rms_norm_eps)
        hidden = _rms_norm(hidden, host["mtp.norm_h.weight"], spec.rms_norm_eps)
    x = _linear(np.concatenate((embed, hidden), axis=-1), host["mtp.linear.weight"])
    prefix = "mtp.layers.0"
    normed = _rms_norm(x, host[f"{prefix}.input_layernorm.weight"], spec.rms_norm_eps)
    attn = _sparse_mqa_ind(
        host,
        spec,
        normed,
        positions,
        prefix=f"{prefix}.self_attn",
        indexer_prefix=f"{prefix}.self_attn.indexer",
        n_heads=spec.num_attention_heads,
        head_dim=spec.head_dim,
        kv_width=spec.kv_width,
        index_n_heads=mtp.dsa_n_heads,
        index_head_dim=mtp.dsa_head_dim,
        index_eps=mtp.dsa_norm_eps,
        index_topk=mtp.dsa_topk,
        capacity=capacity,
    )
    residual = _bf16(x + attn)
    normed_ffn = _rms_norm(
        residual, host[f"{prefix}.post_attention_layernorm.weight"], spec.rms_norm_eps
    )
    if mtp.is_moe:
        shortcut = (
            _rms_norm(x, host[f"{prefix}.mlp.shortcut_norm.weight"], spec.rms_norm_eps)
            if mtp.shortcut_moe
            else normed_ffn
        )
        routed, shared = _latent_moe_ind(host, spec, normed_ffn, shortcut, prefix)
        ffn_out = _bf16(routed + shared)
    else:
        hidden_ffn = _linear(normed_ffn, host[f"{prefix}.mlp.w1.weight"])
        activated = _clamped_relu2(hidden_ffn, spec.activation_clamp_scale)
        ffn_out = _linear(activated, host[f"{prefix}.mlp.w2.weight"])
    final_hidden = _rms_norm(
        _bf16(ffn_out + residual), host["mtp.norm.weight"], spec.rms_norm_eps
    )
    logits = _linear(final_hidden, host["lm_head.weight"], bf16_out=False)
    return logits, final_hidden


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nemochonk-parity")
    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=4)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp / "model", params=params)
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    return spec, host


def test_wide_residual_matches_mistral_fused_formulas(tiny_model):
    spec, host = tiny_model
    ref = NemochonkReference(spec, host, capacity=64)
    rng = np.random.default_rng(7)
    rows = 3
    streams = _bf16(rng.standard_normal((rows, spec.hidden_size * spec.num_residual_streams)) * 0.2)
    update = _bf16(rng.standard_normal((rows, spec.hidden_size)) * 0.2)
    extra = _bf16(rng.standard_normal((rows, spec.hidden_size)) * 0.2)
    prefix = "model.layers.0.attention_wide_residual"
    np.testing.assert_allclose(
        ref._wide_read(streams, prefix, host["model.layers.0.input_layernorm.weight"]),
        _wide_read_ind(host, spec, streams, prefix, host["model.layers.0.input_layernorm.weight"]),
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        ref._wide_write(streams, update, prefix),
        _wide_write_ind(host, spec, streams, update, prefix),
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        ref._wide_write(streams, update, prefix, extra_update=extra),
        _wide_write_ind(host, spec, streams, update, prefix, extra_update=extra),
        atol=1e-6,
        rtol=1e-6,
    )


def test_gdp_matches_mistral_delta_rule_formula(tiny_model):
    spec, host = tiny_model
    ref = NemochonkReference(spec, host, capacity=64)
    rng = np.random.default_rng(11)
    normed = _bf16(rng.standard_normal((5, spec.hidden_size)) * 0.2)
    expected = _gdp_ind(host, spec, normed, 0)
    got = ref._gdp_mixer(normed, 0)
    np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)


def test_router_and_latent_moe_match_mistral_formula(tiny_model):
    spec, host = tiny_model
    ref = NemochonkReference(spec, host, capacity=64)
    rng = np.random.default_rng(13)
    ffn_input = _bf16(rng.standard_normal((4, spec.hidden_size)) * 0.2)
    shortcut = _bf16(rng.standard_normal((4, spec.hidden_size)) * 0.2)
    expected_routed, expected_shared = _latent_moe_ind(host, spec, ffn_input, shortcut, 2)
    got_routed, got_shared = ref._latent_moe_parts(ffn_input, shortcut, 2)
    np.testing.assert_allclose(got_routed, expected_routed, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(got_shared, expected_shared, atol=2e-5, rtol=2e-5)


def test_sparse_indexer_and_mqa_match_mistral_formula(tiny_model):
    spec, host = tiny_model
    ref = NemochonkReference(spec, host, capacity=64)
    rng = np.random.default_rng(17)
    positions = np.arange(10, dtype=np.int64)
    normed = _bf16(rng.standard_normal((10, spec.hidden_size)) * 0.2)
    prefix = "model.layers.2.self_attn"
    expected = _sparse_mqa_ind(
        host,
        spec,
        normed,
        positions,
        prefix=prefix,
        indexer_prefix=f"{prefix}.indexer",
        n_heads=spec.num_attention_heads,
        head_dim=spec.head_dim,
        kv_width=spec.kv_width,
        index_n_heads=spec.index_n_heads,
        index_head_dim=spec.index_head_dim,
        index_eps=spec.indexer_norm_eps,
        index_topk=spec.index_topk,
        capacity=ref.capacity,
    )
    got = ref._sparse_mqa_mixer(normed, 2, positions)
    np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)


def test_mtp_matches_mistral_megatron_shortcut_formula(tiny_model):
    spec, host = tiny_model
    ref = NemochonkReference(spec, host, capacity=64)
    rng = np.random.default_rng(19)
    ids = [3, 4, 5, 6]
    hidden = _bf16(rng.standard_normal((4, spec.hidden_size)) * 0.2)
    positions = np.arange(4, dtype=np.int64)
    expected_logits, expected_hidden = _mtp_ind(
        host, spec, ids, hidden, positions, capacity=ref.capacity
    )
    got_logits, got_hidden = ref.mtp_forward(ids, hidden, positions=positions, return_hidden=True)
    np.testing.assert_allclose(got_logits, expected_logits, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(got_hidden, expected_hidden, atol=2e-5, rtol=2e-5)
