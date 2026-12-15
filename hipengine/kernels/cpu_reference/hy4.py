"""Reference math for the Hy4 Flash text trunk (llama.cpp PR #32517)."""
from __future__ import annotations

import numpy as np


def rms(x: np.ndarray, eps: float, weight=1.0) -> np.ndarray:
    return x * (weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


def rope(x: np.ndarray, position: int | np.ndarray, base: float) -> np.ndarray:
    """Apply adjacent-pair text RoPE to the final axis."""
    angles_per_position = np.power(base, -np.arange(0, x.shape[-1], 2, dtype=np.float64) / x.shape[-1])
    angle = np.asarray(position)[..., None] * angles_per_position
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = x[..., ::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2] = a * c - b * s
    out[..., 1::2] = b * c + a * s
    return out


def engram_delta(streams, projected, gate_weight, gamma, hc_scale):
    eps = float(np.finfo(np.float32).eps)
    keys, value = projected[..., :-1, :], projected[..., -1, :]
    dot = (rms(streams, eps) * rms(keys, eps) * gate_weight).sum(-1) / np.float32(np.sqrt(value.shape[-1]))
    gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
    return rms(value, eps, gamma)[..., None, :] * (gate[..., None] + hc_scale)


def select_experts(logits, bias, k, scale):
    prob = sigmoid(logits)
    ids = np.argsort(-(prob + bias), kind="stable")[:k]
    weights = prob[ids]
    weights = weights * (scale / max(float(weights.sum()), 6.103515625e-5))
    return ids, weights


def pool_key(values, gates, ape, norm, eps):
    logits = gates + ape
    p = np.exp(logits - logits.max(axis=0))
    return rms(np.sum(values * p, axis=0) / p.sum(axis=0), eps, norm)


def selected_positions(position, pool, top_k, pooled, query, weights):
    """Keep the in-progress group and the best completed history groups."""
    complete = position // pool
    take = top_k // pool - 1
    if complete <= take:
        return slice(0, position + 1)
    logits = np.maximum(query @ pooled[:complete].T, 0)
    scores = np.sum(logits * weights[:, None], axis=0)
    chosen = np.argsort(-scores, kind="stable")[:take]
    old = (chosen[:, None] * pool + np.arange(pool)).reshape(-1)
    return np.concatenate((old, np.arange(complete * pool, position + 1)))


def mla_attend(query, keys, latent, sinks, scale):
    """The sink participates in the denominator, with zero value."""
    scores = (query @ keys.T) * scale
    maximum = np.maximum(scores.max(axis=1), sinks)
    p = np.exp(scores - maximum[:, None])
    return (p @ latent) / (p.sum(axis=1) + np.exp(sinks - maximum))[:, None]
