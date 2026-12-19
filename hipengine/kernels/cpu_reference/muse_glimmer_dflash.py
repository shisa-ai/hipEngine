"""NumPy reference for the Muse Glimmer DFlash draft model.

Contract source: the ``dflash`` GGUF metadata, llama.cpp ``src/models/dflash.cpp``
(basic DFlash dual-mode graph), and ``common/speculative.cpp``'s draft-dflash
driver. The drafter is a 5-layer pre-norm decoder (no attention gate, no
post-norms) with:

* **injection mode**: concatenated target residual taps [T, 5*6656] -> fc ->
  enc RMSNorm -> per-layer K/V projections -> K head-norm -> NEOX RoPE -> KV
  cache at the target positions;
* **token mode**: a noise block [anchor, MASK x (block-1)] embedded through the
  *target's* token table (no embedding norm), 5 layers of QK-norm + NEOX RoPE +
  **non-causal** attention over [injected context + whole block], SwiGLU FFN,
  final RMSNorm, and the *target's* lm_head (argmax-equivalent without the
  target's monotone scale/softcap).

Norm weights are the raw HF tensors (the draft conversion applies no folds);
ggml applies them as-is, so this reference does too. RoPE is NEOX (rotate_half)
— the draft keeps HF layout, unlike the target's interleaved NORM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from hipengine.kernels.cpu_reference.dflash2 import (
    candidate_selector_select,
    grouped_dynamic_convolve,
)
from hipengine.kernels.cpu_reference.muse_glimmer import (
    head_rmsnorm,
    rmsnorm,
    silu,
)
from hipengine.loading.gguf import GGUFModelInfo

WeightSource = Callable[[str], np.ndarray]

#: DFlash2 native selector kernel capacities (``kernels/hip_gfx1100/speculative/dflash2.py``).
DFLASH2_SELECTOR_MAX_TOP_K = 16
DFLASH2_SELECTOR_MAX_RANK = 256


@dataclass(frozen=True)
class MuseGlimmerDFlashConfig:
    n_layers: int
    n_embd: int
    n_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    block_size: int
    sliding_window: int
    rope_freq_base: float
    rms_eps: float
    target_layers: tuple[int, ...]
    mask_token_id: int
    conv_kernel_size: int = 0
    conv_group_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    logit_scale: float = 0.0
    final_logit_softcapping: float = 0.0

    @property
    def is_dflash2(self) -> bool:
        return self.selector_top_k > 0 or self.conv_kernel_size > 0

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo, *, mask_token_id: int) -> "MuseGlimmerDFlashConfig":
        md = info.metadata
        if md.get("general.architecture") != "dflash":
            raise ValueError(f"expected dflash architecture, got {md.get('general.architecture')!r}")
        p = "dflash."
        n_embd = int(md[p + "embedding_length"])
        conv_kernel_size = int(md.get(p + "conv_kernel_size", 0) or 0)
        conv_group_size = int(md.get(p + "conv_group_size", 0) or 0)
        selector_rank = int(md.get(p + "selector_rank", 0) or 0)
        selector_top_k = int(md.get(p + "selector_top_k", 0) or 0)
        if (conv_kernel_size > 0) != (conv_group_size > 0):
            raise ValueError("DFlash2 conv_kernel_size and conv_group_size must both be set")
        if conv_kernel_size > 0:
            if conv_kernel_size < 1:
                raise ValueError(f"DFlash2 conv_kernel_size {conv_kernel_size} must be positive")
            if conv_group_size <= 0 or n_embd % conv_group_size:
                raise ValueError(
                    f"DFlash2 conv_group_size {conv_group_size} must divide hidden size {n_embd}"
                )
        if (selector_rank > 0) != (selector_top_k > 0):
            raise ValueError("DFlash2 selector_rank and selector_top_k must both be set")
        if selector_top_k > 0:
            if selector_top_k > DFLASH2_SELECTOR_MAX_TOP_K:
                raise ValueError(
                    f"DFlash2 selector_top_k {selector_top_k} exceeds kernel capacity "
                    f"{DFLASH2_SELECTOR_MAX_TOP_K}"
                )
            if selector_rank > DFLASH2_SELECTOR_MAX_RANK:
                raise ValueError(
                    f"DFlash2 selector_rank {selector_rank} exceeds kernel capacity "
                    f"{DFLASH2_SELECTOR_MAX_RANK}"
                )
        return cls(
            n_layers=int(md[p + "block_count"]),
            n_embd=n_embd,
            n_ff=int(md[p + "feed_forward_length"]),
            n_heads=int(md[p + "attention.head_count"]),
            n_kv_heads=int(md[p + "attention.head_count_kv"]),
            head_dim=int(md[p + "attention.key_length"]),
            block_size=int(md[p + "block_size"]),
            sliding_window=int(md[p + "attention.sliding_window"]),
            rope_freq_base=float(md[p + "rope.freq_base"]),
            rms_eps=float(md[p + "attention.layer_norm_rms_epsilon"]),
            target_layers=tuple(int(v) for v in md[p + "target_layers"]),
            mask_token_id=int(mask_token_id),
            conv_kernel_size=conv_kernel_size,
            conv_group_size=conv_group_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            logit_scale=float(md.get(p + "logit_scale", 0.0) or 0.0),
            final_logit_softcapping=float(md.get(p + "final_logit_softcapping", 0.0) or 0.0),
        )


def rope_tables_neox(
    positions: np.ndarray, head_dim: int, freq_base: float
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float32)
    half = head_dim // 2
    inv_freq = freq_base ** (-np.arange(half, dtype=np.float32) * (2.0 / head_dim))
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=1)
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=1)
    return cos.astype(np.float32), sin.astype(np.float32)


def apply_rope_neox(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """rotate_half over the full head width; x [tokens, heads, head_dim]."""

    x = np.asarray(x, dtype=np.float32)
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    cb, sb = cos[:, None, :half], sin[:, None, :half]
    return np.concatenate([x0 * cb - x1 * sb, x0 * sb + x1 * cb], axis=-1).astype(np.float32)


def inject_features(
    features: np.ndarray,
    positions: np.ndarray,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
    kv_k: list[np.ndarray],
    kv_v: list[np.ndarray],
) -> None:
    """Injection mode: append target-feature-derived K/V at ``positions``.

    ``features`` is [T, n_taps*n_embd], taps concatenated in target_layers
    order. ``kv_k``/``kv_v`` are per-layer lists grown by concatenation (the
    caller keeps them position-ordered).
    """

    cfg = config
    h = np.matmul(features, get("fc.weight").T)
    h = rmsnorm(h, get("enc.output_norm.weight"), cfg.rms_eps)
    cos, sin = rope_tables_neox(positions, cfg.head_dim, cfg.rope_freq_base)
    for il in range(cfg.n_layers):
        p = f"blk.{il}."
        k = np.matmul(h, get(p + "attn_k.weight").T).reshape(-1, cfg.n_kv_heads, cfg.head_dim)
        v = np.matmul(h, get(p + "attn_v.weight").T).reshape(-1, cfg.n_kv_heads, cfg.head_dim)
        k = head_rmsnorm(k, get(p + "attn_k_norm.weight"), cfg.rms_eps)
        k = apply_rope_neox(k, cos, sin)
        kv_k[il] = k if kv_k[il] is None else np.concatenate([kv_k[il], k], axis=0)
        kv_v[il] = v if kv_v[il] is None else np.concatenate([kv_v[il], v], axis=0)


def _dflash2_conv_prepare(
    hidden: np.ndarray,
    get: WeightSource,
    prefix: str,
    cfg: MuseGlimmerDFlashConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """DFlash2 ``GroupedDynamicCausalConv.prepare`` over a draft block."""

    base = get(prefix + "conv_base").astype(np.float32)
    proj = np.matmul(hidden, get(prefix + "conv_proj.weight").T).astype(np.float32)
    groups = cfg.n_embd // cfg.conv_group_size
    dynamic = proj.reshape(hidden.shape[0], 2, cfg.conv_kernel_size, groups)
    convolved = grouped_dynamic_convolve(
        hidden, dynamic[:, 0], base[0], cfg.conv_group_size
    )
    return convolved, dynamic[:, 1]


def _dflash2_conv_finish(
    hidden: np.ndarray,
    dynamic: np.ndarray,
    get: WeightSource,
    prefix: str,
    cfg: MuseGlimmerDFlashConfig,
) -> np.ndarray:
    base = get(prefix + "conv_base").astype(np.float32)
    return grouped_dynamic_convolve(hidden, dynamic, base[1], cfg.conv_group_size)


def draft_block_forward(
    token_ids: Sequence[int],
    positions: np.ndarray,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
    kv_k: list[np.ndarray | None],
    kv_v: list[np.ndarray | None],
    target_embd: np.ndarray,
    target_head: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Run the noise block; return (logits, final_normed_hidden, full_k, full_v)."""

    cfg = config
    ids = np.asarray(token_ids, dtype=np.int64)
    tokens = ids.size
    x = target_embd[ids].astype(np.float32)
    cos, sin = rope_tables_neox(positions, cfg.head_dim, cfg.rope_freq_base)
    n_past = 0 if kv_k[0] is None else kv_k[0].shape[0]
    n_total = n_past + tokens
    # Non-causal over [context + block]; context positions precede the block.
    mask = np.ones((tokens, n_total), dtype=bool)
    use_conv = cfg.conv_kernel_size > 0 and cfg.conv_group_size > 0

    new_k: list[np.ndarray] = []
    new_v: list[np.ndarray] = []
    for il in range(cfg.n_layers):
        p = f"blk.{il}."
        normed = rmsnorm(x, get(p + "attn_norm.weight"), cfg.rms_eps)
        attn_dynamic = None
        if use_conv:
            normed, attn_dynamic = _dflash2_conv_prepare(
                normed, get, p + "attn_", cfg
            )
        q = np.matmul(normed, get(p + "attn_q.weight").T).reshape(tokens, cfg.n_heads, cfg.head_dim)
        k = np.matmul(normed, get(p + "attn_k.weight").T).reshape(tokens, cfg.n_kv_heads, cfg.head_dim)
        v = np.matmul(normed, get(p + "attn_v.weight").T).reshape(tokens, cfg.n_kv_heads, cfg.head_dim)
        q = head_rmsnorm(q, get(p + "attn_q_norm.weight"), cfg.rms_eps)
        k = head_rmsnorm(k, get(p + "attn_k_norm.weight"), cfg.rms_eps)
        q = apply_rope_neox(q, cos, sin)
        k = apply_rope_neox(k, cos, sin)
        full_k = k if kv_k[il] is None else np.concatenate([kv_k[il], k], axis=0)
        full_v = v if kv_v[il] is None else np.concatenate([kv_v[il], v], axis=0)
        new_k.append(full_k)
        new_v.append(full_v)

        group = cfg.n_heads // cfg.n_kv_heads
        kr = np.repeat(full_k, group, axis=1)
        vr = np.repeat(full_v, group, axis=1)
        logits = np.einsum("qhd,khd->hqk", q, kr) * np.float32(cfg.head_dim ** -0.5)
        logits = np.where(mask[None, :, :], logits, np.float32(-np.inf))
        logits = logits - logits.max(axis=-1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=-1, keepdims=True)
        attn = np.einsum("hqk,khd->qhd", w, vr).reshape(tokens, cfg.n_heads * cfg.head_dim)
        attn_out = np.matmul(attn, get(p + "attn_output.weight").T)
        if use_conv:
            attn_out = _dflash2_conv_finish(
                attn_out, attn_dynamic, get, p + "attn_", cfg
            )
        x = (x + attn_out).astype(np.float32)
        normed_ff = rmsnorm(x, get(p + "ffn_norm.weight"), cfg.rms_eps)
        ffn_dynamic = None
        if use_conv:
            normed_ff, ffn_dynamic = _dflash2_conv_prepare(
                normed_ff, get, p + "ffn_", cfg
            )
        gate = np.matmul(normed_ff, get(p + "ffn_gate.weight").T)
        up = np.matmul(normed_ff, get(p + "ffn_up.weight").T)
        ff = np.matmul(silu(gate) * up, get(p + "ffn_down.weight").T)
        if use_conv:
            ff = _dflash2_conv_finish(ff, ffn_dynamic, get, p + "ffn_", cfg)
        x = (x + ff).astype(np.float32)
    x = rmsnorm(x, get("output_norm.weight"), cfg.rms_eps)
    logits = np.matmul(x, target_head.T).astype(np.float32)
    if cfg.logit_scale != 0.0:
        logits = (logits * np.float32(cfg.logit_scale)).astype(np.float32)
    if cfg.final_logit_softcapping > 0.0:
        cap = np.float32(cfg.final_logit_softcapping)
        logits = (np.tanh(logits / cap) * cap).astype(np.float32)
    return logits, x.astype(np.float32), new_k, new_v


def draft_block(
    token_ids: Sequence[int],
    positions: np.ndarray,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
    kv_k: list[np.ndarray | None],
    kv_v: list[np.ndarray | None],
    target_embd: np.ndarray,
    target_head: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Token mode: run the noise block; return (logits, full_k, full_v).

    Attention is non-causal: every block query sees the injected context and
    the whole block. The block's own K/V are appended to the returned caches
    (the caller discards them after drafting — only injected context persists).
    """

    logits, _, new_k, new_v = draft_block_forward(
        token_ids, positions, get, config, kv_k, kv_v, target_embd, target_head
    )
    return logits, new_k, new_v


def selector_lattice(
    logits: np.ndarray,
    normed_hidden: np.ndarray,
    anchor_id: int,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """DFlash2 selector lattice rows and greedy walked draft ids.

    ``logits`` is ``(tokens, vocab)`` raw draft logits; ``normed_hidden`` is
    the final RMSNorm output ``(tokens, n_embd)``. Row 0 of the returned
    lattice is zero (the anchor row); rows 1..tokens-1 pack ``top_k`` candidate
    ids followed by the ``top_k * top_k`` transition scores in predecessor-major
    order. The walked path covers positions 1..tokens-1.
    """

    cfg = config
    logits_arr = np.asarray(logits, dtype=np.float32)
    hidden_arr = np.asarray(normed_hidden, dtype=np.float32)
    top_k = int(cfg.selector_top_k)
    tokens, vocab = logits_arr.shape
    if top_k <= 0 or top_k > vocab:
        raise ValueError(f"selector_top_k {top_k} must be in (0, vocab {vocab}]")
    if hidden_arr.shape != (tokens, cfg.n_embd):
        raise ValueError(
            f"selector hidden {hidden_arr.shape} != {(tokens, cfg.n_embd)}"
        )
    gate = np.matmul(hidden_arr, get("selector_hidden.weight").T).astype(np.float32)
    prev_cb = np.asarray(get("selector_predecessor.weight"), dtype=np.float32)
    next_cb = np.asarray(get("selector_successor.weight"), dtype=np.float32)
    row_used = top_k + top_k * top_k
    if row_used > cfg.n_embd:
        raise ValueError(
            f"selector lattice row {row_used} exceeds hidden size {cfg.n_embd}"
        )
    # Match the native top-16 tie order: thread lane first, then token id.
    ids = np.arange(vocab)
    lane = ids % 256
    candidates = np.stack(
        [np.lexsort((ids, lane, -logits_arr[row]))[:top_k] for row in range(tokens)]
    )
    unary = np.take_along_axis(logits_arr, candidates, axis=1)
    lattice = np.zeros((tokens, cfg.n_embd), dtype=np.float32)
    for pos in range(1, tokens):
        cand_ids = candidates[pos]
        successor = next_cb[cand_ids]  # (top_k, rank)
        if pos == 1:
            predecessor = prev_cb[int(anchor_id)][None, :]  # (1, rank)
        else:
            predecessor = prev_cb[candidates[pos - 1]]  # (top_k, rank)
        cond = predecessor * gate[pos][None, :]
        scores = successor @ cond.T  # (top_k next, n_pred)
        if predecessor.shape[0] == 1:
            scores = np.repeat(scores, top_k, axis=1)
        scores = scores + unary[pos][:, None]
        row = lattice[pos]
        row[:top_k] = cand_ids.astype(np.float32)
        row[top_k:row_used] = scores.T.reshape(-1)
    predecessor_index = 0
    path: list[int] = []
    for pos in range(1, tokens):
        row = lattice[pos]
        begin = top_k + predecessor_index * top_k
        scores = row[begin:begin + top_k]
        predecessor_index = int(np.argmax(scores))
        path.append(int(row[predecessor_index]))
    return lattice, np.asarray(path, dtype=np.int64)


def draft_block_ids(
    token_ids: Sequence[int],
    positions: np.ndarray,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
    kv_k: list[np.ndarray | None],
    kv_v: list[np.ndarray | None],
    target_embd: np.ndarray,
    target_head: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Draft the block's mask rows; return (draft_ids, logits, full_k, full_v).

    DFlash2 configs walk the bilinear selector over positions 1..tokens-1;
    DFlash1 configs return the raw row argmax.
    """

    logits, normed, new_k, new_v = draft_block_forward(
        token_ids, positions, get, config, kv_k, kv_v, target_embd, target_head
    )
    if config.selector_top_k > 0:
        _, path = selector_lattice(logits, normed, int(token_ids[0]), get, config)
        return path, logits, new_k, new_v
    path = np.argmax(logits[1:], axis=1).astype(np.int64)
    return path, logits, new_k, new_v


def selector_path_via_reference(
    logits: np.ndarray,
    normed_hidden: np.ndarray,
    anchor_id: int,
    get: WeightSource,
    config: MuseGlimmerDFlashConfig,
) -> np.ndarray:
    """Walk the selector through the shared DFlash2 CPU reference primitive."""

    hidden = np.asarray(normed_hidden, dtype=np.float32)[1:]
    logits_arr = np.asarray(logits, dtype=np.float32)[1:]
    result = candidate_selector_select(
        hidden[None],
        logits_arr[None],
        np.asarray([int(anchor_id)], dtype=np.int64),
        get("selector_predecessor.weight"),
        get("selector_successor.weight"),
        get("selector_hidden.weight"),
        top_k=config.selector_top_k,
    )
    return result.path[0]


def gguf_weight_source(reader) -> WeightSource:
    def get(name: str) -> np.ndarray:
        return np.ascontiguousarray(reader.dequantize_tensor(name), dtype=np.float32)
    return get


__all__ = [
    "DFLASH2_SELECTOR_MAX_RANK",
    "DFLASH2_SELECTOR_MAX_TOP_K",
    "MuseGlimmerDFlashConfig",
    "apply_rope_neox",
    "draft_block",
    "draft_block_forward",
    "draft_block_ids",
    "gguf_weight_source",
    "inject_features",
    "rope_tables_neox",
    "selector_lattice",
    "selector_path_via_reference",
]