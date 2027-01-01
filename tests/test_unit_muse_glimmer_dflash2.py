"""Unit tier: Muse Glimmer 1.5 DFlash2 config, CPU reference, and BF16 loader.

Hermetic: synthetic metadata and tiny NumPy weights exercise the DFlash2
grouped dynamic conv, selector lattice walk, and the BF16 dense upload layout
without a GPU or model artifact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hipengine.core.dtype import DType
from hipengine.kernels.cpu_reference.muse_glimmer_dflash import (
    MuseGlimmerDFlashConfig,
    _dflash2_conv_finish,
    _dflash2_conv_prepare,
    apply_rope_neox,
    draft_block_forward,
    draft_block_ids,
    rope_tables_neox,
    selector_lattice,
    selector_path_via_reference,
)
from hipengine.loading.gguf import GGUFModelInfo


def _dflash_metadata(*, dflash2: bool = True) -> dict:
    p = "dflash."
    md = {
        "general.architecture": "dflash",
        p + "block_count": 2,
        p + "embedding_length": 32,
        p + "feed_forward_length": 48,
        p + "attention.head_count": 4,
        p + "attention.head_count_kv": 2,
        p + "attention.key_length": 4,
        p + "block_size": 4,
        p + "attention.sliding_window": 8,
        p + "rope.freq_base": 500000.0,
        p + "attention.layer_norm_rms_epsilon": 1e-5,
        p + "target_layers": [0, 1],
    }
    if dflash2:
        md.update(
            {
                p + "conv_kernel_size": 2,
                p + "conv_group_size": 8,
                p + "selector_rank": 8,
                p + "selector_top_k": 3,
            }
        )
    return md


def _config(*, dflash2: bool = True) -> MuseGlimmerDFlashConfig:
    info = GGUFModelInfo(Path("draft.gguf"), 3, 32, _dflash_metadata(dflash2=dflash2), (), 0)
    return MuseGlimmerDFlashConfig.from_gguf_info(info, mask_token_id=19)


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    scale = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x * scale) * np.asarray(weight, dtype=np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _manual_conv(
    hidden: np.ndarray, dynamic: np.ndarray, base: np.ndarray, group_size: int
) -> np.ndarray:
    """Scalar-loop DFlash2 conv oracle (no shared helper imports)."""

    hidden = np.asarray(hidden, dtype=np.float32)
    dynamic = np.asarray(dynamic, dtype=np.float32)
    base = np.asarray(base, dtype=np.float32)
    tokens, width = hidden.shape
    kernel_size = base.shape[0]
    out = np.zeros_like(hidden)
    for tap in range(kernel_size):
        if tap == 0:
            values = hidden
        else:
            values = np.concatenate(
                [np.zeros((tap, width), dtype=np.float32), hidden[: tokens - tap]], axis=0
            )
        coeff = np.repeat(dynamic[:, tap, :], group_size, axis=1)
        weight = base[tap][None, :] + coeff
        out += weight * values
    return out


def _synthetic_weights(cfg: MuseGlimmerDFlashConfig, *, vocab: int = 20, seed: int = 7):
    rng = np.random.default_rng(seed)
    groups = cfg.n_embd // cfg.conv_group_size
    proj_features = 2 * cfg.conv_kernel_size * groups
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    weights: dict[str, np.ndarray] = {
        "output_norm.weight": rng.standard_normal(cfg.n_embd).astype(np.float32),
        "selector_hidden.weight": (rng.standard_normal((cfg.selector_rank, cfg.n_embd)) * 0.1).astype(np.float32),
        "selector_predecessor.weight": (rng.standard_normal((vocab, cfg.selector_rank)) * 0.2).astype(np.float32),
        "selector_successor.weight": (rng.standard_normal((vocab, cfg.selector_rank)) * 0.2).astype(np.float32),
    }
    for layer in range(cfg.n_layers):
        p = f"blk.{layer}."
        weights.update(
            {
                p + "attn_norm.weight": (1.0 + 0.05 * rng.standard_normal(cfg.n_embd)).astype(np.float32),
                p + "ffn_norm.weight": (1.0 + 0.05 * rng.standard_normal(cfg.n_embd)).astype(np.float32),
                p + "attn_q.weight": (rng.standard_normal((q_dim, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "attn_k.weight": (rng.standard_normal((kv_dim, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "attn_v.weight": (rng.standard_normal((kv_dim, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "attn_output.weight": (rng.standard_normal((cfg.n_embd, q_dim)) * 0.05).astype(np.float32),
                p + "attn_q_norm.weight": np.ones(cfg.head_dim, dtype=np.float32),
                p + "attn_k_norm.weight": np.ones(cfg.head_dim, dtype=np.float32),
                p + "ffn_gate.weight": (rng.standard_normal((cfg.n_ff, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "ffn_up.weight": (rng.standard_normal((cfg.n_ff, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "ffn_down.weight": (rng.standard_normal((cfg.n_embd, cfg.n_ff)) * 0.05).astype(np.float32),
                p + "attn_conv_base": (rng.standard_normal((2, cfg.conv_kernel_size, cfg.n_embd)) * 0.1).astype(np.float32),
                p + "attn_conv_proj.weight": (rng.standard_normal((proj_features, cfg.n_embd)) * 0.05).astype(np.float32),
                p + "ffn_conv_base": (rng.standard_normal((2, cfg.conv_kernel_size, cfg.n_embd)) * 0.1).astype(np.float32),
                p + "ffn_conv_proj.weight": (rng.standard_normal((proj_features, cfg.n_embd)) * 0.05).astype(np.float32),
            }
        )
    target_embd = rng.standard_normal((vocab, cfg.n_embd)).astype(np.float32)
    target_head = (rng.standard_normal((vocab, cfg.n_embd)) * 0.1).astype(np.float32)
    return weights, target_embd, target_head


def test_config_reads_dflash2_fields_and_defaults() -> None:
    cfg = _config(dflash2=True)
    assert cfg.is_dflash2
    assert cfg.conv_kernel_size == 2
    assert cfg.conv_group_size == 8
    assert cfg.selector_rank == 8
    assert cfg.selector_top_k == 3
    assert cfg.logit_scale == 0.0
    assert cfg.final_logit_softcapping == 0.0

    plain = _config(dflash2=False)
    assert not plain.is_dflash2
    assert plain.conv_kernel_size == 0
    assert plain.conv_group_size == 0
    assert plain.selector_rank == 0
    assert plain.selector_top_k == 0


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"dflash.conv_group_size": 7}, "must divide hidden size"),
        ({"dflash.selector_top_k": 17}, "exceeds kernel capacity"),
        ({"dflash.selector_rank": 512}, "exceeds kernel capacity"),
        ({"dflash.conv_group_size": 0}, "must both be set"),
        ({"dflash.selector_rank": 0}, "must both be set"),
    ],
)
def test_config_rejects_inconsistent_dflash2_metadata(patch, message) -> None:
    md = _dflash_metadata()
    md.update(patch)
    info = GGUFModelInfo(Path("draft.gguf"), 3, 32, md, (), 0)
    with pytest.raises(ValueError, match=message):
        MuseGlimmerDFlashConfig.from_gguf_info(info, mask_token_id=19)


def test_dflash2_conv_prepare_and_finish_match_scalar_oracle() -> None:
    cfg = _config()
    weights, _, _ = _synthetic_weights(cfg)
    rng = np.random.default_rng(11)
    tokens = 4
    hidden = rng.standard_normal((tokens, cfg.n_embd)).astype(np.float32)
    get = weights.__getitem__
    convolved, dynamic = _dflash2_conv_prepare(hidden, get, "blk.0.attn_", cfg)
    base = weights["blk.0.attn_conv_base"]
    proj = hidden @ weights["blk.0.attn_conv_proj.weight"].T
    groups = cfg.n_embd // cfg.conv_group_size
    dyn_all = proj.reshape(tokens, 2, cfg.conv_kernel_size, groups)
    expected = _manual_conv(hidden, dyn_all[:, 0], base[0], cfg.conv_group_size)
    np.testing.assert_allclose(convolved, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dynamic, dyn_all[:, 1], rtol=1e-5, atol=1e-5)

    finished = _dflash2_conv_finish(hidden, dynamic, get, "blk.0.attn_", cfg)
    expected_finish = _manual_conv(hidden, dyn_all[:, 1], base[1], cfg.conv_group_size)
    np.testing.assert_allclose(finished, expected_finish, rtol=1e-5, atol=1e-5)


def test_draft_block_forward_applies_dflash2_conv_at_both_sublayers() -> None:
    cfg = _config()
    weights, target_embd, target_head = _synthetic_weights(cfg)
    get = weights.__getitem__
    ids = np.asarray([5, 19, 19, 19], dtype=np.int64)
    positions = np.arange(4, dtype=np.int64)
    logits, normed, new_k, new_v = draft_block_forward(
        ids, positions, get, cfg, [None] * cfg.n_layers, [None] * cfg.n_layers,
        target_embd, target_head,
    )
    assert logits.shape == (4, 20)
    assert normed.shape == (4, cfg.n_embd)

    # Independent step-by-step DFlash2 oracle over the same weights.
    x = target_embd[ids].astype(np.float32)
    cos, sin = rope_tables_neox(positions, cfg.head_dim, cfg.rope_freq_base)
    groups = cfg.n_embd // cfg.conv_group_size
    for il in range(cfg.n_layers):
        p = f"blk.{il}."
        normed_attn = _rmsnorm(x, weights[p + "attn_norm.weight"], cfg.rms_eps)
        attn_base = weights[p + "attn_conv_base"]
        attn_proj = normed_attn @ weights[p + "attn_conv_proj.weight"].T
        attn_dyn = attn_proj.reshape(4, 2, cfg.conv_kernel_size, groups)
        normed_attn = _manual_conv(normed_attn, attn_dyn[:, 0], attn_base[0], cfg.conv_group_size)
        q = (normed_attn @ weights[p + "attn_q.weight"].T).reshape(4, cfg.n_heads, cfg.head_dim)
        k = (normed_attn @ weights[p + "attn_k.weight"].T).reshape(4, cfg.n_kv_heads, cfg.head_dim)
        v = (normed_attn @ weights[p + "attn_v.weight"].T).reshape(4, cfg.n_kv_heads, cfg.head_dim)
        q = apply_rope_neox(_rmsnorm(q, weights[p + "attn_q_norm.weight"], cfg.rms_eps), cos, sin)
        k = apply_rope_neox(_rmsnorm(k, weights[p + "attn_k_norm.weight"], cfg.rms_eps), cos, sin)
        group = cfg.n_heads // cfg.n_kv_heads
        kr = np.repeat(k, group, axis=1)
        vr = np.repeat(v, group, axis=1)
        scores = np.einsum("qhd,khd->hqk", q, kr) * np.float32(cfg.head_dim ** -0.5)
        scores = scores - scores.max(axis=-1, keepdims=True)
        weights_attn = np.exp(scores)
        weights_attn /= weights_attn.sum(axis=-1, keepdims=True)
        attn = np.einsum("hqk,khd->qhd", weights_attn, vr).reshape(4, cfg.n_heads * cfg.head_dim)
        attn_out = attn @ weights[p + "attn_output.weight"].T
        attn_out = _manual_conv(attn_out, attn_dyn[:, 1], attn_base[1], cfg.conv_group_size)
        x = (x + attn_out).astype(np.float32)
        normed_ff = _rmsnorm(x, weights[p + "ffn_norm.weight"], cfg.rms_eps)
        ffn_base = weights[p + "ffn_conv_base"]
        ffn_proj = normed_ff @ weights[p + "ffn_conv_proj.weight"].T
        ffn_dyn = ffn_proj.reshape(4, 2, cfg.conv_kernel_size, groups)
        normed_ff = _manual_conv(normed_ff, ffn_dyn[:, 0], ffn_base[0], cfg.conv_group_size)
        gate = normed_ff @ weights[p + "ffn_gate.weight"].T
        up = normed_ff @ weights[p + "ffn_up.weight"].T
        ff = (_silu(gate) * up) @ weights[p + "ffn_down.weight"].T
        ff = _manual_conv(ff, ffn_dyn[:, 1], ffn_base[1], cfg.conv_group_size)
        x = (x + ff).astype(np.float32)
    x = _rmsnorm(x, weights["output_norm.weight"], cfg.rms_eps)
    manual_logits = x @ target_head.T
    np.testing.assert_allclose(normed, x, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(logits, manual_logits, rtol=1e-4, atol=1e-4)


def test_selector_lattice_and_walk_match_reference_primitive() -> None:
    cfg = _config()
    weights, _, _ = _synthetic_weights(cfg)
    get = weights.__getitem__
    rng = np.random.default_rng(23)
    tokens, vocab = 4, 20
    logits = (rng.standard_normal((tokens, vocab)) * 2.0).astype(np.float32)
    normed = rng.standard_normal((tokens, cfg.n_embd)).astype(np.float32)
    anchor = 7

    lattice, path = selector_lattice(logits, normed, anchor, get, cfg)
    assert lattice.shape == (tokens, cfg.n_embd)
    assert np.all(lattice[0] == 0.0)
    assert path.shape == (tokens - 1,)
    ref_path = selector_path_via_reference(logits, normed, anchor, get, cfg)
    np.testing.assert_array_equal(path, ref_path)

    # Recompute each lattice row and the walk directly from the formula.
    top_k = cfg.selector_top_k
    gate = normed @ weights["selector_hidden.weight"].T
    candidates = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    prev_cb = weights["selector_predecessor.weight"]
    next_cb = weights["selector_successor.weight"]
    walked = []
    pred_index = 0
    for pos in range(1, tokens):
        cand = candidates[pos]
        unary = logits[pos, cand]
        succ = next_cb[cand]
        pred_ids = [anchor] if pos == 1 else list(candidates[pos - 1])
        expected_scores = np.zeros((top_k, len(pred_ids)), dtype=np.float32)
        for p_idx, pred_id in enumerate(pred_ids):
            cond = prev_cb[pred_id] * gate[pos]
            expected_scores[:, p_idx] = succ @ cond + unary
        if len(pred_ids) == 1:
            expected_scores = np.repeat(expected_scores, top_k, axis=1)
        row = lattice[pos]
        np.testing.assert_array_equal(row[:top_k].astype(np.int64), cand)
        np.testing.assert_allclose(
            row[top_k:top_k + top_k * top_k],
            expected_scores.T.reshape(-1),
            rtol=1e-5,
            atol=1e-5,
        )
        scores = row[top_k + pred_index * top_k:top_k + (pred_index + 1) * top_k]
        pred_index = int(np.argmax(scores))
        walked.append(int(row[pred_index]))
    np.testing.assert_array_equal(path, np.asarray(walked, dtype=np.int64))


def test_draft_block_ids_uses_selector_and_plain_argmax_fallback() -> None:
    cfg = _config()
    weights, target_embd, target_head = _synthetic_weights(cfg)
    get = weights.__getitem__
    ids = np.asarray([5, 19, 19, 19], dtype=np.int64)
    positions = np.arange(4, dtype=np.int64)
    logits, normed, _, _ = draft_block_forward(
        ids, positions, get, cfg, [None] * cfg.n_layers, [None] * cfg.n_layers,
        target_embd, target_head,
    )
    path, path_logits, _, _ = draft_block_ids(
        ids, positions, get, cfg, [None] * cfg.n_layers, [None] * cfg.n_layers,
        target_embd, target_head,
    )
    np.testing.assert_array_equal(path_logits, logits)
    _, expected_path = selector_lattice(logits, normed, int(ids[0]), get, cfg)
    np.testing.assert_array_equal(path, expected_path)

    plain = MuseGlimmerDFlashConfig(
        n_layers=cfg.n_layers, n_embd=cfg.n_embd, n_ff=cfg.n_ff, n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads, head_dim=cfg.head_dim, block_size=cfg.block_size,
        sliding_window=cfg.sliding_window, rope_freq_base=cfg.rope_freq_base,
        rms_eps=cfg.rms_eps, target_layers=cfg.target_layers, mask_token_id=cfg.mask_token_id,
    )
    plain_path, plain_logits, _, _ = draft_block_ids(
        ids, positions, get, plain, [None] * plain.n_layers, [None] * plain.n_layers,
        target_embd, target_head,
    )
    np.testing.assert_array_equal(plain_path, np.argmax(plain_logits[1:], axis=1))


def test_dflash2_drafter_init_allocates_and_releases() -> None:
    from types import SimpleNamespace

    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

    cfg = _config()
    weights, _, _ = _synthetic_weights(cfg)
    bf16_names = {
        name for name in weights
        if name.endswith("conv_proj.weight") or name.startswith("selector_")
    }

    def to_bf16_bits(x: np.ndarray) -> np.ndarray:
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        lsb = (bits >> 16) & 1
        return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)

    tensors = []
    data = {}
    for name, arr in weights.items():
        if name in bf16_names:
            data[name] = to_bf16_bits(arr)
            tensors.append(SimpleNamespace(name=name, ggml_type_name="BF16"))
        else:
            data[name] = np.ascontiguousarray(arr, dtype=np.float32)
            tensors.append(SimpleNamespace(name=name, ggml_type_name="F32"))
    reader = SimpleNamespace(
        info=SimpleNamespace(tensors=tuple(tensors)),
        tensor_data=lambda name: data[name],
    )

    class Runtime:
        def __init__(self):
            self.live: set[int] = set()
            self.next_ptr = 0x10000

        def malloc(self, nbytes):
            ptr = self.next_ptr
            self.next_ptr += 0x10000
            self.live.add(ptr)
            return ptr

        def free(self, ptr):
            self.live.remove(ptr)

        def memcpy(self, dst, src, nbytes, kind):
            assert dst in self.live

    runtime = Runtime()
    drafter = MuseGlimmerDFlashDrafter(
        reader, cfg,
        target_weights=SimpleNamespace(config=SimpleNamespace(vocab_size=20)),
        backend="hip_gfx1151", max_context=8, runtime=runtime,
    )
    assert drafter._inj_feat.nbytes == 8 * len(cfg.target_layers) * cfg.n_embd * 2
    assert drafter.q_rope.nbytes == cfg.block_size * cfg.n_heads * cfg.head_dim * 2
    assert drafter.q_rope.ptr != drafter.q_bf16.ptr
    assert not hasattr(drafter, '_inj_dummy_q')
    with pytest.raises(ValueError, match='contiguous'):
        drafter.inject_staged(1, 1)
    with pytest.raises(ValueError, match='overflow'):
        drafter.inject_staged(9, 0)
    assert drafter._conv_features == 16
    assert drafter.conv_dyn is not None and drafter.conv_out is not None
    assert drafter.topk_ids is not None and drafter.selector_path is not None
    assert runtime.live
    drafter.close()
    assert runtime.live == set()


@pytest.mark.parametrize('fail', [False, True])
def test_injection_publishes_only_completed_rows_after_slide(monkeypatch, fail):
    from types import SimpleNamespace
    from hipengine.runtime import muse_glimmer_dflash as module

    d = object.__new__(module.MuseGlimmerDFlashDrafter)
    d.config = cfg = _config()
    d.max_context, d._kv_capacity, d._kv_start, d._ctx_len = 120, 48, 51, 80
    d._inj_hidden, d._inj_normed, d._inj_k_bf16, d._inj_v_bf16, d.cos_table, d.sin_table = (
        SimpleNamespace(ptr=i) for i in range(1, 7)
    )
    d._kv = [(SimpleNamespace(ptr=i * 4096), SimpleNamespace(ptr=i * 4096 + 2048))
             for i in range(1, cfg.n_layers + 1)]
    d._ptr = lambda name: 31
    d._inject_features = d._inject_linear = lambda *args: None
    monkeypatch.setattr(module, 'gemma4_rmsnorm_f32w_bf16', lambda *args, **kw: None)
    events = []

    def append(*args, **kw):
        assert kw['n_q_heads'] == 0 and kw['position_offset'] == 80 and kw['tokens'] == 3
        offset = (80 - 51) * cfg.n_kv_heads * cfg.head_dim * 2
        assert args[-2:] == tuple(buf.ptr + offset for buf in d._kv[len(events)])
        events.append('append')

    def synchronize(stream):
        assert stream == 0 and d.context_length == 80
        events.append('sync')
        if fail:
            raise RuntimeError('asynchronous append failure')

    d._append_kv = append
    d.runtime = SimpleNamespace(stream_synchronize=synchronize)
    if fail:
        with pytest.raises(RuntimeError, match='append failure'):
            d.inject_staged(3, 80)
        assert d.context_length == 80
    else:
        d.inject_staged(3, 80)
        assert d.context_length == 83
    assert events == ['append'] * cfg.n_layers + ['sync']


def test_failed_key_launch_retires_value_writes_without_publication(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from hipengine.runtime import muse_glimmer_dflash as module

    d = object.__new__(module.MuseGlimmerDFlashDrafter)
    d.config, d.runtime = _config(), Mock()
    d.max_context, d._kv_capacity, d._kv_start, d._ctx_len = 120, 48, 51, 80
    d._inj_hidden, d._inj_normed, d._inj_k_bf16, d._inj_v_bf16, d.cos_table, d.sin_table = (
        SimpleNamespace(ptr=i) for i in range(1, 7)
    )
    d._kv = [(Mock(ptr=100), Mock(ptr=200)) for _ in range(d.config.n_layers)]
    d._inject_features, d._ptr, d._weight, d._append_kv = Mock(), Mock(return_value=3), Mock(), Mock()
    monkeypatch.setattr(module, 'gemma4_rmsnorm_f32w_bf16', Mock())
    d._inject_batch = Mock(side_effect=RuntimeError('key launch failed'))
    with pytest.raises(RuntimeError, match='key launch failed'):
        d.inject_staged(3, 80, verifier=Mock())
    d.runtime.stream_synchronize.assert_called_once_with(0)
    assert d.context_length == 80


@pytest.mark.parametrize('start,rows,queries', [(-1, 16, 0), (49, 16, 32), (1, 0, 0), (0, 1, -1)])
def test_draft_rope_rejects_invalid_extent_before_launch(start, rows, queries):
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_draft_rope_kv_append,
    )

    with pytest.raises(ValueError):
        muse_glimmer_draft_rope_kv_append(
            1 if queries else 0, 2, 3, 4 if queries else 0, 5, 6, 7, 8 if queries else 0, 9, 10,
            eps=1e-6, n_q_heads=queries, n_kv_heads=8, head_dim=128,
            position_offset=start, tokens=rows, max_positions=64,
        )


def test_draft_counts_cover_one_request() -> None:
    from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider, _CycleCounters

    made, total = _CycleCounters(draft_forwards=4, lookup_forwards=2, proposed=24, accepted=18), _CycleCounters(proposed=7)
    assert MuseGlimmerDFlashTextProvider._draft_counts(made, 25) == {
        "cycles": 6, "generated_draft_tokens": 24, "accepted_draft_tokens": 18, "mtp_output_tokens": 25}
    assert MuseGlimmerDFlashTextProvider._draft_counts(made, 9)["accepted_draft_tokens"] == 9
    total.add(made)
    assert (total.proposed, total.accepted, total.draft_forwards) == (31, 18, 4)


@pytest.mark.parametrize('limit,stops,visible', [(3, (), 2), (6, (ord('x'),), 1)])
def test_fast_tree_reports_only_visible_drafts_and_request_launches(monkeypatch, tmp_path, limit, stops, visible):
    from types import SimpleNamespace
    from tests.support.speculative_contract import muse, request_for

    case = muse(monkeypatch, tmp_path)
    provider = case.provider
    session = case.generator._ensure_session()
    provider.adaptive_depth = True
    provider._dcfg.block_size, provider._dcfg.selector_top_k = 16, 2
    session._int8_verify = object()
    session.can_verify_tree = lambda *args: True
    session.verify_launches = {'pm4': 7}
    session.verify_graph_stats = lambda start: {'launches': {'pm4': session.verify_launches['pm4'] - start['pm4']}}
    provider._drafter.select_tree = None
    provider._drafter.draft_block_edges = lambda *args, **kwargs: (
        np.tile([ord('x'), ord('y')], (15, 1)), np.zeros((15, 2, 2)))

    def verify(tree, *args):
        assert len(tree.tokens) == 16
        session.verify_launches['pm4'] += 1
        return SimpleNamespace(accepted_tokens=(tuple(b'xxx'),), next_tokens=(ord('y'),))

    session.verify_tree_greedy = verify
    provider._drafter.inject_staged = lambda n, start, **kwargs: provider._drafter.truncate(start + n)
    req = request_for(max_tokens=limit, stop_token_ids=stops, ignore_eos=True)
    for _ in range(2):
        output = case.generate(req)
        assert output.generated_token_ids[1:] == (ord('x'),) * visible
        diagnostics = output.telemetry.diagnostics
        assert diagnostics['verify_graph']['launches'] == {'pm4': 1}
        assert diagnostics['specdec2_mtp2'] == {
            'cycles': 1, 'generated_draft_tokens': 15, 'accepted_draft_tokens': visible,
            'mtp_output_tokens': visible + 1,
        }


@pytest.mark.parametrize('limit', [2, 3, 9])
def test_int8_requests_draw_every_token_including_a_lone_last_one(monkeypatch, tmp_path, limit):
    """The last token has no draft to check, and a sampled request must still draw it."""
    from contextlib import nullcontext
    from tests.support.speculative_contract import muse, request_for

    case = muse(monkeypatch, tmp_path)
    session, drafter = case.generator._ensure_session(), case.provider._drafter
    case.provider._dcfg.block_size, case.provider._dcfg.selector_top_k = 16, 2
    session.can_verify_tree = lambda *args: True
    session.verify_launches, session.verify_graph_stats = {}, lambda start: {}
    session.uniform_verification = lambda variant: nullcontext()
    draft = drafter.draft_block_ids
    drafter.draft_block_ids = lambda block, **kwargs: draft(block)
    drafter.draft_block_edges = lambda *args, **kwargs: pytest.fail('draws are checked as a chain')
    drafter.reset = lambda: None
    request = request_for(max_tokens=limit, temperature=1.5, seed=11, ignore_eos=True)
    exact = case.generate(request)
    case.generator.uniform_verify_variant = case.generator.sampled_verify_variant = 'int8'
    session._int8_verify = object()
    output = case.generate(request)
    assert output.generated_token_ids == exact.generated_token_ids
    assert output.finish_details == exact.finish_details
    assert 'uniform_int8' in output.telemetry.decode_state.execution_path


def test_nonuniform_target_reports_exact_verification_on_a_fast_load(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from tests.support.speculative_contract import muse, request_for
    from hipengine.generation import muse_glimmer_gguf as module

    case = muse(monkeypatch, tmp_path)
    gen = case.generator
    session = gen._ensure_session()
    del gen._ensure_session  # Exercise the real lazy loader on the first request.
    gen.model_path = 'test.gguf'
    gen.uniform_verify_variant = gen.sampled_verify_variant = 'uniform_int8_bf16'
    weight = SimpleNamespace(spec=SimpleNamespace(uniform_t16=False))
    loaded = SimpleNamespace(compact_uniform=True, weights={'projection': weight})
    monkeypatch.setattr(module, 'GGUFReader', lambda _: None)
    monkeypatch.setattr(module, 'materialize_muse_glimmer_weights', lambda *a, **kw: loaded)
    monkeypatch.setattr(module, 'MuseGlimmerResidentSession', lambda *a, **kw: session)
    output = case.generate(request_for(max_tokens=9))
    assert 'uniform_int8' not in output.telemetry.decode_state.execution_path
    assert 'no uniform Q4_K' in output.telemetry.diagnostics['verify_fallback']
    assert case.provider.capabilities()['exactness_mode'] == 'target_corrected'
    assert case.provider.counters.draft_forwards > 0
    assert gen.uniform_verify_variant is None and gen.sampled_verify_variant is None


@pytest.mark.parametrize('integer', [False, True])
@pytest.mark.parametrize('depth', [1, 4, 7, 15])
def test_configured_depth_bounds_muse_drafts_and_copies(monkeypatch, tmp_path, integer, depth):
    from tests.support.speculative_contract import muse, request_for

    case = muse(monkeypatch, tmp_path)
    provider, session = case.provider, case.generator._ensure_session()
    case.generator.speculative_candidate_budget_is_default = False
    case.generator.uniform_verify_variant = 'uniform_int8_bf16' if integer else None
    provider.candidate_budget = depth
    provider._dcfg.block_size, provider._dcfg.selector_top_k = 16, 2
    provider._dcfg.is_dflash2 = True
    assert provider.capabilities()['candidate_budget'] == depth
    assert not provider.capabilities()['tree_supported']
    if integer:
        from contextlib import nullcontext
        session._int8_verify = object()
        session.uniform_verification = lambda variant: nullcontext()
        session.verify_launches = {}
        session.verify_graph_stats = lambda start: {}
    seen = []
    # A unique continuation leaves room for the whole copy after each match.
    prompt = tuple(range(32, 128))

    def read(ids, *args, **kwargs):
        yield len(ids)
        return np.eye(1, 256, prompt[0])[0], None

    session.prefill_with_taps_steps = read
    session.verify_greedy_with_taps = lambda ids, *a, **kw: ([t + 1 for t in ids], np.zeros((len(ids), 1)))

    def propose(block, **kwargs):
        seen.append(len(block) - 1)
        start = 0 if block[0] == prompt[-1] else prompt.index(block[0]) + 1
        return list(prompt[start:start + seen[-1]])

    provider._drafter.draft_block_ids = propose
    output = case.generate(request_for(prompt=prompt, max_tokens=80, ignore_eos=True))
    assert output.generated_token_ids == prompt[:80]
    assert seen and set(seen) == {depth}
    assert provider.counters.lookup_forwards > 0
    counts = output.telemetry.diagnostics['specdec2_mtp2']
    assert counts['generated_draft_tokens'] == counts['cycles'] * depth


def test_upload_glimmer_tensor_bf16_uses_dense_bf16_layout() -> None:
    from hipengine.loading.materialize import DeviceWeightMap
    from hipengine.loading.muse_glimmer_gguf import upload_glimmer_tensor

    class Runtime:
        def __init__(self):
            self.live: set[int] = set()
            self.next_ptr = 0x10000

        def malloc(self, nbytes):
            ptr = self.next_ptr
            self.next_ptr += 0x10000
            self.live.add(ptr)
            return ptr

        def free(self, ptr):
            self.live.remove(ptr)

        def memcpy(self, dst, src, nbytes, kind):
            assert dst in self.live

    runtime = Runtime()
    raw = np.arange(32, dtype=np.uint16).reshape(4, 8)
    weight, allocs = upload_glimmer_tensor(
        "selector_hidden.weight", raw, "BF16", backend="hip_gfx1151", runtime=runtime
    )
    assert weight.spec.layout == "dense_bf16"
    assert weight.spec.quant_key == "bf16"
    alloc = weight.allocation("raw")
    assert alloc.tensor.dtype == DType.BF16
    assert tuple(alloc.tensor.shape) == (4, 8)
    assert alloc.buffer.nbytes == raw.nbytes
    DeviceWeightMap(tensors=dict(allocs)).free(runtime=runtime)
    assert runtime.live == set()
