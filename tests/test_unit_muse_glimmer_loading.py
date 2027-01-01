"""Unit tier: Muse Glimmer GGUF loading, tensor map, and RoPE row permutation.

Hermetic (no GPU, no artifact): synthetic metadata exercises the loader's
capability checks, and the NORM->NEOX row permutation is pinned against the
CPU reference's interleaved rotation, which the llama.cpp oracle already validated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.muse_glimmer import (
    MuseGlimmerConfig,
    apply_rope_interleaved,
    rope_tables,
)
from hipengine.loading.gguf import GGUFModelInfo, GGUFTensorInfo
from hipengine.loading.muse_glimmer_gguf import (
    config_from_gguf_info,
    norm_to_neox_row_permutation,
    required_tensor_names,
    validate_tensor_map,
)


def _metadata(n_layers: int = 2) -> dict:
    p = "muse-glimmer."
    return {
        "general.architecture": "muse-glimmer",
        p + "block_count": n_layers,
        p + "embedding_length": 32,
        p + "feed_forward_length": 96,
        p + "attention.head_count": 4,
        p + "attention.head_count_kv": 2,
        p + "attention.key_length": 8,
        p + "rope.freq_base": 500000.0,
        p + "attention.layer_norm_rms_epsilon": 1e-5,
        p + "attention.sliding_window": 16,
        p + "attention.sliding_window_pattern": [True, False][:n_layers],
        p + "logit_scale": 0.25,
        p + "final_logit_softcapping": 20.0,
        p + "context_length": 128,
    }


def _tensor(name: str, shape: tuple[int, ...], type_name: str = "F32") -> GGUFTensorInfo:
    n = int(np.prod(shape))
    return GGUFTensorInfo(
        name=name, shape=shape, ggml_shape=tuple(reversed(shape)),
        ggml_type=0, ggml_type_name=type_name, n_elements=n,
        nbytes=n * 4, offset=0, data_offset=0, byte_shape=shape,
    )


def _info(n_layers: int = 2, *, vocab: int = 64) -> GGUFModelInfo:
    md = _metadata(n_layers)
    cfg = MuseGlimmerConfig.from_gguf_info(
        GGUFModelInfo(Path("x.gguf"), 3, 32, md, (), 0), vocab_size=vocab
    )
    tensors = [
        _tensor("token_embd.weight", (vocab, cfg.n_embd), "Q4_K"),
        _tensor("output_norm.weight", (cfg.n_embd,)),
        _tensor("output.weight", (vocab, cfg.n_embd), "Q5_K"),
    ]
    for layer in range(n_layers):
        p = f"blk.{layer}."
        d, nh, nkv = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
        tensors += [
            _tensor(p + "attn_norm.weight", (cfg.n_embd,)),
            _tensor(p + "attn_q.weight", (nh * d, cfg.n_embd), "Q4_K"),
            _tensor(p + "attn_k.weight", (nkv * d, cfg.n_embd), "Q4_K"),
            _tensor(p + "attn_v.weight", (nkv * d, cfg.n_embd), "Q4_K"),
            _tensor(p + "attn_gate.weight", (nh * d, cfg.n_embd), "Q4_K"),
            _tensor(p + "attn_q_norm.weight", (d,)),
            _tensor(p + "attn_k_norm.weight", (d,)),
            _tensor(p + "attn_output.weight", (cfg.n_embd, nh * d), "Q4_K"),
            _tensor(p + "post_attention_norm.weight", (cfg.n_embd,)),
            _tensor(p + "ffn_norm.weight", (cfg.n_embd,)),
            _tensor(p + "ffn_gate.weight", (cfg.n_ff, cfg.n_embd), "Q4_K"),
            _tensor(p + "ffn_up.weight", (cfg.n_ff, cfg.n_embd), "Q4_K"),
            _tensor(p + "ffn_down.weight", (cfg.n_embd, cfg.n_ff), "Q6_K"),
            _tensor(p + "post_ffw_norm.weight", (cfg.n_embd,)),
        ]
    return GGUFModelInfo(Path("x.gguf"), 3, 32, md, tuple(tensors), 0)


def test_config_from_metadata() -> None:
    cfg = config_from_gguf_info(_info())
    assert cfg.n_layers == 2
    assert cfg.swa_pattern == (True, False)
    assert cfg.vocab_size == 64
    assert cfg.logit_scale == 0.25
    assert cfg.final_logit_softcapping == 20.0
    assert cfg.post_norm_eps == 1e-8


def test_validate_tensor_map_accepts_complete_map() -> None:
    info = _info()
    validate_tensor_map(info, config_from_gguf_info(info))
    assert len(required_tensor_names(config_from_gguf_info(info))) == len(info.tensors)


def test_validate_tensor_map_names_missing_tensor() -> None:
    info = _info()
    tensors = tuple(t for t in info.tensors if t.name != "blk.1.ffn_down.weight")
    broken = GGUFModelInfo(info.path, 3, 32, info.metadata, tensors, 0)
    with pytest.raises(ValueError, match="blk.1.ffn_down.weight"):
        validate_tensor_map(broken, config_from_gguf_info(info))


def test_validate_tensor_map_names_shape_miss() -> None:
    info = _info()
    tensors = tuple(
        _tensor(t.name, (7, 7), t.ggml_type_name) if t.name == "blk.0.attn_k.weight" else t
        for t in info.tensors
    )
    broken = GGUFModelInfo(info.path, 3, 32, info.metadata, tensors, 0)
    with pytest.raises(ValueError, match="blk.0.attn_k.weight.*shape"):
        validate_tensor_map(broken, config_from_gguf_info(info))


def test_permutation_is_bijective() -> None:
    perm = norm_to_neox_row_permutation(4, 8)
    assert sorted(perm.tolist()) == list(range(32))


def test_neox_on_permuted_rows_equals_interleaved_reference() -> None:
    """The load-time transform's contract: NEOX rotation on permuted Q/K rows,
    un-permuted back, equals the ggml NORM interleaved rotation bit-for-bit
    (up to f32 rounding of the two table constructions)."""

    rng = np.random.default_rng(7)
    n_heads, d, tokens = 5, 16, 4
    perm = norm_to_neox_row_permutation(n_heads, d)
    inv = np.argsort(perm)
    x = rng.standard_normal((tokens, n_heads, d)).astype(np.float32)
    positions = np.array([0, 3, 11, 127], dtype=np.int64)
    cos_i, sin_i = rope_tables(positions, d, 500000.0)
    reference = apply_rope_interleaved(x, cos_i, sin_i)

    xp = x.reshape(tokens, n_heads * d)[:, perm].reshape(tokens, n_heads, d)
    half = d // 2
    cb = np.concatenate([cos_i, cos_i], axis=1)[:, None, :half]
    sb = np.concatenate([sin_i, sin_i], axis=1)[:, None, :half]
    x0, x1 = xp[..., :half], xp[..., half:]
    neox = np.concatenate([x0 * cb - x1 * sb, x0 * sb + x1 * cb], axis=-1)
    back = neox.reshape(tokens, n_heads * d)[:, inv].reshape(tokens, n_heads, d)
    assert np.max(np.abs(back - reference)) < 2e-6


def test_permuted_quantized_rows_preserve_row_bytes() -> None:
    """Row reorder of block-quantized storage is a pure gather: every output
    row is byte-identical to its source row (no requantization)."""

    rng = np.random.default_rng(3)
    n_heads, d, row_bytes = 2, 8, 144
    raw = rng.integers(0, 256, size=(n_heads * d, row_bytes), dtype=np.uint8)
    perm = norm_to_neox_row_permutation(n_heads, d)
    permuted = raw[perm]
    for dst, src in enumerate(perm):
        assert np.array_equal(permuted[dst], raw[src])

def test_context_beyond_trained_positions_runs_with_a_warning(caplog) -> None:
    from types import SimpleNamespace

    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    owner = SimpleNamespace(_declared_context=lambda: 131072)
    with caplog.at_level("WARNING"):
        assert MuseGlimmerGGUFGenerator._validate_context(owner, 131072) == 131072
    assert not caplog.records
    with caplog.at_level("WARNING"):
        assert MuseGlimmerGGUFGenerator._validate_context(owner, 262144) == 262144
    assert "trained 131072" in caplog.text
    with pytest.raises(ValueError):
        MuseGlimmerGGUFGenerator._validate_context(owner, 0)


@pytest.mark.parametrize('draft, fast, compact', [
    (False, False, False), (False, True, False), (True, False, False), (True, True, True),
])
def test_compact_layout_requires_attached_integer_draft(monkeypatch, draft, fast, compact):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from hipengine.generation import muse_glimmer_gguf as module

    owner = object.__new__(module.MuseGlimmerGGUFGenerator)
    owner._session = None
    owner._speculative_provider = object() if draft else None
    owner.uniform_verify_variant = 'uniform_int8_bf16' if fast else None
    owner.model_path, owner.backend, owner.context_length = 'test.gguf', 'hip_gfx1100', 128
    owner._reuse = SimpleNamespace()
    load = Mock()
    load.return_value.compact_uniform = compact
    load.return_value.weights = {'projection': SimpleNamespace(spec=SimpleNamespace(uniform_t16=compact))}
    monkeypatch.setattr(module, 'GGUFReader', Mock())
    monkeypatch.setattr(module, 'materialize_muse_glimmer_weights', load)
    monkeypatch.setattr(module, 'MuseGlimmerResidentSession', Mock())
    assert owner._ensure_session() is owner._ensure_session()
    assert load.call_count == 1 and load.call_args.kwargs['compact_uniform'] is compact
    assert bool(owner.uniform_verify_variant) == fast and not owner.verify_fallback


@pytest.mark.parametrize('ggml, quant, type_size', [
    ('IQ3_S', 'gguf_iq3_s', 110),
    ('IQ3_XXS', 'gguf_iq3_xxs', 98),
    ('IQ2_S', 'gguf_iq2_s', 82),
    ('IQ2_XS', 'gguf_iq2_xs', 74),
    ('IQ4_XS', 'gguf_iq4_xs', 136),
    ('IQ4_NL', 'gguf_iq4_nl', 18),
    ('Q3_K', 'gguf_q3_k', 110),
    ('IQ2_XXS', 'gguf_iq2_xxs', 66),
    ('IQ1_M', 'gguf_iq1_m', 56),
])
def test_iq_raw_upload_is_row_permuted_byte_gather(monkeypatch, ggml, quant, type_size):
    """Ora GGUF IQ types upload raw; the Q/K row permutation is a byte gather."""
    from hipengine.loading import muse_glimmer_gguf as loader

    raw = np.arange(4 * 2 * type_size, dtype=np.uint8).reshape(4, 2 * type_size)
    perm = np.array([3, 1, 0, 2])
    uploads = []

    def upload(name, data, *args, **kwargs):
        uploads.append(np.array(data, copy=True))
        return object()

    monkeypatch.setattr(loader, 'load_host_array_to_device_as_dtype', upload)
    weight, allocations = loader.upload_glimmer_tensor(
        'proj', raw, ggml, backend='hip_gfx1100', runtime=object(), row_perm=perm,
    )
    assert weight.spec.layout == loader.LAYOUT_RAW_GGUF
    assert weight.spec.quant_key == quant
    assert set(allocations) == {'raw'}
    np.testing.assert_array_equal(uploads[0], raw[perm])


@pytest.mark.parametrize('compact, mixed, wide', [
    (True, False, False), (True, True, False), (False, False, False), (True, False, True),
])
def test_uniform_upload_selects_one_compatible_layout(monkeypatch, compact, mixed, wide):
    from hipengine.loading import muse_glimmer_gguf as loader
    from hipengine.quant.gguf_q4_k import repack_gguf_q4_k_tile16
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA, try_pack_uniform_wmma

    raw = np.zeros((32, 2, 144), dtype=np.uint8)
    raw[:, :, 16:] = np.arange(32, dtype=np.uint8)[:, None, None]
    if mixed:
        raw[-1, -1, 15] = 1
    if wide:
        from hipengine.quant.gguf_q4_k import _pack_q4_k_scale_min

        raw[-1, -1, :4] = np.array([.5, .125], dtype='<f2').view('u1')
        raw[-1, -1, 4:16] = _pack_q4_k_scale_min(*(np.full(8, 35, np.uint8) for _ in range(2)))
    raw = raw.reshape(32, -1)
    perm = norm_to_neox_row_permutation(2, 16)
    uploads = []

    def upload(name, data, *args, **kwargs):
        uploads.append(data)
        return object()

    monkeypatch.setattr(loader, 'load_host_array_to_device_as_dtype', upload)
    weight, allocations = loader.upload_glimmer_tensor(
        'proj', raw, 'Q4_K', backend='hip_gfx1100', runtime=object(), row_perm=perm,
        compact_uniform=compact,
    )
    assert len(uploads) == 1 and set(allocations) == {'tiles'}
    assert weight.spec.uniform_t16 is not mixed
    expected = raw[perm][None]
    if compact and not mixed and not wide:
        assert weight.spec.layout == weight.spec.quant_key == UNIFORM_WMMA
        np.testing.assert_array_equal(uploads[0], try_pack_uniform_wmma(expected))
    else:
        assert weight.spec.layout == weight.spec.quant_key == loader.LAYOUT_GGUF_Q4_K_T16
        np.testing.assert_array_equal(uploads[0], repack_gguf_q4_k_tile16(expected).tiles)


@pytest.mark.parametrize("owner", ["target", "drafter"])
@pytest.mark.parametrize("fail_upload", [False, True])
def test_weight_owner_releases_each_tensor_allocation(owner, fail_upload):
    from dataclasses import replace
    from types import SimpleNamespace

    from hipengine.kernels.cpu_reference.muse_glimmer_dflash import MuseGlimmerDFlashConfig
    from hipengine.loading.muse_glimmer_gguf import materialize_muse_glimmer_weights
    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

    info = _info(n_layers=1)
    info = replace(info, tensors=tuple(_tensor(t.name, t.shape) for t in info.tensors))
    reader = SimpleNamespace(
        info=info, tensor_info=info.tensor,
        tensor_data=lambda name: np.zeros(info.tensor(name).shape, dtype=np.float32),
    )

    class Runtime:
        def __init__(self):
            self.attempts = 0
            self.live = set()

        def malloc(self, nbytes):
            self.attempts += 1
            if fail_upload and self.attempts == 3:
                raise MemoryError("injected upload allocation failure")
            ptr = self.attempts * 0x10000
            self.live.add(ptr)
            return ptr

        def free(self, ptr):
            self.live.remove(ptr)

        def memcpy(self, dst, src, nbytes, kind):
            assert dst in self.live

    runtime = Runtime()

    def load():
        if owner == "target":
            weights = materialize_muse_glimmer_weights(
                reader, backend="hip_gfx1151", runtime=runtime,
            )
            assert len({weights.ptr(t.name) for t in info.tensors}) == len(info.tensors)
            weights.free(runtime=runtime)
        else:
            config = MuseGlimmerDFlashConfig(
                n_layers=1, n_embd=32, n_ff=96, n_heads=4, n_kv_heads=2,
                head_dim=8, block_size=4, sliding_window=8, rope_freq_base=500000.0,
                rms_eps=1e-5, target_layers=(0,), mask_token_id=0,
            )
            draft = MuseGlimmerDFlashDrafter(
                reader, config, target_weights=SimpleNamespace(config=SimpleNamespace(vocab_size=64)),
                backend="hip_gfx1151", max_context=8, runtime=runtime,
            )
            draft.close()

    if fail_upload:
        with pytest.raises(MemoryError, match="injected upload allocation failure"):
            load()
    else:
        load()
    assert runtime.live == set()


def test_generator_does_not_free_weights_if_the_session_cannot_retire():
    import threading
    from unittest.mock import Mock
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._lock = threading.RLock()
    gen._closed = False
    loaded = gen._loaded = Mock()
    gen._session = Mock()
    gen._session.close.side_effect = RuntimeError('unretired submission')
    gen._speculative_provider = gen._vision_runner = None
    gen._reuse, gen._shared_checks = Mock(), None
    lane = Mock()
    gen._lanes = [Mock(), lane]
    with pytest.raises(RuntimeError, match='unretired'):
        gen.close()
    loaded.free.assert_not_called()
    gen._reuse.close.assert_called_once()
    lane.close.assert_called_once()


def test_session_close_releases_graph_resources_before_backing_storage(monkeypatch):
    from types import SimpleNamespace

    from hipengine.runtime import muse_glimmer

    events = []
    runtime = SimpleNamespace(**{
        name: lambda value, name=name: events.append((name, value))
        for name in ("stream_synchronize", "graph_exec_destroy", "stream_destroy")
    })
    session = object.__new__(muse_glimmer.MuseGlimmerResidentSession)
    session.runtime = runtime
    session._closed = False
    session._graph_stream = 1
    session._vg_stream = 2
    session._graph_exec = SimpleNamespace(close=lambda: events.append(('submission', 3)))
    session._pending_graph = 0
    session._graph_context = SimpleNamespace(close=lambda: events.append(('context', None)))
    session._verify_graph_exec = {
        (2, ()): SimpleNamespace(close=lambda: events.append(('verify', 4))),
        (3, ()): SimpleNamespace(close=lambda: events.append(('verify', 5))),
    }
    session._prefill_fullgemm_workspace = SimpleNamespace(
        close=lambda: events.append(("workspace", None)),
    )
    session._scratch = None
    session._kv = []
    for name in ("_g_staging", "_vg_inputs", "_vg_tap_buf", "_vg_logits_buf"):
        setattr(session, name, name)
    monkeypatch.setattr(muse_glimmer, "free", lambda buf, **kw: events.append(("free", buf)))

    session.close()
    session.close()  # Idempotent.
    assert events == [
        ("stream_synchronize", 1), ("stream_synchronize", 2),
        ('submission', 3), ('verify', 4), ('verify', 5), ('context', None),
        ("stream_destroy", 1), ("stream_destroy", 2),
        ("free", "_g_staging"), ("free", "_vg_inputs"),
        ("free", "_vg_tap_buf"), ("free", "_vg_logits_buf"), ("workspace", None),
    ]
