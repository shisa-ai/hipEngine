"""D2b wiring tests for the native DFlash2 drafter forward + selector path.

The native module (``hipengine/speculative/dflash2_native.py``) wires the
grouped-dynamic-conv, attention, MLP, and candidate-selector kernels into a
torch-free forward that mirrors ``hipengine/speculative/dflash2_drafter.py``
(DFlash2NumpyDrafter).  These tests validate the *composite* wiring:

- forward is deterministic for a fixed input (guards against races like the
  in-place rotary pair-read bug);
- forward output agrees with the exact numpy oracle to a BF16-tolerance
  (native runs a BF16 path vs the F32 oracle);
- ``select`` produces a valid greedy path that matches the numpy ``propose``
  draft tokens.

The per-kernel strict RED gates live in ``test_gpu_dflash2_native_kernels.py``;
this file covers the composite module contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.dflash2 import candidate_selector_select
from hipengine.kernels.cpu_reference.ops import rmsnorm, linear
from hipengine.speculative.dflash2_drafter import DFlash2NumpyDrafter


def _has_gpu() -> bool:
    try:  # noqa: SIM105
        from hipengine.core.hip import get_hip_runtime
    except Exception:
        return False
    try:
        get_hip_runtime()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


@pytest.fixture(scope="module")
def _runtime():
    from hipengine.core.hip import get_hip_runtime

    return get_hip_runtime()


def _to_bf16_bits(x_f32: np.ndarray) -> np.ndarray:
    bits = x_f32.view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _from_bf16_bits(x_u16: np.ndarray) -> np.ndarray:
    return (x_u16.astype(np.uint32) << 16).view(np.float32)


HIDDEN = 5120
INTER = 17408
CTX = 16
BS = 8
N_LAYERS = 5
VOCAB = 1280


def _make_config() -> object:
    from hipengine.speculative.dflash2_drafter import DFlashDraftConfig

    return DFlashDraftConfig(
        architecture="qwen3mtp-dflash2",
        block_size=BS,
        mask_token_id=151664,
        target_layer_ids=tuple(range(N_LAYERS)),
        num_target_layers=N_LAYERS,
        hidden_size=HIDDEN,
        target_hidden_size=HIDDEN,
        target_hidden_concat_size=5 * HIDDEN,
        intermediate_size=INTER,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1e7,
        vocab_size=VOCAB,
        dtype="bfloat16",
        layer_types=("sliding_attention",) * N_LAYERS,
        rms_norm_eps=1e-6,
        sliding_windows=(2048,) * N_LAYERS,
        causal=False,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
    )


def _make_weights(rng: np.random.default_rng) -> dict[str, np.ndarray]:
    w: dict[str, np.ndarray] = {}
    w["fc.weight"] = rng.standard_normal((HIDDEN, 5 * HIDDEN), dtype=np.float32) * 0.02
    w["hidden_norm.weight"] = rng.standard_normal((HIDDEN,), dtype=np.float32)
    w["norm.weight"] = rng.standard_normal((HIDDEN,), dtype=np.float32)
    for l in range(N_LAYERS):
        p = f"layers.{l}"
        w[f"{p}.input_layernorm.weight"] = rng.standard_normal((HIDDEN,), dtype=np.float32)
        w[f"{p}.post_attention_layernorm.weight"] = rng.standard_normal((HIDDEN,), dtype=np.float32)
        w[f"{p}.self_attn.q_proj.weight"] = rng.standard_normal((32 * 128, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.self_attn.k_proj.weight"] = rng.standard_normal((8 * 128, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.self_attn.v_proj.weight"] = rng.standard_normal((8 * 128, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.self_attn.o_proj.weight"] = rng.standard_normal((HIDDEN, 32 * 128), dtype=np.float32) * 0.02
        w[f"{p}.self_attn.q_norm.weight"] = rng.standard_normal((128,), dtype=np.float32)
        w[f"{p}.self_attn.k_norm.weight"] = rng.standard_normal((128,), dtype=np.float32)
        w[f"{p}.attention_conv.base_kernel"] = rng.standard_normal((2, 2, HIDDEN), dtype=np.float32) * 0.1
        w[f"{p}.attention_conv.kernel_projection.weight"] = rng.standard_normal((1280, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.mlp.gate_proj.weight"] = rng.standard_normal((INTER, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.mlp.up_proj.weight"] = rng.standard_normal((INTER, HIDDEN), dtype=np.float32) * 0.02
        w[f"{p}.mlp.down_proj.weight"] = rng.standard_normal((HIDDEN, INTER), dtype=np.float32) * 0.02
        w[f"{p}.mlp_conv.base_kernel"] = rng.standard_normal((2, 2, HIDDEN), dtype=np.float32) * 0.1
        w[f"{p}.mlp_conv.kernel_projection.weight"] = rng.standard_normal((1280, HIDDEN), dtype=np.float32) * 0.02
    w["candidate_selector.predecessor_codebook"] = rng.standard_normal((VOCAB, 256), dtype=np.float32) * 0.05
    w["candidate_selector.successor_codebook"] = rng.standard_normal((VOCAB, 256), dtype=np.float32) * 0.05
    w["candidate_selector.hidden_projection.weight"] = rng.standard_normal((256, HIDDEN), dtype=np.float32) * 0.02
    # synthetic target output head (vocab, hidden) bf16
    w["output_head.weight"] = rng.standard_normal((VOCAB, HIDDEN), dtype=np.float32) * 0.02
    return w


def _q4_rounded(weights):
    """The weights a drafter with a packed Q4_K feed-forward computes with."""
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from hipengine.quant.gguf_q4_k import quantize_gguf_q4_k

    return {
        name: dequantize_gguf_data(quantize_gguf_q4_k(arr), GGMLQuantizationType.Q4_K)
        if ".mlp." in name and name.endswith("_proj.weight") else arr
        for name, arr in weights.items()
    }


def _oracle_weights(weights, runtime):
    """Weights for the oracle: Q4 rounding is a weight choice, not kernel error."""
    from hipengine.kernels.hip_gfx1100.quant import loom_draft

    return weights if loom_draft.prepare(runtime) else _q4_rounded(weights)


def _build_native(weights, rng, quantize_weights=True):
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter

    config = _make_config()
    return DFlash2NativeDrafter(
        config, weights, max_context_len=64, quantize_weights=quantize_weights)


def test_dflash2_native_forward_deterministic(_runtime):
    """Same input -> byte-identical forward output (guards the in-place rotary
    pair-read race and other buffer-aliasing bugs)."""
    from hipengine.speculative.dflash2_native import _to_bf16_bits, _from_bf16_bits

    rng = np.random.default_rng(1234)
    weights = _make_weights(rng)
    from hipengine.speculative.dflash2_drafter import DFlash2NumpyDrafter

    npd = DFlash2NumpyDrafter(_make_config(), weights)
    taps = rng.standard_normal((CTX, 5 * HIDDEN), dtype=np.float32) * 0.02
    noise = rng.standard_normal((BS, HIDDEN), dtype=np.float32) * 0.02
    positions = np.arange(CTX + BS, dtype=np.int64)
    projected = npd.project_target_hidden(taps[None])[0]

    with _build_native(weights, rng) as native:
        native.reset_projected_context(_to_bf16_bits(projected))
        native.runtime.device_synchronize()
        out = []
        for _ in range(2):
            ptr = native.forward(_to_bf16_bits(noise), positions)
            native.runtime.device_synchronize()
            out.append(_from_bf16_bits(native._d2h(ptr, (BS - 1, HIDDEN), np.uint16)))
        assert np.isfinite(out[0]).all()
        assert np.array_equal(out[0], out[1]), "native forward is not deterministic"


def test_dflash2_native_forward_bf16_tolerance(_runtime):
    """Composite forward matches the exact numpy oracle to BF16 tolerance."""
    from hipengine.speculative.dflash2_native import _to_bf16_bits, _from_bf16_bits
    from hipengine.speculative.dflash2_drafter import DFlash2NumpyDrafter

    rng = np.random.default_rng(2024)
    weights = _make_weights(rng)
    npd = DFlash2NumpyDrafter(_make_config(), _oracle_weights(weights, _runtime))
    taps = rng.standard_normal((CTX, 5 * HIDDEN), dtype=np.float32) * 0.02
    noise = rng.standard_normal((BS, HIDDEN), dtype=np.float32) * 0.02
    positions = np.arange(CTX + BS, dtype=np.int64)
    projected = npd.project_target_hidden(taps[None])[0]
    ref = npd.forward(taps[None], noise[None], positions[None])[0]
    ref_bf16 = _from_bf16_bits(_to_bf16_bits(ref))[1:]  # drop the anchor row

    with _build_native(weights, rng) as native:
        native.reset_projected_context(_to_bf16_bits(projected))
        native.runtime.device_synchronize()
        ptr = native.forward(_to_bf16_bits(noise), positions)
        native.runtime.device_synchronize()
        got = _from_bf16_bits(native._d2h(ptr, (BS - 1, HIDDEN), np.uint16))

    assert np.isfinite(got).all()
    err = np.abs(got.astype(np.float64) - ref_bf16.astype(np.float64))
    ref_max = float(np.abs(ref_bf16).max())
    assert err.mean() <= 0.05 * ref_max, f"mean abs err {err.mean():.3f} vs 0.05*rmax {0.05*ref_max:.3f}"
    assert err.max() <= 0.20 * ref_max, f"max abs err {err.max():.3f} vs 0.20*rmax {0.20*ref_max:.3f}"


def test_q4_feed_forward_matches_the_dequantized_weights(_runtime):
    """One packed FFN layer computes what BF16 computes on the same rounded weights."""
    from hipengine.speculative.dflash2_native import _to_bf16_bits, _from_bf16_bits

    rng = np.random.default_rng(77)
    weights = _make_weights(rng)
    # Isolate the FFN: o_proj is Q8 on one side only.
    for name in [n for n in weights if n.endswith("self_attn.o_proj.weight")]:
        weights[name] = weights[name] * 0
    context = _to_bf16_bits(rng.standard_normal((CTX, HIDDEN), dtype=np.float32) * 0.02)
    noise = _to_bf16_bits(rng.standard_normal((BS, HIDDEN), dtype=np.float32) * 0.02)

    def run(drafter_weights, quantize_weights=True):
        layers = {}
        with _build_native(drafter_weights, rng, quantize_weights) as native:
            def keep(layer, ptr):
                native.runtime.device_synchronize()
                layers[layer] = _from_bf16_bits(native._d2h(ptr, (BS, HIDDEN), np.uint16))

            native.reset_projected_context(context)
            native.forward(noise, np.arange(CTX + BS, dtype=np.int64), debug_callback=keep)
            return layers[0], set(native._q4_mlp), set(native.wdev)

    packed, q4_layers, resident = run(weights)
    if not q4_layers:
        pytest.skip("this device drafts through the prepared raw-Q8 module")
    assert q4_layers == set(range(N_LAYERS))
    assert not any(".mlp." in name for name in resident), "packed weights keep no BF16 copy"
    dense, q4_layers, _ = run(_q4_rounded(weights), quantize_weights=False)
    assert not q4_layers
    error = np.linalg.norm(packed - dense) / np.linalg.norm(dense)
    assert error <= 8e-3, error


def _make_small_config() -> object:
    from hipengine.speculative.dflash2_drafter import DFlashDraftConfig

    return DFlashDraftConfig(
        architecture="qwen3mtp-dflash2",
        block_size=4,
        mask_token_id=7,
        target_layer_ids=(0, 1),
        num_target_layers=2,
        hidden_size=256,
        target_hidden_size=256,
        target_hidden_concat_size=512,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rope_theta=1e7,
        vocab_size=128,
        dtype="bfloat16",
        layer_types=("sliding_attention",) * 2,
        rms_norm_eps=1e-6,
        sliding_windows=(4,) * 2,
        causal=False,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=16,
        selector_top_k=4,
    )


def _make_small_weights(rng: np.random.default_rng) -> dict[str, np.ndarray]:
    hidden, inter, vocab = 256, 512, 128
    conv_proj = 2 * 2 * (hidden // 16)
    w: dict[str, np.ndarray] = {
        "fc.weight": rng.standard_normal((hidden, 2 * hidden), dtype=np.float32) * 0.02,
        "hidden_norm.weight": rng.standard_normal((hidden,), dtype=np.float32),
        "norm.weight": rng.standard_normal((hidden,), dtype=np.float32),
        "candidate_selector.predecessor_codebook": rng.standard_normal((vocab, 16), dtype=np.float32) * 0.05,
        "candidate_selector.successor_codebook": rng.standard_normal((vocab, 16), dtype=np.float32) * 0.05,
        "candidate_selector.hidden_projection.weight": rng.standard_normal((16, hidden), dtype=np.float32) * 0.02,
        "output_head.weight": rng.standard_normal((vocab, hidden), dtype=np.float32) * 0.02,
    }
    for layer in range(2):
        p = f"layers.{layer}"
        w.update({
            f"{p}.input_layernorm.weight": rng.standard_normal((hidden,), dtype=np.float32),
            f"{p}.post_attention_layernorm.weight": rng.standard_normal((hidden,), dtype=np.float32),
            f"{p}.self_attn.q_proj.weight": rng.standard_normal((256, hidden), dtype=np.float32) * 0.02,
            f"{p}.self_attn.k_proj.weight": rng.standard_normal((128, hidden), dtype=np.float32) * 0.02,
            f"{p}.self_attn.v_proj.weight": rng.standard_normal((128, hidden), dtype=np.float32) * 0.02,
            f"{p}.self_attn.o_proj.weight": rng.standard_normal((hidden, 256), dtype=np.float32) * 0.02,
            f"{p}.self_attn.q_norm.weight": rng.standard_normal((64,), dtype=np.float32),
            f"{p}.self_attn.k_norm.weight": rng.standard_normal((64,), dtype=np.float32),
            f"{p}.attention_conv.base_kernel": rng.standard_normal((2, 2, hidden), dtype=np.float32) * 0.1,
            f"{p}.attention_conv.kernel_projection.weight": rng.standard_normal((conv_proj, hidden), dtype=np.float32) * 0.02,
            f"{p}.mlp.gate_proj.weight": rng.standard_normal((inter, hidden), dtype=np.float32) * 0.02,
            f"{p}.mlp.up_proj.weight": rng.standard_normal((inter, hidden), dtype=np.float32) * 0.02,
            f"{p}.mlp.down_proj.weight": rng.standard_normal((hidden, inter), dtype=np.float32) * 0.02,
            f"{p}.mlp_conv.base_kernel": rng.standard_normal((2, 2, hidden), dtype=np.float32) * 0.1,
            f"{p}.mlp_conv.kernel_projection.weight": rng.standard_normal((conv_proj, hidden), dtype=np.float32) * 0.02,
        })
    return w


def test_dflash2_native_sliding_window_ring_matches_full_context(_runtime):
    """A compacted windowed draft KV produces the full-context draft rows."""
    from hipengine.speculative.dflash2_drafter import DFlash2NumpyDrafter
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter, _to_bf16_bits, _from_bf16_bits

    rng = np.random.default_rng(4040)
    config = _make_small_config()
    weights = _make_small_weights(rng)
    taps = rng.standard_normal((90, 512), dtype=np.float32) * 0.02
    appended = rng.standard_normal((40, 512), dtype=np.float32) * 0.02
    noise = rng.standard_normal((4, 256), dtype=np.float32) * 0.02
    positions = np.arange(134, dtype=np.int64)
    npd = DFlash2NumpyDrafter(config, weights)
    projected = npd.project_target_hidden(taps[None])[0]
    projected_appended = npd.project_target_hidden(appended[None])[0]

    original = DFlash2NativeDrafter.kv_capacity
    DFlash2NativeDrafter.kv_capacity = staticmethod(lambda context, window, chunk, block: context)
    try:
        with DFlash2NativeDrafter(config, weights, max_context_len=160) as full:
            full.reset_projected_context(_to_bf16_bits(projected))
            full.append_projected_rows(
                _to_bf16_bits(projected_appended), np.arange(90, 130, dtype=np.int32))
            full.runtime.device_synchronize()
            ptr = full.forward(_to_bf16_bits(noise), positions)
            full.runtime.device_synchronize()
            expected = _from_bf16_bits(full._d2h(ptr, (3, 256), np.uint16))
    finally:
        DFlash2NativeDrafter.kv_capacity = staticmethod(original)

    with DFlash2NativeDrafter(config, weights, max_context_len=160) as bounded:
        assert bounded._kv_capacity == 128
        bounded.reset_projected_context(_to_bf16_bits(projected))
        bounded.append_projected_rows(
            _to_bf16_bits(projected_appended), np.arange(90, 130, dtype=np.int32))
        bounded.runtime.device_synchronize()
        assert bounded.ctx_len == 130 and bounded._kv_start > 0
        ptr = bounded.forward(_to_bf16_bits(noise), positions)
        bounded.runtime.device_synchronize()
        got = _from_bf16_bits(bounded._d2h(ptr, (3, 256), np.uint16))
    assert np.array_equal(got, expected)


def test_dflash2_native_forward_select_matches_numpy(_runtime):
    """Native select drafts the tokens the numpy selector picks from the same rows.

    Random weights amplify rounding to 12-16% of the hidden norm over five
    layers, so comparing paths across two forwards depends on the seed. The
    forward has its own tolerance test.
    """
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter, _to_bf16_bits, _from_bf16_bits

    rng = np.random.default_rng(3033)
    weights = _make_weights(rng)
    context = _to_bf16_bits(rng.standard_normal((CTX, HIDDEN), dtype=np.float32) * 0.02)
    noise = _to_bf16_bits(rng.standard_normal((BS, HIDDEN), dtype=np.float32) * 0.02)
    anchor = np.asarray([7], dtype=np.int64)

    with DFlash2NativeDrafter(_make_config(), weights, max_context_len=64) as native:
        native.reset_projected_context(context)
        native.runtime.device_synchronize()
        ptr = native.forward(noise, np.arange(CTX + BS, dtype=np.int64))
        native.runtime.device_synchronize()
        hidden = _from_bf16_bits(native._d2h(ptr, (BS - 1, HIDDEN), np.uint16))
        path, scores = native.select(ptr, native.wdev["output_head.weight"], None, anchor)

    expected = candidate_selector_select(
        hidden[None], linear(hidden, weights["output_head.weight"])[None], anchor,
        weights["candidate_selector.predecessor_codebook"],
        weights["candidate_selector.successor_codebook"],
        weights["candidate_selector.hidden_projection.weight"],
        top_k=16,
    ).path[0]
    assert np.isfinite(scores).all()
    assert np.all((path >= 0) & (path < VOCAB))
    assert path.tolist() == expected.tolist()


def test_dflash2_native_skip_to_matches_full_context(_runtime):
    """Skipping pre-window context rows produces the same draft block as keeping them."""
    from hipengine.speculative.dflash2_drafter import DFlash2NumpyDrafter
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter, _to_bf16_bits, _from_bf16_bits

    rng = np.random.default_rng(5050)
    config = _make_small_config()
    weights = _make_small_weights(rng)
    taps = rng.standard_normal((130, 512), dtype=np.float32) * 0.02
    noise = rng.standard_normal((4, 256), dtype=np.float32) * 0.02
    positions = np.arange(134, dtype=np.int64)
    npd = DFlash2NumpyDrafter(config, weights)
    projected = npd.project_target_hidden(taps[None])[0]

    original = DFlash2NativeDrafter.kv_capacity
    DFlash2NativeDrafter.kv_capacity = staticmethod(lambda context, window, chunk, block: context)
    try:
        with DFlash2NativeDrafter(config, weights, max_context_len=160) as full:
            full.reset_projected_context(_to_bf16_bits(projected))
            full.runtime.device_synchronize()
            ptr = full.forward(_to_bf16_bits(noise), positions)
            full.runtime.device_synchronize()
            expected = _from_bf16_bits(full._d2h(ptr, (3, 256), np.uint16))
    finally:
        DFlash2NativeDrafter.kv_capacity = staticmethod(original)

    with DFlash2NativeDrafter(config, weights, max_context_len=160) as skipped:
        skipped.skip_to(126)
        skipped.append_projected_rows(
            _to_bf16_bits(projected[126:130]), np.arange(126, 130, dtype=np.int32))
        skipped.runtime.device_synchronize()
        assert skipped.ctx_len == 130 and skipped._kv_start == 126
        ptr = skipped.forward(_to_bf16_bits(noise), positions)
        skipped.runtime.device_synchronize()
        got = _from_bf16_bits(skipped._d2h(ptr, (3, 256), np.uint16))
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("tap_dtype", ["bf16", "fp32"])
def test_device_tap_append_matches_host_projection(_runtime, tap_dtype):
    """Device tap projection seeds the same context K/V as the NumPy projection."""
    from hipengine.core.memory import copy_host_array_to_device, free, malloc
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter

    rng = np.random.default_rng(11)
    cfg, weights = _make_config(), _make_weights(rng)
    rows = 21
    taps = _from_bf16_bits(_to_bf16_bits(
        rng.standard_normal((rows, 5 * HIDDEN), dtype=np.float32) * 3.0))
    positions = np.arange(rows, dtype=np.int32)
    projected = DFlash2NumpyDrafter(cfg, weights).project_target_hidden(taps[None])[0]
    buffers = []
    native = DFlash2NativeDrafter(cfg, weights, runtime=_runtime, max_context_len=64)

    def context():
        _runtime.device_synchronize()
        return [(native._d2h(native.ctx_k[l], (rows, native.kv_features), np.float32),
                 _from_bf16_bits(native._d2h(native.ctx_v[l], (rows, native.kv_features), np.uint16)))
                for l in range(N_LAYERS)]

    try:
        native.reset_projected_context(_to_bf16_bits(projected))
        expected = context()
        for tap in np.split(taps, 5, axis=1):
            host = np.ascontiguousarray(tap if tap_dtype == "fp32" else _to_bf16_bits(np.ascontiguousarray(tap)))
            buffers.append(malloc(host.nbytes, runtime=_runtime))
            copy_host_array_to_device(buffers[-1], host, host.nbytes, runtime=_runtime)
        native.reset_context()
        native._TAP_CHUNK = 8  # force several launches
        native.append_target_taps_device(
            [b.ptr for b in buffers], rows, positions, tap_dtype=tap_dtype)
        assert native.ctx_len == rows
        for (k, v), (k_ref, v_ref) in zip(context(), expected):
            for got, ref in ((k, k_ref), (v, v_ref)):
                assert np.linalg.norm(got - ref) <= 8e-3 * np.linalg.norm(ref)
    finally:
        native.close()
        for buffer in buffers:
            free(buffer, runtime=_runtime)


def test_grown_context_matches_a_drafter_built_at_that_size(_runtime, monkeypatch):
    from hipengine.speculative.dflash2_native import DFlash2NativeDrafter, _to_bf16_bits, _from_bf16_bits

    monkeypatch.setattr(DFlash2NativeDrafter, "_APPEND_CHUNK", 8)
    rng = np.random.default_rng(6060)
    config, weights = _make_small_config(), _make_small_weights(rng)
    projected = _to_bf16_bits(rng.standard_normal((8, 256), dtype=np.float32) * 0.02)
    noise = _to_bf16_bits(rng.standard_normal((4, 256), dtype=np.float32) * 0.02)

    def draft(native):
        native.reset_context()
        native.skip_to(300)
        native.append_projected_rows(projected, np.arange(300, 308, dtype=np.int32))
        ptr = native.forward(noise, np.arange(312, dtype=np.int64))
        native.runtime.device_synchronize()
        return _from_bf16_bits(native._d2h(ptr, (3, 256), np.uint16))

    with DFlash2NativeDrafter(config, weights, max_context_len=400) as built:
        expected = draft(built)
    with DFlash2NativeDrafter(config, weights, max_context_len=160) as grown:
        with pytest.raises(ValueError):
            draft(grown)
        owned = len(grown._bufs)
        assert grown.grow_context(400) and grown.max_context_len == 400
        # Another request may still read the old rotary tables, so they stay beside the new pair.
        assert len(grown._bufs) == owned + 2
        # One step past their end doubles their length, so many small steps add few tables.
        reach = grown._rope_max
        for context in range(reach, 2 * reach - 8):
            assert grown.grow_context(context)
        assert grown._rope_max == 2 * reach and len(grown._bufs) == owned + 4
        assert np.array_equal(draft(grown), expected)
    with DFlash2NativeDrafter(config, weights, max_context_len=20) as short:
        assert not short.grow_context(400)  # Its K/V ring is smaller than the window needs.
