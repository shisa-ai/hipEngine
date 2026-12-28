"""The device DSpine drafter computes what the CPU reference computes."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP = True
except OSError:
    _HIP = False

pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm runtime not available")

HIDDEN, INTER, LAYERS, BLOCK, VOCAB, CODE, RANK = 256, 512, 2, 16, 128, 64, 32
CONFIG = {
    "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": LAYERS,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
    "block_size": BLOCK, "sliding_window": 32, "rope_theta": 1e7, "rms_norm_eps": 1e-6,
    "vocab_size": VOCAB,
    "dflash_config": {
        "mask_token_id": 7, "target_layer_ids": [0, 1],
        "selected_prefix_code_bridge": {"code_size": CODE, "rank": RANK},
        "selected_prefix_last_write_refine": {"head_topk": 16},
    },
}


def _weights(rng):
    def w(*shape, scale=0.02):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    def norm(*shape):
        return 1 + w(*shape, scale=0.1)

    bridge = "selected_prefix_bridge"
    weights = {
        "fc.weight": w(HIDDEN, 2 * HIDDEN), "hidden_norm.weight": norm(HIDDEN),
        "norm.weight": norm(HIDDEN),
        f"{bridge}.codebook": w(VOCAB, CODE, scale=0.1),
        f"{bridge}.early_read_weights": w(LAYERS - 1, CODE, HIDDEN),
        f"{bridge}.read_weight": w(CODE, HIDDEN),
        f"{bridge}.feature_write_weights": w(LAYERS, HIDDEN, RANK),
        f"{bridge}.gate.weight": w(RANK, CODE), f"{bridge}.gate.bias": w(RANK),
        f"{bridge}.predecessor_gate.weight": w(RANK, CODE), f"{bridge}.prev.weight": w(RANK, CODE),
    }
    for layer in range(LAYERS):
        p = f"layers.{layer}"
        weights |= {
            f"{p}.input_layernorm.weight": norm(HIDDEN),
            f"{p}.post_attention_layernorm.weight": norm(HIDDEN),
            f"{p}.self_attn.q_proj.weight": w(256, HIDDEN),
            f"{p}.self_attn.k_proj.weight": w(128, HIDDEN),
            f"{p}.self_attn.v_proj.weight": w(128, HIDDEN),
            f"{p}.self_attn.o_proj.weight": w(HIDDEN, 256),
            f"{p}.self_attn.q_norm.weight": norm(64), f"{p}.self_attn.k_norm.weight": norm(64),
            f"{p}.mlp.gate_proj.weight": w(INTER, HIDDEN),
            f"{p}.mlp.up_proj.weight": w(INTER, HIDDEN),
            f"{p}.mlp.down_proj.weight": w(HIDDEN, INTER),
        }
    return weights


@pytest.mark.parametrize("context", [1, 17, 48])  # below and above the window, and a full cache
def test_forward_matches_the_cpu_reference(context):
    from hipengine.kernels.cpu_reference.dspine import DSpineNumpyDrafter
    from hipengine.runtime.dspine import DSpineNativeDrafter
    from hipengine.speculative.dflash2_native import _to_bf16_bits

    rng = np.random.default_rng(context)
    weights = _weights(rng)
    reference = DSpineNumpyDrafter(CONFIG, weights)
    taps = rng.standard_normal((context, 2 * HIDDEN), dtype=np.float32)
    noise = rng.standard_normal((BLOCK, HIDDEN), dtype=np.float32)
    positions = np.arange(context + BLOCK, dtype=np.int64)
    anchor = 5
    expected, _ = reference.forward(
        taps[None], noise[None], positions[None], np.full((1, BLOCK), anchor))

    native = DSpineNativeDrafter(CONFIG, weights, max_context_len=48)
    try:
        # The block's own rows land after the context rows, even in a full cache.
        rows = native._kv_capacity + BLOCK
        assert all(b.nbytes >= rows * native.kv_features * 4 for b in native.ctx_k)
        assert all(b.nbytes >= rows * native.kv_features * 2 for b in native.ctx_v)
        native.reset_projected_context(_to_bf16_bits(reference.project_target_hidden(taps)))
        for _ in range(2):  # a second pass must not see the first one's rows
            native.forward(noise, positions, anchor_id=anchor)
            error = native._last_final_hidden - expected[0]
            assert np.linalg.norm(error) <= 0.02 * np.linalg.norm(expected)
    finally:
        native.close()
