"""End-to-end tiny Muse Glimmer GGUF with the Ora IQ quant mix.

Builds a two-layer synthetic ``muse-glimmer`` GGUF whose tensors use the
Ora 3.1bpw/2.5bpw quant families (IQ3_XXS embedding, IQ3_S head, IQ1_M and
IQ2_XXS projections, plus IQ2_S/IQ2_XS/IQ4_XS in layer 1), materializes it
through the production loader, and runs the resident session's prefill,
decode, and verify paths. This exercises the loader admission, embedding
lookup, local32 decode, W4A16 prefill, dense-IQ session binding, and the
bit-identical exact-rows verify sibling without needing the 10 GB artifact.
"""
from __future__ import annotations

import ctypes
import struct
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.gguf import GGUFReader
from hipengine.quant.gguf import GGMLQuantizationType, quant_layout

FIXTURE = Path(__file__).parent / "fixtures" / "gguf_ud"


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(value) -> tuple[int, bytes]:
    if isinstance(value, (bool, np.bool_)):
        return 7, struct.pack("<?", value)
    if isinstance(value, (int, np.integer)):
        return 5, struct.pack("<i", int(value))
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        return 8, _string(value)
    items = [_value(item) for item in value]
    element_type = items[0][0] if items else 8
    return 9, struct.pack("<IQ", element_type, len(items)) + b"".join(raw for _, raw in items)


def _write_gguf(path: Path, metadata: dict, tensors: dict) -> None:
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    body = bytearray()
    for key, value in metadata.items():
        kind, raw = _value(value)
        head += _string(key) + struct.pack("<I", kind) + raw
    for name, (kind, ggml_shape, raw) in tensors.items():
        body += bytes(-len(body) % 32)
        head += _string(name) + struct.pack(
            f"<I{len(ggml_shape)}QIQ", len(ggml_shape), *ggml_shape, kind, len(body))
        body += raw
    path.write_bytes(bytes(head) + bytes(-len(head) % 32) + bytes(body))


def _tile_blocks(name: str, rows: int, k: int) -> bytes:
    """Tile the moderate synthetic fixture blocks into one [rows, k] matrix."""
    qtype = GGMLQuantizationType[name]
    layout = quant_layout(qtype)
    with np.load(FIXTURE / "synthetic.npz") as fixture:
        raw, decoded = fixture[name + "_raw"], fixture[name + "_f32"]
    keep = np.max(np.abs(decoded), axis=1) < 500
    blocks = raw[keep]
    assert blocks.shape[1] == layout.type_size
    assert k % layout.block_size == 0
    blocks_per_row = k // layout.block_size
    total = rows * blocks_per_row
    tiled = blocks[np.arange(total) % len(blocks)]
    return np.ascontiguousarray(tiled.reshape(rows, blocks_per_row * layout.type_size)).tobytes()


def _quant_tensor(name: str, qtype_name: str, shape: tuple[int, int]):
    qtype = GGMLQuantizationType[qtype_name]
    return (int(qtype), tuple(reversed(shape)), _tile_blocks(qtype_name, *shape))


def _f32_tensor(shape: tuple[int, ...], *, fill: float = 0.01):
    raw = np.full(shape, fill, dtype=np.float32)
    return (int(GGMLQuantizationType.F32), tuple(reversed(shape)), raw.tobytes())


def _tiny_tokenizer_metadata(vocab: int) -> dict:
    from hipengine.tokenization.gguf import bytes_to_unicode

    normal = [bytes_to_unicode()[i] for i in range(256)]
    specials = [f"<|special_{i}|>" for i in range(vocab - len(normal))]
    tokens = normal + specials
    token_types = [1] * len(normal) + [3] * len(specials)
    bos = len(normal)
    eos = len(normal) + 1
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "llama4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": [],
        "tokenizer.ggml.bos_token_id": bos,
        "tokenizer.ggml.eos_token_id": eos,
        "tokenizer.ggml.eot_token_id": eos,
        "tokenizer.ggml.padding_token_id": len(normal) + 2,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": "",
    }


def _tiny_glimmer_ora(path: Path) -> None:
    p = "muse-glimmer."
    # The Glimmer flash-prefill kernel packs 16 Q heads per KV head with a
    # fixed 128-wide head, so the tiny geometry keeps that attention contract
    # while shrinking the model width and feed-forward size. Vocab 384 is
    # 256 byte tokens + 128 specials, divisible by 128 and 8 so the head takes
    # both the W4A16 prefill owner and the local32 decode owner.
    n_embd, n_ff, n_heads, n_kv, head_dim, vocab = 256, 512, 32, 2, 128, 384
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    metadata = {
        "general.architecture": "muse-glimmer",
        p + "block_count": 2,
        p + "embedding_length": n_embd,
        p + "feed_forward_length": n_ff,
        p + "attention.head_count": n_heads,
        p + "attention.head_count_kv": n_kv,
        p + "attention.key_length": head_dim,
        p + "rope.freq_base": 500000.0,
        p + "attention.layer_norm_rms_epsilon": 1e-5,
        p + "attention.sliding_window": 64,
        p + "attention.sliding_window_pattern": [True, False],
        p + "logit_scale": 1.0,
        p + "final_logit_softcapping": 20.0,
        p + "context_length": 128,
    }
    metadata.update(_tiny_tokenizer_metadata(vocab))
    tensors = {
        "token_embd.weight": _quant_tensor("token_embd", "IQ3_XXS", (vocab, n_embd)),
        "output_norm.weight": _f32_tensor((n_embd,)),
        "output.weight": _quant_tensor("output", "IQ3_S", (vocab, n_embd)),
    }
    layer_quants = (
        # Layer 0 carries the new 2.5bpw codecs; layer 1 covers the existing
        # Ora 3.1bpw siblings in the same model.
        dict(q="IQ1_M", out="IQ2_XXS", gate="IQ2_XXS", up="IQ2_XXS", down="IQ2_XXS"),
        dict(q="IQ3_S", out="IQ2_S", gate="IQ2_XS", up="IQ2_XS", down="IQ4_XS"),
    )
    for layer, quants in enumerate(layer_quants):
        prefix = f"blk.{layer}."
        tensors.update({
            prefix + "attn_norm.weight": _f32_tensor((n_embd,)),
            prefix + "attn_q.weight": _quant_tensor("q", quants["q"], (q_dim, n_embd)),
            prefix + "attn_k.weight": _quant_tensor("k", quants["q"], (kv_dim, n_embd)),
            prefix + "attn_v.weight": _quant_tensor("v", quants["q"], (kv_dim, n_embd)),
            prefix + "attn_gate.weight": _quant_tensor("gate", quants["q"], (q_dim, n_embd)),
            prefix + "attn_q_norm.weight": _f32_tensor((head_dim,)),
            prefix + "attn_k_norm.weight": _f32_tensor((head_dim,)),
            prefix + "attn_output.weight": _quant_tensor("out", quants["out"], (n_embd, q_dim)),
            prefix + "post_attention_norm.weight": _f32_tensor((n_embd,)),
            prefix + "ffn_norm.weight": _f32_tensor((n_embd,)),
            prefix + "ffn_gate.weight": _quant_tensor("gate", quants["gate"], (n_ff, n_embd)),
            prefix + "ffn_up.weight": _quant_tensor("up", quants["up"], (n_ff, n_embd)),
            prefix + "ffn_down.weight": _quant_tensor("down", quants["down"], (n_embd, n_ff)),
            prefix + "post_ffw_norm.weight": _f32_tensor((n_embd,)),
        })
    _write_gguf(path, metadata, tensors)


def test_tiny_ora_glimmer_prefill_decode_verify(tmp_path):
    from hipengine.kernels.backends import resolve_backend
    from hipengine.loading.muse_glimmer_gguf import materialize_muse_glimmer_weights
    from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession

    path = tmp_path / "tiny-ora-glimmer.gguf"
    _tiny_glimmer_ora(path)
    reader = GGUFReader(path)
    backend = resolve_backend(execution_device=True)
    loaded = materialize_muse_glimmer_weights(reader, backend=backend)
    session = MuseGlimmerResidentSession(loaded, max_context=128, prefill_chunk=32)
    try:
        ids = list(range(1, 17))
        logits = session.prefill(ids)
        assert logits.shape == (384,)
        assert np.isfinite(logits).all()

        # Decode after prefill matches a fresh prefill's final row. Prefill
        # uses W4A16 (rows=16) while decode uses local32 (rows=1), so compare
        # within the bf16 output floor rather than bit-exactly.
        decode_logits = session.decode_step(3)
        assert np.isfinite(decode_logits).all()
        session.reset()
        fresh = session.prefill(ids + [3])
        scale = max(float(np.max(np.abs(fresh))), 1.0)
        assert float(np.max(np.abs(fresh - decode_logits))) < 0.05 * scale

        # Verify uses the exact-rows sibling of the decode owner, so row 0 is
        # bit-identical to decode_step at the same position.
        session.reset()
        session.prefill(ids)
        length = session.length
        verify_logits, _ = session.verify_with_taps([3, 4], (1,))
        session.truncate(length)
        decode_again = session.decode_step(3)
        np.testing.assert_array_equal(verify_logits[0], decode_again)
    finally:
        session.close()
        loaded.free()


def test_tiny_ora_glimmer_llm_generate(tmp_path):
    """The public LLM entry path resolves, loads, and generates on the IQ mix."""
    from hipengine import LLM, SamplingParams

    path = tmp_path / "tiny-ora-glimmer.gguf"
    _tiny_glimmer_ora(path)
    llm = LLM(
        str(path), backend="hip_gfx1100", max_sequence_length=128,
        speculative_mtp_serving="off",
    )
    try:
        outputs = llm.generate("Hello", SamplingParams(max_tokens=4, ignore_eos=True))
        assert len(outputs) == 1 and isinstance(outputs[0], str)
        generator = llm._get_text_generator()
        assert generator.execution_path == "muse_glimmer_gguf_resident_ar"
        assert type(generator._session).__name__ == "MuseGlimmerResidentSession"
    finally:
        llm.close()
