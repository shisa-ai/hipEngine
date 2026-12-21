"""Dense Llama BF16 checkpoints with the lossless 12-bit weight codec."""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from tests._llama_tiny import (
    TINY_LLAMA_CONFIG,
    TINY_LLAMA_EOS,
    bf16_round,
    tiny_llama_reference_decode,
    write_tiny_llama_checkpoint,
    write_tiny_llama_tokenizer,
)
from hipengine.loading.materialize import float_array_to_bf16_bits
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-llama-coded")
    return write_tiny_llama_checkpoint(directory)


def _route_counts(monkeypatch):
    from hipengine.runtime import llama_prefill

    counts = {
        "coded_bf16": 0,
        "coded_f32": 0,
        "fp8_bf16": 0,
        "fp8_f32": 0,
        "bf16_bf16": 0,
        "bf16_f32": 0,
        "wmma": 0,
    }
    names = {
        "coded_bf16": "dense_gemv_coded_out_bf16",
        "coded_f32": "dense_gemv_coded_out_f32",
        "fp8_bf16": "dense_gemv_fp8_out_bf16",
        "fp8_f32": "dense_gemv_fp8_out_f32",
        "bf16_bf16": "dense_gemv_out_bf16",
        "bf16_f32": "dense_gemv_bf16_f32_out",
        "wmma": "dense_prefill_wmma_out_bf16",
    }
    for key, name in names.items():
        original = getattr(llama_prefill, name)

        def wrapped(*args, _key=key, _original=original, **kwargs):
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(llama_prefill, name, wrapped)
    return counts


def test_coded_checkpoint_loads_and_routes_bit_identical_decode(
    tiny_checkpoint, monkeypatch
):
    from hipengine.llm import LLM, SamplingParams
    from hipengine.loading.llama_safetensors import llama_load_provenance
    from hipengine.loading.safetensors import load_weight_index

    path, _f32, bf16 = tiny_checkpoint
    counts = _route_counts(monkeypatch)
    llm = LLM(str(path), max_sequence_length=64)
    try:
        prompt_ids = llm.tokenize("hello world")
        outputs = llm.generate_detailed("hello world", SamplingParams(max_tokens=4))
        public_text = llm.generate("hello world", SamplingParams(max_tokens=4))
        driver = llm._get_text_generator()
        inner = getattr(driver, "_inner", driver)
        loaded = inner._runner.loaded
        index = load_weight_index(path)
        provenance = llama_load_provenance(loaded, index)
        coded_names = sorted(loaded.coded_weights)
        lm_head_coded = loaded.lm_head_coded is not None
        assert llm.resolved_quant == "bf16"
        assert llm.resolved_backend in {"hip_gfx1100", "hip_gfx1151"}
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    reference_tokens, _ = tiny_llama_reference_decode(
        bf16,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert len(public_text) == 1 and isinstance(public_text[0], str)
    assert len(coded_names) == 15
    assert lm_head_coded is True
    assert provenance["coded_12bit_tensors"] == coded_names
    assert provenance["coded_12bit_exception_count"] > 0
    assert counts["coded_bf16"] > 0
    assert counts["coded_f32"] > 0
    assert counts["fp8_bf16"] == 0
    assert counts["bf16_bf16"] == 0
    assert counts["bf16_f32"] == 0
    assert counts["wmma"] == 0


def test_wide_prefill_uses_bf16_shadow_and_strict_uses_bf16(tiny_checkpoint, monkeypatch):
    from hipengine.llm import LLM, SamplingParams

    path, _f32, bf16 = tiny_checkpoint
    counts = _route_counts(monkeypatch)
    prompt = " ".join(["hello", "world"] * 4)
    llm = LLM(str(path), max_sequence_length=64)
    try:
        prompt_ids = llm.tokenize(prompt)
        outputs = llm.generate_detailed(prompt, SamplingParams(max_tokens=3))
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()
    reference_tokens, _ = tiny_llama_reference_decode(
        bf16,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=3,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert counts["wmma"] > 0
    assert counts["coded_bf16"] > 0
    assert counts["coded_f32"] > 0
    assert counts["bf16_bf16"] == 0

    counts.update({key: 0 for key in counts})
    strict = LLM(str(path), max_sequence_length=64, execution_profile="strict")
    try:
        strict_outputs = strict.generate_detailed("hello world", SamplingParams(max_tokens=4))
    finally:
        close = getattr(strict, "close", None)
        if callable(close):
            close()
    strict_ref, _ = tiny_llama_reference_decode(
        bf16,
        TINY_LLAMA_CONFIG,
        np.asarray(strict.tokenize("hello world"), dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert strict_outputs[0].generated_token_ids == strict_ref
    assert counts["coded_bf16"] == 0
    assert counts["coded_f32"] == 0


def test_high_escape_weights_fall_back_to_plain_bf16(tmp_path, monkeypatch):
    from hipengine.llm import LLM, SamplingParams

    directory, _f32, _bf16 = write_tiny_llama_checkpoint(tmp_path / "wide")
    weights = load_file(str(directory / "model.safetensors"))
    rng = np.random.default_rng(123)
    wide = {}
    for name, values in weights.items():
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 2 and name != "model.embed_tokens.weight":
            bits = float_array_to_bf16_bits(array)
            mask = rng.random(bits.shape) < 0.01
            bits[mask] = np.uint16(0x2000)
            array = (bits.astype(np.uint32) << 16).view(np.float32)
        wide[name] = np.ascontiguousarray(array, dtype=np.float32)
    save_file(wide, str(directory / "model.safetensors"))
    write_tiny_llama_tokenizer(directory)
    reference = {name: bf16_round(values) for name, values in wide.items()}

    counts = _route_counts(monkeypatch)
    llm = LLM(str(directory), max_sequence_length=64)
    try:
        prompt_ids = llm.tokenize("hello world")
        outputs = llm.generate_detailed("hello world", SamplingParams(max_tokens=4))
        driver = llm._get_text_generator()
        inner = getattr(driver, "_inner", driver)
        coded_names = sorted(inner._runner.loaded.coded_weights)
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()
    reference_tokens, _ = tiny_llama_reference_decode(
        reference,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert coded_names == []
    assert counts["coded_bf16"] == 0
    assert counts["coded_f32"] == 0
    assert counts["bf16_bf16"] > 0
    assert counts["bf16_f32"] > 0
