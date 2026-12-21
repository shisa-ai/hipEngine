"""Dense Llama checkpoints with weight-only FP8 linear weights."""

from __future__ import annotations

import numpy as np
import pytest

from tests._llama_tiny import (
    TINY_LLAMA_CONFIG,
    TINY_LLAMA_EOS,
    tiny_llama_reference_decode,
    write_tiny_llama_fp8_checkpoint,
)
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def tiny_fp8_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-llama-fp8")
    return write_tiny_llama_fp8_checkpoint(directory)


def _route_counts(monkeypatch):
    from hipengine.runtime import llama_prefill

    counts = {"fp8_bf16": 0, "fp8_f32": 0, "bf16_bf16": 0, "bf16_f32": 0, "wmma": 0}
    names = {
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


def test_fp8_checkpoint_loads_metadata_and_matches_reference(tiny_fp8_checkpoint, monkeypatch):
    from hipengine.llm import LLM, SamplingParams
    from hipengine.loading.llama_safetensors import llama_load_provenance
    from hipengine.loading.safetensors import load_weight_index

    path, shadow, fp8_names = tiny_fp8_checkpoint
    counts = _route_counts(monkeypatch)
    llm = LLM(str(path), max_sequence_length=64)
    try:
        prompt_ids = llm.tokenize("hello world")
        outputs = llm.generate_detailed("hello world", SamplingParams(max_tokens=4))
        driver = llm._get_text_generator()
        inner = getattr(driver, "_inner", driver)
        loaded = inner._runner.loaded
        index = load_weight_index(path)
        provenance = llama_load_provenance(loaded, index)
        fp8_loaded = set(loaded.fp8_weights)
        lm_head_fp8 = loaded.lm_head_fp8 is not None
        assert llm.resolved_quant == "bf16"
        assert llm.resolved_backend in {"hip_gfx1100", "hip_gfx1151"}
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    reference_tokens, _ = tiny_llama_reference_decode(
        shadow,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert fp8_loaded == set(fp8_names)
    assert lm_head_fp8 is True
    assert provenance["weight_only_fp8_tensors"] == sorted(fp8_names)
    assert "f8_e4m3_per_channel" in provenance["source_storage_formats"]
    assert provenance["runtime_quant"] == "bf16"
    assert counts["fp8_bf16"] > 0
    assert counts["fp8_f32"] > 0
    assert counts["bf16_bf16"] == 0
    assert counts["bf16_f32"] == 0
    assert counts["wmma"] == 0


def test_wide_prefill_falls_back_to_bf16_shadow_and_decode_uses_fp8(
    tiny_fp8_checkpoint, monkeypatch
):
    from hipengine.llm import LLM, SamplingParams

    path, shadow, _fp8_names = tiny_fp8_checkpoint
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
        shadow,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=3,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert len(prompt_ids) == 8
    assert outputs[0].generated_token_ids == reference_tokens
    assert counts["wmma"] > 0
    assert counts["fp8_bf16"] > 0
    assert counts["fp8_f32"] > 0
    assert counts["bf16_bf16"] == 0
    assert counts["bf16_f32"] == 0


def test_strict_profile_uses_bf16_shadow_not_fp8_decode(tiny_fp8_checkpoint, monkeypatch):
    from hipengine.llm import LLM, SamplingParams

    path, shadow, _fp8_names = tiny_fp8_checkpoint
    counts = _route_counts(monkeypatch)
    llm = LLM(str(path), max_sequence_length=64, execution_profile="strict")
    try:
        prompt_ids = llm.tokenize("hello world")
        outputs = llm.generate_detailed("hello world", SamplingParams(max_tokens=4))
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    reference_tokens, _ = tiny_llama_reference_decode(
        shadow,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert counts["fp8_bf16"] == 0
    assert counts["fp8_f32"] == 0


def test_non_pow2_scales_run_through_the_fp8_decode_path(tmp_path, monkeypatch):
    from hipengine.llm import LLM, SamplingParams

    path, shadow, _fp8_names = write_tiny_llama_fp8_checkpoint(
        tmp_path / "fp8-nonpow2", pow2_scales=False
    )
    counts = _route_counts(monkeypatch)
    llm = LLM(str(path), max_sequence_length=64)
    try:
        prompt_ids = llm.tokenize("hello world")
        outputs = llm.generate_detailed("hello world", SamplingParams(max_tokens=4))
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    reference_tokens, _ = tiny_llama_reference_decode(
        shadow,
        TINY_LLAMA_CONFIG,
        np.asarray(prompt_ids, dtype=np.int64),
        max_new_tokens=4,
        eos_token_id=TINY_LLAMA_EOS,
    )
    assert outputs[0].generated_token_ids == reference_tokens
    assert counts["fp8_bf16"] > 0
    assert counts["fp8_f32"] > 0
