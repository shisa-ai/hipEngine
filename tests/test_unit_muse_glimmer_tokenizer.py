"""Unit tier: Muse Glimmer GGUF tokenizer recipe selection (hermetic)."""

from __future__ import annotations

from pathlib import Path

from hipengine.loading.gguf import GGUFModelInfo
from hipengine.tokenization.gguf import MuseGlimmerGGUFTokenizer


def _info(pre: str) -> GGUFModelInfo:
    metadata = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": ["a", "b", "<|end|>"],
        "tokenizer.ggml.merges": [],
        "tokenizer.ggml.token_type": [1, 1, 3],
        "tokenizer.ggml.bos_token_id": 2,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.eot_token_id": 2,
        "tokenizer.ggml.add_bos_token": True,
    }
    return GGUFModelInfo(Path("x.gguf"), 3, 32, metadata, (), 0)


def test_muse_glimmer_tokenizer_selects_recipe_from_pretokenizer() -> None:
    for pre, recipe in (
        ("llama4", "muse_glimmer"),
        ("inkling2", "muse_glimmer_inkling2"),
    ):
        tokenizer = MuseGlimmerGGUFTokenizer.from_gguf_info(_info(pre))
        assert tokenizer.encoder_recipe == recipe
        assert tokenizer.encode("ab", add_special_tokens=False) == [0, 1]
        assert tokenizer.encode("ab", add_special_tokens=True) == [2, 0, 1]
