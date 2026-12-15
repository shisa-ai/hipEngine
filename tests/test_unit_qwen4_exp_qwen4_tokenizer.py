"""The ``qwen4`` pre-tokenizer recipe: whole-token lookup and no normalization."""

from __future__ import annotations

from pathlib import Path

import pytest

from hipengine.loading.gguf import GGUFModelInfo
from hipengine.tokenization.gguf import Qwen4ExpGGUFTokenizer, bytes_to_unicode

_BYTE_MAP = bytes_to_unicode()


def _byte_text(text: str) -> str:
    """Return a pre-token as the ByteLevel alphabet sees it."""

    return "".join(_BYTE_MAP[byte] for byte in text.encode("utf-8"))


def _info(pre: str, tokens: list[str], merges: list[str]) -> GGUFModelInfo:
    return GGUFModelInfo(
        path=Path("toy-qwen4exp.gguf"),
        version=3,
        alignment=32,
        metadata={
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": pre,
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.token_type": [1] * len(tokens),
            "tokenizer.ggml.eos_token_id": 0,
            "tokenizer.ggml.padding_token_id": 0,
        },
        tensors=(),
        tensor_data_offset=0,
    )


def _ids(tokens: list[str], *pieces: str) -> list[int]:
    return [tokens.index(piece) for piece in pieces]


def test_qwen4_takes_a_whole_pre_token_from_the_vocabulary_before_merging() -> None:
    # "abc" is a token, but only "a b" can be merged, so merges stop at "ab" + "c".
    tokens = ["a", "b", "c", "ab", "abc"]

    qwen4 = Qwen4ExpGGUFTokenizer.from_gguf_info(_info("qwen4", tokens, ["a b"]))
    qwen35 = Qwen4ExpGGUFTokenizer.from_gguf_info(_info("qwen35", tokens, ["a b"]))

    assert qwen4.ignore_merges is True
    assert qwen35.ignore_merges is False
    assert qwen4.encode("abc") == [4]
    assert qwen35.encode("abc") == [3, 2]
    # Text the vocabulary cannot merge falls back to its characters either way.
    assert qwen4.encode("cab") == qwen35.encode("cab") == [2, 3]


def test_qwen4_does_not_normalize_decomposed_text() -> None:
    composed = _byte_text("é")
    pieces = [_byte_text("e")[0], _byte_text("\u0301")[0], _byte_text("\u0301")[1]]
    tokens = [*pieces, *composed, composed]
    # NFC output reaches the composed token only through this merge.
    merges = [f"{composed[0]} {composed[1]}"]

    qwen4 = Qwen4ExpGGUFTokenizer.from_gguf_info(_info("qwen4", tokens, merges))
    qwen35 = Qwen4ExpGGUFTokenizer.from_gguf_info(_info("qwen35", tokens, merges))

    decomposed = "e\u0301"
    assert qwen4.encode(decomposed) == _ids(tokens, *pieces)
    assert qwen35.encode(decomposed) == [tokens.index(composed)]
    assert qwen4.encode("é") == qwen35.encode("é") == [tokens.index(composed)]
    assert qwen4.decode(qwen4.encode(decomposed)) == decomposed


def test_qwen4_exp_tokenizer_rejects_other_pre_types() -> None:
    with pytest.raises(ValueError, match="got 'gpt2'/'qwen2'"):
        Qwen4ExpGGUFTokenizer.from_gguf_info(_info("qwen2", ["a"], []))
