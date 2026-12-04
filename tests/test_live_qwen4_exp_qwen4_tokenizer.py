"""Qwen4-35B-A3B tokenization from the real GGUF vocabulary against pinned IDs.

The pinned IDs come from the reference `Qwen/Qwen4-35B-A3B`
`tokenizer-compat/tokenizer.json` loaded with HuggingFace `tokenizers`
(BPE, `ignore_merges: true`, no normalizer). On a 438-text battery (prose, code,
CJK, emoji, decomposed Unicode, random strings) the GGUF-reconstructed
tokenizer matched it exactly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hipengine.loading.gguf import scan_gguf
from hipengine.tokenization.gguf import Qwen4ExpGGUFTokenizer

UNSLOTH_PART0 = Path(
    "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)


def _tokenizer() -> Qwen4ExpGGUFTokenizer:
    if not UNSLOTH_PART0.exists():
        pytest.skip(f"local Qwen4-35B-A3B shard missing: {UNSLOTH_PART0}")
    return Qwen4ExpGGUFTokenizer.from_gguf_info(scan_gguf(UNSLOTH_PART0))


@pytest.mark.parametrize(
    ("text", "ids"),
    (
        ("Hello, world!", [9419, 11, 1814, 0]),
        ("こんにちは", [85951]),
        ("def fibonacci(n):", [727, 73111, 1393, 1590]),
        ("The quick brown fox jumps over the lazy dog.", [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13]),
        ("<think></think>I'm fine, thanks! 🚀", [248068, 248069, 40, 2688, 6699, 11, 9061, 0, 10838, 248, 222]),
        ("  two  spaces ", [220, 1330, 220, 12258, 220]),
        ("x=1;y=2\n", [87, 28, 16, 68460, 28, 17, 198]),
        # Decomposed "e" + combining acute stays three tokens: no NFC pass.
        ("e\u0301", [68, 52033]),
        ("café", [895, 56868]),
    ),
)
def test_qwen4_tokenizer_matches_reference_ids(text: str, ids: list[int]) -> None:
    tokenizer = _tokenizer()

    assert tokenizer.ignore_merges is True
    assert tokenizer.encode(text) == ids
    assert tokenizer.decode(ids) == text


def test_qwen4_tokenizer_keeps_the_shared_special_tokens() -> None:
    tokenizer = _tokenizer()

    assert tokenizer.bos_token_id is None
    assert tokenizer.add_bos_token is False
    assert tokenizer.encode("hi", add_special_tokens=True) == tokenizer.encode("hi")
    assert tokenizer.eos_token_id == 248_046
    assert tokenizer.padding_token_id == 248_044
    assert tokenizer.stop_token_ids == (248_046,)
    assert tokenizer.token_to_id["<|im_start|>"] == 248_045
    assert tokenizer.token_to_id["<|im_end|>"] == 248_046
    assert tokenizer.token_to_id["<think>"] == 248_068
    assert len(tokenizer.tokens) == 248_320
