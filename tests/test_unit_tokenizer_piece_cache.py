"""Unit tests for bounded per-piece tokenizer prompt caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from hipengine.tokenization.gguf import Qwen35GGUFTokenizer, bytes_to_unicode
from hipengine.tokenization.piece_cache import PieceTokenCache


def _tokenizer() -> Qwen35GGUFTokenizer:
    byte_map = bytes_to_unicode()
    tokens = tuple(byte_map[i] for i in range(256)) + ("<s>", "<e>")
    return Qwen35GGUFTokenizer(
        tokens=tokens,
        merges=(),
        token_types=(1,) * 256 + (3, 3),
        eos_token_id=256,
    )


def _uncached(tokenizer: Qwen35GGUFTokenizer, text: str) -> list[int]:
    return [
        int(token_id)
        for token_id in tokenizer.encoder.encode(text, add_special_tokens=False).ids
    ]


def test_piece_cache_lru_bound_and_oversized_entry() -> None:
    cache = PieceTokenCache(max_bytes=100)
    assert cache.max_entry_bytes == 12
    cache.put("a" * 10, [1, 2])  # 10 text + 8 ids = 18 > 12: skipped
    assert cache.entry_count == 0
    for index in range(10):
        cache.put(f"k{index}", [index, index + 1])  # 2 + 8 = 10
    assert cache.entry_count == 10 and cache.total_bytes == 100
    assert cache.get("k0") is not None  # refresh k0 as most recently used
    cache.put("nn", [99, 100])  # 2 + 8 = 10; evicts k1, not k0
    assert cache.get("k1") is None
    assert cache.get("k0") is not None
    assert cache.get("nn") is not None
    assert cache.evictions == 1
    assert cache.hits == 3
    assert cache.misses == 1


def test_tokenizer_piece_cache_matches_direct_encode_and_hits_repeated_pieces() -> None:
    tokenizer = _tokenizer()
    system = "hello world " * 40
    first = f"<s>system:{system}<e>"
    second = f"<s>user:new question<e><s>assistant:"
    text = first + second
    assert len(text) >= 256
    expected = _uncached(tokenizer, text)
    assert tokenizer.encode(text) == expected
    assert tokenizer._piece_cache.misses > 0
    hits_before = tokenizer._piece_cache.hits
    later = f"{first}<s>user:follow up<e><s>assistant:"
    assert tokenizer.encode(later) == _uncached(tokenizer, later)
    assert tokenizer._piece_cache.hits > hits_before


def test_tokenizer_piece_cache_preserves_special_token_boundaries() -> None:
    tokenizer = _tokenizer()
    text = "<s>" + ("abc <s> def " * 30) + "<e>tail"
    assert len(text) >= 256
    expected = _uncached(tokenizer, text)
    assert tokenizer.encode(text) == expected
    # allow_special=False must treat literal added tokens as ordinary bytes.
    protected = tokenizer.encode(text, allow_special=False)
    ordinary = tokenizer._get_ordinary_encoder().encode(text, add_special_tokens=False).ids
    assert protected == [int(token_id) for token_id in ordinary]
    assert protected != expected


def test_a_fresh_tokenizer_may_be_used_by_several_threads_at_once() -> None:
    """A server tokenizes new requests in their own threads while the engine works (``thread_safe``)."""

    assert Qwen35GGUFTokenizer.thread_safe
    texts = [f"<s>user:{index} " + "abc def " * (4 + 20 * index) + "<e>" for index in range(16)]
    special = [_uncached(_tokenizer(), text) for text in texts]
    ordinary = [_tokenizer().encode(text, allow_special=False) for text in texts]
    for _ in range(5):
        tokenizer, start = _tokenizer(), Barrier(8)
        # Small enough that entries are dropped while others are read.
        tokenizer._piece_cache = PieceTokenCache(max_bytes=20_000)

        def work(lane: int) -> bool:
            start.wait()
            return all(
                tokenizer.encode(texts[i]) == special[i]
                and tokenizer.encode(texts[i], allow_special=False) == ordinary[i]
                and tokenizer.decode(special[i]) == texts[i]
                for i in [(lane * 5 + step) % 16 for step in range(16)]
            )

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(work, range(8)))


def test_tokenizer_piece_cache_skips_short_inputs() -> None:
    tokenizer = _tokenizer()
    text = "<s>short<e>"
    assert tokenizer.encode(text) == _uncached(tokenizer, text)
    assert tokenizer._piece_cache.entry_count == 0
