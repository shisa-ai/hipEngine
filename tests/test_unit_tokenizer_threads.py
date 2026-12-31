"""Tokenizers that a server uses in the threads of its requests, while the engine is busy (``thread_safe``)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from hipengine.tokenization.gguf import Qwen35GGUFTokenizer
from hipengine.tokenization.llama_dense import LlamaDenseTokenizer
from hipengine.tokenization.maple import MapleTokenizer
from hipengine.tokenization.nemochonk import TekkenTokenizer
from tests._nemochonk_tiny import write_tiny_tekken


def _words():
    encoder = Tokenizer(models.WordLevel({"<unk>": 0, "abc": 1, "def": 2, "ghi": 3}, unk_token="<unk>"))
    encoder.pre_tokenizer = pre_tokenizers.Whitespace()
    return encoder


def _dense(_path):
    return LlamaDenseTokenizer(encoder=_words(), vocab_size=4, eos_token_id=0, bos_token_id=None, chat_style="none")


def _maple(_path):
    return MapleTokenizer(encoder=_words(), vocab_size=4, eos_token_id=0, bos_token_id=0)


def _tekken(path):
    return TekkenTokenizer.from_file(write_tiny_tekken(path, vocab_size=256))


@pytest.mark.parametrize("make", [_dense, _maple, _tekken])
def test_a_fresh_tokenizer_gives_every_thread_what_it_gives_one(make, tmp_path):
    texts = [" ".join(["abc", "def", "ghi", "x"][(i * k) % 4] for k in range(1, 40 + i)) for i in range(16)]
    alone = make(tmp_path)
    encode = "encode_special" if isinstance(alone, TekkenTokenizer) else "encode"
    ids = [tuple(getattr(alone, encode)(text)) for text in texts]
    back = [alone.decode(one) for one in ids]
    assert type(alone).thread_safe is True
    for _ in range(5):
        tokenizer, start = make(tmp_path), Barrier(8)

        def work(lane):
            start.wait()
            return all(tuple(getattr(tokenizer, encode)(texts[i])) == ids[i] and tokenizer.decode(ids[i]) == back[i]
                       for i in [(lane * 5 + step) % 16 for step in range(16)])

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(work, range(8)))


def test_all_served_text_tokenizers_say_so():
    for tokenizer in (Qwen35GGUFTokenizer, LlamaDenseTokenizer, MapleTokenizer, TekkenTokenizer):
        assert tokenizer.thread_safe is True
