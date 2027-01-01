"""Tokenizers that a server uses in the threads of its requests, while the engine is busy (``thread_safe``)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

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


def _families():
    from hipengine.generation.gemma4_gguf import Gemma4GGUFGenerator
    from hipengine.generation.hy4_gguf import Hy4GGUFGenerator
    from hipengine.generation.laguna_gguf import LagunaGGUFGenerator
    from hipengine.generation.llama_dense import LlamaDenseGenerator
    from hipengine.generation.maple import MapleGenerator
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator, NemochonkTernaryGenerator
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
    from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator

    return (Gemma4GGUFGenerator, Hy4GGUFGenerator, LagunaGGUFGenerator, LlamaDenseGenerator, MapleGenerator,
            MuseGlimmerGGUFGenerator, NemochonkGenerator, NemochonkTernaryGenerator, Qwen35GGUFBringupGenerator,
            Qwen4ExpGGUFTextGenerator)


class _ReadOnlyTokenizer:
    """Any tokenizer's methods, on words of digits."""

    thread_safe = True

    def encode(self, text, **_options):
        return [int(word) for word in text.split()]

    encode_special = encode

    def decode(self, ids, **_options):
        return " ".join(map(str, ids))


@pytest.mark.parametrize("family", _families(), ids=lambda family: family.__name__)
def test_a_generator_only_reads_its_tokenizer_for_text(family):
    """The service runs these methods beside the engine, so they may touch neither its state nor the device."""

    class Bare(family):
        def __setattr__(self, name, value):
            raise AssertionError(f"wrote {name}")

    # Without ``__init__`` there is nothing else to read: any other attribute raises. Where the tokenizer is a property,
    # its own fields stand for it. It is built under a lock (Qwen3.5) or when the service is made (Gemma 4).
    tokenizer = _ReadOnlyTokenizer()
    fields = {"Gemma4GGUFGenerator": {"_tokenizer": tokenizer},
              "Qwen35GGUFBringupGenerator": {"_tokenizer_value": tokenizer, "_tokenizer_lock": Lock()}}.get(
                  family.__name__, {"tokenizer": tokenizer}) | {"_closed": False}
    generator = object.__new__(Bare)
    for name, value in fields.items():
        object.__setattr__(generator, name, value)
    assert tuple(generator.tokenize("7 8 9")) == (7, 8, 9)
    if callable(getattr(generator, "count_tokens", None)):
        assert generator.count_tokens("7 8 9") == 3
    if callable(getattr(generator, "detokenize", None)):
        assert generator.detokenize((7, 8)) == "7 8"
    assert vars(generator) == fields
