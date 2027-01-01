"""One decode loop serves whole answers and streams."""
from types import SimpleNamespace

import pytest

from hipengine.generation.registry import FinishDetails, GenerationOutput
from hipengine.generation.token_steps import run_steps, stream_steps

TEXT = ["He", "llo \xe2", "\x82", "\xac", "!", "<end>"]  # A euro sign in three tokens.


class _Tokenizer:
    def decode(self, tokens):
        return b"".join(TEXT[t].encode("latin-1") for t in tokens).decode("utf-8", "replace")

    def incremental_decoder(self):
        import codecs

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return SimpleNamespace(feed=lambda tokens: "".join(decoder.decode(TEXT[t].encode("latin-1")) for t in tokens))


def _steps(events, widths=(1, 2, 1, 2)):
    tokens = []
    try:
        for width in widths:
            tokens += range(len(tokens), len(tokens) + width)
            if len(tokens) < len(TEXT):
                events.append(len(tokens))
                yield tokens
    except GeneratorExit:
        events.append("closed")
        raise
    return GenerationOutput(text=_Tokenizer().decode(tokens), generated_token_ids=tuple(tokens),
                            finish_details=FinishDetails(reason="stop"))


def test_both_ways_give_the_same_answer():
    whole = run_steps(_steps([]))
    chunks = list(stream_steps(_steps([]), _Tokenizer()))
    assert "".join(chunk.text for chunk in chunks) == whole.text == "Hello €!<end>"
    assert [chunk.text for chunk in chunks] == ["He", "llo ", "€", "!<end>"]
    assert [chunk.finish_details for chunk in chunks[:-1]] == [None] * 3
    assert chunks[-1].finish_details == whole.finish_details
    assert tuple(chunks[-1].generated_token_ids) == whole.generated_token_ids


def test_text_arrives_before_the_next_step_runs():
    events = []
    stream = stream_steps(_steps(events), _Tokenizer())
    assert next(stream).text == "He" and events == [1]
    assert next(stream).text == "llo " and events == [1, 3]
    stream.close()
    assert events == [1, 3, "closed"]


def test_a_tokenizer_without_a_decoder_gives_one_chunk():
    (chunk,) = stream_steps(_steps([]), SimpleNamespace())
    assert chunk.text == "Hello €!<end>" and chunk.finish_details.reason == "stop"


def test_an_error_in_the_loop_reaches_the_reader():
    def broken():
        yield [0]
        raise ValueError("lost")

    stream = stream_steps(broken(), _Tokenizer())
    assert next(stream).text == "He"
    with pytest.raises(ValueError, match="lost"):
        next(stream)
