"""When an answer ends: one rule for ordinary decoding, for verified drafts and for the final trim."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.generation.engine_loop import stop_safe_chunks
from hipengine.generation.finish import answer_end, held_tokens, hidden_tokens, visible_tokens
from hipengine.generation.registry import FinishDetails, GenerationStreamChunk, TokenLogprob
from hipengine.speculative.streaming import chain_finish_index, trim_speculative_output

END, OWN_END = 2, 3
CASES = {
    # What the model would say, the request, and: tokens in the answer, reason, tokens that are not text.
    "end token": ((5, 6, END, 7), {}, (3, "eos", 1)),
    "end token ignored": ((5, 6, END, 7), dict(ignore_eos=True), (4, "length", 0)),
    "end token before the minimum": ((5, END, 6, END), dict(min_tokens=3), (4, "eos", 1)),
    "end token at the minimum": ((5, 6, END, 7), dict(min_tokens=3), (3, "eos", 1)),
    "end token that is also named": ((5, END, 6, 7), dict(stop_token_ids=(END,)), (2, "eos", 1)),
    "named, ignored as end": ((5, END, 6, 7), dict(stop_token_ids=(END,), ignore_eos=True), (2, "stop", 1)),
    "stop token": ((5, 6, 7, 8), dict(stop_token_ids=(6, 9)), (2, "stop", 1)),
    "stop token before the minimum": ((5, 6, 7, 8), dict(stop_token_ids=(6,), min_tokens=3), (2, "stop", 1)),
    "sequence": ((5, 6, 7, 8), dict(stop_token_sequences=((6, 7),)), (3, "stop", 2)),
    "sequence before the minimum": ((5, 6, 7, 8), dict(stop_token_sequences=((6, 7),), min_tokens=4), (3, "stop", 2)),
    "the longest sequence": ((5, 6, 7, 8), dict(stop_token_sequences=((7,), (5, 6, 7), (6, 7))), (3, "stop", 3)),
    "a sequence that only begins": ((5, 6, 9, 6), dict(stop_token_sequences=((6, 7),)), (4, "length", 0)),
    "stop on the last token": ((5, 6, 7, 8), dict(stop_token_ids=(8,)), (4, "stop", 1)),
    "nothing": ((5, 6, 7, 8), {}, (4, "length", 0)),
}


def request(**how):
    return SimpleNamespace(**dict(eos_token_id=None, stop_token_ids=(), stop_token_sequences=(), min_tokens=0,
                                  ignore_eos=False, max_tokens=4) | how)


@pytest.mark.parametrize("case", CASES)
def test_token_by_token(case):
    said, how, (count, reason, hidden) = CASES[case]
    ends = [answer_end(request(**how), said[:n], END) for n in range(1, len(said) + 1)]
    assert ends[:count - 1] == [None] * (count - 1)
    ended = ends[count - 1]
    assert ended.reason == reason and hidden_tokens(ended) == hidden
    if reason == "stop":  # Details of a route that names no stop.
        assert hidden_tokens(FinishDetails("stop"), said[:count], request(**how)) == hidden


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("published", [0, 1, 2])
def test_verified_drafts_end_at_the_same_token(case, published):
    said, how, (count, reason, _) = CASES[case]
    ask = request(**how)
    controls = dict(eos_token_id=END, stop_token_ids=ask.stop_token_ids, stop_token_sequences=ask.stop_token_sequences,
                    min_tokens=ask.min_tokens, ignore_eos=ask.ignore_eos)
    if published < count:
        found = chain_finish_index(said[published:], published_tokens=said[:published], generated_tokens=published, **controls)
        assert (None if found is None else (published + found[0] + 1, found[1].reason)) == (
            None if reason == "length" else (count, reason))
    tail = trim_speculative_output(said, max_tokens=4, **controls)
    assert (len(tail.token_ids), tail.finish_reason) == (count, reason)


@pytest.mark.parametrize("case", CASES)
def test_a_stream_and_a_whole_answer_have_the_same_text_and_records(case):
    said, how, (count, _, hidden) = CASES[case]
    ask, pending, published = request(**how), [], []
    for index in range(count):
        ended = answer_end(ask, said[:index + 1], END)
        chunk = GenerationStreamChunk(str(said[index]), (TokenLogprob(said[index], str(said[index])),), finish_details=ended)
        chunks = stop_safe_chunks(pending, said[index], chunk, ask)
        published += chunks
        # Nothing waits that cannot become a stop any more, and nothing goes out that still can.
        assert len(pending) == (0 if ended else held_tokens(said[:index + 1], ask.stop_token_sequences))
    shown = visible_tokens(said[:count], ended)
    assert len(shown) == count - hidden
    assert "".join(chunk.text for chunk in published) == "".join(map(str, shown))
    assert tuple(record.token_id for chunk in published for record in chunk.token_logprobs) == shown
    assert published[-1].finish_details == ended and not any(chunk.finish_details for chunk in published[:-1])


def test_what_may_still_become_a_stop_waits():
    stops = ((5, 6, 7), (6, 9), (8,))
    for tokens, held in (((), 0), ((5,), 1), ((5, 6), 2), ((4, 6), 1), ((5, 6, 5), 1), ((5, 5), 1), ((4,), 0), ((8,), 0)):
        assert held_tokens(tokens, stops) == held
    assert held_tokens((5, 6), ()) == 0 and visible_tokens((5, 6), None) == (5, 6)


def test_a_request_replaces_the_end_token_and_not_the_other_ends():
    for own, token, reason in ((None, END, "eos"), (9, END, None), (9, 9, "eos"), (9, OWN_END, "eos"), (None, OWN_END, "eos")):
        found = answer_end(request(eos_token_id=own), (5, token), END, also=(OWN_END, None))
        assert (found and found.reason) == reason
    assert answer_end(request(), (5, 6), None) is None


@pytest.mark.parametrize("ended, text", [
    (FinishDetails("eos", eos_token_id=END), "56"), (FinishDetails("stop", stop_sequence=(6, END)), "5"),
    (FinishDetails("length", length_limit=3), "562"), (None, "562")])
def test_nemochonk_leaves_out_what_ended_the_answer(ended, text):
    """Its direct calls kept a stop that its streams and the server left out."""
    from hipengine.generation.nemochonk import NemochonkGenerator

    generator = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda tokens, skip_special: "".join(map(str, tokens))))
    assert NemochonkGenerator._decode_generated(generator, (5, 6, END), ended) == text


@pytest.mark.parametrize("ended, text", [(FinishDetails("eos", eos_token_id=END), "56"), (FinishDetails("stop", stop_sequence=(6, END)), "5"),
                                         (FinishDetails("length", length_limit=3), "562")])
def test_qwen_leaves_out_what_ended_the_answer(ended, text):
    """Its direct calls kept the stop, and the end token as ``<|im_end|>``."""
    from hipengine.generation.qwen35_gguf import _gguf_generation_output
    from hipengine.generation.qwen35_paro import _generation_output_from_steps

    tokenizer = SimpleNamespace(decode=lambda tokens: "".join(map(str, tokens)))
    steps = [SimpleNamespace(token_id=token, token_text=str(token), logprob=-0.5, top_logprobs=()) for token in (5, 6, END)]
    for build in (_gguf_generation_output, _generation_output_from_steps):
        output = build(tokenizer, steps, finish_details=ended)
        assert output.text == text == "".join(record.token_text for record in output.token_logprobs)
        assert output.generated_token_ids == (5, 6, END)


@pytest.mark.parametrize("known", [False, True])
def test_a_drafted_answer_whose_end_only_the_engine_finds_is_cut_too(known):
    """A provider can report the length limit for an answer whose last token is the end token."""
    from hipengine.generation.engine_service import EngineService
    from hipengine.generation.registry import GenerationOutput

    said, ended = (5, 6, END), FinishDetails("eos", eos_token_id=END) if known else FinishDetails("length", length_limit=3)
    shown = said[:2] if known else said
    output = GenerationOutput("".join(map(str, shown)), tuple(TokenLogprob(token, str(token), -0.5) for token in shown),
                              finish_details=ended, generated_token_ids=said)
    service = SimpleNamespace(_driver=SimpleNamespace(detokenize=lambda tokens: "".join(map(str, tokens))))
    state = SimpleNamespace(request=request(max_tokens=3, eos_token_id=END, grammar=None, thinking_hard_token_cap=None))
    whole = EngineService._normalize_speculative_output(service, state, output)
    assert (whole.text, whole.generated_token_ids, whole.finish_details.reason) == ("56", said, "eos")
    assert [record.token_id for record in whole.token_logprobs] == [5, 6]
