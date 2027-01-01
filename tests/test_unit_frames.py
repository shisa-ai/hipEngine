"""Requests that are generators, alone and several at a time on the shared scheduler."""

from __future__ import annotations

from contextlib import closing
from threading import RLock

import pytest

from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.frames import FrameRunner, Pass, TextStream, Written, answer, chunks
from hipengine.generation.registry import FinishDetails, GenerationOutput, GenerationRequest, TokenLogprob


class Pairs:
    """Every second token completes a letter."""

    def __init__(self):
        self.tokens = []

    def feed(self, tokens):
        before = len(self.tokens) // 2
        self.tokens += tokens
        return text_of(self.tokens)[before:]


def text_of(tokens):
    return "".join(chr(97 + sum(tokens[i:i + 2]) % 26) for i in range(0, len(tokens) - 1, 2))


class Model:
    """The next token is a function of the last one. A pass writes as many tokens as the prompt's first token says."""

    frames_draft, frame_allowance = True, 4

    def __init__(self, part=3):
        self.part, self.passes, self.live, self.opened, self.read = part, [], 0, [], []
        self.tokenize, self.detokenize, self.make_decoder = (lambda text: tuple(map(ord, text))), text_of, Pairs
        self._lock = RLock()
        self.fail = None

    def prepare(self, *, max_sequence_length=None):
        self.prepared = True

    def prepare_request(self, request):
        if request.grammar is not None:
            raise NotImplementedError("no grammars")
        return request

    def validate_length(self, prompt, tokens):
        if prompt + tokens > 200:
            raise ValueError("too long")

    def open_frame(self, request, index, prompt, *, drafts=False):
        if len(prompt) > 90:
            raise MemoryError("no room")
        self.live += 1
        self.opened.append((index, drafts))
        try:
            yield 0
            for at in range(0, len(prompt), self.part):
                self.read.append(prompt[0])
                yield min(at + self.part, len(prompt))
            tokens, width = [prompt[-1] % 7 + 1], prompt[0]
            logprobs = [TokenLogprob(tokens[0], "", -1.0)] if request.logprobs else []
            while True:
                for end, token in enumerate(tokens, 1):
                    if end == request.max_tokens or token == request.eos_token_id:
                        finish = (FinishDetails("eos", eos_token_id=token) if token == request.eos_token_id
                                  else FinishDetails("length", length_limit=end))
                        shown = tokens[:end - (finish.reason == "eos")]
                        return GenerationOutput(text_of(shown), generated_token_ids=tuple(tokens[:end]), finish_details=finish,
                                                token_logprobs=tuple(logprobs[:len(shown)]), prompt_tokens=len(prompt))
                yield Written(list(tokens), list(logprobs))
                found = yield Pass((width, tokens[-1]))
                tokens += found
                if request.logprobs:
                    logprobs += [TokenLogprob(token, "", -1.0) for token in found]
        finally:
            self.live -= 1

    def run_passes(self, passes):
        self.passes.append([asked.work for asked in passes])
        if self.fail is not None and len(self.passes) == self.fail:
            raise RuntimeError("the device is gone")
        results = []
        for width, token in self.passes[-1]:
            found = []
            for _ in range(width):
                token = (token * 5 + 3) % 97
                found.append(token)
            results.append(found)
        return results

    def create_resident_model_runner(self, *, capacity=None):
        return FrameRunner(self, capacity=capacity or 4)


PROMPTS = (1, 2, 3, 4, 5), (3, 9), (2, 8, 8, 8, 8, 8, 8, 8), (1, 1, 1)


def request(*prompts, tokens=13, **extra):
    return GenerationRequest(prompts=prompts, max_tokens=tokens, **{"temperature": 0.0, "top_p": 1.0, "ignore_eos": True, **extra})


def driver(model, capacity=4, **config):
    return closing(SubmitPollTextGenerator(model, config=EngineLoopConfig(
        max_active_requests=capacity, prefill_decode_policy="fair", prefix_cache="off", **config)))


def alone(model, asked):
    return [answer(model.open_frame(asked, i, prompt), model.run_passes) for i, prompt in enumerate(asked.prompts)]


@pytest.mark.parametrize("extra", [{}, {"tokens": 1}, {"tokens": 2}, {"eos_token_id": 23, "ignore_eos": False}, {"logprobs": True}], ids=str)
@pytest.mark.parametrize("capacity", [1, 2, 4])
def test_together_they_answer_as_alone(capacity, extra):
    model, asked = Model(), request(*PROMPTS, **extra)
    expected = alone(model, asked)
    model.passes.clear()
    with driver(model, capacity) as running:
        submissions = [running.submit_detailed(request(prompt, **extra)) for prompt in PROMPTS]
        while not all(map(running.generation_complete, submissions)):
            running.poll(max_ticks=1)
        assert sum((list(running.take_result(submission)) for submission in submissions), []) == expected
        widths = running._runner.observability_snapshot()["passes_by_requests"]
    assert not model.live
    if extra.get("tokens", 13) > 2:
        assert max(map(len, model.passes)) == capacity
    assert widths == {n: sum(len(found) == n for found in model.passes) for n in set(map(len, model.passes))}


def test_rows_that_accept_more_wait_for_the_others_and_share_their_passes():
    model = Model()
    with driver(model) as running:
        running.generate_detailed(request((1, 5), (5, 5), (1, 6), tokens=40))
    # The second needs 8 passes and the others 39. While it has more than four tokens in hand it stays out.
    widths = [len(found) for found in model.passes]
    assert len(model.passes) <= 41 and sum(any(width == 5 for width, _ in found) for found in model.passes) == 8
    assert widths.count(3) >= 7 and len(widths) - 1 - widths[::-1].index(3) > 25


def test_an_answer_streams_whole_letters_with_their_log_probabilities():
    model, asked = Model(), request((2, 4, 6), tokens=9, logprobs=True, stop_token_sequences=((1, 2),))
    whole, = alone(model, asked)
    for found in (list(chunks(model.open_frame(asked, 0, asked.prompts[0]), model.run_passes, TextStream(asked, Pairs()))),
                  streamed(model, asked)):
        assert "".join(chunk.text for chunk in found) == whole.text
        assert sum((chunk.token_logprobs for chunk in found), ()) == whole.token_logprobs
        assert found[-1].finish_details == whole.finish_details and found[-1].generated_token_ids == whole.generated_token_ids
        for chunk in found[:-1]:
            assert len(chunk.token_logprobs) == 2 * len(chunk.text)


def streamed(model, asked):
    found = []
    with driver(model) as running:
        submission = running.submit_detailed(asked)
        while not running.generation_complete(submission):
            found += [event.stream_chunk for event in running.poll(max_ticks=1) if event.stream_chunk is not None]
        running.take_result(submission)
    return [chunk for chunk in found if chunk.text or chunk.finish_details]


def test_tokens_that_may_be_a_stop_wait_and_then_come():
    stream = TextStream(request((1,), stop_token_sequences=((4, 5, 6),)), Pairs())
    assert stream.take([1, 2]).text == text_of([1, 2])
    assert stream.take([1, 2, 3, 4]).text == "" and stream.take([1, 2, 3, 4, 5]).text == ""
    assert stream.take([1, 2, 3, 4, 5, 7]).text == text_of([3, 4, 5, 7])
    ended = GenerationOutput(text_of([1, 2, 3, 4, 5, 7]), generated_token_ids=(1, 2, 3, 4, 5, 7, 4, 5, 6),
                             finish_details=FinishDetails("stop", stop_sequence=(4, 5, 6)))
    assert stream.take(ended.generated_token_ids, output=ended).text == ""
    with pytest.raises(RuntimeError, match="beginning"):
        stream.take(ended.generated_token_ids, output=GenerationOutput("other", finish_details=ended.finish_details))


def test_a_prompt_is_read_in_parts_while_others_write():
    model = Model()
    with driver(model, max_prefill_chunk_tokens=3, round_prefill_token_budget=3) as running:
        short = running.submit_detailed(request((1, 1), tokens=30))
        for _ in range(3):
            running.poll(max_ticks=1)
        before = len(model.passes)
        long = running.submit_detailed(request((2,) * 30, tokens=3))
        while model.read.count(2) < 10:
            running.poll(max_ticks=1)
        assert len(model.passes) - before >= 8
        for submission in (short, long):
            while not running.generation_complete(submission):
                running.poll(max_ticks=1)
    assert not model.live


def test_one_that_is_cancelled_gives_back_what_it_has_and_its_neighbour_goes_on():
    model = Model()
    with driver(model) as running:
        first, second = (running.submit_detailed(request(prompt, tokens=20)) for prompt in PROMPTS[:2])
        for _ in range(6):
            running.poll(max_ticks=1)
        assert model.live == 2
        running.abort_submission(first, reason="disconnect")
        assert model.live == 1
        while not running.generation_complete(second):
            running.poll(max_ticks=1)
        assert running.take_result(second) == alone(model, request(PROMPTS[1], tokens=20))
    assert not model.live


def test_what_the_model_cannot_do_is_refused_before_it_is_queued():
    model = Model()
    with driver(model) as running:
        for asked, error in ((request((1,), grammar=object()), NotImplementedError), (request((1,) * 80, tokens=150), ValueError)):
            with pytest.raises(error):
                running.generate_detailed(asked)
        with pytest.raises(MemoryError):
            running.generate_detailed(request((1,) * 95))
        assert not model.live and not running._runner.rows
        assert running.generate_detailed(request((1, 2), tokens=0))[0].generated_token_ids == ()


def test_one_without_memory_waits_for_the_others_to_end():
    model = Model()
    opened, room = model.open_frame, 2

    def open_frame(request, index, prompt, *, drafts=False):
        if model.live >= room:
            raise MemoryError("no room")
        return (yield from opened(request, index, prompt, drafts=drafts))

    model.open_frame = open_frame
    with driver(model) as running:
        submissions = [running.submit_detailed(request(prompt)) for prompt in PROMPTS]
        most = 0
        while not all(map(running.generation_complete, submissions)):
            running.poll(max_ticks=1)
            most = max(most, model.live)
        assert most == room and sum((list(running.take_result(each)) for each in submissions), []) == sum(
            (alone(model, request(prompt)) for prompt in PROMPTS), [])
        room = 0
        with pytest.raises(MemoryError, match="no room"):
            running.generate_detailed(request(PROMPTS[0]))
        room = 1
        assert len(running.generate_detailed(request(PROMPTS[0]))) == 1


def test_a_failed_pass_ends_the_requests_that_shared_it():
    model = Model()
    model.fail = 3
    with driver(model) as running, pytest.raises(RuntimeError, match="the device is gone"):
        running.generate_detailed(request(*PROMPTS[:2]))
    assert not model.live


@pytest.mark.parametrize("named", [False, True])  # A drafter that is no MTP head of the model is asked for by name.
def test_drafted_requests_say_so_to_their_frame(named):
    model = Model()
    if named:
        model.supports_speculative_mtp = False
    with driver(model) as running:
        assert running.supports_bounded_generic_speculative_children and running.supports_speculative_mtp is not named
        submission, = running.submit_speculative_many_detailed((request((3, 1), tokens=7),))
        plain = running.submit_detailed(request((3, 1), tokens=7))
        for each in (submission, plain):
            while not running.generation_complete(each):
                running.poll(max_ticks=1)
        assert running.take_result(submission) == running.take_result(plain)
    assert model.opened == [(0, True), (0, False)]
