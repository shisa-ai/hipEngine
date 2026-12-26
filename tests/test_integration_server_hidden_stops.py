"""An engine leaves out the stop that it found. Every answer of the server ends at the client's string all the same."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hipengine.generation import GenerationOutput, GenerationStreamChunk, TokenLogprob
from hipengine.generation.engine_loop import stop_safe_chunks
from hipengine.generation.finish import answer_end, visible_tokens
from hipengine.server import ServerConfig, create_app
from tests.support.server_api_fakes import FakeLLM

WORDS = (" seven", ",", " eight", " nine", " ten", "<end>", "\n")
SAID = (0, 1, 2, 1, 3, 1, 4, 5)
DECODED = ["".join(WORDS[token] for token in SAID[:count]) for count in range(1, len(SAID) + 1)]


class Engine(FakeLLM):
    """Ends and streams an answer by the rules that the real generators use."""

    def tokenize(self, text):
        ids = []
        while text:
            index = next((index for index, word in enumerate(WORDS) if text.startswith(word)), None)
            if index is None:
                raise ValueError(f"no token for {text!r}")
            ids.append(index)
            text = text[len(WORDS[index]):]
        return tuple(ids)

    def detokenize(self, token_ids, *, skip_special=False):
        return "".join(WORDS[token] for token in token_ids)

    def count_tokens(self, text):
        return len(text.split())

    def _said(self, params):
        for count in range(1, len(SAID) + 1):
            ended = answer_end(params, SAID[:count], 5)
            yield SAID[:count], (TokenLogprob(SAID[count - 1], WORDS[SAID[count - 1]], -0.5),), ended
            if ended:
                return

    def generate_detailed(self, prompts, params):
        *_, (ids, _, ended) = steps = list(self._said(params))
        shown = visible_tokens(ids, ended)
        records = tuple(record for _, records, _ in steps for record in records)
        return [GenerationOutput(self.detokenize(shown), generated_token_ids=ids, finish_details=ended,
                                 token_logprobs=visible_tokens(records, ended)) for _ in prompts]

    def stream_detailed(self, prompt, params):
        pending = []
        for ids, records, ended in self._said(params):
            chunk = GenerationStreamChunk(WORDS[ids[-1]], records, finish_details=ended, generated_token_ids=ids if ended else None)
            yield from stop_safe_chunks(pending, ids[-1], chunk, params)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(ServerConfig(model="unused", served_model_name="m"), llm=Engine())) as client:
        yield client


def ask(client, *, chat, stream, **extra):
    body = {"model": "m", "max_tokens": 20, "stream": stream, **extra}
    body |= {"messages": [{"role": "user", "content": "Count"}]} if chat else {"prompt": "Count"}
    response = client.post("/v1/chat/completions" if chat else "/v1/completions", json=body)
    assert response.status_code == 200, response.text
    answers = ([json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")] if stream
               else [response.json()])
    choices = [choice for answer in answers for choice in answer["choices"]]
    text = "".join((choice.get("delta") or choice.get("message") or {}).get("content") or choice.get("text") or ""
                   for choice in choices)
    records = [choice["logprobs"] for choice in choices if choice.get("logprobs")]
    said = [(record["token"], record["logprob"]) for part in records for record in part["content"]] if chat else [
        pair for part in records for pair in zip(part["tokens"], part["token_logprobs"], strict=True)]
    return text, choices[-1]["finish_reason"], choices[-1]["finish_details"], said


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stop, text, matched", [
    (None, " seven, eight, nine, ten", None),
    (",", " seven", ","),
    (" nine,", " seven, eight,", " nine,"),
    ("nine,", " seven, eight, ", "nine,"),  # The engine finds " nine,", and that space belongs to the text.
    (["ten", "eight,"], " seven, ", "eight,"),
    ("igh", " seven, e", "igh"),  # No token begins or ends there, so only the server can find it.
    ("elf", " seven, eight, nine, ten", None),
])
def test_all_answers_end_at_the_string_and_name_it(client, chat, stop, text, matched):
    for stream in (False, True):
        for logprobs in ({}, {"logprobs": True if chat else 1}):
            got, reason, details, records = ask(client, chat=chat, stream=stream, **({"stop": stop} if stop else {}), **logprobs)
            assert (got.strip() if chat else got) == (text.strip() if chat else text), (stream, logprobs)
            assert reason == "stop" and details.get("matched_stop") == matched
            assert details["reason"] == ("stop" if matched else "eos") and "stop_sequence" not in details
            if logprobs:
                # Every whole token of the text has its record. What a stop left of a token has no probability.
                whole = [WORDS[token] for index, token in enumerate(SAID) if text.startswith(DECODED[index])]
                assert [token for token, score in records if score == -0.5] == whole


def test_the_end_of_a_tool_call_is_there_for_the_parser():
    """The server itself has the engine stop at it."""
    from hipengine.generation import FinishDetails
    from hipengine.server.finish import _with_hidden_stop

    texts = {(7, 8): "}</tool_call>"}
    call = '<tool_call>{"name":"read","arguments":{}'
    for kind in (GenerationOutput, GenerationStreamChunk):
        hidden = kind(call, finish_details=FinishDetails("stop", stop_sequence=(7, 8)))
        whole = _with_hidden_stop(hidden, texts)
        assert whole.text == call + "}</tool_call>"
        assert _with_hidden_stop(whole, texts) is whole  # Also what an engine leaves in the text.
        for ended in (FinishDetails("eos", eos_token_id=7), FinishDetails("stop", stop_sequence=(9,)), None):
            other = kind(call, finish_details=ended)
            assert _with_hidden_stop(other, texts) is other
