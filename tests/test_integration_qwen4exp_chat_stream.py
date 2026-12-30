"""Chat streaming with Qwen4's protocol: the text comes at once, and calls after they have been checked."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hipengine.chat.qwen4_exp import Qwen4ExpTextStream, Qwen4ExpToolParser  # noqa: E402
from hipengine.generation import GenerationOutput, GenerationStreamChunk, TokenLogprob  # noqa: E402
from hipengine.server import ServerConfig, create_app  # noqa: E402
from tests.support.server_api_fakes import FakeLLM  # noqa: E402
from tests.support.server_api_support import _sse_payloads  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}}}]
CALL = ("<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=lines>\n3\n</parameter>\n"
        "</function>\n</tool_call>")


def _post(text, *, stream, tools=True, width=3, **fields):
    fake = FakeLLM(outputs=[text], stream_chunks=[text[i : i + width] for i in range(0, len(text), width)])
    fake.chat_tool_parser = Qwen4ExpToolParser()
    fake.model_owned_tool_grammar = True
    client = TestClient(create_app(ServerConfig(model="fake-path", served_model_name="fake-model"), llm=fake))
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "go"}], "stream": stream, **fields}
    response = client.post("/v1/chat/completions", json=body | ({"tools": TOOLS} if tools else {}))
    assert response.status_code == 200, response.text
    return _sse_payloads(response.text) if stream else response.json()["choices"][0]


def _deltas(payloads):
    return [choice["delta"] for payload in payloads for choice in payload.get("choices", [])]


@pytest.mark.parametrize("width", [1, 3, 50])
@pytest.mark.parametrize("text", [
    "Just text, a < b and </b>.\n",
    f"\n\nI will write it.\n\n{CALL}",
    f"{CALL}\n{CALL}",
    f"First.\n{CALL}\nThen more text.",
    "<think>A plan.</think>\n\nThe answer is 42 <tool",
    f"<think>I need a file.</think>\n\nWriting it now.\n{CALL}",
])
def test_streamed_chat_matches_the_complete_reply(text, width):
    whole = _post(text, stream=False)
    deltas = _deltas(payloads := _post(text, stream=True, width=width))
    message = whole["message"]
    assert not any("error" in payload for payload in payloads)
    for field in ("reasoning_content", "content"):
        assert "".join(delta.get(field) or "" for delta in deltas).split() == (message.get(field) or "").split()
    calls, expected = [call for delta in deltas for call in delta.get("tool_calls", [])], message.get("tool_calls", [])
    assert {call["index"] for call in calls} == set(range(len(expected)))
    for index, call in enumerate(expected):
        parts = [part["function"] for part in calls if part["index"] == index]
        assert [part["name"] for part in parts if "name" in part] == [call["function"]["name"]]
        assert json.loads("".join(part.get("arguments", "") for part in parts)) == json.loads(call["function"]["arguments"])
    finish = [choice["finish_reason"] for payload in payloads for choice in payload.get("choices", [])]
    assert finish[-1] == whole["finish_reason"] and not any(finish[:-1])


def test_text_arrives_while_the_model_writes():
    words = "one two three four five six seven eight nine ten"
    parts = [delta["content"] for delta in _deltas(_post(f"{words}\n{CALL}", stream=True)) if delta.get("content")]
    assert len(parts) > 10 and "".join(parts) == words


def test_a_malformed_call_ends_as_without_streaming():
    text = "Text first.<tool_call>\nnothing usable\n</tool_call>"
    whole, payloads = _post(text, stream=False), _post(text, stream=True)
    assert "".join(delta.get("content") or "" for delta in _deltas(payloads)) == "Text first."  # It has been sent.
    last = payloads[-1]["choices"][0]
    assert last["finish_details"] == whole["finish_details"] and whole["finish_details"]["reason"] == "invalid_tool_call"


def test_streamed_logprobs_match_the_complete_reply():
    tokens = ["Hello", " there", "."]
    logprobs = tuple(TokenLogprob(token_id=i, token_text=text, logprob=-0.1 * (i + 1)) for i, text in enumerate(tokens))
    results = []
    for tools in (False, True):
        fake = FakeLLM(
            detailed_outputs=[GenerationOutput(text="".join(tokens), token_logprobs=logprobs)],
            stream_chunks=[GenerationStreamChunk(text=text, token_logprobs=(entry,)) for text, entry in zip(tokens, logprobs)])
        fake.chat_tool_parser = Qwen4ExpToolParser()
        fake.supports_stream_logprobs = fake.model_owned_tool_grammar = True
        client = TestClient(create_app(ServerConfig(model="fake-path", served_model_name="fake-model"), llm=fake))
        response = client.post("/v1/chat/completions", json={
            "model": "fake-model", "messages": [{"role": "user", "content": "go"}], "stream": True, "logprobs": True,
            **({"tools": TOOLS} if tools else {})})
        results.append([entry["logprob"] for payload in _sse_payloads(response.text) for choice in payload.get("choices", [])
                        for entry in (choice.get("logprobs") or {}).get("content") or ()])
    assert results[0] == results[1] == [entry.logprob for entry in logprobs]


def test_only_a_possible_mark_and_space_are_held_back():
    stream = Qwen4ExpTextStream()
    said = [[delta[3] for delta in stream.feed(text)] for text in (" \n", "a <", "b", "  ", "</tool", "s>", " <tool_c", "all>x")]
    assert said == [[], ["a"], [" <b"], [], [], ["  </tools>"], [], []]
    assert stream.buffered and stream.content == "a <b  </tools>"
