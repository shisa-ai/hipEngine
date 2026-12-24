"""Chat streaming with the NemoChonk protocol: live text and calls, same answer as without streaming."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hipengine.chat.nemochonk import MistralV15ToolParser  # noqa: E402
from hipengine.generation import GenerationOutput, GenerationStreamChunk, TokenLogprob  # noqa: E402
from hipengine.server import ServerConfig, create_app  # noqa: E402
from tests.support.server_api_fakes import FakeLLM  # noqa: E402
from tests.support.server_api_support import _sse_payloads  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                "required": ["path", "text"],
            },
        },
    }
]
CALL = '[TOOL_CALLS]write[ARGS]{"path": "a.py", "text": "print(1)\\n# }"}'


def _post(text, *, stream, tools, width=4, **fields):
    fake = FakeLLM(outputs=[text], stream_chunks=[text[i : i + width] for i in range(0, len(text), width)])
    fake.chat_tool_parser = MistralV15ToolParser()
    client = TestClient(create_app(ServerConfig(model="fake-path", served_model_name="fake-model"), llm=fake))
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "go"}], "stream": stream, **fields}
    response = client.post("/v1/chat/completions", json=body | ({"tools": TOOLS} if tools else {}))
    assert response.status_code == 200, response.text
    return _sse_payloads(response.text) if stream else response.json()["choices"][0]


def _deltas(payloads):
    return [choice["delta"] for payload in payloads for choice in payload.get("choices", [])]


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("text", [
    "[THINK]Let me think about this.[/THINK]The answer is 42, of course.",
    "No thinking here, just text.\n",
    f"[THINK]I need a file.[/THINK]Writing it now.\n{CALL}{CALL}",
    "[THINK]Short[/THINK]Then [TOOL_CALLS]nothing usable",
])
def test_streamed_chat_matches_the_complete_reply(text, tools):
    if tools and "nothing usable" in text:
        pytest.skip("a malformed call with declared tools is a validation failure, tested below")
    whole = _post(text, stream=False, tools=tools)
    deltas = _deltas(payloads := _post(text, stream=True, tools=tools))
    message = whole["message"]
    joined = lambda field: "".join(delta.get(field) or "" for delta in deltas)  # noqa: E731
    assert not any("error" in payload for payload in payloads)
    assert joined("reasoning_content") == message.get("reasoning_content", "")
    assert joined("content").strip() == (message["content"] or "").strip()
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    expected = message.get("tool_calls", [])
    assert {call["index"] for call in calls} == set(range(len(expected)))
    for index, call in enumerate(expected):
        parts = [part for part in calls if part["index"] == index]
        assert [part["function"]["name"] for part in parts if "name" in part["function"]] == [call["function"]["name"]]
        assert json.loads("".join(part["function"].get("arguments", "") for part in parts)) == json.loads(
            call["function"]["arguments"]
        )
    finish = [choice["finish_reason"] for payload in payloads for choice in payload.get("choices", [])]
    assert finish[-1] == whole["finish_reason"] and not any(finish[:-1])


def test_text_and_arguments_arrive_in_many_deltas():
    text = f"[THINK]{'thinking ' * 8}[/THINK]{'answer ' * 8}{CALL}"
    deltas = _deltas(_post(text, stream=True, tools=True))
    for field in ("reasoning_content", "content"):
        assert sum(bool(delta.get(field)) for delta in deltas) >= 10, field
    assert sum(bool(delta.get("tool_calls")) for delta in deltas) >= 8


def test_malformed_call_with_tools_does_not_finish_as_a_success():
    payloads = _post("[TOOL_CALLS]write[ARGS]{\"path\": bad}", stream=True, tools=True)
    assert any(payload.get("error", {}).get("code") == "invalid_tool_call" for payload in payloads)
    finish = {choice.get("finish_reason") for payload in payloads for choice in payload.get("choices", [])}
    assert not finish & {"stop", "tool_calls"}


def test_streamed_logprobs_match_the_complete_reply():
    tokens = ["[THINK]", "Hm", "[/THINK]", "Hi", " there"]
    logprobs = [
        TokenLogprob(token_id=i, token_text=text, logprob=-0.1 * i, top_logprobs=((i, text, -0.1 * i),))
        for i, text in enumerate(tokens)
    ]
    fake = FakeLLM(
        stream_chunks=[GenerationStreamChunk(t, token_logprobs=(p,)) for t, p in zip(tokens, logprobs)],
        detailed_outputs=[GenerationOutput(text="".join(tokens), token_logprobs=tuple(logprobs))],
    )
    fake.supports_stream_logprobs = True
    fake.chat_tool_parser = MistralV15ToolParser()
    client = TestClient(create_app(ServerConfig(model="fake-path", served_model_name="fake-model"), llm=fake))
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "go"}], "logprobs": True}
    whole = client.post("/v1/chat/completions", json=body).json()["choices"][0]
    payloads = _sse_payloads(client.post("/v1/chat/completions", json=body | {"stream": True}).text)
    streamed = [
        entry["token"]
        for payload in payloads
        for choice in payload.get("choices", [])
        for entry in (choice.get("logprobs") or {}).get("content") or []
    ]
    assert streamed and streamed == [entry["token"] for entry in whole["logprobs"]["content"]]
