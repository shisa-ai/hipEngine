"""Chat streaming with formats made of messages: text arrives live, and the answer is that without streaming."""
import json

import pytest

pytest.importorskip("fastapi")

from hipengine.chat.inkling2 import Inkling2ChatParser  # noqa: E402
from hipengine.chat.muse_glimmer import MuseGlimmerToolParser  # noqa: E402
from tests import test_integration_nemochonk_chat_stream as chat  # noqa: E402

M, E, S = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
THINK, TEXT, TOOL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
CALL = f'{M}write{TOOL}{{"name":"write","args":{{"path":"a.py","text":"print(1)\\n# }}"}}}}{E}'


START, MESSAGE, EOM, EOT = "<|start|>assistant", "<|message|>", "<|eom|>", "<|eot|>"
ATEM = (f'{START} to=write{MESSAGE}<atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="path">1</atem:parameter>\n'
        '<atem:parameter name="text">print(1)</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
BAD_ATEM = f"{START} to=write{MESSAGE}not a call{EOT}"


def _post(parser, text, monkeypatch, **how):
    monkeypatch.setattr(chat, "MistralV15ToolParser", parser)
    return chat._post(text, **how)


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("parser,text", [
    (Inkling2ChatParser, f"{M}{THINK}Let me think about this.{E}{M}{TEXT}The answer is 42, of course.{E}{S}"),
    (Inkling2ChatParser, f"{M}{TEXT}No thinking here, just text.\n{E}{S}"),
    (Inkling2ChatParser, f"{M}{THINK}I need a file.{E}{M}{TEXT}Writing it now.{E}{CALL}{CALL}{S}"),
    (Inkling2ChatParser, f"{M}{THINK}Cut off while"),
    (MuseGlimmerToolParser, f" to=self{MESSAGE}Let me think.{EOM}{START} to=user{MESSAGE}The answer is 42.{EOT}"),
    (MuseGlimmerToolParser, f" to=user{MESSAGE}No thinking here, just text.\n{EOT}"),
    (MuseGlimmerToolParser, f" to=self{MESSAGE}A file.{EOM}{START} to=commentary{MESSAGE}Writing.{EOM}{ATEM}{EOM}{ATEM}{EOT}"),
    (MuseGlimmerToolParser, f" to=self{MESSAGE}Cut off while"),
    (MuseGlimmerToolParser, "no frame at all"),
])
def test_streamed_chat_matches_the_complete_reply(parser, text, tools, monkeypatch):
    if (CALL in text or ATEM in text) and not tools:
        pytest.skip("calls without declared tools are not valid")
    whole = _post(parser, text, monkeypatch, stream=False, tools=tools)
    deltas = chat._deltas(payloads := _post(parser, text, monkeypatch, stream=True, tools=tools))
    message = whole["message"]
    joined = lambda field: "".join(delta.get(field) or "" for delta in deltas)  # noqa: E731
    assert not any("error" in payload for payload in payloads)
    assert joined("reasoning_content") == message.get("reasoning_content", "")
    assert joined("content").strip() == (message["content"] or "").strip()
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    assert [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls] == [
        (call["function"]["name"], json.loads(call["function"]["arguments"])) for call in message.get("tool_calls", [])]
    finish = [choice["finish_reason"] for payload in payloads for choice in payload.get("choices", [])]
    assert finish[-1] == whole["finish_reason"] and not any(finish[:-1])


@pytest.mark.parametrize("parser,text", [
    (Inkling2ChatParser, f"{M}{THINK}{'thinking ' * 8}{E}{M}{TEXT}{'answer ' * 8}{E}{S}"),
    (MuseGlimmerToolParser, f" to=self{MESSAGE}{'thinking ' * 8}{EOM}{START} to=user{MESSAGE}{'answer ' * 8}{EOT}"),
])
def test_reasoning_and_text_arrive_in_many_deltas(parser, text, monkeypatch):
    deltas = chat._deltas(_post(parser, text, monkeypatch, stream=True, tools=False))
    for field in ("reasoning_content", "content"):
        assert sum(bool(delta.get(field)) for delta in deltas) >= 10, field


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("parser,text", [
    (Inkling2ChatParser, f'{M}{TEXT}Before.{E}{M}write{TOOL}{{"name":"other","args":{{}}}}{E}{S}'),
    (MuseGlimmerToolParser, f" to=user{MESSAGE}Before.{EOM}{BAD_ATEM}"),
])
def test_a_malformed_call_is_reported_as_in_the_complete_reply(parser, text, tools, monkeypatch):
    whole, payloads = (_post(parser, text, monkeypatch, stream=stream, tools=tools) for stream in (False, True))
    last = [choice for payload in payloads for choice in payload.get("choices", [])][-1]
    assert last["finish_reason"] == whole["finish_reason"] and last["finish_details"] == whole["finish_details"]
    assert last["finish_details"]["reason"] == ("invalid_tool_call" if tools else "stop")
    deltas = chat._deltas(payloads)
    content = "".join(delta.get("content") or "" for delta in deltas)
    assert content == ("Before." if tools else whole["message"]["content"])  # Sent before the call was known.
    assert not any("tool_calls" in delta for delta in deltas)
