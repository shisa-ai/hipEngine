"""Inkling 2's live stream against its parser on the finished output."""
import json

import pytest

from hipengine.chat.inkling2 import Inkling2ChatParser
from hipengine.server.chat_output import _split_reasoning

PARSER = Inkling2ChatParser()
M, E, S = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
THINK, TEXT, TOOL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
CALL = f'{M}write{TOOL}{{"name":"write","args":{{"path":"a.py","text":"if x[0] == \\"}}\\":\\n  {{"}}}}{E}'
OUTPUTS = [
    "Plain answer without any markers, 5 < 6 <| and more.",
    f"{M}{TEXT}answer{E}{S}",
    f"{M}{THINK}plan{E}{M}{TEXT}answer, a < b and <|end{E}{S}",
    f"{M}{THINK}plan{E}\n {M}{TEXT}  spaces stay \n{E}{S}",
    f"{M}{THINK}cut off while thin",
    f"{M}{THINK}plan{E}{M}{TEXT}cut off <|end_mess",
    f"{M}{THINK}plan{E}{CALL}{S}",
    f"{M}{TEXT}Writing both.{E}{CALL}{CALL}{S}",
    f'{M}write{TOOL}{{"name":"write","args":{{}}}}{E}{S}',
]


def _stream(text, width, names=("write",)):
    stream, events = PARSER.tool_stream(names), []
    for offset in range(0, len(text), width):
        events.extend(stream.feed(text[offset : offset + width]))
    if not stream.buffered:
        events.extend(stream.finish())
    return stream, events


def _joined(events, field):
    return "".join(event[3] for event in events if event[0] == field)


@pytest.mark.parametrize("width", [1, 2, 3, 7, 13, 10_000])
@pytest.mark.parametrize("text", OUTPUTS)
def test_stream_agrees_with_the_parser_on_the_whole_output(text, width):
    stream, events = _stream(text, width)
    parsed = PARSER.parse(text)
    whole = _split_reasoning(parsed.content)
    assert not stream.buffered and not parsed.invalid_blocks
    assert _joined(events, "reasoning_content") == whole.reasoning_content
    assert _joined(events, "content") == whole.content == stream.content
    calls = [(name, json.loads(arguments)) for field, _, name, arguments in events if field == "tool"]
    assert calls == [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls]


@pytest.mark.parametrize("text,sent", [
    (f'{M}write{TOOL}{{"name":"write","args":{{', ""),  # Cut off inside a call.
    (f'{M}write{TOOL}{{"name":"other","args":{{}}}}{E}', ""),
    (f'{M}unknown{TOOL}{{"name":"unknown","args":{{}}}}{E}', ""),
    (f"{M}{TEXT}first{E}{M}stray{TEXT}second{E}", "first"),
    (f"{M}{TEXT}first{E}{M}no channel{E}", "first"),
])
@pytest.mark.parametrize("width", [1, 5, 10_000])
def test_what_is_not_valid_is_left_to_the_parser(text, sent, width):
    stream, events = _stream(text, width)
    assert stream.buffered and stream.content == sent
    assert [event for event in events if event[0] == "tool"] == []


def test_every_piece_is_sent_as_soon_as_no_marker_can_begin_in_it():
    stream = PARSER.tool_stream(())
    for piece in (M, THINK):
        assert list(stream.feed(piece)) == []
    assert list(stream.feed("Let me")) == [("reasoning_content", -1, "", "Let me")]
    assert list(stream.feed(" see <|end_")) == [("reasoning_content", -1, "", " see ")]
    assert list(stream.feed("x")) == [("reasoning_content", -1, "", "<|end_x")]
