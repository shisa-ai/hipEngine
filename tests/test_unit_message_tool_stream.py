"""The live streams of chat formats made of messages, against their parsers on the finished output."""
import json
import random

import pytest

from hipengine.chat.inkling2 import Inkling2ChatParser
from hipengine.chat.muse_glimmer import MuseGlimmerToolParser
from hipengine.server.chat_output import _split_reasoning

INKLING, MUSE = Inkling2ChatParser(), MuseGlimmerToolParser()
M, E, S = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
THINK, TEXT, TOOL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
CALL = f'{M}write{TOOL}{{"name":"write","args":{{"path":"a.py","text":"if x[0] == \\"}}\\":\\n  {{"}}}}{E}'
INKLING_OUTPUTS = [
    "Plain answer without any markers, 5 < 6 <| and more.",
    f"{M}{TEXT}answer{E}{S}",
    "  def f():\n    return 1\n\n  ",  # Blank space beside plain text is text.
    " \n ",
    f"loose text \n {M}{TEXT}answer{E} \n after  {S}",
    f" \n {M}{TEXT}answer{E} \n {S}",
    f"{M}{THINK}plan{E}{M}{TEXT}answer, a < b and <|end{E}{S}",
    f"{M}{THINK}plan{E}\n {M}{TEXT}  spaces stay \n{E}{S}",
    f"{M}{THINK}cut off while thin",
    f"{M}{THINK}plan{E}{M}{TEXT}cut off <|end_mess",
    f"{M}{THINK}plan{E}{CALL}{S}",
    f"{M}{TEXT}Writing both.{E}{CALL}{CALL}{S}",
    f'{M}write{TOOL}{{"name":"write","args":{{}}}}{E}{S}',
]


START, MESSAGE, EOM, EOT = "<|start|>assistant", "<|message|>", "<|eom|>", "<|eot|>"
ATEM = (f' to=write{MESSAGE}<atem:function_calls>\n<atem:invoke name="write">\n'
        '<atem:parameter name="path">a.py</atem:parameter>\n<atem:parameter name="text">if a < b:\n  "x"</atem:parameter>\n'
        '<atem:parameter name="mode">420</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
MUSE_OUTPUTS = [
    f" to=user{MESSAGE}answer, a < b and <|eo then{EOT}",
    f"{MESSAGE}answer without a recipient{EOT}",
    f" to=self{MESSAGE}plan{EOM}{START} to=user{MESSAGE}  spaces stay \n{EOT}",
    f" to=self{MESSAGE}plan{EOM} to=user{MESSAGE}no start marker{EOT}",
    f" to=self{MESSAGE}cut off while thin",
    f" to=self{MESSAGE}plan{EOM}{START} to=user{MESSAGE}cut off <|eo",
    f" to=self{MESSAGE}plan{EOM}{START} to=commentary{MESSAGE}Writing both.{EOM}{START}{ATEM}{EOM}{START}{ATEM}{EOT}",
    f"{ATEM}{EOT}",
]
WRITE = {"write": {"path": {"type": "string"}, "text": {"type": "string"}, "mode": {"type": "integer"}}}
TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": WRITE["write"]}}}]


def _stream(parser, text, width):
    stream, events = parser.tool_stream(WRITE), []
    for offset in range(0, len(text), width):
        events.extend(stream.feed(text[offset : offset + width]))
    if not stream.buffered:
        assert stream.state == "text"
        events.extend(stream.finish())
    return stream, events


def _joined(events, field):
    return "".join(event[3] for event in events if event[0] == field)


@pytest.mark.parametrize("width", [1, 2, 3, 7, 13, 10_000])
@pytest.mark.parametrize("parser,text", [
    *((INKLING, text) for text in INKLING_OUTPUTS), *((MUSE, text) for text in MUSE_OUTPUTS)])
def test_stream_agrees_with_the_parser_on_the_whole_output(parser, text, width):
    stream, events = _stream(parser, text, width)
    parsed = parser.parse(text, tools=TOOLS)
    whole = _split_reasoning(parsed.content)
    assert not stream.buffered and not parsed.invalid_blocks
    assert _joined(events, "reasoning_content") == whole.reasoning_content
    assert _joined(events, "content") == whole.content == stream.content
    calls = [(name, json.loads(arguments)) for field, _, name, arguments in events if field == "tool"]
    assert calls == [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls]


@pytest.mark.parametrize("parser,text,sent", [
    (INKLING, f'{M}write{TOOL}{{"name":"write","args":{{', ""),  # Cut off inside a call.
    (INKLING, f'{M}write{TOOL}{{"name":"other","args":{{}}}}{E}', ""),
    (INKLING, f'{M}unknown{TOOL}{{"name":"unknown","args":{{}}}}{E}', ""),
    (INKLING, f"{M}{TEXT}first{E}{M}stray{TEXT}second{E}", "first"),
    (INKLING, f"{M}{TEXT}first{E}{M}no channel{E}", "first"),
    (MUSE, ATEM[:-30], ""),
    (MUSE, f"{ATEM.replace('write', 'other')}{EOT}", ""),
    (MUSE, f" to=user{MESSAGE}first{EOM}{START} to=write{MESSAGE}not a call{EOT}", "first"),
    (MUSE, "no frame at all", ""),
    (MUSE, f" to=user{MESSAGE}first{EOM}{START} to=us", "first"),
])
@pytest.mark.parametrize("width", [1, 5, 10_000])
def test_what_is_not_valid_is_left_to_the_parser(parser, text, sent, width):
    stream, events = _stream(parser, text, width)
    assert stream.buffered and stream.content == sent
    assert [event for event in events if event[0] == "tool"] == []


@pytest.mark.parametrize("parser,header,partial", [(INKLING, (M, THINK), "<|end_"), (MUSE, (" to=", f"self{MESSAGE}"), "<|eo")])
def test_every_piece_is_sent_as_soon_as_no_marker_can_begin_in_it(parser, header, partial):
    stream = parser.tool_stream({})
    for piece in header:
        assert list(stream.feed(piece)) == []
    assert list(stream.feed("Let me")) == [("reasoning_content", -1, "", "Let me")]
    assert list(stream.feed(f" see {partial}")) == [("reasoning_content", -1, "", " see ")]
    assert list(stream.feed("x")) == [("reasoning_content", -1, "", f"{partial}x")]


@pytest.mark.parametrize("parser,outputs", [(INKLING, INKLING_OUTPUTS), (MUSE, MUSE_OUTPUTS)])
def test_the_pieces_in_which_the_text_arrives_do_not_matter(parser, outputs):
    rng = random.Random(0)
    for text in outputs:
        joined = set()
        for _ in range(60):
            stream, events, at = parser.tool_stream(WRITE), [], 0
            while at < len(text):
                piece = text[at : at + rng.choice((1, 2, 3, 8, 20))]
                at += len(piece)
                events.extend(stream.feed(piece))
            events.extend(stream.finish())
            joined.add((_joined(events, "content"), _joined(events, "reasoning_content")))
        whole = _split_reasoning(parser.parse(text, tools=TOOLS).content)
        assert joined == {(whole.content, whole.reasoning_content)}, text
