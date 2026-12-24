import json

import pytest

from hipengine.chat.nemochonk import MistralV15ToolParser
from hipengine.server.chat_output import _ReasoningSplitter, _split_reasoning

PARSER = MistralV15ToolParser()
CALL = '[TOOL_CALLS]write[ARGS]{"path": "a.py", "text": "if x[0] == \\"}\\":\\n  {\\\\"}'
OUTPUTS = [
    "Plain answer.",
    "[THINK]Let me see.[/THINK]The answer is 5 < 6, or a[TOOL] \n\n and more.</s>",
    "  leading and trailing \n",
    "[THINK]plan [TOOL_CALLS]not a call[/THINK]Done",
    f"[THINK]x[/THINK]{CALL}",
    f"I will write it. \n{CALL}</s>",
    f"One.\n{CALL}\n{CALL}</s>",
    '[TOOL_CALLS]write[CALL_ID]abc[ARGS] {"n": {"m": [1, {"k": "é\\u00e9"}]}}',
    "[TOOL_CALLS]write[ARGS]{}",
]


def _stream(text, width, names=("write",)):
    splitter, stream = _ReasoningSplitter(model_tags=PARSER.reasoning_tags), PARSER.tool_stream(names)
    events = []

    def take(parts):
        for part in parts:
            if part.field == "content":
                events.extend(stream.feed(part.text))
            else:
                events.append((part.field, -1, "", part.text))

    for offset in range(0, len(text), width):
        take(splitter.feed_parts(text[offset : offset + width]))
    take(splitter.finish_parts())
    if not stream.buffered and stream.state == "text":
        events.extend(stream.finish())
    return stream, events


def _joined(events, field):
    return "".join(event[3] for event in events if event[0] == field)


def _calls(events):
    names = [event[2] for event in events if event[2]]
    return [
        (name, json.loads("".join(e[3] for e in events if e[0] == "tool" and e[1] == index)))
        for index, name in enumerate(names)
    ]


@pytest.mark.parametrize("width", [1, 2, 3, 7, 13, 10_000])
@pytest.mark.parametrize("text", OUTPUTS)
def test_stream_agrees_with_the_parser_on_the_whole_output(text, width):
    stream, events = _stream(text, width)
    parsed = PARSER.parse(text)
    whole = _split_reasoning(parsed.content)
    assert not stream.buffered and not parsed.invalid_blocks
    assert _joined(events, "reasoning_content") == whole.reasoning_content
    assert _joined(events, "content") == stream.content == whole.content.strip()
    assert _calls(events) == [(call.name, json.loads(call.arguments)) for call in parsed.tool_calls]


@pytest.mark.parametrize("text", OUTPUTS)
def test_output_cut_anywhere_never_streams_what_the_parser_would_not_keep(text):
    for cut in range(len(text)):
        stream, events = _stream(text[:cut], 1)
        parsed = PARSER.parse(text[:cut])
        if parsed.invalid_blocks and stream.state == "text":
            continue  # cut inside a marker after a complete call: the server compares the calls
        whole = _split_reasoning(parsed.content)
        assert whole.reasoning_content == _joined(events, "reasoning_content").strip(), cut
        if stream.state == "arguments":
            assert whole.content.strip().startswith(stream.content.strip()), cut
        elif stream.buffered:  # the server sends the rest of the parser's content
            assert whole.content.lstrip().startswith(stream.content), cut
        else:
            assert whole.content.strip() == stream.content.strip(), cut


def test_text_and_arguments_leave_before_they_are_complete():
    stream = PARSER.tool_stream(["write"])
    assert _joined(stream.feed("Hello wor"), "content") == "Hello wor"
    events = list(stream.feed('ld.[TOOL_CALLS]write[ARGS]{"text": "first li'))
    assert _joined(events, "content") == "ld."
    assert _joined(events, "tool") == '{"text": "first li'


@pytest.mark.parametrize("call", [
    '[TOOL_CALLS]unknown[ARGS]{"a": 1}',
    "[TOOL_CALLS]write[ARGS][1]",
    "[TOOL_CALLS]write {}[TOOL_CALLS]write[ARGS]{}",
    "[TOOL_CALLS]write",
])
@pytest.mark.parametrize("width", [1, 10_000])
def test_unexpected_calls_are_left_to_the_parser(call, width):
    stream, events = _stream(f"Text. {call}", width)
    assert stream.buffered
    assert events and all(event[0] == "content" for event in events)
    assert stream.content == "Text."
