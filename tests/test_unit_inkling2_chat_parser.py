"""Inkling 2 message-channel parsing (format from the GGUF chat template)."""

import json

from hipengine.chat.inkling2 import Inkling2ChatParser

M, E, S = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
THINK, TEXT, TOOL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"


def parse(text):
    return Inkling2ChatParser().parse(text)


def test_thinking_and_text_channels():
    out = parse(f"{M}{THINK}plan{E}{M}{TEXT}answer{E}{S}")
    assert out.content == "<think>plan</think>answer"
    assert out.tool_calls == () and out.invalid_blocks == ()


def test_text_without_thinking_and_plain_text():
    assert parse(f"{M}{TEXT}answer{E}{S}").content == "answer"
    assert parse("no markers at all").content == "no markers at all"


def test_unclosed_thinking_at_length_limit_stays_open():
    assert parse(f"{M}{THINK}still going").content == "<think>still going"


def test_tool_call_channel():
    out = parse(f'{M}{THINK}need weather{E}{M}get_weather{TOOL}{{"name":"get_weather","args":{{"city":"Paris"}}}}{E}{S}')
    assert out.content == "<think>need weather</think>"
    assert [(c.name, json.loads(c.arguments)) for c in out.tool_calls] == [("get_weather", {"city": "Paris"})]


def test_malformed_tool_call_is_reported_not_dropped():
    out = parse(f'{M}get_weather{TOOL}{{"name":"other","args":{{}}}}{E}')
    assert out.tool_calls == ()
    assert len(out.invalid_blocks) == 1
    assert '"other"' in out.content


def test_unterminated_tool_message_is_invalid():
    # Review: a call truncated before <|end_message|> was accepted.
    out = parse(f'{M}foo{TOOL}{{"name":"foo","args":{{}}}}')
    assert out.tool_calls == ()
    assert len(out.invalid_blocks) == 1
