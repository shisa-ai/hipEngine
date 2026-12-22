"""Gemma 4 native tool calls: the parser inverts the template's serializer."""
from pathlib import Path

import pytest

from hipengine.chat.gemma4 import Gemma4ToolParser, render_gemma4_chat

_TEMPLATE = Path(
    "/models/hf-hub/models--google--gemma-4-26B-A4B-it/snapshots/"
    "4d7ae4984b7db7de8f8457170b3f1a419ee76d52/chat_template.jinja"
)
_S = '<|"|>'


def test_parses_a_single_call():
    out = Gemma4ToolParser().parse(f"<|tool_call>call:get_weather{{city:{_S}Osaka{_S}}}<tool_call|>")
    assert out.content == "" and not out.invalid_blocks
    (call,) = out.tool_calls
    assert call.name == "get_weather" and call.arguments == {"city": "Osaka"}


def test_parses_every_value_kind_and_keeps_surrounding_text():
    text = (f"Checking.<|tool_call>call:f{{a:1,b:-2.5,c:true,d:false,e:null,"
            f"f:{_S}x, y}}{_S},g:[1,{_S}two{_S},[]],h:{{i:{{}},j:{_S}{_S}}}}}<tool_call|>Done.")
    out = Gemma4ToolParser().parse(text)
    assert out.content == "Checking.Done."
    assert out.tool_calls[0].arguments == {
        "a": 1, "b": -2.5, "c": True, "d": False, "e": None, "f": "x, y}",
        "g": [1, "two", []], "h": {"i": {}, "j": ""},
    }


def test_parses_parallel_calls_and_a_call_without_close_at_the_end():
    text = (f"<|tool_call>call:a{{}}<tool_call|><|tool_call>call:b{{x:{_S}1{_S}}}<tool_call|>"
            f"<|tool_call>call:c{{n:3}}")
    out = Gemma4ToolParser().parse(text)
    assert [(c.name, c.arguments) for c in out.tool_calls] == [("a", {}), ("b", {"x": "1"}), ("c", {"n": 3})]


@pytest.mark.parametrize("body", [
    "call:f{city:Osaka}",          # unquoted string
    f"call:f{{city:{_S}Osaka}}",   # unterminated string
    "call:f{a:1,a:2}",             # repeated key
    "call f{a:1}",                 # missing call: prefix
    "call:f{a:1} trailing",        # trailing text
    "call:f{a:1",                  # unclosed object
])
def test_malformed_blocks_are_invalid_and_stay_visible(body):
    text = f"<|tool_call>{body}<tool_call|>"
    out = Gemma4ToolParser().parse(text)
    assert not out.tool_calls
    assert out.invalid_blocks == (text,)
    assert out.content == text


@pytest.mark.parametrize("arguments", [
    {"city": "Osaka"},
    {"n": 3, "flag": True, "none": None, "ratio": 0.25},
    {"nested": {"list": [1, "a, b", {"k": "v"}], "empty": {}}},
    {},
])
def test_round_trips_the_template_serialization(arguments):
    if not _TEMPLATE.exists():
        pytest.skip(f"local Gemma 4 template missing: {_TEMPLATE}")
    rendered = render_gemma4_chat(
        _TEMPLATE.read_text(),
        [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "tool", "arguments": arguments}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
        add_generation_prompt=False,
    )
    start = rendered.index("<|tool_call>")
    end = rendered.index("<tool_call|>") + len("<tool_call|>")
    (call,) = Gemma4ToolParser().parse(rendered[start:end]).tool_calls
    assert call.name == "tool" and call.arguments == arguments


def test_openai_string_arguments_in_history_render():
    if not _TEMPLATE.exists():
        pytest.skip(f"local Gemma 4 template missing: {_TEMPLATE}")
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "tool", "arguments": '{"city": "Osaka"}'}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]
    rendered = render_gemma4_chat(_TEMPLATE.read_text(), messages)
    assert f"<|tool_call>call:tool{{city:{_S}Osaka{_S}}}<tool_call|>" in rendered
    assert "sunny" in rendered


def test_non_object_string_arguments_are_a_request_error():
    from hipengine.chat.errors import ChatRequestError

    if not _TEMPLATE.exists():
        pytest.skip(f"local Gemma 4 template missing: {_TEMPLATE}")
    with pytest.raises(ChatRequestError):
        render_gemma4_chat(_TEMPLATE.read_text(), [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "tool", "arguments": "[1]"}},
            ]},
        ])


def test_the_tool_response_hand_off_marker_is_not_content():
    out = Gemma4ToolParser().parse(f"<|tool_call>call:f{{a:1}}<tool_call|><|tool_response>")
    assert out.content == "" and out.tool_calls[0].arguments == {"a": 1}
    # Without a call the marker is left alone: nothing was handed off.
    assert Gemma4ToolParser().parse("text<|tool_response>").content == "text<|tool_response>"
