from __future__ import annotations

import json


from hipengine.chat.muse_glimmer import (
    MuseGlimmerReasoningParser,
    MuseGlimmerToolParser,
    render_muse_glimmer_chat,
)


def test_render_default_system_and_user_turn():
    rendered = render_muse_glimmer_chat(
        [{"role": "user", "content": "What is 17 * 23?"}]
    )
    assert rendered == (
        "<|begin_of_text|>"
        "<|start|>system<|message|>You are a helpful AI assistant.\n"
        "Knowledge cutoff: 2026-01-04.\n\n"
        "Reasoning strength: high.\n\n"
        '# Valid recipients: "self", "user".<|eot|>'
        "<|start|>user<|message|>What is 17 * 23?<|eot|>"
        "<|start|>assistant"
    )


def test_render_accepts_attribute_style_messages():
    from types import SimpleNamespace

    rendered = render_muse_glimmer_chat(
        [SimpleNamespace(role="user", content="Hello")]
    )
    assert "<|start|>user<|message|>Hello<|eot|>" in rendered


def test_render_explicit_system_gets_reasoning_strength_once():
    rendered = render_muse_glimmer_chat(
        [
            {"role": "system", "content": "Reasoning effort: low. Be terse."},
            {"role": "user", "content": "Hi"},
        ],
        reasoning_strength="medium",
    )
    assert "Reasoning strength: low. Be terse." in rendered
    assert rendered.count("Reasoning strength") == 1


def test_render_assistant_history_with_reasoning_and_tool_call():
    rendered = render_muse_glimmer_chat(
        [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "reasoning_content": "need a tool",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Paris", "days": 2},
                        }
                    }
                ],
            },
            {"role": "tool", "name": "get_weather", "content": "sunny"},
            {"role": "user", "content": "thanks"},
        ],
        tools=[
            {
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            }
        ],
    )
    assert "<|start|>assistant to=self<|message|>need a tool<|eom|>" in rendered
    assert (
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">2</atem:parameter>\n'
        "</atem:invoke>" in rendered
    )
    assert '<tool_output name="get_weather">\nsunny\n</tool_output>' in rendered
    assert '# Valid recipients: "self", "get_weather.*", "user".' in rendered


def test_parser_splits_reasoning_and_answer():
    parser = MuseGlimmerToolParser()
    result = parser.parse(
        " to=self<|message|>thinking here<|eom|>"
        " to=user<|message|>The answer is 391.<|eot|>"
    )
    assert result.content == "<think>thinking here</think>The answer is 391."
    assert result.tool_calls == ()
    assert result.invalid_blocks == ()


def test_parser_extracts_atem_tool_call_with_typed_arguments():
    parser = MuseGlimmerToolParser()
    result = parser.parse(
        " to=self<|message|>check weather<|eom|>"
        ' to=get_weather<|message|><atem:function_calls>\n'
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">2</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>",
        tools=[
            {
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                    },
                }
            }
        ],
    )
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "get_weather"
    assert json.loads(call.arguments) == {"city": "Paris", "days": 2}
    assert result.content == "<think>check weather</think>"


def test_parser_reports_malformed_tool_body():
    parser = MuseGlimmerToolParser()
    result = parser.parse(" to=other<|message|>not a call<|eot|>")
    assert result.tool_calls == ()
    assert result.invalid_blocks == ("not a call",)


def test_reasoning_parser_detects_open_self_channel():
    parser = MuseGlimmerReasoningParser(tokenizer=None)
    assert not parser.initially_open("<|begin_of_text|><|start|>assistant")
    assert parser.initially_open("<|start|>assistant to=self<|message|>half")


def test_chat_and_plain_prompts_each_get_one_bos(monkeypatch):
    from hipengine.tokenization.gguf import MuseGlimmerGGUFTokenizer, Qwen35GGUFTokenizer

    tokenizer = object.__new__(MuseGlimmerGGUFTokenizer)
    tokenizer.add_bos_token = True
    tokenizer.bos_token_id = 1
    monkeypatch.setattr(Qwen35GGUFTokenizer, 'encode', lambda self, text:
                        [1, 2] if text.startswith('<|begin_of_text|>') else [2])
    for text in ('plain', render_muse_glimmer_chat([])):
        assert tokenizer.encode(text, add_special_tokens=True) == [1, 2]


def test_image_and_tool_result_by_id():
    prompt = render_muse_glimmer_chat([
        {'role': 'user', 'content': [{'type': 'image_url'}, {'type': 'text', 'text': 'describe'}]},
        {'role': 'assistant', 'tool_calls': [{'id': 'x', 'function': {'name': 'lookup'}}]},
        {'role': 'tool', 'tool_call_id': 'x', 'content': 'result'},
    ])
    assert '<|patch|>describe' in prompt
    assert '<|start|>tool lookup<|message|><tool_output name="lookup">' in prompt


def test_truncated_call_is_not_executable():
    result = MuseGlimmerToolParser().parse(
        ' to=test<|message|><atem:function_calls><atem:invoke name="test"></atem:invoke>'
    )
    assert result.invalid_blocks and not result.tool_calls
