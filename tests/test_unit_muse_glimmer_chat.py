from __future__ import annotations

import json

import pytest


from pathlib import Path

from hipengine.chat.muse_glimmer import (
    MuseChatRequestError,
    MuseGlimmerReasoningParser,
    MuseGlimmerToolParser,
    muse_reasoning_effort,
    render_muse_glimmer_chat,
    render_muse_glimmer_template,
)

_MINI_TEMPLATE = (
    Path(__file__).parent / "fixtures" / "muse_glimmer" / "reasoning_mini.jinja"
).read_text()
_MUSE_15_GGUF = Path(
    "/models/gguf/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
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


def test_muse_15_reasoning_effort_resolution():
    cases = {
        None: None,
        "": None,
        "low": "low",
        "Medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "minimal": "low",
        "max": "xhigh",
        "8": "low",
        "512": "xhigh",
    }
    for value, expected in cases.items():
        assert muse_reasoning_effort(_MINI_TEMPLATE, value) == expected
    # A template without a map (Muse Glimmer 1.0) takes the name as given.
    assert muse_reasoning_effort("", "high") == "high"


@pytest.mark.parametrize("template", [_MINI_TEMPLATE, ""])
@pytest.mark.parametrize("value", ["none", "off", "disabled", "0"])
def test_muse_reasoning_off_fails_loudly(template, value):
    with pytest.raises(MuseChatRequestError, match="no reasoning-off mode") as info:
        muse_reasoning_effort(template, value, param="reasoning.effort")
    assert info.value.param == "reasoning.effort"


def test_muse_unknown_effort_names_the_levels():
    with pytest.raises(MuseChatRequestError, match="low, medium, high, xhigh") as info:
        muse_reasoning_effort(_MINI_TEMPLATE, "banana")
    assert info.value.param == "reasoning_effort"
    with pytest.raises(MuseChatRequestError):
        muse_reasoning_effort(_MINI_TEMPLATE, "16")


def test_template_render_binds_effort_and_strength_names():
    messages = [{"role": "user", "content": "Hi"}]
    assert render_muse_glimmer_template(_MINI_TEMPLATE, messages) == (
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 512.<|eot|>"
        "<|start|>user<|message|>Hi<|eot|><|start|>assistant"
    )
    for effort, strength in (("low", 8), ("medium", 32), ("high", 256)):
        rendered = render_muse_glimmer_template(
            _MINI_TEMPLATE, messages, reasoning_effort=effort
        )
        assert f"Reasoning strength: {strength}." in rendered
    legacy = "Reasoning strength: {{ reasoning_strength }}."
    assert render_muse_glimmer_template(legacy, messages, reasoning_effort="low") == (
        "Reasoning strength: low."
    )


def test_template_render_decodes_tool_arguments_and_maps_template_errors():
    rendered = render_muse_glimmer_template(_MINI_TEMPLATE, [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "tool_calls": [
            {"id": "c", "function": {"name": "w", "arguments": '{"city": "Paris"}'}}
        ]},
    ])
    assert '<|start|>assistant to=w<|message|>{"city": "Paris"}<|eot|>' in rendered
    with pytest.raises(MuseChatRequestError, match="JSON object") as info:
        render_muse_glimmer_template(_MINI_TEMPLATE, [
            {"role": "assistant", "tool_calls": [{"function": {"name": "w", "arguments": "[1]"}}]}
        ])
    assert info.value.param == "messages"
    with pytest.raises(MuseChatRequestError, match="Unsupported reasoning_effort"):
        render_muse_glimmer_template(_MINI_TEMPLATE, [], reasoning_effort="banana")
    with pytest.raises(MuseChatRequestError, match="no name") as info:
        render_muse_glimmer_template(_MINI_TEMPLATE, [{"role": "tool", "content": "x"}])
    assert info.value.param == "messages"


def _generator_with_template(template):
    from types import SimpleNamespace

    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    target = object.__new__(MuseGlimmerGGUFGenerator)
    target.tokenizer = SimpleNamespace(chat_template=template)
    return target


def test_generator_renders_embedded_template_and_rejects_disable():
    target = _generator_with_template(_MINI_TEMPLATE)
    messages = [{"role": "user", "content": "Hi"}]
    assert "Reasoning strength: 512." in target.render_chat_prompt(messages)
    assert "Reasoning strength: 512." in target.render_chat_prompt(
        messages, enable_thinking=True
    )
    assert "Reasoning strength: 8." in target.render_chat_prompt(
        messages, reasoning_strength="minimal"
    )
    with pytest.raises(MuseChatRequestError) as info:
        target.render_chat_prompt(messages, enable_thinking=False)
    assert info.value.param == "enable_thinking"
    with pytest.raises(MuseChatRequestError) as info:
        target.render_chat_prompt(messages, reasoning_strength="none")
    assert info.value.param == "reasoning_effort"


def test_generator_without_embedded_template_uses_transcription():
    target = _generator_with_template("")
    rendered = target.render_chat_prompt(
        [{"role": "user", "content": "Hi"}], reasoning_strength="low"
    )
    assert "You are a helpful AI assistant." in rendered
    assert "Reasoning strength: low." in rendered


@pytest.mark.skipif(not _MUSE_15_GGUF.is_file(), reason="needs local Muse Glimmer 1.5 GGUF")
def test_real_15_template_prompt_shape():
    from hipengine.loading.gguf import scan_gguf

    template = scan_gguf(_MUSE_15_GGUF).metadata["tokenizer.chat_template"]
    target = _generator_with_template(template)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
    rendered = target.render_chat_prompt(
        [{"role": "user", "content": "Hi"}], tools=tools, reasoning_strength="low"
    )
    assert rendered.startswith(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large "
        "language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\nCurrent date: "
    )
    assert "\n\nReasoning strength: 8.\n\nUse the appropriate recipient" in rendered
    assert (
        '# Valid recipients: "self", "commentary", '
        '"[func_name] (e.g., get_weather)", "user".<|eot|>'
    ) in rendered
    assert rendered.endswith("<|start|>user<|message|>Hi<|eot|><|start|>assistant")
    assert "Reasoning strength: 512." in target.render_chat_prompt(
        [{"role": "user", "content": "Hi"}]
    )
    with pytest.raises(MuseChatRequestError):
        target.render_chat_prompt([{"role": "user", "content": "Hi"}], enable_thinking=False)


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


def test_parser_keeps_commentary_as_visible_content():
    tools = [{"function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]
    result = MuseGlimmerToolParser().parse(
        " to=self<|message|>need weather<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking Osaka.<|eom|>"
        '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Osaka</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>",
        tools=tools,
    )
    assert result.invalid_blocks == ()
    assert result.content == "<think>need weather</think>Checking Osaka."
    assert [call.name for call in result.tool_calls] == ["get_weather"]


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
