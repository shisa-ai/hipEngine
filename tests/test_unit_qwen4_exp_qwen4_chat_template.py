"""Qwen4's chat template renders in hipEngine: the {% generation %} tag and effort levels.

Qwen4's embedded template carries one HuggingFace ``{% generation %}`` block,
which Python Jinja does not know. The rendered prompt is checked against the
strings llama.cpp produced for the same messages (token-identical for the
default thinking prompt).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hipengine.chat.qwen4_exp import _compile_template, render_qwen4_exp_chat
from hipengine.loading.gguf import GGUFReader
from hipengine.tokenization.gguf import Qwen4ExpGGUFTokenizer

_SHARD = Path(
    "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)

# Assistant bodies sit in a generation block, as in Qwen4's template; the
# whitespace-control markers on both tags must keep their effect.
_TEMPLATE = (
    "{%- for message in messages -%}\n"
    "{{- '<|im_start|>' + message['role'] + '\\n' -}}\n"
    "{%- if message['role'] == 'assistant' -%}\n"
    "    {%- generation -%}\n"
    "        {{- 'REASON:' + message['reasoning_content'] + '</think>' -}}\n"
    "        {{- message['content'] -}}\n"
    "    {%- endgeneration -%}\n"
    "{%- else -%}\n"
    "    {{- message['content'] -}}\n"
    "{%- endif -%}\n"
    "{{- '<|im_end|>\\n' -}}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "{{- '<|im_start|>assistant\\n' -}}\n"
    "    {%- generation -%}\n"
    "        {{- '<think>' -}}\n"
    "    {%- endgeneration -%}\n"
    "{%- endif -%}"
)


def test_generation_blocks_render_their_body_and_keep_whitespace_control() -> None:
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "reasoning_content": "a greeting", "content": "Hello"},
    ]

    prompt = _compile_template(_TEMPLATE).render(messages=messages, add_generation_prompt=True)
    without = _compile_template(_TEMPLATE).render(messages=messages, add_generation_prompt=False)

    assert prompt == (
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nREASON:a greeting</think>Hello<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    assert without == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nREASON:a greeting</think>Hello<|im_end|>\n"


@pytest.mark.parametrize(
    ("open_tag", "close_tag", "expected"),
    (
        ("{% generation %}", "{% endgeneration %}", "a b c"),
        ("{%+ generation %}", "{%+ endgeneration %}", "a b c"),
        ("{% generation +%}", "{% endgeneration +%}", "a b c"),
        ("{%- generation -%}", "{%- endgeneration -%}", "abc"),
    ),
)
def test_every_marker_form_renders_the_body_between_the_tags(
    open_tag: str, close_tag: str, expected: str
) -> None:
    # Only the stripping form Qwen4 uses has its whitespace pinned above; every
    # form must compile and stay transparent, markers included.
    template = "a " + open_tag + "{{ 'b' }}" + close_tag + " c"

    assert _compile_template(template).render() == expected


def test_templates_without_generation_tags_are_untouched() -> None:
    template = "{{- 'a' -}}\n  {%- if true -%}\n  {{- 'b' -}}\n  {%- endif -%}"

    assert _compile_template(template).render() == "ab"


def test_unbalanced_generation_tags_fail_to_compile() -> None:
    import jinja2

    with pytest.raises(jinja2.TemplateSyntaxError):
        _compile_template("{%- generation -%}{{ 'x' }}")
    with pytest.raises(jinja2.TemplateSyntaxError):
        _compile_template("{%- endgeneration -%}")


def _real_template() -> str:
    if not _SHARD.exists():
        pytest.skip(f"local Qwen4-35B-A3B shard missing: {_SHARD}")
    return Qwen4ExpGGUFTokenizer.from_gguf_info(GGUFReader(_SHARD).info).chat_template


def test_live_qwen4_template_default_prompt_matches_llama_cpp_tokens() -> None:
    template = _real_template()

    # llama.cpp --reasoning on rendered these 23 token ids for the same message.
    prompt = render_qwen4_exp_chat(template, [{"role": "user", "content": "Hi"}], enable_thinking=None)

    assert prompt == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    )


@pytest.mark.parametrize(
    ("kwargs", "system", "assistant_tail"),
    (
        ({}, "Reasoning effort is set to off.", "<think></think>"),
        ({"enable_thinking": False}, "Reasoning effort is set to off.", "<think></think>"),
        ({"enable_thinking": True}, "Reasoning effort is set to high.", "<think>"),
        ({"enable_thinking": None, "reasoning_effort": "low"}, "Reasoning effort is set to low.", "<think>"),
        ({"enable_thinking": None, "reasoning_effort": "xhigh"}, "Reasoning effort is set to xhigh.", "<think>"),
    ),
)
def test_live_qwen4_template_effort_levels(kwargs, system: str, assistant_tail: str) -> None:
    template = _real_template()
    messages = [{"role": "user", "content": "Hi"}]

    prompt = render_qwen4_exp_chat(template, messages, add_generation_prompt=True, **kwargs)

    assert prompt == f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{assistant_tail}"


def test_live_qwen4_template_rejects_conflicting_thinking_settings() -> None:
    template = _real_template()
    messages = [{"role": "user", "content": "Hi"}]

    with pytest.raises(ValueError, match="Conflicting thinking settings"):
        render_qwen4_exp_chat(template, messages, enable_thinking=False, reasoning_effort="low")
    with pytest.raises(ValueError, match="Unexpected reasoning effort"):
        render_qwen4_exp_chat(template, messages, enable_thinking=None, reasoning_effort="medium")


def test_live_qwen4_template_keeps_prior_reasoning_and_renders_tool_exchanges() -> None:
    template = _real_template()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    messages = [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "reasoning_content": "Call the tool.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18 C, clear"},
    ]

    prompt = render_qwen4_exp_chat(template, messages, tools=tools, add_generation_prompt=True)

    assert prompt.startswith(
        "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions"
    )
    assert "<tools>\n" in prompt and '"name": "get_weather"' in prompt and "</tools>" in prompt
    assert prompt.endswith(
        "<|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n"
        "<|im_start|>assistant\n<think>Call the tool.</think>"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
        "<|im_end|>\n<|im_start|>tool\n18 C, clear\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
