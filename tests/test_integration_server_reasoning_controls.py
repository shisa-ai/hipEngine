"""HTTP-boundary reasoning controls for every served model adapter.

These tests use the real model-owned renderers and capability declarations with
a recording engine double, so they verify the server's normalization contract
without loading weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.generation.gemma4_gguf import Gemma4GGUFGenerator
from hipengine.generation.hy4_gguf import Hy4GGUFGenerator
from hipengine.generation.inkling2_mini import Inkling2ReferenceGenerator
from hipengine.generation.laguna_gguf import LagunaGGUFGenerator
from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig


_QWEN4_TEMPLATE = """\
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
{%- if reasoning_effort == 'off' -%}{{- raise_exception('Conflicting thinking settings') -}}{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('Conflicting thinking settings') -}}{%- endif -%}
{%- set effort = 'off' -%}
{%- endif -%}
<|im_start|>system
Reasoning effort is set to {{ effort }}.<|im_end|>
{%- for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant
{% if effort == 'off' %}<think></think>{% else %}<think>{% endif %}{% endif %}
"""

_QWEN35_TEMPLATE = """\
{%- set enable_thinking = enable_thinking | default(false) -%}
<|im_start|>assistant
{%- if enable_thinking %}<think>{% else %}<think></think>{% endif %}
"""

_GEMMA4_TEMPLATE = """\
{%- set enable_thinking = enable_thinking | default(false) -%}
{%- if enable_thinking %}<|think|>{% else %}<|channel>thought
<channel|>{% endif -%}
<start_of_turn>user
{{ messages[0]['content'] }}<end_of_turn>
<start_of_turn>model
"""

_LAGUNA_TEMPLATE = """\
{%- set enable_thinking = enable_thinking | default(true) -%}
{%- if enable_thinking %}THINK{% else %}NO_THINK{% endif -%}
"""

_HY4_TEMPLATE = """\
{%- if reasoning_effort == 'no_think' -%}NO_THINK{%- else -%}THINK:{{ reasoning_effort }}{%- endif -%}
|{{ messages[0]['content'] }}
ASSISTANT:{% if reasoning_effort == 'no_think' %}<think:opensource></think:opensource>{% else %}<think:opensource>{% endif %}"""

_INKLING2_TEMPLATE = """\
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.3, "medium": 0.6, "high": 0.9, "xhigh": 1.0, "max": 1.2} -%}
{%- set effort_value = reasoning_effort if reasoning_effort is defined else 0.9 -%}
EFFORT={{ effort_value }}|{{ messages[0]['content'] }}
"""


class RecordingEngine:
    def __init__(self, target, reply: str = "answer") -> None:
        self._text_generator = target
        self.reply = reply
        self.calls: list[tuple[tuple[object, ...], object]] = []

    def count_tokens(self, text: str) -> int:
        return len(str(text).split())

    def tokenize(self, text: str) -> list[int]:
        return [1, 2, 3]

    def detokenize(self, token_ids, *, skip_special: bool = False) -> str:
        return "</think>"

    def generate(self, prompts, sampling_params):
        self.calls.append((tuple(prompts), sampling_params))
        return [SimpleNamespace(text=self.reply, generated_token_ids=(1, 2))]


def _qwen4_target(template: str = _QWEN4_TEMPLATE):
    target = object.__new__(Qwen4ExpGGUFTextGenerator)
    target.tokenizer = SimpleNamespace(chat_template=template)
    return target


def _qwen35_target():
    target = object.__new__(Qwen35GGUFBringupGenerator)
    target.tokenizer = SimpleNamespace(chat_template=_QWEN35_TEMPLATE)
    return target


def _gemma4_target():
    target = object.__new__(Gemma4GGUFGenerator)
    target._tokenizer = SimpleNamespace(chat_template=_GEMMA4_TEMPLATE)
    return target


def _laguna_target():
    target = object.__new__(LagunaGGUFGenerator)
    target.tokenizer = SimpleNamespace(chat_template=_LAGUNA_TEMPLATE)
    return target


def _hy4_target():
    from hipengine.chat.hy4 import HY4_GRAMMAR_MARKERS

    target = object.__new__(Hy4GGUFGenerator)
    target.tokenizer = SimpleNamespace(
        chat_template=_HY4_TEMPLATE,
        token_to_id={marker: 120030 + i for i, marker in enumerate(HY4_GRAMMAR_MARKERS.values())},
    )
    target._grammar_tokenizer = object()  # validation is stubbed by captured_grammar
    return target


def _inkling2_target():
    target = object.__new__(Inkling2ReferenceGenerator)
    target._gguf_chat_template = _INKLING2_TEMPLATE
    return target


class _NemochonkTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def encode_messages(self, messages, **kwargs):
        recorded = dict(kwargs)
        if recorded.get("reasoning_effort") is None:
            recorded["reasoning_effort"] = (
                "low" if recorded.get("enable_thinking") is False else "high"
            )
        self.calls.append(recorded)
        return [1, 2, 3]

    def decode(self, token_ids, *, skip_special: bool = False) -> str:
        return json.dumps(self.calls[-1], default=str)


def _nemochonk_target():
    target = object.__new__(NemochonkGenerator)
    target.tokenizer = _NemochonkTokenizer()
    target.spec = SimpleNamespace(vision=None)
    return target


def _post(target, body, *, stream: bool = False, engine_type=None):
    engine = (engine_type or RecordingEngine)(target)
    config = ServerConfig(
        model="fake-path",
        served_model_name="fake-model",
        eager_load=False,
        startup_chat_smoke=False,
        startup_scratch_probe=False,
    )
    request = {
        "model": "fake-model",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    request.update(body)
    if stream:
        request["stream"] = True
        request.setdefault(
            "stream_options",
            {"include_usage": True, "include_hipengine": True},
        )
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post("/v1/chat/completions", json=request)
    return engine, response


def _stream_events(response) -> list[dict]:
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]


def _prompt_text(engine) -> str:
    prompt = engine.calls[-1][0][0]
    return str(getattr(prompt, "source_text", prompt))


def test_qwen4_standard_names_round_and_report():
    engine, response = _post(_qwen4_target(), {"reasoning_effort": "medium"})
    assert response.status_code == 200, response.text
    assert "Reasoning effort is set to high." in _prompt_text(engine)
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata == {
        "enabled": True,
        "requested_effort": "medium",
        "resolved_level": "high",
        "rounded": True,
    }


def test_qwen4_default_is_template_high_and_off_is_explicit():
    engine, response = _post(_qwen4_target(), {})
    assert response.status_code == 200, response.text
    assert "Reasoning effort is set to high." in _prompt_text(engine)
    assert "reasoning_controls" not in response.json()["hipengine"]

    engine, response = _post(_qwen4_target(), {"reasoning_effort": "none"})
    assert response.status_code == 200, response.text
    prompt = _prompt_text(engine)
    assert "Reasoning effort is set to off." in prompt
    assert "<think></think>" in prompt
    sampling = engine.calls[-1][1]
    assert sampling.thinking_hard_token_cap is None
    assert response.json()["hipengine"]["reasoning_controls"]["resolved_level"] == "off"


def test_qwen38_flash_next_maps_high_to_xhigh_and_off_uses_enable_thinking():
    template = Path(__file__).parent / "fixtures" / "qwen4exp_chat_template.jinja"
    engine, response = _post(_qwen4_target(template.read_text()), {"reasoning_effort": "high"})
    assert response.status_code == 200, response.text
    prompt = _prompt_text(engine)
    assert "Reasoning effort is set to xhigh." in prompt
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata["requested_effort"] == "high"
    assert metadata["resolved_level"] == "xhigh"
    assert metadata["rounded"] is True

    engine, response = _post(_qwen4_target(template.read_text()), {"enable_thinking": False})
    assert response.status_code == 200, response.text
    prompt = _prompt_text(engine)
    assert "<think>\n\n</think>" in prompt
    assert "Reasoning effort is set to" not in prompt


def test_qwen35_binary_default_off_and_level_on():
    engine, response = _post(_qwen35_target(), {})
    assert response.status_code == 200, response.text
    assert "<think></think>" in _prompt_text(engine)

    engine, response = _post(_qwen35_target(), {"reasoning_effort": "medium"})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<think>")
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata["resolved_level"] == "on"
    assert metadata["rounded"] is True

    engine, response = _post(_qwen35_target(), {"reasoning_effort": "off"})
    assert response.status_code == 200, response.text
    assert "<think></think>" in _prompt_text(engine)


def test_gemma4_default_off_explicit_on_and_budget_rejected():
    engine, response = _post(_gemma4_target(), {})
    assert response.status_code == 200, response.text
    assert "<|channel>thought" in _prompt_text(engine)
    assert "<|think|>" not in _prompt_text(engine)

    engine, response = _post(_gemma4_target(), {"reasoning_effort": "high"})
    assert response.status_code == 200, response.text
    assert "<|think|>" in _prompt_text(engine)
    assert response.json()["hipengine"]["reasoning_controls"]["resolved_level"] == "on"

    engine, response = _post(_gemma4_target(), {"reasoning_effort": "off"})
    assert response.status_code == 200, response.text
    assert "<|think|>" not in _prompt_text(engine)

    engine, response = _post(_gemma4_target(), {"hard_think_cap": 12})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "hard_think_cap"


def test_laguna_binary_default_on_and_off():
    engine, response = _post(_laguna_target(), {})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<assistant><think>")

    engine, response = _post(_laguna_target(), {"reasoning_effort": "low"})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<assistant><think>")
    assert response.json()["hipengine"]["reasoning_controls"]["resolved_level"] == "on"

    engine, response = _post(_laguna_target(), {"enable_thinking": False})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<assistant></think>")
    assert response.json()["hipengine"]["reasoning_controls"]["resolved_level"] == "off"

    engine, response = _post(_laguna_target(), {"soft_close_window": 4})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "soft_close_window"


def test_hy4_high_no_think_and_unknown():
    engine, response = _post(_hy4_target(), {})
    assert response.status_code == 200, response.text
    assert "THINK:high" in _prompt_text(engine)

    engine, response = _post(_hy4_target(), {"reasoning_effort": "low"})
    assert response.status_code == 200, response.text
    assert "THINK:high" in _prompt_text(engine)
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata["resolved_level"] == "high"
    assert metadata["rounded"] is True

    engine, response = _post(_hy4_target(), {"reasoning_effort": "off"})
    assert response.status_code == 200, response.text
    assert "NO_THINK" in _prompt_text(engine)

    engine, response = _post(_hy4_target(), {"reasoning_effort": "bogus"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "reasoning_effort"


def test_inkling2_effort_map_off_and_budget_rejected():
    engine, response = _post(_inkling2_target(), {})
    assert response.status_code == 200, response.text
    assert "EFFORT=0.9" in _prompt_text(engine)

    engine, response = _post(_inkling2_target(), {"reasoning_effort": "max"})
    assert response.status_code == 200, response.text
    assert "EFFORT=max" in _prompt_text(engine)

    engine, response = _post(
        _inkling2_target(), {"reasoning_effort": "none"}, engine_type=_SingleTokenMarkerEngine
    )
    assert response.status_code == 200, response.text
    assert "EFFORT=none" in _prompt_text(engine)

    engine, response = _post(_inkling2_target(), {"hard_think_cap": 12})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "hard_think_cap"


def test_nemochonk_levels_round_off_rejected_and_budget_rejected():
    engine, response = _post(_nemochonk_target(), {})
    assert response.status_code == 200, response.text
    assert json.loads(_prompt_text(engine))["reasoning_effort"] == "high"

    engine, response = _post(_nemochonk_target(), {"reasoning_effort": "medium"})
    assert response.status_code == 200, response.text
    assert json.loads(_prompt_text(engine))["reasoning_effort"] == "high"
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata["resolved_level"] == "high"
    assert metadata["rounded"] is True

    engine, response = _post(_nemochonk_target(), {"reasoning_effort": "xhigh"})
    assert response.status_code == 200, response.text
    assert json.loads(_prompt_text(engine))["reasoning_effort"] == "max"

    engine, response = _post(_nemochonk_target(), {"reasoning_effort": "none"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "reasoning_effort"
    assert "low, high, max" in error["message"]

    engine, response = _post(_nemochonk_target(), {"chat_template_kwargs": {"thinking_budget": 12}})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "chat_template_kwargs.thinking_budget"


def test_capabilities_publish_per_model_controls():
    target = _qwen4_target()
    engine = RecordingEngine(target)
    config = ServerConfig(
        model="fake-path",
        served_model_name="fake-model",
        eager_load=False,
        startup_chat_smoke=False,
        startup_scratch_probe=False,
    )
    with TestClient(create_app(config, llm=engine)) as client:
        body = client.get("/v1/hipengine/capabilities").json()
    controls = body["features"]["reasoning_controls"]
    model = controls["model"]
    assert model["native_levels"] == ["low", "high", "xhigh"]
    assert model["supports_off"] is True
    assert model["default"] == "high"
    assert model["standard_resolution"]["medium"] == "high"
    assert model["standard_resolution"]["max"] == "xhigh"
    assert model["standard_resolution"]["off"] == "off"
    assert model["supports_thinking_budget"] is True
    assert model["off_mechanism"] == "template"
    assert model["native_off_guaranteed"] is True


@pytest.mark.parametrize(
    ("make_target", "mechanism", "guaranteed"),
    [
        (lambda: _inkling2_target(), "template_and_token_suppression", False),
        (lambda: _nemochonk_target(), None, None),
    ],
)
def test_capabilities_report_how_off_is_enforced(make_target, mechanism, guaranteed):
    engine = RecordingEngine(make_target())
    config = ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    with TestClient(create_app(config, llm=engine)) as client:
        model = client.get("/v1/hipengine/capabilities").json()["features"]["reasoning_controls"]["model"]
    assert model["off_mechanism"] == mechanism
    assert model["native_off_guaranteed"] is guaranteed


def test_reasoning_usage_is_reported_and_stream_metadata_is_present():
    engine = RecordingEngine(_qwen4_target(), reply="<think>scratch pad</think>answer")
    config = ServerConfig(
        model="fake-path",
        served_model_name="fake-model",
        eager_load=False,
        startup_chat_smoke=False,
        startup_scratch_probe=False,
    )
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "max_tokens": 16,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        streamed = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "max_tokens": 16,
                "reasoning_effort": "medium",
                "stream": True,
                "stream_options": {"include_usage": True, "include_hipengine": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert response.status_code == 200, response.text
    usage = response.json()["usage"]
    assert usage["reasoning_tokens"] == 2
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 2
    assert streamed.status_code == 200, streamed.text
    events = _stream_events(streamed)
    done = next(event for event in events if event["choices"] and event["choices"][0]["finish_reason"])
    assert done["choices"][0]["hipengine"]["reasoning_controls"]["resolved_level"] == "high"
    usage_event = next(event for event in events if event.get("usage"))
    assert usage_event["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2


def test_standard_name_resolution_tie_rules_and_numeric_aliases():
    from hipengine.chat.reasoning import ReasoningControlSpec

    qwen4 = ReasoningControlSpec(
        native_levels=("low", "high", "xhigh"), supports_off=True, default_level="high"
    )
    assert qwen4.resolve("medium").level == "high"  # upward on a tie
    assert qwen4.resolve("medium").rounded is True
    assert qwen4.resolve("minimal").level == "low"
    assert qwen4.resolve("max").level == "xhigh"

    muse15 = ReasoningControlSpec(
        native_levels=("low", "medium", "high", "xhigh"),
        supports_off=False,
        default_level="xhigh",
        numeric_strengths=(("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)),
    )
    numeric = muse15.resolve("8")
    assert numeric.level == "low"
    assert numeric.rounded is False
    assert muse15.capabilities()["standard_resolution"]["off"] == "unsupported"

    muse10 = ReasoningControlSpec(
        native_levels=("low", "medium", "high", "xhigh"),
        supports_off=False,
        default_level="high",
        round_standard_levels=False,
    )
    assert muse10.resolve("low").level == "low"
    with pytest.raises(ValueError):
        muse10.resolve("minimal")
    with pytest.raises(ValueError):
        muse10.resolve("max")
    assert muse10.capabilities()["standard_resolution"]["minimal"] == "unsupported"


def test_nested_conflicts_and_numeric_effort_report_the_submitted_field():
    engine, response = _post(
        _qwen4_target(),
        {
            "thinking": {"enabled": True, "effort": "low"},
            "reasoning": {"enabled": False},
        },
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] in {"thinking.enabled", "reasoning.enabled", "thinking.effort"}
    assert "conflicting reasoning controls" in error["message"]

    engine, response = _post(
        _qwen4_target(),
        {"thinking": {"effort": 3}},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "thinking.effort"

    engine, response = _post(
        _qwen4_target(),
        {"thinking": {"effort": "bogus"}},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "thinking.effort"


def test_generic_path_rejects_unknown_effort_names():
    engine, response = _post(object(), {"reasoning_effort": "bogus"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "reasoning_effort"
    assert "minimal" in error["message"] and "off" in error["message"]


_QWEN35_MESSAGES_TEMPLATE = """\
{%- for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}<|im_start|>assistant
<think>
"""


@pytest.mark.parametrize(
    ("make_target", "attr"),
    [
        (_qwen35_target, "tokenizer"),
        (_laguna_target, "tokenizer"),
    ],
)
@pytest.mark.parametrize("with_system", [False, True])
def test_model_owned_renderer_keeps_structured_output_instructions(
    make_target, attr, with_system
):
    # Targets without constrained decoding still get the structured-output
    # instructions as prompt text, merged into the first system message.
    target = make_target()
    if attr == "tokenizer":
        target.tokenizer = SimpleNamespace(chat_template=_QWEN35_MESSAGES_TEMPLATE)
    else:
        target._gguf_chat_template = _QWEN35_MESSAGES_TEMPLATE
    assert not getattr(target, "supports_grammar", False)
    messages = [{"role": "user", "content": "hi"}]
    if with_system:
        messages.insert(0, {"role": "system", "content": "Be brief."})
    engine, response = _post(
        target,
        {
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": {"type": "object"}},
            },
        },
    )
    assert response.status_code == 200, response.text
    prompt = _prompt_text(engine)
    assert "Return only JSON that satisfies this JSON schema" in prompt
    # Live gfx1151 Gemma 4 fenced its JSON in Markdown under the bare schema
    # instruction and failed validation; it answers bare JSON with this one.
    assert "Do not wrap it in Markdown or prose." in prompt
    # One system message, whatever the model's framing.
    assert prompt.count("<|im_start|>system") + prompt.count("<system>") == 1
    if with_system:
        assert "Be brief.\n\nReturn only JSON" in prompt


def test_model_owned_renderer_without_controls_leaves_messages_alone():
    target = _qwen35_target()
    target.tokenizer = SimpleNamespace(chat_template=_QWEN35_MESSAGES_TEMPLATE)
    engine, response = _post(target, {})
    assert response.status_code == 200, response.text
    assert "<|im_start|>system" not in _prompt_text(engine)


# --- One effective reasoning state for renderer, grammar, tools and sampler ---

_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]


def _sampling(engine):
    return engine.calls[-1][1]


@pytest.fixture
def captured_grammar(monkeypatch):
    import llguidance

    import hipengine.generation.grammar as grammar

    specs: list[dict] = []

    def compile_spec(spec):
        specs.append(dict(spec))
        return "start: /.*/"

    monkeypatch.setattr(grammar, "compile_spec", compile_spec)
    monkeypatch.setattr(
        llguidance.LLMatcher,
        "validate_grammar_with_warnings",
        staticmethod(lambda grammar_text, tokenizer=None: (None, [])),
    )
    return specs


@pytest.mark.parametrize(
    ("body", "reasoning_open", "prefix"),
    [
        ({}, True, "<think>"),  # template default: high
        ({"reasoning_effort": "low"}, True, "<think>"),
        ({"enable_thinking": False}, False, "<think></think>"),
        ({"reasoning_effort": "off"}, False, "<think></think>"),
    ],
)
def test_qwen4_grammar_reasoning_phase_matches_rendered_prompt(
    captured_grammar, body, reasoning_open, prefix
):
    engine, response = _post(_qwen4_target(), {"guided_choice": ["yes", "no"], **body})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).rstrip().endswith(prefix)
    assert captured_grammar[-1]["reasoning_open"] is reasoning_open


@pytest.mark.parametrize(
    "body",
    [
        {"reasoning_effort": "on"},
        {"reasoning_effort": "xhigh", "reasoning": {"effort": "max"}},
    ],
)
def test_binary_model_controls_valid_in_chat_stay_valid_with_tools(body):
    _, plain = _post(_qwen35_target(), body)
    engine, with_tools = _post(_qwen35_target(), {**body, "tools": _TOOLS})
    assert plain.status_code == 200, plain.text
    assert with_tools.status_code == 200, with_tools.text
    assert _sampling(engine).tool_call_constraint.thinking_start_marker == "<think>"


def test_tool_constraint_follows_default_off_template():
    engine, response = _post(_qwen35_target(), {"tools": _TOOLS})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<think></think>")
    constraint = _sampling(engine).tool_call_constraint
    assert constraint.thinking_start_marker is None
    assert constraint.forbidden_text_prefixes == ("<think>",)


def test_binary_efforts_with_different_engine_budgets_conflict():
    _, response = _post(
        _qwen35_target(),
        {"reasoning_effort": "low", "reasoning": {"effort": "high"}, "max_tokens": 40000},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "reasoning.effort"
    # xhigh and max carry the same engine budget: equivalent, not conflicting.
    engine, response = _post(
        _qwen35_target(),
        {"reasoning_effort": "xhigh", "reasoning": {"effort": "max"}, "max_tokens": 40000},
    )
    assert response.status_code == 200, response.text
    assert _sampling(engine).thinking_hard_token_cap == 32768


def test_budget_on_default_off_template_opens_reasoning_natively():
    engine, response = _post(_qwen35_target(), {"hard_think_cap": 32, "max_tokens": 400})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<think>")
    assert _sampling(engine).thinking_hard_token_cap == 32
    # Omission keeps the template's closed block and installs no budget.
    engine, response = _post(_qwen35_target(), {"max_tokens": 400})
    assert _prompt_text(engine).endswith("<think></think>")
    assert _sampling(engine).thinking_hard_token_cap is None
    # An explicit off with a budget is a contradiction, not a silent drop.
    _, response = _post(
        _qwen35_target(), {"enable_thinking": False, "hard_think_cap": 32, "max_tokens": 400}
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "hard_think_cap"


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"hard_think_cap": 128, "reasoning": {"budget_tokens": 512}}, "reasoning.budget_tokens"),
        ({"thinking_token_budget": 64, "thinking": {"max_tokens": 65}}, "thinking.max_tokens"),
        ({"max_think_tokens": 10, "thinking": {"max_think_tokens": 11}}, "thinking.max_think_tokens"),
    ],
)
def test_conflicting_budget_synonyms_are_rejected(body, param):
    _, response = _post(_qwen35_target(), {**body, "max_tokens": 400})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == param
    assert "conflicting reasoning budgets" in error["message"]


def test_agreeing_budget_synonyms_and_distinct_budget_kinds_are_accepted():
    engine, response = _post(
        _qwen35_target(),
        {"hard_think_cap": 128, "reasoning": {"budget_tokens": 128}, "max_tokens": 400},
    )
    assert response.status_code == 200, response.text
    assert _sampling(engine).thinking_hard_token_cap == 128
    # max_think_tokens is a different control; an explicit hard cap still wins.
    engine, response = _post(
        _qwen35_target(), {"hard_think_cap": 96, "max_think_tokens": 64, "max_tokens": 400}
    )
    assert response.status_code == 200, response.text
    assert _sampling(engine).thinking_hard_token_cap == 96


_QWEN36_OPEN_THINK_TEMPLATE = """\
{%- for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false %}<think>

</think>

{% else %}<think>
{% endif %}"""


def _qwen36_target():
    target = object.__new__(Qwen35GGUFBringupGenerator)
    target.tokenizer = SimpleNamespace(chat_template=_QWEN36_OPEN_THINK_TEMPLATE)
    return target


@pytest.mark.parametrize("stream", [False, True])
def test_template_opened_think_block_is_split_into_reasoning(stream):
    # The embedded template ends the prompt with "<think>\n", so the
    # completion starts inside the block and never emits the opening tag.
    target = _qwen36_target()
    engine = RecordingEngine(target, reply="Canberra is the capital.</think>\n\nCanberra.")
    config = ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    body = {"model": "fake-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": "capital of Australia?"}]}
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<think>\n")
    if stream:
        events = _stream_events(response)
        reasoning = "".join(
            (e["choices"][0]["delta"].get("reasoning_content") or "") for e in events if e.get("choices")
        )
        content = "".join(
            (e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices")
        )
    else:
        message = response.json()["choices"][0]["message"]
        reasoning, content = message.get("reasoning_content") or "", message.get("content") or ""
    assert reasoning.strip() == "Canberra is the capital."
    assert content.strip() == "Canberra."


def test_template_closed_think_block_leaves_content_alone():
    target = _qwen36_target()
    engine = RecordingEngine(target, reply="Canberra.")
    engine_, response = _post(target, {"enable_thinking": False})
    assert response.status_code == 200, response.text
    assert _prompt_text(engine_).endswith("</think>\n\n")
    message = response.json()["choices"][0]["message"]
    assert message["content"] == "answer"
    assert not message.get("reasoning_content")


@pytest.mark.parametrize("first,second", [(True, False), (False, True)])
def test_conflicting_allow_unbounded_values_are_rejected(first, second):
    _, response = _post(
        _qwen35_target(),
        {"thinking": {"allow_unbounded": first}, "reasoning": {"allow_unbounded": second}},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "reasoning.allow_unbounded"


def test_allow_unbounded_with_explicit_off_is_rejected_and_never_opens_reasoning():
    _, response = _post(
        _qwen35_target(), {"enable_thinking": False, "thinking": {"allow_unbounded": True}}
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "thinking.allow_unbounded"
    # allow_unbounded lifts a host cap; it is not a request for reasoning.
    for value in (True, False):
        engine, response = _post(_qwen35_target(), {"thinking": {"allow_unbounded": value}})
        assert response.status_code == 200, response.text
        assert _prompt_text(engine).endswith("<think></think>")


@pytest.mark.parametrize("make_target", [_gemma4_target, _inkling2_target])
def test_allow_unbounded_is_a_no_op_without_host_budgets(make_target):
    # Reproduced in review: on default-off Gemma 4 (no thinking budgets) it
    # opened native reasoning.
    engine, response = _post(make_target(), {}, engine_type=_SingleTokenMarkerEngine)
    assert response.status_code == 200, response.text
    baseline = _prompt_text(engine)
    engine, response = _post(
        make_target(), {"thinking": {"allow_unbounded": True}}, engine_type=_SingleTokenMarkerEngine
    )
    assert response.status_code == 200, response.text
    assert _prompt_text(engine) == baseline
    assert _sampling(engine).thinking_hard_token_cap is None


_JSON_FORMAT = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}


@pytest.mark.parametrize("make_target", [_qwen36_target, _qwen4_target])
def test_json_forcing_starts_after_template_opened_reasoning(make_target, captured_grammar):
    # The JSON-object constraint defers to reasoning only through a phase
    # tracker; without one it forced "{" as the first reasoning token.
    engine, response = _post(make_target(), {"response_format": _JSON_FORMAT, "max_tokens": 400})
    assert response.status_code == 200, response.text
    sampling = _sampling(engine)
    assert sampling.json_object_close_forcing is True
    assert sampling.thinking_close_token_ids == (1, 2, 3)
    # The default reasoning budget tracks the phase.
    assert sampling.thinking_hard_token_cap is not None
    # Reasoning off: the answer starts at token 0 and needs no tracker.
    engine, response = _post(
        make_target(), {"response_format": _JSON_FORMAT, "max_tokens": 400, "enable_thinking": False}
    )
    assert response.status_code == 200, response.text
    assert _sampling(engine).json_object_close_forcing is True
    assert _sampling(engine).thinking_hard_token_cap is None


def test_json_forcing_is_skipped_inside_reasoning_without_phase_tracking():
    # Laguna cannot track </think> on the host (no thinking-budget support).
    engine, response = _post(_laguna_target(), {"response_format": _JSON_FORMAT, "max_tokens": 400})
    assert response.status_code == 200, response.text
    assert _sampling(engine).json_object_close_forcing is False
    assert _sampling(engine).thinking_hard_token_cap is None
    engine, response = _post(
        _laguna_target(), {"response_format": _JSON_FORMAT, "max_tokens": 400, "enable_thinking": False}
    )
    assert _sampling(engine).json_object_close_forcing is True


_INKLING2_REPLY = (
    "<|message_model|><|content_thinking|>Capital of Australia: Canberra.<|end_message|>"
    "<|message_model|><|content_text|>Canberra.<|end_message|><|content_model_end_sampling|>"
)


@pytest.mark.parametrize("stream", [False, True])
def test_inkling2_thinking_channel_is_split_into_reasoning(stream):
    # Live gfx1151 (Inkling-2-Mini UD-Q4_K_M): the channel markers were
    # dropped and the thinking text was returned as content.
    engine = RecordingEngine(_inkling2_target(), reply=_INKLING2_REPLY)
    config = ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    body = {"model": "fake-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": "capital of Australia?"}]}
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    if stream:
        events = _stream_events(response)
        reasoning = "".join(
            (e["choices"][0]["delta"].get("reasoning_content") or "") for e in events if e.get("choices")
        )
        content = "".join(
            (e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices")
        )
    else:
        message = response.json()["choices"][0]["message"]
        reasoning, content = message.get("reasoning_content") or "", message.get("content") or ""
    assert reasoning == "Capital of Australia: Canberra."
    assert content == "Canberra."


class _SingleTokenMarkerEngine(RecordingEngine):
    def tokenize(self, text: str) -> list[int]:
        return [77] if text == "<|content_thinking|>" else [1, 2, 3]


@pytest.mark.parametrize(
    ("body", "suppressed"),
    [
        ({}, False),
        ({"reasoning_effort": "minimal"}, False),
        ({"reasoning_effort": "none"}, True),
        ({"enable_thinking": False}, True),
        ({"reasoning": {"effort": "off"}}, True),
    ],
)
def test_inkling2_off_suppresses_thinking_channel(body, suppressed):
    # Effort 0 is only a hint to the model; off suppresses the channel.
    engine = _SingleTokenMarkerEngine(_inkling2_target())
    config = ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    request = {"model": "fake-model", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    request.update(body)
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post("/v1/chat/completions", json=request)
    assert response.status_code == 200, response.text
    assert (77 in _sampling(engine).suppress_token_ids) is suppressed


def test_reasoning_off_marker_must_be_one_token():
    engine, response = _post(_inkling2_target(), {"reasoning_effort": "none"})
    assert response.status_code == 500
    assert "single token" in response.json()["error"]["message"]


def test_omission_gets_the_default_level_host_budget():
    # Live gfx1151 Qwen4-35B: omission rendered "high" but installed no
    # host budget, so it was not the same request as explicit "high".
    _engine, _ = _post(_qwen4_target(), {"max_tokens": 400})
    omitted = _sampling(_engine)
    _engine, _ = _post(_qwen4_target(), {"max_tokens": 400, "reasoning_effort": "high"})
    explicit = _sampling(_engine)
    for name in ("thinking_close_token_ids", "thinking_hard_token_cap", "thinking_soft_close_window"):
        assert getattr(omitted, name) == getattr(explicit, name), name
    assert omitted.thinking_hard_token_cap is not None
    # An on/off template has no level: "on" uses the high budget, whether
    # by omission on a default-on template or explicitly.
    _engine, _ = _post(_qwen36_target(), {"max_tokens": 400, "reasoning_effort": "high"})
    high = _sampling(_engine)
    for body in ({}, {"enable_thinking": True}):
        _engine, _ = _post(_qwen36_target(), {"max_tokens": 400, **body})
        on = _sampling(_engine)
        for name in ("thinking_close_token_ids", "thinking_hard_token_cap", "thinking_soft_close_window"):
            assert getattr(on, name) == getattr(high, name), (body, name)
    assert high.thinking_hard_token_cap is not None
    # Off installs nothing.
    _engine, _ = _post(_qwen36_target(), {"max_tokens": 400, "enable_thinking": False})
    assert _sampling(_engine).thinking_hard_token_cap is None


_BUDGET_FIELDS = ("thinking_close_token_ids", "thinking_hard_token_cap", "thinking_soft_close_window")


def _qwen36_budget(body):
    engine, response = _post(_qwen36_target(), {"max_tokens": 40000, **body})
    assert response.status_code == 200, response.text
    sampling = _sampling(engine)
    return tuple(getattr(sampling, name) for name in _BUDGET_FIELDS)


@pytest.mark.parametrize("alias", ["on", "ON", "enable", "enabled", "true"])
def test_binary_on_aliases_get_the_high_budget(alias):
    # Review: reasoning_effort="on" looked up "on" in the budget table and
    # got no cap (16384 for omission and explicit high, None for "on"),
    # and "on" plus nested "high" was rejected as a conflict.
    high = _qwen36_budget({"reasoning_effort": "high"})
    assert high[1] == 16384
    assert _qwen36_budget({"reasoning_effort": alias}) == high
    assert _qwen36_budget({"reasoning_effort": alias, "thinking": {"effort": "high"}}) == high
    assert _qwen36_budget({"reasoning_effort": alias, "enable_thinking": True}) == high


def test_binary_named_levels_keep_their_own_budget():
    # Validate the space: a named level on an on/off template still picks
    # its own budget, and a different-budget pair stays a conflict.
    low = _qwen36_budget({"reasoning_effort": "low"})
    assert low[1] == 512
    assert low != _qwen36_budget({"reasoning_effort": "on"})
    _engine, response = _post(
        _qwen36_target(),
        {"max_tokens": 40000, "reasoning_effort": "on", "thinking": {"effort": "low"}},
    )
    assert response.status_code == 400


def _inkling2_grammar_target():
    target = _inkling2_target()
    ids = iter(range(200001, 200100))
    names = {}
    target.tokenizer = SimpleNamespace(token_to_id=lambda token: names.setdefault(token, next(ids)))
    target._grammar_tokenizer = object()  # validation is stubbed by captured_grammar
    return target


@pytest.mark.parametrize("body", [{}, {"reasoning_effort": "none"}])
def test_inkling2_json_uses_its_message_grammar_with_reasoning_on_or_off(body, captured_grammar):
    # Review: JSON worked with reasoning on (validated afterwards) but was a
    # 400 with reasoning off, because the generator refuses the text-level
    # JSON-object closer. Both now use the Inkling message grammar.
    engine, response = _post(
        _inkling2_grammar_target(), {"response_format": _JSON_FORMAT, **body},
        engine_type=_SingleTokenMarkerEngine,
    )
    assert response.status_code == 200, response.text
    sampling = _sampling(engine)
    assert sampling.json_object_close_forcing is False
    spec = captured_grammar[-1]
    assert spec["format"] == "inkling2_messages"
    assert spec["answer"]["format"] == "json_schema"
    assert spec["reasoning_open"] is (body == {})


def test_inkling2_tools_use_its_message_grammar(captured_grammar):
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    engine, response = _post(
        _inkling2_grammar_target(), {"tools": tools, "tool_choice": "required"},
        engine_type=_SingleTokenMarkerEngine,
    )
    assert response.status_code == 200, response.text
    assert _sampling(engine).tool_call_constraint is None
    spec = captured_grammar[-1]
    assert spec["format"] == "inkling2_messages"
    assert spec["mode"] == "required" and spec["tools"] == tools


@pytest.mark.parametrize("body", [{}, {"enable_thinking": False}, {"reasoning_effort": "high"}])
def test_gemma4_json_is_admitted_the_same_with_reasoning_on_or_off(body):
    # Live gfx1151 Gemma 4: JSON with reasoning on was admitted (forcing is
    # skipped inside reasoning) while default/off JSON got a 400 from the
    # runner's "structured constraints" refusal. The generator has no JSON
    # closer, so the server never asks for one and validates the answer.
    engine, response = _post(_gemma4_target(), {"response_format": _JSON_FORMAT, **body})
    assert response.status_code == 200, response.text
    assert _sampling(engine).json_object_close_forcing is False


def test_capability_report_follows_thinking_budget_support():
    from hipengine.server.capability_report import _reasoning_controls_capability

    gemma = _reasoning_controls_capability(
        tokenizer_backed=True, engine=RecordingEngine(_gemma4_target())
    )
    assert gemma["model"]["supports_thinking_budget"] is False
    assert gemma["token_budget"] is False
    assert gemma["token_budget_enforced"] is False
    assert gemma["budget_policy"] == "prompt_hint_only"
    assert gemma["effort_defaults"] == {}
    assert not any(gemma[name] for name in ("hard_close_token_forcing", "soft_close_bias", "eos_suppression"))

    budgeted = _reasoning_controls_capability(tokenizer_backed=True, engine=None)
    assert budgeted["token_budget"] is True
    assert budgeted["effort_defaults"]["high"]["hard_think_cap"] == 16384
    assert _reasoning_controls_capability(tokenizer_backed=False, engine=None)["token_budget"] is False


_GEMMA_TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
_GEMMA_CALL = '<|tool_call>call:get_weather{city:<|"|>Osaka<|"|>}<tool_call|>'


@pytest.mark.parametrize("tool_choice", [
    "auto", "required", {"type": "function", "function": {"name": "get_weather"}},
])
@pytest.mark.parametrize("controls", [{}, {"reasoning_effort": "high"}, {"enable_thinking": False}])
@pytest.mark.parametrize("stream", [False, True])
def test_gemma4_native_tool_calls(tool_choice, controls, stream):
    engine = RecordingEngine(_gemma4_target(), reply=_GEMMA_CALL)
    _, response = _post(None, {"tools": _GEMMA_TOOLS, "tool_choice": tool_choice, **controls},
                        stream=stream, engine_type=lambda _target: engine)
    assert response.status_code == 200, response.text
    sampling = engine.calls[-1][1]
    # Nothing the Gemma runner refuses: no decode-time constraint or forcing.
    assert sampling.tool_call_constraint is None
    assert not sampling.forced_tokens_pending and not sampling.post_thinking_forced_tokens_pending
    assert not sampling.force_sequence_completion_token_sequences
    if stream:
        import json
        choices = [json.loads(line[6:])["choices"][0] for line in response.text.splitlines()
                   if line.startswith("data: {") and json.loads(line[6:]).get("choices")]
        calls = [c["function"] for ch in choices for c in ch["delta"].get("tool_calls") or []]
        finish = choices[-1]["finish_reason"]
        content = "".join(ch["delta"].get("content") or "" for ch in choices)
    else:
        message = response.json()["choices"][0]["message"]
        calls = [c["function"] for c in message["tool_calls"]]
        finish = response.json()["choices"][0]["finish_reason"]
        content = message.get("content") or ""
    assert calls[0]["name"] == "get_weather"
    import json as _json
    assert _json.loads("".join(c.get("arguments", "") for c in calls)) == {"city": "Osaka"}
    assert finish == "tool_calls" and content == ""


@pytest.mark.parametrize('reasoning', [False, True])
def test_gemma4_http_sends_text_while_the_backend_is_still_generating(reasoning):
    import asyncio
    import threading
    from tests.test_integration_server_stream_lifecycle import _asgi_stream, _frame_payload

    delivered = threading.Event()
    early = []
    prefix = '<|channel>thought\nCheck.<channel|>' if reasoning else ''

    class Stream(RecordingEngine):
        def stream(self, prompt, sampling_params):
            yield from prefix + 'Paris'
            early.append(delivered.wait(2))
            yield from ' is in France.\n<turn|> \n'

    def observe(frame):
        for choice in (_frame_payload(frame) or {}).get('choices', []):
            if choice['delta'].get('content'):
                delivered.set()

    app = create_app(ServerConfig(model='fake', served_model_name='fake-model', eager_load=False),
                     llm=Stream(_gemma4_target()))
    status, raw = asyncio.run(_asgi_stream(app, '/v1/chat/completions', {
        'model': 'fake-model', 'messages': [{'role': 'user', 'content': 'hi'}],
        'stream': True, 'enable_thinking': reasoning, 'max_tokens': 128,
    }, on_body=observe))
    assert status == 200 and raw.endswith('data: [DONE]\n\n'), raw
    assert early == [True], raw
    choices = [choice for event in _stream_events(SimpleNamespace(text=raw)) for choice in event['choices']]
    assert ''.join(ch['delta'].get('content', '') for ch in choices) == 'Paris is in France.\n'
    assert ''.join(ch['delta'].get('reasoning_content', '') for ch in choices) == ('Check.' if reasoning else '')


@pytest.mark.parametrize('text, body', [
    ('hi<|tool_cable>there<turn|>', {}),
    ('hello ENDhidden', {'stop': 'END'}),
    ('answer<|tool_c', {}),
    ('before' + _GEMMA_CALL + 'after', {}),
    ('before' + _GEMMA_CALL + '<|tool_response>', {}),
    ('before<|tool_response>' + _GEMMA_CALL, {}),
    ('<|channel>thought\nhello<channel|>answer' + _GEMMA_CALL + 'end', {}),
    ('before' + _GEMMA_CALL + 'after', {'tools': _GEMMA_TOOLS}),
    ('<|channel>thought\nCheck.<channel|>answer\n<turn|>', {'enable_thinking': True}),
])
def test_gemma4_split_stream_matches_blocking_chat(text, body):
    class Stream(RecordingEngine):
        def stream(self, prompt, sampling_params):
            yield from self.reply

    def engine(_target):
        return Stream(_gemma4_target(), reply=text)

    _, plain = _post(None, body, engine_type=engine)
    _, live = _post(None, body, stream=True, engine_type=engine)
    assert plain.status_code == live.status_code == 200
    expected = plain.json()['choices'][0]
    choices = [choice for event in _stream_events(live) for choice in event['choices']]
    assert choices[-1]['finish_reason'] == expected['finish_reason']
    for key in ('content', 'reasoning_content'):
        assert ''.join(c['delta'].get(key) or '' for c in choices) == (expected['message'].get(key) or '')
    fragments = [item['function'] for c in choices for item in c['delta'].get('tool_calls', [])]
    calls = expected['message'].get('tool_calls', [])
    assert [f['name'] for f in fragments if 'name' in f] == [call['function']['name'] for call in calls]
    if calls:
        assert ''.join(f.get('arguments', '') for f in fragments) == calls[0]['function']['arguments']


def test_gemma4_required_tool_without_a_call_is_reported():
    engine = RecordingEngine(_gemma4_target(), reply="It is sunny.")
    _, response = _post(None, {"tools": _GEMMA_TOOLS, "tool_choice": "required"},
                        engine_type=lambda _target: engine)
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_details"]["reason"] == "tool_required_not_satisfied"


def test_gemma4_tool_choice_none_suppresses_only_its_own_call_marker():
    engine = RecordingEngine(_gemma4_target(), reply="plain")
    engine.tokenize = lambda text: [48] if text == "<|tool_call>" else [1, 2, 3]
    _, response = _post(None, {"tools": _GEMMA_TOOLS, "tool_choice": "none"},
                        engine_type=lambda _target: engine)
    assert response.status_code == 200, response.text
    assert engine.calls[-1][1].suppress_token_ids == (48,)


@pytest.mark.parametrize(("tool_choice", "directive"), [
    ("required", "You must call at least one function."),
    ({"type": "function", "function": {"name": "get_weather"}}, "You must call the function named 'get_weather'."),
    ("auto", None),
])
def test_gemma4_states_an_unenforced_tool_choice_in_the_prompt(tool_choice, directive):
    engine = RecordingEngine(_gemma4_target(), reply=_GEMMA_CALL)
    _, response = _post(None, {"tools": _GEMMA_TOOLS, "tool_choice": tool_choice},
                        engine_type=lambda _target: engine)
    assert response.status_code == 200, response.text
    prompt = str(engine.calls[-1][0][0])
    if directive is None:
        assert "You must call" not in prompt
    else:
        assert directive in prompt


@pytest.mark.parametrize(("max_tokens", "cap"), [(1, None), (3, 0), (4, 1), (64, 29)])
def test_default_budget_yields_to_a_short_max_tokens(max_tokens, cap):
    # Hy4 thinks by default and its close sequence is three tokens here; the
    # server's default budget must not refuse a request (or the startup smoke)
    # whose max_tokens cannot hold that sequence plus the answer reserve.
    engine, response = _post(_hy4_target(), {"max_tokens": max_tokens})
    assert response.status_code == 200, response.text
    sampling = _sampling(engine)
    assert getattr(sampling, "thinking_hard_token_cap", None) == cap


def test_explicit_reserve_that_cannot_fit_is_still_refused():
    _engine, response = _post(_hy4_target(), {"max_tokens": 2, "min_answer_tokens": 1})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "max_tokens"


class _Hy4Engine(RecordingEngine):
    def tokenize(self, text: str) -> list[int]:
        return [120030] if text == "</think:opensource>" else [1, 2, 3]


@pytest.mark.parametrize("stream", [False, True])
def test_hy4_reasoning_uses_its_own_markers(stream):
    engine, response = _post(
        _hy4_target(), {"max_tokens": 64}, stream=stream,
        engine_type=lambda target: _Hy4Engine(target, reply="plan it</think:opensource>Canberra"),
    )
    assert response.status_code == 200, response.text
    assert _prompt_text(engine).endswith("<think:opensource>")
    sampling = _sampling(engine)
    assert tuple(sampling.thinking_close_token_ids) == (120030,)
    if stream:
        events = _stream_events(response)
        deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
        reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
        content = "".join(d.get("content") or "" for d in deltas)
    else:
        message = response.json()["choices"][0]["message"]
        reasoning, content = message.get("reasoning_content"), message["content"]
    assert (reasoning, content) == ("plan it", "Canberra")


def test_hy4_no_think_answer_is_content():
    engine, response = _post(
        _hy4_target(), {"reasoning_effort": "off"},
        engine_type=lambda target: _Hy4Engine(target, reply="Canberra"),
    )
    assert response.status_code == 200, response.text
    message = response.json()["choices"][0]["message"]
    assert message["content"] == "Canberra" and not message.get("reasoning_content")


@pytest.mark.parametrize(("sequence", "status"), [
    ("</think:opensource>", 200), ("\n</think:opensource>", 200), ("</think>", 400),
])
def test_hy4_hard_close_sequence_must_contain_its_marker(sequence, status):
    _engine, response = _post(
        _hy4_target(), {"hard_close_sequence": sequence},
        engine_type=lambda target: _Hy4Engine(target),
    )
    assert response.status_code == status, response.text
    if status == 400:
        assert "</think:opensource>" in response.json()["error"]["message"]


@pytest.mark.parametrize(("effort", "rendered", "rounded"), [
    ("max", "THINK:max", False), ("xhigh", "THINK:max", True), ("medium", "THINK:high", True),
])
def test_hy4_serves_the_template_max_level(effort, rendered, rounded):
    engine, response = _post(_hy4_target(), {"reasoning_effort": effort})
    assert response.status_code == 200, response.text
    assert rendered in _prompt_text(engine)
    metadata = response.json()["hipengine"]["reasoning_controls"]
    assert metadata["resolved_level"] == rendered.split(":")[1]
    assert bool(metadata.get("rounded")) is rounded


_HY4_CALL = (
    "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>"
    "<arg_value:opensource>5 <b></arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("controls", [{}, {"reasoning_effort": "off"}])
@pytest.mark.parametrize(("tool_choice", "mode", "name"), [
    (None, "auto", None), ("required", "required", None),
    ({"type": "function", "function": {"name": "get_weather"}}, "required", "get_weather"),
])
def test_hy4_native_tool_calls(tool_choice, mode, name, controls, stream, captured_grammar):
    reasoning = "" if controls else "look it up</think:opensource>"
    body = {"tools": _GEMMA_TOOLS, "max_tokens": 64, **controls}
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    engine, response = _post(
        _hy4_target(), body, stream=stream,
        engine_type=lambda target: _Hy4Engine(target, reply=reasoning + _HY4_CALL),
    )
    assert response.status_code == 200, response.text
    sampling = _sampling(engine)
    assert sampling.tool_call_constraint is None and not sampling.forced_tokens_pending
    # Decoding enforces the choice, so the prompt does not have to plead for it.
    assert "You must call" not in _prompt_text(engine)
    spec = captured_grammar[-1]
    assert (spec["format"], spec["mode"], spec["name"]) == ("hy4_tools", mode, name)
    assert spec["reasoning_open"] is (not controls)
    if stream:
        choices = [e["choices"][0] for e in _stream_events(response) if e.get("choices")]
        deltas = [c["delta"] for c in choices]
        fragments = [call for d in deltas for call in d.get("tool_calls") or ()]
        called = fragments[0]["function"]["name"]
        arguments = "".join(f["function"].get("arguments") or "" for f in fragments)
        thought = "".join(d.get("reasoning_content") or "" for d in deltas)
        content = "".join(d.get("content") or "" for d in deltas)
        finish = choices[-1]["finish_reason"]
    else:
        choice = response.json()["choices"][0]
        called = choice["message"]["tool_calls"][0]["function"]["name"]
        arguments = choice["message"]["tool_calls"][0]["function"]["arguments"]
        thought = choice["message"].get("reasoning_content") or ""
        content, finish = choice["message"]["content"], choice["finish_reason"]
    assert (called, json.loads(arguments), finish) == ("get_weather", {"city": "5 <b>"}, "tool_calls")
    assert (thought, content or "") == ("" if controls else "look it up", "")


def test_hy4_tool_choice_none_suppresses_its_call_marker(captured_grammar):
    class Engine(_Hy4Engine):
        def tokenize(self, text: str) -> list[int]:
            return [120035] if text == "<tool_calls:opensource>" else super().tokenize(text)

    engine, response = _post(_hy4_target(), {"tools": _GEMMA_TOOLS, "tool_choice": "none", "max_tokens": 64},
                             engine_type=lambda target: Engine(target, reply="ok</think:opensource>No."))
    assert response.status_code == 200, response.text
    assert 120035 in _sampling(engine).suppress_token_ids
    assert not captured_grammar


@pytest.mark.parametrize("controls", [{}, {"reasoning_effort": "off"}])
def test_hy4_json_runs_through_the_grammar_not_the_text_closer(controls, captured_grammar):
    engine, response = _post(_hy4_target(), {"response_format": _JSON_FORMAT, "max_tokens": 64, **controls},
                             engine_type=lambda target: _Hy4Engine(target))
    assert response.status_code == 200, response.text
    assert _sampling(engine).json_object_close_forcing is False
    assert captured_grammar[-1]["format"] == "json_schema"
    assert captured_grammar[-1]["reasoning_open"] is (not controls)
