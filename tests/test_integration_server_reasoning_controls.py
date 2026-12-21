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
from hipengine.server.api import ServerConfig, create_app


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
"""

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
    target = object.__new__(Hy4GGUFGenerator)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    target._template = env.from_string(_HY4_TEMPLATE)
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


def _post(target, body, *, stream: bool = False):
    engine = RecordingEngine(target)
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

    engine, response = _post(_inkling2_target(), {"reasoning_effort": "none"})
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
