"""Reasoning capability derived from what a chat template renders."""

from __future__ import annotations

import pytest

from hipengine.chat.reasoning import (
    ReasoningControlSpec,
    probe_template_reasoning_spec,
    template_reasoning_spec,
)


_QWEN38_STYLE = """\
{%- if enable_thinking is undefined or enable_thinking is true %}
{%- set e = reasoning_effort|default('xhigh') %}
{%- if e == 'high' %}{%- set e = 'xhigh' %}{%- endif %}
{%- if e not in ['low', 'medium', 'xhigh'] %}{{ raise_exception('bad effort ' ~ e) }}{%- endif %}
EFFORT={{ e }}
{%- else %}
NO_THINK
{%- endif %}
|{{ messages[0]['content'] }}
"""

# Same behavior as the Qwen3.8 shape above, phrased so that no regex in
# parse_template_reasoning_spec recognizes it.
_UNUSUAL_PHRASING = """\
{%- set allowed = {'lo': 'low', 'hi': 'high'} -%}
{%- set chosen = reasoning_effort if reasoning_effort is defined else 'high' -%}
{%- if chosen == 'off' -%}OFF
{%- elif chosen in allowed.values() -%}LEVEL={{ chosen }}
{%- else -%}{{ raise_exception('nope') }}{%- endif -%}
|{{ messages[0]['content'] }}
"""

_ACCEPTS_ANYTHING = """\
Reasoning strength: {{ reasoning_strength | default('high') }}
|{{ messages[0]['content'] }}
"""

_BINARY_DEFAULT_ON = """\
{%- set enable_thinking = enable_thinking | default(true) -%}
{{ 'THINK' if enable_thinking else 'NO_THINK' }}|{{ messages[0]['content'] }}
"""

_BINARY_DEFAULT_OFF = """\
{%- if enable_thinking is defined and enable_thinking is true -%}THINK{%- else -%}NO_THINK{%- endif -%}
|{{ messages[0]['content'] }}
"""

_NO_CONTROLS = "{{ messages[0]['content'] }}"


def test_aliases_come_from_identical_renders():
    spec = probe_template_reasoning_spec(_QWEN38_STYLE)
    assert spec is not None
    assert spec.native_levels == ("low", "medium", "xhigh")
    assert dict(spec.aliases) == {"high": "xhigh"}
    assert spec.default_level == "xhigh"
    assert spec.supports_off and spec.off_value is None  # off via enable_thinking
    resolved = spec.resolve("high")
    assert (resolved.level, resolved.rounded) == ("xhigh", True)
    assert spec.capabilities()["standard_resolution"]["high"] == "xhigh"
    # Unaccepted standard names still round to the nearest native level.
    assert spec.resolve("minimal").level == "low"


def test_unusual_phrasing_is_read_from_renders():
    spec = template_reasoning_spec(_UNUSUAL_PHRASING)
    assert spec is not None
    assert spec.native_levels == ("low", "high")
    assert spec.default_level == "high"
    assert spec.off_value == "off" and spec.supports_off


def test_template_accepting_any_string_keeps_declared_hints():
    hints = ReasoningControlSpec(native_levels=("low", "high"), supports_off=False, default_level="high")
    assert probe_template_reasoning_spec(_ACCEPTS_ANYTHING, hints) is hints
    assert probe_template_reasoning_spec(_ACCEPTS_ANYTHING) is None


@pytest.mark.parametrize(
    ("template", "default_enabled"),
    [(_BINARY_DEFAULT_ON, True), (_BINARY_DEFAULT_OFF, False)],
)
def test_binary_templates_report_their_rendered_default(template, default_enabled):
    spec = template_reasoning_spec(template)
    assert spec is not None and spec.is_binary
    assert spec.default_enabled is default_enabled
    assert spec.supports_off


def test_template_without_controls_or_failing_render_returns_hints():
    hints = ReasoningControlSpec(native_levels=(), default_enabled=True)
    assert probe_template_reasoning_spec(_NO_CONTROLS, hints) is hints
    assert probe_template_reasoning_spec("{{ raise_exception('x') }}", hints) is hints
    assert probe_template_reasoning_spec("", hints) is hints


def test_numeric_strength_hints_survive_the_probe():
    template = """\
{%- set m = {'low': 8, 'high': 256} -%}
{%- set e = reasoning_effort | default('high', true) -%}
{%- if e not in m %}{{ raise_exception('bad') }}{% endif -%}
S={{ m[e] }}|{{ messages[0]['content'] }}
"""
    hints = ReasoningControlSpec(
        native_levels=("low", "high"),
        supports_off=False,
        default_level="high",
        numeric_strengths=(("low", 8), ("high", 256)),
        system_override="system_message_reasoning_strength",
    )
    spec = probe_template_reasoning_spec(template, hints)
    assert spec.numeric_strengths == (("low", 8), ("high", 256))
    assert spec.system_override == "system_message_reasoning_strength"
    assert not spec.supports_off
