"""Tier A-style template parity checks for reasoning-control rendering.

Compares each model-owned renderer with a direct Jinja render of the same
artifact template for a matrix of control states. Templates come from local
artifacts or checked-in fixtures and skip when absent. A host with
``transformers`` installed can replace the Jinja oracle with
``PreTrainedTokenizer.apply_chat_template``; the prompt contract is identical.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.chat.gemma4 import render_gemma4_chat
from hipengine.chat.muse_glimmer import render_muse_glimmer_template
from hipengine.chat.qwen4_exp import render_qwen4_exp_chat


_QWEN4_SHARD = Path(
    "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)
_GEMMA4_TEMPLATE = Path(
    "/models/hf-hub/models--google--gemma-4-26B-A4B-it/snapshots/"
    "4d7ae4984b7db7de8f8457170b3f1a419ee76d52/chat_template.jinja"
)
_QWEN38_TEMPLATE = Path(__file__).parent / "fixtures" / "qwen4exp_chat_template.jinja"
_MUSE_TEMPLATE = (
    Path(__file__).parent / "fixtures" / "muse_glimmer" / "reasoning_mini.jinja"
)

_GENERATION_TAG = re.compile(r"(\{%[-+]?)\s*(end)?generation\s*([-+]?%\})")


def _reference_render(template: str, **kwargs) -> str:
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(str(message)))
    env.filters["tojson"] = lambda value, **opts: __import__("json").dumps(value, ensure_ascii=False, **opts)
    source = _GENERATION_TAG.sub(
        lambda match: "{} {} {}".format(
            match.group(1),
            "endif" if match.group(2) else "if true",
            match.group(3),
        ),
        template,
    )
    return env.from_string(source).render(**kwargs)


def _qwen4_template() -> str:
    if not _QWEN4_SHARD.exists():
        pytest.skip(f"local Qwen4 shard missing: {_QWEN4_SHARD}")
    from hipengine.loading.gguf import GGUFReader
    from hipengine.tokenization.gguf import Qwen4ExpGGUFTokenizer

    return Qwen4ExpGGUFTokenizer.from_gguf_info(GGUFReader(_QWEN4_SHARD).info).chat_template


def _gemma4_template() -> str:
    if not _GEMMA4_TEMPLATE.exists():
        pytest.skip(f"local Gemma 4 template missing: {_GEMMA4_TEMPLATE}")
    return _GEMMA4_TEMPLATE.read_text(encoding="utf-8")


def _direct_qwen_kwargs(*, enable_thinking=None, reasoning_effort=None):
    kwargs = {
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": None,
        "add_generation_prompt": True,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


@pytest.mark.parametrize(
    ("enable_thinking", "reasoning_effort"),
    [
        (None, None),
        (None, "low"),
        (None, "high"),
        (None, "xhigh"),
        (False, None),
        (True, None),
    ],
)
def test_qwen4_renderer_matches_template(enable_thinking, reasoning_effort):
    template = _qwen4_template()
    ours = render_qwen4_exp_chat(
        template,
        [{"role": "user", "content": "Hi"}],
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    expected = _reference_render(
        template,
        **_direct_qwen_kwargs(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        ),
    )
    assert ours == expected


@pytest.mark.parametrize(
    ("enable_thinking", "reasoning_effort"),
    [
        (None, None),
        (None, "low"),
        (None, "medium"),
        (None, "xhigh"),
        (False, None),
    ],
)
def test_qwen38_renderer_matches_fixture_template(enable_thinking, reasoning_effort):
    template = _QWEN38_TEMPLATE.read_text(encoding="utf-8")
    ours = render_qwen4_exp_chat(
        template,
        [{"role": "user", "content": "Hi"}],
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    expected = _reference_render(
        template,
        **_direct_qwen_kwargs(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        ),
    )
    assert ours == expected


@pytest.mark.parametrize("enable_thinking", [None, False, True])
def test_gemma4_renderer_matches_template(enable_thinking):
    template = _gemma4_template()
    ours = render_gemma4_chat(
        template,
        [{"role": "user", "content": "Hi"}],
        enable_thinking=enable_thinking,
    )
    kwargs = {
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": None,
        "add_generation_prompt": True,
        "bos_token": "<bos>",
        "eos_token": "<eos>",
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)
    expected = _reference_render(template, **kwargs)
    assert ours == expected


@pytest.mark.parametrize("reasoning_effort", [None, "low", "medium", "high", "xhigh"])
def test_muse_renderer_matches_fixture_template(reasoning_effort):
    template = _MUSE_TEMPLATE.read_text(encoding="utf-8")
    messages = [{"role": "user", "content": "Hi"}]
    ours = render_muse_glimmer_template(
        template,
        messages,
        reasoning_effort=reasoning_effort,
    )
    kwargs = {
        "messages": messages,
        "tools": None,
        "bos_token": "<|begin_of_text|>",
        "add_generation_prompt": True,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
        kwargs["reasoning_strength"] = reasoning_effort
    expected = _reference_render(template, **kwargs)
    assert ours == expected
