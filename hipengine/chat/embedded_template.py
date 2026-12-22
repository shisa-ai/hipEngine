"""Generic rendering of an artifact's embedded Jinja chat template."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
import json
import re
from typing import Any

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.chat.errors import ChatRequestError


# HuggingFace transformers adds {% generation %} blocks. They are transparent
# when rendering a prompt; keep their whitespace-control markers.
_GENERATION_TAG = re.compile(r"(\{%[-+]?)\s*(end)?generation\s*([-+]?%\})")


def _raise_template_error(message: object) -> None:
    raise ChatRequestError(str(message), param="messages")


def _tojson(value: Any, ensure_ascii: bool = False, indent: Any = None,
            separators: Any = None, sort_keys: bool = False) -> str:
    """transformers' ``tojson``: templates may pass any of these explicitly."""

    return json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


@lru_cache(maxsize=16)
def _compile_template(source: str):
    # Same environment shape as transformers' render_jinja_template: loop
    # controls and strftime_now are part of the chat-template contract.
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    environment.globals["raise_exception"] = _raise_template_error
    environment.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    environment.filters["tojson"] = _tojson
    return environment.from_string(
        _GENERATION_TAG.sub(
            lambda match: "{} {} {}".format(
                match.group(1),
                "endif" if match.group(2) else "if true",
                match.group(3),
            ),
            source,
        )
    )


def _normalize_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, Mapping):
            row = deepcopy(dict(message))
        elif hasattr(message, "model_dump"):
            row = deepcopy(message.model_dump())
        else:
            row = deepcopy(dict(message))
        for call in row.get("tool_calls") or ():
            function = call.get("function", call)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise ChatRequestError(
                        "tool_call.function.arguments must be valid JSON", param="messages"
                    ) from exc
            if function.get("arguments") is not None and not isinstance(
                function["arguments"], Mapping
            ):
                raise ChatRequestError(
                    "tool_call.function.arguments must be an object", param="messages"
                )
        normalized.append(row)
    return normalized


def render_embedded_chat_template(
    template: str,
    messages: Sequence[Any],
    *,
    tools: Sequence[Any] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = True,
    bos_token: str | None = None,
    eos_token: str | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> str:
    """Render ``template`` with only the variables the caller supplied.

    Omitting ``enable_thinking``/``reasoning_effort`` preserves the template's
    own defaults; ``None`` is not forwarded because several templates test
    ``is undefined`` separately from a supplied value.
    """

    if not template:
        raise ChatRequestError(
            "the artifact carries no tokenizer.chat_template", param="messages"
        )
    kwargs: dict[str, Any] = {
        "messages": _normalize_messages(messages),
        "tools": list(tools) if tools else None,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if bos_token is not None:
        kwargs["bos_token"] = bos_token
    if eos_token is not None:
        kwargs["eos_token"] = eos_token
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    try:
        return _compile_template(template).render(**kwargs)
    except ChatRequestError:
        raise
    except Exception as exc:  # noqa: BLE001 - template failures are request errors
        raise ChatRequestError(str(exc), param="messages") from exc


__all__ = ["render_embedded_chat_template"]
