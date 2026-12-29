"""Gemma 4's embedded-template renderer.

The canonical Gemma 4 chat template reads several names as bare Jinja
variables and gives each a ``| default(...)`` fallback. That fallback is not
neutral: omitting ``enable_thinking`` renders an *empty* thought channel
(``<|channel>thought\\n<channel|>``), which instructs the model to skip
reasoning entirely rather than leaving the choice open. A caller that never
passes the flag therefore gets a silently non-reasoning model.

This module passes those names explicitly so the rendering reflects a decision
instead of a Jinja default.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.chat.errors import ChatRequestError


def _raise_template_error(message: object) -> None:
    raise ChatRequestError(str(message), param="messages")


@lru_cache(maxsize=8)
def _compile_template(source: str):
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = _raise_template_error
    return environment.from_string(source)


def _with_mapping_tool_arguments(message: dict[str, Any]) -> dict[str, Any]:
    """Decode OpenAI-style JSON-string call arguments for the template.

    The template serializes ``function.arguments`` key by key and raises on a
    string, while OpenAI clients replay them as JSON text.
    """

    calls = message.get("tool_calls")
    if not calls:
        return message
    decoded = []
    for call in calls:
        call = dict(call)
        function = dict(call.get("function") or {})
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                value = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise ChatRequestError(
                    "tool_calls[].function.arguments must be a JSON object", param="messages"
                ) from exc
            if not isinstance(value, Mapping):
                raise ChatRequestError(
                    "tool_calls[].function.arguments must be a JSON object", param="messages"
                )
            function["arguments"] = dict(value)
        call["function"] = function
        decoded.append(call)
    message["tool_calls"] = decoded
    return message


def render_gemma4_chat(
    template: str | None,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    preserve_thinking: bool | None = None,
    add_generation_prompt: bool = True,
    bos_token: str = "<bos>",
    eos_token: str = "<eos>",
) -> str:
    """Render a Gemma 4 chat template.

    ``enable_thinking`` is tri-state: ``None`` omits the variable so the
    artifact template's own default (off) applies; ``True`` enables reasoning
    and ``False`` pre-closes the thought channel. ``preserve_thinking`` only
    affects how prior tool-call turns are replayed; ``None`` keeps the
    template default.
    """

    if not template:
        raise ValueError(
            "the artifact carries no tokenizer.chat_template, so a chat prompt "
            "cannot be rendered; pass preformatted text instead"
        )

    normalized = [_with_mapping_tool_arguments(dict(message)) for message in messages]
    kwargs: dict[str, Any] = {
        "messages": normalized,
        "tools": list(tools) if tools else None,
        "add_generation_prompt": bool(add_generation_prompt),
        "bos_token": bos_token,
        "eos_token": eos_token,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)
    if preserve_thinking is not None:
        kwargs["preserve_thinking"] = bool(preserve_thinking)
    try:
        return _compile_template(template).render(**kwargs)
    except ChatRequestError:
        raise
    except Exception as exc:  # noqa: BLE001 - re-raised with template context
        raise ChatRequestError(
            f"the artifact's chat template could not be rendered ({exc})",
            param="messages",
        ) from exc


# ---------------------------------------------------------------------------
# Tool calls
#
# The embedded template replays a call as
#   <|tool_call>call:NAME{key:VALUE,...}<tool_call|>
# where VALUE is ``null``, ``true``/``false``, a bare number, a string between
# ``<|"|>`` delimiters, a ``{key:VALUE}`` object with bare keys, or a
# ``[VALUE,...]`` list (the template's ``format_argument`` with
# ``escape_keys=False``). The model emits calls in the same form, so the
# parser is that serializer's inverse.

GEMMA4_TOOL_CALL_OPEN = "<|tool_call>"
GEMMA4_TOOL_CALL_CLOSE = "<tool_call|>"
# After its calls the model opens the tool-response turn and generation stops
# there; the marker is protocol, not content.
GEMMA4_TOOL_RESPONSE_OPEN = "<|tool_response>"
_STRING_DELIMITER = '<|"|>'


@dataclass(frozen=True)
class Gemma4ParsedToolCall:
    name: str
    arguments: dict[str, Any]
    raw_text: str


@dataclass(frozen=True)
class Gemma4ParsedToolOutput:
    content: str
    tool_calls: tuple[Gemma4ParsedToolCall, ...]
    invalid_blocks: tuple[str, ...] = ()


class _ArgumentSyntaxError(ValueError):
    pass


class _ArgumentReader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def _skip_space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _expect(self, literal: str) -> None:
        self._skip_space()
        if not self.text.startswith(literal, self.pos):
            raise _ArgumentSyntaxError(f"expected {literal!r} at {self.pos}")
        self.pos += len(literal)

    def _peek(self, literal: str) -> bool:
        self._skip_space()
        return self.text.startswith(literal, self.pos)

    def value(self) -> Any:
        self._skip_space()
        if self._peek(_STRING_DELIMITER):
            self.pos += len(_STRING_DELIMITER)
            end = self.text.find(_STRING_DELIMITER, self.pos)
            if end < 0:
                raise _ArgumentSyntaxError("unterminated string")
            result = self.text[self.pos:end]
            self.pos = end + len(_STRING_DELIMITER)
            return result
        if self._peek("{"):
            return self.mapping()
        if self._peek("["):
            self.pos += 1
            items: list[Any] = []
            if self._peek("]"):
                self.pos += 1
                return items
            while True:
                items.append(self.value())
                if self._peek(","):
                    self.pos += 1
                    continue
                self._expect("]")
                return items
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in ",}] \t\r\n":
            self.pos += 1
        token = self.text[start:self.pos]
        if token == "null":
            return None
        if token in ("true", "false"):
            return token == "true"
        try:
            number = float(token)
        except ValueError:
            raise _ArgumentSyntaxError(f"unrecognized value {token!r}") from None
        return int(token) if token.lstrip("-").isdigit() else number

    def mapping(self) -> dict[str, Any]:
        self._expect("{")
        result: dict[str, Any] = {}
        if self._peek("}"):
            self.pos += 1
            return result
        while True:
            self._skip_space()
            if self._peek(_STRING_DELIMITER):
                key = self.value()
            else:
                start = self.pos
                while self.pos < len(self.text) and self.text[self.pos] not in ":,{}[] \t\r\n":
                    self.pos += 1
                key = self.text[start:self.pos]
            if not isinstance(key, str) or not key or key in result:
                raise _ArgumentSyntaxError("missing or repeated key")
            self._expect(":")
            result[key] = self.value()
            if self._peek(","):
                self.pos += 1
                continue
            self._expect("}")
            return result


def _parse_gemma4_call(body: str) -> tuple[str, dict[str, Any]]:
    text = body.strip()
    if not text.startswith("call:"):
        raise _ArgumentSyntaxError("missing call: prefix")
    brace = text.find("{")
    if brace < 0:
        raise _ArgumentSyntaxError("missing arguments")
    name = text[len("call:"):brace].strip()
    if not name or any(ch.isspace() for ch in name):
        raise _ArgumentSyntaxError("invalid function name")
    reader = _ArgumentReader(text[brace:])
    arguments = reader.mapping()
    reader._skip_space()
    if reader.pos != len(reader.text):
        raise _ArgumentSyntaxError("trailing text after arguments")
    return name, arguments


class Gemma4ToolParser:
    """Parse Gemma 4 native tool calls out of one assistant turn."""

    name = "gemma4_tool_call"
    # Declared calls need full validation. Without tools, the server may
    # stream up to the first native call or tool-response handoff marker.
    buffer_chat_stream = True
    live_text_until = (GEMMA4_TOOL_CALL_OPEN, GEMMA4_TOOL_RESPONSE_OPEN)
    capabilities = {
        "parser": "gemma4_tool_call",
        "format": "gemma4_native",
        "strict_malformed_blocks_rejected": True,
        "streaming_validation": "buffer_then_emit_json_argument_fragments",
    }

    def parse(
        self,
        model_output: str,
        *,
        tools: Sequence[Any] | None = None,
    ) -> Gemma4ParsedToolOutput:
        text = str(model_output)
        content: list[str] = []
        calls: list[Gemma4ParsedToolCall] = []
        invalid: list[str] = []
        pos = 0
        while True:
            start = text.find(GEMMA4_TOOL_CALL_OPEN, pos)
            if start < 0:
                content.append(text[pos:])
                break
            content.append(text[pos:start])
            body_start = start + len(GEMMA4_TOOL_CALL_OPEN)
            end = text.find(GEMMA4_TOOL_CALL_CLOSE, body_start)
            # A turn can end right after the arguments: the close marker is
            # optional at the end of the output, never in the middle.
            stop = len(text) if end < 0 else end
            block = text[start:stop if end < 0 else end + len(GEMMA4_TOOL_CALL_CLOSE)]
            try:
                name, arguments = _parse_gemma4_call(text[body_start:stop])
            except _ArgumentSyntaxError:
                invalid.append(block)
                content.append(block)
            else:
                calls.append(Gemma4ParsedToolCall(name=name, arguments=arguments, raw_text=block))
            if end < 0:
                break
            pos = end + len(GEMMA4_TOOL_CALL_CLOSE)
        text_content = "".join(content)
        if calls and text_content.rstrip().endswith(GEMMA4_TOOL_RESPONSE_OPEN):
            text_content = text_content.rstrip()[: -len(GEMMA4_TOOL_RESPONSE_OPEN)]
        return Gemma4ParsedToolOutput(
            content=text_content,
            tool_calls=tuple(calls),
            invalid_blocks=tuple(invalid),
        )
