"""Muse Glimmer ATEM chat rendering, reasoning, and tool contracts.

The renderer is a torch-free transcription of the GGUF-embedded ATEM Jinja
template: a turn is a sequence of ``<|start|>{role}[ to={recipient}]<|message|>``
blocks closed by ``<|eot|>`` (end of turn) or ``<|eom|>`` (end of message,
turn continues). Reasoning lives on the ``self`` channel, tool calls on a
channel named for the tool, and the final answer on ``user``.

A GGUF that embeds its chat template (Muse Glimmer 1.5 does) is rendered from
that template with Jinja, so the prompt is the one the model was trained on:
system identity, the ``commentary`` recipient, tool layout and the numeric
reasoning-strength scale all come from the file. The transcription above is the
fallback for an artifact without an embedded template.

The parsers follow the llama.cpp Muse Glimmer chat parser's segmentation
(``common/parsers/muse-glimmer.cpp`` in the local llama.cpp checkout).
Reasoning segments are re-emitted inside ``<think>`` markers in the parsed
content so the server's shared reasoning splitter can route them to
``reasoning_content``; ``<|eom|>`` is a message boundary, never a stop.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.chat.errors import ChatRequestError
from hipengine.chat.message_stream import MessageStream, Opened

MUSE_GLIMMER_CONTRACT = "muse_glimmer"

BOS_TOKEN = "<|begin_of_text|>"
DEFAULT_SYSTEM = "You are a helpful AI assistant."
DEFAULT_KNOWLEDGE_CUTOFF = "2026-01-04"
DEFAULT_REASONING_STRENGTH = "high"

MUSE_REASONING_OFF_VALUES = frozenset({
    "0", "none", "off", "disabled", "disable", "false", "nothink", "no_think",
})
_REASONING_EFFORT_MAP_RE = re.compile(
    r"reasoning_effort_map\s*=\s*\{([^}]*)\}", re.DOTALL
)
_REASONING_EFFORT_ENTRY_RE = re.compile(
    r"['\"]([A-Za-z0-9_]+)['\"]\s*:\s*(\d+)"
)
# HuggingFace transformers extends Jinja with {% generation %} blocks that mark
# trained assistant spans; they are transparent when rendering a prompt.
_GENERATION_TAG_RE = re.compile(r"(\{%[-+]?)\s*(end)?generation\s*([-+]?%\})")


class MuseChatRequestError(ChatRequestError):
    """A chat request the Muse template cannot render, naming the request field."""


_START = "<|start|>"
_MESSAGE = "<|message|>"
_EOT = "<|eot|>"
_EOM = "<|eom|>"

_FUNCTION_CALLS_OPEN = "<atem:function_calls>"
_FUNCTION_CALLS_CLOSE = "</atem:function_calls>"
_INVOKE_RE = re.compile(
    r"<atem:invoke name=\"([^\"]+)\">\n?(.*?)</atem:invoke>", re.DOTALL
)
_PARAMETER_RE = re.compile(
    r"<atem:parameter name=\"([^\"]+)\">(.*?)</atem:parameter>\n?", re.DOTALL
)
# One assistant message head: optional recipient plus the message marker.
_MESSAGE_HEAD_RE = re.compile(r"^(?:\s*to=([^\s<]+))?\s*<\|message\|>")
# What may still become such a head.
_UNFINISHED_HEAD_RE = re.compile(r"^\s*(?:t|to|to=[^\s<]*\s*)?(?:<(?:\|(?:m(?:e(?:s(?:s(?:a(?:g(?:e(?:\|)?)?)?)?)?)?)?)?)?)?$")


@dataclass(frozen=True)
class MuseGlimmerParsedToolCall:
    """One normalized ATEM function call."""

    name: str
    arguments: str
    raw_text: str


@dataclass(frozen=True)
class MuseGlimmerParsedToolOutput:
    """Content, calls, and malformed ATEM fragments from one output."""

    content: str
    tool_calls: tuple[MuseGlimmerParsedToolCall, ...]
    invalid_blocks: tuple[str, ...] = ()


def _message_field(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(key, default)
    return getattr(message, key, default)


def _normalize_message(message: Any) -> dict[str, Any]:
    tool_calls = _message_field(message, "tool_calls")
    normalized_calls = None
    if tool_calls:
        normalized_calls = []
        for tool_call in tool_calls:
            function = _message_field(tool_call, "function", tool_call)
            normalized_calls.append(
                {
                    "id": _message_field(tool_call, "id"),
                    "function": {
                        "name": _message_field(function, "name", ""),
                        "arguments": _message_field(function, "arguments", {}),
                    }
                }
            )
    return {
        "role": _message_field(message, "role"),
        "content": _message_field(message, "content"),
        "name": _message_field(message, "name"),
        "reasoning_content": _message_field(message, "reasoning_content"),
        "recipient": _message_field(message, "recipient"),
        "end_turn": _message_field(message, "end_turn"),
        "tool_calls": normalized_calls,
        "tool_call_id": _message_field(message, "tool_call_id"),
    }


def _render_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    pieces: list[str] = []
    for part in content:
        if isinstance(part, Mapping):
            part_type = part.get("type")
            text = part.get("text", "")
        elif hasattr(part, "type"):
            part_type = getattr(part, "type")
            text = getattr(part, "text", "")
        else:
            continue
        if part_type in ("image", "image_url", "input_image"):
            pieces.append("<|patch|>")
        elif part_type == "video":
            pieces.append("<|video|>")
        elif part_type == "text":
            pieces.append(str(text))
    return "".join(pieces)


def _tool_function(tool: Any) -> Mapping[str, Any]:
    if isinstance(tool, Mapping):
        function = tool.get("function")
        if isinstance(function, Mapping):
            return function
        return tool
    return {}


def _render_atem_call(tool_call: Mapping[str, Any]) -> str:
    function = tool_call.get("function", tool_call)
    name = str(function.get("name", ""))
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    if not isinstance(arguments, Mapping):
        arguments = {}
    pieces = [f'{_FUNCTION_CALLS_OPEN}\n<atem:invoke name="{name}">\n']
    for key, value in arguments.items():
        pieces.append(f'<atem:parameter name="{key}">')
        if isinstance(value, bool):
            pieces.append("true" if value else "false")
        elif value is None:
            pieces.append("null")
        elif isinstance(value, (Mapping, list, tuple)):
            pieces.append(json.dumps(value, ensure_ascii=False))
        else:
            pieces.append(str(value))
        pieces.append("</atem:parameter>\n")
    pieces.append(f"</atem:invoke>\n{_FUNCTION_CALLS_CLOSE}")
    return "".join(pieces)


def _render_tool_defs(tools: Sequence[Any]) -> str:
    pieces = [
        "In this environment you have access to a set of tools you can use to "
        "answer the user's question.\n\n",
        'You can invoke a function by writing a "<atem:function_calls>" block '
        "like the following:\n",
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n",
        "String and scalar parameters should be specified as is, while lists "
        "and objects should use JSON format. Note that spaces for string "
        "values are not stripped. The output is not expected to be valid XML "
        "and is parsed with regular expressions.\n",
        "Here are the functions available in JSONSchema format:\n",
        "// Tool metadata\n",
    ]
    namespaces: list[str] = []
    for tool in tools:
        namespace = str(_tool_function(tool).get("name", "")).split(".")[0]
        if namespace and namespace not in namespaces:
            namespaces.append(namespace)
    for namespace in namespaces:
        pieces.append(
            json.dumps({"name": namespace, "description": ""}, ensure_ascii=False)
            + "\n"
        )
    pieces.append("// Function schemas")
    for tool in tools:
        function = _tool_function(tool)
        pieces.append(
            "\n"
            + json.dumps(
                {
                    "name": function.get("name", ""),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                },
                ensure_ascii=False,
            )
        )
    pieces.append(
        "\n\nHere's an example of how to call a function in the tool set:\n"
        "(If the tool namespace is not specified, invoke the function directly "
        "as `example_function_name` rather than "
        "`example_tool_name.example_function_name`)\n\n"
        "to=example_tool_name.example_function_name\n\n"
        "<atem:function_calls>\n"
        '<atem:invoke name="example_tool_name.example_function_name">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "<atem:parameter name=\"example_parameter_2\">This is the value for the "
        "second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>"
    )
    return "".join(pieces)


def _valid_recipients(tools: Sequence[Any] | None) -> str:
    recipients = ['"self"']
    if tools:
        namespaces: list[str] = []
        for tool in tools:
            namespace = str(_tool_function(tool).get("name", "")).split(".")[0]
            if namespace and namespace not in namespaces:
                namespaces.append(namespace)
        recipients.extend(f'"{namespace}.*"' for namespace in namespaces)
    recipients.append('"user"')
    return "# Valid recipients: " + ", ".join(recipients) + "."


def _normalize_system_reasoning(text: str) -> str:
    for source, target in (
        ("Reasoning effort", "Reasoning strength"),
        ("Reasoning Effort", "Reasoning Strength"),
        ("reasoning effort", "reasoning strength"),
        ("REASONING EFFORT", "REASONING STRENGTH"),
    ):
        text = text.replace(source, target)
    return text


def _muse_template_effort_map(template: str | None) -> dict[str, int]:
    if not template:
        return {}
    match = _REASONING_EFFORT_MAP_RE.search(template)
    if match is None:
        return {}
    return {
        name.lower(): int(value)
        for name, value in _REASONING_EFFORT_ENTRY_RE.findall(match.group(1))
    }


def muse_reasoning_effort(
    template: str | None, requested: Any, *, param: str = "reasoning_effort"
) -> str | None:
    """Resolve a request's reasoning control to an effort name the template takes.

    Muse Glimmer 1.5's embedded template accepts exactly the names in its
    ``reasoning_effort_map`` (low, medium, high, xhigh; default xhigh) and
    renders each as a numeric ``Reasoning strength``. ``minimal`` and ``max``
    resolve to the lowest and highest declared level, and the numeric strength
    itself resolves to its name. ``None`` keeps the template default. A
    template without a map (Muse Glimmer 1.0) takes the name as given.

    Neither template has a reasoning-off mode, so a disable value is rejected
    here rather than rendered as a strength the model was not trained on.
    """

    if requested is None or str(requested).strip() == "":
        return None
    raw = str(requested).strip()
    lowered = raw.lower()
    if lowered in MUSE_REASONING_OFF_VALUES:
        raise MuseChatRequestError(
            "Muse Glimmer has no reasoning-off mode; its lowest reasoning "
            "effort is 'low'",
            param=param,
        )
    effort_map = _muse_template_effort_map(template)
    if not effort_map:
        return raw
    levels = sorted(effort_map, key=effort_map.__getitem__)
    if lowered in effort_map:
        return lowered
    if lowered == "minimal":
        return levels[0]
    if lowered == "max":
        return levels[-1]
    for name, strength in effort_map.items():
        if raw == str(strength):
            return name
    raise MuseChatRequestError(
        f"unsupported reasoning effort {raw!r}; Muse Glimmer accepts "
        f"{', '.join(levels)} (or minimal/max)",
        param=param,
    )


def _raise_template_error(message: Any) -> None:
    raise MuseChatRequestError(str(message), param="messages")


@lru_cache(maxsize=4)
def _compile_template(source: str):
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    environment.globals["raise_exception"] = _raise_template_error
    environment.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    environment.filters["tojson"] = (
        lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
    )
    return environment.from_string(
        _GENERATION_TAG_RE.sub(
            lambda m: f"{m.group(1)} {'endif' if m.group(2) else 'if true'} {m.group(3)}",
            source,
        )
    )


def _plain(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    return deepcopy(value)


def _template_message(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping) or callable(getattr(message, "model_dump", None)):
        row = dict(_plain(message))
    else:
        row = {key: value for key, value in _normalize_message(message).items() if value is not None}
    calls = row.get("tool_calls")
    if calls:
        row["tool_calls"] = [dict(_plain(call)) for call in calls]
        for call in row["tool_calls"]:
            function = call.get("function")
            if not isinstance(function, Mapping):
                continue
            function = call["function"] = dict(function)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except ValueError as exc:
                    raise MuseChatRequestError(
                        "assistant tool_call arguments must be a JSON object",
                        param="messages",
                    ) from exc
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, Mapping):
                raise MuseChatRequestError(
                    "assistant tool_call arguments must be a JSON object", param="messages"
                )
            function["arguments"] = dict(arguments)
    return row


def render_muse_glimmer_template(
    template: str,
    messages: Sequence[Any],
    *,
    tools: Sequence[Any] | None = None,
    reasoning_effort: str | None = None,
    current_date: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render chat messages with the template embedded in the Muse GGUF.

    ``reasoning_effort`` is a name already resolved by
    :func:`muse_reasoning_effort`. It is also bound as ``reasoning_strength``,
    the variable the Muse Glimmer 1.0 template reads, as llama.cpp does.
    """

    kwargs: dict[str, Any] = {
        "messages": [
            _template_message(message)
            for message in messages
            if isinstance(message, Mapping) or hasattr(message, "role")
        ],
        "tools": [_plain(tool) for tool in tools] if tools else None,
        "bos_token": BOS_TOKEN,
        "add_generation_prompt": add_generation_prompt,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = kwargs["reasoning_strength"] = reasoning_effort
    if current_date is not None:
        kwargs["current_date"] = current_date
    return _compile_template(template).render(**kwargs)


def render_muse_glimmer_chat(
    messages: Sequence[Any],
    *,
    tools: Sequence[Any] | None = None,
    reasoning_strength: str | None = None,
    current_date: str | None = None,
    knowledge_cutoff: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render chat messages with the Muse Glimmer 1.0 ATEM layout.

    This is the fallback for a GGUF without an embedded chat template.
    """

    strength = reasoning_strength or DEFAULT_REASONING_STRENGTH
    pieces: list[str] = [BOS_TOKEN]
    message_list = [
        _normalize_message(message)
        for message in messages
        if isinstance(message, Mapping) or hasattr(message, "role")
    ]
    has_system = any(message.get("role") == "system" for message in message_list)

    if not has_system:
        pieces.append(f"{_START}system{_MESSAGE}{DEFAULT_SYSTEM}")
        pieces.append(f"\nKnowledge cutoff: {knowledge_cutoff or DEFAULT_KNOWLEDGE_CUTOFF}.")
        if current_date:
            pieces.append(f"\nCurrent date: {current_date}.")
        pieces.append(f"\n\nReasoning strength: {strength}.")
        if tools:
            pieces.append("\n\n" + _render_tool_defs(tools))
        pieces.append(f"\n\n{_valid_recipients(tools)}{_EOT}")

    call_names = {}
    for index, message in enumerate(message_list):
        role = message.get("role")
        next_same_role = (
            index + 1 < len(message_list)
            and message_list[index + 1].get("role") == role
        )
        end_token = _EOM if next_same_role else _EOT
        if role == "system":
            text = _normalize_system_reasoning(_render_content(message.get("content")))
            pieces.append(f"{_START}system{_MESSAGE}{text}")
            if "reasoning strength" not in text.lower():
                pieces.append(f"\n\nReasoning strength: {strength}.")
            if tools:
                pieces.append("\n\n" + _render_tool_defs(tools))
            pieces.append(f"\n\n{_valid_recipients(tools)}{_EOT}")
        elif role == "user":
            pieces.append(
                f"{_START}user{_MESSAGE}{_render_content(message.get('content'))}{_EOT}"
            )
        elif role == "tool":
            name = str(message.get("name") or call_names.get(message["tool_call_id"], ""))
            pieces.append(
                f'{_START}tool {name}{_MESSAGE}<tool_output name="{name}">\n'
                f"{_render_content(message.get('content'))}\n</tool_output>{_EOT}"
            )
        elif role == "assistant":
            reasoning = message.get("reasoning_content")
            if reasoning:
                pieces.append(
                    f"{_START}assistant to=self{_MESSAGE}{reasoning}{_EOM}"
                )
            tool_calls = message.get("tool_calls")
            if tool_calls:
                for call_index, tool_call in enumerate(tool_calls):
                    function = tool_call["function"]
                    if tool_call["id"]:
                        call_names[tool_call["id"]] = function["name"]
                    pieces.append(
                        f"{_START}assistant to={function.get('name', '')}{_MESSAGE}"
                        + _render_atem_call(tool_call)
                        + (end_token if call_index == len(tool_calls) - 1 else _EOM)
                    )
            else:
                recipient = str(message.get("recipient") or "user")
                end_turn = message.get("end_turn")
                if end_turn is None:
                    end_turn = recipient == "user"
                pieces.append(
                    f"{_START}assistant to={recipient}{_MESSAGE}"
                    f"{_render_content(message.get('content'))}"
                    f"{_EOT if end_turn else _EOM}"
                )

    if add_generation_prompt:
        pieces.append(f"{_START}assistant")
    return "".join(pieces)


def _parameter_value(raw: str, schema: Mapping[str, Any]) -> Any:
    """Decode one ATEM parameter value following the llama.cpp parser contract."""

    declared = schema.get("type")
    types = declared if isinstance(declared, list) else [declared]
    if "string" in types:
        return raw
    text = raw.strip()
    try:
        return json.loads(text)
    except ValueError:
        return raw


class MuseGlimmerToolStream(MessageStream):
    """Reasoning, answer text and ATEM calls while the model writes its messages."""

    ends = (_EOM, _EOT)

    def __init__(self, functions: Iterable[str]) -> None:
        super().__init__()
        self._schemas = dict(functions) if isinstance(functions, Mapping) else dict.fromkeys(functions, {})

    def open_header(self, text: str) -> Opened | None:
        # The prompt ends with the marker of the first message.
        marker = f"{_START}assistant"
        if marker.startswith(text):
            return None
        begin = len(marker) if text.startswith(marker) else 0
        head = _MESSAGE_HEAD_RE.match(text[begin:])
        if head is None:
            return None if _UNFINISHED_HEAD_RE.match(text[begin:]) else Opened(0, None)
        recipient = head.group(1) or "user"
        field = {"self": "reasoning_content", "user": "content", "commentary": "content"}.get(recipient, "tool")
        return Opened(begin + head.end(), field, recipient)

    def read_call(self, header: str, body: str) -> MuseGlimmerParsedToolCall | None:
        call = MuseGlimmerToolParser()._parse_tool_body(header, body, self._schemas)
        return call if call is not None and call.name in self._schemas else None


class MuseGlimmerToolParser:
    """Parse Muse Glimmer ATEM tool calls out of one assistant turn."""

    name = MUSE_GLIMMER_CONTRACT
    # Even plain replies need this parser once complete. ``tool_stream`` sends them live before that.
    buffer_chat_stream = True
    tool_stream = MuseGlimmerToolStream
    capabilities = {
        "parser": MUSE_GLIMMER_CONTRACT,
        "format": "atem_xml",
        "strict_malformed_blocks_rejected": True,
        "streaming_validation": "live_text_whole_calls",
    }

    def parse(
        self,
        model_output: str,
        *,
        tools: Sequence[Any] | None = None,
    ) -> MuseGlimmerParsedToolOutput:
        segments = _split_assistant_messages(str(model_output))
        content_parts: list[str] = []
        calls: list[MuseGlimmerParsedToolCall] = []
        invalid: list[str] = []
        schemas: dict[str, Mapping[str, Any]] = {}
        for tool in tools or ():
            function = _tool_function(tool)
            parameters = function.get("parameters", {})
            properties = (
                parameters.get("properties", {}) if isinstance(parameters, Mapping) else {}
            )
            schemas[str(function.get("name", ""))] = properties

        for recipient, body in segments:
            if recipient == "self":
                content_parts.append(f"<think>{body}</think>")
            elif recipient in ("user", "commentary"):
                # Muse Glimmer 1.5 sends user-visible progress updates to
                # "commentary" before or between tool calls.
                content_parts.append(body)
            else:
                parsed_call = self._parse_tool_body(recipient, body, schemas)
                if parsed_call is None:
                    invalid.append(body)
                    content_parts.append(body)
                else:
                    calls.append(parsed_call)
        return MuseGlimmerParsedToolOutput(
            content="".join(content_parts),
            tool_calls=tuple(calls),
            invalid_blocks=tuple(invalid),
        )

    def _parse_tool_body(
        self,
        recipient: str,
        body: str,
        schemas: Mapping[str, Mapping[str, Any]],
    ) -> MuseGlimmerParsedToolCall | None:
        text = body.strip()
        if not text.startswith(_FUNCTION_CALLS_OPEN) or not text.endswith(_FUNCTION_CALLS_CLOSE):
            return None
        invoke = _INVOKE_RE.fullmatch(text[len(_FUNCTION_CALLS_OPEN):-len(_FUNCTION_CALLS_CLOSE)].strip())
        if invoke is None:
            return None
        name, args_text = invoke.groups()
        if recipient not in (name, name.split(".")[0]):
            return None
        properties = schemas.get(name, {})
        arguments: dict[str, Any] = {}
        end = 0
        for parameter in _PARAMETER_RE.finditer(args_text):
            key, value = parameter.groups()
            if args_text[end : parameter.start()].strip() or key in arguments:
                return None
            arguments[key] = _parameter_value(value, properties.get(key, {}))
            end = parameter.end()
        if args_text[end:].strip():
            return None
        return MuseGlimmerParsedToolCall(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False, allow_nan=False),
            raw_text=body,
        )


def _split_assistant_messages(text: str) -> list[tuple[str, str]]:
    """Split generated text into (recipient, body) assistant messages."""

    segments: list[tuple[str, str]] = []
    rest = text
    while rest:
        # The first generated message has no start marker (the generation
        # prompt ended with it); later messages carry the full marker.
        if rest.startswith(f"{_START}assistant"):
            rest = rest[len(_START) + len("assistant") :]
        head = _MESSAGE_HEAD_RE.match(rest)
        if head is None:
            if rest.strip():
                segments.append(("user", rest))
            break
        recipient = head.group(1) or "user"
        body = rest[head.end() :]
        end_match = re.search(r"<\|(?:eom|eot)\|>", body)
        if end_match is None:
            segments.append((recipient, body))
            break
        segments.append((recipient, body[: end_match.start()]))
        rest = body[end_match.end() :]
    return segments


class MuseGlimmerReasoningParser:
    """Detect Muse Glimmer reasoning state from a rendered prompt."""

    name = MUSE_GLIMMER_CONTRACT

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def initially_open(self, prompt: str) -> bool:
        """True when the prompt ends inside the self (reasoning) channel."""

        tail = str(prompt).rsplit(f"{_START}assistant", 1)[-1]
        return tail.startswith(" to=self")

    def initially_open_ids(self, ids: Sequence[int]) -> bool:
        return self.initially_open(
            self.tokenizer.decode(ids, skip_special=False)
        )


__all__ = [
    "MUSE_GLIMMER_CONTRACT",
    "MUSE_REASONING_OFF_VALUES",
    "MuseGlimmerParsedToolCall",
    "MuseGlimmerParsedToolOutput",
    "MuseGlimmerReasoningParser",
    "MuseChatRequestError",
    "MuseGlimmerToolParser",
    "MuseGlimmerToolStream",
    "muse_reasoning_effort",
    "render_muse_glimmer_chat",
    "render_muse_glimmer_template",
]
