"""Muse Glimmer ATEM chat rendering, reasoning, and tool contracts.

The renderer is a torch-free transcription of the GGUF-embedded ATEM Jinja
template: a turn is a sequence of ``<|start|>{role}[ to={recipient}]<|message|>``
blocks closed by ``<|eot|>`` (end of turn) or ``<|eom|>`` (end of message,
turn continues). Reasoning lives on the ``self`` channel, tool calls on a
channel named for the tool, and the final answer on ``user``.

The parsers follow the llama.cpp Muse Glimmer chat parser's segmentation
(``common/parsers/muse-glimmer.cpp`` in the local llama.cpp checkout).
Reasoning segments are re-emitted inside ``<think>`` markers in the parsed
content so the server's shared reasoning splitter can route them to
``reasoning_content``; ``<|eom|>`` is a message boundary, never a stop.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MUSE_GLIMMER_CONTRACT = "muse_glimmer"

BOS_TOKEN = "<|begin_of_text|>"
DEFAULT_SYSTEM = "You are a helpful AI assistant."
DEFAULT_KNOWLEDGE_CUTOFF = "2026-01-04"
DEFAULT_REASONING_STRENGTH = "high"

_DISABLED_REASONING_VALUES = frozenset({
    "0", "none", "off", "disabled", "disable", "false", "nothink", "no_think",
})
_REASONING_EFFORT_MAP_RE = re.compile(
    r"reasoning_effort_map\s*=\s*\{([^}]*)\}", re.DOTALL
)
_REASONING_EFFORT_ENTRY_RE = re.compile(
    r"['\"]([A-Za-z0-9_]+)['\"]\s*:\s*(\d+)"
)
_REASONING_EFFORT_DEFAULT_RE = re.compile(
    r"reasoning_effort\s*\|\s*default\(\s*['\"]([^'\"]+)['\"]"
)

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


def _muse_template_effort_map(template: str | None) -> dict[str, str]:
    if not template:
        return {}
    match = _REASONING_EFFORT_MAP_RE.search(template)
    if match is None:
        return {}
    return {
        name.lower(): str(value)
        for name, value in _REASONING_EFFORT_ENTRY_RE.findall(match.group(1))
    }


def _muse_template_default_strength(
    template: str | None, effort_map: Mapping[str, str]
) -> str:
    if not effort_map:
        return DEFAULT_REASONING_STRENGTH
    match = _REASONING_EFFORT_DEFAULT_RE.search(template or "")
    default_name = match.group(1).lower() if match else ""
    if default_name in effort_map:
        return effort_map[default_name]
    return max(effort_map.values(), key=int)


def muse_reasoning_strength(template: str | None, reasoning_strength: Any) -> str:
    """Resolve a request reasoning control to the strength string Muse expects.

    Muse Glimmer 1.5's embedded template maps effort names to numeric strengths
    (low=8, medium=32, high=256, xhigh=512) and defaults to xhigh; its training
    format has no ``none`` strength, so disabling reasoning is expressed as
    ``Reasoning strength: 0.``. The earlier 30B template uses the name directly
    and defaults to ``high``.
    """

    effort_map = _muse_template_effort_map(template)
    if reasoning_strength is None or str(reasoning_strength).strip() == "":
        return _muse_template_default_strength(template, effort_map)
    raw = str(reasoning_strength).strip()
    lowered = raw.lower()
    if lowered in _DISABLED_REASONING_VALUES:
        return "0"
    if not effort_map:
        return raw
    if lowered in effort_map:
        return effort_map[lowered]
    if lowered == "minimal" and "low" in effort_map:
        return effort_map["low"]
    if lowered == "max":
        if "xhigh" in effort_map:
            return effort_map["xhigh"]
        return max(effort_map.values(), key=int)
    if raw.isdigit() and raw in effort_map.values():
        return raw
    raise ValueError(
        f"unsupported reasoning strength {raw!r}; expected one of "
        f"{sorted(effort_map)}, 0, or none/off/disabled"
    )


def render_muse_glimmer_chat(
    messages: Sequence[Any],
    *,
    tools: Sequence[Any] | None = None,
    reasoning_strength: str | None = None,
    current_date: str | None = None,
    knowledge_cutoff: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render chat messages with the ATEM template embedded in the GGUF."""

    strength = muse_reasoning_strength(None, reasoning_strength)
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


class MuseGlimmerToolParser:
    """Parse Muse Glimmer ATEM tool calls out of one assistant turn."""

    name = MUSE_GLIMMER_CONTRACT
    buffer_chat_stream = True
    capabilities = {
        "parser": MUSE_GLIMMER_CONTRACT,
        "format": "atem_xml",
        "strict_malformed_blocks_rejected": True,
        "streaming_validation": "buffer_then_emit_json_argument_fragments",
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
            elif recipient == "user":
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
    "MuseGlimmerParsedToolCall",
    "MuseGlimmerParsedToolOutput",
    "MuseGlimmerReasoningParser",
    "MuseGlimmerToolParser",
    "muse_reasoning_strength",
    "render_muse_glimmer_chat",
]
