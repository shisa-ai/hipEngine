"""Hy4's native tool-call protocol.

The embedded chat template writes one assistant turn's calls as::

    <tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>…</tool_call>…</tool_calls>

Every marker carries an ``:opensource`` suffix and is one token. String values
are written verbatim and every other value as JSON, so reading a value back
needs the declared parameter schema: ``5`` is a string for a string parameter
and a number for an integer one. ``argument_types`` is that decision; the
parser and the output grammar (``hipengine/generation/grammar.py``,
``hy4_tools``) share it so they cannot disagree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any

HY4_THINK_OPEN = "<think:opensource>"
HY4_THINK_CLOSE = "</think:opensource>"
HY4_TOOL_CALLS_OPEN = "<tool_calls:opensource>"
HY4_TOOL_CALLS_CLOSE = "</tool_calls:opensource>"
HY4_TOOL_CALL_OPEN = "<tool_call:opensource>"
HY4_TOOL_CALL_CLOSE = "</tool_call:opensource>"
HY4_ARG_KEY_OPEN = "<arg_key:opensource>"
HY4_ARG_KEY_CLOSE = "</arg_key:opensource>"
HY4_ARG_VALUE_OPEN = "<arg_value:opensource>"
HY4_ARG_VALUE_CLOSE = "</arg_value:opensource>"

# Roles the output grammar addresses by token id.
HY4_GRAMMAR_MARKERS = {
    "think_close": HY4_THINK_CLOSE,
    "tool_calls_open": HY4_TOOL_CALLS_OPEN,
    "tool_calls_close": HY4_TOOL_CALLS_CLOSE,
    "tool_call_open": HY4_TOOL_CALL_OPEN,
    "tool_call_close": HY4_TOOL_CALL_CLOSE,
    "arg_key_open": HY4_ARG_KEY_OPEN,
    "arg_key_close": HY4_ARG_KEY_CLOSE,
    "arg_value_open": HY4_ARG_VALUE_OPEN,
    "arg_value_close": HY4_ARG_VALUE_CLOSE,
}

_CALL = re.compile(
    re.escape(HY4_TOOL_CALL_OPEN) + r"(.*?)" + re.escape(HY4_TOOL_CALL_CLOSE), re.DOTALL
)
_ARGUMENT = re.compile(
    re.escape(HY4_ARG_KEY_OPEN) + r"(.*?)" + re.escape(HY4_ARG_KEY_CLOSE) + r"\s*"
    + re.escape(HY4_ARG_VALUE_OPEN) + r"(.*?)" + re.escape(HY4_ARG_VALUE_CLOSE),
    re.DOTALL,
)
_TOOL_MARKERS = tuple(
    marker for role, marker in HY4_GRAMMAR_MARKERS.items() if role != "think_close"
)


def resolve_schema(schema: Any, root: Mapping[str, Any]) -> Any:
    """Follow local ``$ref`` and single-branch ``allOf`` to the real schema."""

    for _ in range(16):
        if not isinstance(schema, Mapping):
            return schema
        ref = schema.get("$ref")
        branches = schema.get("allOf")
        if isinstance(ref, str) and ref.startswith("#/"):
            node: Any = root
            for part in ref[2:].split("/"):
                key = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or key not in node:
                    return schema
                node = node[key]
            schema = node
        elif isinstance(branches, Sequence) and len(branches) == 1 and "type" not in schema:
            schema = branches[0]
        else:
            return schema
    return schema


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, Mapping) else "array"


def argument_types(schema: Any, root: Mapping[str, Any]) -> frozenset[str] | None:
    """JSON types a parameter admits; ``None`` when the schema does not say."""

    schema = resolve_schema(schema, root)
    if not isinstance(schema, Mapping):
        return None
    if "const" in schema:
        return frozenset({_json_type(schema["const"])})
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return frozenset(_json_type(value) for value in schema["enum"])
    declared = schema.get("type")
    if isinstance(declared, str):
        return frozenset({declared})
    if isinstance(declared, list) and declared:
        return frozenset(str(item) for item in declared)
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            branches = [argument_types(branch, root) for branch in schema[key]]
            return None if None in branches else frozenset().union(*branches)
    return None


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def decode_argument(text: str, types: frozenset[str] | None) -> Any:
    """Read one ``<arg_value>`` body back into the value the template wrote."""

    if types == {"string"}:
        return text
    admits_text = types is None or "string" in types
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        if admits_text:
            return text
        raise
    if types is None:
        return value
    kind = _json_type(value)
    if kind != "string" and (kind in types or (kind == "integer" and "number" in types)):
        return value
    if admits_text:
        return text
    raise ValueError(f"argument is {kind}, expected {', '.join(sorted(types))}")


@dataclass(frozen=True)
class Hy4ParsedToolCall:
    name: str
    arguments: str
    raw_text: str


@dataclass(frozen=True)
class Hy4ParsedToolOutput:
    content: str
    tool_calls: tuple[Hy4ParsedToolCall, ...]
    invalid_blocks: tuple[str, ...] = ()


class Hy4ToolParser:
    """Parse Hy4 native tool calls out of one assistant turn."""

    name = "hy4_tool_calls"
    requires_declared_tools = True
    capabilities = {
        "parser": name,
        "format": "hy4_native",
        "strict_malformed_blocks_rejected": True,
        "json_compatibility": False,
        "string_argument_whitespace": "schema_typed_verbatim",
        "streaming_validation": "buffer_then_emit_json_argument_fragments",
        "strict_decoding_scope": "hy4_arguments_with_declared_schemas",
        "required_tool_start_forcing_scope": "grammar_mask",
        "specific_tool_name_prefix_forcing_scope": "grammar_mask",
        "strict_tool_schema_prefix_anchor": False,
        "tool_call_close_repair": False,
    }

    def parse_with_initial_reasoning(
        self, text: str, *, tools: Sequence[Any] | None = None, initially_open: bool = False,
    ) -> Hy4ParsedToolOutput:
        if initially_open and HY4_THINK_CLOSE not in text:
            # The turn ended while still reasoning; nothing was called.
            return Hy4ParsedToolOutput(content=text, tool_calls=())
        return self._parse(text, text.find(HY4_THINK_CLOSE) if initially_open else None, tools)

    def parse(self, model_output: str, *, tools: Sequence[Any] | None = None) -> Hy4ParsedToolOutput:
        return self._parse(str(model_output), None, tools)

    def _parse(self, text: str, close_at: int | None, tools: Sequence[Any] | None) -> Hy4ParsedToolOutput:
        if close_at is None:
            # An argument may spell the marker out as ordinary text, so only a
            # close marker ahead of the first call ends reasoning.
            head, _, _ = text.partition(HY4_TOOL_CALLS_OPEN)
            close_at = head.find(HY4_THINK_CLOSE)
        # Text up to the close marker is reasoning, never a call. It is passed
        # through for the server's reasoning split.
        body_at = 0 if close_at < 0 else close_at + len(HY4_THINK_CLOSE)
        reasoning, body = text[:body_at], text[body_at:]
        schemas = {}
        for tool in tools or ():
            function = tool.get("function", tool)
            schemas[function.get("name")] = function.get("parameters") or {}

        calls: list[Hy4ParsedToolCall] = []
        invalid: list[str] = []
        content: list[str] = []

        def outside(text: str) -> None:
            # Only the outer wrapper may appear between complete calls. Any
            # other marker there belongs to a truncated or broken call.
            bare = text.replace(HY4_TOOL_CALLS_OPEN, "").replace(HY4_TOOL_CALLS_CLOSE, "")
            if any(marker in bare for marker in _TOOL_MARKERS):
                invalid.append(text)
            content.append(bare)

        cursor = 0
        for match in _CALL.finditer(body):
            outside(body[cursor:match.start()])
            cursor = match.end()
            try:
                name, arguments = self._parse_call(match.group(1), schemas)
            except ValueError:
                invalid.append(match.group(0))
                content.append(match.group(0))
            else:
                calls.append(Hy4ParsedToolCall(
                    name, json.dumps(arguments, ensure_ascii=False, allow_nan=False), match.group(0)
                ))
        outside(body[cursor:])
        if HY4_TOOL_CALLS_OPEN in body and not (calls or invalid):
            invalid.append(body)  # opened a call list and never made a call
        answer = "".join(content)
        if calls and not answer.strip():
            answer = ""
        return Hy4ParsedToolOutput(reasoning + answer, tuple(calls), tuple(invalid))

    @staticmethod
    def _parse_call(body: str, schemas: Mapping[Any, Mapping[str, Any]]) -> tuple[str, dict[str, Any]]:
        start = body.find(HY4_ARG_KEY_OPEN)
        name = (body if start < 0 else body[:start]).strip()
        if not name or any(marker in name for marker in _TOOL_MARKERS):
            raise ValueError("missing or malformed function name")
        root = schemas.get(name, {})
        parameters = resolve_schema(root, root)
        properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
        properties = properties if isinstance(properties, Mapping) else {}
        arguments: dict[str, Any] = {}
        rest = "" if start < 0 else body[start:]
        cursor = 0
        for match in _ARGUMENT.finditer(rest):
            key, value = match.groups()
            if rest[cursor:match.start()].strip() or not key or key in arguments:
                raise ValueError("missing, repeated or malformed argument")
            arguments[key] = decode_argument(value, argument_types(properties.get(key), root))
            cursor = match.end()
        if rest[cursor:].strip():
            raise ValueError("trailing text after arguments")
        return name, arguments


__all__ = [
    "HY4_GRAMMAR_MARKERS",
    "HY4_THINK_CLOSE",
    "HY4_THINK_OPEN",
    "HY4_TOOL_CALLS_OPEN",
    "Hy4ParsedToolCall",
    "Hy4ParsedToolOutput",
    "Hy4ToolParser",
    "argument_types",
    "decode_argument",
    "resolve_schema",
]
