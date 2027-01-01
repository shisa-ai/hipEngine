"""Inkling 2 chat output parsing: message channels, reasoning and tool calls.

The Inkling 2 template frames every assistant part as its own message::

    <|message_model|><|content_thinking|>…<|end_message|>
    <|message_model|><|content_text|>…<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{…}}<|end_message|>
    <|content_model_end_sampling|>

Generated text therefore has to be decoded with special tokens kept.  The
thinking channel becomes ``<think>…</think>`` so the server's reasoning split
treats it like every other model; text parts become content; tool parts become
tool calls.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from typing import Any

from hipengine.chat.message_stream import MessageStream, Opened

MESSAGE_MODEL = "<|message_model|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
_CHANNELS = (CONTENT_THINKING, CONTENT_TEXT, CONTENT_TOOL_JSON)


@dataclass(frozen=True)
class Inkling2ToolCall:
    name: str
    arguments: str
    raw_text: str


@dataclass(frozen=True)
class Inkling2ChatOutput:
    content: str
    tool_calls: tuple[Inkling2ToolCall, ...]
    invalid_blocks: tuple[str, ...] = ()


def _split_header(segment: str) -> tuple[str, str | None, str]:
    """Return (header, channel marker, body) for one model message."""

    first = None
    for marker in _CHANNELS:
        at = segment.find(marker)
        if at >= 0 and (first is None or at < first[0]):
            first = (at, marker)
    if first is None:
        return segment, None, ""
    at, marker = first
    return segment[:at], marker, segment[at + len(marker):]


def _parse_tool_call(header: str, body: str) -> Inkling2ToolCall:
    name = header.strip()
    payload, end = json.JSONDecoder().raw_decode(body.strip())
    if body.strip()[end:].strip():
        raise ValueError("trailing text after the tool call object")
    if not isinstance(payload, dict) or set(payload) != {"name", "args"}:
        raise ValueError("tool call object must hold exactly name and args")
    if not isinstance(payload["args"], dict):
        raise ValueError("tool call args must be an object")
    if not name or payload["name"] != name:
        raise ValueError("tool call name does not match its message header")
    return Inkling2ToolCall(
        name=name,
        arguments=json.dumps(payload["args"], ensure_ascii=False, allow_nan=False),
        raw_text=body.strip(),
    )


class Inkling2ToolStream(MessageStream):
    """Reasoning, answer text and tool calls while the model writes its messages."""

    start, ends, terminal = MESSAGE_MODEL, (END_MESSAGE,), (END_SAMPLING,)

    def __init__(self, names: Iterable[str]) -> None:
        super().__init__()
        self.names = frozenset(names)

    def open_header(self, text: str) -> Opened | None:
        found = self._first((*_CHANNELS, MESSAGE_MODEL, END_MESSAGE))
        if found is None:
            return None
        at, channel = found
        field = {CONTENT_THINKING: "reasoning_content", CONTENT_TEXT: "content", CONTENT_TOOL_JSON: "tool"}.get(channel)
        if field != "tool" and text[:at].strip():
            field = None
        return Opened(at + len(channel), field, text[:at])

    def read_call(self, header: str, body: str) -> Inkling2ToolCall | None:
        try:
            call = _parse_tool_call(header, body)
        except ValueError:
            return None
        return call if call.name in self.names else None


class Inkling2ChatParser:
    """Parse Inkling 2 message channels into content, reasoning and tool calls."""

    name = "inkling2_messages"
    requires_declared_tools = False
    # Even plain replies need this parser once complete. ``tool_stream`` sends them live before that.
    buffer_chat_stream = True
    tool_stream = Inkling2ToolStream
    capabilities = {
        "parser": name,
        "format": "inkling2_message_channels",
        "strict_malformed_blocks_rejected": True,
        "json_compatibility": False,
        "streaming_validation": "live_text_whole_calls",
        "strict_decoding_scope": "inkling2_message_channels_with_special_markers",
        "strict_tool_schema_prefix_anchor": False,
        "tool_call_close_repair": False,
    }

    def parse(self, model_output: Any, *, tools: Any = None) -> Inkling2ChatOutput:
        del tools
        text = str(model_output)
        while text.endswith(END_SAMPLING):
            text = text[: -len(END_SAMPLING)]
        if MESSAGE_MODEL not in text and not any(marker in text for marker in _CHANNELS):
            return Inkling2ChatOutput(content=text, tool_calls=())
        parts: list[str] = []
        calls: list[Inkling2ToolCall] = []
        invalid: list[str] = []
        lead, *messages = text.split(MESSAGE_MODEL)
        if lead.strip():
            parts.append(lead)
        for message in messages:
            body_end = message.find(END_MESSAGE)
            closed = body_end >= 0
            segment = message[:body_end] if closed else message
            trailer = message[body_end + len(END_MESSAGE):] if closed else ""
            header, channel, body = _split_header(segment)
            if channel == CONTENT_THINKING and not header.strip():
                parts.append(f"<think>{body}</think>" if closed else f"<think>{body}")
            elif channel == CONTENT_TEXT and not header.strip():
                parts.append(body)
            elif channel == CONTENT_TOOL_JSON:
                try:
                    if not closed:
                        # Truncated before <|end_message|>: not a completed call,
                        # even when the JSON happens to be complete.
                        raise ValueError("tool message is not closed")
                    calls.append(_parse_tool_call(header, body))
                except ValueError:
                    invalid.append(segment)
                    parts.append(body)
            else:
                invalid.append(segment)
                parts.append(segment)
            if trailer.strip():
                parts.append(trailer)
        return Inkling2ChatOutput(
            content="".join(parts),
            tool_calls=tuple(calls),
            invalid_blocks=tuple(invalid),
        )


__all__ = ["Inkling2ChatOutput", "Inkling2ChatParser", "Inkling2ToolCall", "Inkling2ToolStream"]
