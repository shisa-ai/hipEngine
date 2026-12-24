"""NemoChonk Mistral v15 chat reasoning and tool-call parsing."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class MistralV15ToolCall:
    name: str
    arguments: str
    raw_text: str


@dataclass(frozen=True)
class MistralV15ToolOutput:
    content: str
    tool_calls: tuple[MistralV15ToolCall, ...]
    invalid_blocks: tuple[str, ...] = ()


class MistralV15ToolStream:
    """Answer text and ``[TOOL_CALLS]name[ARGS]{json}`` calls while the model writes them.

    Yields ``(field, tool_index, name, text)``. Thinking has been split off
    before. At anything it does not expect it says no more, and ``buffered`` leaves
    the rest to ``MistralV15ToolParser.parse`` over the finished output.
    """

    _CALL, _ARGS, _EOS = "[TOOL_CALLS]", "[ARGS]", "</s>"

    def __init__(self, names: Iterable[str]) -> None:
        self.names = frozenset(names)
        self.pending = ""
        self.state = "text"
        self.index = -1
        self.content = ""
        self._space = ""
        self._gave_up = False
        self._depth = 0
        self._quoted = self._escaped = False

    @property
    def buffered(self) -> bool:
        return self._gave_up or self.state == "name"

    def feed(self, text: str) -> Iterator[tuple[str, int, str, str]]:
        self.pending += text
        while self.pending and not self._gave_up:
            if self.state == "text":
                start = self.pending.find(self._CALL)
                if start < 0:
                    yield from self._say(self.pending[: self._settled(self.pending)])
                    return
                yield from self._say(self.pending[: self._settled(self.pending[:start])])
                # Space before a call stays pending: it counts only if text follows the call.
                space = self.pending[: self.pending.find(self._CALL)]
                self.pending = self.pending[len(space) + len(self._CALL) :]
                self._space, self.state = space, "name"
            elif self.state == "name":
                header, marker, rest = self.pending.partition(self._ARGS)
                if not marker:
                    self._gave_up = self._CALL in header
                    return
                rest = rest.lstrip()
                name = header.partition("[CALL_ID]")[0].strip()
                if name not in self.names or (rest and rest[0] != "{"):
                    self._gave_up = True
                    return
                if not rest:
                    return
                self.index += 1
                self.pending, self.state = rest, "arguments"
                yield "tool", self.index, name, ""
            else:
                end = self._object_end()
                fragment = self.pending if end is None else self.pending[:end]
                self.pending = self.pending[len(fragment) :]
                if end is not None:
                    self.pending, self.state = self._space + self.pending, "text"
                yield "tool", self.index, "", fragment

    def finish(self) -> Iterator[tuple[str, int, str, str]]:
        """Send held-back text, without the space and end marker the parser strips."""

        text = self.pending
        while text != (shorter := text.rstrip().removesuffix(self._EOS)):
            text = shorter
        self.pending = ""
        yield from self._say(text)

    def _say(self, text: str) -> Iterator[tuple[str, int, str, str]]:
        self.pending = self.pending[len(text) :]
        if not self.content:
            text = text.lstrip()
        if text:
            self.content += text
            yield "content", -1, "", text

    def _settled(self, text: str) -> int:
        """Length of the part of ``text`` that no later output can take back."""

        end = len(text)
        while True:
            for marker in (self._CALL, self._EOS):
                held = max(
                    (n for n in range(1, min(len(marker), end) + 1) if marker.startswith(text[end - n : end])),
                    default=0,
                )
                end -= held
            shorter = len(text[:end].rstrip())
            if shorter == end:
                return end
            end = shorter

    def _object_end(self) -> int | None:
        for position, character in enumerate(self.pending):
            if self._escaped:
                self._escaped = False
            elif self._quoted:
                self._escaped = character == "\\"
                self._quoted = character != '"'
            elif character == '"':
                self._quoted = True
            elif character in "{[":
                self._depth += 1
            elif character in "}]":
                self._depth -= 1
                if not self._depth:
                    return position + 1
        return None


class MistralV15ToolParser:
    """Parse ``[THINK]`` reasoning and ``[TOOL_CALLS]name[ARGS]{json}`` calls."""

    name = "mistral_v15_tool_calls"
    requires_declared_tools = False
    # Even plain replies need this parser once complete. ``tool_stream`` sends them live before that.
    buffer_chat_stream = True
    reasoning_tags = ("[THINK]", "[/THINK]")
    tool_stream = MistralV15ToolStream
    capabilities = {
        "parser": name,
        "format": "mistral_v15_tool_calls",
        "strict_malformed_blocks_rejected": True,
        "json_compatibility": False,
        "streaming_validation": "live_json_argument_fragments",
        "strict_decoding_scope": "mistral_v15_tool_calls_with_special_markers",
        "required_tool_start_forcing_scope": "grammar_mask",
        "specific_tool_name_prefix_forcing_scope": "grammar_mask",
        "strict_tool_schema_prefix_anchor": False,
        "tool_call_close_repair": False,
    }

    @staticmethod
    def _strip_terminal_eos(text: str) -> str:
        while text.endswith("</s>"):
            text = text[: -len("</s>")]
        return text

    @staticmethod
    def _parse_call_block(block: str) -> MistralV15ToolCall:
        marker = "[TOOL_CALLS]"
        if not block.startswith(marker):
            raise ValueError("tool call block does not start with [TOOL_CALLS]")
        header_and_args = block[len(marker) :]
        args_marker = "[ARGS]"
        if args_marker not in header_and_args:
            raise ValueError("tool call block is missing [ARGS]")
        header, args_text = header_and_args.split(args_marker, 1)
        if "[CALL_ID]" in header:
            header, _separator, _call_id = header.partition("[CALL_ID]")
        name = header.strip()
        if not name:
            raise ValueError("tool call name is empty")
        args_source = args_text.lstrip()
        if not args_source:
            raise ValueError("tool call arguments are empty")
        try:
            arguments, end = json.JSONDecoder().raw_decode(args_source)
        except json.JSONDecodeError as exc:
            raise ValueError("tool call arguments are not valid JSON") from exc
        if args_source[end:].strip():
            raise ValueError("tool call block has trailing content after arguments")
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must be a JSON object")
        return MistralV15ToolCall(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False, allow_nan=False),
            raw_text=block.strip(),
        )

    @classmethod
    def _parse_tool_segment(
        cls, segment: str
    ) -> tuple[str, list[MistralV15ToolCall], list[str]]:
        marker = "[TOOL_CALLS]"
        if marker not in segment:
            return segment, [], []
        parts: list[str] = []
        calls: list[MistralV15ToolCall] = []
        invalid: list[str] = []
        cursor = 0
        while cursor < len(segment):
            start = segment.find(marker, cursor)
            if start < 0:
                parts.append(segment[cursor:])
                break
            if start > cursor:
                parts.append(segment[cursor:start])
            next_start = segment.find(marker, start + len(marker))
            block_end = len(segment) if next_start < 0 else next_start
            raw_block = segment[start:block_end]
            try:
                call = cls._parse_call_block(raw_block)
            except ValueError:
                invalid.append(raw_block.strip())
                parts.append(raw_block)
            else:
                calls.append(call)
            cursor = block_end
        return "".join(parts), calls, invalid

    def parse(self, model_output, *, tools=None):
        del tools
        text = self._strip_terminal_eos(str(model_output))
        if "[THINK]" not in text and "[/THINK]" not in text:
            content, calls, invalid = self._parse_tool_segment(text)
            return MistralV15ToolOutput(
                content=content.strip(),
                tool_calls=tuple(calls),
                invalid_blocks=tuple(invalid),
            )

        output_parts: list[str] = []
        all_calls: list[MistralV15ToolCall] = []
        all_invalid: list[str] = []
        in_thinking = False
        cursor = 0
        while cursor < len(text):
            open_at = text.find("[THINK]", cursor)
            close_at = text.find("[/THINK]", cursor)
            if open_at < 0 and close_at < 0:
                segment = text[cursor:]
                if in_thinking:
                    output_parts.append(segment)
                else:
                    content, calls, invalid = self._parse_tool_segment(segment)
                    output_parts.append(content)
                    all_calls.extend(calls)
                    all_invalid.extend(invalid)
                break
            if open_at >= 0 and (close_at < 0 or open_at < close_at):
                segment = text[cursor:open_at]
                if in_thinking:
                    output_parts.append(segment)
                else:
                    content, calls, invalid = self._parse_tool_segment(segment)
                    output_parts.append(content)
                    all_calls.extend(calls)
                    all_invalid.extend(invalid)
                output_parts.append("<think>")
                in_thinking = True
                cursor = open_at + len("[THINK]")
            else:
                segment = text[cursor:close_at]
                if in_thinking:
                    output_parts.append(segment)
                else:
                    content, calls, invalid = self._parse_tool_segment(segment)
                    output_parts.append(content)
                    all_calls.extend(calls)
                    all_invalid.extend(invalid)
                output_parts.append("</think>")
                in_thinking = False
                cursor = close_at + len("[/THINK]")
        return MistralV15ToolOutput(
            content="".join(output_parts).strip(),
            tool_calls=tuple(all_calls),
            invalid_blocks=tuple(all_invalid),
        )


__all__ = [
    "MistralV15ToolCall",
    "MistralV15ToolOutput",
    "MistralV15ToolParser",
    "MistralV15ToolStream",
]
