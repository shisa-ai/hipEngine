"""NemoChonk Mistral v15 chat reasoning and tool-call parsing."""

from __future__ import annotations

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


class MistralV15ToolParser:
    """Parse ``[THINK]`` reasoning and ``[TOOL_CALLS]name[ARGS]{json}`` calls."""

    name = "mistral_v15_tool_calls"
    requires_declared_tools = False
    buffer_chat_stream = True
    capabilities = {
        "parser": name,
        "format": "mistral_v15_tool_calls",
        "strict_malformed_blocks_rejected": True,
        "json_compatibility": False,
        "streaming_validation": "buffer_then_emit",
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
]
