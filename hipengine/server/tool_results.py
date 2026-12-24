"""Tool calls parsed from generated text and checked against the request."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from hipengine.server.chat_output import (
    _ParsedChatOutput,
    _ParsedToolCall,
    _parse_chat_tool_calls,
    _split_reasoning,
    _strip_chat_terminal_markers,
    _tool_arguments_json,
)
from hipengine.server.chat_result_policy import (
    ToolResultPolicy,
    ToolValidationResult,
    tool_choice_mode,
    tool_function,
    validate_tool_result,
)
from hipengine.server.config import _LOGGER, _model_chat_protocol_target
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.request_vocabulary import _INVALID_TOOL_CALL_ERROR_MODES
from hipengine.server.schemas import ChatCompletionRequest
from hipengine.server.structured_requests import _strict_tool_validation_enabled


def _parse_chat_tool_calls_for_engine(
    engine: Any | None,
    text: str,
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    reasoning_initially_open: bool = False,
    allow_bare_json_tools: bool = True,
) -> _ParsedChatOutput:
    target = _model_chat_protocol_target(engine)
    parser = getattr(target, "chat_tool_parser", None)
    parse = getattr(parser, "parse", None)
    if not callable(parse):
        # A bare JSON object is an answer unless the request declared tools and
        # did not ask for structured output.
        return _parse_chat_tool_calls(
            text, tools=tools, allow_bare_json=allow_bare_json_tools and bool(tools)
        )
    parser_name = str(getattr(parser, "name", type(parser).__name__))
    if not tools and getattr(parser,"requires_declared_tools",False):
        return _ParsedChatOutput(text=str(text),tool_calls=(),tool_parser_name=parser_name)
    try:
        contextual = getattr(parser,"parse_with_initial_reasoning",None)
        result = (contextual(str(text),tools=tools,initially_open=reasoning_initially_open)
                  if callable(contextual) else parse(str(text),tools=tools))
        content = getattr(result, "content")
        raw_calls = getattr(result, "tool_calls")
        invalid_blocks = getattr(result, "invalid_blocks", ())
        if (tools and allow_bare_json_tools and not raw_calls and not invalid_blocks and
            getattr(parser,"capabilities",{}).get("json_compatibility")):
            legacy = _parse_chat_tool_calls(content)
            names = {tool_function(tool).get("name") for tool in tools}
            if legacy.tool_calls and all(call.name in names for call in legacy.tool_calls):
                return legacy
        if not isinstance(content, str):
            raise TypeError("model tool parser content must be a string")
        calls: list[_ParsedToolCall] = []
        for raw_call in raw_calls:
            name = getattr(raw_call, "name")
            arguments = getattr(raw_call, "arguments")
            raw_text = getattr(raw_call, "raw_text", "")
            if not isinstance(name, str) or not name:
                raise TypeError("model tool parser call name must be a non-empty string")
            calls.append(
                _ParsedToolCall(
                    id=f"call_{uuid.uuid4().hex[:24]}",
                    name=name,
                    arguments=(
                        arguments
                        if isinstance(arguments, str)
                        else _tool_arguments_json(arguments)
                    ),
                    raw_text=str(raw_text),
                )
            )
        return _ParsedChatOutput(
            text=content,
            tool_calls=tuple(calls),
            tool_parser_name=parser_name,
            invalid_tool_call_blocks=tuple(str(block) for block in invalid_blocks),
        )
    except Exception:
        _LOGGER.exception("model-owned chat tool parser failed")
        return _ParsedChatOutput(
            text=str(text),
            tool_calls=(),
            tool_parser_name=parser_name,
            invalid_tool_call_blocks=(str(text),),
        )


def _chat_message_from_parsed(parsed: _ParsedChatOutput) -> tuple[dict[str, Any], str]:
    split = _split_reasoning(
        parsed.text,
        initially_open=parsed.reasoning_initially_open,
    )
    message: dict[str, Any] = {"role": "assistant", "content": _strip_chat_terminal_markers(split.content)}
    if split.reasoning_content:
        message["reasoning_content"] = split.reasoning_content
    if parsed.tool_calls:
        message["tool_calls"] = [_openai_tool_call(call) for call in parsed.tool_calls]
        return message, "tool_calls"
    return message, "stop"


def _validate_chat_tool_result(
    request: ChatCompletionRequest,
    parsed: _ParsedChatOutput,
    raw_text: str,
) -> ToolValidationResult:
    if not request.tools:
        return ToolValidationResult(parsed)
    mode, required_name = tool_choice_mode(request.tool_choice)
    policy = ToolResultPolicy(
        tools=tuple(request.tools),
        choice_mode=mode,
        choice_name=required_name,
        parallel_tool_calls=request.parallel_tool_calls,
        strict=_strict_tool_validation_enabled(request),
    )
    return validate_tool_result(policy, parsed, raw_text)


def _invalid_tool_call_error_mode(request: ChatCompletionRequest) -> str:
    raw_mode = request.invalid_tool_call_error_mode
    if raw_mode is None:
        return "finish_details"
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        raise OpenAIHTTPError(
            400,
            "invalid_tool_call_error_mode must be a non-empty string",
            code="invalid_request",
            param="invalid_tool_call_error_mode",
        )
    mode = raw_mode.strip().lower()
    aliases = {
        "normal": "finish_details",
        "response": "finish_details",
        "http_error": "hard_error",
        "sse_error": "hard_error",
    }
    mode = aliases.get(mode, mode)
    if mode not in _INVALID_TOOL_CALL_ERROR_MODES:
        raise OpenAIHTTPError(
            400,
            "invalid_tool_call_error_mode must be one of: "
            + ", ".join(_INVALID_TOOL_CALL_ERROR_MODES),
            code="invalid_request",
            param="invalid_tool_call_error_mode",
        )
    return mode


def _invalid_tool_call_hard_error(
    request: ChatCompletionRequest,
    tool_validation: ToolValidationResult,
    *,
    finish_details: Mapping[str, Any],
) -> OpenAIHTTPError | None:
    if not tool_validation.failed or tool_validation.failure_reason != "invalid_tool_call":
        return None
    if _invalid_tool_call_error_mode(request) != "hard_error":
        return None
    return OpenAIHTTPError(
        400,
        "generated tool call failed validation",
        code="invalid_tool_call",
        param="tool_calls",
        finish_details=finish_details,
    )


def _raise_invalid_tool_call_hard_error_if_requested(
    request: ChatCompletionRequest,
    tool_validation: ToolValidationResult,
    *,
    finish_details: Mapping[str, Any],
) -> None:
    error = _invalid_tool_call_hard_error(
        request,
        tool_validation,
        finish_details=finish_details,
    )
    if error is not None:
        raise error


def _openai_tool_call(call: _ParsedToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        },
    }
