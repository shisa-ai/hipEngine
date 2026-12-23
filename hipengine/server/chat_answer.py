"""What one finished chat output means: its message, calls and finish reason.

Buffered and streamed chat both ask here, so an answer finishes the same way
whichever way it is delivered.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from hipengine.generation import GenerationOutput
from hipengine.server.chat_output import _ParsedChatOutput
from hipengine.server.chat_result_policy import ToolValidationResult
from hipengine.server.continuations import (
    _mark_structured_length_failure,
    _mark_structured_length_phase,
    _session_cache_action,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.finish import (
    _apply_stop,
    _chat_finish_details_payload,
    _finish_reason_for_output,
    _strict_tool_failure_finish_reason,
)
from hipengine.server.schemas import ChatCompletionRequest
from hipengine.server.structured_requests import (
    _chat_response_format_text,
    _structured_length_failure_reason,
    _structured_output_failure_reason,
    _structured_result_validation,
)
from hipengine.server.tool_results import (
    _chat_message_from_parsed,
    _invalid_tool_call_hard_error,
    _parse_chat_tool_calls_for_engine,
    _validate_chat_tool_result,
)


@dataclass(frozen=True)
class ChatAnswer:
    """One choice, ready to be written as a message or as events."""

    text: str
    raw_parsed: _ParsedChatOutput
    parsed: _ParsedChatOutput
    message: dict[str, Any]
    validation: ToolValidationResult
    finish_reason: str
    finish_details: dict[str, Any]
    structured_failure: str | None
    length_failure: str | None
    reasoning_initially_open: bool
    # The request asked for an HTTP error instead of a failed tool call.
    hard_error: OpenAIHTTPError | None

    @property
    def is_as_generated(self) -> bool:
        """Validation left the output alone, so its original chunks may be sent."""

        return (
            not self.validation.failed
            and self.structured_failure is None
            and self.length_failure is None
        )


def interpret_chat_output(
    request: ChatCompletionRequest,
    engine: Any | None,
    output: str,
    detail: GenerationOutput | None,
    *,
    reasoning_initially_open: bool,
    # A stream that already cut the output at a stop string knows that it did.
    stopped: bool | None = None,
) -> ChatAnswer:
    """Parse, validate and classify one finished output."""

    text, finish_reason, matched_stop = _apply_stop(output, request.stop)
    server_stop = text != output if stopped is None else stopped
    raw_parsed = _parse_chat_tool_calls_for_engine(
        engine,
        text,
        tools=request.tools,
        reasoning_initially_open=reasoning_initially_open,
        allow_bare_json_tools=not _structured_result_validation(request),
    )
    validation = _validate_chat_tool_result(request, raw_parsed, text)
    parsed = replace(validation.parsed, reasoning_initially_open=reasoning_initially_open)
    message, _ = _chat_message_from_parsed(parsed)
    if validation.failed:
        finish_reason = _strict_tool_failure_finish_reason(
            detail, finish_reason, server_stop=server_stop,
        )
    else:
        finish_reason = _finish_reason_for_output(
            detail, finish_reason, server_stop=server_stop, tool_calls=bool(parsed.tool_calls),
        )
    structured_failure = _structured_output_failure_reason(
        request, _chat_response_format_text(message), finish_reason,
    )
    if structured_failure is not None:
        finish_reason = "stop"
        parsed = _ParsedChatOutput(
            text="", tool_calls=(), reasoning_initially_open=reasoning_initially_open,
        )
        message = {"role": "assistant", "content": ""}
    length_failure = _structured_length_failure_reason(
        request, _chat_response_format_text(message), finish_reason,
    )
    reason = (
        (validation.failure_reason if validation.failed else None)
        or structured_failure
        or length_failure
        or ("tool_calls" if parsed.tool_calls else None)
        or ("stop" if server_stop else None)
    )
    finish_details = _chat_finish_details_payload(
        detail,
        finish_reason,
        text,
        reason_override=reason,
        cache_action=_session_cache_action(request),
        parsed=parsed,
        token_counter=getattr(engine, "count_tokens", None),
        matched_stop=matched_stop,
    )
    _mark_structured_length_failure(request, length_failure, finish_details)
    _mark_structured_length_phase(request, finish_details)
    return ChatAnswer(
        text=text,
        raw_parsed=raw_parsed,
        parsed=parsed,
        message=message,
        validation=validation,
        finish_reason=finish_reason,
        finish_details=finish_details,
        structured_failure=structured_failure,
        length_failure=length_failure,
        reasoning_initially_open=reasoning_initially_open,
        hard_error=_invalid_tool_call_hard_error(
            request, validation, finish_details=finish_details,
        ),
    )


def tool_validation_error(
    code: str | None, *, finish_details: Mapping[str, Any] | None = None,
) -> OpenAIHTTPError:
    """The model's tool call broke its contract after some of it was streamed."""

    return OpenAIHTTPError(
        400,
        "generated tool call failed validation",
        code=code or "invalid_tool_call",
        param="tool_calls",
        finish_details=finish_details,
    )
