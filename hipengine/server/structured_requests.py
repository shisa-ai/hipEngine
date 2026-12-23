"""Response formats, guided output and tool schemas: validation and results."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from hipengine.server.chat_output import _ParsedChatOutput, _split_reasoning
from hipengine.server.chat_result_policy import (
    StructuredResultPolicy,
    guided_choice_failure,
    guided_json_failure,
    guided_patch_failure,
    guided_regex_failure,
    json_schema_root_object,
    parse_json_text,
    response_format_failure,
    structured_length_failure,
    tool_choice_mode,
    tool_function,
    tool_map_by_name,
    tool_parameters_schema,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.json_schema import _validate_json_schema_subset
from hipengine.server.request_vocabulary import _GUIDED_PATCH_FIELDS, _GUIDED_PATCH_FORMATS
from hipengine.server.schemas import ChatCompletionRequest, ChatMessage, CompletionRequest


def _chat_media_placeholder_parts(message: Any) -> list[dict[str, str]]:
    """The user message's parts in order, media reduced to typed placeholders.

    For an engine whose chat template renders its own media marker from a
    typed part (``vision_chat_media_parts``). Passing a marker inside text
    instead would be escaped by a template that neutralises control tokens in
    user text. The decoded media travels separately, in the same order.
    """

    content = message.get("content") if isinstance(message, Mapping) else getattr(message, "content", None)
    parts: list[dict[str, str]] = []
    # Escape each run as a unit so adjacent fragments cannot form a marker
    # after the template has escaped them separately.
    text: list[str] = []
    for part in content or ():
        kind = str(part.get("type", ""))
        if kind == "text":
            text.append(part["text"])
            continue
        if text:
            parts.append({"type": "text", "text": "".join(text)})
            text.clear()
        if kind in {"image_url", "input_image"}:
            parts.append({"type": "image"})
        elif kind == "video_frames":
            parts.append({"type": "video"})
    if text:
        parts.append({"type": "text", "text": "".join(text)})
    return parts


def _chat_request_with_messages(
    request: ChatCompletionRequest,
    messages: Sequence[ChatMessage | Mapping[str, Any]],
) -> ChatCompletionRequest:
    if hasattr(request, "model_copy"):
        return request.model_copy(update={"messages": list(messages)})
    return request.copy(update={"messages": list(messages)})


def _validate_response_format_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    mode = _response_format_mode(request)
    if mode is None:
        return
    if mode in {"json_object", "json_schema"} and isinstance(request, CompletionRequest) and bool(request.echo):
        raise OpenAIHTTPError(
            400,
            f"response_format {mode} is incompatible with echo=true",
            code="invalid_request",
            param="echo",
        )
    if mode == "json_schema" and _response_format_json_schema(request) is None:
        raise OpenAIHTTPError(
            400,
            "response_format json_schema requires json_schema.schema",
            code="invalid_request",
            param="response_format.json_schema.schema",
        )
    if mode == "json_schema":
        schema = _response_format_json_schema(request)
        if schema is not None:
            schema_error = _validate_json_schema_subset(
                schema,
                path="response_format.json_schema.schema",
            )
            if schema_error is not None:
                param, message = schema_error
                raise OpenAIHTTPError(400, message, code="invalid_request", param=param)


def _validate_guided_json_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    mode = _guided_json_mode(request)
    if mode is None:
        return
    if mode in {"json_object", "json_schema"} and isinstance(request, CompletionRequest) and bool(request.echo):
        raise OpenAIHTTPError(
            400,
            f"guided_json {mode} is incompatible with echo=true",
            code="invalid_request",
            param="echo",
        )
    response_mode = _response_format_mode(request)
    if response_mode not in {None, "text"}:
        raise OpenAIHTTPError(
            400,
            f"guided_json is incompatible with response_format {response_mode}",
            code="invalid_request",
            param="guided_json",
        )
    if getattr(request, "guided_regex", None) is not None:
        raise OpenAIHTTPError(
            400,
            "guided_json is incompatible with guided_regex",
            code="invalid_request",
            param="guided_json",
        )
    if getattr(request, "guided_choice", None) is not None:
        raise OpenAIHTTPError(
            400,
            "guided_json is incompatible with guided_choice",
            code="invalid_request",
            param="guided_json",
        )
    guided_patch_field = _guided_patch_field(
        getattr(request, "guided_patch", None),
        getattr(request, "guided_diff", None),
    )
    if guided_patch_field is not None:
        raise OpenAIHTTPError(
            400,
            f"guided_json is incompatible with {guided_patch_field}",
            code="invalid_request",
            param="guided_json",
        )
    if mode == "json_schema":
        schema = _guided_json_schema(request)
        if schema is None:
            raise OpenAIHTTPError(
                400,
                "guided_json schema must be an object",
                code="invalid_request",
                param="guided_json",
            )
        schema_error = _validate_json_schema_subset(schema, path=_guided_json_schema_param(request.guided_json))
        if schema_error is not None:
            param, message = schema_error
            raise OpenAIHTTPError(400, message, code="invalid_request", param=param)


def _guided_json_mode(request: CompletionRequest | ChatCompletionRequest) -> str | None:
    return _guided_json_mode_from_value(getattr(request, "guided_json", None), validate=True)


def _guided_json_mode_from_value(value: Any, *, validate: bool) -> str | None:
    if value is None or value is False:
        return None
    if value is True:
        return "json_object"
    if _guided_json_schema_from_value(value) is not None:
        return "json_schema"
    if validate:
        raise OpenAIHTTPError(
            400,
            "guided_json must be true, a JSON schema object, or a JSON schema string",
            code="invalid_request",
            param="guided_json",
        )
    return None


def _guided_json_schema(request: CompletionRequest | ChatCompletionRequest) -> Mapping[str, Any] | None:
    return _guided_json_schema_from_value(getattr(request, "guided_json", None))


def _guided_json_schema_from_value(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        wrapped = value.get("schema")
        if isinstance(wrapped, Mapping):
            return wrapped
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return None
        if isinstance(parsed, Mapping):
            wrapped = parsed.get("schema")
            if isinstance(wrapped, Mapping):
                return wrapped
            return parsed
    return None


def _guided_json_schema_param(value: Any) -> str:
    if isinstance(value, Mapping) and isinstance(value.get("schema"), Mapping):
        return "guided_json.schema"
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return "guided_json"
        if isinstance(parsed, Mapping) and isinstance(parsed.get("schema"), Mapping):
            return "guided_json.schema"
    return "guided_json"


def _validate_guided_choice_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    if getattr(request, "guided_choice", None) is None:
        return
    _guided_choice_values(request.guided_choice, validate=True)
    response_mode = _response_format_mode(request)
    if response_mode not in {None, "text"}:
        raise OpenAIHTTPError(
            400,
            f"guided_choice is incompatible with response_format {response_mode}",
            code="invalid_request",
            param="guided_choice",
        )
    guided_patch_field = _guided_patch_field(
        getattr(request, "guided_patch", None),
        getattr(request, "guided_diff", None),
    )
    if guided_patch_field is not None:
        raise OpenAIHTTPError(
            400,
            f"guided_choice is incompatible with {guided_patch_field}",
            code="invalid_request",
            param="guided_choice",
        )


def _validate_guided_regex_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    if getattr(request, "guided_regex", None) is None:
        return
    pattern = _guided_regex_pattern(request.guided_regex, validate=True)
    assert pattern is not None
    try:
        re.compile(pattern)
    except re.error as exc:
        raise OpenAIHTTPError(
            400,
            f"guided_regex is not a valid regular expression: {exc}",
            code="invalid_request",
            param="guided_regex",
        ) from exc
    response_mode = _response_format_mode(request)
    if response_mode not in {None, "text"}:
        raise OpenAIHTTPError(
            400,
            f"guided_regex is incompatible with response_format {response_mode}",
            code="invalid_request",
            param="guided_regex",
        )
    if getattr(request, "guided_choice", None) is not None:
        raise OpenAIHTTPError(
            400,
            "guided_regex is incompatible with guided_choice",
            code="invalid_request",
            param="guided_regex",
        )
    guided_patch_field = _guided_patch_field(
        getattr(request, "guided_patch", None),
        getattr(request, "guided_diff", None),
    )
    if guided_patch_field is not None:
        raise OpenAIHTTPError(
            400,
            f"guided_regex is incompatible with {guided_patch_field}",
            code="invalid_request",
            param="guided_regex",
        )


def _guided_regex_pattern(value: Any, *, validate: bool) -> str | None:
    if not isinstance(value, str):
        if validate:
            raise OpenAIHTTPError(
                400,
                "guided_regex must be a non-empty string",
                code="invalid_request",
                param="guided_regex",
            )
        return None
    pattern = value.strip()
    if not pattern:
        if validate:
            raise OpenAIHTTPError(
                400,
                "guided_regex must be a non-empty string",
                code="invalid_request",
                param="guided_regex",
            )
        return None
    return pattern


def _guided_choice_values(value: Any, *, validate: bool) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        if validate:
            raise OpenAIHTTPError(
                400,
                "guided_choice must be a non-empty array of strings",
                code="invalid_request",
                param="guided_choice",
            )
        return ()
    choices: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            if validate:
                raise OpenAIHTTPError(
                    400,
                    f"guided_choice[{index}] must be a string",
                    code="invalid_request",
                    param=f"guided_choice[{index}]",
                )
            return ()
        choice = item.strip()
        if not choice:
            if validate:
                raise OpenAIHTTPError(
                    400,
                    f"guided_choice[{index}] must be a non-empty string",
                    code="invalid_request",
                    param=f"guided_choice[{index}]",
                )
            return ()
        choices.append(choice)
    if not choices:
        if validate:
            raise OpenAIHTTPError(
                400,
                "guided_choice must contain at least one choice",
                code="invalid_request",
                param="guided_choice",
            )
        return ()
    return tuple(choices)


def _validate_guided_patch_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    active_fields = [
        field
        for field in _GUIDED_PATCH_FIELDS
        if _guided_patch_value_enabled(getattr(request, field, None))
    ]
    if len(active_fields) > 1:
        raise OpenAIHTTPError(
            400,
            "guided_patch and guided_diff cannot both be set",
            code="invalid_request",
            param="guided_patch",
        )
    if not active_fields:
        return
    field = active_fields[0]
    response_mode = _response_format_mode(request)
    if response_mode not in {None, "text"}:
        raise OpenAIHTTPError(
            400,
            f"{field} is incompatible with response_format {response_mode}",
            code="invalid_request",
            param=field,
        )
    value = getattr(request, field)
    if isinstance(value, bool):
        return
    if isinstance(value, str):
        if _normalize_guided_patch_format(value) in _GUIDED_PATCH_FORMATS:
            return
        raise OpenAIHTTPError(
            400,
            f"{field} format {value!r} is not supported",
            code="unsupported_parameter",
            param=field,
        )
    if not isinstance(value, Mapping):
        raise OpenAIHTTPError(
            400,
            f"{field} must be true, a format string, or an object",
            code="invalid_request",
            param=field,
        )
    allowed = {"type", "format", "fenced"}
    extra = sorted(str(key) for key in value.keys() if str(key) not in allowed)
    if extra:
        raise OpenAIHTTPError(
            400,
            f"{field}.{extra[0]} is not supported",
            code="unsupported_parameter",
            param=f"{field}.{extra[0]}",
        )
    requested_format = value.get("type", value.get("format", "unified_diff"))
    if _normalize_guided_patch_format(requested_format) not in _GUIDED_PATCH_FORMATS:
        raise OpenAIHTTPError(
            400,
            f"{field} format {requested_format!r} is not supported",
            code="unsupported_parameter",
            param=f"{field}.type",
        )
    _guided_patch_fenced_policy_from_value(value.get("fenced", "optional"), field=field)


def _guided_patch_fenced_policy_from_value(value: Any, *, field: str) -> str:
    if value is None:
        raise OpenAIHTTPError(
            400,
            f"{field}.fenced must be one of optional, required, or forbidden",
            code="invalid_request",
            param=f"{field}.fenced",
        )
    if isinstance(value, bool):
        return "required" if value else "forbidden"
    text = str(value).strip().lower().replace("-", "_")
    if text in {"", "optional", "allow", "allowed"}:
        return "optional"
    if text in {"required", "require", "only", "fenced"}:
        return "required"
    if text in {"forbidden", "forbid", "disallow", "disallowed", "none", "raw", "unfenced"}:
        return "forbidden"
    raise OpenAIHTTPError(
        400,
        f"{field}.fenced must be one of optional, required, or forbidden",
        code="invalid_request",
        param=f"{field}.fenced",
    )


def _normalize_guided_patch_format(value: Any) -> str:
    text = str(value or "unified_diff").strip().lower().replace("-", "_")
    if text in {"diff", "patch"}:
        return "unified_diff"
    return text


def _guided_patch_value_enabled(value: Any) -> bool:
    return value is not None and value is not False


def _guided_patch_field(guided_patch: Any | None, guided_diff: Any | None) -> str | None:
    if _guided_patch_value_enabled(guided_patch):
        return "guided_patch"
    if _guided_patch_value_enabled(guided_diff):
        return "guided_diff"
    return None


def _guided_patch_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return _guided_patch_field(
        getattr(request, "guided_patch", None),
        getattr(request, "guided_diff", None),
    ) is not None


def _guided_json_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return _guided_json_mode_from_value(getattr(request, "guided_json", None), validate=False) in {
        "json_object",
        "json_schema",
    }


def _guided_regex_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return getattr(request, "guided_regex", None) is not None


def _guided_choice_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return getattr(request, "guided_choice", None) is not None


def _guided_patch_fenced_policy(request: CompletionRequest | ChatCompletionRequest) -> str:
    field = _guided_patch_field(
        getattr(request, "guided_patch", None),
        getattr(request, "guided_diff", None),
    )
    if field is None:
        return "optional"
    value = getattr(request, field)
    if isinstance(value, Mapping):
        return _guided_patch_fenced_policy_from_value(value.get("fenced", "optional"), field=field)
    return "optional"


def _validate_tool_schema_requests(request: CompletionRequest | ChatCompletionRequest) -> None:
    if not isinstance(request, ChatCompletionRequest):
        return
    _validate_tool_choice_request(request)
    if not request.tools:
        return
    if not _strict_tool_validation_enabled(request):
        return
    for index, tool in enumerate(request.tools):
        schema = tool_parameters_schema(tool)
        if schema is None:
            continue
        schema_error = _validate_json_schema_subset(
            schema,
            path=f"tools[{index}].function.parameters",
        )
        if schema_error is None:
            continue
        param, message = schema_error
        raise OpenAIHTTPError(400, message, code="invalid_request", param=param)


def _validate_tool_choice_request(request: ChatCompletionRequest) -> None:
    raw_choice = request.tool_choice
    if raw_choice is None:
        return
    if isinstance(raw_choice, Mapping):
        choice_type = str(raw_choice.get("type", "")).strip().lower()
        if choice_type != "function":
            raise OpenAIHTTPError(
                400,
                "tool_choice object must have type='function'",
                code="invalid_request",
                param="tool_choice.type",
            )
        function = raw_choice.get("function")
        if not isinstance(function, Mapping):
            raise OpenAIHTTPError(
                400,
                "tool_choice.function must be an object",
                code="invalid_request",
                param="tool_choice.function",
            )
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise OpenAIHTTPError(
                400,
                "tool_choice.function.name must be a non-empty string",
                code="invalid_request",
                param="tool_choice.function.name",
            )
        mode = "function"
        requested_name = name.strip()
    else:
        mode, requested_name = tool_choice_mode(raw_choice)

    if mode in {"required", "function"} and not request.tools:
        raise OpenAIHTTPError(
            400,
            "tool_choice requires at least one tool",
            code="invalid_request",
            param="tool_choice",
        )
    if mode == "function" and requested_name not in tool_map_by_name(request.tools or ()):
        raise OpenAIHTTPError(
            400,
            f"tool_choice function {requested_name!r} is not declared in tools",
            code="invalid_request",
            param="tool_choice.function.name",
        )


def _response_format_mode(request: CompletionRequest | ChatCompletionRequest) -> str | None:
    value = getattr(request, "response_format", None)
    if value is None:
        return None
    if isinstance(value, str):
        response_type = value.strip().lower()
    elif isinstance(value, Mapping):
        response_type = str(value.get("type", "")).strip().lower()
    else:
        raise OpenAIHTTPError(
            400,
            "response_format must be an object with type",
            code="invalid_request",
            param="response_format",
        )
    if response_type in {"", "text"}:
        return "text"
    if response_type == "json_object":
        return "json_object"
    if response_type == "json_schema":
        return "json_schema"
    raise OpenAIHTTPError(
        400,
        f"response_format type {response_type!r} is not supported",
        code="unsupported_parameter",
        param="response_format",
    )


def _response_format_json_object(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return _response_format_mode(request) == "json_object"


def _response_format_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return _response_format_mode(request) in {"json_object", "json_schema"}


def _structured_result_validation(request: CompletionRequest | ChatCompletionRequest) -> bool:
    return (
        _response_format_result_validation(request)
        or _guided_json_result_validation(request)
        or _guided_regex_result_validation(request)
        or _guided_choice_result_validation(request)
        or _guided_patch_result_validation(request)
    )


def _response_format_json_schema(
    request: CompletionRequest | ChatCompletionRequest,
) -> Mapping[str, Any] | None:
    return _response_format_json_schema_from_value(getattr(request, "response_format", None))


def _response_format_json_schema_from_value(value: Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    if str(value.get("type", "")).strip().lower() != "json_schema":
        return None
    json_schema = value.get("json_schema")
    if not isinstance(json_schema, Mapping):
        return None
    schema = json_schema.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _structured_output_failure_reason(
    request: CompletionRequest | ChatCompletionRequest,
    text: str,
    finish_reason: str,
) -> str | None:
    if str(finish_reason).strip().lower()=="tool_calls":
        return None
    response_mode = _response_format_mode(request)
    if response_mode in {"json_object", "json_schema"}:
        if str(finish_reason).strip().lower() != "length":
            parsed, value = parse_json_text(text)
            if not parsed:
                return "schema_violation"
            schema = (
                _response_format_json_schema(request)
                if response_mode == "json_schema"
                else None
            )
            failure = response_format_failure(
                StructuredResultPolicy(
                    response_format_mode=response_mode,
                    response_format_schema=schema,
                ),
                value,
            )
            if failure is not None:
                return failure
    guided_mode = _guided_json_mode_from_value(
        getattr(request, "guided_json", None), validate=False
    )
    if guided_mode in {"json_object", "json_schema"}:
        if str(finish_reason).strip().lower() != "length":
            parsed, value = parse_json_text(text)
            if not parsed:
                return "schema_violation"
            schema = (
                _guided_json_schema(request)
                if guided_mode == "json_schema"
                else None
            )
            failure = guided_json_failure(
                StructuredResultPolicy(
                    guided_json_mode=guided_mode,
                    guided_json_schema=schema,
                ),
                value,
            )
            if failure is not None:
                return failure
    if _guided_regex_result_validation(request):
        if str(finish_reason).strip().lower() != "length":
            failure = guided_regex_failure(
                StructuredResultPolicy(
                    guided_regex=_guided_regex_pattern(
                        getattr(request, "guided_regex", None), validate=False
                    )
                ),
                text,
            )
            if failure is not None:
                return failure
    if _guided_choice_result_validation(request):
        if str(finish_reason).strip().lower() != "length":
            failure = guided_choice_failure(
                StructuredResultPolicy(
                    guided_choice=_guided_choice_values(
                        getattr(request, "guided_choice", ()), validate=False
                    )
                ),
                text,
            )
            if failure is not None:
                return failure
    if _guided_patch_result_validation(request):
        if str(finish_reason).strip().lower() != "length":
            return guided_patch_failure(
                StructuredResultPolicy(
                    guided_patch_fenced_policy=_guided_patch_fenced_policy(request)
                ),
                text,
            )
    return None


def _structured_length_failure_reason(
    request: CompletionRequest | ChatCompletionRequest,
    text: str,
    finish_reason: str,
) -> str | None:
    if str(finish_reason).strip().lower() != "length":
        return None
    if not _structured_json_object_prefix_validation(request, text):
        return None
    return structured_length_failure(text)


def _structured_json_object_prefix_validation(
    request: CompletionRequest | ChatCompletionRequest,
    text: str,
) -> bool:
    del text  # The constraint state decides whether the observed root prefix is valid.
    response_mode = _response_format_mode(request)
    guided_mode = _guided_json_mode_from_value(getattr(request, "guided_json", None), validate=False)
    if response_mode == "json_object" or guided_mode == "json_object":
        return True
    if response_mode == "json_schema":
        return json_schema_root_object(_response_format_json_schema(request))
    if guided_mode == "json_schema":
        return json_schema_root_object(_guided_json_schema(request))
    return False


def _chat_response_format_text(message: Mapping[str, Any]) -> str:
    content = message.get("content", "")
    return content if isinstance(content, str) else ""


def _chat_response_format_text_from_parsed(parsed: _ParsedChatOutput) -> str:
    if parsed.tool_calls:
        return ""
    return _split_reasoning(
        parsed.text,
        initially_open=parsed.reasoning_initially_open,
    ).content


def _strict_tool_validation_enabled(request: ChatCompletionRequest) -> bool:
    if not request.tools:
        return False
    mode, _name = tool_choice_mode(request.tool_choice)
    if mode in {"none", "required", "function"}:
        return True
    if request.parallel_tool_calls is not None:
        return True
    return any(tool_function(tool).get("strict") is True for tool in request.tools)
