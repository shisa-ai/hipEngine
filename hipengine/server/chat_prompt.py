"""Chat prompt rendering, including tool and structured-output instructions."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from hipengine.chat.errors import ChatRequestError
from hipengine.chat.segments import render_chat_prompt_segments
from hipengine.generation import PreparedPromptInput, PromptInput
from hipengine.server.chat_validation import (
    ChatValidationError,
    chat_message_role,
    chat_message_tool_calls,
    validate_chat_message_tool_fields,
    validate_chat_message_tool_transcript_entry,
)
from hipengine.server.config import (
    _THINKING_CLOSE_MARKER,
    _model_chat_protocol_target,
    _thinking_close_marker,
)
from hipengine.server.error_payloads import _chat_validation_http_error
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.multimodal import (
    CHAT_IMAGE_MAX_PIXELS,
    MAX_VISION_MAX_BYTES,
    reads_chat_images,
    request_has_media,
    split_chat_images,
    without_image_placeholders,
)
from hipengine.server.prompt_tokens import _prepare_prompt_input
from hipengine.server.schemas import ChatCompletionRequest, ChatMessage
from hipengine.server.structured_requests import (
    _chat_request_with_messages,
    _guided_choice_values,
    _guided_json_mode_from_value,
    _guided_json_schema_from_value,
    _guided_patch_field,
    _guided_regex_pattern,
    _response_format_json_schema_from_value,
)
from hipengine.server.thinking import (
    _ThinkingControl,
    _effort_disables_thinking,
    _reasoning_control_spec_for_target,
    _thinking_control_from_request,
    _thinking_generation_budget_for_prompt,
)


def _with_control_system_prompt(messages: list[Any], text: str) -> list[Any]:
    """Add server control instructions to the leading system message.

    Appends to an existing first system/developer message instead of adding a
    second one: chat templates treat the first system message as the
    instructions, and some reject or re-order a later one.
    """

    if messages:
        first = messages[0]
        role = first.get("role") if isinstance(first, Mapping) else getattr(first, "role", None)
        if role in ("system", "developer"):
            content = first.get("content") if isinstance(first, Mapping) else getattr(first, "content", None)
            if isinstance(content, list):
                merged: Any = [*content, {"type": "text", "text": "\n\n" + text}]
            else:
                merged = f"{content}\n\n{text}" if content else text
            if isinstance(first, Mapping):
                replacement: Any = {**first, "content": merged}
            elif hasattr(first, "model_copy"):
                replacement = first.model_copy(update={"content": merged})
            else:
                replacement = {"role": role, "content": merged}
            return [replacement, *messages[1:]]
    return [{"role": "system", "content": text}, *messages]


def _render_chat_prompt_with_model_protocol(
    request: ChatCompletionRequest,
    *,
    thinking: _ThinkingControl,
    engine: Any | None,
    validate_tool_transcript: bool,
    has_images: bool = False,
) -> str:
    target = _model_chat_protocol_target(engine,initialize=True)
    renderer = getattr(target, "render_chat_prompt", None)
    if not callable(renderer):
        def render_generic(messages_arg, tools_arg):
            return render_chat_prompt(
                messages_arg,
                tools=tools_arg,
                tool_choice=request.tool_choice,
                thinking=thinking,
                response_format=request.response_format,
                guided_json=request.guided_json,
                guided_regex=request.guided_regex,
                guided_choice=request.guided_choice,
                guided_patch=request.guided_patch,
                guided_diff=request.guided_diff,
                validate_tool_transcript=validate_tool_transcript,
            )

        rendered = render_generic(request.messages, request.tools)
        tokenizer = getattr(target, "tokenizer", None)
        if tokenizer is not None:
            rendered = render_chat_prompt_segments(
                render_generic,
                request.messages,
                request.tools,
                tokenizer,
                rendered=rendered,
            )
        return rendered if isinstance(rendered, str) else str(rendered)

    if validate_tool_transcript:
        # Keep the generic API's role/tool-transcript validation in front of a
        # model-owned renderer. The discarded rendering has no side effects.
        render_chat_prompt(
            without_image_placeholders(request.messages) if has_images else request.messages,
            tools=request.tools,
            tool_choice=request.tool_choice,
            thinking=thinking,
            response_format=request.response_format,
            guided_json=request.guided_json,
            guided_regex=request.guided_regex,
            guided_choice=request.guided_choice,
            guided_patch=request.guided_patch,
            guided_diff=request.guided_diff,
            validate_tool_transcript=True,
        )
    tools = request.tools if _tool_choice_name(request.tool_choice) != "none" else None
    messages = list(request.messages)
    controls = [value for value in (
        _render_response_format_prompt(request.response_format),
        _render_guided_json_prompt(request.guided_json),
        _render_guided_regex_prompt(request.guided_regex),
        _render_guided_choice_prompt(request.guided_choice),
        _render_guided_patch_prompt(request.guided_patch,request.guided_diff),
    ) if value]
    if (
        tools
        and _tool_choice_name(request.tool_choice) not in (None, "auto", "none")
        and getattr(target, "model_owned_tool_grammar", False)
        and not getattr(target, "supports_grammar", False)
    ):
        # No decode-time tool grammar or forced prefix enforces this choice, so
        # the prompt states it; the parsed result is still validated.
        controls.append(_tool_choice_directive(request.tool_choice))
    if controls:
        # Every model gets the structured-output instructions as prompt text;
        # grammar support only adds constrained decoding on top.
        messages = _with_control_system_prompt(messages, "\n\n".join(controls))
    renderer_kwargs = {}
    effort_param = None
    if thinking.enabled is not None:
        enable_thinking = thinking.enabled
    elif thinking.effort is not None:
        enable_thinking = True
    else:
        enable_thinking = None
    if getattr(target, "chat_template_reasoning_strength", False):
        # The template sizes reasoning; it has no on/off default to fall back
        # on, so pass the request's tri-state (None: not specified).
        enable_thinking = thinking.enabled
        strength = thinking.effort
        if strength is None:
            strength = (request.chat_template_kwargs or {}).get("reasoning_strength")
            effort_param = "chat_template_kwargs.reasoning_strength"
            if strength is not None and not isinstance(strength, str):
                raise OpenAIHTTPError(400, "reasoning_strength must be a string", param="chat_template_kwargs.reasoning_strength")
        renderer_kwargs["reasoning_strength"] = strength
    if getattr(target,"chat_template_reasoning_effort",False) and thinking.effort is not None:
        renderer_kwargs["reasoning_effort"] = thinking.effort
    try:
        def render_model(messages_arg, tools_arg):
            return renderer(
                messages_arg,
                tools=tools_arg,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                **renderer_kwargs,
            )

        rendered = render_model(messages, tools)
        tokenizer = getattr(target, "tokenizer", None)
        if tokenizer is not None:
            rendered = render_chat_prompt_segments(
                render_model,
                messages,
                tools,
                tokenizer,
                rendered=rendered,
            )
        return rendered if isinstance(rendered, str) else str(rendered)
    except NotImplementedError as exc:
        raise OpenAIHTTPError(400, str(exc), code="unsupported_parameter") from exc
    except ChatRequestError as exc:
        param = effort_param if effort_param and exc.param == "reasoning_effort" else exc.param
        raise OpenAIHTTPError(400, str(exc), code="invalid_request", param=param) from exc


def _render_prepared_chat_prompt_for_request(
    request: ChatCompletionRequest,
    *,
    chat_default_max_tokens: int | None,
    engine: Any | None = None,
    max_context_tokens: int | None = None,
    validate_tool_transcript: bool = True,
    image_limits: tuple[int, int] = (CHAT_IMAGE_MAX_PIXELS, MAX_VISION_MAX_BYTES),
) -> tuple[str, _ThinkingControl, PromptInput]:
    render_ms = 0.0
    encode_ms = 0.0
    target = _model_chat_protocol_target(engine, initialize=True) if engine is not None else None
    images = ()
    if request_has_media(request.messages) and reads_chat_images(target):
        max_pixels, max_bytes = image_limits
        try:
            messages, images = split_chat_images(
                request.messages, max_pixels=max_pixels, max_bytes=max_bytes,
                videos=bool(getattr(target, "reads_video_frames", False)),
            )
        except ChatRequestError as exc:
            raise OpenAIHTTPError(400, str(exc), code="invalid_request", param=exc.param) from exc
        request = _chat_request_with_messages(request, messages)

    def render(thinking: _ThinkingControl) -> str:
        nonlocal render_ms
        started = time.perf_counter()
        value = _render_chat_prompt_with_model_protocol(
            request,
            thinking=thinking,
            engine=engine,
            validate_tool_transcript=validate_tool_transcript,
            has_images=bool(images),
        )
        render_ms += (time.perf_counter() - started) * 1_000.0
        return value

    def prepare(prompt: str) -> PromptInput:
        nonlocal encode_ms
        if engine is None:
            return prompt
        prepared = _prepare_prompt_input(engine, prompt)
        if isinstance(prepared, PreparedPromptInput):
            encode_ms += prepared.tokenize_ms
        if images:
            try:
                ids, media = target.expand_prompt_images(prepared.token_ids, images)
            except ValueError as exc:
                raise OpenAIHTTPError(400, str(exc), code="invalid_request", param="messages") from exc
            prepared = replace(prepared, token_ids=ids, media=media)
        return prepared

    def finish(
        prompt: str,
        thinking: _ThinkingControl,
        prepared: PromptInput,
    ) -> tuple[str, _ThinkingControl, PromptInput]:
        if isinstance(prepared, PreparedPromptInput):
            prepared = replace(
                prepared,
                tokenize_ms=encode_ms,
                render_ms=render_ms,
            )
        return prompt, thinking, prepared

    supports_thinking_budget = bool(getattr(target, "supports_thinking_budget", True))
    apply_effort_defaults = supports_thinking_budget
    reasoning_spec = _reasoning_control_spec_for_target(target)
    strength_alias = bool(getattr(target, "chat_template_reasoning_strength", False))
    close_marker = _thinking_close_marker(target)
    thinking = _thinking_control_from_request(
        request,
        chat_default_max_tokens=chat_default_max_tokens,
        apply_effort_defaults=apply_effort_defaults,
        spec=reasoning_spec,
        supports_thinking_budget=supports_thinking_budget,
        strength_alias=strength_alias,
        close_marker=close_marker,
    )
    prompt = render(thinking)
    if engine is None:
        return prompt, thinking, prompt

    prepared = prepare(prompt)
    for _ in range(4):
        generation_budget = _thinking_generation_budget_for_prompt(
            request,
            prepared,
            engine,
            max_context_tokens,
            chat_default_max_tokens=chat_default_max_tokens,
        )
        adjusted = _thinking_control_from_request(
            request,
            chat_default_max_tokens=chat_default_max_tokens,
            generation_budget=generation_budget,
            apply_effort_defaults=apply_effort_defaults,
            spec=reasoning_spec,
            supports_thinking_budget=supports_thinking_budget,
            strength_alias=strength_alias,
            close_marker=close_marker,
        )
        if adjusted == thinking:
            return finish(prompt, thinking, prepared)
        adjusted_prompt = render(adjusted)
        if adjusted_prompt == prompt:
            return finish(prompt, adjusted, prepared)
        thinking = adjusted
        prompt = adjusted_prompt
        prepared = prepare(prompt)
    return finish(prompt, thinking, prepared)


def _render_chat_prompt_for_request(
    request: ChatCompletionRequest,
    *,
    chat_default_max_tokens: int | None,
    engine: Any | None = None,
    max_context_tokens: int | None = None,
    validate_tool_transcript: bool = True,
) -> tuple[str, _ThinkingControl]:
    prompt, thinking, _prepared = _render_prepared_chat_prompt_for_request(
        request,
        chat_default_max_tokens=chat_default_max_tokens,
        engine=engine,
        max_context_tokens=max_context_tokens,
        validate_tool_transcript=validate_tool_transcript,
    )
    return prompt, thinking


def _render_thinking_prompt(thinking: _ThinkingControl | None) -> str:
    if thinking is None:
        return ""
    if thinking.enabled is False:
        return "Do not include hidden reasoning. Answer directly after the pre-closed <think></think> block."
    effort = thinking.effort
    hints: list[str] = []
    if effort and not _effort_disables_thinking(effort):
        if effort in {"minimal", "low"}:
            limit = "very brief"
        elif effort == "medium":
            limit = "concise"
        elif effort in {"high", "xhigh", "max"}:
            limit = "focused but complete"
        else:
            limit = "concise"
        hints.append(f"keep it {limit}")
    if thinking.max_think_tokens is not None:
        hints.append(f"aim to close hidden reasoning within {thinking.max_think_tokens} tokens")
    if thinking.hard_think_cap is not None:
        hints.append(
            f"close {_THINKING_CLOSE_MARKER} before exceeding "
            f"{thinking.hard_think_cap} hidden reasoning tokens"
        )
    if thinking.min_answer_tokens is not None:
        hints.append(
            f"reserve at least {thinking.min_answer_tokens} tokens for "
            "the final answer or tool call"
        )
    if thinking.soft_close_window is not None:
        hints.append(
            f"begin closing during the final {thinking.soft_close_window} "
            "hidden reasoning tokens"
        )
    if thinking.hard_close_message:
        hints.append(
            f"use the close message {thinking.hard_close_message!r} "
            "only if budget pressure requires it"
        )
    if thinking.hard_close_sequence:
        hints.append(
            f"use {thinking.hard_close_sequence!r} as the close sequence "
            "if budget pressure requires it"
        )
    if not hints:
        return ""
    hint_text = "; ".join(hints)
    return (
        f"If you use <think> reasoning, {hint_text}; when ready, close {_THINKING_CLOSE_MARKER} "
        "before emitting the final answer or any <tool_call> block."
    )


def _assistant_prefix_for_thinking(thinking: _ThinkingControl | None) -> str:
    prefix = "<|im_start|>assistant\n"
    if thinking is not None and thinking.enabled is False:
        return prefix + "<think>\n\n</think>\n\n"
    return prefix


def _render_response_format_prompt(response_format: Any | None) -> str:
    if response_format is None:
        return ""
    response_type = ""
    if isinstance(response_format, str):
        response_type = response_format.strip().lower()
    elif isinstance(response_format, Mapping):
        response_type = str(response_format.get("type", "")).strip().lower()
    if response_type == "json_object":
        return (
            "Return only one valid JSON object in the final answer. Do not wrap it in "
            "Markdown, prose, arrays, or scalar JSON values."
        )
    if response_type == "json_schema":
        schema = _response_format_json_schema_from_value(response_format)
        if schema is None:
            return (
                "Return only JSON that satisfies the requested JSON schema. "
                "Do not wrap it in Markdown or prose."
            )
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        return (
            f"Return only JSON that satisfies this JSON schema: {schema_text}. "
            "Do not wrap it in Markdown or prose."
        )
    return ""


def _render_guided_json_prompt(guided_json: Any | None) -> str:
    mode = _guided_json_mode_from_value(guided_json, validate=False)
    if mode is None:
        return ""
    if mode == "json_object":
        return (
            "Return only one valid JSON object in the final answer. Do not wrap it in "
            "Markdown, prose, arrays, or scalar JSON values."
        )
    schema = _guided_json_schema_from_value(guided_json)
    if schema is None:
        return (
            "Return only JSON that satisfies the requested JSON schema. "
            "Do not wrap it in Markdown or prose."
        )
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        f"Return only JSON that satisfies this JSON schema: {schema_text}. "
        "Do not wrap it in Markdown or prose."
    )


def _render_guided_choice_prompt(guided_choice: Any | None) -> str:
    if guided_choice is None:
        return ""
    choices = _guided_choice_values(guided_choice, validate=False)
    if not choices:
        return ""
    choices_text = json.dumps(list(choices), ensure_ascii=False, separators=(",", ":"))
    return f"Return exactly one of these choices and no other text: {choices_text}"


def _render_guided_regex_prompt(guided_regex: Any | None) -> str:
    if guided_regex is None:
        return ""
    pattern = _guided_regex_pattern(guided_regex, validate=False)
    if pattern is None:
        return ""
    pattern_text = json.dumps(pattern, ensure_ascii=False, separators=(",", ":"))
    return f"Return text that fully matches this regular expression and no other text: {pattern_text}"


def _render_guided_patch_prompt(guided_patch: Any | None, guided_diff: Any | None) -> str:
    mode = _guided_patch_field(guided_patch, guided_diff)
    if mode is None:
        return ""
    return (
        "Return only a valid unified diff patch. Do not include prose outside "
        "the patch. A single fenced diff or patch code block is allowed."
    )


def _render_tools_prompt(
    tools: Sequence[Mapping[str, Any]] | None,
    tool_choice: str | Mapping[str, Any] | None,
) -> str:
    if not tools or _tool_choice_name(tool_choice) == "none":
        if _tool_choice_name(tool_choice) == "none":
            return "Do not call tools for this response."
        return ""
    tool_lines = [json.dumps(dict(tool), ensure_ascii=False, separators=(",", ":")) for tool in tools]
    directive = _tool_choice_directive(tool_choice)
    # Mirror the Qwen3.5-family checkpoint chat template's tools block so the
    # model sees the exact XML function-call envelope it was trained on
    # (Qwen3.5/Qwen3.6/Qwen3.8-Flash-Next lineage). The legacy JSON-object
    # envelope is still accepted by the response parser, but prompting for it
    # pushes the model off its trained distribution.
    return "\n".join(
        [
            "# Tools",
            "",
            "You have access to the following functions:",
            "",
            "<tools>",
            *tool_lines,
            "</tools>",
            "",
            "If you choose to call a function ONLY reply in the following format with NO suffix:",
            "",
            "<tool_call>",
            "<function=example_function_name>",
            "<parameter=example_parameter_1>",
            "value_1",
            "</parameter>",
            "<parameter=example_parameter_2>",
            "This is the value for the second parameter",
            "that can span",
            "multiple lines",
            "</parameter>",
            "</function>",
            "</tool_call>",
            "",
            "<IMPORTANT>",
            "Reminder:",
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags",
            "- Required parameters MUST be specified",
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after",
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls",
            "</IMPORTANT>",
            directive,
        ]
    )


def _tool_choice_name(tool_choice: str | Mapping[str, Any] | None) -> str | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower()
    choice_type = str(tool_choice.get("type", "")).strip().lower()
    if choice_type == "function":
        function = tool_choice.get("function")
        if isinstance(function, Mapping):
            name = function.get("name")
            return None if name is None else str(name)
    return choice_type or None


def _tool_choice_directive(tool_choice: str | Mapping[str, Any] | None) -> str:
    name = _tool_choice_name(tool_choice)
    if name == "required":
        return "You must call at least one function."
    if name and name not in {"auto", "none"}:
        return f"You must call the function named {name!r}."
    return "Call a function only when it is useful; otherwise answer normally."


def _render_tool_call_for_prompt(tool_call: Mapping[str, Any]) -> str:
    function = tool_call.get("function")
    if isinstance(function, Mapping):
        name = str(function.get("name", ""))
        raw_arguments = function.get("arguments", {})
    else:
        name = str(tool_call.get("name", ""))
        raw_arguments = tool_call.get("arguments", {})
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except Exception:
            arguments = raw_arguments
    else:
        arguments = raw_arguments
    if not isinstance(arguments, Mapping):
        arguments = {}
    rendered = [f"<tool_call>\n<function={name}>\n"]
    for key, value in arguments.items():
        value_text = (
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
        rendered.append(f"<parameter={key}>\n{value_text}\n</parameter>\n")
    rendered.append("</function>\n</tool_call>")
    return "".join(rendered)


def _render_chat_prompt_unchecked(
    messages: Sequence[ChatMessage | Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    thinking: _ThinkingControl | None = None,
    response_format: Any | None = None,
    guided_json: Any | None = None,
    guided_regex: Any | None = None,
    guided_choice: Any | None = None,
    guided_patch: Any | None = None,
    guided_diff: Any | None = None,
    validate_tool_transcript: bool = True,
) -> str:
    """Implementation for ``render_chat_prompt``; validation errors stay typed."""

    if not messages:
        raise OpenAIHTTPError(400, "messages must contain at least one item", param="messages")
    rendered: list[str] = []
    control_prompts = [
        item
        for item in (
            _render_thinking_prompt(thinking),
            _render_response_format_prompt(response_format),
            _render_guided_json_prompt(guided_json),
            _render_guided_regex_prompt(guided_regex),
            _render_guided_choice_prompt(guided_choice),
            _render_guided_patch_prompt(guided_patch, guided_diff),
            _render_tools_prompt(tools, tool_choice),
        )
        if item
    ]
    if control_prompts:
        control_block = "\n\n".join(control_prompts)
        rendered.append(f"<|im_start|>system\n{control_block}<|im_end|>")
    pending_tool_call_ids: set[str] = set()
    seen_tool_call_ids: set[str] = set()
    previous_role: str | None = None
    for index, message in enumerate(messages):
        if isinstance(message, Mapping):
            role_value = message.get("role", "")
            content_value = message.get("content", "")
            tool_calls = message.get("tool_calls")
            tool_call_id = message.get("tool_call_id")
        else:
            role_value = message.role
            content_value = message.content
            tool_calls = message.tool_calls
            tool_call_id = message.tool_call_id
        role = chat_message_role(role_value, param=f"messages[{index}].role")
        validate_chat_message_tool_fields(
            role,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            param_prefix=f"messages[{index}]",
        )
        normalized_tool_calls: list[dict[str, Any]] = []
        if role == "assistant" and tool_calls is not None:
            normalized_tool_calls = chat_message_tool_calls(
                tool_calls,
                message_index=index,
                context="chat message",
            )
        if validate_tool_transcript:
            validate_chat_message_tool_transcript_entry(
                role,
                tool_calls=normalized_tool_calls,
                tool_call_id=tool_call_id,
                message_index=index,
                context="chat message",
                pending_tool_call_ids=pending_tool_call_ids,
                seen_tool_call_ids=seen_tool_call_ids,
            )
        content = _message_content_text(content_value, index)
        if role == "developer":
            role = "system"
        if role == "tool":
            response = f"<tool_response>\n{content}\n</tool_response>"
            if previous_role == "tool":
                rendered[-1] = f"{rendered[-1].removesuffix('<|im_end|>')}\n{response}<|im_end|>"
            else:
                rendered.append(f"<|im_start|>user\n{response}<|im_end|>")
            previous_role = role
            continue
        previous_role = role
        if role == "assistant" and normalized_tool_calls:
            tool_call_text = "\n".join(
                _render_tool_call_for_prompt(item) for item in normalized_tool_calls
            )
            separator = "\n\n" if content else ""
            content = f"{content}{separator}{tool_call_text}"
        rendered.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    rendered.append(_assistant_prefix_for_thinking(thinking))
    return "\n".join(rendered)


def render_chat_prompt(
    messages: Sequence[ChatMessage | Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    thinking: _ThinkingControl | None = None,
    response_format: Any | None = None,
    guided_json: Any | None = None,
    guided_regex: Any | None = None,
    guided_choice: Any | None = None,
    guided_patch: Any | None = None,
    guided_diff: Any | None = None,
    validate_tool_transcript: bool = True,
) -> str:
    """Render OpenAI chat messages to a Qwen-style text prompt.

    This is intentionally tokenizer-independent so the API can stay a thin
    adapter around ``LLM.generate()``.  Model-specific chat-template rendering
    can replace this helper once tokenizers are exposed by the runtime.
    """
    try:
        return _render_chat_prompt_unchecked(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            thinking=thinking,
            response_format=response_format,
            guided_json=guided_json,
            guided_regex=guided_regex,
            guided_choice=guided_choice,
            guided_patch=guided_patch,
            guided_diff=guided_diff,
            validate_tool_transcript=validate_tool_transcript,
        )
    except ChatValidationError as exc:
        raise _chat_validation_http_error(exc) from exc


def _message_content_text(content: str | list[Any] | None, message_index: int) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise OpenAIHTTPError(
            400,
            "message content must be text or text content parts",
            param=f"messages[{message_index}].content",
        )
    text_parts: list[str] = []
    for part_index, part in enumerate(content):
        if isinstance(part, str):
            text_parts.append(part)
            continue
        if not isinstance(part, dict):
            raise OpenAIHTTPError(
                400,
                "message content parts must be text objects",
                param=f"messages[{message_index}].content[{part_index}]",
            )
        part_type = part.get("type", "text")
        if part_type != "text":
            raise OpenAIHTTPError(
                400,
                f"unsupported content part type {part_type!r}; text only for now",
                code="unsupported_content_type",
                param=f"messages[{message_index}].content[{part_index}]",
            )
        text = part.get("text", "")
        if not isinstance(text, str):
            raise OpenAIHTTPError(
                400,
                "text content part must contain a string text field",
                param=f"messages[{message_index}].content[{part_index}].text",
            )
        text_parts.append(text)
    return "".join(text_parts)


def _reasoning_initially_open_for_prompt(
    engine: Any | None,
    prompt: PromptInput,
) -> bool:
    target = _model_chat_protocol_target(engine)
    parser = getattr(target, "chat_reasoning_parser", None)
    source_text = getattr(prompt, "source_text", None)
    if isinstance(source_text, str):
        # Prepared prompts carry the exact rendered text; no decode needed.
        prompt = source_text
    if not isinstance(prompt, str):
        ids_detector = getattr(parser, "initially_open_ids", None)
        if callable(ids_detector):
            return bool(ids_detector(tuple(int(token) for token in prompt)))
    detector = getattr(parser, "initially_open", None)
    if not callable(detector):
        return False
    return bool(detector(str(prompt)))
