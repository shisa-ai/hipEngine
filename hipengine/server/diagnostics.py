"""Payloads of the token-count and context-fit endpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hipengine.generation import PromptInput, ThinkingBudgetState
from hipengine.server.chat_prompt import (
    _render_chat_prompt_for_request,
    _render_prepared_chat_prompt_for_request,
)
from hipengine.server.config import (
    ServerConfig,
    _model_chat_protocol_target,
    _thinking_close_marker,
)
from hipengine.server.continuations import _session_cache_action, _session_id
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.multimodal import chat_image_limits
from hipengine.server.prompt_tokens import _tokenize_text
from hipengine.server.schemas import ChatCompletionRequest, TokenDiagnosticRequest
from hipengine.server.thinking import (
    _ThinkingControl,
    _effective_thinking_token_cap,
    _thinking_generation_budget_for_prompt,
)


@dataclass(frozen=True)
class _ChatContextRender:
    prompt: str
    render_request: ChatCompletionRequest
    prefix_messages: tuple[dict[str, Any], ...]
    prepared_prompt: PromptInput | None = None
    thinking: _ThinkingControl | None = None
    session_payload: dict[str, Any] | None = None
    fit_context_extra: dict[str, Any] | None = None
    reset_session_on_commit: bool = False
    commit_base_messages: tuple[dict[str, Any], ...] | None = None


def _chat_request_from_diagnostic(config: ServerConfig, request: TokenDiagnosticRequest) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=config.model_id,
        messages=list(request.messages or ()),
        tools=request.tools,
        tool_choice=request.tool_choice,
        reasoning_effort=request.reasoning_effort,
        enable_thinking=request.enable_thinking,
        max_think_tokens=request.max_think_tokens,
        min_answer_tokens=request.min_answer_tokens,
        hard_think_cap=request.hard_think_cap,
        soft_close_window=request.soft_close_window,
        hard_close_message=request.hard_close_message,
        hard_close_sequence=request.hard_close_sequence,
        thinking_token_budget=request.thinking_token_budget,
        chat_template_kwargs=request.chat_template_kwargs,
        thinking=request.thinking,
        reasoning=request.reasoning,
        guided_json=request.guided_json,
        guided_regex=request.guided_regex,
        guided_choice=request.guided_choice,
        guided_patch=request.guided_patch,
        guided_diff=request.guided_diff,
        max_tokens=getattr(request, "max_tokens", None),
        session=request.session,
    )


def _diagnostic_text_from_request(
    config: ServerConfig,
    request: TokenDiagnosticRequest,
    *,
    engine: Any | None = None,
    max_context_tokens: int | None = None,
) -> tuple[str, str]:
    has_text = request.text is not None
    has_messages = request.messages is not None
    if has_text == has_messages:
        raise OpenAIHTTPError(
            400,
            "provide exactly one of text or messages",
            code="invalid_request",
            param="text",
        )
    if has_text:
        return str(request.text), "text"
    chat_request = _chat_request_from_diagnostic(config, request)
    prompt, _thinking = _render_chat_prompt_for_request(
        chat_request,
        chat_default_max_tokens=config.chat_default_max_tokens,
        engine=engine,
        max_context_tokens=max_context_tokens,
    )
    return prompt, "chat"


def _diagnostic_thinking_budget_payload(
    config: ServerConfig,
    request: TokenDiagnosticRequest,
    *,
    engine: Any,
    max_context_tokens: int | None,
    chat_request: ChatCompletionRequest | None = None,
) -> dict[str, Any] | None:
    if request.messages is None and chat_request is None:
        return None
    if chat_request is None:
        chat_request = _chat_request_from_diagnostic(config, request)
    _prompt, thinking, _prepared = _render_prepared_chat_prompt_for_request(
        chat_request,
        chat_default_max_tokens=config.chat_default_max_tokens,
        engine=engine,
        max_context_tokens=max_context_tokens,
        image_limits=chat_image_limits(config),
    )
    has_budget_policy = any(
        value is not None
        for value in (
            thinking.effort,
            thinking.max_think_tokens,
            thinking.min_answer_tokens,
            thinking.hard_think_cap,
            thinking.soft_close_window,
            thinking.hard_close_message,
            thinking.hard_close_sequence,
        )
    )
    if thinking.enabled is False or not has_budget_policy:
        return None
    close_text = thinking.hard_close_sequence or _thinking_close_marker(
        _model_chat_protocol_target(engine)
    )
    payload: dict[str, Any] = {
        "enabled": True,
        "effort": thinking.effort,
        "allow_unbounded": True if thinking.allow_unbounded else None,
        "max_think_tokens": thinking.max_think_tokens,
        "min_answer_tokens": thinking.min_answer_tokens,
        "hard_think_cap": thinking.hard_think_cap,
        "soft_close_window": thinking.soft_close_window,
        "hard_close_message": thinking.hard_close_message,
        "close_text": close_text,
    }
    try:
        close_token_ids = _tokenize_text(engine, close_text)
    except OpenAIHTTPError:
        close_token_ids = ()
    if not close_token_ids:
        payload["lowering_supported"] = False
        return {key: value for key, value in payload.items() if value is not None}
    cap = _effective_thinking_token_cap(
        thinking, close_token_ids,
        _thinking_generation_budget_for_prompt(
            chat_request, _prompt, engine, max_context_tokens,
            chat_default_max_tokens=config.chat_default_max_tokens,
        ),
    )
    state = ThinkingBudgetState(
        close_sequence=close_token_ids,
        hard_token_cap=cap,
        soft_close_window=min(int(thinking.soft_close_window or 0), cap or 0),
    )
    payload.update(
        {
            "lowering_supported": True,
            "close_token_ids": list(close_token_ids),
            "initial_state": state.to_json_dict(),
        }
    )
    return {key: value for key, value in payload.items() if value is not None}


def _diagnostic_session_payload(
    request: ChatCompletionRequest,
    prefix_messages: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    session_id = _session_id(request)
    if session_id is None:
        return None
    prefix_count = len(prefix_messages)
    request_count = len(request.messages)
    return {
        "id": session_id,
        "stateful": True,
        "storage": "app_local_transcript",
        "resident_state_reuse": False,
        "prefix_message_count": prefix_count,
        "request_message_count": request_count,
        "rendered_message_count": prefix_count + request_count,
        "cache_action": _session_cache_action(request),
    }


def _context_policy_session_prefix_payload(
    request: ChatCompletionRequest,
    *,
    session_id: str | None,
    clear_policy: str,
    dropped_message_count: int,
    kept_prefix_message_count: int,
    reset: bool,
) -> dict[str, Any]:
    kept_segments: list[dict[str, Any]] = []
    if kept_prefix_message_count > 0:
        kept_segments.append(
            {
                "kind": "session_prefix",
                "session_id": session_id,
                "storage": "app_local_transcript",
                "message_count": int(kept_prefix_message_count),
            }
        )
    kept_segments.append(
        {
            "kind": "request_messages",
            "message_count": len(request.messages),
        }
    )
    would_drop: list[dict[str, Any]] = []
    if dropped_message_count > 0:
        would_drop.append(
            {
                "kind": "session_prefix",
                "session_id": session_id,
                "storage": "app_local_transcript",
                "message_count": int(dropped_message_count),
            }
        )
    payload = {
        "clear_policy": clear_policy,
        "would_truncate": clear_policy == "truncate_oldest_visible" and dropped_message_count > 0,
        "would_reset_session": bool(reset),
        "would_drop": would_drop,
        "kept_segments": kept_segments,
    }
    if clear_policy == "auto_clear_transient":
        payload["would_clear_transient"] = False
        payload["transient_message_count"] = 0
    return payload
