"""Continuation and session options: validation, defaults and eligibility."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from hipengine.generation import GenerationOutput
from hipengine.server.chat_sessions import ContinuationRecord
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.finish import _is_length_finish
from hipengine.server.prompt_tokens import (
    _completion_prompt_uses_token_ids,
    _request_logprobs_enabled,
    _request_n,
)
from hipengine.server.request_vocabulary import (
    _SESSION_ALLOWED_STATEFUL_KEYS,
    _SESSION_COMMIT_MODES,
    _SESSION_CONTEXT_OVERFLOW_POLICIES,
    _SESSION_CONTEXT_OVERFLOW_POLICY_ALIASES,
    _SESSION_STATEFUL_DEFAULT_COMMIT,
    _SESSION_UNSAFE_VISIBLE_REASONS,
)
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.structured_requests import _structured_result_validation


def _validate_continuation_resume_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    if getattr(request, "continuation_id", None) is None:
        return
    unsupported_param = _continuation_resume_unsupported_param(request)
    if unsupported_param is not None:
        raise OpenAIHTTPError(
            400,
            f"continuation_id resume does not support {unsupported_param} yet",
            code="unsupported_parameter",
            param=unsupported_param,
        )
    if request.stream:
        raise OpenAIHTTPError(
            400,
            "continuation_id resume does not support stream=true yet",
            code="unsupported_parameter",
            param="stream",
        )
    if _request_n(request) != 1:
        raise OpenAIHTTPError(
            400,
            "continuation_id resume requires n=1",
            code="unsupported_parameter",
            param="n",
        )
    if _request_logprobs_enabled(request):
        raise OpenAIHTTPError(
            400,
            "continuation_id resume does not support logprobs yet",
            code="unsupported_parameter",
            param="logprobs",
        )
    if isinstance(request, CompletionRequest) and request.echo:
        raise OpenAIHTTPError(
            400,
            "continuation_id resume does not support echo=true",
            code="unsupported_parameter",
            param="echo",
        )


def _continuation_resume_unsupported_param(request: CompletionRequest | ChatCompletionRequest) -> str | None:
    if isinstance(request, CompletionRequest) and request.prompt is not None:
        return "prompt"
    if isinstance(request, ChatCompletionRequest) and request.messages:
        return "messages"
    if request.temperature not in (None, 0, 0.0):
        return "temperature"
    if request.logit_bias:
        return "logit_bias"
    if request.suppress_token_ids:
        return "suppress_token_ids"
    if int(request.min_tokens or 0) != 0:
        return "min_tokens"
    if bool(request.ignore_eos):
        return "ignore_eos"
    if request.stop is not None:
        return "stop"
    if float(request.repetition_penalty or 1.0) != 1.0:
        return "repetition_penalty"
    if float(request.presence_penalty or 0.0) != 0.0:
        return "presence_penalty"
    if float(request.frequency_penalty or 0.0) != 0.0:
        return "frequency_penalty"
    if request.response_format is not None:
        return "response_format"
    if getattr(request, "guided_json", None) is not None:
        return "guided_json"
    if getattr(request, "guided_regex", None) is not None:
        return "guided_regex"
    if getattr(request, "guided_choice", None) is not None:
        return "guided_choice"
    if getattr(request, "guided_patch", None) is not None:
        return "guided_patch"
    if getattr(request, "guided_diff", None) is not None:
        return "guided_diff"
    if isinstance(request, ChatCompletionRequest):
        if request.tools:
            return "tools"
        if request.tool_choice is not None:
            return "tool_choice"
        if request.parallel_tool_calls is not None:
            return "parallel_tool_calls"
        thinking_param = _thinking_budget_sampling_unsupported_param(request)
        if thinking_param is not None:
            return thinking_param
    return None


def _continuation_can_create(
    request: CompletionRequest | ChatCompletionRequest,
    *,
    finish_reason: str,
    finish_details: Mapping[str, Any],
    backend_continuation_eligible: bool | None = None,
) -> bool:
    if _completion_prompt_uses_token_ids(request):
        return False
    if backend_continuation_eligible is False:
        return False
    if str(finish_details.get("reason") or "") in (_SESSION_UNSAFE_VISIBLE_REASONS - {"length"}):
        return False
    if not _is_length_finish(finish_reason, finish_details):
        return False
    session_id = _session_id(request)
    if session_id is not None:
        if not isinstance(request, ChatCompletionRequest):
            return False
        cache_action = str(finish_details.get("cache_action") or _session_cache_action(request) or "")
        if cache_action in {"", "append_none"}:
            return False
    if request.stream or _request_n(request) != 1 or _request_logprobs_enabled(request):
        return False
    if isinstance(request, CompletionRequest) and request.echo:
        return False
    if isinstance(request, ChatCompletionRequest):
        phase = str(finish_details.get("phase") or "")
        if phase and phase not in {"answer", "structured"}:
            return False
        if request.tools or request.tool_choice is not None or request.parallel_tool_calls is not None:
            return False
        if _thinking_budget_sampling_unsupported_param(request) is not None:
            return False
    return _continuation_sampling_is_deterministic(request)


def _backend_continuation_eligible(detail: GenerationOutput | None) -> bool | None:
    finish_details = None if detail is None else detail.finish_details
    if finish_details is None:
        return None
    return finish_details.continuation_eligible


def _thinking_budget_sampling_kwargs_present(request: ChatCompletionRequest) -> bool:
    return _thinking_budget_sampling_unsupported_param(request) is not None


def _thinking_budget_sampling_unsupported_param(request: ChatCompletionRequest) -> str | None:
    for name in (
        "reasoning_effort",
        "max_think_tokens",
        "min_answer_tokens",
        "hard_think_cap",
        "soft_close_window",
        "hard_close_message",
        "hard_close_sequence",
        "thinking_token_budget",
        "chat_template_kwargs",
        "thinking",
        "reasoning",
    ):
        if getattr(request, name) is not None:
            return name
    return None


def _continuation_sampling_is_deterministic(request: CompletionRequest | ChatCompletionRequest) -> bool:
    if request.temperature not in (None, 0, 0.0):
        return False
    if request.logit_bias:
        return False
    if request.suppress_token_ids:
        return False
    if int(request.min_tokens or 0) != 0:
        return False
    if bool(request.ignore_eos):
        return False
    if request.stop is not None:
        return False
    if float(request.repetition_penalty or 1.0) != 1.0:
        return False
    if float(request.presence_penalty or 0.0) != 0.0:
        return False
    if float(request.frequency_penalty or 0.0) != 0.0:
        return False
    return True


def _mark_continuation_unavailable(finish_details: dict[str, Any]) -> None:
    if _is_length_finish(str(finish_details.get("reason", "")), finish_details):
        finish_details["continuation_eligible"] = False


def _mark_structured_length_phase(
    request: CompletionRequest | ChatCompletionRequest,
    finish_details: dict[str, Any],
) -> None:
    if not _structured_result_validation(request):
        return
    if not _is_length_finish(str(finish_details.get("reason", "")), finish_details):
        return
    if finish_details.get("phase") in (None, "", "answer"):
        finish_details["phase"] = "structured"


def _mark_structured_length_failure(
    request: CompletionRequest | ChatCompletionRequest,
    structured_length_failure: str | None,
    finish_details: dict[str, Any],
) -> None:
    if structured_length_failure is None:
        return
    if (
        _structured_result_validation(request)
        and finish_details.get("phase") in (None, "", "answer")
    ):
        finish_details["phase"] = "structured"
    finish_details["continuation_eligible"] = False


def _attach_continuation_metadata(
    choice: dict[str, Any],
    *,
    continuation_id: str,
) -> None:
    choice["continuation_id"] = continuation_id
    details = choice.setdefault("finish_details", {})
    if isinstance(details, dict):
        details["continuation_eligible"] = True
        details["continuation_id"] = continuation_id


def _apply_continuation_defaults(
    request: CompletionRequest | ChatCompletionRequest,
    record: ContinuationRecord | None,
) -> None:
    if record is None:
        return
    if getattr(request, "response_format", None) is None and record.response_format is not None:
        request.response_format = record.response_format
    if getattr(request, "guided_json", None) is None and record.guided_json is not None:
        request.guided_json = record.guided_json
    if getattr(request, "guided_regex", None) is None and record.guided_regex is not None:
        request.guided_regex = record.guided_regex
    if getattr(request, "guided_choice", None) is None and record.guided_choice is not None:
        request.guided_choice = record.guided_choice
    if getattr(request, "guided_patch", None) is None and record.guided_patch is not None:
        request.guided_patch = record.guided_patch
    if getattr(request, "guided_diff", None) is None and record.guided_diff is not None:
        request.guided_diff = record.guided_diff


def _validate_session_request(request: CompletionRequest | ChatCompletionRequest) -> None:
    session = getattr(request, "session", None)
    if session is None or not isinstance(session, Mapping):
        return
    if "id" in session:
        _session_id(request)
    if "context_overflow_policy" in session:
        _session_context_overflow_policy(request)
    if "commit" not in session:
        return
    raw_commit = session.get("commit")
    if not isinstance(raw_commit, str) or not raw_commit.strip():
        raise OpenAIHTTPError(
            400,
            "session.commit must be a non-empty string",
            code="invalid_request",
            param="session.commit",
        )
    mode = raw_commit.strip().lower()
    if "id" in session and mode not in _SESSION_COMMIT_MODES:
        raise OpenAIHTTPError(
            400,
            "session.commit must be one of: " + ", ".join(_SESSION_COMMIT_MODES),
            code="invalid_request",
            param="session.commit",
        )


def _session_context_overflow_policy(request: CompletionRequest | ChatCompletionRequest) -> str:
    session = getattr(request, "session", None)
    if not isinstance(session, Mapping):
        return "reject"
    raw_policy = session.get("context_overflow_policy")
    if raw_policy is None:
        return "reject"
    if not isinstance(raw_policy, str) or not raw_policy.strip():
        raise OpenAIHTTPError(
            400,
            "session.context_overflow_policy must be a non-empty string",
            code="invalid_request",
            param="session.context_overflow_policy",
        )
    policy = raw_policy.strip().lower()
    policy = _SESSION_CONTEXT_OVERFLOW_POLICY_ALIASES.get(policy, policy)
    if policy not in _SESSION_CONTEXT_OVERFLOW_POLICIES:
        raise OpenAIHTTPError(
            400,
            "session.context_overflow_policy must be one of: "
            + ", ".join(_SESSION_CONTEXT_OVERFLOW_POLICIES),
            code="invalid_request",
            param="session.context_overflow_policy",
        )
    return policy


def _session_id(request: CompletionRequest | ChatCompletionRequest) -> str | None:
    session = getattr(request, "session", None)
    if not isinstance(session, Mapping) or "id" not in session:
        return None
    raw_id = session.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise OpenAIHTTPError(
            400,
            "session.id must be a non-empty string",
            code="invalid_request",
            param="session.id",
        )
    return raw_id.strip()


def _resident_chat_session_key(
    auth_principal: str,
    request: ChatCompletionRequest,
) -> str | None:
    session_id = _session_id(request)
    if session_id is None:
        return None
    payload = f"{str(auth_principal)}\0{session_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _session_cache_action(request: CompletionRequest | ChatCompletionRequest) -> str | None:
    """Return the effective requested session commit/cache action."""

    session = getattr(request, "session", None)
    if session is None:
        return "append_none"
    if not isinstance(session, Mapping):
        return None
    has_id = "id" in session
    commit = session.get("commit")
    if commit is None and has_id:
        return _SESSION_STATEFUL_DEFAULT_COMMIT
    if commit is None:
        return None
    mode = str(commit).strip().lower()
    if has_id:
        if mode in _SESSION_COMMIT_MODES and not (set(session.keys()) - _SESSION_ALLOWED_STATEFUL_KEYS):
            return mode
        return None
    if mode == "append_none" and set(session.keys()) == {"commit"}:
        return mode
    return None


def _effective_session_cache_action(
    requested_action: str | None,
    finish_details: Mapping[str, Any],
) -> str | None:
    if requested_action != "append_visible_only":
        return requested_action
    reason = str(finish_details.get("reason") or "")
    synthetic_tokens = int(finish_details.get("synthetic_tokens") or 0)
    if reason in _SESSION_UNSAFE_VISIBLE_REASONS or synthetic_tokens > 0:
        return "append_prompt_only"
    return requested_action


def _settle_session_cache_action(
    request: ChatCompletionRequest, finish_details: dict[str, Any],
) -> str | None:
    """Return what this turn stores, correcting ``finish_details`` if it is less."""

    requested = _session_cache_action(request)
    effective = _effective_session_cache_action(requested, finish_details)
    if effective != requested:
        finish_details["cache_action"] = effective
    return effective
