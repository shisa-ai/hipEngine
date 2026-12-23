"""Whether this server accepts a generation request, checked before it is queued."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hipengine import SamplingParams
from hipengine.generation import PromptInput
from hipengine.server.config import ServerConfig, _model_chat_protocol_target
from hipengine.server.continuations import _session_cache_action, _validate_session_request
from hipengine.server.engine_probes import _kv_capability_provenance
from hipengine.server.error_payloads import (
    _routing_failure_metadata,
    _routing_rejection_metadata,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.prompt_tokens import (
    _completion_prompt_uses_token_ids,
    _prompt_token_count,
    _request_logprobs_enabled,
    _request_n,
)
from hipengine.server.request_vocabulary import (
    _SESSION_ALLOWED_STATEFUL_KEYS,
    _UNSUPPORTED_GRAMMAR_FIELDS,
)
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.structured_requests import (
    _structured_result_validation,
    _validate_guided_choice_request,
    _validate_guided_json_request,
    _validate_guided_patch_request,
    _validate_guided_regex_request,
    _validate_response_format_request,
    _validate_tool_schema_requests,
)
from hipengine.server.tool_results import _invalid_tool_call_error_mode


def _validate_model(config: ServerConfig, requested: str | None, *, engine: Any | None = None) -> None:
    if requested is not None and requested != config.model_id:
        raise OpenAIHTTPError(
            404,
            f"model {requested!r} is not served by this hipEngine instance",
            code="model_not_found",
            param="model",
            extra={
                "hipengine": {
                    "routing": _routing_failure_metadata(
                        config,
                        requested_model=requested,
                        reason="model_unavailable",
                        engine=engine,
                    )
                }
            },
        )


def _engine_supports_stream_logprobs(engine: Any | None) -> bool:
    if engine is None:
        return False
    target = getattr(engine, "_text_generator", None) or engine
    return bool(
        getattr(target, "supports_stream_logprobs", False)
        or getattr(target, "supports_stream_token_logprobs", False)
    )


def _chat_live_many_streaming_allowed(request: ChatCompletionRequest) -> bool:
    return (
        _request_n(request) > 1
        and request.continuation_id is None
        and not request.tools
        and not _request_logprobs_enabled(request)
        and not _structured_result_validation(request)
        and not _request_has_stop_strings(request)
    )


def _request_has_stop_strings(request: CompletionRequest | ChatCompletionRequest) -> bool:
    stop = request.stop
    if stop is None:
        return False
    if isinstance(stop, str):
        return bool(stop)
    return any(bool(str(item)) for item in stop)


def _validate_generation_request(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None = None,
    route_unsupported_grammar: bool = False,
) -> None:
    _request_n(request)
    if _completion_prompt_uses_token_ids(request):
        for param in ("echo", "continuation_id", "session"):
            value = getattr(request, param, None)
            if value not in (None, False):
                raise OpenAIHTTPError(
                    400,
                    f"{param} is not supported with exact token-ID prompts",
                    code="unsupported_parameter",
                    param=param,
                )
    extra_keys = _request_extra_keys(request)
    if getattr(_model_chat_protocol_target(
        engine,initialize=bool(extra_keys & {"grammar","guided_grammar"})),"supports_grammar",False):
        extra_keys = extra_keys - {"grammar","guided_grammar"}
    if extra_keys:
        param = sorted(extra_keys)[0]
        extra = None
        if route_unsupported_grammar and param in _UNSUPPORTED_GRAMMAR_FIELDS:
            extra = {
                "hipengine": {
                    "routing": _routing_rejection_metadata(
                        config,
                        requested_model=request.model,
                        reason="unsupported_grammar",
                        engine=engine,
                        details={
                            "unsupported_field": param,
                            "unsupported_capability": "grammar",
                        },
                    )
                }
            }
        raise OpenAIHTTPError(
            400,
            f"unsupported request parameter {param!r}",
            code="unsupported_parameter",
            param=param,
            extra=extra,
        )
    _validate_session_request(request)
    unsupported_param = _unsupported_agentic_request_param(request, engine=engine)
    if unsupported_param is not None:
        raise OpenAIHTTPError(
            400,
            f"{unsupported_param} is not supported by this server",
            code="unsupported_parameter",
            param=unsupported_param,
        )
    _validate_response_format_request(request)
    _validate_guided_json_request(request)
    _validate_guided_regex_request(request)
    _validate_guided_choice_request(request)
    _validate_guided_patch_request(request)
    _validate_tool_schema_requests(request)
    if isinstance(request, ChatCompletionRequest):
        _invalid_tool_call_error_mode(request)
    if isinstance(request, ChatCompletionRequest) and request.top_logprobs is not None and not request.logprobs:
        raise OpenAIHTTPError(
            400,
            "top_logprobs requires logprobs=true",
            code="invalid_request",
            param="top_logprobs",
        )
    try:
        from hipengine.kvcache import resolve_kv_policy

        # Compare against the policy the server actually allocated, not the one
        # it was asked for. A generator that is not qualified for the requested
        # storage fails closed to BF16 (for example an artifact with no INT8 KV
        # qualification evidence), and rejecting an explicit request that
        # matches what is really resident would be wrong. The capability
        # provenance reports the effective storage in all three cases: the BF16
        # default, a qualified request, and a failed-closed request.
        effective_storage = config.kv_storage
        capability = _kv_capability_provenance(engine)
        reported_storage = capability.get("effective_kv_storage")
        if isinstance(reported_storage, str) and reported_storage:
            effective_storage = reported_storage
        server_policy = resolve_kv_policy(
            effective_storage,
            scale_dtype=config.kv_scale_dtype,
            scale_granularity=config.kv_scale_granularity,
        )
        request_policy = resolve_kv_policy(
            request.kv_storage or config.kv_storage,
            scale_dtype=request.kv_scale_dtype or config.kv_scale_dtype,
            scale_granularity=request.kv_scale_granularity or config.kv_scale_granularity,
        )
    except ValueError as exc:
        raise OpenAIHTTPError(400, str(exc), code="invalid_kv_policy", param="kv_storage") from exc
    if (
        request.kv_storage is not None
        or request.kv_scale_dtype is not None
        or request.kv_scale_granularity is not None
    ) and (
        request_policy.storage_dtype != server_policy.storage_dtype
        or request_policy.scale_dtype != server_policy.scale_dtype
        or request_policy.scale_granularity != server_policy.scale_granularity
    ):
        raise OpenAIHTTPError(
            400,
            "this server preallocates a fixed KV cache policy; restart with matching "
            "--kv-storage/--kv-scale-dtype to use different KV settings",
            code="unsupported_kv_policy",
            param="kv_storage",
        )


def _validate_context_budget(
    max_context_tokens: int | None,
    engine: Any,
    prompts: Sequence[PromptInput],
    sampling: SamplingParams,
    *,
    fit_context_extra: Mapping[str, Any] | None = None,
    error_extra: Mapping[str, Any] | None = None,
) -> None:
    if max_context_tokens is None:
        return
    max_context = max(1, int(max_context_tokens))
    max_tokens = max(0, int(sampling.max_tokens))
    for index, prompt in enumerate(prompts):
        prompt_tokens = _prompt_token_count(engine, prompt)
        required = prompt_tokens + max_tokens + 1
        if required > max_context:
            fit_context = _context_fit_payload(
                prompt_tokens=prompt_tokens,
                max_context_tokens=max_context,
                max_tokens=max_tokens,
            )
            if fit_context_extra is not None:
                fit_context.update(dict(fit_context_extra))
            extra = {"fit_context": fit_context}
            if error_extra is not None:
                extra.update(dict(error_extra))
            raise OpenAIHTTPError(
                400,
                f"request requires {required} context tokens (prompt {prompt_tokens} + "
                f"max_tokens {max_tokens} + 1), exceeding this server's "
                f"preallocated max_context_tokens={max_context}",
                code="context_length_exceeded",
                param=f"prompts[{index}].max_tokens" if len(prompts) > 1 else "max_tokens",
                extra=extra,
            )


def _context_fit_payload(
    *,
    prompt_tokens: int,
    max_context_tokens: int | None,
    max_tokens: int,
) -> dict[str, Any]:
    prompt_count = max(0, int(prompt_tokens))
    effective_max_tokens = max(0, int(max_tokens))
    required_context = prompt_count + effective_max_tokens + 1
    max_context = None if max_context_tokens is None else max(1, int(max_context_tokens))
    max_allowed = None if max_context is None else max(0, max_context - prompt_count - 1)
    overflow_tokens = 0 if max_context is None else max(0, required_context - max_context)
    recommended = effective_max_tokens if max_allowed is None else min(effective_max_tokens, max_allowed)
    return {
        "prompt_tokens": prompt_count,
        "max_context_tokens": max_context,
        "effective_max_tokens": effective_max_tokens,
        "max_allowed_max_tokens": max_allowed,
        "recommended_max_tokens": recommended,
        "required_context_tokens": required_context,
        "overflow_tokens": overflow_tokens,
        "fits": True if max_context is None else required_context <= max_context,
        "clear_policy": "reject",
        "would_truncate": False,
        "would_drop": [],
    }


def _unsupported_agentic_request_param(
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None = None,
) -> str | None:
    session = getattr(request, "session", None)
    if session is not None:
        if isinstance(session, Mapping):
            if "id" in session:
                if not isinstance(request, ChatCompletionRequest):
                    return "session.id"
                if request.stream and not bool(
                    getattr(
                        _model_chat_protocol_target(engine),
                        "supports_resident_session_kv",
                        False,
                    )
                ):
                    return "stream"
                if _request_n(request) != 1:
                    return "n"
                if set(session.keys()) - _SESSION_ALLOWED_STATEFUL_KEYS:
                    return "session"
                if _session_cache_action(request) is not None:
                    return None
                return "session.commit"
            if "context_overflow_policy" in session:
                return "session.context_overflow_policy"
            if _session_cache_action(request) is not None:
                return None
            if "commit" in session:
                return "session.commit"
        return "session"
    return None


def _request_extra_keys(request: CompletionRequest | ChatCompletionRequest) -> set[str]:
    extra = getattr(request, "model_extra", None)
    if isinstance(extra, Mapping):
        return {str(key) for key in extra}
    extra = getattr(request, "__pydantic_extra__", None)
    if isinstance(extra, Mapping):
        return {str(key) for key in extra}
    fields = getattr(request, "__fields__", None)
    if isinstance(fields, Mapping):
        return {str(key) for key in vars(request) if str(key) not in fields}
    return set()
