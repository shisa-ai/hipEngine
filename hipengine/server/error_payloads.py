"""Error taxonomy, response bodies and the typed HTTP errors built from engine failures."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from fastapi.exceptions import RequestValidationError

from hipengine.generation import (
    EngineCommandTimeout,
    EngineServiceClosed,
    FinishDetails,
    GenerationAdmissionRejected,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
)
from hipengine.llm import ResidentPreparationError
from hipengine.runtime.memory_admission import MemoryAdmissionRefused
from hipengine.server.chat_validation import ChatValidationError
from hipengine.server.config import ServerConfig
from hipengine.server.errors import (
    GenerationQueueRefused,
    OpenAIHTTPError,
    QueueRefusal,
    SpeculationRefusal,
    SpeculationRefused,
)
from hipengine.server.metrics import _ServerMetrics


def _resident_prepare_http_error(exc: BaseException) -> "OpenAIHTTPError":
    """Report an operator-level resident refusal with the remedy it implies."""

    return OpenAIHTTPError(
        503,
        str(exc),
        error_type="server_error",
        code="resident_prepare_failed",
        extra={"hipengine": {"guidance": _resident_prepare_guidance(exc)}},
    )


def _failure_http_error(
    exc: BaseException,
    *,
    retry_after_seconds: int = 1,
    busy_extra: Callable[[], Mapping[str, Any]] | None = None,
) -> OpenAIHTTPError | None:
    """The one place a typed failure gets a status code; ``None`` if it has no type.

    Engine, queue and routing code raise what happened. Every endpoint asks here
    what to tell the client, so one failure cannot get two answers.
    ``busy_extra`` builds the routing details of an overload answer.
    """

    if isinstance(exc, OpenAIHTTPError):
        return exc
    if isinstance(exc, GenerationDeadlineExceeded):
        return _deadline_exceeded_error(exc.finish_details)
    if isinstance(exc, GenerationCancelled):
        return _request_cancelled_error(exc.finish_details)
    if isinstance(exc, GenerationQueueRefused):
        return _queue_refused_http_error(
            exc,
            retry_after_seconds=retry_after_seconds,
            error_extra=None if busy_extra is None else busy_extra(),
        )
    if isinstance(exc, GenerationAdmissionRejected):
        return _generation_admission_http_error(
            exc,
            retry_after_seconds=retry_after_seconds,
            error_extra=None if busy_extra is None else busy_extra(),
        )
    if isinstance(exc, SpeculationRefused):
        return _speculation_refused_http_error(exc)
    if isinstance(exc, GenerationExecutionFailed):
        return _execution_failed_error(exc)
    if isinstance(exc, EngineServiceClosed):
        return OpenAIHTTPError(503, str(exc), error_type="server_error", code="engine_closed")
    if isinstance(exc, EngineCommandTimeout):
        return OpenAIHTTPError(503, str(exc), error_type="server_error", code="engine_unavailable")
    if isinstance(exc, MemoryAdmissionRefused):
        # Refused before anything was allocated, so the engine is healthy and
        # the same request may fit once other consumers shrink.
        return OpenAIHTTPError(503, str(exc), error_type="server_error", code=exc.code)
    if isinstance(exc, ResidentPreparationError):
        return _resident_prepare_http_error(exc)
    return None


def _generation_failure_http_error(
    exc: BaseException,
    *,
    retry_after_seconds: int = 1,
    busy_extra: Callable[[], Mapping[str, Any]] | None = None,
    request_at_fault: bool = True,
) -> OpenAIHTTPError:
    """Answer for any failure of a generation, typed or not.

    While a request is being prepared and run, a ``ValueError`` or
    ``NotImplementedError`` means the engine turned its fields down. Pass
    ``request_at_fault=False`` once generation is over: from there on, one is
    the server's own fault.
    """

    error = _failure_http_error(
        exc, retry_after_seconds=retry_after_seconds, busy_extra=busy_extra
    )
    if error is not None:
        return error
    if request_at_fault and isinstance(exc, NotImplementedError):
        return OpenAIHTTPError(400, str(exc), code="unsupported_parameter")
    if request_at_fault and isinstance(exc, ValueError):
        return OpenAIHTTPError(400, str(exc), code="invalid_request")
    return OpenAIHTTPError(
        500, f"generation failed: {exc}", error_type="server_error", code="generation_failed",
    )


def _speculation_refused_http_error(exc: SpeculationRefused) -> OpenAIHTTPError:
    status_code, error_type, code = {
        SpeculationRefusal.INVALID: (400, "invalid_request_error", "unsupported_parameter"),
        SpeculationRefusal.UNAVAILABLE: (503, "server_error", "speculation_unavailable"),
    }.get(exc.refusal, (501, "unsupported_feature", "unsupported_feature"))
    return OpenAIHTTPError(
        status_code,
        str(exc),
        error_type=error_type,
        code=code,
        param=exc.param,
        extra=None if exc.detail is None else {"hipengine": {exc.param: exc.detail}},
    )


def _queue_refused_http_error(
    exc: GenerationQueueRefused,
    *,
    retry_after_seconds: int,
    error_extra: Mapping[str, Any] | None = None,
) -> OpenAIHTTPError:
    if exc.refusal is QueueRefusal.STARTUP_FAILED:
        return OpenAIHTTPError(
            503, str(exc), error_type="server_error", code="startup_failed", extra=error_extra,
        )
    return OpenAIHTTPError(
        429,
        str(exc),
        error_type="rate_limit_error",
        code="engine_busy",
        extra=error_extra,
        headers={"Retry-After": str(max(1, int(retry_after_seconds)))},
    )


def _generation_admission_http_error(
    exc: GenerationAdmissionRejected,
    *,
    retry_after_seconds: int,
    error_extra: Mapping[str, Any] | None = None,
) -> OpenAIHTTPError:
    """Convert a bounded resource miss into the public retryable admission error."""

    extra = deepcopy(dict(error_extra or {}))
    hipengine = extra.get("hipengine")
    if not isinstance(hipengine, dict):
        hipengine = {}
        extra["hipengine"] = hipengine
    routing = hipengine.get("routing")
    if not isinstance(routing, dict):
        routing = {}
        hipengine["routing"] = routing
    routing["reason"] = "engine_busy"
    routing["overload_source"] = "kv_pool_capacity"
    routing["admission"] = exc.to_json_dict()
    return OpenAIHTTPError(
        429,
        str(exc),
        error_type="rate_limit_error",
        code="engine_busy",
        extra=extra,
        headers={"Retry-After": str(max(1, int(retry_after_seconds)))},
    )


# ``retryable`` means the same request, sent again unchanged to this server,
# could succeed without anyone stepping in.
_ERROR_TAXONOMY: dict[str, dict[str, Any]] = {
    "unsupported_parameter": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": "A request field or value is not supported by this server.",
    },
    "unsupported_feature": {
        "status_code": 501,
        "retryable": False,
        "emitted": True,
        "description": "The served model lacks a requested optional runtime feature.",
    },
    "invalid_tool_call": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": (
            "Emitted as finish_details.reason for strict tool result-validation failures; "
            "also available as an opt-in HTTP/SSE hard error via invalid_tool_call_error_mode."
        ),
    },
    "schema_violation": {
        "status_code": 422,
        "retryable": False,
        "emitted": True,
        "description": "A request, structured-output result, or strict tool result schema was violated.",
    },
    "invalid_continuation": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": "A continuation_id is unknown, already consumed, or incompatible with this request.",
    },
    "continuation_expired": {
        "status_code": 410,
        "retryable": False,
        "emitted": True,
        "description": "A continuation_id existed but expired before it was resumed.",
    },
    "context_overflow": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": "Prompt plus generation budget exceeds the admitted context.",
    },
    "deadline_exceeded": {
        "status_code": 408,
        "retryable": True,
        "emitted": True,
        "description": "The request exceeded its timeout_ms or server default deadline.",
    },
    "cancelled": {
        "status_code": 499,
        "retryable": True,
        "emitted": True,
        "description": "The client disconnected or the queued request was cancelled.",
    },
    "engine_busy": {
        "status_code": 429,
        "retryable": True,
        "emitted": True,
        "description": "The server admission queue or chat-session cap is full.",
    },
    "engine_unavailable": {
        "status_code": 503,
        "retryable": True,
        "emitted": True,
        "description": (
            "The resident engine did not answer a command within its liveness budget. "
            "It may recover. The message names the method, the budget, and the "
            "activity that held the driver thread."
        ),
    },
    "engine_closed": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "The resident engine closed after a fatal failure and accepts no work. "
            "The message names the cause. Restart the server to restore serving."
        ),
    },
    "speculation_unavailable": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "Speculation requested by name is switched off until the server restarts. "
            "The engine still serves requests that do not ask for it."
        ),
    },
    "startup_failed": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "A startup check failed after readiness, so the server is not ready. "
            "See /ready, then restart the server."
        ),
    },
    "resident_prepare_failed": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "The configured context, slot count or KV policy cannot be prepared. "
            "An operator has to change the setting the message names."
        ),
    },
    "capabilities_unavailable": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "The capability report could not be built because of an unexpected fault."
        ),
    },
    "generation_failed": {
        "status_code": 500,
        "retryable": False,
        "emitted": True,
        "description": (
            "Generation failed for a reason the server does not recognise. Failures "
            "known to be temporary have their own codes."
        ),
    },
    "bad_generator_output": {
        "status_code": 500,
        "retryable": False,
        "emitted": True,
        "description": (
            "The engine returned a different number of outputs than prompts."
        ),
    },
    "invalid_api_key": {
        "status_code": 401,
        "retryable": False,
        "emitted": True,
        "description": (
            "The API key is missing or wrong."
        ),
    },
    "invalid_eval_request": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": (
            "An evaluation request is malformed."
        ),
    },
    "invalid_kv_policy": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": (
            "A KV policy field is malformed."
        ),
    },
    "unsupported_kv_policy": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": (
            "The requested KV policy does not match what this server runs."
        ),
    },
    "tool_required_not_satisfied": {
        "status_code": 400,
        "retryable": False,
        "emitted": True,
        "description": (
            "The model made no tool call although the request required one. Emitted as "
            "finish_details.reason, or as an opt-in hard error."
        ),
    },
    "insufficient_memory": {
        "status_code": 503,
        "retryable": True,
        "emitted": True,
        "description": (
            "The request was refused before anything was allocated because it does not fit "
            "free device memory now. The engine is healthy."
        ),
    },
    "internal_error": {
        "status_code": 500,
        "retryable": False,
        "emitted": True,
        "description": (
            "An unexpected server fault escaped request handling. The payload "
            "still carries a message and a code, so a client never receives a "
            "bodyless or non-JSON 500."
        ),
    },
    "execution_failed": {
        "status_code": 500,
        "retryable": True,
        "emitted": True,
        "description": (
            "The request's own execution step failed before its result could be "
            "applied. The engine kept serving other requests; retrying the "
            "request is safe. error.hipengine.execution names the phase, the "
            "affected rows, and whether the failed step may have mutated device "
            "state."
        ),
    },
    "model_unavailable": {
        "status_code": 404,
        "retryable": False,
        "emitted": True,
        "description": "The requested model is not served by this process.",
    },
    "model_load_failed": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "The requested model is listed but its last load failed. Fix the cause and run "
            "`hipengine load`."
        ),
    },
    "model_not_loaded": {
        "status_code": 503,
        "retryable": False,
        "emitted": True,
        "description": (
            "The request reads state from a model that is not loaded. Only a POST request "
            "loads a model."
        ),
    },
    "routing_failed": {
        "status_code": 502,
        "retryable": True,
        "emitted": True,
        "description": (
            "The process serving the model stopped before it finished the request. The "
            "next request loads the model again."
        ),
    },
}
_ERROR_CODE_ALIASES = {
    "context_length_exceeded": "context_overflow",
    "invalid_request": "schema_violation",
    "model_not_found": "model_unavailable",
    "unsupported_content_type": "unsupported_parameter",
    "validation_error": "schema_violation",
}


def _canonical_error_code(code: str | None) -> str | None:
    if code is None:
        return None
    return _ERROR_CODE_ALIASES.get(str(code), str(code))


def _error_taxonomy_manifest() -> dict[str, Any]:
    return {
        "schema": "hipengine.error_taxonomy.v1",
        "codes": [
            {"code": code, **dict(metadata)}
            for code, metadata in sorted(_ERROR_TAXONOMY.items())
        ],
        "aliases": [
            {"legacy_code": legacy, "code": canonical}
            for legacy, canonical in sorted(_ERROR_CODE_ALIASES.items())
        ],
    }


def _error_extension(status_code: int, code: str | None) -> dict[str, Any] | None:
    canonical = _canonical_error_code(code)
    if canonical is None:
        return None
    payload: dict[str, Any] = {
        "code": canonical,
        "status_code": int(status_code),
    }
    legacy = None if code is None else str(code)
    if legacy and legacy != canonical:
        payload["legacy_code"] = legacy
    metadata = _ERROR_TAXONOMY.get(canonical)
    if metadata is not None:
        payload["retryable"] = bool(metadata["retryable"])
    return payload


def _retry_headers(
    status_code: int, code: str | None, *, retry_after_seconds: int
) -> dict[str, str]:
    """Tell clients that only read headers what ``retryable`` says.

    OpenAI SDKs retry 408, 409, 429 and every 5xx unless ``x-should-retry``
    says otherwise. A code missing from the table gets no verdict.
    """

    retryable = (_error_extension(status_code, code) or {}).get("retryable")
    if retryable is None:
        return {}
    headers = {"x-should-retry": "true" if retryable else "false"}
    if retryable and status_code in (429, 503):
        headers["Retry-After"] = str(max(1, int(retry_after_seconds)))
    return headers


def _error_payload(
    *,
    message: str,
    error_type: str,
    code: str | None,
    param: str | None,
    status_code: int,
    finish_details: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "message": message,
        "type": error_type,
        "param": param,
        "code": code,
    }
    extension = _error_extension(status_code, code)
    if extension is not None:
        payload["hipengine"] = extension
    if finish_details is not None:
        payload["finish_details"] = dict(finish_details)
    if extra is not None:
        extra_payload = dict(extra)
        extra_hipengine = extra_payload.pop("hipengine", None)
        if isinstance(extra_hipengine, Mapping):
            existing = payload.get("hipengine")
            if isinstance(existing, Mapping):
                payload["hipengine"] = {**dict(existing), **dict(extra_hipengine)}
            else:
                payload["hipengine"] = dict(extra_hipengine)
        payload.update(extra_payload)
    return payload


def _resident_prepare_guidance(exc: BaseException) -> str:
    """Name the remedy the failure actually has.

    ``resident_prepare`` covers both capacity failures and configuration
    failures. A width bound above the qualified maximum is not helped by a
    smaller context or a different KV storage, so the allocation hint is only
    offered for an allocation error; anything else points at the setting the
    server logs already name.
    """

    if isinstance(exc, MemoryError):
        return "Try a lower --max-context-tokens or --kv-storage int8_per_token_head."
    message = str(exc).lower()
    if any(marker in message for marker in ("out of memory", "out_of_memory", "oom")):
        return "Try a lower --max-context-tokens or --kv-storage int8_per_token_head."
    # An allocation message states a quantity and a memory context. Requiring
    # both keeps an unrelated "requires ..." sentence from borrowing the hint.
    states_a_quantity = any(
        marker in message for marker in ("needs", "requires", "insufficient", "available")
    )
    names_memory = any(
        marker in message for marker in ("bytes", "gib", "mib", "gb", "mb", "memory")
    )
    if states_a_quantity and names_memory:
        return "Try a lower --max-context-tokens or --kv-storage int8_per_token_head."
    if "resident capacity" in message and "max_sequence_length" in message:
        # The engine refuses a slot count at this context, not a memory size.
        # Lowering context and lowering slots are different fixes; say both.
        return (
            "Lower --max-active-requests to the resident slot bound, or lower "
            "--max-context-tokens to the width the qualified slot count covers."
        )
    return (
        "Fix the reported configuration error; the server logs name the exact "
        "setting that was refused."
    )


def _routing_response_metadata(
    config: ServerConfig,
    *,
    requested_model: str | None,
    engine: Any | None,
) -> dict[str, Any]:
    return {
        "requested_model": requested_model or config.model_id,
        "served_model": config.model_id,
        "fallback_used": False,
        "policy": "single_model_exact",
        "loaded_model_count": 0 if engine is None else 1,
        "multiple_models": False,
    }


def _routing_failure_metadata(
    config: ServerConfig,
    *,
    requested_model: str | None,
    reason: str,
    engine: Any | None = None,
) -> dict[str, Any]:
    return {
        **_routing_response_metadata(
            config,
            requested_model=requested_model,
            engine=engine,
        ),
        "served_model": None,
        "configured_model": config.model_id,
        "matched": False,
        "reason": str(reason),
    }


def _routing_rejection_metadata(
    config: ServerConfig,
    *,
    requested_model: str | None,
    reason: str,
    engine: Any | None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        **_routing_response_metadata(
            config,
            requested_model=requested_model,
            engine=engine,
        ),
        "matched": True,
        "reason": str(reason),
    }
    if details is not None:
        payload.update(dict(details))
    return payload


def _record_openai_error(metrics: _ServerMetrics, exc: OpenAIHTTPError) -> None:
    """Count one failed request; reporting the same error again adds nothing."""

    if exc.counted:
        return
    exc.counted = True
    if exc.code == "engine_busy":
        metrics.record_rejected()
    elif exc.code == "cancelled":
        metrics.record_cancelled()
    else:
        metrics.record_failure()


def _chat_validation_http_error(exc: ChatValidationError) -> OpenAIHTTPError:
    return OpenAIHTTPError(
        exc.status_code,
        exc.message,
        code=exc.code,
        param=exc.param,
    )


def _deadline_finish_details() -> dict[str, Any]:
    return FinishDetails(reason="deadline_exceeded", deadline_exceeded=True).to_json_dict()


def _cancelled_finish_details() -> dict[str, Any]:
    return FinishDetails(reason="cancelled", cancelled=True).to_json_dict()


def _deadline_exceeded_error(finish_details: FinishDetails | Mapping[str, Any] | None = None) -> OpenAIHTTPError:
    if isinstance(finish_details, FinishDetails):
        details = finish_details.to_json_dict()
    elif finish_details is not None:
        details = dict(finish_details)
    else:
        details = _deadline_finish_details()
    return OpenAIHTTPError(
        408,
        "request deadline exceeded",
        error_type="timeout_error",
        code="deadline_exceeded",
        param="timeout_ms",
        finish_details=details,
    )


def _execution_failed_error(exc: GenerationExecutionFailed) -> OpenAIHTTPError:
    """Report one contained execution failure without blaming the whole server.

    The engine service contains a request's own step failure and keeps
    serving, so this is a request-scoped failure the client can retry. The
    contained scope is the runner's, and its mutation class says how much of
    the step could have reached device state. A fatal
    failure never reaches a client this way: it closes the service and every
    request on it reports that separately.
    """

    return OpenAIHTTPError(
        500,
        str(exc),
        error_type="server_error",
        code="execution_failed",
        extra={"hipengine": {"execution": exc.to_json_dict()}},
    )


def _request_cancelled_error(finish_details: FinishDetails | Mapping[str, Any] | None = None) -> OpenAIHTTPError:
    if isinstance(finish_details, FinishDetails):
        details = finish_details.to_json_dict()
    elif finish_details is not None:
        details = dict(finish_details)
    else:
        details = _cancelled_finish_details()
    return OpenAIHTTPError(
        499,
        "request cancelled",
        error_type="cancelled_error",
        code="cancelled",
        finish_details=details,
    )


def _format_validation_error(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid request"
    first = errors[0]
    loc = _validation_error_location(first.get("loc", ()))
    msg = str(first.get("msg", "invalid value"))
    return f"{loc}: {msg}" if loc else msg


def _validation_error_param(exc: RequestValidationError) -> str | None:
    for error in exc.errors():
        loc = _validation_error_location(error.get("loc", ()))
        if loc:
            return loc
    return None


def _validation_error_location(value: Any) -> str | None:
    if not isinstance(value, (list, tuple)):
        return None
    parts = [str(item) for item in value if item != "body"]
    return ".".join(parts) or None
