"""How this server answers, counts and records a failure.

``error_payloads`` maps an exception to an answer. ``FailureReporter`` adds what
only the running application knows: its configuration, its metrics and the
replay artifacts it was asked to write.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import Request

from hipengine.generation import GenerationCancelled
from hipengine.server.chat_sessions import SessionStateError
from hipengine.server.config import ServerConfig, _LOGGER
from hipengine.server.error_payloads import (
    _failure_http_error,
    _generation_failure_http_error,
    _record_openai_error,
    _routing_rejection_metadata,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.replay import _maybe_write_stream_error_replay_artifact
from hipengine.server.request_control import (
    _RequestLifecycle,
    _RequestOutcome,
    _request_control,
    _request_outcome,
)
from hipengine.server.request_log import _log_stream_failure
from hipengine.server.request_watch import RequestWatch
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest


class FailureReporter:
    """Turn failures into answers, and count each request's outcome once."""

    def __init__(self, config: ServerConfig, state: Any) -> None:
        self.config = config
        self.state = state
        state.hipengine_request_watch = RequestWatch(lambda: getattr(state, "hipengine_llm", None))

    def outcome(self, raw_request: Request) -> _RequestOutcome:
        return _request_outcome(raw_request, self.state.hipengine_server_metrics)

    def lifecycle(
        self, request: CompletionRequest | ChatCompletionRequest, raw_request: Request,
    ) -> _RequestLifecycle:
        """Start a request: its deadline runs from here."""

        return _RequestLifecycle(
            _request_control(self.config, request, raw_request), self.outcome(raw_request),
            self.state.hipengine_request_watch,
        )

    def route_rejection_extra(
        self,
        *,
        requested_model: str | None,
        reason: str,
        engine: Any | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "hipengine": {
                "routing": _routing_rejection_metadata(
                    self.config,
                    requested_model=requested_model,
                    reason=reason,
                    engine=getattr(self.state, "hipengine_llm", None) if engine is None else engine,
                    details=details,
                )
            }
        }

    def _answer_kwargs(self, requested_model: str | None) -> dict[str, Any]:
        return {
            "retry_after_seconds": self.config.queue_retry_after_seconds,
            "busy_extra": lambda: self.route_rejection_extra(
                requested_model=requested_model,
                reason="engine_busy",
                details={
                    "overload_source": "generation_queue_cap",
                    "max_queued_requests": self.config.max_queued_requests,
                },
            ),
        }

    def http_error(self, exc: BaseException) -> OpenAIHTTPError | None:
        return _failure_http_error(exc, **self._answer_kwargs(None))

    def generation_error(
        self,
        exc: BaseException, *, requested_model: str | None, request_at_fault: bool = True,
    ) -> OpenAIHTTPError:
        """The answer for a generation that failed, logging one nobody typed."""

        error = _generation_failure_http_error(
            exc, request_at_fault=request_at_fault, **self._answer_kwargs(requested_model)
        )
        if error.code == "generation_failed":
            _LOGGER.error("GENERATION_FAILED: %s", type(exc).__name__, exc_info=exc)
        return error

    def session_error(self, exc: SessionStateError) -> OpenAIHTTPError:
        extra = None
        if exc.details is not None:
            extra = self.route_rejection_extra(
                requested_model=exc.requested_model,
                reason="engine_busy",
                details=exc.details,
            )
        http_exc = OpenAIHTTPError(
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
            extra=extra,
            headers=exc.headers,
        )
        if exc.record_rejection:
            _record_openai_error(self.state.hipengine_server_metrics, http_exc)
        return http_exc

    async def report_stream(
        self,
        exc: Exception,
        *,
        endpoint: str,
        requested_model: str | None,
        raw_request: Request,
        request_at_fault: bool = True,
        generated_text: Sequence[str] = (),
    ) -> tuple[OpenAIHTTPError, bool]:
        """Report the failure and return its error and partial usage eligibility.

        Replay precedes any partial usage and terminal events.
        """
        outcome = self.outcome(raw_request)
        if self.http_error(exc) is None:
            # Backend exception formatting can itself fail. Count first.
            outcome.failed()
        error = self.generation_error(
            exc, requested_model=requested_model, request_at_fault=request_at_fault,
        )
        outcome.failed(error)
        # An expired deadline can also be a cancellation. The answer decides.
        partial_usage = isinstance(exc, GenerationCancelled) and error.code == "cancelled"
        _log_stream_failure(
            endpoint,
            status_code=error.status_code,
            code=error.code,
            param=error.param,
            message=error.message,
        )
        await _maybe_write_stream_error_replay_artifact(
            self.config,
            raw_request,
            message=error.message,
            status_code=error.status_code,
            code=error.code,
            param=error.param,
            error_type=error.error_type,
            finish_details=error.finish_details,
            extra=error.extra,
            engine=getattr(self.state, "hipengine_llm", None),
            generated_text_chunks=generated_text or None,
        )
        return error, partial_usage
