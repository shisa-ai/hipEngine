"""One server-sent generation response: its shared fields, and how it ends.

A response handler yields the events that carry its answer. ``GenerationStream``
adds everything every response shares: the identity on each event, the usage and
error events, the closing ``[DONE]`` and the request's outcome. A change to how
a stream ends belongs here, not in a handler.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from anyio import CancelScope
from fastapi import Request
from fastapi.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from hipengine.generation import GenerationOutput, GenerationStreamChunk, PromptInput
from hipengine.server.chat_output import _split_reasoning
from hipengine.server.chat_prompt import _reasoning_initially_open_for_prompt
from hipengine.server.config import ServerConfig
from hipengine.server.error_payloads import _routing_response_metadata
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.generation_service import LiveGeneration
from hipengine.server.metrics_collection import _kv_pool_stream_payload_async
from hipengine.server.request_control import _RequestLifecycle
from hipengine.server.request_log import (
    _log_request_info,
    _stream_timing_enabled,
    _stream_timing_summary,
    _telemetry_kv_request_bytes,
)
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.sse import (
    _chat_stream_error,
    _completion_stream_error,
    _stream_include_hipengine,
    _stream_include_usage,
)
from hipengine.server.stream_events import (
    StreamTimingTracker,
    chat_usage,
    completion_usage,
    stream_chunk_backend_timing,
)
from hipengine.server.usage import _set_reasoning_usage, _stream_speculative_mtp_metadata, _usage

_DONE = "data: [DONE]\n\n"
# Clients and proxies drop a stream that stays silent, often after 60 or 300 seconds. Reading a long prompt, or
# waiting for another request, can take longer. Event-stream parsers skip a line that starts with a colon.
_KEEPALIVE = b": keepalive\n\n"
_KEEPALIVE_SECONDS = 15.0


@dataclass(frozen=True)
class _StreamSurface:
    """What differs between the two streaming endpoints' shared events."""

    path: str
    id_prefix: str
    usage: Callable[..., str]
    error: Callable[..., str]


COMPLETION_STREAM = _StreamSurface(
    "/v1/completions", "cmpl", completion_usage, _completion_stream_error,
)
CHAT_STREAM = _StreamSurface(
    "/v1/chat/completions", "chatcmpl", chat_usage, _chat_stream_error,
)


class _KeptAlive:
    """A response channel that fills long silences between whole events."""

    def __init__(self, send: Send) -> None:
        self._send = send
        self._lock = asyncio.Lock()
        self._open = False
        self._sent_at = time.monotonic()
        self.lost: Exception | None = None

    async def send(self, message: Message) -> None:
        async with self._lock:
            self._open = bool(message.get("more_body", message["type"] == "http.response.start"))
            await self._send(message)
            self._sent_at = time.monotonic()

    async def run(self, answer: CancelScope) -> None:
        """Send the comments. One that cannot be sent cancels ``answer``: its client has left."""

        try:
            while True:
                async with self._lock:
                    idle = time.monotonic() - self._sent_at
                    if self._open and idle >= _KEEPALIVE_SECONDS:
                        await self._send({"type": "http.response.body", "body": _KEEPALIVE, "more_body": True})
                        self._sent_at, idle = time.monotonic(), 0.0
                await asyncio.sleep(max(0.0, _KEEPALIVE_SECONDS - idle) or _KEEPALIVE_SECONDS)
        except Exception as error:
            self.lost = error
            answer.cancel()


class _OwnedStreamingResponse(StreamingResponse):
    """Ends its request even if the client left before the first event was sent.

    Sends a comment whenever the stream has been silent for ``_KEEPALIVE_SECONDS``.
    """

    def __init__(self, events: AsyncGenerator[str, None], lifecycle: _RequestLifecycle) -> None:
        super().__init__(events, media_type="text/event-stream")
        self._events = events
        self._lifecycle = lifecycle

    async def stream_response(self, send: Send) -> None:
        """Send the events and the comments. The failure of either ends both, and is raised as that of an event."""

        channel = _KeptAlive(send)
        with CancelScope() as answer:
            keepalive = asyncio.create_task(channel.run(answer))
            try:
                await super().stream_response(channel.send)
            finally:
                keepalive.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(keepalive, return_exceptions=True)
        if channel.lost is not None:
            raise channel.lost

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self._events.aclose()
                await self._lifecycle.cancel()


class GenerationStream:
    """The envelope and the ending of one streamed response."""

    def __init__(
        self,
        surface: _StreamSurface,
        config: ServerConfig,
        state: Any,
        *,
        failures: FailureReporter,
        lifecycle: _RequestLifecycle,
        request: CompletionRequest | ChatCompletionRequest,
        raw_request: Request,
        prompts: Sequence[PromptInput],
    ) -> None:
        self._surface = surface
        self._config = config
        self._state = state
        self._failures = failures
        self._lifecycle = lifecycle
        self._request = request
        self._raw_request = raw_request
        self.response_id = f"{surface.id_prefix}-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.include_hipengine = _stream_include_hipengine(request)
        self.started_at = (
            StreamTimingTracker.start()
            if _stream_timing_enabled(self.include_hipengine, config)
            else time.perf_counter()
        )
        self.routing: Mapping[str, Any] | None = None
        self.resolve_routing()
        # What a cancelled stream has delivered so far.
        self.prompts = tuple(prompts)
        self.text: list[list[str]] = [[] for _ in self.prompts]
        self._generated = False
        self._usage: Mapping[str, Any] | None = None
        self._kv_pool: Mapping[str, float] | None = None

    @property
    def engine(self) -> Any | None:
        return getattr(self._state, "hipengine_llm", None)

    def resolve_routing(self) -> None:
        """Describe the engine that serves the request; call again once it is known."""

        if self.include_hipengine:
            self.routing = _routing_response_metadata(
                self._config, requested_model=self._request.model, engine=self.engine,
            )

    def event(self, make: Callable[..., Any], *args: Any, **fields: Any) -> Any:
        """Build one event, or an iterator of them, with the shared fields filled in."""

        return make(
            self.response_id,
            self.created,
            self._config.model_id,
            *args,
            include_hipengine=self.include_hipengine,
            stream_started_at=self.started_at,
            routing=self.routing,
            **fields,
        )

    async def kv_pool(self) -> Mapping[str, float] | None:
        """The pool state reported by the closing events, read once."""

        if self.include_hipengine and self._kv_pool is None:
            self._kv_pool = await _kv_pool_stream_payload_async(self.engine)
        return self._kv_pool

    def generation_finished(self) -> None:
        """Later failures are the server's: the request already generated."""

        self._generated = True

    def answered(self, usage: Mapping[str, Any]) -> None:
        self.generation_finished()
        self._usage = usage
        self._lifecycle.outcome.answered(usage)

    async def log_answer(self, last_chunk: GenerationStreamChunk | None) -> None:
        """Log an answer that was streamed live."""

        if self._config.info:
            _log_request_info(
                config=self._config,
                request=self._request,
                usage=self._usage,
                timing=_stream_timing_summary(
                    self.started_at,
                    usage=self._usage,
                    backend_timing=stream_chunk_backend_timing(last_chunk),
                ),
                kv_pool=await _kv_pool_stream_payload_async(self.engine),
                kv_request_bytes=_telemetry_kv_request_bytes(
                    None if last_chunk is None else last_chunk.telemetry
                ),
            )

    def respond(self, answer: AsyncGenerator[str, None]) -> StreamingResponse:
        """Hand the request over to a response that streams ``answer``."""

        self._lifecycle.hand_over()
        return _OwnedStreamingResponse(self._events(answer), self._lifecycle)

    async def _events(self, answer: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
        """Yield the whole response, and end the request however it ends.

        A client that hangs up reaches the server as a cancelled task or, while
        an event is being sent, as a closed iterator.
        """

        try:
            try:
                async for event in answer:
                    yield event
                if self._usage is not None and _stream_include_usage(self._request):
                    yield self.event(self._surface.usage, self._usage, kv_pool=await self.kv_pool())
            except Exception as exc:
                async for event in self._failure_events(exc):
                    yield event
            # Before the last event: a client may read the metrics, or continue
            # its session, as soon as it sees it.
            self._lifecycle.outcome.ended()
            await self._lifecycle.end()
            yield _DONE
        except (asyncio.CancelledError, GeneratorExit):
            await self._lifecycle.cancel()
            raise
        finally:
            await answer.aclose()

    def _delivered_text(self) -> list[str]:
        return ["".join(row) for row in self.text]

    async def _failure_events(self, exc: Exception) -> AsyncIterator[str]:
        error, partial_usage = await self._failures.report_stream(
            exc,
            endpoint=f"POST {self._surface.path} stream",
            requested_model=self._request.model,
            raw_request=self._raw_request,
            request_at_fault=not self._generated,
            generated_text=self.text[0] if len(self.text) == 1 else self._delivered_text(),
        )
        await self._lifecycle.failed(error)
        if partial_usage and _stream_include_usage(self._request):
            # A cancelled stream still reports what it delivered, so a client
            # can detect the truncation and account for the tokens it saw.
            delivered = _usage(self.engine, self.prompts, self._delivered_text())
            yield self.event(self._surface.usage, delivered)
        yield self.event(
            self._surface.error,
            error.message,
            status_code=error.status_code,
            code=error.code,
            param=error.param,
            error_type=error.error_type,
            finish_details=error.finish_details,
            extra=error.extra,
        )


def live_row_usage(
    engine: Any,
    prompts: Sequence[PromptInput],
    text: str,
    detail: GenerationOutput | None,
) -> dict[str, Any]:
    """Count one live row from the engine's own totals where it reports them."""

    details = None if detail is None else (detail,)
    usage = _usage(engine, prompts, [text], details=details, prefer_telemetry_counts=True)
    reasoning = _split_reasoning(
        text, initially_open=_reasoning_initially_open_for_prompt(engine, prompts[0]),
    ).reasoning_content
    _set_reasoning_usage(usage, getattr(engine, "count_tokens", None), [reasoning], (detail,))
    return usage


def live_route_metadata(
    live: LiveGeneration, detail: GenerationOutput | None,
) -> dict[str, Any]:
    """What a live row's route really ran."""

    dispatch = live.admitted.dispatch
    return _stream_speculative_mtp_metadata(
        dispatch.route, detail, route_decision=dispatch.decision, mtp_dispatch=live.receipt,
    )
