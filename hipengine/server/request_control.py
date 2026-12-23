"""Deadlines, cancellation and disconnects around blocking engine work."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from anyio import CancelScope
from fastapi import Request

from hipengine.generation import FinishDetails, GenerationCancellationToken, GenerationOutput
from hipengine.server.config import ServerConfig
from hipengine.server.error_payloads import (
    _deadline_exceeded_error,
    _record_openai_error,
    _request_cancelled_error,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.metrics import _ServerMetrics
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.stream_bridge import StreamBridgePool


@dataclass(frozen=True)
class _RequestControl:
    """Server-side cancellation/deadline state for one HTTP generation."""

    deadline_at: float | None = None
    disconnected: Callable[[], Awaitable[bool]] | None = None
    poll_interval_s: float = 0.01
    cancellation_token: GenerationCancellationToken = field(default_factory=GenerationCancellationToken)


class _RequestOutcome:
    """How one generation request ended. It is counted once, by whoever sees the end.

    A complete answer is not yet a completed request: building or sending the
    response can still fail. ``answered`` notes the answer, ``ended`` counts it
    once the response is over, and ``failed`` counts a failure in between.
    """

    def __init__(self, metrics: _ServerMetrics) -> None:
        self._metrics = metrics
        self._usage: Mapping[str, Any] | None = None
        self._counted = False

    @property
    def is_answered(self) -> bool:
        return self._usage is not None

    def answered(self, usage: Mapping[str, Any]) -> None:
        self._usage = usage

    def ended(self) -> None:
        if self._usage is not None and not self._counted:
            self._counted = True
            self._metrics.record_success(self._usage)

    def failed(self, error: OpenAIHTTPError | None = None) -> None:
        """Count a failure; without ``error``, one that has no answer yet."""

        if self._counted:
            return
        self._counted = True
        if error is None:
            self._metrics.record_failure()
        else:
            _record_openai_error(self._metrics, error)


def _request_outcome(request: Request, metrics: _ServerMetrics) -> _RequestOutcome:
    """The request's one outcome, shared by its endpoint, stream and error handlers."""

    outcome = getattr(request.state, "hipengine_outcome", None)
    if outcome is None:
        outcome = request.state.hipengine_outcome = _RequestOutcome(metrics)
    return outcome


_STREAM_DONE = object()
_STREAM_BRIDGE_POOL = StreamBridgePool()


def _request_deadline_at(config: ServerConfig, request: CompletionRequest | ChatCompletionRequest) -> float | None:
    timeout_ms = request.timeout_ms if request.timeout_ms is not None else config.request_timeout_ms
    if timeout_ms is None or float(timeout_ms) <= 0.0:
        return None
    return time.perf_counter() + float(timeout_ms) / 1000.0


def _request_control(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    raw_request: Request | None = None,
) -> _RequestControl:
    disconnected: Callable[[], Awaitable[bool]] | None = None
    if raw_request is not None:

        async def is_disconnected() -> bool:
            try:
                return bool(await raw_request.is_disconnected())
            except Exception:
                return False

        disconnected = is_disconnected
    return _RequestControl(deadline_at=_request_deadline_at(config, request), disconnected=disconnected)


async def _raise_for_request_control(control: _RequestControl) -> None:
    if control.deadline_at is not None and float(control.deadline_at) - time.perf_counter() <= 0.0:
        control.cancellation_token.cancel(FinishDetails(reason="deadline_exceeded", deadline_exceeded=True))
        raise _deadline_exceeded_error()
    if control.disconnected is not None and await control.disconnected():
        control.cancellation_token.cancel(FinishDetails(reason="cancelled", cancelled=True))
        raise _request_cancelled_error()


def _request_control_poll_interval(control: _RequestControl) -> float:
    interval = max(0.001, float(control.poll_interval_s))
    if control.deadline_at is None:
        return interval
    remaining = float(control.deadline_at) - time.perf_counter()
    if remaining <= 0.0:
        return 0.0
    return min(interval, remaining)


async def _await_controlled_task_exit(task: asyncio.Task[Any], *, timeout_s: float = 5.0) -> None:
    """Wait for one controlled child to acknowledge cancellation, then force it."""

    # Starlette cancels response bodies through an AnyIO cancel scope. AnyIO's
    # level cancellation would otherwise interrupt every cleanup await again,
    # leaving ``__anext__`` live when the iterator wrapper calls ``aclose()``.
    with CancelScope(shield=True):
        done, _pending = await asyncio.wait({task}, timeout=max(0.0, float(timeout_s)))
        if task not in done:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _await_with_request_control(awaitable, control: _RequestControl | None = None):
    if control is None:
        return await awaitable
    if control.deadline_at is None and control.disconnected is None:
        # Active StreamingResponse bodies deliberately leave request polling to
        # Starlette. Shield the in-flight child so Starlette's caller
        # cancellation can become a cooperative row-token signal first.
        task = asyncio.ensure_future(awaitable)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            control.cancellation_token.cancel(FinishDetails(reason="cancelled", cancelled=True))
            await _await_controlled_task_exit(task)
            raise
    try:
        await _raise_for_request_control(control)
    except OpenAIHTTPError:
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        raise
    task = asyncio.ensure_future(awaitable)
    try:
        while True:
            done, _pending = await asyncio.wait({task}, timeout=_request_control_poll_interval(control))
            if task in done:
                return await task
            await _raise_for_request_control(control)
    except OpenAIHTTPError:
        # The control token is already tripped. Give controlled generation a
        # bounded opportunity to acknowledge it and reclaim its own row before
        # forcing task cancellation; abrupt ``__anext__`` cancellation closes
        # the generator and can interfere with concurrently subscribed rows.
        await _await_controlled_task_exit(task)
        raise
    except asyncio.CancelledError:
        # ASGI servers cancel the response task when a streaming client closes
        # its socket. Signal only this row, then let the child acknowledge and
        # unwind before the iterator wrapper calls ``aclose()``. This avoids an
        # abrupt ``__anext__`` cancellation propagating into peer subscriptions.
        control.cancellation_token.cancel(FinishDetails(reason="cancelled", cancelled=True))
        await _await_controlled_task_exit(task)
        raise


async def _iterate_with_request_control(
    iterator: AsyncIterator[str],
    control: _RequestControl | None = None,
) -> AsyncIterator[str]:
    async_iterator = iterator.__aiter__()
    try:
        while True:
            try:
                item = await _await_with_request_control(async_iterator.__anext__(), control)
            except StopAsyncIteration:
                break
            yield item
    finally:
        closer = getattr(async_iterator, "aclose", None)
        if callable(closer):
            await closer()


def _deadline_detail_from_outputs(details: Sequence[GenerationOutput]) -> FinishDetails | None:
    for item in details:
        finish = item.finish_details
        if finish is not None and finish.deadline_exceeded:
            return finish
    return None


def _engine_call_is_blocking(engine: Any) -> bool:
    """Whether engine control calls must be moved off the event loop thread.

    ``EngineService`` runs the engine on one driver thread, so a control command
    (tokenizing, counting tokens, preparing a context, reading a live snapshot)
    waits behind whatever that thread is doing: a context prepare that grows the
    KV pool and captures graphs, or one prefill tick of a large prompt. Waiting on
    the event loop thread stops the server from doing anything else - SSE deltas
    are no longer flushed, so a client sees its tokens arrive in one burst after
    the wait, and health checks, cancellation, and other requests queue behind it.
    """

    return callable(getattr(engine, "tokenize", None)) or callable(
        getattr(engine, "count_tokens", None)
    )
