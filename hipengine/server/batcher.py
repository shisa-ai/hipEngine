"""The generation queue: grouping, dispatch and per-request completion."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from typing import Any

from starlette.concurrency import run_in_threadpool

from hipengine import SamplingParams
from hipengine.generation import (
    FinishDetails,
    GenerationAdmissionRejected,
    GenerationCancellationToken,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
    GenerationOutput,
    GenerationStreamChunk,
    PromptInput,
)
from hipengine.generation.registry import normalize_prompt_input
from hipengine.server.engine_calls import (
    _backend_generation_group_shape,
    _backend_scheduler_token_chunks,
    _coerce_generation_output,
    _coerce_generation_stream_chunk,
    _copy_scheduler_token_chunks,
    _generate_detailed,
    _generate_speculative_detailed,
    _generate_speculative_mtp_detailed,
    _stream_engine_many,
    _stream_engine_text,
)
from hipengine.server.engine_probes import (
    _engine_supports_controlled_streaming,
    _engine_supports_independent_generation,
    _engine_supports_stream_many,
)
from hipengine.server.error_payloads import (
    _execution_failed_error,
    _generation_admission_http_error,
    _speculation_refused_http_error,
)
from hipengine.server.errors import OpenAIHTTPError, SpeculationRefused
from hipengine.server.mtp_accounting import _mtp_execution_accounting
from hipengine.server.request_control import _STREAM_DONE
from hipengine.server.speculation_intent import SpeculationIntent
from hipengine.server.speculation_routing import (
    _DispatchRoute,
    _MTPCircuitBreaker,
    _MTPDispatch,
    _SPECULATIVE_MTP_AUTO_ROUTE,
    _SPECULATIVE_MTP_BATCH_ROUTE,
    _SPECULATIVE_MTP_DEFAULT_ROUTE,
    _SPECULATIVE_PROVIDER_ROUTE,
    _available_dispatch,
    _realized_group_dispatch,
)


# Solo-idle batch dispatch slice for the arrival-aware generation window.
_SOLO_DISPATCH_SLICE_SECONDS = 0.002


@dataclass(frozen=True)
class _GeneratedBatch:
    outputs: list[str]
    usage: dict[str, int]
    details: list[GenerationOutput]
    prepared_prompts: tuple[PromptInput, ...] = ()
    mtp_dispatch: _MTPDispatch | None = None
    scheduler_token_chunks: list[dict[str, Any]] | None = None
    generation_shape: dict[str, Any] | None = None


@dataclass(frozen=True)
class _QueuedBatchResult:
    outputs: list[Any]
    scheduler_token_chunks: list[dict[str, Any]] | None = None
    backend_groups: tuple[dict[str, Any], ...] = ()
    generation_shape: dict[str, Any] | None = None
    mtp_dispatch: _MTPDispatch | None = None


@dataclass
class _QueuedGeneration:
    prompts: tuple[PromptInput, ...]
    sampling: SamplingParams
    future: asyncio.Future[Any] | None = None
    stream_queue: asyncio.Queue[object] | None = None
    detailed: bool = False
    include_batch_metadata: bool = False
    route: str = _SPECULATIVE_MTP_DEFAULT_ROUTE
    route_decision: dict[str, Any] | None = None
    # Required beside a speculative route: a default would answer for the client.
    intent: SpeculationIntent | None = None
    thinking_policy: str | None = None
    mtp_dispatch: _MTPDispatch | None = None
    cancelled: bool = False
    finished: bool = False
    producer_task: asyncio.Task[None] | None = None

    def __post_init__(self) -> None:
        if self.intent is None:
            if self.route != _SPECULATIVE_MTP_DEFAULT_ROUTE or self.route_decision is not None:
                raise ValueError(f"route {self.route!r} needs the intent of the request it was chosen for")
            self.intent = SpeculationIntent()

    @property
    def dispatch(self) -> _DispatchRoute:
        return _DispatchRoute(self.route, self.route_decision, self.intent)

    @dispatch.setter
    def dispatch(self, value: _DispatchRoute) -> None:
        self.route, self.route_decision = value.route, value.decision


class _CompositeGenerationCancellationToken:
    """Cancellation view that trips only when every grouped request is gone.

    Coalesced requests share one backend call, but one disconnected client must
    not abort unrelated rows in that call.  Until the model runners consume
    row-scoped cancellation tokens and can reclaim individual slots, a
    cancelled member is allowed to finish as discarded work; the shared call
    is cancelled once no live member remains.
    """

    def __init__(self, tokens: Sequence[GenerationCancellationToken]) -> None:
        self._tokens = tuple(tokens)

    @property
    def cancelled(self) -> bool:
        return bool(self._tokens) and all(bool(token.cancelled) for token in self._tokens)

    @property
    def cancel_requested(self) -> bool:
        """Mirror ``cancelled`` so a shared call keeps the single-token contract.

        Every generation path may probe ``cancel_requested``; the composite has
        to answer it instead of raising inside the driver tick, where an
        unexpected exception tears the resident engine down.
        """

        return self.cancelled

    @property
    def finish_details(self) -> FinishDetails:
        for token in self._tokens:
            if token.cancelled:
                return token.finish_details
        return FinishDetails(reason="cancelled", cancelled=True)

    def cancel(self, finish_details: FinishDetails | None = None) -> None:
        for token in self._tokens:
            token.cancel(finish_details)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise GenerationCancelled(self.finish_details)


class _GenerationBatcher:
    """Coalesce compatible HTTP generations into prompt-list calls."""

    def __init__(
        self,
        *,
        engine_factory: Callable[[], Any],
        batch_window_seconds: float,
        max_queue_size: int | None = None,
        max_active_requests: int | None = None,
        route_max_active_requests: Mapping[str, int] | None = None,
        retry_after_seconds: int = 1,
        stream_queue_max_chunks: int = 16,
        mtp_circuit_breaker: _MTPCircuitBreaker | None = None,
    ) -> None:
        self._engine_factory = engine_factory
        self._batch_window_seconds = max(0.0, float(batch_window_seconds))
        self._max_queue_size = None if max_queue_size is None else int(max_queue_size)
        if self._max_queue_size is not None and self._max_queue_size < 1:
            raise ValueError("max_queue_size must be positive when set")
        self._max_active_requests = None if max_active_requests is None else int(max_active_requests)
        if self._max_active_requests is not None and self._max_active_requests < 1:
            raise ValueError("max_active_requests must be positive when set")
        self._route_max_active_requests: dict[str, int] = {}
        for route, limit in dict(route_max_active_requests or {}).items():
            route_limit = int(limit)
            if route_limit < 1:
                raise ValueError("route max_active_requests limits must be positive")
            self._route_max_active_requests[str(route)] = route_limit
        self._retry_after_seconds = max(1, int(retry_after_seconds))
        self._stream_queue_max_chunks = int(stream_queue_max_chunks)
        self._mtp_circuit_breaker = mtp_circuit_breaker
        if self._stream_queue_max_chunks < 2:
            raise ValueError("stream_queue_max_chunks must be at least 2")
        self._queue: deque[_QueuedGeneration] = deque()
        self._worker: asyncio.Task[None] | None = None
        # The deferred startup smoke task, while it runs. See after_startup_smoke.
        self.startup_smoke: asyncio.Task[None] | None = None
        # The stage that failed after readiness, once a deferred check fails.
        self.startup_failed_stage: str | None = None
        self._startup_waiters = 0
        self._stream_tasks: set[asyncio.Task[None]] = set()
        self._independent_tasks: set[asyncio.Task[None]] = set()
        self._stream_items: dict[int, _QueuedGeneration] = {}
        self._active_items: dict[int, _QueuedGeneration] = {}
        self._active_requests = 0
        self._accepting = True

    def queue_depth(self) -> int:
        """Requests waiting to run, including those held behind startup smoke."""

        return len(self._queue) + self._startup_waiters

    def max_queue_size(self) -> int | None:
        return self._max_queue_size

    def active_requests(self) -> int:
        return self._active_requests

    def max_active_requests(self) -> int | None:
        return self._max_active_requests

    def active(self) -> bool:
        worker_active = self._worker is not None and not self._worker.done()
        producers = (*self._stream_tasks, *self._independent_tasks)
        return worker_active or any(not task.done() for task in producers)

    def stream_queue_max_chunks(self) -> int:
        return self._stream_queue_max_chunks

    def stream_queue_depths(self) -> tuple[int, ...]:
        items = [*self._queue, *self._stream_items.values()]
        queues = {
            id(item.stream_queue): item.stream_queue
            for item in items
            if item.stream_queue is not None
        }
        return tuple(queue.qsize() for queue in queues.values())

    def _route_request_cap(self, route: str) -> int | None:
        route_name = str(route)
        limit = self._max_active_requests
        route_limit = self._route_max_active_requests.get(route_name)
        if route_name == _SPECULATIVE_MTP_BATCH_ROUTE:
            # The physical MTP width is capability-owned: a resident adapter
            # publishes its certified bound; engines without one retain the
            # registered GGUF fallback constant.
            registered_limit = getattr(
                self._engine_factory(),
                "server_mtp_batch_max_active_requests",
                None,
            )
            if registered_limit is not None:
                route_limit = int(registered_limit)
                if route_limit < 1:
                    raise ValueError(
                        "server_mtp_batch_max_active_requests must be positive"
                    )
        if route_name in {
            _SPECULATIVE_MTP_DEFAULT_ROUTE,
            _SPECULATIVE_MTP_AUTO_ROUTE,
        }:
            # Automatic requests must reach their normal AR group width before
            # static evidence decides MTP or pure K0. Explicit MTP stays bounded
            # by its registered physical owner.
            engine = self._engine_factory()
            independent = _engine_supports_independent_generation(engine)
            if independent:
                route_limit = None
            registered_limit = (
                None
                if independent
                else getattr(engine, "server_plain_ar_max_active_requests", None)
            )
            if registered_limit is not None:
                route_limit = int(registered_limit)
                if route_limit < 1:
                    raise ValueError(
                        "server_plain_ar_max_active_requests must be positive"
                    )
        if route_limit is not None:
            limit = route_limit if limit is None else min(limit, route_limit)
        return limit

    def _group_has_capacity(self, group: Sequence[_QueuedGeneration]) -> bool:
        limit = self._route_request_cap(group[0].route) if group else self._max_active_requests
        return limit is None or len(group) < limit

    def _group_key(
        self, item: _QueuedGeneration, *, shared_call: bool = True,
    ) -> tuple[str, tuple[Any, ...]]:
        """What two requests must share to be dispatched together.

        A shared call runs every row on the first request's sampling. A ready
        cohort instead submits each request with its own.
        """

        return (
            str(item.route),
            (
                *item.dispatch.group_key(item.prompts, self._mtp_circuit_breaker),
                _sampling_key(
                    item.sampling,
                    ignore=(
                        _COMPOSED_SAMPLING_FIELDS
                        if shared_call
                        else _COHORT_OWN_SAMPLING_FIELDS
                    ),
                ),
                # The thinking policy decides what the MTP dispatch does with
                # this request's sampler-level budget, and it is not visible in
                # the sampling params: the request path leaves them untouched and
                # the dispatch applies the policy. Two requests that differ only
                # in policy are therefore not interchangeable, and coalescing
                # them would apply one policy's answer to both.
                item.thinking_policy,
            ),
        )

    @staticmethod
    def _sampling_for_group(group: Sequence[_QueuedGeneration]) -> SamplingParams:
        sampling = group[0].sampling
        if len(group) <= 1:
            return sampling
        tokens = [
            item.sampling.cancellation_token
            for item in group
            if item.sampling.cancellation_token is not None
        ]
        unique_tokens = tuple(dict.fromkeys(tokens))
        if len(unique_tokens) <= 1:
            return sampling
        return replace(
            sampling,
            cancellation_token=_CompositeGenerationCancellationToken(unique_tokens),
        )

    def _raise_if_full(self, *, error_extra: Mapping[str, Any] | None = None) -> None:
        if not self._accepting:
            raise OpenAIHTTPError(
                429,
                "generation engine is draining",
                error_type="rate_limit_error",
                code="engine_busy",
                extra=error_extra,
                headers={"Retry-After": str(self._retry_after_seconds)},
            )
        if self._max_queue_size is None or self._is_startup_smoke():
            # Held clients count against the bound; they must not make the
            # smoke they wait for fail as queue-full.
            return
        if self.queue_depth() < self._max_queue_size:
            return
        raise OpenAIHTTPError(
            429,
            "generation queue is full",
            error_type="rate_limit_error",
            code="engine_busy",
            extra=error_extra,
            headers={"Retry-After": str(self._retry_after_seconds)},
        )

    def _is_startup_smoke(self) -> bool:
        return self.startup_smoke is not None and asyncio.current_task() is self.startup_smoke

    async def after_startup_smoke(
        self, *, error_extra: Mapping[str, Any] | None = None
    ) -> None:
        """Hold client work until the deferred startup smoke requests finish.

        Readiness is published before they run. A client request admitted beside
        them would share decode batches with an internal prompt, so its greedy
        output would differ from the same request sent a few seconds later.

        Held requests count toward the queue depth and its bound. If a deferred
        check failed, the server is no longer ready and the request is refused.
        """

        if self._is_startup_smoke():
            return
        smoke = self.startup_smoke
        if smoke is not None and not smoke.done():
            self._raise_if_full(error_extra=error_extra)
            self._startup_waiters += 1
            try:
                await asyncio.wait((smoke,))
            finally:
                self._startup_waiters -= 1
        if self.startup_failed_stage is not None:
            raise OpenAIHTTPError(
                503,
                f"startup {self.startup_failed_stage} failed after readiness; see /ready",
                error_type="server_error",
                code="startup_failed",
                extra=error_extra,
            )

    async def submit(
        self,
        prompts: Sequence[PromptInput],
        sampling: SamplingParams,
        *,
        detailed: bool = False,
        include_batch_metadata: bool = False,
        route: str = _SPECULATIVE_MTP_DEFAULT_ROUTE,
        route_decision: Mapping[str, Any] | None = None,
        intent: SpeculationIntent | None = None,
        thinking_policy: str | None = None,
        error_extra: Mapping[str, Any] | None = None,
    ) -> list[Any] | _QueuedBatchResult:
        prompt_tuple = tuple(normalize_prompt_input(prompt) for prompt in prompts)
        loop = asyncio.get_running_loop()
        await self.after_startup_smoke(error_extra=error_extra)
        future: asyncio.Future[Any] = loop.create_future()
        self._raise_if_full(error_extra=error_extra)
        self._queue.append(
            _QueuedGeneration(
                prompts=prompt_tuple,
                sampling=sampling,
                future=future,
                detailed=bool(detailed),
                include_batch_metadata=bool(include_batch_metadata),
                route=str(route),
                route_decision=(
                    None if route_decision is None else deepcopy(dict(route_decision))
                ),
                intent=intent,
                thinking_policy=None if thinking_policy is None else str(thinking_policy),
            )
        )
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(self._run())
        try:
            return await future
        except SpeculationRefused as exc:
            raise _speculation_refused_http_error(exc) from exc
        except GenerationAdmissionRejected as exc:
            raise _generation_admission_http_error(
                exc,
                retry_after_seconds=self._retry_after_seconds,
                error_extra=error_extra,
            ) from exc

    async def stream(
        self,
        prompts: Sequence[PromptInput],
        sampling: SamplingParams,
        *,
        route: str = _SPECULATIVE_MTP_DEFAULT_ROUTE,
        route_decision: Mapping[str, Any] | None = None,
        intent: SpeculationIntent | None = None,
        thinking_policy: str | None = None,
        mtp_dispatch: _MTPDispatch | None = None,
        error_extra: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[GenerationStreamChunk]:
        """Yield generated stream chunks through a per-request queue owned by the batcher."""

        prompt_tuple = tuple(normalize_prompt_input(prompt) for prompt in prompts)
        loop = asyncio.get_running_loop()
        await self.after_startup_smoke(error_extra=error_extra)
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=self._stream_queue_max_chunks)
        self._raise_if_full(error_extra=error_extra)
        item = _QueuedGeneration(
            prompts=prompt_tuple,
            sampling=sampling,
            stream_queue=queue,
            # A stream coalesced into a buffered call still needs per-row
            # telemetry, token IDs and finish details, not just the text.
            detailed=True,
            mtp_dispatch=mtp_dispatch,
            route=str(route),
            route_decision=(
                None if route_decision is None else deepcopy(dict(route_decision))
            ),
            intent=intent,
            thinking_policy=None if thinking_policy is None else str(thinking_policy),
        )
        self._queue.append(item)
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(self._run())
        try:
            while True:
                event = await queue.get()
                if event is _STREAM_DONE:
                    break
                if isinstance(event, GenerationAdmissionRejected):
                    raise _generation_admission_http_error(
                        event,
                        retry_after_seconds=self._retry_after_seconds,
                        error_extra=error_extra,
                    ) from event
                if isinstance(event, SpeculationRefused):
                    raise _speculation_refused_http_error(event) from event
                if isinstance(event, BaseException):
                    raise event
                yield event
        finally:
            if not item.finished:
                _cancel_queued_generation(item, reason="disconnect")
                # The client no longer consumes this queue.  Release a producer
                # blocked on backpressure, then let the backend observe its
                # cooperative cancellation token before closing its iterator.
                # Cancelling the producer task here can race a synchronous
                # generator still executing in a worker thread and raise
                # ``aclose(): asynchronous generator is already running``.
                while not queue.empty():
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                producer = item.producer_task
                if producer is not None and producer is not asyncio.current_task() and not producer.done():
                    with suppress(asyncio.CancelledError):
                        await producer

    async def _run(self) -> None:
        try:
            if self._batch_window_seconds > 0.0:
                # Arrival-aware window: a solo submission on an idle engine
                # dispatches after one short slice instead of paying the full
                # window (measured 2026-08-29: the fixed 50 ms window was the
                # largest single slice of C1 request latency, and no second
                # submission can join an idle solo batch). Two or more queued
                # submissions, or a busy engine, still honor the full window
                # so concurrent-arrival batching behavior is unchanged.
                solo_slice = min(
                    _SOLO_DISPATCH_SLICE_SECONDS, self._batch_window_seconds
                )
                await asyncio.sleep(solo_slice)
                if not (
                    len(self._queue) <= 1 and self._active_requests == 0
                ):
                    remaining = self._batch_window_seconds - solo_slice
                    if remaining > 0.0:
                        await asyncio.sleep(remaining)
            while self._queue:
                first = self._queue.popleft()
                if _retire_if_cancelled(first):
                    continue
                # Items popped but not yet re-queued or finished. If anything
                # below raises (route-cap resolution, admission planning,
                # dispatch), finish them with the exception before letting the
                # worker die, or their futures never resolve and requests hang
                # for the full client timeout (observed as the K4 1200 s/3000 s
                # hangs: a ValueError from lazy adapter construction escaped
                # here and orphaned the queued items).
                in_flight: list[_QueuedGeneration] = [first]
                try:
                    await self._dispatch_queued_item(first, in_flight)
                except BaseException as exc:
                    for item in in_flight:
                        self._release_independent_item(item)
                        _finish_queued_generation(item, exception=exc)
                    raise
            else:
                if self._batch_window_seconds > 0.0:
                    await asyncio.sleep(0.0)
        finally:
            self._worker = None
            if self._queue:
                self._worker = asyncio.create_task(self._run())

    async def _dispatch_queued_item(
        self,
        first: _QueuedGeneration,
        in_flight: list[_QueuedGeneration],
    ) -> None:
        """Dispatch one popped queue item; track popped-not-finished items.

        ``in_flight`` is owned by the caller's exception handler: every item
        left in it when this coroutine raises is finished with the exception
        so no queued request can outlive the worker silently.
        """

        engine = self._engine_factory()
        if first.stream_queue is None and _engine_supports_independent_generation(engine):
            for item in (first, *self._queue):
                if item.stream_queue is None:
                    item.dispatch = item.dispatch.settled(
                        item.sampling, group_rows=len(item.prompts), engine=engine,
                    )
        if first.stream_queue is not None:
            if _engine_supports_controlled_streaming(engine):
                active_limit = self._route_request_cap(first.route)
                if (
                    active_limit is not None
                    and self._active_requests >= active_limit
                ):
                    self._queue.appendleft(first)
                    in_flight.clear()
                    await self._wait_for_capacity()
                    return
                self._launch_controlled_stream(first, engine)
                return
        elif (
            first.dispatch.launches_independently
            and _engine_supports_independent_generation(engine)
        ):
            active_limit = self._route_request_cap(first.route)
            child_rows = len(first.prompts)
            if active_limit is not None and child_rows > active_limit:
                _finish_queued_generation(
                    first,
                    exception=GenerationAdmissionRejected(
                        "independent child group exceeds the resident request limit",
                        resource="resident_child_limit",
                        requested_units=child_rows,
                        current_units=self._active_requests,
                        capacity_units=active_limit,
                    ),
                )
                in_flight.clear()
                return
            if active_limit is not None and self._active_requests + child_rows > active_limit:
                self._queue.appendleft(first)
                in_flight.clear()
                await self._wait_for_capacity()
                return
            if not first.dispatch.joins_ar_cohort:
                # Each client keeps its sampling/control state. The resident
                # service owns physical MTP grouping; waiting for a whole HTTP
                # call here prevents other clients from ever reaching it.
                # The ready-cohort API below is AR-only, so MTP uses its own
                # normal submission path instead.
                self._launch_independent_generation(first)
                return
            submit_ready = getattr(
                engine,
                "submit_independent_batches_detailed",
                None,
            )
            if not callable(submit_ready):
                self._launch_independent_generation(first)
                return
            key = self._group_key(first, shared_call=False)
            ready_group = [first]
            ready_rows = child_rows
            capacity = (
                None
                if active_limit is None
                else active_limit - self._active_requests
            )
            deferred: deque[_QueuedGeneration] = deque()
            while self._queue:
                item = self._queue.popleft()
                if _retire_if_cancelled(item):
                    continue
                in_flight.append(item)
                item_rows = len(item.prompts)
                fits = capacity is None or ready_rows + item_rows <= capacity
                if self._group_key(item, shared_call=False) == key and fits:
                    ready_group.append(item)
                    ready_rows += item_rows
                else:
                    deferred.append(item)
            self._queue.extendleft(reversed(deferred))
            for item in deferred:
                in_flight.remove(item)
            in_flight.clear()
            in_flight.extend(ready_group)
            self._launch_independent_group(ready_group, engine)
            return
        key = self._group_key(first)
        group = [first]
        deferred: deque[_QueuedGeneration] = deque()
        while self._queue:
            item = self._queue.popleft()
            if _retire_if_cancelled(item):
                continue
            in_flight.append(item)
            if self._group_key(item) == key and self._group_has_capacity(group):
                group.append(item)
            else:
                deferred.append(item)
        self._queue.extendleft(reversed(deferred))
        for item in deferred:
            in_flight.remove(item)
        in_flight.clear()
        in_flight.extend(group)
        await self._run_group(group)
        if self._queue and self._batch_window_seconds > 0.0:
            await asyncio.sleep(self._batch_window_seconds)

    async def _wait_for_capacity(self) -> None:
        """Wait for any producer: streams and buffered calls share one limit.

        A finished task stays in its set until the callback that releases its
        capacity has run, and waiting on it lets that callback run.
        """

        producers = (*self._stream_tasks, *self._independent_tasks)
        if not producers:  # pragma: no cover - defensive invariant
            raise RuntimeError("generation capacity is full without an active producer")
        await asyncio.wait(producers, return_when=asyncio.FIRST_COMPLETED)

    def _launch_controlled_stream(self, item: _QueuedGeneration, engine: Any) -> None:
        self._active_requests += 1
        self._active_items[id(item)] = item
        task = asyncio.create_task(self._run_controlled_stream(item, engine))
        item.producer_task = task
        self._stream_tasks.add(task)
        self._stream_items[id(item)] = item

        def finished(done: asyncio.Task[None]) -> None:
            self._release_controlled_stream(item)
            self._stream_tasks.discard(done)
            self._stream_items.pop(id(item), None)

        task.add_done_callback(finished)

    def _release_controlled_stream(self, item: _QueuedGeneration) -> None:
        if self._active_items.pop(id(item), None) is not None:
            self._active_requests = max(0, self._active_requests - 1)

    def _launch_independent_generation(self, item: _QueuedGeneration) -> None:
        child_rows = len(item.prompts)
        self._active_requests += child_rows
        self._active_items[id(item)] = item
        task = asyncio.create_task(self._run_group((item,), manage_active=False))
        item.producer_task = task
        self._independent_tasks.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            if self._active_items.pop(id(item), None) is not None:
                self._active_requests = max(0, self._active_requests - child_rows)
            self._independent_tasks.discard(done)

        task.add_done_callback(finished)

    def _launch_independent_group(
        self,
        group: Sequence[_QueuedGeneration],
        engine: Any,
    ) -> None:
        if not group:
            return
        for item in group:
            self._active_requests += len(item.prompts)
            self._active_items[id(item)] = item
        task = asyncio.create_task(self._run_independent_group(tuple(group), engine))
        for item in group:
            item.producer_task = task
        self._independent_tasks.add(task)
        task.add_done_callback(self._independent_tasks.discard)

    def _release_independent_item(self, item: _QueuedGeneration) -> None:
        if self._active_items.pop(id(item), None) is not None:
            self._active_requests = max(0, self._active_requests - len(item.prompts))

    async def _run_independent_group(
        self,
        group: tuple[_QueuedGeneration, ...],
        engine: Any,
    ) -> None:
        submit = getattr(engine, "submit_independent_batches_detailed")
        batches = tuple((item.prompts, item.sampling) for item in group)
        try:
            handle_groups = tuple(
                tuple(handles)
                for handles in await run_in_threadpool(submit, batches)
            )
            if len(handle_groups) != len(group) or any(
                len(handles) != len(item.prompts)
                for item, handles in zip(group, handle_groups, strict=True)
            ):
                raise RuntimeError(
                    "independent batch submission must return one handle per prompt"
                )
        except Exception as exc:
            for item in group:
                _finish_queued_generation(item, exception=exc)
                self._release_independent_item(item)
            return

        queue_group_id = f"queue-{uuid.uuid4().hex}"
        total_rows = sum(len(item.prompts) for item in group)
        route_cap = self._route_request_cap(group[0].route)

        async def finish_item(
            item_index: int,
            item: _QueuedGeneration,
            handles: tuple[Any, ...],
            prompt_offset: int,
        ) -> None:
            try:
                outputs = list(
                    await asyncio.gather(
                        *(asyncio.to_thread(handle.result) for handle in handles)
                    )
                )
                item_outputs: Sequence[Any] = outputs
                if not item.detailed:
                    item_outputs = [
                        _coerce_generation_output(output).text for output in outputs
                    ]
                if item.include_batch_metadata:
                    backend_groups = (
                        _backend_generation_group_shape(
                            engine,
                            input_rows=total_rows,
                        ),
                    )
                    _finish_queued_generation(
                        item,
                        result=_QueuedBatchResult(
                            outputs=list(item_outputs),
                            scheduler_token_chunks=None,
                            backend_groups=backend_groups,
                            generation_shape=_queue_generation_shape(
                                route=str(item.route),
                                route_cap=route_cap,
                                queue_group_id=queue_group_id,
                                queue_request_count=len(group),
                                queue_prompt_rows=total_rows,
                                item_index=item_index,
                                item_prompt_offset=prompt_offset,
                                item_prompt_rows=len(item.prompts),
                                backend_groups=backend_groups,
                                route_decision=item.route_decision,
                            ),
                        ),
                    )
                else:
                    _finish_queued_generation(item, outputs=item_outputs)
            except Exception as exc:
                _finish_queued_generation(item, exception=exc)
            finally:
                self._release_independent_item(item)

        offsets: list[int] = []
        offset = 0
        for item in group:
            offsets.append(offset)
            offset += len(item.prompts)
        await asyncio.gather(
            *(
                finish_item(index, item, handles, offsets[index])
                for index, (item, handles) in enumerate(
                    zip(group, handle_groups, strict=True)
                )
            )
        )

    def _resolve_stream_dispatch(self, item: _QueuedGeneration, engine: Any) -> None:
        # Availability can change while the prepared request waits in the queue.
        self._set_stream_dispatch(item, _available_dispatch(
            item.dispatch, requested_route=item.route, breaker=self._mtp_circuit_breaker,
            engine=engine, prompts=item.prompts, sampling=item.sampling,
        ))

    @staticmethod
    def _set_stream_dispatch(item: _QueuedGeneration, dispatch: _DispatchRoute) -> None:
        item.dispatch = dispatch
        if item.mtp_dispatch is not None:
            item.mtp_dispatch.stream_route = item.route
            item.mtp_dispatch.stream_decision = item.route_decision

    async def _run_controlled_stream(self, item: _QueuedGeneration, engine: Any) -> None:
        try:
            self._resolve_stream_dispatch(item, engine)
            if len(item.prompts) == 1:
                await self._stream_single(item, engine=engine)
            elif _engine_supports_stream_many(engine):
                await self._stream_many(item, engine=engine)
            else:
                raise NotImplementedError("controlled multi-row streaming is not supported by this generator")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _finish_stream_queued_generation(item, exception=exc)
        finally:
            token = item.sampling.cancellation_token
            if (
                token is not None
                and bool(getattr(token, "cancel_requested", False))
                and not bool(getattr(token, "cancelled", False))
            ):
                drain_cancellations = getattr(engine, "drain_generation_cancellations", None)
                if callable(drain_cancellations):
                    await run_in_threadpool(drain_cancellations)
            self._release_controlled_stream(item)

    async def _run_group(
        self,
        group: Sequence[_QueuedGeneration],
        *,
        manage_active: bool = True,
    ) -> None:
        if not group:
            return
        if manage_active:
            self._active_requests += len(group)
            for item in group:
                self._active_items[id(item)] = item
        try:
            await self._serve_group(group)
        except Exception as exc:
            # Every member ends here at the latest, whatever refused or failed.
            for item in group:
                _finish_queued_generation(item, exception=exc)
        finally:
            if manage_active:
                for item in group:
                    self._active_items.pop(id(item), None)
                self._active_requests = max(0, self._active_requests - len(group))

    async def _serve_group(
        self, group: Sequence[_QueuedGeneration], *, after_split: bool = False,
    ) -> None:
        """Get the group admitted at its actual width, then stream or generate it."""

        engine = self._engine_factory()
        first = group[0]
        stream = None
        if len(group) == 1 and first.stream_queue is not None:
            if len(first.prompts) == 1:
                stream = self._stream_single
            elif _engine_supports_stream_many(engine):
                stream = self._stream_many
            if not after_split:
                # Prepared alone, and still alone: only availability can change.
                self._resolve_stream_dispatch(first, engine)
                if stream is not None:
                    await stream(first, engine=engine)
                    return
        planned = first.dispatch
        receipt = first.mtp_dispatch
        prompts = tuple(prompt for item in group for prompt in item.prompts)
        sampling = self._sampling_for_group(group)
        try:
            dispatch = _realized_group_dispatch(
                planned,
                request_plan=receipt.stream_plan if receipt is not None else None,
                coalesced=len(group) > 1,
                after_split=after_split,
                breaker=self._mtp_circuit_breaker,
                engine=engine,
                prompts=prompts,
                sampling=sampling,
            )
        except SpeculationRefused as exc:
            if not exc.fewer_rows_may_run or len(group) == 1:
                raise
            await self._serve_halves(group)
            return
        if stream is not None:
            self._set_stream_dispatch(first, dispatch)
            await stream(first, engine=engine)
            return
        await self._generate_group(group, prompts, sampling, planned=planned, dispatch=dispatch)

    async def _serve_halves(self, group: Sequence[_QueuedGeneration]) -> None:
        """Serve a group refused at its width as two smaller ones.

        The batcher chose this width, not the clients. Each half is admitted
        again at its own; a request refused alone is still refused, and
        explicit speculation never becomes AR. One half's failure is its own.
        """

        middle = len(group) // 2
        for half in (group[:middle], group[middle:]):
            live = [item for item in half if not _retire_if_cancelled(item)]
            if not live:
                continue
            try:
                await self._serve_group(live, after_split=True)
            except Exception as exc:
                for item in live:
                    _finish_queued_generation(item, exception=exc)

    async def _generate_group(
        self,
        group: Sequence[_QueuedGeneration],
        prompts: tuple[PromptInput, ...],
        sampling: SamplingParams,
        *,
        planned: _DispatchRoute,
        dispatch: _DispatchRoute,
    ) -> None:
        """Run one admitted group and hand each request its rows."""

        queue_group_id = f"queue-{uuid.uuid4().hex}"
        route, route_decision = dispatch.route, dispatch.decision
        route_cap = self._route_request_cap(planned.route)
        batch_result = await self._generate_prompts(
            prompts,
            sampling,
            dispatch=dispatch,
            thinking_policy=group[0].thinking_policy,
        )
        outputs = batch_result.outputs
        # Plain AR and a request already rolled back to AR can share
        # execution, but only the latter owns a substitution reason.
        shared_ar = planned.plain_autoregressive
        end = 0
        for item_index, item in enumerate(group):
            start, end = end, end + len(item.prompts)
            item_outputs: Sequence[Any] = outputs[start:end]
            item_decision = item.route_decision if shared_ar else route_decision
            if item.mtp_dispatch is not None:
                item.mtp_dispatch.stream_route = route
                item.mtp_dispatch.stream_decision = item_decision
                if batch_result.mtp_dispatch is not None:
                    item.mtp_dispatch.policy = batch_result.mtp_dispatch.policy
                    item.mtp_dispatch.controls = batch_result.mtp_dispatch.controls
            if not item.detailed:
                item_outputs = [_coerce_generation_output(output).text for output in item_outputs]
            if item.include_batch_metadata:
                scheduler_token_chunks = (
                    _copy_scheduler_token_chunks(batch_result.scheduler_token_chunks)
                    if len(group) == 1
                    else None
                )
                _finish_queued_generation(
                    item,
                    result=_QueuedBatchResult(
                        outputs=list(item_outputs),
                        scheduler_token_chunks=scheduler_token_chunks,
                        backend_groups=batch_result.backend_groups,
                        mtp_dispatch=batch_result.mtp_dispatch,
                        generation_shape=_queue_generation_shape(
                            route=route,
                            route_cap=route_cap,
                            queue_group_id=queue_group_id,
                            queue_request_count=len(group),
                            queue_prompt_rows=len(prompts),
                            item_index=item_index,
                            item_prompt_offset=start,
                            item_prompt_rows=end - start,
                            backend_groups=batch_result.backend_groups,
                            route_decision=item_decision,
                        ),
                    ),
                )
            else:
                _finish_queued_generation(item, outputs=item_outputs)

    async def _generate_prompts(
        self,
        prompts: tuple[PromptInput, ...],
        sampling: SamplingParams,
        *,
        dispatch: _DispatchRoute,
        thinking_policy: str | None = None,
    ) -> _QueuedBatchResult:
        engine = self._engine_factory()
        receipt = _MTPDispatch()
        route, sampling = dispatch.engine_call(
            sampling, thinking_policy=thinking_policy, receipt=receipt,
        )
        if dispatch.enters_mtp:
            breaker = self._mtp_circuit_breaker
            try:
                raw_outputs = await _generate_speculative_mtp_detailed(engine, prompts, sampling)
            except Exception as exc:
                if breaker is not None:
                    breaker.call_failed(engine, prompts, exc)
                raise
            if breaker is not None:
                breaker.call_succeeded(engine, prompts, raw_outputs)
        elif route == _SPECULATIVE_PROVIDER_ROUTE:
            raw_outputs = await _generate_speculative_detailed(engine, prompts, sampling)
        else:
            raw_outputs = await _generate_detailed(engine, prompts, sampling)
        outputs = list(raw_outputs)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f"generator returned {len(outputs)} outputs for {len(prompts)} prompts"
            )
        return _QueuedBatchResult(
            outputs=outputs,
            mtp_dispatch=receipt if receipt.controls is not None else None,
            scheduler_token_chunks=_backend_scheduler_token_chunks(engine),
            backend_groups=(
                _backend_generation_group_shape(
                    engine,
                    input_rows=len(prompts),
                ),
            ),
        )

    async def _stream_single(self, item: _QueuedGeneration, *, engine: Any | None = None) -> None:
        assert item.stream_queue is not None
        route, sampling = item.dispatch.engine_call(
            item.sampling, thinking_policy=item.thinking_policy, receipt=item.mtp_dispatch,
        )
        if engine is None:
            engine = self._engine_factory()
        breaker = self._mtp_circuit_breaker if item.dispatch.enters_mtp else None
        accounted: Any = None
        try:
            async for chunk in _stream_engine_text(
                engine,
                item.prompts[0],
                sampling,
                route=route,
            ):
                if _queued_generation_cancelled(item):
                    raise GenerationCancelled(_queued_generation_finish_details(item))
                if breaker is not None and _mtp_execution_accounting(chunk) is not None:
                    accounted = chunk  # Counts are cumulative; keep the last.
                await item.stream_queue.put(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if breaker is not None:
                breaker.call_failed(engine, item.prompts, exc)
            await _finish_stream_queued_generation(item, exception=exc)
            return
        if breaker is not None and accounted is not None:
            breaker.call_succeeded(engine, item.prompts, (accounted,))
        await _finish_stream_queued_generation(item)

    async def _stream_many(self, item: _QueuedGeneration, *, engine: Any) -> None:
        assert item.stream_queue is not None
        try:
            async for chunk in _stream_engine_many(engine, item.prompts, item.sampling):
                if _queued_generation_cancelled(item):
                    raise GenerationCancelled(_queued_generation_finish_details(item))
                await item.stream_queue.put(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _finish_stream_queued_generation(item, exception=exc)
            return
        await _finish_stream_queued_generation(item)

    async def shutdown(self, *, grace_seconds: float = 5.0) -> dict[str, Any]:
        """Stop admission, drain active work, then cooperatively force-cancel."""

        grace = max(0.0, float(grace_seconds))
        self._accepting = False
        forced = False
        try:
            await asyncio.wait_for(self._wait_until_idle(), timeout=grace)
        except asyncio.TimeoutError:
            forced = True
            finish_details = FinishDetails(reason="cancelled", cancelled=True)
            error = GenerationCancelled(finish_details)
            queued = tuple(self._queue)
            active = tuple(self._active_items.values())
            self._queue.clear()
            for item in queued:
                _cancel_queued_generation(item, reason="cancel")
                _finish_queued_generation(item, exception=error)
            for item in active:
                _cancel_queued_generation(item, reason="cancel")
                _finish_queued_generation(item, exception=error)
            # Do not cancel the asyncio task awaiting run_in_threadpool: Python
            # cannot cancel its model thread, and engine.close() would race live
            # GPU ownership. Request tokens now force the dense MTP loop to stop
            # at its next safe post-cycle boundary. Wait until that owned work
            # retires before allowing model teardown.
            await self._wait_until_idle()
        return {
            "forced": forced,
            "grace_seconds": grace,
            "active_requests": self._active_requests,
            "queued_requests": len(self._queue),
        }

    async def _wait_until_idle(self) -> None:
        # Poll rather than awaiting producer tasks directly: wait_for() must not
        # cancel a model thread before the force path trips its cooperative token.
        while self._queue or self.active() or self._active_requests:
            await asyncio.sleep(0.001)


def _queued_generation_finish_details(item: _QueuedGeneration) -> FinishDetails:
    token = item.sampling.cancellation_token
    if token is not None and bool(getattr(token, "cancelled", False)):
        return FinishDetails.from_value(getattr(token, "finish_details", None))
    return FinishDetails(reason="cancelled", cancelled=True)


def _cancel_queued_generation(item: _QueuedGeneration, *, reason: str) -> None:
    item.cancelled = True
    token = item.sampling.cancellation_token
    if token is None:
        return
    if reason == "timeout":
        details = FinishDetails(reason="deadline_exceeded", deadline_exceeded=True)
    else:
        details = FinishDetails(reason="cancelled", cancelled=True)
    cancel = getattr(token, "cancel", None)
    if callable(cancel):
        cancel(details)


def _queued_generation_cancelled(item: _QueuedGeneration) -> bool:
    token = item.sampling.cancellation_token
    token_cancelled = token is not None and bool(getattr(token, "cancelled", False))
    return item.cancelled or token_cancelled or (item.future is not None and item.future.cancelled())


def _retire_if_cancelled(item: _QueuedGeneration) -> bool:
    """Whether a cancelled request must be left out of a dispatch; ends it if so.

    Its token can trip while its caller still waits, so dropping it without an
    outcome would leave that caller waiting forever.
    """

    if not _queued_generation_cancelled(item):
        return False
    details = _queued_generation_finish_details(item)
    _finish_queued_generation(
        item,
        exception=(
            GenerationDeadlineExceeded(deadline_at=item.sampling.deadline_at)
            if details.deadline_exceeded
            else GenerationCancelled(details)
        ),
    )
    return True


async def _finish_stream_queued_generation(
    item: _QueuedGeneration,
    *,
    exception: Exception | None = None,
) -> None:
    queue = item.stream_queue
    if queue is None or item.finished:
        return
    item.finished = True
    if item.cancelled:
        return
    if isinstance(exception, GenerationExecutionFailed):
        # Same request-scoped reporting as the blocking path: the engine kept
        # serving, so a stream consumer gets the stable retryable code.
        exception = _execution_failed_error(exception)
    if exception is not None:
        await queue.put(exception)
    await queue.put(_STREAM_DONE)


def _finish_queued_generation(
    item: _QueuedGeneration,
    *,
    outputs: Sequence[Any] | None = None,
    result: Any | None = None,
    exception: Exception | None = None,
) -> None:
    if item.finished:
        return
    item.finished = True
    if isinstance(exception, GenerationExecutionFailed):
        # One request's contained step failure is that request's failure: the
        # shared engine kept serving, so every consumer (blocking submit and
        # streaming) reports a retryable, request-scoped error instead of a bare
        # server fault.
        exception = _execution_failed_error(exception)
    if item.future is not None and not item.future.done():
        if exception is not None:
            item.future.set_exception(exception)
        elif result is not None:
            item.future.set_result(result)
        else:
            item.future.set_result(list(outputs or ()))
    if item.stream_queue is None:
        return
    terminal: list[object] = []
    if exception is not None:
        terminal.append(exception)
    else:
        terminal.extend(_coerce_generation_stream_chunk(output) for output in outputs or ())
    terminal.append(_STREAM_DONE)
    if len(terminal) > item.stream_queue.maxsize:
        terminal = [GenerationCancelled(FinishDetails(reason="cancelled", cancelled=True)), _STREAM_DONE]
    if item.stream_queue.qsize() + len(terminal) > item.stream_queue.maxsize:
        while not item.stream_queue.empty():
            with suppress(asyncio.QueueEmpty):
                item.stream_queue.get_nowait()
        terminal = [GenerationCancelled(FinishDetails(reason="cancelled", cancelled=True)), _STREAM_DONE]
    for event in terminal:
        item.stream_queue.put_nowait(event)


def _queue_generation_shape(
    *,
    route: str,
    route_cap: int | None,
    route_cap_applied: bool = True,
    queue_group_id: str,
    queue_request_count: int,
    queue_prompt_rows: int,
    item_index: int,
    item_prompt_offset: int,
    item_prompt_rows: int,
    backend_groups: Sequence[Mapping[str, Any]],
    route_decision: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    copied_groups = [deepcopy(dict(group)) for group in backend_groups]
    payload = {
        "schema_version": 1,
        "route": str(route),
        "route_cap": {
            "scope": "queue_requests",
            "value": None if route_cap is None else int(route_cap),
            "applied": bool(route_cap_applied),
        },
        "queue_group": {
            "id": str(queue_group_id),
            "request_count": int(queue_request_count),
            "prompt_rows": int(queue_prompt_rows),
            "item_index": int(item_index),
            "item_prompt_offset": int(item_prompt_offset),
            "item_prompt_rows": int(item_prompt_rows),
        },
        "backend_groups": copied_groups,
        "verifier_rows": sum(int(group.get("verifier_rows", 0)) for group in copied_groups),
    }
    if route_decision is not None:
        payload["route_decision"] = deepcopy(dict(route_decision))
    return payload


# The group composes the members' cancellation tokens instead of sharing one.
_COMPOSED_SAMPLING_FIELDS = frozenset({"cancellation_token"})
# What a ready cohort may differ in, because each request keeps its own. A field
# missing here only costs batching.
_COHORT_OWN_SAMPLING_FIELDS = _COMPOSED_SAMPLING_FIELDS | {
    "force_sequence_completion_reason",
    "force_sequence_completion_token_sequences",
    "forced_token_reason",
    "forced_tokens_pending",
    "post_thinking_forced_token_reason",
    "post_thinking_forced_tokens_pending",
    "resident_session_cache_action",
    "resident_session_key",
    "speculative_mtp",
    "speculative_mtp_automatic",
    "tool_call_constraint",
}


def _sampling_key(
    sampling: SamplingParams,
    *,
    ignore: Collection[str] = (),
) -> tuple[Any, ...]:
    """Every sampling field by value, so a new field separates requests by default."""

    values = {
        field.name: getattr(sampling, field.name)
        for field in fields(sampling)
        if field.name not in ignore
    }
    if values.get("grammar"):
        values["grammar"] = json.dumps(values["grammar"], sort_keys=True, ensure_ascii=False)
    else:
        values["grammar"] = None
    if values.get("cancellation_token") is not None:
        values["cancellation_token"] = id(values["cancellation_token"])
    eligibility = values.get("speculative_mtp_static_eligibility")
    if eligibility is not None:
        values["speculative_mtp_static_eligibility"] = eligibility.fingerprint
    return tuple(values.items())
