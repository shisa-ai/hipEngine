"""Sole-driver Generation-2 service around the resident submit/poll runtime."""

from __future__ import annotations

import logging
import queue
import sys
import threading
from collections import Counter, deque
from collections.abc import Mapping
import time
import traceback
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable, Iterator, NamedTuple, Sequence

from hipengine.generation.concurrency2 import (
    BlockingOutputCollector,
    EngineOutput,
    OutputCollector,
    OutputKind,
    StreamingOutputCollector,
    stream_mailbox_bound,
)
from hipengine.generation.deadline import (
    GenerationCancellationToken, GenerationCancelled, generation_deadline_expired,
)
from hipengine.generation.engine_loop import (
    EngineLoopEvent,
    GenerationAdmissionRejected,
    GenerationSubmission,
    SubmissionReclaimFailed,
    reclaiming,
    stop_safe_chunks,
)
from hipengine.generation.finish import visible_tokens
from hipengine.generation.registry import (
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
)
from hipengine.speculative.streaming import trim_speculative_output

# The driver thread owns the engine, so a command waits behind whatever the
# engine is already doing: preparing a context can grow the KV pool and capture
# graphs, and one scheduling tick can prefill a large prompt chunk. Both
# legitimately exceed half a minute. The budget below is a liveness guard for a
# driver that has stopped making progress, not a bound on real engine work, so it
# is deliberately generous and settable through
# ``HIPENGINE_ENGINE_COMMAND_TIMEOUT_SECONDS``.
DEFAULT_COMMAND_TIMEOUT_SECONDS = 300.0

# Log one diagnostic line when a command waits this long, so an operator can see
# what the driver was doing instead of only a timeout traceback.
DEFAULT_SLOW_COMMAND_WARN_SECONDS = 10.0

# These drive the whole model themselves instead of joining the scheduler, so no
# scheduled request may be resident while one runs.
_IDLE_ENGINE_METHODS = frozenset({
    "generate_multimodal_detailed",
    "generate_multimodal_speculative_mtp_detailed",
})
_SUBMIT_COMMANDS = frozenset({"submit", "submit_many", "submit_speculative_many"})

# The server configures this logger for its own output, so a slow-command or
# timeout diagnostic lands in the server log with the rest of the request lines.
_LOGGER = logging.getLogger("uvicorn.error")


class EngineServiceClosed(RuntimeError):
    """A closed or unhealthy engine service cannot accept further work.

    The message names the fatal cause the service recorded, so a caller can
    report an unavailable runtime instead of its own request fault. The server
    maps this to a typed ``engine_closed`` response; a plain ``RuntimeError``
    would reach the client as an unnamed internal error.
    """


class EngineCommandTimeout(TimeoutError):
    """A command the resident service never answered within its liveness budget.

    The driver thread owns the engine, so a command waits behind whatever the
    engine is already doing. The budget guards liveness, not engine work: when it
    is exhausted the service cannot say whether that work will finish, so this is
    a property of the runtime rather than of the request that happened to be
    waiting. The server reports a retryable ``engine_unavailable``, and the message names the method, the
    budget, and what the driver was doing. A bare ``TimeoutError`` would instead
    be answered as a non-retryable ``internal_error`` and blame the client's
    request for a stalled server.
    """


class _ChildCancellationToken(GenerationCancellationToken):
    """Keep handle cancellation local while observing its parent's stop intent."""

    def __init__(self, parent: Any) -> None:
        super().__init__()
        self._parent = parent

    @property
    def cancel_requested(self) -> bool:
        return super().cancel_requested or bool(getattr(
            self._parent, "cancel_requested", getattr(self._parent, "cancelled", False),
        ))

    @property
    def cancelled(self) -> bool:
        return super().cancelled or bool(getattr(self._parent, "cancelled", False))

    @property
    def finish_details(self) -> FinishDetails:
        if super().cancel_requested or super().cancelled:
            return super().finish_details
        return FinishDetails.from_value(getattr(self._parent, "finish_details", None))

    def set_cancel_dispatch(self, dispatch: Callable[[FinishDetails], None]) -> None:
        super().set_cancel_dispatch(dispatch)
        register = getattr(self._parent, "set_cancel_dispatch", None)
        if callable(register):
            register(dispatch)

    def clear_cancel_dispatch(self, dispatch: Callable[[FinishDetails], None]) -> None:
        super().clear_cancel_dispatch(dispatch)
        # The parent acknowledges its stop only when its final registered child
        # is reclaimed. Explicit cancellation of this child does not cancel it.
        unregister = getattr(self._parent, "clear_cancel_dispatch", None)
        if callable(unregister):
            unregister(dispatch)


class DriverActivity(NamedTuple):
    """What the thread that owns the engine is doing."""

    thread: int | None
    alive: bool
    busy_s: float  # How long the current step or command has run, 0 between them.
    steps: int  # Finished so far.
    requests: int
    queued: int


@dataclass(slots=True)
class _CommandResponse:
    ready: threading.Event = field(default_factory=threading.Event)
    value: Any = None
    error: BaseException | None = None
    _claim: threading.Lock = field(default_factory=threading.Lock)

    def claim(self) -> bool:
        """Settle once whether the driver runs the command or its caller left."""

        return self._claim.acquire(blocking=False)

    def finish(self, *, value: Any = None, error: BaseException | None = None) -> None:
        self.value = value
        self.error = error
        self.ready.set()

    def result(self, timeout: float | None = None) -> Any:
        if not self.ready.wait(timeout=timeout):
            raise EngineCommandTimeout("engine service command timed out")
        if self.error is not None:
            raise self.error
        return self.value


@dataclass(slots=True)
class _ChildState:
    service_request_id: int
    request: GenerationRequest
    collector: OutputCollector
    submission: GenerationSubmission | None = None
    backend_request_id: int | None = None
    token_ids: list[int] = field(default_factory=list)
    pending_stop_chunks: list[tuple[int, GenerationStreamChunk]] = field(default_factory=list)
    first_token: int | None = None  # Already passed on, before the round that returns it.
    terminal: bool = False
    execution_mode: str = "ar"


@dataclass(frozen=True, slots=True)
class _ServiceCommand:
    kind: str
    response: _CommandResponse
    state: _ChildState | None = None
    states: tuple[_ChildState, ...] = ()
    service_request_id: int | None = None
    reason: str | None = None
    method_name: str | None = None
    args: tuple[Any, ...] = ()
    kwargs: tuple[tuple[str, Any], ...] = ()

    @property
    def needs_idle_engine(self) -> bool:
        return self.kind == "control" and self.method_name in _IDLE_ENGINE_METHODS

    @property
    def generates(self) -> bool:
        return self.kind in _SUBMIT_COMMANDS or self.needs_idle_engine

    @property
    def abandoned(self) -> bool:
        """The caller stopped waiting before the driver began."""

        return self.response._claim.locked()

    @property
    def requests(self) -> tuple[GenerationRequest, ...]:
        if self.kind == "control":
            values = (*self.args, *(value for _, value in self.kwargs))
            return tuple(value for value in values if isinstance(value, GenerationRequest))
        states = self.states if self.state is None else (self.state,)
        return tuple(state.request for state in states)


class EngineServiceHandle:
    """One independently completing child submitted to an ``EngineService``."""

    def __init__(self, service: "EngineService", state: _ChildState) -> None:
        self._service = service
        self._state = state

    @property
    def request_id(self) -> int:
        return self._state.service_request_id

    @property
    def backend_request_id(self) -> int:
        request_id = self._state.backend_request_id
        if request_id is None:
            raise RuntimeError("child has not been admitted to the resident driver")
        return request_id

    @property
    def done(self) -> bool:
        return self._state.collector.result is not None

    def result(self, timeout: float | None = None) -> GenerationOutput:
        result = self._state.collector.wait(timeout=timeout)
        if result is None:
            raise TimeoutError(f"engine child {self.request_id} did not complete")
        if result.error is not None:
            raise result.error
        if result.generation_output is None:
            raise RuntimeError("terminal engine child has no GenerationOutput")
        return result.generation_output

    def cancel(self, *, reason: str = "cancel") -> bool:
        return self._service.cancel(self.request_id, reason=reason)

    def iter_chunks(self) -> Iterator[GenerationStreamChunk]:
        collector = self._state.collector
        if not isinstance(collector, StreamingOutputCollector):
            raise TypeError("iter_chunks requires a streaming child handle")
        emitted = False
        last = None  # The finishing chunk waits for the result, published right after it.
        while True:
            if not collector.wait_for_event(timeout=0.1):
                if collector.result is None:
                    if self._service.closed:
                        raise RuntimeError("engine service closed before child completion")
                    continue
                # The result may have arrived just after the wait ended. Its events are still unread then.
                if not collector.wait_for_event(timeout=0):
                    break
            for event in collector.drain(max_chunks=1):
                if event.kind in {OutputKind.TOKEN, OutputKind.CHUNK}:
                    if event.stream_chunk is not None:
                        emitted = True
                        if last is not None:
                            yield last
                        last = event.stream_chunk
                        if last.finish_details is None:
                            yield last
                            last = None
                    continue
                result = collector.result
                if result is None:
                    raise RuntimeError("terminal stream event has no collector result")
                if last is not None:
                    yield _with_result_diagnostics(last, result.generation_output)
                if result.error is not None:
                    raise result.error
                if result.generation_output is not None and (
                    not emitted
                    or self._state.execution_mode in {"verify_chain", "verify_tree"}
                    or (
                        result.generation_output.finish_details is not None
                        and result.generation_output.finish_details.cancelled
                    )
                ):
                    output = result.generation_output
                    yield GenerationStreamChunk(
                        text="" if emitted else output.text,
                        token_logprobs=() if emitted else output.token_logprobs,
                        finish_details=output.finish_details,
                        telemetry=output.telemetry,
                        generated_token_ids=output.generated_token_ids,
                    )
                return
        result = collector.result
        if result is None:
            raise RuntimeError("stream ended without terminal output")
        if result.error is not None:
            raise result.error


class EngineService:
    """One command/output driver for every child using a loaded model replica.

    Frontend threads enqueue child commands and wait on isolated collectors. Only
    this service's driver thread calls ``submit_detailed``, ``poll``,
    ``take_result``, cancellation/reclaim, or shutdown on the resident adapter.
    """

    supports_independent_generation = True

    def __init__(
        self,
        driver: Any,
        *,
        command_queue_size: int = 1024,
        stream_queue_max_chunks: int | None = None,
        idle_wait_seconds: float = 0.001,
        command_timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS,
        slow_command_warn_seconds: float = DEFAULT_SLOW_COMMAND_WARN_SECONDS,
    ) -> None:
        queue_size = int(command_queue_size)
        if queue_size <= 0:
            raise ValueError("command_queue_size must be positive")
        configured_stream_bound = (
            int(getattr(driver, "stream_queue_max_chunks", 64))
            if stream_queue_max_chunks is None
            else int(stream_queue_max_chunks)
        )
        if configured_stream_bound <= 0:
            raise ValueError("stream_queue_max_chunks must be positive")
        idle_wait = float(idle_wait_seconds)
        if idle_wait < 0.0:
            raise ValueError("idle_wait_seconds must be non-negative")
        command_timeout = float(command_timeout_seconds)
        if command_timeout <= 0.0:
            raise ValueError("command_timeout_seconds must be positive")
        self._driver = driver
        capabilities = getattr(driver, "speculative_capabilities", {})
        capabilities = capabilities() if callable(capabilities) else capabilities
        self._buffer_speculative_stream = (
            isinstance(capabilities, Mapping)
            and capabilities.get("resident_streaming_mode", capabilities.get("streaming_mode")) == "buffered_public"
        )
        # This adapter capability promises these methods use only initialized,
        # immutable CPU tokenizer state, not model/device/session ownership.
        # Unless the model says so itself, it follows from its tokenizer. Without
        # it each call of a new request waits for the pass that runs.
        safe = getattr(driver, "supports_thread_safe_tokenization", None)
        if safe is None:
            safe = getattr(getattr(driver, "tokenizer", None), "thread_safe", False) is True
        self._frontend_controls = {
            name: method for name in ("tokenize", "count_tokens", "detokenize")
            if callable(method := getattr(driver, name, None))
        } if safe else {}
        self._canonical_token_events = bool(
            getattr(driver, "canonical_token_events", True)
        )
        self._stop_safe_chunks = bool(getattr(driver, "stream_chunks_are_stop_safe", False))
        # Unbounded, so that a cancellation or shutdown always gets in. Generation is
        # limited by the count below.
        self._commands: queue.SimpleQueue[_ServiceCommand] = queue.SimpleQueue()
        # Driver thread only: a command that needs the engine idle, and the
        # submissions that arrived behind it and must not overtake it.
        self._held: deque[_ServiceCommand] = deque()
        # Generation commands admitted but not yet run or dropped, wherever they
        # wait. Moving one from the queue to the held list must not free its place.
        self._generation_capacity = queue_size
        self._waiting_generations = 0
        self._waiting_lock = threading.Lock()
        self._stream_queue_max_chunks = configured_stream_bound
        self._idle_wait_seconds = idle_wait
        self._command_timeout_seconds = command_timeout
        slow_command_warn = float(slow_command_warn_seconds)
        if slow_command_warn < 0.0:
            raise ValueError("slow_command_warn_seconds must be non-negative")
        self._slow_command_warn_seconds = slow_command_warn
        # Driver-thread activity, reported by diagnostics when a command waits.
        self._active_command_kind: str | None = None
        self._active_command_method: str | None = None
        self._active_command_started_at: float | None = None
        self._active_command_response: _CommandResponse | None = None
        self._tick_started_at: float | None = None
        self._steps = 0
        self._states_by_service_id: dict[int, _ChildState] = {}
        self._states_by_backend_id: dict[int, _ChildState] = {}
        self._next_service_request_id = 0
        self._request_id_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._output_condition = threading.Condition()
        self._speculative_route_counts: Counter[str] = Counter()
        self._last_speculative_route: str | None = None
        self._generic_speculative_children = 0
        self._closing = False
        self._closed = False
        self._failure: str | None = None
        self._unhealthy: dict[str, Any] | None = None
        self._driver_thread_id: int | None = None
        self._driver_ready = threading.Event()
        self._thread = threading.Thread(
            target=self._drive,
            name="hipengine-engine-service",
            daemon=True,
        )
        self._thread.start()
        # The thread already owns driver.close once started. Join its shutdown
        # before reporting a failed startup so no unpublished worker survives.
        from hipengine.generation.construction import ConstructionOwner

        with ConstructionOwner() as startup:
            startup.take(self)
            if not self._driver_ready.wait(timeout=self._command_timeout_seconds):
                raise RuntimeError("engine service driver thread did not start")
            startup.release()

    @property
    def inner(self) -> Any:
        return self._driver

    @property
    def driver_thread_id(self) -> int:
        if self._driver_thread_id is None:
            raise RuntimeError("engine service driver thread is not ready")
        return self._driver_thread_id

    @property
    def closed(self) -> bool:
        return self._closed

    def service_health(self) -> dict[str, Any]:
        """Nonblocking lifetime status; never queues behind model work."""
        alive = self._thread.is_alive()
        return {
            "accepting_requests": alive and not self._stopped,
            "driver_alive": alive,
            "closing": self._closing,
            "closed": self._closed,
            "failure": self._failure,
        }

    def health(self) -> dict[str, Any]:
        """Report whether the shared driver is still able to serve requests.

        ``status`` is ``"ok"`` while the driver runs, ``"unhealthy"`` when a
        fatal execution failure closed it, and ``"closed"`` after a clean
        shutdown.  An unhealthy report names the failing phase and the deepest
        frame, so a readiness probe or an operator can act without reading a
        traceback.
        """

        if self._unhealthy is not None:
            return {
                "object": "hipengine.engine_service.health",
                "status": "unhealthy",
                "serving": False,
                "unhealthy": dict(self._unhealthy),
            }
        if self._closed or self._closing:
            return {
                "object": "hipengine.engine_service.health",
                "status": "closed",
                "serving": False,
                "unhealthy": None,
            }
        return {
            "object": "hipengine.engine_service.health",
            "status": "ok",
            "serving": True,
            "unhealthy": None,
        }

    @property
    def _stopped(self) -> bool:
        """No new command is taken: the service is closing, closed or has failed."""

        return self._closing or self._closed or self._unhealthy is not None

    def _record_unhealthy(self, error: BaseException) -> None:
        """Remember why a fatal driver failure closed the service.

        Do this before any caller hears of the failure: one that then checks health, or
        retries, must find the service stopped.
        """

        if self._unhealthy is not None:
            return
        # Name the fault, not its containment wrapper: a device or driver failure is
        # reported through ``GenerationExecutionFailed``, and a readiness probe that only
        # saw the wrapper could not tell a RuntimeError from a HIP fault.
        self._failure = getattr(error, "cause_type", None) or type(error).__name__
        location: str | None = None
        cause: BaseException | None = error
        deepest: BaseException | None = error
        seen: set[int] = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            frames = traceback.extract_tb(cause.__traceback__)
            if frames:
                last = frames[-1]
                location = f"{last.filename}:{last.lineno} in {last.name}"
            deepest = cause
            cause = cause.__cause__
        phase = getattr(error, "phase", None)
        request_ids = getattr(error, "request_ids", None)
        self._unhealthy = {
            "exception_type": type(error).__name__,
            # The deepest cause names the fault itself: a fatal execution
            # failure is reported through its wrapper, so a device error stays
            # visible as ``HipError`` rather than only as the containment
            # refusal that followed it.
            "cause_type": None if deepest is None else type(deepest).__name__,
            "message": str(error),
            "location": location,
            "phase": None if phase is None else str(phase),
            "request_ids": None if request_ids is None else [int(v) for v in request_ids],
        }

    def _closed_service_error(self) -> EngineServiceClosed:
        """Name the reason a closed service cannot accept work."""

        message = "engine service is closed"
        unhealthy = self._unhealthy
        if unhealthy is not None:
            message += (
                f" after a fatal execution failure "
                f"({unhealthy['exception_type']}: {unhealthy['message']})"
            )
            if unhealthy.get("location"):
                message += f" at {unhealthy['location']}"
        return EngineServiceClosed(message)

    @property
    def supports_controlled_streaming(self) -> bool:
        return bool(getattr(self._driver, "supports_controlled_streaming", False))

    @property
    def supports_stream_many(self) -> bool:
        return bool(
            self.supports_controlled_streaming
            or getattr(self._driver, "supports_stream_many", False)
        )

    @property
    def supports_speculative_mtp(self) -> bool:
        return bool(getattr(self._driver, "supports_speculative_mtp", False))

    @property
    def supports_speculative(self) -> bool:
        """Whether this service can own the generic speculative-provider spelling.

        The generic spelling is served only through a driver that admits
        speculative children. Reporting the driver's own whole-request flag here
        would advertise a route whose model work has no service-owned lifecycle.
        """

        return self._generic_speculative_child_blocker() is None

    @property
    def stream_queue_max_chunks(self) -> int:
        return self._stream_queue_max_chunks

    def __getattr__(self, name: str) -> Any:
        if name == "_driver":
            # Unset on an instance built by object.__new__ in tests, and the
            # delegation below would otherwise recurse until the stack dies.
            raise AttributeError(name)
        value = getattr(self._driver, name)
        if name in _IDLE_ENGINE_METHODS and callable(value):
            return partial(self._control, name)
        return value

    def submit_child(
        self,
        request: GenerationRequest,
        *,
        streaming: bool = False,
        stream_queue_max_chunks: int | None = None,
    ) -> EngineServiceHandle:
        state = self._new_child_state(
            request,
            streaming=streaming,
            stream_queue_max_chunks=stream_queue_max_chunks,
        )
        response = _CommandResponse()
        self._enqueue(_ServiceCommand("submit", response, state=state))
        # Once queued, request ownership lasts until admission or retirement.
        # A slow preceding tick must not abandon a command that can still run.
        response.result()
        return EngineServiceHandle(self, state)

    def submit_children(
        self,
        requests: Sequence[GenerationRequest],
        *,
        streaming: bool = False,
    ) -> tuple[EngineServiceHandle, ...]:
        """Publish several independent children before the next model tick."""

        states = tuple(
            self._new_child_state(request, streaming=streaming)
            for request in requests
        )
        if not states:
            return ()
        response = _CommandResponse()
        self._enqueue(_ServiceCommand("submit_many", response, states=states))
        response.result()
        return tuple(EngineServiceHandle(self, state) for state in states)

    def submit_request_batches(
        self,
        requests: Sequence[GenerationRequest],
    ) -> tuple[tuple[EngineServiceHandle, ...], ...]:
        """Admit ready request batches in one command while retaining child handles."""

        child_groups = tuple(_split_generation_request(request) for request in requests)
        flat_children = tuple(child for group in child_groups for child in group)
        flat_handles = self.submit_children(flat_children)
        grouped: list[tuple[EngineServiceHandle, ...]] = []
        offset = 0
        for children in child_groups:
            end = offset + len(children)
            grouped.append(tuple(flat_handles[offset:end]))
            offset = end
        return tuple(grouped)

    def submit_speculative_child(
        self,
        request: GenerationRequest,
        *,
        streaming: bool = False,
        stream_queue_max_chunks: int | None = None,
    ) -> EngineServiceHandle:
        """Submit one guarded VERIFY_CHAIN child through the shared lifecycle."""

        state = self._new_child_state(
            request,
            streaming=streaming,
            stream_queue_max_chunks=stream_queue_max_chunks,
            execution_mode="verify_chain",
        )
        response = _CommandResponse()
        self._enqueue(
            _ServiceCommand(
                "submit_speculative_many",
                response,
                states=(state,),
            )
        )
        response.result()
        self._record_speculative_route("engine_service_verify_chain")
        return EngineServiceHandle(self, state)

    def submit_speculative_children(
        self,
        requests: Sequence[GenerationRequest],
        *,
        streaming: bool = False,
    ) -> tuple[EngineServiceHandle, ...]:
        states = tuple(
            self._new_child_state(
                request,
                streaming=streaming,
                execution_mode="verify_chain",
            )
            for request in requests
        )
        if not states:
            return ()
        response = _CommandResponse()
        self._enqueue(
            _ServiceCommand("submit_speculative_many", response, states=states)
        )
        response.result()
        self._record_speculative_route("engine_service_verify_chain")
        return tuple(EngineServiceHandle(self, state) for state in states)

    def cancel(self, service_request_id: int, *, reason: str = "cancel") -> bool:
        if sys.is_finalizing():
            return False  # A stream that is dropped as Python exits: the driver, a daemon thread, runs no more.
        # Publish intent immediately; only the driver may reclaim or complete a
        # row. Runtime checkpoints can observe intent while poll is still busy.
        state = self._states_by_service_id.get(int(service_request_id))
        if state is not None and not state.terminal:
            token = state.request.cancellation_token
            if token is not None:
                token.cancel(FinishDetails(
                    reason="deadline_exceeded" if reason == "timeout" else "cancelled",
                    deadline_exceeded=reason == "timeout", cancelled=reason != "timeout",
                ))
        response = _CommandResponse()
        self._enqueue(
            _ServiceCommand(
                "cancel",
                response,
                service_request_id=int(service_request_id),
                reason=str(reason),
            )
        )
        return bool(response.result())

    def generate(self, request: GenerationRequest) -> list[str]:
        return [output.text for output in self.generate_detailed(request)]

    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        children = _split_generation_request(request)
        handles = list(self.submit_children(children))
        outputs: list[GenerationOutput] = []
        first_error: BaseException | None = None
        for handle in handles:
            try:
                outputs.append(handle.result())
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                outputs.append(GenerationOutput(text=""))
        if first_error is not None:
            raise first_error
        return outputs

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        for chunk in self.stream_detailed(request):
            yield str(chunk)

    def stream_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        children = _split_generation_request(request)
        if len(children) != 1:
            raise ValueError("stream_detailed requires exactly one prompt")
        handle = self.submit_child(children[0], streaming=True)
        consumed = False
        try:
            yield from handle.iter_chunks()
            consumed = True
        finally:
            if not consumed and not handle.done:
                handle.cancel(reason="disconnect")

    def stream_many_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        children = _split_generation_request(request)
        handles = list(self.submit_children(children, streaming=True))
        active = set(range(len(handles)))
        last: dict[int, GenerationStreamChunk] = {}  # Finishing chunks, as in ``iter_chunks``.
        consumed = False
        try:
            while active:
                progressed = False
                for choice_index in tuple(sorted(active)):
                    handle = handles[choice_index]
                    collector = handle._state.collector
                    assert isinstance(collector, StreamingOutputCollector)
                    for event in collector.drain(max_chunks=1):
                        progressed = True
                        if event.kind in {OutputKind.TOKEN, OutputKind.CHUNK}:
                            if event.stream_chunk is not None:
                                if choice_index in last:
                                    yield _stream_chunk_for_choice(last.pop(choice_index), choice_index)
                                if event.stream_chunk.finish_details is not None:
                                    last[choice_index] = event.stream_chunk
                                else:
                                    yield _stream_chunk_for_choice(event.stream_chunk, choice_index)
                            continue
                        result = collector.result
                        if result is None:
                            raise RuntimeError("terminal stream event has no result")
                        active.remove(choice_index)
                        if choice_index in last:
                            chunk = _with_result_diagnostics(last[choice_index], result.generation_output)
                            yield _stream_chunk_for_choice(chunk, choice_index)
                        if result.error is not None:
                            raise result.error
                        if result.generation_output is not None and not event.generated_token_ids:
                            output = result.generation_output
                            yield _stream_chunk_for_choice(
                                GenerationStreamChunk(
                                    text=output.text,
                                    token_logprobs=output.token_logprobs,
                                    finish_details=output.finish_details,
                                    telemetry=output.telemetry,
                                    generated_token_ids=output.generated_token_ids,
                                ),
                                choice_index,
                            )
                if not progressed and active:
                    with self._output_condition:
                        self._output_condition.wait(timeout=0.05)
            consumed = True
        finally:
            if not consumed:
                for choice_index in active:
                    if not handles[choice_index].done:
                        handles[choice_index].cancel(reason="disconnect")

    def prepare(self, **kwargs: Any) -> Any:
        # Every request asks. A model that has nothing left to prepare answers in the caller's thread, so that
        # nobody waits for the pass that runs.
        ready = getattr(self._driver, "prepared_context", None)
        if callable(ready):
            with self._lifecycle_lock:
                if self._stopped:
                    raise self._closed_service_error()
            prepared = ready(**kwargs)
            if prepared is not None:
                return prepared
        return self._control("prepare", **kwargs)

    def prepare_request_scratch(self, **kwargs: Any) -> Any:
        # Match LLM's optional hook contract. A failure inside an implemented
        # probe must still reach startup, including an AttributeError.
        if not callable(getattr(self._driver, "prepare_request_scratch", None)):
            return None
        return self._control("prepare_request_scratch", **kwargs)

    def reconfigure_engine_loop(self, config: Any) -> None:
        """Serialize an idle pool/policy generation on the sole driver."""

        self._control("reconfigure_engine_loop", config)

    def generate_multimodal_detailed(self, prompt: Any, image: Any, request: GenerationRequest):
        return self._control("generate_multimodal_detailed", prompt, image, request)

    def count_multimodal_tokens(self, prompt: Any, image: Any) -> int | None:
        if not callable(getattr(self._driver, "count_multimodal_tokens", None)):
            return None
        result = self._control("count_multimodal_tokens", prompt, image)
        return None if result is None else int(result)

    @property
    def supports_vision(self) -> bool:
        return bool(getattr(self._driver, "supports_vision", False))

    def count_tokens(self, text: str) -> int:
        return int(self._control("count_tokens", str(text)))

    def tokenize(self, text: str) -> tuple[int, ...]:
        return tuple(int(token) for token in self._control("tokenize", str(text)))

    def detokenize(self, token_ids: Sequence[int], **kwargs: Any) -> str:
        return str(self._control("detokenize", tuple(int(token) for token in token_ids), **kwargs))

    def generate_speculative_detailed(
        self,
        request: GenerationRequest,
    ) -> list[GenerationOutput]:
        """Serve the generic speculative-provider spelling as service children.

        Provider model work must never run on a frontend thread. A driver that
        admits speculative children owns admission, collectors, cancellation,
        and terminal output for this spelling, exactly as it does for
        ``generate_speculative_mtp_detailed``. A driver that only exposes a
        whole-request generic method fails closed here instead of generating on
        the caller's thread.
        """

        children = _split_generation_request(request)
        self._require_generic_speculative_child_admission(
            "generate_speculative_detailed"
        )
        handles = self.submit_speculative_children(children)
        self._record_generic_speculative_children(len(children))
        return self._collect_speculative_handles(handles)

    def stream_speculative_detailed(
        self,
        request: GenerationRequest,
    ) -> Iterator[GenerationStreamChunk]:
        """Stream the generic speculative-provider spelling from one child."""

        children = _split_generation_request(request)
        if len(children) != 1:
            raise ValueError("speculative streaming requires exactly one prompt")
        self._require_generic_speculative_child_admission(
            "stream_speculative_detailed"
        )
        handle = self.submit_speculative_child(children[0], streaming=True)
        self._record_generic_speculative_children(1)
        yield from self._iter_speculative_chunks(handle)

    def generate_speculative_mtp_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        """Run guarded MTP through the shared child lifecycle when supported.

        Drivers implementing ``submit_speculative_detailed`` enter the same
        service request table, collectors, completion, cancellation, and output
        path as AR children. Older exact model-owned routes remain a declared
        pre-launch fallback and never mix with an admitted speculative child.
        """

        children = _split_generation_request(request)
        submit = getattr(self._driver, "submit_speculative_detailed", None)
        if not callable(submit):
            outputs = list(self._control("generate_speculative_mtp_detailed", request))
            self._record_speculative_route("legacy_prelaunch_fallback")
            return outputs
        handles = self.submit_speculative_children(children)
        return self._collect_speculative_handles(handles)

    def stream_speculative_mtp_detailed(
        self,
        request: GenerationRequest,
    ) -> Iterator[GenerationStreamChunk]:
        children = _split_generation_request(request)
        if len(children) != 1:
            raise ValueError("speculative streaming requires exactly one prompt")
        submit = getattr(self._driver, "submit_speculative_detailed", None)
        if not callable(submit):
            raise NotImplementedError(
                "speculative streaming has no legacy out-of-band fallback"
            )
        handle = self.submit_speculative_child(children[0], streaming=True)
        yield from self._iter_speculative_chunks(handle)

    def _generic_speculative_child_blocker(self) -> str | None:
        """Explain why this driver cannot own the generic speculative spelling."""

        driver = self._driver
        if not callable(getattr(driver, "generate_speculative_detailed", None)):
            return "the driver exposes no generic speculative provider spelling"
        if not callable(getattr(driver, "submit_speculative_detailed", None)):
            return "the driver admits no speculative child submission"
        if not self.supports_speculative_mtp and not bool(
            getattr(driver, "supports_bounded_generic_speculative_children", False)
        ):
            return (
                "speculative child admission executes the driver's model-owned "
                "speculative spelling, which this driver does not declare"
            )
        return None

    def _require_generic_speculative_child_admission(self, method_name: str) -> None:
        blocker = self._generic_speculative_child_blocker()
        if blocker is None:
            return
        raise NotImplementedError(
            f"{method_name} requires sole-driver child ownership, but {blocker}; "
            "whole-request provider generation is not run on the calling thread"
        )

    def _collect_speculative_handles(
        self,
        handles: Sequence[EngineServiceHandle],
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        first_error: BaseException | None = None
        for handle in handles:
            try:
                outputs.append(handle.result())
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                outputs.append(GenerationOutput(text=""))
        if first_error is not None:
            raise first_error
        return outputs

    def _iter_speculative_chunks(
        self,
        handle: EngineServiceHandle,
    ) -> Iterator[GenerationStreamChunk]:
        consumed = False
        try:
            yield from handle.iter_chunks()
            consumed = True
        finally:
            if not consumed and not handle.done:
                handle.cancel(reason="disconnect")

    def compact(self, order: Sequence[int] | None = None) -> tuple[Any, ...]:
        """Serialize scheduler/model compaction on the sole driver thread."""

        requested = None if order is None else tuple(int(value) for value in order)
        return tuple(self._control("compact", requested))

    def live_loop_snapshot(self) -> dict[str, object]:
        payload = self._control("live_loop_snapshot")
        snapshot = dict(payload) if isinstance(payload, dict) else {}
        last_submission = getattr(self._driver, "last_speculative_submission", None)
        snapshot["engine_service"] = {
            "sole_driver": True,
            "driver_thread_id": self.driver_thread_id,
            "active_children": len(self._states_by_service_id),
            "command_queue_depth": self._commands.qsize() + len(self._held),
            "speculative_routes": {
                "engine_service_verify_chain": int(
                    self._speculative_route_counts["engine_service_verify_chain"]
                ),
                "legacy_prelaunch_fallback": int(
                    self._speculative_route_counts["legacy_prelaunch_fallback"]
                ),
            },
            "last_speculative_route": self._last_speculative_route,
            "generic_speculative_children": int(self._generic_speculative_children),
            "last_speculative_work_kind": (
                None if last_submission is None else last_submission.work_kind
            ),
            "last_speculative_draft_depth": (
                None
                if last_submission is None or last_submission.work_item is None
                else int(last_submission.work_item.draft_depth)
            ),
        }
        return snapshot

    def drain_cancellations(self) -> int:
        method = getattr(self._driver, "drain_cancellations", None)
        if not callable(method):
            return 0
        return int(self._control("drain_cancellations"))

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            if self._closing:
                thread = self._thread
                response = None
            else:
                response = _CommandResponse()
                # First, so that nothing queued ahead of the shutdown starts generating.
                self._closing = True
                self._put_command(_ServiceCommand("shutdown", response))
                thread = self._thread
        if response is not None:
            response.result()
        if thread is not threading.current_thread():
            thread.join()

    def _new_child_state(
        self,
        request: GenerationRequest,
        *,
        streaming: bool,
        stream_queue_max_chunks: int | None = None,
        execution_mode: str = "ar",
    ) -> _ChildState:
        if len(request.prompts) != 1:
            raise ValueError("one engine child requires exactly one prompt")
        request = replace(request, cancellation_token=(
            GenerationCancellationToken() if request.cancellation_token is None
            else _ChildCancellationToken(request.cancellation_token)
        ))
        service_request_id = self._allocate_service_request_id()
        collector: OutputCollector
        if streaming:
            collector = StreamingOutputCollector(
                max_output_tokens=request.max_tokens,
                max_chunks=stream_mailbox_bound(
                    (
                        self._stream_queue_max_chunks
                        if stream_queue_max_chunks is None
                        else int(stream_queue_max_chunks)
                    ),
                    request.max_tokens,
                ),
                enqueue_token_events=False,
            )
        else:
            collector = BlockingOutputCollector(max_output_tokens=request.max_tokens)
        collector.bind(service_request_id)
        mode = str(execution_mode)
        if mode not in {"ar", "verify_chain", "verify_tree"}:
            raise ValueError("execution_mode must be ar, verify_chain, or verify_tree")
        return _ChildState(
            service_request_id,
            request,
            collector,
            execution_mode=mode,
        )

    def _record_speculative_route(self, route: str) -> None:
        with self._lifecycle_lock:
            self._speculative_route_counts[str(route)] += 1
            self._last_speculative_route = str(route)

    def _record_generic_speculative_children(self, count: int) -> None:
        """Count children admitted through the generic provider spelling."""

        with self._lifecycle_lock:
            self._generic_speculative_children += int(count)

    def _allocate_service_request_id(self) -> int:
        with self._request_id_lock:
            request_id = self._next_service_request_id
            self._next_service_request_id += 1
            return request_id

    def _enqueue(self, command: _ServiceCommand) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                raise self._closed_service_error()
            self._put_command(command)

    def _put_command(self, command: _ServiceCommand) -> None:
        # Only generation reserves a place: a cancellation, metrics read or
        # shutdown must still reach a driver that holds waiting work.
        if command.generates:
            with self._waiting_lock:
                waiting = self._waiting_generations
                if waiting >= self._generation_capacity:
                    raise GenerationAdmissionRejected(
                        "engine service command queue is full",
                        resource="engine_command_queue",
                        requested_units=1,
                        current_units=waiting,
                        capacity_units=self._generation_capacity,
                    )
                self._waiting_generations += 1
        self._commands.put(command)

    def _stopped_waiting(self, command: _ServiceCommand) -> None:
        if command.generates:
            with self._waiting_lock:
                self._waiting_generations -= 1

    def _control(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        frontend = self._frontend_controls.get(method_name)
        if frontend is not None:
            with self._lifecycle_lock:
                if self._stopped:
                    raise self._closed_service_error()
            return frontend(*args, **kwargs)
        if threading.get_ident() == self._driver_thread_id:
            return getattr(self._driver, method_name)(*args, **kwargs)
        response = _CommandResponse()
        command = _ServiceCommand(
            "control",
            response,
            method_name=str(method_name),
            args=tuple(args),
            kwargs=tuple(kwargs.items()),
        )
        self._enqueue(command)
        return self._wait_response(
            response, method_name=str(method_name), retire=command.needs_idle_engine
        )

    def _drive(self) -> None:
        self._driver_thread_id = threading.get_ident()
        self._driver_ready.set()
        shutdown_response: _CommandResponse | None = None
        driver_error: BaseException | None = None
        try:
            while shutdown_response is None:
                self._release_held_commands()
                if not self._states_by_service_id:
                    try:
                        command = self._commands.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    shutdown_response = self._process_command(command)
                    continue
                shutdown_response = self._drain_commands()
                if shutdown_response is not None:
                    break
                if self._idle_wait_seconds:
                    try:
                        command = self._commands.get(timeout=self._idle_wait_seconds)
                    except queue.Empty:
                        pass
                    else:
                        shutdown_response = self._process_command(command)
                        if shutdown_response is not None:
                            break
                        shutdown_response = self._drain_commands()
                        if shutdown_response is not None:
                            break
                self._tick_started_at = time.monotonic()
                try:
                    events = tuple(self._driver.poll(max_ticks=1))
                finally:
                    self._tick_started_at = None
                    self._steps += 1
                self._route_events(events)
                self._finish_ready_children()
                if not events and self._states_by_service_id and self._idle_wait_seconds:
                    time.sleep(self._idle_wait_seconds)
        except BaseException as exc:
            driver_error = exc
            import os
            import sys
            import traceback
            if os.environ.get("HIPENGINE_ENGINE_SERVICE_TRACEBACK"):
                print("=== engine service driver exception ===", file=sys.stderr, flush=True)
                traceback.print_exc()
            self._record_unhealthy(exc)
            self._fail_all(exc)
            if shutdown_response is not None:
                shutdown_response.finish(error=exc)
                shutdown_response = None
        finally:
            with self._lifecycle_lock:
                self._closing = True
            # Commands queued behind a failed tick or a shutdown must resolve;
            # there will be no next owner to admit or reject them.
            self._fail_pending_commands(driver_error or self._closed_service_error())
            self._fail_all()
            closer = getattr(self._driver, "close", None)
            close_error: BaseException | None = None
            if callable(closer):
                try:
                    closer()
                except BaseException as exc:  # pragma: no cover - defensive shutdown
                    close_error = exc
            with self._lifecycle_lock:
                self._closed = True
                self._closing = True
            # A caller can enqueue shutdown after fatal failure publication
            # but before cleanup marks the service closed. No driver iteration
            # remains to consume that command: acknowledge it after cleanup and
            # fail other queued controls instead of leaving their callers hung.
            while True:
                try:
                    pending = self._commands.get_nowait()
                except queue.Empty:
                    break
                pending.response.finish(
                    error=(close_error if pending.kind == "shutdown" else
                           self._closed_service_error())
                )
            if shutdown_response is not None:
                shutdown_response.finish(error=close_error)

    def _drain_commands(self) -> _CommandResponse | None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return None
            shutdown = self._process_command(command)
            if shutdown is not None:
                return shutdown

    def _bind_child_submission(
        self,
        state: _ChildState,
        submission: GenerationSubmission,
        *,
        expected_mode: str | None = None,
        backend_ids: set[int] | None = None,
    ) -> None:
        if len(submission.request_ids) != 1:
            raise RuntimeError("one child submission must map to one backend request")
        if expected_mode is not None and str(submission.work_kind) != expected_mode:
            raise ValueError(
                "speculative submission work_kind must match child execution mode"
            )
        backend_request_id = int(submission.request_ids[0])
        if backend_request_id in self._states_by_backend_id or (
            backend_ids is not None and backend_request_id in backend_ids
        ):
            raise RuntimeError("backend request_id is already owned by another child")
        if backend_ids is not None:
            backend_ids.add(backend_request_id)
        state.submission = submission
        state.backend_request_id = backend_request_id
        self._states_by_service_id[state.service_request_id] = state
        self._states_by_backend_id[backend_request_id] = state

    def _admit_child_state(
        self, state: _ChildState, owned: list[GenerationSubmission],
    ) -> None:
        if state.execution_mode == "ar":
            submission = self._driver.submit_detailed(state.request)
        else:
            submit = getattr(self._driver, "submit_speculative_detailed", None)
            if not callable(submit):
                raise NotImplementedError(
                    "speculative submission is unavailable before child admission"
                )
            submission = submit(state.request)
        owned.append(submission)
        self._bind_child_submission(
            state,
            submission,
            expected_mode=(None if state.execution_mode == "ar" else state.execution_mode),
        )

    def _rollback_admissions(self, states, owned) -> None:
        """Reclaim returned submissions even if binding never completed."""

        for submission in {id(item): item for item in owned}.values():
            self._reclaim_submission(submission, reason="parent_submit_error")
            for state in states:
                if (state.submission is submission
                        and self._states_by_service_id.get(state.service_request_id) is state):
                    details = FinishDetails(reason="cancelled", cancelled=True)
                    self._publish_terminal(
                        state, generation_output=None, finish_details=details,
                        error=GenerationCancelled(details),
                    )

    def _release_held_commands(self) -> None:
        # One whose caller left, or whose requests all ended, leaves now and
        # does not keep the submissions behind it waiting.
        for command in tuple(self._held):
            ended = [_ended_details(request) for request in command.requests]
            if command.abandoned or (ended and all(ended)):
                self._held.remove(command)
                self._run_command(command)
        while self._held and not (
            self._held[0].needs_idle_engine and self._states_by_service_id
        ):
            self._run_command(self._held.popleft())

    def _process_command(self, command: _ServiceCommand) -> _CommandResponse | None:
        if (command.needs_idle_engine and (self._held or self._states_by_service_id)) or (
            command.kind in _SUBMIT_COMMANDS and self._held
        ):
            self._held.append(command)
            return None
        return self._run_command(command)

    def _run_command(self, command: _ServiceCommand) -> _CommandResponse | None:
        self._stopped_waiting(command)
        if not command.response.claim():
            return None
        if command.generates and self._closing:
            command.response.finish(error=self._closed_service_error())
            return None
        if command.needs_idle_engine:
            ended = next(filter(None, map(_ended_details, command.requests)), None)
            if ended is not None:
                command.response.finish(error=GenerationCancelled(ended))
                return None
        self._active_command_kind = command.kind
        self._active_command_method = command.method_name
        self._active_command_started_at = time.monotonic()
        self._active_command_response = command.response
        try:
            return self._process_command_inner(command)
        except BaseException as exc:
            # A command answers for its own errors. One that escapes ends the driver.
            self._record_unhealthy(exc)
            command.response.finish(error=exc)
            raise
        finally:
            self._active_command_kind = None
            self._active_command_method = None
            self._active_command_started_at = None
            self._active_command_response = None

    def driver_activity(self) -> DriverActivity:
        """Read without the driver, which may be what is stuck."""

        started = [at for at in (self._active_command_started_at, self._tick_started_at) if at is not None]
        return DriverActivity(
            thread=self._driver_thread_id,
            alive=self._thread.is_alive(),
            busy_s=time.monotonic() - min(started) if started else 0.0,
            steps=self._steps,
            requests=len(self._states_by_service_id),
            queued=self._commands.qsize() + len(self._held),
        )

    def _activity_snapshot(self) -> str:
        """Describe what the driver thread is doing, for wait diagnostics."""

        now = time.monotonic()
        parts: list[str] = []
        # The driver thread mutates this activity between a check and a read, so
        # each field is sampled once: a cleared timestamp must not turn a
        # diagnostic into a ``TypeError``.
        active = self._active_command_kind
        method = self._active_command_method
        command_started_at = self._active_command_started_at
        tick_started_at = self._tick_started_at
        if active is not None:
            if method:
                active = f"{active}:{method}"
            parts.append(f"driver_command={active}")
            if command_started_at is not None:
                parts.append(f"driver_command_s={now - command_started_at:.1f}")
        if tick_started_at is not None:
            parts.append(f"driver_tick_s={now - tick_started_at:.1f}")
        parts.append(f"queued_commands={self._commands.qsize() + len(self._held)}")
        parts.append(f"active_requests={len(self._states_by_service_id)}")
        parts.append(f"driver_alive={'yes' if self._thread.is_alive() else 'no'}")
        return " ".join(parts)

    def _wait_response(
        self, response: _CommandResponse, *, method_name: str, retire: bool = False
    ) -> Any:
        """Wait for one command, reporting what blocked it.

        The budget guards liveness, not engine work: a command can legitimately
        queue behind a context prepare or a long prefill chunk. A command that
        waits past the warning threshold logs one diagnostic line naming the
        driver's activity, and an exhausted budget raises with the same detail
        instead of a bare timeout.

        A command that the driver has already started is not reported as blocked
        by itself; only the timeout names its own long-running work, because that
        is the case where the caller needs to know the command is still active.

        ``retire`` is for generation: work that has not started by the timeout
        never runs, because its caller has reported a failure and may have
        retried. Other commands still run, since some of them release resources.
        Started work belongs to the driver until it finishes, either way.
        """

        started = time.monotonic()
        warned = False
        warn_after = self._slow_command_warn_seconds
        while True:
            elapsed = time.monotonic() - started
            remaining = self._command_timeout_seconds - elapsed
            if remaining <= 0.0:
                break
            slice_seconds = remaining if warn_after <= 0.0 else min(remaining, warn_after)
            if response.ready.wait(timeout=slice_seconds):
                return response.result()
            waited = time.monotonic() - started
            if (
                not warned
                and warn_after > 0.0
                and waited >= warn_after
                and self._active_command_response is not response
                and not response.ready.is_set()
            ):
                warned = True
                _LOGGER.warning(
                    "ENGINE_COMMAND_SLOW: method=%s waited_ms=%.1f %s",
                    method_name,
                    waited * 1000.0,
                    self._activity_snapshot(),
                )
        started_note = ""
        if retire:
            started_note = f"started={'no' if response.claim() else 'yes'} "
            if response.ready.is_set():
                return response.result()
        raise EngineCommandTimeout(
            "engine service command timed out: "
            f"method={method_name} {started_note}"
            f"budget_s={self._command_timeout_seconds:.1f} "
            f"{self._activity_snapshot()}"
        )

    def _process_command_inner(self, command: _ServiceCommand) -> _CommandResponse | None:
        if command.kind == "shutdown":
            return command.response
        if command.kind in _SUBMIT_COMMANDS:
            states = (
                (command.state,)
                if command.kind == "submit" and command.state is not None
                else command.states
            )
            owned: list[GenerationSubmission] = []
            try:
                states = tuple(state for state in states if not self._retire_expired_state(state))
                batch_submit = (
                    getattr(self._driver, "submit_speculative_many_detailed", None)
                    if command.kind == "submit_speculative_many" and len(states) > 1
                    else None
                )
                if callable(batch_submit):
                    submissions = tuple(
                        batch_submit(tuple(state.request for state in states))
                    )
                    owned.extend(submissions)
                    if len(submissions) != len(states):
                        raise RuntimeError(
                            "speculative batch submission must return one submission per child"
                        )
                    backend_ids: set[int] = set()
                    for submission in submissions:
                        if len(submission.request_ids) != 1:
                            raise RuntimeError(
                                "one child submission must map to one backend request"
                            )
                        backend_request_id = int(submission.request_ids[0])
                        if backend_request_id in backend_ids or backend_request_id in self._states_by_backend_id:
                            raise RuntimeError(
                                "backend request_id is already owned by another child"
                            )
                        if str(submission.work_kind) != "verify_chain":
                            raise ValueError(
                                "speculative submission work_kind must match child execution mode"
                            )
                        backend_ids.add(backend_request_id)
                    backend_ids.clear()
                    for state, submission in zip(states, submissions, strict=True):
                        self._bind_child_submission(
                            state,
                            submission,
                            expected_mode="verify_chain",
                            backend_ids=backend_ids,
                        )
                else:
                    for state in states:
                        self._admit_child_state(state, owned)
            except SubmissionReclaimFailed:
                raise
            except BaseException as exc:
                self._rollback_admissions(states, owned)
                command.response.finish(error=exc)
            else:
                command.response.finish(
                    value=tuple(state.service_request_id for state in states)
                )
            return None
        if command.kind == "cancel":
            state = self._states_by_service_id.get(int(command.service_request_id))
            if state is None or state.terminal:
                command.response.finish(value=False)
            else:
                self._cancel_state(state, reason=str(command.reason or "cancel"))
                command.response.finish(value=True)
            return None
        if command.kind == "control":
            try:
                method = getattr(self._driver, str(command.method_name))
                value = method(*command.args, **dict(command.kwargs))
            except SubmissionReclaimFailed:
                raise
            except BaseException as exc:
                command.response.finish(error=exc)
            else:
                command.response.finish(value=value)
            return None
        command.response.finish(error=ValueError(f"unknown engine service command {command.kind!r}"))
        return None

    def _route_events(self, events: Sequence[EngineLoopEvent]) -> None:
        for event in events:
            if event.kind in {"rejected", "failed"} and event.request_id is not None:
                state = self._states_by_backend_id.get(int(event.request_id))
                if state is not None and not state.terminal:
                    error = event.error
                    if error is None:
                        error = self._default_event_error(event)
                    self._publish_terminal(
                        state,
                        generation_output=None,
                        finish_details=FinishDetails(reason="error"),
                        error=error,
                    )
                continue
            if (
                (not self._canonical_token_events and event.kind != "speculative_token")
                or event.kind not in {"first_token", "token", "speculative_token"}
                or event.request_id is None
                or event.token_id is None
                or event.stream_chunk is None
            ):
                # Compatibility runners emit a synthetic scheduler token after
                # producing a whole GenerationOutput. Publish its real IDs at
                # terminal instead of exposing the surrogate row index.
                continue
            state = self._states_by_backend_id.get(int(event.request_id))
            if state is None or state.terminal:
                continue
            token_id = int(event.token_id)
            if event.kind == "first_token":
                state.first_token = token_id
            elif state.first_token is not None:
                if token_id != state.first_token:
                    raise RuntimeError("a round returned another first token than the prompt announced")
                state.first_token = None
                continue
            accepted = state.collector.publish(
                EngineOutput(
                    kind=OutputKind.TOKEN,
                    request_id=state.service_request_id,
                    token_id=token_id,
                    token_index=len(state.token_ids),
                )
            )
            if not accepted:
                self._cancel_state(state, reason="client_backpressure")
                continue
            state.token_ids.append(token_id)
            if (event.kind != "speculative_token"
                    and getattr(self, "_buffer_speculative_stream", False)
                    and state.execution_mode in {"verify_chain", "verify_tree"}):
                # A buffered provider's scheduler can emit token events without
                # complete text deltas. Publish its authoritative output only at
                # terminal; a lone frontier delta must not suppress that text.
                continue
            # Some runners, like generic children, filter IDs before decoding.
            # Applying suppression again could discard a final UTF-8 flush.
            if event.kind == "speculative_token" or getattr(self, "_stop_safe_chunks", False):
                chunks = (event.stream_chunk,)
            else:
                chunks = stop_safe_chunks(state.pending_stop_chunks, token_id, event.stream_chunk, state.request)
            for chunk in chunks:
                if state.execution_mode in {"verify_chain", "verify_tree"} and (
                    chunk.finish_details is not None
                    or chunk.generated_token_ids is not None
                ):
                    # Stop suppression needs the finish metadata first. Only
                    # then defer final IDs/finish/telemetry to the terminal
                    # service chunk; live chunks own the stop-safe text.
                    chunk = replace(
                        chunk,
                        finish_details=None,
                        generated_token_ids=None,
                    )
                accepted = state.collector.publish(
                    EngineOutput(
                        kind=OutputKind.CHUNK,
                        request_id=state.service_request_id,
                        stream_chunk=chunk,
                    )
                )
                if not accepted:
                    self._cancel_state(state, reason="client_backpressure")
                    break
            self._notify_output()

    def _default_event_error(self, event: EngineLoopEvent) -> BaseException:
        """Name one terminal event that arrived without its own error object."""

        request_id = None if event.request_id is None else int(event.request_id)
        if event.kind == "rejected":
            return GenerationAdmissionRejected(
                "resident admission was rejected",
                resource="resident_admission",
                request_id=request_id,
            )
        return RuntimeError(
            "engine execution failed without a reported failure "
            f"(request_id={request_id})"
        )

    def _finish_ready_children(self) -> None:
        for state in tuple(self._states_by_service_id.values()):
            if state.terminal or state.submission is None:
                continue
            if self._driver.generation_complete(state.submission):
                try:
                    outputs = list(self._driver.take_result(state.submission))
                    if len(outputs) != 1:
                        raise RuntimeError("one child completion must return one output")
                    output = outputs[0]
                    generation_output = (
                        output
                        if isinstance(output, GenerationOutput)
                        else GenerationOutput(text=str(output))
                    )
                    if state.execution_mode in {"verify_chain", "verify_tree"}:
                        generation_output = self._normalize_speculative_output(
                            state,
                            generation_output,
                        )
                    output_ids = generation_output.generated_token_ids
                    if output_ids is not None and not state.token_ids:
                        for token_id in output_ids:
                            accepted = state.collector.publish(
                                EngineOutput(
                                    kind=OutputKind.TOKEN,
                                    request_id=state.service_request_id,
                                    token_id=int(token_id),
                                    token_index=len(state.token_ids),
                                )
                            )
                            if not accepted:
                                raise RuntimeError(
                                    "terminal token history exceeds the child output bound"
                                )
                            state.token_ids.append(int(token_id))
                    if output_ids is not None and tuple(output_ids) != tuple(state.token_ids):
                        if self._retire_expired_state(state):  # It ended during a step, whose token was not passed on.
                            continue
                        raise RuntimeError("driver terminal token history differs from routed token events")
                    finish_details = generation_output.finish_details or FinishDetails(reason="length")
                    self._publish_terminal(
                        state,
                        generation_output=generation_output,
                        finish_details=finish_details,
                    )
                except SubmissionReclaimFailed:
                    raise  # Releasing it again could look like a success.
                except BaseException as exc:
                    self._cancel_state(state, reason="completion_error", error=exc)
                continue
            request = state.request
            token = request.cancellation_token
            if generation_deadline_expired(request.deadline_at):
                self._cancel_state(state, reason="timeout")
            elif token is not None and bool(getattr(token, "cancelled", False)):
                details = FinishDetails.from_value(getattr(token, "finish_details", None))
                self._cancel_state(state, reason="timeout" if details.deadline_exceeded else "disconnect")

    def _normalize_speculative_output(
        self,
        state: _ChildState,
        output: GenerationOutput,
    ) -> GenerationOutput:
        token_ids = output.generated_token_ids
        if token_ids is None:
            raise RuntimeError("speculative output must publish committed token ids")
        # Public requests may leave EOS unset to use the model's default. The
        # completed provider reports that resolved ID; otherwise the length
        # guard can overwrite a genuine EOS exactly at the output budget.
        details = output.finish_details
        eos_token_id = state.request.eos_token_id
        if eos_token_id is None and details is not None:
            eos_token_id = details.eos_token_id
        tail = trim_speculative_output(
            token_ids,
            max_tokens=state.request.max_tokens,
            min_tokens=state.request.min_tokens,
            eos_token_id=eos_token_id,
            stop_token_ids=state.request.stop_token_ids,
            stop_token_sequences=state.request.stop_token_sequences,
            ignore_eos=state.request.ignore_eos,
        )
        if tail.token_ids == tuple(token_ids):
            # A semantic terminal token can also exhaust the output bound.
            # Preserve the provider's active-control finish only when no IDs
            # were trimmed and the generic guard found nothing but length.
            semantic_finish = details is not None and (
                (state.request.grammar is not None and details.reason == "stop"
                 and not details.stop_sequence)
                or (state.request.thinking_hard_token_cap is not None
                    and details.reason == "thinking_budget_exhausted")
            )
            if tail.finish_reason is None or (tail.finish_reason == "length" and semantic_finish):
                return output
            # A provider may name a model end-of-generation token as its own
            # terminal cause: Gemma 4 reports such a stop as "stop" with the
            # token in ``eos_token_id``, and its plain route is not normalized
            # here at all. The trim calling the same token "eos" is not new
            # evidence about the cause, so keep the provider's label rather
            # than make the MTP route disagree with the plain route.
            if (
                tail.finish_reason == "eos"
                and details is not None
                and details.reason == "stop"
                and details.eos_token_id is not None
            ):
                return output
        if tail.finish_reason is not None and (
            details is None or details.reason != tail.finish_reason
        ):
            details = replace(
                details or FinishDetails(reason=tail.finish_reason),
                reason=tail.finish_reason,
                eos_token_id=eos_token_id if tail.finish_reason == "eos" else None,
                length_limit=state.request.max_tokens if tail.finish_reason == "length" else None,
                stop_sequence=tail.matched_stop_sequence,
            )
        text, shown = output.text, visible_tokens(tail.token_ids, details, state.request)
        if shown != tuple(visible_tokens(token_ids, output.finish_details, state.request)):
            detokenize = getattr(self._driver, "detokenize", None)
            if callable(detokenize):
                text = str(detokenize(shown))
        return replace(
            output,
            text=text,
            token_logprobs=output.token_logprobs[: len(shown)],
            finish_details=details,
            generated_token_ids=tail.token_ids,
        )

    def _reclaim_submission(self, submission: GenerationSubmission, *, reason: str) -> None:
        """Have the driver release one submission, or stop the service.

        Only a normal return says the driver holds nothing more for it. Any failure is
        raised as ``SubmissionReclaimFailed``, which nothing on the driver thread may
        handle but its shutdown: serving on could give a new request what this one holds.

        The driver knows three reasons and refuses any other, so the service's own are
        translated here.
        """

        driver_reason = reason if reason in {"cancel", "disconnect", "timeout"} else "cancel"
        with reclaiming(submission.request_ids, submission.work_kind):
            self._driver.abort_submission(submission, reason=driver_reason)

    def _cancel_state(
        self,
        state: _ChildState,
        *,
        reason: str,
        error: BaseException | None = None,
    ) -> None:
        """Release one child, then answer it."""

        if state.terminal:
            return
        if state.submission is not None:
            self._reclaim_submission(state.submission, reason=reason)
        if error is None:
            if reason == "timeout":
                details = FinishDetails(reason="deadline_exceeded", deadline_exceeded=True)
            elif reason == "client_backpressure":
                details = FinishDetails(
                    reason="cancelled",
                    cancelled=True,
                    budget_pressure="client_backpressure",
                )
            else:
                details = FinishDetails(reason="cancelled", cancelled=True)
            error = GenerationCancelled(details)
        else:
            details = FinishDetails(reason="error")
        self._publish_terminal(state, generation_output=None, finish_details=details, error=error)

    def _publish_terminal(
        self,
        state: _ChildState,
        *,
        generation_output: GenerationOutput | None,
        finish_details: FinishDetails,
        error: BaseException | None = None,
    ) -> None:
        state.terminal = True
        self._states_by_service_id.pop(state.service_request_id, None)
        if state.backend_request_id is not None:
            self._states_by_backend_id.pop(state.backend_request_id, None)
        published = state.collector.publish(
            EngineOutput(
                kind=OutputKind.TERMINAL,
                request_id=state.service_request_id,
                generated_token_ids=tuple(state.token_ids),
                finish_reason=finish_details.reason,
                generation_output=generation_output,
                error=error,
            )
        )
        if not published:
            raise AssertionError("terminal publication must not block the engine driver")
        self._notify_output()

    def _notify_output(self) -> None:
        with self._output_condition:
            self._output_condition.notify_all()

    def _retire_expired_state(self, state: _ChildState) -> bool:
        ended = _ended_details(state.request)
        if ended is None:
            return False
        self._cancel_state(state, reason="timeout" if ended.deadline_exceeded else "disconnect")
        return True

    def _fail_pending_commands(self, error: BaseException) -> None:
        while True:
            try:
                command = self._held.popleft() if self._held else self._commands.get_nowait()
            except queue.Empty:
                return
            self._stopped_waiting(command)
            if command.kind == "shutdown":
                # Shutdown queued during fatal cleanup only asks the driver to
                # stop, which the failing tick already did. Acknowledge it
                # instead of reporting the fatal error as a close failure.
                command.response.finish(value=True)
                continue
            states = (command.state,) if command.state is not None else command.states
            for state in states:
                self._cancel_state(state, reason="driver_error", error=error)
            command.response.finish(error=error)

    def _fail_all(self, error: BaseException | None = None) -> None:
        """Answer every child left when the driver stops, as cancelled if nothing failed.

        ``driver.close`` follows and takes back whatever is still held, so a release that
        fails here is told to its own child and keeps no other waiting.
        """

        reason = "shutdown" if error is None else "driver_error"
        for state in tuple(self._states_by_service_id.values()):
            try:
                self._cancel_state(state, reason=reason, error=error)
            except SubmissionReclaimFailed as exc:
                self._publish_terminal(
                    state, generation_output=None, finish_details=FinishDetails(reason="error"),
                    error=error or exc,
                )


def _ended_details(request: GenerationRequest) -> FinishDetails | None:
    """Why a request that has not started should no longer run, if it should not."""

    if generation_deadline_expired(request.deadline_at):
        return FinishDetails(reason="deadline_exceeded", deadline_exceeded=True)
    token = request.cancellation_token
    if token is None or not (
        getattr(token, "cancel_requested", False) or getattr(token, "cancelled", False)
    ):
        return None
    if FinishDetails.from_value(getattr(token, "finish_details", None)).deadline_exceeded:
        return FinishDetails(reason="deadline_exceeded", deadline_exceeded=True)
    return FinishDetails(reason="cancelled", cancelled=True)


def _split_generation_request(request: GenerationRequest) -> tuple[GenerationRequest, ...]:
    children: list[GenerationRequest] = []
    for row_index, prompt in enumerate(request.prompts):
        row_seeds = (request.row_seeds[row_index],) if request.row_seeds else ()
        children.append(replace(request, prompts=(prompt,), row_seeds=row_seeds))
    return tuple(children)


def _with_result_diagnostics(
    chunk: GenerationStreamChunk, output: GenerationOutput | None,
) -> GenerationStreamChunk:
    """The finishing chunk with the diagnostics of the complete result, such as the reused prompt tokens.

    A model reports those once per request, so a streamed request must not lose them.
    """

    report = None if output is None else output.telemetry
    if report is None or not report.diagnostics:
        return chunk
    if chunk.telemetry is None:
        return replace(chunk, telemetry=report)
    diagnostics = {**report.diagnostics, **(chunk.telemetry.diagnostics or {})}
    return replace(chunk, telemetry=replace(chunk.telemetry, diagnostics=diagnostics))


def _stream_chunk_for_choice(
    chunk: GenerationStreamChunk,
    choice_index: int,
) -> GenerationStreamChunk:
    telemetry = chunk.telemetry
    if telemetry is not None:
        decode_state = replace(telemetry.decode_state, row_index=int(choice_index))
        telemetry = replace(telemetry, decode_state=decode_state)
    else:
        telemetry = None
    return replace(chunk, telemetry=telemetry)


__all__ = [
    "EngineCommandTimeout",
    "EngineService",
    "EngineServiceClosed",
    "EngineServiceHandle",
]
