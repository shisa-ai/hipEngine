"""One engine failure gets one answer, whichever endpoint the request used."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from collections.abc import Mapping
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from hipengine.generation import (
    EngineCommandTimeout,
    EngineServiceClosed,
    FinishDetails,
    GenerationAdmissionRejected,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
    GenerationOutput,
    GenerationStreamChunk,
    GenerationTelemetry,
    TokenLogprob,
)
from hipengine.llm import ResidentPreparationError
from hipengine.runtime.memory_admission import MemoryAdmissionRefused, price_memory_admission
from hipengine.server import chat_stream
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig
from hipengine.server.speculation_routing import _MTPCircuitBreaker
from tests.support.server_api_fakes import FakeLLM, ResidentSessionPromptFakeLLM

FAILURES = {
    "deadline": (GenerationDeadlineExceeded, 408, "deadline_exceeded", "failed"),
    "cancelled": (GenerationCancelled, 499, "cancelled", "cancelled"),
    "kv_pool_full": (
        lambda: GenerationAdmissionRejected("kv pool is full", resource="kv_pool_pages"),
        429, "engine_busy", "rejected",
    ),
    "step_failed": (
        lambda: GenerationExecutionFailed(
            phase="decode", request_ids=(7,), work_kind="decode_batch", mutation="none",
            reason="sampler row failed",
        ),
        500, "execution_failed", "failed",
    ),
    "service_closed": (
        lambda: EngineServiceClosed("engine service is closed"), 503, "engine_closed", "failed",
    ),
    "service_stalled": (
        lambda: EngineCommandTimeout("engine did not answer"), 503, "engine_unavailable", "failed",
    ),
    "memory_refused": (
        lambda: MemoryAdmissionRefused(
            price_memory_admission(free_bytes=1, consumers={"kv": 2}, reserve_bytes=0)
        ),
        503, "insufficient_memory", "failed",
    ),
    "resident_refused": (
        lambda: ResidentPreparationError("context is too large"),
        503, "resident_prepare_failed", "failed",
    ),
    "bad_value": (lambda: ValueError("bad value"), 400, "invalid_request", "failed"),
    "not_implemented": (
        lambda: NotImplementedError("no such control"), 400, "unsupported_parameter", "failed",
    ),
    "unexpected": (lambda: RuntimeError("boom"), 500, "generation_failed", "failed"),
}
ENDPOINTS = (
    "completion", "completion_logprobs", "completion_stream", "chat", "chat_stream",
    "chat_stream_many", "chat_image",
)


class RaisingLLM(FakeLLM):
    supports_stream_many = True
    supports_vision = True

    def __init__(self, failure: Any) -> None:
        super().__init__()
        self.failure = failure

    def _raise(self, *_args: Any, **_kwargs: Any) -> Any:
        raise self.failure()

    generate = generate_detailed = generate_multimodal_detailed = _raise

    def stream(self, prompt, sampling_params):
        yield from self._raise()

    def stream_many_detailed(self, prompts, sampling_params):
        yield from self._raise()


def _image_url() -> str:
    image = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    image.new("RGB", (32, 32)).save(data, "PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def _body(endpoint: str) -> tuple[str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": "fake-model", "max_tokens": 4, "stream": "stream" in endpoint,
        "n": 2 if endpoint.endswith("many") else 1,
    }
    if endpoint.startswith("completion"):
        extra = {"logprobs": 1} if endpoint.endswith("logprobs") else {}
        return "/v1/completions", {**body, "prompt": "hi", **extra}
    content: Any = "hi"
    if endpoint == "chat_image":
        content = [
            {"type": "image_url", "image_url": {"url": _image_url()}},
            {"type": "text", "text": "color?"},
        ]
    return "/v1/chat/completions", {**body, "messages": [{"role": "user", "content": content}]}


def _ask(app: Any, endpoint: str, **fields: Any) -> tuple[dict[str, Any], int | None, Mapping[str, str]]:
    """The one error a request ends with, its HTTP status if any, and headers."""

    path, body = _body(endpoint)
    response = TestClient(app, raise_server_exceptions=False).post(
        path, json={**body, **fields}
    )
    if not body["stream"]:
        return response.json()["error"], response.status_code, response.headers
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")
    ]
    errors = [event["error"] for event in events if "error" in event]
    assert len(errors) == 1, response.text
    assert response.text.endswith("data: [DONE]\n\n")
    return errors[0], None, {}


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("name", FAILURES)
def test_a_failure_gets_the_same_answer_on_every_endpoint(name: str, endpoint: str) -> None:
    failure, status, code, outcome = FAILURES[name]
    app = create_app(
        ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
        llm=RaisingLLM(failure),
    )
    error, observed_status, headers = _ask(app, endpoint)
    assert observed_status in (None, status)
    assert error["hipengine"]["status_code"] == status
    assert error["code"] == code
    retryable = name in {
        "deadline", "cancelled", "kv_pool_full", "step_failed", "service_stalled", "memory_refused",
    }
    assert error["hipengine"]["retryable"] is retryable
    if observed_status is not None:
        assert headers["x-should-retry"] == str(retryable).lower()
        assert ("Retry-After" in headers) == (retryable and status in (429, 503))
    counts = app.state.hipengine_server_metrics
    assert counts.request_total == counts.request_failed_total == 1
    assert not app.state.hipengine_request_watch._running
    assert counts.request_cancelled_total == int(outcome == "cancelled")
    assert counts.request_rejected_total == int(outcome == "rejected")
    if status == 429:
        routing = error["hipengine"]["routing"]
        assert routing["overload_source"] == "kv_pool_capacity"
        assert routing["admission"]["resource"] == "kv_pool_pages"
        if observed_status is not None:
            assert headers["Retry-After"] == "1"


@pytest.mark.parametrize("endpoint", [name for name in ENDPOINTS if name != "chat_image"])
@pytest.mark.parametrize("refusal,status,code", [
    ("full", 429, "engine_busy"), ("draining", 429, "engine_busy"),
    ("startup_failed", 503, "startup_failed"),
])
def test_a_queue_refusal_gets_the_same_answer_on_every_endpoint(
    monkeypatch: pytest.MonkeyPatch, refusal: str, status: int, code: str, endpoint: str,
) -> None:
    if endpoint == "completion_logprobs" and refusal != "startup_failed":
        pytest.skip("a logprobs request without speculation does not use the queue")
    engine = FakeLLM()
    engine.supports_stream_many = True
    engine.stream_many_detailed = lambda *_: pytest.fail("a refused request ran")
    app = create_app(
        ServerConfig(
            model="fake-path", served_model_name="fake-model", eager_load=False,
            max_queued_requests=3, queue_retry_after_seconds=2,
        ),
        llm=engine,
    )
    batcher = app.state.hipengine_generation_batcher
    if refusal == "full":
        monkeypatch.setattr(batcher, "queue_depth", lambda: 3)
    elif refusal == "draining":
        monkeypatch.setattr(batcher, "_accepting", False)
    else:
        batcher.startup_failed_stage = "chat_smoke"
    error, observed_status, headers = _ask(app, endpoint)
    assert error["code"] == code and observed_status in (None, status)
    assert not engine.calls and not engine.stream_calls
    counts = app.state.hipengine_server_metrics
    assert counts.request_total == 1 and counts.request_rejected_total == int(status == 429)
    if status == 429:
        routing = error["hipengine"]["routing"]
        assert routing["reason"] == "engine_busy"
        assert routing["overload_source"] == "generation_queue_cap"
        assert routing["max_queued_requests"] == 3
        if observed_status is not None:
            assert headers["Retry-After"] == "2"


@pytest.mark.parametrize("endpoint", ["chat", "chat_stream", "chat_stream_many"])
def test_a_conflict_in_the_speculation_fields_is_a_400(endpoint: str) -> None:
    app = create_app(
        ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
        llm=RaisingLLM(lambda: AssertionError("a refused request ran")),
    )
    # Refused before any stream opens, so a streaming client gets the status too.
    path, body = _body(endpoint)
    response = TestClient(app).post(path, json={**body, "speculative": True, "speculative_mtp": True})
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["param"]) == ("unsupported_parameter", "speculative")


def test_a_fault_after_generation_is_not_blamed_on_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise ValueError("server bug")

    monkeypatch.setattr(chat_stream, "_scheduler_token_chunks_by_request", broken)
    app = create_app(
        ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
        llm=FakeLLM(),
    )
    error, _, _ = _ask(app, "chat_stream_many")
    assert error["code"] == "generation_failed" and error["hipengine"]["status_code"] == 500


def test_a_memory_refusal_is_not_a_speculation_failure() -> None:
    breaker = _MTPCircuitBreaker(threshold=1)
    scope = breaker.scope(None, ("p",))
    breaker.record_failure(scope, FAILURES["memory_refused"][0]())
    assert not breaker.is_open(scope)
    breaker.record_failure(scope, RuntimeError("boom"))
    assert breaker.is_open(scope)


def test_a_timed_out_request_is_not_also_counted_as_completed() -> None:
    """The engine may answer a cancelled request with the text it had."""

    class PartialAnswerLLM(FakeLLM):
        def generate_detailed(self, prompts, sampling_params):
            token = sampling_params.cancellation_token
            stop_at = time.monotonic() + 5
            while not token.cancelled and time.monotonic() < stop_at:
                time.sleep(0.001)
            return super().generate_detailed(prompts, sampling_params)

    app = create_app(
        ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
        llm=PartialAnswerLLM(),
    )
    response = TestClient(app).post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "hi", "max_tokens": 4, "timeout_ms": 50},
    )
    assert response.status_code == 408
    counts = app.state.hipengine_server_metrics
    assert (counts.request_total, counts.request_failed_total) == (1, 1)
    assert counts.request_completed_total == 0


# Endpoint, request fields, and the formatting step that fails after generation.
AFTER_GENERATION = {
    "completion": ("completion", {}, "completion_endpoint._apply_stop"),
    "completion_stream": ("completion_stream", {}, "completion_endpoint._apply_stop"),
    # Echo is generated in full, then replayed as a stream.
    "completion_buffered_stream": ("completion_stream", {"echo": True}, "completion_endpoint._completion_stream"),
    "chat": ("chat", {}, "chat_answer._chat_finish_details_payload"),
    "chat_stream": ("chat_stream", {}, "chat_stream._chat_finish_details_payload"),
    "chat_stream_many": ("chat_stream_many", {}, "chat_answer._chat_finish_details_payload"),
    "chat_stream_many_live": ("chat_stream_many", {}, "chat_stream._chat_finish_details_payload"),
}


class AnsweringLLM(FakeLLM):
    def stream_many_detailed(self, prompts, sampling_params):
        for index, prompt in enumerate(prompts):
            yield GenerationStreamChunk(
                text=str(prompt),
                telemetry=GenerationTelemetry.from_decode_counts(
                    prompt_tokens=1, generated_tokens=1, row_index=index, phase="answer",
                    sampler_mode="greedy_fast", execution_path="test",
                ),
            )


def _answering_app(name: str) -> Any:
    engine = AnsweringLLM()
    engine.supports_stream_many = name.endswith("_live")
    return create_app(
        ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
        llm=engine,
    )


def _counts(app: Any) -> tuple[int, int, int, int]:
    counts = app.state.hipengine_server_metrics
    return (
        counts.request_total, counts.request_completed_total,
        counts.request_failed_total, counts.request_cancelled_total,
    )


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("name", AFTER_GENERATION)
def test_a_request_is_counted_once_when_its_response_ends(
    monkeypatch: pytest.MonkeyPatch, name: str, fails: bool,
) -> None:
    endpoint, fields, step = AFTER_GENERATION[name]
    app = _answering_app(name)
    if fails:
        def broken(*_: Any, **__: Any) -> Any:
            raise ValueError("formatting bug")

        monkeypatch.setattr(f"hipengine.server.{step}", broken)
        error, status, _ = _ask(app, endpoint, **fields)
        assert status in (None, 500)
        assert error["hipengine"]["status_code"] == 500
        assert error["code"] == ("internal_error" if status else "generation_failed")
    else:
        path, body = _body(endpoint)
        response = TestClient(app).post(path, json={**body, **fields})
        assert response.status_code == 200 and '"error"' not in response.text
    assert _counts(app) == ((1, 0, 1, 0) if fails else (1, 1, 0, 0))


@pytest.mark.parametrize("stream,reply,code", [
    (False, '<tool_call>{"name":"other","arguments":{}}</tool_call>', "invalid_tool_call"),
    (True, "no tool", "tool_required_not_satisfied"),
])
def test_a_rejected_tool_answer_counts_as_one_failure(stream: bool, reply: str, code: str) -> None:
    class ReplyLLM(FakeLLM):
        def generate_detailed(self, prompts, sampling_params):
            return [GenerationOutput(text=reply) for _ in prompts]

        def stream(self, prompt, sampling_params):
            yield reply

    app = create_app(
        ServerConfig(
            model="fake-path", served_model_name="fake-model", eager_load=False,
        ),
        llm=ReplyLLM(),
    )
    error, status, _ = _ask(
        app, "chat_stream" if stream else "chat", tool_choice="required",
        invalid_tool_call_error_mode="hard_error",
        tools=[{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}],
    )
    assert status in (None, 400) and error["code"] == code
    assert _counts(app) == (1, 0, 1, 0)


@pytest.mark.parametrize("name", [name for name in AFTER_GENERATION if "stream" in name])
@pytest.mark.parametrize("answered", [False, True])
def test_a_dropped_stream_is_completed_only_once_its_answer_is(name: str, answered: bool) -> None:
    """A client may hang up on the finish reason; it still got the whole answer."""

    if name in {"completion_buffered_stream", "chat_stream_many"} and not answered:
        pytest.skip("nothing is sent before the answer is complete")
    endpoint, fields, _ = AFTER_GENERATION[name]
    app = _answering_app(name)
    path, body = _body(endpoint)
    payload = json.dumps({**body, **fields}).encode()

    async def run() -> None:
        dropped = asyncio.Event()
        sent_body = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await dropped.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            text = message.get("body", b"").decode()
            finished = '"finish_reason":"' in text.replace(" ", "")
            if text and (finished if answered else True):
                dropped.set()
                await asyncio.sleep(5)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": path, "raw_path": path.encode(), "query_string": b"", "scheme": "http",
            "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1), "server": ("test", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 4)

    asyncio.run(run())
    assert _counts(app) == ((1, 1, 0, 0) if answered else (1, 0, 1, 1))


@pytest.mark.parametrize("fields", [{"speculative_mtp": True}, {"speculative": {"provider": "draft"}}])
@pytest.mark.parametrize("name", ["chat", "chat_stream", "chat_stream_many", "chat_stream_many_live"])
def test_explicit_speculation_the_model_lacks_is_refused_everywhere(
    name: str, fields: dict[str, Any],
) -> None:
    error, _, _ = _ask(_answering_app(name), AFTER_GENERATION[name][0], **fields)
    assert (error["code"], error["param"]) == ("unsupported_feature", next(iter(fields)))


def _session_app(llm: Any) -> Any:
    return create_app(
        ServerConfig(
            model="fake-path", served_model_name="fake-model", eager_load=False,
            max_chat_sessions=1,
        ),
        llm=llm,
    )


@pytest.mark.parametrize("fields", [{}, {"logprobs": True}])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("resident_kv", [False, True])
def test_a_streamed_turn_is_stored_like_a_buffered_one(
    resident_kv: bool, stream: bool, fields: dict[str, Any],
) -> None:
    class SessionLLM(ResidentSessionPromptFakeLLM):
        supports_resident_session_kv = resident_kv

        def generate_detailed(self, prompts, sampling_params):
            return [
                GenerationOutput(
                    text="reply", token_logprobs=(TokenLogprob(token_id=1, token_text="reply", logprob=0.0),),
                )
                for _ in prompts
            ]

        def stream(self, prompt, sampling_params):
            yield from ("re", "ply")

    app = _session_app(SessionLLM())
    client = TestClient(app)
    body = {**_body("chat")[1], **fields, "stream": stream, "session": {"id": "a"}}
    assert '"error"' not in client.post("/v1/chat/completions", json=body).text
    record = app.state.hipengine_chat_sessions["a"]
    assert [message["role"] for message in record.messages] == ["user", "assistant"]
    assert record.messages[-1]["content"] == "reply"
    assert not app.state.hipengine_chat_session_pending


@pytest.mark.parametrize("fails", [False, True])
def test_a_new_session_stays_reserved_until_its_stream_ends(fails: bool) -> None:
    pending: list[set[str]] = []

    class WatchingLLM(ResidentSessionPromptFakeLLM):
        def stream(self, prompt, sampling_params):
            pending.append(set(app.state.hipengine_chat_session_pending))
            yield "reply"
            if fails:
                raise GenerationCancelled

    app = _session_app(WatchingLLM())
    body = {**_body("chat")[1], "stream": True, "session": {"id": "a"}}
    response = TestClient(app).post("/v1/chat/completions", json=body)
    assert pending == [{"a"}] and not app.state.hipengine_chat_session_pending
    roles = [message["role"] for message in app.state.hipengine_chat_sessions["a"].messages]
    assert roles == (["user"] if fails else ["user", "assistant"])
    if fails:
        assert '"cache_action":"append_prompt_only"' in response.text


_LOOK = {"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"look","argu',
        "<tool_call><function=lo",
        "<tool_call><function=look><parameter=city>Par",
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_tool_call_cut_off_by_the_length_limit_says_so(stream: bool, text: str) -> None:
    finish = FinishDetails(reason="length", length_limit=4)

    class CutOffLLM(FakeLLM):
        def generate_detailed(self, prompts, sampling_params):
            return [GenerationOutput(text=text, finish_details=finish) for _ in prompts]

        def stream_detailed(self, prompt, sampling_params):
            yield GenerationStreamChunk(text=text, finish_details=finish)

    body = {
        **_body("chat")[1], "stream": stream, "tools": [_LOOK], "tool_choice": "required",
    }
    text_ = TestClient(_session_app(CutOffLLM())).post("/v1/chat/completions", json=body).text
    assert '"finish_reason":"length"' in text_ and '"error"' not in text_


def test_a_stream_nobody_reads_still_ends_its_request() -> None:
    app = _session_app(ResidentSessionPromptFakeLLM())
    path, body = _body("chat")
    payload = json.dumps({**body, "stream": True, "session": {"id": "a"}}).encode()

    bodies = [payload]

    async def receive() -> dict[str, Any]:
        if not bodies:
            await asyncio.Event().wait()
        return {"type": "http.request", "body": bodies.pop(), "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        raise OSError("client left before the response started")

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "path": path, "raw_path": path.encode(), "query_string": b"", "scheme": "http",
        "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1), "server": ("test", 80),
    }
    with pytest.raises(BaseException):  # noqa: B017 - the server's wrapper varies
        asyncio.run(app(scope, receive, send))
    assert not app.state.hipengine_chat_session_pending
    assert _counts(app) == (1, 0, 1, 1)


def test_a_streamed_call_to_an_unknown_tool_is_the_models_error() -> None:
    text = "<tool_call><function=other></function></tool_call>"
    app = _session_app(FakeLLM(outputs=[text], stream_chunks=[text]))
    error, _, _ = _ask(app, "chat_stream", tools=[_LOOK], tool_choice="required")
    assert error["code"] == "invalid_tool_call"
    assert _counts(app) == (1, 0, 1, 0)


def test_a_cancelled_stream_of_several_choices_reports_what_it_delivered() -> None:
    class CancelledRowsLLM(FakeLLM):
        supports_controlled_streaming = True
        supports_stream_many = True

        def stream_many_detailed(self, prompts, sampling_params):
            for row, _ in enumerate(prompts):
                yield GenerationStreamChunk(
                    text="word",
                    telemetry=GenerationTelemetry(decode_state={"row_index": row}),
                )
            raise GenerationCancelled

    path, body = _body("chat_stream_many")
    response = TestClient(_session_app(CancelledRowsLLM())).post(
        path, json={**body, "stream_options": {"include_usage": True}},
    )
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")
    ]
    usage, = [event["usage"] for event in events if event.get("usage")]
    assert usage["completion_tokens"] > 0
    assert events[-1]["error"]["code"] == "cancelled"
