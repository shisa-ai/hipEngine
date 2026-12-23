"""One engine failure gets one answer, whichever endpoint the request used."""

from __future__ import annotations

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
    GenerationAdmissionRejected,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
)
from hipengine.llm import ResidentPreparationError
from hipengine.runtime.memory_admission import MemoryAdmissionRefused, price_memory_admission
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig
from hipengine.server.speculation_routing import _MTPCircuitBreaker
from tests.support.server_api_fakes import FakeLLM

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


def _ask(app: Any, endpoint: str) -> tuple[dict[str, Any], int | None, Mapping[str, str]]:
    """The one error a request ends with, its HTTP status if any, and headers."""

    path, body = _body(endpoint)
    response = TestClient(app, raise_server_exceptions=False).post(path, json=body)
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
    from hipengine.server import api

    def broken(*_: Any, **__: Any) -> None:
        raise ValueError("server bug")

    monkeypatch.setattr(api, "_scheduler_token_chunks_by_request", broken)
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
