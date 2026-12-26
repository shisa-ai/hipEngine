"""Shared streaming lifecycle contracts for single completion and chat SSE.

The two single-request stream handlers share preparation, batcher submission,
request-control cancellation, error handling, usage accounting and cleanup.
These cases pin that shared boundary under chunk-boundary variation, partial
delivery followed by failure or disconnect, and terminal event ordering.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from hipengine.generation import (
    FinishDetails,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
    GenerationStreamChunk,
    TokenLogprob,
)
from hipengine.server import ServerConfig, create_app
from tests.support.server_api_fakes import BlockingPrepareFakeLLM, FakeLLM
from tests.support.server_api_support import _sse_payloads


def _endpoint(chat: bool) -> str:
    return "/v1/chat/completions" if chat else "/v1/completions"


def _body(chat: bool, *, stream: bool, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fake-model",
        "max_tokens": 32,
        "stream": stream,
        **extra,
    }
    if chat:
        body["messages"] = [{"role": "user", "content": "hello"}]
    else:
        body["prompt"] = "hello"
    return body


def _partition_text(text: str, partition: str) -> list[str]:
    if partition == "one":
        return [text]
    if partition == "chars":
        return list(text)
    if partition == "two":
        middle = len(text) // 2
        return [text[:middle], text[middle:]]
    if partition == "empty":
        return ["", text[:3], "", text[3:], ""]
    raise AssertionError(f"unknown partition {partition!r}")


def _frame_payload(frame: str) -> dict[str, Any] | None:
    for line in frame.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data == "[DONE]":
            return None
        return json.loads(data)
    return None


def _choice_content_text(choice: Mapping[str, Any], chat: bool) -> str:
    if chat:
        delta = choice.get("delta") or {}
        return str(delta.get("content") or "") + str(delta.get("reasoning_content") or "")
    return str(choice.get("text") or "")


async def _asgi_stream(
    app: Any,
    endpoint: str,
    body: Mapping[str, Any],
    *,
    on_body: Callable[[str], None] | None = None,
    should_disconnect: Callable[[str], bool] | None = None,
    refuse: Callable[[str], bool] | None = None,
    spec_version: str = "2.0",
    timeout: float = 5.0,
) -> tuple[int, str]:
    """Run one streaming request directly through ASGI with a controllable receive.

    A client that leaves shows in the receive channel, or in a write that fails: that of a frame to ``refuse``.
    """

    raw = json.dumps(body).encode()
    request_sent = False
    disconnect = asyncio.Event()
    frames: list[str] = []
    status = {"code": 0}

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": raw, "more_body": False}
        if should_disconnect is None:
            await asyncio.sleep(3600)
            return {"type": "http.disconnect"}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: Mapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            status["code"] = int(message["status"])
        elif message["type"] == "http.response.body":
            body_bytes = message.get("body", b"")
            if not body_bytes:
                return
            frame = body_bytes.decode()
            if refuse is not None and refuse(frame):
                raise OSError("the client has left")
            frames.append(frame)
            if on_body is not None:
                on_body(frame)
            if should_disconnect is not None and should_disconnect(frame):
                disconnect.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": endpoint,
        "raw_path": endpoint.encode(),
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=timeout)
    return status["code"], "".join(frames)


def test_completion_deadline_interrupts_stream_preparation(monkeypatch) -> None:
    from functools import partial

    from hipengine.server import request_control

    fake = BlockingPrepareFakeLLM()
    app = create_app(ServerConfig(model="fake", served_model_name="fake-model", eager_load=False), llm=fake)
    monkeypatch.setattr(request_control, "_await_controlled_task_exit", partial(request_control._await_controlled_task_exit, timeout_s=0.05))

    async def run():
        try:
            status, raw = await _asgi_stream(
                app, _endpoint(False),
                {**_body(False, stream=True), "prompt": "SLOW-PREP", "timeout_ms": 150}, timeout=2,
            )
            assert fake.tokenize_entered.is_set() and not fake.tokenize_release.is_set()
            assert status == 200 and raw.endswith("data: [DONE]\n\n")
            payload, = _sse_payloads(raw)
            assert payload["error"]["code"] == "deadline_exceeded"
            assert payload["error"]["hipengine"]["status_code"] == 408
            assert app.state.hipengine_generation_batcher.queue_depth() == 0
            assert app.state.hipengine_server_metrics.request_failed_total == 1
        finally:
            fake.tokenize_release.set()
            fake.stream_stop.set()

    asyncio.run(run())


class _SilentThenAnswerLLM(FakeLLM):
    """Reads its prompt for a while, as a long one takes, and then answers."""

    def __init__(self, silence: float) -> None:
        super().__init__()
        self.silence = silence

    def stream_detailed(self, prompt: str, sampling_params: Any):
        del prompt, sampling_params
        time.sleep(self.silence)
        yield GenerationStreamChunk(text="alpha")
        yield GenerationStreamChunk(text=" beta")


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("silence,sent", [(0.5, True), (0.0, False)])
def test_a_silent_stream_sends_comments_until_it_has_an_event(monkeypatch, chat, silence, sent) -> None:
    from hipengine.server import generation_stream

    monkeypatch.setattr(generation_stream, "_KEEPALIVE_SECONDS", 0.1 if sent else 5.0)
    app = create_app(
        ServerConfig(model="fake", served_model_name="fake-model", eager_load=False), llm=_SilentThenAnswerLLM(silence),
    )
    frames: list[str] = []
    status, raw = asyncio.run(_asgi_stream(app, _endpoint(chat), _body(chat, stream=True), on_body=frames.append))
    assert status == 200 and raw.endswith("data: [DONE]\n\n")
    comments = [frame for frame in frames if frame.startswith(":")]
    assert set(comments) == ({": keepalive\n\n"} if sent else set())
    assert not sent or 2 <= len(comments) <= 6
    # Each frame is one whole event or one whole comment, and the answer is intact.
    assert all(frame.startswith(("data: ", ": ")) and frame.endswith("\n\n") for frame in frames)
    assert "".join(
        _choice_content_text(choice, chat) for payload in _sse_payloads(raw) for choice in payload["choices"]
    ) == "alpha beta"


def test_a_client_that_leaves_during_the_silence_ends_the_request(monkeypatch) -> None:
    from hipengine.server import generation_stream

    monkeypatch.setattr(generation_stream, "_KEEPALIVE_SECONDS", 0.05)
    fake = _DisconnectableLLM(())
    app = create_app(ServerConfig(model="fake", served_model_name="fake-model", eager_load=False), llm=fake)
    asyncio.run(_asgi_stream(app, _endpoint(True), _body(True, stream=True), should_disconnect=lambda f: f[0] == ":"))
    assert fake.cancel_seen.wait(2.0) and fake.closed.wait(2.0)
    assert app.state.hipengine_generation_batcher.queue_depth() == 0


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("chunks", [(), ("alpha",)], ids=["before the first token", "between tokens"])
def test_a_comment_that_cannot_be_sent_ends_the_request(monkeypatch, chat, spec_version, chunks) -> None:
    """MERGE-R1. The receive channel stays silent, so the failed write is the only sign that the client has left."""
    from hipengine.server import generation_stream

    monkeypatch.setattr(generation_stream, "_KEEPALIVE_SECONDS", 0.05)
    ended, sent, begin = [], [], generation_stream._OwnedStreamingResponse.__init__

    async def cleanup() -> None:
        ended.append(1)

    def init(self, events, lifecycle) -> None:
        begin(self, events, lifecycle)
        lifecycle.on_end(cleanup)

    monkeypatch.setattr(generation_stream._OwnedStreamingResponse, "__init__", init)
    fake = _DisconnectableLLM(chunks)
    app = create_app(ServerConfig(model="fake", served_model_name="fake-model", eager_load=False), llm=fake)
    refused = []

    def refuse(frame: str) -> bool:
        refused.append(frame) if refused or frame[0] == ":" else sent.append(frame)
        return bool(refused)

    with pytest.raises((ClientDisconnect, OSError)):
        asyncio.run(_asgi_stream(
            app, _endpoint(chat), _body(chat, stream=True), refuse=refuse, spec_version=spec_version))
    assert fake.cancel_seen.wait(2.0) and fake.closed.wait(2.0)
    assert refused == [": keepalive\n\n"] and any("alpha" in frame for frame in sent) == bool(chunks)
    metrics = app.state.hipengine_server_metrics
    assert ended == [1] and metrics.request_cancelled_total == metrics.request_failed_total == 1
    assert app.state.hipengine_generation_batcher.queue_depth() == 0


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("ending", ["done", "error"])
def test_a_stream_ends_while_a_comment_is_being_sent(monkeypatch, spec_version, ending) -> None:
    from hipengine.server import generation_stream

    monkeypatch.setattr(generation_stream, "_KEEPALIVE_SECONDS", 0.05)
    sent, ended = [], []

    async def run() -> None:
        comment = asyncio.Event()

        async def events():
            await comment.wait()  # The comment is on its way now, and takes a while.
            if ending == "error":
                raise ValueError("no answer")
            yield "data: [DONE]\n\n"

        async def cancel() -> None:
            ended.append(1)

        async def send(message) -> None:
            if message.get("body", b"").startswith(b":"):
                comment.set()
                await asyncio.sleep(0.03)
            sent.append((message["type"], message.get("body"), message.get("more_body")))

        response = generation_stream._OwnedStreamingResponse(events(), SimpleNamespace(cancel=cancel))
        call = response({"type": "http", "asgi": {"spec_version": spec_version}}, asyncio.Event().wait, send)
        if ending == "error":
            with pytest.raises(ValueError, match="no answer"):
                await asyncio.wait_for(call, 5)
        else:
            await asyncio.wait_for(call, 5)
        at_the_end = len(sent)
        await asyncio.sleep(0.15)
        assert len(sent) == at_the_end and ended == [1]  # Nothing follows the end, and it comes once.

    asyncio.run(run())
    assert sent[0][0] == "http.response.start"
    if ending == "done":
        assert [body for _type, body, _more in sent[1:]] == [b": keepalive\n\n", b"data: [DONE]\n\n", b""]
        assert sent[-1][2] is False


class _FailingAfterChunksLLM(FakeLLM):
    def __init__(self, chunks: tuple[str, ...], error: BaseException) -> None:
        super().__init__()
        self.chunks = chunks
        self.error = error
        self.closed = threading.Event()

    def stream_detailed(self, prompt: str, sampling_params: Any):
        del prompt, sampling_params
        try:
            for text in self.chunks:
                yield GenerationStreamChunk(text=text)
            raise self.error
        finally:
            self.closed.set()


@pytest.mark.parametrize("chat", [False, True])
def test_failure_count_precedes_backend_exception_formatting(chat):
    counts = []

    class BackendFault(RuntimeError):
        def __str__(self):
            counts.append(app.state.hipengine_server_metrics.request_failed_total)
            return "backend failure"

    app = create_app(
        ServerConfig(model="fake", served_model_name="fake-model", eager_load=False),
        llm=_FailingAfterChunksLLM(("alpha",), BackendFault()),
    )
    response = TestClient(app).post(_endpoint(chat), json=_body(chat, stream=True))
    assert _sse_payloads(response.text)[-1]["error"]["code"] == "generation_failed"
    assert counts and all(count == 1 for count in counts)
    assert app.state.hipengine_server_metrics.request_failed_total == 1


class _CancelledAfterChunksLLM(FakeLLM):
    supports_controlled_streaming = True

    def __init__(self, chunks: tuple[str, ...]) -> None:
        super().__init__()
        self.chunks = chunks
        self.release = threading.Event()
        self.closed = threading.Event()
        self.token = None

    def stream_detailed(self, prompt: str, sampling_params: Any):
        del prompt
        self.token = sampling_params.cancellation_token
        try:
            for text in self.chunks:
                yield GenerationStreamChunk(text=text)
            assert self.release.wait(5.0), "test never confirmed partial delivery"
            assert self.token is not None
            details = FinishDetails(reason="cancelled", cancelled=True)
            self.token.cancel(details)
            raise GenerationCancelled(details)
        finally:
            self.closed.set()


class _DisconnectableLLM(FakeLLM):
    supports_controlled_streaming = True

    def __init__(self, prefix_chunks: tuple[str, ...]) -> None:
        super().__init__()
        self.prefix_chunks = prefix_chunks
        self.token = None
        self.cancel_seen = threading.Event()
        self.closed = threading.Event()

    def stream_detailed(self, prompt: str, sampling_params: Any):
        self.token = sampling_params.cancellation_token
        self.cancel_seen.clear()
        try:
            if "followup" in str(prompt):
                yield GenerationStreamChunk(text="ok")
                return
            for text in self.prefix_chunks:
                yield GenerationStreamChunk(text=text)
            assert self.token is not None
            deadline = time.monotonic() + 2.0
            while not self.token.cancelled and time.monotonic() < deadline:
                time.sleep(0.001)
            if not self.token.cancelled:
                raise AssertionError("disconnect did not cancel the active stream")
            self.cancel_seen.set()
            self.token.raise_if_cancelled()
        finally:
            self.closed.set()


class _LogprobThenErrorLLM(FakeLLM):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error
        self.closed = threading.Event()

    def stream_detailed(self, prompt: str, sampling_params: Any):
        del prompt, sampling_params
        try:
            yield GenerationStreamChunk(
                text="alpha",
                token_logprobs=(
                    TokenLogprob(
                        token_id=1,
                        token_text="alpha",
                        logprob=-0.25,
                        top_logprobs=((1, "alpha", -0.25),),
                    ),
                ),
            )
            yield GenerationStreamChunk(
                text=" beta",
                token_logprobs=(
                    TokenLogprob(
                        token_id=2,
                        token_text=" beta",
                        logprob=-0.5,
                        top_logprobs=((2, " beta", -0.5),),
                    ),
                ),
            )
            raise self.error
        finally:
            self.closed.set()


def _error_for_kind(kind: str) -> BaseException:
    if kind == "deadline_cancelled":
        class ExpiredCancellation(GenerationDeadlineExceeded, GenerationCancelled):
            pass

        return ExpiredCancellation()
    if kind == "deadline":
        return GenerationDeadlineExceeded(deadline_at=time.perf_counter() + 10.0)
    if kind == "execution":
        return GenerationExecutionFailed(
            phase="decode",
            request_ids=(7,),
            work_kind="decode_batch",
            mutation="none",
            reason="sampler row failed",
            error=ValueError("sampler row failed"),
        )
    raise AssertionError(f"unknown error kind {kind!r}")


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("partition", ["one", "chars", "two", "empty"])
def test_single_stream_matches_buffered_output_across_chunk_boundaries(
    chat: bool, partition: str,
) -> None:
    text = "<think>reason here</think>answer text" if chat else "alpha beta gamma"
    chunks = _partition_text(text, partition)
    endpoint = _endpoint(chat)
    stream_options = {"include_usage": True, "include_hipengine": True}

    buffered_fake = FakeLLM(outputs=[text])
    buffered_app = create_app(
        ServerConfig(model="fake", served_model_name="fake-model", eager_load=False),
        llm=buffered_fake,
    )
    buffered_response = TestClient(buffered_app).post(
        endpoint,
        json=_body(chat, stream=False, stream_options=stream_options),
    )
    assert buffered_response.status_code == 200
    buffered = buffered_response.json()
    buffered_choice = buffered["choices"][0]

    live_fake = FakeLLM(outputs=["should-not-stream"], stream_chunks=chunks)
    live_app = create_app(
        ServerConfig(model="fake", served_model_name="fake-model", eager_load=False),
        llm=live_fake,
    )
    response = TestClient(live_app).post(
        endpoint,
        json=_body(chat, stream=True, stream_options=stream_options),
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("data: [DONE]\n\n")
    payloads = _sse_payloads(response.text)
    assert payloads
    assert not any(payload.get("error") for payload in payloads)
    events = [payload["hipengine"]["event"] for payload in payloads]
    assert events[-2:] == ["done", "usage"]
    assert payloads[-1]["choices"] == []
    assert payloads[-1]["usage"] == buffered["usage"]

    if chat:
        assert events[0] == "role"
        assert payloads[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert all(event in {"role", "delta", "done", "usage"} for event in events)
        deltas = [
            choice["delta"]
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        content = "".join(str(delta.get("content") or "") for delta in deltas)
        reasoning = "".join(str(delta.get("reasoning_content") or "") for delta in deltas)
        assert content == buffered_choice["message"]["content"]
        assert reasoning == buffered_choice["message"]["reasoning_content"]
    else:
        assert events[0] == "delta"
        assert "role" not in events
        assert all(event in {"delta", "done", "usage"} for event in events)
        text_out = "".join(
            choice.get("text", "")
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        )
        assert text_out == buffered_choice["text"]

    done = next(
        payload
        for payload in payloads
        if payload.get("choices") and payload["choices"][0].get("finish_reason")
    )
    assert done["choices"][0]["finish_reason"] == buffered_choice["finish_reason"]
    assert (
        done["choices"][0]["finish_details"]["reason"]
        == buffered_choice["finish_details"]["reason"]
    )


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("error_kind", ["deadline", "deadline_cancelled", "execution"])
@pytest.mark.parametrize(
    "chunks",
    [(), ("alpha",), ("alpha", " beta")],
    ids=["none", "one", "two"],
)
def test_partial_stream_then_error_keeps_prefix_and_terminal_order(
    chat: bool, error_kind: str, chunks: tuple[str, ...],
) -> None:
    fake = _FailingAfterChunksLLM(chunks, _error_for_kind(error_kind))
    app = create_app(
        ServerConfig(
            model="fake",
            served_model_name="fake-model",
            eager_load=False,
            generation_batch_window_ms=0.0,
        ),
        llm=fake,
    )
    response = TestClient(app).post(
        _endpoint(chat),
        json=_body(
            chat,
            stream=True,
            stream_options={"include_usage": True, "include_hipengine": True},
        ),
    )

    assert response.status_code == 200
    assert response.text.endswith("data: [DONE]\n\n")
    payloads = _sse_payloads(response.text)
    assert payloads
    errors = [payload for payload in payloads if isinstance(payload.get("error"), dict)]
    assert len(errors) == 1
    assert errors[0] is payloads[-1]
    assert all(payload["hipengine"]["event"] != "usage" for payload in payloads)
    error_payload = errors[0]
    assert error_payload["choices"][0]["finish_reason"] == "error"
    assert not any(
        choice.get("finish_reason") not in (None, "error")
        for payload in payloads
        for choice in payload.get("choices", [])
    )

    if chat:
        assert payloads[0]["hipengine"]["event"] == "role"
        deltas = [
            choice["delta"]
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(str(delta.get("content") or "") for delta in deltas) == "".join(chunks)
        assert all(not delta.get("reasoning_content") for delta in deltas)
    else:
        expected_first = "delta" if chunks else "error"
        assert payloads[0]["hipengine"]["event"] == expected_first
        texts = [
            choice.get("text", "")
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(texts) == "".join(chunks)
        assert all(texts)

    error = error_payload["error"]
    if error_kind in ("deadline", "deadline_cancelled"):
        assert error["code"] == "deadline_exceeded"
        assert error["type"] == "timeout_error"
        assert error["param"] == "timeout_ms"
        assert error["hipengine"]["status_code"] == 408
        assert error["hipengine"]["retryable"] is True
        assert error["finish_details"] == {
            "reason": "deadline_exceeded",
            "deadline_exceeded": True,
        }
        assert error_payload["choices"][0]["finish_details"] == error["finish_details"]
    else:
        assert error["code"] == "execution_failed"
        assert error["type"] == "server_error"
        assert error["hipengine"]["status_code"] == 500
        assert error["hipengine"]["retryable"] is True
        assert error["hipengine"]["execution"]["phase"] == "decode"
        assert error["hipengine"]["execution"]["request_ids"] == [7]

    assert fake.closed.wait(5.0)
    metrics = app.state.hipengine_server_metrics
    assert (
        metrics.request_total,
        metrics.request_completed_total,
        metrics.request_failed_total,
        metrics.request_cancelled_total,
    ) == (1, 0, 1, 0)
    assert app.state.hipengine_generation_batcher.active_requests() == 0
    assert app.state.hipengine_generation_batcher.queue_depth() == 0


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("chunks", [("alpha",), ("alpha", " beta")], ids=["one", "two"])
def test_partial_stream_cancellation_reports_usage_before_error(
    chat: bool, chunks: tuple[str, ...],
) -> None:
    fake = _CancelledAfterChunksLLM(chunks)
    app = create_app(
        ServerConfig(
            model="fake",
            served_model_name="fake-model",
            eager_load=False,
            metrics="prometheus",
            generation_batch_window_ms=0.0,
        ),
        llm=fake,
    )
    content_seen = 0

    def on_body(frame: str) -> None:
        nonlocal content_seen
        payload = _frame_payload(frame)
        if payload is None:
            return
        if any(_choice_content_text(choice, chat) for choice in payload.get("choices", [])):
            content_seen += 1
            if content_seen >= len(chunks):
                fake.release.set()

    body = _body(
        chat,
        stream=True,
        stream_options={"include_usage": True, "include_hipengine": True},
    )
    try:
        status, raw = asyncio.run(
            _asgi_stream(app, _endpoint(chat), body, on_body=on_body)
        )
    finally:
        fake.release.set()

    assert status == 200
    assert raw.endswith("data: [DONE]\n\n")
    payloads = _sse_payloads(raw)
    assert payloads
    events = [payload["hipengine"]["event"] for payload in payloads]
    assert events[-2:] == ["usage", "error"]
    if chat:
        assert events[0] == "role"
        assert all(event in {"role", "delta", "usage", "error"} for event in events)
        deltas = [
            choice["delta"]
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(str(delta.get("content") or "") for delta in deltas) == "".join(chunks)
    else:
        assert events[0] == "delta"
        assert all(event in {"delta", "usage", "error"} for event in events)
        texts = [
            choice.get("text", "")
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(texts) == "".join(chunks)

    usage_payload = payloads[-2]
    assert usage_payload["choices"] == []
    usage = usage_payload["usage"]
    assert usage["completion_tokens"] == fake.count_tokens("".join(chunks))
    assert usage["prompt_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage_payload["hipengine"]["usage"] == usage

    error_payload = payloads[-1]
    error = error_payload["error"]
    assert error["code"] == "cancelled"
    assert error["type"] == "cancelled_error"
    assert error["hipengine"]["status_code"] == 499
    assert error["hipengine"]["retryable"] is True
    assert error["finish_details"] == {"reason": "cancelled", "cancelled": True}
    assert error_payload["choices"][0]["finish_reason"] == "error"
    assert error_payload["choices"][0]["finish_details"] == error["finish_details"]

    assert fake.token is not None
    assert fake.token.cancelled is True
    assert fake.token.finish_details.to_json_dict() == {
        "reason": "cancelled",
        "cancelled": True,
    }
    assert fake.closed.wait(5.0)
    metrics = app.state.hipengine_server_metrics
    assert (
        metrics.request_total,
        metrics.request_completed_total,
        metrics.request_failed_total,
        metrics.request_cancelled_total,
    ) == (1, 0, 1, 1)
    assert app.state.hipengine_generation_batcher.active_requests() == 0
    assert app.state.hipengine_generation_batcher.queue_depth() == 0


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize(
    "prefix_chunks",
    [("alpha",), ("alpha", " beta")],
    ids=["one", "two"],
)
def test_asgi_disconnect_after_partial_delivery_cancels_and_releases(
    chat: bool, prefix_chunks: tuple[str, ...],
) -> None:
    fake = _DisconnectableLLM(prefix_chunks)
    app = create_app(
        ServerConfig(
            model="fake",
            served_model_name="fake-model",
            eager_load=False,
            metrics="prometheus",
            generation_batch_window_ms=0.0,
        ),
        llm=fake,
    )

    async def run() -> None:
        seen_content = 0

        def should_disconnect(frame: str) -> bool:
            nonlocal seen_content
            payload = _frame_payload(frame)
            if payload is None:
                return False
            for choice in payload.get("choices", []):
                if _choice_content_text(choice, chat):
                    seen_content += 1
            return seen_content >= len(prefix_chunks)

        body = _body(
            chat,
            stream=True,
            stream_options={"include_usage": True, "include_hipengine": True},
        )
        status, raw = await _asgi_stream(
            app,
            _endpoint(chat),
            body,
            should_disconnect=should_disconnect,
        )

        assert status == 200
        assert "[DONE]" not in raw
        payloads = _sse_payloads(raw)
        assert not any(payload.get("error") for payload in payloads)
        if chat:
            assert payloads[0]["hipengine"]["event"] == "role"
            deltas = [
                choice["delta"]
                for payload in payloads
                for choice in payload.get("choices", [])
                if choice.get("finish_reason") is None
            ]
            assert "".join(
                str(delta.get("content") or "") for delta in deltas
            ) == "".join(prefix_chunks)
        else:
            texts = [
                choice.get("text", "")
                for payload in payloads
                for choice in payload.get("choices", [])
                if choice.get("finish_reason") is None
            ]
            assert "".join(texts) == "".join(prefix_chunks)

        assert fake.token is not None
        assert fake.token.cancelled is True
        assert fake.token.finish_details.to_json_dict() == {
            "reason": "cancelled",
            "cancelled": True,
        }
        assert fake.cancel_seen.wait(5.0)
        assert fake.closed.wait(5.0)
        metrics = app.state.hipengine_server_metrics
        assert (
            metrics.request_total,
            metrics.request_completed_total,
            metrics.request_failed_total,
            metrics.request_cancelled_total,
        ) == (1, 0, 1, 1)
        assert app.state.hipengine_generation_batcher.active_requests() == 0
        assert app.state.hipengine_generation_batcher.queue_depth() == 0

        followup_body = _body(chat, stream=True)
        if chat:
            followup_body["messages"] = [{"role": "user", "content": "followup"}]
        else:
            followup_body["prompt"] = "followup"
        followup_status, followup_raw = await _asgi_stream(
            app,
            _endpoint(chat),
            followup_body,
        )
        assert followup_status == 200
        assert followup_raw.endswith("data: [DONE]\n\n")
        assert "ok" in followup_raw
        assert (
            metrics.request_total,
            metrics.request_completed_total,
            metrics.request_failed_total,
            metrics.request_cancelled_total,
        ) == (2, 1, 1, 1)
        assert app.state.hipengine_generation_batcher.active_requests() == 0
        assert app.state.hipengine_generation_batcher.queue_depth() == 0

    asyncio.run(run())


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
def test_partial_logprob_stream_then_error_preserves_deltas_and_terminal_order(
    chat: bool,
) -> None:
    fake = _LogprobThenErrorLLM(_error_for_kind("execution"))
    fake.supports_stream_logprobs = True
    app = create_app(
        ServerConfig(model="fake", served_model_name="fake-model", eager_load=False),
        llm=fake,
    )
    extra: dict[str, Any] = {"stream_options": {"include_usage": True, "include_hipengine": True}}
    if chat:
        extra.update(logprobs=True, top_logprobs=1)
    else:
        extra["logprobs"] = 1
    response = TestClient(app).post(
        _endpoint(chat),
        json=_body(chat, stream=True, **extra),
    )

    assert response.status_code == 200
    assert response.text.endswith("data: [DONE]\n\n")
    payloads = _sse_payloads(response.text)
    assert payloads
    error_payload = payloads[-1]
    assert isinstance(error_payload.get("error"), dict)
    assert error_payload["error"]["code"] == "execution_failed"
    assert error_payload["choices"][0]["finish_reason"] == "error"

    if chat:
        assert payloads[0]["hipengine"]["event"] == "role"
        content_payloads = [
            payload
            for payload in payloads
            if any(
                choice.get("delta", {}).get("content")
                for choice in payload.get("choices", [])
            )
        ]
        assert "".join(
            choice["delta"]["content"]
            for payload in content_payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ) == "alpha beta"
        logprob_rows = [
            choice["logprobs"]["content"]
            for payload in content_payloads
            for choice in payload.get("choices", [])
            if choice.get("logprobs")
        ]
        assert [row[0]["token"] for row in logprob_rows] == ["alpha", " beta"]
        assert [row[0]["logprob"] for row in logprob_rows] == [-0.25, -0.5]
    else:
        delta_payloads = [
            payload
            for payload in payloads
            if any(choice.get("text") for choice in payload.get("choices", []))
        ]
        assert "".join(
            choice["text"]
            for payload in delta_payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ) == "alpha beta"
        rows = [
            choice["logprobs"]
            for payload in delta_payloads
            for choice in payload.get("choices", [])
            if choice.get("logprobs")
        ]
        assert [row["tokens"][0] for row in rows] == ["alpha", " beta"]
        assert [row["token_logprobs"][0] for row in rows] == [-0.25, -0.5]

    assert fake.closed.wait(5.0)
    metrics = app.state.hipengine_server_metrics
    assert (
        metrics.request_total,
        metrics.request_completed_total,
        metrics.request_failed_total,
        metrics.request_cancelled_total,
    ) == (1, 0, 1, 0)
    assert app.state.hipengine_generation_batcher.active_requests() == 0
    assert app.state.hipengine_generation_batcher.queue_depth() == 0
