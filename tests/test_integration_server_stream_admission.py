"""Deadline admission while a single SSE request waits for the session lock.

The single completion and chat stream paths both prepare under ``session_lock``
and wrap that preparation in request-control polling. This case holds the first
request inside SSE preparation while it owns the lock, then sends a second
request with a short deadline so the second expires waiting for the lock rather
than reaching generation. Chat has an earlier lock acquisition in its pre-SSE
``prepare_prompt``, so both chat responses are started first and the barrier is
armed only for the inner SSE ``prepare_stream`` acquisition.
"""
from __future__ import annotations

import asyncio
from functools import partial
import threading
from typing import Any

import pytest
from fastapi import Request

from hipengine.server import ServerConfig, create_app
from hipengine.server import generation_service, prompt_tokens, request_control, speculation_routing
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from tests.support.server_api_fakes import FakeLLM
from tests.support.server_api_support import _sse_payloads


class _BarrierPrepareFakeLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__(stream_chunks=["ok"])
        self.prepare_entered = threading.Event()
        self.prepare_release = threading.Event()
        self.block_next_prepare = False

    def prepare(self, *, max_sequence_length=None, sampling_params):
        if self.block_next_prepare:
            self.block_next_prepare = False
            self.prepare_entered.set()
            assert self.prepare_release.wait(5.0)
        return super().prepare(
            max_sequence_length=max_sequence_length,
            sampling_params=sampling_params,
        )


def _endpoint(app: Any, chat: bool):
    path = "/v1/chat/completions" if chat else "/v1/completions"
    return next(route.endpoint for route in app.routes if route.path == path)


def _raw_request(path: str) -> Request:
    async def receive() -> dict[str, Any]:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
            "query_string": b"",
        },
        receive,
    )


def _body(chat: bool, content: str, *, timeout_ms: int | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fake-model",
        "max_tokens": 8,
        "stream": True,
        "stream_options": {"include_usage": True, "include_hipengine": True},
    }
    if timeout_ms is not None:
        body["timeout_ms"] = timeout_ms
    if chat:
        body["messages"] = [{"role": "user", "content": content}]
    else:
        body["prompt"] = content
    return body


async def _start_response(app: Any, chat: bool, body: dict[str, Any]) -> Any:
    path = "/v1/chat/completions" if chat else "/v1/completions"
    request = ChatCompletionRequest(**body) if chat else CompletionRequest(**body)
    response = await _endpoint(app, chat)(request, _raw_request(path), "anonymous")
    assert response.status_code == 200
    assert response.media_type == "text/event-stream"
    return response


async def _collect(response: Any) -> str:
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    return "".join(chunks)


def _assert_stream_ok(raw: str, chat: bool) -> None:
    assert raw.endswith("data: [DONE]\n\n")
    payloads = _sse_payloads(raw)
    assert payloads
    assert not any(payload.get("error") for payload in payloads)
    if chat:
        deltas = [
            choice["delta"]
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(str(delta.get("content") or "") for delta in deltas) == "ok"
    else:
        texts = [
            choice.get("text", "")
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is None
        ]
        assert "".join(texts) == "ok"


@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("release_during_cleanup", [False, True])
def test_single_stream_deadline_while_waiting_for_session_lock(
    chat: bool, release_during_cleanup: bool, monkeypatch,
) -> None:
    fake = _BarrierPrepareFakeLLM()
    app = create_app(
        ServerConfig(
            model="fake",
            served_model_name="fake-model",
            eager_load=False,
        ),
        llm=fake,
    )
    first_prompt = "first-held"
    expired_prompt = "expired-waiter"
    followup_prompt = "followup-ok"
    entered = threading.Event()
    release = threading.Event()
    drain = request_control._await_controlled_task_exit
    routed = []
    route = speculation_routing._generation_route_for_request

    def record_route(config, intent, **kwargs):
        routed.append(str(kwargs["prompts"]))
        return route(config, intent, **kwargs)

    async def release_holder(task):
        # The waiter's token has been cancelled, but its task is still alive.
        release.set()
        await drain(task)

    monkeypatch.setattr(generation_service, "_generation_route_for_request", record_route)
    monkeypatch.setattr(
        request_control, "_await_controlled_task_exit",
        release_holder if release_during_cleanup else partial(drain, timeout_s=0.05),
    )

    if chat:
        fake.prepare_entered = entered
        fake.prepare_release = release
    else:
        original_prepare = prompt_tokens._prepare_prompt_input_async

        async def blocked_prepare(engine, prompt, *, render_ms=0.0):
            if first_prompt in str(prompt):
                entered.set()
                assert await asyncio.to_thread(release.wait, 5.0)
            return await original_prepare(engine, prompt, render_ms=render_ms)

        monkeypatch.setattr(generation_service, "_prepare_prompt_input_async", blocked_prepare)

    async def run() -> None:
        first_response = await _start_response(
            app, chat, _body(chat, first_prompt),
        )
        expired_response = await _start_response(
            app, chat, _body(chat, expired_prompt, timeout_ms=150),
        )

        if chat:
            # Both responses are past the pre-SSE prepare_prompt lock. Clear the
            # fake's cached prepared context so the first response's inner SSE
            # prepare_stream calls prepare() again under its second lock
            # acquisition, and arm the barrier for that call.
            fake.max_sequence_length = None
            fake.block_next_prepare = True

        first_task = asyncio.create_task(_collect(first_response))
        try:
            assert await asyncio.to_thread(entered.wait, 5.0)
            expired_raw = await asyncio.wait_for(
                _collect(expired_response), timeout=2.0,
            )
            assert expired_raw.endswith("data: [DONE]\n\n")
            expired_payloads = _sse_payloads(expired_raw)
            assert len(expired_payloads) == 1
            expired = expired_payloads[0]
            assert expired["error"]["code"] == "deadline_exceeded"
            assert expired["error"]["type"] == "timeout_error"
            assert expired["error"]["param"] == "timeout_ms"
            assert expired["error"]["hipengine"]["status_code"] == 408
            assert expired["error"]["finish_details"] == {
                "reason": "deadline_exceeded",
                "deadline_exceeded": True,
            }
            assert expired["choices"][0]["finish_reason"] == "error"
            assert not any(
                (choice.get("delta") or {}).get("role") is not None
                for payload in expired_payloads
                for choice in payload.get("choices", [])
            )
            assert not any(
                payload.get("hipengine", {}).get("event") == "role"
                for payload in expired_payloads
            )

            release.set()
            first_raw = await asyncio.wait_for(first_task, timeout=5.0)
        finally:
            release.set()
            if not first_task.done():
                first_task.cancel()
                await asyncio.gather(first_task, return_exceptions=True)

        _assert_stream_ok(first_raw, chat)
        assert any(first_prompt in request for request in routed)
        assert not any(expired_prompt in request for request in routed)

        followup_response = await _start_response(
            app, chat, _body(chat, followup_prompt),
        )
        followup_raw = await asyncio.wait_for(
            _collect(followup_response), timeout=5.0,
        )
        _assert_stream_ok(followup_raw, chat)

        streamed_prompts = [str(prompt) for prompt, _ in fake.stream_calls]
        assert len(streamed_prompts) == 2
        assert any(first_prompt in prompt for prompt in streamed_prompts)
        assert any(followup_prompt in prompt for prompt in streamed_prompts)
        assert not any(expired_prompt in prompt for prompt in streamed_prompts)
        assert not any(
            expired_prompt in str(prompt) for prompt, _ in fake.calls
        )
        assert app.state.hipengine_generation_batcher.active_requests() == 0
        assert app.state.hipengine_generation_batcher.queue_depth() == 0

    asyncio.run(run())
