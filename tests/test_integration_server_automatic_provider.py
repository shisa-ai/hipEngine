"""Requests that do not name a provider use an automatic one when it can serve them."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from hipengine.server import create_app
from tests.test_integration_server_speculative_provider import (
    _config,
    _int8_resident,
    _sse_payloads,
    _SpeculativeFakeLLM,
)


class _Automatic(_SpeculativeFakeLLM):
    supports_independent_generation = True
    supports_controlled_streaming = True

    @property
    def speculative_capabilities(self):
        return {**super().speculative_capabilities, "policy": "automatic",
                "processed_target_verification": True,
                "supported_sampling_fields": ["temperature", "stop_token_sequences"]}


def _post(client, stream=False, **body):
    body = {"model": "fake-model", "prompt": "hi", "max_tokens": 2, "stream": stream, **body}
    if stream:
        body["stream_options"] = {"include_usage": True, "include_hipengine": True}
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 200, response.text
    if not stream:
        payload = response.json()
        return payload["choices"][0]["text"], payload["hipengine"]["generation_shape"]["route"]
    return "".join(c.get("text", "") for p in _sse_payloads(response.text)
                   for c in p.get("choices", [])), None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("body", "route"), [
    ({}, "spec"), ({"temperature": 0.6}, "spec"), ({"speculative": True}, "spec"),
    # Opting out, and controls the provider does not declare, decode as usual.
    ({"speculative": False}, "ar"), ({"speculative": {"enabled": False}}, "ar"),
    ({"speculative_mtp": False}, "ar"), ({"speculative_mtp": {"enabled": False}}, "ar"),
    ({"speculative_mtp": False, "speculative": True}, "spec"),
    ({"logit_bias": {"10": 1.0}}, "ar"), ({"temperature": 0.6, "top_k": 3}, "ar"),
    # A filter alone cannot change a greedy token.
    ({"top_k": 3}, "spec"),
])
def test_ordinary_request_uses_an_idle_automatic_provider(stream, body, route):
    with TestClient(create_app(_config(), llm=_Automatic())) as client:
        text, realized = _post(client, stream, **body)
    assert text == f"{route}:hi"
    assert realized in (None, "speculative" if route == "spec" else "default")


class _Found(_Automatic):
    """A drafter the engine found beside the model, which no option names."""

    independent_speculative_provider = "dflash"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("body", "route"), [
    ({}, "spec"), ({"speculative": True}, "spec"), ({"speculative": False}, "ar"), ({"logit_bias": {"10": 1.0}}, "ar"),
])
def test_a_drafter_found_beside_the_model_serves_like_a_named_one(stream, body, route):
    config = _config(speculative_provider=None, draft_model=None)
    with TestClient(create_app(config, llm=_Found())) as client:
        assert _post(client, stream, **body)[0] == f"{route}:hi"
        block = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]
    assert (block["configured_provider"], block["policy"], block["serving_route"]) == ("dflash", "automatic", True)


def test_two_choices_and_int8_kv_decode_as_usual():
    for fake, body in ((_Automatic(), {"n": 2}), (_int8_resident(_Automatic()), {})):
        with TestClient(create_app(_config(), llm=fake)) as client:
            assert _post(client, **body)[0] == "ar:hi"
        assert not fake.speculative_calls


def test_capabilities_report_the_automatic_policy():
    with TestClient(create_app(_config(), llm=_Automatic())) as client:
        block = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]
    assert (block["policy"], block["default_enabled"]) == ("automatic", True)


@pytest.mark.parametrize("first_stream", [False, True])
@pytest.mark.parametrize("second_stream", [False, True])
def test_request_arriving_during_a_draft_joins_the_ordinary_batch(first_stream, second_stream):
    """The second request must neither wait for the first nor share its provider."""
    fake, running, release = _Automatic(), threading.Event(), threading.Event()
    generate, stream = fake.generate_speculative_detailed, fake.stream_speculative_detailed

    def slow_generate(prompts, params):
        running.set()
        assert release.wait(20)
        return generate(prompts, params)

    def slow_stream(prompt, params):
        running.set()
        assert release.wait(20)
        yield from stream(prompt, params)

    fake.generate_speculative_detailed, fake.stream_speculative_detailed = slow_generate, slow_stream
    with TestClient(create_app(_config(), llm=fake)) as client, ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(_post, client, first_stream)
            assert running.wait(10)
            second = pool.submit(_post, client, second_stream, prompt="later").result(timeout=10)
            assert second[0] == "ar:later" and second[1] in (None, "default")
            assert not first.done()
        finally:
            release.set()
        assert first.result(timeout=10)[0] == "spec:hi"
        # Idle again.
        deadline = time.monotonic() + 5
        while _post(client)[0] != "spec:hi":
            assert time.monotonic() < deadline


class _Wide(_Automatic):
    @property
    def speculative_capabilities(self):
        return {**super().speculative_capabilities, "max_active_requests": 2}


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_for_two_requests_drafts_for_two_and_leaves_the_third_to_the_batch(stream):
    fake, both, release = _Wide(), threading.Barrier(3), threading.Event()
    generate, stream_one = fake.generate_speculative_detailed, fake.stream_speculative_detailed

    def slow_generate(prompts, params):
        both.wait(10)
        assert release.wait(20)
        return generate(prompts, params)

    def slow_stream(prompt, params):
        both.wait(10)
        assert release.wait(20)
        yield from stream_one(prompt, params)

    fake.generate_speculative_detailed, fake.stream_speculative_detailed = slow_generate, slow_stream
    with TestClient(create_app(_config(), llm=fake)) as client, ThreadPoolExecutor(3) as pool:
        try:
            drafted = [pool.submit(_post, client, stream, prompt=name) for name in ("one", "two")]
            both.wait(10)
            assert pool.submit(_post, client, stream, prompt="three").result(timeout=10)[0] == "ar:three"
            assert not any(reply.done() for reply in drafted)
        finally:
            release.set()
        assert [reply.result(timeout=10)[0] for reply in drafted] == ["spec:one", "spec:two"]


@pytest.mark.parametrize(("fake", "text"), [
    (_Automatic(), "dflash (default when idle)"),
    (_Wide(), "dflash (default for up to 2 requests at once)"),
    (_SpeculativeFakeLLM(), 'dflash (per request, "speculative": true)'),
])
def test_startup_banner_names_the_provider(fake, text):
    from hipengine.server.startup import _speculation_startup_text

    assert _speculation_startup_text(
        _config(), capability={"serving_route": False}, budget={}, engine=fake) == text


@pytest.mark.parametrize(("provider", "active", "limit", "route"), [
    (None, 0, 1, "speculative"), (None, 1, 1, "default"), (True, 1, 1, "speculative"),
    (None, 3, 4, "speculative"), (None, 4, 4, "default"), (True, 4, 4, "speculative")])
def test_only_a_request_that_did_not_name_the_provider_gives_it_up(provider, active, limit, route):
    from hipengine.server.speculation_intent import SpeculationIntent
    from hipengine.server.speculation_routing import _DispatchRoute

    intent = SpeculationIntent(provider=provider)
    dispatch = _DispatchRoute("speculative", None, intent).beside(active, provider_limit=limit)
    assert (dispatch.route, dispatch.intent) == (route, intent)


class _Sized(_Automatic):
    @property
    def speculative_capabilities(self):
        return {**super().speculative_capabilities, "request_limits": {
            "min_prompt_tokens": 4, "workspace_tokens": 10, "max_context_tokens": 64}}

    def count_tokens(self, text):
        return len(text)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("length", "max_tokens", "fits"), [
    (1, 8, False), (3, 8, False), (4, 8, True), (20, 8, True),
    (46, 8, True), (47, 8, False),  # 64 less the reply and ten workspace rows
])
def test_a_request_the_provider_has_no_room_for_decodes_as_usual(stream, length, max_tokens, fits):
    fake = _Sized()
    with TestClient(create_app(_config(), llm=fake)) as client:
        text, _ = _post(client, stream, prompt="x" * length, max_tokens=max_tokens)
        assert text.startswith("spec:" if fits else "ar:")
        named = client.post("/v1/completions", json={
            "model": "fake-model", "prompt": "x" * length, "max_tokens": max_tokens,
            "speculative": True})
    assert named.status_code == (200 if fits else 400), named.text
    if not fits:
        assert "request size does not fit" in named.json()["error"]["message"]
