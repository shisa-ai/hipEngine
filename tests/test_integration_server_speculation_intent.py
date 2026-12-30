"""What the client asked for reaches the engine call, or the request is refused."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from hipengine.llm import SamplingParams
from hipengine.server import ServerConfig, create_app
from hipengine.server.batcher import _GenerationBatcher
from hipengine.server.config import _THINKING_CLOSE_MARKER
from hipengine.server.errors import SpeculationRefusal, SpeculationRefused
from hipengine.server.speculation_intent import SpeculationIntent
from hipengine.server.speculation_routing import (
    _DispatchRoute,
    _MTPCircuitBreaker,
    _speculative_mtp_route_for_request,
)
from hipengine.server.thinking import RequestedThinkingLimits
from tests.support.server_api_fakes import DefaultMTPDeclaredCellFakeLLM, SpeculativeMTPFakeLLM
from tests.support.server_api_support import AUTOMATIC, EXPLICIT

LIMIT = RequestedThinkingLimits(cap=4)
BUDGET = SamplingParams(max_tokens=9, thinking_close_token_ids=(7,), thinking_hard_token_cap=4)


class _MinTokensMTPFakeLLM(DefaultMTPDeclaredCellFakeLLM):
    """A provider that processes one sampling control, but not the others."""

    speculative_capabilities = {
        "processed_target_verification": True, "supported_sampling_fields": ("min_tokens",),
    }


def _post(body, *, stream=False, llm=DefaultMTPDeclaredCellFakeLLM, **config):
    fake = llm(token_map={_THINKING_CLOSE_MARKER: (42, 43)})
    app = create_app(ServerConfig(model="fake-path", served_model_name="fake-model",
                                  **{"speculative_mtp_serving": "enabled", **config}), llm=fake)
    response = TestClient(app).post("/v1/chat/completions", json={
        "model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100, "temperature": 0.0, "stream": stream, **body,
    })
    return fake, response


def _error_code(response):
    if response.status_code >= 400:
        return response.json()["error"]["code"]
    return "unsupported_parameter" if '"code":"unsupported_parameter"' in response.text else None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("spelling", ["speculative", "speculative_mtp"])
@pytest.mark.parametrize("body,config,served", [
    ({}, {}, True),
    ({"reasoning_effort": "medium"}, {}, True),
    # This engine's MTP route can enforce neither of these.
    ({"hard_think_cap": 25}, {}, False),
    ({"repetition_penalty": 1.3}, {}, False),
    ({}, {"speculative_mtp_serving": "off"}, False),
], ids=str)
def test_both_spellings_of_native_speculation_get_the_same_answer(spelling, body, config, served, stream):
    fake, response = _post({spelling: True, **body}, stream=stream, **config)
    assert bool(fake.mtp_calls) is served
    assert not fake.calls and not fake.stream_calls
    assert _error_code(response) == (None if served else "unsupported_parameter")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("spelling", ["speculative", "speculative_mtp"])
def test_a_provider_with_some_controls_still_refuses_the_ones_it_lacks(spelling, stream):
    fake, response = _post({spelling: True, "repetition_penalty": 1.3}, stream=stream,
                           llm=_MinTokensMTPFakeLLM)
    assert _error_code(response) == "unsupported_parameter"
    assert "repetition_penalty" in response.text
    assert not fake.mtp_calls and not fake.calls and not fake.stream_calls


def test_the_sampled_route_applies_controls_the_provider_does_not_declare():
    """``supported_sampling_fields`` lists what the provider's own verifier does.

    A provider with the ``sampled`` mode is verified by the shared sampler, which
    applies penalties itself. A control neither one implements is still refused.
    """

    class Sampled(_MinTokensMTPFakeLLM):
        speculative_mtp_sampling_modes = ("greedy_fast", "sampled")

    def route(llm, **sampling):
        return _speculative_mtp_route_for_request(
            ServerConfig(model="m", speculative_mtp_serving="enabled"), EXPLICIT,
            engine=llm(), sampling=SamplingParams(max_tokens=4, **sampling),
        )

    with pytest.raises(SpeculationRefused, match="repetition_penalty"):
        route(_MinTokensMTPFakeLLM, repetition_penalty=1.3)
    assert route(Sampled, repetition_penalty=1.3) == "speculative_mtp"
    with pytest.raises(SpeculationRefused, match="grammar"):
        route(Sampled, repetition_penalty=1.3, grammar={"format": "json_object"})


@pytest.mark.parametrize("stream", [False, True])
def test_disabling_a_named_provider_does_not_auto_select_native_mtp(stream):
    config = dict(speculative_provider="dflash", draft_model="drafter")
    fake, response = _post({"speculative": False}, stream=stream, **config)
    assert response.status_code == 200 and not fake.mtp_calls
    fake, response = _post({"speculative": False, "speculative_mtp": True}, stream=stream, **config)
    assert response.status_code == 200 and fake.mtp_calls


def test_a_request_that_did_not_ask_for_speculation_is_still_answered_without_it():
    fake, response = _post({"repetition_penalty": 1.3}, llm=_MinTokensMTPFakeLLM)
    assert response.status_code == 200 and not fake.mtp_calls


@pytest.mark.parametrize("off", [False, {"enabled": False}], ids=str)
def test_the_generic_spelling_also_turns_native_speculation_off(off):
    assert _post({})[0].mtp_calls
    fake, response = _post({"speculative": off})
    assert response.status_code == 200 and not fake.mtp_calls


@pytest.mark.parametrize("body", [
    {"speculative": True, "speculative_mtp": False},
    {"speculative": False, "speculative_mtp": True},
    {"speculative": {"enabled": False}, "speculative_mtp": {"enabled": True}},
    {"speculative_mtp": {"provider": "dflash"}},
    {"speculative_mtp": {"thinknig": "hard"}},
    {"speculative_mtp": {"enabled": False, "thinknig": "hard"}},
    {"speculative": {"candidate_budget": 4.9}},
    {"speculative": {"candidate_budget": "4"}},
    {"speculative": {"provider": "dflash"}},  # None is configured.
], ids=str)
def test_native_speculation_refuses_what_it_would_otherwise_ignore(body):
    fake, response = _post(body)
    assert _error_code(response) == "unsupported_parameter"
    assert not fake.mtp_calls and not fake.calls


@pytest.mark.parametrize("intent,policy", [
    (SpeculationIntent(thinking_limits=LIMIT), "hard"),
    (SpeculationIntent(thinking_limits=LIMIT, thinking_mode="auto"), "hard"),
    (SpeculationIntent(thinking_limits=LIMIT, thinking_mode="hint"), "hint"),
    (SpeculationIntent(thinking_limits=RequestedThinkingLimits(answer_reserve=0)), "hint"),
    (AUTOMATIC, "hint"),
])
def test_the_policy_comes_from_the_request_before_the_server(intent, policy):
    assert intent.thinking_policy("auto", None) == policy
    assert intent.requires_thinking_limit is (policy == "hard")


def test_a_named_limit_cannot_be_relaxed_on_the_way_to_the_engine():
    def send(intent, policy):
        route = _DispatchRoute("speculative_mtp", None, intent)
        return route.engine_call(BUDGET, thinking_policy=policy, receipt=None)[1]

    named = SpeculationIntent(thinking_limits=LIMIT)
    assert send(named, "hard").thinking_hard_token_cap == 4
    assert send(AUTOMATIC, "hint").thinking_hard_token_cap is None
    with pytest.raises(RuntimeError, match="limit the client named"):
        send(named, None)


@pytest.mark.parametrize("decision", [None, {}, {"request_mode": "automatic"}])
@pytest.mark.parametrize("intent", [AUTOMATIC, EXPLICIT])
def test_a_route_decision_cannot_change_who_asked(intent, decision):
    """The breaker used to read the client's intent back from this mapping."""

    async def run():
        fake, breaker = SpeculativeMTPFakeLLM(), _MTPCircuitBreaker(threshold=1)
        breaker.disable_new_mtp()
        batcher = _GenerationBatcher(
            engine_factory=lambda: fake, batch_window_seconds=0, mtp_circuit_breaker=breaker,
        )
        request = batcher.submit(("p",), SamplingParams(max_tokens=2), route="speculative_mtp",
                                 route_decision=decision, intent=intent)
        if intent is AUTOMATIC:
            assert await request == ["generated:p"]
            return
        with pytest.raises(SpeculationRefused) as raised:
            await request
        assert raised.value.refusal is SpeculationRefusal.UNAVAILABLE and not fake.calls

    asyncio.run(run())


def test_a_speculative_route_without_an_intent_is_a_caller_error():
    async def run():
        batcher = _GenerationBatcher(engine_factory=SpeculativeMTPFakeLLM, batch_window_seconds=0)
        with pytest.raises(ValueError, match="needs the intent"):
            await batcher.submit(("p",), SamplingParams(max_tokens=2), route="speculative_mtp")
        assert batcher.queue_depth() == 0

    asyncio.run(run())


@pytest.mark.parametrize("refusal,splits", [
    (SpeculationRefusal.WIDTH_NOT_ADMITTED, True),
    (SpeculationRefusal.UNSUPPORTED, False),
    (SpeculationRefusal.UNAVAILABLE, False),
    (SpeculationRefusal.INVALID, False),
])
def test_only_a_refused_width_is_retried_with_fewer_rows(monkeypatch, refusal, splits):
    from hipengine.server import batcher as module

    widths = []

    def refuse(planned, *, prompts, **_):
        widths.append(len(prompts))
        raise SpeculationRefused(refusal, "no")

    monkeypatch.setattr(module, "_realized_group_dispatch", refuse)

    async def run():
        batcher = _GenerationBatcher(engine_factory=SpeculativeMTPFakeLLM, batch_window_seconds=0.01)
        return await asyncio.gather(*(
            batcher.submit((name,), SamplingParams(max_tokens=2), route="speculative_mtp", intent=EXPLICIT)
            for name in "ab"
        ), return_exceptions=True)

    results = asyncio.run(run())
    assert widths == ([2, 1, 1] if splits else [2])
    assert [result.refusal for result in results] == [refusal, refusal]
