"""A numeric reasoning limit from the client holds; a default may be relaxed."""
import json

import pytest
from fastapi.testclient import TestClient

from hipengine.generation import FinishDetails, GenerationOutput
from hipengine.server import ServerConfig, create_app
from hipengine.server.config import _THINKING_CLOSE_MARKER
from hipengine.server.usage import _set_reasoning_usage
from tests.support.server_api_fakes import DefaultMTPDeclaredCellFakeLLM, SpeculativeMTPFakeLLM


def _post(body, *, policy="auto", serving="enabled", stream=False, close=(42, 43)):
    # Speculates unless a request gives it a reason not to.
    fake = DefaultMTPDeclaredCellFakeLLM(token_map={_THINKING_CLOSE_MARKER: close})
    if close is None:
        fake.token_map = None  # This model cannot tokenize.
    app = create_app(ServerConfig(
        model="fake-path", served_model_name="fake-model",
        speculative_mtp_serving=serving, speculative_mtp_thinking=policy,
    ), llm=fake)
    response = TestClient(app).post("/v1/chat/completions", json={
        "model": "fake-model", "messages": [{"role": "user", "content": "think then answer"}],
        "max_tokens": 100, "temperature": 0.0, "stream": stream, **body,
    })
    return fake, response


DEFAULTS = [
    {"reasoning_effort": "medium"}, {"reasoning": {"effort": "high"}},
    {"chat_template_kwargs": {"thinking_budget": "medium"}},  # An effort by another name.
    {"reasoning_effort": "medium", "soft_close_window": 4},  # How to close, not when.
    {"reasoning_effort": "medium", "min_answer_tokens": 0},
]
LIMITS = [
    {"hard_think_cap": 25}, {"max_think_tokens": 25}, {"thinking_token_budget": 25},
    {"reasoning": {"budget_tokens": 25}}, {"thinking": {"max_tokens": 25}},
    {"chat_template_kwargs": {"thinking_budget": 25}},
    {"reasoning_effort": "medium", "hard_think_cap": 25},
]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("policy", ["auto", "hint"])
@pytest.mark.parametrize("body", DEFAULTS, ids=str)
def test_a_budget_the_client_did_not_name_does_not_cost_it_speculation(body, policy, stream):
    fake, response = _post(body, policy=policy, stream=stream)
    assert response.status_code == 200, response.text
    assert not fake.calls and not fake.stream_calls
    assert fake.mtp_calls[0][1].thinking_hard_token_cap is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("policy", ["auto", "hint", "hard"])
@pytest.mark.parametrize("body", LIMITS, ids=str)
def test_a_named_limit_is_enforced_whatever_the_server_prefers(body, policy, stream):
    fake, response = _post(body, policy=policy, stream=stream)
    assert response.status_code == 200, response.text
    # This engine's MTP route cannot enforce a budget, so the request decodes normally.
    assert not fake.mtp_calls
    (_, sampling), = fake.stream_calls if stream else fake.calls
    assert sampling.thinking_hard_token_cap == 25


def _refusal(response, stream):
    if not stream:
        assert response.status_code >= 400, response.text
        return response.json()["error"]
    # The stream's headers are sent before admission, so the refusal is an event.
    events = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith("data: ") and line != "data: [DONE]"]
    return next(event["error"] for event in events if "error" in event)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("body", [
    {"enable_thinking": True}, {"reasoning_effort": "medium"}, {"thinking": {"allow_unbounded": True}},
    {"hard_think_cap": 99},
], ids=str)
@pytest.mark.parametrize("reserve", [30, 49, 50, 51, 80, 98])
def test_a_named_answer_reserve_is_kept_in_full(body, reserve, stream):
    fake, response = _post({"min_answer_tokens": reserve, **body}, stream=stream)
    assert response.status_code == 200, response.text
    assert not fake.mtp_calls
    (_, sampling), = fake.stream_calls if stream else fake.calls
    assert sampling.thinking_hard_token_cap == 100 - reserve - 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cap", [{}, {"hard_think_cap": 0}, {"hard_think_cap": 25}], ids=str)
@pytest.mark.parametrize("reserve", [99, 100, 5000])
def test_a_named_answer_reserve_that_cannot_fit_is_refused(reserve, cap, stream):
    fake, response = _post({"enable_thinking": True, "min_answer_tokens": reserve, **cap}, stream=stream)
    assert _refusal(response, stream)["param"] == "max_tokens"
    assert not fake.mtp_calls and not fake.calls and not fake.stream_calls


@pytest.mark.parametrize("max_tokens, cap", [(2, 0), (3, 0), (10, 3), (60, 25)])
def test_a_default_reserve_still_yields_to_a_short_answer(max_tokens, cap):
    # "medium" reserves 1024 tokens: at most half of the generation, or none if
    # the closing tokens need the room. The named cap of 25 still holds.
    fake, response = _post({"reasoning_effort": "medium", "hard_think_cap": 25, "max_tokens": max_tokens})
    assert response.status_code == 200, response.text
    assert fake.calls[0][1].thinking_hard_token_cap == cap


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("close", [(), None], ids=["no tokens", "no tokenizer"])
@pytest.mark.parametrize("body", [{"hard_think_cap": 25}, {"enable_thinking": True, "min_answer_tokens": 30}], ids=str)
def test_a_named_limit_without_closing_tokens_is_refused(body, close, stream):
    fake, response = _post(body, close=close, stream=stream)
    error = _refusal(response, stream)
    assert error["param"] == "thinking_budget" and "cannot enforce" in error["message"]
    assert not fake.mtp_calls and not fake.calls and not fake.stream_calls


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("close", [(), None], ids=["no tokens", "no tokenizer"])
@pytest.mark.parametrize("body", [
    {"reasoning_effort": "medium"},
    {"hard_think_cap": 25, "speculative_mtp": {"enabled": True, "thinking": "hint"}},
], ids=str)
def test_a_default_or_waived_limit_does_not_need_closing_tokens(body, close, stream):
    fake, response = _post(body, close=close, stream=stream)
    assert response.status_code == 200 and '"error"' not in response.text
    assert len(fake.mtp_calls) == 1


@pytest.mark.parametrize("policy", ["auto", "hint"])
@pytest.mark.parametrize("mtp", [True, {"enabled": True, "thinking": "auto"}, {"enabled": True, "thinking": "hard"}])
def test_explicit_mtp_and_an_unenforceable_limit_fail_by_name(policy, mtp):
    fake, response = _post({"hard_think_cap": 25, "speculative_mtp": mtp}, policy=policy)
    assert response.status_code == 400
    assert "thinking_budget" in response.json()["error"]["message"]
    assert not fake.mtp_calls and not fake.calls


def test_a_processed_provider_without_budgets_also_refuses():
    fake = SpeculativeMTPFakeLLM(token_map={_THINKING_CLOSE_MARKER: [42, 43]})
    fake.speculative_mtp_verifier_capabilities = fake.speculative_capabilities = {
        "processed_target_verification": True, "supported_sampling_fields": ["min_tokens"],
    }
    app = create_app(ServerConfig(
        model="fake-path", served_model_name="fake-model", speculative_mtp_serving="enabled",
    ), llm=fake)
    response = TestClient(app).post("/v1/chat/completions", json={
        "model": "fake-model", "messages": [{"role": "user", "content": "x"}], "max_tokens": 100,
        "temperature": 0.0, "hard_think_cap": 25, "speculative_mtp": True,
    })
    assert response.status_code == 400 and "thinking_budget" in response.text
    assert not fake.mtp_calls and not fake.calls


def test_the_same_request_may_waive_its_limit():
    fake, response = _post({
        "hard_think_cap": 25, "speculative_mtp": {"enabled": True, "thinking": "hint"},
    })
    assert response.status_code == 200, response.text
    assert fake.mtp_calls[0][1].thinking_hard_token_cap is None


def test_each_choice_counts_its_reasoning_once():
    def row(count):
        return GenerationOutput(text="", finish_details=FinishDetails(reason="stop", reasoning_tokens=count))

    usage = {}
    _set_reasoning_usage(usage, lambda text: len(text.split()), ["a b", "a b", ""], [row(5), row(0), None])
    assert usage == {"reasoning_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 7}}
