"""The server admits, refuses or reroutes by the loaded provider's own declaration.

Each engine here is a real provider on the CPU target of
``tests/support/speculative_contract.py`` behind the real ``LLM`` facade.
"""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hipengine import LLM, SamplingParams
from hipengine.generation.speculative_controls import requested_controls
from hipengine.llm import _generation_request
from hipengine.server import ServerConfig, create_app
from hipengine.server.speculation_intent import SpeculationIntent
from hipengine.server.speculation_report import (
    _speculative_mtp_capability,
    _speculative_provider_capability,
)
from hipengine.server.speculation_routing import (
    _provider_speculative_sampling_blockers,
    _resolve_realized_generation_route,
)
from hipengine.speculative.registry import SpeculativeProviderConfig
from tests.support.server_api_fakes import PromptPreparingFakeLLM
from tests.support.speculative_contract import (
    BUDGET,
    CASES,
    CONTROLS,
    MAX_TOKENS,
    asks_for,
    observed,
    reference,
)

# How a client spells each control the completions endpoint has a field for.
HTTP = {
    "temperature": dict(temperature=0.9),
    "seed": dict(temperature=0.9, seed=3),
    "top_p": dict(temperature=0.9, top_p=0.4),
    "top_k": dict(temperature=0.9, top_k=2),
    "min_p": dict(temperature=0.9, min_p=0.6),
    "logit_bias": dict(logit_bias={str(ord("a")): 2.0}),
    "repetition_penalty": dict(repetition_penalty=1.8),
    "presence_penalty": dict(presence_penalty=1.5),
    "frequency_penalty": dict(frequency_penalty=1.5),
    "suppress_token_ids": dict(suppress_token_ids=[ord("a"), ord("b"), ord("c")]),
    "min_tokens": dict(min_tokens=MAX_TOKENS),
    "ignore_eos": dict(ignore_eos=True),
    "eos_token_id": dict(eos_token_id=ord("a")),
    # A stop that starts with whitespace has one spelling, here one token.
    "stop_token_ids": dict(stop=[" "]),
    "stop_token_sequences": dict(stop=["ab", "bc", "ca", "de"]),
    "top_logprobs": dict(logprobs=2),
}


class Engine(PromptPreparingFakeLLM):
    """The server's view of one loaded model: real facade, target class and provider."""

    def __init__(self, case) -> None:
        super().__init__()
        self.case, self.drafted, self.plain = case, [], []
        self.llm = LLM("unused.gguf", speculative_provider=case.provider.provider_name,
                       draft_model="unused", speculative_candidate_budget=BUDGET)
        self.llm._text_generator = self._text_generator = case.generator
        self.supports_speculative = case.route == "speculative"
        self.supports_speculative_mtp = case.route == "speculative_mtp"

    @property
    def speculative_capabilities(self):
        return self.llm.speculative_capabilities

    def tokenize(self, text):
        return tuple(self.case.generator.tokenizer.encode(text))

    def generate_detailed(self, prompts, params):
        self.plain.append(params)
        request = _generation_request(tuple(prompts), params)
        return [reference(request, self.case.generator.tokenizer)]

    def generate_speculative_detailed(self, prompts, params):
        request = _generation_request(tuple(prompts), params)
        output = self.case.generate(request)
        self.drafted.append((request, output))
        return [output]

    generate_speculative_mtp_detailed = generate_speculative_detailed


@pytest.fixture(params=CASES)
def engine(request, monkeypatch, tmp_path):
    return Engine(CASES[request.param](monkeypatch, tmp_path))


def _post(engine, control, **extra):
    prompt = asks_for(control, engine.case.generator.tokenizer).prompts[0]
    config = ServerConfig(
        model="unused.gguf", served_model_name="m", eager_load=False, draft_model="unused",
        speculative_provider=engine.case.provider.provider_name, speculative_candidate_budget=BUDGET,
        speculative_mtp_serving="opt_in")
    with TestClient(create_app(config, llm=engine)) as client:
        return client.post("/v1/completions", json={
            "model": "m", "prompt": list(prompt), "max_tokens": MAX_TOKENS, **HTTP[control], **extra})


@pytest.mark.parametrize("control", HTTP)
def test_an_explicit_request_gets_the_answer_a_direct_one_would(engine, control):
    response = _post(engine, control, **{engine.case.route: True})
    assert not engine.plain
    if control not in engine.case.provider.controls.fields:
        assert response.status_code == 400, response.text
        assert control in response.text
        assert not engine.drafted
        return
    assert response.status_code == 200, response.text
    (request, output), = engine.drafted
    assert control in requested_controls(request)
    if request.temperature == 0 or engine.case.same_draws:
        assert observed(output) == observed(reference(request, engine.case.generator.tokenizer))


@pytest.mark.parametrize("control", CONTROLS)
def test_admission_and_the_provider_name_the_same_controls(engine, control):
    base, asked = CONTROLS[control]
    params = SamplingParams(max_tokens=MAX_TOKENS, **{**base, **asked})
    refused = engine.case.provider.controls.unsupported(params)
    assert (control in refused) == (control not in engine.case.provider.controls.fields)
    assert _provider_speculative_sampling_blockers(
        engine, params, generic=engine.case.route == "speculative") == refused
    if engine.case.route == "speculative_mtp":
        # Unasked speculation yields to ordinary decoding and says which control did it.
        _, decision = _resolve_realized_generation_route(
            "speculative_mtp_k0", intent=SpeculationIntent(), group_rows=1, sampling=params, engine=engine)
        assert tuple(decision.get("sampling_blockers") or ()) == refused


@pytest.mark.parametrize("control", HTTP)
def test_an_automatic_provider_serves_what_it_declares(monkeypatch, tmp_path, control):
    engine = Engine(CASES["Qwen35DFlash2TextProvider"](monkeypatch, tmp_path))
    assert _post(engine, control).status_code == 200
    assert engine.drafted and not engine.plain
    # The same provider without this control answers through ordinary decoding.
    controls = engine.case.provider.controls
    monkeypatch.setattr(type(engine.case.provider), "controls", type(controls)(
        tuple(name for name in controls.fields if name != control), processed=True))
    engine.drafted.clear()
    response = _post(engine, control)
    assert response.status_code == 200, response.text
    assert engine.plain and not engine.drafted
    assert response.json()["hipengine"]["generation_shape"]["route"] == "default"


def test_the_capability_report_lists_exactly_the_declaration(engine):
    config = ServerConfig(
        model="unused.gguf", draft_model="unused", speculative_candidate_budget=BUDGET,
        speculative_provider=engine.case.provider.provider_name, speculative_mtp_serving="opt_in")
    report = (_speculative_mtp_capability if engine.case.route == "speculative_mtp"
              else _speculative_provider_capability)(config, engine=engine)
    declared = set(engine.case.provider.controls.fields)
    assert set(report["supported_sampling_fields"]) == declared
    assert not declared & set(report.get("incompatible_fields", ()))
    if engine.case.route == "speculative_mtp":
        assert set(CONTROLS) - declared <= {*report["incompatible_fields"], *declared}


FEATURE_DRAFTERS = ("Qwen35DFlash2TextProvider", "Qwen35EAGLE4TextProvider", "Qwen35DSpineTextProvider")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prompt,max_tokens,blocker", [
    ([1, 2], 4, "prompt_tokens"), ([1, 2, 3, 4], 256 - 6, "max_tokens")])
@pytest.mark.parametrize("name", FEATURE_DRAFTERS)
def test_a_size_the_draft_route_cannot_run_is_refused_before_it_starts(
        monkeypatch, tmp_path, name, prompt, max_tokens, blocker, stream):
    """Admission names the limit; the provider never sees the request."""

    engine = Engine(CASES[name](monkeypatch, tmp_path))
    response = _post(engine, "logit_bias" if name == FEATURE_DRAFTERS[0] else "ignore_eos",
                     prompt=prompt, max_tokens=max_tokens, stream=stream, speculative=True)
    assert not engine.drafted and not engine.case.drafts.calls
    assert "request size does not fit the speculative provider" in response.text
    if not stream:  # The server reports a stream's refusal inside the stream.
        assert response.status_code == 400
        assert response.json()["error"]["hipengine"]["speculative"]["blockers"] == [blocker]


def test_dspine_reads_its_limits_without_loading_weights(monkeypatch, tmp_path):
    case = CASES["Qwen35DSpineTextProvider"](monkeypatch, tmp_path)
    (tmp_path / "config.json").write_text('{"block_size": 16}')
    provider = type(case.provider)(case.generator, SpeculativeProviderConfig("dspine", str(tmp_path), BUDGET))
    monkeypatch.setattr(provider, "_target_config", case.provider._target_config)
    monkeypatch.setattr(provider, "_ensure_loaded", lambda: pytest.fail("loaded the drafter"))
    assert provider.capabilities()["request_limits"] == {
        "min_prompt_tokens": 4, "workspace_tokens": 18, "max_context_tokens": 256}
