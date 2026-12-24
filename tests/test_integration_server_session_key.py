"""A session key reaches only a route that keeps a conversation's KV under it.

The app stores every named session's transcript itself. The key only lets a target
skip the prefill of an earlier turn, so a target without that must never see it.
"""
from __future__ import annotations

from dataclasses import fields
from importlib import import_module

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hipengine.generation.registry import GenerationRequest
from hipengine.server import ServerConfig, create_app
from tests.support.server_api_fakes import PromptPreparingFakeLLM

_REQUEST_FIELDS = {f.name for f in fields(GenerationRequest)}

# Every registered text target whose own check refuses the key.
REFUSING_TARGETS = (
    ("muse_glimmer_gguf", "MuseGlimmerGGUFGenerator", "_validate_request"),
    ("inkling2_mini", "Inkling2ReferenceGenerator", "_validate_request"),
    ("llama_dense", "LlamaDenseGenerator", "_validate_request"),
    ("hy4_gguf", "Hy4GGUFGenerator", "validate_request"),
)


def _generation_request(prompts, sampling) -> GenerationRequest:
    values = {f.name: getattr(sampling, f.name) for f in fields(sampling) if f.name in _REQUEST_FIELDS}
    return GenerationRequest(**{**values, "prompts": tuple(prompts)})


class _Speculative(PromptPreparingFakeLLM):
    """A target with an attached draft provider; ``plain`` and ``drafted`` record calls."""

    supports_speculative = True

    def __init__(self, *, keeps_kv: bool, declared: tuple[str, ...], policy: str) -> None:
        super().__init__()
        self.supports_resident_session_kv = keeps_kv
        self.speculative_capabilities = {
            "provider": "dflash", "policy": policy, "candidate_budget": 4,
            "processed_target_verification": False, "supported_sampling_fields": list(declared),
        }
        self.plain, self.drafted = [], []

    def generate_detailed(self, prompts, sampling_params):
        self.plain.append(sampling_params)
        return super().generate_detailed(prompts, sampling_params)

    def generate_speculative_detailed(self, prompts, sampling_params):
        self.drafted.append(sampling_params)
        return super().generate_detailed(prompts, sampling_params)


def _turn(client, text, **extra):
    return client.post("/v1/chat/completions", json={
        "model": "fake-model", "messages": [{"role": "user", "content": text}],
        "max_tokens": 1, "session": {"id": "a"}, **extra})


def _client(engine, **config):
    return TestClient(create_app(ServerConfig(
        model="fake-path", served_model_name="fake-model", eager_load=False, **config), llm=engine))


@pytest.mark.parametrize("module,name,check", REFUSING_TARGETS)
def test_a_named_session_works_on_a_target_without_session_kv(module, name, check):
    target = object.__new__(getattr(import_module(f"hipengine.generation.{module}"), name))

    class Engine(PromptPreparingFakeLLM):
        def generate_detailed(self, prompts, sampling_params):
            getattr(target, check)(_generation_request(prompts, sampling_params))
            return super().generate_detailed(prompts, sampling_params)

    engine = Engine()
    engine.supports_resident_session_kv = getattr(target, "supports_resident_session_kv", False)
    client = _client(engine)
    for text in ("first", "second"):
        response = _turn(client, text)
        assert response.status_code == 200, response.text
    # The second turn still carries the first: the transcript is the app's own.
    assert "first" in str(engine.calls[-1][0]) and "second" in str(engine.calls[-1][0])
    assert engine.calls[-1][1].resident_session_key is None
    assert engine.calls[-1][1].resident_session_cache_action is None


@pytest.mark.parametrize("keeps_kv", [True, False])
@pytest.mark.parametrize("declared", [(), ("resident_session_key",)])
def test_an_explicit_draft_request_keeps_its_session(keeps_kv, declared):
    engine = _Speculative(keeps_kv=keeps_kv, declared=declared, policy="explicit_only")
    client = _client(engine, speculative_provider="dflash", draft_model="draft", speculative_candidate_budget=4)
    response = _turn(client, "one", speculative=True)
    assert response.status_code == 200, response.text
    assert not engine.plain and len(engine.drafted) == 1
    assert (engine.drafted[0].resident_session_key is not None) == (keeps_kv and bool(declared))


@pytest.mark.parametrize("keeps_kv", [True, False])
def test_an_automatic_provider_yields_only_to_real_session_reuse(keeps_kv):
    """Drafting would lose the earlier turns' KV; without KV to lose it runs."""

    engine = _Speculative(keeps_kv=keeps_kv, declared=(), policy="automatic")
    client = _client(engine, speculative_provider="dflash", draft_model="draft", speculative_candidate_budget=4)
    response = _turn(client, "one")
    assert response.status_code == 200, response.text
    assert (len(engine.plain), len(engine.drafted)) == ((1, 0) if keeps_kv else (0, 1))
    assert (engine.plain + engine.drafted)[0].resident_session_key is None or keeps_kv
