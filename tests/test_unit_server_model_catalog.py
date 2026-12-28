from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.chat.reasoning import ReasoningControlSpec
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig
from hipengine.server.model_catalog import ModelCatalogPublisher, catalog_id
from hipengine.server.resident_context import ResidentContext

_ALL_EFFORTS = ["minimal", "low", "medium", "high", "xhigh", "max"]


class _Engine:
    """A served model as the capability manifest sees one."""

    def __init__(self, spec: ReasoningControlSpec | None = None, **attributes) -> None:
        self.reasoning_control_spec = lambda: spec
        for name, value in attributes.items():
            setattr(self, name, value)


def _publisher(engine, *, readiness=None, **config) -> ModelCatalogPublisher:
    """The publisher over the real manifest and context owner, not a stubbed one."""

    config = ServerConfig(
        **{
            "model": "/models/fake",
            "served_model_name": "other-model",
            "max_context_tokens": 250000,
            "eager_load": False,
            **config,
        }
    )
    state = create_app(config, llm=engine).state
    if readiness is not None:
        state.hipengine_readiness = readiness
    return ModelCatalogPublisher(config, state, ResidentContext(config, state))


def _payload(engine, **options) -> dict:
    return _publisher(engine, **options).payload(port=8000)


def _offering(engine, **options) -> dict:
    (offering,) = _payload(engine, **options)["modelOfferings"]
    return offering


def _withheld_reason(payload: dict) -> str:
    assert payload["modelOfferings"] == []
    # Jouzu quarantines an empty catalog that claims to be complete.
    assert payload["scope"]["complete"] is False
    return payload["extensions"]["hipengine"]["reason"]


def test_catalog_projects_model_capabilities_without_model_name_gates() -> None:
    spec = ReasoningControlSpec(
        native_levels=("low", "high", "max"), supports_off=False, default_level="high"
    )
    payload = _payload(_Engine(spec))

    assert payload["format"] == "jouzu.model-catalog"
    assert payload["schemaVersion"] == "1.0"
    assert payload["source"] == {"id": "hipengine", "type": "authenticated_gateway"}
    assert payload["scope"]["complete"] is True
    assert "reason" not in payload["extensions"]["hipengine"]
    (offering,) = payload["modelOfferings"]
    assert offering["providerId"] == "hipengine"
    assert offering["modelId"] == "other-model"
    assert offering["api"] == "openai-chat-completions"
    assert offering["modalities"] == ["text"]
    assert offering["capabilities"] == ["text", "streaming", "tool_calling", "reasoning"]
    assert offering["supportedThinkingLevels"] == _ALL_EFFORTS
    assert offering["defaultThinkingLevel"] == "high"

    profile = payload["compatibilityProfiles"][0]
    assert profile["appliesTo"] == "ingress"
    assert profile["instructionRoles"]["developer"] == "rewrite_to_system"
    assert profile["projections"]["pi"]["compat"] == {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": True,
        "thinkingFormat": "openai",
        "supportsUsageInStreaming": True,
        "maxTokensField": "max_tokens",
        "supportsStore": False,
        "supportsStrictMode": False,
    }


@pytest.mark.parametrize(
    ("spec", "levels", "default"),
    [
        # On/off models: "on" means the server's own "high" budget, not the
        # smallest level.
        (ReasoningControlSpec(default_enabled=True), ["off", *_ALL_EFFORTS], "high"),
        (ReasoningControlSpec(default_enabled=False), ["off", *_ALL_EFFORTS], "off"),
        (ReasoningControlSpec(default_enabled=None), ["off", *_ALL_EFFORTS], None),
        # Only levels the model accepts are advertised.
        (
            ReasoningControlSpec(
                native_levels=("low", "xhigh"), default_level="xhigh", round_standard_levels=False
            ),
            ["off", "low", "xhigh"],
            "xhigh",
        ),
        (None, ["off"], "off"),
    ],
)
def test_catalog_thinking_levels_follow_the_declared_controls(spec, levels, default) -> None:
    offering = _offering(_Engine(spec))

    assert offering["supportedThinkingLevels"] == levels
    assert offering.get("defaultThinkingLevel") == default
    # Jouzu rejects the whole catalog when these two disagree.
    assert ("reasoning" in offering["capabilities"]) is (levels != ["off"])


def test_catalog_advertises_images_only_where_an_agent_request_can_carry_them() -> None:
    legacy = _Engine(supports_vision=True)
    conversational = _Engine(supports_vision=True, expand_prompt_images=lambda ids, images: None)

    assert _offering(legacy)["modalities"] == ["text"]
    assert _offering(conversational)["modalities"] == ["text", "image"]


@pytest.mark.parametrize("chat_default", [None, 4096])
def test_catalog_output_limit_is_the_context_not_the_omitted_limit_default(chat_default) -> None:
    offering = _offering(_Engine(), chat_default_max_tokens=chat_default)

    assert offering["limits"] == {"contextWindow": 250000, "maxOutputTokens": 250000}


def test_catalog_withholds_a_song_only_model_but_not_a_text_and_song_model() -> None:
    song_only = _payload(_Engine(generation_surfaces=("song",)))
    assert _withheld_reason(song_only) == "non_text_surface"

    assert _offering(_Engine(generation_surfaces=("text", "song")))["modelId"] == "other-model"


def test_catalog_resolves_the_prepared_context_under_auto() -> None:
    unprepared = _payload(_Engine(), max_context_tokens=None)
    assert _withheld_reason(unprepared) == "context_unknown"

    prepared = _Engine(_session=SimpleNamespace(max_sequence_length=131072))
    assert _offering(prepared, max_context_tokens=None)["limits"]["contextWindow"] == 131072

    # Generators that size their own context from free memory and the
    # checkpoint's limit publish it as ``context_length``, with no resident
    # session exposing ``max_sequence_length``.
    auto_sized = _Engine(_text_generator=SimpleNamespace(context_length=65536))
    assert _offering(auto_sized, max_context_tokens=None)["limits"] == {
        "contextWindow": 65536,
        "maxOutputTokens": 65536,
    }


@pytest.mark.parametrize(
    ("engine", "readiness"),
    [
        (None, None),
        (_Engine(), SimpleNamespace(model_loaded=True, status="starting")),
        # The engine exists but has not built the generator that knows the
        # model's reasoning controls and image inputs.
        (_Engine(_text_generator=None), None),
    ],
)
def test_catalog_withholds_a_model_that_is_not_loaded(engine, readiness) -> None:
    payload = _payload(engine, readiness=readiness)

    assert _withheld_reason(payload) == "model_not_loaded"
    assert payload["extensions"]["hipengine"]["loaded"] is False


def test_catalog_id_separates_servers_and_survives_restarts(monkeypatch) -> None:
    # Jouzu loads no catalog at all when two sources share an ID but not a revision.
    monkeypatch.setattr("socket.gethostname", lambda: "first-host")
    first = catalog_id(8000)
    assert catalog_id(8000) == first
    assert "first-host" not in first
    assert catalog_id(8001) != first
    monkeypatch.setattr("socket.gethostname", lambda: "second-host")
    assert catalog_id(8000) != first


def test_publisher_advances_the_revision_only_when_the_snapshot_changes() -> None:
    engine = _Engine()
    publisher = _publisher(engine)

    first = publisher.payload(port=8000)
    assert publisher.payload(port=8000) == first
    publisher._state.hipengine_llm = None
    withheld = publisher.payload(port=8000)
    publisher._state.hipengine_llm = engine
    reloaded = publisher.payload(port=8000)

    assert first["modelOfferings"] == reloaded["modelOfferings"] != withheld["modelOfferings"]
    # Jouzu rejects a reused revision whose document digest changed.
    assert len({first["revision"], withheld["revision"], reloaded["revision"]}) == 3
    assert int(first["sequence"]) < int(withheld["sequence"]) < int(reloaded["sequence"])
