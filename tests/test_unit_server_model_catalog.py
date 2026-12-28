from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

from hipengine.server.config import ServerConfig
from hipengine.server.model_catalog import ModelCatalogPublisher, build_model_catalog


def _capabilities() -> dict:
    return {
        "model": {"id": "other-model"},
        "context": {
            "configured_max_context_tokens": 250000,
            "effective_max_context_tokens": 250000,
            "chat_default_max_tokens": 4096,
        },
        "features": {
            "streaming": True,
            "tools": {"enabled": True},
            "multimodal": {
                "available": True,
                "content_parts": ["text", "image_url"],
            },
            "reasoning_controls": {
                "enabled": True,
                "model": {
                    "native_levels": ["low", "high", "max"],
                    "standard_levels": [
                        "minimal",
                        "low",
                        "medium",
                        "high",
                        "xhigh",
                        "max",
                    ],
                    "standard_resolution": {
                        "minimal": "low",
                        "low": "low",
                        "medium": "high",
                        "high": "high",
                        "xhigh": "max",
                        "max": "max",
                        "off": "unsupported",
                    },
                    "supports_off": False,
                    "default": "high",
                    "default_level": "high",
                },
            },
        },
        "song_generation": {"surfaces": ["text"]},
    }


def _build(capabilities: dict | None = None) -> dict:
    return build_model_catalog(
        ServerConfig(
            model="/models/fake",
            served_model_name="other-model",
            max_context_tokens=250000,
        ),
        capabilities or _capabilities(),
        generated_at="2026-01-01T00:00:00Z",
        sequence="1",
        revision="revision-1",
    )


def test_catalog_projects_model_capabilities_without_model_name_gates() -> None:
    payload = _build()

    assert payload["format"] == "jouzu.model-catalog"
    assert payload["schemaVersion"] == "1.0"
    assert payload["source"] == {"id": "hipengine", "type": "authenticated_gateway"}
    assert payload["scope"] == {
        "complete": True,
        "accountScoped": False,
        "includes": [
            "providers",
            "routes",
            "modelOfferings",
            "compatibilityProfiles",
        ],
    }
    assert len(payload["modelOfferings"]) == 1
    offering = payload["modelOfferings"][0]
    assert offering["providerId"] == "hipengine"
    assert offering["modelId"] == "other-model"
    assert offering["api"] == "openai-chat-completions"
    assert offering["limits"] == {
        "contextWindow": 250000,
        "maxOutputTokens": 4096,
    }
    assert offering["modalities"] == ["text", "image"]
    assert offering["capabilities"] == [
        "text",
        "streaming",
        "tool_calling",
        "reasoning",
    ]
    assert offering["supportedThinkingLevels"] == [
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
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


def test_catalog_does_not_advertise_a_non_text_surface_as_chat() -> None:
    capabilities = _capabilities()
    capabilities["song_generation"]["surfaces"] = ["song"]

    payload = _build(capabilities)

    assert payload["modelOfferings"] == []


def test_catalog_withholds_song_only_model_from_real_capability_shape() -> None:
    # Regression: the song-enabled branch of _song_generation_capability used
    # to omit "surfaces", so the catalog defaulted to text and advertised a
    # song-only model (e.g. YuE2) as a chat model.
    from types import SimpleNamespace

    from hipengine.server.songs import _song_generation_capability

    config = ServerConfig(
        model="/models/fake",
        served_model_name="other-model",
        max_context_tokens=250000,
    )
    capabilities = _capabilities()
    capabilities["song_generation"] = _song_generation_capability(
        config, engine=SimpleNamespace(generation_surfaces=("song",))
    )

    payload = build_model_catalog(
        config,
        capabilities,
        generated_at="2026-01-01T00:00:00Z",
        sequence="1",
        revision="song-only",
    )

    assert payload["modelOfferings"] == []


def test_catalog_advertises_text_and_song_model_from_real_capability_shape() -> None:
    from types import SimpleNamespace

    from hipengine.server.songs import _song_generation_capability

    config = ServerConfig(
        model="/models/fake",
        served_model_name="other-model",
        max_context_tokens=250000,
    )
    capabilities = _capabilities()
    capabilities["song_generation"] = _song_generation_capability(
        config, engine=SimpleNamespace(generation_surfaces=("text", "song"))
    )

    payload = build_model_catalog(
        config,
        capabilities,
        generated_at="2026-01-01T00:00:00Z",
        sequence="1",
        revision="text-and-song",
    )

    assert len(payload["modelOfferings"]) == 1


def test_catalog_withholds_an_offering_with_unknown_context_limits() -> None:
    capabilities = _capabilities()
    capabilities["context"]["configured_max_context_tokens"] = None
    capabilities["context"]["effective_max_context_tokens"] = None

    payload = _build(capabilities)

    # Jouzu requires numeric contextWindow and maxOutputTokens to register a new
    # gateway offering, so an offering without limits must not be published.
    assert payload["modelOfferings"] == []
    assert payload["scope"]["complete"] is False
    assert payload["extensions"]["hipengine"]["reason"] == "context_unknown"


def test_catalog_uses_the_bounded_chat_default_as_its_output_ceiling() -> None:
    payload = build_model_catalog(
        ServerConfig(
            model="/models/fake",
            served_model_name="other-model",
            chat_default_max_tokens=8192,
        ),
        _capabilities(),
        generated_at="2026-01-01T00:00:00Z",
        sequence="1",
        revision="bounded-output",
    )

    assert payload["modelOfferings"][0]["limits"]["maxOutputTokens"] == 8192


def test_catalog_auto_output_budget_is_bounded_by_context() -> None:
    capabilities = _capabilities()
    capabilities["context"]["effective_max_context_tokens"] = 2048

    payload = build_model_catalog(
        ServerConfig(
            model="/models/fake",
            served_model_name="other-model",
            chat_default_max_tokens=None,
        ),
        capabilities,
        generated_at="2026-01-01T00:00:00Z",
        sequence="1",
        revision="auto-output",
    )

    assert payload["modelOfferings"][0]["limits"]["maxOutputTokens"] == 2048


def test_publisher_does_not_publish_an_unloaded_model_as_a_loaded_offering(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "hipengine.server.model_catalog.capabilities_payload",
        lambda config, state, context: _capabilities(),
    )
    publisher = ModelCatalogPublisher(
        ServerConfig(model="/models/fake", served_model_name="other-model"),
        SimpleNamespace(hipengine_llm=None),
        SimpleNamespace(effective_max_tokens=lambda engine: None),
    )

    payload = publisher.payload()

    assert payload["modelOfferings"] == []
    assert payload["scope"]["complete"] is False
    assert payload["extensions"]["hipengine"]["loaded"] is False


def test_publisher_does_not_publish_an_engine_while_startup_is_not_ready(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "hipengine.server.model_catalog.capabilities_payload",
        lambda config, state, context: _capabilities(),
    )
    publisher = ModelCatalogPublisher(
        ServerConfig(model="/models/fake", served_model_name="other-model"),
        SimpleNamespace(
            hipengine_llm=object(),
            hipengine_readiness=SimpleNamespace(model_loaded=True, status="starting"),
        ),
        SimpleNamespace(effective_max_tokens=lambda engine: None),
    )

    payload = publisher.payload()
    assert payload["modelOfferings"] == []
    assert payload["scope"]["complete"] is False


def test_publisher_reuses_snapshot_and_advances_revision_when_capabilities_change(
    monkeypatch,
) -> None:
    current = _capabilities()
    monkeypatch.setattr(
        "hipengine.server.model_catalog.capabilities_payload",
        lambda config, state, context: deepcopy(current),
    )
    state = SimpleNamespace(hipengine_llm=object())
    publisher = ModelCatalogPublisher(
        ServerConfig(model="/models/fake", served_model_name="other-model"),
        state,
        SimpleNamespace(effective_max_tokens=lambda engine: None),
    )

    first = publisher.payload()
    assert publisher.payload() == first

    current["model"]["id"] = "replacement-model"
    current["context"]["effective_max_context_tokens"] = 131072
    second = publisher.payload()

    assert second["modelOfferings"][0]["modelId"] == "replacement-model"
    assert second["modelOfferings"][0]["limits"]["contextWindow"] == 131072
    assert second["revision"] != first["revision"]
    assert int(second["sequence"]) > int(first["sequence"])


def test_publisher_advances_revision_across_a_withheld_loaded_cycle(monkeypatch) -> None:
    current = _capabilities()
    monkeypatch.setattr(
        "hipengine.server.model_catalog.capabilities_payload",
        lambda config, state, context: deepcopy(current),
    )
    state = SimpleNamespace(hipengine_llm=object())
    publisher = ModelCatalogPublisher(
        ServerConfig(model="/models/fake", served_model_name="other-model"),
        state,
        SimpleNamespace(effective_max_tokens=lambda engine: None),
    )

    first = publisher.payload()
    state.hipengine_llm = None
    withheld = publisher.payload()
    state.hipengine_llm = object()
    reloaded = publisher.payload()

    # Jouzu rejects a reused revision whose document digest changed.
    assert first["modelOfferings"][0]["modelId"] == reloaded["modelOfferings"][0]["modelId"]
    assert first["revision"] != reloaded["revision"]
    assert withheld["revision"] not in {first["revision"], reloaded["revision"]}
    assert int(first["sequence"]) < int(withheld["sequence"]) < int(reloaded["sequence"])
    assert first["scope"]["complete"] is True
    assert withheld["scope"]["complete"] is False


def test_publisher_resolves_prepared_context_for_auto_max_context(monkeypatch) -> None:
    capabilities = _capabilities()
    capabilities["context"]["configured_max_context_tokens"] = None
    capabilities["context"]["effective_max_context_tokens"] = None
    monkeypatch.setattr(
        "hipengine.server.model_catalog.capabilities_payload",
        lambda config, state, context: deepcopy(capabilities),
    )
    publisher = ModelCatalogPublisher(
        ServerConfig(model="/models/fake", served_model_name="other-model"),
        SimpleNamespace(hipengine_llm=object()),
        SimpleNamespace(effective_max_tokens=lambda engine: 131072),
    )

    payload = publisher.payload()

    assert payload["scope"]["complete"] is True
    assert payload["modelOfferings"][0]["limits"] == {
        "contextWindow": 131072,
        "maxOutputTokens": 4096,
    }
