from __future__ import annotations

from fastapi.testclient import TestClient

from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig
from hipengine.server.model_catalog import CATALOG_MEDIA_TYPE


class _LoadedFakeLLM:
    tokenizer = None

    def tokenize(self, text: str) -> tuple[int, ...]:
        return tuple(range(len(text.split())))

    def detokenize(self, token_ids) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_jouzu_catalog_endpoint_requires_auth_and_returns_catalog_media_type() -> None:
    app = create_app(
        ServerConfig(
            model="/models/fake",
            served_model_name="fake-model",
            api_key="secret",
            eager_load=False,
            max_context_tokens=131072,
        ),
        llm=_LoadedFakeLLM(),
    )
    client = TestClient(app)

    unauthorized = client.get("/v1/jouzu/model-catalog")
    assert unauthorized.status_code == 401

    response = client.get(
        "/v1/jouzu/model-catalog",
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(CATALOG_MEDIA_TYPE)
    payload = response.json()
    assert payload["format"] == "jouzu.model-catalog"
    assert payload["modelOfferings"][0]["modelId"] == "fake-model"
    assert payload["modelOfferings"][0]["limits"]["contextWindow"] == 131072
    assert payload["sequence"].isdigit()
    assert len(payload["revision"]) == 64

    # A read that does not change the model snapshot is not a new catalog revision.
    assert client.get(
        "/v1/jouzu/model-catalog",
        headers={"Authorization": "Bearer secret"},
    ).json() == payload


def test_jouzu_catalog_endpoint_withholds_a_lazy_model() -> None:
    app = create_app(
        ServerConfig(
            model="/models/fake",
            served_model_name="fake-model",
            api_key="secret",
            eager_load=False,
        ),
        llm=None,
    )
    client = TestClient(app)

    response = client.get(
        "/v1/jouzu/model-catalog",
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["modelOfferings"] == []
    assert payload["extensions"]["hipengine"] == {
        "capabilities_url": "/v1/hipengine/capabilities",
        "loaded": False,
        "reason": "model_not_loaded",
    }
    assert payload["scope"]["complete"] is False


def test_jouzu_catalog_resolves_prepared_context_under_auto_max_context() -> None:
    class _PreparedFakeLLM(_LoadedFakeLLM):
        _session = type("_Session", (), {"max_sequence_length": 131072})()

    app = create_app(
        ServerConfig(
            model="/models/fake",
            served_model_name="fake-model",
            api_key="secret",
            eager_load=False,
            max_context_tokens=None,
        ),
        llm=_PreparedFakeLLM(),
    )
    client = TestClient(app)

    payload = client.get(
        "/v1/jouzu/model-catalog",
        headers={"Authorization": "Bearer secret"},
    ).json()

    assert payload["scope"]["complete"] is True
    capabilities = client.get(
        "/v1/hipengine/capabilities",
        headers={"Authorization": "Bearer secret"},
    ).json()
    assert capabilities["context"]["effective_max_context_tokens"] == 131072
    assert payload["modelOfferings"][0]["limits"] == {
        "contextWindow": 131072,
        "maxOutputTokens": 131072,
    }


def test_jouzu_catalog_id_follows_the_bound_port_not_the_host_header() -> None:
    app = create_app(
        ServerConfig(model="/models/fake", served_model_name="fake-model", eager_load=False),
        llm=_LoadedFakeLLM(),
    )

    def served_id(port: int, **headers: str) -> str:
        client = TestClient(app, base_url=f"http://127.0.0.1:{port}")
        return client.get("/v1/jouzu/model-catalog", headers=headers).json()["catalogId"]

    assert served_id(8000) == served_id(8000, host="spoofed:9999")
    assert served_id(8000) != served_id(8001)
