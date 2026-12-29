"""Publish the served hipEngine models as a Jouzu model-catalog snapshot.

The catalog describes metadata only. A worker publishes its one model; the
router (``hipengine/router``) publishes every model it lists.
"""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from hipengine.server.capability_manifest import capabilities_payload
from hipengine.server.config import ServerConfig
from hipengine.server.request_vocabulary import _BINARY_ON_BUDGET_EFFORT
from hipengine.server.resident_context import ResidentContext

CATALOG_MEDIA_TYPE = "application/vnd.jouzu.model-catalog+json; version=1"

_PROVIDER_ID = "hipengine"
_ROUTE_ID = "hipengine/openai"
_PROFILE_ID = "hipengine/openai-ingress-v1"
_API = "openai-chat-completions"
_STANDARD_THINKING_LEVELS = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


def catalog_id(port: int | None) -> str:
    """Name this server's catalog stream, stable across restarts.

    Jouzu treats one catalog ID as one stream and refuses to load any catalog
    when two sources publish different revisions of it, so servers on other hosts
    or ports need their own ID.  The hostname is hashed to keep it out of the
    document.
    """

    identity = f"{socket.gethostname()}:{port}"
    return f"hipengine-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}"


def _thinking_levels(capabilities: dict[str, Any]) -> tuple[list[str], str | None]:
    """Map the model's declared reasoning controls onto Jouzu's thinking levels.

    A model that declares no controls gets only ``off``.  The default is ``None``
    when the model does not state one that a Jouzu level can express.
    """

    model = capabilities["features"]["reasoning_controls"].get("model")
    if model is None:
        return ["off"], "off"
    resolution = model["standard_resolution"]
    levels = [
        level
        for level in ("off", *_STANDARD_THINKING_LEVELS)
        if resolution.get(level, "unsupported") != "unsupported"
    ]
    default = model.get("default_level") or model["default"]
    if default == "on":
        # An on/off template has no level; use the one whose budget the server
        # itself gives a plain "on".
        default = _BINARY_ON_BUDGET_EFFORT
    elif model["binary"] and model.get("default_enabled") is None:
        default = None
    elif default not in levels:
        default = next((level for level in levels if resolution[level] == default), None)
    return levels, default


def _accepts_agent_images(multimodal: dict[str, Any]) -> bool:
    """Whether images work in the streamed, tool-bearing requests Jouzu sends."""

    return (
        bool(multimodal["available"])
        and "image_url" in multimodal["content_parts"]
        and not {"stream", "tools"} & set(multimodal["unsupported"])
    )


def _compatibility_profile(profile_id: str, effort_levels: list[str]) -> dict[str, Any]:
    return {
        "id": profile_id,
        "appliesTo": "ingress",
        "protocol": _API,
        "instructionRoles": {
            "accepted": ["system", "user", "assistant", "tool"],
            "preferred": "system",
            "developer": "rewrite_to_system",
        },
        "reasoning": {
            "supported": "yes" if effort_levels else "no",
            "effortControl": {
                "supported": "yes" if effort_levels else "no",
                "levels": effort_levels,
            },
        },
        "projections": {
            "pi": {
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": bool(effort_levels),
                    "thinkingFormat": "openai",
                    "supportsUsageInStreaming": True,
                    "maxTokensField": "max_tokens",
                    "supportsStore": False,
                    "supportsStrictMode": False,
                }
            }
        },
    }


def _withheld_reason(capabilities: dict[str, Any] | None) -> str | None:
    if capabilities is None:
        return "model_not_loaded"
    if "text" not in capabilities["song_generation"]["surfaces"]:
        return "non_text_surface"
    if capabilities["context"]["effective_max_context_tokens"] is None:
        # Jouzu cannot register a new gateway offering without context and
        # output limits, so withhold it rather than emit an incomplete one.
        return "context_unknown"
    return None


def _offering(
    model_id: str, capabilities: dict[str, Any], levels: list[str], default_level: str | None,
    profile_id: str,
) -> dict[str, Any]:
    features = capabilities["features"]
    context_window = capabilities["context"]["effective_max_context_tokens"]
    offering_capabilities = ["text"]
    if features["streaming"]:
        offering_capabilities.append("streaming")
    if features["tools"]["enabled"]:
        offering_capabilities.append("tool_calling")
    if levels != ["off"]:
        offering_capabilities.append("reasoning")
    offering: dict[str, Any] = {
        "id": f"{_PROVIDER_ID}/{model_id}",
        "providerId": _PROVIDER_ID,
        "modelId": model_id,
        "name": model_id,
        "routeIds": [_ROUTE_ID],
        "compatibilityProfileIds": [profile_id],
        "api": _API,
        "modalities": (
            ["text", "image"] if _accepts_agent_images(features["multimodal"]) else ["text"]
        ),
        "capabilities": offering_capabilities,
        "supportedThinkingLevels": levels,
        # The server has no output ceiling below the context window:
        # --chat-default-max-tokens only fills in an omitted limit.  Pi trims
        # this value to the room the prompt leaves.
        "limits": {
            "contextWindow": context_window,
            "maxOutputTokens": context_window,
        },
    }
    if default_level is not None:
        offering["defaultThinkingLevel"] = default_level
    return offering


def build_model_catalog(
    models: Mapping[str, dict[str, Any] | None], *, catalog_id: str
) -> dict[str, Any]:
    """Describe the served models, without the per-snapshot revision fields.

    ``models`` maps each model ID to its capabilities manifest, or to ``None``
    while the model has not been loaded and so cannot describe itself.
    """

    offerings: list[dict[str, Any]] = []
    withheld: dict[str, str] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for model_id, capabilities in models.items():
        reason = _withheld_reason(capabilities)
        if reason is not None or capabilities is None:
            withheld[model_id] = reason or "model_not_loaded"
            continue
        levels, default_level = _thinking_levels(capabilities)
        effort_levels = [level for level in levels if level != "off"]
        profile_id = "/".join((_PROFILE_ID, *effort_levels))
        profiles[profile_id] = _compatibility_profile(profile_id, effort_levels)
        offerings.append(_offering(model_id, capabilities, levels, default_level, profile_id))

    return {
        "$schema": "https://jouzu.ai/schemas/model-catalog/v1.json",
        "format": "jouzu.model-catalog",
        "schemaVersion": "1.0",
        "kind": "snapshot",
        "catalogId": catalog_id,
        "source": {"id": _PROVIDER_ID, "type": "authenticated_gateway"},
        "scope": {
            # Jouzu quarantines a complete catalog that replaces a non-empty one
            # with no offerings.  Declare incomplete while every offering is
            # withheld so stale models are retired instead of left active.
            "complete": bool(offerings),
            "accountScoped": False,
            "includes": [
                "providers",
                "routes",
                "modelOfferings",
                "compatibilityProfiles",
            ],
        },
        "dependencies": [],
        "providers": [
            {
                "id": _PROVIDER_ID,
                "name": "hipEngine",
                "api": _API,
            }
        ],
        "routes": [{"id": _ROUTE_ID, "providerId": _PROVIDER_ID}],
        "canonicalModels": [],
        "modelOfferings": offerings,
        "compatibilityProfiles": list(profiles.values()),
        "matchRules": [],
        "evidence": [],
        "tombstones": [],
        "extensions": {
            "hipengine": {
                "capabilities_url": "/v1/hipengine/capabilities",
                "withheld": withheld,
            }
        },
    }


class CatalogRevisions:
    """Stamp a document with a new revision only when its content changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fingerprint: str | None = None
        self._payload: dict[str, Any] = {}
        self._last_sequence = 0

    def stamp(self, document: dict[str, Any]) -> dict[str, Any]:
        fingerprint = hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        with self._lock:
            if self._fingerprint == fingerprint:
                return self._payload
            # Wall-clock nanoseconds keep the sequence advancing across restarts.
            # The revision includes it, so returning to earlier content never
            # reuses a revision under a different digest.
            sequence = max(time.time_ns(), self._last_sequence + 1)
            self._payload = {
                **document,
                "revision": hashlib.sha256(f"{sequence}:{fingerprint}".encode("ascii")).hexdigest(),
                "sequence": str(sequence),
                "generatedAt": datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }
            self._fingerprint = fingerprint
            self._last_sequence = sequence
            return self._payload


class ModelCatalogPublisher:
    """Publish the one model this process serves."""

    def __init__(self, config: ServerConfig, state: Any, context: ResidentContext) -> None:
        self._config = config
        self._state = state
        self._context = context
        self._revisions = CatalogRevisions()

    def _model_loaded(self) -> bool:
        engine = getattr(self._state, "hipengine_llm", None)
        readiness = getattr(self._state, "hipengine_readiness", None)
        return (
            engine is not None
            # An engine that has not built its generator cannot say yet what
            # reasoning controls or image inputs the model has.
            and getattr(engine, "_text_generator", engine) is not None
            and bool(getattr(readiness, "model_loaded", True))
            and getattr(readiness, "status", "ready") == "ready"
        )

    def payload(self, *, port: int | None) -> dict[str, Any]:
        capabilities = (
            capabilities_payload(self._config, self._state, self._context)
            if self._model_loaded()
            else None
        )
        return self._revisions.stamp(
            build_model_catalog({self._config.model_id: capabilities}, catalog_id=catalog_id(port))
        )
