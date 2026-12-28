"""Publish the loaded hipEngine model as a Jouzu model-catalog snapshot.

The catalog describes metadata only.  It does not add a second model loader or
change the server's single-resident-model routing contract.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from hipengine.server.capability_manifest import capabilities_payload
from hipengine.server.config import ServerConfig
from hipengine.server.resident_context import ResidentContext

CATALOG_MEDIA_TYPE = "application/vnd.jouzu.model-catalog+json; version=1"

_CATALOG_ID = "hipengine-local"
_PROVIDER_ID = "hipengine"
_ROUTE_ID = "hipengine/openai"
_PROFILE_ID = "hipengine/openai-ingress-v1"
_API = "openai-chat-completions"
_CATALOG_AUTO_MAX_OUTPUT_TOKENS = 4096
_STANDARD_THINKING_LEVELS = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


def _catalog_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _thinking_levels(capabilities: dict[str, Any]) -> tuple[list[str], str | None, bool]:
    """Map the server's reasoning resolution onto Jouzu's thinking levels."""

    controls = capabilities.get("features", {}).get("reasoning_controls", {})
    if not controls.get("enabled", False):
        return ["off"], "off", False

    model = controls.get("model")
    if isinstance(model, dict):
        resolution = model.get("standard_resolution")
        if not isinstance(resolution, dict):
            resolution = {}
        native = model.get("native_levels")
        if not isinstance(native, (list, tuple)):
            native = ()
        supports_off = bool(model.get("supports_off", False))
        default = model.get("default_level") or model.get("default")
    else:
        # If a caller supplies capabilities without model-specific resolution,
        # retain the standard controls rather than silently disabling thinking.
        resolution = {}
        native = ()
        supports_off = True
        default = None

    levels = ["off"] if supports_off else []
    for level in _STANDARD_THINKING_LEVELS:
        resolved = resolution.get(level)
        if resolved is None:
            resolved = level if not native or level in native else "unsupported"
        if resolved != "unsupported":
            levels.append(level)
    if not any(level != "off" for level in levels):
        levels.append("minimal")

    if default == "on":
        default = "minimal" if "minimal" in levels else next(
            (level for level in levels if level != "off"), "off"
        )
    elif default not in levels:
        default = next((level for level in levels if level != "off"), levels[0])
    reasoning = any(level != "off" for level in levels)
    return levels, default, reasoning


def _context_limits(
    config: ServerConfig, capabilities: dict[str, Any]
) -> dict[str, int]:
    context = capabilities.get("context", {})
    context_window = _catalog_positive_int(context.get("effective_max_context_tokens"))
    if context_window is None:
        context_window = _catalog_positive_int(context.get("configured_max_context_tokens"))
    if context_window is None:
        return {}
    # Pi uses maxOutputTokens as both its default and its request ceiling.  Use
    # the server's bounded chat default instead of the entire context window.
    # ``auto`` has no finite default, so use a conservative catalog budget.
    default_output = config.chat_default_max_tokens
    if default_output is None:
        default_output = _CATALOG_AUTO_MAX_OUTPUT_TOKENS
    max_output = min(context_window, max(1, int(default_output)))
    return {
        "contextWindow": context_window,
        "maxOutputTokens": max_output,
    }


def _compatibility_profile(levels: list[str], reasoning: bool) -> dict[str, Any]:
    effort_levels = [level for level in levels if level != "off"]
    return {
        "id": _PROFILE_ID,
        "appliesTo": "ingress",
        "protocol": _API,
        "instructionRoles": {
            "accepted": ["system", "user", "assistant", "tool"],
            "preferred": "system",
            "developer": "rewrite_to_system",
        },
        "reasoning": {
            "supported": "yes" if reasoning else "no",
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


def build_model_catalog(
    config: ServerConfig,
    capabilities: dict[str, Any],
    *,
    generated_at: str,
    sequence: str,
    revision: str,
    loaded: bool = True,
) -> dict[str, Any]:
    """Build one complete catalog document from a capabilities manifest."""

    features = capabilities.get("features", {})
    model_id = str(capabilities.get("model", {}).get("id") or config.model_id)
    surfaces = capabilities.get("song_generation", {}).get("surfaces")
    text_surface = not isinstance(surfaces, (list, tuple)) or "text" in surfaces
    levels, default_level, reasoning = _thinking_levels(capabilities)

    offerings: list[dict[str, Any]] = []
    withheld_reason: str | None = None if loaded else "model_not_loaded"
    limits: dict[str, int] = {}
    if loaded and text_surface and features.get("chat_completions", True):
        limits = _context_limits(config, capabilities)
        if limits:
            modalities = ["text"]
            multimodal = features.get("multimodal", {})
            if multimodal.get("available") and "image_url" in multimodal.get("content_parts", ()):
                modalities.append("image")
            offering_capabilities = ["text"]
            if features.get("streaming", False):
                offering_capabilities.append("streaming")
            if features.get("tools", {}).get("enabled", False):
                offering_capabilities.append("tool_calling")
            if reasoning:
                offering_capabilities.append("reasoning")
            offering: dict[str, Any] = {
                "id": f"{_PROVIDER_ID}/{model_id}",
                "providerId": _PROVIDER_ID,
                "modelId": model_id,
                "name": model_id,
                "routeIds": [_ROUTE_ID],
                "compatibilityProfileIds": [_PROFILE_ID],
                "api": _API,
                "modalities": modalities,
                "capabilities": offering_capabilities,
                "supportedThinkingLevels": levels,
                "limits": limits,
            }
            if default_level is not None:
                offering["defaultThinkingLevel"] = default_level
            offerings.append(offering)
        else:
            # Jouzu cannot register a new gateway offering without context and
            # output limits, so withhold it rather than emit an incomplete one.
            withheld_reason = "context_unknown"
    elif loaded:
        withheld_reason = (
            "non_text_surface" if not text_surface else "chat_completions_unavailable"
        )

    return {
        "$schema": "https://jouzu.ai/schemas/model-catalog/v1.json",
        "format": "jouzu.model-catalog",
        "schemaVersion": "1.0",
        "kind": "snapshot",
        "catalogId": _CATALOG_ID,
        "revision": revision,
        "sequence": str(sequence),
        "generatedAt": generated_at,
        "source": {"id": _PROVIDER_ID, "type": "authenticated_gateway"},
        "scope": {
            # Jouzu quarantines a complete catalog that replaces a non-empty one
            # with no offerings.  Declare incomplete while the single offering is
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
        "routes": [
            {
                "id": _ROUTE_ID,
                "providerId": _PROVIDER_ID,
                "compatibilityProfileIds": [_PROFILE_ID],
            }
        ],
        "canonicalModels": [],
        "modelOfferings": offerings,
        "compatibilityProfiles": [_compatibility_profile(levels, reasoning)],
        "matchRules": [],
        "evidence": [],
        "tombstones": [],
        "extensions": {
            "hipengine": {
                "capabilities_url": "/v1/hipengine/capabilities",
                "loaded": loaded,
                **({} if withheld_reason is None else {"reason": withheld_reason}),
            }
        },
    }


class ModelCatalogPublisher:
    """Cache a snapshot until the loaded model's catalog metadata changes."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        context: ResidentContext,
    ) -> None:
        self._config = config
        self._state = state
        self._context = context
        self._instance_id = str(time.time_ns())
        self._lock = threading.Lock()
        self._fingerprint: str | None = None
        self._payload: dict[str, Any] | None = None
        self._last_sequence = 0

    def payload(self) -> dict[str, Any]:
        capabilities = capabilities_payload(self._config, self._state, self._context)
        engine = getattr(self._state, "hipengine_llm", None)
        readiness = getattr(self._state, "hipengine_readiness", None)
        loaded = (
            engine is not None
            and bool(getattr(readiness, "model_loaded", True))
            and getattr(readiness, "status", "ready") == "ready"
        )
        # capabilities_payload reads the cached effective context, which is still
        # unset under the default --max-context-tokens auto until a request
        # prepares the resident session.  Ask the context owner for the prepared
        # length so the catalog can register the offering on a fresh server.
        if loaded:
            effective_context = self._context.effective_max_tokens(engine)
            if effective_context is not None:
                context = dict(capabilities.get("context") or {})
                if context.get("effective_max_context_tokens") is None:
                    context["effective_max_context_tokens"] = effective_context
                capabilities["context"] = context
        semantic = build_model_catalog(
            self._config,
            capabilities,
            generated_at="",
            sequence="0",
            revision="",
            loaded=loaded,
        )
        for key in ("generatedAt", "sequence", "revision"):
            semantic.pop(key)
        fingerprint = hashlib.sha256(
            json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        with self._lock:
            if self._fingerprint == fingerprint and self._payload is not None:
                return self._payload
            sequence = max(time.time_ns(), self._last_sequence + 1)
            generated_at = (
                datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
            # Include the sequence so a later snapshot with the same semantic
            # content but a different digest never reuses an earlier revision.
            revision = hashlib.sha256(
                f"{self._instance_id}:{sequence}:{fingerprint}".encode("ascii")
            ).hexdigest()
            payload = build_model_catalog(
                self._config,
                capabilities,
                generated_at=generated_at,
                sequence=str(sequence),
                revision=revision,
                loaded=loaded,
            )
            self._fingerprint = fingerprint
            self._payload = payload
            self._last_sequence = sequence
            return payload
