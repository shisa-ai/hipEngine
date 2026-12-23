"""Server configuration and the few engine facts every server module needs."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from hipengine import DMSConfig
from hipengine.kernels.backends import backend_package_capability
from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.llm import resolve_generation_surfaces
from hipengine.models import DEFAULT_GENERATION_SURFACES


_LOGGER = logging.getLogger("uvicorn.error")
_THINKING_START_MARKER = "<think>"
_THINKING_CLOSE_MARKER = "</think>"


def _thinking_close_marker(target: Any) -> str:
    """The text that closes reasoning for ``target`` (default ``</think>``)."""

    marker = getattr(target, "thinking_close_marker", None)
    return str(marker) if marker else _THINKING_CLOSE_MARKER


_CONTINUATION_TTL_SECONDS = 15 * 60
_GGUF_DEFAULT_AR_MAX_ACTIVE_REQUESTS = 4
_GGUF_MTP_MAX_ACTIVE_REQUESTS = 4
_SPECULATIVE_MTP_SERVING_MODES = ("off", "opt_in", "auto", "enabled")
_SPECULATIVE_MTP_THINKING_MODES = ("auto", "hint", "hard")


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the optional OpenAI-compatible server."""

    model: str
    backend: str = "auto"
    quant: str = "auto"
    served_model_name: str | None = None
    api_key: str | None = None
    ready_file: str | None = None
    eager_load: bool = True
    eager_load_prompt: str = "one two three four"
    eager_load_max_tokens: int = 1
    startup_chat_smoke: bool = True
    startup_scratch_probe: bool = True
    startup_min_free_mib: int | None = None
    max_context_tokens: int | None = None
    chat_default_max_tokens: int | None = 4096
    dms: "DMSConfig | None" = None
    kv_storage: str = "auto"
    kv_scale_dtype: str = "fp16"
    kv_scale_granularity: str = "per_token_head"
    dms_metadata_path: str | None = None
    generation_batch_window_ms: float = 0.0
    stream_queue_max_chunks: int = 16
    shutdown_grace_seconds: float = 5.0
    request_timeout_ms: float | None = None
    metrics: str = "off"
    # The engine loop's default. The gfx1100 numerical gate is still open and
    # tracked in docs/REFACTOR.md; the per-request path fails closed with a
    # recorded reason, so an unqualified row prefills privately. See the
    # --prefix-cache default in hipengine/server/__main__.py.
    prefix_cache: str | None = None
    info: bool = False
    debug: bool = False
    replay_dir: str | None = None
    replay_redaction: str = "hash"
    max_queued_requests: int | None = None
    max_active_requests: int | None = None
    max_chat_sessions: int | None = None
    queue_retry_after_seconds: int = 1
    speculative_mtp_serving: str = "auto"
    speculative_mtp_thinking: str = "auto"
    speculative_provider: str | None = None
    draft_model: str | None = None
    speculative_candidate_budget: int | None = None
    mtp_hot_vocab: str | None = None
    vision_model: str | None = None
    # Companion decoder checkpoint for models whose pipeline needs a second
    # artifact to produce its output (YuE2 decodes latents with ``m-a-p/YuE2-Vae``).
    vae_model: str | None = None
    # HTTP vision input bounds. None means: take the decoded-pixel bound from
    # the engine's declared ``vision_max_pixels`` (falling back to the 1 MP
    # Qwen4Exp scope), and scale the compressed-payload bound with it.
    vision_max_pixels: int | None = None
    vision_max_image_bytes: int | None = None
    created: int = field(default_factory=lambda: int(time.time()))
    execution_profile: str | None = None
    ar_packed_decode: bool | None = None
    ar_stream_decode: bool | None = None

    def __post_init__(self) -> None:
        from hipengine.execution_profiles import resolve_requested_execution_profile
        from hipengine.kvcache.dms_serving import resolve_dms_serving_options

        path, capacity, prefix = resolve_dms_serving_options(
            self.dms_metadata_path, self.max_active_requests, self.prefix_cache, dms=self.dms
        )
        object.__setattr__(self, "dms_metadata_path", path)
        object.__setattr__(self, "max_active_requests", capacity)
        object.__setattr__(self, "prefix_cache", resolve_prefix_cache_mode(prefix))

        if self.dms is not None:
            if not isinstance(self.dms, DMSConfig):
                raise TypeError("dms must be a DMSConfig")
            if self.max_active_requests not in (None, 1):
                raise ValueError("DMS compact serving requires max_active_requests=1")
            if self.prefix_cache != "off":
                raise ValueError("DMS compact KV has no radix prefix-cache adapter; set prefix_cache='off'")
            if self.speculative_mtp_serving != "off" or self.speculative_provider is not None:
                raise ValueError("DMS compact KV has no speculative serving adapter; set speculative_mtp_serving='off'")
            if self.kv_storage not in ("auto", "bf16", "int8_per_token_head"):
                raise ValueError("DMS compact storage must be bf16 or int8_per_token_head")
            object.__setattr__(self, "max_active_requests", 1)
            if self.kv_storage == "auto":
                object.__setattr__(self, "kv_storage", "bf16")
        profile = resolve_requested_execution_profile(self.execution_profile)
        object.__setattr__(
            self,
            "execution_profile",
            None if profile is None else profile.value,
        )
        mode = str(self.speculative_mtp_serving).strip().lower().replace("-", "_")
        if mode not in _SPECULATIVE_MTP_SERVING_MODES:
            raise ValueError(
                "speculative_mtp_serving must be one of: "
                + ", ".join(_SPECULATIVE_MTP_SERVING_MODES)
            )
        object.__setattr__(self, "speculative_mtp_serving", mode)
        thinking = str(self.speculative_mtp_thinking).strip().lower().replace("-", "_")
        if thinking not in _SPECULATIVE_MTP_THINKING_MODES:
            raise ValueError(
                "speculative_mtp_thinking must be one of: "
                + ", ".join(_SPECULATIVE_MTP_THINKING_MODES)
            )
        object.__setattr__(self, "speculative_mtp_thinking", thinking)
        provider = (
            None
            if self.speculative_provider is None
            else str(self.speculative_provider).strip()
        )
        drafter = None if self.draft_model is None else str(self.draft_model).strip()
        if provider == "":
            raise ValueError("speculative_provider must be non-empty when set")
        if drafter == "":
            raise ValueError("draft_model must be non-empty when set")
        # A draft model alone resolves its provider from the model plugin when
        # the engine loads; a plugin that declares none refuses it there.
        if provider is not None and drafter is None:
            raise ValueError("speculative_provider requires draft_model")
        candidate_budget = (
            None
            if self.speculative_candidate_budget is None
            else int(self.speculative_candidate_budget)
        )
        if candidate_budget is not None and candidate_budget <= 0:
            raise ValueError("speculative_candidate_budget must be positive")
        object.__setattr__(self, "speculative_provider", provider)
        object.__setattr__(self, "draft_model", drafter)
        object.__setattr__(self, "speculative_candidate_budget", candidate_budget)
        vision_model = (
            None if self.vision_model is None else str(self.vision_model).strip()
        )
        if vision_model == "":
            raise ValueError("vision_model must be non-empty when set")
        object.__setattr__(self, "vision_model", vision_model)
        vae_model = None if self.vae_model is None else str(self.vae_model).strip()
        if vae_model == "":
            raise ValueError("vae_model must be non-empty when set")
        object.__setattr__(self, "vae_model", vae_model)
        for name in ("vision_max_pixels", "vision_max_image_bytes"):
            value = getattr(self, name)
            if value is None:
                continue
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive when set")
            object.__setattr__(self, name, int(value))
        if int(self.stream_queue_max_chunks) < 2:
            raise ValueError("stream_queue_max_chunks must be at least 2")
        if float(self.shutdown_grace_seconds) < 0.0:
            raise ValueError("shutdown_grace_seconds must be non-negative")
        object.__setattr__(self, "stream_queue_max_chunks", int(self.stream_queue_max_chunks))
        object.__setattr__(self, "shutdown_grace_seconds", float(self.shutdown_grace_seconds))

    @property
    def model_id(self) -> str:
        """Public model identifier exposed through the OpenAI API."""

        if self.served_model_name:
            return self.served_model_name
        path = Path(self.model)
        if path.exists() and path.name:
            return path.name
        return self.model


def _server_model_identity(config: ServerConfig, engine: Any | None = None) -> dict[str, str]:
    """Return requested model identity, replacing selectors after engine resolution."""

    backend = str(config.backend)
    quant = str(config.quant)
    if engine is not None:
        resolved_backend = str(getattr(engine, "_resolved_backend", "") or "").strip()
        resolved_quant = str(getattr(engine, "_resolved_quant", "") or "").strip()
        if resolved_backend and resolved_backend != "auto":
            backend = resolved_backend
        if resolved_quant and resolved_quant != "auto":
            quant = resolved_quant
    return {"id": config.model_id, "backend": backend, "quant": quant}


def _server_execution_profile(
    config: ServerConfig,
    engine: Any | None = None,
) -> dict[str, Any]:
    requested = config.execution_profile
    if engine is None:
        return {
            "requested": requested,
            "resolved": None,
            "manifest_sha256": None,
            "strict_manifest_sha256": None,
            "fell_back_to_strict": None,
            "migration_default_preserved": requested is None,
        }
    resolved = getattr(engine, "resolved_execution_profile", requested)
    manifest_hash = getattr(engine, "execution_profile_manifest_sha256", None)
    strict_manifest_hash = getattr(
        engine, "execution_profile_strict_manifest_sha256", None
    )
    fell_back = getattr(engine, "execution_profile_fell_back_to_strict", None)
    return {
        "requested": requested,
        "resolved": resolved,
        "manifest_sha256": manifest_hash,
        "strict_manifest_sha256": strict_manifest_hash,
        "fell_back_to_strict": fell_back,
        "migration_default_preserved": resolved is None,
        **({"qualification_failure": reason} if (
            reason := getattr(engine, "execution_profile_qualification_failure", None)
        ) else {}),
    }


def _server_model_uses_gguf(config: ServerConfig, engine: Any | None = None) -> bool:
    """Return whether server grouping must use the retained GGUF width caps."""

    quant = _server_model_identity(config, engine)["quant"]
    if quant != "auto":
        return quant.startswith("gguf_")

    path = Path(config.model).expanduser()
    if path.suffix.lower() == ".gguf":
        return True
    from hipengine.loading import resolve_model_path

    path = resolve_model_path(config.model)
    if path.is_file():
        return path.suffix.lower() == ".gguf"
    return path.is_dir() and any(path.glob("*.gguf"))


def _gguf_mtp_batch_route_max_active_requests(
    config: ServerConfig,
    engine: Any | None = None,
) -> int:
    """Resolve the production physical MTP width from backend metadata."""

    profile = _server_execution_profile(config, engine).get("resolved")
    if profile != "production":
        return _GGUF_MTP_MAX_ACTIVE_REQUESTS
    backend = _server_model_identity(config, engine)["backend"]
    try:
        width_depths = backend_package_capability(
            backend,
            "GGUF_SPECDEC2_MTP2_PHYSICAL_WIDTH_DEPTHS",
            {},
        )
        profile_cells = width_depths.get(profile, ())
        physical_widths = tuple(sorted({int(cell[0]) for cell in profile_cells}))
        physical_max = max(physical_widths)
    except (AttributeError, ImportError, IndexError, TypeError, ValueError):
        return _GGUF_MTP_MAX_ACTIVE_REQUESTS
    return physical_max


def _resolved_generation_surfaces(engine: Any | None) -> tuple[str, ...]:
    """Return the surfaces the served model declares, defaulting to text.

    A model plugin that declares nothing is a text model, which is every plugin
    but YuE2. The declaration is read from the model, never inferred from its
    name or artifact, so an unfamiliar checkpoint still routes by capability.
    """

    if engine is None:
        return DEFAULT_GENERATION_SURFACES
    surfaces = getattr(engine, "generation_surfaces", None)
    if surfaces is None:
        return DEFAULT_GENERATION_SURFACES
    return tuple(str(surface) for surface in surfaces)


def _served_generation_surfaces(app: FastAPI) -> tuple[str, ...]:
    """The served surfaces, from the startup resolution when there is one."""

    cached = getattr(app.state, "hipengine_generation_surfaces", None)
    if cached is not None:
        return tuple(cached)
    return _resolved_generation_surfaces(getattr(app.state, "hipengine_llm", None))


def _startup_generation_surfaces(config: ServerConfig) -> tuple[str, ...]:
    """Resolve the declared surfaces at startup without loading weights.

    A model this cannot resolve fails at load with its own message, so routing
    reports the default surface rather than pre-empting that with a guess.
    """

    try:
        return resolve_generation_surfaces(config.model)
    except Exception:
        _LOGGER.warning(
            "SURFACES: could not resolve declared surfaces for model=%s; "
            "assuming the text surface",
            config.model,
            exc_info=True,
        )
        return DEFAULT_GENERATION_SURFACES


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _model_chat_protocol_target(engine: Any | None, *, initialize: bool = False) -> Any | None:
    if engine is None:
        return None
    generator = getattr(engine, "_text_generator", None)
    if generator is None and initialize:
        loader = getattr(engine,"_get_text_generator",None)
        if callable(loader):
            generator = loader()
    return generator or engine


def _chat_default_max_tokens_label(config: ServerConfig) -> str:
    return "auto" if config.chat_default_max_tokens is None else str(int(config.chat_default_max_tokens))


def _loaded_engine(app: FastAPI) -> Any | None:
    return getattr(app.state, "hipengine_llm", None)
