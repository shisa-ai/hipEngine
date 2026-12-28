"""Song-generation requests: parsing, cancellation and capability."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

from fastapi import Request

from hipengine.server.config import ServerConfig, _resolved_generation_surfaces
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.schemas import SongGenerationRequest


class _SongRequestCancellation:
    """Stop a long song request when its client goes away.

    The pipeline polls ``cancelled`` between its stages and inside its decode
    loops, so noticing the disconnect is the whole job here; a running kernel is
    never interrupted mid-call.
    """

    #: How often the connection is checked. A song takes minutes, so a second of
    #: check latency costs nothing and keeps the watcher quiet.
    POLL_SECONDS = 1.0

    def __init__(self, request: Request) -> None:
        self._request = request
        self._cancelled = False
        self._task: asyncio.Task | None = None

    def cancelled(self) -> bool:
        return self._cancelled

    async def start(self) -> None:
        self._task = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        while not self._cancelled:
            try:
                if await self._request.is_disconnected():
                    self._cancelled = True
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                # A connection that cannot be polled is not evidence of a
                # disconnect, so the request keeps running.
                return
            await asyncio.sleep(self.POLL_SECONDS)

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _song_request_from_body(request: SongGenerationRequest, generator: Any) -> Any:
    """Build the model-owned request, reporting invalid fields as request errors."""

    from hipengine.generation.yue2 import SongRequest

    describe = getattr(generator, "song_capabilities", None)
    modes = tuple(describe().get("cot_modes") or ()) if callable(describe) else ()
    cot = str(request.cot).strip().lower()
    if modes and cot not in modes:
        raise OpenAIHTTPError(
            400,
            f"cot must be one of {', '.join(modes)}, not {request.cot!r}",
            code="invalid_request",
            param="cot",
        )
    if request.abc is not None and cot == "off":
        raise OpenAIHTTPError(
            400,
            "an external abc score requires cot=melody or cot=full",
            code="invalid_request",
            param="abc",
        )
    try:
        return SongRequest(
            style=request.style,
            lyrics=request.lyrics,
            cot=cot,
            seed=831001 if request.seed is None else int(request.seed),
            abc=request.abc,
            cfg_scale=None if request.cfg_scale is None else float(request.cfg_scale),
            id="song" if request.request_id is None else str(request.request_id),
        )
    except (TypeError, ValueError) as exc:
        raise OpenAIHTTPError(
            400, str(exc), code="invalid_request", param="request_id"
        ) from exc


def _song_generator(engine: Any) -> Any:
    """Return the model-owned song generator, or refuse with a named capability miss."""

    getter = getattr(engine, "song_generator", None)
    if not callable(getter):
        raise OpenAIHTTPError(
            501,
            "the served model does not implement song generation",
            code="unsupported_feature",
        )
    try:
        return getter()
    except NotImplementedError as exc:
        raise OpenAIHTTPError(
            501,
            f"the served model does not implement song generation: {exc}",
            code="unsupported_feature",
        ) from exc


def _require_text_surface(surfaces: Sequence[str], *, endpoint: str) -> None:
    """Refuse a text endpoint on a model that does not generate text."""

    if "text" in surfaces:
        return
    declared = ", ".join(surfaces) or "nothing"
    suggestion = "; use POST /v1/audio/songs" if "song" in surfaces else ""
    raise OpenAIHTTPError(
        501,
        f"the served model generates {declared} rather than text, so {endpoint} "
        f"is unavailable{suggestion}",
        code="unsupported_feature",
    )


def _song_generation_capability(config: ServerConfig, *, engine: Any | None) -> dict[str, Any]:
    """Describe the song endpoint, and the model's own pipeline facts when loaded."""

    surfaces = _resolved_generation_surfaces(engine)
    if "song" not in surfaces:
        return {
            "enabled": False,
            "reason": "the served model declares no song surface",
            "surfaces": list(surfaces),
        }
    generator = getattr(engine, "_text_generator", None) if engine is not None else None
    describe = getattr(generator, "song_capabilities", None)
    detail = describe() if callable(describe) else None
    # The pipeline reports the checkpoints it resolved, which is what a decoder
    # taken from the Hugging Face cache does not have a config value for.
    resolved = dict((detail or {}).get("checkpoints") or {})
    checkpoints: dict[str, Any] = {
        "model": resolved.get("model") or str(config.model),
        "decoder": resolved.get("vae") or config.vae_model,
    }
    if config.vae_model is None and checkpoints["decoder"] is not None:
        checkpoints["decoder_source"] = "hugging_face_cache"
    return {
        "enabled": True,
        "surfaces": list(surfaces),
        "endpoint": "/v1/audio/songs",
        "response_formats": ["wav", "json"],
        "loaded": bool(generator is not None and getattr(generator, "loaded", False)),
        "checkpoints": checkpoints,
        "detail": detail,
    }
