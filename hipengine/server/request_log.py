"""Request, failure and debug logging, including the environment echo."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import Request

from hipengine.server.config import ServerConfig, _LOGGER
from hipengine.server.mtp_accounting import _mtp_telemetry_parts
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.speculation_report import _mtp2_context_window_resolution
from hipengine.server.stream_events import StreamTimingSource, StreamTimingTracker


# Credentials are reported as present-but-redacted.  Redaction is by exact
# name on purpose: a substring rule on "KEY"/"TOKEN" would hide the tuning
# knobs this echo exists to expose (HIPENGINE_GGUF_INT8_KV_KEY_ONLY,
# HIPENGINE_FULL_QKV_SPLIT_KEY_FUSED).
_ENV_ECHO_PREFIX = "HIPENGINE_"
_ENV_ECHO_REDACTED = frozenset({"HIPENGINE_API_KEY", "HIPENGINE_KEY"})
_ENV_ECHO_REDACTED_VALUE = "<redacted>"


def _effective_hipengine_env(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Report the HIPENGINE_* environment this process actually resolved.

    A launcher that clears or filters the environment (``env -i``, a
    container entrypoint, a systemd unit) can strip a requested knob without
    failing.  The server then keeps its default, and a benchmark that
    believed it had raised a limit silently measures the default instead.
    Echoing the resolved values turns that no-op into something a caller can
    assert against the values it requested.
    """

    source = os.environ if environ is None else environ
    return {
        name: (
            _ENV_ECHO_REDACTED_VALUE if name in _ENV_ECHO_REDACTED else str(value)
        )
        for name, value in sorted(source.items())
        if name.startswith(_ENV_ECHO_PREFIX)
    }


def _mtp2_context_window_log_fields() -> tuple[str, str]:
    """Render the context-window policy as the ``env:``/``resolved:`` pair."""

    resolution = _mtp2_context_window_resolution()
    return ("none", str(resolution["policy"]))


class _DebugPayloadMiddleware:
    """ASGI middleware that logs full HTTP payloads when explicitly enabled."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))
        query = scope.get("query_string", b"")
        if isinstance(query, bytes) and query:
            target = f"{path}?{query.decode('utf-8', 'replace')}"
        else:
            target = path
        request_chunks: list[bytes] = []
        response_chunks: list[bytes] = []
        request_logged = False
        response_status: int | None = None

        def log_request_once() -> None:
            nonlocal request_logged
            if request_logged:
                return
            request_logged = True
            _LOGGER.info(
                "DEBUG_PAYLOAD REQUEST %s %s body=%s",
                method,
                target,
                _debug_payload_text(request_chunks),
            )

        async def receive_wrapper() -> dict[str, Any]:
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if body:
                    request_chunks.append(bytes(body))
                if not message.get("more_body", False):
                    log_request_once()
            return message

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal response_status
            if message.get("type") == "http.response.start":
                response_status = int(message.get("status", 0))
            elif message.get("type") == "http.response.body":
                body = message.get("body", b"")
                if body:
                    response_chunks.append(bytes(body))
                await send(message)
                if not message.get("more_body", False):
                    log_request_once()
                    _LOGGER.info(
                        "DEBUG_PAYLOAD RESPONSE %s %s status=%s body=%s",
                        method,
                        target,
                        "unknown" if response_status is None else str(response_status),
                        _debug_payload_text(response_chunks),
                    )
                return
            await send(message)

        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except Exception:
            log_request_once()
            _LOGGER.exception("DEBUG_PAYLOAD RESPONSE %s %s raised before completion", method, target)
            raise


def _debug_payload_text(chunks: Sequence[bytes]) -> str:
    data = b"".join(chunks)
    if not data:
        return "<empty>"
    text = data.decode("utf-8", "replace")
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _request_target(request: Request) -> str:
    query = request.url.query
    return request.url.path if not query else f"{request.url.path}?{query}"


def _log_request_failure(
    request: Request,
    *,
    status_code: int,
    code: str | None,
    param: str | None,
    message: str,
) -> None:
    logger = _LOGGER.error if int(status_code) >= 500 else _LOGGER.warning
    logger(
        "REQUEST_FAILED: %s %s status=%d code=%s param=%s message=%s",
        request.method,
        _request_target(request),
        int(status_code),
        code,
        param,
        message,
    )


def _log_stream_failure(
    endpoint: str,
    *,
    status_code: int,
    code: str | None,
    param: str | None,
    message: str,
) -> None:
    logger = _LOGGER.error if int(status_code) >= 500 else _LOGGER.warning
    logger(
        "REQUEST_FAILED: %s status=%d code=%s param=%s message=%s",
        endpoint,
        int(status_code),
        code,
        param,
        message,
    )


def _log_request_info(
    *,
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    usage: Mapping[str, Any],
    timing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, Any] | None = None,
    kv_request_bytes: int | None = None,
    wall_ms: float | None = None,
) -> None:
    """Log one compact per-request summary when ``--info`` is enabled.

    The line carries the request's token counts, the backend prefill phase, the
    server-observed time to first token and stream window, the request's
    persistent KV allocation in the shared pool, and the pool state. Absent
    phases are omitted rather than reported as zero.
    """

    if not bool(getattr(config, "info", False)):
        return

    prompt_tokens = _info_number(usage.get("prompt_tokens"))
    completion_tokens = _info_number(usage.get("completion_tokens"))
    is_chat = isinstance(request, ChatCompletionRequest)
    endpoint = "/v1/chat/completions" if is_chat else "/v1/completions"
    fields = [
        f"endpoint={endpoint}",
        f"stream={'true' if bool(getattr(request, 'stream', False)) else 'false'}",
        f"model={config.model_id}",
        f"tokens_in={int(prompt_tokens or 0)}",
        f"tokens_out={int(completion_tokens or 0)}",
    ]
    resolved_timing = timing if isinstance(timing, Mapping) else {}
    prefill_ms = _info_number(resolved_timing.get("prefill_ms"))
    if prefill_ms is not None and prefill_ms > 0:
        fields.append(f"prefill_ms={prefill_ms:.1f}")
        if prompt_tokens:
            fields.append(f"prefill_tok_s={prompt_tokens / (prefill_ms / 1000.0):.1f}")
    ttft_ms = _info_number(resolved_timing.get("ttft_ms"))
    if ttft_ms is not None:
        fields.append(f"ttft_ms={ttft_ms:.1f}")
    # Two measurements share the units but not the basis. A streamed request is
    # timed by the server between the first and last token it delivered, which is
    # the window the client saw; that window collapses when the stream is delayed
    # (for example while another request waits on the engine), so its rate is
    # named for the window rather than presented as engine throughput. A blocking
    # request has no first-token timestamp, so its decode phase comes from the
    # engine's own accounting, where ``request_total_ms`` covers the whole
    # request. Engine telemetry inside a stream carries ``request_total_ms`` as a
    # prefill-time snapshot, which must never be read as a decode span.
    stream_decode_ms = _info_number(resolved_timing.get("decode_elapsed_ms"))
    if stream_decode_ms is not None:
        fields.append(f"stream_decode_ms={stream_decode_ms:.1f}")
        stream_tok_s = _info_number(resolved_timing.get("decode_tokens_per_second"))
        if stream_tok_s is None and completion_tokens:
            stream_tok_s = completion_tokens / max(stream_decode_ms, 1e-9) * 1_000.0
        if stream_tok_s is not None:
            fields.append(f"stream_tok_s={stream_tok_s:.2f}")
    elif not bool(getattr(request, "stream", False)):
        request_total_ms = _info_number(resolved_timing.get("request_total_ms"))
        if request_total_ms is not None and prefill_ms is not None:
            decode_ms = max(0.0, request_total_ms - prefill_ms)
            fields.append(f"decode_ms={decode_ms:.1f}")
            if completion_tokens and decode_ms > 0:
                fields.append(
                    f"decode_tok_s={completion_tokens / (decode_ms / 1000.0):.2f}"
                )
    if wall_ms is None:
        # Streamed requests are measured by the server's own timing tracker.
        wall_ms = _info_number(resolved_timing.get("elapsed_ms"))
    if wall_ms is not None:
        fields.append(f"wall_ms={wall_ms:.1f}")
    if kv_request_bytes:
        fields.append(f"kv_request_alloc_mib={float(kv_request_bytes) / 2**20:.1f}")
    if isinstance(kv_pool, Mapping) and kv_pool:
        pool_bytes = _info_number(kv_pool.get("current_bytes"))
        if pool_bytes is not None:
            fields.append(f"kv_pool_gib={pool_bytes / 2**30:.2f}")
        for key, label in (
            ("current_pages", "kv_pool_pages"),
            ("pinned_pages", "kv_pool_pinned_pages"),
            ("grow_events", "kv_pool_grows"),
        ):
            value = _info_number(kv_pool.get(key))
            if value is not None:
                fields.append(f"{label}={value:.0f}")
    _LOGGER.info("REQUEST_INFO: %s", " ".join(fields))


def _info_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _telemetry_kv_request_bytes(telemetry: Any) -> int | None:
    """Return one request's persistent KV bytes from generation telemetry."""

    if isinstance(telemetry, Mapping):
        diagnostics = telemetry.get("diagnostics")
    else:
        diagnostics = None if telemetry is None else getattr(telemetry, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    layout = diagnostics.get("kv_layout")
    if not isinstance(layout, Mapping):
        return None
    return int(_info_number(layout.get("persistent_total_bytes")) or 0) or None


def _stream_timing_enabled(include_hipengine: bool, config: ServerConfig) -> bool:
    """True when stream timing must be tracked for this request.

    Stream timing is tracked for the client's ``include_hipengine`` metadata and
    for the server's own ``--info`` summary, so ``--info`` reports the same
    time-to-first-token and decode rate that a metadata-requesting client sees.
    """

    return bool(include_hipengine) or bool(getattr(config, "info", False))


def _generation_output_timing(details: Sequence[Any]) -> Mapping[str, Any] | None:
    """Return the timing payload owned by one blocking generation output."""

    for detail in details:
        timing, _decode_state, timing_owner = _mtp_telemetry_parts(detail)
        if timing and timing_owner:
            return timing
    for detail in details:
        timing, _decode_state, _timing_owner = _mtp_telemetry_parts(detail)
        if timing:
            return timing
    return None


def _generation_output_kv_request_bytes(details: Sequence[Any]) -> int | None:
    """Return the persistent KV bytes of one blocking generation output."""

    for detail in details:
        value = _telemetry_kv_request_bytes(getattr(detail, "telemetry", None))
        if value:
            return value
    return None


def _stream_timing_summary(
    stream_started_at: StreamTimingSource,
    *,
    usage: Mapping[str, Any] | None = None,
    backend_timing: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Server-observed stream timing merged with backend phase timing."""

    timing: dict[str, float] = {}
    if isinstance(stream_started_at, StreamTimingTracker):
        # Final usage updates total accounting, but cannot invent a token-delivery
        # timestamp. The decode interval is fixed by token-bearing events.
        timing.update(
            stream_started_at.observe(event="usage", usage=usage)
        )
    elif isinstance(stream_started_at, (int, float)) and not isinstance(stream_started_at, bool):
        timing["elapsed_ms"] = round(
            max(0.0, (time.perf_counter() - float(stream_started_at)) * 1000.0), 3
        )
    if backend_timing:
        for raw_key, raw_value in backend_timing.items():
            key = str(raw_key).strip().removeprefix("backend_")
            value = _info_number(raw_value)
            if key and value is not None:
                timing.setdefault(key, value)
    return timing
