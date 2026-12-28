"""The router's public HTTP endpoint: choose the model, pass the request on."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import parse_qs

from hipengine.router.forward import Exchange, WorkerGone
from hipengine.router.pool import Model, ModelPool, PoolRefused, Refusal, State
from hipengine.router.spec import ModelSpec
from hipengine.server.config import _LOGGER
from hipengine.server.error_payloads import _error_payload, _retry_headers
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.model_catalog import (
    CATALOG_MEDIA_TYPE,
    CatalogRevisions,
    build_model_catalog,
    catalog_id,
)
from hipengine.server.readiness import build_health_payload

Receive = Callable[[], Awaitable[Mapping[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
_RETRY_AFTER_SECONDS = 5

_REFUSALS: dict[Refusal, tuple[int, str]] = {
    Refusal.NOT_FOUND: (404, "model_not_found"),
    Refusal.CONFLICT: (409, "invalid_request"),
    Refusal.BUSY: (429, "engine_busy"),
    Refusal.NOT_LOADED: (503, "model_not_loaded"),
    Refusal.LOAD_FAILED: (503, "model_load_failed"),
}


class _ClientGone(Exception):
    """The client disconnected, so there is nobody to answer."""


def _refused(exc: PoolRefused) -> OpenAIHTTPError:
    status, code = _REFUSALS[exc.refusal]
    return OpenAIHTTPError(
        status, str(exc), code=code, param="model",
        error_type="invalid_request_error" if status < 429 else "server_error",
    )


def _error_body(exc: OpenAIHTTPError) -> dict[str, Any]:
    return {
        "error": _error_payload(
            message=exc.message, error_type=exc.error_type, code=exc.code, param=exc.param,
            status_code=exc.status_code,
        )
    }


async def _respond(
    send: Send,
    payload: Any,
    *,
    status: int = 200,
    media_type: str = "application/json",
    headers: Mapping[str, str] | None = None,
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    fields = {
        "content-type": media_type, "content-length": str(len(body)), **(headers or {}),
    }
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [(name.lower().encode(), value.encode()) for name, value in fields.items()],
    })
    await send({"type": "http.response.body", "body": body})


class RouterApp:
    """ASGI application over a :class:`ModelPool`."""

    def __init__(
        self,
        pool: ModelPool,
        *,
        port: int,
        api_key: str | None = None,
        specs: list[ModelSpec] | None = None,
        on_shutdown: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.pool = pool
        self._authorization = None if not api_key else f"Bearer {api_key}".encode()
        self._catalog_id = catalog_id(port)
        self._revisions = CatalogRevisions()
        self._specs = specs or []
        self._on_shutdown = on_shutdown

    async def __call__(self, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif scope["type"] == "http":
            await self._http(scope, receive, send)
        else:  # The engine has no websocket endpoint.
            await send({"type": "websocket.close"})

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        await receive()
        try:
            await self.pool.start(self._specs)
        except PoolRefused as exc:
            await self.pool.close()
            await send({"type": "lifespan.startup.failed", "message": f"hipengine serve: {exc}"})
            return
        if self.pool.closing:
            # Interrupted while loading: the server stops without a shutdown event.
            await self.pool.close()
        await send({"type": "lifespan.startup.complete"})
        await receive()
        await self.pool.close()
        if self._on_shutdown is not None:
            await self._on_shutdown()
        await send({"type": "lifespan.shutdown.complete"})

    async def _http(self, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        try:
            await self._route(scope, receive, send)
        except _ClientGone:
            return
        except (PoolRefused, OpenAIHTTPError) as raised:
            exc = _refused(raised) if isinstance(raised, PoolRefused) else raised
            _LOGGER.warning(
                "REQUEST_REFUSED: %s %s status=%d code=%s message=%s",
                scope["method"], scope["path"], exc.status_code, exc.code, exc.message,
            )
            headers = _retry_headers(
                exc.status_code, exc.code, retry_after_seconds=_RETRY_AFTER_SECONDS
            )
            await _respond(
                send, _error_body(exc), status=exc.status_code, headers={**headers, **exc.headers}
            )

    async def _route(self, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        path, method = scope["path"], scope["method"]
        if path.startswith("/v1/"):
            self._check_key(scope)
        if method == "GET":
            named = self._named_in_query(scope)
            if path == "/health":
                return await _respond(send, self._health())
            if path == "/v1/models":
                return await _respond(send, self._listing())
            if path == "/v1/jouzu/model-catalog":
                return await _respond(send, self._catalog(), media_type=CATALOG_MEDIA_TYPE)
            if path == "/ready" and not self._answers_itself(named):
                payload = self._readiness()
                return await _respond(send, payload, status=200 if payload["ready"] else 503)
            if path == "/v1/hipengine/capabilities" and not self._answers_itself(named):
                model = self._choose(named)
                if model.capabilities is not None:
                    return await _respond(send, model.capabilities)
        await self._pass_on(scope, receive, send)

    def _check_key(self, scope: dict[str, Any]) -> None:
        if self._authorization is None:
            return
        if dict(scope["headers"]).get(b"authorization") != self._authorization:
            raise OpenAIHTTPError(
                401, "missing or invalid bearer token", error_type="authentication_error",
                code="invalid_api_key", headers={"WWW-Authenticate": "Bearer"},
            )

    # -- answers about all models ----------------------------------------------

    def _answers_itself(self, named: str | None) -> bool:
        """Whether one loaded model is meant, whose worker can answer for itself."""

        models = self.pool.models
        if named is None and len(models) != 1:
            return False
        return self._choose(named).state is State.READY

    def _health(self) -> dict[str, Any]:
        names = list(self.pool.models)
        payload = build_health_payload(names[0] if len(names) == 1 else "")
        return {**payload, "model": names[0] if len(names) == 1 else None, "models": names}

    def _readiness(self) -> dict[str, Any]:
        """Ready means no listed model has failed; unloaded ones load on request.

        Needs no API key, so it does not say why a model failed.
        """

        models = self.pool.describe()
        ready = not self.pool.closing and not any(model["error"] for model in models)
        return {
            "object": "hipengine.router_readiness",
            "status": "ready" if ready else "degraded",
            "ready": ready,
            "models": [
                {key: model[key] for key in ("name", "state", "gpu", "active_requests")}
                for model in models
            ],
        }

    def _listing(self) -> dict[str, Any]:
        models = self.pool.models.values()
        loaded = sum(model.state is State.READY for model in models)
        data = []
        for model in models:
            entry = model.entry or {
                "id": model.spec.name, "object": "model", "created": 0, "owned_by": "hipengine",
            }
            data.append({
                **entry,
                "hipengine": {
                    **entry.get("hipengine", {}),
                    "loaded": model.state is State.READY,
                    "state": model.state.value,
                    "routing": {
                        "loaded_model_count": loaded, "multiple_models": len(self.pool.models) > 1,
                    },
                },
            })
        return {"object": "list", "data": data}

    def _catalog(self) -> dict[str, Any]:
        # An unloaded model stays offered: a request loads it.
        models = {
            name: None if model.state is State.FAILED else model.capabilities
            for name, model in self.pool.models.items()
        }
        return self._revisions.stamp(build_model_catalog(models, catalog_id=self._catalog_id))

    # -- requests for one model -------------------------------------------------

    @staticmethod
    def _named_in_query(scope: dict[str, Any]) -> str | None:
        values = parse_qs(scope["query_string"].decode("latin-1")).get("model")
        return values[0] if values else None

    def _choose(self, name: str | None) -> Model:
        if name is not None:
            return self.pool.get(name)
        if len(self.pool.models) == 1:
            return next(iter(self.pool.models.values()))
        if not self.pool.models:
            raise OpenAIHTTPError(
                503, "no model is listed; add one with `hipengine add`", error_type="server_error",
                code="model_not_loaded", param="model",
            )
        raise OpenAIHTTPError(
            400, f"name a model; this router serves {', '.join(self.pool.models)}",
            code="invalid_request", param="model",
        )

    async def _pass_on(self, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        body = await _read_body(receive)
        name = self._named_in_query(scope)
        if body:
            try:
                document = json.loads(body)
            except ValueError:
                document = None  # The worker explains what is wrong with it.
            if isinstance(document, dict) and isinstance(document.get("model"), str):
                name = document["model"]
        model = self._choose(name)
        gone = asyncio.ensure_future(_disconnected(receive))
        try:
            exchange = await self._acquire(model, gone, autoload=scope["method"] == "POST")
            gone.add_done_callback(lambda _task: exchange.abort())
            try:
                await self._relay(scope, body, model, exchange, send)
            except WorkerGone as exc:
                if gone.done():
                    raise _ClientGone from exc
                await self._worker_gone(model, exchange, send)
            finally:
                self.pool.release(model, exchange)
        finally:
            gone.cancel()

    async def _acquire(
        self, model: Model, gone: asyncio.Future[None], *, autoload: bool
    ) -> Exchange:
        """Wait for the model, but not for a client that has left."""

        lease = asyncio.ensure_future(self.pool.acquire(model.spec.name, autoload=autoload))
        try:
            await asyncio.wait((lease, gone), return_when=asyncio.FIRST_COMPLETED)
        finally:
            lease.cancel()  # Without effect once it has the model.
        if lease.done():
            return lease.result()[1]
        raise _ClientGone

    @staticmethod
    async def _relay(
        scope: dict[str, Any], body: bytes, model: Model, exchange: Exchange, send: Send
    ) -> None:
        assert model.worker is not None
        query = scope["query_string"]
        target = scope.get("raw_path") or scope["path"].encode("utf-8")
        headers = [item for item in scope["headers"] if item[0] != b"x-forwarded-for"]
        if scope.get("client"):
            headers.append((b"x-forwarded-for", scope["client"][0].encode()))
        await exchange.run(
            model.worker.socket_path,
            method=scope["method"],
            target=target + b"?" + query if query else target,
            headers=headers,
            body=body,
            send=send,
        )

    @staticmethod
    async def _worker_gone(model: Model, exchange: Exchange, send: Send) -> None:
        """Tell the client its response will not be finished."""

        reason = "was unloaded" if exchange.aborted else "stopped unexpectedly"
        exc = OpenAIHTTPError(
            502, f"model {model.spec.name!r} {reason} before it finished the request",
            error_type="server_error", code="routing_failed",
        )
        _LOGGER.error("REQUEST_FAILED: %s", exc.message)
        if not exchange.started:
            raise exc
        if not exchange.event_stream:
            # Ending normally would pass off a cut response as a whole one, so
            # let the server drop the connection.
            raise RuntimeError(exc.message)
        event = b"\n\ndata: " + json.dumps(_error_body(exc)).encode("utf-8") + b"\n\n"
        await send({"type": "http.response.body", "body": event})


async def _read_body(receive: Receive) -> bytes:
    chunks = []
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise _ClientGone
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            return b"".join(chunks)


async def _disconnected(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
