"""OpenAI-compatible FastAPI surface for hipEngine.

The server layer is optional and intentionally thin: it adapts OpenAI-style JSON
requests to the torch-free ``hipengine.LLM.generate()`` library API.  HTTP
requests are routed through the generation batcher; the remaining async lock is
limited to short model/session preparation mutations.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from hipengine import LLM, ResidentPreparationError
from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.server.admission import _context_fit_payload, _validate_model
from hipengine.server.capability_manifest import capabilities_payload
from hipengine.server.capability_report import (
    _model_capability_summary,
    _probe_decode_telemetry,
    _scheduler_fairness_capability,
)
from hipengine.server.chat_context import ChatContext
from hipengine.server.chat_endpoint import ChatEndpoint
from hipengine.server.chat_sessions import ChatSessionStore
from hipengine.server.completion_endpoint import CompletionEndpoint
from hipengine.server.config import (
    ServerConfig,
    _CONTINUATION_TTL_SECONDS,
    _LOGGER,
    _server_execution_profile,
    _server_model_identity,
)
from hipengine.server.continuation_handles import ContinuationHandles
from hipengine.server.diagnostics import _diagnostic_thinking_budget_payload
from hipengine.server.engine_probes import (
    _engine_speculative_mtp_serving_capability,
    _engine_supports_controlled_streaming,
    _kv_capability_provenance,
)
from hipengine.server.error_payloads import (
    _error_payload,
    _format_validation_error,
    _resident_prepare_http_error,
    _retry_headers,
    _speculation_refused_http_error,
    _validation_error_param,
)
from hipengine.server.errors import OpenAIHTTPError, SpeculationRefused
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.generation_service import GenerationService
from hipengine.server.metrics import (
    _ServerMetrics,
    _nested_mapping,
    _prefix_cache_metric_values,
    _render_prometheus_metrics,
)
from hipengine.server.metrics_collection import (
    _STATIC_METRIC_SNAPSHOT,
    _engine_service_health,
    _engine_service_payload,
    _live_graph_metric_values,
    _live_loop_snapshot,
    _live_pool_metric_values,
    _metrics_mode,
    _metrics_snapshot,
    _service_health_accepts_requests,
    _service_health_diagnostics,
)
from hipengine.server.model_catalog import CATALOG_MEDIA_TYPE, ModelCatalogPublisher
from hipengine.server.model_startup import ModelStartup
from hipengine.server.prompt_tokens import (
    _count_tokens_strict,
    _detokenize_ids,
    _request_max_tokens,
    _tokenize_text,
    _tokenizer_compatibility_metadata,
)
from hipengine.server.readiness import (
    ReadinessConfig,
    ReadinessQueue,
    ReadinessSnapshot,
    ReadinessStartup,
    build_health_payload,
    build_readiness_payload,
    readiness_http_status,
)
from hipengine.server.replay import _maybe_write_replay_artifact, _sha256_text
from hipengine.server.request_log import (
    _DebugPayloadMiddleware,
    _log_request_failure,
    _request_target,
)
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    DetokenizeRequest,
    EvalRequest,
    FitContextRequest,
    SongGenerationRequest,
    TokenDiagnosticRequest,
    TokenizeRequest,
)
from hipengine.server.session_routes import create_session_router
from hipengine.server.session_snapshot_routes import create_session_snapshot_router
from hipengine.server.session_snapshots import CHAT_SESSION_SNAPSHOT_SCHEMA, SessionSnapshotModel
from hipengine.server.songs import (
    _SongRequestCancellation,
    _song_generation_capability,
    _song_generator,
    _song_request_from_body,
)
from hipengine.server.speculation_routing import _MTPCircuitBreaker, _SPECULATIVE_MTP_DEFAULT_ROUTE
from hipengine.server.startup import (
    _ReadinessState,
    _kv_capacity_estimate_payload,
    _selected_device_payload,
)
from hipengine.util.wav import encode_wav_bytes


def create_app(
    config: ServerConfig,
    *,
    llm: Any | None = None,
    manage_ready_file: bool = True,
) -> FastAPI:
    """Create a FastAPI app for OpenAI-compatible local inference.

    ``llm`` is injectable for tests and must expose ``generate(prompts,
    sampling_params)``.  Startup eagerly warms the configured model by default;
    disabling ``ServerConfig.eager_load`` keeps construction lazy until the first
    generation request.

    ``manage_ready_file=False`` leaves the ready-file signal to the process
    entry point, which publishes it only after uvicorn has bound its listening
    socket; embedded and test apps keep the default lifespan-owned lifecycle.
    """

    app = FastAPI(title="hipEngine OpenAI-compatible API", version="0.2.1")
    metrics_mode = _metrics_mode(config.metrics)
    prefix_cache_mode = resolve_prefix_cache_mode(config.prefix_cache)
    app.state.hipengine_config = config
    app.state.hipengine_llm = llm
    app.state.hipengine_effective_max_context_tokens = config.max_context_tokens
    app.state.hipengine_prefix_cache_mode = prefix_cache_mode
    app.state.hipengine_server_metrics = _ServerMetrics()
    app.state.hipengine_startup_tasks = set()
    app.state.hipengine_startup_smoke_tokens = set()
    app.state.hipengine_shutdown_requested = False
    ready_file_path = (
        None
        if not manage_ready_file or not config.ready_file
        else Path(config.ready_file).expanduser()
    )
    app.state.hipengine_readiness = _ReadinessState(
        ready=not bool(config.eager_load),
        status="ready" if not bool(config.eager_load) else "starting",
        eager_load=bool(config.eager_load),
        model_loaded=llm is not None,
        warmup_complete=not bool(config.eager_load),
        last_startup_timings={
            "engine_create_s": None,
            "resident_prepare_s": None,
            "warmup_s": None,
            "scratch_probe_s": None,
            "chat_smoke_s": None,
            "mtp_smoke_s": None,
            "startup_total_s": None,
        },
    )
    if config.debug:
        app.add_middleware(_DebugPayloadMiddleware)
    session_store = ChatSessionStore(
        max_sessions=config.max_chat_sessions,
        continuation_ttl_seconds=_CONTINUATION_TTL_SECONDS,
        retry_after_seconds=config.queue_retry_after_seconds,
    )
    app.state.hipengine_continuations = session_store.continuations
    app.state.hipengine_continuation_ttl_seconds = session_store.continuation_ttl_seconds
    app.state.hipengine_chat_sessions = session_store.sessions
    app.state.hipengine_chat_session_pending = session_store.pending

    mtp_circuit_breaker = _MTPCircuitBreaker()
    app.state.hipengine_mtp_circuit_breaker = mtp_circuit_breaker

    context = ResidentContext(config, app.state)
    model_catalog = ModelCatalogPublisher(config, app.state, context)
    failures = FailureReporter(config, app.state)
    service = GenerationService(
        config,
        app.state,
        context=context,
        failures=failures,
        mtp_circuit_breaker=mtp_circuit_breaker,
        # Resolved per call, so an embedder or test can replace ``LLM`` here.
        llm_factory=lambda *args, **kwargs: LLM(*args, **kwargs),
    )
    app.state.hipengine_generation_batcher = service.batcher
    chat_context = ChatContext(config, context=context, sessions=session_store)
    startup = ModelStartup(
        config, app.state, context=context, service=service, ready_file_path=ready_file_path,
    )
    continuations = ContinuationHandles(
        config, app.state, sessions=session_store, failures=failures,
    )
    completion_endpoint = CompletionEndpoint(
        config, app.state, service=service, failures=failures, continuations=continuations,
    )
    chat_endpoint = ChatEndpoint(
        config,
        app.state,
        context=context,
        service=service,
        failures=failures,
        continuations=continuations,
        chat_context=chat_context,
        sessions=session_store,
    )

    if hasattr(app, "add_event_handler"):
        app.add_event_handler("startup", startup.start)
        app.add_event_handler("shutdown", startup.stop)
    else:  # FastAPI-lite compatibility in minimal test/runtime environments.
        app.router.on_startup.append(startup.start)
        app.router.on_shutdown.append(startup.stop)

    async def require_auth(request: Request) -> str:
        if not config.api_key:
            return "anonymous"
        expected = f"Bearer {config.api_key}"
        if request.headers.get("authorization") != expected:
            raise OpenAIHTTPError(
                401,
                "missing or invalid bearer token",
                error_type="authentication_error",
                code="invalid_api_key",
            )
        return f"bearer_sha256:{_sha256_text(config.api_key)}"

    # Attach the router's flat route objects rather than FastAPI's lazy included
    # router wrapper so existing endpoint introspection over ``app.routes``
    # keeps seeing concrete paths.
    app.router.routes.extend(
        create_session_router(
            store=session_store,
            auth_dependency=require_auth,
            error_translator=failures.session_error,
        ).routes
    )
    app.router.routes.extend(
        create_session_snapshot_router(
            store=session_store,
            auth_dependency=require_auth,
            error_translator=failures.session_error,
            model=SessionSnapshotModel(
                id=config.model_id,
                backend=config.backend,
                quant=config.quant,
            ),
            schema=CHAT_SESSION_SNAPSHOT_SCHEMA,
            snapshot_tokenizer_metadata=lambda: _tokenizer_compatibility_metadata(
                getattr(app.state, "hipengine_llm", None)
            ),
            current_tokenizer_metadata=continuations.tokenizer_metadata,
        ).routes
    )

    @app.exception_handler(ResidentPreparationError)
    async def resident_prepare_error_handler(
        request: Request, exc: ResidentPreparationError
    ) -> JSONResponse:
        return await openai_error_handler(request, _resident_prepare_http_error(exc))

    @app.exception_handler(SpeculationRefused)
    async def speculation_refused_handler(
        request: Request, exc: SpeculationRefused
    ) -> JSONResponse:
        return await openai_error_handler(request, _speculation_refused_http_error(exc))

    @app.exception_handler(OpenAIHTTPError)
    async def openai_error_handler(request: Request, exc: OpenAIHTTPError) -> JSONResponse:
        # A request refused before generation is not a generation request.
        outcome = failures.outcome(request)
        if outcome.is_answered:
            outcome.failed(exc)
        _log_request_failure(
            request,
            status_code=exc.status_code,
            code=exc.code,
            param=exc.param,
            message=exc.message,
        )
        headers = {
            **_retry_headers(
                exc.status_code, exc.code, retry_after_seconds=config.queue_retry_after_seconds
            ),
            **exc.headers,
        }
        if exc.status_code == 401:
            headers.setdefault("WWW-Authenticate", "Bearer")
        error_payload = _error_payload(
            message=exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
            status_code=exc.status_code,
            finish_details=exc.finish_details,
            extra=exc.extra,
        )
        await _maybe_write_replay_artifact(
            config,
            request,
            error_payload,
            engine=getattr(app.state, "hipengine_llm", None),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": error_payload},
            headers=headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        message = _format_validation_error(exc)
        param = _validation_error_param(exc)
        _log_request_failure(
            request,
            status_code=422,
            code="validation_error",
            param=param,
            message=message,
        )
        error_payload = _error_payload(
            message=message,
            error_type="invalid_request_error",
            param=param,
            code="validation_error",
            status_code=422,
        )
        await _maybe_write_replay_artifact(
            config,
            request,
            error_payload,
            engine=getattr(app.state, "hipengine_llm", None),
        )
        return JSONResponse(
            status_code=422,
            content={"error": error_payload},
            headers=_retry_headers(
                422, "validation_error", retry_after_seconds=config.queue_retry_after_seconds
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        """Answer an escaped fault with the OpenAI error shape, never a bare 500.

        Starlette routes a handler registered for ``Exception`` through
        ``ServerErrorMiddleware``, which sends this response and then re-raises,
        so the traceback still reaches the server log. Before this handler
        existed, a fault that escaped an endpoint (for example the
        engine-closed ``RuntimeError`` a request hits while the resident
        service is unhealthy) was answered with Starlette's plain-text
        ``Internal Server Error``: no ``error.code``, no message, and nothing a
        client could distinguish from a truncation.

        A resident service that cannot answer is reported as unavailable rather
        than as an internal fault: it is closed or unhealthy
        (``EngineServiceClosed``, needs a restart), or its driver thread let a
        command's liveness budget expire (``EngineCommandTimeout``, may
        recover). Neither is the request's fault, so neither is an
        ``internal_error``.

        A request refused by the admission budget (``MemoryAdmissionRefused``)
        is a capacity answer, not a fault: the refusal is raised before anything
        is allocated, the engine stays healthy, and the same request may fit once
        the priced consumers shrink. It carries its own error code so a client
        can tell "too large right now" from "the engine cannot answer".
        """

        error = failures.http_error(exc)
        if error is None:
            error = OpenAIHTTPError(
                500,
                f"unhandled server error: {type(exc).__name__}: {exc}",
                error_type="server_error",
                code="internal_error",
            )
        status_code, code, message = error.status_code, error.code, error.message
        _LOGGER.exception(
            "UNHANDLED_ERROR: %s %s status=%d code=%s exception=%s",
            request.method,
            _request_target(request),
            status_code,
            code,
            type(exc).__name__,
        )
        _log_request_failure(
            request,
            status_code=status_code,
            code=code,
            param=None,
            message=message,
        )
        if getattr(app.state, "hipengine_server_metrics", None) is not None:
            failures.outcome(request).failed(error)
        error_payload = _error_payload(
            message=message,
            error_type=error.error_type,
            code=code,
            param=error.param,
            status_code=status_code,
            finish_details=error.finish_details,
            extra={
                "hipengine": {
                    **error.extra.get("hipengine", {}), "exception_type": type(exc).__name__,
                }
            },
        )
        await _maybe_write_replay_artifact(
            config,
            request,
            error_payload,
            engine=getattr(app.state, "hipengine_llm", None),
        )
        return JSONResponse(
            status_code=status_code,
            content={"error": error_payload},
            headers={
                **_retry_headers(
                    status_code, code, retry_after_seconds=config.queue_retry_after_seconds
                ),
                **error.headers,
            },
        )

    async def readiness_payload() -> dict[str, Any]:
        engine = getattr(app.state, "hipengine_llm", None)
        model_identity = dict(_server_model_identity(config, engine))
        readiness: _ReadinessState = app.state.hipengine_readiness
        effective_context = getattr(app.state, "hipengine_effective_max_context_tokens", None)
        service_health = _engine_service_health(engine)
        service_ready = _service_health_accepts_requests(service_health)
        deferred_smoke_pending = any(
            isinstance(check, Mapping) and check.get("status") == "pending"
            for check in readiness.last_startup_checks.values()
        )
        if service_ready and not deferred_smoke_pending:
            # Probing the live loop touches engine state, so keep it off the
            # event loop like the rest of the readiness work. While deferred
            # startup smoke owns the driver, answer from the static defaults
            # instead of queueing the probe behind it: readiness must stay a
            # cheap observation even when the engine is busy.
            live_snapshot = await asyncio.to_thread(_live_loop_snapshot, engine) or {}
            graph = deepcopy(_live_graph_metric_values(engine, live_snapshot=live_snapshot))
            pool = deepcopy(_live_pool_metric_values(engine, live_snapshot=live_snapshot))
        else:
            # A failed or closed service can block or raise on its live loop, so
            # report static metric defaults instead of probing it.
            live_snapshot = None
            graph = deepcopy(_live_graph_metric_values(None, live_snapshot=_STATIC_METRIC_SNAPSHOT))
            pool = deepcopy(_live_pool_metric_values(None, live_snapshot=_STATIC_METRIC_SNAPSHOT))
        prefix_cache = deepcopy(_prefix_cache_metric_values(live_snapshot))
        service_health = _engine_service_health(engine)
        service_ready = _service_health_accepts_requests(service_health)
        service_health = deepcopy(service_health)
        service_diagnostics = (
            tuple(_service_health_diagnostics(service_health))
            if service_health is not None
            else ()
        )
        engine_service = _engine_service_payload(engine)
        engine_service_view = None if engine_service is None else deepcopy(engine_service)
        # Startup fields are read after the live await, matching the previous
        # payload's view of concurrent startup mutations. Copy the consumed
        # mappings so the owner never holds live app state.
        startup_error = deepcopy(readiness.startup_error)
        last_startup_timings = deepcopy(readiness.last_startup_timings)
        last_startup_memory = deepcopy(readiness.last_startup_memory)
        last_startup_checks = deepcopy(readiness.last_startup_checks)
        snapshot = ReadinessSnapshot(
            model_identity=model_identity,
            startup=ReadinessStartup(
                ready=bool(readiness.ready),
                status=readiness.status,
                eager_load=bool(readiness.eager_load),
                model_loaded=bool(readiness.model_loaded),
                warmup_complete=bool(readiness.warmup_complete),
                startup_error=startup_error,
                last_startup_timings=last_startup_timings,
                last_startup_memory=last_startup_memory,
                last_startup_checks=last_startup_checks,
            ),
            configured_max_context_tokens=context.configured_max_tokens(),
            effective_max_context_tokens=effective_context,
            loaded_model_count=0 if engine is None else 1,
            kv_capability=deepcopy(_kv_capability_provenance(engine)),
            service_health=service_health,
            service_ready=service_ready,
            service_diagnostics=service_diagnostics,
            engine_service=engine_service_view,
            graph=graph,
            pool=pool,
            prefix_cache=prefix_cache,
            kv_capacity_estimate=deepcopy(_kv_capacity_estimate_payload(engine)),
            selected_device=deepcopy(_selected_device_payload(config, engine)),
            dms_policy=deepcopy(
                _nested_mapping(
                    _nested_mapping(live_snapshot, "runner"), "model_runner"
                ).get("dms")
            ),
            dms_retention=deepcopy(dict(
                _nested_mapping(_nested_mapping(live_snapshot, "runner"), "retention")
            )),
            scheduler_fairness=deepcopy(
                _scheduler_fairness_capability(
                    continuous_decode=_engine_supports_controlled_streaming(engine)
                )
            ),
            queue=ReadinessQueue(
                depth=service.batcher.queue_depth(),
                max_depth=service.batcher.max_queue_size(),
                worker_active=service.batcher.active(),
                active_requests=service.batcher.active_requests(),
                max_active_requests=service.batcher.max_active_requests(),
            ),
            sessions=deepcopy(session_store.summary()),
            config=ReadinessConfig(
                chat_default_max_tokens=config.chat_default_max_tokens,
                kv_storage=config.kv_storage,
                kv_scale_dtype=config.kv_scale_dtype,
                kv_scale_granularity=config.kv_scale_granularity,
                dms_requested_metadata_path=(
                    config.dms.metadata_path if config.dms is not None else config.dms_metadata_path
                ),
                generation_batch_window_ms=float(config.generation_batch_window_ms),
            ),
        )
        return build_readiness_payload(snapshot)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return build_health_payload(config.model_id)

    @app.get("/ready")
    async def ready() -> JSONResponse:
        payload = await readiness_payload()
        return JSONResponse(status_code=readiness_http_status(payload), content=payload)

    @app.get("/v1/hipengine/decode")
    async def decode_telemetry(_auth: None = Depends(require_auth)) -> dict[str, Any]:
        """Report the live decode path and its physical batch state, read-only.

        Qualification harnesses use this to separate physical batch rows from
        the number of logical HTTP requests in flight. Engines without a
        decode-telemetry hook report ``available: false`` rather than a
        fabricated path.
        """

        engine = getattr(app.state, "hipengine_llm", None)
        probe = _probe_decode_telemetry(engine)
        if not probe["available"]:
            return {
                "object": "hipengine.decode_telemetry",
                "available": False,
                "reason": probe["reason"],
            }
        return {
            "object": "hipengine.decode_telemetry",
            "available": True,
            "decode": probe["decode"],
        }

    if metrics_mode == "prometheus":

        @app.get("/metrics", response_class=PlainTextResponse)
        async def prometheus_metrics() -> PlainTextResponse:
            engine = getattr(app.state, "hipengine_llm", None)
            live_snapshot = await asyncio.to_thread(_live_loop_snapshot, engine) or {}
            snapshot = _metrics_snapshot(
                engine=engine,
                live_snapshot=live_snapshot,
                generation_batcher=getattr(app.state, "hipengine_generation_batcher", None),
                chat_sessions_active=session_store.active_count,
                chat_sessions_pending=session_store.pending_count,
                max_chat_sessions=session_store.max_sessions,
                config=config,
            )
            return PlainTextResponse(
                _render_prometheus_metrics(
                    app.state.hipengine_server_metrics,
                    snapshot=snapshot,
                ),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )

    @app.get("/v1/jouzu/model-catalog")
    async def jouzu_model_catalog(
        raw_request: Request, _auth: None = Depends(require_auth)
    ) -> Response:
        """Publish the loaded model using Jouzu's catalog contract."""

        # The socket's own address, not the client-supplied Host header.
        server = raw_request.scope.get("server")
        try:
            payload = model_catalog.payload(port=None if server is None else server[1])
        except ResidentPreparationError as exc:
            raise _resident_prepare_http_error(exc) from exc
        except OpenAIHTTPError:
            raise
        except Exception as exc:
            raise OpenAIHTTPError(
                503,
                f"model catalog unavailable: {exc}",
                error_type="server_error",
                code="capabilities_unavailable",
            ) from exc
        return Response(
            content=json.dumps(payload, separators=(",", ":")),
            media_type=CATALOG_MEDIA_TYPE,
        )

    @app.get("/v1/models")
    async def list_models(_auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = getattr(app.state, "hipengine_llm", None)
        model_identity = _server_model_identity(config, engine)
        readiness: _ReadinessState = app.state.hipengine_readiness
        configured_context = context.configured_max_tokens()
        effective_context = getattr(app.state, "hipengine_effective_max_context_tokens", None)
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model_id,
                    "object": "model",
                    "created": config.created,
                    "owned_by": "hipengine",
                    "hipengine": {
                        "path": config.model,
                        "backend": model_identity["backend"],
                        "quant": model_identity["quant"],
                        "execution_profile": _server_execution_profile(config, engine),
                        "loaded": bool(readiness.model_loaded),
                        "resident_context": True,
                        "context": {
                            "configured_max_context_tokens": configured_context,
                            "effective_max_context_tokens": (
                                None if effective_context is None else int(effective_context)
                            ),
                            "chat_default_max_tokens": config.chat_default_max_tokens,
                        },
                        "kv_capacity": {
                            "storage": config.kv_storage,
                            "scale_dtype": config.kv_scale_dtype,
                            "scale_granularity": config.kv_scale_granularity,
                            "estimate": _kv_capacity_estimate_payload(engine),
                            "capability": _kv_capability_provenance(engine),
                        },
                        "capabilities": _model_capability_summary(config, engine=engine),
                        "song_generation": _song_generation_capability(config, engine=engine),
                        "capabilities_url": "/v1/hipengine/capabilities",
                        "routing": {
                            "loaded_model_count": 0 if engine is None else 1,
                            "multiple_models": False,
                        },
                    },
                }
            ],
        }

    @app.get("/v1/hipengine/capabilities")
    async def capabilities(_auth: None = Depends(require_auth)) -> dict[str, Any]:
        # Introspection must answer even when the resident session could not be
        # prepared: a refusal has to name the refused setting, not surface as an
        # unhandled 500 that hides the remedy from the operator.
        try:
            return capabilities_payload(config, app.state, context)
        except ResidentPreparationError as exc:
            raise _resident_prepare_http_error(exc) from exc
        except OpenAIHTTPError:
            raise
        except Exception as exc:
            raise OpenAIHTTPError(
                503,
                f"capabilities unavailable: {exc}",
                error_type="server_error",
                code="capabilities_unavailable",
            ) from exc

    @app.post("/v1/hipengine/speculative_mtp/rollback")
    async def rollback_speculative_mtp(
        _auth: None = Depends(require_auth),
    ) -> dict[str, Any]:
        """Route every new MTP request to AR until the server restarts."""

        mtp_circuit_breaker.disable_new_mtp(reason="mtp_operator_rollback")
        engine = getattr(app.state, "hipengine_llm", None)
        if engine is not None:
            mtp_circuit_breaker.attach(engine)
        return {
            "object": "hipengine.speculative_mtp.rollback",
            "new_requests_route": _SPECULATIVE_MTP_DEFAULT_ROUTE,
            "in_flight_policy": "retire_owned_cycle_then_cancel_or_complete",
            "serving_plan": _engine_speculative_mtp_serving_capability(engine),
            "circuit_breaker": mtp_circuit_breaker.snapshot(),
        }

    @app.post("/v1/hipengine/tokenize")
    async def tokenize(request: TokenizeRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = service.engine()
        tokenize_started = time.perf_counter()
        token_ids = await run_in_threadpool(_tokenize_text, engine, request.text)
        tokenize_ms = max(0.0, (time.perf_counter() - tokenize_started) * 1_000.0)
        return {
            "object": "hipengine.tokens",
            "text": request.text,
            "token_ids": list(token_ids),
            "token_count": len(token_ids),
            "timing": {"tokenize_ms": round(tokenize_ms, 3)},
        }

    @app.post("/v1/hipengine/eval")
    async def teacher_forced_eval(
        request: EvalRequest,
        _auth: None = Depends(require_auth),
    ) -> dict[str, Any]:
        """Teacher-forced NLL/top-1 eval through the live serving engine.

        Gold tokens are forced through ``LLM.generate_detailed()`` with
        ``logprobs=True``; the request competes with live traffic for the
        engine, so callers should run it on an idle server or accept the
        scheduling delay.
        """

        from hipengine.benchmark.teacher_forced_eval import evaluate_teacher_forced

        engine = service.engine()
        try:
            payload = await run_in_threadpool(
                evaluate_teacher_forced,
                engine,
                [item.model_dump() for item in request.items],
                top_logprobs=int(request.top_logprobs),
            )
        except ValueError as exc:
            raise OpenAIHTTPError(
                400,
                str(exc),
                code="invalid_eval_request",
                param="items",
            ) from exc
        return {
            "object": "hipengine.eval",
            "model": config.model_id,
            **payload,
        }

    @app.post("/v1/hipengine/detokenize")
    async def detokenize(request: DetokenizeRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = service.engine()
        token_ids = tuple(int(token) for token in request.token_ids)
        text = await run_in_threadpool(_detokenize_ids, engine, token_ids, request.skip_special)
        return {
            "object": "hipengine.text",
            "text": text,
            "token_ids": list(token_ids),
        }

    @app.post("/v1/hipengine/count_tokens")
    async def count_tokens(request: TokenDiagnosticRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = service.engine()
        max_context = context.effective_max_tokens(engine)
        rendered = await chat_context.render_diagnostic(request, engine)
        text = str(rendered["text"])
        input_type = str(rendered["input_type"])
        tokenize_started = time.perf_counter()
        token_count = await run_in_threadpool(_count_tokens_strict, engine, rendered["prompt"])
        tokenize_ms = max(0.0, (time.perf_counter() - tokenize_started) * 1_000.0)
        response = {
            "object": "hipengine.count_tokens",
            "input_type": input_type,
            "text": text,
            "token_count": token_count,
            "timing": {"tokenize_ms": round(tokenize_ms, 3)},
        }
        if rendered["session"] is not None:
            response["session"] = rendered["session"]
        thinking_budget = await run_in_threadpool(
            _diagnostic_thinking_budget_payload,
            config,
            request,
            engine=engine,
            max_context_tokens=max_context,
            chat_request=rendered["chat_request"],
        )
        if thinking_budget is not None:
            response["thinking_budget"] = thinking_budget
        return response

    @app.post("/v1/hipengine/fit_context")
    async def fit_context(request: FitContextRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = service.engine()
        max_context = context.effective_max_tokens(engine)
        rendered = await chat_context.render_diagnostic(request, engine, apply_context_policy=True)
        text = str(rendered["text"])
        input_type = str(rendered["input_type"])
        prompt_tokens = await run_in_threadpool(_count_tokens_strict, engine, rendered["prompt"])
        if request.max_tokens is not None:
            effective_max_tokens = max(0, int(request.max_tokens))
        elif input_type == "chat":
            effective_max_tokens = _request_max_tokens(
                rendered["chat_request"],
                (rendered["prompt"],),
                engine,
                max_context,
                chat_default_max_tokens=config.chat_default_max_tokens,
            )
        else:
            effective_max_tokens = 16
        fit_payload = _context_fit_payload(
            prompt_tokens=int(prompt_tokens),
            max_context_tokens=max_context,
            max_tokens=int(effective_max_tokens),
        )
        fit_context_extra = rendered.get("fit_context_extra")
        if fit_context_extra is not None:
            fit_payload.update(dict(fit_context_extra))
        response = {
            "object": "hipengine.fit_context",
            "input_type": input_type,
            "text": text,
            "requested_max_tokens": request.max_tokens,
            **fit_payload,
            "chat_default_max_tokens": config.chat_default_max_tokens if input_type == "chat" else None,
            "chat_default_mode": "auto" if config.chat_default_max_tokens is None else "bounded",
        }
        if rendered["session"] is not None:
            response["session"] = rendered["session"]
        thinking_budget = await run_in_threadpool(
            _diagnostic_thinking_budget_payload,
            config,
            request,
            engine=engine,
            max_context_tokens=max_context,
            chat_request=rendered["chat_request"],
        )
        if thinking_budget is not None:
            response["thinking_budget"] = thinking_budget
        return response

    @app.post("/v1/audio/songs", response_model=None)
    async def generate_song(
        request: SongGenerationRequest,
        raw_request: Request,
        _auth: None = Depends(require_auth),
    ) -> Any:
        """Generate one song from lyrics and a style prompt.

        Returns ``audio/wav`` by default and a JSON provenance document when
        ``response_format`` is ``json``. One request runs at a time on the
        resident pipeline; a second concurrent request is refused with 429.
        """

        engine = service.engine()
        _validate_model(config, request.model, engine=engine)
        response_format = str(request.response_format).strip().lower()
        if response_format not in ("wav", "json"):
            raise OpenAIHTTPError(
                400,
                f"response_format must be 'wav' or 'json', not {request.response_format!r}",
                code="unsupported_parameter",
                param="response_format",
            )
        generator = _song_generator(engine)
        song_request = _song_request_from_body(request, generator)

        cancellation = _SongRequestCancellation(raw_request)
        await cancellation.start()
        song_started = time.perf_counter()
        try:
            song = await run_in_threadpool(
                generator.generate_song,
                song_request,
                steps=request.steps,
                cancelled=cancellation.cancelled,
            )
        except InterruptedError as exc:
            raise OpenAIHTTPError(
                499,
                "the song request was cancelled before it finished",
                code="cancelled",
            ) from exc
        except RuntimeError as exc:
            from hipengine.runtime.yue2_session import Yue2SessionBusy

            if not isinstance(exc, Yue2SessionBusy):
                raise
            raise OpenAIHTTPError(
                429,
                "the song pipeline is already running a request",
                code="engine_busy",
                headers={"Retry-After": str(config.queue_retry_after_seconds)},
            ) from exc
        finally:
            await cancellation.stop()
        song_seconds = time.perf_counter() - song_started

        audio = song.audio
        samples = int(audio.shape[-1])
        channels = int(audio.shape[0])
        try:
            wav_bytes = await run_in_threadpool(
                encode_wav_bytes, audio, int(song.sample_rate)
            )
        except ValueError as exc:
            raise OpenAIHTTPError(
                500,
                f"the generated audio could not be encoded: {exc}",
                error_type="server_error",
                code="internal_error",
            ) from exc
        _LOGGER.info(
            "SONG: request_id=%s frames=%d samples=%d duration=%.2fs seconds=%.1f "
            "truncated=%s",
            song.request_id[:16],
            int(song.frames),
            samples,
            float(song.duration_seconds),
            song_seconds,
            song.truncation,
        )
        if response_format == "json":
            return JSONResponse(
                {
                    "object": "hipengine.song",
                    "model": config.model_id,
                    "request_id": song.request_id,
                    "sample_rate": int(song.sample_rate),
                    "channels": channels,
                    "frames": int(song.frames),
                    "samples": samples,
                    "duration_seconds": float(song.duration_seconds),
                    "truncation": dict(song.truncation),
                    "abc": song.semantic.plan.abc,
                    "abc_ids": [int(token) for token in song.semantic.plan.abc_ids],
                    "semantic_tokens": len(song.semantic.tokens),
                    "latent_identity": song.latent_identity,
                    "audio_identity": song.audio_identity,
                    "request": song.semantic.plan.request.to_dict(),
                    "config": dict(song.config),
                    "weights": dict(song.weights),
                    "timing": dict(song.timing),
                    "seconds": round(song_seconds, 6),
                    "audio_wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
                }
            )
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'attachment; filename="{song_request.id}.wav"',
                "X-Hipengine-Request-Id": song.request_id,
                "X-Hipengine-Frames": str(int(song.frames)),
                "X-Hipengine-Duration-Seconds": f"{float(song.duration_seconds):.3f}",
                "X-Hipengine-Latent-Identity": song.latent_identity,
                "X-Hipengine-Audio-Identity": song.audio_identity,
                "X-Hipengine-Generation-Seconds": f"{song_seconds:.3f}",
            },
        )

    @app.post("/v1/completions", response_model=None)
    async def completions(
        request: CompletionRequest,
        raw_request: Request,
        auth_principal: str = Depends(require_auth),
    ) -> dict[str, Any] | StreamingResponse:
        return await completion_endpoint.respond(request, raw_request, auth_principal)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
        raw_request: Request,
        auth_principal: str = Depends(require_auth),
    ) -> dict[str, Any] | StreamingResponse:
        return await chat_endpoint.respond(request, raw_request, auth_principal)

    return app
