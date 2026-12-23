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
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from hipengine import LLM, ResidentPreparationError, SamplingParams
from hipengine.generation import (
    FinishDetails,
    GenerationStreamChunk,
    PromptInput,
    TokenLogprob,
)
from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.server.admission import (
    _chat_live_many_streaming_allowed,
    _context_fit_payload,
    _engine_supports_stream_logprobs,
    _validate_context_budget,
    _validate_generation_request,
    _validate_model,
)
from hipengine.server.capability_report import (
    _model_capability_summary,
    _probe_decode_telemetry,
    _scheduler_fairness_capability,
)
from hipengine.server.capability_manifest import capabilities_payload
from hipengine.server.chat_context import ChatContext
from hipengine.server.chat_output import (
    _ParsedChatOutput,
    _ParsedToolCall,
    _ReasoningSplitter,
    _split_reasoning,
    _xml_parameter_is_string_typed,
)
from hipengine.server.chat_prompt import (
    _reasoning_initially_open_for_prompt,
    _render_chat_prompt_for_request,
)
from hipengine.server.chat_sessions import ChatSessionStore, SessionStateError
from hipengine.server.config import (
    ServerConfig,
    _CONTINUATION_TTL_SECONDS,
    _LOGGER,
    _model_chat_protocol_target,
    _served_generation_surfaces,
    _server_execution_profile,
    _server_model_identity,
)
from hipengine.server.continuations import (
    _apply_continuation_defaults,
    _attach_continuation_metadata,
    _backend_continuation_eligible,
    _continuation_can_create,
    _effective_session_cache_action,
    _mark_continuation_unavailable,
    _mark_structured_length_failure,
    _mark_structured_length_phase,
    _resident_chat_session_key,
    _session_cache_action,
    _session_id,
    _validate_continuation_resume_request,
)
from hipengine.server.diagnostics import (
    _ChatContextRender,
    _diagnostic_thinking_budget_payload,
)
from hipengine.server.engine_calls import (
    _coalesce_stream_logprobs,
    _coerce_generation_stream_chunk,
    _output_from_stream_chunk,
    _row_seeds_for_request,
    _stream_chunk_from_detail,
)
from hipengine.server.engine_probes import (
    _engine_speculative_mtp_serving_capability,
    _engine_supports_controlled_streaming,
    _engine_supports_stream_many,
    _kv_capability_provenance,
)
from hipengine.server.error_payloads import (
    _error_payload,
    _format_validation_error,
    _speculation_refused_http_error,
    _request_cancelled_error,
    _resident_prepare_http_error,
    _retry_headers,
    _routing_rejection_metadata,
    _routing_response_metadata,
    _validation_error_param,
)
from hipengine.server.errors import OpenAIHTTPError, SpeculationRefused
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.finish import (
    _LiteralStopStream,
    _apply_stop,
    _chat_finish_details_payload,
    _finish_details_payload,
    _finish_reason_for_output,
    _iterate_with_literal_stops,
    _literal_stop_terminal_chunk,
    _strict_tool_failure_finish_reason,
)
from hipengine.server.generation_service import GenerationService
from hipengine.server.logprob_payloads import (
    _LiveSourceChunk,
    _chat_reasoning_stream_logprobs,
    _chat_stream_logprobs,
    _chat_visible_content_logprobs,
    _completion_logprobs,
    _completion_stream_logprobs,
    _live_splitter_stream_chunk_for_delta,
    _trim_live_splitter_source_chunks,
    _validate_stream_logprob_chunk,
)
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
    _kv_pool_stream_payload_async,
    _live_graph_metric_values,
    _live_loop_snapshot,
    _live_pool_metric_values,
    _metrics_mode,
    _metrics_snapshot,
    _service_health_accepts_requests,
    _service_health_diagnostics,
)
from hipengine.server.model_startup import ModelStartup
from hipengine.server.multimodal import (
    extract_chat_media,
    media_for_engine,
    request_has_media,
    resolve_vision_http_limits,
    vision_max_side,
    vision_prompt_markers,
)
from hipengine.server.prompt_tokens import (
    _choice_request_id,
    _count_tokens_strict,
    _detokenize_ids,
    _expand_prompts_for_n,
    _normalize_prompts,
    _prepare_prompt_input_async,
    _prompt_token_count,
    _reported_prompt_token_count,
    _request_completion_cap,
    _request_logprobs_enabled,
    _request_max_tokens,
    _request_n,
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
from hipengine.server.replay import (
    _maybe_write_agentic_result_replay_artifact,
    _maybe_write_replay_artifact,
    _maybe_write_stream_error_replay_artifact,
    _sha256_text,
)
from hipengine.server.request_control import (
    _RequestControl,
    _await_with_request_control,
    _iterate_with_request_control,
    _request_control,
)
from hipengine.server.request_log import (
    _DebugPayloadMiddleware,
    _log_request_failure,
    _log_request_info,
    _log_stream_failure,
    _request_target,
    _stream_timing_enabled,
    _stream_timing_summary,
    _telemetry_kv_request_bytes,
)
from hipengine.server.schemas import (
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    DetokenizeRequest,
    EvalRequest,
    FitContextRequest,
    SongGenerationRequest,
    TokenDiagnosticRequest,
    TokenizeRequest,
)
from hipengine.server.resident_context import ResidentContext
from hipengine.server.session_routes import create_session_router
from hipengine.server.session_snapshot_routes import create_session_snapshot_router
from hipengine.server.session_snapshots import (
    CHAT_SESSION_SNAPSHOT_SCHEMA,
    SessionSnapshotModel,
)
from hipengine.server.songs import (
    _SongRequestCancellation,
    _require_text_surface,
    _song_generation_capability,
    _song_generator,
    _song_request_from_body,
)
from hipengine.server.speculation_intent import _speculation_intent
from hipengine.server.speculation_report import (
    _mtp_response_summary,
)
from hipengine.server.speculation_routing import (
    _MTPCircuitBreaker,
    _MTPDispatch,
    _SPECULATIVE_MTP_DEFAULT_ROUTE,
)
from hipengine.server.sse import (
    _attach_choice_telemetry,
    _chat_stream_done,
    _chat_stream_error,
    _chat_stream_parsed,
    _chat_stream_scheduler_text_chunks,
    _chat_stream_scheduler_tool_call_chunks,
    _completion_stream,
    _completion_stream_done,
    _completion_stream_error,
    _scheduler_chunks_match_completion_text,
    _scheduler_chunks_support_chat_logprob_stream,
    _scheduler_token_chunks_by_request,
    _scheduler_tool_call_argument_fragments,
    _stream_chunk_generated_token_total,
    _stream_chunk_row_index,
    _stream_include_hipengine,
    _stream_include_usage,
    _stream_token_accounting,
    _withheld_scheduler_logprob_chunks_payload,
    _withheld_scheduler_tool_chunks_payload,
)
from hipengine.server.startup import (
    _ReadinessState,
    _kv_capacity_estimate_payload,
    _selected_device_payload,
)
from hipengine.server.stream_events import (
    StreamTimingTracker,
    chat_delta,
    chat_role,
    chat_tool_call,
    chat_usage,
    completion_delta,
    completion_usage,
    stream_chunk_backend_timing,
    stream_chunk_with_phase,
    stream_usage_token_payload,
)
from hipengine.server.structured_requests import (
    _chat_media_placeholder_parts,
    _chat_request_with_messages,
    _chat_response_format_text,
    _chat_response_format_text_from_parsed,
    _structured_length_failure_reason,
    _structured_output_failure_reason,
    _structured_result_validation,
)
from hipengine.server.thinking import _ThinkingControl
from hipengine.server.tool_results import (
    _chat_message_from_parsed,
    _invalid_tool_call_hard_error,
    _parse_chat_tool_calls_for_engine,
    _raise_invalid_tool_call_hard_error_if_requested,
    _validate_chat_tool_result,
)
from hipengine.server.usage import (
    _exact_generated_token_accounting,
    _exact_prompt_token_accounting,
    _merge_hipengine_metadata,
    _reasoning_control_metadata,
    _reasoning_controls_hipengine_block,
    _set_reasoning_usage,
    _stream_speculative_mtp_metadata,
    _usage,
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

    def snapshot_tokenizer_metadata() -> dict[str, Any]:
        return _tokenizer_compatibility_metadata(getattr(app.state, "hipengine_llm", None))

    def current_tokenizer_metadata() -> dict[str, Any] | None:
        engine = getattr(app.state, "hipengine_llm", None)
        if engine is None:
            return None
        return _tokenizer_compatibility_metadata(engine)

    mtp_circuit_breaker = _MTPCircuitBreaker()
    app.state.hipengine_mtp_circuit_breaker = mtp_circuit_breaker

    context = ResidentContext(config, app.state)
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
            snapshot_tokenizer_metadata=snapshot_tokenizer_metadata,
            current_tokenizer_metadata=current_tokenizer_metadata,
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

    async def stream_completion_one(
        prompt: PromptInput,
        request: CompletionRequest,
        control: _RequestControl,
        raw_request: Request,
    ) -> AsyncIterator[str]:
        response_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        include_hipengine = _stream_include_hipengine(request)
        stream_started_at = (
            StreamTimingTracker.start()
            if _stream_timing_enabled(include_hipengine, config)
            else time.perf_counter()
        )
        routing_metadata = (
            _routing_response_metadata(
                config,
                requested_model=request.model,
                engine=getattr(app.state, "hipengine_llm", None),
            )
            if include_hipengine
            else None
        )
        generated = False
        full_text: list[str] = []
        last_stream_chunk: GenerationStreamChunk | None = None
        try:
            _validate_generation_request(
                config,
                request,
                engine=getattr(app.state, "hipengine_llm", None),
                route_unsupported_grammar=True,
            )
            mtp_dispatch = _MTPDispatch()
            (
                engine,
                sampling,
                dispatch,
                generation_prompt,
            ) = await service.prepare_single_stream(
                request,
                prompt,
                control,
                mtp_dispatch,
            )
            if include_hipengine:
                routing_metadata = _routing_response_metadata(
                    config,
                    requested_model=request.model,
                    engine=engine,
                )
            token_accounting = _stream_token_accounting(engine) if include_hipengine else None
            literal_stops = _LiteralStopStream(request.stop)
            pending_stream_logprobs: list[TokenLogprob] = []
            async for token in _iterate_with_literal_stops(
                service.submit_single_stream(
                    generation_prompt,
                    sampling,
                    mtp_dispatch,
                    request,
                    dispatch,
                    engine,
                ),
                control,
                literal_stops,
            ):
                # A byte-level tokenizer publishes incomplete UTF-8 as a chunk
                # with no text. Its record still belongs to the character that
                # completes next, so hold it rather than dropping it.
                stream_chunk = _coalesce_stream_logprobs(
                    _coerce_generation_stream_chunk(token), pending_stream_logprobs,
                )
                last_stream_chunk = stream_chunk
                text = stream_chunk.text
                if not text:
                    continue
                full_text.append(text)
                logprobs = (
                    _completion_stream_logprobs(stream_chunk)
                    if _request_logprobs_enabled(request)
                    else None
                )
                token_payload = (
                    token_accounting.observe(
                        "answer",
                        stream_chunk.text,
                        cumulative_tokens=_stream_chunk_generated_token_total(stream_chunk),
                    )
                    if token_accounting is not None
                    else None
                )
                yield completion_delta(
                    response_id,
                    created,
                    config.model_id,
                    text,
                    logprobs=logprobs,
                    tokens=token_payload,
                    stream_chunk=stream_chunk,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                )
            generated = True
            raw_text = literal_stops.raw_text if literal_stops.stops else "".join(full_text)
            text, finish_reason, matched_stop = _apply_stop(raw_text, request.stop)
            server_stop = literal_stops.matched
            done_stream_chunk = _literal_stop_terminal_chunk(last_stream_chunk, server_stop)
            backend_detail = _output_from_stream_chunk(done_stream_chunk, raw_text)
            finish_reason = _finish_reason_for_output(backend_detail, finish_reason, server_stop=server_stop)
            usage = _usage(
                engine,
                (generation_prompt,),
                [text],
                details=None if backend_detail is None else (backend_detail,),
                prefer_telemetry_counts=True,
            )
            _set_reasoning_usage(
                usage,
                getattr(engine, "count_tokens", None),
                [
                    _split_reasoning(
                        text,
                        initially_open=_reasoning_initially_open_for_prompt(
                            engine, generation_prompt
                        ),
                    ).reasoning_content
                ],
                (backend_detail,),
            )
            failures.outcome(raw_request).answered(usage)
            if config.info:
                _log_request_info(
                    config=config,
                    request=request,
                    usage=usage,
                    timing=_stream_timing_summary(
                        stream_started_at,
                        usage=usage,
                        backend_timing=stream_chunk_backend_timing(last_stream_chunk),
                    ),
                    kv_pool=await _kv_pool_stream_payload_async(engine),
                    kv_request_bytes=_telemetry_kv_request_bytes(
                        None if last_stream_chunk is None else last_stream_chunk.telemetry
                    ),
                )
            cache_action = _session_cache_action(request)
            final_tokens = (
                stream_usage_token_payload(usage, token_accounting)
                if include_hipengine and token_accounting is not None
                else None
            )
            final_kv_pool = await _kv_pool_stream_payload_async(engine) if include_hipengine else None
            yield _completion_stream_done(
                response_id,
                created,
                config.model_id,
                finish_reason,
                finish_details=_finish_details_payload(
                    backend_detail,
                    finish_reason,
                    cache_action=cache_action,
                    matched_stop=matched_stop,
                ),
                tokens=final_tokens,
                stream_chunk=done_stream_chunk,
                include_hipengine=include_hipengine,
                extra_hipengine=_stream_speculative_mtp_metadata(
                    dispatch.route,
                    backend_detail,
                    route_decision=dispatch.decision,
                    mtp_dispatch=mtp_dispatch,
                ),
                stream_started_at=stream_started_at,
                routing=routing_metadata,
                kv_pool=final_kv_pool,
            )
            if _stream_include_usage(request):
                yield completion_usage(
                    response_id,
                    created,
                    config.model_id,
                    usage,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                    kv_pool=final_kv_pool,
                )
            yield "data: [DONE]\n\n"
        except Exception as exc:
            error, partial_usage = await failures.report_stream(
                exc,
                endpoint="POST /v1/completions stream",
                requested_model=request.model,
                raw_request=raw_request,
                request_at_fault=not generated,
            )
            if partial_usage and _stream_include_usage(request):
                # A cancelled stream still reports what it delivered, so a client
                # can detect the truncation and account for the tokens it saw.
                yield completion_usage(
                    response_id,
                    created,
                    config.model_id,
                    _usage(
                        getattr(app.state, "hipengine_llm", None),
                        (prompt,),
                        ("".join(full_text),),
                    ),
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                )
            yield _completion_stream_error(
                response_id,
                created,
                config.model_id,
                error.message,
                status_code=error.status_code,
                code=error.code,
                param=error.param,
                error_type=error.error_type,
                finish_details=error.finish_details,
                extra=error.extra,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing_metadata,
            )
            yield "data: [DONE]\n\n"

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
        token_count = await run_in_threadpool(_count_tokens_strict, engine, text)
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
        thinking_budget = _diagnostic_thinking_budget_payload(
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
        prompt_tokens = await run_in_threadpool(_count_tokens_strict, engine, text)
        if request.max_tokens is not None:
            effective_max_tokens = max(0, int(request.max_tokens))
        elif input_type == "chat":
            effective_max_tokens = _request_max_tokens(
                rendered["chat_request"],
                (text,),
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
        thinking_budget = _diagnostic_thinking_budget_payload(
            config,
            request,
            engine=engine,
            max_context_tokens=max_context,
            chat_request=rendered["chat_request"],
        )
        if thinking_budget is not None:
            response["thinking_budget"] = thinking_budget
        return response

    async def settle_stream(
        iterator: AsyncIterator[str],
        control: _RequestControl,
        raw_request: Request,
    ) -> AsyncIterator[str]:
        """Count the request when its stream ends, however it ends.

        A client that hangs up before the answer is complete cancels it. The
        server sees that as a cancelled task or, while sending, a closed iterator.
        """

        outcome = failures.outcome(raw_request)
        try:
            async for item in iterator:
                if item == "data: [DONE]\n\n":
                    # A client may read the metrics as soon as it sees this.
                    outcome.ended()
                yield item
        except (asyncio.CancelledError, GeneratorExit):
            finish_details = FinishDetails(reason="cancelled", cancelled=True)
            control.cancellation_token.cancel(finish_details)
            if outcome.is_answered:
                outcome.ended()
            else:
                outcome.failed(_request_cancelled_error(finish_details))
            raise

    async def replay_completion_stream(
        events: Callable[[], Iterable[str]],
        *,
        response_id: str,
        created: int,
        request: CompletionRequest,
        raw_request: Request,
        include_hipengine: bool,
        stream_started_at: float | StreamTimingTracker,
    ) -> AsyncIterator[str]:
        """Send a finished completion as a stream."""

        try:
            for event in events():
                yield event
        except Exception as exc:
            error, _ = await failures.report_stream(
                exc,
                endpoint="POST /v1/completions stream",
                requested_model=request.model,
                raw_request=raw_request,
                request_at_fault=False,
            )
            yield _completion_stream_error(
                response_id,
                created,
                config.model_id,
                error.message,
                status_code=error.status_code,
                code=error.code,
                param=error.param,
                error_type=error.error_type,
                finish_details=error.finish_details,
                extra=error.extra,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
            )
            yield "data: [DONE]\n\n"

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
        _validate_model(config, request.model, engine=getattr(app.state, "hipengine_llm", None))
        _require_text_surface(_served_generation_surfaces(app), endpoint="/v1/completions")
        _validate_generation_request(
            config,
            request,
            engine=getattr(app.state, "hipengine_llm", None),
            route_unsupported_grammar=True,
        )
        _validate_continuation_resume_request(request)
        try:
            continuation = await session_store.pop_continuation(
                request.continuation_id,
                endpoint="completion",
                model_id=config.model_id,
                auth_principal=auth_principal,
                session_id=_session_id(request),
                current_tokenizer_metadata=current_tokenizer_metadata,
            )
        except SessionStateError as exc:
            raise failures.session_error(exc) from exc
        _apply_continuation_defaults(request, continuation)
        prompts = continuation.resume_prompts() if continuation is not None else _normalize_prompts(request.prompt)
        n = _request_n(request)
        expanded_prompts = _expand_prompts_for_n(prompts, n)
        control = _request_control(config, request, raw_request)
        live_completion_logprobs = _engine_supports_stream_logprobs(getattr(app.state, "hipengine_llm", None))
        if (
            request.stream
            and len(expanded_prompts) == 1
            and not request.echo
            and (not _request_logprobs_enabled(request) or live_completion_logprobs)
            and not _structured_result_validation(request)
        ):
            # StreamingResponse owns the ASGI receive channel and cancels its
            # body iterator on disconnect. Avoid a competing receive through
            # Request.is_disconnected() while that response is active.
            control = replace(control, disconnected=None)
            return StreamingResponse(
                settle_stream(
                    stream_completion_one(expanded_prompts[0], request, control, raw_request),
                    control,
                    raw_request,
                ),
                media_type="text/event-stream",
            )
        batch = await service.generate(expanded_prompts, request, control, raw_request)
        response_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        choices = []
        final_texts: list[str] = []
        visible_generated_texts: list[str] = []
        cache_action = _session_cache_action(request)
        for index, (prompt, output, detail) in enumerate(zip(expanded_prompts, batch.outputs, batch.details, strict=True)):
            previous_text = "" if continuation is None else continuation.generated_texts[index]
            output = f"{previous_text}{output}"
            generated_text, finish_reason, matched_stop = _apply_stop(output, request.stop)
            server_stop = generated_text != output
            finish_reason = _finish_reason_for_output(detail, finish_reason, server_stop=server_stop)
            text = prompt + generated_text if request.echo else generated_text
            structured_failure = _structured_output_failure_reason(request, generated_text, finish_reason)
            if structured_failure is not None:
                finish_reason = "stop"
                text = ""
            structured_length_failure = _structured_length_failure_reason(
                request,
                generated_text,
                finish_reason,
            )
            final_texts.append(text)
            visible_generated_texts.append(generated_text)
            choice = {
                "text": text,
                "index": index,
                "logprobs": (
                    _completion_logprobs(detail, generated_text, echo_text=prompt if request.echo else "")
                    if request.logprobs is not None
                    else None
                ),
                "finish_reason": finish_reason,
                "finish_details": _finish_details_payload(
                    detail,
                    finish_reason,
                    reason_override=structured_failure
                    or structured_length_failure
                    or ("stop" if server_stop else None),
                    cache_action=cache_action,
                    matched_stop=matched_stop,
                ),
            }
            _mark_structured_length_failure(request, structured_length_failure, choice["finish_details"])
            if _continuation_can_create(
                request,
                finish_reason=finish_reason,
                finish_details=choice["finish_details"],
                backend_continuation_eligible=_backend_continuation_eligible(detail),
            ):
                base_prompt = prompt if continuation is None else continuation.prompts[index]
                record = await session_store.store_continuation(
                    endpoint="completion",
                    model_id=config.model_id,
                    auth_principal=auth_principal,
                    session_id=_session_id(request),
                    tokenizer_metadata=_tokenizer_compatibility_metadata(
                        getattr(app.state, "hipengine_llm", None)
                    ),
                    prompts=(base_prompt,),
                    generated_texts=(generated_text,),
                    response_format=request.response_format,
                    guided_json=request.guided_json,
                    guided_regex=request.guided_regex,
                    guided_choice=request.guided_choice,
                    guided_patch=request.guided_patch,
                    guided_diff=request.guided_diff,
                )
                _attach_continuation_metadata(choice, continuation_id=record.id)
            else:
                _mark_continuation_unavailable(choice["finish_details"])
            _attach_choice_telemetry(choice, detail)
            if n > 1:
                choice["request_id"] = _choice_request_id(response_id, index // n, index % n)
            choices.append(choice)
        response = {
            "id": response_id,
            "object": "text_completion",
            "created": created,
            "model": config.model_id,
            "choices": choices,
            "usage": batch.usage,
            "hipengine": {
                "routing": _routing_response_metadata(
                    config,
                    requested_model=request.model,
                    engine=getattr(app.state, "hipengine_llm", None),
                ),
            },
        }
        token_accounting = _exact_generated_token_accounting(
            getattr(app.state, "hipengine_llm", None),
            batch.details,
            visible_generated_texts,
        )
        if token_accounting is not None:
            response["hipengine"]["token_accounting"] = token_accounting
        prompt_token_accounting = _exact_prompt_token_accounting(batch.prepared_prompts)
        if prompt_token_accounting is not None:
            response["hipengine"]["prompt_token_accounting"] = prompt_token_accounting
        if batch.generation_shape is not None:
            response["hipengine"]["generation_shape"] = deepcopy(batch.generation_shape)
        response["hipengine"]["speculative_mtp"] = _mtp_response_summary(
            None if batch.generation_shape is None else batch.generation_shape.get("route"),
            batch.details,
            route_decision=(
                None
                if batch.generation_shape is None
                else batch.generation_shape.get("route_decision")
            ),
            mtp_dispatch=batch.mtp_dispatch,
        )
        await _maybe_write_agentic_result_replay_artifact(
            config,
            raw_request,
            response,
            engine=getattr(app.state, "hipengine_llm", None),
        )
        if request.stream:
            include_hipengine = _stream_include_hipengine(request)
            stream_started_at = (
                StreamTimingTracker.start()
                if _stream_timing_enabled(include_hipengine, config)
                else time.perf_counter()
            )
            engine = getattr(app.state, "hipengine_llm", None)
            token_accounting = _stream_token_accounting(engine) if include_hipengine else None
            events = partial(
                _completion_stream,
                response_id,
                created,
                config.model_id,
                final_texts,
                choices,
                details=batch.details,
                generation_shape=batch.generation_shape,
                mtp_dispatch=batch.mtp_dispatch,
                usage=batch.usage if _stream_include_usage(request) else None,
                token_accounting=token_accounting,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=_routing_response_metadata(
                    config,
                    requested_model=request.model,
                    engine=engine,
                )
                if include_hipengine
                else None,
                kv_pool=(
                    await _kv_pool_stream_payload_async(engine)
                    if include_hipengine
                    else None
                ),
                done_phase="structured" if _structured_result_validation(request) else "done",
                scheduler_token_chunks=batch.scheduler_token_chunks,
            )
            return StreamingResponse(
                settle_stream(
                    replay_completion_stream(
                        events,
                        response_id=response_id,
                        created=created,
                        request=request,
                        raw_request=raw_request,
                        include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at,
                    ),
                    control,
                    raw_request,
                ),
                media_type="text/event-stream",
            )
        failures.outcome(raw_request).ended()
        return response

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
        raw_request: Request,
        auth_principal: str = Depends(require_auth),
    ) -> dict[str, Any] | StreamingResponse:
        _validate_model(config, request.model, engine=getattr(app.state, "hipengine_llm", None))
        _require_text_surface(_served_generation_surfaces(app), endpoint="/v1/chat/completions")
        _validate_generation_request(
            config,
            request,
            engine=getattr(app.state, "hipengine_llm", None),
            route_unsupported_grammar=True,
        )
        _validate_continuation_resume_request(request)
        attached_engine = getattr(app.state, "hipengine_llm", None)
        # A lazily loaded server (eager_load=False) has no attached engine yet,
        # so an engine-declared vision model is invisible until the first
        # request. Detect media in the request first, and only then pay for
        # get_llm() to read its declarations.
        has_media = request_has_media(request.messages)
        if has_media and attached_engine is None:
            attached_engine = service.engine()
        vision_target = (
            _model_chat_protocol_target(attached_engine, initialize=True)
            if has_media and attached_engine is not None
            else attached_engine
        )
        multimodal_capable = bool(
            config.vision_model is not None
            or (
                vision_target is not None
                and getattr(vision_target, "supports_vision", False)
            )
        )
        try:
            if not multimodal_capable:
                multimodal_input = None
            else:
                max_pixels, max_bytes = resolve_vision_http_limits(
                    attached_engine,
                    max_pixels=config.vision_max_pixels,
                    max_bytes=config.vision_max_image_bytes,
                )
                image_marker, video_marker = vision_prompt_markers(attached_engine)
                multimodal_input = extract_chat_media(
                    request.messages,
                    max_bytes=max_bytes,
                    max_side=vision_max_side(max_pixels),
                    max_pixels=max_pixels,
                    image_marker=image_marker,
                    video_marker=video_marker,
                )
        except ValueError as exc:
            raise OpenAIHTTPError(
                400, str(exc), code="invalid_request", param="messages"
            ) from exc
        if multimodal_input is not None:
            if (_structured_result_validation(request) or getattr(request,"grammar",None) is not None
                or getattr(request,"guided_grammar",None) is not None):
                raise OpenAIHTTPError(400,"multimodal grammar decoding is not supported",
                                      code="unsupported_parameter",param="grammar")
            intent = _speculation_intent(config, request, engine=None)
            if intent.explicit_mtp or intent.provider:
                raise OpenAIHTTPError(400, 'multimodal speculative generation is not implemented',
                                      code='unsupported_parameter', param='speculative_mtp')
            if request.stream:
                raise OpenAIHTTPError(
                    400,
                    "HTTP multimodal streaming is not yet supported",
                    code="unsupported_parameter",
                    param="stream",
                )
            if _request_n(request) != 1:
                raise OpenAIHTTPError(
                    400,
                    "HTTP multimodal generation requires n=1",
                    code="unsupported_parameter",
                    param="n",
                )
            if request.tools or request.continuation_id or request.session:
                raise OpenAIHTTPError(
                    400,
                    "HTTP multimodal generation does not combine with "
                    "tools, continuation, or sessions",
                    code="unsupported_parameter",
                )
            prompt, media = multimodal_input
            engine = service.engine()
            # A prompt-driven model's task *is* its prompt. An image-only
            # request (no text part, or only whitespace) means "do the model's
            # default task", so substitute the engine's declared prompt rather
            # than sending an empty one.
            default_prompt = getattr(engine, "vision_default_prompt", None)
            if default_prompt and not prompt.strip():
                prompt = str(default_prompt)
            try:
                adapted_media = media_for_engine(engine, media)
            except ValueError as exc:
                raise OpenAIHTTPError(
                    400, str(exc), code="invalid_request", param="messages"
                ) from exc
            control = _request_control(config, request, raw_request)
            maximum = (
                request.max_completion_tokens
                if request.max_completion_tokens is not None
                else request.max_tokens
                if request.max_tokens is not None
                else config.chat_default_max_tokens
                if config.chat_default_max_tokens is not None
                else 16
            )
            sampling = SamplingParams(
                max_tokens=int(maximum),
                temperature=float(
                    request.temperature if request.temperature is not None else 0.0
                ),
                top_p=float(request.top_p if request.top_p is not None else 1.0),
                top_k=int(request.top_k if request.top_k is not None else 0),
                ignore_eos=bool(request.ignore_eos),
                deadline_at=control.deadline_at,
                cancellation_token=control.cancellation_token,
            )
            thinking = None
            if bool(getattr(engine, 'vision_uses_chat_template', False)):
                content = (
                    _chat_media_placeholder_parts(request.messages[0])
                    if getattr(engine, 'vision_chat_media_parts', False) else prompt
                )
                chat_request = _chat_request_with_messages(request, [ChatMessage(role='user', content=content)])
                prompt, thinking = _render_chat_prompt_for_request(
                    chat_request, chat_default_max_tokens=config.chat_default_max_tokens,
                    engine=engine, max_context_tokens=context.effective_max_tokens(engine),
                    # The media route admits one user message and no tools, so
                    # there is no transcript; the text-only ChatML check would
                    # reject the typed media parts.
                    validate_tool_transcript=isinstance(content, str),
                )
                if _request_completion_cap(chat_request) is None:
                    counter = getattr(engine, 'count_multimodal_tokens', None)
                    capacity = context.effective_max_tokens(engine)
                    if callable(counter) and capacity is not None:
                        try:
                            count = await _await_with_request_control(
                                run_in_threadpool(counter, prompt, adapted_media), control,
                            )
                        except (ValueError, NotImplementedError) as exc:
                            raise OpenAIHTTPError(400, str(exc), code='invalid_request', param='messages') from exc
                        if count is not None:
                            remaining = max(0, int(capacity) - int(count) - 1)
                            default = config.chat_default_max_tokens
                            chat_request.max_completion_tokens = (
                                remaining if default is None else min(max(0, int(default)), remaining)
                            )
                sampling = service.sampling_params(
                    chat_request, (prompt,), engine,
                    intent=service.speculation_intent(chat_request, engine, thinking), deadline_at=control.deadline_at,
                    cancellation_token=control.cancellation_token, prepared_thinking=thinking,
                )
            try:
                detail = await _await_with_request_control(
                    run_in_threadpool(
                        engine.generate_multimodal_detailed,
                        prompt,
                        adapted_media,
                        sampling,
                    ),
                    control,
                )
            except Exception as exc:
                error = failures.generation_error(exc, requested_model=request.model)
                if isinstance(exc, (ValueError, NotImplementedError)):
                    error.param = "messages"
                failures.outcome(raw_request).failed(error)
                if error is exc:
                    raise
                raise error from exc
            generated_ids = tuple(detail.generated_token_ids or ())
            # A multimodal answer is a chat answer: it applies request stops,
            # separates reasoning from visible content, and reports the same
            # finish metadata as the text route.
            text, finish_reason, matched_stop = _apply_stop(detail.text, request.stop)
            server_stop = text != detail.text
            finish_reason = _finish_reason_for_output(
                detail, finish_reason, server_stop=server_stop
            )
            parsed = _ParsedChatOutput(
                text=text,
                tool_calls=(),
                # The multimodal renderer ends its prompt with a bare assistant
                # turn and does not pre-fill the thinking marker, so the model
                # emits `<think` itself. The splitter must therefore start in
                # content state and open reasoning when it sees that marker.
                reasoning_initially_open=False,
            )
            parser = getattr(_model_chat_protocol_target(engine), "chat_tool_parser", None)
            if getattr(parser, "buffer_chat_stream", False):
                parsed = _parse_chat_tool_calls_for_engine(engine, text, tools=None)
            message, _parsed_reason = _chat_message_from_parsed(parsed)
            # Prefer the exact multimodal count over a text-only tokenizer
            # estimate. The output field owns it and a stated zero is a count.
            prompt_tokens = _reported_prompt_token_count(detail)
            if prompt_tokens is None:
                prompt_tokens = int(
                    await asyncio.to_thread(_prompt_token_count, engine, prompt)
                )
            completion_tokens = len(generated_ids)
            response = {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": config.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        **({'logprobs': _chat_visible_content_logprobs(detail, text)}
                           if _request_logprobs_enabled(request) else {}),
                        "finish_reason": finish_reason,
                        "finish_details": _chat_finish_details_payload(
                            detail,
                            finish_reason,
                            text,
                            reason_override="stop" if server_stop else None,
                            cache_action=_session_cache_action(request),
                            token_counter=getattr(engine, "count_tokens", None),
                            matched_stop=matched_stop,
                        ),
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "hipengine": {
                    "multimodal": True,
                    "transport": "png_data_url",
                    # Token diagnostics travel with the answer so a vision
                    # response can be inspected the way a text response can.
                    "generated_token_ids": list(generated_ids),
                },
            }
            reasoning_metadata = _reasoning_control_metadata(thinking)
            if reasoning_metadata is not None:
                response["hipengine"]["reasoning_controls"] = reasoning_metadata
            _set_reasoning_usage(
                response["usage"],
                getattr(engine, "count_tokens", None),
                [str(message.get("reasoning_content") or "")],
                (detail,),
            )
            outcome = failures.outcome(raw_request)
            outcome.answered(response["usage"])
            outcome.ended()
            return response
        try:
            admitted_session_id = await session_store.reserve(
                _session_id(request),
                cache_action=_session_cache_action(request),
                continuation_id=request.continuation_id,
                requested_model=request.model,
            )
        except SessionStateError as exc:
            raise failures.session_error(exc) from exc
        try:
            try:
                continuation = await session_store.pop_continuation(
                    request.continuation_id,
                    endpoint="chat",
                    model_id=config.model_id,
                    auth_principal=auth_principal,
                    session_id=_session_id(request),
                    current_tokenizer_metadata=current_tokenizer_metadata,
                )
            except SessionStateError as exc:
                raise failures.session_error(exc) from exc
            _apply_continuation_defaults(request, continuation)
            control = _request_control(config, request, raw_request)

            async def prepare_prompt() -> _ChatContextRender:
                async with service.preparation_lock:
                    engine = service.engine()
                    # A separately configured provider's request is not prepared here.
                    if not _speculation_intent(config, request, engine=engine).provider:
                        await context.ensure(
                            engine,
                            context.preparation_sampling(request),
                            phase="preparation",
                        )
                    if continuation is not None:
                        continuation_prompt = continuation.resume_prompts()[0]
                        return _ChatContextRender(
                            prompt=continuation_prompt,
                            render_request=request,
                            prefix_messages=(),
                            prepared_prompt=await _prepare_prompt_input_async(
                                engine,
                                continuation_prompt,
                            ),
                        )
                    if not request.messages:
                        raise OpenAIHTTPError(
                            400,
                            "messages must not be empty",
                            code="invalid_request",
                            param="messages",
                        )
                    return await chat_context.render(
                        request,
                        engine,
                        apply_context_policy=True,
                    )

            prepared_prompt = await _await_with_request_control(prepare_prompt(), control)
            prompt = prepared_prompt.prompt
            generation_prompt = (
                prepared_prompt.prepared_prompt
                if prepared_prompt.prepared_prompt is not None
                else await _prepare_prompt_input_async(service.engine(), prompt)
            )
            fit_context_extra = prepared_prompt.fit_context_extra
            resident_session_key = (
                _resident_chat_session_key(auth_principal, request)
                if _request_n(request) == 1
                else None
            )
            if request.stream:
                control = replace(control, disconnected=None)
                live_chat_logprobs = (
                    bool(request.logprobs)
                    and not request.tools
                    and _engine_supports_stream_logprobs(getattr(app.state, "hipengine_llm", None))
                )
                streamer = (
                    stream_chat_completion_many
                    if _request_n(request) > 1
                    or (request.logprobs and not live_chat_logprobs)
                    or _structured_result_validation(request)
                    else stream_chat_completion
                )
                return StreamingResponse(
                    settle_stream(
                        streamer(
                            prompt,
                            generation_prompt,
                            prepared_prompt.thinking,
                            resident_session_key,
                            request,
                            control,
                            raw_request,
                        ),
                        control,
                        raw_request,
                    ),
                    media_type="text/event-stream",
                )
            n = _request_n(request)
            prompts = tuple(generation_prompt for _ in range(n))
            try:
                batch = await service.generate(
                    prompts,
                    request,
                    control,
                    raw_request,
                    fit_context_extra=fit_context_extra,
                    prepared_thinking=prepared_prompt.thinking,
                    resident_session_key=resident_session_key,
                )
            except OpenAIHTTPError as exc:
                await chat_context.commit_error(
                    request,
                    request_messages=request.messages,
                    exc=exc,
                )
                raise
            response_id = f"chatcmpl-{uuid.uuid4().hex}"
            created = int(time.time())
            choices = []
            visible_generated_texts: list[str] = []
            requested_cache_action = _session_cache_action(request)
            reasoning_initially_open = _reasoning_initially_open_for_prompt(
                getattr(app.state, "hipengine_llm", None),
                generation_prompt,
            )
            for index, (output, detail) in enumerate(zip(batch.outputs, batch.details, strict=True)):
                previous_text = "" if continuation is None else continuation.generated_texts[index]
                output = f"{previous_text}{output}"
                text, finish_reason, matched_stop = _apply_stop(output, request.stop)
                server_stop = text != output
                raw_parsed = _parse_chat_tool_calls_for_engine(
                    getattr(app.state, "hipengine_llm", None),
                    text,
                    tools=request.tools,
                    reasoning_initially_open=reasoning_initially_open,
                    allow_bare_json_tools=not _structured_result_validation(request),
                )
                tool_validation = _validate_chat_tool_result(request, raw_parsed, text)
                parsed = replace(
                    tool_validation.parsed,
                    reasoning_initially_open=reasoning_initially_open,
                )
                message, parsed_finish_reason = _chat_message_from_parsed(parsed)
                if tool_validation.failed:
                    finish_reason = _strict_tool_failure_finish_reason(
                        detail,
                        finish_reason,
                        server_stop=server_stop,
                    )
                else:
                    finish_reason = _finish_reason_for_output(
                        detail,
                        parsed_finish_reason if parsed.tool_calls else finish_reason,
                        server_stop=server_stop,
                        tool_calls=bool(parsed.tool_calls),
                    )
                structured_failure = _structured_output_failure_reason(
                    request,
                    _chat_response_format_text(message),
                    finish_reason,
                )
                if structured_failure is not None:
                    finish_reason = "stop"
                    message = {"role": "assistant", "content": ""}
                structured_length_failure = _structured_length_failure_reason(
                    request,
                    _chat_response_format_text(message),
                    finish_reason,
                )
                if tool_validation.failed:
                    finish_reason_override = tool_validation.failure_reason
                elif structured_failure is not None:
                    finish_reason_override = structured_failure
                elif structured_length_failure is not None:
                    finish_reason_override = structured_length_failure
                elif parsed.tool_calls:
                    finish_reason_override = "tool_calls"
                elif server_stop:
                    finish_reason_override = "stop"
                else:
                    finish_reason_override = None
                choice = {
                    "index": index,
                    "message": message,
                    "finish_reason": finish_reason,
                    "finish_details": _chat_finish_details_payload(
                        detail,
                        finish_reason,
                        text,
                        reason_override=finish_reason_override,
                        cache_action=requested_cache_action,
                        parsed=parsed,
                        token_counter=getattr(getattr(app.state, "hipengine_llm", None), "count_tokens", None),
                        matched_stop=matched_stop,
                    ),
                }
                _mark_structured_length_failure(request, structured_length_failure, choice["finish_details"])
                _mark_structured_length_phase(request, choice["finish_details"])
                _raise_invalid_tool_call_hard_error_if_requested(
                    request,
                    tool_validation,
                    finish_details=choice["finish_details"],
                )
                effective_cache_action = _effective_session_cache_action(
                    requested_cache_action,
                    choice["finish_details"],
                )
                if effective_cache_action != requested_cache_action:
                    choice["finish_details"]["cache_action"] = effective_cache_action
                if request.logprobs:
                    choice["logprobs"] = _chat_visible_content_logprobs(
                        detail,
                        text,
                        initially_open=reasoning_initially_open,
                    )
                if _continuation_can_create(
                    request,
                    finish_reason=finish_reason,
                    finish_details=choice["finish_details"],
                    backend_continuation_eligible=_backend_continuation_eligible(detail),
                ):
                    base_prompt = prompt if continuation is None else continuation.prompts[index]
                    record = await session_store.store_continuation(
                        endpoint="chat",
                        model_id=config.model_id,
                        auth_principal=auth_principal,
                        session_id=_session_id(request),
                        tokenizer_metadata=_tokenizer_compatibility_metadata(
                            getattr(app.state, "hipengine_llm", None)
                        ),
                        prompts=(base_prompt,),
                        generated_texts=(text,),
                        response_format=request.response_format,
                        guided_json=request.guided_json,
                        guided_regex=request.guided_regex,
                        guided_choice=request.guided_choice,
                        guided_patch=request.guided_patch,
                        guided_diff=request.guided_diff,
                    )
                    _attach_continuation_metadata(choice, continuation_id=record.id)
                else:
                    _mark_continuation_unavailable(choice["finish_details"])
                _attach_choice_telemetry(choice, detail)
                if n > 1:
                    choice["request_id"] = _choice_request_id(response_id, 0, index)
                choices.append(choice)
                visible_generated_texts.append(_chat_response_format_text(message))
                await session_store.commit(
                    _session_id(request),
                    cache_action=effective_cache_action,
                    request_messages=request.messages,
                    raw_output=output,
                    visible_message=message,
                    reset_session=prepared_prompt.reset_session_on_commit,
                    commit_base_messages=prepared_prompt.commit_base_messages,
                )
            response = {
                "id": response_id,
                "object": "chat.completion",
                "created": created,
                "model": config.model_id,
                "choices": choices,
                "usage": batch.usage,
                "hipengine": {
                    "routing": _routing_response_metadata(
                        config,
                        requested_model=request.model,
                        engine=getattr(app.state, "hipengine_llm", None),
                    ),
                },
            }
            token_accounting = _exact_generated_token_accounting(
                getattr(app.state, "hipengine_llm", None),
                batch.details,
                visible_generated_texts,
            )
            if token_accounting is not None:
                response["hipengine"]["token_accounting"] = token_accounting
            if batch.generation_shape is not None:
                response["hipengine"]["generation_shape"] = deepcopy(batch.generation_shape)
            response["hipengine"]["speculative_mtp"] = _mtp_response_summary(
                None if batch.generation_shape is None else batch.generation_shape.get("route"),
                batch.details,
                route_decision=(
                    None
                    if batch.generation_shape is None
                    else batch.generation_shape.get("route_decision")
                ),
                mtp_dispatch=batch.mtp_dispatch,
            )
            reasoning_metadata = _reasoning_control_metadata(prepared_prompt.thinking)
            if reasoning_metadata is not None:
                response["hipengine"]["reasoning_controls"] = reasoning_metadata
            _set_reasoning_usage(
                batch.usage,
                getattr(getattr(app.state, "hipengine_llm", None), "count_tokens", None),
                [
                    str(choice.get("message", {}).get("reasoning_content") or "")
                    for choice in choices
                ],
                batch.details,
            )
            await _maybe_write_agentic_result_replay_artifact(
                config,
                raw_request,
                response,
                engine=getattr(app.state, "hipengine_llm", None),
            )
            failures.outcome(raw_request).ended()
            return response
        finally:
            await session_store.release(admitted_session_id)

    async def stream_chat_completion_many(
        prompt: str,
        generation_prompt: PromptInput,
        prepared_thinking: _ThinkingControl | None,
        resident_session_key: str | None,
        request: ChatCompletionRequest,
        control: _RequestControl,
        raw_request: Request,
    ) -> AsyncIterator[str]:
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        include_hipengine = _stream_include_hipengine(request)
        reasoning_metadata = _reasoning_controls_hipengine_block(prepared_thinking)
        stream_started_at = (
            StreamTimingTracker.start()
            if _stream_timing_enabled(include_hipengine, config)
            else time.perf_counter()
        )
        routing_metadata = (
            _routing_response_metadata(
                config,
                requested_model=request.model,
                engine=getattr(app.state, "hipengine_llm", None),
            )
            if include_hipengine
            else None
        )
        generated = False
        try:
            n = _request_n(request)
            prompts = tuple(generation_prompt for _ in range(n))
            if _chat_live_many_streaming_allowed(request):

                async def prepare_many_stream() -> tuple[Any, SamplingParams] | None:
                    async with service.preparation_lock:
                        engine = service.engine()
                        await context.ensure(engine, context.preparation_sampling(request), phase="preparation")
                        if not _engine_supports_stream_many(engine):
                            return None
                        intent = service.speculation_intent(request, engine, prepared_thinking)
                        if intent.explicit_mtp or intent.provider:
                            # Live rows run without a route decision. Buffered
                            # generation plans speculation or refuses it by name.
                            return None
                        sampling = service.sampling_params(
                            request,
                            prompts,
                            engine,
                            intent=intent,
                            deadline_at=control.deadline_at,
                            cancellation_token=control.cancellation_token,
                            prepared_thinking=prepared_thinking,
                            resident_session_key=resident_session_key,
                        )
                        sampling = replace(
                            sampling,
                            row_seeds=_row_seeds_for_request(request.seed, len(prompts)),
                        )
                        _validate_context_budget(
                            context.effective_max_tokens(engine),
                            engine,
                            prompts,
                            sampling,
                            error_extra={
                                "hipengine": {
                                    "routing": _routing_rejection_metadata(
                                        config,
                                        requested_model=request.model,
                                        reason="context_overflow",
                                        engine=engine,
                                    )
                                }
                            },
                        )
                        return engine, sampling

                prepared_stream = await _await_with_request_control(prepare_many_stream(), control)
                if prepared_stream is not None:
                    engine, sampling = prepared_stream
                    if include_hipengine:
                        routing_metadata = _routing_response_metadata(
                            config,
                            requested_model=request.model,
                            engine=engine,
                        )
                    token_accounting_by_index = [
                        _stream_token_accounting(engine) if include_hipengine else None
                        for _index in range(n)
                    ]
                    splitters = [
                        _ReasoningSplitter(
                            initially_open=_reasoning_initially_open_for_prompt(
                                engine,
                                row_prompt,
                            )
                        )
                        for row_prompt in prompts
                    ]
                    full_text = ["" for _index in range(n)]
                    last_stream_chunks: list[GenerationStreamChunk | None] = [None for _index in range(n)]
                    for index in range(n):
                        yield chat_role(
                            response_id,
                            created,
                            config.model_id,
                            index=index,
                            include_hipengine=include_hipengine,
                            stream_started_at=stream_started_at,
                            routing=routing_metadata,
                        )
                    async for token in _iterate_with_request_control(
                        service.batcher.stream(
                            prompts,
                            sampling,
                        ),
                        control,
                    ):
                        stream_chunk = _coerce_generation_stream_chunk(token)
                        row_index = _stream_chunk_row_index(stream_chunk, row_count=n)
                        if row_index is None:
                            raise RuntimeError(
                                "multi-row stream chunks must carry telemetry.decode_state.row_index"
                            )
                        last_stream_chunks[row_index] = stream_chunk
                        text = stream_chunk.text
                        if not text:
                            continue
                        full_text[row_index] += text
                        splitter = splitters[row_index]
                        token_accounting = token_accounting_by_index[row_index]
                        for part in splitter.feed_parts(text):
                            phase = "think" if part.field == "reasoning_content" else "answer"
                            token_payload = (
                                token_accounting.observe(phase, part.text)
                                if token_accounting is not None
                                else None
                            )
                            yield chat_delta(
                                response_id,
                                created,
                                config.model_id,
                                part.field,
                                part.text,
                                index=row_index,
                                tokens=token_payload,
                                stream_chunk=stream_chunk_with_phase(stream_chunk, phase),
                                include_hipengine=include_hipengine,
                                stream_started_at=stream_started_at,
                                routing=routing_metadata,
                                phase=phase,
                            )
                    generated = True
                    for index, splitter in enumerate(splitters):
                        token_accounting = token_accounting_by_index[index]
                        for part in splitter.finish_parts():
                            phase = "think" if part.field == "reasoning_content" else "answer"
                            token_payload = (
                                token_accounting.observe(phase, part.text)
                                if token_accounting is not None
                                else None
                            )
                            final_stream_chunk = last_stream_chunks[index]
                            yield chat_delta(
                                response_id,
                                created,
                                config.model_id,
                                part.field,
                                part.text,
                                index=index,
                                tokens=token_payload,
                                stream_chunk=(
                                    None
                                    if final_stream_chunk is None
                                    else stream_chunk_with_phase(final_stream_chunk, phase)
                                ),
                                include_hipengine=include_hipengine,
                                stream_started_at=stream_started_at,
                                routing=routing_metadata,
                                phase=phase,
                            )
                    usage = _usage(engine, prompts, full_text)
                    _set_reasoning_usage(
                        usage,
                        getattr(engine, "count_tokens", None),
                        [
                            _split_reasoning(
                                text,
                                initially_open=_reasoning_initially_open_for_prompt(
                                    engine, row_prompt
                                ),
                            ).reasoning_content
                            for row_prompt, text in zip(prompts, full_text)
                        ],
                        last_stream_chunks,
                    )
                    failures.outcome(raw_request).answered(usage)
                    if config.info:
                        _log_request_info(
                            config=config,
                            request=request,
                            usage=usage,
                            timing=_stream_timing_summary(
                                stream_started_at,
                                usage=usage,
                                backend_timing=stream_chunk_backend_timing(
                                    last_stream_chunks[0] if last_stream_chunks else None
                                ),
                            ),
                            kv_pool=await _kv_pool_stream_payload_async(engine),
                            kv_request_bytes=_telemetry_kv_request_bytes(
                                None
                                if not last_stream_chunks
                                else last_stream_chunks[0].telemetry
                            ),
                        )
                    final_kv_pool = await _kv_pool_stream_payload_async(engine) if include_hipengine else None
                    for index, text in enumerate(full_text):
                        backend_detail = _output_from_stream_chunk(last_stream_chunks[index], text)
                        finish_reason = _finish_reason_for_output(backend_detail, "stop")
                        token_accounting = token_accounting_by_index[index]
                        row_usage = _usage(engine, (prompts[index],), (text,))
                        final_tokens = (
                            stream_usage_token_payload(row_usage, token_accounting)
                            if include_hipengine and token_accounting is not None
                            else None
                        )
                        yield _chat_stream_done(
                            response_id,
                            created,
                            config.model_id,
                            finish_reason,
                            index=index,
                            finish_details=_chat_finish_details_payload(
                                backend_detail,
                                finish_reason,
                                text,
                                cache_action=_session_cache_action(request),
                            ),
                            tokens=final_tokens,
                            stream_chunk=last_stream_chunks[index],
                            include_hipengine=include_hipengine,
                            extra_hipengine=reasoning_metadata,
                            stream_started_at=stream_started_at,
                            routing=routing_metadata,
                            kv_pool=final_kv_pool,
                        )
                    if _stream_include_usage(request):
                        yield chat_usage(
                            response_id,
                            created,
                            config.model_id,
                            usage,
                            include_hipengine=include_hipengine,
                            stream_started_at=stream_started_at,
                            routing=routing_metadata,
                            kv_pool=final_kv_pool,
                        )
                    yield "data: [DONE]\n\n"
                    return

            batch = await service.generate(
                prompts,
                request,
                control,
                raw_request,
                prepared_thinking=prepared_thinking,
                resident_session_key=resident_session_key,
            )
            generated = True
            scheduler_chunks_by_index = _scheduler_token_chunks_by_request(batch.scheduler_token_chunks)
            if include_hipengine:
                routing_metadata = _routing_response_metadata(
                    config,
                    requested_model=request.model,
                    engine=getattr(app.state, "hipengine_llm", None),
                )
            for index, output in enumerate(batch.outputs):
                text, finish_reason, matched_stop = _apply_stop(output, request.stop)
                server_stop = text != output
                raw_parsed = _parse_chat_tool_calls_for_engine(
                    getattr(app.state, "hipengine_llm", None),
                    text,
                    tools=request.tools,
                    reasoning_initially_open=_reasoning_initially_open_for_prompt(
                        getattr(app.state,"hipengine_llm",None),prompts[index]),
                    allow_bare_json_tools=not _structured_result_validation(request),
                )
                tool_validation = _validate_chat_tool_result(request, raw_parsed, text)
                reasoning_initially_open = _reasoning_initially_open_for_prompt(
                    getattr(app.state, "hipengine_llm", None),
                    prompts[index],
                )
                parsed = replace(
                    tool_validation.parsed,
                    reasoning_initially_open=reasoning_initially_open,
                )
                detail = batch.details[index]
                if tool_validation.failed:
                    finish_reason = _strict_tool_failure_finish_reason(
                        detail,
                        finish_reason,
                        server_stop=server_stop,
                    )
                else:
                    finish_reason = _finish_reason_for_output(
                        detail,
                        finish_reason,
                        server_stop=server_stop,
                        tool_calls=bool(parsed.tool_calls),
                    )
                structured_failure = _structured_output_failure_reason(
                    request,
                    _chat_response_format_text_from_parsed(parsed),
                    finish_reason,
                )
                if structured_failure is not None:
                    finish_reason = "stop"
                    parsed = _ParsedChatOutput(
                        text="",
                        tool_calls=(),
                        reasoning_initially_open=reasoning_initially_open,
                    )
                structured_length_failure = _structured_length_failure_reason(
                    request,
                    _chat_response_format_text_from_parsed(parsed),
                    finish_reason,
                )
                if tool_validation.failed:
                    finish_reason_override = tool_validation.failure_reason
                elif structured_failure is not None:
                    finish_reason_override = structured_failure
                elif structured_length_failure is not None:
                    finish_reason_override = structured_length_failure
                elif parsed.tool_calls:
                    finish_reason_override = "tool_calls"
                elif server_stop:
                    finish_reason_override = "stop"
                else:
                    finish_reason_override = None
                finish_details = _chat_finish_details_payload(
                    detail,
                    finish_reason,
                    text,
                    reason_override=finish_reason_override,
                    cache_action=_session_cache_action(request),
                    parsed=parsed,
                    token_counter=getattr(getattr(app.state, "hipengine_llm", None), "count_tokens", None),
                    matched_stop=matched_stop,
                )
                _mark_structured_length_failure(request, structured_length_failure, finish_details)
                _mark_structured_length_phase(request, finish_details)
                _raise_invalid_tool_call_hard_error_if_requested(
                    request,
                    tool_validation,
                    finish_details=finish_details,
                )
                await _maybe_write_agentic_result_replay_artifact(
                    config,
                    raw_request,
                    {
                        "choices": [
                            {
                                "index": index,
                                "finish_reason": finish_reason,
                                "finish_details": finish_details,
                            }
                        ]
                    },
                    engine=getattr(app.state, "hipengine_llm", None),
                )
                logprobs = (
                    _chat_visible_content_logprobs(
                        batch.details[index],
                        text,
                        initially_open=reasoning_initially_open,
                    )
                    if request.logprobs
                    else None
                )
                token_accounting = (
                    _stream_token_accounting(getattr(app.state, "hipengine_llm", None))
                    if include_hipengine
                    else None
                )
                yield chat_role(
                    response_id,
                    created,
                    config.model_id,
                    index=index,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                )
                scheduler_chunks = scheduler_chunks_by_index.get(index, ())
                use_scheduler_logprobs = bool(request.logprobs)
                scheduler_logprob_safe_text = (
                    not use_scheduler_logprobs
                    or _scheduler_chunks_support_chat_logprob_stream(
                        text,
                        scheduler_chunks,
                        initially_open=reasoning_initially_open,
                    )
                )
                scheduler_done_phase = (
                    "structured"
                    if _structured_result_validation(request) and not parsed.tool_calls
                    else "done"
                )
                scheduler_content_phase = "structured" if scheduler_done_phase == "structured" else "answer"
                scheduler_tool_fragments = ()
                if parsed.tool_calls and not request.logprobs:
                    scheduler_tool_fragments = _scheduler_tool_call_argument_fragments(
                        parsed,
                        text,
                        scheduler_chunks,
                    )
                use_scheduler_tool_chunks = (
                    bool(scheduler_tool_fragments)
                    and not tool_validation.failed
                    and structured_failure is None
                    and structured_length_failure is None
                )
                withheld_scheduler_tool_chunks = None
                withheld_tool_chunk_reason = None
                if scheduler_chunks and (tool_validation.failed or raw_parsed.tool_calls):
                    if tool_validation.failed:
                        withheld_tool_chunk_reason = tool_validation.failure_reason
                    elif raw_parsed.tool_calls and not use_scheduler_tool_chunks:
                        withheld_tool_chunk_reason = "unmappable_tool_arguments"
                if withheld_tool_chunk_reason is not None:
                    withheld_scheduler_tool_chunks = _withheld_scheduler_tool_chunks_payload(
                        str(withheld_tool_chunk_reason),
                        raw_text=text,
                        scheduler_chunks=scheduler_chunks,
                    )
                withheld_scheduler_logprob_chunks = None
                if scheduler_chunks and use_scheduler_logprobs and not scheduler_logprob_safe_text:
                    withheld_scheduler_logprob_chunks = _withheld_scheduler_logprob_chunks_payload(
                        "unmappable_logprobs",
                        raw_text=text,
                        scheduler_chunks=scheduler_chunks,
                    )
                final_hipengine = _stream_speculative_mtp_metadata(
                    (batch.generation_shape or {}).get("route", _SPECULATIVE_MTP_DEFAULT_ROUTE),
                    detail,
                    route_decision=(batch.generation_shape or {}).get("route_decision"),
                    mtp_dispatch=batch.mtp_dispatch,
                )
                for payload in (withheld_scheduler_tool_chunks, withheld_scheduler_logprob_chunks):
                    if payload is not None:
                        final_hipengine.update(payload)
                if reasoning_metadata is not None:
                    final_hipengine.update(reasoning_metadata)
                use_scheduler_chunks = (
                    not request.tools
                    and not parsed.tool_calls
                    and not tool_validation.failed
                    and structured_failure is None
                    and structured_length_failure is None
                    and scheduler_logprob_safe_text
                    and _scheduler_chunks_match_completion_text(
                        text,
                        scheduler_chunks,
                        require_logprobs=use_scheduler_logprobs,
                    )
                )
                if use_scheduler_tool_chunks:
                    for event in _chat_stream_scheduler_tool_call_chunks(
                        response_id,
                        created,
                        config.model_id,
                        scheduler_tool_fragments,
                        index=index,
                        finish_details=finish_details,
                        token_accounting=token_accounting,
                        final_stream_chunk=_stream_chunk_from_detail("", detail),
                        include_hipengine=include_hipengine,
                        final_hipengine=final_hipengine or None,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                        kv_pool=(
                            await _kv_pool_stream_payload_async(getattr(app.state, "hipengine_llm", None))
                            if include_hipengine
                            else None
                        ),
                    ):
                        yield event
                elif use_scheduler_chunks:
                    for event in _chat_stream_scheduler_text_chunks(
                        response_id,
                        created,
                        config.model_id,
                        scheduler_chunks,
                        finish_reason,
                        index=index,
                        include_logprobs=use_scheduler_logprobs,
                        content_phase=scheduler_content_phase,
                        reasoning_initially_open=reasoning_initially_open,
                        finish_details=finish_details,
                        token_accounting=token_accounting,
                        include_hipengine=include_hipengine,
                        final_hipengine=final_hipengine or None,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                        kv_pool=(
                            await _kv_pool_stream_payload_async(getattr(app.state, "hipengine_llm", None))
                            if include_hipengine
                            else None
                        ),
                        done_phase=scheduler_done_phase,
                    ):
                        yield event
                else:
                    for event in _chat_stream_parsed(
                        response_id,
                        created,
                        config.model_id,
                        parsed,
                        finish_reason,
                        index=index,
                        logprobs=logprobs,
                        finish_details=finish_details,
                        token_accounting=token_accounting,
                        stream_chunk=_stream_chunk_from_detail("", detail),
                        include_hipengine=include_hipengine,
                        final_hipengine=final_hipengine or None,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                        kv_pool=(
                            await _kv_pool_stream_payload_async(getattr(app.state, "hipengine_llm", None))
                            if include_hipengine
                            else None
                        ),
                        done_phase=scheduler_done_phase,
                    ):
                        yield event
            if _stream_include_usage(request):
                _set_reasoning_usage(
                    batch.usage,
                    getattr(
                        getattr(app.state, "hipengine_llm", None),
                        "count_tokens",
                        None,
                    ),
                    [
                        _split_reasoning(
                            output,
                            initially_open=_reasoning_initially_open_for_prompt(
                                getattr(app.state, "hipengine_llm", None),
                                row_prompt,
                            ),
                        ).reasoning_content
                        for row_prompt, output in zip(prompts, batch.outputs)
                    ],
                    batch.details,
                )
                yield chat_usage(
                    response_id,
                    created,
                    config.model_id,
                    batch.usage,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                    kv_pool=(
                        await _kv_pool_stream_payload_async(getattr(app.state, "hipengine_llm", None))
                        if include_hipengine
                        else None
                    ),
                )
        except Exception as exc:
            error, _ = await failures.report_stream(
                exc,
                endpoint="POST /v1/chat/completions stream",
                requested_model=request.model,
                raw_request=raw_request,
                request_at_fault=not generated,
            )
            yield _chat_stream_error(
                response_id,
                created,
                config.model_id,
                error.message,
                status_code=error.status_code,
                code=error.code,
                param=error.param,
                error_type=error.error_type,
                finish_details=error.finish_details,
                extra=error.extra,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing_metadata,
            )
        yield "data: [DONE]\n\n"

    async def stream_chat_completion(
        prompt: str,
        generation_prompt: PromptInput,
        prepared_thinking: _ThinkingControl | None,
        resident_session_key: str | None,
        request: ChatCompletionRequest,
        control: _RequestControl,
        raw_request: Request,
    ) -> AsyncIterator[str]:
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        include_hipengine = _stream_include_hipengine(request)
        reasoning_metadata = _reasoning_controls_hipengine_block(prepared_thinking)
        stream_started_at = (
            StreamTimingTracker.start()
            if _stream_timing_enabled(include_hipengine, config)
            else time.perf_counter()
        )
        routing_metadata = (
            _routing_response_metadata(
                config,
                requested_model=request.model,
                engine=getattr(app.state, "hipengine_llm", None),
            )
            if include_hipengine
            else None
        )
        try:
            _validate_generation_request(
                config,
                request,
                engine=getattr(app.state, "hipengine_llm", None),
                route_unsupported_grammar=True,
            )
        except OpenAIHTTPError as exc:
            error, _ = await failures.report_stream(
                exc,
                endpoint="POST /v1/chat/completions stream",
                requested_model=request.model,
                raw_request=raw_request,
            )
            yield _chat_stream_error(
                response_id,
                created,
                config.model_id,
                error.message,
                status_code=error.status_code,
                code=error.code,
                param=error.param,
                error_type=error.error_type,
                finish_details=error.finish_details,
                extra=error.extra,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing_metadata,
            )
            yield "data: [DONE]\n\n"
            return
        generated = False
        full_text: list[str] = []
        last_stream_chunk: GenerationStreamChunk | None = None
        splitter_source_chunks: list[_LiveSourceChunk] = []
        splitter_source_offset = 0
        splitter = _ReasoningSplitter(
            initially_open=_reasoning_initially_open_for_prompt(
                getattr(app.state, "hipengine_llm", None),
                generation_prompt,
            )
        )
        target = _model_chat_protocol_target(getattr(app.state, "hipengine_llm", None))
        # Some protocols frame even ordinary text with recipient markers.
        buffer_tool_output = bool(request.tools) or getattr(
            getattr(target, "chat_tool_parser", None), "buffer_chat_stream", False
        )
        live_tool_stream = None
        live_tool_calls: dict[int, _ParsedToolCall] = {}

        def live_tool_events(parts, source_chunk):
            for part in parts:
                events = (
                    [("reasoning_content", -1, "", part.text)]
                    if part.field == "reasoning_content"
                    else live_tool_stream.feed(part.text)
                )
                yield from live_tool_deltas(events, source_chunk)

        def live_tool_deltas(events, source_chunk):
            for field, tool_index, name, fragment in events:
                phase = "tool_call" if field == "tool" else "think" if field == "reasoning_content" else "answer"
                tokens = token_accounting.observe(phase, fragment) if token_accounting is not None else None
                if field == "tool":
                    if name:
                        live_tool_calls[tool_index] = _ParsedToolCall(
                            id=f"call_{uuid.uuid4().hex[:24]}", name=name, arguments="",
                        )
                    call = live_tool_calls[tool_index]
                    live_tool_calls[tool_index] = replace(call, arguments=call.arguments + fragment)
                    yield chat_tool_call(
                        response_id, created, config.model_id, live_tool_calls[tool_index],
                        tool_index=tool_index, argument_chunk=fragment, include_name=bool(name),
                        tokens=tokens, stream_chunk=source_chunk, include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at, routing=routing_metadata,
                    )
                else:
                    yield chat_delta(
                        response_id, created, config.model_id, field, fragment,
                        tokens=tokens, stream_chunk=source_chunk, include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at, routing=routing_metadata, phase=phase,
                    )

        try:
            mtp_dispatch = _MTPDispatch()
            (
                engine,
                sampling,
                dispatch,
                generation_prompt,
            ) = await service.prepare_single_stream(
                request,
                generation_prompt,
                control,
                mtp_dispatch,
                prepared_thinking=prepared_thinking,
                resident_session_key=resident_session_key,
            )
            if include_hipengine:
                routing_metadata = _routing_response_metadata(
                    config,
                    requested_model=request.model,
                    engine=engine,
                )
            token_accounting = _stream_token_accounting(engine) if include_hipengine else None
            constraint = sampling.tool_call_constraint
            if buffer_tool_output and constraint is not None and constraint.envelope == "xml":
                from hipengine.server.tool_stream import XMLToolStream

                live_tool_stream = XMLToolStream(
                    names=constraint.tool_names,
                    string_typed=lambda name, key: _xml_parameter_is_string_typed(
                        request.tools, tool_name=name, key=key,
                    ),
                )
            yield chat_role(
                response_id,
                created,
                config.model_id,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing_metadata,
            )
            literal_stops = _LiteralStopStream(request.stop)
            pending_stream_logprobs: list[TokenLogprob] = []
            async for token in _iterate_with_literal_stops(
                service.submit_single_stream(
                    generation_prompt,
                    sampling,
                    mtp_dispatch,
                    request,
                    dispatch,
                    engine,
                ),
                control,
                literal_stops,
            ):
                # A byte-level tokenizer publishes incomplete UTF-8 as a chunk
                # with no text. Its record still belongs to the character that
                # completes next, so hold it rather than dropping it.
                stream_chunk = _coalesce_stream_logprobs(
                    _coerce_generation_stream_chunk(token), pending_stream_logprobs,
                )
                last_stream_chunk = stream_chunk
                text = stream_chunk.text
                if not text:
                    continue
                if request.logprobs:
                    _validate_stream_logprob_chunk(stream_chunk)
                full_text.append(text)
                if buffer_tool_output:
                    if live_tool_stream is not None:
                        for event in live_tool_events(splitter.feed_parts(text), stream_chunk):
                            yield event
                    continue
                source_start = splitter_source_offset
                source_end = source_start + len(text)
                splitter_source_offset = source_end
                splitter_source_chunks.append(
                    _LiveSourceChunk(
                        source_start=source_start,
                        source_end=source_end,
                        stream_chunk=stream_chunk,
                    )
                )
                for part in splitter.feed_parts(text):
                    phase = "think" if part.field == "reasoning_content" else "answer"
                    phase_stream_chunk = _live_splitter_stream_chunk_for_delta(
                        splitter_source_chunks,
                        stream_chunk,
                        part.text,
                        source_start=part.source_start,
                        source_end=part.source_end,
                        phase=phase,
                    )
                    logprobs = (
                        _chat_stream_logprobs(phase_stream_chunk, part.text)
                        if request.logprobs and part.field == "content"
                        else None
                    )
                    reasoning_logprobs = (
                        _chat_reasoning_stream_logprobs(phase_stream_chunk, part.text)
                        if request.logprobs
                        and include_hipengine
                        and part.field == "reasoning_content"
                        else None
                    )
                    token_payload = (
                        token_accounting.observe(
                            phase,
                            phase_stream_chunk.text,
                            cumulative_tokens=_stream_chunk_generated_token_total(
                                phase_stream_chunk
                            ),
                        )
                        if token_accounting is not None
                        else None
                    )
                    yield chat_delta(
                        response_id,
                        created,
                        config.model_id,
                        part.field,
                        part.text,
                        logprobs=logprobs,
                        reasoning_logprobs=reasoning_logprobs,
                        tokens=token_payload,
                        stream_chunk=phase_stream_chunk,
                        include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                        phase=phase,
                    )
                _trim_live_splitter_source_chunks(
                    splitter_source_chunks,
                    min_source_start=splitter.pending_source_start,
                )
            if live_tool_stream is not None:
                for event in live_tool_events(splitter.finish_parts(), last_stream_chunk):
                    yield event
            if not buffer_tool_output:
                for part in splitter.finish_parts():
                    phase = "think" if part.field == "reasoning_content" else "answer"
                    finish_stream_chunk = _live_splitter_stream_chunk_for_delta(
                        splitter_source_chunks,
                        last_stream_chunk,
                        part.text,
                        source_start=part.source_start,
                        source_end=part.source_end,
                        phase=phase,
                    )
                    logprobs = (
                        _chat_stream_logprobs(finish_stream_chunk, part.text)
                        if request.logprobs and part.field == "content" and finish_stream_chunk is not None
                        else None
                    )
                    reasoning_logprobs = (
                        _chat_reasoning_stream_logprobs(finish_stream_chunk, part.text)
                        if request.logprobs
                        and include_hipengine
                        and part.field == "reasoning_content"
                        and finish_stream_chunk is not None
                        else None
                    )
                    token_payload = (
                        token_accounting.observe(
                            phase,
                            finish_stream_chunk.text,
                            cumulative_tokens=_stream_chunk_generated_token_total(
                                finish_stream_chunk
                            ),
                        )
                        if token_accounting is not None and finish_stream_chunk is not None
                        else token_accounting.observe(phase, part.text)
                        if token_accounting is not None
                        else None
                    )
                    yield chat_delta(
                        response_id,
                        created,
                        config.model_id,
                        part.field,
                        part.text,
                        logprobs=logprobs,
                        reasoning_logprobs=reasoning_logprobs,
                        tokens=token_payload,
                        stream_chunk=finish_stream_chunk,
                        include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                        phase=phase,
                    )
            generated = True
            raw_text = literal_stops.raw_text if literal_stops.stops else "".join(full_text)
            text, finish_reason, matched_stop = _apply_stop(raw_text, request.stop)
            server_stop = literal_stops.matched
            done_stream_chunk = _literal_stop_terminal_chunk(last_stream_chunk, server_stop)
            backend_detail = _output_from_stream_chunk(done_stream_chunk, raw_text)
            finish_reason = _finish_reason_for_output(backend_detail, finish_reason, server_stop=server_stop)
            usage = _usage(
                engine,
                (generation_prompt,),
                [text],
                details=None if backend_detail is None else (backend_detail,),
                prefer_telemetry_counts=True,
            )
            _set_reasoning_usage(
                usage,
                getattr(engine, "count_tokens", None),
                [
                    _split_reasoning(
                        text,
                        initially_open=_reasoning_initially_open_for_prompt(
                            engine, generation_prompt
                        ),
                    ).reasoning_content
                ],
                (backend_detail,),
            )
            failures.outcome(raw_request).answered(usage)
            if config.info:
                _log_request_info(
                    config=config,
                    request=request,
                    usage=usage,
                    timing=_stream_timing_summary(
                        stream_started_at,
                        usage=usage,
                        backend_timing=stream_chunk_backend_timing(last_stream_chunk),
                    ),
                    kv_pool=await _kv_pool_stream_payload_async(engine),
                    kv_request_bytes=_telemetry_kv_request_bytes(
                        None if last_stream_chunk is None else last_stream_chunk.telemetry
                    ),
                )
            cache_action = _session_cache_action(request)
            final_tokens = (
                stream_usage_token_payload(usage, token_accounting)
                if include_hipengine and token_accounting is not None
                else None
            )
            final_kv_pool = await _kv_pool_stream_payload_async(engine) if include_hipengine else None
            if buffer_tool_output:
                parsed = _parse_chat_tool_calls_for_engine(
                    engine,
                    text,
                    tools=request.tools,
                    reasoning_initially_open=_reasoning_initially_open_for_prompt(engine,generation_prompt),
                    allow_bare_json_tools=not _structured_result_validation(request),
                )
                tool_validation = _validate_chat_tool_result(request, parsed, text)
                parsed = replace(
                    tool_validation.parsed,
                    reasoning_initially_open=_reasoning_initially_open_for_prompt(
                        engine,
                        generation_prompt,
                    ),
                )
                stream_finish_reason = "stop" if tool_validation.failed else "tool_calls" if parsed.tool_calls else finish_reason
                finish_details = _chat_finish_details_payload(
                    backend_detail,
                    stream_finish_reason,
                    text,
                    reason_override=tool_validation.failure_reason if tool_validation.failed else None,
                    cache_action=cache_action,
                    parsed=parsed,
                    token_counter=getattr(engine, "count_tokens", None),
                    matched_stop=matched_stop,
                )
                _mark_structured_length_phase(request, finish_details)
                hard_error = _invalid_tool_call_hard_error(
                    request,
                    tool_validation,
                    finish_details=finish_details,
                )
                live_tool_mismatch = False
                if live_tool_stream is not None and (not live_tool_stream.buffered or live_tool_calls):
                    try:
                        final_calls = parsed.tool_calls[:len(live_tool_calls)] if live_tool_stream.buffered else parsed.tool_calls
                        live_tool_mismatch = (
                            (not live_tool_stream.buffered and live_tool_stream.state != "text")
                            or [(call.name, json.loads(call.arguments)) for call in live_tool_calls.values()]
                            != [(call.name, json.loads(call.arguments)) for call in final_calls]
                        )
                    except ValueError:
                        live_tool_mismatch = True
                if live_tool_stream is not None and (not live_tool_stream.buffered or live_tool_calls) and (tool_validation.failed or live_tool_mismatch):
                    # A partially streamed call must never end as a successful empty
                    # response. Clients may execute it only after tool_calls finish.
                    _LOGGER.warning("Tool stream validation failed: parser_failed=%s stream_state=%s streamed_calls=%d parsed_calls=%d",
                                    tool_validation.failed, live_tool_stream.state,
                                    len(live_tool_calls), len(parsed.tool_calls))
                    hard_error = OpenAIHTTPError(
                        400, "generated tool call failed validation",
                        code=tool_validation.failure_reason or "invalid_tool_call",
                        param="tool_calls", finish_details=finish_details,
                    )
                if hard_error is not None:
                    failures.outcome(raw_request).failed(hard_error)
                    _log_stream_failure(
                        "POST /v1/chat/completions stream",
                        status_code=hard_error.status_code,
                        code=hard_error.code,
                        param=hard_error.param,
                        message=hard_error.message,
                    )
                    await _maybe_write_stream_error_replay_artifact(
                        config,
                        raw_request,
                        message=hard_error.message,
                        status_code=hard_error.status_code,
                        code=hard_error.code,
                        param=hard_error.param,
                        error_type=hard_error.error_type,
                        finish_details=hard_error.finish_details,
                        extra=hard_error.extra,
                        engine=engine,
                        generated_text_chunks=full_text,
                    )
                    yield _chat_stream_error(
                        response_id,
                        created,
                        config.model_id,
                        hard_error.message,
                        status_code=hard_error.status_code,
                        code=hard_error.code,
                        param=hard_error.param,
                        error_type=hard_error.error_type,
                        finish_details=hard_error.finish_details,
                        extra=hard_error.extra,
                        include_hipengine=include_hipengine,
                        stream_started_at=stream_started_at,
                        routing=routing_metadata,
                    )
                    yield "data: [DONE]\n\n"
                    return
                await _maybe_write_agentic_result_replay_artifact(
                    config,
                    raw_request,
                    {
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": stream_finish_reason,
                                "finish_details": finish_details,
                            }
                        ]
                    },
                    engine=engine,
                )
                tool_index_offset = 0
                if live_tool_stream is not None:
                    if live_tool_stream.buffered:
                        tool_index_offset = len(live_tool_calls)
                        split = _split_reasoning(parsed.text, initially_open=parsed.reasoning_initially_open)
                        remainder = split.content.removeprefix(live_tool_stream.content)
                        if split.content.strip() == live_tool_stream.content.strip():
                            remainder = ""
                        parsed = replace(
                            parsed, text=remainder,
                            tool_calls=parsed.tool_calls[tool_index_offset:],
                            reasoning_initially_open=False,
                        )
                    else:
                        for event in live_tool_deltas(live_tool_stream.finish(), last_stream_chunk):
                            yield event
                        # Content and argument fragments already reached the client.
                        parsed = replace(parsed, text="", tool_calls=(), reasoning_initially_open=False)
                for event in _chat_stream_parsed(
                    response_id,
                    created,
                    config.model_id,
                    parsed,
                    stream_finish_reason,
                    tool_index_offset=tool_index_offset,
                    finish_details=finish_details,
                    done_tokens=final_tokens,
                    token_accounting=token_accounting,
                    stream_chunk=done_stream_chunk,
                    include_hipengine=include_hipengine,
                    final_hipengine=_merge_hipengine_metadata(
                        _stream_speculative_mtp_metadata(
                            dispatch.route,
                            backend_detail,
                            route_decision=dispatch.decision,
                            mtp_dispatch=mtp_dispatch,
                        ),
                        reasoning_metadata,
                    ),
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                    kv_pool=final_kv_pool,
                ):
                    yield event
            else:
                yield _chat_stream_done(
                    response_id,
                    created,
                    config.model_id,
                    finish_reason,
                    finish_details=_chat_finish_details_payload(
                        backend_detail,
                        finish_reason,
                        text,
                        cache_action=cache_action,
                        matched_stop=matched_stop,
                    ),
                    tokens=final_tokens,
                    stream_chunk=done_stream_chunk,
                    include_hipengine=include_hipengine,
                    extra_hipengine=_merge_hipengine_metadata(
                        _stream_speculative_mtp_metadata(
                            dispatch.route,
                            backend_detail,
                            route_decision=dispatch.decision,
                            mtp_dispatch=mtp_dispatch,
                        ),
                        reasoning_metadata,
                    ),
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                    kv_pool=final_kv_pool,
                )
            if _stream_include_usage(request):
                yield chat_usage(
                    response_id,
                    created,
                    config.model_id,
                    usage,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                    kv_pool=final_kv_pool,
                )
            yield "data: [DONE]\n\n"
        except Exception as exc:
            error, partial_usage = await failures.report_stream(
                exc,
                endpoint="POST /v1/chat/completions stream",
                requested_model=request.model,
                raw_request=raw_request,
                request_at_fault=not generated,
            )
            if partial_usage and _stream_include_usage(request):
                # A cancelled stream still reports what it delivered, so a client
                # can detect the truncation and account for the tokens it saw.
                yield chat_usage(
                    response_id,
                    created,
                    config.model_id,
                    _usage(
                        getattr(app.state, "hipengine_llm", None),
                        (generation_prompt,),
                        ("".join(full_text),),
                    ),
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing_metadata,
                )
            yield _chat_stream_error(
                response_id,
                created,
                config.model_id,
                error.message,
                status_code=error.status_code,
                code=error.code,
                param=error.param,
                error_type=error.error_type,
                finish_details=error.finish_details,
                extra=error.extra,
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing_metadata,
            )
            yield "data: [DONE]\n\n"

    return app
