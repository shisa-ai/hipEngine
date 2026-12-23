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
import os
import signal
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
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
    GenerationCancellationToken,
    GenerationCancelled,
    GenerationStreamChunk,
    NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES,
    PromptInput,
    TokenLogprob,
)
from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.runtime.memory_admission import MemoryAdmissionRefused
from hipengine.server.admission import (
    _chat_live_many_streaming_allowed,
    _context_fit_payload,
    _engine_supports_stream_logprobs,
    _unsupported_agentic_request_param,
    _validate_context_budget,
    _validate_generation_request,
    _validate_model,
)
from hipengine.server.batcher import (
    _GeneratedBatch,
    _GenerationBatcher,
    _QueuedBatchResult,
    _queue_generation_shape,
)
from hipengine.server.capability_report import (
    _admission_capability,
    _choice_telemetry_capability,
    _decode_capability_summary,
    _grammar_capability,
    _known_unsupported_fields,
    _model_capability_summary,
    _multimodal_capability,
    _parallelism_capability,
    _probe_decode_telemetry,
    _reasoning_controls_capability,
    _scheduler_fairness_capability,
    _session_commit_policy_capability,
    _session_continuation_capability,
    _session_metadata_capability,
    _structured_outputs_capability,
    _tools_capability,
)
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
    _render_prepared_chat_prompt_for_request,
)
from hipengine.server.chat_sessions import ChatSessionStore, SessionStateError
from hipengine.server.config import (
    ServerConfig,
    _CONTINUATION_TTL_SECONDS,
    _GGUF_DEFAULT_AR_MAX_ACTIVE_REQUESTS,
    _LOGGER,
    _chat_default_max_tokens_label,
    _env_flag,
    _gguf_mtp_batch_route_max_active_requests,
    _loaded_engine,
    _model_chat_protocol_target,
    _resolved_generation_surfaces,
    _served_generation_surfaces,
    _server_execution_profile,
    _server_model_identity,
    _server_model_uses_gguf,
    _startup_generation_surfaces,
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
    _session_context_overflow_policy,
    _session_id,
    _validate_continuation_resume_request,
    _validate_session_request,
)
from hipengine.server.diagnostics import (
    _ChatContextRender,
    _chat_request_from_diagnostic,
    _context_policy_session_prefix_payload,
    _diagnostic_session_payload,
    _diagnostic_thinking_budget_payload,
)
from hipengine.server.engine_calls import (
    _backend_generation_group_shape,
    _backend_scheduler_token_chunks,
    _coalesce_stream_logprobs,
    _coerce_generation_output,
    _coerce_generation_stream_chunk,
    _generate_detailed,
    _output_from_stream_chunk,
    _row_seeds_for_request,
    _stream_chunk_from_detail,
    _validate_logprob_details,
)
from hipengine.server.engine_probes import (
    _engine_speculative_mtp_serving_capability,
    _engine_supports_controlled_streaming,
    _engine_supports_speculative_mtp,
    _engine_supports_stream_many,
    _kv_capability_provenance,
)
from hipengine.server.error_payloads import (
    _deadline_exceeded_error,
    _error_payload,
    _error_taxonomy_manifest,
    _failure_http_error,
    _format_validation_error,
    _generation_failure_http_error,
    _speculation_refused_http_error,
    _record_openai_error,
    _request_cancelled_error,
    _resident_prepare_guidance,
    _resident_prepare_http_error,
    _retry_headers,
    _routing_rejection_metadata,
    _routing_response_metadata,
    _validation_error_param,
)
from hipengine.server.errors import OpenAIHTTPError, SpeculationRefused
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
from hipengine.server.model_lifecycle import ModelBuildSpec, ModelLifecycle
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
    _count_tokens_for_admission,
    _count_tokens_strict,
    _detokenize_ids,
    _expand_prompts_for_n,
    _normalize_prompts,
    _prepare_prompt_input_async,
    _prepare_prompt_inputs_async,
    _prompt_token_count,
    _reported_prompt_token_count,
    _request_completion_cap,
    _request_logprobs_enabled,
    _request_max_tokens,
    _request_n,
    _request_top_logprobs,
    _tokenize_text,
    _tokenizer_capability_flags,
    _tokenizer_compatibility_metadata,
    _with_admission_prepare_ms,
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
from hipengine.server.ready_file import clear_ready_file, publish_ready_file
from hipengine.server.replay import (
    _maybe_write_agentic_result_replay_artifact,
    _maybe_write_replay_artifact,
    _maybe_write_stream_error_replay_artifact,
    _sha256_text,
)
from hipengine.server.request_control import (
    _RequestControl,
    _await_with_request_control,
    _deadline_detail_from_outputs,
    _iterate_with_request_control,
    _raise_for_request_control,
    _request_control,
    _request_outcome,
    _RequestOutcome,
)
from hipengine.server.request_log import (
    _DebugPayloadMiddleware,
    _effective_hipengine_env,
    _generation_output_kv_request_bytes,
    _generation_output_timing,
    _log_request_failure,
    _log_request_info,
    _log_stream_failure,
    _request_target,
    _stream_timing_enabled,
    _stream_timing_summary,
    _telemetry_kv_request_bytes,
)
from hipengine.server.request_sampling import (
    _grammar_sampling_spec,
    _json_object_close_forcing_for_phase,
    _no_tool_sampling_suppress_token_ids,
    _reasoning_off_suppress_token_ids,
    _request_eos_token_id,
    _required_tool_sampling_forced_prefix,
    _stop_tokens_from_stop,
    _thinking_budget_sampling_kwargs,
    _tool_call_sampling_constraint,
    _tool_call_sequence_completion_token_sequences,
)
from hipengine.server.request_vocabulary import (
    _LOGPROB_OMISSION_REASON,
    _PROMPT_LOGPROB_OMISSION_REASON,
    _SESSION_CONTEXT_OVERFLOW_POLICIES,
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
from hipengine.server.speculation_intent import SpeculationIntent, _speculation_intent
from hipengine.server.speculation_report import (
    _mtp_response_summary,
    _speculative_mtp_capability,
    _speculative_provider_capability,
)
from hipengine.server.speculation_routing import (
    _DispatchRoute,
    _MTPCircuitBreaker,
    _MTPDispatch,
    _SPECULATIVE_MTP_AUTO_ROUTE,
    _SPECULATIVE_MTP_BATCH_ROUTE,
    _SPECULATIVE_MTP_DEFAULT_ROUTE,
    _SPECULATIVE_PROVIDER_ROUTE,
    _generation_route_for_request,
    _prepared_stream_dispatch,
    _resolve_realized_generation_route,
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
    StartupFailure,
    _ReadinessState,
    _STARTUP_MTP_SMOKE_MAX_TOKENS,
    _device_memory_snapshot,
    _format_bytes,
    _kv_capacity_estimate_payload,
    _log_effective_mtp_config,
    _log_kv_capacity_summary,
    _log_pending_mtp_config,
    _log_pretty_startup_summary,
    _log_startup_memory_summary,
    _prepared_context_tokens,
    _record_startup_memory_snapshot,
    _selected_device_payload,
    _show_model_load_progress,
    _startup_free_memory_guard,
    _startup_max_prompt_tokens,
    _startup_memory_summary,
    _startup_mtp_smoke_prompt,
    _startup_probe_width_reduction,
    _warmup_realized_route,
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
from hipengine.server.thinking import _ThinkingControl, _request_thinking_control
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
    session_lock = asyncio.Lock()
    session_store = ChatSessionStore(
        max_sessions=config.max_chat_sessions,
        continuation_ttl_seconds=_CONTINUATION_TTL_SECONDS,
        retry_after_seconds=config.queue_retry_after_seconds,
    )
    app.state.hipengine_continuations = session_store.continuations
    app.state.hipengine_continuation_ttl_seconds = session_store.continuation_ttl_seconds
    app.state.hipengine_chat_sessions = session_store.sessions
    app.state.hipengine_chat_session_pending = session_store.pending

    def route_rejection_extra(
        *,
        requested_model: str | None,
        reason: str,
        engine: Any | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "hipengine": {
                "routing": _routing_rejection_metadata(
                    config,
                    requested_model=requested_model,
                    reason=reason,
                    engine=getattr(app.state, "hipengine_llm", None) if engine is None else engine,
                    details=details,
                )
            }
        }

    def request_outcome(raw_request: Request) -> _RequestOutcome:
        return _request_outcome(raw_request, app.state.hipengine_server_metrics)

    def failure_answer_kwargs(requested_model: str | None) -> dict[str, Any]:
        return {
            "retry_after_seconds": config.queue_retry_after_seconds,
            "busy_extra": lambda: route_rejection_extra(
                requested_model=requested_model,
                reason="engine_busy",
                details={
                    "overload_source": "generation_queue_cap",
                    "max_queued_requests": config.max_queued_requests,
                },
            ),
        }

    def failure_http_error(exc: BaseException) -> OpenAIHTTPError | None:
        return _failure_http_error(exc, **failure_answer_kwargs(None))

    def generation_failure_http_error(
        exc: BaseException, *, requested_model: str | None, request_at_fault: bool = True,
    ) -> OpenAIHTTPError:
        """The answer for a generation that failed, logging one nobody typed."""

        error = _generation_failure_http_error(
            exc, request_at_fault=request_at_fault, **failure_answer_kwargs(requested_model)
        )
        if error.code == "generation_failed":
            _LOGGER.error("GENERATION_FAILED: %s", type(exc).__name__, exc_info=exc)
        return error

    def session_state_http_error(exc: SessionStateError) -> OpenAIHTTPError:
        extra = None
        if exc.details is not None:
            extra = route_rejection_extra(
                requested_model=exc.requested_model,
                reason="engine_busy",
                details=exc.details,
            )
        http_exc = OpenAIHTTPError(
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
            extra=extra,
            headers=exc.headers,
        )
        if exc.record_rejection:
            _record_openai_error(app.state.hipengine_server_metrics, http_exc)
        return http_exc

    def snapshot_tokenizer_metadata() -> dict[str, Any]:
        return _tokenizer_compatibility_metadata(getattr(app.state, "hipengine_llm", None))

    def current_tokenizer_metadata() -> dict[str, Any] | None:
        engine = getattr(app.state, "hipengine_llm", None)
        if engine is None:
            return None
        return _tokenizer_compatibility_metadata(engine)

    async def commit_chat_session_error(
        request: ChatCompletionRequest,
        *,
        request_messages: Sequence[ChatMessage | Mapping[str, Any]],
        exc: OpenAIHTTPError,
    ) -> None:
        if not isinstance(exc.finish_details, Mapping):
            return
        requested_cache_action = _session_cache_action(request)
        effective_cache_action = _effective_session_cache_action(
            requested_cache_action,
            exc.finish_details,
        )
        if effective_cache_action != "append_prompt_only":
            return
        exc.finish_details = {**dict(exc.finish_details), "cache_action": effective_cache_action}
        await session_store.commit(
            _session_id(request),
            cache_action=effective_cache_action,
            request_messages=request_messages,
            raw_output="",
            visible_message={"role": "assistant", "content": ""},
        )

    def chat_context_fit_payload(
        chat_request: ChatCompletionRequest,
        prompt: PromptInput,
        engine: Any,
    ) -> dict[str, Any]:
        max_context = effective_max_context_tokens(engine)
        max_tokens = _request_max_tokens(
            chat_request,
            (prompt,),
            engine,
            max_context,
            chat_default_max_tokens=config.chat_default_max_tokens,
        )
        return _context_fit_payload(
            prompt_tokens=_prompt_token_count(engine, prompt),
            max_context_tokens=max_context,
            max_tokens=max_tokens,
        )

    async def chat_context_candidate(
        request: ChatCompletionRequest,
        prefix_messages: Sequence[Mapping[str, Any]],
        engine: Any,
    ) -> tuple[ChatCompletionRequest, str, PromptInput, _ThinkingControl]:
        render_request = request
        if prefix_messages:
            render_request = _chat_request_with_messages(
                request,
                (*prefix_messages, *request.messages),
            )
        # Rendering, tokenizing, and the thinking-budget context checks inside all
        # issue engine control commands, so the whole candidate runs on a worker
        # thread: a wait on the event loop thread would stall every other request's
        # SSE stream for as long as the engine's driver thread is busy.
        prompt, thinking, prepared_prompt = await asyncio.to_thread(
            _render_prepared_chat_prompt_for_request,
            render_request,
            chat_default_max_tokens=config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=effective_max_context_tokens(engine),
        )
        return render_request, prompt, prepared_prompt, thinking

    async def render_chat_context_for_request(
        request: ChatCompletionRequest,
        engine: Any,
        *,
        apply_context_policy: bool,
    ) -> _ChatContextRender:
        prefix_messages = await session_store.prefix_messages(_session_id(request))
        render_request, prompt, prepared_prompt, thinking = (
            await chat_context_candidate(
                request,
                prefix_messages,
                engine,
            )
        )
        effective_prefix = prefix_messages
        session_payload = _diagnostic_session_payload(request, effective_prefix)
        fit_context_extra = None if session_payload is None else {"session": session_payload}
        reset_session = False
        commit_base_messages = None
        policy = _session_context_overflow_policy(request)
        if (
            apply_context_policy
            and policy in {"auto_clear_transient", "new_session", "truncate_oldest_visible"}
            and session_payload is not None
        ):
            dropped_message_count = 0
            if (
                policy != "auto_clear_transient"
                and prefix_messages
                and effective_max_context_tokens(engine) is not None
            ):
                prefixed_fit = await asyncio.to_thread(
                    chat_context_fit_payload,
                    render_request,
                    prepared_prompt,
                    engine,
                )
                if not prefixed_fit["fits"]:
                    candidate_drop_counts = (
                        (len(prefix_messages),)
                        if policy == "new_session"
                        else tuple(range(1, len(prefix_messages) + 1))
                    )
                    for drop_count in candidate_drop_counts:
                        candidate_prefix = prefix_messages[drop_count:]
                        try:
                            (
                                candidate_request,
                                candidate_prompt,
                                candidate_prepared_prompt,
                                candidate_thinking,
                            ) = await chat_context_candidate(
                                request,
                                candidate_prefix,
                                engine,
                            )
                        except OpenAIHTTPError:
                            continue
                        candidate_fit = await asyncio.to_thread(
                            chat_context_fit_payload,
                            candidate_request,
                            candidate_prepared_prompt,
                            engine,
                        )
                        if candidate_fit["fits"]:
                            prompt = candidate_prompt
                            prepared_prompt = candidate_prepared_prompt
                            thinking = candidate_thinking
                            render_request = candidate_request
                            effective_prefix = candidate_prefix
                            dropped_message_count = drop_count
                            reset_session = policy == "new_session"
                            commit_base_messages = tuple(dict(item) for item in candidate_prefix)
                            session_payload = _diagnostic_session_payload(request, effective_prefix)
                            break
            policy_extra = _context_policy_session_prefix_payload(
                request,
                session_id=_session_id(request),
                clear_policy=policy,
                dropped_message_count=dropped_message_count,
                kept_prefix_message_count=len(effective_prefix),
                reset=reset_session,
            )
            fit_context_extra = {"session": session_payload, **policy_extra}
        return _ChatContextRender(
            prompt=prompt,
            render_request=render_request,
            prefix_messages=tuple(dict(item) for item in effective_prefix),
            prepared_prompt=prepared_prompt,
            thinking=thinking,
            session_payload=session_payload,
            fit_context_extra=fit_context_extra,
            reset_session_on_commit=reset_session,
            commit_base_messages=commit_base_messages,
        )

    async def diagnostic_render_for_request(
        request: TokenDiagnosticRequest,
        engine: Any,
        *,
        apply_context_policy: bool = False,
    ) -> dict[str, Any]:
        has_text = request.text is not None
        has_messages = request.messages is not None
        if has_text == has_messages:
            raise OpenAIHTTPError(
                400,
                "provide exactly one of text or messages",
                code="invalid_request",
                param="text",
            )
        if has_text:
            if request.session is not None:
                raise OpenAIHTTPError(
                    400,
                    "session diagnostics are only supported for chat messages",
                    code="unsupported_parameter",
                    param="session",
                )
            return {
                "text": str(request.text),
                "input_type": "text",
                "chat_request": None,
                "session": None,
            }
        chat_request = _chat_request_from_diagnostic(config, request)
        _validate_session_request(chat_request)
        unsupported_param = _unsupported_agentic_request_param(
            chat_request,
            engine=engine,
        )
        if unsupported_param is not None:
            raise OpenAIHTTPError(
                400,
                f"{unsupported_param} is not supported by this server",
                code="unsupported_parameter",
                param=unsupported_param,
            )
        rendered = await render_chat_context_for_request(
            chat_request,
            engine,
            apply_context_policy=apply_context_policy,
        )
        return {
            "text": rendered.prompt,
            "input_type": "chat",
            "chat_request": rendered.render_request,
            "session": rendered.session_payload,
            "fit_context_extra": rendered.fit_context_extra,
        }

    mtp_circuit_breaker = _MTPCircuitBreaker()
    app.state.hipengine_mtp_circuit_breaker = mtp_circuit_breaker

    mtp_effective_state_logged = False

    def log_effective_mtp_once(engine: Any) -> None:
        """Emit the resolved MTP state once, the first time an engine resolves.

        Exactly one line states the effective state per process: whichever call
        first sees a prepared generator emits it, and later calls stay silent so
        a request never repeats what the model load already reported.
        """

        nonlocal mtp_effective_state_logged
        if mtp_effective_state_logged:
            return
        if _log_effective_mtp_config(config, engine=engine):
            mtp_effective_state_logged = True

    model_lifecycle = ModelLifecycle(
        mtp_circuit_breaker=mtp_circuit_breaker,
        log_effective_mtp=log_effective_mtp_once,
        shutdown_grace_seconds=config.shutdown_grace_seconds,
    )
    model_build_spec = ModelBuildSpec(
        model=config.model,
        backend=config.backend,
        quant=config.quant,
        execution_profile=config.execution_profile,
        ar_packed_decode=config.ar_packed_decode,
        ar_stream_decode=config.ar_stream_decode,
        max_active_requests=config.max_active_requests,
        max_sequence_length=config.max_context_tokens,
        dms=config.dms,
        prefix_cache=prefix_cache_mode,
        speculative_mtp_serving=config.speculative_mtp_serving,
        speculative_provider=config.speculative_provider,
        draft_model=config.draft_model,
        speculative_candidate_budget=config.speculative_candidate_budget,
        mtp_hot_vocab=config.mtp_hot_vocab,
        kv_storage=config.kv_storage,
        dms_metadata_path=config.dms_metadata_path,
        kv_scale_dtype=config.kv_scale_dtype,
        kv_scale_granularity=config.kv_scale_granularity,
        vision_model=config.vision_model,
        vae_model=config.vae_model,
    )

    def get_llm() -> Any:
        if app.state.hipengine_llm is None:
            engine = model_lifecycle.build_engine(model_build_spec, LLM)
            app.state.hipengine_llm = engine
            model_lifecycle.attach_engine(
                app.state.hipengine_llm,
                newly_built=True,
                readiness=app.state.hipengine_readiness,
            )
        else:
            model_lifecycle.attach_engine(
                app.state.hipengine_llm,
                newly_built=False,
                readiness=app.state.hipengine_readiness,
            )
        return app.state.hipengine_llm

    generation_batcher = _GenerationBatcher(
        engine_factory=get_llm,
        batch_window_seconds=float(config.generation_batch_window_ms) / 1000.0,
        max_queue_size=config.max_queued_requests,
        max_active_requests=config.max_active_requests,
        route_max_active_requests={
            **(
                {_SPECULATIVE_PROVIDER_ROUTE: 1}
                if config.speculative_provider is not None
                else {}
            ),
            **(
                {
                    _SPECULATIVE_MTP_DEFAULT_ROUTE: _GGUF_DEFAULT_AR_MAX_ACTIVE_REQUESTS,
                    _SPECULATIVE_MTP_BATCH_ROUTE: (
                        _gguf_mtp_batch_route_max_active_requests(config, llm)
                    ),
                    _SPECULATIVE_MTP_AUTO_ROUTE: _GGUF_DEFAULT_AR_MAX_ACTIVE_REQUESTS,
                }
                if _server_model_uses_gguf(config, llm)
                else {}
            ),
        },
        stream_queue_max_chunks=config.stream_queue_max_chunks,
        mtp_circuit_breaker=mtp_circuit_breaker,
    )
    app.state.hipengine_generation_batcher = generation_batcher

    def configured_max_context_tokens() -> int | None:
        if config.max_context_tokens is None:
            return None
        return max(1, int(config.max_context_tokens))

    def effective_max_context_tokens(engine: Any) -> int | None:
        configured = configured_max_context_tokens()
        if configured is not None:
            return configured
        cached = getattr(app.state, "hipengine_effective_max_context_tokens", None)
        if cached is not None:
            return max(1, int(cached))
        prepared = _prepared_context_tokens(engine)
        if prepared is not None:
            app.state.hipengine_effective_max_context_tokens = prepared
            return prepared
        return None

    def preparation_sampling(request: CompletionRequest | ChatCompletionRequest | None = None) -> SamplingParams:
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            kv_storage=(request.kv_storage if request is not None and request.kv_storage else config.kv_storage),
            kv_scale_dtype=(
                request.kv_scale_dtype if request is not None and request.kv_scale_dtype else config.kv_scale_dtype
            ),
            kv_scale_granularity=(
                request.kv_scale_granularity
                if request is not None and request.kv_scale_granularity
                else config.kv_scale_granularity
            ),
        )

    async def ensure_resident_context(
        engine: Any,
        sampling: SamplingParams,
        *,
        phase: str,
    ) -> int | None:
        requested_context = configured_max_context_tokens()
        prepared = _prepared_context_tokens(engine)
        if prepared is not None and (requested_context is None or prepared >= requested_context):
            app.state.hipengine_effective_max_context_tokens = prepared
            log_effective_mtp_once(engine)
            return effective_max_context_tokens(engine)
        preparer = getattr(engine, "prepare", None)
        if not callable(preparer):
            return effective_max_context_tokens(engine)
        prepare_started = time.perf_counter()
        prepare_memory_start = _device_memory_snapshot()
        model_size = None
        try:
            model_size = Path(config.model).stat().st_size
        except OSError:
            pass
        prepare_task: asyncio.Task | None = None
        previous_sigint = None
        try:
            prepare_task = asyncio.create_task(
                asyncio.to_thread(
                    preparer,
                    max_sequence_length=requested_context,
                    sampling_params=sampling,
                )
            )
            if threading.current_thread() is threading.main_thread():
                loop = asyncio.get_running_loop()
                previous_sigint = signal.getsignal(signal.SIGINT)

                def interrupt_startup(signum, frame) -> None:
                    del frame
                    loop.call_soon_threadsafe(prepare_task.cancel)
                    if callable(previous_sigint):
                        previous_sigint(signum, None)

                signal.signal(signal.SIGINT, interrupt_startup)
            while not prepare_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(prepare_task), timeout=10.0)
                except asyncio.TimeoutError:
                    live_memory = _device_memory_snapshot()
                    _show_model_load_progress(
                        config.model,
                        model_size=model_size,
                        start_memory=prepare_memory_start,
                        live_memory=live_memory,
                        interactive=sys.stderr.isatty() and "NO_COLOR" not in os.environ,
                    )
            prepared_result = await prepare_task
        except asyncio.CancelledError:
            if prepare_task is not None and not prepare_task.done():
                prepare_task.cancel()
            _LOGGER.warning(
                "MODEL_LOAD: startup cancelled during %s after %.1fs",
                phase,
                time.perf_counter() - prepare_started,
            )
            raise
        except MemoryAdmissionRefused:
            # A priced overload refusal is a capacity answer with its own error
            # code, not an operator misconfiguration: it is raised before any
            # allocation, and the same request fits once consumers shrink.
            raise
        except MemoryError as exc:
            guidance = (
                "Try a lower --max-context-tokens or --kv-storage int8_per_token_head."
            )
            _LOGGER.error(
                "hipEngine %s failed to allocate resident KV cache: %s. %s",
                phase,
                exc,
                guidance,
            )
            raise ResidentPreparationError(str(exc)) from exc
        except ResidentPreparationError as exc:
            _LOGGER.error(
                "hipEngine %s failed to prepare resident session/KV cache: %s. %s",
                phase,
                exc,
                _resident_prepare_guidance(exc.__cause__ or exc),
            )
            raise
        except Exception as exc:
            # Log the remedy the operator would need, but do not relabel the
            # fault. A closed service, an admission refusal, or an unexpected
            # server fault each has its own public error code, and wrapping
            # them all as a resident-preparation refusal hides that code from
            # the client. Only a refusal the prepare layer raises as
            # ``ResidentPreparationError`` is a resident-preparation failure.
            _LOGGER.error(
                "hipEngine %s failed to prepare resident session/KV cache: %s. %s",
                phase,
                exc,
                _resident_prepare_guidance(exc),
            )
            raise
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
            if prepare_memory_start is not None and sys.stderr.isatty():
                print(file=sys.stderr)
        if prepared_result is not None:
            app.state.hipengine_effective_max_context_tokens = max(1, int(prepared_result))
        else:
            prepared = _prepared_context_tokens(engine)
            if prepared is not None:
                app.state.hipengine_effective_max_context_tokens = prepared
        effective = effective_max_context_tokens(engine)
        _LOGGER.info(
            "LOAD_TIMING: phase=%s resident_prepare_s=%.3f max_context_tokens=%s",
            phase,
            time.perf_counter() - prepare_started,
            "unknown" if effective is None else str(effective),
        )
        # Reports the resolved context, the KV policy, and the capacity headroom
        # on the logger the server already configures, so an automatic context
        # selection is visible without extra flags.
        _log_kv_capacity_summary(engine)
        # The generator is prepared by now, so the MTP route is resolvable: this
        # is where eager startup and the first lazy request report it.
        log_effective_mtp_once(engine)
        return effective

    def mark_startup_failed(
        readiness: _ReadinessState,
        exc: BaseException,
        *,
        startup_started: float,
        stage: str,
        guidance: str,
        timings: Mapping[str, float | None] | None = None,
        warmup_complete: bool = False,
    ) -> None:
        readiness.ready = False
        readiness.status = "error"
        readiness.model_loaded = app.state.hipengine_llm is not None
        readiness.warmup_complete = bool(warmup_complete)
        readiness.startup_error = {
            "stage": stage,
            "type": type(exc).__name__,
            "message": f"startup {stage} failed",
            "guidance": guidance,
        }
        startup_total_s = time.perf_counter() - startup_started
        updated_timings = dict(readiness.last_startup_timings)
        updated_timings.update(dict(timings or {}))
        updated_timings["startup_total_s"] = round(startup_total_s, 6)
        readiness.last_startup_timings = updated_timings

    async def eager_load_model() -> None:
        readiness = app.state.hipengine_readiness
        readiness.status = "starting"
        readiness.ready = not bool(config.eager_load)
        readiness.startup_error = None
        startup_started = time.perf_counter()
        startup_memory: dict[str, Any] = {}
        startup_checks: dict[str, Any] = {}
        readiness.last_startup_memory = startup_memory
        readiness.last_startup_checks = startup_checks
        _record_startup_memory_snapshot(startup_memory, "startup_begin")

        def fail_startup(
            stage: str,
            exc: BaseException,
            *,
            guidance: str,
            timings: Mapping[str, float | None] | None = None,
        ) -> None:
            """Record the failed stage, then end startup instead of serving 503s.

            The recorded diagnosis still reaches ``/ready`` for the stages that
            recover, and the log carries it for this one; what it must not do is
            leave a process listening with nothing behind it.
            """

            mark_startup_failed(
                readiness,
                exc,
                startup_started=startup_started,
                stage=stage,
                guidance=guidance,
                timings=timings,
            )
            raise StartupFailure(stage, guidance, exc) from exc

        def publish_ready_signal() -> None:
            try:
                publish_ready_file(ready_file_path)
            except OSError as exc:
                fail_startup(
                    "ready_file",
                    exc,
                    guidance="Check the --ready-file path and its directory permissions.",
                    timings=dict(readiness.last_startup_timings),
                )
            if ready_file_path is not None:
                _LOGGER.info("READY_FILE: path=%s", ready_file_path)

        try:
            clear_ready_file(ready_file_path)
        except OSError as exc:
            fail_startup(
                "ready_file",
                exc,
                guidance="Check the --ready-file path and its directory permissions.",
            )
        max_tokens = max(1, int(config.eager_load_max_tokens))
        if not config.eager_load:
            max_context = configured_max_context_tokens()
            _LOGGER.info(
                "Config: model=%s served_model=%s max_context_tokens=%s "
                "chat_default_max_tokens=%s kv_storage=%s kv_scale_dtype=%s "
                "kv_scale_granularity=%s eager_load=False",
                config.model,
                config.model_id,
                "auto" if max_context is None else str(max_context),
                _chat_default_max_tokens_label(config),
                config.kv_storage,
                config.kv_scale_dtype,
                config.kv_scale_granularity,
            )
            startup_total_s = time.perf_counter() - startup_started
            app.state.hipengine_generation_surfaces = _startup_generation_surfaces(config)
            _LOGGER.info(
                "SURFACES: model=%s surfaces=%s",
                config.model_id,
                ",".join(app.state.hipengine_generation_surfaces),
            )
            readiness.ready = True
            readiness.status = "ready"
            readiness.model_loaded = app.state.hipengine_llm is not None
            readiness.warmup_complete = True
            readiness.last_startup_timings = {
                "engine_create_s": None,
                "resident_prepare_s": None,
                "warmup_s": None,
                "scratch_probe_s": None,
                "chat_smoke_s": None,
                "startup_total_s": round(startup_total_s, 6),
            }
            publish_ready_signal()
            _LOGGER.info("LOAD_TIMING: eager_load=False startup_total_s=%.3f", startup_total_s)
            _log_pending_mtp_config(config)
            _LOGGER.info("hipEngine is ready (lazy load).")
            return
        sampling = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            kv_storage=config.kv_storage,
            kv_scale_dtype=config.kv_scale_dtype,
            kv_scale_granularity=config.kv_scale_granularity,
        )
        async with session_lock:
            engine_started = time.perf_counter()
            model_size = None
            try:
                model_size = Path(config.model).stat().st_size
            except OSError:
                pass
            _LOGGER.info(
                "MODEL_LOAD: loading model=%s size=%s backend=%s quant=%s",
                config.model,
                "unknown" if model_size is None else _format_bytes(model_size),
                config.backend,
                config.quant,
            )
            try:
                load_task = asyncio.create_task(asyncio.to_thread(get_llm))
                while not load_task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(load_task), timeout=10.0)
                    except asyncio.TimeoutError:
                        live_memory = _device_memory_snapshot()
                        memory_suffix = (
                            ""
                            if live_memory is None
                            else (
                                f" gpu_used={_format_bytes(int(live_memory['used_bytes']))}"
                                f"/{_format_bytes(int(live_memory['total_bytes']))}"
                            )
                        )
                        _LOGGER.info(
                            "MODEL_LOAD: still loading model=%s elapsed=%.1fs%s",
                            config.model,
                            time.perf_counter() - engine_started,
                            memory_suffix,
                        )
                engine = await load_task
            except Exception as exc:
                startup_checks["engine_create"] = {
                    "status": "failed",
                    "exception_type": type(exc).__name__,
                }
                _LOGGER.exception("STARTUP_ENGINE_CREATE: failed")
                fail_startup(
                    "engine_create",
                    exc,
                    guidance="Check the configured model path, backend, quantization, and server logs.",
                    timings={"engine_create_s": round(time.perf_counter() - engine_started, 6)},
                )
            engine_create_s = time.perf_counter() - engine_started
            _LOGGER.info(
                "MODEL_LOAD: engine created elapsed=%.1fs; preparing weights, "
                "KV pool, and runtime workspace",
                engine_create_s,
            )
            surfaces = _resolved_generation_surfaces(engine)
            app.state.hipengine_generation_surfaces = surfaces
            if "text" not in surfaces:
                # A model that declares no text surface has no resident chat
                # context, no warmup prompt, and no chat smoke to run. It has a
                # pipeline, and building that pipeline here is what makes
                # readiness mean the request this server advertises can be served.
                _LOGGER.info(
                    "MODEL_LOAD: surfaces=%s; building the generation pipeline",
                    ",".join(surfaces),
                )
                song_session_started = time.perf_counter()
                try:
                    generator = _song_generator(engine)
                    await asyncio.to_thread(generator.session)
                except Exception as exc:
                    startup_checks["song_session"] = {
                        "status": "failed",
                        "exception_type": type(exc).__name__,
                    }
                    _LOGGER.exception("STARTUP_SONG_SESSION: failed")
                    fail_startup(
                        "song_session",
                        exc,
                        guidance=(
                            "Check the model directory and its qwen.tiktoken asset, "
                            "the decoder checkpoint passed as --vae-model, and the "
                            "server logs."
                        ),
                        timings={
                            "engine_create_s": round(engine_create_s, 6),
                            "song_session_s": round(
                                time.perf_counter() - song_session_started, 6
                            ),
                        },
                    )
                song_session_s = time.perf_counter() - song_session_started
                startup_checks["song_session"] = {
                    "enabled": True,
                    "status": "passed",
                    "seconds": round(song_session_s, 6),
                    "surfaces": list(surfaces),
                }
                _record_startup_memory_snapshot(startup_memory, "after_song_session")
                guard_memory = _device_memory_snapshot()
                if guard_memory is not None:
                    startup_memory["guard"] = guard_memory
                _log_startup_memory_summary(startup_memory, startup_checks)
                _startup_free_memory_guard(
                    memory=guard_memory, min_free_mib=config.startup_min_free_mib
                )
                startup_total_s = time.perf_counter() - startup_started
                readiness.ready = True
                readiness.status = "ready"
                readiness.model_loaded = True
                readiness.warmup_complete = True
                readiness.last_startup_timings = {
                    "engine_create_s": round(engine_create_s, 6),
                    "resident_prepare_s": None,
                    "warmup_s": None,
                    "scratch_probe_s": None,
                    "chat_smoke_s": None,
                    "mtp_smoke_s": None,
                    "song_session_s": round(song_session_s, 6),
                    "startup_total_s": round(startup_total_s, 6),
                }
                publish_ready_signal()
                _LOGGER.info(
                    "LOAD_TIMING: model=%s surfaces=%s song_session_s=%.3f "
                    "startup_total_s=%.3f",
                    config.model_id,
                    ",".join(surfaces),
                    song_session_s,
                    startup_total_s,
                )
                _LOGGER.info(
                    "hipEngine is ready (%s generation).", ",".join(surfaces)
                )
                return
            _LOGGER.info(
                "SURFACES: model=%s surfaces=%s",
                config.model_id,
                ",".join(surfaces),
            )
            prepare_started = time.perf_counter()
            try:
                max_context = await ensure_resident_context(engine, sampling, phase="startup")
            except Exception as exc:
                startup_checks["resident_prepare"] = {
                    "status": "failed",
                    "exception_type": type(exc).__name__,
                }
                fail_startup(
                    "resident_prepare",
                    exc,
                    guidance=_resident_prepare_guidance(exc),
                    timings={
                        "engine_create_s": round(engine_create_s, 6),
                        "resident_prepare_s": round(time.perf_counter() - prepare_started, 6),
                    },
                )
            resident_prepare_s = time.perf_counter() - prepare_started
            _LOGGER.info(
                "Config: model=%s served_model=%s max_context_tokens=%s "
                "chat_default_max_tokens=%s kv_storage=%s kv_scale_dtype=%s "
                "kv_scale_granularity=%s eager_load=True",
                config.model,
                config.model_id,
                "unknown" if max_context is None else str(max_context),
                _chat_default_max_tokens_label(config),
                config.kv_storage,
                config.kv_scale_dtype,
                config.kv_scale_granularity,
            )
            _log_kv_capacity_summary(engine)
            _validate_context_budget(max_context, engine, (config.eager_load_prompt,), sampling)
        _record_startup_memory_snapshot(startup_memory, "after_resident_prepare")
        _LOGGER.info(
            "WARMUP: prompt_tokens<=%s max_tokens=%d",
            "unknown" if max_context is None else str(max_context),
            max_tokens,
        )
        warmup_started = time.perf_counter()
        try:
            await run_in_threadpool(engine.generate, (config.eager_load_prompt,), sampling)
        except Exception as exc:
            startup_checks["raw_warmup"] = {
                "status": "failed",
                "max_tokens": max_tokens,
                "exception_type": type(exc).__name__,
            }
            _LOGGER.exception("WARMUP: failed during eager startup")
            fail_startup(
                "raw_warmup",
                exc,
                guidance="Check backend generation logs and lower --eager-load-max-tokens if needed.",
                timings={
                    "engine_create_s": round(engine_create_s, 6),
                    "resident_prepare_s": round(resident_prepare_s, 6),
                    "warmup_s": round(time.perf_counter() - warmup_started, 6),
                },
            )
        warmup_s = time.perf_counter() - warmup_started
        startup_checks["raw_warmup"] = {"status": "passed", "max_tokens": max_tokens}
        _record_startup_memory_snapshot(startup_memory, "after_raw_warmup")

        scratch_probe_s: float | None = None
        scratch_probe_started = time.perf_counter()
        max_prompt_tokens = _startup_max_prompt_tokens(max_context)
        mtp_startup_warmup_requested = str(config.speculative_mtp_serving) != "off"
        mtp_route_enabled = mtp_startup_warmup_requested and _engine_supports_speculative_mtp(engine)
        if config.startup_scratch_probe:
            scratch_preparer = getattr(engine, "prepare_request_scratch", None)
            scratch_probe_context_unknown = max_prompt_tokens is None
            scratch_probe_prompt_tokens = 64 if max_prompt_tokens is None else int(max_prompt_tokens)
            scratch_probe_batch_size = max(1, int(config.max_active_requests or 1))
            if not mtp_route_enabled:
                plain_ar_limit = getattr(
                    engine,
                    "server_plain_ar_max_active_requests",
                    None,
                )
                if plain_ar_limit is not None:
                    plain_ar_limit = int(plain_ar_limit)
                    if plain_ar_limit < 1:
                        raise ValueError(
                            "server_plain_ar_max_active_requests must be positive"
                        )
                    scratch_probe_batch_size = min(
                        scratch_probe_batch_size,
                        plain_ar_limit,
                    )
            requested_scratch_probe_batch_size = scratch_probe_batch_size
            scratch_probe_width_reduction: dict[str, Any] | None = None
            if scratch_probe_batch_size > 1:
                scratch_probe_width_reduction = _startup_probe_width_reduction(
                    engine,
                    width=scratch_probe_batch_size,
                    max_prompt_tokens=scratch_probe_prompt_tokens,
                )
                if scratch_probe_width_reduction is not None:
                    _LOGGER.warning(
                        "STARTUP_SCRATCH_PROBE: width %d reduced to 1; %s",
                        scratch_probe_batch_size,
                        scratch_probe_width_reduction["detail"],
                    )
                    scratch_probe_batch_size = 1
            if max_prompt_tokens is None and scratch_probe_batch_size <= 1:
                startup_checks["scratch_probe"] = {"enabled": True, "status": "skipped", "reason": "unknown_context"}
            elif not callable(scratch_preparer):
                startup_checks["scratch_probe"] = {"enabled": True, "status": "skipped", "reason": "backend_hook_unavailable"}
                _LOGGER.warning("STARTUP_SCRATCH_PROBE: skipped; backend does not expose prepare_request_scratch")
            else:
                _LOGGER.info(
                    "STARTUP_SCRATCH_PROBE: max_prompt_tokens=%s probe_prompt_tokens=%d max_new_tokens=0 max_batch_size=%d release_after_probe=True",
                    "unknown" if scratch_probe_context_unknown else str(max_prompt_tokens),
                    scratch_probe_prompt_tokens,
                    scratch_probe_batch_size,
                )
                scratch_probe_failed_attempts: list[dict[str, Any]] = []

                def run_scratch_probe() -> Any:
                    return scratch_preparer(
                        max_prompt_tokens=scratch_probe_prompt_tokens,
                        max_new_tokens=0,
                        sampling_params=replace(
                            sampling, speculative_mtp=mtp_startup_warmup_requested,
                        ),
                        max_batch_size=scratch_probe_batch_size,
                        release_after_probe=True,
                    )

                while True:
                    try:
                        scratch_result = await run_in_threadpool(run_scratch_probe)
                    except Exception as exc:
                        scratch_probe_failed_attempts.append(
                            {
                                "max_batch_size": scratch_probe_batch_size,
                                "exception_type": type(exc).__name__,
                            }
                        )
                        if scratch_probe_batch_size > 1:
                            # Every probe slot is its own resident session, so a wider probe
                            # can fail to allocate while one slot fits. Retry at the narrowest
                            # width before treating the failure as fatal.
                            _LOGGER.warning(
                                "STARTUP_SCRATCH_PROBE: width %d failed to allocate (%s); "
                                "retrying at width 1",
                                scratch_probe_batch_size,
                                exc,
                            )
                            scratch_probe_batch_size = 1
                            continue
                        startup_checks["scratch_probe"] = {
                            "enabled": True,
                            "status": "failed",
                            "max_prompt_tokens": (
                                None
                                if scratch_probe_context_unknown
                                else scratch_probe_prompt_tokens
                            ),
                            "probe_prompt_tokens": scratch_probe_prompt_tokens,
                            "context_unknown": scratch_probe_context_unknown,
                            "requested_max_batch_size": requested_scratch_probe_batch_size,
                            "max_batch_size": scratch_probe_batch_size,
                            "exception_type": type(exc).__name__,
                            "failed_attempts": scratch_probe_failed_attempts,
                        }
                        _LOGGER.error(
                            "STARTUP_SCRATCH_PROBE: failed at probe_prompt_tokens=%d: %s. "
                            "Try a lower --max-context-tokens or a higher "
                            "scratch/headroom reserve.",
                            scratch_probe_prompt_tokens,
                            exc,
                        )
                        fail_startup(
                            "scratch_probe",
                            exc,
                            guidance=(
                                "Try a lower --max-context-tokens or a higher "
                                "scratch/headroom reserve."
                            ),
                            timings={
                                "engine_create_s": round(engine_create_s, 6),
                                "resident_prepare_s": round(resident_prepare_s, 6),
                                "warmup_s": round(warmup_s, 6),
                                "scratch_probe_s": round(
                                    time.perf_counter() - scratch_probe_started, 6
                                ),
                            },
                        )
                    else:
                        break
                scratch_probe_check: dict[str, Any] = {
                    "enabled": True,
                    "status": "passed",
                    "max_prompt_tokens": (
                        None if scratch_probe_context_unknown else scratch_probe_prompt_tokens
                    ),
                    "probe_prompt_tokens": scratch_probe_prompt_tokens,
                    "context_unknown": scratch_probe_context_unknown,
                    "requested_max_batch_size": requested_scratch_probe_batch_size,
                    "max_batch_size": scratch_probe_batch_size,
                    "result": scratch_result,
                }
                if scratch_probe_width_reduction is not None:
                    scratch_probe_check["status"] = "reduced"
                    scratch_probe_check["width_reduction"] = scratch_probe_width_reduction
                    scratch_probe_check["width_reduction_detail"] = scratch_probe_width_reduction[
                        "detail"
                    ]
                if scratch_probe_failed_attempts:
                    scratch_probe_check["status"] = "reduced"
                    scratch_probe_check["failed_attempts"] = scratch_probe_failed_attempts
                    scratch_probe_check["width_reduction_detail"] = (
                        f"width {scratch_probe_failed_attempts[-1]['max_batch_size']} failed to "
                        f"allocate ({scratch_probe_failed_attempts[-1]['exception_type']})"
                    )
                startup_checks["scratch_probe"] = scratch_probe_check
        else:
            startup_checks["scratch_probe"] = {"enabled": False, "status": "disabled"}
        scratch_probe_s = time.perf_counter() - scratch_probe_started
        _record_startup_memory_snapshot(startup_memory, "after_scratch_probe")

        if config.startup_chat_smoke:
            startup_checks["chat_smoke"] = {"enabled": True, "status": "pending"}
        else:
            startup_checks["chat_smoke"] = {"enabled": False, "status": "disabled"}
        if config.startup_chat_smoke and mtp_route_enabled:
            startup_checks["mtp_smoke"] = {"enabled": True, "status": "pending"}
        elif config.startup_chat_smoke:
            startup_checks["mtp_smoke"] = {
                "enabled": False,
                "status": "disabled",
                "reason": "mtp_route_disabled",
            }
        else:
            startup_checks["mtp_smoke"] = {"enabled": False, "status": "disabled"}

        guard_memory = _device_memory_snapshot()
        if guard_memory is not None:
            startup_memory["guard"] = guard_memory
        _log_startup_memory_summary(startup_memory, startup_checks)
        _startup_free_memory_guard(memory=guard_memory, min_free_mib=config.startup_min_free_mib)
        startup_total_s = time.perf_counter() - startup_started
        readiness.ready = True
        readiness.status = "ready"
        readiness.model_loaded = True
        readiness.warmup_complete = True
        readiness.last_startup_checks = dict(startup_checks)
        readiness.last_startup_memory = dict(startup_memory)
        readiness.last_startup_timings = {
            "engine_create_s": round(engine_create_s, 6),
            "resident_prepare_s": round(resident_prepare_s, 6),
            "warmup_s": round(warmup_s, 6),
            "scratch_probe_s": None if scratch_probe_s is None else round(scratch_probe_s, 6),
            "chat_smoke_s": None,
            "mtp_smoke_s": None,
            "startup_total_s": round(startup_total_s, 6),
        }
        publish_ready_signal()

        def deferred_smoke_label(name: str) -> str:
            check = startup_checks.get(name)
            if isinstance(check, Mapping) and check.get("status") == "pending":
                return "deferred"
            return "skipped"

        _LOGGER.info(
            "LOAD_TIMING: model=%s engine_create_s=%.3f resident_prepare_s=%.3f warmup_s=%.3f scratch_probe_s=%s chat_smoke_s=%s mtp_smoke_s=%s startup_total_s=%.3f",
            config.model_id,
            engine_create_s,
            resident_prepare_s,
            warmup_s,
            "skipped" if scratch_probe_s is None else f"{scratch_probe_s:.3f}",
            deferred_smoke_label("chat_smoke"),
            deferred_smoke_label("mtp_smoke"),
            startup_total_s,
        )
        _log_pretty_startup_summary(
            config,
            engine=engine,
            memory=_startup_memory_summary(startup_memory, startup_checks),
            effective_context_tokens=effective_max_context_tokens(engine),
        )
        # Normally silent: the resolved line was already emitted when the model
        # became resident. Kept so eager startup reports the effective state on
        # every path that reaches readiness.
        log_effective_mtp_once(app.state.hipengine_llm)

        async def run_deferred_startup_smoke() -> None:
            def update_check(name: str, payload: dict[str, Any]) -> None:
                startup_checks[name] = payload
                readiness.last_startup_checks = dict(startup_checks)

            def update_timing(name: str, seconds: float) -> None:
                timings = dict(readiness.last_startup_timings)
                timings[name] = round(seconds, 6)
                readiness.last_startup_timings = timings

            def record_memory(stage: str) -> None:
                _record_startup_memory_snapshot(startup_memory, stage)
                readiness.last_startup_memory = dict(startup_memory)

            def fail_deferred(stage: str, exc: BaseException, *, guidance: str) -> None:
                generation_batcher.startup_failed_stage = stage
                _LOGGER.error("STARTUP_SMOKE: %s failed after readiness: %s", stage, exc)
                for name in ("mtp_smoke", "chat_smoke"):
                    check = startup_checks.get(name)
                    if isinstance(check, Mapping) and check.get("status") == "pending":
                        update_check(
                            name,
                            {
                                "enabled": True,
                                "status": "skipped",
                                "reason": f"{stage}_failed",
                            },
                        )
                mark_startup_failed(
                    readiness,
                    exc,
                    startup_started=startup_started,
                    stage=stage,
                    guidance=guidance,
                    timings=dict(readiness.last_startup_timings),
                    warmup_complete=True,
                )
                clear_ready_file(ready_file_path)

            def log_smoke_summary() -> None:
                timings = readiness.last_startup_timings
                chat_value = timings.get("chat_smoke_s")
                mtp_value = timings.get("mtp_smoke_s")
                _LOGGER.info(
                    "STARTUP_SMOKE: model=%s chat_smoke_s=%s mtp_smoke_s=%s",
                    config.model_id,
                    "skipped" if chat_value is None else f"{float(chat_value):.3f}",
                    "skipped" if mtp_value is None else f"{float(mtp_value):.3f}",
                )
                _log_startup_memory_summary(startup_memory, startup_checks)

            try:
                if app.state.hipengine_shutdown_requested:
                    return
                # Warm the speculative route first: it is the long pole on
                # production models, and queueing it ahead of user requests keeps
                # a first MTP request from paying the warmup a second time.
                if config.startup_chat_smoke and mtp_route_enabled:
                    mtp_smoke_started = time.perf_counter()
                    mtp_token = GenerationCancellationToken()
                    app.state.hipengine_startup_smoke_tokens.add(mtp_token)
                    try:
                        mtp_smoke_request = ChatCompletionRequest(
                            model=config.model_id,
                            messages=[
                                ChatMessage(
                                    role="user",
                                    content=_startup_mtp_smoke_prompt(config.eager_load_prompt),
                                )
                            ],
                            temperature=0.0,
                            top_p=1.0,
                            max_tokens=_STARTUP_MTP_SMOKE_MAX_TOKENS,
                            speculative_mtp=True,
                        )
                        async with session_lock:
                            mtp_smoke_prompt = chat_prompt_for_request(mtp_smoke_request, engine)
                            mtp_smoke_intent = speculation_intent(mtp_smoke_request, engine)
                            mtp_smoke_sampling = replace(
                                sampling_params(
                                    mtp_smoke_request, (mtp_smoke_prompt,), engine,
                                    intent=mtp_smoke_intent,
                                ),
                                cancellation_token=mtp_token,
                            )
                            mtp_smoke_prompt_tokens = _count_tokens_for_admission(engine, mtp_smoke_prompt)
                            _validate_context_budget(
                                effective_max_context_tokens(engine),
                                engine,
                                (mtp_smoke_prompt,),
                                mtp_smoke_sampling,
                            )
                            # Resolve the route exactly as a served request does, so
                            # the warmup runs the route an explicit MTP request would
                            # take here -- and so a route this server would refuse
                            # fails the warmup the same way.
                            mtp_smoke_route, mtp_smoke_route_decision = _generation_route_for_request(
                                config,
                                mtp_smoke_intent,
                                engine=engine,
                                sampling=mtp_smoke_sampling,
                                prompts=(mtp_smoke_prompt,),
                            )
                        _LOGGER.info(
                            "WARMUP_SPECULATIVE_MTP: route=%s prompt_tokens=%d max_tokens=%d",
                            mtp_smoke_route,
                            mtp_smoke_prompt_tokens,
                            int(mtp_smoke_sampling.max_tokens),
                        )
                        warmup_result = await generation_batcher.submit(
                            (mtp_smoke_prompt,),
                            mtp_smoke_sampling,
                            detailed=True,
                            include_batch_metadata=True,
                            route=mtp_smoke_route,
                            route_decision=mtp_smoke_route_decision,
                            intent=mtp_smoke_intent,
                            thinking_policy=mtp_smoke_intent.thinking_policy(
                                config.speculative_mtp_thinking, engine,
                            ),
                        )
                    except Exception as exc:
                        mtp_smoke_s = time.perf_counter() - mtp_smoke_started
                        update_timing("mtp_smoke_s", mtp_smoke_s)
                        if app.state.hipengine_shutdown_requested:
                            update_check(
                                "mtp_smoke",
                                {
                                    "enabled": True,
                                    "status": "cancelled",
                                    "reason": "server_shutdown",
                                },
                            )
                            return
                        # A speculative warmup failure is not a serving failure:
                        # the route has its own decline-and-fall-back path, and the
                        # request that would have paid this cost still runs. Report
                        # it and stay ready unless the engine actually closed.
                        update_check(
                            "mtp_smoke",
                            {
                                "enabled": True,
                                "status": "failed",
                                "exception_type": type(exc).__name__,
                            },
                        )
                        mtp_smoke_health = _engine_service_health(engine)
                        if mtp_smoke_health is not None and not bool(
                            mtp_smoke_health.get("accepting_requests", True)
                        ):
                            _LOGGER.error(
                                "WARMUP_SPECULATIVE_MTP: failed and closed the engine: %s",
                                exc,
                            )
                            fail_deferred(
                                "mtp_smoke",
                                exc,
                                guidance=(
                                    "Lower --max-context-tokens or --max-active-requests, "
                                    "or pass --speculative-mtp-serving off."
                                ),
                            )
                            return
                        _LOGGER.warning(
                            "WARMUP_SPECULATIVE_MTP: failed; serving continues",
                            exc_info=True,
                        )
                    else:
                        mtp_smoke_s = time.perf_counter() - mtp_smoke_started
                        update_timing("mtp_smoke_s", mtp_smoke_s)
                        update_check(
                            "mtp_smoke",
                            {
                                "enabled": True,
                                "status": "passed",
                                "route": str(mtp_smoke_route),
                                "realized_route": _warmup_realized_route(warmup_result),
                                "prompt_tokens": int(mtp_smoke_prompt_tokens),
                                "max_tokens": int(mtp_smoke_sampling.max_tokens),
                            },
                        )
                        record_memory("after_mtp_smoke")
                    finally:
                        app.state.hipengine_startup_smoke_tokens.discard(mtp_token)

                if config.startup_chat_smoke:
                    if app.state.hipengine_shutdown_requested:
                        update_check(
                            "chat_smoke",
                            {
                                "enabled": True,
                                "status": "cancelled",
                                "reason": "server_shutdown",
                            },
                        )
                        return
                    smoke_started = time.perf_counter()
                    chat_token = GenerationCancellationToken()
                    app.state.hipengine_startup_smoke_tokens.add(chat_token)
                    try:
                        smoke_request = ChatCompletionRequest(
                            model=config.model_id,
                            messages=[ChatMessage(role="user", content="hello")],
                            temperature=0.0,
                            top_p=1.0,
                            max_tokens=max_tokens,
                        )
                        async with session_lock:
                            smoke_prompt = chat_prompt_for_request(smoke_request, engine)
                            smoke_sampling = replace(
                                sampling_params(
                                    smoke_request, (smoke_prompt,), engine,
                                    intent=speculation_intent(smoke_request, engine),
                                ),
                                cancellation_token=chat_token,
                            )
                            smoke_prompt_tokens = _count_tokens_for_admission(engine, smoke_prompt)
                            _validate_context_budget(
                                effective_max_context_tokens(engine),
                                engine,
                                (smoke_prompt,),
                                smoke_sampling,
                            )
                        _LOGGER.info(
                            "WARMUP_CHAT: prompt_tokens=%d max_tokens=%d",
                            smoke_prompt_tokens,
                            int(smoke_sampling.max_tokens),
                        )
                        await generation_batcher.submit(
                            (smoke_prompt,), smoke_sampling, detailed=True
                        )
                    except Exception as exc:
                        chat_smoke_s = time.perf_counter() - smoke_started
                        update_timing("chat_smoke_s", chat_smoke_s)
                        if app.state.hipengine_shutdown_requested:
                            update_check(
                                "chat_smoke",
                                {
                                    "enabled": True,
                                    "status": "cancelled",
                                    "reason": "server_shutdown",
                                },
                            )
                            return
                        update_check(
                            "chat_smoke",
                            {
                                "enabled": True,
                                "status": "failed",
                                "exception_type": type(exc).__name__,
                            },
                        )
                        _LOGGER.exception("WARMUP_CHAT: failed after readiness")
                        fail_deferred(
                            "chat_smoke",
                            exc,
                            guidance="Check the chat template/tokenizer and server logs.",
                        )
                        return
                    else:
                        chat_smoke_s = time.perf_counter() - smoke_started
                        update_timing("chat_smoke_s", chat_smoke_s)
                        update_check(
                            "chat_smoke",
                            {
                                "enabled": True,
                                "status": "passed",
                                "prompt_tokens": int(smoke_prompt_tokens),
                                "max_tokens": int(smoke_sampling.max_tokens),
                            },
                        )
                        record_memory("after_chat_smoke")
                    finally:
                        app.state.hipengine_startup_smoke_tokens.discard(chat_token)

                if (
                    readiness.ready
                    and config.startup_min_free_mib is not None
                    and not app.state.hipengine_shutdown_requested
                ):
                    guard_memory = _device_memory_snapshot()
                    if guard_memory is not None:
                        startup_memory["guard"] = guard_memory
                        readiness.last_startup_memory = dict(startup_memory)
                    try:
                        _startup_free_memory_guard(
                            memory=guard_memory, min_free_mib=config.startup_min_free_mib
                        )
                    except Exception as exc:
                        fail_deferred(
                            "startup_free_memory",
                            exc,
                            guidance="Lower --startup-min-free-mib or free GPU memory.",
                        )
            finally:
                log_smoke_summary()

        _LOGGER.info("hipEngine is ready.")
        if config.startup_chat_smoke:
            smoke_task = asyncio.create_task(run_deferred_startup_smoke())
            app.state.hipengine_startup_tasks.add(smoke_task)
            generation_batcher.startup_smoke = smoke_task
            smoke_task.add_done_callback(app.state.hipengine_startup_tasks.discard)
            # Let the deferred task enqueue its first smoke item before the
            # lifespan returns, so it is ordered before a client request that
            # arrives as soon as the port opens.
            await asyncio.sleep(0)

    async def shutdown_model() -> None:
        readiness: _ReadinessState = app.state.hipengine_readiness
        app.state.hipengine_shutdown_requested = True
        clear_ready_file(ready_file_path)
        for token in tuple(app.state.hipengine_startup_smoke_tokens):
            token.cancel(FinishDetails(reason="cancelled", cancelled=True))
        shutdown_result = await model_lifecycle.shutdown(
            readiness=readiness,
            generation_batcher=generation_batcher,
            engine_getter=lambda: getattr(app.state, "hipengine_llm", None),
            close_runner=run_in_threadpool,
        )
        startup_tasks = tuple(app.state.hipengine_startup_tasks)
        if startup_tasks:
            _done, pending = await asyncio.wait(startup_tasks, timeout=1.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        app.state.hipengine_shutdown = shutdown_result
        model_lifecycle.mark_stopped(readiness)

    if hasattr(app, "add_event_handler"):
        app.add_event_handler("startup", eager_load_model)
        app.add_event_handler("shutdown", shutdown_model)
    else:  # FastAPI-lite compatibility in minimal test/runtime environments.
        app.router.on_startup.append(eager_load_model)
        app.router.on_shutdown.append(shutdown_model)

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
            error_translator=session_state_http_error,
        ).routes
    )
    app.router.routes.extend(
        create_session_snapshot_router(
            store=session_store,
            auth_dependency=require_auth,
            error_translator=session_state_http_error,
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
        outcome = request_outcome(request)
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

        error = failure_http_error(exc)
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
            request_outcome(request).failed(error)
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

    def speculation_intent(
        request: CompletionRequest | ChatCompletionRequest,
        engine: Any,
        prepared_thinking: _ThinkingControl | None = None,
    ) -> SpeculationIntent:
        limits = {}
        # A resumed prompt is already rendered and accepts no reasoning limits.
        if isinstance(request, ChatCompletionRequest) and request.continuation_id is None:
            limits["thinking_limits"] = _request_thinking_control(
                request, engine, chat_default_max_tokens=config.chat_default_max_tokens,
                prepared=prepared_thinking,
            ).requested
        return _speculation_intent(config, request, engine=engine, **limits)

    def sampling_params(
        request: CompletionRequest | ChatCompletionRequest,
        prompts: Sequence[PromptInput],
        engine: Any,
        *,
        intent: SpeculationIntent,
        deadline_at: float | None = None,
        cancellation_token: GenerationCancellationToken | None = None,
        prepared_thinking: _ThinkingControl | None = None,
        resident_session_key: str | None = None,
    ) -> SamplingParams:
        stop_token_ids, stop_token_sequences = _stop_tokens_from_stop(request.stop, engine)
        max_tokens = _request_max_tokens(
            request, prompts, engine, effective_max_context_tokens(engine),
            chat_default_max_tokens=config.chat_default_max_tokens,
        )
        uses_stored_chat_prompt = isinstance(request, ChatCompletionRequest) and request.continuation_id is not None
        thinking_budget = (
            _thinking_budget_sampling_kwargs(
                config,
                request,
                intent=intent,
                engine=engine,
                max_context_tokens=effective_max_context_tokens(engine),
                prepared_thinking=prepared_thinking,
                generation_budget=max_tokens,
            )
            if isinstance(request, ChatCompletionRequest) and not uses_stored_chat_prompt
            else {}
        )
        no_tool_suppress_token_ids = (
            _no_tool_sampling_suppress_token_ids(request, engine)
            if isinstance(request, ChatCompletionRequest) and not uses_stored_chat_prompt
            else ()
        )
        reasoning_off_suppress_token_ids = (
            _reasoning_off_suppress_token_ids(
                request, engine, prepared_thinking=prepared_thinking,
                chat_default_max_tokens=config.chat_default_max_tokens,
            )
            if isinstance(request, ChatCompletionRequest) and not uses_stored_chat_prompt
            else ()
        )
        forced_tool_token_ids, strict_tool_schema_prefix_anchored = (
            _required_tool_sampling_forced_prefix(request, engine)
            if isinstance(request, ChatCompletionRequest) and not uses_stored_chat_prompt
            else ((), False)
        )
        tool_call_constraint = (
            _tool_call_sampling_constraint(
                request,
                engine,
                chat_default_max_tokens=config.chat_default_max_tokens,
                prepared_thinking=prepared_thinking,
            )
            if isinstance(request, ChatCompletionRequest) and not uses_stored_chat_prompt
            else None
        )
        force_sequence_completion_token_sequences = (
            _tool_call_sequence_completion_token_sequences(
                request,
                engine,
                forced_tool_token_ids,
                include_object_close=strict_tool_schema_prefix_anchored,
            )
            if isinstance(request, ChatCompletionRequest)
            else ()
        )
        if tool_call_constraint is not None and tool_call_constraint.envelope == "xml":
            # XML closure is owned by the structural constraint. Generic close
            # repair can inject an outer tag into an unfinished parameter, and
            # a stop sequence strips the closing tag before the parser sees it.
            force_sequence_completion_token_sequences = ()
        stop_token_sequences = tuple(
            dict.fromkeys((*stop_token_sequences, *force_sequence_completion_token_sequences))
        )
        initial_forced_tool_token_ids = () if thinking_budget else forced_tool_token_ids
        post_thinking_forced_tool_token_ids = forced_tool_token_ids if thinking_budget else ()
        suppress_token_ids = tuple(
            dict.fromkeys(
                (
                    *(int(token) for token in (request.suppress_token_ids or ())),
                    *no_tool_suppress_token_ids,
                    *reasoning_off_suppress_token_ids,
                )
            )
        )
        return SamplingParams(
            max_tokens=max_tokens,
            logprobs=_request_logprobs_enabled(request),
            top_logprobs=_request_top_logprobs(request),
            temperature=float(request.temperature if request.temperature is not None else 0.0),
            top_p=float(request.top_p if request.top_p is not None else 1.0),
            top_k=int(request.top_k if request.top_k is not None else 0),
            min_p=float(request.min_p if request.min_p is not None else 0.0),
            repetition_penalty=float(request.repetition_penalty if request.repetition_penalty is not None else 1.0),
            presence_penalty=float(request.presence_penalty if request.presence_penalty is not None else 0.0),
            frequency_penalty=float(request.frequency_penalty if request.frequency_penalty is not None else 0.0),
            logit_bias=request.logit_bias or (),
            suppress_token_ids=suppress_token_ids,
            min_tokens=int(request.min_tokens if request.min_tokens is not None else 0),
            eos_token_id=_request_eos_token_id(request, engine),
            stop_token_ids=stop_token_ids,
            stop_token_sequences=stop_token_sequences,
            forced_tokens_pending=initial_forced_tool_token_ids,
            forced_token_reason="tool_choice_required" if initial_forced_tool_token_ids else None,
            post_thinking_forced_tokens_pending=post_thinking_forced_tool_token_ids,
            post_thinking_forced_token_reason="tool_choice_required" if post_thinking_forced_tool_token_ids else None,
            force_sequence_completion_token_sequences=force_sequence_completion_token_sequences,
            force_sequence_completion_reason=(
                "tool_call_sequence_completion" if force_sequence_completion_token_sequences else None
            ),
            json_object_close_forcing=_json_object_close_forcing_for_phase(
                request,
                engine,
                thinking_budget=thinking_budget,
                prepared_thinking=prepared_thinking,
                chat_default_max_tokens=config.chat_default_max_tokens,
            ),
            tool_call_constraint=tool_call_constraint,
            grammar=_grammar_sampling_spec(
                request,
                engine,
                prepared_thinking=(
                    prepared_thinking if isinstance(request, ChatCompletionRequest) else None
                ),
            ),
            ignore_eos=bool(request.ignore_eos),
            kv_storage=request.kv_storage or config.kv_storage,
            kv_scale_dtype=request.kv_scale_dtype or config.kv_scale_dtype,
            kv_scale_granularity=request.kv_scale_granularity or config.kv_scale_granularity,
            seed=request.seed,
            deadline_at=deadline_at,
            cancellation_token=cancellation_token,
            resident_session_key=resident_session_key,
            resident_session_cache_action=(
                _session_cache_action(request)
                if resident_session_key is not None
                and isinstance(request, ChatCompletionRequest)
                else None
            ),
            **thinking_budget,
        )

    def chat_prompt_for_request(request: ChatCompletionRequest, engine: Any) -> str:
        max_context = effective_max_context_tokens(engine)
        prompt, _thinking = _render_chat_prompt_for_request(
            request,
            chat_default_max_tokens=config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=max_context,
        )
        return prompt

    async def generate(
        prompts: Sequence[PromptInput],
        request: CompletionRequest | ChatCompletionRequest,
        *,
        deadline_at: float | None = None,
        cancellation_token: GenerationCancellationToken | None = None,
        fit_context_extra: Mapping[str, Any] | None = None,
        prepared_thinking: _ThinkingControl | None = None,
        resident_session_key: str | None = None,
    ) -> _GeneratedBatch:
        info_started_at = time.perf_counter()
        generation_shape: dict[str, Any] | None = None
        mtp_dispatch = None
        try:
            _validate_generation_request(
                config,
                request,
                engine=getattr(app.state, "hipengine_llm", None),
                route_unsupported_grammar=True,
            )
            async with session_lock:
                engine = get_llm()
                prompts = await _prepare_prompt_inputs_async(engine, prompts)
                admission_started = time.perf_counter()
                intent = speculation_intent(request, engine, prepared_thinking)
                sampling = sampling_params(
                    request,
                    prompts,
                    engine,
                    intent=intent,
                    deadline_at=deadline_at,
                    cancellation_token=cancellation_token,
                    prepared_thinking=prepared_thinking,
                    resident_session_key=resident_session_key,
                )
                if _request_n(request) > 1:
                    sampling = replace(
                        sampling,
                        row_seeds=_row_seeds_for_request(request.seed, len(prompts)),
                    )
                generation_route, generation_route_decision = (
                    _generation_route_for_request(
                        config,
                        intent,
                        engine=engine,
                        sampling=sampling,
                        prompts=prompts,
                        stream=bool(request.stream),
                    )
                )
                await ensure_resident_context(
                    engine,
                    preparation_sampling(request),
                    phase="preparation",
                )
                _validate_context_budget(
                    effective_max_context_tokens(engine),
                    engine,
                    prompts,
                    sampling,
                    fit_context_extra=fit_context_extra,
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
                prompts = _with_admission_prepare_ms(
                    prompts,
                    (time.perf_counter() - admission_started) * 1_000.0,
                )
            logprobs_requested = _request_logprobs_enabled(request)
            if logprobs_requested:
                generation_route, generation_route_decision = (
                    _resolve_realized_generation_route(
                        generation_route,
                        intent=intent,
                        group_rows=len(prompts),
                        sampling=sampling,
                        precomputed_decision=generation_route_decision,
                        engine=engine,
                    )
                )
            # A logprob belongs to the token the route committed, and a
            # speculative cycle commits several at once from verified rows the
            # direct call below never sees. A logprobs request the plan admits
            # to the speculative route therefore goes through the batcher like
            # any other request, which is also the only path that can produce
            # the metadata. A request the plan does not admit keeps the direct
            # autoregressive call it has always used.
            # Any speculative route keeps the batcher: the generic provider
            # route commits several tokens per cycle exactly as the MTP route
            # does, so the direct autoregressive call cannot produce its
            # logprobs either.
            speculative_logprobs = logprobs_requested and _DispatchRoute(
                generation_route, generation_route_decision, intent,
            ).speculates
            if logprobs_requested and not speculative_logprobs:
                await generation_batcher.after_startup_smoke()
                raw_outputs = await _generate_detailed(engine, tuple(prompts), sampling)
                scheduler_token_chunks = _backend_scheduler_token_chunks(engine)
                direct_backend_groups = (
                    _backend_generation_group_shape(engine, input_rows=len(prompts)),
                )
                generation_shape = _queue_generation_shape(
                    route=generation_route,
                    route_cap=generation_batcher._route_request_cap(generation_route),
                    route_cap_applied=False,
                    queue_group_id=f"direct-{uuid.uuid4().hex}",
                    queue_request_count=1,
                    queue_prompt_rows=len(prompts),
                    item_index=0,
                    item_prompt_offset=0,
                    item_prompt_rows=len(prompts),
                    backend_groups=direct_backend_groups,
                    route_decision=generation_route_decision,
                )
            else:
                queued_result = await generation_batcher.submit(
                    tuple(prompts),
                    sampling,
                    detailed=True,
                    include_batch_metadata=True,
                    intent=intent,
                    thinking_policy=intent.thinking_policy(
                        config.speculative_mtp_thinking, _loaded_engine(app),
                    ),
                    route=generation_route,
                    route_decision=generation_route_decision,
                )
                if isinstance(queued_result, _QueuedBatchResult):
                    raw_outputs = queued_result.outputs
                    scheduler_token_chunks = queued_result.scheduler_token_chunks
                    generation_shape = queued_result.generation_shape
                    mtp_dispatch = queued_result.mtp_dispatch
                else:
                    raw_outputs = queued_result
                    scheduler_token_chunks = None
        except Exception as exc:
            # The caller counts it: a deadline it saw first replaces this error.
            error = generation_failure_http_error(exc, requested_model=request.model)
            if error is exc:
                raise
            raise error from exc

        details = [_coerce_generation_output(item) for item in raw_outputs]
        deadline_detail = _deadline_detail_from_outputs(details)
        if deadline_detail is not None:
            raise _deadline_exceeded_error(deadline_detail)
        outputs = [item.text for item in details]
        if len(outputs) != len(prompts):
            raise OpenAIHTTPError(
                500,
                f"generator returned {len(outputs)} outputs for {len(prompts)} prompts",
                error_type="server_error",
                code="bad_generator_output",
            )
        if _request_logprobs_enabled(request):
            _validate_logprob_details(details, outputs)
        batch = _GeneratedBatch(
            outputs=outputs,
            usage=_usage(engine, prompts, outputs, details=details),
            details=details,
            prepared_prompts=tuple(prompts),
            scheduler_token_chunks=scheduler_token_chunks,
            generation_shape=generation_shape,
            mtp_dispatch=mtp_dispatch,
        )
        if config.info:
            _log_request_info(
                config=config,
                request=request,
                usage=batch.usage,
                timing=_generation_output_timing(details),
                kv_pool=await _kv_pool_stream_payload_async(engine),
                kv_request_bytes=_generation_output_kv_request_bytes(details),
                wall_ms=(time.perf_counter() - info_started_at) * 1000.0,
            )
        return batch

    async def generate_with_request_control(
        prompts: Sequence[PromptInput],
        request: CompletionRequest | ChatCompletionRequest,
        control: _RequestControl,
        raw_request: Request,
        *,
        fit_context_extra: Mapping[str, Any] | None = None,
        prepared_thinking: _ThinkingControl | None = None,
        resident_session_key: str | None = None,
    ) -> _GeneratedBatch:
        try:
            batch = await _await_with_request_control(
                generate(
                    prompts,
                    request,
                    deadline_at=control.deadline_at,
                    cancellation_token=control.cancellation_token,
                    fit_context_extra=fit_context_extra,
                    prepared_thinking=prepared_thinking,
                    resident_session_key=resident_session_key,
                ),
                control,
            )
        except OpenAIHTTPError as exc:
            request_outcome(raw_request).failed(exc)
            raise
        # Noted here, not in ``generate``: a deadline can expire first and
        # discard the partial answer the engine still returns.
        request_outcome(raw_request).answered(batch.usage)
        return batch

    async def prepare_single_stream(
        request: CompletionRequest | ChatCompletionRequest,
        prompt: PromptInput,
        control: _RequestControl,
        mtp_dispatch: _MTPDispatch,
        *,
        prepared_thinking: _ThinkingControl | None = None,
        resident_session_key: str | None = None,
    ) -> tuple[Any, SamplingParams, _DispatchRoute, PromptInput]:
        async def prepare_stream() -> tuple[Any, SamplingParams, _DispatchRoute, PromptInput]:
            async with session_lock:
                # The lock can become available while request control drains a
                # cancelled waiter. Do not start engine work during that drain.
                await _raise_for_request_control(control)
                control.cancellation_token.raise_if_cancelled()
                engine = get_llm()
                generation_prompt = prompt
                # Chat has already rendered and prepared its prompt before SSE.
                if isinstance(request, CompletionRequest):
                    generation_prompt = await _prepare_prompt_input_async(engine, prompt)
                admission_started = time.perf_counter()
                intent = speculation_intent(request, engine, prepared_thinking)
                sampling = sampling_params(
                    request,
                    (generation_prompt,),
                    engine,
                    intent=intent,
                    deadline_at=control.deadline_at,
                    cancellation_token=control.cancellation_token,
                    prepared_thinking=prepared_thinking,
                    resident_session_key=resident_session_key,
                )
                planned = _DispatchRoute(
                    *_generation_route_for_request(
                        config,
                        intent,
                        engine=engine,
                        sampling=sampling,
                        prompts=(generation_prompt,),
                        stream=True,
                    ),
                    intent,
                )
                mtp_dispatch.stream_plan = planned.decision
                dispatch = _prepared_stream_dispatch(
                    planned,
                    breaker=app.state.hipengine_mtp_circuit_breaker,
                    engine=engine,
                    prompt=generation_prompt,
                    sampling=sampling,
                )
                await ensure_resident_context(
                    engine,
                    preparation_sampling(request),
                    phase="preparation",
                )
                _validate_context_budget(
                    effective_max_context_tokens(engine),
                    engine,
                    (generation_prompt,),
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
                generation_prompt = _with_admission_prepare_ms(
                    (generation_prompt,),
                    (time.perf_counter() - admission_started) * 1_000.0,
                )[0]
                return engine, sampling, dispatch, generation_prompt

        # Waiting for the session lock is part of the request deadline.
        return await _await_with_request_control(prepare_stream(), control)

    def submit_single_stream(
        generation_prompt: PromptInput,
        sampling: SamplingParams,
        mtp_dispatch: _MTPDispatch,
        request: CompletionRequest | ChatCompletionRequest,
        dispatch: _DispatchRoute,
        engine: Any,
    ) -> AsyncIterator[GenerationStreamChunk]:
        return generation_batcher.stream(
            (generation_prompt,),
            sampling,
            mtp_dispatch=mtp_dispatch,
            intent=dispatch.intent,
            thinking_policy=dispatch.intent.thinking_policy(
                config.speculative_mtp_thinking, _loaded_engine(app),
            ),
            route=dispatch.route,
            route_decision=dispatch.decision,
        )

    async def report_stream_failure(
        exc: Exception,
        *,
        endpoint: str,
        requested_model: str | None,
        raw_request: Request,
        request_at_fault: bool = True,
    ) -> tuple[OpenAIHTTPError, bool]:
        """Report the failure and return its error and partial usage eligibility.

        Replay precedes any partial usage and terminal events.
        """
        outcome = request_outcome(raw_request)
        if failure_http_error(exc) is None:
            # Backend exception formatting can itself fail. Count first.
            outcome.failed()
        error = generation_failure_http_error(
            exc, requested_model=requested_model, request_at_fault=request_at_fault,
        )
        outcome.failed(error)
        # An expired deadline can also be a cancellation. The answer decides.
        partial_usage = isinstance(exc, GenerationCancelled) and error.code == "cancelled"
        _log_stream_failure(
            endpoint,
            status_code=error.status_code,
            code=error.code,
            param=error.param,
            message=error.message,
        )
        await _maybe_write_stream_error_replay_artifact(
            config,
            raw_request,
            message=error.message,
            status_code=error.status_code,
            code=error.code,
            param=error.param,
            error_type=error.error_type,
            finish_details=error.finish_details,
            extra=error.extra,
            engine=getattr(app.state, "hipengine_llm", None),
        )
        return error, partial_usage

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
            ) = await prepare_single_stream(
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
                submit_single_stream(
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
            request_outcome(raw_request).answered(usage)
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
            error, partial_usage = await report_stream_failure(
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
            configured_max_context_tokens=configured_max_context_tokens(),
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
                depth=generation_batcher.queue_depth(),
                max_depth=generation_batcher.max_queue_size(),
                worker_active=generation_batcher.active(),
                active_requests=generation_batcher.active_requests(),
                max_active_requests=generation_batcher.max_active_requests(),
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
        configured_context = configured_max_context_tokens()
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
            return _capabilities_payload()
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

    def _capabilities_payload() -> dict[str, Any]:
        engine = getattr(app.state, "hipengine_llm", None)
        model_identity = _server_model_identity(config, engine)
        tokenizer_caps = _tokenizer_capability_flags(engine)
        chat_protocol_target = _model_chat_protocol_target(engine)
        chat_template_family = str(
            getattr(chat_protocol_target, "chat_template_family", "qwen")
        )
        reasoning_parser_name = str(
            getattr(chat_protocol_target, "reasoning_parser_name", "qwen_tags")
        )
        chat_tool_parser = getattr(chat_protocol_target, "chat_tool_parser", None)
        stream_logprobs = _engine_supports_stream_logprobs(engine)
        configured_context = configured_max_context_tokens()
        cached_context = getattr(app.state, "hipengine_effective_max_context_tokens", None)
        effective_context = configured_context if configured_context is not None else cached_context
        gguf_native_candidate = Path(str(config.model)).suffix.lower() == ".gguf"
        native_gpu_capability = {
            "enabled": _env_flag(
                "HIPENGINE_QWEN35_NATIVE_SAMPLER",
                default=True,
            ),
            "env": "HIPENGINE_QWEN35_NATIVE_SAMPLER",
            "disable_env": "HIPENGINE_QWEN35_NATIVE_SAMPLER=0",
            "scope": "paro_c1_and_serial_per_slot_c_gt_1",
            "c_gt_1": "serial_per_slot_when_all_rows_supported",
            "true_batched_c_gt_1": False,
            "default_path": True,
            "top_k_max": 64,
            "top_p_min_p": "exact_full_vocab_top_k_0_and_bounded_top_k",
            "selected_logprobs": True,
            "top_logprobs": {
                "full_vocab_top_k_0": True,
                "bounded_top_k": True,
                "max": 64,
                "constraint": "top_k=0 or top_logprobs <= top_k <= 64",
            },
            "processors": [
                "logit_bias",
                "repetition_penalty",
                "presence_penalty",
                "frequency_penalty",
                "suppress_token_ids",
                "min_tokens",
            ],
            "post_selection_controls": [
                "stop_token_ids",
                "stop_token_sequences",
            ],
            "unsupported": list(NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES),
        }
        if gguf_native_candidate:
            native_gpu_capability.update(
                {
                    "enable_env": "HIPENGINE_QWEN35_NATIVE_SAMPLER=1",
                    "scope": "gguf_resident_c1_and_dense_compatible_c_gt_1",
                    "c_gt_1": (
                        "single_batched_launch_when_compatible_else_native_rows"
                    ),
                    "true_batched_c_gt_1": True,
                    "default_path": True,
                    "unsupported": [
                        capability
                        for capability in NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES
                        if capability not in {"true_batched_c_gt_1", "gguf"}
                    ],
                }
            )
        return {
            "object": "hipengine.capabilities",
            "effective_env": _effective_hipengine_env(),
            "model": {
                "id": model_identity["id"],
                "path": config.model,
                "backend": model_identity["backend"],
                "quant": model_identity["quant"],
                "kv_capability": _kv_capability_provenance(engine),
                "execution_profile": _server_execution_profile(config, engine),
            },
            "context": {
                "configured_max_context_tokens": configured_context,
                "effective_max_context_tokens": None if effective_context is None else int(effective_context),
                "chat_default_max_tokens": config.chat_default_max_tokens,
                "chat_default_mode": "auto" if config.chat_default_max_tokens is None else "bounded",
                "overflow_policy_field": "session.context_overflow_policy",
                "default_overflow_policy": "reject",
                "overflow_policies": list(_SESSION_CONTEXT_OVERFLOW_POLICIES),
            },
            "tokenizer": {
                "tokenize": tokenizer_caps["tokenize"],
                "detokenize": tokenizer_caps["detokenize"],
                "count_tokens": tokenizer_caps["count_tokens"],
                "name": None if engine is None else type(engine).__name__,
            },
            "chat_template": {
                "family": chat_template_family,
                "reasoning_parser": reasoning_parser_name,
                "reasoning_tags": True,
                "tool_call_tags": True,
            },
            "features": {
                "completions": True,
                "chat_completions": True,
                "streaming": True,
                "stream_options": {
                    "include_usage": True,
                    "include_hipengine": True,
                },
                "stream_metadata": {
                    "metadata_version": 1,
                    "events": ["role", "delta", "tool_call", "done", "usage", "error"],
                    "timing": [
                        "elapsed_ms",
                        "ttft_ms",
                        "decode_elapsed_ms",
                        "decode_tokens_per_second",
                        "backend_*",
                    ],
                    "server_wall_timing": True,
                    "backend_prefill_timing": "GenerationTelemetry.timing_when_available",
                    "choice_phase": True,
                    "choice_finish_details": True,
                    "choice_generated_token_ids": (
                        "done_event_when_backend_supplies_exact_ids"
                    ),
                    "choice_token_accounting": tokenizer_caps["count_tokens"],
                    "choice_token_accounting_scopes": (
                        ["live_delta", "buffered_delta", "final_choice"]
                        if tokenizer_caps["count_tokens"]
                        else []
                    ),
                    "choice_decode_state": tokenizer_caps["count_tokens"],
                    "choice_decode_state_scopes": (
                        ["live_delta", "buffered_delta", "final_choice"]
                        if tokenizer_caps["count_tokens"]
                        else []
                    ),
                    "backend_telemetry_scopes": [
                        "live_chunk",
                        "buffered_delta_safe_decode_state",
                        "buffered_done",
                    ],
                    "live_many_chunks": {
                        "available": _engine_supports_stream_many(engine),
                        "source": "engine.stream_many_detailed",
                        "capability": "engine.supports_stream_many",
                        "requires_row_index": "GenerationTelemetry.decode_state.row_index",
                        "public_surfaces": [
                            "chat_answer_delta",
                            "chat_reasoning_delta",
                        ],
                        "safe_request_shape": {
                            "chat_n_gt_1": True,
                            "tools": False,
                            "structured_outputs": False,
                            "logprobs": False,
                            "stop": False,
                            "continuation": False,
                        },
                        "fallback": "buffered_scheduler_chunks_or_buffered_choice",
                    },
                    "buffered_scheduler_chunks": {
                        "source": "engine_or_wrapped_generator.last_batch_generation.scheduler_token_chunks",
                        "requires_single_http_request_batch": True,
                        "text_must_reconstruct_public_choice": True,
                        "public_surfaces": [
                            "completion_delta",
                            "chat_answer_delta",
                            "chat_reasoning_delta_without_logprobs",
                            "chat_reasoning_delta_with_private_logprobs",
                            "chat_content_logprob_delta",
                            "chat_structured_delta_validated",
                            "chat_tool_argument_delta_validated",
                        ],
                        "fallback_surfaces": [
                            "coalesced_multi_request_batch",
                            "raw_text_mismatch",
                            "invalid_tool_call",
                            "unmappable_tool_arguments",
                            "structured_validation_failure",
                            "unmappable_logprobs",
                        ],
                        "fallback_diagnostics": [
                            "choices[].hipengine.withheld_scheduler_tool_chunks",
                            "choices[].hipengine.withheld_scheduler_logprob_chunks",
                        ],
                    },
                    "routing": "stream_options.include_hipengine",
                    "kv_pool": "done_and_usage_events_when_engine_exposes_kv_pool_stats",
                },
                "choice_telemetry": _choice_telemetry_capability(),
                "generation_shape": {
                    "non_streaming": True,
                    "response_path": "hipengine.generation_shape",
                    "schema_version": 1,
                    "route_cap_scope": "queue_requests",
                    "separates": [
                        "automatic_route_decision",
                        "route_cap",
                        "queue_group_requests",
                        "queue_group_prompt_rows",
                        "backend_group_rows",
                        "verifier_rows",
                    ],
                    "streaming": False,
                },
                "exact_token_prompts": {
                    "completions": True,
                    "request_forms": ["token_ids", "token_id_rows"],
                    "direct_api": "LLM.generate_detailed/stream_detailed(token_id_rows, sampling_params)",
                    "streaming": True,
                    "streaming_mode": {
                        "single_row": "live",
                        "multiple_rows": "buffered",
                    },
                    "echo": False,
                    "response_identity": "hipengine.prompt_token_accounting",
                    "generated_id_oracle": "hipengine.token_accounting.choice_generated_token_ids",
                },
                "structured_outputs": _structured_outputs_capability(
                    tokenizer_backed=(
                        tokenizer_caps["tokenize"] and tokenizer_caps["detokenize"]
                    ),engine=engine
                ),
                "grammars": _grammar_capability(engine),
                "finish_details": True,
                "token_diagnostics": {
                    "tokenize": tokenizer_caps["tokenize"],
                    "detokenize": tokenizer_caps["detokenize"],
                    "count_tokens": tokenizer_caps["count_tokens"],
                    "fit_context": tokenizer_caps["count_tokens"],
                    "session_aware_chat": tokenizer_caps["count_tokens"],
                },
                "tools": _tools_capability(
                    tokenizer_backed=tokenizer_caps["tokenize"],
                    strict_decoding_backed=(
                        tokenizer_caps["tokenize"] and tokenizer_caps["detokenize"]
                    ),
                    tool_parser=chat_tool_parser,
                ),
                "multimodal": _multimodal_capability(config, engine=engine),
                "reasoning_controls": _reasoning_controls_capability(
                    tokenizer_backed=tokenizer_caps["tokenize"],
                    engine=engine,
                    include_diagnostics=True,
                ),
                "logprobs": {
                    "completions": True,
                    "chat": True,
                    "top_logprobs_max": 20,
                    "streaming": "live_chunk_metadata" if stream_logprobs else "buffered",
                    "live_chunk_metadata": stream_logprobs,
                    "live_chunk_metadata_capability": "engine.supports_stream_logprobs",
                    "chat_reasoning_private_stream_metadata": "choices[].hipengine.reasoning_logprobs",
                    "requires_backend_token_metadata": True,
                    "omission_reasons": [_LOGPROB_OMISSION_REASON, _PROMPT_LOGPROB_OMISSION_REASON],
                    "missing_backend_metadata_error": {
                        "code": "unsupported_feature",
                        "status_code": 501,
                        "param": "logprobs",
                    },
                },
                "request_timeouts": {
                    "timeout_ms": True,
                    "default_timeout_ms": config.request_timeout_ms,
                    "client_disconnect": True,
                    "cooperative_backend_deadline": True,
                    "cooperative_backend_cancel": True,
                    "preemptive_decode_cancel": False,
                },
            },
            "sampling": {
                "modes": ["greedy", "temperature"],
                "execution_modes": [
                    "greedy_fast",
                    "processed_argmax",
                    "host_logits_sample",
                    "gpu_sample",
                ],
                "parameters": [
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "repetition_penalty",
                    "presence_penalty",
                    "frequency_penalty",
                    "logit_bias",
                    "suppress_token_ids",
                    "min_tokens",
                    "eos_token_id",
                    "json_object_close_forcing",
                    "seed",
                    "n",
                    "stop",
                ],
                "native_gpu": native_gpu_capability,
                "speculative_mtp": _speculative_mtp_capability(config, engine=engine),
                "speculative": _speculative_provider_capability(config, engine=engine),
            },
            "cache": {
                "prefix_cache": prefix_cache_mode,
                "kv_storage": config.kv_storage,
                "kv_scale_dtype": config.kv_scale_dtype,
                "kv_scale_granularity": config.kv_scale_granularity,
            },
            "sessions": {
                "resident_context": True,
                "commit_policy": _session_commit_policy_capability(engine=engine),
                "continuations": _session_continuation_capability(),
                "metadata": _session_metadata_capability(config.max_chat_sessions),
            },
            "admission": _admission_capability(config, engine=engine),
            "song_generation": _song_generation_capability(config, engine=engine),
            "routing": {
                "loaded_model_count": 0 if engine is None else 1,
                "multiple_models": False,
            },
            "parallelism": _parallelism_capability(),
            "decode": _decode_capability_summary(engine),
            "errors": _error_taxonomy_manifest(),
            "unsupported_fields": _known_unsupported_fields(engine),
        }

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
        engine = get_llm()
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

        engine = get_llm()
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
        engine = get_llm()
        token_ids = tuple(int(token) for token in request.token_ids)
        text = await run_in_threadpool(_detokenize_ids, engine, token_ids, request.skip_special)
        return {
            "object": "hipengine.text",
            "text": text,
            "token_ids": list(token_ids),
        }

    @app.post("/v1/hipengine/count_tokens")
    async def count_tokens(request: TokenDiagnosticRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        engine = get_llm()
        max_context = effective_max_context_tokens(engine)
        rendered = await diagnostic_render_for_request(request, engine)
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
        engine = get_llm()
        max_context = effective_max_context_tokens(engine)
        rendered = await diagnostic_render_for_request(request, engine, apply_context_policy=True)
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

        outcome = request_outcome(raw_request)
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
            error, _ = await report_stream_failure(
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

        engine = get_llm()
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
            raise session_state_http_error(exc) from exc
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
        batch = await generate_with_request_control(expanded_prompts, request, control, raw_request)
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
        request_outcome(raw_request).ended()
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
            attached_engine = get_llm()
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
            engine = get_llm()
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
                    engine=engine, max_context_tokens=effective_max_context_tokens(engine),
                    # The media route admits one user message and no tools, so
                    # there is no transcript; the text-only ChatML check would
                    # reject the typed media parts.
                    validate_tool_transcript=isinstance(content, str),
                )
                if _request_completion_cap(chat_request) is None:
                    counter = getattr(engine, 'count_multimodal_tokens', None)
                    capacity = effective_max_context_tokens(engine)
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
                sampling = sampling_params(
                    chat_request, (prompt,), engine,
                    intent=speculation_intent(chat_request, engine, thinking), deadline_at=control.deadline_at,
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
                error = generation_failure_http_error(exc, requested_model=request.model)
                if isinstance(exc, (ValueError, NotImplementedError)):
                    error.param = "messages"
                request_outcome(raw_request).failed(error)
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
            outcome = request_outcome(raw_request)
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
            raise session_state_http_error(exc) from exc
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
                raise session_state_http_error(exc) from exc
            _apply_continuation_defaults(request, continuation)
            control = _request_control(config, request, raw_request)

            async def prepare_prompt() -> _ChatContextRender:
                async with session_lock:
                    engine = get_llm()
                    # A separately configured provider's request is not prepared here.
                    if not _speculation_intent(config, request, engine=engine).provider:
                        await ensure_resident_context(
                            engine,
                            preparation_sampling(request),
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
                    return await render_chat_context_for_request(
                        request,
                        engine,
                        apply_context_policy=True,
                    )

            prepared_prompt = await _await_with_request_control(prepare_prompt(), control)
            prompt = prepared_prompt.prompt
            generation_prompt = (
                prepared_prompt.prepared_prompt
                if prepared_prompt.prepared_prompt is not None
                else await _prepare_prompt_input_async(get_llm(), prompt)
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
                batch = await generate_with_request_control(
                    prompts,
                    request,
                    control,
                    raw_request,
                    fit_context_extra=fit_context_extra,
                    prepared_thinking=prepared_prompt.thinking,
                    resident_session_key=resident_session_key,
                )
            except OpenAIHTTPError as exc:
                await commit_chat_session_error(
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
            request_outcome(raw_request).ended()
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
                    async with session_lock:
                        engine = get_llm()
                        await ensure_resident_context(engine, preparation_sampling(request), phase="preparation")
                        if not _engine_supports_stream_many(engine):
                            return None
                        intent = speculation_intent(request, engine, prepared_thinking)
                        if intent.explicit_mtp or intent.provider:
                            # Live rows run without a route decision. Buffered
                            # generation plans speculation or refuses it by name.
                            return None
                        sampling = sampling_params(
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
                            effective_max_context_tokens(engine),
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
                        generation_batcher.stream(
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
                    request_outcome(raw_request).answered(usage)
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

            batch = await generate_with_request_control(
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
            error, _ = await report_stream_failure(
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
            error, _ = await report_stream_failure(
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
            ) = await prepare_single_stream(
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
                submit_single_stream(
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
            request_outcome(raw_request).answered(usage)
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
                    request_outcome(raw_request).failed(hard_error)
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
            error, partial_usage = await report_stream_failure(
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
