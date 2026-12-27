"""From a validated request to generated output, for every endpoint.

``GenerationService`` owns the engine handle, the order of admission steps and
the call into the batcher. Endpoints decide what to generate and how to present
it; they do not plan routes or prepare the engine.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from starlette.concurrency import run_in_threadpool

from hipengine import SamplingParams
from hipengine.generation import GenerationCancellationToken, GenerationStreamChunk, PromptInput
from hipengine.server.admission import _validate_context_budget, _validate_generation_request
from hipengine.server.batcher import (
    _GeneratedBatch,
    _GenerationBatcher,
    _QueuedBatchResult,
    _queue_generation_shape,
)
from hipengine.server.chat_prompt import _render_chat_prompt_for_request
from hipengine.server.config import (
    ServerConfig,
    _GGUF_DEFAULT_AR_MAX_ACTIVE_REQUESTS,
    _gguf_mtp_batch_route_max_active_requests,
    _server_model_uses_gguf,
)
from hipengine.server.continuations import _session_cache_action
from hipengine.server.engine_calls import (
    _backend_generation_group_shape,
    _backend_scheduler_token_chunks,
    _coerce_generation_output,
    _generate_detailed,
    _row_seeds_for_request,
    _validate_logprob_details,
)
from hipengine.server.engine_probes import _engine_supports_stream_many
from hipengine.server.error_payloads import _deadline_exceeded_error
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.finish import _stop_texts, _with_hidden_stop
from hipengine.server.metrics_collection import _kv_pool_stream_payload_async
from hipengine.server.model_lifecycle import ModelBuildSpec, ModelLifecycle
from hipengine.server.prompt_tokens import (
    _prepare_prompt_inputs_async,
    _request_logprobs_enabled,
    _request_max_tokens,
    _request_n,
    _request_top_logprobs,
    _with_admission_prepare_ms,
)
from hipengine.server.request_control import (
    _RequestLifecycle,
    _deadline_detail_from_outputs,
    _raise_for_request_control,
)
from hipengine.server.request_log import (
    _generation_output_kv_request_bytes,
    _generation_output_timing,
    _log_request_info,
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
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.speculation_intent import SpeculationIntent, _speculation_intent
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
    _session_key_for_route,
)
from hipengine.server.thinking import _ThinkingControl, _request_thinking_control
from hipengine.server.usage import _usage


@dataclass(frozen=True)
class ChatPreparation:
    """What rendering a chat prompt already settled for its generation."""

    thinking: _ThinkingControl | None = None
    resident_session_key: str | None = None
    fit_context_extra: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class AdmittedGeneration:
    """A request ready to run: its engine, prepared rows, sampling and route."""

    engine: Any
    prompts: tuple[PromptInput, ...]
    sampling: SamplingParams
    dispatch: _DispatchRoute
    # What the engine leaves out at the end of an answer, by its tokens.
    stop_texts: Mapping[tuple[int, ...], str] = field(default_factory=dict)


@dataclass(frozen=True)
class LiveGeneration:
    """A generation whose chunks are read as they are produced."""

    admitted: AdmittedGeneration
    # Enters the queue. Call it once the response is ready to send chunks.
    submit: Callable[[], AsyncIterator[GenerationStreamChunk]]
    # Filled in as the route really runs; ``None`` when no route was planned.
    receipt: _MTPDispatch | None


class GenerationService:
    """Admit requests and run them on the one loaded engine."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        *,
        context: ResidentContext,
        failures: FailureReporter,
        mtp_circuit_breaker: _MTPCircuitBreaker,
        llm_factory: Callable[..., Any],
    ) -> None:
        self.config = config
        self.state = state
        self._context = context
        self._failures = failures
        self._llm_factory = llm_factory
        # Held only for short model and prompt preparation, never to generate.
        self.preparation_lock = asyncio.Lock()
        self.lifecycle = ModelLifecycle(
            mtp_circuit_breaker=mtp_circuit_breaker,
            log_effective_mtp=context.log_effective_mtp_once,
            shutdown_grace_seconds=config.shutdown_grace_seconds,
        )
        llm = state.hipengine_llm
        self._build_spec = ModelBuildSpec(
            model=config.model,
            backend=config.backend,
            quant=config.quant,
            execution_profile=config.execution_profile,
            ar_packed_decode=config.ar_packed_decode,
            ar_stream_decode=config.ar_stream_decode,
            max_active_requests=config.max_active_requests,
            max_sequence_length=config.max_context_tokens,
            dms=config.dms,
            prefix_cache=state.hipengine_prefix_cache_mode,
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
        self.batcher = _GenerationBatcher(
            engine_factory=self.engine,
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

    def engine(self) -> Any:
        if self.state.hipengine_llm is None:
            engine = self.lifecycle.build_engine(self._build_spec, self._llm_factory)
            self.state.hipengine_llm = engine
            self.lifecycle.attach_engine(
                self.state.hipengine_llm,
                newly_built=True,
                readiness=self.state.hipengine_readiness,
            )
        else:
            self.lifecycle.attach_engine(
                self.state.hipengine_llm,
                newly_built=False,
                readiness=self.state.hipengine_readiness,
            )
        return self.state.hipengine_llm

    def speculation_intent(
        self,
        request: CompletionRequest | ChatCompletionRequest,
        engine: Any,
        prepared_thinking: _ThinkingControl | None = None,
    ) -> SpeculationIntent:
        limits = {}
        # A resumed prompt is already rendered and accepts no reasoning limits.
        if isinstance(request, ChatCompletionRequest) and request.continuation_id is None:
            limits["thinking_limits"] = _request_thinking_control(
                request, engine, chat_default_max_tokens=self.config.chat_default_max_tokens,
                prepared=prepared_thinking,
            ).requested
        return _speculation_intent(self.config, request, engine=engine, **limits)

    def sampling_params(
        self,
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
            request, prompts, engine, self._context.effective_max_tokens(engine),
            chat_default_max_tokens=self.config.chat_default_max_tokens,
        )
        uses_stored_chat_prompt = isinstance(request, ChatCompletionRequest) and request.continuation_id is not None
        thinking_budget = (
            _thinking_budget_sampling_kwargs(
                self.config,
                request,
                intent=intent,
                engine=engine,
                max_context_tokens=self._context.effective_max_tokens(engine),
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
                chat_default_max_tokens=self.config.chat_default_max_tokens,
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
                chat_default_max_tokens=self.config.chat_default_max_tokens,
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
                chat_default_max_tokens=self.config.chat_default_max_tokens,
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
            kv_storage=request.kv_storage or self.config.kv_storage,
            kv_scale_dtype=request.kv_scale_dtype or self.config.kv_scale_dtype,
            kv_scale_granularity=request.kv_scale_granularity or self.config.kv_scale_granularity,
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

    def chat_prompt(self, request: ChatCompletionRequest, engine: Any) -> str:
        max_context = self._context.effective_max_tokens(engine)
        prompt, _thinking = _render_chat_prompt_for_request(
            request,
            chat_default_max_tokens=self.config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=max_context,
        )
        return prompt

    async def _admit(
        self,
        prompts: Sequence[PromptInput],
        request: CompletionRequest | ChatCompletionRequest,
        lifecycle: _RequestLifecycle,
        chat: ChatPreparation,
        *,
        stream: bool,
    ) -> AdmittedGeneration:
        """Resolve sampling, route and context for one request, in that order.

        The caller holds ``preparation_lock``.
        """

        control = lifecycle.control
        # The lock can become available while request control drains a cancelled
        # waiter. Do not start engine work during that drain.
        await _raise_for_request_control(control)
        control.cancellation_token.raise_if_cancelled()
        engine = self.engine()
        rows = tuple(await _prepare_prompt_inputs_async(engine, prompts))
        started = time.perf_counter()
        intent = self.speculation_intent(request, engine, chat.thinking)
        sampling = self.sampling_params(
            request,
            rows,
            engine,
            intent=intent,
            deadline_at=control.deadline_at,
            cancellation_token=control.cancellation_token,
            prepared_thinking=chat.thinking,
            resident_session_key=_session_key_for_route(engine, intent, chat.resident_session_key),
        )
        if _request_n(request) > 1:
            sampling = replace(
                sampling, row_seeds=_row_seeds_for_request(request.seed, len(rows)),
            )
        dispatch = _DispatchRoute(
            *_generation_route_for_request(
                self.config, intent, engine=engine, sampling=sampling, prompts=rows, stream=stream,
            ),
            intent,
        )
        await self._context.ensure(
            engine, self._context.preparation_sampling(request), phase="preparation",
        )
        _validate_context_budget(
            self._context.effective_max_tokens(engine),
            engine,
            rows,
            sampling,
            fit_context_extra=chat.fit_context_extra,
            error_extra=self._failures.route_rejection_extra(
                requested_model=request.model, reason="context_overflow", engine=engine,
            ),
        )
        rows = tuple(
            _with_admission_prepare_ms(rows, (time.perf_counter() - started) * 1_000.0)
        )
        stop_texts = {}
        if sampling.stop_token_ids or sampling.stop_token_sequences:
            stop_texts = await run_in_threadpool(_stop_texts, engine, sampling)
        return AdmittedGeneration(engine, rows, sampling, dispatch, stop_texts)

    async def generate(
        self,
        prompts: Sequence[PromptInput],
        request: CompletionRequest | ChatCompletionRequest,
        lifecycle: _RequestLifecycle,
        chat: ChatPreparation = ChatPreparation(),
    ) -> _GeneratedBatch:
        """Generate every row before returning, for a buffered or replayed response."""

        try:
            batch = await lifecycle.run(self._generate(prompts, request, lifecycle, chat))
        except OpenAIHTTPError as exc:
            await lifecycle.failed(exc)
            raise
        # Noted here, not in ``_generate``: a deadline can expire first and
        # discard the partial answer the engine still returns.
        lifecycle.outcome.answered(batch.usage)
        return batch

    async def _generate(
        self,
        prompts: Sequence[PromptInput],
        request: CompletionRequest | ChatCompletionRequest,
        lifecycle: _RequestLifecycle,
        chat: ChatPreparation,
    ) -> _GeneratedBatch:
        started = time.perf_counter()
        try:
            _validate_generation_request(
                self.config,
                request,
                engine=getattr(self.state, "hipengine_llm", None),
                route_unsupported_grammar=True,
            )
            async with self.preparation_lock:
                admitted = await self._admit(
                    prompts, request, lifecycle, chat, stream=bool(request.stream),
                )
            result = await self._run_buffered(admitted, request)
        except Exception as exc:
            # The caller counts it: a deadline it saw first replaces this error.
            error = self._failures.generation_error(exc, requested_model=request.model)
            if error is exc:
                raise
            raise error from exc
        batch = _generated_batch(admitted, request, result)
        if self.config.info:
            _log_request_info(
                config=self.config,
                request=request,
                usage=batch.usage,
                timing=_generation_output_timing(batch.details),
                kv_pool=await _kv_pool_stream_payload_async(admitted.engine),
                kv_request_bytes=_generation_output_kv_request_bytes(batch.details),
                wall_ms=(time.perf_counter() - started) * 1000.0,
            )
        return batch

    async def _run_buffered(
        self, admitted: AdmittedGeneration, request: CompletionRequest | ChatCompletionRequest,
    ) -> _QueuedBatchResult:
        engine, prompts, sampling = admitted.engine, admitted.prompts, admitted.sampling
        dispatch = admitted.dispatch
        if _request_logprobs_enabled(request):
            dispatch = _DispatchRoute(
                *_resolve_realized_generation_route(
                    dispatch.route,
                    intent=dispatch.intent,
                    group_rows=len(prompts),
                    sampling=sampling,
                    precomputed_decision=dispatch.decision,
                    engine=engine,
                ),
                dispatch.intent,
            )
            # A logprob belongs to the token the route committed, and a
            # speculative cycle commits several at once from verified rows the
            # direct call below never sees. A logprobs request the plan admits
            # to a speculative route, MTP or a separate provider, therefore goes
            # through the batcher like any other request, which is also the only
            # path that can produce the metadata. A request the plan does not
            # admit keeps the direct autoregressive call it has always used.
            if not dispatch.speculates:
                return await self._run_direct(engine, prompts, sampling, dispatch)
        queued = await self.batcher.submit(
            prompts,
            sampling,
            detailed=True,
            include_batch_metadata=True,
            intent=dispatch.intent,
            thinking_policy=self._thinking_policy(dispatch.intent),
            route=dispatch.route,
            route_decision=dispatch.decision,
        )
        return queued if isinstance(queued, _QueuedBatchResult) else _QueuedBatchResult(queued)

    async def _run_direct(
        self,
        engine: Any,
        prompts: tuple[PromptInput, ...],
        sampling: SamplingParams,
        dispatch: _DispatchRoute,
    ) -> _QueuedBatchResult:
        await self.batcher.after_startup_smoke()
        outputs = await _generate_detailed(engine, prompts, sampling)
        return _QueuedBatchResult(
            outputs=outputs,
            scheduler_token_chunks=_backend_scheduler_token_chunks(engine),
            generation_shape=_queue_generation_shape(
                route=dispatch.route,
                route_cap=self.batcher._route_request_cap(dispatch.route),
                route_cap_applied=False,
                queue_group_id=f"direct-{uuid.uuid4().hex}",
                queue_request_count=1,
                queue_prompt_rows=len(prompts),
                item_index=0,
                item_prompt_offset=0,
                item_prompt_rows=len(prompts),
                backend_groups=(_backend_generation_group_shape(engine, input_rows=len(prompts)),),
                route_decision=dispatch.decision,
            ),
        )

    def _thinking_policy(self, intent: SpeculationIntent) -> str:
        return intent.thinking_policy(
            self.config.speculative_mtp_thinking, getattr(self.state, "hipengine_llm", None),
        )

    async def start_stream(
        self,
        prompt: PromptInput,
        request: CompletionRequest | ChatCompletionRequest,
        lifecycle: _RequestLifecycle,
        chat: ChatPreparation = ChatPreparation(),
    ) -> LiveGeneration:
        """Admit one live row, for a response that submits it when it can send."""

        async def admit() -> LiveGeneration:
            async with self.preparation_lock:
                admitted = await self._admit((prompt,), request, lifecycle, chat, stream=True)
            receipt = _MTPDispatch()
            receipt.stream_plan = admitted.dispatch.decision
            dispatch = _prepared_stream_dispatch(
                admitted.dispatch,
                breaker=self.state.hipengine_mtp_circuit_breaker,
                engine=admitted.engine,
                prompt=admitted.prompts[0],
                sampling=admitted.sampling,
            )
            return LiveGeneration(
                replace(admitted, dispatch=dispatch),
                lambda: self.batcher.stream(
                    admitted.prompts,
                    admitted.sampling,
                    mtp_dispatch=receipt,
                    intent=dispatch.intent,
                    thinking_policy=self._thinking_policy(dispatch.intent),
                    route=dispatch.route,
                    route_decision=dispatch.decision,
                ),
                receipt,
            )

        # Waiting for the lock is part of the request deadline.
        return await lifecycle.run(admit())

    async def start_live_rows(
        self,
        prompts: Sequence[PromptInput],
        request: ChatCompletionRequest,
        lifecycle: _RequestLifecycle,
        chat: ChatPreparation,
    ) -> LiveGeneration | None:
        """Admit several live rows, or return ``None`` if they must be buffered.

        Live rows run without a route decision, so a request that names
        speculation is left to buffered generation, which plans or refuses it.
        """

        async def admit() -> LiveGeneration | None:
            async with self.preparation_lock:
                engine = self.engine()
                # A lazily loaded engine reports its streaming surface once prepared.
                await self._context.ensure(
                    engine, self._context.preparation_sampling(request), phase="preparation",
                )
                if not _engine_supports_stream_many(engine):
                    return None
                intent = self.speculation_intent(request, engine, chat.thinking)
                if intent.explicit_mtp or intent.provider:
                    return None
                admitted = await self._admit(prompts, request, lifecycle, chat, stream=True)
            return LiveGeneration(
                admitted,
                lambda: self.batcher.stream(admitted.prompts, admitted.sampling),
                None,
            )

        return await lifecycle.run(admit())


def _generated_batch(
    admitted: AdmittedGeneration,
    request: CompletionRequest | ChatCompletionRequest,
    result: _QueuedBatchResult,
) -> _GeneratedBatch:
    """Check what the engine returned and count its tokens."""

    details = [_coerce_generation_output(item) for item in result.outputs]
    deadline_detail = _deadline_detail_from_outputs(details)
    if deadline_detail is not None:
        raise _deadline_exceeded_error(deadline_detail)
    outputs = [item.text for item in details]
    if len(outputs) != len(admitted.prompts):
        raise OpenAIHTTPError(
            500,
            f"generator returned {len(outputs)} outputs for {len(admitted.prompts)} prompts",
            error_type="server_error",
            code="bad_generator_output",
        )
    if _request_logprobs_enabled(request):
        _validate_logprob_details(details, outputs)
    usage = _usage(admitted.engine, admitted.prompts, outputs, details=details)
    details = [_with_hidden_stop(item, admitted.stop_texts) for item in details]
    return _GeneratedBatch(
        outputs=[item.text for item in details],
        usage=usage,
        details=details,
        prepared_prompts=admitted.prompts,
        scheduler_token_chunks=result.scheduler_token_chunks,
        generation_shape=result.generation_shape,
        mtp_dispatch=result.mtp_dispatch,
    )
