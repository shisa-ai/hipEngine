"""``POST /v1/completions``: raw prompts in, text or events out."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse

from hipengine.generation import GenerationStreamChunk, PromptInput, TokenLogprob
from hipengine.server.admission import (
    _engine_supports_stream_logprobs,
    _validate_generation_request,
    _validate_model,
)
from hipengine.server.batcher import _GeneratedBatch
from hipengine.server.buffered_response import batch_metadata
from hipengine.server.chat_sessions import ContinuationRecord
from hipengine.server.config import ServerConfig, _served_generation_surfaces
from hipengine.server.continuation_handles import ContinuationHandles
from hipengine.server.continuations import (
    _mark_structured_length_failure,
    _session_cache_action,
    _validate_continuation_resume_request,
)
from hipengine.server.engine_calls import (
    _coalesce_stream_logprobs,
    _coerce_generation_stream_chunk,
    _output_from_stream_chunk,
)
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.finish import (
    _LiteralStopStream,
    _apply_stop,
    _finish_details_payload,
    _finish_reason_for_output,
    _iterate_with_literal_stops,
    _literal_stop_terminal_chunk,
)
from hipengine.server.generation_service import GenerationService
from hipengine.server.generation_stream import (
    COMPLETION_STREAM,
    GenerationStream,
    live_route_metadata,
    live_row_usage,
)
from hipengine.server.logprob_payloads import _completion_logprobs, _completion_stream_logprobs
from hipengine.server.prompt_tokens import (
    _choice_request_id,
    _expand_prompts_for_n,
    _normalize_prompts,
    _request_logprobs_enabled,
    _request_n,
)
from hipengine.server.replay import _maybe_write_agentic_result_replay_artifact
from hipengine.server.request_control import _RequestLifecycle
from hipengine.server.schemas import CompletionRequest
from hipengine.server.songs import _require_text_surface
from hipengine.server.sse import (
    _attach_choice_telemetry,
    _completion_stream,
    _completion_stream_done,
    _stream_chunk_generated_token_total,
    _stream_include_usage,
    _stream_token_accounting,
)
from hipengine.server.stream_events import completion_delta, stream_usage_token_payload
from hipengine.server.structured_requests import (
    _structured_length_failure_reason,
    _structured_output_failure_reason,
    _structured_result_validation,
)
from hipengine.server.usage import _exact_prompt_token_accounting


class CompletionEndpoint:
    """Turn completion requests into generations, and those into responses."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        *,
        service: GenerationService,
        failures: FailureReporter,
        continuations: ContinuationHandles,
    ) -> None:
        self._config = config
        self._state = state
        self._service = service
        self._failures = failures
        self._continuations = continuations

    @property
    def _engine(self) -> Any | None:
        return getattr(self._state, "hipengine_llm", None)

    async def respond(
        self, request: CompletionRequest, raw_request: Request, auth_principal: str,
    ) -> dict[str, Any] | StreamingResponse:
        _validate_model(self._config, request.model, engine=self._engine)
        _require_text_surface(
            _served_generation_surfaces(self._state), endpoint="/v1/completions",
        )
        _validate_generation_request(
            self._config, request, engine=self._engine, route_unsupported_grammar=True,
        )
        _validate_continuation_resume_request(request)
        resumed = await self._continuations.take(
            request, endpoint="completion", auth_principal=auth_principal,
        )
        prompts = _normalize_prompts(request.prompt) if resumed is None else resumed.resume_prompts()
        rows = _expand_prompts_for_n(prompts, _request_n(request))
        async with self._failures.lifecycle(request, raw_request) as lifecycle:
            if request.stream and self._can_stream_live(request, rows):
                stream = self._stream(request, raw_request, lifecycle, rows)
                return stream.respond(self._live_events(rows[0], request, lifecycle, stream))
            batch = await self._service.generate(rows, request, lifecycle)
            response, texts = await self._response(request, auth_principal, rows, batch, resumed)
            await _maybe_write_agentic_result_replay_artifact(
                self._config, raw_request, response, engine=self._engine,
            )
            if not request.stream:
                return response
            stream = self._stream(request, raw_request, lifecycle, rows)
            return stream.respond(self._replayed_events(request, response, batch, texts, stream))

    def _can_stream_live(self, request: CompletionRequest, rows: Sequence[PromptInput]) -> bool:
        return (
            len(rows) == 1
            and not request.echo
            and (not _request_logprobs_enabled(request) or _engine_supports_stream_logprobs(self._engine))
            and not _structured_result_validation(request)
        )

    def _stream(
        self,
        request: CompletionRequest,
        raw_request: Request,
        lifecycle: _RequestLifecycle,
        rows: Sequence[PromptInput],
    ) -> GenerationStream:
        return GenerationStream(
            COMPLETION_STREAM, self._config, self._state, failures=self._failures,
            lifecycle=lifecycle, request=request, raw_request=raw_request, prompts=rows,
        )

    async def _response(
        self,
        request: CompletionRequest,
        auth_principal: str,
        prompts: Sequence[PromptInput],
        batch: _GeneratedBatch,
        resumed: ContinuationRecord | None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Build the whole response and the text of each choice."""

        response_id = f"cmpl-{uuid.uuid4().hex}"
        n = _request_n(request)
        choices: list[dict[str, Any]] = []
        final_texts: list[str] = []
        generated_texts: list[str] = []
        for index, (prompt, output, detail) in enumerate(
            zip(prompts, batch.outputs, batch.details, strict=True)
        ):
            if resumed is not None:
                output = f"{resumed.generated_texts[index]}{output}"
            generated_text, finish_reason, matched_stop = _apply_stop(output, request.stop)
            server_stop = generated_text != output
            finish_reason = _finish_reason_for_output(detail, finish_reason, server_stop=server_stop)
            text = prompt + generated_text if request.echo else generated_text
            structured_failure = _structured_output_failure_reason(
                request, generated_text, finish_reason,
            )
            if structured_failure is not None:
                finish_reason = "stop"
                text = ""
            length_failure = _structured_length_failure_reason(request, generated_text, finish_reason)
            choice = {
                "text": text,
                "index": index,
                "logprobs": (
                    _completion_logprobs(
                        detail, generated_text, echo_text=prompt if request.echo else "",
                    )
                    if request.logprobs is not None
                    else None
                ),
                "finish_reason": finish_reason,
                "finish_details": _finish_details_payload(
                    detail,
                    finish_reason,
                    reason_override=(
                        structured_failure or length_failure or ("stop" if server_stop else None)
                    ),
                    cache_action=_session_cache_action(request),
                    matched_stop=matched_stop,
                ),
            }
            _mark_structured_length_failure(request, length_failure, choice["finish_details"])
            await self._continuations.offer(
                choice,
                request,
                endpoint="completion",
                auth_principal=auth_principal,
                prompt=prompt if resumed is None else resumed.prompts[index],
                generated_text=generated_text,
                detail=detail,
            )
            _attach_choice_telemetry(choice, detail)
            if n > 1:
                choice["request_id"] = _choice_request_id(response_id, index // n, index % n)
            choices.append(choice)
            final_texts.append(text)
            generated_texts.append(generated_text)
        metadata = batch_metadata(self._config, request, self._engine, batch, generated_texts)
        prompt_accounting = _exact_prompt_token_accounting(batch.prepared_prompts)
        if prompt_accounting is not None:
            metadata["prompt_token_accounting"] = prompt_accounting
        response = {
            "id": response_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": self._config.model_id,
            "choices": choices,
            "usage": batch.usage,
            "hipengine": metadata,
        }
        return response, final_texts

    async def _replayed_events(
        self,
        request: CompletionRequest,
        response: dict[str, Any],
        batch: _GeneratedBatch,
        texts: Sequence[str],
        stream: GenerationStream,
    ) -> AsyncGenerator[str, None]:
        """Send an answer that had to be complete before it could be streamed."""

        stream.response_id = response["id"]
        stream.created = response["created"]
        stream.answered(batch.usage)
        for event in stream.event(
            _completion_stream,
            texts,
            response["choices"],
            details=batch.details,
            generation_shape=batch.generation_shape,
            mtp_dispatch=batch.mtp_dispatch,
            usage=batch.usage if _stream_include_usage(request) else None,
            token_accounting=(
                _stream_token_accounting(self._engine) if stream.include_hipengine else None
            ),
            kv_pool=await stream.kv_pool(),
            done_phase="structured" if _structured_result_validation(request) else "done",
            scheduler_token_chunks=batch.scheduler_token_chunks,
        ):
            yield event

    async def _live_events(
        self,
        prompt: PromptInput,
        request: CompletionRequest,
        lifecycle: _RequestLifecycle,
        stream: GenerationStream,
    ) -> AsyncGenerator[str, None]:
        """Send one row's text as the engine produces it."""

        live = await self._service.start_stream(prompt, request, lifecycle)
        engine = live.admitted.engine
        stream.prompts = live.admitted.prompts
        stream.resolve_routing()
        accounting = _stream_token_accounting(engine) if stream.include_hipengine else None
        stops = _LiteralStopStream(request.stop, live.admitted.stop_texts)
        pending_logprobs: list[TokenLogprob] = []
        last_chunk: GenerationStreamChunk | None = None
        async for token in _iterate_with_literal_stops(live.submit(), lifecycle.control, stops):
            # A byte-level tokenizer publishes incomplete UTF-8 as a chunk with
            # no text. Its record still belongs to the character that completes
            # next, so hold it rather than dropping it.
            chunk = _coalesce_stream_logprobs(
                _coerce_generation_stream_chunk(token), pending_logprobs,
            )
            last_chunk = chunk
            if not chunk.text:
                continue
            stream.text[0].append(chunk.text)
            yield stream.event(
                completion_delta,
                chunk.text,
                logprobs=(
                    _completion_stream_logprobs(chunk) if _request_logprobs_enabled(request) else None
                ),
                tokens=(
                    None
                    if accounting is None
                    else accounting.observe(
                        "answer",
                        chunk.text,
                        cumulative_tokens=_stream_chunk_generated_token_total(chunk),
                    )
                ),
                stream_chunk=chunk,
            )
        stream.generation_finished()
        raw_text = stops.raw_text if stops.stops else "".join(stream.text[0])
        text, finish_reason, matched_stop = _apply_stop(raw_text, request.stop)
        done_chunk = _literal_stop_terminal_chunk(last_chunk, stops.matched)
        detail = _output_from_stream_chunk(done_chunk, raw_text)
        finish_reason = _finish_reason_for_output(detail, finish_reason, server_stop=stops.matched)
        usage = live_row_usage(engine, live.admitted.prompts, text, detail)
        stream.answered(usage)
        await stream.log_answer(last_chunk)
        yield stream.event(
            _completion_stream_done,
            finish_reason,
            finish_details=_finish_details_payload(
                detail,
                finish_reason,
                cache_action=_session_cache_action(request),
                matched_stop=matched_stop,
            ),
            tokens=None if accounting is None else stream_usage_token_payload(usage, accounting),
            stream_chunk=done_chunk,
            extra_hipengine=live_route_metadata(live, detail),
            kv_pool=await stream.kv_pool(),
        )
