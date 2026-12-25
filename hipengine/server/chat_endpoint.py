"""``POST /v1/chat/completions``: messages in, a message or events out."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse

from hipengine.generation import GenerationOutput, PromptInput
from hipengine.generation.prompt_images import prompt_images
from hipengine.server.admission import (
    _chat_live_many_streaming_allowed,
    _engine_supports_stream_logprobs,
    _validate_generation_request,
    _validate_model,
)
from hipengine.server.buffered_response import batch_metadata
from hipengine.server.chat_answer import ChatAnswer, interpret_chat_output
from hipengine.server.chat_context import ChatContext
from hipengine.server.chat_media_endpoint import ChatMediaEndpoint
from hipengine.server.chat_prompt import _reasoning_initially_open_for_prompt
from hipengine.server.chat_sessions import ChatSessionStore, ContinuationRecord, SessionStateError
from hipengine.server.chat_stream import live_chat_events, live_row_events, replayed_choice_events
from hipengine.server.config import (
    ServerConfig,
    _model_chat_protocol_target,
    _served_generation_surfaces,
)
from hipengine.server.continuation_handles import ContinuationHandles
from hipengine.server.continuations import (
    _resident_chat_session_key,
    _session_cache_action,
    _session_id,
    _settle_session_cache_action,
    _validate_continuation_resume_request,
)
from hipengine.server.diagnostics import _ChatContextRender
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.generation_service import ChatPreparation, GenerationService
from hipengine.server.generation_stream import CHAT_STREAM, GenerationStream
from hipengine.server.logprob_payloads import _chat_visible_content_logprobs
from hipengine.server.prompt_tokens import (
    _choice_request_id,
    _prepare_prompt_input_async,
    _request_n,
)
from hipengine.server.replay import _maybe_write_agentic_result_replay_artifact
from hipengine.server.request_control import _RequestLifecycle
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import ChatCompletionRequest
from hipengine.server.songs import _require_text_surface
from hipengine.server.speculation_intent import _speculation_intent
from hipengine.server.sse import _attach_choice_telemetry
from hipengine.server.structured_requests import (
    _chat_response_format_text,
    _structured_result_validation,
)
from hipengine.server.usage import _reasoning_control_metadata, _set_reasoning_usage


@dataclass(frozen=True)
class _ChatTurn:
    """One admitted chat request: its prompt, and the session it continues."""

    request: ChatCompletionRequest
    raw_request: Request
    auth_principal: str
    lifecycle: _RequestLifecycle
    prompt: str
    generation_prompt: PromptInput
    preparation: ChatPreparation
    resumed: ContinuationRecord | None
    reasoning_initially_open: bool
    reset_session: bool = False
    commit_base_messages: tuple[dict[str, Any], ...] | None = None

    @property
    def rows(self) -> tuple[PromptInput, ...]:
        return (self.generation_prompt,) * _request_n(self.request)


class ChatEndpoint:
    """Turn chat requests into generations, and those into responses."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        *,
        context: ResidentContext,
        service: GenerationService,
        failures: FailureReporter,
        continuations: ContinuationHandles,
        chat_context: ChatContext,
        sessions: ChatSessionStore,
    ) -> None:
        self._config = config
        self._state = state
        self._context = context
        self._service = service
        self._failures = failures
        self._continuations = continuations
        self._chat_context = chat_context
        self._sessions = sessions
        self._media = ChatMediaEndpoint(
            config, state, context=context, service=service, failures=failures,
        )

    @property
    def _engine(self) -> Any | None:
        return getattr(self._state, "hipengine_llm", None)

    async def respond(
        self, request: ChatCompletionRequest, raw_request: Request, auth_principal: str,
    ) -> dict[str, Any] | StreamingResponse:
        _validate_model(self._config, request.model, engine=self._engine)
        _require_text_surface(
            _served_generation_surfaces(self._state),
            endpoint="/v1/chat/completions",
        )
        _validate_generation_request(
            self._config, request, engine=self._engine, route_unsupported_grammar=True,
        )
        _validate_continuation_resume_request(request)
        media = self._media.extract(request)
        if media is not None:
            async with self._failures.lifecycle(request, raw_request) as lifecycle:
                return await self._media.respond(request, media, lifecycle)
        try:
            reserved = await self._sessions.reserve(
                _session_id(request),
                cache_action=_session_cache_action(request),
                continuation_id=request.continuation_id,
                requested_model=request.model,
            )
        except SessionStateError as exc:
            raise self._failures.session_error(exc) from exc
        async with self._failures.lifecycle(request, raw_request) as lifecycle:
            lifecycle.on_end(partial(self._sessions.release, reserved))
            turn = await self._prepare(request, raw_request, auth_principal, lifecycle)
            if request.stream:
                return self._respond_with_stream(turn)
            return await self._respond_buffered(turn)

    async def _prepare(
        self,
        request: ChatCompletionRequest,
        raw_request: Request,
        auth_principal: str,
        lifecycle: _RequestLifecycle,
    ) -> _ChatTurn:
        resumed = await self._continuations.take(
            request, endpoint="chat", auth_principal=auth_principal,
        )
        rendered = await lifecycle.run(self._render(request, resumed))
        generation_prompt = rendered.prepared_prompt
        if generation_prompt is None:
            generation_prompt = await _prepare_prompt_input_async(
                self._service.engine(), rendered.prompt,
            )
        # From here a failed turn still belongs to its session.
        lifecycle.on_failure(partial(self._chat_context.commit_error, request))
        return _ChatTurn(
            request=request,
            raw_request=raw_request,
            auth_principal=auth_principal,
            lifecycle=lifecycle,
            prompt=rendered.prompt,
            generation_prompt=generation_prompt,
            preparation=ChatPreparation(
                thinking=rendered.thinking,
                resident_session_key=(
                    _resident_chat_session_key(auth_principal, request)
                    if _request_n(request) == 1
                    else None
                ),
                fit_context_extra=rendered.fit_context_extra,
            ),
            resumed=resumed,
            reasoning_initially_open=_reasoning_initially_open_for_prompt(
                self._engine, generation_prompt,
            ),
            reset_session=rendered.reset_session_on_commit,
            commit_base_messages=rendered.commit_base_messages,
        )

    async def _render(
        self, request: ChatCompletionRequest, resumed: ContinuationRecord | None,
    ) -> _ChatContextRender:
        async with self._service.preparation_lock:
            engine = self._service.engine()
            # A separately configured provider's request is not prepared here.
            if not _speculation_intent(self._config, request, engine=engine).provider:
                await self._context.ensure(
                    engine, self._context.preparation_sampling(request), phase="preparation",
                )
            if resumed is not None:
                prompt = resumed.resume_prompts()[0]
                return _ChatContextRender(
                    prompt=prompt,
                    render_request=request,
                    prefix_messages=(),
                    prepared_prompt=await _prepare_prompt_input_async(engine, prompt),
                )
            if not request.messages:
                raise OpenAIHTTPError(
                    400, "messages must not be empty", code="invalid_request", param="messages",
                )
            return await self._chat_context.render(request, engine, apply_context_policy=True)

    async def _commit(
        self, turn: _ChatTurn, message: Mapping[str, Any], cache_action: str | None, raw_output: str,
    ) -> None:
        """Add this turn to its stored session, if the request names one."""

        await self._sessions.commit(
            _session_id(turn.request),
            cache_action=cache_action,
            request_messages=turn.request.messages,
            raw_output=raw_output,
            visible_message=message,
            reset_session=turn.reset_session,
            commit_base_messages=turn.commit_base_messages,
        )

    def _interpret(self, turn: _ChatTurn, output: str, detail: GenerationOutput) -> ChatAnswer:
        answer = interpret_chat_output(
            turn.request, self._engine, output, detail,
            reasoning_initially_open=turn.reasoning_initially_open,
        )
        if answer.hard_error is not None:
            raise answer.hard_error
        return answer

    async def _respond_buffered(self, turn: _ChatTurn) -> dict[str, Any]:
        request = turn.request
        batch = await self._service.generate(
            turn.rows, request, turn.lifecycle, turn.preparation,
        )
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        choices: list[dict[str, Any]] = []
        for index, (output, detail) in enumerate(zip(batch.outputs, batch.details, strict=True)):
            if turn.resumed is not None:
                output = f"{turn.resumed.generated_texts[index]}{output}"
            answer = self._interpret(turn, output, detail)
            choice = {
                "index": index,
                "message": answer.message,
                "finish_reason": answer.finish_reason,
                "finish_details": answer.finish_details,
            }
            cache_action = _settle_session_cache_action(request, answer.finish_details)
            if request.logprobs:
                choice["logprobs"] = _chat_visible_content_logprobs(
                    detail, answer.text, initially_open=turn.reasoning_initially_open,
                )
            prompt = turn.prompt if turn.resumed is None else turn.resumed.prompts[index]
            await self._continuations.offer(
                choice,
                request,
                endpoint="chat",
                auth_principal=turn.auth_principal,
                # A handle stores text, which would lose the images.
                prompt=prompt if prompt_images(turn.generation_prompt) is None else None,
                generated_text=answer.text,
                detail=detail,
            )
            _attach_choice_telemetry(choice, detail)
            if len(batch.outputs) > 1:
                choice["request_id"] = _choice_request_id(response_id, 0, index)
            choices.append(choice)
            await self._commit(turn, answer.message, cache_action, output)
        metadata = batch_metadata(
            self._config,
            request,
            self._engine,
            batch,
            [_chat_response_format_text(choice["message"]) for choice in choices],
        )
        reasoning_metadata = _reasoning_control_metadata(turn.preparation.thinking)
        if reasoning_metadata is not None:
            metadata["reasoning_controls"] = reasoning_metadata
        _set_reasoning_usage(
            batch.usage,
            getattr(self._engine, "count_tokens", None),
            [str(choice["message"].get("reasoning_content") or "") for choice in choices],
            batch.details,
        )
        response = {
            "id": response_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self._config.model_id,
            "choices": choices,
            "usage": batch.usage,
            "hipengine": metadata,
        }
        await _maybe_write_agentic_result_replay_artifact(
            self._config, turn.raw_request, response, engine=self._engine,
        )
        return response

    def _respond_with_stream(self, turn: _ChatTurn) -> StreamingResponse:
        request = turn.request
        stream = GenerationStream(
            CHAT_STREAM, self._config, self._state, failures=self._failures,
            lifecycle=turn.lifecycle, request=request, raw_request=turn.raw_request,
            prompts=turn.rows,
        )
        parser = getattr(_model_chat_protocol_target(self._engine), "chat_tool_parser", None)
        live_logprobs = (
            bool(request.logprobs)
            and not request.tools
            and not getattr(parser, "buffer_chat_stream", False)
            and _engine_supports_stream_logprobs(self._engine)
        )
        needs_buffering = (
            _request_n(request) > 1
            or (request.logprobs and not live_logprobs)
            or _structured_result_validation(request)
        )
        return stream.respond(
            self._row_events(turn, stream) if needs_buffering else self._live_events(turn, stream)
        )

    async def _live_events(
        self, turn: _ChatTurn, stream: GenerationStream,
    ) -> AsyncGenerator[str, None]:
        """Stream one choice as the engine produces it."""

        live = await self._service.start_stream(
            turn.generation_prompt, turn.request, turn.lifecycle, turn.preparation,
        )
        stream.prompts = live.admitted.prompts
        stream.resolve_routing()

        async for event in live_chat_events(
            turn.request,
            live,
            stream,
            turn.lifecycle.control,
            thinking=turn.preparation.thinking,
            reasoning_initially_open=turn.reasoning_initially_open,
            settle=partial(self._settle_streamed, turn, 0),
        ):
            yield event

    async def _settle_streamed(
        self,
        turn: _ChatTurn,
        index: int,
        message: Mapping[str, Any],
        finish_reason: str,
        finish_details: dict[str, Any],
        raw_output: str,
    ) -> None:
        """Record a choice before its last event, which reports what was stored."""

        cache_action = _settle_session_cache_action(turn.request, finish_details)
        choice = {"index": index, "finish_reason": finish_reason, "finish_details": finish_details}
        await _maybe_write_agentic_result_replay_artifact(
            self._config, turn.raw_request, {"choices": [choice]}, engine=self._engine,
        )
        await self._commit(turn, message, cache_action, raw_output)

    async def _row_events(
        self, turn: _ChatTurn, stream: GenerationStream,
    ) -> AsyncGenerator[str, None]:
        """Stream several choices, live if the engine can, else once complete."""

        request, thinking = turn.request, turn.preparation.thinking
        if _chat_live_many_streaming_allowed(request):
            live = await self._service.start_live_rows(
                turn.rows, request, turn.lifecycle, turn.preparation,
            )
            if live is not None:
                stream.prompts = live.admitted.prompts
                stream.resolve_routing()
                async for event in live_row_events(
                    request, live, stream, turn.lifecycle.control, thinking=thinking,
                ):
                    yield event
                return
        batch = await self._service.generate(
            turn.rows, request, turn.lifecycle, turn.preparation,
        )
        stream.answered(batch.usage)
        stream.resolve_routing()
        reasoning: list[str] = []
        for index, (output, detail) in enumerate(zip(batch.outputs, batch.details, strict=True)):
            answer = self._interpret(turn, output, detail)
            reasoning.append(str(answer.message.get("reasoning_content") or ""))
            await self._settle_streamed(
                turn, index, answer.message, answer.finish_reason, answer.finish_details, output,
            )
            for event in replayed_choice_events(
                request, answer, detail, batch, stream, index=index, engine=self._engine,
                thinking=thinking, kv_pool=await stream.kv_pool(),
            ):
                yield event
        _set_reasoning_usage(
            batch.usage, getattr(self._engine, "count_tokens", None), reasoning, batch.details,
        )
