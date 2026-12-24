"""Chat requests that carry images or video, for models that read them."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from typing import Any

from starlette.concurrency import run_in_threadpool

from hipengine import SamplingParams
from hipengine.generation import GenerationOutput
from hipengine.server.chat_output import _ParsedChatOutput
from hipengine.server.chat_prompt import _reasoning_initially_open_for_prompt, _render_chat_prompt_for_request
from hipengine.server.config import ServerConfig, _model_chat_protocol_target
from hipengine.server.continuations import _session_cache_action
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.finish import (
    _apply_stop,
    _chat_finish_details_payload,
    _finish_reason_for_output,
)
from hipengine.server.generation_service import GenerationService
from hipengine.server.logprob_payloads import _chat_visible_content_logprobs
from hipengine.server.multimodal import (
    extract_chat_media,
    media_for_engine,
    request_has_media,
    resolve_vision_http_limits,
    vision_max_side,
    vision_prompt_markers,
)
from hipengine.server.prompt_tokens import (
    _prompt_token_count,
    _reported_prompt_token_count,
    _request_completion_cap,
    _request_logprobs_enabled,
    _request_n,
)
from hipengine.server.request_control import _RequestLifecycle
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import ChatCompletionRequest, ChatMessage
from hipengine.server.speculation_intent import _speculation_intent
from hipengine.server.structured_requests import (
    _chat_media_placeholder_parts,
    _chat_request_with_messages,
    _structured_result_validation,
)
from hipengine.server.thinking import _ThinkingControl
from hipengine.server.tool_results import (
    _chat_message_from_parsed,
    _parse_chat_tool_calls_for_engine,
)
from hipengine.server.usage import _reasoning_control_metadata, _set_reasoning_usage


class ChatMediaEndpoint:
    """Answer one user message with media. It is buffered, one choice, no tools."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        *,
        context: ResidentContext,
        service: GenerationService,
        failures: FailureReporter,
    ) -> None:
        self._config = config
        self._state = state
        self._context = context
        self._service = service
        self._failures = failures

    def extract(self, request: ChatCompletionRequest) -> tuple[str, Sequence[Any]] | None:
        """Return the prompt and media to generate from, or ``None`` for text."""

        engine = getattr(self._state, "hipengine_llm", None)
        # A lazily loaded server (eager_load=False) has no attached engine yet,
        # so an engine-declared vision model is invisible until the first
        # request. Detect media in the request first, and only then pay for
        # the engine to read its declarations.
        has_media = request_has_media(request.messages)
        if has_media and engine is None:
            engine = self._service.engine()
        target = (
            _model_chat_protocol_target(engine, initialize=True)
            if has_media and engine is not None
            else engine
        )
        if self._config.vision_model is None and not getattr(target, "supports_vision", False):
            return None
        try:
            max_pixels, max_bytes = resolve_vision_http_limits(
                engine,
                max_pixels=self._config.vision_max_pixels,
                max_bytes=self._config.vision_max_image_bytes,
            )
            image_marker, video_marker = vision_prompt_markers(engine)
            media = extract_chat_media(
                request.messages,
                max_bytes=max_bytes,
                max_side=vision_max_side(max_pixels),
                max_pixels=max_pixels,
                image_marker=image_marker,
                video_marker=video_marker,
            )
        except ValueError as exc:
            raise _bad_messages(exc) from exc
        if media is not None:
            self._refuse_unsupported(request)
        return media

    def _refuse_unsupported(self, request: ChatCompletionRequest) -> None:
        if (
            _structured_result_validation(request)
            or getattr(request, "grammar", None) is not None
            or getattr(request, "guided_grammar", None) is not None
        ):
            raise _unsupported("multimodal grammar decoding is not supported", "grammar")
        intent = _speculation_intent(self._config, request, engine=None)
        if intent.explicit_mtp or intent.provider:
            raise _unsupported(
                "multimodal speculative generation is not implemented", "speculative_mtp",
            )
        if request.stream:
            raise _unsupported("HTTP multimodal streaming is not yet supported", "stream")
        if _request_n(request) != 1:
            raise _unsupported("HTTP multimodal generation requires n=1", "n")
        if request.tools or request.continuation_id or request.session:
            raise _unsupported(
                "HTTP multimodal generation does not combine with "
                "tools, continuation, or sessions",
                None,
            )

    async def respond(
        self,
        request: ChatCompletionRequest,
        media: tuple[str, Sequence[Any]],
        lifecycle: _RequestLifecycle,
    ) -> dict[str, Any]:
        prompt, items = media
        await lifecycle.run(self._service.batcher.after_startup_smoke())
        engine = self._service.engine()
        # A prompt-driven model's task *is* its prompt. An image-only request
        # (no text part, or only whitespace) means "do the model's default
        # task", so substitute the engine's declared prompt rather than sending
        # an empty one.
        default_prompt = getattr(engine, "vision_default_prompt", None)
        if default_prompt and not prompt.strip():
            prompt = str(default_prompt)
        try:
            adapted = media_for_engine(engine, items)
        except ValueError as exc:
            raise _bad_messages(exc) from exc
        thinking = None
        if bool(getattr(engine, "vision_uses_chat_template", False)):
            prompt, thinking, sampling = await self._render(
                request, prompt, adapted, engine, lifecycle,
            )
        else:
            sampling = self._plain_sampling(request, lifecycle)
        try:
            detail = await lifecycle.run(
                run_in_threadpool(engine.generate_multimodal_detailed, prompt, adapted, sampling)
            )
        except Exception as exc:
            error = self._failures.generation_error(exc, requested_model=request.model)
            if isinstance(exc, (ValueError, NotImplementedError)):
                error.param = "messages"
            await lifecycle.failed(error)
            if error is exc:
                raise
            raise error from exc
        response = await self._response(request, prompt, engine, detail)
        reasoning_metadata = _reasoning_control_metadata(thinking)
        if reasoning_metadata is not None:
            response["hipengine"]["reasoning_controls"] = reasoning_metadata
        lifecycle.outcome.answered(response["usage"])
        return response

    def _plain_sampling(
        self, request: ChatCompletionRequest, lifecycle: _RequestLifecycle,
    ) -> SamplingParams:
        limits = (
            request.max_completion_tokens,
            request.max_tokens,
            self._config.chat_default_max_tokens,
            16,
        )
        return SamplingParams(
            max_tokens=int(next(limit for limit in limits if limit is not None)),
            temperature=float(request.temperature if request.temperature is not None else 0.0),
            top_p=float(request.top_p if request.top_p is not None else 1.0),
            top_k=int(request.top_k if request.top_k is not None else 0),
            ignore_eos=bool(request.ignore_eos),
            deadline_at=lifecycle.control.deadline_at,
            cancellation_token=lifecycle.control.cancellation_token,
        )

    async def _render(
        self,
        request: ChatCompletionRequest,
        prompt: str,
        media: Any,
        engine: Any,
        lifecycle: _RequestLifecycle,
    ) -> tuple[str, _ThinkingControl, SamplingParams]:
        """Render the model's chat template and sample as a text request would."""

        content = (
            _chat_media_placeholder_parts(request.messages[0])
            if getattr(engine, "vision_chat_media_parts", False)
            else prompt
        )
        chat_request = _chat_request_with_messages(
            request, [ChatMessage(role="user", content=content)],
        )
        capacity = self._context.effective_max_tokens(engine)
        default = self._config.chat_default_max_tokens
        prompt, thinking = _render_chat_prompt_for_request(
            chat_request,
            chat_default_max_tokens=default,
            engine=engine,
            max_context_tokens=capacity,
            # The media route admits one user message and no tools, so there is
            # no transcript; the text-only ChatML check would reject the typed
            # media parts.
            validate_tool_transcript=isinstance(content, str),
        )
        counter = getattr(engine, "count_multimodal_tokens", None)
        if _request_completion_cap(chat_request) is None and callable(counter) and capacity is not None:
            try:
                count = await lifecycle.run(run_in_threadpool(counter, prompt, media))
            except (ValueError, NotImplementedError) as exc:
                raise _bad_messages(exc) from exc
            if count is not None:
                remaining = max(0, int(capacity) - int(count) - 1)
                chat_request.max_completion_tokens = (
                    remaining if default is None else min(max(0, int(default)), remaining)
                )
        sampling = self._service.sampling_params(
            chat_request,
            (prompt,),
            engine,
            intent=self._service.speculation_intent(chat_request, engine, thinking),
            deadline_at=lifecycle.control.deadline_at,
            cancellation_token=lifecycle.control.cancellation_token,
            prepared_thinking=thinking,
        )
        return prompt, thinking, sampling

    async def _response(
        self, request: ChatCompletionRequest, prompt: str, engine: Any, detail: GenerationOutput,
    ) -> dict[str, Any]:
        """Apply stops, split reasoning and report the finish as text chat does."""

        generated_ids = tuple(detail.generated_token_ids or ())
        text, finish_reason, matched_stop = _apply_stop(detail.text, request.stop)
        server_stop = text != detail.text
        finish_reason = _finish_reason_for_output(detail, finish_reason, server_stop=server_stop)
        # Most multimodal renderers end with a bare assistant turn and the model
        # emits its thinking marker itself. Others, like Hy4.1, open the block
        # in the prompt, so the output starts inside it.
        initially_open = _reasoning_initially_open_for_prompt(engine, prompt)
        parsed = _ParsedChatOutput(text=text, tool_calls=(), reasoning_initially_open=initially_open)
        parser = getattr(_model_chat_protocol_target(engine), "chat_tool_parser", None)
        if getattr(parser, "buffer_chat_stream", False):
            parsed = _parse_chat_tool_calls_for_engine(engine, text, tools=None)
        message, _ = _chat_message_from_parsed(parsed)
        # Prefer the exact multimodal count over a text-only tokenizer estimate.
        # The output field owns it and a stated zero is a count.
        prompt_tokens = _reported_prompt_token_count(detail)
        if prompt_tokens is None:
            prompt_tokens = int(await asyncio.to_thread(_prompt_token_count, engine, prompt))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(generated_ids),
            "total_tokens": prompt_tokens + len(generated_ids),
        }
        counter = getattr(engine, "count_tokens", None)
        _set_reasoning_usage(
            usage, counter, [str(message.get("reasoning_content") or "")], (detail,),
        )
        choice = {
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
            "finish_details": _chat_finish_details_payload(
                detail,
                finish_reason,
                text,
                reason_override="stop" if server_stop else None,
                cache_action=_session_cache_action(request),
                token_counter=counter,
                matched_stop=matched_stop,
            ),
        }
        if _request_logprobs_enabled(request):
            choice["logprobs"] = _chat_visible_content_logprobs(detail, text)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self._config.model_id,
            "choices": [choice],
            "usage": usage,
            "hipengine": {
                "multimodal": True,
                "transport": "png_data_url",
                # Token diagnostics travel with the answer so a vision response
                # can be inspected the way a text response can.
                "generated_token_ids": list(generated_ids),
            },
        }


def _bad_messages(exc: Exception) -> OpenAIHTTPError:
    return OpenAIHTTPError(400, str(exc), code="invalid_request", param="messages")


def _unsupported(message: str, param: str | None) -> OpenAIHTTPError:
    return OpenAIHTTPError(400, message, code="unsupported_parameter", param=param)
