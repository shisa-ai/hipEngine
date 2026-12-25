"""Render a chat request together with its stored session, and make it fit."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from hipengine.generation import PromptInput
from hipengine.generation.prompt_images import prompt_images
from hipengine.server.admission import _context_fit_payload, _unsupported_agentic_request_param
from hipengine.server.chat_prompt import _render_prepared_chat_prompt_for_request
from hipengine.server.chat_sessions import ChatSessionStore
from hipengine.server.config import ServerConfig
from hipengine.server.continuations import (
    _session_context_overflow_policy,
    _session_id,
    _settle_session_cache_action,
    _validate_session_request,
)
from hipengine.server.diagnostics import (
    _ChatContextRender,
    _chat_request_from_diagnostic,
    _context_policy_session_prefix_payload,
    _diagnostic_session_payload,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.multimodal import chat_image_limits
from hipengine.server.prompt_tokens import _prompt_token_count, _request_max_tokens
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import ChatCompletionRequest, TokenDiagnosticRequest
from hipengine.server.structured_requests import _chat_request_with_messages
from hipengine.server.thinking import _ThinkingControl


class ChatContext:
    """The prompt a chat request really runs: stored turns, policy, then request."""

    def __init__(self, config: ServerConfig, *, context: ResidentContext, sessions: ChatSessionStore) -> None:
        self.config = config
        self._context = context
        self.sessions = sessions

    def _fit_payload(
        self,
        chat_request: ChatCompletionRequest,
        prompt: PromptInput,
        engine: Any,
    ) -> dict[str, Any]:
        max_context = self._context.effective_max_tokens(engine)
        max_tokens = _request_max_tokens(
            chat_request,
            (prompt,),
            engine,
            max_context,
            chat_default_max_tokens=self.config.chat_default_max_tokens,
        )
        return _context_fit_payload(
            prompt_tokens=_prompt_token_count(engine, prompt),
            max_context_tokens=max_context,
            max_tokens=max_tokens,
        )

    async def _candidate(
        self,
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
            chat_default_max_tokens=self.config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=self._context.effective_max_tokens(engine),
            image_limits=chat_image_limits(self.config),
        )
        return render_request, prompt, prepared_prompt, thinking

    async def render(
        self,
        request: ChatCompletionRequest,
        engine: Any,
        *,
        apply_context_policy: bool,
    ) -> _ChatContextRender:
        prefix_messages = await self.sessions.prefix_messages(_session_id(request))
        render_request, prompt, prepared_prompt, thinking = (
            await self._candidate(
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
                and self._context.effective_max_tokens(engine) is not None
            ):
                prefixed_fit = await asyncio.to_thread(
                    self._fit_payload,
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
                            ) = await self._candidate(
                                request,
                                candidate_prefix,
                                engine,
                            )
                        except OpenAIHTTPError:
                            continue
                        candidate_fit = await asyncio.to_thread(
                            self._fit_payload,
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

    async def render_diagnostic(
        self,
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
                "prompt": str(request.text),
                "input_type": "text",
                "chat_request": None,
                "session": None,
            }
        chat_request = _chat_request_from_diagnostic(self.config, request)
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
        rendered = await self.render(
            chat_request,
            engine,
            apply_context_policy=apply_context_policy,
        )
        return {
            "text": rendered.prompt,
            # Images take tokens that the text does not show.
            "prompt": rendered.prompt if prompt_images(rendered.prepared_prompt) is None else rendered.prepared_prompt,
            "input_type": "chat",
            "chat_request": rendered.render_request,
            "session": rendered.session_payload,
            "fit_context_extra": rendered.fit_context_extra,
        }

    async def commit_error(self, request: ChatCompletionRequest, error: OpenAIHTTPError) -> None:
        """Keep the prompt of a turn that ended early, and say so in its error."""

        if not isinstance(error.finish_details, Mapping):
            return
        finish_details = dict(error.finish_details)
        cache_action = _settle_session_cache_action(request, finish_details)
        if cache_action != "append_prompt_only":
            return
        error.finish_details = {**finish_details, "cache_action": cache_action}
        await self.sessions.commit(
            _session_id(request),
            cache_action=cache_action,
            request_messages=request.messages,
            raw_output="",
            visible_message={"role": "assistant", "content": ""},
        )
