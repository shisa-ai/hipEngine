"""Resume an answer that stopped at its length limit, and offer that handle."""

from __future__ import annotations

from typing import Any

from hipengine.generation import GenerationOutput
from hipengine.server.chat_sessions import ChatSessionStore, ContinuationRecord, SessionStateError
from hipengine.server.config import ServerConfig
from hipengine.server.continuations import (
    _apply_continuation_defaults,
    _attach_continuation_metadata,
    _backend_continuation_eligible,
    _continuation_can_create,
    _mark_continuation_unavailable,
    _session_id,
)
from hipengine.server.failure_reporting import FailureReporter
from hipengine.server.prompt_tokens import _tokenizer_compatibility_metadata
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest


class ContinuationHandles:
    """Take and create the handles of one application's session store."""

    def __init__(
        self, config: ServerConfig, state: Any, *, sessions: ChatSessionStore, failures: FailureReporter,
    ) -> None:
        self._config = config
        self._state = state
        self._sessions = sessions
        self._failures = failures

    def tokenizer_metadata(self) -> dict[str, Any] | None:
        engine = getattr(self._state, "hipengine_llm", None)
        return None if engine is None else _tokenizer_compatibility_metadata(engine)

    async def take(
        self,
        request: CompletionRequest | ChatCompletionRequest,
        *,
        endpoint: str,
        auth_principal: str,
    ) -> ContinuationRecord | None:
        """Use up the handle the request names, and apply what it remembers."""

        try:
            record = await self._sessions.pop_continuation(
                request.continuation_id,
                endpoint=endpoint,
                model_id=self._config.model_id,
                auth_principal=auth_principal,
                session_id=_session_id(request),
                current_tokenizer_metadata=self.tokenizer_metadata,
            )
        except SessionStateError as exc:
            raise self._failures.session_error(exc) from exc
        _apply_continuation_defaults(request, record)
        return record

    async def offer(
        self,
        choice: dict[str, Any],
        request: CompletionRequest | ChatCompletionRequest,
        *,
        endpoint: str,
        auth_principal: str,
        prompt: str | None,
        generated_text: str,
        detail: GenerationOutput,
    ) -> None:
        """Attach a new handle to ``choice``, or say that there is none (as for a ``None`` prompt)."""

        if prompt is None or not _continuation_can_create(
            request,
            finish_reason=choice["finish_reason"],
            finish_details=choice["finish_details"],
            backend_continuation_eligible=_backend_continuation_eligible(detail),
        ):
            _mark_continuation_unavailable(choice["finish_details"])
            return
        record = await self._sessions.store_continuation(
            endpoint=endpoint,
            model_id=self._config.model_id,
            auth_principal=auth_principal,
            session_id=_session_id(request),
            tokenizer_metadata=_tokenizer_compatibility_metadata(
                getattr(self._state, "hipengine_llm", None)
            ),
            prompts=(prompt,),
            generated_texts=(generated_text,),
            response_format=request.response_format,
            guided_json=request.guided_json,
            guided_regex=request.guided_regex,
            guided_choice=request.guided_choice,
            guided_patch=request.guided_patch,
            guided_diff=request.guided_diff,
        )
        _attach_continuation_metadata(choice, continuation_id=record.id)
