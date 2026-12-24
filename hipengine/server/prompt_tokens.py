"""Prompt preparation, token counting and completion limits."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from hipengine.generation import GenerationOutput, PreparedPromptInput, PromptInput
from hipengine.generation.registry import normalize_prompt_input
from hipengine.server.config import _model_chat_protocol_target
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.request_control import _engine_call_is_blocking
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest


def _request_completion_cap(
    request: CompletionRequest | ChatCompletionRequest,
) -> int | None:
    """Return the total completion cap (reasoning + answer) for a request.

    Prefers the legacy ``max_tokens`` and falls back to OpenAI's newer
    ``max_completion_tokens`` when the legacy field is unset.
    """

    if getattr(request, "max_tokens", None) is not None:
        return max(0, int(request.max_tokens))
    max_completion_tokens = getattr(request, "max_completion_tokens", None)
    if max_completion_tokens is not None:
        return max(0, int(max_completion_tokens))
    return None


def _request_max_tokens(
    request: CompletionRequest | ChatCompletionRequest,
    prompts: Sequence[PromptInput],
    engine: Any,
    max_context_tokens: int | None,
    *,
    chat_default_max_tokens: int | None = 4096,
) -> int:
    cap = _request_completion_cap(request)
    if cap is not None:
        return cap
    if isinstance(request, ChatCompletionRequest):
        remaining = _remaining_context_tokens(prompts, engine, max_context_tokens)
        if chat_default_max_tokens is None:
            return 8192 if remaining is None else max(0, int(remaining))
        default_tokens = max(0, int(chat_default_max_tokens))
        if remaining is None:
            return default_tokens
        return max(0, min(default_tokens, int(remaining)))
    return 16


def _remaining_context_tokens(
    prompts: Sequence[PromptInput],
    engine: Any,
    max_context_tokens: int | None,
) -> int | None:
    if max_context_tokens is None:
        return None
    return min(
        int(max_context_tokens) - _prompt_token_count(engine, prompt) - 1
        for prompt in prompts
    )


def _request_logprobs_enabled(request: CompletionRequest | ChatCompletionRequest) -> bool:
    if isinstance(request, CompletionRequest):
        return request.logprobs is not None
    return bool(request.logprobs)


def _request_top_logprobs(request: CompletionRequest | ChatCompletionRequest) -> int:
    if isinstance(request, CompletionRequest):
        return 0 if request.logprobs is None else int(request.logprobs)
    return 0 if request.top_logprobs is None else int(request.top_logprobs)


def _count_tokens_for_admission(engine: Any, text: str) -> int:
    counter = getattr(engine, "count_tokens", None)
    if not callable(counter):
        return 0
    try:
        return max(0, int(counter(text)))
    except NotImplementedError:
        return 0


def _prompt_token_count(engine: Any, prompt: PromptInput) -> int:
    if isinstance(prompt, str):
        precomputed = getattr(prompt, "token_ids", None)
        if precomputed is not None:
            return len(tuple(precomputed))
        return _count_tokens_for_admission(engine, prompt)
    return len(prompt)


def _reported_prompt_token_count(detail: Any) -> int | None:
    """Return the generator's exact prompt length, or ``None`` when it did not say.

    ``GenerationOutput.prompt_tokens`` owns the reported count. A stated ``0`` is a
    real empty prompt, so it stays ``0`` instead of falling back to a text count.
    The diagnostic mirrors are deliberately not read here: ``DecodeState``
    defaults its count to ``0`` and telemetry usage is optional, so neither can
    tell "the prompt was empty" from "this producer does not know".
    """

    value = getattr(detail, "prompt_tokens", None)
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _reported_prompt_token_rows(
    details: Sequence[GenerationOutput] | None,
    *,
    expected_rows: int,
) -> tuple[int | None, ...] | None:
    """Return one reported count per row, or ``None`` when the rows do not align."""

    if details is None or len(details) != int(expected_rows):
        return None
    return tuple(_reported_prompt_token_count(detail) for detail in details)


def _prompt_token_total(
    engine: Any,
    prompts: Sequence[PromptInput],
    *,
    details: Sequence[GenerationOutput] | None,
) -> int:
    """Sum prompt usage, preferring the generator's exact count for each row.

    A row whose producer reports nothing keeps the prepared-prompt count. That is
    the compatibility path for legacy plugins and for stream chunks that carry no
    output metadata; it is a fallback, not a second owner of the number.
    """

    rows = _reported_prompt_token_rows(details, expected_rows=len(prompts))
    if rows is None:
        return sum(_prompt_token_count(engine, prompt) for prompt in prompts)
    return sum(
        _prompt_token_count(engine, prompt) if reported is None else int(reported)
        for prompt, reported in zip(prompts, rows, strict=True)
    )


def _prompt_tokenizer_identity(engine: Any) -> str | None:
    target = _model_chat_protocol_target(engine)
    tokenizer = getattr(target, "tokenizer", None)
    owner = tokenizer if tokenizer is not None else target
    if owner is None:
        return None
    cls = type(owner)
    return f"{cls.__module__}.{cls.__qualname__}"


def _prepare_prompt_input(
    engine: Any,
    prompt: PromptInput,
    *,
    render_ms: float = 0.0,
) -> PromptInput:
    if isinstance(prompt, PreparedPromptInput):
        if render_ms <= 0.0 or prompt.render_ms == float(render_ms):
            return prompt
        return replace(prompt, render_ms=max(0.0, float(render_ms)))
    if not isinstance(prompt, str):
        return normalize_prompt_input(prompt)
    precomputed = getattr(prompt, "token_ids", None)
    if precomputed is not None:
        token_ids = tuple(int(token) for token in precomputed)
        return PreparedPromptInput(
            source_text=str(prompt),
            token_ids=token_ids,
            tokenize_ms=0.0,
            render_ms=max(0.0, float(render_ms)),
            tokenizer_identity=_prompt_tokenizer_identity(engine),
        )
    tokenizer = getattr(engine, "tokenize", None)
    if not callable(tokenizer):
        return prompt
    started = time.perf_counter()
    try:
        token_ids = tuple(int(token) for token in tokenizer(prompt))
    except (KeyError, NotImplementedError, TypeError, ValueError):
        return prompt
    tokenize_ms = (time.perf_counter() - started) * 1_000.0
    return PreparedPromptInput(
        source_text=prompt,
        token_ids=token_ids,
        tokenize_ms=tokenize_ms,
        render_ms=max(0.0, float(render_ms)),
        tokenizer_identity=_prompt_tokenizer_identity(engine),
    )


def _prepare_prompt_inputs(
    engine: Any,
    prompts: Sequence[PromptInput],
) -> tuple[PromptInput, ...]:
    prepared_by_text: dict[str, PromptInput] = {}
    prepared: list[PromptInput] = []
    for prompt in prompts:
        if isinstance(prompt, str):
            if getattr(prompt, "token_ids", None) is not None:
                prepared.append(_prepare_prompt_input(engine, prompt))
                continue
            value = prepared_by_text.get(prompt)
            if value is None:
                value = _prepare_prompt_input(engine, prompt)
                prepared_by_text[prompt] = value
            prepared.append(value)
        else:
            prepared.append(_prepare_prompt_input(engine, prompt))
    return tuple(prepared)


async def _prepare_prompt_input_async(
    engine: Any,
    prompt: PromptInput,
    *,
    render_ms: float = 0.0,
) -> PromptInput:
    """``_prepare_prompt_input`` with its engine wait on a worker thread."""

    if isinstance(prompt, str) and _engine_call_is_blocking(engine):
        return await asyncio.to_thread(
            _prepare_prompt_input, engine, prompt, render_ms=render_ms
        )
    return _prepare_prompt_input(engine, prompt, render_ms=render_ms)


async def _prepare_prompt_inputs_async(
    engine: Any,
    prompts: Sequence[PromptInput],
) -> tuple[PromptInput, ...]:
    """``_prepare_prompt_inputs`` with its engine wait on a worker thread."""

    if any(isinstance(prompt, str) for prompt in prompts) and _engine_call_is_blocking(engine):
        return await asyncio.to_thread(_prepare_prompt_inputs, engine, prompts)
    return _prepare_prompt_inputs(engine, prompts)


def _with_admission_prepare_ms(
    prompts: Sequence[PromptInput],
    admission_prepare_ms: float,
) -> tuple[PromptInput, ...]:
    elapsed = max(0.0, float(admission_prepare_ms))
    replaced: dict[int, PreparedPromptInput] = {}
    result: list[PromptInput] = []
    for prompt in prompts:
        if not isinstance(prompt, PreparedPromptInput):
            result.append(prompt)
            continue
        value = replaced.get(id(prompt))
        if value is None:
            value = replace(prompt, admission_prepare_ms=elapsed)
            replaced[id(prompt)] = value
        result.append(value)
    return tuple(result)


def _count_tokens_strict(engine: Any, text: str) -> int:
    precomputed = getattr(text, "token_ids", None)
    if precomputed is not None:
        return len(tuple(precomputed))
    counter = getattr(engine, "count_tokens", None)
    if not callable(counter):
        raise OpenAIHTTPError(
            501,
            "token counting is not supported by this model",
            error_type="server_error",
            code="unsupported_feature",
            param="text",
        )
    try:
        return max(0, int(counter(str(text))))
    except NotImplementedError as exc:
        raise OpenAIHTTPError(
            501,
            "token counting is not supported by this model",
            error_type="server_error",
            code="unsupported_feature",
            param="text",
        ) from exc


def _tokenizer_capability_flags(engine: Any | None) -> dict[str, bool]:
    if engine is None:
        return {"tokenize": False, "detokenize": False, "count_tokens": False}
    target = getattr(engine, "_text_generator", None) or engine
    tokenizer = getattr(target, "tokenizer", None)
    return {
        "tokenize": callable(getattr(target, "tokenize", None)),
        "detokenize": callable(getattr(target, "detokenize", None)) or callable(getattr(tokenizer, "decode", None)),
        "count_tokens": callable(getattr(target, "count_tokens", None)),
    }


def _tokenizer_compatibility_metadata(engine: Any | None) -> dict[str, Any]:
    flags = _tokenizer_capability_flags(engine)
    target = getattr(engine, "_text_generator", None) or engine
    return {
        "name": None if target is None else type(target).__name__,
        "tokenize": flags["tokenize"],
        "detokenize": flags["detokenize"],
        "count_tokens": flags["count_tokens"],
    }


def _tokenize_text(engine: Any, text: str) -> tuple[int, ...]:
    tokenizer = getattr(engine, "tokenize", None)
    if not callable(tokenizer):
        raise OpenAIHTTPError(
            501,
            "tokenization is not supported by this model",
            error_type="server_error",
            code="unsupported_feature",
            param="text",
        )
    try:
        return tuple(int(token) for token in tokenizer(str(text)))
    except NotImplementedError as exc:
        raise OpenAIHTTPError(
            501,
            "tokenization is not supported by this model",
            error_type="server_error",
            code="unsupported_feature",
            param="text",
        ) from exc


def _detokenize_ids(engine: Any, token_ids: Sequence[int], skip_special: bool = False) -> str:
    detokenizer = getattr(engine, "detokenize", None)
    if callable(detokenizer):
        try:
            return str(detokenizer(tuple(int(token) for token in token_ids), skip_special=bool(skip_special)))
        except TypeError:
            return str(detokenizer(tuple(int(token) for token in token_ids)))
        except NotImplementedError as exc:
            raise OpenAIHTTPError(
                501,
                "detokenization is not supported by this model",
                error_type="server_error",
                code="unsupported_feature",
                param="token_ids",
            ) from exc
    tokenizer = getattr(engine, "tokenizer", None)
    decode = getattr(tokenizer, "decode", None)
    if callable(decode):
        try:
            return str(decode(tuple(int(token) for token in token_ids), skip_special=bool(skip_special)))
        except TypeError:
            return str(decode(tuple(int(token) for token in token_ids)))
    raise OpenAIHTTPError(
        501,
        "detokenization is not supported by this model",
        error_type="server_error",
        code="unsupported_feature",
        param="token_ids",
    )


def _normalize_prompts(
    prompt: str | list[str] | list[int] | list[list[int]] | None,
) -> tuple[PromptInput, ...]:
    if prompt is None:
        raise OpenAIHTTPError(400, "prompt is required", code="invalid_request", param="prompt")
    if isinstance(prompt, str):
        return (prompt,)
    if not prompt:
        raise OpenAIHTTPError(400, "prompt must not be empty", param="prompt")
    try:
        if all(isinstance(item, int) and not isinstance(item, bool) for item in prompt):
            return (normalize_prompt_input(prompt),)
        if all(isinstance(item, str) for item in prompt):
            return tuple(str(item) for item in prompt)
        if all(
            isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray))
            for item in prompt
        ):
            return tuple(normalize_prompt_input(item) for item in prompt)
    except (TypeError, ValueError) as exc:
        raise OpenAIHTTPError(400, str(exc), code="invalid_request", param="prompt") from exc
    raise OpenAIHTTPError(
        400,
        "prompt must be text, text rows, one token-ID row, or token-ID rows",
        code="invalid_request",
        param="prompt",
    )


def _completion_prompt_uses_token_ids(request: CompletionRequest | ChatCompletionRequest) -> bool:
    if not isinstance(request, CompletionRequest):
        return False
    prompt = request.prompt
    if not isinstance(prompt, list) or not prompt:
        return False
    return all(isinstance(item, int) and not isinstance(item, bool) for item in prompt) or all(
        isinstance(item, list)
        and bool(item)
        and all(isinstance(token, int) and not isinstance(token, bool) for token in item)
        for item in prompt
    )


def _request_n(request: CompletionRequest | ChatCompletionRequest) -> int:
    n = 1 if request.n is None else int(request.n)
    if n < 1:
        raise OpenAIHTTPError(400, "n must be at least 1", code="invalid_request", param="n")
    return n


def _expand_prompts_for_n(prompts: Sequence[PromptInput], n: int) -> tuple[PromptInput, ...]:
    return tuple(prompt for prompt in prompts for _ in range(int(n)))


def _choice_request_id(response_id: str, prompt_index: int, choice_index: int) -> str:
    return f"{response_id}:prompt-{int(prompt_index)}:choice-{int(choice_index)}"
