"""Logprob payloads aligned to the text a client sees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hipengine.generation import GenerationOutput, GenerationStreamChunk, TokenLogprob
from hipengine.generation.logprobs import logprob_text, logprob_text_spans
from hipengine.server.chat_output import _ParsedToolCall, _ReasoningSplitter, _split_reasoning
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.request_sampling import _has_partial_token_prefix
from hipengine.server.request_vocabulary import (
    _LOGPROB_OMISSION_REASON,
    _PROMPT_LOGPROB_OMISSION_REASON,
)
from hipengine.server.stream_events import stream_chunk_with_phase


@dataclass(frozen=True)
class _SchedulerToolArgumentFragment:
    tool_index: int
    call: _ParsedToolCall
    text: str
    stream_chunk: GenerationStreamChunk


@dataclass(frozen=True)
class _LiveSourceChunk:
    source_start: int
    source_end: int
    stream_chunk: GenerationStreamChunk


def _completion_logprobs(detail: GenerationOutput, text: str, *, echo_text: str = "") -> dict[str, Any]:
    tokens = list(_trim_token_logprobs(detail.token_logprobs, text))
    response_tokens: list[str] = []
    token_logprobs: list[float | None] = []
    top_logprobs: list[dict[str, float] | None] = []
    offsets: list[int] = []
    omitted: list[dict[str, Any]] = []
    cursor = 0
    if echo_text:
        response_tokens.append(echo_text)
        token_logprobs.append(None)
        top_logprobs.append(None)
        offsets.append(0)
        omitted.append(_prompt_logprob_omission(echo_text, 0))
        cursor = len(echo_text)
    for token, (start, _end) in zip(tokens, logprob_text_spans(tokens), strict=True):
        response_index = len(response_tokens)
        response_tokens.append(token.token_text)
        token_logprobs.append(token.logprob)
        top_logprobs.append(_completion_top_logprobs(token))
        offsets.append(cursor + start)
        if token.logprob is None:
            omitted.append(_logprob_omission(token, response_index))
    payload: dict[str, Any] = {
        "tokens": response_tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": offsets,
    }
    if any(token.token_bytes is not None for token in tokens):
        # Legacy completion top_logprobs is a text-keyed map, so two byte
        # fragments can collide as "�". Keep lossless candidates separately.
        extra = payload.setdefault("hipengine", {})
        extra["token_bytes"] = ([None] if echo_text else []) + [
            None if token.token_bytes is None else list(token.token_bytes) for token in tokens
        ]
        extra["top_logprob_tokens"] = ([None] if echo_text else []) + [
            _chat_logprob_token(token, include_token_ids=True)["top_logprobs"] for token in tokens
        ]
    if omitted:
        payload.setdefault("hipengine", {})["omitted_token_logprobs"] = omitted
    return payload


def _completion_stream_logprobs(stream_chunk: GenerationStreamChunk) -> dict[str, Any]:
    _validate_stream_logprob_chunk(stream_chunk)
    return _completion_logprobs(
        GenerationOutput(text=stream_chunk.text, token_logprobs=stream_chunk.token_logprobs),
        stream_chunk.text,
    )


def _completion_top_logprobs(token: TokenLogprob) -> dict[str, float] | None:
    if not token.top_logprobs:
        return None
    return {text: float(logprob) for _token_id, text, logprob in token.top_logprobs}


def _chat_logprob_token(token: TokenLogprob, *, include_token_ids: bool = False) -> dict[str, Any]:
    top_bytes = token.top_token_bytes or (None,) * len(token.top_logprobs)
    top = []
    for (token_id, text, probability), raw_bytes in zip(token.top_logprobs, top_bytes, strict=True):
        item = {"token": text, "logprob": float(probability), "bytes": None if raw_bytes is None else list(raw_bytes)}
        if include_token_ids:
            item["token_id"] = int(token_id)
        top.append(item)
    item = {
        "token": token.token_text,
        "logprob": token.logprob,
        "bytes": None if token.token_bytes is None else list(token.token_bytes),
        "top_logprobs": top,
    }
    if include_token_ids:
        item["token_id"] = int(token.token_id)
    return item


def _chat_logprobs(detail: GenerationOutput, text: str) -> dict[str, Any]:
    tokens = _trim_token_logprobs(detail.token_logprobs, text)
    content = [_chat_logprob_token(token) for token in tokens]
    omitted = [_logprob_omission(token, index) for index, token in enumerate(tokens) if token.logprob is None]
    payload: dict[str, Any] = {
        "content": content,
        "refusal": None,
    }
    if omitted:
        payload["hipengine"] = {"omitted_token_logprobs": omitted}
    return payload


def _chat_visible_content_logprobs(
    detail: GenerationOutput,
    text: str,
    *,
    initially_open: bool = False,
) -> dict[str, Any]:
    split = _split_reasoning(text, initially_open=initially_open)
    if split.content == text:
        return _chat_logprobs(detail, text)
    tokens = _visible_content_token_logprobs(detail.token_logprobs, text, split.content, initially_open=initially_open)
    return _chat_logprobs(GenerationOutput(text=split.content, token_logprobs=tokens), split.content)


def _visible_content_token_logprobs(
    tokens: Sequence[TokenLogprob],
    raw_text: str,
    visible_text: str,
    *,
    initially_open: bool = False,
) -> tuple[TokenLogprob, ...]:
    if not tokens or not visible_text:
        return ()
    spans = tuple(
        (start, end)
        for field, start, end in _reasoning_text_segments(raw_text, initially_open=initially_open)
        if field == "content" and start < end
    )
    selected = _token_logprobs_for_spans(tokens, spans)
    if logprob_text(selected) == visible_text:
        return selected
    return ()


def _reasoning_text_segments(text: str, *, initially_open: bool = False) -> tuple[tuple[str, int, int], ...]:
    splitter = _ReasoningSplitter(initially_open=initially_open)
    return tuple((part.field, part.source_start, part.source_end)
                 for part in (*splitter.feed_parts(text), *splitter.finish_parts()))


def _token_logprobs_for_spans(
    tokens: Sequence[TokenLogprob],
    spans: Sequence[tuple[int, int]],
) -> tuple[TokenLogprob, ...]:
    if not tokens or not spans:
        return ()
    selected: list[TokenLogprob] = []
    span_index = 0
    for token, (token_start, token_end) in zip(tokens, logprob_text_spans(tokens), strict=True):
        while span_index < len(spans) and spans[span_index][1] <= token_start:
            span_index += 1
        if span_index >= len(spans):
            continue
        span_start, span_end = spans[span_index]
        if token_start >= span_start and token_end <= span_end:
            selected.append(token)
            continue
        if token_end <= span_start or token_start >= span_end:
            continue
        return ()
    return tuple(selected)


def _logprob_omission(token: TokenLogprob, index: int) -> dict[str, Any]:
    return {
        "index": int(index),
        "token": token.token_text,
        "token_id": int(token.token_id),
        "reason": _LOGPROB_OMISSION_REASON,
    }


def _prompt_logprob_omission(token_text: str, index: int) -> dict[str, Any]:
    return {
        "index": int(index),
        "token": str(token_text),
        "token_id": None,
        "reason": _PROMPT_LOGPROB_OMISSION_REASON,
    }


def _chat_stream_logprobs(stream_chunk: GenerationStreamChunk, text: str) -> dict[str, Any]:
    tokens = _stream_token_logprobs_for_text(stream_chunk, text)
    if text and not tokens and not _has_partial_token_prefix(stream_chunk, text):
        raise _unsupported_stream_logprobs_error()
    return _chat_logprobs(GenerationOutput(text=text, token_logprobs=tokens), text)


def _chat_reasoning_stream_logprobs(
    stream_chunk: GenerationStreamChunk,
    public_text: str,
) -> dict[str, Any]:
    tokens = _stream_token_logprobs_for_text(stream_chunk, stream_chunk.text)
    if public_text and not tokens and not _has_partial_token_prefix(stream_chunk, stream_chunk.text):
        raise _unsupported_stream_logprobs_error()
    content = [_chat_logprob_token(token, include_token_ids=True) for token in tokens]
    payload: dict[str, Any] = {
        "content": content,
        "public_text": str(public_text),
        "refusal": None,
    }
    omitted = [_logprob_omission(token, index) for index, token in enumerate(tokens) if token.logprob is None]
    if omitted:
        payload["omitted_token_logprobs"] = omitted
    return payload


def _validate_stream_logprob_chunk(stream_chunk: GenerationStreamChunk) -> None:
    if stream_chunk.text and not stream_chunk.token_logprobs:
        raise _unsupported_stream_logprobs_error()


def _live_splitter_stream_chunk_for_delta(
    source_chunks: Sequence[_LiveSourceChunk],
    fallback_chunk: GenerationStreamChunk | None,
    text: str,
    *,
    source_start: int,
    source_end: int,
    phase: str,
) -> GenerationStreamChunk | None:
    source_chunk = _live_splitter_span_stream_chunk(
        source_chunks,
        source_start=source_start,
        source_end=source_end,
        text=text,
        phase=phase,
    )
    if source_chunk is not None:
        return source_chunk
    if fallback_chunk is None:
        return None
    return stream_chunk_with_phase(fallback_chunk, phase)


def _trim_live_splitter_source_chunks(
    source_chunks: list[_LiveSourceChunk],
    *,
    min_source_start: int,
) -> None:
    while source_chunks and source_chunks[0].source_end <= min_source_start:
        del source_chunks[0]


def _live_splitter_span_stream_chunk(
    source_chunks: Sequence[_LiveSourceChunk],
    *,
    source_start: int,
    source_end: int,
    text: str,
    phase: str,
) -> GenerationStreamChunk | None:
    if not text or not source_chunks or source_end <= source_start:
        return None
    pieces: list[str] = []
    token_logprobs: list[TokenLogprob] = []
    tail_chunk: GenerationStreamChunk | None = None
    for source_chunk in source_chunks:
        overlap_start = max(source_start, source_chunk.source_start)
        overlap_end = min(source_end, source_chunk.source_end)
        if overlap_start >= overlap_end:
            continue
        stream_chunk = source_chunk.stream_chunk
        local_start = overlap_start - source_chunk.source_start
        local_end = overlap_end - source_chunk.source_start
        piece = stream_chunk.text[local_start:local_end]
        tokens = _stream_token_logprobs_for_text_span(stream_chunk, local_start, local_end)
        if piece and stream_chunk.token_logprobs and not tokens:
            return None
        pieces.append(piece)
        token_logprobs.extend(tokens)
        tail_chunk = stream_chunk
    if tail_chunk is None:
        return None
    if "".join(pieces) != text:
        return None
    chunk = GenerationStreamChunk(
        text=text,
        token_logprobs=tuple(token_logprobs),
        finish_details=tail_chunk.finish_details,
        telemetry=tail_chunk.telemetry,
        generated_token_ids=tail_chunk.generated_token_ids,
    )
    return stream_chunk_with_phase(chunk, phase)


def _unsupported_stream_logprobs_error() -> OpenAIHTTPError:
    return OpenAIHTTPError(
        501,
        "streaming logprobs are not supported by this backend response path",
        error_type="server_error",
        code="unsupported_feature",
        param="logprobs",
    )


def _stream_token_logprobs_for_text(
    stream_chunk: GenerationStreamChunk,
    text: str,
) -> tuple[TokenLogprob, ...]:
    if not stream_chunk.token_logprobs or not text:
        return ()
    source_text = stream_chunk.text
    if source_text == text:
        return _trim_token_logprobs(stream_chunk.token_logprobs, text)
    start = source_text.find(text)
    if start < 0:
        return ()
    end = start + len(text)
    return _stream_token_logprobs_for_text_span(stream_chunk, start, end)


def _stream_token_logprobs_for_text_span(
    stream_chunk: GenerationStreamChunk,
    start: int,
    end: int,
) -> tuple[TokenLogprob, ...]:
    if (
        not stream_chunk.token_logprobs
        or start < 0
        or end < start
        or end > len(stream_chunk.text)
        or start == end
    ):
        return ()
    selected = _token_logprobs_for_spans(stream_chunk.token_logprobs, ((start, end),))
    if logprob_text(selected) != stream_chunk.text[start:end]:
        return ()
    return selected


def _trim_token_logprobs(tokens: Sequence[TokenLogprob], text: str) -> tuple[TokenLogprob, ...]:
    if not tokens or not text:
        return ()
    selected: list[TokenLogprob] = []
    for token, (start, end) in zip(tokens, logprob_text_spans(tokens), strict=True):
        if start >= len(text) or end > len(text):
            break
        selected.append(token)
    return tuple(selected)
