"""Server-sent event payloads and buffered response streams."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from hipengine.generation import GenerationOutput, GenerationStreamChunk
from hipengine.server.chat_output import _ParsedChatOutput, _ReasoningSplitter, _split_reasoning
from hipengine.server.engine_calls import (
    _buffered_delta_stream_chunk,
    _coerce_generation_stream_chunk,
    _safe_count,
    _stream_chunk_from_detail,
)
from hipengine.server.error_payloads import _error_payload
from hipengine.server.finish import _finish_details_payload
from hipengine.server.logprob_payloads import (
    _SchedulerToolArgumentFragment,
    _chat_reasoning_stream_logprobs,
    _chat_stream_logprobs,
    _completion_stream_logprobs,
    _stream_token_logprobs_for_text,
)
from hipengine.server.mtp_accounting import _telemetry_generated_token_count
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.speculation_routing import _MTPDispatch, _SPECULATIVE_MTP_DEFAULT_ROUTE
from hipengine.server.stream_events import (
    StreamTimingSource,
    StreamTimingTracker,
    StreamTokenAccounting,
    chat_delta,
    chat_done,
    chat_error,
    chat_role,
    chat_tool_call,
    completion_delta,
    completion_done,
    completion_error,
    completion_usage,
    stream_chunk_with_phase,
    stream_usage_token_payload,
    tool_call_argument_chunks,
)
from hipengine.server.usage import _stream_speculative_mtp_metadata


def _stream_include_usage(request: CompletionRequest | ChatCompletionRequest) -> bool:
    options = request.stream_options
    return isinstance(options, Mapping) and bool(options.get("include_usage"))


def _stream_include_hipengine(request: CompletionRequest | ChatCompletionRequest) -> bool:
    options = request.stream_options
    return isinstance(options, Mapping) and bool(options.get("include_hipengine"))


def _stream_chunk_generated_token_total(chunk: GenerationStreamChunk) -> int | None:
    return _telemetry_generated_token_count(chunk.telemetry)


def _stream_token_accounting(engine: Any) -> StreamTokenAccounting | None:
    counter = getattr(engine, "count_tokens", None)
    if not callable(counter):
        return None
    return StreamTokenAccounting(lambda text: _safe_count(counter, text))


def _completion_stream_done(
    response_id: str,
    created: int,
    model: str,
    finish_reason: str,
    *,
    index: int = 0,
    finish_details: Mapping[str, Any] | None = None,
    tokens: Mapping[str, int] | None = None,
    stream_chunk: GenerationStreamChunk | None = None,
    include_hipengine: bool = False,
    extra_hipengine: Mapping[str, Any] | None = None,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
    phase: str = "done",
) -> str:
    finish_payload = (
        _finish_details_payload(None, finish_reason)
        if finish_details is None
        else finish_details
    )
    return completion_done(
        response_id,
        created,
        model,
        finish_reason,
        finish_details=finish_payload,
        index=index,
        tokens=tokens,
        stream_chunk=stream_chunk,
        include_hipengine=include_hipengine,
        extra_hipengine=extra_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
        kv_pool=kv_pool,
        phase=phase,
    )


def _completion_stream_error(
    response_id: str,
    created: int,
    model: str,
    message: str,
    *,
    status_code: int = 500,
    code: str | None = None,
    param: str | None = None,
    error_type: str = "server_error",
    finish_details: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    include_hipengine: bool = False,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
) -> str:
    error = _error_payload(
        message=message,
        error_type=error_type,
        code=code,
        param=param,
        status_code=status_code,
        finish_details=finish_details,
        extra=extra,
    )
    return completion_error(
        response_id,
        created,
        model,
        error=error,
        finish_details=finish_details,
        include_hipengine=include_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
    )


def _chat_stream_done(
    response_id: str,
    created: int,
    model: str,
    finish_reason: str,
    *,
    index: int = 0,
    finish_details: Mapping[str, Any] | None = None,
    tokens: Mapping[str, int] | None = None,
    stream_chunk: GenerationStreamChunk | None = None,
    include_hipengine: bool = False,
    extra_hipengine: Mapping[str, Any] | None = None,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
    phase: str = "done",
) -> str:
    finish_payload = (
        _finish_details_payload(None, finish_reason)
        if finish_details is None
        else finish_details
    )
    return chat_done(
        response_id,
        created,
        model,
        finish_reason,
        finish_details=finish_payload,
        index=index,
        tokens=tokens,
        stream_chunk=stream_chunk,
        include_hipengine=include_hipengine,
        extra_hipengine=extra_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
        kv_pool=kv_pool,
        phase=phase,
    )


def _chat_stream_error(
    response_id: str,
    created: int,
    model: str,
    message: str,
    *,
    status_code: int = 500,
    code: str | None = None,
    param: str | None = None,
    error_type: str = "server_error",
    finish_details: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    include_hipengine: bool = False,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
) -> str:
    error = _error_payload(
        message=message,
        error_type=error_type,
        code=code,
        param=param,
        status_code=status_code,
        finish_details=finish_details,
        extra=extra,
    )
    return chat_error(
        response_id,
        created,
        model,
        error=error,
        finish_details=finish_details,
        include_hipengine=include_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
    )


def _attach_choice_telemetry(choice: dict[str, Any], detail: GenerationOutput | None) -> None:
    if detail is None:
        return
    telemetry = detail.telemetry
    payload = {} if telemetry is None else telemetry.to_json_dict()
    if detail.generated_token_ids is not None:
        payload["generated_token_ids"] = list(detail.generated_token_ids)
        payload["generated_tokens"] = len(detail.generated_token_ids)
    if not payload:
        return
    finish_details = choice.get("finish_details")
    if isinstance(finish_details, Mapping):
        payload["finish_details"] = dict(finish_details)
        decode_state = payload.get("decode_state")
        if isinstance(decode_state, Mapping) and "continuation_eligible" in finish_details:
            decode_state = dict(decode_state)
            decode_state["continuation_eligible"] = bool(finish_details["continuation_eligible"])
            payload["decode_state"] = decode_state
    existing = choice.get("hipengine")
    if isinstance(existing, Mapping):
        merged = dict(existing)
        merged.update(payload)
        choice["hipengine"] = merged
        return
    choice["hipengine"] = payload


def _completion_stream(
    response_id: str,
    created: int,
    model: str,
    texts: Sequence[str],
    choices: Sequence[dict[str, Any]],
    *,
    details: Sequence[GenerationOutput] | None = None,
    generation_shape: Mapping[str, Any] | None = None,
    mtp_dispatch: _MTPDispatch | None = None,
    usage: Mapping[str, int] | None = None,
    token_accounting: StreamTokenAccounting | None = None,
    include_hipengine: bool = False,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
    done_phase: str = "done",
    scheduler_token_chunks: Sequence[Mapping[str, Any]] | None = None,
) -> Iterator[str]:
    if isinstance(stream_started_at, StreamTimingTracker):
        stream_started_at.buffered = True
    choices_by_index = {int(choice["index"]): choice for choice in choices}
    details_by_index = (
        {index: detail for index, detail in enumerate(details)}
        if details is not None
        else {}
    )
    scheduler_chunks_by_index = _scheduler_token_chunks_by_request(scheduler_token_chunks)
    for index, text in enumerate(texts):
        choice = choices_by_index.get(index, {})
        scheduler_chunks = scheduler_chunks_by_index.get(index, ())
        if _scheduler_chunks_match_completion_text(
            text,
            scheduler_chunks,
            require_logprobs=choice.get("logprobs") is not None,
        ):
            phase = "structured" if done_phase == "structured" else "answer"
            for raw_chunk in scheduler_chunks:
                stream_chunk = _scheduler_payload_stream_chunk(raw_chunk)
                if stream_chunk is None:
                    continue
                token_payload = (
                    token_accounting.observe(
                        phase,
                        stream_chunk.text,
                        cumulative_tokens=_stream_chunk_generated_token_total(stream_chunk),
                    )
                    if include_hipengine and token_accounting is not None and len(choices) == 1
                    else None
                )
                yield completion_delta(
                    response_id,
                    created,
                    model,
                    stream_chunk.text,
                    index=index,
                    logprobs=(
                        _completion_stream_logprobs(stream_chunk)
                        if choice.get("logprobs") is not None
                        else None
                    ),
                    tokens=token_payload,
                    stream_chunk=stream_chunk,
                    include_hipengine=include_hipengine,
                    stream_started_at=stream_started_at,
                    routing=routing,
                    phase=phase,
                )
            continue
        final_stream_chunk = _stream_chunk_from_detail("", details_by_index.get(index))
        phase = "structured" if done_phase == "structured" else "answer"
        token_payload = (
            token_accounting.observe(phase, text)
            if include_hipengine and token_accounting is not None and len(choices) == 1
            else None
        )
        yield completion_delta(
            response_id,
            created,
            model,
            text,
            index=index,
            logprobs=choice.get("logprobs"),
            tokens=token_payload,
            stream_chunk=_buffered_delta_stream_chunk(
                text,
                final_stream_chunk,
                phase=phase,
                tokens=token_payload,
            ),
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
            phase=phase,
        )
    final_tokens = (
        stream_usage_token_payload(usage, token_accounting)
        if include_hipengine and usage is not None and len(choices) == 1
        else None
    )
    for choice in choices:
        yield _completion_stream_done(
            response_id,
            created,
            model,
            str(choice["finish_reason"]),
            index=choice["index"],
            finish_details=choice.get("finish_details"),
            tokens=final_tokens,
            stream_chunk=_stream_chunk_from_detail("", details_by_index.get(int(choice["index"]))),
            include_hipengine=include_hipengine,
            extra_hipengine=_stream_speculative_mtp_metadata(
                (generation_shape or {}).get("route", _SPECULATIVE_MTP_DEFAULT_ROUTE),
                details_by_index.get(int(choice["index"])),
                route_decision=(generation_shape or {}).get("route_decision"),
                mtp_dispatch=mtp_dispatch,
            ),
            stream_started_at=stream_started_at,
            routing=routing,
            kv_pool=kv_pool,
            phase=done_phase,
        )
    if usage is not None:
        yield completion_usage(
            response_id,
            created,
            model,
            usage,
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
            kv_pool=kv_pool,
        )
    yield "data: [DONE]\n\n"


def _scheduler_token_chunks_by_request(
    chunks: Sequence[Mapping[str, Any]] | None,
) -> dict[int, list[Mapping[str, Any]]]:
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    if not chunks:
        return grouped
    for chunk in chunks:
        try:
            request_id = int(chunk.get("request_id"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        grouped.setdefault(request_id, []).append(chunk)
    for request_chunks in grouped.values():
        request_chunks.sort(key=lambda item: int(item.get("token_index", 0)))
    return grouped


def _scheduler_payload_stream_chunk(payload: Mapping[str, Any]) -> GenerationStreamChunk | None:
    raw_chunk = payload.get("chunk")
    if not isinstance(raw_chunk, Mapping):
        return None
    return _coerce_generation_stream_chunk(raw_chunk)


def _stream_chunk_row_index(
    stream_chunk: GenerationStreamChunk,
    *,
    row_count: int,
) -> int | None:
    telemetry = stream_chunk.telemetry
    if telemetry is None:
        return None
    row_index = int(telemetry.decode_state.row_index)
    if 0 <= row_index < int(row_count):
        return row_index
    return None


def _scheduler_chunks_match_completion_text(
    text: str,
    chunks: Sequence[Mapping[str, Any]],
    *,
    require_logprobs: bool,
) -> bool:
    if not chunks:
        return False
    pieces: list[str] = []
    for payload in chunks:
        raw_chunk = payload.get("chunk")
        if not isinstance(raw_chunk, Mapping):
            return False
        chunk_text = raw_chunk.get("text")
        if not isinstance(chunk_text, str):
            return False
        if require_logprobs and not raw_chunk.get("token_logprobs"):
            return False
        pieces.append(chunk_text)
    return "".join(pieces) == str(text)


def _withheld_scheduler_tool_chunks_payload(
    reason: str,
    *,
    raw_text: str,
    scheduler_chunks: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not scheduler_chunks:
        return None
    pieces: list[str] = []
    chunk_text_bytes: list[int] = []
    execution_paths: set[str] = set()
    malformed_chunk_count = 0
    for payload in scheduler_chunks:
        stream_chunk = _scheduler_payload_stream_chunk(payload)
        if stream_chunk is None:
            malformed_chunk_count += 1
            continue
        chunk_text = str(stream_chunk.text)
        pieces.append(chunk_text)
        chunk_text_bytes.append(len(chunk_text.encode("utf-8")))
        telemetry = stream_chunk.telemetry
        execution_path = None if telemetry is None else telemetry.decode_state.execution_path
        if execution_path:
            execution_paths.add(str(execution_path))
    if not pieces and malformed_chunk_count == 0:
        return None
    text = "".join(pieces)
    return {
        "withheld_scheduler_tool_chunks": {
            "surface": "chat_tool_argument_delta",
            "reason": str(reason),
            "public_delta": "withheld",
            "chunk_count": len(pieces),
            "malformed_chunk_count": malformed_chunk_count,
            "raw_text_matches": malformed_chunk_count == 0 and text == str(raw_text),
            "text_bytes": len(text.encode("utf-8")),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chunk_text_bytes": chunk_text_bytes,
            "execution_paths": sorted(execution_paths),
        }
    }


def _withheld_scheduler_logprob_chunks_payload(
    reason: str,
    *,
    raw_text: str,
    scheduler_chunks: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not scheduler_chunks:
        return None
    pieces: list[str] = []
    chunk_text_bytes: list[int] = []
    execution_paths: set[str] = set()
    malformed_chunk_count = 0
    chunks_with_logprobs = 0
    token_logprob_count = 0
    for payload in scheduler_chunks:
        stream_chunk = _scheduler_payload_stream_chunk(payload)
        if stream_chunk is None:
            malformed_chunk_count += 1
            continue
        chunk_text = str(stream_chunk.text)
        pieces.append(chunk_text)
        chunk_text_bytes.append(len(chunk_text.encode("utf-8")))
        if stream_chunk.token_logprobs:
            chunks_with_logprobs += 1
            token_logprob_count += len(stream_chunk.token_logprobs)
        telemetry = stream_chunk.telemetry
        execution_path = None if telemetry is None else telemetry.decode_state.execution_path
        if execution_path:
            execution_paths.add(str(execution_path))
    if not pieces and malformed_chunk_count == 0:
        return None
    text = "".join(pieces)
    return {
        "withheld_scheduler_logprob_chunks": {
            "surface": "chat_logprob_delta",
            "reason": str(reason),
            "public_delta": "buffered_without_scheduler_logprobs",
            "chunk_count": len(pieces),
            "malformed_chunk_count": malformed_chunk_count,
            "chunks_with_logprobs": chunks_with_logprobs,
            "token_logprob_count": token_logprob_count,
            "raw_text_matches": malformed_chunk_count == 0 and text == str(raw_text),
            "text_bytes": len(text.encode("utf-8")),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chunk_text_bytes": chunk_text_bytes,
            "execution_paths": sorted(execution_paths),
        }
    }


def _scheduler_chunks_support_chat_logprob_stream(
    text: str,
    chunks: Sequence[Mapping[str, Any]],
    *,
    initially_open: bool = False,
) -> bool:
    if not _scheduler_chunks_match_completion_text(text, chunks, require_logprobs=True):
        return False
    splitter = _ReasoningSplitter(initially_open=initially_open)
    last_stream_chunk: GenerationStreamChunk | None = None
    for raw_chunk in chunks:
        stream_chunk = _scheduler_payload_stream_chunk(raw_chunk)
        if stream_chunk is None:
            return False
        last_stream_chunk = stream_chunk
        for delta_field, chunk in splitter.feed(stream_chunk.text):
            if delta_field == "content" and not _stream_token_logprobs_for_text(stream_chunk, chunk):
                return False
            if delta_field == "reasoning_content" and not _stream_token_logprobs_for_text(
                stream_chunk,
                stream_chunk.text,
            ):
                return False
    for delta_field, chunk in splitter.finish():
        if last_stream_chunk is None:
            return False
        if delta_field == "content" and not _stream_token_logprobs_for_text(last_stream_chunk, chunk):
            return False
        if delta_field == "reasoning_content" and not _stream_token_logprobs_for_text(
            last_stream_chunk,
            last_stream_chunk.text,
        ):
            return False
    return True


def _chat_stream(
    response_id: str,
    created: int,
    model: str,
    text: str,
    finish_reason: str,
) -> Iterator[str]:
    yield chat_role(response_id, created, model)
    split = _split_reasoning(text)
    if split.reasoning_content:
        yield chat_delta(
            response_id,
            created,
            model,
            "reasoning_content",
            split.reasoning_content,
        )
    if split.content:
        yield chat_delta(response_id, created, model, "content", split.content)
    yield _chat_stream_done(response_id, created, model, finish_reason)
    yield "data: [DONE]\n\n"


def _chat_stream_parsed(
    response_id: str,
    created: int,
    model: str,
    parsed: _ParsedChatOutput,
    finish_reason: str,
    *,
    index: int = 0,
    tool_index_offset: int = 0,
    logprobs: Mapping[str, Any] | None = None,
    finish_details: Mapping[str, Any] | None = None,
    done_tokens: Mapping[str, int] | None = None,
    token_accounting: StreamTokenAccounting | None = None,
    stream_chunk: GenerationStreamChunk | None = None,
    include_hipengine: bool = False,
    final_hipengine: Mapping[str, Any] | None = None,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
    done_phase: str = "done",
) -> Iterator[str]:
    if isinstance(stream_started_at, StreamTimingTracker):
        stream_started_at.buffered = True
    split = _split_reasoning(
        parsed.text,
        initially_open=parsed.reasoning_initially_open,
    )
    if split.reasoning_content:
        token_payload = (
            token_accounting.observe("think", split.reasoning_content)
            if token_accounting is not None
            else None
        )
        yield chat_delta(
            response_id,
            created,
            model,
            "reasoning_content",
            split.reasoning_content,
            index=index,
            tokens=token_payload,
            stream_chunk=_buffered_delta_stream_chunk(
                split.reasoning_content,
                stream_chunk,
                phase="think",
                tokens=token_payload,
            ),
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
        )
    if split.content:
        content_phase = "structured" if done_phase == "structured" and not parsed.tool_calls else "answer"
        token_payload = (
            token_accounting.observe(content_phase, split.content)
            if token_accounting is not None
            else None
        )
        yield chat_delta(
            response_id,
            created,
            model,
            "content",
            split.content,
            index=index,
            logprobs=logprobs,
            tokens=token_payload,
            stream_chunk=_buffered_delta_stream_chunk(
                split.content,
                stream_chunk,
                phase=content_phase,
                tokens=token_payload,
            ),
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
            phase=content_phase,
        )
    for tool_index, call in enumerate(parsed.tool_calls, start=tool_index_offset):
        for chunk_index, argument_chunk in enumerate(tool_call_argument_chunks(call.arguments)):
            token_payload = (
                token_accounting.observe("tool_call", argument_chunk)
                if token_accounting is not None
                else None
            )
            yield chat_tool_call(
                response_id,
                created,
                model,
                call,
                index=index,
                tool_index=tool_index,
                argument_chunk=argument_chunk,
                include_name=chunk_index == 0,
                # These are raw model-token probabilities, as in blocking chat,
                # not probabilities of the parser's serialized JSON arguments.
                # Publish once if no content delta already carried the payload.
                logprobs=(logprobs if not split.content and tool_index == 0 and chunk_index == 0 else None),
                tokens=token_payload,
                stream_chunk=_buffered_delta_stream_chunk(
                    argument_chunk,
                    stream_chunk,
                    phase="tool_call",
                    tokens=token_payload,
                ),
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing,
            )
    final_tokens = done_tokens
    if token_accounting is not None and token_accounting.streamed_tokens > 0:
        accounting_snapshot = token_accounting.snapshot()
        if final_tokens is None:
            final_tokens = accounting_snapshot
        else:
            final_tokens = {**dict(final_tokens), **accounting_snapshot}
    done_reason = "tool_calls" if parsed.tool_calls else finish_reason
    yield _chat_stream_done(
        response_id,
        created,
        model,
        done_reason,
        index=index,
        finish_details=finish_details,
        tokens=final_tokens,
        stream_chunk=stream_chunk,
        include_hipengine=include_hipengine,
        extra_hipengine=final_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
        kv_pool=kv_pool,
        phase=done_phase,
    )


def _scheduler_tool_call_argument_fragments(
    parsed: _ParsedChatOutput,
    raw_text: str,
    scheduler_chunks: Sequence[Mapping[str, Any]],
) -> tuple[_SchedulerToolArgumentFragment, ...]:
    if not parsed.tool_calls or parsed.text.strip():
        return ()
    chunk_ranges: list[tuple[int, int, Mapping[str, Any], GenerationStreamChunk]] = []
    pieces: list[str] = []
    cursor = 0
    for payload in scheduler_chunks:
        stream_chunk = _scheduler_payload_stream_chunk(payload)
        if stream_chunk is None:
            return ()
        text = stream_chunk.text
        pieces.append(text)
        next_cursor = cursor + len(text)
        chunk_ranges.append((cursor, next_cursor, payload, stream_chunk))
        cursor = next_cursor
    reconstructed = "".join(pieces)
    if reconstructed != str(raw_text):
        return ()

    fragments: list[_SchedulerToolArgumentFragment] = []
    search_start = 0
    for tool_index, call in enumerate(parsed.tool_calls):
        if not call.raw_text or not call.arguments:
            return ()
        call_start = reconstructed.find(call.raw_text, search_start)
        if call_start < 0:
            return ()
        call_end = call_start + len(call.raw_text)
        argument_offset = call.raw_text.find(call.arguments)
        if argument_offset < 0:
            return ()
        argument_start = call_start + argument_offset
        argument_end = argument_start + len(call.arguments)
        call_fragments: list[_SchedulerToolArgumentFragment] = []
        for chunk_start, chunk_end, _payload, stream_chunk in chunk_ranges:
            overlap_start = max(chunk_start, argument_start)
            overlap_end = min(chunk_end, argument_end)
            if overlap_start >= overlap_end:
                continue
            call_fragments.append(
                _SchedulerToolArgumentFragment(
                    tool_index=tool_index,
                    call=call,
                    text=reconstructed[overlap_start:overlap_end],
                    stream_chunk=stream_chunk,
                )
            )
        if "".join(fragment.text for fragment in call_fragments) != call.arguments:
            return ()
        fragments.extend(call_fragments)
        search_start = call_end
    return tuple(fragments)


def _chat_stream_scheduler_tool_call_chunks(
    response_id: str,
    created: int,
    model: str,
    fragments: Sequence[_SchedulerToolArgumentFragment],
    *,
    index: int = 0,
    finish_details: Mapping[str, Any] | None = None,
    token_accounting: StreamTokenAccounting | None = None,
    final_stream_chunk: GenerationStreamChunk | None = None,
    include_hipengine: bool = False,
    final_hipengine: Mapping[str, Any] | None = None,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
) -> Iterator[str]:
    if isinstance(stream_started_at, StreamTimingTracker):
        stream_started_at.buffered = True
    last_stream_chunk: GenerationStreamChunk | None = None
    emitted_by_tool: set[int] = set()
    for fragment in fragments:
        last_stream_chunk = stream_chunk_with_phase(fragment.stream_chunk, "tool_call")
        token_payload = (
            token_accounting.observe("tool_call", fragment.text)
            if token_accounting is not None
            else None
        )
        include_name = fragment.tool_index not in emitted_by_tool
        emitted_by_tool.add(fragment.tool_index)
        yield chat_tool_call(
            response_id,
            created,
            model,
            fragment.call,
            index=index,
            tool_index=fragment.tool_index,
            argument_chunk=fragment.text,
            include_name=include_name,
            tokens=token_payload,
            stream_chunk=last_stream_chunk,
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
        )
    final_tokens = None
    if token_accounting is not None and token_accounting.streamed_tokens > 0:
        final_tokens = token_accounting.snapshot()
    done_stream_chunk = last_stream_chunk
    if final_stream_chunk is not None:
        if done_stream_chunk is None:
            done_stream_chunk = final_stream_chunk
        elif final_stream_chunk.generated_token_ids is not None:
            done_stream_chunk = replace(
                done_stream_chunk,
                generated_token_ids=final_stream_chunk.generated_token_ids,
            )
    yield _chat_stream_done(
        response_id,
        created,
        model,
        "tool_calls",
        index=index,
        finish_details=finish_details,
        tokens=final_tokens,
        stream_chunk=done_stream_chunk,
        include_hipengine=include_hipengine,
        extra_hipengine=final_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
        kv_pool=kv_pool,
        phase="tool_call",
    )


def _chat_stream_scheduler_text_chunks(
    response_id: str,
    created: int,
    model: str,
    scheduler_chunks: Sequence[Mapping[str, Any]],
    finish_reason: str,
    *,
    index: int = 0,
    include_logprobs: bool = False,
    content_phase: str = "answer",
    reasoning_initially_open: bool = False,
    finish_details: Mapping[str, Any] | None = None,
    token_accounting: StreamTokenAccounting | None = None,
    include_hipengine: bool = False,
    final_hipengine: Mapping[str, Any] | None = None,
    stream_started_at: StreamTimingSource = None,
    routing: Mapping[str, Any] | None = None,
    kv_pool: Mapping[str, float] | None = None,
    done_phase: str = "done",
) -> Iterator[str]:
    if isinstance(stream_started_at, StreamTimingTracker):
        stream_started_at.buffered = True
    splitter = _ReasoningSplitter(initially_open=reasoning_initially_open)
    last_stream_chunk: GenerationStreamChunk | None = None
    for raw_chunk in scheduler_chunks:
        stream_chunk = _scheduler_payload_stream_chunk(raw_chunk)
        if stream_chunk is None:
            continue
        last_stream_chunk = stream_chunk
        for delta_field, chunk in splitter.feed(stream_chunk.text):
            phase = "think" if delta_field == "reasoning_content" else content_phase
            token_payload = (
                token_accounting.observe(phase, chunk) if token_accounting is not None else None
            )
            logprobs = (
                _chat_stream_logprobs(stream_chunk, chunk)
                if include_logprobs and delta_field == "content"
                else None
            )
            reasoning_logprobs = (
                _chat_reasoning_stream_logprobs(stream_chunk, chunk)
                if include_logprobs and delta_field == "reasoning_content"
                else None
            )
            yield chat_delta(
                response_id,
                created,
                model,
                delta_field,
                chunk,
                index=index,
                logprobs=logprobs,
                reasoning_logprobs=reasoning_logprobs,
                tokens=token_payload,
                stream_chunk=stream_chunk_with_phase(stream_chunk, phase),
                include_hipengine=include_hipengine,
                stream_started_at=stream_started_at,
                routing=routing,
                phase=phase,
            )
    for delta_field, chunk in splitter.finish():
        phase = "think" if delta_field == "reasoning_content" else content_phase
        token_payload = (
            token_accounting.observe(phase, chunk) if token_accounting is not None else None
        )
        logprobs = None
        reasoning_logprobs = None
        if include_logprobs and last_stream_chunk is not None:
            if delta_field == "content":
                logprobs = _chat_stream_logprobs(last_stream_chunk, chunk)
            elif delta_field == "reasoning_content":
                reasoning_logprobs = _chat_reasoning_stream_logprobs(last_stream_chunk, chunk)
        yield chat_delta(
            response_id,
            created,
            model,
            delta_field,
            chunk,
            index=index,
            logprobs=logprobs,
            reasoning_logprobs=reasoning_logprobs,
            tokens=token_payload,
            stream_chunk=(
                None if last_stream_chunk is None else stream_chunk_with_phase(last_stream_chunk, phase)
            ),
            include_hipengine=include_hipengine,
            stream_started_at=stream_started_at,
            routing=routing,
            phase=phase,
        )
    final_tokens = None
    if token_accounting is not None and token_accounting.streamed_tokens > 0:
        final_tokens = token_accounting.snapshot()
    done_stream_chunk = (
        None if last_stream_chunk is None else stream_chunk_with_phase(last_stream_chunk, done_phase)
    )
    yield _chat_stream_done(
        response_id,
        created,
        model,
        finish_reason,
        index=index,
        finish_details=finish_details,
        tokens=final_tokens,
        stream_chunk=done_stream_chunk,
        include_hipengine=include_hipengine,
        extra_hipengine=final_hipengine,
        stream_started_at=stream_started_at,
        routing=routing,
        kv_pool=kv_pool,
        phase=done_phase,
    )
