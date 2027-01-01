"""Chat events: one live choice, several live choices, or a finished answer.

These write the answer. ``GenerationStream`` ends the response, so nothing here
sends usage, errors or ``[DONE]``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import replace
from typing import Any

from hipengine.generation import (
    FinishDetails,
    GenerationOutput,
    GenerationStreamChunk,
    TokenLogprob,
)
from hipengine.generation.constraints import ToolCallConstraintSpec
from hipengine.server.batcher import _GeneratedBatch
from hipengine.server.chat_answer import ChatAnswer, interpret_chat_output, tool_validation_error
from hipengine.server.chat_output import (
    _CHAT_TEMPLATE_TERMINAL_MARKERS,
    _ParsedChatOutput,
    _ParsedToolCall,
    _ReasoningSplitter,
    _split_reasoning,
    _strip_chat_terminal_markers,
    _tag_suffix_len,
    _xml_parameter_is_string_typed,
)
from hipengine.server.chat_prompt import _reasoning_initially_open_for_prompt
from hipengine.server.chat_result_policy import tool_function, tool_parameters_schema
from hipengine.server.config import _LOGGER, _model_chat_protocol_target
from hipengine.server.continuations import _session_cache_action
from hipengine.server.engine_calls import (
    _coalesce_stream_logprobs,
    _coerce_generation_stream_chunk,
    _output_from_stream_chunk,
    _stream_chunk_from_detail,
)
from hipengine.server.finish import (
    _LiteralStopStream,
    _apply_stop,
    _chat_finish_details_payload,
    _finish_reason_for_output,
    _iterate_with_literal_stops,
    _literal_stop_terminal_chunk,
)
from hipengine.server.generation_service import LiveGeneration
from hipengine.server.generation_stream import GenerationStream, live_route_metadata, live_row_usage
from hipengine.server.logprob_payloads import (
    _LiveSourceChunk,
    _chat_reasoning_stream_logprobs,
    _chat_stream_logprobs,
    _chat_visible_content_logprobs,
    _live_splitter_stream_chunk_for_delta,
    _trim_live_splitter_source_chunks,
    _validate_stream_logprob_chunk,
)
from hipengine.server.request_control import _RequestControl, _iterate_with_request_control
from hipengine.server.schemas import ChatCompletionRequest
from hipengine.server.speculation_routing import _SPECULATIVE_MTP_DEFAULT_ROUTE
from hipengine.server.sse import (
    _chat_stream_done,
    _chat_stream_parsed,
    _chat_stream_scheduler_text_chunks,
    _chat_stream_scheduler_tool_call_chunks,
    _scheduler_chunks_match_completion_text,
    _scheduler_chunks_support_chat_logprob_stream,
    _scheduler_token_chunks_by_request,
    _scheduler_tool_call_argument_fragments,
    _stream_chunk_generated_token_total,
    _stream_chunk_row_index,
    _stream_token_accounting,
    _withheld_scheduler_logprob_chunks_payload,
    _withheld_scheduler_tool_chunks_payload,
)
from hipengine.server.stream_events import (
    StreamTokenAccounting,
    chat_delta,
    chat_role,
    chat_tool_call,
    stream_chunk_with_phase,
    stream_usage_token_payload,
)
from hipengine.server.structured_requests import _structured_result_validation
from hipengine.server.thinking import _ThinkingControl
from hipengine.server.tool_results import _chat_message_from_parsed
from hipengine.server.tool_stream import ToolStreamError, XMLToolStream
from hipengine.server.usage import (
    _merge_hipengine_metadata,
    _reasoning_controls_hipengine_block,
    _set_reasoning_usage,
    _stream_speculative_mtp_metadata,
    _usage,
)

# message, finish reason, finish details, raw output
Settle = Callable[[Mapping[str, Any], str, dict[str, Any], str], Awaitable[None]]


def _phase(field: str) -> str:
    return "think" if field == "reasoning_content" else "answer"


class _LiveToolCalls:
    """Text and tool calls streamed while the model is still writing them."""

    def __init__(
        self,
        calls: Any,
        stream: GenerationStream,
        accounting: StreamTokenAccounting | None,
    ) -> None:
        self._stream = stream
        self._accounting = accounting
        self._calls = calls
        self.calls: dict[int, _ParsedToolCall] = {}

    def feed(self, parts: Iterable[Any], chunk: GenerationStreamChunk | None) -> Iterator[str]:
        try:
            for part in parts:
                if part.field == "reasoning_content":
                    yield from self._events([(part.field, -1, "", part.text)], chunk)
                else:
                    yield from self._events(self._calls.feed(part.text), chunk)
        except ToolStreamError as exc:
            _LOGGER.warning("Tool stream rejected: %s", exc)
            raise tool_validation_error(
                None, finish_details=FinishDetails(reason="invalid_tool_call").to_json_dict(),
            ) from exc

    def _events(
        self, deltas: Iterable[tuple[str, int, str, str]], chunk: GenerationStreamChunk | None,
    ) -> Iterator[str]:
        for field, index, name, fragment in deltas:
            phase = "tool_call" if field == "tool" else _phase(field)
            tokens = None if self._accounting is None else self._accounting.observe(phase, fragment)
            if field != "tool":
                yield self._stream.event(
                    chat_delta, field, fragment, tokens=tokens, stream_chunk=chunk, phase=phase,
                )
                continue
            if name:
                self.calls[index] = _ParsedToolCall(
                    id=f"call_{uuid.uuid4().hex[:24]}", name=name, arguments="",
                )
            call = self.calls[index]
            call = self.calls[index] = replace(call, arguments=call.arguments + fragment)
            yield self._stream.event(
                chat_tool_call, call, tool_index=index, argument_chunk=fragment,
                include_name=bool(name), tokens=tokens, stream_chunk=chunk,
            )

    def check(self, answer: ChatAnswer) -> None:
        """Refuse to finish if the streamed calls are not the validated ones.

        A partially streamed call must never end as a successful empty response.
        Clients may execute it only after ``tool_calls`` finishes the choice, so
        a call the length limit cut short may end the choice with ``length``.
        """

        if answer.finish_reason == "length":
            return
        buffered = self._calls.buffered
        if buffered and not self.calls:
            return
        final_calls = answer.parsed.tool_calls
        if buffered:
            final_calls = final_calls[: len(self.calls)]
        try:
            matches = (buffered or self._calls.state == "text") and [
                (call.name, json.loads(call.arguments)) for call in self.calls.values()
            ] == [(call.name, json.loads(call.arguments)) for call in final_calls]
        except ValueError:
            matches = False
        if matches and not answer.validation.failed:
            return
        _LOGGER.warning(
            "Tool stream validation failed: parser_failed=%s stream_state=%s "
            "streamed_calls=%d parsed_calls=%d",
            answer.validation.failed,
            self._calls.state,
            len(self.calls),
            len(answer.parsed.tool_calls),
        )
        raise tool_validation_error(
            answer.validation.failure_reason, finish_details=answer.finish_details,
        )

    def finish(self, chunk: GenerationStreamChunk | None) -> Iterator[str]:
        """Send held-back text, unless it belongs to a call that was cut short."""

        if not self._calls.buffered and self._calls.state == "text":
            yield from self._events(self._calls.finish(), chunk)

    def unsent(self, parsed: _ParsedChatOutput) -> _ParsedChatOutput:
        """What the client has not received yet."""

        if not self._calls.buffered:
            return replace(parsed, text="", tool_calls=(), reasoning_initially_open=False)
        content = _split_reasoning(
            parsed.text, initially_open=parsed.reasoning_initially_open,
        ).content
        sent = self._calls.content
        remainder = content.removeprefix(sent)
        if sent and remainder == content:  # the stream leaves out space before the first word
            remainder = content.lstrip().removeprefix(sent.lstrip())
        if content.strip() == sent.strip():
            remainder = ""
        return replace(
            parsed,
            text=remainder,
            tool_calls=parsed.tool_calls[len(self.calls):],
            reasoning_initially_open=False,
        )


class _LivePrefix:
    """Stream text up to the first marker that needs the whole-turn parser.

    Hold only a possible marker prefix. After a marker, the normal raw text
    collector owns the suffix until the parser has validated it.
    """

    def __init__(self, markers: Sequence[str]) -> None:
        self._markers = (*markers, *_CHAT_TEMPLATE_TERMINAL_MARKERS)
        self._pending = ""
        self._stopped = False
        self.sent = 0

    def feed(self, text: str) -> str:
        if self._stopped:
            return ""
        text = self._pending + text
        end = min((text.index(m) for m in self._markers if m in text), default=len(text))
        if end < len(text):
            self._stopped = True
            self._pending = ""
        else:
            end -= max(_tag_suffix_len(text, marker) for marker in self._markers)
            self._pending = text[end:]
        self.sent += end
        return text[:end]


class _LiveText:
    """Reasoning and content deltas, each tied to the chunks it came from."""

    def __init__(
        self,
        request: ChatCompletionRequest,
        splitter: _ReasoningSplitter,
        stream: GenerationStream,
        accounting: StreamTokenAccounting | None,
    ) -> None:
        self._logprobs = bool(request.logprobs)
        self._splitter = splitter
        self._stream = stream
        self._accounting = accounting
        self._sources: list[_LiveSourceChunk] = []
        self._offset = 0

    def feed(self, chunk: GenerationStreamChunk) -> Iterator[str]:
        start, self._offset = self._offset, self._offset + len(chunk.text)
        self._sources.append(
            _LiveSourceChunk(source_start=start, source_end=self._offset, stream_chunk=chunk)
        )
        yield from self._events(self._splitter.feed_parts(chunk.text), chunk)
        _trim_live_splitter_source_chunks(
            self._sources, min_source_start=self._splitter.pending_source_start,
        )

    def finish(self, last_chunk: GenerationStreamChunk | None) -> Iterator[str]:
        yield from self._events(self._splitter.finish_parts(), last_chunk)

    def _events(
        self, parts: Iterable[Any], chunk: GenerationStreamChunk | None,
    ) -> Iterator[str]:
        for part in parts:
            phase = _phase(part.field)
            source = _live_splitter_stream_chunk_for_delta(
                self._sources,
                chunk,
                part.text,
                source_start=part.source_start,
                source_end=part.source_end,
                phase=phase,
            )
            with_logprobs = self._logprobs and source is not None
            tokens = None
            if self._accounting is not None and source is not None:
                tokens = self._accounting.observe(
                    phase,
                    source.text,
                    cumulative_tokens=_stream_chunk_generated_token_total(source),
                )
            elif self._accounting is not None:
                tokens = self._accounting.observe(phase, part.text)
            yield self._stream.event(
                chat_delta,
                part.field,
                part.text,
                logprobs=(
                    _chat_stream_logprobs(source, part.text)
                    if with_logprobs and phase == "answer"
                    else None
                ),
                reasoning_logprobs=(
                    _chat_reasoning_stream_logprobs(source, part.text)
                    if with_logprobs and phase == "think" and self._stream.include_hipengine
                    else None
                ),
                tokens=tokens,
                stream_chunk=source,
                phase=phase,
            )


def _live_call_stream(
    request: ChatCompletionRequest, constraint: ToolCallConstraintSpec | None, parser: Any,
) -> Any | None:
    """What reads calls out of unfinished output: the model's own stream, else the XML one.

    The model's stream gets the declared functions by name, each with the schemas of its parameters.
    """

    model_stream = getattr(parser, "tool_stream", None)
    if callable(model_stream):
        return model_stream({
            name: dict((tool_parameters_schema(tool) or {}).get("properties") or {}) for tool in request.tools or ()
            if isinstance(name := tool_function(tool).get("name"), str) and name
        })
    if constraint is None or constraint.envelope != "xml":
        return None
    return XMLToolStream(
        names=constraint.tool_names,
        string_typed=lambda name, key: _xml_parameter_is_string_typed(
            request.tools, tool_name=name, key=key,
        ),
    )


async def live_chat_events(
    request: ChatCompletionRequest,
    live: LiveGeneration,
    stream: GenerationStream,
    control: _RequestControl,
    *,
    thinking: _ThinkingControl | None,
    reasoning_initially_open: bool,
    settle: Settle,
) -> AsyncGenerator[str, None]:
    """Send one choice as the engine produces it, then settle and close it."""

    engine = live.admitted.engine
    accounting = _stream_token_accounting(engine) if stream.include_hipengine else None
    parser = getattr(_model_chat_protocol_target(engine), "chat_tool_parser", None)
    splitter = _ReasoningSplitter(
        initially_open=reasoning_initially_open, model_tags=getattr(parser, "reasoning_tags", None),
    )
    # Some protocols frame even ordinary text with recipient markers.
    parse_whole = bool(request.tools) or getattr(parser, "buffer_chat_stream", False)
    calls = _live_call_stream(request, live.admitted.sampling.tool_call_constraint, parser)
    if reasoning_initially_open and getattr(calls, "reads_reasoning", False):
        calls = None  # Its first message has begun in the prompt.
    tools = None if calls is None or not parse_whole else _LiveToolCalls(calls, stream, accounting)
    text_deltas = _LiveText(request, splitter, stream, accounting)
    markers = getattr(parser, "live_text_until", ())
    # Declared tools can invalidate the entire answer. Do not publish their
    # prefix before validation, or rewrite source spans on a logprob stream.
    prefix = None
    if markers and parse_whole and tools is None and not request.tools and not request.logprobs:
        prefix = _LivePrefix(markers)
    yield stream.event(chat_role)

    stops = _LiteralStopStream(request.stop, live.admitted.stop_texts)
    pending_logprobs: list[TokenLogprob] = []
    last_chunk: GenerationStreamChunk | None = None
    async for token in _iterate_with_literal_stops(live.submit(), control, stops):
        # A byte-level tokenizer publishes incomplete UTF-8 as a chunk with no
        # text. Its record still belongs to the character that completes next,
        # so hold it rather than dropping it.
        chunk = _coalesce_stream_logprobs(_coerce_generation_stream_chunk(token), pending_logprobs)
        last_chunk = chunk
        if not chunk.text:
            continue
        if request.logprobs:
            _validate_stream_logprob_chunk(chunk)
        stream.text[0].append(chunk.text)
        if prefix is not None:
            safe = prefix.feed(chunk.text)
            if not safe:
                continue
            chunk = replace(chunk, text=safe)
        if not parse_whole or prefix is not None:
            for event in text_deltas.feed(chunk):
                yield event
        elif tools is not None:
            for event in tools.feed(splitter.feed_parts(chunk.text), chunk):
                yield event
    if tools is not None:
        for event in tools.feed(splitter.finish_parts(), last_chunk):
            yield event
    elif not parse_whole:
        for event in text_deltas.finish(last_chunk):
            yield event
    stream.generation_finished()

    raw_text = stops.raw_text if stops.stops else "".join(stream.text[0])
    text, finish_reason, matched_stop = _apply_stop(raw_text, request.stop)
    done_chunk = _literal_stop_terminal_chunk(last_chunk, stops.matched)
    detail = _output_from_stream_chunk(done_chunk, raw_text)
    usage = live_row_usage(engine, live.admitted.prompts, text, detail)
    stream.answered(usage)
    await stream.log_answer(last_chunk)
    final_tokens = None if accounting is None else stream_usage_token_payload(usage, accounting)
    final_metadata = _merge_hipengine_metadata(
        live_route_metadata(live, detail), _reasoning_controls_hipengine_block(thinking),
    )
    if not parse_whole:
        finish_reason = _finish_reason_for_output(detail, finish_reason, server_stop=stops.matched)
        finish_details = _chat_finish_details_payload(
            detail,
            finish_reason,
            text,
            cache_action=_session_cache_action(request),
            matched_stop=matched_stop,
        )
        message, _ = _chat_message_from_parsed(
            _ParsedChatOutput(
                text=text, tool_calls=(), reasoning_initially_open=reasoning_initially_open,
            )
        )
        await settle(message, finish_reason, finish_details, text)
        yield stream.event(
            _chat_stream_done,
            finish_reason,
            finish_details=finish_details,
            tokens=final_tokens,
            stream_chunk=done_chunk,
            extra_hipengine=final_metadata,
            kv_pool=await stream.kv_pool(),
        )
        return

    answer = interpret_chat_output(
        request, engine, raw_text, detail,
        reasoning_initially_open=reasoning_initially_open, stopped=stops.matched,
    )
    if tools is not None:
        tools.check(answer)
    if answer.hard_error is not None:
        raise answer.hard_error
    unsent, tool_index_offset = answer.parsed, 0
    if prefix is not None:
        # The parser guarantees an unchanged prefix before its first marker.
        # Continue the same reasoning splitter, even for a split channel tag.
        parsed_text = _strip_chat_terminal_markers(unsent.text)
        if not parsed_text.startswith(text[:prefix.sent]):
            raise RuntimeError("chat parser rewrote a published prefix")
        tail = parsed_text[prefix.sent:]
        if tail:
            for event in text_deltas.feed(replace(done_chunk, text=tail)):
                yield event
        for event in text_deltas.finish(done_chunk):
            yield event
        unsent = replace(unsent, text="", reasoning_initially_open=False)
        if accounting is not None:
            final_tokens = stream_usage_token_payload(usage, accounting)
    await settle(answer.message, answer.finish_reason, answer.finish_details, text)
    if prefix is not None and not unsent.tool_calls:
        yield stream.event(
            _chat_stream_done, answer.finish_reason, finish_details=answer.finish_details,
            tokens=final_tokens, stream_chunk=done_chunk, extra_hipengine=final_metadata,
            kv_pool=await stream.kv_pool(),
        )
        return
    if tools is not None:
        for event in tools.finish(last_chunk):
            yield event
        unsent, tool_index_offset = tools.unsent(answer.parsed), len(tools.calls)
    for event in stream.event(
        _chat_stream_parsed,
        unsent,
        answer.finish_reason,
        tool_index_offset=tool_index_offset,
        finish_details=answer.finish_details,
        done_tokens=final_tokens,
        token_accounting=accounting,
        stream_chunk=done_chunk,
        final_hipengine=final_metadata,
        kv_pool=await stream.kv_pool(),
    ):
        yield event


async def live_row_events(
    request: ChatCompletionRequest,
    live: LiveGeneration,
    stream: GenerationStream,
    control: _RequestControl,
    *,
    thinking: _ThinkingControl | None,
) -> AsyncGenerator[str, None]:
    """Send several plain-text choices, interleaved as the engine produces them."""

    engine, prompts = live.admitted.engine, live.admitted.prompts
    rows = range(len(prompts))
    accounting = [
        _stream_token_accounting(engine) if stream.include_hipengine else None for _ in rows
    ]
    initially_open = [_reasoning_initially_open_for_prompt(engine, prompt) for prompt in prompts]
    splitters = [_ReasoningSplitter(initially_open=opened) for opened in initially_open]
    last_chunks: list[GenerationStreamChunk | None] = [None for _ in rows]

    def deltas(row: int, parts: Iterable[Any]) -> Iterator[str]:
        row_accounting, chunk = accounting[row], last_chunks[row]
        for part in parts:
            phase = _phase(part.field)
            yield stream.event(
                chat_delta,
                part.field,
                part.text,
                index=row,
                tokens=None if row_accounting is None else row_accounting.observe(phase, part.text),
                stream_chunk=None if chunk is None else stream_chunk_with_phase(chunk, phase),
                phase=phase,
            )

    for row in rows:
        yield stream.event(chat_role, index=row)
    async for token in _iterate_with_request_control(live.submit(), control):
        chunk = _coerce_generation_stream_chunk(token)
        row = _stream_chunk_row_index(chunk, row_count=len(prompts))
        if row is None:
            raise RuntimeError("multi-row stream chunks must carry telemetry.decode_state.row_index")
        last_chunks[row] = chunk
        if chunk.text:
            stream.text[row].append(chunk.text)
            for event in deltas(row, splitters[row].feed_parts(chunk.text)):
                yield event
    stream.generation_finished()
    for row in rows:
        for event in deltas(row, splitters[row].finish_parts()):
            yield event

    texts = ["".join(chunks) for chunks in stream.text]
    usage = _usage(engine, prompts, texts)
    _set_reasoning_usage(
        usage,
        getattr(engine, "count_tokens", None),
        [
            _split_reasoning(text, initially_open=opened).reasoning_content
            for text, opened in zip(texts, initially_open, strict=True)
        ],
        last_chunks,
    )
    stream.answered(usage)
    await stream.log_answer(last_chunks[0])
    for row, text in enumerate(texts):
        detail = _output_from_stream_chunk(last_chunks[row], text)
        finish_reason = _finish_reason_for_output(detail, "stop")
        row_accounting = accounting[row]
        yield stream.event(
            _chat_stream_done,
            finish_reason,
            index=row,
            finish_details=_chat_finish_details_payload(
                detail, finish_reason, text, cache_action=_session_cache_action(request),
            ),
            tokens=(
                None
                if row_accounting is None
                else stream_usage_token_payload(_usage(engine, (prompts[row],), (text,)), row_accounting)
            ),
            stream_chunk=last_chunks[row],
            extra_hipengine=_reasoning_controls_hipengine_block(thinking),
            kv_pool=await stream.kv_pool(),
        )


def replayed_choice_events(
    request: ChatCompletionRequest,
    answer: ChatAnswer,
    detail: GenerationOutput,
    batch: _GeneratedBatch,
    stream: GenerationStream,
    *,
    index: int,
    engine: Any | None,
    thinking: _ThinkingControl | None,
    kv_pool: Mapping[str, float] | None,
) -> Iterator[str]:
    """Send a finished choice, in the scheduler's original chunks where they fit."""

    text, parsed = answer.text, answer.parsed
    with_logprobs = bool(request.logprobs)
    chunks: Sequence[Mapping[str, Any]] = _scheduler_token_chunks_by_request(
        batch.scheduler_token_chunks
    ).get(index, ())
    fragments: Sequence[Any] = ()
    if parsed.tool_calls and not with_logprobs and answer.is_as_generated:
        fragments = _scheduler_tool_call_argument_fragments(parsed, text, chunks)
    logprobs_map = not with_logprobs or _scheduler_chunks_support_chat_logprob_stream(
        text, chunks, initially_open=answer.reasoning_initially_open,
    )
    shape = batch.generation_shape or {}
    metadata = _stream_speculative_mtp_metadata(
        shape.get("route", _SPECULATIVE_MTP_DEFAULT_ROUTE),
        detail,
        route_decision=shape.get("route_decision"),
        mtp_dispatch=batch.mtp_dispatch,
    )
    withheld = None
    if answer.validation.failed:
        withheld = answer.validation.failure_reason
    elif answer.raw_parsed.tool_calls and not fragments:
        withheld = "unmappable_tool_arguments"
    if chunks and withheld is not None:
        metadata.update(
            _withheld_scheduler_tool_chunks_payload(
                str(withheld), raw_text=text, scheduler_chunks=chunks,
            )
            or {}
        )
    if chunks and not logprobs_map:
        metadata.update(
            _withheld_scheduler_logprob_chunks_payload(
                "unmappable_logprobs", raw_text=text, scheduler_chunks=chunks,
            )
            or {}
        )
    metadata.update(_reasoning_controls_hipengine_block(thinking) or {})
    structured = _structured_result_validation(request) and not parsed.tool_calls
    done_phase = "structured" if structured else "done"
    shared: dict[str, Any] = {
        "index": index,
        "finish_details": answer.finish_details,
        "token_accounting": _stream_token_accounting(engine) if stream.include_hipengine else None,
        "final_hipengine": metadata or None,
        "kv_pool": kv_pool,
    }
    yield stream.event(chat_role, index=index)
    if fragments:
        yield from stream.event(
            _chat_stream_scheduler_tool_call_chunks,
            fragments,
            final_stream_chunk=_stream_chunk_from_detail("", detail),
            **shared,
        )
        return
    if (
        not request.tools
        and not parsed.tool_calls
        and answer.is_as_generated
        and logprobs_map
        and _scheduler_chunks_match_completion_text(text, chunks, require_logprobs=with_logprobs)
    ):
        yield from stream.event(
            _chat_stream_scheduler_text_chunks,
            chunks,
            answer.finish_reason,
            include_logprobs=with_logprobs,
            content_phase="structured" if structured else "answer",
            reasoning_initially_open=answer.reasoning_initially_open,
            done_phase=done_phase,
            **shared,
        )
        return
    yield from stream.event(
        _chat_stream_parsed,
        parsed,
        answer.finish_reason,
        logprobs=(
            _chat_visible_content_logprobs(
                detail, text, initially_open=answer.reasoning_initially_open,
            )
            if with_logprobs
            else None
        ),
        stream_chunk=_stream_chunk_from_detail("", detail),
        done_phase=done_phase,
        **shared,
    )
