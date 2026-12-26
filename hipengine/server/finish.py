"""Stop-string handling and finish reasons."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from hipengine.generation import FinishDetails, GenerationOutput, GenerationStreamChunk, TokenLogprob
from hipengine.server.chat_output import (
    _ParsedChatOutput,
    _ParsedToolCall,
    _classify_chat_length_phase,
    _split_reasoning,
)
from hipengine.server.engine_calls import _coerce_generation_stream_chunk, _safe_count
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.prompt_tokens import _detokenize_ids
from hipengine.server.request_control import _iterate_with_request_control


class _LiteralStopStream:
    """Hold possible stop prefixes before publishing any response text.

    Keep original chunk boundaries where possible, and drain the backend after
    a match so its terminal IDs, usage and speculative attribution survive.
    """

    def __init__(self, stop: str | list[str] | None, texts: Mapping[tuple[int, ...], str] = MappingProxyType({})) -> None:
        self.stops = tuple(s for s in _stop_strings(stop) if s)
        self.texts = texts  # Of the stops that the engine leaves out.
        self.matched = False
        self.raw_parts: list[str] = []
        self.pending: list[GenerationStreamChunk] = []

    @property
    def raw_text(self) -> str:
        return "".join(self.raw_parts)

    def feed(self, chunk: GenerationStreamChunk) -> list[GenerationStreamChunk]:
        self.raw_parts.append(chunk.text)
        if self.matched:
            return [replace(chunk, text="", token_logprobs=())]
        if not chunk.text:
            # A byte-level tokenizer publishes an incomplete UTF-8 fragment as a
            # chunk with no text. Its record belongs to the character that
            # completes next, so it must survive to be coalesced onto that
            # chunk; dropping it would leave the client unable to rebuild the
            # text from token bytes.
            return [chunk]
        self.pending.append(chunk)
        text = "".join(item.text for item in self.pending)
        boundary, full = self._stop_boundary(text)
        if full is not None and full <= boundary:
            self.matched = True
            result = self._drain(full, partial=True)
            self.pending.clear()
            return result
        return self._drain(boundary, partial=False)

    def _stop_boundary(self, text: str) -> tuple[int, int | None]:
        """Return the safe publish length and the earliest completed match.

        A stop that has only partly arrived can still start earlier than one
        that already matched. Publishing past the earlier start would let a
        shorter stop win over a longer one that the client's text still
        contains, so the boundary is the earliest of the two. Publishing is
        held until the longer candidate resolves or the stream ends.
        """

        matches = [text.find(stop) for stop in self.stops if stop in text]
        full = min(matches) if matches else None
        boundary = len(text)
        for stop in self.stops:
            for start in range(max(0, len(text) - len(stop) + 1), len(text)):
                if stop.startswith(text[start:]):
                    boundary = min(boundary, start)
                    break
        return (boundary if full is None else min(boundary, full)), full

    def _drain(self, count: int, *, partial: bool) -> list[GenerationStreamChunk]:
        result = []
        while self.pending and count > 0:
            chunk = self.pending[0]
            if len(chunk.text) > count:
                if partial:
                    # A stop inside a token has no probability for the visible
                    # fragment. Preserve its ID, but report that logprob omitted.
                    records = []
                    left = count
                    for token in chunk.token_logprobs:
                        if left <= 0:
                            break
                        if len(token.token_text) <= left:
                            records.append(token)
                        else:
                            records.append(replace(token, token_text=token.token_text[:left],
                                                   logprob=None, top_logprobs=()))
                        left -= len(token.token_text)
                    result.append(replace(chunk, text=chunk.text[:count], token_logprobs=tuple(records)))
                break
            self.pending.pop(0)
            result.append(chunk)
            count -= len(chunk.text)
        return result

    def finish(self) -> list[GenerationStreamChunk]:
        if self.pending and not self.matched:
            text = "".join(item.text for item in self.pending)
            matches = [text.find(stop) for stop in self.stops if stop in text]
            if matches:
                # Held text that turned out to contain a stop: apply the same
                # earliest-match rule the non-streaming path uses.
                self.matched = True
                result = self._drain(min(matches), partial=True)
                self.pending.clear()
                return result
        result, self.pending = self.pending, []
        return result


async def _iterate_with_literal_stops(iterator, control, stops):
    source = _iterate_with_request_control(iterator, control)
    last = None
    try:
        async for token in source:
            if stops.texts and not stops.matched:
                token = _with_hidden_stop(_coerce_generation_stream_chunk(token), stops.texts)
            if not stops.stops:
                yield token
                continue
            last = _coerce_generation_stream_chunk(token)
            for chunk in stops.feed(last):
                yield chunk
        if stops.stops:
            for chunk in stops.finish():
                yield chunk
            if last is not None:
                # Buffered text can outlive the backend's terminal chunk. The
                # final metadata must still come from that terminal chunk.
                yield replace(last, text="", token_logprobs=())
    finally:
        await source.aclose()


def _literal_stop_terminal_chunk(chunk, matched):
    if chunk is None or not matched:
        return chunk
    finish = chunk.finish_details or FinishDetails(reason="stop")
    return replace(chunk, finish_details=replace(
        finish, reason="stop", length_limit=None, eos_token_id=None,
        continuation_eligible=False,
    ))


def _stop_texts(engine: Any, sampling: Any) -> dict[tuple[int, ...], str]:
    """The text of every stop that the engine will look for, by its tokens."""

    stops = {*((token,) for token in sampling.stop_token_ids), *sampling.stop_token_sequences}
    try:
        return {tokens: _detokenize_ids(engine, tokens) for tokens in stops}
    except OpenAIHTTPError:
        return {}  # Such an engine gets its stops cut by their strings only.


def _with_hidden_stop(
    item: GenerationOutput | GenerationStreamChunk, texts: Mapping[tuple[int, ...], str],
) -> GenerationOutput | GenerationStreamChunk:
    """``item`` with the stop that the engine left out of it at the end of its text again.

    An engine hides whole tokens. One of them can begin with a space that is not part of the client's string, and
    a stop can also be the end of a tool call, which the parser has to see. What the client named is cut later, by one
    rule for every answer, which also says which string it was.
    """

    tokens = () if item.finish_details is None else item.finish_details.stop_sequence
    text = texts.get(tokens)
    if not text or item.text.endswith(text):
        return item
    record = TokenLogprob(token_id=tokens[0], token_text=text)
    return replace(item, text=item.text + text, token_logprobs=(*item.token_logprobs, record))


def _apply_stop(text: str, stop: str | list[str] | None) -> tuple[str, str, str | None]:
    """Trim at the earliest requested stop string and name the one that matched.

    The matched string is returned so the response can say which stop fired. A
    caller that only compares lengths loses that, and a caller that rewrites
    ``reason`` to ``stop`` while keeping the backend's ``eos_token_id`` reports
    two different causes for one finish.
    """
    stops = _stop_strings(stop)
    if not stops:
        return text, "stop", None
    earliest: int | None = None
    matched: str | None = None
    for item in stops:
        if not item:
            continue
        index = text.find(item)
        if index >= 0 and (earliest is None or index < earliest):
            earliest = index
            matched = item
    if earliest is None:
        return text, "stop", None
    return text[:earliest], "stop", matched


def _finish_reason_for_output(
    detail: GenerationOutput | None,
    fallback: str,
    *,
    server_stop: bool = False,
    tool_calls: bool = False,
) -> str:
    if tool_calls:
        return "tool_calls"
    if server_stop:
        return "stop"
    finish = None if detail is None else detail.finish_details
    if finish is None:
        return str(fallback)
    reason = finish.reason.strip().lower()
    if reason in {
        "length",
        "max_length",
        "max_tokens",
        "token_budget_exhausted",
        "budget_exhausted",
        "thinking_budget_exhausted",
    }:
        return "length"
    if reason in {"tool_call", "tool_calls"}:
        return "tool_calls"
    if reason == "content_filter":
        return "content_filter"
    return str(fallback)


def _strict_tool_failure_finish_reason(
    detail: GenerationOutput | None,
    fallback: str,
    *,
    server_stop: bool = False,
) -> str:
    finish_reason = _finish_reason_for_output(detail, fallback, server_stop=server_stop)
    return "length" if finish_reason == "length" else "stop"


def _finish_details_payload(
    detail: GenerationOutput | None,
    finish_reason: str,
    *,
    reason_override: str | None = None,
    cache_action: str | None = None,
    matched_stop: str | None = None,
) -> dict[str, Any]:
    finish = None if detail is None else detail.finish_details
    if finish is None:
        finish = FinishDetails(reason=finish_reason)
    payload = finish.to_json_dict(reason=reason_override)
    if matched_stop is not None:
        # The server's own text stop is the reported cause, so the backend's
        # original cause must not survive beside it: an eos_token_id or a
        # length_limit here would name a second, contradictory reason.
        for stale in ("eos_token_id", "length_limit", "stop_sequence"):
            payload.pop(stale, None)
        payload["matched_stop"] = str(matched_stop)
    if cache_action is not None:
        payload.setdefault("cache_action", str(cache_action))
    return payload


def _chat_finish_details_payload(
    detail: GenerationOutput | None,
    finish_reason: str,
    text: str,
    *,
    reason_override: str | None = None,
    cache_action: str | None = None,
    parsed: _ParsedChatOutput | None = None,
    token_counter: Any | None = None,
    matched_stop: str | None = None,
) -> dict[str, Any]:
    payload = _finish_details_payload(
        detail,
        finish_reason,
        reason_override=reason_override,
        cache_action=cache_action,
        matched_stop=matched_stop,
    )
    _enrich_chat_tool_finish_details(payload, parsed=parsed, token_counter=token_counter)
    if _is_length_finish(finish_reason, payload):
        payload.setdefault("phase", _classify_chat_length_phase(text))
        payload.setdefault("continuation_eligible", False)
    return payload


def _enrich_chat_tool_finish_details(
    payload: dict[str, Any],
    *,
    parsed: _ParsedChatOutput | None,
    token_counter: Any | None,
) -> None:
    if parsed is None or not parsed.tool_calls or not callable(token_counter):
        return
    split = _split_reasoning(
        parsed.text,
        initially_open=parsed.reasoning_initially_open,
    )
    reasoning_tokens = _safe_count(token_counter, split.reasoning_content)
    answer_tokens = _safe_count(token_counter, split.content)
    tool_call_tokens = sum(
        _safe_count(token_counter, call.raw_text or _tool_call_count_text(call))
        for call in parsed.tool_calls
    )
    payload.setdefault("phase", "tool_call")
    if reasoning_tokens:
        payload.setdefault("reasoning_tokens", reasoning_tokens)
    if answer_tokens:
        payload.setdefault("answer_tokens", answer_tokens)
    if tool_call_tokens:
        payload.setdefault("tool_call_tokens", tool_call_tokens)


def _tool_call_count_text(call: _ParsedToolCall) -> str:
    return f'<tool_call>{{"name":{json.dumps(call.name)},"arguments":{call.arguments}}}</tool_call>'


def _is_length_finish_payload(payload: Mapping[str, Any]) -> bool:
    reason = str(payload.get("reason", "")).strip().lower()
    return reason in {
        "length",
        "max_length",
        "max_tokens",
        "token_budget_exhausted",
        "budget_exhausted",
        "thinking_budget_exhausted",
    }


def _is_length_finish(finish_reason: str, payload: Mapping[str, Any]) -> bool:
    return str(finish_reason).strip().lower() == "length" or _is_length_finish_payload(payload)


def _stop_strings(stop: str | list[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,)
    return tuple(str(item) for item in stop)
