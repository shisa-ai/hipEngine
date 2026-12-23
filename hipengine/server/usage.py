"""Token accounting reported in ``usage`` and response metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from hipengine.generation import GenerationOutput, PreparedPromptInput, PromptInput
from hipengine.server.engine_calls import _safe_count
from hipengine.server.mtp_accounting import (
    _mtp_accepted_rejected_counts,
    _telemetry_generated_token_count,
)
from hipengine.server.prompt_tokens import _prompt_token_total
from hipengine.server.speculation_report import _mtp_response_summary
from hipengine.server.speculation_routing import _MTPDispatch, _SPECULATIVE_MTP_DEFAULT_ROUTE
from hipengine.server.thinking import _ThinkingControl
from hipengine.tokenization.identity import token_ids_sha256


def _reasoning_control_metadata(thinking: _ThinkingControl | None) -> dict[str, Any] | None:
    if thinking is None:
        return None
    payload: dict[str, Any] = {}
    if thinking.enabled is not None:
        payload["enabled"] = bool(thinking.enabled)
    if thinking.requested_effort is not None:
        payload["requested_effort"] = thinking.requested_effort
    if thinking.resolved_level is not None:
        payload["resolved_level"] = thinking.resolved_level
    if thinking.rounded_effort:
        payload["rounded"] = True
    return payload or None


def _merge_hipengine_metadata(*parts: Mapping[str, Any] | None) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    for part in parts:
        if isinstance(part, Mapping):
            merged.update(part)
    return merged or None


def _reasoning_controls_hipengine_block(
    thinking: _ThinkingControl | None,
) -> dict[str, Any] | None:
    metadata = _reasoning_control_metadata(thinking)
    return None if metadata is None else {"reasoning_controls": metadata}


def _set_reasoning_usage(
    usage: dict[str, Any],
    token_counter: Any,
    reasoning_texts: Sequence[str],
    details: Sequence[Any],
) -> None:
    """Report each choice's reasoning tokens once, from the best source it has.

    The engine's count is the tokens it generated while reasoning, closing
    tokens included, and equals ``finish_details.reasoning_tokens``. Only a
    choice without one is estimated by counting its parsed text, which has lost
    its markers and surrounding whitespace.
    """

    total = 0
    for text, detail in zip(reasoning_texts, details, strict=True):
        reported = _finish_reasoning_token_total((detail,))
        if reported:
            total += reported
        elif text and callable(token_counter):
            total += _safe_count(token_counter, text)
    if total <= 0:
        return
    usage["reasoning_tokens"] = total
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}
        usage["completion_tokens_details"] = details
    details["reasoning_tokens"] = total


def _usage(
    engine: Any,
    prompts: Sequence[PromptInput],
    outputs: Sequence[str],
    *,
    details: Sequence[GenerationOutput] | None = None,
    prefer_telemetry_counts: bool = False,
) -> dict[str, int]:
    counter = getattr(engine, "count_tokens", None)
    prompt_tokens = _prompt_token_total(engine, prompts, details=details)
    exact_rows = _exact_generated_token_rows(details, expected_rows=len(outputs))
    telemetry_counts = (
        _telemetry_generated_token_counts(details, expected_rows=len(outputs))
        if prefer_telemetry_counts
        else None
    )
    if exact_rows is not None:
        completion_tokens = sum(len(row) for row in exact_rows)
    elif telemetry_counts is not None:
        completion_tokens = sum(telemetry_counts)
    elif callable(counter):
        completion_tokens = sum(_safe_count(counter, text) for text in outputs)
    else:
        # Compatibility placeholder for legacy generators without token IDs.
        completion_tokens = 0
    reasoning_tokens = _finish_reasoning_token_total(details)
    usage: dict[str, int] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    completion_details: dict[str, int] = {}
    if reasoning_tokens:
        usage["reasoning_tokens"] = reasoning_tokens
        completion_details["reasoning_tokens"] = reasoning_tokens
    mtp_counts = _mtp_accepted_rejected_counts(details)
    if mtp_counts is not None:
        accepted, rejected = mtp_counts
        completion_details["accepted_prediction_tokens"] = accepted
        completion_details["rejected_prediction_tokens"] = rejected
    if completion_details:
        usage["completion_tokens_details"] = completion_details
    cached_tokens = _prefix_cached_token_total(details)
    if cached_tokens is not None:
        # Reuse can only shrink prompt work, never grow it, so the reported
        # count is clamped to the prompt it was served from.
        usage["prompt_tokens_details"] = {"cached_tokens": min(cached_tokens, prompt_tokens)}
    return usage


def _prefix_cache_diagnostics(detail: GenerationOutput) -> Mapping[str, Any] | None:
    """Return one output's per-request prefix-cache block, when the backend published it."""

    telemetry = getattr(detail, "telemetry", None)
    if isinstance(telemetry, Mapping):
        diagnostics = telemetry.get("diagnostics")
    else:
        diagnostics = None if telemetry is None else getattr(telemetry, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    block = diagnostics.get("prefix_cache")
    return block if isinstance(block, Mapping) else None


def _prefix_cached_token_total(
    details: Sequence[GenerationOutput] | None,
) -> int | None:
    """Sum prompt tokens served from the prefix cache across generation outputs.

    Mirrors vLLM's ``usage.prompt_tokens_details.cached_tokens``: the count is a
    subset of ``prompt_tokens``, and a request that reused nothing reports zero.
    Returns ``None`` when no output carried prefix-cache telemetry, which is
    different from a cache that was consulted and missed -- callers must not
    report a zero they did not measure.
    """

    cached = 0
    found = False
    for detail in (details or ()):
        block = _prefix_cache_diagnostics(detail)
        if block is None:
            continue
        found = True
        reused = block.get("reused_tokens")
        if isinstance(reused, int) and not isinstance(reused, bool) and reused > 0:
            cached += reused
    return cached if found else None


def _stream_speculative_mtp_metadata(
    route: str,
    detail: GenerationOutput | None,
    *,
    route_decision: Mapping[str, Any] | None,
    mtp_dispatch: _MTPDispatch | None,
) -> dict[str, Any]:
    if mtp_dispatch is not None and mtp_dispatch.stream_route is not None:
        route = mtp_dispatch.stream_route
        route_decision = mtp_dispatch.stream_decision
    if str(route) == _SPECULATIVE_MTP_DEFAULT_ROUTE and route_decision is None:
        return {}
    generation_shape: dict[str, Any] = {"route": str(route)}
    if route_decision is not None:
        generation_shape["route_decision"] = deepcopy(dict(route_decision))
    return {
        "generation_shape": generation_shape,
        "speculative_mtp": _mtp_response_summary(
            route,
            None if detail is None else (detail,),
            route_decision=route_decision,
            mtp_dispatch=mtp_dispatch,
        ),
    }


def _finish_reasoning_token_total(details: Sequence[GenerationOutput] | None) -> int:
    """Sum reasoning tokens reported by each completed generation's finish details."""

    total = 0
    for detail in (details or ()):
        finish = getattr(detail, "finish_details", None)
        if finish is not None:
            total += int(getattr(finish, "reasoning_tokens", 0) or 0)
    return total


def _exact_prompt_token_accounting(prompts: Sequence[PromptInput]) -> dict[str, Any] | None:
    if not prompts or any(
        isinstance(prompt, (str, PreparedPromptInput)) for prompt in prompts
    ):
        return None
    rows = tuple(tuple(int(token) for token in prompt) for prompt in prompts)
    return {
        "schema_version": 1,
        "input_type": "token_ids",
        "prompt_token_ids_sha256": [token_ids_sha256(row) for row in rows],
        "prompt_tokens": [len(row) for row in rows],
        "total_prompt_tokens": sum(len(row) for row in rows),
    }


def _exact_generated_token_rows(
    details: Sequence[GenerationOutput] | None,
    *,
    expected_rows: int,
) -> tuple[tuple[int, ...], ...] | None:
    if details is None or len(details) != int(expected_rows):
        return None
    rows: list[tuple[int, ...]] = []
    for detail in details:
        if detail.generated_token_ids is None:
            return None
        rows.append(tuple(detail.generated_token_ids))
    return tuple(rows)


def _telemetry_generated_token_counts(
    details: Sequence[GenerationOutput] | None,
    *,
    expected_rows: int,
) -> tuple[int, ...] | None:
    if details is None or len(details) != int(expected_rows):
        return None
    counts: list[int] = []
    for detail in details:
        count = _telemetry_generated_token_count(detail.telemetry)
        if count is None:
            return None
        counts.append(count)
    return tuple(counts)


def _exact_generated_token_accounting(
    engine: Any,
    details: Sequence[GenerationOutput],
    visible_outputs: Sequence[str],
) -> dict[str, Any] | None:
    rows = _exact_generated_token_rows(details, expected_rows=len(visible_outputs))
    if rows is None:
        return None
    payload: dict[str, Any] = {
        "choice_generated_token_ids": [list(row) for row in rows],
        "choice_generated_tokens": [len(row) for row in rows],
        "total_generated_tokens": sum(len(row) for row in rows),
    }
    counter = getattr(engine, "count_tokens", None)
    if callable(counter):
        payload["retokenized_visible_tokens"] = sum(
            _safe_count(counter, text) for text in visible_outputs
        )
    return payload
