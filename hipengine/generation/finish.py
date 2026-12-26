"""When an answer ends, and what is reported about it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from hipengine.generation.registry import FinishDetails


_THINKING_PHASE_TO_FINISH_PHASE = {
    "think": "reasoning",
    "closing_think": "closing_think",
    "answer": "answer",
    "done": "done",
}
_LENGTH_REASONS = {"length", "max_length", "max_tokens", "token_budget_exhausted", "budget_exhausted"}


def stop_reason(
    tokens: Sequence[int], *, end_ids: Iterable[int | None] = (), stop_token_ids: Iterable[int] = (),
    stop_token_sequences: Iterable[Sequence[int]] = (), min_tokens: int = 0, ignore_eos: bool = False,
) -> tuple[str, tuple[int, ...]] | None:
    """Why the last of ``tokens`` ends an answer, and the tokens at its end that are not text. None if it goes on.

    ``end_ids`` end an answer by themselves: not if ``ignore_eos``, and not before ``min_tokens``. A stop that the
    request names always ends it. If several of its sequences do, the longest one counts.
    """

    if not tokens:
        return None
    last = int(tokens[-1])
    if not ignore_eos and len(tokens) >= min_tokens and last in end_ids:
        return "eos", (last,)
    if last in stop_token_ids:
        return "stop", (last,)
    found: tuple[int, ...] = ()
    for sequence in stop_token_sequences:
        if len(found) < len(sequence) <= len(tokens) and all(
                a == b for a, b in zip(reversed(tokens), reversed(sequence))):  # Usually the first one differs.
            found = tuple(int(token) for token in sequence)
    return ("stop", found) if found else None


def answer_end(
    request: Any, tokens: Sequence[int], end_ids: int | Iterable[int] | None, *, also: Iterable[int | None] = (),
    sampler_mode: str | None = None, phase: str | None = None,
) -> FinishDetails | None:
    """How ``tokens`` end the answer to ``request``, or None if it goes on.

    ``end_ids`` are the model's own end tokens. ``eos_token_id`` of the request replaces them, but not those in ``also``.
    """

    own = request.eos_token_id
    if own is None:
        own = end_ids
    end = (*(own if isinstance(own, Iterable) else (own,)), *also)
    found = stop_reason(tokens, end_ids=end, stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                        min_tokens=int(getattr(request, "min_tokens", 0) or 0), ignore_eos=request.ignore_eos)
    if found is not None:
        reason, hidden = found
        return FinishDetails(reason=reason, eos_token_id=hidden[0] if reason == "eos" else None,
                             stop_sequence=hidden if reason == "stop" else (), sampler_mode=sampler_mode, phase=phase)
    if len(tokens) >= request.max_tokens:
        return FinishDetails(reason="length", length_limit=int(request.max_tokens), sampler_mode=sampler_mode, phase=phase)
    return None


def hidden_tokens(details: FinishDetails, tokens: Sequence[int] = (), request: Any | None = None) -> int:
    """How many tokens at the end of an answer are not text: an end token, or the stop that the request named.

    Details that say "stop" without naming one are looked up in ``tokens`` and ``request``.
    """

    if details.stop_sequence:
        return len(details.stop_sequence)
    if details.reason == "eos":
        return int(details.eos_token_id is not None)
    if details.reason == "stop" and request is not None:
        found = stop_reason(tokens, stop_token_ids=request.stop_token_ids, stop_token_sequences=request.stop_token_sequences)
        return len(found[1]) if found else 0
    return 0


def visible_tokens(tokens: Sequence[int], details: FinishDetails | None, request: Any | None = None) -> Sequence[int]:
    """The tokens that are the text of an answer that ended with ``details``."""

    return tokens if details is None else tokens[:len(tokens) - hidden_tokens(details, tokens, request)]


def held_tokens(tokens: Sequence[int], stop_token_sequences: Iterable[Sequence[int]]) -> int:
    """How many tokens at the end may still become one of the sequences. A stream holds them back until it is known."""

    return max((width for sequence in stop_token_sequences for width in range(1, min(len(sequence), len(tokens) + 1))
                if tuple(tokens[-width:]) == tuple(sequence[:width])), default=0)


def finish_details_with_sampling_state(
    details: FinishDetails,
    state: Any | None,
) -> FinishDetails:
    """Return ``details`` enriched with per-row thinking-budget metadata."""

    budget = None if state is None else getattr(state, "thinking_budget", None)
    if budget is None:
        return details
    forced_tokens = getattr(budget, "forced_tokens", None)
    forced_reason = None if forced_tokens is None else getattr(forced_tokens, "reason", None)
    forced_close = bool(details.forced_close or forced_reason == "thinking_hard_close")
    reasoning_tokens = max(int(details.reasoning_tokens), int(getattr(budget, "reasoning_tokens", 0)))
    answer_tokens = max(int(details.answer_tokens), int(getattr(budget, "answer_tokens", 0)))
    budget_pressure = details.budget_pressure or ("hard_close" if forced_close else getattr(budget, "budget_pressure", None))
    reason = details.reason
    if str(reason).strip().lower() in _LENGTH_REASONS and forced_close and answer_tokens == 0:
        reason = "thinking_budget_exhausted"
    phase = details.phase
    if phase is None and (forced_close or reasoning_tokens or answer_tokens):
        phase = _THINKING_PHASE_TO_FINISH_PHASE.get(str(getattr(budget, "phase", "")))
    return FinishDetails(
        reason=reason,
        eos_token_id=details.eos_token_id,
        stop_sequence=details.stop_sequence,
        length_limit=details.length_limit,
        deadline_exceeded=details.deadline_exceeded,
        cancelled=details.cancelled,
        forced_close=forced_close,
        synthetic_tokens=details.synthetic_tokens,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        tool_call_tokens=details.tool_call_tokens,
        structured_tokens=details.structured_tokens,
        budget_pressure=budget_pressure,
        cache_action=details.cache_action,
        sampler_mode=details.sampler_mode,
        phase=phase,
        continuation_eligible=details.continuation_eligible,
    )


__all__ = ["answer_end", "finish_details_with_sampling_state", "held_tokens", "hidden_tokens", "stop_reason", "visible_tokens"]
