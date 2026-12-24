"""Token selection, finish rule and sampler telemetry for Qwen GGUF requests.

Autoregressive decoding and the speculative routes that select from the target's
own logits both call these. A control added here applies to both; one added to a
single route does not exist for the other.
"""

from __future__ import annotations

from dataclasses import replace
import os
from typing import Any

import numpy as np

from hipengine.generation.constraints import token_sequence_state_for_tokens
from hipengine.generation.finish import finish_details_with_sampling_state
from hipengine.generation.registry import FinishDetails, GenerationRequest, TokenLogprob
from hipengine.generation.sampling import (
    RowSamplingState,
    SamplingMode,
    plan_sampler,
    select_token,
    supports_native_gpu_sampling,
)


def gguf_select_token(
    logits: np.ndarray,
    request: GenerationRequest,
    state: RowSamplingState,
    tokenizer: Any | None = None,
):
    """Draw one token from a target logits row and observe it in ``state``."""

    return select_token(
        logits.reshape(-1),
        request,
        state,
        token_text_for_id=(
            None if tokenizer is None
            else lambda token_id: tokenizer.decode([int(token_id)])
        ),
    )


def request_with_tokenizer_eos(
    request: GenerationRequest,
    tokenizer: Any,
) -> GenerationRequest:
    if request.eos_token_id is not None:
        return request
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        return request
    return replace(request, eos_token_id=int(eos_token_id))


def native_gpu_sampler_requested() -> bool:
    value = os.environ.get("HIPENGINE_QWEN35_NATIVE_SAMPLER")
    return value is None or value.strip().lower() not in {"", "0", "false", "no", "off"}


def gguf_sampler_plan(
    request: GenerationRequest,
    *,
    native_gpu_available: bool = False,
):
    native_requested = native_gpu_sampler_requested()
    return plan_sampler(
        request,
        native_gpu_available=bool(native_gpu_available and native_requested),
        native_gpu_requested=native_requested,
    )


def gguf_native_sampler_plan_enabled(
    request: GenerationRequest,
    plan: Any,
) -> bool:
    return bool(
        plan.native_gpu_available
        and plan.mode is SamplingMode.GPU_SAMPLE
        and supports_native_gpu_sampling(request)
    )


def gguf_token_text(tokenizer: Any, sample: Any) -> str:
    token_text = getattr(sample, "token_text", None)
    if token_text is not None:
        return str(token_text)
    return tokenizer.decode([int(sample.token_id)])


def gguf_token_logprob(tokenizer: Any, sample: Any) -> TokenLogprob:
    return TokenLogprob(
        token_id=sample.token_id,
        token_text=gguf_token_text(tokenizer, sample),
        logprob=sample.logprob,
        top_logprobs=tuple(
            (token_id, tokenizer.decode([int(token_id)]), logprob)
            for token_id, logprob in sample.top_logprobs
        ),
    )


def gguf_queue_json_object_close_if_needed(
    state: RowSamplingState,
    tokenizer: Any,
    token_text: str,
    *,
    remaining_tokens: int,
) -> None:
    state.observe_text_for_json_object_close(
        token_text,
        remaining_tokens=remaining_tokens,
        encode_text=lambda text: tuple(int(token) for token in tokenizer.encode(str(text))),
    )


def gguf_finished(
    generated_ids: list[int] | tuple[int, ...],
    tokenizer: Any,
    request: GenerationRequest,
) -> bool:
    if not generated_ids:
        return False
    token_id = int(generated_ids[-1])
    eos_token_id = (
        getattr(tokenizer, "eos_token_id", None)
        if request.eos_token_id is None
        else request.eos_token_id
    )
    if (
        not request.ignore_eos
        and eos_token_id is not None
        and token_id == int(eos_token_id)
    ):
        return True
    if token_id in {int(stop_id) for stop_id in request.stop_token_ids}:
        return True
    for sequence in request.stop_token_sequences:
        if len(sequence) <= 0 or len(sequence) > len(generated_ids):
            continue
        if tuple(int(token) for token in generated_ids[-len(sequence) :]) == sequence:
            return True
    return False


def gguf_finish_details(
    generated_ids: list[int] | tuple[int, ...],
    tokenizer: Any,
    request: GenerationRequest,
    state: RowSamplingState | None = None,
    *,
    sampler_plan: Any | None = None,
) -> FinishDetails:
    details: FinishDetails
    sampler_mode = (
        _sampler_mode_value(request)
        if sampler_plan is None
        else str(sampler_plan.mode.value)
    )
    if generated_ids:
        token_id = int(generated_ids[-1])
        eos_token_id = (
            getattr(tokenizer, "eos_token_id", None)
            if request.eos_token_id is None
            else request.eos_token_id
        )
        if (
            not request.ignore_eos
            and eos_token_id is not None
            and token_id == int(eos_token_id)
        ):
            details = FinishDetails(reason="eos", eos_token_id=token_id, sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
        if token_id in {int(stop_id) for stop_id in request.stop_token_ids}:
            details = FinishDetails(reason="stop", stop_sequence=(token_id,), sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
        sequence = _gguf_stop_sequence_match(generated_ids, request.stop_token_sequences)
        if sequence:
            details = FinishDetails(reason="stop", stop_sequence=sequence, sampler_mode=sampler_mode)
            return finish_details_with_sampling_state(details, state)
    if len(generated_ids) >= max(0, int(request.max_tokens)):
        details = FinishDetails(reason="length", length_limit=request.max_tokens, sampler_mode=sampler_mode)
        return finish_details_with_sampling_state(details, state)
    details = FinishDetails(reason="stop", sampler_mode=sampler_mode)
    return finish_details_with_sampling_state(details, state)


def _gguf_stop_sequence_match(
    generated_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> tuple[int, ...]:
    return token_sequence_state_for_tokens(generated_ids, stop_token_sequences).matched_sequence


def _sampler_mode_value(request: GenerationRequest) -> str:
    return gguf_sampler_plan(request).mode.value


def gguf_stop_suffix_state(
    generated_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> dict[str, Any] | None:
    if not stop_token_sequences:
        return None
    payload = token_sequence_state_for_tokens(generated_ids, stop_token_sequences).to_json_dict()
    return payload or None


def _gguf_forced_token_metadata(sample: Any | None) -> tuple[int | None, str | None, int | None]:
    if sample is None or not bool(getattr(sample, "forced", False)):
        return None, None, None
    return (
        int(getattr(sample, "token_id")),
        None if getattr(sample, "forced_reason", None) is None else str(getattr(sample, "forced_reason")),
        max(0, int(getattr(sample, "forced_tokens_remaining", 0))),
    )


def _gguf_decode_state_from_sampling_state(state: RowSamplingState | None) -> dict[str, Any]:
    if state is None:
        return {}
    payload: dict[str, Any] = {}
    if state.forced_tokens:
        payload["forced_tokens_pending"] = state.forced_tokens
    if state.post_thinking_forced_tokens_pending.pending_tokens:
        payload["post_thinking_forced_tokens_pending"] = state.post_thinking_forced_tokens_pending.pending_tokens
    if state.post_thinking_forced_token_reason is not None:
        payload["post_thinking_forced_token_reason"] = state.post_thinking_forced_token_reason
    if state.force_sequence_completion_token_sequences:
        payload["force_sequence_completion_token_sequences"] = state.force_sequence_completion_token_sequences
    if state.force_sequence_completion_reason is not None:
        payload["force_sequence_completion_reason"] = state.force_sequence_completion_reason
    budget = state.thinking_budget
    if budget is None:
        return payload
    payload["phase"] = str(budget.phase)
    payload["reasoning_tokens"] = int(budget.reasoning_tokens)
    payload["answer_tokens"] = int(budget.answer_tokens)
    forced_reason = getattr(budget.forced_tokens, "reason", None)
    pressure = "hard_close" if forced_reason == "thinking_hard_close" else budget.budget_pressure
    if pressure is not None:
        payload["budget_pressure"] = str(pressure)
    return payload


def gguf_selection_telemetry(
    generated_ids: list[int] | tuple[int, ...],
    request: GenerationRequest,
    *,
    plan: Any,
    state: RowSamplingState | None,
    sample: Any | None,
) -> dict[str, Any]:
    """Report how a row's tokens were selected, as decode-state fields.

    ``sample`` is the last selection, which carries any forced token. A row
    without a thinking budget has no ``phase`` here; the caller owns that default.
    """

    forced_id, forced_reason, forced_left = _gguf_forced_token_metadata(sample)
    return {
        "sampler_mode": plan.mode.value,
        "active_processors": plan.active_processors,
        "sampler_fast_path_blockers": plan.fast_path_blockers,
        "sampler_fallback_reason": plan.fallback_reason,
        "stop_suffix_state": gguf_stop_suffix_state(generated_ids, request.stop_token_sequences),
        "forced_token_id": forced_id,
        "forced_token_reason": forced_reason,
        "forced_tokens_remaining": forced_left,
        **_gguf_decode_state_from_sampling_state(state),
    }
