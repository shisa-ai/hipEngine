"""Torch-free sampling utilities for generation paths.

The helpers in this module operate on CPU/NumPy logits for the functional host
sampler path and define the request planning contract shared with future native
GPU samplers.  They intentionally avoid torch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any

import numpy as np

from hipengine.generation.constraints import (
    ForcedTokenQueue,
    JsonObjectConstraintState,
    ThinkingBudgetState,
    TokenSequenceDFAState,
    ToolCallConstraintSpec,
    ToolCallConstraintState,
    normalize_token_sequences,
)

_LOGIT_BIAS_EMPTY: tuple[tuple[int, float], ...] = ()
_UINT64_MASK = (1 << 64) - 1
_SEED_MASK = (1 << 63) - 1
_MAX_NATIVE_GPU_TOP_K = 64
NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES: tuple[str, ...] = (
    "true_batched_c_gt_1",
    "gguf",
    "top_logprobs_exceed_native_limit",
    "top_logprobs_exceed_top_k",
    "forced_tokens_pending",
    "post_thinking_forced_tokens_pending",
    "force_sequence_completion_token_sequences",
    "json_object_close_forcing",
    "tool_call_constraint",
    "thinking_budget",
)
SPECULATIVE_MTP_INCOMPATIBLE_FIELDS: tuple[str, ...] = (
    "temperature",
    "logit_bias",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "suppress_token_ids",
    "min_tokens",
    "eos_token_id",
    "ignore_eos",
    "stop_token_ids",
    "stop_token_sequences",
    "forced_tokens_pending",
    "post_thinking_forced_tokens_pending",
    "force_sequence_completion_token_sequences",
    "json_object_close_forcing",
    "tool_call_constraint",
    "thinking_budget",
    "logprobs",
    "top_logprobs",
)
SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS: dict[str, str] = {
    "temperature": "temperature > 0",
    "logit_bias": "non-empty logit_bias",
    "repetition_penalty": "repetition_penalty != 1.0",
    "presence_penalty": "presence_penalty != 0.0",
    "frequency_penalty": "frequency_penalty != 0.0",
    "suppress_token_ids": "one or more suppressed token ids",
    "min_tokens": "min_tokens > 0",
    "eos_token_id": "eos_token_id set",
    "ignore_eos": "ignore_eos=true",
    "stop_token_ids": "one or more token stop ids",
    "stop_token_sequences": "one or more multi-token stop sequences",
    "forced_tokens_pending": "one or more forced tokens pending",
    "post_thinking_forced_tokens_pending": "one or more post-thinking forced tokens pending",
    "force_sequence_completion_token_sequences": "one or more token sequence completion repairs",
    "json_object_close_forcing": "JSON object close forcing active",
    "tool_call_constraint": "tokenizer-aware tool-call grammar active",
    "thinking_budget": "thinking budget soft-close, EOS suppression, or hard-close control",
    "logprobs": "logprobs requested",
    "top_logprobs": "top_logprobs > 0",
}


class SamplingMode(str, Enum):
    """Token-selection execution modes."""

    GREEDY_FAST = "greedy_fast"
    PROCESSED_ARGMAX = "processed_argmax"
    HOST_LOGITS_SAMPLE = "host_logits_sample"
    GPU_SAMPLE = "gpu_sample"


@dataclass(frozen=True, slots=True)
class SamplerPlan:
    """Pure request-level sampler decision."""

    mode: SamplingMode
    active_processors: tuple[str, ...] = ()
    native_gpu_available: bool = False
    fast_path_blockers: tuple[str, ...] = ()
    fallback_reason: str | None = None

    @property
    def uses_host_logits(self) -> bool:
        return self.mode in {SamplingMode.PROCESSED_ARGMAX, SamplingMode.HOST_LOGITS_SAMPLE}


# The GPU sampler hashes the same words: kernels/hip_gfx1100/sampling/sampler.hip.
U64_MASK = (1 << 64) - 1
DRAW_ROW_FACTOR = 0xBF58476D1CE4E5B9
DRAW_STEP_FACTOR = 0x9E3779B97F4A7C15


def position_draw(seed: int, step: int) -> float:
    """The uniform number in [0, 1) that picks a request's token at ``step``.

    It depends on nothing else, so every route a request may take draws the same
    number for the same token, and a draft that is thrown away costs none.
    """

    value = (int(seed) & U64_MASK) ^ DRAW_ROW_FACTOR ^ (((int(step) + 1) * DRAW_STEP_FACTOR) & U64_MASK)
    value = (value + 0x9E3779B97F4A7C15) & U64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & U64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & U64_MASK
    value ^= value >> 31
    # The kernel rounds to FP32, which can reach 1.0. It then picks the last token.
    return min(float(np.float32((value >> 11) * 2.0**-53)), 1.0 - 2.0**-24)


@dataclass(slots=True)
class RowSamplingState:
    """Mutable per-row sampling state used by host sampling."""

    prompt_tokens: Sequence[int] = ()
    seed: int = 0
    request_id: int = 0
    row_index: int = 0
    generated_tokens: Sequence[int] = ()
    step_index: int = 0
    stop_token_sequences: Sequence[Sequence[int]] = ()
    forced_tokens_pending: Sequence[int] | ForcedTokenQueue = ()
    forced_token_reason: str | None = None
    post_thinking_forced_tokens_pending: Sequence[int] | ForcedTokenQueue = ()
    post_thinking_forced_token_reason: str | None = None
    force_sequence_completion_token_sequences: Sequence[Sequence[int]] = ()
    force_sequence_completion_reason: str | None = None
    json_object_close_forcing: bool = False
    tool_call_constraint: ToolCallConstraintSpec | None = None
    thinking_budget: ThinkingBudgetState | None = None
    _stop_sequence_state: TokenSequenceDFAState = field(init=False, repr=False)
    _force_sequence_state: TokenSequenceDFAState = field(init=False, repr=False)
    _json_object_constraint: JsonObjectConstraintState | None = field(init=False, repr=False)
    _tool_call_constraint: ToolCallConstraintState | None = field(init=False, repr=False)
    _skip_next_selected_token_text: bool = field(default=False, init=False, repr=False)
    _history_counts_cache: Counter | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.prompt_tokens = tuple(int(token) for token in self.prompt_tokens)
        self.generated_tokens = [int(token) for token in self.generated_tokens]
        self.seed = int(self.seed) & _SEED_MASK
        self.request_id = int(self.request_id)
        self.row_index = int(self.row_index)
        self.step_index = int(self.step_index)
        try:
            self.stop_token_sequences = normalize_token_sequences(self.stop_token_sequences)
        except ValueError as exc:
            raise ValueError("stop_token_sequences must contain non-negative token ids") from exc
        try:
            self.force_sequence_completion_token_sequences = normalize_token_sequences(
                self.force_sequence_completion_token_sequences
            )
        except ValueError as exc:
            raise ValueError(
                "force_sequence_completion_token_sequences must contain non-negative token ids"
            ) from exc
        self.force_sequence_completion_reason = (
            None if self.force_sequence_completion_reason is None else str(self.force_sequence_completion_reason)
        )
        self.json_object_close_forcing = bool(self.json_object_close_forcing)
        if self.tool_call_constraint is not None and not isinstance(
            self.tool_call_constraint,
            ToolCallConstraintSpec,
        ):
            if isinstance(self.tool_call_constraint, Mapping):
                self.tool_call_constraint = ToolCallConstraintSpec(**self.tool_call_constraint)
            else:
                raise TypeError("tool_call_constraint must be ToolCallConstraintSpec or a mapping")
        if isinstance(self.forced_tokens_pending, ForcedTokenQueue):
            forced = self.forced_tokens_pending
        else:
            forced = ForcedTokenQueue(
                self.forced_tokens_pending,
                reason=self.forced_token_reason,
            )
        if isinstance(self.post_thinking_forced_tokens_pending, ForcedTokenQueue):
            post_thinking_forced = self.post_thinking_forced_tokens_pending
        else:
            post_thinking_forced = ForcedTokenQueue(
                self.post_thinking_forced_tokens_pending,
                reason=self.post_thinking_forced_token_reason,
            )
        if self.thinking_budget is not None:
            budget_forced = self.thinking_budget.forced_tokens
            if forced is not budget_forced and forced.pending_tokens:
                budget_forced.extend(forced.pending_tokens, reason=forced.reason)
            forced = budget_forced
        self.forced_tokens_pending = forced
        self.forced_token_reason = forced.reason
        self.post_thinking_forced_tokens_pending = post_thinking_forced
        self.post_thinking_forced_token_reason = post_thinking_forced.reason
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")
        self._force_sequence_state = TokenSequenceDFAState.from_sequences(self.force_sequence_completion_token_sequences)
        self._stop_sequence_state = TokenSequenceDFAState.from_sequences(self.stop_token_sequences)
        if self.generated_tokens:
            self._stop_sequence_state = self._stop_sequence_state.observe_many(self.generated_tokens)
            self._force_sequence_state = self._force_sequence_state.observe_many(self.generated_tokens)
            if self._force_sequence_state.matched:
                self._force_sequence_state = TokenSequenceDFAState.from_sequences(
                    self.force_sequence_completion_token_sequences
                )
        self._json_object_constraint = JsonObjectConstraintState() if self.json_object_close_forcing else None
        self._tool_call_constraint = (
            ToolCallConstraintState(self.tool_call_constraint)
            if self.tool_call_constraint is not None
            else None
        )

    @property
    def history_tokens(self) -> tuple[int, ...]:
        return (*self.prompt_tokens, *tuple(self.generated_tokens))

    def history_counts(self) -> Counter[int]:
        # Incremental cache: the prompt is fixed and generated tokens only grow
        # via observe(), so rebuilding Counter(prompt + generated) every token
        # (O(history), ~21 ms at 131K) is avoided. Built once on first use, then
        # maintained by observe(). Callers must treat the result as read-only.
        counts = self._history_counts_cache
        if counts is None:
            counts = Counter(int(token) for token in self.prompt_tokens)
            counts.update(int(token) for token in self.generated_tokens)
            self._history_counts_cache = counts
        return counts

    def random_unit(self) -> float:
        """The draw for the token this request picks next. Reading it changes nothing."""

        return position_draw(self.seed, self.step_index)

    def observe(self, token_id: int) -> None:
        token = int(token_id)
        self.generated_tokens.append(token)
        if self._history_counts_cache is not None:
            self._history_counts_cache[token] += 1
        self.step_index += 1
        self._skip_next_selected_token_text = False
        if self.thinking_budget is not None:
            previous_phase = self.thinking_budget.phase
            self.thinking_budget.observe(token)
            self._skip_next_selected_token_text = (
                previous_phase != "answer" and self.thinking_budget.phase == "answer"
            )
        self._stop_sequence_state = self._stop_sequence_state.observe(token)
        self._queue_force_sequence_completion_if_partial(token)

    @property
    def forced_tokens(self) -> tuple[int, ...]:
        return self.forced_tokens_pending.pending_tokens

    @property
    def has_forced_tokens(self) -> bool:
        return bool(self.forced_tokens_pending)

    @property
    def stop_suffix_state(self) -> dict[str, Any] | None:
        payload = self._stop_sequence_state.to_json_dict()
        return payload or None

    @property
    def tool_call_constraint_state(self) -> ToolCallConstraintState | None:
        return self._tool_call_constraint

    @property
    def has_token_text_constraint(self) -> bool:
        return self._json_object_constraint is not None or self._tool_call_constraint is not None

    @property
    def token_text_constraint_invalid(self) -> bool:
        """Whether a text-keyed constraint can no longer accept any text.

        A speculative cycle advances a row by the *draft's* token, and a draft may
        violate a constraint that the autoregressive route would never have let it
        emit. Such a row is unreachable rather than broken: the row before it is
        masked against the same DFA and excludes that token, so the accept walk
        corrects there and never publishes a later row. It has no admissible
        support, which is what a caller building that row's law needs to know.
        """

        json_constraint = self._json_object_constraint
        if json_constraint is not None and json_constraint.invalid:
            return True
        tool_constraint = self._tool_call_constraint
        return tool_constraint is not None and tool_constraint.invalid

    def token_text_constraints_allow_eos(self) -> bool:
        if self.thinking_budget is not None and self.thinking_budget.phase != "answer":
            return False
        if self._json_object_constraint is not None and not self._json_object_constraint.syntax_complete:
            return False
        if self._tool_call_constraint is not None and not self._tool_call_constraint.allows_eos:
            return False
        return True

    def accepts_token_text(self, text: str) -> bool:
        if self.thinking_budget is not None and self.thinking_budget.phase != "answer":
            return True
        if self._json_object_constraint is not None and not self._json_object_constraint.accepts_text(text):
            return False
        return self._tool_call_constraint is None or self._tool_call_constraint.accepts_text(text)

    def queue_forced_tokens(self, token_ids: Iterable[int], *, reason: str | None = None) -> None:
        self.forced_tokens_pending.extend(token_ids, reason=reason)
        if reason is not None:
            self.forced_token_reason = str(reason)

    def peek_forced_token(self) -> int | None:
        return self.forced_tokens_pending.peek()

    def pop_forced_token(self) -> int | None:
        token_id = self.forced_tokens_pending.pop()
        if not self.forced_tokens_pending:
            self.forced_token_reason = None
        return token_id

    def prepare_for_selection(self) -> None:
        if self.thinking_budget is None:
            return
        self.thinking_budget.ensure_hard_close()
        self.forced_tokens_pending = self.thinking_budget.forced_tokens
        self._queue_post_thinking_forced_tokens_if_ready()
        self.forced_token_reason = self.forced_tokens_pending.reason

    def _queue_post_thinking_forced_tokens_if_ready(self) -> None:
        if self.thinking_budget is None or self.thinking_budget.phase != "answer":
            return
        pending = self.post_thinking_forced_tokens_pending
        if not pending or self.forced_tokens_pending:
            return
        self.forced_tokens_pending.extend(pending.pending_tokens, reason=pending.reason)
        self.post_thinking_forced_tokens_pending = ForcedTokenQueue()
        self.post_thinking_forced_token_reason = None

    def _queue_force_sequence_completion_if_partial(self, token_id: int) -> None:
        if not self.force_sequence_completion_token_sequences:
            return
        if self._tool_call_constraint is not None and self._tool_call_constraint.branch != "tool":
            return
        self._force_sequence_state = self._force_sequence_state.observe(int(token_id))
        if self._force_sequence_state.matched:
            self._force_sequence_state = TokenSequenceDFAState.from_sequences(
                self.force_sequence_completion_token_sequences
            )
            return
        suffix = self._force_sequence_state.suffix
        if not suffix or self.forced_tokens_pending:
            return
        for sequence in self.force_sequence_completion_token_sequences:
            if sequence[: len(suffix)] != suffix:
                continue
            remaining = sequence[len(suffix) :]
            if remaining:
                self.queue_forced_tokens(
                    remaining,
                    reason=self.force_sequence_completion_reason or "sequence_completion",
                )
            return

    def observe_selected_token_text(
        self,
        text: str,
        *,
        remaining_tokens: int,
        encode_text: Callable[[str], Iterable[int]],
        drafted: bool = False,
    ) -> None:
        """Advance tokenizer-aware constraints and queue a safe budget close.

        ``drafted=True`` marks a speculative cycle's walk, which advances a row's
        state by the token the *draft* proposed for the row before it. A draft
        that violates a constraint is expected there rather than a defect: the
        masked law of that row excludes it, so the accept walk corrects at the
        row and never publishes a later row. The constraint is marked invalid
        instead of raising, which masks the unreachable rows. The commit path
        keeps the strict check, because a *published* token that violates the
        constraint is a defect.
        """

        if self._skip_next_selected_token_text:
            self._skip_next_selected_token_text = False
            return
        if self.thinking_budget is not None and self.thinking_budget.phase != "answer":
            return
        token_text = str(text)
        if self._json_object_constraint is not None:
            if not drafted and not self._json_object_constraint.accepts_text(token_text):
                raise ValueError("selected token violates json_object constraint")
            self._json_object_constraint.observe_text(token_text)
        if self._tool_call_constraint is not None:
            if not drafted and not self._tool_call_constraint.accepts_text(token_text):
                raise ValueError("selected token violates tool_call_constraint")
            self._tool_call_constraint.observe_text(token_text)
        if self.forced_tokens_pending:
            return
        constraint_and_reason = (
            (self._tool_call_constraint, "tool_call_close_forcing")
            if self._tool_call_constraint is not None
            else (self._json_object_constraint, "json_object_close_forcing")
        )
        constraint, reason = constraint_and_reason
        suffix = "" if constraint is None else constraint.forced_close_suffix
        if not suffix:
            return
        try:
            token_ids = tuple(int(token) for token in encode_text(suffix))
        except Exception:
            return
        remaining = int(remaining_tokens)
        if token_ids and remaining == len(token_ids):
            self.queue_forced_tokens(token_ids, reason=reason)

    def observe_text_for_json_object_close(
        self,
        text: str,
        *,
        remaining_tokens: int,
        encode_text: Callable[[str], Iterable[int]],
    ) -> None:
        """Backward-compatible alias for all tokenizer-aware output constraints."""

        self.observe_selected_token_text(
            text,
            remaining_tokens=remaining_tokens,
            encode_text=encode_text,
        )

    def clone(self) -> "RowSamplingState":
        """Clone mutable row state without sharing queues or constraint state."""

        budget = clone_thinking_budget_state(self.thinking_budget)
        cloned = RowSamplingState(
            prompt_tokens=self.prompt_tokens,
            seed=self.seed,
            request_id=self.request_id,
            row_index=self.row_index,
            generated_tokens=tuple(self.generated_tokens),
            step_index=self.step_index,
            stop_token_sequences=self.stop_token_sequences,
            forced_tokens_pending=() if budget is not None else self.forced_tokens,
            forced_token_reason=None if budget is not None else self.forced_token_reason,
            post_thinking_forced_tokens_pending=self.post_thinking_forced_tokens_pending.pending_tokens,
            post_thinking_forced_token_reason=self.post_thinking_forced_token_reason,
            force_sequence_completion_token_sequences=self.force_sequence_completion_token_sequences,
            force_sequence_completion_reason=self.force_sequence_completion_reason,
            json_object_close_forcing=self.json_object_close_forcing,
            tool_call_constraint=self.tool_call_constraint,
            thinking_budget=budget,
        )
        cloned._stop_sequence_state = self._stop_sequence_state
        cloned._force_sequence_state = self._force_sequence_state
        if self._json_object_constraint is not None:
            source = self._json_object_constraint
            cloned._json_object_constraint = JsonObjectConstraintState(
                started=source.started,
                complete=source.complete,
                invalid=source.invalid,
                error_reason=source.error_reason,
                stack=tuple(source.stack),
                in_string=source.in_string,
                escaping=source.escaping,
                observed_text=source.observed_text,
            )
        if self._tool_call_constraint is not None:
            cloned._tool_call_constraint = self._tool_call_constraint.clone()
        cloned._skip_next_selected_token_text = self._skip_next_selected_token_text
        return cloned


@dataclass(frozen=True, slots=True)
class SampleResult:
    """Result of selecting one token from one logits row."""

    token_id: int
    logit: float
    logprob: float | None
    mode: SamplingMode
    candidate_count: int
    top_logprobs: tuple[tuple[int, float], ...] = ()
    forced: bool = False
    forced_reason: str | None = None
    forced_tokens_remaining: int = 0
    active_processors: tuple[str, ...] = ()
    fast_path_blockers: tuple[str, ...] = ()


LogitBiasInput = Mapping[int | str, float] | Iterable[tuple[int | str, float]] | None
StopTokenSequencesInput = Iterable[Iterable[int]] | None


def normalize_logit_bias_pairs(logit_bias: LogitBiasInput = None) -> tuple[tuple[int, float], ...]:
    """Return a sorted token-id keyed logit-bias tuple.

    JSON object keys arrive from OpenAI-style requests as strings, while the
    library API may pass integer keys.  Token-string aliases are deliberately not
    accepted here; tokenizer-level lowering can add that later.
    """

    if logit_bias is None:
        return _LOGIT_BIAS_EMPTY
    if isinstance(logit_bias, Mapping):
        iterable = logit_bias.items()
    else:
        iterable = logit_bias
    values: dict[int, float] = {}
    for raw_token, raw_bias in iterable:
        if isinstance(raw_token, bool):
            raise ValueError("logit_bias token ids must be integers, not booleans")
        try:
            token_id = int(raw_token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"logit_bias token id {raw_token!r} is not an integer") from exc
        if token_id < 0:
            raise ValueError("logit_bias token ids must be non-negative")
        bias = float(raw_bias)
        if not math.isfinite(bias):
            raise ValueError("logit_bias values must be finite")
        values[token_id] = bias
    return tuple(sorted(values.items()))


def normalize_stop_token_sequences(
    stop_token_sequences: StopTokenSequencesInput = None,
) -> tuple[tuple[int, ...], ...]:
    """Normalize non-empty token-id stop sequences."""

    if stop_token_sequences is None:
        return ()
    normalized: list[tuple[int, ...]] = []
    for raw_sequence in stop_token_sequences:
        sequence = tuple(int(token) for token in raw_sequence)
        if not sequence:
            continue
        if any(token < 0 for token in sequence):
            raise ValueError("stop_token_sequences must contain non-negative token ids")
        if sequence not in normalized:
            normalized.append(sequence)
    return tuple(normalized)


def validate_sampling_params(params: Any) -> None:
    """Validate the canonical sampler fields on ``params``.

    The function accepts either public ``SamplingParams`` or normalized
    ``GenerationRequest`` instances to avoid a dependency cycle.
    """

    temperature = float(getattr(params, "temperature", 0.0))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be finite and non-negative")
    top_p = float(getattr(params, "top_p", 1.0))
    if not math.isfinite(top_p) or top_p < 0.0 or top_p > 1.0:
        raise ValueError("top_p must be finite and between 0 and 1")
    top_k = int(getattr(params, "top_k", 0))
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    min_p = float(getattr(params, "min_p", 0.0))
    if not math.isfinite(min_p) or min_p < 0.0 or min_p > 1.0:
        raise ValueError("min_p must be finite and between 0 and 1")
    repetition_penalty = float(getattr(params, "repetition_penalty", 1.0))
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be finite and positive")
    for name in ("presence_penalty", "frequency_penalty"):
        value = float(getattr(params, name, 0.0))
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for token_id in _suppress_token_ids(params):
        if int(token_id) < 0:
            raise ValueError("suppress_token_ids must be non-negative")
    for token_id in _forced_tokens_pending(params):
        if int(token_id) < 0:
            raise ValueError("forced_tokens_pending must be non-negative")
    post_thinking_forced_tokens = _post_thinking_forced_tokens_pending(params)
    for token_id in post_thinking_forced_tokens:
        if int(token_id) < 0:
            raise ValueError("post_thinking_forced_tokens_pending must be non-negative")
    min_tokens = int(getattr(params, "min_tokens", 0))
    if min_tokens < 0:
        raise ValueError("min_tokens must be non-negative")
    eos_token_id = getattr(params, "eos_token_id", None)
    if eos_token_id is not None and int(eos_token_id) < 0:
        raise ValueError("eos_token_id must be non-negative")
    if min_tokens > 0 and eos_token_id is None:
        raise ValueError("min_tokens requires eos_token_id")
    seed = getattr(params, "seed", None)
    if seed is not None and int(seed) < 0:
        raise ValueError("seed must be non-negative")
    for seed_value in getattr(params, "row_seeds", ()):
        if int(seed_value) < 0:
            raise ValueError("row_seeds must be non-negative")
    deadline_at = getattr(params, "deadline_at", None)
    if deadline_at is not None and not math.isfinite(float(deadline_at)):
        raise ValueError("deadline_at must be finite when set")
    top_logprobs = int(getattr(params, "top_logprobs", 0))
    if top_logprobs < 0:
        raise ValueError("top_logprobs must be non-negative")
    for token_id in _stop_token_ids(params):
        if int(token_id) < 0:
            raise ValueError("stop_token_ids must be non-negative")
    normalize_stop_token_sequences(getattr(params, "stop_token_sequences", None))
    force_sequence_completion_token_sequences = _force_sequence_completion_token_sequences(params)
    if any(token < 0 for sequence in force_sequence_completion_token_sequences for token in sequence):
        raise ValueError("force_sequence_completion_token_sequences must contain non-negative token ids")
    normalize_logit_bias_pairs(getattr(params, "logit_bias", None))
    tool_constraint = getattr(params, "tool_call_constraint", None)
    if tool_constraint is not None and not isinstance(tool_constraint, ToolCallConstraintSpec):
        if isinstance(tool_constraint, Mapping):
            ToolCallConstraintSpec(**tool_constraint)
        else:
            raise TypeError("tool_call_constraint must be ToolCallConstraintSpec or a mapping")
    close_token_ids = _thinking_close_token_ids(params)
    if any(token_id < 0 for token_id in close_token_ids):
        raise ValueError("thinking_close_token_ids must be non-negative")
    hard_token_cap = getattr(params, "thinking_hard_token_cap", None)
    if hard_token_cap is not None and int(hard_token_cap) < 0:
        raise ValueError("thinking_hard_token_cap must be non-negative")
    if hard_token_cap is not None and not close_token_ids:
        raise ValueError("thinking_hard_token_cap requires thinking_close_token_ids")
    if post_thinking_forced_tokens and (hard_token_cap is None or not close_token_ids):
        raise ValueError("post_thinking_forced_tokens_pending requires a thinking budget")
    soft_close_window = int(getattr(params, "thinking_soft_close_window", 0))
    if soft_close_window < 0:
        raise ValueError("thinking_soft_close_window must be non-negative")


def active_processor_names(params: Any) -> tuple[str, ...]:
    """Return active logit processors for planning/observability."""

    names: list[str] = []
    if normalize_logit_bias_pairs(getattr(params, "logit_bias", None)):
        names.append("logit_bias")
    if float(getattr(params, "repetition_penalty", 1.0)) != 1.0:
        names.append("repetition_penalty")
    if float(getattr(params, "presence_penalty", 0.0)) != 0.0:
        names.append("presence_penalty")
    if float(getattr(params, "frequency_penalty", 0.0)) != 0.0:
        names.append("frequency_penalty")
    if _suppress_token_ids(params):
        names.append("suppress_token_ids")
    if int(getattr(params, "min_tokens", 0)) > 0:
        names.append("min_tokens")
    if _stop_token_ids(params):
        names.append("stop_token_ids")
    if normalize_stop_token_sequences(getattr(params, "stop_token_sequences", None)):
        names.append("stop_token_sequences")
    if thinking_budget_active(params):
        names.append("thinking_budget")
    if _forced_tokens_pending(params):
        names.append("forced_tokens_pending")
    if _post_thinking_forced_tokens_pending(params):
        names.append("post_thinking_forced_tokens_pending")
    if _force_sequence_completion_token_sequences(params):
        names.append("force_sequence_completion_token_sequences")
    if bool(getattr(params, "json_object_close_forcing", False)):
        names.append("json_object_close_forcing")
    if getattr(params, "tool_call_constraint", None) is not None:
        names.append("tool_call_constraint")
    return tuple(names)


def sampler_fast_path_blockers(params: Any) -> tuple[str, ...]:
    """Return request fields that make the graph argmax fast path inexact."""

    validate_sampling_params(params)
    blockers: list[str] = []
    if float(getattr(params, "temperature", 0.0)) > 0.0:
        blockers.append("temperature")
    blockers.extend(active_processor_names(params))
    if bool(getattr(params, "logprobs", False)):
        blockers.append("logprobs")
    if int(getattr(params, "top_logprobs", 0)) > 0:
        blockers.append("top_logprobs")
    return tuple(dict.fromkeys(blockers))


def _stop_token_ids(params: Any) -> tuple[int, ...]:
    raw_ids = getattr(params, "stop_token_ids", None)
    if raw_ids is None:
        raw_ids = getattr(params, "stop_tokens", ())
    return tuple(int(token) for token in raw_ids)


def _suppress_token_ids(params: Any) -> tuple[int, ...]:
    raw_ids = getattr(params, "suppress_token_ids", None)
    if raw_ids is None:
        raw_ids = getattr(params, "suppress_tokens", ())
    return tuple(int(token) for token in raw_ids)


def _forced_tokens_pending(params: Any) -> tuple[int, ...]:
    queue = getattr(params, "forced_tokens_pending", ())
    if isinstance(queue, ForcedTokenQueue):
        return queue.pending_tokens
    if queue is None:
        return ()
    return tuple(int(token) for token in queue)


def _post_thinking_forced_tokens_pending(params: Any) -> tuple[int, ...]:
    queue = getattr(params, "post_thinking_forced_tokens_pending", ())
    if isinstance(queue, ForcedTokenQueue):
        return queue.pending_tokens
    if queue is None:
        return ()
    return tuple(int(token) for token in queue)


def _force_sequence_completion_token_sequences(params: Any) -> tuple[tuple[int, ...], ...]:
    try:
        return normalize_token_sequences(getattr(params, "force_sequence_completion_token_sequences", None))
    except ValueError as exc:
        raise ValueError("force_sequence_completion_token_sequences must contain non-negative token ids") from exc


def _thinking_close_token_ids(params: Any) -> tuple[int, ...]:
    token_ids = getattr(params, "thinking_close_token_ids", ())
    if token_ids is None:
        return ()
    return tuple(int(token) for token in token_ids)


def thinking_budget_active(params: Any) -> bool:
    """Return whether request params activate token-level thinking control."""

    return bool(_thinking_close_token_ids(params)) and getattr(params, "thinking_hard_token_cap", None) is not None


def thinking_budget_state_from_params(params: Any) -> ThinkingBudgetState | None:
    """Build a fresh mutable thinking-budget state for one decode row."""

    if not thinking_budget_active(params):
        return None
    return ThinkingBudgetState(
        close_sequence=_thinking_close_token_ids(params),
        hard_token_cap=getattr(params, "thinking_hard_token_cap", None),
        soft_close_window=int(getattr(params, "thinking_soft_close_window", 0)),
    )


def clone_thinking_budget_state(state: ThinkingBudgetState | None) -> ThinkingBudgetState | None:
    """Clone mutable thinking-budget state without sharing forced-token queues."""

    if state is None:
        return None
    cloned = ThinkingBudgetState(
        close_sequence=state.close_sequence,
        hard_token_cap=state.hard_token_cap,
        soft_close_window=state.soft_close_window,
        phase=state.phase,
        reasoning_tokens=state.reasoning_tokens,
        answer_tokens=state.answer_tokens,
        forced_tokens=ForcedTokenQueue(state.forced_tokens.pending_tokens, reason=state.forced_tokens.reason),
    )
    cloned.close_state = state.close_state
    return cloned


def supports_native_gpu_sampling(params: Any) -> bool:
    """Return whether current standalone GPU sampler kernels cover ``params``.

    The native route is intentionally narrower than the host sampler: selected
    logprobs are available, full-vocab top-logprobs are available for public
    ``top_k=0`` requests, and bounded top-k top-logprobs are available when
    ``top_logprobs <= top_k <= 64``.
    """

    validate_sampling_params(params)
    if float(getattr(params, "temperature", 0.0)) <= 0.0:
        return False
    if _forced_tokens_pending(params):
        return False
    if _post_thinking_forced_tokens_pending(params):
        return False
    if _force_sequence_completion_token_sequences(params):
        return False
    if bool(getattr(params, "json_object_close_forcing", False)):
        return False
    if getattr(params, "tool_call_constraint", None) is not None:
        return False
    if thinking_budget_active(params):
        return False
    top_k = int(getattr(params, "top_k", 0))
    if top_k > _MAX_NATIVE_GPU_TOP_K:
        return False
    top_logprobs = int(getattr(params, "top_logprobs", 0))
    if top_logprobs > _MAX_NATIVE_GPU_TOP_K:
        return False
    if top_logprobs > 0 and top_k > 0 and top_logprobs > top_k:
        return False
    return True


def logprobs_requested(params: Any) -> bool:
    """Return whether the request asked for logprob metadata on its tokens.

    ``logprobs=false`` with a positive ``top_logprobs`` still asks for metadata:
    the OpenAI schema reports the alternatives even when the selected token's own
    logprob is withheld, and both fields are declared sampler fast-path blockers,
    so the two are read together everywhere the route decides whether it must
    produce a report.
    """

    if params is None:
        return False
    return bool(getattr(params, "logprobs", False)) or int(
        getattr(params, "top_logprobs", 0) or 0
    ) > 0


def plan_sampler(
    params: Any,
    *,
    native_gpu_available: bool = False,
    native_gpu_requested: bool = False,
    native_only: bool = False,
) -> SamplerPlan:
    """Choose the token-selection mode for a request."""

    validate_sampling_params(params)
    processors = active_processor_names(params)
    fast_path_blockers = sampler_fast_path_blockers(params)
    temperature = float(getattr(params, "temperature", 0.0))
    needs_logits = logprobs_requested(params)
    if temperature <= 0.0:
        if processors or needs_logits:
            return SamplerPlan(
                SamplingMode.PROCESSED_ARGMAX,
                processors,
                native_gpu_available,
                fast_path_blockers,
                "processed_logits_required",
            )
        return SamplerPlan(SamplingMode.GREEDY_FAST, processors, native_gpu_available, fast_path_blockers)
    native_ready = native_gpu_available and supports_native_gpu_sampling(params)
    if native_ready:
        return SamplerPlan(SamplingMode.GPU_SAMPLE, processors, native_gpu_available, fast_path_blockers)
    if native_only:
        raise NotImplementedError("native GPU sampling is not available for this request")
    fallback_reason = (
        "native_gpu_unsupported_request"
        if native_gpu_available or native_gpu_requested
        else "host_sampling_required"
    )
    return SamplerPlan(
        SamplingMode.HOST_LOGITS_SAMPLE,
        processors,
        native_gpu_available,
        fast_path_blockers,
        fallback_reason,
    )


def greedy_without(params: Any) -> frozenset[int] | None:
    """The tokens that a request forbids, if it otherwise takes the likeliest one by the model's own scores. Else None.

    Such a request needs the scores of all tokens only where the likeliest of them is forbidden.
    """

    plan = plan_sampler(params)
    if plan.mode is SamplingMode.GREEDY_FAST:
        return frozenset()
    if plan.mode is SamplingMode.PROCESSED_ARGMAX and plan.active_processors == ("suppress_token_ids",) and (
            not logprobs_requested(params)):
        return frozenset(_suppress_token_ids(params))
    return None


def speculative_mtp_sampling_blockers(params: Any) -> tuple[str, ...]:
    """Return request fields that make raw-argmax MTP verification inexact.

    Current MTP proposer/verifier paths produce raw target top-1 decisions.  They
    are exact for normal serving only when the autoregressive request would use
    the same greedy fast path, with no processed logits or sampler metadata.
    """

    blockers = list(sampler_fast_path_blockers(params))
    if getattr(params, "grammar", None) is not None:
        blockers.append("grammar")
    if getattr(params, "eos_token_id", None) is not None:
        blockers.append("eos_token_id")
    if bool(getattr(params, "ignore_eos", False)):
        blockers.append("ignore_eos")
    return tuple(dict.fromkeys(blockers))


def supports_speculative_mtp_sampling(params: Any) -> bool:
    """Return whether a request may use today's raw-argmax MTP route."""

    return not speculative_mtp_sampling_blockers(params)


SAMPLED_MTP_SERVABLE_BLOCKERS: tuple[str, ...] = (
    "temperature",
    "logit_bias",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "suppress_token_ids",
    "ignore_eos",
    "min_tokens",
    "eos_token_id",
    "stop_token_ids",
    "stop_token_sequences",
    "logprobs",
    "top_logprobs",
    "forced_tokens_pending",
    "post_thinking_forced_tokens_pending",
    "force_sequence_completion_token_sequences",
    "json_object_close_forcing",
    "tool_call_constraint",
    "thinking_budget",
)
"""MTP blockers the sampled route serves exactly: the sampling law and the
forced-token queue.

``hipengine/speculative/sampling.py`` requires the caller to apply the request's
sampler pipeline (bias, penalties, suppression, temperature, top-k, top-p,
min-p) to each verified row before the coupled accept, and the induced-law gate
measures exactly that set (824/824 comparisons, max total variation 4.5e-16).
Those fields therefore change *which token is selected*, and the sampled route
reproduces the selection. ``ignore_eos`` is a finish-rule relaxation the cycle
commit already honors: a row that ignores EOS cannot finish on EOS on either
route.

This set is the sampling law plus the two metadata families the route now
produces. Every field that changes *post-accept finish behavior* is served by the
cycle commit's finish rule (``limit_chain_accept_finish`` in
``hipengine/speculative/streaming.py``), which applies EOS, stop token ids,
multi-token stop sequences, and the min-token EOS floor to the whole verified
chain and selects its terminal prefix. ``logprobs`` and ``top_logprobs`` are
served by ``reported_logprob``, which applies the same per-branch rule
``select_token`` uses to the logits row that predicted each published token, so
the reported value is the autoregressive route's value rather than a
reconstruction of it.

The three forced-token fields are one mechanism, because the queue is the same
queue. The autoregressive route emits a pending forced token instead of drawing,
so the law of the row that predicts that position is a point mass on it:
``processed_distribution`` is given the override and the accept walk then accepts
a draft that agrees and corrects to the forced token when it does not, which is
what the autoregressive route publishes for the same history. The overrides are
resolved per row from that row's own cloned state, so a chain consumes the queue
in order, and the live request's queue is popped only for the tokens a cycle
actually published (``observe_published_tokens``).
``post_thinking_forced_tokens_pending`` and
``force_sequence_completion_token_sequences`` feed that same queue: the first
becomes pending when a row's observed token ends the thinking phase, and the
second queues the remainder of a partially matched sequence inside ``observe``,
which the row walk already runs per row.

``json_object_close_forcing`` and ``tool_call_constraint`` are the text-keyed
pair. Their hook reads the decoded text of the token the request emitted, so a
cycle has to decode each row's token and observe it into that row's cloned state
before the next row is processed; the closing suffix a constrained row queues is
then the same suffix the autoregressive route would queue at that position. The
per-row remaining-token budget the hook compares against comes from the same
decode budget the accept walk uses.
"""

SAMPLED_MTP_UNSERVABLE_BLOCKERS: tuple[str, ...] = ()
"""MTP blockers the sampled route refuses. Empty: every field is served.

The last field, ``thinking_budget``, moved here when the walk began preparing each
row's selection. ``prepare_for_selection`` is what turns a reached hard cap into
the queued close sequence, and the walk now calls it exactly where the
autoregressive route does, so a cycle's rows see the same close override and the
commit consumes it for the position it governs. The phase machine, EOS
suppression, and soft-close bias already ran per row inside
``processed_distribution``.

This tuple is the set that keeps a request off the *sampled* route; the
raw-argmax route's own refusal of these fields is unchanged in
``speculative_mtp_sampling_blockers``, which the greedy fast path checks. A
greedy thinking request therefore still falls back to the autoregressive route,
and the server's ``hard`` thinking policy now serves a sampled thinking request
on this route instead of refusing it (``docs/API.md`` "MTP + thinking").

Every other field that used to be refused here has moved above. The finish-rule
fields (``min_tokens``, ``eos_token_id``, ``stop_token_ids``,
``stop_token_sequences``) moved when the cycle commit began applying the
autoregressive finish rule to the whole verified chain through
``hipengine/speculative/streaming.py`` ``limit_chain_accept_finish``, which
selects the terminal prefix and reports ``eos`` or ``stop``. ``logprobs`` and
``top_logprobs`` moved when the route began reporting them from the verified
rows. The forced-token fields moved when the queue became a per-row point mass
with a publish-time pop. ``json_object_close_forcing`` and
``tool_call_constraint`` moved when the row walk began observing each row's
decoded token text, so a cycle's later rows are masked by a DFA state that has
seen the earlier rows' tokens -- the state ``_process_row`` would see at that
point of an autoregressive decode. The live request's DFA and its queued closing
suffix are advanced at commit time by the published tokens only, the same rule
the forced queue follows.
"""


def sampled_speculative_mtp_blockers(params: Any) -> tuple[str, ...]:
    """Return the blockers that keep a request off the sampled MTP route."""

    return tuple(
        blocker
        for blocker in speculative_mtp_sampling_blockers(params)
        if blocker not in SAMPLED_MTP_SERVABLE_BLOCKERS
    )


def supports_sampled_speculative_mtp(params: Any) -> bool:
    """Return whether the sampled (temperature > 0) MTP route serves this request."""

    return not sampled_speculative_mtp_blockers(params)


def speculative_serving_sampling_mode(params: Any) -> str:
    """Return the request-time serving vocabulary's sampling mode.

    This is the string the model-plugin evidence rows are keyed on
    (``greedy_fast`` / ``sampled`` / ``processed_argmax``), so a request that
    cannot use either speculative route keeps the unqualified mode and falls to
    the autoregressive path at admission instead of being served inaccurately.
    """

    # An explicit EOS id keeps its unqualified mode: whether the greedy route can
    # finish on it depends on the runner, which is not known here.
    mode = speculative_sampling_mode(
        params, ignore_eos_supported=getattr(params, "eos_token_id", None) is None)
    return {"greedy": "greedy_fast", "sampled": "sampled", "processed": "processed_argmax"}[mode]


def speculative_sampling_mode(
    params: Any,
    *,
    eos_supported: bool | Callable[[], bool] = False,
    ignore_eos_supported: bool | Callable[[], bool] = False,
    sampled_supported: bool = True,
) -> str:
    """Return the sampling mode the speculative planner and adapter agree on.

    ``"greedy"`` is today's raw-argmax route, ``"sampled"`` is the exact sampled
    route (temperature and other servable processors), and ``"processed"``
    collects every request neither route can serve exactly. The mode is the
    vocabulary of ``SpeculativeRequestSemantics.sampling_mode`` and of the
    evidence rows' ``sampling_modes``, so both sides read one decision.

    The flags are what the runner of this request can do: finish on an explicit
    EOS, ignore EOS, and run the exact sampled route. The EOS flags may be
    callables, which are asked only when the answer depends on them.
    """

    def allowed(flag: bool | Callable[[], bool]) -> bool:
        return bool(flag() if callable(flag) else flag)

    blockers = speculative_mtp_sampling_blockers(params)
    if not blockers:
        return "greedy"
    if "ignore_eos" in blockers and set(blockers) <= {"eos_token_id", "ignore_eos"}:
        # Ignoring EOS only relaxes completion; the raw argmax is unchanged.
        if allowed(ignore_eos_supported):
            return "greedy"
    if blockers == ("eos_token_id",) and allowed(eos_supported):
        return "greedy"
    if (
        sampled_supported
        and sampler_fast_path_blockers(params)
        and supports_sampled_speculative_mtp(params)
    ):
        # A request that actually samples is the sampled route's case. A request
        # whose only open fields are finish-rule fields still cannot use the
        # greedy route, so it stays unqualified rather than being labelled
        # sampled for a temperature it does not have.
        return "sampled"
    return "processed"


def relax_thinking_budget_for_mtp(params: Any) -> Any:
    """Return ``params`` with host-sampler thinking enforcement cleared.

    Returns ``params`` unchanged when no thinking enforcement is active.  The
    rendered prompt keeps its thinking hints; only the sampler-level budget
    fields (close-token ids, hard cap, soft-close window) are dropped so the
    request becomes raw-greedy-exact for the MTP verifier.

    The server applies this when its speculative thinking policy is ``hint``;
    under ``hard`` the thinking budget stays a hard MTP blocker.  See
    ``docs/API.md`` "MTP + thinking".
    """

    if not thinking_budget_active(params):
        return params
    if bool(getattr(params, "json_object_close_forcing", False)):
        # JSON-object forcing has no reasoning markers of its own: the budget's
        # phase tracker is what keeps it out of an open reasoning block.
        # Clearing the budget would force JSON from the first token, so the
        # request keeps it; the route then serves the budget or falls back to AR.
        return params
    if _post_thinking_forced_tokens_pending(params):
        # A required tool call queues its opening tokens for the end of the
        # reasoning block. Without the tracker that end is never observed.
        return params
    import dataclasses

    return dataclasses.replace(
        params,
        thinking_close_token_ids=(),
        thinking_hard_token_cap=None,
        thinking_soft_close_window=0,
    )


def derive_row_seed(
    base_seed: int | None,
    row_index: int,
    *,
    request_id: int = 0,
) -> int:
    """Derive a deterministic non-negative row seed."""

    base = 0 if base_seed is None else int(base_seed)
    if base < 0:
        raise ValueError("base seed must be non-negative")
    row = int(row_index)
    if row < 0:
        raise ValueError("row_index must be non-negative")
    req = int(request_id)
    value = (
        base
        + 0x9E3779B97F4A7C15
        + row * 0xBF58476D1CE4E5B9
        + req * 0x94D049BB133111EB
    ) & _UINT64_MASK
    value ^= value >> 30
    value = (value * 0x94D049BB133111EB) & _UINT64_MASK
    value ^= value >> 31
    return int(value & _SEED_MASK)


def row_seed_for_index(params: Any, row_index: int, *, request_id: int = 0) -> int:
    row_seeds = tuple(int(seed) for seed in getattr(params, "row_seeds", ()))
    if row_index < len(row_seeds):
        seed = row_seeds[row_index]
        if seed < 0:
            raise ValueError("row_seeds must be non-negative")
        return seed
    return derive_row_seed(getattr(params, "seed", None), row_index, request_id=request_id)


def row_sampling_state(
    params: Any,
    prompt_tokens: Sequence[int],
    *,
    row_index: int = 0,
    request_id: int = 0,
    seed: int | None = None,
) -> RowSamplingState:
    """Build the state of one new row, with every control the request asks for.

    ``params`` is any request type that carries the sampling controls. A model
    that supports only some of them must refuse the others before it gets here.
    ``seed`` overrides the seed derived from the request, row and ``request_id``.
    """

    return RowSamplingState(
        prompt_tokens=prompt_tokens,
        seed=row_seed_for_index(params, row_index, request_id=request_id) if seed is None else seed,
        request_id=request_id,
        row_index=row_index,
        stop_token_sequences=params.stop_token_sequences,
        forced_tokens_pending=params.forced_tokens_pending,
        forced_token_reason=params.forced_token_reason,
        post_thinking_forced_tokens_pending=params.post_thinking_forced_tokens_pending,
        post_thinking_forced_token_reason=params.post_thinking_forced_token_reason,
        force_sequence_completion_token_sequences=params.force_sequence_completion_token_sequences,
        force_sequence_completion_reason=params.force_sequence_completion_reason,
        json_object_close_forcing=params.json_object_close_forcing,
        tool_call_constraint=params.tool_call_constraint,
        thinking_budget=thinking_budget_state_from_params(params),
    )


def _default_row_state(params: Any) -> RowSamplingState:
    """Build the state ``select_token`` uses when the caller supplies none."""

    return RowSamplingState(
        seed=derive_row_seed(getattr(params, "seed", None), 0),
        forced_tokens_pending=_forced_tokens_pending(params),
        forced_token_reason=getattr(params, "forced_token_reason", None),
        stop_token_sequences=normalize_stop_token_sequences(getattr(params, "stop_token_sequences", None)),
        post_thinking_forced_tokens_pending=_post_thinking_forced_tokens_pending(params),
        post_thinking_forced_token_reason=getattr(params, "post_thinking_forced_token_reason", None),
        force_sequence_completion_token_sequences=_force_sequence_completion_token_sequences(params),
        force_sequence_completion_reason=getattr(params, "force_sequence_completion_reason", None),
        json_object_close_forcing=bool(getattr(params, "json_object_close_forcing", False)),
        tool_call_constraint=getattr(params, "tool_call_constraint", None),
    )


@dataclass(frozen=True, slots=True)
class _ProcessedRow:
    """One logits row after every state-dependent processor has been applied.

    The processing half of ``select_token`` and the distribution half of
    ``processed_distribution`` share this so both routes see the identical
    support, identical weights, and identical constraint view.
    """

    processed: np.ndarray
    temperature: float
    requested_logprobs: bool
    requested_top_logprobs: int
    constraint_active: bool
    token_allowed: Callable[[int], bool]
    active_processors: tuple[str, ...]
    fast_path_blockers: tuple[str, ...]


def _process_row(
    logits: np.ndarray | Sequence[float],
    params: Any,
    row_state: RowSamplingState,
    token_text_for_id: Callable[[int], str] | None,
) -> _ProcessedRow:
    """Apply bias, penalties, suppression, and budget processors to one row.

    This must stay free of RNG use and of token observation: the speculative
    route processes several rows of one request against the same history, and a
    draw or an ``observe`` here would shift that request's sampling stream.
    """

    source = np.asarray(logits, dtype=np.float32)
    if source.ndim != 1:
        raise ValueError("logits must be a one-dimensional row")
    if source.size <= 0:
        raise ValueError("logits row must not be empty")

    processed = source.astype(np.float64, copy=True)
    finite = np.isfinite(processed)
    if not np.any(finite):
        raise ValueError("logits row contains no finite values")
    processed[~finite] = -np.inf

    _apply_logit_bias(processed, normalize_logit_bias_pairs(getattr(params, "logit_bias", None)))
    _apply_history_penalties(processed, params, row_state)
    _apply_suppression_processors(processed, params, row_state)

    row_state.prepare_for_selection()
    eos_suppressed = _apply_thinking_budget_eos_suppression(processed, params, row_state)
    json_eos_suppressed = _apply_json_object_eos_suppression(processed, params, row_state)
    soft_close_biased = _apply_thinking_budget_soft_close_bias(processed, row_state)
    active_processors = active_processor_names(params)
    fast_path_blockers = sampler_fast_path_blockers(params)
    if eos_suppressed or soft_close_biased:
        active_processors = _append_unique(active_processors, "thinking_budget")
        fast_path_blockers = _append_unique(fast_path_blockers, "thinking_budget")
    if json_eos_suppressed:
        active_processors = _append_unique(active_processors, "json_object_close_forcing")
        fast_path_blockers = _append_unique(fast_path_blockers, "json_object_close_forcing")
    requested_logprobs = logprobs_requested(params)
    requested_top_logprobs = int(getattr(params, "top_logprobs", 0))
    temperature = float(getattr(params, "temperature", 0.0))
    constraint_active, token_allowed = _text_rule(params, row_state, token_text_for_id)

    return _ProcessedRow(
        processed=processed,
        temperature=temperature,
        requested_logprobs=requested_logprobs,
        requested_top_logprobs=requested_top_logprobs,
        constraint_active=constraint_active,
        token_allowed=token_allowed,
        active_processors=active_processors,
        fast_path_blockers=fast_path_blockers,
    )


def _text_rule(
    params: Any, row_state: RowSamplingState, token_text_for_id: Callable[[int], str] | None,
) -> tuple[bool, Callable[[int], bool]]:
    """Whether a rule on the text of an answer is active, and which next tokens it allows."""

    tool_constraint_active = row_state.tool_call_constraint_state is not None
    if tool_constraint_active and token_text_for_id is None:
        raise ValueError("tokenizer-aware constraints require token_text_for_id")
    constraint_active = tool_constraint_active or (
        row_state._json_object_constraint is not None and token_text_for_id is not None
    )

    def token_allowed(token_id: int) -> bool:
        if not constraint_active:
            return True
        assert token_text_for_id is not None
        if _is_eos_token(params, token_id):
            return row_state.token_text_constraints_allow_eos()
        try:
            token_text = token_text_for_id(int(token_id))
        except Exception:
            return False
        if not isinstance(token_text, str) or not token_text:
            return False
        return row_state.accepts_token_text(token_text)

    return constraint_active, token_allowed


def _partial_top_p_support(
    scaled: np.ndarray,
    *,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Top-p support without a full-vocabulary sort, or ``None`` to fall back.

    Adaptive top-K partitioning selects a superset of the retained prefix,
    which is then sorted exactly (score descending, lower-ID on ties). The
    softmax normalization sums exp in canonical token-ID order instead of the
    legacy score-sorted order: per-token probabilities differ only at ulp
    level, which can shift a top-p boundary or a seeded draw in rare boundary
    cases. The production contract is bounded drift plus same-build
    determinism (EXECUTION-PROFILES), not cross-version bit stability.

    A mass probe bails out to the legacy full-sort path when the retained
    support is a large fraction of the vocabulary (flat distributions), where
    repeated partitioning costs more than one sort.
    """

    finite_ids = np.flatnonzero(np.isfinite(scaled)).astype(np.int64, copy=False)
    if finite_ids.size == 0:
        raise ValueError("sampling filters removed all finite logits")
    scores = scaled[finite_ids]
    max_value = float(np.max(scores))
    exp_all = np.exp(scores - max_value, dtype=np.float64)
    total = float(exp_all.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("softmax probabilities are not normalizable")
    n = scores.size
    k = min(n, 1024)
    part = None
    if k < n:
        part = np.argpartition(-scores, k - 1)[:k]
        mass = float(exp_all[part].sum()) / total
        while mass < top_p:
            if mass < 0.5 * top_p or k >= n // 4:
                # Large support: one full sort beats repeated partitioning.
                return None
            k = min(n, k * 4)
            if k >= n:
                break
            part = np.argpartition(-scores, k - 1)[:k]
            mass = float(exp_all[part].sum()) / total
    if k >= n:
        sel_probs_all = exp_all / total
        order = np.lexsort((finite_ids, -sel_probs_all))
        sel_ids = finite_ids[order]
        sel_probs = sel_probs_all[order]
    else:
        threshold = float(np.min(scores[part]))
        # Include the complete tie group at the partition boundary so the
        # selected set is a true prefix-superset of the full sort.
        sel = np.flatnonzero(scores >= threshold)
        sel_probs_raw = exp_all[sel] / total
        # Order by probability (not logit) so float32 shift-rounding
        # probability ties fall back to lower-ID order, matching the legacy
        # filter semantics and its RNG map.
        order = np.lexsort((finite_ids[sel], -sel_probs_raw))
        sel_ids = finite_ids[sel][order]
        sel_probs = sel_probs_raw[order]
    cum = np.cumsum(sel_probs)
    keep = max(1, min(int(np.searchsorted(cum, top_p, side="left")) + 1, sel_ids.size))
    retained_ids = sel_ids[:keep]
    retained_probs = sel_probs[:keep]
    if min_p > 0.0:
        threshold_p = float(sel_probs[0]) * min_p
        mask = retained_probs >= threshold_p
        if np.any(mask):
            retained_ids = retained_ids[mask]
            retained_probs = retained_probs[mask]
        else:
            retained_ids = retained_ids[:1]
            retained_probs = retained_probs[:1]
    return retained_ids.astype(np.int64, copy=False), retained_probs.astype(np.float64, copy=False)


def processed_support(
    processed: np.ndarray,
    params: Any,
    *,
    temperature: float,
    token_allowed: Callable[[int], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(retained_ids, normalized_probs)`` for a processed logits row.

    This is the support ``select_token`` samples from: temperature scaling,
    top-k, softmax, top-p/min-p filtering, and renormalization. The top-p-only
    path uses partial selection with canonical-ID-order softmax normalization
    (ulp-level drift vs the legacy full-sort order, same-build deterministic);
    all other paths retain the legacy full-sort arithmetic.
    """

    if not float(temperature) > 0.0:
        raise ValueError("processed_support requires a positive temperature")
    scaled = processed / float(temperature)
    top_k = int(getattr(params, "top_k", 0))
    top_p = float(getattr(params, "top_p", 1.0))
    min_p = float(getattr(params, "min_p", 0.0))
    if token_allowed is None and top_k == 0 and 0.0 < top_p < 1.0:
        partial = _partial_top_p_support(scaled, top_p=top_p, min_p=min_p)
        if partial is not None:
            retained_ids, retained_probs = partial
            probs_sum = float(retained_probs.sum())
            if not math.isfinite(probs_sum) or probs_sum <= 0.0:
                raise ValueError("sampling probabilities are not normalizable")
            return retained_ids, retained_probs / probs_sum
    candidate_ids = (
        _constraint_candidate_ids(scaled, token_allowed, limit=top_k)
        if token_allowed is not None
        else _top_k_candidate_ids(scaled, top_k)
    )
    if candidate_ids.size == 0:
        raise ValueError("sampling filters removed all finite logits")
    candidate_logits = scaled[candidate_ids]
    candidate_probs = _softmax(candidate_logits)
    retained_ids, retained_probs = _apply_probability_filters(
        candidate_ids,
        candidate_probs,
        top_p=top_p,
        min_p=min_p,
    )
    probs_sum = float(retained_probs.sum())
    if not math.isfinite(probs_sum) or probs_sum <= 0.0:
        raise ValueError("sampling probabilities are not normalizable")
    return retained_ids, retained_probs / probs_sum


def sample_support(
    retained_ids: Sequence[int] | np.ndarray,
    retained_probs: np.ndarray,
    draw: float,
) -> tuple[int, float]:
    """Draw one token from a retained support with one uniform ``draw``."""

    cumulative = np.cumsum(retained_probs)
    choice = int(np.searchsorted(cumulative, draw, side="right"))
    choice = min(choice, len(retained_ids) - 1)
    return int(retained_ids[choice]), float(retained_probs[choice])


def processed_distribution(
    logits: np.ndarray | Sequence[float],
    params: Any,
    state: RowSamplingState | None = None,
    *,
    token_text_for_id: Callable[[int], str] | None = None,
    forced_token_id: int | None = None,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Return the support and weights the autoregressive sampler would draw from.

    ``select_token`` and this function share ``_process_row`` and
    ``processed_support``, so a speculative route that samples from this
    distribution emits exactly the tokens the autoregressive route would.
    A greedy row (``temperature <= 0``) returns a one-point support holding the
    argmax, which is the decision the autoregressive route makes. The caller's
    ``state`` is never observed into and never drawn from.

    ``forced_token_id`` is the pending forced-token override the caller resolved
    for this row. The autoregressive route emits that token without drawing, so
    the law for the row is a point mass on it: a speculative draft that agrees is
    accepted, and one that does not is corrected to it. The override is opt-in
    because only the speculative caller resolves it per row; the queue itself is
    left untouched here, so the caller decides which pops a published token
    earned. The override keeps ``select_token``'s checks -- a token outside the
    vocabulary, or one the request's own tokenizer constraint rejects, is an
    error rather than a silently published token.
    """

    row, token_id = _decided_row(logits, params, state, token_text_for_id, forced_token_id)
    if token_id is not None:
        return (token_id,), np.asarray([1.0], dtype=np.float64)
    retained_ids, retained_probs = processed_support(
        row.processed,
        params,
        temperature=row.temperature,
        token_allowed=row.token_allowed if row.constraint_active else None,
    )
    return tuple(int(token_id) for token_id in retained_ids), retained_probs


def drawn_token_id(
    logits: np.ndarray | Sequence[float],
    params: Any,
    state: RowSamplingState | None,
    draw: float,
    *,
    token_text_for_id: Callable[[int], str] | None = None,
    forced_token_id: int | None = None,
) -> int:
    """The token that ``draw`` picks from ``processed_distribution``, which then need not be complete."""

    row, token_id = _decided_row(logits, params, state, token_text_for_id, forced_token_id)
    if token_id is not None:
        return token_id
    return draw_token(
        row.processed, params, temperature=row.temperature, draw=draw,
        token_allowed=row.token_allowed if row.constraint_active else None,
    ).token_id


def _decided_row(logits, params, state, token_text_for_id, forced_token_id) -> tuple[_ProcessedRow, int | None]:
    """A processed row, and its token if that is forced or greedy."""

    validate_sampling_params(params)
    row_state = state if state is not None else _default_row_state(params)
    row = _process_row(logits, params, row_state, token_text_for_id)
    if forced_token_id is not None:
        token_id = int(forced_token_id)
        if token_id < 0 or token_id >= row.processed.size:
            raise ValueError(
                f"forced token id {token_id} is outside vocab size {row.processed.size}"
            )
        if not row.token_allowed(token_id):
            constraint_name = (
                "tool_call_constraint"
                if row_state.tool_call_constraint_state is not None
                else "json_object constraint"
            )
            raise ValueError(f"forced token id {token_id} violates {constraint_name}")
        return row, token_id
    if row.temperature <= 0.0:
        if row.constraint_active:
            constrained_ids = _constraint_candidate_ids(row.processed, row.token_allowed, limit=1)
            if constrained_ids.size == 0:
                raise ValueError("no finite logits remain after token constraints")
            token_id = int(constrained_ids[0])
        else:
            token_id = _argmax_lower_id(row.processed)
        return row, token_id
    return row, None


def reported_logprob(
    logits: np.ndarray | Sequence[float],
    params: Any,
    state: RowSamplingState | None,
    token_id: int,
    *,
    token_text_for_id: Callable[[int], str] | None = None,
) -> tuple[float | None, tuple[tuple[int, float], ...]]:
    """Return the metadata ``select_token`` would report for ``token_id``.

    ``select_token`` reports logprobs differently by branch, and a speculative
    route that reports a single shape is wrong in one of them. A greedy row
    (``temperature <= 0``) reports the full-support softmax of the processed
    logits, so the value is the model's own probability. A sampling row reports
    the retained support's probability for the token it drew, because that is the
    distribution the draw came from. Reproducing the branch is what makes a
    speculative route's metadata equal to the autoregressive route's rather than
    merely close to it.

    The caller's ``state`` is never observed into and never drawn from.
    """

    validate_sampling_params(params)
    row_state = state if state is not None else _default_row_state(params)
    row = _process_row(logits, params, row_state, token_text_for_id)
    if row.temperature <= 0.0:
        processed = (
            _constraint_logits_view(row.processed, row.token_allowed)
            if row.constraint_active
            else row.processed
        )
        if not np.isfinite(processed[int(token_id)]):
            return None, ()
        return _logprob_summary(processed, int(token_id), row.requested_top_logprobs)
    retained_ids, retained_probs = processed_support(
        row.processed,
        params,
        temperature=row.temperature,
        token_allowed=row.token_allowed if row.constraint_active else None,
    )
    positions = np.flatnonzero(retained_ids == int(token_id))
    logprob = (
        None
        if positions.size == 0
        else float(math.log(float(retained_probs[int(positions[0])])))
    )
    return logprob, _top_logprob_pairs(
        retained_ids, retained_probs, row.requested_top_logprobs
    )


def select_token(
    logits: np.ndarray | Sequence[float],
    params: Any,
    state: RowSamplingState | None = None,
    *,
    token_text_for_id: Callable[[int], str] | None = None,
) -> SampleResult:
    """Select one token from a single logits row using the documented order.

    ``logits`` may be a ``RowScores``, whose whole row is read only if its shortlist does not settle the token.
    """

    validate_sampling_params(params)
    row_state = state if state is not None else _default_row_state(params)
    listed = select_listed_token(getattr(logits, "shortlist", None), params, row_state, token_text_for_id=token_text_for_id)
    if listed is not None:
        return listed
    row = _process_row(logits, params, row_state, token_text_for_id)
    source = row.processed
    processed = row.processed
    active_processors = row.active_processors
    fast_path_blockers = row.fast_path_blockers
    requested_logprobs = row.requested_logprobs
    requested_top_logprobs = row.requested_top_logprobs
    temperature = row.temperature
    constraint_active = row.constraint_active
    token_allowed = row.token_allowed
    forced_token_id = row_state.peek_forced_token()
    if forced_token_id is not None:
        token_id = int(forced_token_id)
        if token_id < 0 or token_id >= source.size:
            raise ValueError(f"forced token id {token_id} is outside vocab size {source.size}")
        if not token_allowed(token_id):
            constraint_name = (
                "tool_call_constraint"
                if row_state.tool_call_constraint_state is not None
                else "json_object constraint"
            )
            raise ValueError(f"forced token id {token_id} violates {constraint_name}")
        forced_reason = row_state.forced_token_reason
        row_state.pop_forced_token()
        row_state.observe(token_id)
        row_state._skip_next_selected_token_text = row_state._skip_next_selected_token_text or (
            constraint_active and _is_eos_token(params, token_id)
        )
        logprob, top_logprobs = (None, ())
        if requested_logprobs and np.isfinite(processed[token_id]):
            constrained = _constraint_logits_view(processed, token_allowed) if constraint_active else processed
            logprob, top_logprobs = _logprob_summary(constrained, token_id, requested_top_logprobs)
        result_processors = _append_unique(active_processors, "forced_tokens_pending")
        result_blockers = _append_unique(fast_path_blockers, "forced_tokens_pending")
        return SampleResult(
            token_id=token_id,
            logit=float(processed[token_id]),
            logprob=logprob,
            mode=SamplingMode.PROCESSED_ARGMAX if temperature <= 0.0 else SamplingMode.HOST_LOGITS_SAMPLE,
            candidate_count=int(np.isfinite(processed).sum()),
            top_logprobs=top_logprobs,
            forced=True,
            forced_reason=forced_reason,
            forced_tokens_remaining=len(row_state.forced_tokens_pending),
            active_processors=result_processors,
            fast_path_blockers=result_blockers,
        )
    if temperature <= 0.0:
        if constraint_active:
            constrained_ids = _constraint_candidate_ids(processed, token_allowed, limit=1)
            if constrained_ids.size == 0:
                raise ValueError("no finite logits remain after token constraints")
            token_id = int(constrained_ids[0])
        else:
            token_id = _argmax_lower_id(processed)
        if requested_logprobs:
            constrained = _constraint_logits_view(processed, token_allowed) if constraint_active else processed
            logprob, top_logprobs = _logprob_summary(constrained, token_id, requested_top_logprobs)
        else:
            logprob, top_logprobs = None, ()
        row_state.observe(token_id)
        row_state._skip_next_selected_token_text = row_state._skip_next_selected_token_text or (
            constraint_active and _is_eos_token(params, token_id)
        )
        return SampleResult(
            token_id=token_id,
            logit=float(processed[token_id]),
            logprob=logprob,
            mode=SamplingMode.GREEDY_FAST if not active_processors and not requested_logprobs else SamplingMode.PROCESSED_ARGMAX,
            candidate_count=int(np.isfinite(processed).sum()),
            top_logprobs=top_logprobs,
            active_processors=active_processors,
            fast_path_blockers=fast_path_blockers,
        )

    draw, rule = row_state.random_unit(), token_allowed if constraint_active else None
    if requested_logprobs:  # They are relative to all tokens that could be drawn, so all have to be known.
        retained_ids, retained_probs = processed_support(processed, params, temperature=temperature, token_allowed=rule)
        token_id, probability = sample_support(retained_ids, retained_probs, draw)
    else:
        drawn = draw_token(processed, params, temperature=temperature, draw=draw, token_allowed=rule)
        token_id, probability = drawn.token_id, drawn.probability
        retained_ids, retained_probs = drawn.ids, drawn.probabilities
    row_state.observe(token_id)
    row_state._skip_next_selected_token_text = row_state._skip_next_selected_token_text or (
        constraint_active and _is_eos_token(params, token_id)
    )
    top_logprobs = _top_logprob_pairs(retained_ids, retained_probs, requested_top_logprobs)
    return SampleResult(
        token_id=token_id,
        logit=float(processed[token_id]),
        logprob=None if probability is None else float(math.log(probability)),
        mode=SamplingMode.HOST_LOGITS_SAMPLE,
        candidate_count=int(retained_ids.size),
        top_logprobs=top_logprobs,
        active_processors=active_processors,
        fast_path_blockers=fast_path_blockers,
    )


def shortlist_temperature(params: Any) -> float | None:
    """The temperature for which a list of likely tokens can settle this request's tokens.

    None if the request can raise scores or wants more than its token, and so reads whole rows.
    """

    if (logprobs_requested(params)
            or bool(getattr(params, "json_object_close_forcing", False))
            or any(bias > 0.0 for _, bias in normalize_logit_bias_pairs(getattr(params, "logit_bias", None)))
            or float(getattr(params, "repetition_penalty", 1.0)) < 1.0
            or float(getattr(params, "presence_penalty", 0.0)) < 0.0
            or float(getattr(params, "frequency_penalty", 0.0)) < 0.0):
        return None
    temperature = float(getattr(params, "temperature", 0.0))
    return temperature if temperature > 0.0 else 1.0


def _shortlist_applies(shortlist: Any, params: Any, state: RowSamplingState) -> bool:
    """Whether this request can only lower scores, and wants only its token."""

    temperature = shortlist_temperature(params)
    return (
        temperature is not None
        and (float(getattr(params, "temperature", 0.0)) <= 0.0 or temperature == shortlist.temperature)
        and state.thinking_budget is None
        and not state.has_forced_tokens
    )


@dataclass(frozen=True)
class _ProcessedList:
    """The listed tokens of a request after its penalties, the best first."""

    ids: np.ndarray
    scores: np.ndarray
    scaled: np.ndarray  # Relative to the best score before the penalties, over the temperature.
    weight: float  # Of the row, where only the listed tokens have been lowered.
    unlisted: int = 0  # How many others may have been lowered too.


def _process_listed(shortlist: Any, params: Any, state: RowSamplingState) -> _ProcessedList:
    """Apply what lowers scores. Tokens that fall below the end of the list leave it: others may be above them there."""

    ids, scores, best, weight = shortlist.ids, shortlist.scores, float(shortlist.scores[0]), shortlist.weight
    names, penalties = set(active_processor_names(params)), {"repetition_penalty", "presence_penalty", "frequency_penalty"}
    if names & (penalties | {"logit_bias", "suppress_token_ids", "min_tokens"}):
        row = np.full(shortlist.vocabulary, -np.inf)
        row[ids] = scores
        _apply_logit_bias(row, normalize_logit_bias_pairs(getattr(params, "logit_bias", None)))
        _apply_history_penalties(row, params, state)
        _apply_suppression_processors(row, params, state)
        before, scores = scores, row[ids]
        weight += float(sum(sign * np.exp((part - best) / shortlist.temperature).sum() for sign, part in ((-1, before), (1, scores))))
        order = np.lexsort((ids, -scores))
        order = order[scores[order] >= best - shortlist.margin * shortlist.temperature]
        ids, scores = ids[order], scores[order]
        named = {*_suppress_token_ids(params), *(token for token, _ in normalize_logit_bias_pairs(getattr(params, "logit_bias", None)))}
        if "min_tokens" in names and getattr(params, "eos_token_id", None) is not None:
            named.add(int(params.eos_token_id))
        unlisted = len(named.difference(shortlist.ids.tolist())) + (len(state.history_counts()) if names & penalties else 0)
        return _ProcessedList(ids, scores, (scores - best) / shortlist.temperature, weight, unlisted)
    return _ProcessedList(ids, scores, (scores - best) / shortlist.temperature, weight)


def select_listed_token(
    shortlist: Any | None,
    params: Any,
    state: RowSamplingState,
    *,
    token_text_for_id: Callable[[int], str] | None = None,
    allows: Callable[[int], bool] | None = None,
) -> SampleResult | None:
    """The token of ``select_token`` from a shortlist, or None if it depends on more than that.

    ``allows`` is a further rule that the token has to pass, such as a grammar.
    """

    if shortlist is None or not _shortlist_applies(shortlist, params, state):
        return None
    constraint_active, token_allowed = _text_rule(params, state, token_text_for_id)
    if allows is not None:
        token_allowed = (lambda token, text_rule=token_allowed: allows(token) and text_rule(token)) if constraint_active else allows
    limited, active_processors, logprob = constraint_active or allows is not None, active_processor_names(params), None
    listed = _process_listed(shortlist, params, state)
    if float(getattr(params, "temperature", 0.0)) <= 0.0:
        mode, count = SamplingMode.PROCESSED_ARGMAX if active_processors else SamplingMode.GREEDY_FAST, listed.ids.size
        token_id = next(
            (int(token) for token in listed.ids if not limited or token_allowed(int(token))), None)
        if token_id is None:
            return None
    else:
        drawn = draw_listed_token(
            shortlist, params, draw=state.random_unit(), token_allowed=token_allowed if limited else None, listed=listed)
        if drawn is None:
            return None
        mode, count = SamplingMode.HOST_LOGITS_SAMPLE, drawn.ids.size
        token_id, logprob = drawn.token_id, None if drawn.probability is None else float(math.log(drawn.probability))
    state.observe(token_id)
    state._skip_next_selected_token_text = state._skip_next_selected_token_text or (
        constraint_active and _is_eos_token(params, token_id)
    )
    return SampleResult(
        token_id=token_id,
        logit=float(listed.scores[np.flatnonzero(listed.ids == token_id)[0]]),
        logprob=logprob,
        mode=mode,
        candidate_count=int(count),
        active_processors=active_processors,
        fast_path_blockers=sampler_fast_path_blockers(params),
    )


@dataclass(frozen=True)
class DrawnToken:
    token_id: int
    probability: float | None  # None if it depends on tokens that were not looked at.
    ids: np.ndarray  # The tokens that could be drawn, the likeliest first, as far as they were looked at.
    probabilities: np.ndarray


def draw_token(
    processed: np.ndarray,
    params: Any,
    *,
    temperature: float,
    draw: float,
    token_allowed: Callable[[int], bool] | None = None,
) -> DrawnToken:
    """The token that ``sample_support`` draws from ``processed_support``, without sorting and checking every token.

    It goes through the tokens from the likeliest down. What it has not looked at yet has a known probability, all of
    which a rule may allow or forbid. As soon as both lead to the same token, that is the one.
    """

    if not float(temperature) > 0.0:
        raise ValueError("draw_token requires a positive temperature")
    scaled = processed / float(temperature)
    best = float(np.max(scaled))
    if not math.isfinite(best):
        raise ValueError("sampling filters removed all finite logits")
    drawn = _draw_likeliest_first(
        _likeliest_first(scaled, best), scaled, _RestOfRow(scaled), params, draw, token_allowed)
    if drawn is None:
        raise ValueError("sampling filters removed all finite logits")
    return drawn


def draw_listed_token(
    shortlist: Any, params: Any, *, draw: float, token_allowed: Callable[[int], bool] | None = None, listed: _ProcessedList,
) -> DrawnToken | None:
    """The token of ``draw_token`` from a list of likely tokens and the weight of the row, or None if that is not enough."""

    allowed = None if token_allowed is None else lambda place: token_allowed(int(listed.ids[place]))
    drawn = _draw_likeliest_first(
        (np.arange(listed.ids.size),), listed.scaled, _RestOfList(listed, shortlist), params, draw, allowed)
    return None if drawn is None else replace(drawn, token_id=int(listed.ids[drawn.token_id]), ids=listed.ids[drawn.ids])


class _RestOfRow:
    """The weight of the tokens that have not been looked at, relative to a token: how much it is at least and at most."""

    def __init__(self, scaled: np.ndarray) -> None:
        self._scaled, self._weights = scaled, None

    def after(self, seen: list[np.ndarray], best: float) -> tuple[float, float]:
        if self._weights is None:
            self._weights = np.subtract(self._scaled, best, dtype=np.float32, casting="same_kind")
            np.exp(np.minimum(self._weights, 0.0, out=self._weights), out=self._weights)
            self._weights[np.concatenate(seen)] = 0.0
            self._rest = float(self._weights.sum(dtype=np.float64))
        else:
            self._rest -= float(self._weights[seen[-1]].sum(dtype=np.float64))
        rest = max(self._rest, 1e-12)  # 0 says that nothing is left.
        return rest * (1 - 1e-5), rest * (1 + 1e-5)

    def at_the_end(self, best: float) -> tuple[tuple[float, float], float]:
        return (0.0, 0.0), 0.0


class _RestOfList:
    """The same where only the likeliest tokens are known, and the weight of all."""

    def __init__(self, listed: _ProcessedList, shortlist: Any) -> None:
        self._weights, self._all, self._margin = np.exp(listed.scaled), listed.weight, shortlist.margin
        self._error = shortlist.error
        self._lowered = listed.unlisted * math.exp(-shortlist.margin)
        self._seen = 0

    def after(self, seen: list[np.ndarray], best: float) -> tuple[float, float]:
        self._seen = sum(group.size for group in seen)
        left, scale = self._all - float(self._weights[:self._seen].sum()), math.exp(-best)
        return max(0.0, left - self._error - self._lowered) * scale, (max(0.0, left) + self._error) * scale

    def at_the_end(self, best: float) -> tuple[tuple[float, float], float]:
        """What the tokens that are not listed can weigh together, and one of them."""

        return self.after([self._weights], best), math.exp(-self._margin - best)


def _draw_likeliest_first(groups, scaled, rest_of, params, draw: float, token_allowed) -> DrawnToken | None:
    """The drawn token of the ``scaled`` scores, as soon as what comes later in ``groups`` cannot change it."""

    top_k, top_p = int(getattr(params, "top_k", 0)), float(getattr(params, "top_p", 1.0))
    limits = {"top_p": top_p, "min_p": float(getattr(params, "min_p", 0.0))}
    ids, shares, seen, best = np.empty(0, np.int64), np.empty(0, np.float64), [], 0.0
    for group in groups:
        start, size = 0, group.size if token_allowed is None else 4
        while start < group.size:
            looked = group[start:start + size]
            start, size = start + looked.size, size * 4
            seen.append(looked)
            allowed = looked if token_allowed is None else looked[
                np.fromiter((bool(token_allowed(int(token))) for token in looked), bool, looked.size)]
            if ids.size + allowed.size == 0:
                continue
            if not ids.size:  # Shares are relative to the best token that is allowed. Others can be far above it.
                best = float(scaled[allowed[0]])
            ids = np.concatenate((ids, allowed))
            shares = np.concatenate((shares, np.exp(scaled[allowed] - best)))
            if top_k:
                ids, shares = ids[:top_k], shares[:top_k]
                rest = 0.0, (top_k - ids.size) * float(shares[-1])
            else:
                rest = rest_of.after(seen, best)
            most = math.exp(min(0.0, float(scaled[looked[-1]]) - best))
            drawn = _certain_draw(ids, shares, rest if token_allowed is None else (0.0, rest[1]), most, draw, **limits)
            if drawn is not None:
                return drawn
    if not ids.size:
        return None
    rest, most = rest_of.at_the_end(best)
    if top_k:
        rest = 0.0, (top_k - ids.size) * most
    return _certain_draw(ids, shares, rest if token_allowed is None else (0.0, rest[1]), most, draw, **limits, last=True)


def _certain_draw(
    ids, shares, rest: tuple[float, float], most: float, draw: float, *, top_p: float, min_p: float, last: bool = False,
) -> DrawnToken | None:
    """The drawn token, if it is the same for the least and the largest weight that the ``rest`` after ``shares`` can have.

    A token in the rest weighs ``most`` at most. Its probability may stay unknown if this is the ``last`` chance to draw.
    """

    sums = np.cumsum(shares)
    totals = tuple(float(sums[-1]) + part for part in rest)
    likely = int(np.count_nonzero(shares >= shares[0] * min_p))
    ends = likely < ids.size or most < shares[0] * min_p or rest[1] == 0.0  # Then no later token passes ``min_p``.
    keeps = {min(int(np.searchsorted(sums, top_p * total, side="left")) + 1, likely if ends else ids.size + 1)
             for total in totals} if top_p < 1.0 else {likely if ends else ids.size + 1}
    if rest[1] == 0.0:
        keeps = {min(*keeps, ids.size)}
    if max(keeps) <= ids.size and (len(keeps) == 1 or last):  # More tokens that may be drawn can only move the draw to later ones.
        places = {min(int(np.searchsorted(sums[:keep], draw * float(sums[keep - 1]), side="right")), keep - 1) for keep in keeps}
        if len(places) == 1:
            place, keep, kept = places.pop(), min(keeps), float(sums[min(keeps) - 1])
            known = float(sums[max(keeps) - 1]) - kept <= 1e-3 * kept
            return DrawnToken(int(ids[place]), float(shares[place]) / kept if known else None, ids[:keep], shares[:keep] / kept)
    if top_p < 1.0 or min_p > 0.0:
        return None
    place, other = (int(np.searchsorted(sums, draw * total, side="right")) for total in totals)
    if place != other or place >= ids.size:
        return None
    known = totals[1] - totals[0] <= 1e-3 * totals[1]
    return DrawnToken(int(ids[place]), float(shares[place]) / totals[1] if known else None, ids, shares / totals[1])


def _likeliest_first(values: np.ndarray, best: float) -> Iterable[np.ndarray]:
    """Groups of tokens from the highest value down, the lower id first where values are equal."""

    above = math.inf
    for margin in (4.0, 12.0, math.inf):
        least = best - margin
        group = np.flatnonzero((values >= least) & (values < above) if least > -math.inf else
                               (values < above) & (values > -math.inf))
        count = 1024
        while group.size:
            here = values[group]
            first = np.ones(group.size, bool)
            if group.size > 4 * count:  # Sort about ``count`` of them first, later more. A sample says where they end.
                sample = here[::group.size // 4096]
                rank = sample.size - max(4, sample.size * count // group.size)
                first = here >= np.partition(sample, rank)[rank]
            yield group[first][np.lexsort((group[first], -here[first]))]
            group, count = group[~first], count * 2
        above = least


def constraint_skips_token_text(params: Any, state: Any, token_id: int) -> bool:
    """Whether the text observation skips this token for a constrained request.

    An EOS token is not part of the constrained document, so the autoregressive
    route observes no text for it. The speculative route has to apply the same
    rule at commit time, where the selection that set the skip flag happened on a
    private clone; both read this one predicate so they cannot drift.
    """

    return _constraint_active_for(state) and _is_eos_token(params, token_id)


def _constraint_active_for(state: Any) -> bool:
    return (
        getattr(state, "_json_object_constraint", None) is not None
        or getattr(state, "tool_call_constraint_state", None) is not None
    )


def _is_eos_token(params: Any, token_id: int) -> bool:
    eos_token_id = getattr(params, "eos_token_id", None)
    return (
        eos_token_id is not None
        and not bool(getattr(params, "ignore_eos", False))
        and int(token_id) == int(eos_token_id)
    )


def _append_unique(values: tuple[str, ...], value: str) -> tuple[str, ...]:
    return values if value in values else (*values, value)


def _apply_logit_bias(logits: np.ndarray, pairs: tuple[tuple[int, float], ...]) -> None:
    vocab = int(logits.size)
    for token_id, bias in pairs:
        if token_id >= vocab:
            raise ValueError(f"logit_bias token id {token_id} is outside vocab size {vocab}")
        logits[token_id] += float(bias)


def _apply_history_penalties(logits: np.ndarray, params: Any, state: RowSamplingState) -> None:
    repetition_penalty = float(getattr(params, "repetition_penalty", 1.0))
    presence_penalty = float(getattr(params, "presence_penalty", 0.0))
    frequency_penalty = float(getattr(params, "frequency_penalty", 0.0))
    # Neutral penalties touch no logit; skip the O(prompt + generated) history
    # count, which costs ~11 ms per token at a 126K prompt.
    if repetition_penalty == 1.0 and presence_penalty == 0.0 and frequency_penalty == 0.0:
        return
    counts = state.history_counts()
    if not counts:
        return
    vocab = int(logits.size)
    # Vectorized over the unique in-vocab history tokens (the per-token Python
    # loop was O(unique) interpreter overhead). The element-wise op order matches
    # the scalar path exactly: repetition (sign-dependent mul/div), then presence
    # subtract, then frequency*count subtract, each in the logits dtype.
    all_ids = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    in_vocab = (all_ids >= 0) & (all_ids < vocab)
    ids = all_ids[in_vocab]
    if ids.size == 0:
        return
    vals = logits[ids]
    if repetition_penalty != 1.0:
        negative = vals < 0.0
        vals[negative] *= repetition_penalty
        vals[~negative] /= repetition_penalty
    if presence_penalty != 0.0:
        vals -= presence_penalty
    if frequency_penalty != 0.0:
        # counts.values() iterates in the same order as counts.keys(); the same
        # mask keeps ids and counts aligned. Cast the frequency term to the logits
        # dtype before subtracting, matching the scalar path's value-based cast of
        # the Python float (a float32 array -= a float64 array rounds differently).
        all_counts = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        vals -= (frequency_penalty * all_counts[in_vocab]).astype(vals.dtype)
    logits[ids] = vals


def _apply_suppression_processors(logits: np.ndarray, params: Any, state: RowSamplingState) -> None:
    vocab = int(logits.size)
    for token_id in _suppress_token_ids(params):
        if token_id >= vocab:
            raise ValueError(f"suppress_token_ids token id {token_id} is outside vocab size {vocab}")
        logits[token_id] = -np.inf
    min_tokens = int(getattr(params, "min_tokens", 0))
    eos_token_id = getattr(params, "eos_token_id", None)
    if min_tokens > 0 and eos_token_id is not None and int(state.step_index) < min_tokens:
        token_id = int(eos_token_id)
        if token_id >= vocab:
            raise ValueError(f"eos_token_id {token_id} is outside vocab size {vocab}")
        logits[token_id] = -np.inf


def _apply_thinking_budget_eos_suppression(logits: np.ndarray, params: Any, state: RowSamplingState) -> bool:
    budget = state.thinking_budget
    eos_token_id = getattr(params, "eos_token_id", None)
    if budget is None or not budget.eos_suppression_active or budget.forced_tokens or eos_token_id is None:
        return False
    token_id = int(eos_token_id)
    if token_id < 0 or token_id >= int(logits.size):
        raise ValueError(f"eos_token_id {token_id} is outside vocab size {logits.size}")
    logits[token_id] = -np.inf
    return True


def _apply_json_object_eos_suppression(logits: np.ndarray, params: Any, state: RowSamplingState) -> bool:
    if not bool(getattr(params, "json_object_close_forcing", False)):
        return False
    constraint = state._json_object_constraint
    eos_token_id = getattr(params, "eos_token_id", None)
    if constraint is None or constraint.syntax_complete or constraint.invalid or state.forced_tokens_pending or eos_token_id is None:
        return False
    token_id = int(eos_token_id)
    if token_id < 0 or token_id >= int(logits.size):
        raise ValueError(f"eos_token_id {token_id} is outside vocab size {logits.size}")
    logits[token_id] = -np.inf
    return True


def _apply_thinking_budget_soft_close_bias(logits: np.ndarray, state: RowSamplingState) -> bool:
    budget = state.thinking_budget
    if budget is None or budget.soft_close_bias is None or budget.forced_tokens:
        return False
    if not budget.close_sequence:
        return False
    token_id = int(budget.close_sequence[0])
    if token_id < 0 or token_id >= int(logits.size):
        raise ValueError(f"thinking close token id {token_id} is outside vocab size {logits.size}")
    if np.isfinite(logits[token_id]):
        logits[token_id] += float(budget.soft_close_bias)
    return True


def _argmax_lower_id(values: np.ndarray) -> int:
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("no finite logits remain after processing")
    return int(np.argmax(values))


def _constraint_candidate_ids(
    values: np.ndarray,
    token_allowed: Callable[[int], bool],
    *,
    limit: int,
) -> np.ndarray:
    """The best tokens that a rule allows, or all of them if ``limit`` is 0."""

    selected: list[int] = []
    best = float(np.max(values, initial=-math.inf))
    if math.isfinite(best):
        for group in _likeliest_first(values, best):
            for token in group:
                if token_allowed(int(token)):
                    selected.append(int(token))
                    if len(selected) == limit:
                        return np.asarray(selected, dtype=np.int64)
    return np.asarray(selected, dtype=np.int64)


def _constraint_logits_view(
    values: np.ndarray,
    token_allowed: Callable[[int], bool],
) -> np.ndarray:
    constrained = values.copy()
    for raw_token_id in np.flatnonzero(np.isfinite(constrained)):
        token_id = int(raw_token_id)
        if not token_allowed(token_id):
            constrained[token_id] = -np.inf
    return constrained


def _top_k_candidate_ids(values: np.ndarray, top_k: int) -> np.ndarray:
    finite_ids = np.flatnonzero(np.isfinite(values)).astype(np.int64, copy=False)
    if finite_ids.size == 0:
        return finite_ids
    scores = values[finite_ids]
    if np.all(scores[:-1] >= scores[1:]):
        # IDs already ascend, so descending inputs (including uniform rows)
        # already satisfy the complete score/lower-ID order.
        sorted_ids = finite_ids
    elif values.size > np.iinfo(np.uint32).max:
        # The packed tie keys below reserve 32 bits each for group and ID.
        sorted_ids = finite_ids[np.argsort(-scores, kind="stable")]
    else:
        order = np.argsort(-scores)
        sorted_ids = finite_ids[order]
        ordered_scores = scores[order]
        ties = ordered_scores[:-1] == ordered_scores[1:]
        if np.any(ties):
            # The fast numeric sort need not be stable. Repair only equal-score
            # groups with unique integer (group, token-ID) keys; this preserves
            # ties at a top-k boundary without a second full floating-point sort.
            members = np.empty(sorted_ids.size, dtype=np.bool_)
            members[0] = False
            members[1:] = ties
            members[:-1] |= ties
            positions = np.flatnonzero(members)
            groups = np.cumsum(np.r_[True, ~ties], dtype=np.uint64)
            keys = (groups[positions] << np.uint64(32)) | sorted_ids[positions].astype(np.uint64)
            sorted_ids[positions] = sorted_ids[positions][np.argsort(keys)]
    if top_k > 0:
        return sorted_ids[: min(top_k, sorted_ids.size)]
    return sorted_ids


def _best_positions(ids: np.ndarray, scores: np.ndarray, limit: int) -> np.ndarray:
    """Where the ``limit`` highest scores are, in order. The lower ID goes first among equal scores."""

    limit = max(0, min(int(limit), scores.size))
    places = np.arange(scores.size)
    if 0 < limit < scores.size:
        places = np.flatnonzero(scores >= np.partition(scores, -limit)[-limit])
    return places[np.lexsort((ids[places], -scores[places]))[:limit]] if limit else places[:0]


def _logprob_summary(
    logits: np.ndarray,
    token_id: int,
    top_logprobs: int,
) -> tuple[float, tuple[tuple[int, float], ...]]:
    finite_ids = np.flatnonzero(np.isfinite(logits)).astype(np.int64, copy=False)
    if finite_ids.size == 0:
        raise ValueError("no finite logits remain after processing")
    values = logits[finite_ids]
    # Stay in log space: a finite tail logit can have exp(logprob) == 0 in
    # float64, especially for forced tokens. Clamping would invent probability.
    shifted = values - np.max(values)
    logprobs = shifted - np.log(np.exp(shifted).sum())
    token_positions = np.flatnonzero(finite_ids == int(token_id))
    if token_positions.size == 0:
        raise ValueError("selected token has no finite logit")
    order = _best_positions(finite_ids, values, top_logprobs)
    pairs = tuple((int(finite_ids[i]), float(logprobs[i])) for i in order)
    return float(logprobs[int(token_positions[0])]), pairs


def _top_logprob_pairs(
    token_ids: np.ndarray,
    probs: np.ndarray,
    limit: int,
) -> tuple[tuple[int, float], ...]:
    pairs: list[tuple[int, float]] = []
    for index in _best_positions(token_ids, probs, limit):
        probability = float(probs[int(index)])
        if probability <= 0.0 or not math.isfinite(probability):
            continue
        pairs.append((int(token_ids[int(index)]), float(math.log(probability))))
    return tuple(pairs)


def _softmax(values: np.ndarray) -> np.ndarray:
    max_value = float(np.max(values))
    shifted = values - max_value
    exp = np.exp(shifted, dtype=np.float64)
    total = float(exp.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("softmax probabilities are not normalizable")
    return exp / total


def _apply_probability_filters(
    token_ids: np.ndarray,
    probs: np.ndarray,
    *,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Softmax normally preserves the preceding logit sort. Check the complete
    # probability/lower-ID order: rounding can create new probability ties, so
    # merely assuming logit order would change the retained support and RNG map.
    ordered = np.all(
        (probs[:-1] > probs[1:])
        | ((probs[:-1] == probs[1:]) & (token_ids[:-1] <= token_ids[1:]))
    )
    if ordered:
        # Preserve the sort's independent output ownership as well as values.
        sorted_ids = token_ids.copy()
        sorted_probs = probs.copy()
    elif np.any(probs[:-1] < probs[1:]) or int(token_ids.max()) > np.iinfo(np.uint32).max:
        # Non-monotonic input, or IDs too wide for the packed tie keys: keep
        # the full general sort.
        order = np.lexsort((token_ids, -probs))
        sorted_ids = token_ids[order]
        sorted_probs = probs[order]
    else:
        # Softmax is monotonic, so a broken order here is only new
        # equal-probability groups (float32 shift rounding in _softmax) whose
        # IDs are not ascending. Repair just those groups to lower-ID order:
        # bit-identical to the full lexsort without re-sorting the vocabulary.
        sorted_ids = token_ids.copy()
        sorted_probs = probs.copy()
        ties = sorted_probs[:-1] == sorted_probs[1:]
        if np.any(ties):
            members = np.empty(sorted_ids.size, dtype=np.bool_)
            members[0] = False
            members[1:] = ties
            members[:-1] |= ties
            positions = np.flatnonzero(members)
            groups = np.cumsum(np.r_[True, ~ties], dtype=np.uint64)
            keys = (groups[positions] << np.uint64(32)) | sorted_ids[positions].astype(np.uint64)
            sorted_ids[positions] = sorted_ids[positions][np.argsort(keys)]
        if not np.all(
            (sorted_probs[:-1] > sorted_probs[1:])
            | ((sorted_probs[:-1] == sorted_probs[1:]) & (sorted_ids[:-1] <= sorted_ids[1:]))
        ):
            # Safety net for inputs the monotonic assumption does not cover
            # (e.g. NaN probabilities): fall back to the general sort.
            order = np.lexsort((token_ids, -probs))
            sorted_ids = token_ids[order]
            sorted_probs = probs[order]
    if sorted_ids.size == 0:
        return sorted_ids, sorted_probs

    if top_p < 1.0:
        if top_p <= 0.0:
            keep_count = 1
        else:
            keep_count = int(np.searchsorted(np.cumsum(sorted_probs), top_p, side="left")) + 1
            keep_count = max(1, min(keep_count, sorted_ids.size))
        sorted_ids = sorted_ids[:keep_count]
        sorted_probs = sorted_probs[:keep_count]

    if min_p > 0.0:
        threshold = float(probs.max()) * min_p
        mask = sorted_probs >= threshold
        if np.any(mask):
            sorted_ids = sorted_ids[mask]
            sorted_probs = sorted_probs[mask]
        else:
            sorted_ids = sorted_ids[:1]
            sorted_probs = sorted_probs[:1]

    return sorted_ids.astype(np.int64, copy=False), sorted_probs.astype(np.float64, copy=False)


__all__ = [
    "RowSamplingState",
    "ForcedTokenQueue",
    "JsonObjectConstraintState",
    "SampleResult",
    "SamplerPlan",
    "SamplingMode",
    "ToolCallConstraintSpec",
    "ToolCallConstraintState",
    "NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES",
    "SPECULATIVE_MTP_INCOMPATIBLE_FIELDS",
    "SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS",
    "active_processor_names",
    "clone_thinking_budget_state",
    "derive_row_seed",
    "normalize_logit_bias_pairs",
    "normalize_stop_token_sequences",
    "plan_sampler",
    "row_sampling_state",
    "row_seed_for_index",
    "sampler_fast_path_blockers",
    "select_token",
    "speculative_mtp_sampling_blockers",
    "thinking_budget_active",
    "thinking_budget_state_from_params",
    "supports_native_gpu_sampling",
    "supports_speculative_mtp_sampling",
    "validate_sampling_params",
]
