"""Names and limits of request options, shared by validation and capability reports."""

from __future__ import annotations

from hipengine.chat.reasoning import REASONING_OFF_VALUES, REASONING_ON_VALUES


_LOGPROB_OMISSION_REASON = "backend_omitted_logprob"
_PROMPT_LOGPROB_OMISSION_REASON = "prompt_logprob_unavailable"
_SESSION_COMMIT_MODES = (
    "append_none",
    "append_prompt_only",
    "append_visible_only",
    "append_all",
)
_SESSION_STATEFUL_DEFAULT_COMMIT = "append_visible_only"
_SESSION_CONTEXT_OVERFLOW_POLICIES = (
    "reject",
    "auto_clear_transient",
    "new_session",
    "truncate_oldest_visible",
)
_SESSION_CONTEXT_OVERFLOW_POLICY_ALIASES = {"fail": "reject"}
_SESSION_ALLOWED_STATEFUL_KEYS = frozenset({"id", "commit", "context_overflow_policy"})
_SESSION_UNSAFE_VISIBLE_REASONS = frozenset(
    {
        "length",
        "cancelled",
        "deadline_exceeded",
        "invalid_tool_call",
        "schema_violation",
        "tool_required_not_satisfied",
    }
)
_CONTINUATION_INELIGIBLE_WHEN = (
    "non_length_finish",
    "length_phase_not_answer_or_structured",
    "stream",
    "n_not_1",
    "logprobs",
    "completion_echo",
    "non_deterministic_sampling",
    "logit_processors",
    "stop",
    "chat_tools",
    "thinking_budget_controls",
    "session_id_without_commit",
)
_CONTINUATION_UNSUPPORTED_RESUME_FIELDS = (
    "prompt",
    "messages",
    "stream",
    "n",
    "logprobs",
    "echo",
    "temperature",
    "logit_bias",
    "suppress_token_ids",
    "min_tokens",
    "ignore_eos",
    "stop",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_patch",
    "guided_diff",
    "reasoning_effort",
    "max_think_tokens",
    "min_answer_tokens",
    "hard_think_cap",
    "soft_close_window",
    "hard_close_message",
    "hard_close_sequence",
    "thinking_token_budget",
    "chat_template_kwargs",
    "thinking",
    "reasoning",
)
_TOOL_RESULT_VALIDATION_FAILURE_REASONS = (
    "invalid_tool_call",
    "tool_required_not_satisfied",
    "schema_violation",
)
_INVALID_TOOL_CALL_ERROR_MODES = ("finish_details", "hard_error")
_STRUCTURED_OUTPUT_RESULT_VALIDATION_FAILURE_REASONS = ("schema_violation",)
_AGENTIC_REPLAY_FAILURE_REASONS = frozenset(
    (
        *_TOOL_RESULT_VALIDATION_FAILURE_REASONS,
        *_STRUCTURED_OUTPUT_RESULT_VALIDATION_FAILURE_REASONS,
    )
)
_GENERATION_SCHEDULER_FAIRNESS_POLICY = "fifo_compatible_sampling_key"
_UNSUPPORTED_GRAMMAR_FIELDS = (
    "grammar",
    "guided_grammar",
    "guided_decoding_backend",
)
_GUIDED_JSON_FIELD = "guided_json"
_GUIDED_REGEX_FIELD = "guided_regex"
_GUIDED_CHOICE_FIELD = "guided_choice"
_GUIDED_PATCH_FIELDS = ("guided_patch", "guided_diff")
_GUIDED_PATCH_FORMATS = ("unified_diff",)
_GUIDED_PATCH_FENCED_POLICIES = ("optional", "required", "forbidden")
_GUIDED_PATCH_FENCE_LABELS = ("diff", "patch")
_THINKING_EFFORT_DEFAULTS: dict[str, dict[str, int]] = {
    "minimal": {"hard_think_cap": 256, "soft_close_window": 64, "min_answer_tokens": 256},
    "low": {"hard_think_cap": 512, "soft_close_window": 128, "min_answer_tokens": 512},
    "medium": {"hard_think_cap": 4096, "soft_close_window": 512, "min_answer_tokens": 1024},
    "high": {"hard_think_cap": 16384, "soft_close_window": 1024, "min_answer_tokens": 2048},
    "xhigh": {"hard_think_cap": 32768, "soft_close_window": 2048, "min_answer_tokens": 4096},
    "max": {"hard_think_cap": 32768, "soft_close_window": 2048, "min_answer_tokens": 4096},
}
_BINARY_ON_BUDGET_EFFORT = "high"


def _budget_effort_name(level: str | None, requested: str | None) -> str | None:
    """Host-budget table key for a resolved level and the name that was asked for.

    A binary template resolves every level to "on"; its budget then follows the
    requested name ("low" keeps the low budget), and a bare on alias ("on",
    "enable", "enabled", "true") takes the binary-on budget.
    """
    if level not in (None, "on", "off"):
        return level
    if requested is None:
        return None
    name = requested.strip().lower()
    if name in REASONING_OFF_VALUES:
        return None
    if name in REASONING_ON_VALUES:
        return _BINARY_ON_BUDGET_EFFORT
    return name
