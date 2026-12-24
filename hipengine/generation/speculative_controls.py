"""Which request controls a speculative provider honors, decided in one place.

A provider declares a ``ControlSupport`` once. Its own request check, its published
capabilities and the server's admission all read that declaration, so a control is
either honored or refused by name; none of them keeps a second list.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hipengine.generation.sampling import speculative_mtp_sampling_blockers

# Applied to verified tokens after selection, so raw target argmax can honor them.
FINISH_RULE_CONTROLS = ("ignore_eos", "eos_token_id", "stop_token_ids", "stop_token_sequences")
SESSION_CONTROL = "resident_session_key"

# Every control that changes a request's output or where its state is kept. The
# values are the ``GenerationRequest`` fields that make up the control.
CONTROL_FIELDS: Mapping[str, tuple[str, ...]] = {
    "temperature": ("temperature",),
    # These only matter to a random draw.
    "seed": ("seed",),
    "row_seeds": ("row_seeds",),
    "top_p": ("top_p",),
    "top_k": ("top_k",),
    "min_p": ("min_p",),
    "logit_bias": ("logit_bias",),
    "repetition_penalty": ("repetition_penalty",),
    "presence_penalty": ("presence_penalty",),
    "frequency_penalty": ("frequency_penalty",),
    "suppress_token_ids": ("suppress_token_ids",),
    "min_tokens": ("min_tokens",),
    "ignore_eos": ("ignore_eos",),
    "eos_token_id": ("eos_token_id",),
    "stop_token_ids": ("stop_token_ids",),
    "stop_token_sequences": ("stop_token_sequences",),
    "logprobs": ("logprobs",),
    "top_logprobs": ("top_logprobs",),
    "thinking_budget": (
        "thinking_close_token_ids", "thinking_hard_token_cap", "thinking_soft_close_window"),
    "forced_tokens_pending": ("forced_tokens_pending", "forced_token_reason"),
    "post_thinking_forced_tokens_pending": (
        "post_thinking_forced_tokens_pending", "post_thinking_forced_token_reason"),
    "force_sequence_completion_token_sequences": (
        "force_sequence_completion_token_sequences", "force_sequence_completion_reason"),
    "json_object_close_forcing": ("json_object_close_forcing",),
    "tool_call_constraint": ("tool_call_constraint",),
    "grammar": ("grammar",),
    SESSION_CONTROL: ("resident_session_key", "resident_session_cache_action"),
}
# Inputs, storage and lifetime. Other checks own these.
NON_CONTROL_FIELDS = frozenset({
    "prompts", "max_tokens", "kv_storage", "kv_scale_dtype", "kv_scale_granularity",
    "deadline_at", "cancellation_token", "speculative_mtp_static_eligibility",
    "speculative_mtp_automatic",
})


def requested_controls(params: Any) -> tuple[str, ...]:
    """Name the controls ``params`` asks for that raw greedy decoding would ignore."""

    names = list(speculative_mtp_sampling_blockers(params))
    if float(getattr(params, "temperature", 0.0)) > 0.0:
        # Greedy decoding draws nothing and takes the best token, which no filter removes.
        if getattr(params, "seed", None) is not None:
            names.append("seed")
        if getattr(params, "row_seeds", ()):
            names.append("row_seeds")
        names.extend(
            name for name, neutral in (("top_p", 1.0), ("top_k", 0), ("min_p", 0.0))
            if getattr(params, name, neutral) != neutral)
    if getattr(params, SESSION_CONTROL, None):
        names.append(SESSION_CONTROL)
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True)
class ControlSupport:
    """The controls one provider honors.

    ``processed`` means the provider selects tokens from the target's processed
    distribution. A provider without it emits raw target argmax and can declare
    only what does not change a selection.
    """

    fields: tuple[str, ...]
    processed: bool = False

    def __post_init__(self) -> None:
        unknown = set(self.fields) - set(CONTROL_FIELDS)
        if unknown:
            raise ValueError(f"unknown request controls: {', '.join(sorted(unknown))}")
        selecting = set(self.fields) - set(FINISH_RULE_CONTROLS) - {SESSION_CONTROL}
        if selecting and not self.processed:
            raise ValueError(
                "raw target argmax cannot honor: " + ", ".join(sorted(selecting)))

    def unsupported(self, params: Any) -> tuple[str, ...]:
        """Name the requested controls this provider would ignore."""

        return tuple(name for name in requested_controls(params) if name not in self.fields)

    def require(self, params: Any, *, provider: str) -> None:
        """Refuse a request this provider cannot serve exactly, naming why."""

        if missing := self.unsupported(params):
            raise NotImplementedError(f"{provider} does not implement: " + ", ".join(missing))

    def as_capabilities(self) -> dict[str, Any]:
        """Return the two published capability keys that describe this declaration."""

        return {
            "processed_target_verification": self.processed,
            "supported_sampling_fields": list(self.fields),
        }

    @classmethod
    def from_capabilities(
        cls, capabilities: Mapping[str, Any], *, undeclared: "ControlSupport",
    ) -> "ControlSupport":
        """Read a published declaration; a provider without one gets ``undeclared``.

        Published data can come from outside this registry. Unknown names, and
        selection controls without processed verification, are dropped rather
        than trusted: neither the flag nor the list alone lifts a guard.
        """

        processed = capabilities.get("processed_target_verification") is True
        fields = capabilities.get("supported_sampling_fields")
        if not isinstance(fields, (list, tuple)):
            return cls((), processed=True) if processed else undeclared
        known = CONTROL_FIELDS if processed else {*FINISH_RULE_CONTROLS, SESSION_CONTROL}
        return cls(tuple(name for name in fields if name in known), processed=processed)


# Everything ``select_token`` and the shared finish rule apply. ``grammar`` has its
# own engine and is declared separately.
TARGET_DISTRIBUTION_CONTROLS = (
    "temperature", "top_k", "top_p", "min_p", "seed", "row_seeds",
    "logit_bias", "repetition_penalty", "presence_penalty",
    "frequency_penalty", "suppress_token_ids", "ignore_eos",
    "logprobs", "top_logprobs", "stop_token_ids", "stop_token_sequences",
    "min_tokens", "eos_token_id", "thinking_budget",
    "forced_tokens_pending", "post_thinking_forced_tokens_pending",
    "force_sequence_completion_token_sequences", "json_object_close_forcing",
    "tool_call_constraint",
)
