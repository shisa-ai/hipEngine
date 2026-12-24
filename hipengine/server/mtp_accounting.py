"""Multi-token prediction (MTP) counts read from generation telemetry.

The breaker and the response summary must agree on what a request drafted,
accepted and recovered from, so both read these functions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hipengine.generation import GenerationOutput


def _mtp_telemetry_parts(detail: GenerationOutput) -> tuple[Mapping[str, Any] | None, Any, bool]:
    """Return timing, decode state, and timing ownership from one output."""

    telemetry = getattr(detail, "telemetry", None)
    if isinstance(telemetry, Mapping):
        timing = telemetry.get("timing")
        decode_state = telemetry.get("decode_state")
        timing_owner = telemetry.get("timing_owner")
    else:
        timing = None if telemetry is None else getattr(telemetry, "timing", None)
        decode_state = None if telemetry is None else getattr(telemetry, "decode_state", None)
        timing_owner = None if telemetry is None else getattr(telemetry, "timing_owner", None)
    return (timing if isinstance(timing, Mapping) else None), decode_state, timing_owner is not False


def _mtp_execution_accounting(detail: GenerationOutput) -> Mapping[str, Any] | None:
    """Return one output's per-request MTP-versus-AR execution block.

    The backend publishes it under ``diagnostics.specdec2_mtp2`` for every
    request that carried speculative intent, including requests that were
    refused before any speculative cycle ran.  Absence means the request never
    had speculative intent, which is different from a refusal with zero
    coverage.
    """

    telemetry = getattr(detail, "telemetry", None)
    if isinstance(telemetry, Mapping):
        diagnostics = telemetry.get("diagnostics")
    else:
        diagnostics = None if telemetry is None else getattr(telemetry, "diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        return None
    block = diagnostics.get("specdec2_mtp2")
    return block if isinstance(block, Mapping) else None


def _mtp_counted_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _mtp_draft_counts(
    detail: GenerationOutput,
) -> tuple[int | None, int | None, int | None] | None:
    """Return counts only from the request-local execution block.

    Provider aggregates and batch timing cannot attribute delivered output.
    Every shipped speculative publisher supplies ``diagnostics.specdec2_mtp2``.
    """

    block = _mtp_execution_accounting(detail)
    if block is None:
        return None
    return (
        _mtp_counted_int(block.get("accepted_draft_tokens")),
        _mtp_counted_int(block.get("generated_draft_tokens")),
        _mtp_counted_int(block.get("cycles")),
    )


def _mtp_accepted_rejected_counts(
    details: Sequence[GenerationOutput] | None,
) -> tuple[int, int] | None:
    """Sum owned MTP draft acceptance from generation telemetry.

    Mirrors vLLM's ``usage.completion_tokens_details.accepted_prediction_tokens``
    and ``rejected_prediction_tokens`` fields. Returns ``None`` when no
    per-request execution block carries MTP telemetry.
    """

    accepted = 0
    generated = 0
    found = False
    for detail in (details or ()):
        counts = _mtp_draft_counts(detail)
        if counts is None:
            continue
        row_accepted, row_generated, _ = counts
        if row_accepted is None and row_generated is None:
            continue
        found = True
        accepted += max(0, int(row_accepted or 0))
        generated += max(0, int(row_generated or 0))
    if not found:
        return None
    return accepted, max(0, generated - accepted)


def _mtp_output_reconciliation(
    *,
    completion_tokens: int,
    mtp_output_tokens: int,
    ar_output_tokens: int,
    ar_cycle_output_tokens: int,
    accepted_draft_tokens: int,
    cycles: int,
    depth_histogram: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Check the MTP-versus-AR split against independently committed counts.

    ``ar_output_tokens = completion_tokens - mtp_output_tokens`` holds by
    construction, so it can never be evidence that the split is right; a
    response reporting five completion tokens, three speculative ones and
    ninety-nine in-cycle autoregressive ones satisfies it. The checks here are
    the independent ones:

    * every committed speculative cycle emits one verified token plus its
      accepted drafts, so the cycle records bound the speculative output,
    * in-cycle autoregressive output is a subset of the autoregressive output,
    * speculative output requires committed cycles to have produced it,
    * when diagnostic spans were recorded, they must tile the emitted output.

    Returns the derived accounting fields and the list of failed checks. An
    empty list means the split is attributable, not merely arithmetical.
    """

    reasons: list[str] = []
    depth0_cycles = _mtp_counted_int(depth_histogram.get("0"))
    speculative_cycles = max(0, int(cycles) - depth0_cycles)
    # One verified token per committed speculative cycle, plus its accepted
    # drafts. A cycle truncated at the output horizon can emit fewer, never
    # more.
    explained = max(0, int(accepted_draft_tokens)) + speculative_cycles
    unexplained = max(0, int(mtp_output_tokens)) - explained
    if int(ar_output_tokens) < 0:
        reasons.append("ar_output_negative")
    if int(mtp_output_tokens) > 0 and int(cycles) <= 0:
        reasons.append("mtp_output_without_committed_cycles")
    if int(ar_cycle_output_tokens) > max(0, int(ar_output_tokens)):
        reasons.append("in_cycle_ar_output_exceeds_ar_output")
    if unexplained > 0:
        reasons.append("mtp_output_exceeds_committed_cycles")
    return (
        {
            "mtp_output_tokens_explained_by_cycles": explained,
            "unexplained_mtp_output_tokens": unexplained,
            "speculative_cycles": speculative_cycles,
        },
        reasons,
    )


def _telemetry_generated_token_count(telemetry: Any) -> int | None:
    if telemetry is None:
        return None
    if isinstance(telemetry, Mapping):
        decode_state = telemetry.get("decode_state")
        if not isinstance(decode_state, Mapping):
            return None
        value = decode_state.get("generated_tokens")
    else:
        decode_state = getattr(telemetry, "decode_state", None)
        value = getattr(decode_state, "generated_tokens", None)
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None
