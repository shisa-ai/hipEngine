"""What the server tells clients about speculation.

Capability blocks describe the loaded server. ``_mtp_response_summary``
describes what one request actually did.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from hipengine.generation import (
    GenerationOutput,
    SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS,
    SPECULATIVE_MTP_INCOMPATIBLE_FIELDS,
)
from hipengine.generation.speculative_controls import SESSION_CONTROL
from hipengine.server.config import ServerConfig
from hipengine.server.engine_probes import (
    _configured_provider_is_loaded,
    _engine_speculative_capabilities,
    _engine_speculative_mtp_serving_capability,
    _engine_supports_speculative_mtp,
    _engine_supports_speculative_streaming,
    _provider_is_automatic,
    _provider_control_support,
)
from hipengine.server.mtp_accounting import (
    _mtp_counted_int,
    _mtp_execution_accounting,
    _mtp_output_reconciliation,
    _mtp_telemetry_parts,
    _telemetry_generated_token_count,
)
from hipengine.server.speculation_intent import _resolve_mtp_thinking_policy
from hipengine.server.speculation_routing import (
    _MTPDispatch,
    _SPECULATIVE_MTP_AUTO_REJECTION_REASON,
    _SPECULATIVE_MTP_BATCH_ROUTE,
    _SPECULATIVE_MTP_DEFAULT_ROUTE,
    _candidate_budget_resolution,
    _effective_speculative_candidate_budget,
)
from hipengine.speculative.accounting import span_accounting
from hipengine.speculative.policy import DEFAULT_AUTO_DEPTH_POLICY



_SPECULATIVE_MTP_AUTO_EVIDENCE = (
    "benchmarks/results/2026-08-26-gfx1151-specdec2-perf-p9-fixed-policy.json"
)


def _speculative_mtp_capability(config: ServerConfig, *, engine: Any | None = None) -> dict[str, Any]:
    engine_supported = _engine_supports_speculative_mtp(engine)
    configured_mode = str(config.speculative_mtp_serving)
    serving_route = configured_mode != "off" and engine_supported
    serving_plan = (
        _engine_speculative_mtp_serving_capability(engine)
        if serving_route
        else None
    )
    automatic_promoted = bool(
        serving_plan is not None
        and serving_plan.get("admitted")
        and serving_plan.get("automatic_eligible")
    )
    payload = {
        "serving_route": bool(serving_route),
        "configured_policy": configured_mode,
        "engine_supported": bool(engine_supported),
        "model_has_mtp_tensors": bool(engine_supported),
        "certified_default_scopes": (
            [deepcopy(serving_plan)] if automatic_promoted else []
        ),
        "automatic_route_promoted": automatic_promoted,
        "sampling_compatible": bool(serving_route),
        "compatibility_guard": "supports_speculative_mtp_sampling",
        "allowed_execution_modes": sorted(
            {"greedy_fast", *(
                str(mode) for mode in getattr(engine, "speculative_mtp_sampling_modes", ())
            )}
        ),
        "incompatible_fields": list(SPECULATIVE_MTP_INCOMPATIBLE_FIELDS),
        "incompatible_conditions": dict(SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS),
        "thinking_policy": str(config.speculative_mtp_thinking),
        "thinking_policy_resolved": _resolve_mtp_thinking_policy(
            str(config.speculative_mtp_thinking), engine
        ),
        "processed_target_verification": False,
        "candidate_budget": _candidate_budget_resolution(config, engine=engine),
        "context_window": _mtp2_context_window_resolution(),    }
    if serving_plan is not None:
        payload["certified_explicit_scope"] = deepcopy(serving_plan)
    if not serving_route:
        return payload
    provider = _engine_speculative_capabilities(engine)
    support = _provider_control_support(provider)
    supported_fields = support.fields
    if support.processed and supported_fields:
        payload.update({
            "processed_target_verification": True,
            "compatibility_guard": provider.get("compatibility_guard", "provider_sampling_fields"),
            "sampling_algorithm": provider.get("sampling_algorithm"),
            "supported_sampling_fields": sorted(supported_fields),
            "allowed_execution_modes": ["greedy_fast", "processed_argmax"] + (
                ["sampled"] if "temperature" in supported_fields else []
            ),
            "incompatible_fields": [
                field for field in (*SPECULATIVE_MTP_INCOMPATIBLE_FIELDS, "grammar", SESSION_CONTROL)
                if field not in supported_fields
            ],
            "incompatible_conditions": {
                field: condition for field, condition in SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS.items()
                if field not in supported_fields
            },
        })
    default_enabled = bool(
        configured_mode in {"auto", "enabled"} and automatic_promoted
    )
    payload.update(
        {
            "policy": configured_mode,
            "request_field": "speculative_mtp",
            "default_enabled": default_enabled,
            "streaming_compatible": True,
            "batch_route": _SPECULATIVE_MTP_BATCH_ROUTE,
            "physical_concurrency": "generation2_target_frontier",
            "max_physical_target_slots": 4,
            "route_coalescing_is_physical_concurrency": True,
            "circuit_breaker": deepcopy(
                getattr(
                    engine,
                    "mtp_circuit_breaker_state",
                    {
                        "state": "closed",
                        "operator_disabled": False,
                        "operator_reason": None,
                        "threshold": 3,
                        "open_scopes": [],
                        "failures": [],
                        "transitions": [],
                        "reset_policy": "server_restart",
                    },
                )
            ),
        }
    )
    if configured_mode == "auto":
        plan_artifacts = (
            None if serving_plan is None else serving_plan.get("evidence_artifacts")
        )
        plan_evidence = (
            plan_artifacts[0]
            if isinstance(plan_artifacts, list) and plan_artifacts
            else _SPECULATIVE_MTP_AUTO_EVIDENCE
        )
        payload["auto_route"] = {
            "selected_route": (
                _SPECULATIVE_MTP_BATCH_ROUTE
                if automatic_promoted
                else _SPECULATIVE_MTP_DEFAULT_ROUTE
            ),
            "reason": (
                str(serving_plan.get("reason"))
                if automatic_promoted and serving_plan is not None
                else _SPECULATIVE_MTP_AUTO_REJECTION_REASON
            ),
            "selected_candidate_count": (
                int(serving_plan.get("selected_candidate_count", 0))
                if automatic_promoted and serving_plan is not None
                else 0
            ),
            "policy_key": (
                DEFAULT_AUTO_DEPTH_POLICY.policy_key
                if serving_plan is None
                else serving_plan.get("evidence_key")
            ),
            "policy_fingerprint": (
                DEFAULT_AUTO_DEPTH_POLICY.fingerprint
                if serving_plan is None
                else serving_plan.get("plan_fingerprint")
            ),
            "exact_default_required": True,
            "compatibility_mtp_explicit_only": not automatic_promoted,
            "evidence": plan_evidence,
        }
    return payload


def _speculative_provider_capability(
    config: ServerConfig,
    *,
    engine: Any | None = None,
) -> dict[str, Any]:
    """Describe the generic provider and whether ordinary requests use it."""

    configured = config.speculative_provider is not None
    supported = _configured_provider_is_loaded(config, engine)
    resolved_budget = _effective_speculative_candidate_budget(config, engine=engine)
    payload: dict[str, Any] = {
        "configured": bool(configured),
        "serving_route": bool(supported),
        "request_field": "speculative",
        "configured_provider": config.speculative_provider,
        "policy": "explicit_only",
        "default_enabled": False,
        "streaming_compatible": bool(
            supported and _engine_supports_speculative_streaming(engine)
        ),
        "candidate_budget": resolved_budget,
        "candidate_budget_resolution": _candidate_budget_resolution(
            config, engine=engine
        ),
        "compatibility_guard": "raw_greedy_bf16_c1",
        "processed_target_verification": False,
    }
    if not supported:
        return payload
    capabilities = _engine_speculative_capabilities(engine)
    automatic = _provider_is_automatic(engine)
    payload.update(capabilities)
    payload.update(
        {
            "configured": True,
            "serving_route": True,
            "request_field": "speculative",
            "configured_provider": config.speculative_provider,
            "policy": "automatic" if automatic else "explicit_only",
            "default_enabled": automatic,
            "streaming_compatible": _engine_supports_speculative_streaming(engine),
            "candidate_budget": resolved_budget,
            "candidate_budget_resolution": _candidate_budget_resolution(
                config, engine=engine
            ),
            "compatibility_guard": capabilities.get("compatibility_guard", "raw_greedy_bf16_c1"),
        }
    )
    return payload


def _mtp2_context_window_resolution() -> dict[str, Any]:
    """Report how the MTP adapter bounds prompt context.

    The adapter used to carry a fixed 1,023-token window whose only cause was
    that nothing had been measured past the 1,024 attention transition. Prompt
    context is not an admission axis (docs/EXECUTION-PROFILES.md section 2.9),
    so the window is gone and the adapter is bounded by the target's own
    allocated capacity instead. This block stays machine-readable so a harness
    can assert which policy is in effect rather than inferring it from rates.
    """

    return {
        "policy": "target_capacity",
        "fixed_cap": None,
        "env": None,
        "exported": None,
        "resolved": None,
        "qualified_default": None,
        "error": None,
    }


def _mtp_response_summary(
    route: str | None,
    details: Sequence[GenerationOutput] | None,
    *,
    route_decision: Mapping[str, Any] | None = None,
    mtp_dispatch: _MTPDispatch | None = None,
) -> dict[str, Any]:
    """Compact per-request effective MTP state for the hipengine extension.

    ``route`` is the realized generation route from the batch's generation
    shape (``default`` / ``speculative_mtp`` / ``speculative``); MTP usage and
    draft counts are derived from each row's backend telemetry.
    """

    accepted = 0
    generated = 0
    cycles = 0
    used = False
    accounting_seen = False
    mtp_output_tokens = 0
    ar_cycle_output_tokens = 0
    completion_tokens = 0
    depth_histogram: Counter[str] = Counter()
    fallback_reason_counts: Counter[str] = Counter()
    output_spans: list[dict[str, Any]] = []
    spans_recorded = False
    prompt_fallback_reason: str | None = None
    activation_reason: str | None = None
    provider_readiness: str | None = None
    provider_state_present: bool | None = None
    provider_decline_reason: str | None = None
    plan_group_rows: int | None = None
    plan_ar_only: bool | None = None
    plan_reason: str | None = None
    cycle_timing: Mapping[str, Any] | None = None
    first_fallback_position: int | None = None
    selected_route = "unknown" if route is None else str(route)
    for detail in (details or ()):
        timing, decode_state, _timing_owner = _mtp_telemetry_parts(detail)
        if isinstance(decode_state, Mapping):
            execution_path = decode_state.get("execution_path")
        else:
            execution_path = None if decode_state is None else getattr(decode_state, "execution_path", None)
        if execution_path and "mtp" in str(execution_path).lower():
            used = True
        generated_tokens = _telemetry_generated_token_count(
            getattr(detail, "telemetry", None)
        )
        if generated_tokens is not None:
            completion_tokens += generated_tokens
        block = _mtp_execution_accounting(detail)
        if block is not None:
            accounting_seen = True
            block_spans = block.get("output_spans")
            if isinstance(block_spans, Sequence) and not isinstance(
                block_spans, (str, bytes)
            ):
                spans_recorded = True
                output_spans.extend(
                    dict(span) for span in block_spans if isinstance(span, Mapping)
                )
            block_cycles = _mtp_counted_int(block.get("cycles"))
            block_mtp_outputs = _mtp_counted_int(block.get("mtp_output_tokens"))
            if block_cycles > 0 or block_mtp_outputs > 0:
                used = True
            mtp_output_tokens += block_mtp_outputs
            ar_cycle_output_tokens += _mtp_counted_int(
                block.get("ar_output_tokens_in_cycles")
            )
            for depth, depth_cycles in (block.get("selected_depth_histogram") or {}).items():
                depth_histogram[str(depth)] += _mtp_counted_int(depth_cycles)
            prompt_reason = block.get("prompt_fallback_reason")
            if prompt_reason is None:
                # The same admission refusal is published under both names; read
                # either so a block that reports only the explicit one still
                # makes it the primary reason instead of folding to an event.
                prompt_reason = block.get("activation_reason")
            if prompt_reason:
                fallback_reason_counts[str(prompt_reason)] += 1
                if prompt_fallback_reason is None:
                    prompt_fallback_reason = str(prompt_reason)
            # The four refusal facts are collected separately from the folded
            # ``fallback_reason`` below. Folding them is what made an engaged row
            # (one initial provider wait) and a row refused for its whole life
            # report the same reason.
            block_activation = block.get("activation_reason")
            if block_activation is not None and activation_reason is None:
                activation_reason = str(block_activation)
            block_readiness = block.get("provider_readiness")
            if block_readiness is not None and provider_readiness is None:
                provider_readiness = str(block_readiness)
            block_state_present = block.get("provider_state_present")
            if block_state_present is not None and provider_state_present is None:
                provider_state_present = bool(block_state_present)
            block_decline = block.get("provider_decline_reason")
            if block_decline is not None and provider_decline_reason is None:
                provider_decline_reason = str(block_decline)
            block_group_rows = block.get("plan_group_rows")
            if block_group_rows is not None and plan_group_rows is None:
                plan_group_rows = _mtp_counted_int(block_group_rows)
            block_ar_only = block.get("plan_ar_only")
            if block_ar_only is not None and plan_ar_only is None:
                plan_ar_only = bool(block_ar_only)
            block_plan_reason = block.get("plan_reason")
            if block_plan_reason is not None and plan_reason is None:
                plan_reason = str(block_plan_reason)
            block_cycle_timing = block.get("cycle_timing_ms")
            if isinstance(block_cycle_timing, Mapping) and cycle_timing is None:
                cycle_timing = {
                    str(name): float(value)
                    for name, value in block_cycle_timing.items()
                    if isinstance(value, (int, float))
                }
            for reason, count in (block.get("ar_step_reason_counts") or {}).items():
                fallback_reason_counts[str(reason)] += _mtp_counted_int(count)
            for reason, count in (block.get("failure_reason_counts") or {}).items():
                fallback_reason_counts[str(reason)] += _mtp_counted_int(count)
            position = block.get("first_fallback_position")
            if position is not None and first_fallback_position is None:
                first_fallback_position = _mtp_counted_int(position)
        if block is not None:
            # A zero-cycle execution block still reports request intent, but
            # contributes no drafts. Batch timing and provider aggregates do
            # not participate in per-request output attribution.
            if _mtp_counted_int(block.get("cycles")) > 0:
                accepted += _mtp_counted_int(block.get("accepted_draft_tokens"))
                generated += _mtp_counted_int(block.get("generated_draft_tokens"))
                cycles += _mtp_counted_int(block.get("cycles"))
    used = used or generated > 0
    backend_k0_fallback = (
        selected_route == _SPECULATIVE_MTP_BATCH_ROUTE and not used
    )
    resident_dynamic_mtp = bool(
        used and selected_route != _SPECULATIVE_MTP_BATCH_ROUTE
    )
    summary = {
        "effective_route": (
            _SPECULATIVE_MTP_BATCH_ROUTE
            if used
            else _SPECULATIVE_MTP_DEFAULT_ROUTE
            if backend_k0_fallback
            else selected_route
        ),
        "used": bool(used),
        "draft_tokens": generated,
        "accepted_draft_tokens": accepted,
        "rejected_draft_tokens": max(0, generated - accepted),
        "acceptance_rate": (float(accepted) / float(generated)) if generated else None,
        "draft_cycles": cycles,
    }
    if accounting_seen:
        # ``used`` only says some speculation ran. These counts say how much of
        # the emitted text came from which execution mode. The autoregressive
        # count is whatever speculation did not cover, which reconciles
        # arithmetically by construction, so ``reconciled`` is decided by the
        # independent checks below rather than by that subtraction.
        ar_output_tokens = completion_tokens - mtp_output_tokens
        derived, reconcile_reasons = _mtp_output_reconciliation(
            completion_tokens=completion_tokens,
            mtp_output_tokens=mtp_output_tokens,
            ar_output_tokens=ar_output_tokens,
            ar_cycle_output_tokens=ar_cycle_output_tokens,
            accepted_draft_tokens=accepted,
            cycles=cycles,
            depth_histogram=depth_histogram,
        )
        summary["mtp_output_tokens"] = mtp_output_tokens
        summary["ar_output_tokens"] = max(0, ar_output_tokens)
        output_accounting: dict[str, Any] = {
            "completion_tokens": completion_tokens,
            "mtp_output_tokens": mtp_output_tokens,
            "ar_output_tokens": max(0, ar_output_tokens),
            "ar_output_tokens_in_cycles": ar_cycle_output_tokens,
            "mtp_coverage": (
                float(mtp_output_tokens) / float(completion_tokens)
                if completion_tokens > 0
                else 0.0
            ),
            **derived,
        }
        if spans_recorded:
            # Diagnostic mode: the committed spans must tile the emitted output
            # and agree with both counters, so attribution is checked against
            # what was emitted rather than against the subtraction.
            spans = span_accounting(
                output_spans,
                completion_tokens=completion_tokens,
                mtp_output_tokens=mtp_output_tokens,
                ar_output_tokens=ar_output_tokens,
                ar_output_tokens_in_cycles=ar_cycle_output_tokens,
            )
            output_accounting["span_accounting"] = spans
            reconcile_reasons = reconcile_reasons + [
                f"span:{reason}" for reason in spans["reconciled_reasons"]
            ]
        output_accounting["reconciled"] = not reconcile_reasons
        output_accounting["reconciled_reasons"] = reconcile_reasons
        summary["output_accounting"] = output_accounting
        summary["selected_depth_histogram"] = {
            depth: depth_histogram[depth]
            for depth in sorted(depth_histogram, key=lambda value: int(value))
        }
        # These are event counts, not token counts: one entry per
        # non-speculative step or refusal, which is a different quantity from
        # ``ar_output_tokens`` (a token count) and from
        # ``ar_output_tokens_in_cycles`` (the in-plan subset of those tokens).
        # The field name carries the unit so the two can never be compared
        # accidentally. Per-reason *token* attribution comes from
        # ``output_accounting.span_accounting`` in diagnostic mode.
        summary["fallback_event_counts"] = {
            reason: fallback_reason_counts[reason]
            for reason in sorted(fallback_reason_counts)
        }
        summary["fallback_event_total"] = sum(fallback_reason_counts.values())
        # Reported separately from ``fallback_reason``: the activation reason is
        # the row's own admission outcome, the readiness is whether its provider
        # existed at all, the plan fields are what the group it ran in actually
        # decided. A reader must be able to see all four at once, because a row
        # can be route-qualified, plan-refused, and provider-absent together.
        summary["execution"] = {
            "activation_reason": activation_reason,
            "provider_readiness": provider_readiness,
            "provider_state_present": provider_state_present,
            "provider_decline_reason": provider_decline_reason,
            "plan_group_rows": plan_group_rows,
            "plan_ar_only": plan_ar_only,
            "plan_reason": plan_reason,
        }
        if cycle_timing is not None:
            # Host-wall phase sums for this request's committed cycles, beside
            # the cycle count they belong to. ``draft_cycles`` above is the
            # divisor; without it a sum cannot be read as a per-cycle cost.
            summary["cycle_timing_ms"] = dict(cycle_timing)
        primary_fallback_reason = prompt_fallback_reason
        if primary_fallback_reason is None and fallback_reason_counts:
            # No admission-level refusal: report the reason that accounted for
            # the most non-speculative steps (ties broken by name).
            primary_fallback_reason = sorted(
                fallback_reason_counts.items(), key=lambda item: (-item[1], item[0])
            )[0][0]
        if (
            primary_fallback_reason == "no_provider"
            and used
            and provider_readiness == "ready"
            and not plan_ar_only
            and first_fallback_position is None
        ):
            # ``no_provider`` can describe the target-root/K0 bookkeeping that
            # surrounds an otherwise engaged provider. It is not a fallback
            # reason when the provider was ready and no output position left
            # speculative execution. Do not publish it beside ``used: true``.
            primary_fallback_reason = None
        if primary_fallback_reason is not None:
            summary["fallback_reason"] = primary_fallback_reason
        # ``None`` means speculation covered every token after the prompt root;
        # ``0`` means speculation never covered any token. Only the backend can
        # report a position between those two, because it sees each cycle.
        summary["first_fallback_position"] = (
            first_fallback_position
            if first_fallback_position is not None
            else 0
            if mtp_output_tokens == 0
            else None
        )
    if backend_k0_fallback:
        summary["selected_route"] = selected_route
        summary["decision_reason"] = "backend_k0_fallback"
    elif resident_dynamic_mtp:
        summary["selected_route"] = selected_route
        summary["decision_reason"] = "resident_dynamic_mtp"
    if isinstance(route_decision, Mapping):
        requested_route = route_decision.get("requested_route")
        decision_reason = route_decision.get("reason")
        if requested_route is not None:
            summary["requested_route"] = str(requested_route)
        if decision_reason is not None:
            summary[
                "selection_reason"
                if backend_k0_fallback or resident_dynamic_mtp
                else "decision_reason"
            ] = str(decision_reason)
    if used and mtp_dispatch is not None and mtp_dispatch.policy is not None:
        summary["thinking_policy"] = mtp_dispatch.policy
        summary["thinking_controls"] = mtp_dispatch.controls
    return summary
