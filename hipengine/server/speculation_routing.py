"""Whether and how one request speculates.

The decision has stages, because its inputs arrive at different times:

1. Request: ``_generation_route_for_request`` records intent and the model
   plugin's plan.
2. Queue: ``_DispatchRoute.group_key`` says which requests may share a call.
3. Dispatch: ``_realized_group_dispatch`` replans at the actual group width, then
   applies the breaker and operator rollback. Streams run the same two steps in
   ``_prepared_stream_dispatch`` and recheck availability with
   ``_available_dispatch`` when they leave the queue.
4. Engine call: ``_DispatchRoute.engine_call`` returns the engine route and the
   sampling it is sent, for buffered and streamed requests alike.

The batcher owns queueing and grouping. It asks these functions and never reads
a route decision's fields itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from hipengine import SamplingParams
from hipengine.generation import (
    GenerationAdmissionRejected,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationExecutionFailed,
    PromptInput,
    relax_thinking_budget_for_mtp,
    speculative_mtp_sampling_blockers,
    speculative_serving_sampling_mode,
    supports_sampled_speculative_mtp,
    supports_speculative_mtp_sampling,
    thinking_budget_active,
)
from hipengine.server.config import ServerConfig, _SPECULATIVE_MTP_THINKING_MODES
from hipengine.server.engine_probes import (
    _engine_speculative_capabilities,
    _engine_supports_default_mtp,
    _engine_supports_mtp_mode,
    _engine_supports_speculative,
    _engine_supports_speculative_mtp,
    _engine_supports_speculative_streaming,
    _kv_capability_provenance,
    _mtp_provider_verifies_thinking_budget,
    _provider_supported_sampling_fields,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.mtp_accounting import _mtp_counted_int, _mtp_execution_accounting
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.speculative.policy import (
    DEFAULT_AUTO_DEPTH_POLICY,
    select_offline_speculative_depth,
)
from hipengine.speculative.registry import (
    SpeculativeProviderBudgetAmbiguousError,
    resolve_speculative_provider_candidate_budget,
)
from hipengine.speculative.serving import SpeculativeMTPStaticEligibility



_SPECULATIVE_MTP_DEFAULT_ROUTE = "default"
_SPECULATIVE_MTP_BATCH_ROUTE = "speculative_mtp"
_SPECULATIVE_MTP_AUTO_ROUTE = "speculative_mtp_auto"
_SPECULATIVE_MTP_K0_ROUTE = "speculative_mtp_k0"


class _SpeculativeMTPRouteReason(str, Enum):
    AUTOMATIC_SCOPE_NOT_PROMOTED = "automatic_mtp_scope_not_promoted"


# Why automatic intent is withheld at a width whose cell executes.
#
# Two independent causes have been recorded here, and only the second is what a
# live c2 overlap actually reports today.
#
# 1. The INT8 static width bound. A singleton INT8 request selected the C1
#    declaration (`gguf_dense_int8_native_chain`, depth 7, one row) and carried
#    `max_realized_group_rows=1`, so `partition_max_requests` resolved a due
#    width-2 group to 0 even though the packed cells are declared to physical c4
#    and execute. Fixed in `hipengine/models/qwen35.py`: the static width bound
#    now follows the widest automatic-eligible declaration for the request's
#    storage and backend, while depth stays with the declaration the realized
#    width selects, so an unlisted wider cell still fails closed.
#
# 2. The storage a sweep actually runs. `scripts/gguf_mtp_c1c8_server_bench.py`
#    builds `LLM` and `ServerConfig` without a KV storage selector and has never
#    contained one, so it runs the product default; `/ready` reports
#    `effective_kv_storage: bf16` for that construction, and a realized width-2
#    automatic overlap resolves the retained BF16 row
#    `qwen38-q4km-gfx1151-production-bf16-c2-k3-d24`, whose
#    `automatic_eligible` is false and whose reason is
#    `diagnostic_production_c2_after_ar_rebase`. That is a promotion decision on
#    a measured cell -- the explicit arm of the same sweep engages it at 25.75
#    tok/s against its own AR baseline's 10.79 -- so the route that lifts it is
#    that row's promotion, not a code change here.
#
# A request that wants the INT8 cell has to reach a server whose `/ready`
# reports `effective_kv_storage: int8_per_token_head` (the CLI route,
# `hipengine serve --kv-storage int8_per_token_head`, or the bench's own
# `--kv-storage`, which now records the cell and refuses a mismatch).
#
# 3. Provider registration for a realized group wider than one. Measured on the
#    INT8 cell itself (automatic arm, c1/c2/c4), the route layer admits --
#    `selected_route: speculative_mtp`,
#    `selection_reason: implemented_gguf_dense_int8_gfx1151_group_native_chain`
#    -- and the resident owner then reports `plan_ar_only: true`,
#    `plan_reason: no_provider`,
#    `provider_decline_reason: request N unregistered or disabled`, so every
#    step falls back with `no_provider` and this reason is not the one the
#    response reports (`backend_k0_fallback` is). The requests are never
#    registered with the MTP2 adapter at a width above one; that registration is
#    the gate, not this constant.
# Recorded in docs/reference/INT8-MTP-SERVER-READINESS.md.
_SPECULATIVE_MTP_AUTO_REJECTION_REASON = (
    _SpeculativeMTPRouteReason.AUTOMATIC_SCOPE_NOT_PROMOTED.value
)

_SPECULATIVE_PROVIDER_ROUTE = "speculative"
_SPECULATIVE_PROVIDER_ALLOWED_REQUEST_KEYS = frozenset(
    {"enabled", "provider", "candidate_budget"}
)


@dataclass
class _MTPDispatch:
    """Request-local receipt, filled before the first output is published."""

    policy: str | None = None
    controls: str | None = None
    stream_route: str | None = None
    stream_decision: Mapping[str, Any] | None = None
    # Keep the plugin's key for re-admission if singleton streams coalesce.
    stream_plan: Mapping[str, Any] | None = None

    def record(self, policy: str | None, original: SamplingParams, sent: SamplingParams) -> None:
        self.policy = policy
        if thinking_budget_active(sent):
            self.controls = "hard_controls_preserved"
        elif thinking_budget_active(original):
            self.controls = "prompt_hint_only"
        else:
            self.controls = "not_applicable"


def _mtp_unavailable_route_fallback(
    route: str,
    *,
    requested_route: str,
    route_decision: Mapping[str, Any] | None,
    breaker: "_MTPCircuitBreaker | None",
    engine: Any,
    prompts: Sequence[PromptInput],
    group_rows: int,
    output_horizon_tokens: int,
) -> tuple[str, dict[str, Any] | None]:
    """Refuse explicit MTP when unavailable; report automatic AR fallback.

    Client validation errors do not open the breaker. A genuine runtime failure
    or operator rollback may close the route, but cannot change an explicit
    request into an autoregressive request.
    """

    # A transitional K0 prediction still enters the MTP provider. The queue
    # carries the selected route, so recover the original request intent too.
    if route == _SPECULATIVE_MTP_DEFAULT_ROUTE and (
        _execution_route_for_static_intent(route, route_decision) == _SPECULATIVE_MTP_BATCH_ROUTE
    ):
        requested_route = (route_decision or {}).get("requested_route") or requested_route
    elif str(route) not in {
        _SPECULATIVE_MTP_BATCH_ROUTE,
        _SPECULATIVE_MTP_AUTO_ROUTE,
        _SPECULATIVE_MTP_K0_ROUTE,
    }:
        return str(route), None if route_decision is None else dict(route_decision)
    if breaker is None:
        return str(route), None if route_decision is None else dict(route_decision)
    if breaker.operator_disabled:
        reason = "mtp_operator_rollback"
        evidence = "operator_runtime_rollback"
    else:
        scope = breaker.scope(engine, prompts)
        if not breaker.is_open(scope):
            return str(route), None if route_decision is None else dict(route_decision)
        reason = "mtp_circuit_breaker_open"
        evidence = "circuit_breaker_scope_open"
    breaker.attach(engine)
    if (
        str(requested_route) == _SPECULATIVE_MTP_BATCH_ROUTE
        and (route_decision or {}).get("request_mode") != "automatic"
    ):
        raise OpenAIHTTPError(
            503,
            f"requested speculative_mtp cannot execute: {reason}; restart the server to reset",
            error_type="server_error",
            code="engine_unavailable",
            param="speculative_mtp",
            extra={"hipengine": {"speculative_mtp": {
                "reason": reason, "circuit_breaker": breaker.snapshot(),
            }}},
        )
    return _SPECULATIVE_MTP_DEFAULT_ROUTE, {
        "requested_route": str(requested_route),
        "selected_route": _SPECULATIVE_MTP_DEFAULT_ROUTE,
        "reason": reason,
        "realized_group_rows": int(group_rows),
        "output_horizon_tokens": int(output_horizon_tokens),
        "exact_default_required": True,
        "evidence": evidence,
        "circuit_breaker": breaker.snapshot(),
    }


def _serving_plan_route_decision(
    plan: Mapping[str, Any],
    *,
    requested_route: str,
    group_rows: int,
    output_horizon_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Resolve one pre-mutation model-plugin plan against realized grouping."""

    copied = deepcopy(dict(plan))
    key = copied.get("key") if isinstance(copied.get("key"), Mapping) else {}
    request_admitted = bool(copied.get("admitted"))
    admitted = request_admitted
    planned_rows = int(key.get("realized_group_rows", 0) or 0)
    automatic_eligible = bool(copied.get("automatic_eligible"))
    route = str(requested_route)
    reported_requested_route = (
        _SPECULATIVE_MTP_BATCH_ROUTE
        if route == _SPECULATIVE_MTP_K0_ROUTE
        else route
    )
    reason = str(copied.get("reason") or "model_plugin_scope_not_qualified")
    static_payload = copied.get("static_eligibility")
    if not isinstance(static_payload, Mapping):
        static_payload = {
            "state": (
                "speculative_capable" if request_admitted else "permanent_ar"
            ),
            "eligible": request_admitted,
            "reason": reason,
            "max_candidate_count": (
                int(copied.get("selected_candidate_count", 0))
                if request_admitted
                else 0
            ),
            "max_realized_group_rows": planned_rows if request_admitted else 0,
            "automatic_eligible": automatic_eligible if request_admitted else False,
            "strict_fallback_key": str(
                copied.get("strict_fallback_key") or "gguf_target_ar"
            ),
            "evidence_key": (
                copied.get("evidence_key")
                or ("legacy-model-plugin-plan" if request_admitted else None)
            ),
            "evidence_fingerprint": (
                copied.get("evidence_fingerprint")
                or copied.get("plan_fingerprint")
                or ("legacy-plan" if request_admitted else None)
            ),
            "evidence_artifacts": list(copied.get("evidence_artifacts") or ()),
        }
    static_intent_allowed = bool(
        copied.get(
            "static_intent_allowed",
            request_admitted
            and (
                route == _SPECULATIVE_MTP_BATCH_ROUTE
                or (
                    route == _SPECULATIVE_MTP_AUTO_ROUTE
                    and automatic_eligible
                )
            ),
        )
    )
    static_max_rows = int(static_payload.get("max_realized_group_rows", 0) or 0)
    # Enabled serving uses the batch route for implicit requests too.
    automatic = route == _SPECULATIVE_MTP_AUTO_ROUTE or (
        route == _SPECULATIVE_MTP_BATCH_ROUTE
        and copied.get("request_mode") == "automatic"
    )
    if automatic and int(group_rows) > static_max_rows:
        # Losing/unqualified automatic widths must select true AR before provider
        # mutation. Explicit requests retain typed intent for functional routes.
        static_intent_allowed = False
    if admitted and planned_rows != int(group_rows):
        admitted = False
        reason = "physical_group_not_qualified"
    if automatic:
        if admitted and not automatic_eligible:
            static_intent_allowed = False
            reason = _SPECULATIVE_MTP_AUTO_REJECTION_REASON
        admitted = admitted and automatic_eligible
    elif (
        route == _SPECULATIVE_MTP_K0_ROUTE
        and admitted
        and not automatic_eligible
    ):
        admitted = False
        reason = _SPECULATIVE_MTP_AUTO_REJECTION_REASON
    if (
        not admitted
        and not static_intent_allowed
        and route == _SPECULATIVE_MTP_BATCH_ROUTE
        and copied.get("request_mode") != "automatic"
    ):
        raise OpenAIHTTPError(
            501,
            f"requested speculative_mtp cannot execute: {reason}",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative_mtp",
            extra={"hipengine": {"speculative_mtp": {"reason": reason, "key": key}}},
        )
    selected_route = (
        _SPECULATIVE_MTP_BATCH_ROUTE
        if admitted
        and route in {
            _SPECULATIVE_MTP_BATCH_ROUTE,
            _SPECULATIVE_MTP_AUTO_ROUTE,
        }
        else _SPECULATIVE_MTP_DEFAULT_ROUTE
    )
    artifacts = copied.get("evidence_artifacts")
    evidence = (
        artifacts[0]
        if isinstance(artifacts, list) and artifacts
        else "model_plugin_speculative_mtp_serving_plan"
    )
    k0_class = (
        "not_k0"
        if selected_route == _SPECULATIVE_MTP_BATCH_ROUTE
        else "transitional_k0"
        if static_intent_allowed
        else "pure_k0"
    )
    return selected_route, {
        "requested_route": reported_requested_route,
        "request_mode": copied.get("request_mode", "explicit" if route == _SPECULATIVE_MTP_BATCH_ROUTE else "automatic"),
        "selected_route": selected_route,
        "reason": reason,
        "k0_class": k0_class,
        "static_eligibility": deepcopy(dict(static_payload)),
        "static_eligibility_fingerprint": SpeculativeMTPStaticEligibility.from_mapping(
            static_payload
        ).fingerprint,
        "static_intent_allowed": static_intent_allowed,
        "policy_cell": copied.get("implementation_key") or copied.get("evidence_key"),
        **(
            {
                "admission_basis": "implementation",
                "implementation_key": copied["implementation_key"],
                "effective_kv_storage": key.get("kv_storage"),
                "kv_layout": key.get("kv_layout"),
                "kv_scale_dtype": key.get("kv_scale_dtype"),
                "kv_scale_granularity": key.get("kv_scale_granularity"),
            }
            if copied.get("implementation_key") else {}
        ),
        "selected_candidate_count": (
            int(copied.get("selected_candidate_count", 0))
            if selected_route == _SPECULATIVE_MTP_BATCH_ROUTE
            else 0
        ),
        "policy_reason": str(copied.get("reason") or reason),
        "policy_fingerprint": copied.get("plan_fingerprint"),
        "realized_group_rows": int(group_rows),
        "output_horizon_tokens": int(output_horizon_tokens),
        "exact_default_required": True,
        "automatic_eligible": automatic_eligible,
        "evidence": evidence,
    }


def _realized_model_serving_plan(
    engine: Any,
    prompts: Sequence[PromptInput],
    sampling: SamplingParams,
    precomputed_decision: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Re-resolve model evidence after the queue's physical group is known.

    The realized group can fail an axis the request-time plan did not (for
    example memory fit at the wider group), so the realized payload is what the
    caller decides on. A request-time screening intent no longer exists: an
    explicit request is admitted on kernel capability at the resident owner.
    """

    if not prompts or not isinstance(precomputed_decision, Mapping):
        return None
    if precomputed_decision.get("plan_fingerprint") is None:
        return None
    resolver = getattr(engine, "resolve_speculative_mtp_serving_plan", None)
    if not callable(resolver):
        return None
    precomputed_key = (
        precomputed_decision.get("key")
        if isinstance(precomputed_decision.get("key"), Mapping)
        else {}
    )
    sampling_mode = str(precomputed_key.get("sampling_mode") or "")
    if not sampling_mode:
        sampling_mode = speculative_serving_sampling_mode(sampling)
    decision = resolver(
        realized_group_rows=len(prompts),
        sampling_mode=sampling_mode,
        kv_storage=str(precomputed_key.get("kv_storage") or sampling.kv_storage),
        memory_fit=bool(precomputed_key.get("memory_fit", True)),
        request_mode=str(
            precomputed_decision.get("request_mode")
            or precomputed_key.get("request_mode")
            or "automatic"
        ),
    )
    if decision is None:
        return None
    payload = (
        decision.as_dict()
        if callable(getattr(decision, "as_dict", None))
        else decision
    )
    if not isinstance(payload, Mapping):
        raise TypeError("realized speculative MTP serving plan must be a mapping")
    realized = deepcopy(dict(payload))
    if precomputed_decision.get("request_mode") is not None:
        realized["request_mode"] = precomputed_decision["request_mode"]
    return realized


def _static_eligibility_from_route_decision(
    route_decision: Mapping[str, Any] | None,
) -> SpeculativeMTPStaticEligibility | None:
    if not isinstance(route_decision, Mapping) or not bool(
        route_decision.get("static_intent_allowed")
    ):
        return None
    payload = route_decision.get("static_eligibility")
    if not isinstance(payload, Mapping):
        return None
    eligibility = SpeculativeMTPStaticEligibility.from_mapping(payload)
    return eligibility if eligibility.eligible else None


def _mtp_dispatch_sampling(
    sampling: SamplingParams,
    *,
    thinking_policy: str | None = None,
) -> SamplingParams:
    """Return the params the MTP batch route dispatches with.

    Admission and planning preview this transformation. Queue the original
    sampling for fallback and reporting; resolve policy again at submission
    because planning can publish verifier capabilities.

    Hint keeps the rendered hints but relaxes the sampler budget unless JSON
    forcing needs the hard close. The dispatch receipt records the outcome.

    The hard policy asks for the budget itself, and the sampled route applies a
    request's own per-row law, so a hard request keeps whatever the request path
    decided. Relaxing it here served the request with its enforcement silently
    dropped -- invisible while hard refused the route, and live once the sampled
    route began serving a budget.

    An unset policy keeps the previous behavior, which is a no-op for every
    request that carries no thinking enforcement.
    """

    if str(thinking_policy or "") == "hard":
        return sampling
    return relax_thinking_budget_for_mtp(sampling)


def _sampling_for_realized_generation_route(
    sampling: SamplingParams,
    route_decision: Mapping[str, Any] | None,
) -> SamplingParams:
    """Attach typed static provider intent without selecting future C_due/K."""

    eligibility = _static_eligibility_from_route_decision(route_decision)
    automatic = bool(
        eligibility is not None
        and isinstance(route_decision, Mapping)
        and route_decision.get("request_mode") == "automatic"
    )
    if (
        sampling.speculative_mtp_static_eligibility == eligibility
        and sampling.speculative_mtp_automatic == automatic
    ):
        return sampling
    return replace(
        sampling,
        speculative_mtp_static_eligibility=eligibility,
        speculative_mtp_automatic=automatic,
    )


def _execution_route_for_static_intent(
    selected_route: str,
    route_decision: Mapping[str, Any] | None,
) -> str:
    """Enter Generation-2 for eligible intent even when this group predicts K0."""

    if _static_eligibility_from_route_decision(route_decision) is not None:
        return _SPECULATIVE_MTP_BATCH_ROUTE
    return str(selected_route)


def _resolve_realized_generation_route(
    requested_route: str,
    *,
    group_rows: int,
    sampling: SamplingParams,
    precomputed_decision: Mapping[str, Any] | None = None,
    engine: Any | None = None,
    coalesced: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve automatic routing only after the batcher's group is known.

    Exact staged MTP has one current fixed C1/K2 performance premise, but
    automatic requests remain on the default route until its complete product
    packet passes. Losing and unqualified widths stay pre-mutation K0.
    """

    route = str(requested_route)
    if (
        isinstance(precomputed_decision, Mapping)
        and (coalesced or precomputed_decision.get("plan_fingerprint") is not None)
    ):
        if coalesced:
            # A refusal at the actual queue width is not a singleton prediction
            # that the resident owner can re-admit through static intent.
            key = precomputed_decision.get("key") or {}
            if not precomputed_decision.get("admitted") or key.get("realized_group_rows") != group_rows:
                precomputed_decision = dict(precomputed_decision, static_intent_allowed=False)
        elif (
            route == _SPECULATIVE_MTP_BATCH_ROUTE
            and precomputed_decision.get("request_mode", "explicit") == "explicit"
            and not bool(precomputed_decision.get("admitted"))
            and str(precomputed_decision.get("reason"))
            == "physical_group_not_qualified"
        ):
            key = (
                precomputed_decision.get("key")
                if isinstance(precomputed_decision.get("key"), Mapping)
                else {}
            )
            artifacts = precomputed_decision.get("evidence_artifacts")
            # The request-time plan grants evidence-backed static intent for
            # explicit width misses so the resident owner's fail-closed
            # physical admission can re-admit this request. Dropping it turns
            # every deferred C1 explicit request into pre-mutation K0.
            # Automatic routes never enter this branch.
            static_payload = precomputed_decision.get("static_eligibility")
            static_mapping = (
                static_payload if isinstance(static_payload, Mapping) else None
            )
            eligibility = (
                SpeculativeMTPStaticEligibility.from_mapping(static_mapping)
                if static_mapping is not None
                else None
            )
            # The realized re-resolution (_realized_model_serving_plan) returns
            # the raw decision payload without the plan layer's
            # static_intent_allowed key; derive it from the evidence-backed
            # payload. This branch only fires for explicit batch-route width
            # misses, where the plan layer grants intent exactly when the
            # override is eligible; an explicit plan-layer False stays
            # authoritative.
            declared_intent = precomputed_decision.get("static_intent_allowed")
            static_intent_allowed = (
                bool(declared_intent)
                if declared_intent is not None
                else bool(eligibility is not None and eligibility.eligible)
            )
            return route, {
                "requested_route": route,
                "request_mode": precomputed_decision.get("request_mode", "explicit"),
                "selected_route": route,
                "reason": "physical_group_deferred_to_resident_owner",
                "policy_cell": precomputed_decision.get("evidence_key"),
                "selected_candidate_count": 0,
                "policy_reason": str(precomputed_decision.get("reason")),
                "policy_fingerprint": precomputed_decision.get("plan_fingerprint"),
                "realized_group_rows": int(group_rows),
                "output_horizon_tokens": int(sampling.max_tokens),
                "exact_default_required": True,
                "automatic_eligible": bool(
                    precomputed_decision.get("automatic_eligible")
                ),
                "evidence": (
                    artifacts[0]
                    if isinstance(artifacts, list) and artifacts
                    else "model_plugin_speculative_mtp_serving_plan"
                ),
                "deferred_key_rows": int(key.get("realized_group_rows", 0) or 0),
                "k0_class": "not_k0",
                "static_eligibility": (
                    deepcopy(dict(static_mapping))
                    if static_mapping is not None
                    else None
                ),
                "static_eligibility_fingerprint": (
                    eligibility.fingerprint if eligibility is not None else None
                ),
                "static_intent_allowed": static_intent_allowed,
            }
        return _serving_plan_route_decision(
            precomputed_decision,
            requested_route=route,
            group_rows=int(group_rows),
            output_horizon_tokens=int(sampling.max_tokens),
        )
    if route == _SPECULATIVE_MTP_K0_ROUTE:
        blockers = _provider_speculative_sampling_blockers(engine, sampling)
        reason = (
            "unsupported_sampling_k0"
            if blockers
            else "model_plugin_scope_not_qualified"
        )
        return (
            _SPECULATIVE_MTP_DEFAULT_ROUTE,
            {
                "requested_route": _SPECULATIVE_MTP_BATCH_ROUTE,
                "selected_route": _SPECULATIVE_MTP_DEFAULT_ROUTE,
                "reason": reason,
                "policy_cell": "compatibility-pre-mutation-k0",
                "selected_candidate_count": 0,
                "policy_reason": (
                    "unsupported_sampling"
                    if blockers
                    else "no_automatic_model_plugin_evidence"
                ),
                "sampling_blockers": list(blockers),
                "realized_group_rows": int(group_rows),
                "output_horizon_tokens": int(sampling.max_tokens),
                "exact_default_required": True,
                "evidence": "docs/reference/SPECDEC2.md#12-s6--gfx1151-product-closure",
            },
        )
    if route != _SPECULATIVE_MTP_AUTO_ROUTE:
        return route, None if precomputed_decision is None else dict(precomputed_decision)
    rows = int(group_rows)
    if rows < 1:
        raise ValueError("automatic generation route requires a positive realized group")
    decision = select_offline_speculative_depth(
        DEFAULT_AUTO_DEPTH_POLICY,
        concurrency=rows,
        output_horizon_tokens=int(sampling.max_tokens),
    )
    if decision.selected_k != 0:
        return (
            _SPECULATIVE_MTP_BATCH_ROUTE,
            {
                "requested_route": _SPECULATIVE_MTP_AUTO_ROUTE,
                "selected_route": _SPECULATIVE_MTP_BATCH_ROUTE,
                "reason": decision.reason,
                "policy_cell": decision.cell_key,
                "selected_candidate_count": decision.selected_k,
                "policy_fingerprint": decision.policy_fingerprint,
                "realized_group_rows": rows,
                "output_horizon_tokens": int(sampling.max_tokens),
                "exact_default_required": True,
                "evidence": decision.evidence,
            },
        )
    return (
        _SPECULATIVE_MTP_DEFAULT_ROUTE,
        {
            "requested_route": _SPECULATIVE_MTP_AUTO_ROUTE,
            "selected_route": _SPECULATIVE_MTP_DEFAULT_ROUTE,
            "reason": _SPECULATIVE_MTP_AUTO_REJECTION_REASON,
            "policy_cell": decision.cell_key,
            "selected_candidate_count": 0,
            "policy_reason": decision.reason,
            "policy_fingerprint": decision.policy_fingerprint,
            "realized_group_rows": rows,
            "output_horizon_tokens": int(sampling.max_tokens),
            "exact_default_required": True,
            "evidence": decision.evidence,
        },
    )


def _prompt_context_tokens(prompt: PromptInput) -> int | None:
    """Exact prompt token count when the request is already tokenized.

    Text prompts are not tokenized here: counting their characters would put
    unrelated requests in one bucket, so they stay scope-unknown.
    """

    if isinstance(prompt, (str, bytes, bytearray, Mapping)):
        return None
    try:
        length = len(prompt)  # type: ignore[arg-type]
    except TypeError:
        return None
    return int(length) if int(length) > 0 else None


class _MTPCircuitBreaker:
    """Restart-scoped protection for consecutive MTP backend/runtime failures.

    A request that really speculated and never had to recover clears its scope's
    count. An open scope stays open until restart.
    """

    def __init__(self, *, threshold: int = 3) -> None:
        if int(threshold) <= 0:
            raise ValueError("MTP circuit-breaker threshold must be positive")
        self.threshold = int(threshold)
        self._failures: dict[tuple[str, str, str, str], int] = {}
        self._opened: set[tuple[str, str, str, str]] = set()
        self._transitions: list[dict[str, Any]] = []
        self._operator_disabled = False
        self._operator_reason: str | None = None

    def scope(
        self,
        engine: Any,
        prompts: Sequence[PromptInput],
    ) -> tuple[str, str, str, str]:
        model = str(getattr(engine, "model_id", None) or getattr(engine, "model_path", "unknown"))
        backend = str(
            getattr(engine, "_resolved_backend", None)
            or getattr(engine, "backend", "unknown")
        )
        profile = str(getattr(engine, "resolved_execution_profile", None) or "strict")
        return model, backend, profile, self.context_bucket(prompts)

    @staticmethod
    def context_bucket(prompts: Sequence[PromptInput]) -> str:
        lengths = [
            int(length)
            for length in (_prompt_context_tokens(prompt) for prompt in prompts)
            if length is not None and int(length) > 0
        ]
        return "unknown" if not lengths else str(((max(lengths) + 255) // 256) * 256)

    @property
    def operator_disabled(self) -> bool:
        return bool(self._operator_disabled)

    def disable_new_mtp(self, *, reason: str = "mtp_operator_rollback") -> None:
        if not self._operator_disabled:
            self._operator_disabled = True
            self._operator_reason = str(reason)
            self._transitions.append(
                {"scope": ["all"], "state": "operator_disabled", "reason": str(reason)}
            )

    def is_open(self, scope: tuple[str, str, str, str]) -> bool:
        return scope in self._opened

    def record_failure(
        self,
        scope: tuple[str, str, str, str],
        exc: BaseException,
    ) -> None:
        if isinstance(exc, (
            NotImplementedError, ValueError, GenerationAdmissionRejected,
            GenerationCancelled, GenerationDeadlineExceeded, OpenAIHTTPError,
        )):
            return
        if isinstance(exc, GenerationExecutionFailed):
            # Every row retired by one failed step reports the same object.
            # Count the step once per scope, not once per client.
            counted = exc.__dict__.setdefault("_mtp_breaker_scopes", set())
            if scope in counted:
                return
            counted.add(scope)
        failures = self._failures.get(scope, 0) + 1
        self._failures[scope] = failures
        if failures >= self.threshold and scope not in self._opened:
            self._opened.add(scope)
            self._transitions.append(
                {
                    "scope": list(scope),
                    "state": "open",
                    "failures": failures,
                    "error_type": type(exc).__name__,
                }
            )

    def record_success(
        self,
        scope: tuple[str, str, str, str],
        outputs: Sequence[Any],
    ) -> None:
        """Clear the count only on proof that MTP worked.

        A request can finish without drafting, or by falling back to AR after a
        failed cycle. Neither says the provider recovered.
        """

        if scope in self._opened or scope not in self._failures:
            return
        blocks = [
            block for output in outputs
            if (block := _mtp_execution_accounting(output)) is not None
        ]
        if any(_mtp_counted_int(block.get("recoverable_failures")) for block in blocks):
            return
        if any(_mtp_counted_int(block.get("generated_draft_tokens")) for block in blocks):
            del self._failures[scope]

    def call_failed(self, engine: Any, prompts: Sequence[PromptInput], exc: BaseException) -> None:
        self.record_failure(self.scope(engine, prompts), exc)
        self.attach(engine)

    def call_succeeded(
        self, engine: Any, prompts: Sequence[PromptInput], outputs: Sequence[Any],
    ) -> None:
        self.record_success(self.scope(engine, prompts), outputs)
        self.attach(engine)

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": (
                "operator_disabled"
                if self._operator_disabled
                else ("open" if self._opened else "closed")
            ),
            "operator_disabled": bool(self._operator_disabled),
            "operator_reason": self._operator_reason,
            "threshold": self.threshold,
            "open_scopes": [list(scope) for scope in sorted(self._opened)],
            "failures": [
                {"scope": list(scope), "count": count}
                for scope, count in sorted(self._failures.items())
            ],
            "transitions": deepcopy(self._transitions),
            "reset_policy": "server_restart",
        }

    def attach(self, engine: Any) -> None:
        setattr(engine, "mtp_circuit_breaker_state", self.snapshot())


def _provider_speculative_sampling_blockers(
    engine: Any | None, sampling: SamplingParams, *, generic: bool = False,
) -> tuple[str, ...]:
    """Extend raw verification only by the loaded provider's declared controls.

    Legacy generic providers own stop filtering. Processed providers must
    explicitly declare it; accepting temperature does not imply support for
    structured decoding, thinking budgets, sessions, or alternate EOS.
    """

    capabilities = _engine_speculative_capabilities(engine)
    supported = _provider_supported_sampling_fields(capabilities)
    processed = capabilities.get("processed_target_verification") is True
    blockers = list(speculative_mtp_sampling_blockers(sampling))
    if generic and not processed:
        blockers = [field for field in blockers if field not in {"stop_token_ids", "stop_token_sequences"}]
    if generic or processed:
        for field, default in (("top_p", 1.0), ("top_k", 0), ("min_p", 0.0)):
            if getattr(sampling, field) != default:
                blockers.append(field)
    if processed:
        if sampling.grammar is not None:
            blockers.append("grammar")
        if sampling.resident_session_key:
            blockers.append("resident_session_key")
    return tuple(dict.fromkeys(field for field in blockers if field not in supported))


def _request_speculative_provider_config(
    request: CompletionRequest | ChatCompletionRequest,
) -> tuple[bool | None, str | None, int | None]:
    raw = getattr(request, "speculative", None)
    if raw is None:
        return None, None, None
    if isinstance(raw, bool):
        return raw, None, None
    if not isinstance(raw, Mapping):
        raise OpenAIHTTPError(
            400,
            "speculative must be a boolean or object",
            code="unsupported_parameter",
            param="speculative",
        )
    unknown = set(raw) - _SPECULATIVE_PROVIDER_ALLOWED_REQUEST_KEYS
    if unknown:
        raise OpenAIHTTPError(
            400,
            "speculative contains unsupported fields: "
            + ", ".join(sorted(str(key) for key in unknown)),
            code="unsupported_parameter",
            param="speculative",
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise OpenAIHTTPError(
            400,
            "speculative.enabled must be a boolean",
            code="unsupported_parameter",
            param="speculative",
        )
    provider = raw.get("provider")
    if provider is not None:
        provider = str(provider).strip()
        if not provider:
            raise OpenAIHTTPError(
                400,
                "speculative.provider must be non-empty",
                code="unsupported_parameter",
                param="speculative",
            )
    budget = raw.get("candidate_budget")
    if budget is not None:
        if isinstance(budget, bool):
            raise OpenAIHTTPError(
                400,
                "speculative.candidate_budget must be a positive integer",
                code="unsupported_parameter",
                param="speculative",
            )
        try:
            budget = int(budget)
        except (TypeError, ValueError) as exc:
            raise OpenAIHTTPError(
                400,
                "speculative.candidate_budget must be a positive integer",
                code="unsupported_parameter",
                param="speculative",
            ) from exc
        if budget <= 0:
            raise OpenAIHTTPError(
                400,
                "speculative.candidate_budget must be a positive integer",
                code="unsupported_parameter",
                param="speculative",
            )
    return enabled, provider, budget


def _request_speculative_mtp_enabled(request: CompletionRequest | ChatCompletionRequest) -> bool | None:
    raw = getattr(request, "speculative_mtp", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, Mapping):
        enabled = raw.get("enabled", True)
        if isinstance(enabled, bool):
            return enabled
        raise OpenAIHTTPError(
            400,
            "speculative_mtp.enabled must be a boolean",
            code="unsupported_parameter",
            param="speculative_mtp",
        )
    raise OpenAIHTTPError(
        400,
        "speculative_mtp must be a boolean or object",
        code="unsupported_parameter",
        param="speculative_mtp",
    )


def _resolve_mtp_thinking_policy(mode: str, engine: Any | None) -> str:
    """Resolve against current capabilities, which planning can change."""
    if mode == "auto":
        return "hard" if _mtp_provider_verifies_thinking_budget(engine) else "hint"
    return mode


def _request_speculative_mtp_thinking(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    sampling: SamplingParams,
    engine: Any | None = None,
) -> str:
    """Return the per-request MTP thinking policy, resolved to "hint" or "hard".

    A numeric limit the client named is a contract: it is ``hard`` unless the
    same request asks for another policy. The server's setting decides only
    what happens to budgets the client did not ask for.

    ``hint`` keeps the thinking hints in the rendered prompt but relaxes the
    host-sampler thinking-budget enforcement (soft-close bias, EOS
    suppression, hard-close forcing) so the request can use the exact
    raw-argmax MTP route.  ``hard`` keeps full host-sampler enforcement; a
    budget-carrying request is served by the sampled route, which applies the
    request's own per-row law, and the raw-argmax route keeps refusing it.

    ``auto`` (the default) resolves to ``hard`` when the loaded provider
    verifies the budget itself, and to ``hint`` otherwise: relaxation exists to
    reach the MTP route, and such a provider serves the budgeted request on it.
    Measured on Qwen3.8-Flash-Next (gfx1151): the two policies give identical
    tokens below the cap at the same speed, while ``hint`` let an ``xhigh``
    request reason through all of ``max_tokens`` without answering. On
    Qwen3.8-27B, whose route serves a budget through host processing, ``hard``
    cost 16-36% wall time, so ``auto`` keeps ``hint`` there. A ``hint`` or
    ``hard`` named in the request is honored as given.
    """

    mode = str(config.speculative_mtp_thinking)
    named = False
    raw = getattr(request, "speculative_mtp", None)
    if isinstance(raw, Mapping):
        thinking = raw.get("thinking")
        if thinking is not None:
            mode = str(thinking).strip().lower().replace("-", "_")
            named = mode != "auto"
            if mode not in _SPECULATIVE_MTP_THINKING_MODES:
                raise OpenAIHTTPError(
                    400,
                    "speculative_mtp.thinking must be 'auto', 'hint' or 'hard'",
                    code="unsupported_parameter",
                    param="speculative_mtp",
                )
    if sampling.thinking_budget_requested and not named:
        return "hard"
    return _resolve_mtp_thinking_policy(mode, engine)


def _speculative_mtp_route_for_request(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None,
    sampling: SamplingParams,
    defer_budget_check: bool = False,
    budget_plan: Mapping[str, Any] | None = None,
) -> str:
    explicit = _request_speculative_mtp_enabled(request)
    configured_mode = str(config.speculative_mtp_serving)
    if explicit is False:
        return _SPECULATIVE_MTP_DEFAULT_ROUTE
    if explicit is None and configured_mode not in {"auto", "enabled"}:
        return _SPECULATIVE_MTP_DEFAULT_ROUTE
    explicit_requested = explicit is True
    if configured_mode == "off":
        if explicit_requested:
            raise OpenAIHTTPError(
                400,
                "speculative_mtp is disabled for this server",
                code="unsupported_parameter",
                param="speculative_mtp",
            )
        return _SPECULATIVE_MTP_DEFAULT_ROUTE
    if not _engine_supports_speculative_mtp(engine):
        if explicit_requested:
            raise OpenAIHTTPError(
                501,
                "speculative_mtp is not supported by this model/backend",
                error_type="unsupported_feature",
                code="unsupported_feature",
                param="speculative_mtp",
            )
        return _SPECULATIVE_MTP_DEFAULT_ROUTE
    if (
        configured_mode == "enabled"
        and not explicit_requested
        and not _engine_supports_default_mtp(engine)
    ):
        # Missing typed automatic evidence stays K0 so enabled/capabilities/
        # response reporting agree.
        return _SPECULATIVE_MTP_K0_ROUTE
    sampling = _mtp_dispatch_sampling(
        sampling,
        thinking_policy=_request_speculative_mtp_thinking(
            config, request, sampling=sampling, engine=engine,
        ),
    )
    # An explicit request is admitted only for the controls the loaded provider
    # declares; an implicit one keeps the route's own blockers. Either way an
    # unservable sampling shape falls back to K0 rather than failing the
    # request, because the AR path can still answer it.
    sampling_blockers = (
        _provider_speculative_sampling_blockers(engine, sampling)
        if explicit_requested
        else speculative_mtp_sampling_blockers(sampling)
    )
    # A verifier can process a greedy budget without implementing random
    # sampling. Only defer this one check until the resolver publishes its
    # capabilities; other controls still have to pass their usual guards.
    budget_argmax = (
        sampling_blockers == ("thinking_budget",)
        and float(sampling.temperature) <= 0.0
        and sampling.top_p == 1.0
        and sampling.top_k == 0
        and sampling.min_p == 0.0
        and not sampling.resident_session_key
        and (
            defer_budget_check
            or (
                budget_plan is not None
                and _engine_supports_mtp_mode(engine, "processed_argmax")
                and _mtp_provider_verifies_thinking_budget(engine)
            )
        )
    )
    if sampling_blockers and not budget_argmax and not (
        supports_sampled_speculative_mtp(sampling)
        and _engine_supports_mtp_mode(engine, "sampled")
    ):
        if explicit_requested and (
            not _provider_supported_sampling_fields(_engine_speculative_capabilities(engine))
            or (sampling.thinking_budget_requested and "thinking_budget" in sampling_blockers)
        ):
            # A provider that declares no processed controls at all cannot serve
            # this request, so an explicit ask is refused before any provider
            # mutation, naming the fields that block it. So is one that names
            # both MTP and a budget this provider cannot enforce: neither may
            # be dropped for the other. Otherwise a processed provider
            # that merely lacks one declared control keeps the request and drops
            # to K0, because the AR path can still answer it.
            raise OpenAIHTTPError(
                400,
                "requested speculative_mtp does not support these sampling controls: "
                + ", ".join(sampling_blockers),
                code="unsupported_parameter",
                param="speculative_mtp",
            )
        return _SPECULATIVE_MTP_K0_ROUTE
    if (
        not sampling_blockers
        and not explicit_requested
        and not supports_speculative_mtp_sampling(sampling)
    ):
        # Only an implicit request is demoted to the default route here. An
        # explicit one was already admitted by the provider's declared
        # controls above, so it keeps the sampled route.
        return _SPECULATIVE_MTP_DEFAULT_ROUTE
    if explicit_requested:
        return _SPECULATIVE_MTP_BATCH_ROUTE
    if configured_mode == "enabled":
        return _SPECULATIVE_MTP_BATCH_ROUTE
    return _SPECULATIVE_MTP_AUTO_ROUTE


def _speculative_provider_effective_kv_storage(
    engine: Any | None,
    sampling: SamplingParams,
) -> str:
    """Return the KV storage format the loaded engine really uses.

    A fixed server KV policy carries INT8 scale metadata even when the resident
    format is BF16, and an INT8 policy that fails closed on an unqualified
    artifact is resident BF16 as well. Report the allocated format the same way
    request KV validation does, falling back to the resolved request policy for
    engines that expose no capability provenance.
    """

    reported = _kv_capability_provenance(engine).get("effective_kv_storage")
    if isinstance(reported, str) and reported:
        return reported
    from hipengine.kvcache import resolve_kv_policy

    requested = str(getattr(sampling, "kv_storage", "") or "auto")
    try:
        return resolve_kv_policy(requested).storage_dtype.value
    except ValueError:
        return requested


def _candidate_budget_resolution(
    config: ServerConfig,
    *,
    engine: Any | None = None,
) -> dict[str, Any]:
    """Return requested/effective/source for the speculative candidate depth.

    An operator-pinned depth is used unchanged. An omitted one is reported by
    the loaded engine (which resolves it from model-plugin evidence); before
    that resolution a configured provider declares its own shape in the
    registry, and without either the depth stays unresolved rather than guessed.
    """

    requested = config.speculative_candidate_budget
    requested = None if requested is None else int(requested)
    if requested is not None:
        return {"requested": requested, "resolved": requested, "source": "explicit"}
    engine_resolution = getattr(engine, "speculative_candidate_budget_resolution", None)
    if isinstance(engine_resolution, Mapping):
        resolved = engine_resolution.get("candidate_budget")
        source = engine_resolution.get("candidate_budget_source")
        if resolved is not None:
            return {
                "requested": engine_resolution.get("requested_candidate_budget", requested),
                "resolved": int(resolved),
                "source": str(source or "engine_resolved"),
            }
        if str(source) == "pending":
            # The engine exists but has not loaded its artifact yet, so the
            # capability data that resolves the depth is not available.
            return {
                "requested": engine_resolution.get("requested_candidate_budget", requested),
                "resolved": None,
                "source": "pending",
            }
    if config.speculative_provider is not None:
        try:
            resolved = resolve_speculative_provider_candidate_budget(
                config.speculative_provider
            )
        except SpeculativeProviderBudgetAmbiguousError:
            # The provider is runnable, but it declares different depths for
            # different registry axes and pre-load capability has no axes yet.
            # The loaded engine resolves the concrete declaration; report pending
            # instead of guessing a depth or refusing the provider.
            return {
                "requested": requested,
                "resolved": None,
                "source": "pending",
            }
        return {
            "requested": requested,
            "resolved": resolved,
            "source": "provider_default",
        }
    return {"requested": requested, "resolved": None, "source": "unresolved"}


def _effective_speculative_candidate_budget(
    config: ServerConfig,
    *,
    engine: Any | None = None,
) -> int | None:
    """Return the depth this server runs with, resolving an omitted request."""

    return _candidate_budget_resolution(config, engine=engine)["resolved"]


def _speculative_provider_route_for_request(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None,
    sampling: SamplingParams,
    prompt_count: int,
) -> str | None:
    enabled, requested_provider, requested_budget = (
        _request_speculative_provider_config(request)
    )
    if not enabled:
        return None
    if _request_speculative_mtp_enabled(request):
        raise OpenAIHTTPError(
            400,
            "speculative and speculative_mtp cannot both be enabled",
            code="unsupported_parameter",
            param="speculative",
        )
    configured_provider = config.speculative_provider
    if configured_provider is None:
        # ``speculative: true`` is the generic client spelling for speculative
        # decoding.  On a model with the native MTP route, map it to that route
        # instead of rejecting a server-default request merely because no
        # legacy external provider was configured.  If MTP is unavailable, the
        # caller gets the typed 501 below rather than a misleading 400.
        if _engine_supports_speculative_mtp(engine):
            return _SPECULATIVE_MTP_BATCH_ROUTE
        raise OpenAIHTTPError(
            501,
            "speculative decoding is not supported by this model/backend",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative",
        )
    selected_provider = requested_provider or configured_provider
    if selected_provider != configured_provider:
        raise OpenAIHTTPError(
            400,
            "requested speculative provider does not match the configured provider",
            code="unsupported_parameter",
            param="speculative",
        )
    effective_budget = _effective_speculative_candidate_budget(config, engine=engine)
    candidate_budget = (
        effective_budget if requested_budget is None else int(requested_budget)
    )
    if effective_budget is not None and candidate_budget != effective_budget:
        raise OpenAIHTTPError(
            400,
            "requested speculative candidate budget does not match the configured owner",
            code="unsupported_parameter",
            param="speculative",
        )
    blockers = list(_provider_speculative_sampling_blockers(engine, sampling, generic=True))
    capabilities = _engine_speculative_capabilities(engine)
    guard = capabilities.get("compatibility_guard", "raw_greedy_bf16_c1")
    if str(sampling.kv_storage) not in {"auto", "bf16"}:
        blockers.append("kv_storage")
    # This provider route is BF16-only. BF16 KV stores no scales, so the fixed
    # server's INT8 scale metadata cannot make a BF16-resident request
    # incompatible. A resident INT8 engine stays rejected even when the
    # requested spelling is "auto" and its scale metadata looks qualified,
    # because the route cannot run on INT8 KV.
    if _speculative_provider_effective_kv_storage(engine, sampling) != "bf16":
        blockers.append("kv_storage")
        if str(sampling.kv_scale_dtype) != "fp16":
            blockers.append("kv_scale_dtype")
        if str(sampling.kv_scale_granularity) != "per_token_head":
            blockers.append("kv_scale_granularity")
    if int(prompt_count) != 1 or request.n not in (None, 1):
        blockers.append("c")
    blockers = list(dict.fromkeys(blockers))
    if blockers:
        raise OpenAIHTTPError(
            400,
            (
                "speculative provider does not support the requested controls for BF16 c=1 generation"
                if _provider_supported_sampling_fields(capabilities)
                else "speculative provider requires raw greedy BF16 c=1 generation"
            ),
            code="unsupported_parameter",
            param="speculative",
            extra={
                "hipengine": {
                    "speculative": {
                        "provider": selected_provider,
                        "candidate_budget": candidate_budget,
                        "blockers": blockers,
                        "compatibility_guard": guard,
                    }
                }
            },
        )
    if not _engine_supports_speculative(engine):
        raise OpenAIHTTPError(
            501,
            "speculative provider is not supported by this model/backend",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative",
        )
    if bool(getattr(request, "stream", False)) and not _engine_supports_speculative_streaming(engine):
        raise OpenAIHTTPError(
            501,
            "speculative provider does not support streaming",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative",
        )
    return _SPECULATIVE_PROVIDER_ROUTE


def _mtp_plan_sampling_mode(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None,
    sampling: SamplingParams,
) -> str:
    effective_sampling = _mtp_dispatch_sampling(
        sampling,
        thinking_policy=_request_speculative_mtp_thinking(
            config, request, sampling=sampling, engine=engine,
        ),
    )
    mode = speculative_serving_sampling_mode(effective_sampling)
    if (
        mode == "sampled"
        and float(effective_sampling.temperature) <= 0.0
        and set(speculative_mtp_sampling_blockers(effective_sampling))
        <= {"thinking_budget", "ignore_eos"}
        and _mtp_provider_verifies_thinking_budget(engine)
    ):
        # A verifying provider can serve budgeted argmax without sampling.
        return "processed_argmax"
    return mode


def _engine_speculative_mtp_serving_plan(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None,
    sampling: SamplingParams,
    prompts: Sequence[PromptInput],
) -> dict[str, Any] | None:
    """Return a model-plugin plan using mechanical request identity only."""

    resolver = getattr(engine, "resolve_speculative_mtp_serving_plan", None)
    if not callable(resolver) or not prompts:
        return None
    sampling_mode = _mtp_plan_sampling_mode(config, request, engine=engine, sampling=sampling)
    request_mode = "explicit" if _request_speculative_mtp_enabled(request) is True else "automatic"
    for attempt in range(2):
        decision = resolver(
            realized_group_rows=len(prompts),
            sampling_mode=sampling_mode,
            kv_storage=str(sampling.kv_storage),
            memory_fit=True,
            request_mode=request_mode,
        )
        if decision is None or not thinking_budget_active(sampling):
            break
        # Loading a cold verifier can change the budget's sampling class.
        # Replan before either HTTP path consumes a stale admission or refusal.
        current = _mtp_plan_sampling_mode(config, request, engine=engine, sampling=sampling)
        if current == sampling_mode:
            break
        if attempt:
            raise RuntimeError("MTP verifier capabilities changed repeatedly during planning")
        sampling_mode = current
    if decision is None:
        return None
    payload = decision.as_dict() if callable(getattr(decision, "as_dict", None)) else decision
    if not isinstance(payload, Mapping):
        raise TypeError("speculative MTP serving plan must be a mapping")
    return deepcopy(dict(payload))


def _generation_route_for_request(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    *,
    engine: Any | None,
    sampling: SamplingParams,
    prompts: Sequence[PromptInput],
) -> tuple[str, dict[str, Any] | None]:
    provider_route = _speculative_provider_route_for_request(
        config,
        request,
        engine=engine,
        sampling=sampling,
        prompt_count=len(prompts),
    )
    if provider_route is not None:
        return provider_route, None
    check_after_plan = thinking_budget_active(sampling) and callable(
        getattr(engine, "resolve_speculative_mtp_serving_plan", None)
    )
    route = _speculative_mtp_route_for_request(
        config,
        request,
        engine=engine,
        sampling=sampling,
        defer_budget_check=check_after_plan,
    )
    if route not in {
        _SPECULATIVE_MTP_BATCH_ROUTE,
        _SPECULATIVE_MTP_AUTO_ROUTE,
        _SPECULATIVE_MTP_K0_ROUTE,
    }:
        return route, None
    plan = _engine_speculative_mtp_serving_plan(
        config,
        request,
        engine=engine,
        sampling=sampling,
        prompts=prompts,
    )
    if check_after_plan:
        route = _speculative_mtp_route_for_request(
            config, request, engine=engine, sampling=sampling, budget_plan=plan,
        )
    if plan is None:
        if route == _SPECULATIVE_MTP_BATCH_ROUTE and _request_speculative_mtp_enabled(request) is not True:
            return route, {"request_mode": "automatic"}
        return route, None
    explicit_requested = _request_speculative_mtp_enabled(request) is True
    plan["request_mode"] = "explicit" if explicit_requested else "automatic"
    plan_reason = str(plan.get("reason") or "")
    if (
        explicit_requested
        and not bool(plan.get("admitted"))
        and (
            plan.get("implementation_key")
            or plan_reason == "mtp_contract_unsupported"
        )
    ):
        raise OpenAIHTTPError(
            501,
            f"requested speculative_mtp cannot execute: {plan_reason}",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative_mtp",
            extra={"hipengine": {"speculative_mtp": {
                "reason": plan_reason,
                "implementation_key": plan.get("implementation_key"),
                "key": plan.get("key"),
            }}},
        )
    defer_physical_group = bool(
        explicit_requested
        and not bool(plan.get("admitted"))
        and plan_reason == "physical_group_not_qualified"
    )
    if explicit_requested and not plan.get("admitted") and not defer_physical_group:
        raise OpenAIHTTPError(
            501,
            f"requested speculative_mtp cannot execute: {plan_reason}",
            error_type="unsupported_feature",
            code="unsupported_feature",
            param="speculative_mtp",
        )
    static_payload = plan.get("static_eligibility")
    static_eligible = bool(
        isinstance(static_payload, Mapping)
        and static_payload.get("eligible") is True
    )
    static_automatic_eligible = bool(
        isinstance(static_payload, Mapping)
        and static_payload.get("automatic_eligible") is True
    )
    plan["static_intent_allowed"] = bool(
        static_eligible
        and (
            explicit_requested
            or (
                route in {
                    _SPECULATIVE_MTP_AUTO_ROUTE,
                    _SPECULATIVE_MTP_BATCH_ROUTE,
                }
                and static_automatic_eligible
            )
        )
    )
    if route == _SPECULATIVE_MTP_BATCH_ROUTE and (
        (
            not bool(plan.get("admitted"))
            and not defer_physical_group
        )
        or (
            not explicit_requested
            and not bool(plan.get("automatic_eligible"))
        )
    ):
        route = _SPECULATIVE_MTP_K0_ROUTE
    return route, plan


@dataclass(frozen=True)
class _DispatchRoute:
    """A request's or group's current route, and what follows from it.

    ``route`` is the reported route. ``decision`` explains it and may carry
    static intent: permission for the resident owner to speculate even though
    this group's prediction is autoregressive. ``engine_route`` accounts for it.
    """

    route: str
    decision: Mapping[str, Any] | None = None

    @property
    def engine_route(self) -> str:
        return _execution_route_for_static_intent(self.route, self.decision)

    @property
    def enters_mtp(self) -> bool:
        return self.engine_route == _SPECULATIVE_MTP_BATCH_ROUTE

    @property
    def speculates(self) -> bool:
        return self.engine_route in {
            _SPECULATIVE_PROVIDER_ROUTE,
            _SPECULATIVE_MTP_BATCH_ROUTE,
            _SPECULATIVE_MTP_AUTO_ROUTE,
        }

    @property
    def joins_ar_cohort(self) -> bool:
        """Whether the ordinary autoregressive cohort may serve this request."""

        return self.route == _SPECULATIVE_MTP_DEFAULT_ROUTE

    @property
    def plain_autoregressive(self) -> bool:
        return self.joins_ar_cohort and not self.enters_mtp

    @property
    def launches_independently(self) -> bool:
        """Whether a resident engine can run this beside other HTTP calls."""

        return self.route in {
            _SPECULATIVE_MTP_DEFAULT_ROUTE,
            _SPECULATIVE_MTP_BATCH_ROUTE,
            _SPECULATIVE_MTP_AUTO_ROUTE,
            _SPECULATIVE_MTP_K0_ROUTE,
        }

    def settled(self, sampling: SamplingParams, *, group_rows: int, engine: Any) -> "_DispatchRoute":
        """Put K0 without static intent on the ordinary autoregressive route.

        No later stage can admit it to MTP, so it belongs in the resident
        engine's concurrent cohort. K0 with static intent still enters the
        provider and keeps its route.
        """

        if self.route != _SPECULATIVE_MTP_K0_ROUTE or self.enters_mtp:
            return self
        return _DispatchRoute(*_resolve_realized_generation_route(
            self.route, group_rows=group_rows, sampling=sampling,
            precomputed_decision=self.decision, engine=engine,
        ))

    def group_key(
        self, prompts: Sequence[PromptInput], breaker: _MTPCircuitBreaker | None,
    ) -> tuple[Any, ...]:
        """What two queued requests must share for one dispatch to serve both."""

        decision = self.decision or {}
        # Availability and success/failure accounting use one scope per
        # dispatch. A longer peer must not replace a shorter request's bucket.
        # K0 without static intent never reaches the breaker, so splitting it
        # by prompt length would only cost batching.
        bucket = None
        if breaker is not None and (
            self.route in {_SPECULATIVE_MTP_BATCH_ROUTE, _SPECULATIVE_MTP_AUTO_ROUTE}
            or decision.get("static_intent_allowed")
        ):
            bucket = breaker.context_bucket(prompts)
        return (
            bucket,
            decision.get("plan_fingerprint") or decision.get("policy_fingerprint"),
            decision.get("static_intent_allowed"),
            # MTP intent is attached once per group from the group's route
            # decision, so a group must not mix intents: coalescing an
            # explicit request with an automatic one would apply one row's
            # intent to the other, either widening automatic policy onto a
            # cell only the explicit request may form or withholding the
            # explicit request's declared cell. The plan fingerprint cannot
            # carry this, because it omits `request_mode`.
            str(decision.get("request_mode") or ""),
        )

    def engine_call(
        self,
        sampling: SamplingParams,
        *,
        thinking_policy: str | None,
        receipt: _MTPDispatch | None,
    ) -> tuple[str, SamplingParams]:
        """Return the engine route and sampling, and record what was enforced.

        Buffered and streamed requests both cross this boundary. Admission has
        already checked that the provider can enforce hard controls; a hint
        policy relaxes the budget only on the MTP route. Generic providers
        receive the original budget, even under hint.
        """

        route = self.engine_route
        sampling = _sampling_for_realized_generation_route(sampling, self.decision)
        sent = sampling
        if route == _SPECULATIVE_MTP_BATCH_ROUTE:
            sent = _mtp_dispatch_sampling(sampling, thinking_policy=thinking_policy)
        if receipt is not None and route in {
            _SPECULATIVE_MTP_BATCH_ROUTE, _SPECULATIVE_PROVIDER_ROUTE,
        }:
            receipt.record(thinking_policy, sampling, sent)
        return route, sent


def _available_dispatch(
    dispatch: _DispatchRoute,
    *,
    requested_route: str,
    breaker: _MTPCircuitBreaker | None,
    engine: Any,
    prompts: Sequence[PromptInput],
    sampling: SamplingParams,
) -> _DispatchRoute:
    """Apply the breaker and operator rollback as they stand now."""

    return _DispatchRoute(*_mtp_unavailable_route_fallback(
        dispatch.route,
        requested_route=requested_route,
        route_decision=dispatch.decision,
        breaker=breaker,
        engine=engine,
        prompts=prompts,
        group_rows=len(prompts),
        output_horizon_tokens=int(sampling.max_tokens),
    ))


def _prepared_stream_dispatch(
    planned: _DispatchRoute,
    *,
    breaker: _MTPCircuitBreaker | None,
    engine: Any,
    prompt: PromptInput,
    sampling: SamplingParams,
) -> _DispatchRoute:
    """Resolve one stream before its headers.

    Streaming reports the route in the done chunk instead of through the
    batcher's batch shape, so an unavailable MTP route has to be resolved here
    to be reported truthfully.
    """

    realized = _DispatchRoute(*_resolve_realized_generation_route(
        planned.route, group_rows=1, sampling=sampling,
        precomputed_decision=planned.decision, engine=engine,
    ))
    return _available_dispatch(
        realized, requested_route=planned.route, breaker=breaker,
        engine=engine, prompts=(prompt,), sampling=sampling,
    )


def _realized_group_dispatch(
    planned: _DispatchRoute,
    *,
    request_plan: Mapping[str, Any] | None,
    coalesced: bool,
    after_split: bool = False,
    breaker: _MTPCircuitBreaker | None,
    engine: Any,
    prompts: Sequence[PromptInput],
    sampling: SamplingParams,
) -> _DispatchRoute:
    """Resolve a queued group at its actual width.

    ``request_plan`` is the plugin plan a coalesced stream was prepared from;
    its ``planned.decision`` is already the singleton result.

    A request still alone may keep its request-time admission when the provider
    returns no plan. A coalesced group may not, and neither may what is left of
    a split one: the provider has refused since that admission was made.
    """

    decision = planned.decision
    coalesced_plan = False
    if planned.route in {
        _SPECULATIVE_MTP_BATCH_ROUTE,
        _SPECULATIVE_MTP_AUTO_ROUTE,
        _SPECULATIVE_MTP_K0_ROUTE,
    }:
        plan = request_plan or decision
        realized = _realized_model_serving_plan(engine, prompts, sampling, plan)
        planned_by_provider = (plan or {}).get("plan_fingerprint") is not None
        coalesced_plan = coalesced and planned_by_provider
        if (
            planned_by_provider
            and (coalesced or after_split)
            and (realized or {}).get("plan_fingerprint") is None
        ):
            coalesced_plan = True
            decision = {
                "admitted": False, "reason": "realized_mtp_plan_unavailable",
                "request_mode": plan.get("request_mode"),
            }
        elif realized is not None:
            decision = realized
    realized_route = _DispatchRoute(*_resolve_realized_generation_route(
        planned.route,
        group_rows=len(prompts),
        sampling=sampling,
        precomputed_decision=decision,
        engine=engine,
        coalesced=coalesced_plan,
    ))
    return _available_dispatch(
        realized_route, requested_route=planned.route, breaker=breaker,
        engine=engine, prompts=prompts, sampling=sampling,
    )
