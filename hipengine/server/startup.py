"""Readiness state, startup probes and the startup summary."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.server.config import ServerConfig, _LOGGER, _server_model_identity
from hipengine.server.engine_probes import (
    _configured_provider_is_loaded,
    _engine_speculative_mtp_callable,
    _engine_speculative_mtp_serving_capability,
    _engine_supports_speculative_mtp,
    _provider_is_automatic,
)
from hipengine.server.metrics import _nested_mapping
from hipengine.server.metrics_collection import (
    _live_loop_snapshot,
    _resident_session_for_engine,
)
from hipengine.server.request_log import _mtp2_context_window_log_fields
from hipengine.server.speculation_report import _speculative_mtp_capability
from hipengine.server.speculation_routing import _candidate_budget_resolution


@dataclass
class _ReadinessState:
    ready: bool
    status: str
    eager_load: bool
    model_loaded: bool
    warmup_complete: bool
    startup_error: dict[str, Any] | None = None
    last_startup_timings: dict[str, float | None] = field(default_factory=dict)
    last_startup_memory: dict[str, Any] = field(default_factory=dict)
    last_startup_checks: dict[str, Any] = field(default_factory=dict)


class StartupFailure(RuntimeError):
    """Eager startup cannot complete, so the server must not keep serving.

    Raised out of the ASGI lifespan after the diagnosis has been recorded and
    logged. Uvicorn turns a lifespan startup exception into a non-zero exit, which
    is the honest signal for a server that has nothing to serve: left running, it
    answers every request with 503 and the reason is only visible in ``/ready``.
    """

    def __init__(self, stage: str, guidance: str, cause: BaseException) -> None:
        super().__init__(f"startup {stage} failed: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.guidance = guidance
        self.cause = cause


def _log_kv_capacity_summary(engine: Any) -> None:
    session = _resident_session_for_engine(engine)
    if session is None:
        return
    estimate = getattr(session, "kv_capacity_estimate", None)
    if estimate is not None:
        model_max = int(getattr(estimate, "model_max_context_tokens", 0) or 0)
        _LOGGER.info(
            "KVCache: storage=%s scale=%s slots=%d max_context_tokens=%d "
            "model_max_context_tokens=%s allocatable_context_tokens=%d requested_kv=%s "
            "metadata=%s total=%s bytes_per_token=%d usable=%s reserve=%s",
            getattr(estimate, "kv_storage_dtype", "unknown"),
            getattr(estimate, "kv_scale_dtype", None) or "none",
            int(getattr(estimate, "max_batch_size", 0) or 0),
            int(getattr(estimate, "requested_context_tokens", 0) or 0),
            "unknown" if model_max <= 0 else str(model_max),
            int(getattr(estimate, "allocatable_context_tokens", 0) or 0),
            _format_bytes(int(getattr(estimate, "requested_kv_bytes", 0) or 0)),
            _format_bytes(int(getattr(estimate, "requested_context_overhead_bytes", 0) or 0)),
            _format_bytes(int(getattr(estimate, "requested_total_bytes", 0) or 0)),
            int(getattr(estimate, "bytes_per_token", 0) or 0),
            _format_bytes(int(getattr(estimate, "usable_bytes", 0) or 0)),
            _format_bytes(int(getattr(estimate, "reserve_bytes", 0) or 0)),
        )
        # INT8 storage is only a remedy when the session is not already using it.
        int8_remedy = not str(getattr(estimate, "kv_storage_dtype", "")).startswith("int8")
        if not bool(getattr(estimate, "fits_requested", True)):
            _LOGGER.warning(
                "KVCache: the requested context (%d tokens) is priced at %s but only %s is "
                "usable; the capacity model fits %d tokens. Long prompts near the "
                "requested context may fail. Lower --max-context-tokens%s.",
                int(getattr(estimate, "requested_context_tokens", 0) or 0),
                _format_bytes(int(getattr(estimate, "requested_total_bytes", 0) or 0)),
                _format_bytes(int(getattr(estimate, "usable_bytes", 0) or 0)),
                int(getattr(estimate, "allocatable_context_tokens", 0) or 0),
                " or use --kv-storage int8_per_token_head" if int8_remedy else "",
            )
        elif model_max > 0 and not bool(getattr(estimate, "fits_model_max", True)):
            _LOGGER.warning(
                "KVCache: the selected context (%d tokens) is the largest that fits in "
                "%s free for %d resident slot(s); model_max_context_tokens=%d needs more "
                "memory. Lower --max-active-requests, %sor pass an explicit "
                "--max-context-tokens.",
                int(getattr(estimate, "requested_context_tokens", 0) or 0),
                _format_bytes(int(getattr(estimate, "usable_bytes", 0) or 0)),
                int(getattr(estimate, "max_batch_size", 0) or 0),
                model_max,
                "use --kv-storage int8_per_token_head, " if int8_remedy else "",
            )
    int8_estimate = getattr(session, "kv_capacity_int8_estimate", None)
    if int8_estimate is None:
        return
    int8_model_max = int(getattr(int8_estimate, "model_max_context_tokens", 0) or 0)
    if int8_model_max > 0 and not bool(getattr(int8_estimate, "fits_model_max", True)):
        _LOGGER.warning(
            "KVCache: int8_per_token_head can fit allocatable_context_tokens=%d, "
            "below model_max_context_tokens=%d",
            int(getattr(int8_estimate, "allocatable_context_tokens", 0) or 0),
            int8_model_max,
        )


def _kv_capacity_estimate_payload(engine: Any | None) -> dict[str, Any] | None:
    if engine is None:
        return None
    session = _resident_session_for_engine(engine)
    estimate = None
    for owner in (session, engine):
        if owner is None:
            continue
        estimate = getattr(owner, "kv_capacity_estimate", None)
        if estimate is not None:
            break
    if estimate is None:
        return None
    payload: dict[str, Any] = {}
    for name in (
        "requested_context_tokens",
        "model_max_context_tokens",
        "allocatable_context_tokens",
        "max_batch_size",
        "requested_kv_bytes",
        "bytes_per_token",
        "usable_bytes",
        "reserve_bytes",
        "fits_model_max",
        "kv_storage_dtype",
        "kv_scale_dtype",
    ):
        if not hasattr(estimate, name):
            continue
        value = getattr(estimate, name)
        if isinstance(value, bool) or value is None:
            payload[name] = value
        elif isinstance(value, (int, float, str)):
            payload[name] = value
    return payload or None


def _selected_device_payload(config: ServerConfig, engine: Any | None = None) -> dict[str, Any]:
    hip_visible = os.environ.get("HIP_VISIBLE_DEVICES")
    rocr_visible = os.environ.get("ROCR_VISIBLE_DEVICES")
    source, visible_devices = _visible_device_selection(
        hip_visible_devices=hip_visible,
        rocr_visible_devices=rocr_visible,
    )
    return {
        "backend": _server_model_identity(config, engine)["backend"],
        "hip_visible_devices": hip_visible,
        "rocr_visible_devices": rocr_visible,
        "visible_devices": visible_devices,
        "selected_visible_device": None if not visible_devices else visible_devices[0],
        "selection_source": source,
    }


def _visible_device_selection(
    *,
    hip_visible_devices: str | None,
    rocr_visible_devices: str | None,
) -> tuple[str | None, list[str]]:
    for source, raw in (
        ("HIP_VISIBLE_DEVICES", hip_visible_devices),
        ("ROCR_VISIBLE_DEVICES", rocr_visible_devices),
    ):
        devices = _parse_visible_devices(raw)
        if devices:
            return source, devices
    return None, []


def _parse_visible_devices(value: str | None) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _prepared_context_tokens(engine: Any) -> int | None:
    session = _resident_session_for_engine(engine)
    if session is None:
        return None
    value = getattr(session, "max_sequence_length", None)
    if value is None:
        return None
    return max(1, int(value))


def _format_bytes(value: int) -> str:
    return f"{int(value) / 1024**3:.2f} GiB"


def _device_memory_snapshot() -> dict[str, Any] | None:
    try:
        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        free_bytes, total_bytes = runtime.mem_get_info()
    except Exception:
        return None
    free = int(free_bytes)
    total = int(total_bytes)
    return {
        "free_bytes": free,
        "total_bytes": total,
        "used_bytes": max(0, total - free),
        "free_gib": round(free / 1024**3, 6),
        "used_gib": round(max(0, total - free) / 1024**3, 6),
    }


def _startup_max_prompt_tokens(max_context_tokens: int | None) -> int | None:
    if max_context_tokens is None:
        return None
    return max(1, int(max_context_tokens) - 1)


def _startup_probe_width_reduction(
    engine: Any, *, width: int, max_prompt_tokens: int = 64,
) -> dict[str, Any] | None:
    """Price a width-N startup probe before running it.

    Each probe slot owns a resident session. Use the backend's temporary-probe
    price when available; otherwise price the full resident context. Multiply
    the per-session price by the concurrent width before allocating.

    Returns ``None`` when the probe should run at the configured width. An engine that
    cannot be priced returns ``None`` too, and so does one whose estimate says no
    session fits at all: a missing or unusable estimate must not silently drop a
    warmup, and the narrow probe is the fallback that speaks for itself.
    """

    estimator = getattr(engine, "resident_capacity_estimate", None)
    if not callable(estimator):
        return None
    try:
        probe_estimator = getattr(engine, "scratch_probe_capacity_estimate", None)
        priced = probe_estimator(max_prompt_tokens=max_prompt_tokens) if callable(probe_estimator) else None
        if priced is not None:
            session_context = int(getattr(priced, "requested_context_tokens", 0) or 0)
        else:
            headroom = estimator(max_batch_size=1, requested_context_tokens=None)
            if headroom is None:
                return None
            session_context = int(getattr(headroom, "allocatable_context_tokens", 0) or 0)
            if session_context <= 0:
                return None
            priced = estimator(max_batch_size=1, requested_context_tokens=session_context)
        if priced is None:
            return None
        per_session_bytes = int(getattr(priced, "requested_total_bytes", 0) or 0)
        usable_bytes = int(getattr(priced, "usable_bytes", 0) or 0)
    except Exception as exc:  # noqa: BLE001 - a pricing failure must not fail startup
        _LOGGER.debug("STARTUP_SCRATCH_PROBE: width preflight unavailable: %s", exc)
        return None
    if per_session_bytes <= 0 or usable_bytes <= 0:
        return None
    required_bytes = per_session_bytes * int(width)
    if required_bytes <= usable_bytes:
        return None
    return {
        "reason": "insufficient_free_memory_for_width",
        "requested_width": int(width),
        "session_context_tokens": session_context,
        "per_session_bytes": per_session_bytes,
        "required_bytes": required_bytes,
        "usable_bytes": usable_bytes,
        "free_bytes": int(getattr(priced, "available_bytes", 0) or 0),
        "reserve_bytes": int(getattr(priced, "reserve_bytes", 0) or 0),
        "detail": (
            f"{int(width)} concurrent sessions need {_format_bytes(required_bytes)} "
            f"against {_format_bytes(usable_bytes)} usable"
        ),
    }


# Tokens the startup speculative warmup generates. Enough for several draft/verify
# cycles, small enough that the warmup stays a startup cost and not a benchmark.
_STARTUP_MTP_SMOKE_MAX_TOKENS = 8
# Words in the warmup prompt, built by repeating ``--eager-load-prompt``. A prompt
# this size exercises the prefill path a real request takes, unlike the 9-token chat
# smoke, without paying a full 512-token prefill at every server start.
_STARTUP_MTP_SMOKE_PROMPT_WORDS = 128


def _startup_mtp_smoke_prompt(eager_load_prompt: str) -> str:
    """A warmup prompt long enough for the speculative route to draft and verify."""

    words = str(eager_load_prompt).split() or ["warmup"]
    repeats = max(1, -(-_STARTUP_MTP_SMOKE_PROMPT_WORDS // len(words)))
    return " ".join(words * repeats)


def _warmup_realized_route(result: Any) -> str | None:
    """The route a completed warmup batch ran, when the batcher reports one.

    The batcher resolves an unavailable speculative route to AR before dispatch, so
    the requested route alone cannot tell an operator whether the speculative path
    was actually warmed.
    """

    shape = getattr(result, "generation_shape", None)
    if not isinstance(shape, Mapping):
        return None
    route = shape.get("route")
    return None if route is None else str(route)


def _record_startup_memory_snapshot(target: dict[str, Any], stage: str) -> dict[str, Any] | None:
    snapshot = _device_memory_snapshot()
    if snapshot is not None:
        target[str(stage)] = snapshot
        _LOGGER.debug(
            "STARTUP_MEMORY_SAMPLE: stage=%s free=%s used=%s total=%s",
            stage,
            _format_bytes(int(snapshot["free_bytes"])),
            _format_bytes(int(snapshot["used_bytes"])),
            _format_bytes(int(snapshot["total_bytes"])),
        )
    return snapshot


def _startup_memory_samples(
    memory: Mapping[str, Any],
    checks: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any]]]:
    samples: list[tuple[str, Mapping[str, Any]]] = []
    for stage, snapshot in memory.items():
        if isinstance(snapshot, Mapping) and "free_bytes" in snapshot and "used_bytes" in snapshot:
            samples.append((str(stage), snapshot))
    scratch = checks.get("scratch_probe")
    if isinstance(scratch, Mapping):
        result = scratch.get("result")
        if isinstance(result, Mapping):
            live_memory = result.get("live_memory")
            if isinstance(live_memory, Mapping) and "free_bytes" in live_memory and "used_bytes" in live_memory:
                inner_stage = str(live_memory.get("stage") or "live")
                samples.append((f"scratch_probe:{inner_stage}", live_memory))
    return samples


def _startup_memory_summary(
    memory: Mapping[str, Any],
    checks: Mapping[str, Any],
) -> dict[str, Any] | None:
    memory_samples = _startup_memory_samples(memory, {})
    samples = _startup_memory_samples(memory, checks)
    if not samples:
        return None
    final_stage, final_snapshot = (memory_samples[-1] if memory_samples else samples[-1])
    peak_stage, peak_snapshot = max(samples, key=lambda item: int(item[1].get("used_bytes", 0) or 0))
    min_free_stage, min_free_snapshot = min(samples, key=lambda item: int(item[1].get("free_bytes", 0) or 0))
    total_bytes = int(final_snapshot.get("total_bytes", 0) or peak_snapshot.get("total_bytes", 0) or 0)
    return {
        "sample_count": len(samples),
        "final_stage": final_stage,
        "final_free_bytes": int(final_snapshot.get("free_bytes", 0) or 0),
        "final_used_bytes": int(final_snapshot.get("used_bytes", 0) or 0),
        "peak_stage": peak_stage,
        "peak_used_bytes": int(peak_snapshot.get("used_bytes", 0) or 0),
        "min_free_stage": min_free_stage,
        "min_free_bytes": int(min_free_snapshot.get("free_bytes", 0) or 0),
        "total_bytes": total_bytes,
    }


def _engine_speculative_mtp_unresolved(engine: Any | None) -> bool:
    """Whether the engine's speculative MTP route is not resolved yet.

    ``LLM`` resolves its text generator - and with it the model's speculative
    capability - during ``prepare``. An engine that already has one is resolved,
    so its answer stands whether it is yes or no. Before that, "no MTP route"
    only means "not known yet", and printing it as ``serving=off`` contradicts
    the line the operator reads once the engine has resolved. Startup calls this
    with an unprepared engine while the model load is still running.
    """

    if engine is None:
        return True
    if _engine_speculative_mtp_callable(engine) is not None:
        return False
    if getattr(engine, "_text_generator", None) is not None:
        return False
    return getattr(engine, "text_generator", None) is None


def _log_pending_mtp_config(config: ServerConfig) -> None:
    """Log the requested MTP policy of a server that has no engine yet.

    Only lazy startup reaches this: the model is not created until the first
    request, so the requested policy, candidate budget, and context window are
    everything that is knowable at startup, and saying so is more useful than
    silence. The resolved line follows once that request prepares the model.
    Eager startup skips the pending form entirely - its engine resolves during
    the same startup, so a pending echo would be a second line that the
    resolved line immediately supersedes.
    """

    _LOGGER.info(
        "EFFECTIVE_MTP: serving=pending engine_supported=unknown "
        "default_enabled=unknown policy=%s thinking=%s "
        "candidate_budget=requested:%s resolved:pending source:pending "
        "mtp2_context_window=env:%s resolved:%s "
        "(pre-resolution: the model is not loaded yet; lazy startup resolves "
        "this when the first request prepares the engine)",
        config.speculative_mtp_serving,
        config.speculative_mtp_thinking,
        config.speculative_candidate_budget,
        *_mtp2_context_window_log_fields(),
    )


def _log_effective_mtp_config(config: ServerConfig, *, engine: Any | None) -> bool:
    """Log the resolved MTP serving state; report whether there was one.

    An engine that exists but has not prepared its generator has no answer yet.
    A pending line for it would carry nothing the operator cannot read from the
    requested values already logged, and the resolved line follows as soon as
    ``prepare`` runs, so this logs nothing and returns ``False`` until then. A
    resolved engine always logs, whether or not it has an MTP route.
    """

    if engine is None or _engine_speculative_mtp_unresolved(engine):
        return False
    capability = _speculative_mtp_capability(config, engine=engine)
    budget = _candidate_budget_resolution(config, engine=engine)
    _LOGGER.info(
        "EFFECTIVE_MTP: serving=%s engine_supported=%s default_enabled=%s policy=%s thinking=%s "
        "candidate_budget=requested:%s resolved:%s source:%s "
        "mtp2_context_window=env:%s resolved:%s",
        "enabled" if capability["serving_route"] else "off",
        _engine_supports_speculative_mtp(engine),
        capability.get("default_enabled", False),
        capability.get("policy", str(config.speculative_mtp_serving)),
        capability.get("thinking_policy", str(config.speculative_mtp_thinking)),
        budget["requested"],
        budget["resolved"],
        budget["source"],
        *_mtp2_context_window_log_fields(),
    )
    _warn_unservable_mtp_budget(config, engine=engine, budget=budget)
    return True


def _warn_unservable_mtp_budget(
    config: ServerConfig,
    *,
    engine: Any | None,
    budget: Mapping[str, Any],
) -> None:
    """Warn when an explicitly enabled MTP server cannot serve its budget.

    An unsupported depth is reported, never silently rewritten: the operator
    asked for it, so the server says which axis the evidence rejected.
    """

    if str(config.speculative_mtp_serving) != "enabled":
        return
    if not _engine_supports_speculative_mtp(engine):
        _LOGGER.warning(
            "EFFECTIVE_MTP: speculative_mtp_serving=enabled but this model/backend "
            "has no speculative MTP route; requests fall back to autoregressive decode"
        )
        return
    plan = _engine_speculative_mtp_serving_capability(engine)
    if plan is None:
        _LOGGER.warning(
            "EFFECTIVE_MTP: speculative_mtp_serving=enabled but no serving plan "
            "resolves for this artifact/physical cell; requests fall back to "
            "autoregressive decode (candidate_budget requested:%s resolved:%s source:%s)",
            budget.get("requested"),
            budget.get("resolved"),
            budget.get("source"),
        )
        return
    if bool(plan.get("admitted")):
        return
    _LOGGER.warning(
        "EFFECTIVE_MTP: speculative_mtp_serving=enabled but the resolved serving "
        "plan refuses this cell (%s); requests fall back to autoregressive decode "
        "(candidate_budget requested:%s resolved:%s source:%s)",
        plan.get("reason"),
        budget.get("requested"),
        budget.get("resolved"),
        budget.get("source"),
    )


def _log_startup_memory_summary(memory: Mapping[str, Any], checks: Mapping[str, Any]) -> None:
    summary = _startup_memory_summary(memory, checks)
    if summary is None:
        return
    _LOGGER.info(
        "STARTUP_MEMORY: final_stage=%s final_free=%s final_used=%s peak_stage=%s peak_used=%s min_free_stage=%s min_free=%s total=%s samples=%d",
        summary["final_stage"],
        _format_bytes(int(summary["final_free_bytes"])),
        _format_bytes(int(summary["final_used_bytes"])),
        summary["peak_stage"],
        _format_bytes(int(summary["peak_used_bytes"])),
        summary["min_free_stage"],
        _format_bytes(int(summary["min_free_bytes"])),
        _format_bytes(int(summary["total_bytes"])),
        int(summary["sample_count"]),
    )


def _speculation_startup_text(
    config: ServerConfig,
    *,
    capability: Mapping[str, Any],
    budget: Mapping[str, Any],
    engine: Any | None,
) -> str:
    """State the route requests will run, not the policy that was configured.

    ``serving_route`` reports that MTP is configured and the engine can serve
    it, which is not a statement that this cell admits.  Reading the resolved
    plan here keeps the startup summary from advertising a route the request
    path refuses -- the operator cannot see that disagreement from the banner.
    An admission no measurement backs is marked, because the depth is real but
    its provenance is not a measurement on this cell.
    """

    if _configured_provider_is_loaded(config, engine):
        use = ("default when idle" if _provider_is_automatic(engine)
               else 'per request, "speculative": true')
        return f"{config.speculative_provider} ({use})"
    if not capability["serving_route"]:
        return f"MTP unavailable (policy {config.speculative_mtp_serving})"
    plan = _engine_speculative_mtp_serving_capability(engine)
    if plan is None or not bool(plan.get("admitted")):
        reason = "unresolved" if plan is None else str(plan.get("reason"))
        return f"MTP unavailable ({reason})"
    status = (
        "MTP enabled"
        if bool(plan.get("automatic_eligible"))
        else f"MTP explicit-only (default AR; {plan.get('reason') or 'automatic_ineligible'})"
    )
    if config.speculative_mtp_serving == "opt_in":
        status = "MTP explicit-only (default AR; policy opt_in)"
    selected = plan.get("selected_candidate_count")
    depth = budget["resolved"] if selected is None else selected
    measured = bool(
        plan.get("evidence_key")
        and plan.get("evidence_fingerprint")
        and plan.get("evidence_artifacts")
    )
    depth_text = "unresolved" if depth is None else str(int(depth))
    suffix = "" if measured else " (unmeasured)"
    return f"{status}, candidate budget {depth_text}{suffix}"


def _log_pretty_startup_summary(
    config: ServerConfig,
    *,
    engine: Any,
    memory: Mapping[str, Any] | None,
    effective_context_tokens: int | None = None,
) -> None:
    """Emit a compact human-facing startup summary after eager preparation.

    ``effective_context_tokens`` is the context the server resolved at
    preparation; it names the context when no resident session is bound at
    summary time (DMS compact serving owns its session per request).
    """

    estimate = _kv_capacity_estimate_payload(engine) or {}
    snapshot = _live_loop_snapshot(engine) or {}
    runner = _nested_mapping(snapshot, "runner")
    pool = _nested_mapping(runner, "kv_pool")
    context = (
        estimate.get("requested_context_tokens")
        or config.max_context_tokens
        or effective_context_tokens
    )
    model_max = estimate.get("model_max_context_tokens")
    storage = estimate.get("kv_storage_dtype") or config.kv_storage
    scale = estimate.get("kv_scale_dtype") or config.kv_scale_dtype
    concurrency = runner.get("max_active_requests")
    budget = pool.get("budget_bytes")
    if budget is None:
        budget = estimate.get("usable_bytes")
    used = None if memory is None else memory.get("final_used_bytes")
    total = None if memory is None else memory.get("total_bytes")

    color = bool(sys.stderr.isatty()) and "NO_COLOR" not in os.environ
    cyan = "\033[36m" if color else ""
    green = "\033[32m" if color else ""
    yellow = "\033[33m" if color else ""
    reset = "\033[0m" if color else ""
    context_text = (
        "unknown"
        if context is None
        else f"{int(context):,}"
        + (f" / {int(model_max):,}" if model_max else "")
    )
    memory_text = (
        "unknown"
        if used is None or total is None
        else f"{_format_bytes(int(used))} / {_format_bytes(int(total))}"
    )
    budget_text = "automatic" if budget is None else _format_bytes(int(budget))
    # The three decisions that decide what a request actually runs: how KV is
    # stored, whether a repeated prefix is reused, and whether speculation is
    # served. A reader must not have to probe /ready to learn any of them.
    prefix_mode = resolve_prefix_cache_mode(config.prefix_cache)
    prefix_block = _nested_mapping(_nested_mapping(snapshot, "runner"), "prefix_cache").get("block_size_tokens")
    if getattr(engine, "reuses_prompts", None) is False:
        prefix_text = "not available for this model"
    elif prefix_mode == "off":
        prefix_text = "off"
    elif prefix_block:
        prefix_text = f"{prefix_mode} ({int(prefix_block)}-token blocks)"
    else:
        prefix_text = prefix_mode
    capability = _speculative_mtp_capability(config, engine=engine)
    budget_resolution = _candidate_budget_resolution(config, engine=engine)
    speculation_text = _speculation_startup_text(
        config,
        capability=capability,
        budget=budget_resolution,
        engine=engine,
    )
    output_text = _dms_output_limit_text(engine, context)
    _LOGGER.info(
        "\n%s%s%s\n"
        "  Model        %s\n"
        "  Context      %s tokens\n"
        "%s"
        "  KV cache     %s (%s scales)\n"
        "  Prefix cache %s\n"
        "  Speculation  %s\n"
        "  Concurrency  %s requests in flight\n"
        "  KV budget    %s\n"
        "  GPU memory   %s used\n"
        "%s%s%s",
        cyan,
        "hipEngine ready",
        reset,
        config.model,
        context_text,
        output_text,
        f"{storage}",
        scale,
        prefix_text,
        speculation_text,
        "automatic" if concurrency is None else str(int(concurrency)),
        budget_text,
        memory_text,
        green,
        "  Ready for requests",
        reset,
    )


def _dms_output_limit_text(engine: Any, context: Any) -> str:
    """Banner line for a server that clamps outputs to its compact DMS store."""

    cap = getattr(engine, "dms_output_token_cap", None)
    if not callable(cap) or not context:
        return ""
    try:
        empty = cap(0)
        half = cap(int(context) // 2)
    except Exception:  # noqa: BLE001 - the banner never fails startup
        return ""
    if empty is None or half is None:
        return ""
    return (
        f"  Output limit {int(empty):,} tokens after a short prompt, "
        f"{int(half):,} after {int(context) // 2:,} (DMS store; max_tokens is clamped)\n"
    )


def _show_model_load_progress(
    model: str,
    *,
    model_size: int | None,
    start_memory: Mapping[str, Any] | None,
    live_memory: Mapping[str, Any] | None,
    interactive: bool,
) -> None:
    """Show an approximate VRAM-backed model-load progress indicator."""

    if live_memory is None:
        _LOGGER.info("MODEL_LOAD: preparing model=%s (GPU usage unavailable)", model)
        return
    used = int(live_memory.get("used_bytes", 0) or 0)
    start_used = 0 if start_memory is None else int(start_memory.get("used_bytes", 0) or 0)
    delta = max(0, used - start_used)
    total = int(live_memory.get("total_bytes", 0) or 0)
    if model_size and model_size > 0:
        ratio = min(1.0, delta / model_size)
        filled = int(ratio * 28)
        bar = "#" * filled + "-" * (28 - filled)
        text = (
            f"MODEL_LOAD: [{bar}] {ratio * 100:5.1f}% "
            f"approx {_format_bytes(delta)}/{_format_bytes(model_size)} "
            f"VRAM {_format_bytes(used)}/{_format_bytes(total)}"
        )
    else:
        text = (
            f"MODEL_LOAD: preparing model={model} "
            f"VRAM {_format_bytes(used)}/{_format_bytes(total)}"
        )
    if interactive:
        print(f"\r{text}", end="", file=sys.stderr, flush=True)
    else:
        _LOGGER.info("%s", text)


def _startup_free_memory_guard(
    *,
    memory: Mapping[str, Any] | None,
    min_free_mib: int | None,
) -> None:
    if min_free_mib is None:
        return
    if memory is None:
        _LOGGER.warning("STARTUP_MEMORY: minimum free-memory guard skipped; HIP memory snapshot unavailable")
        return
    required = max(0, int(min_free_mib)) * 1024**2
    free = int(memory.get("free_bytes", 0) or 0)
    if free < required:
        raise MemoryError(
            f"startup free-memory guard failed: free={_format_bytes(free)} below "
            f"required={_format_bytes(required)}"
        )
