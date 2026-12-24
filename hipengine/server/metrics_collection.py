"""Live engine, KV pool and graph state read for health and metrics."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from hipengine.generation import EngineCommandTimeout, GRAPH_KERNEL_TIME_HISTOGRAM_BUCKETS
from hipengine.server.capability_report import _scheduler_fairness_capability
from hipengine.server.config import ServerConfig
from hipengine.server.engine_probes import _engine_supports_controlled_streaming
from hipengine.server.metrics import (
    _MetricsSnapshot,
    _execution_manifest_metric_values,
    _generation_queue_metric_values,
    _graph_bucket_metric_values,
    _kv_pool_metric_values,
    _nested_mapping,
    _resident_loop_metric_values,
    _scheduler_metric_values,
)
from hipengine.server.speculation_report import _speculative_mtp_capability


def _metrics_mode(raw: str | None) -> str:
    value = "off" if raw is None or raw == "" else str(raw).strip().lower()
    if value not in {"off", "prometheus"}:
        raise ValueError("metrics must be one of: off, prometheus")
    return value


_STATIC_METRIC_SNAPSHOT: Mapping[str, Any] = MappingProxyType({})


def _live_loop_snapshot(engine: Any | None) -> Mapping[str, Any] | None:
    if engine is None:
        return None
    getter = getattr(engine, "live_loop_snapshot", None)
    if not callable(getter):
        return None
    try:
        payload = getter()
    except Exception:
        return None
    return payload if isinstance(payload, Mapping) else None


def _engine_service_health(engine: Any | None) -> dict[str, Any] | None:
    """Return nonblocking service lifetime health for the loaded model, if exposed.

    Two hooks exist in the tree: the engine service publishes
    ``engine_service_health`` and the generator publishes ``service_health``.
    Both are read into one shape so readiness reports the same fields whichever
    hook the loaded model provides. Only an already-loaded generator is
    inspected, so readiness never triggers a lazy model load; an engine with
    neither hook keeps the startup-only contract and reports no service payload.
    """
    if engine is None:
        return None
    for target in (engine, getattr(engine, "_text_generator", None)):
        if target is None:
            continue
        for hook in ("engine_service_health", "service_health"):
            probe = getattr(target, hook, None)
            if not callable(probe):
                continue
            try:
                payload = probe()
            except EngineCommandTimeout:
                # The probe is bounded, so a timeout means a busy driver thread,
                # not a broken service. Readiness keeps answering and loses only
                # its live diagnostics; a real fault reports below.
                return None
            except Exception as exc:
                # An unreadable health probe is not evidence of a usable service.
                # ``serving`` stays unset so readiness reports this through the
                # lifetime-check path, naming the probe's failure, instead of
                # claiming the service shut down cleanly.
                return {
                    "accepting_requests": False,
                    "driver_alive": False,
                    "closing": False,
                    "closed": False,
                    "failure": type(exc).__name__,
                }
            return _normalized_service_health(payload)
    return None


def _engine_service_payload(engine: Any | None) -> Mapping[str, Any] | None:
    """Return the engine-service health payload exactly as the service reports it.

    ``LLM.engine_service_health`` carries the service's own ``status``,
    ``serving`` and ``unhealthy`` fields. Readiness publishes it unchanged under
    ``engine_service`` and keeps the normalized lifetime quartet under
    ``service``; the two answer different questions about the same service.
    """

    if engine is None:
        return None
    getter = getattr(engine, "engine_service_health", None)
    if not callable(getter):
        return None
    try:
        payload = getter()
    except Exception:
        return None
    return payload if isinstance(payload, Mapping) else None


def _normalized_service_health(payload: Any) -> dict[str, Any]:
    data = payload if isinstance(payload, Mapping) else {}
    failure = data.get("failure")
    serving = data.get("serving")
    accepting = data.get("accepting_requests")
    driver_alive = data.get("driver_alive")
    closing = bool(data.get("closing", False))
    closed = bool(data.get("closed", False))
    if accepting is None:
        # The engine-service payload reports one ``serving`` flag instead of the
        # generator's lifetime quartet; treat it as both accept and driver state.
        accepting = bool(serving) if serving is not None else not (closing or closed)
    if driver_alive is None:
        driver_alive = accepting
    unhealthy = data.get("unhealthy")
    return {
        "accepting_requests": bool(accepting),
        "driver_alive": bool(driver_alive),
        "closing": closing,
        "closed": closed,
        "serving": bool(serving) if serving is not None else bool(accepting),
        "unhealthy": dict(unhealthy) if isinstance(unhealthy, Mapping) else None,
        "failure": None if failure is None else str(failure),
    }


def _service_health_accepts_requests(health: Mapping[str, Any] | None) -> bool:
    if health is None:
        return True
    return bool(
        health.get("accepting_requests")
        and health.get("driver_alive")
        and not health.get("closing")
        and not health.get("closed")
        and health.get("failure") is None
    )


def _service_health_diagnostics(health: Mapping[str, Any]) -> list[str]:
    diagnostics = [
        "engine service is not accepting requests; check server logs and restart the server"
    ]
    failure = health.get("failure")
    if failure is not None:
        diagnostics.append(f"engine service failed: {failure}")
    if health.get("closing"):
        diagnostics.append("engine service is closing")
    if health.get("closed"):
        diagnostics.append("engine service is closed")
    if not health.get("driver_alive"):
        diagnostics.append("engine service driver thread is not running")
    return diagnostics


def _mtp_serving_metric(config: ServerConfig | None, engine: Any | None) -> float:
    """Effective MTP serving state for the prometheus gauge (1 enabled / 0 off)."""

    if config is None:
        return 0.0
    return 1.0 if _speculative_mtp_capability(config, engine=engine)["serving_route"] else 0.0


_KV_POOL_STATS_ATTRS = ("kv_pool", "kv_cache_pool", "pool", "kv_pool_stats")


def _metrics_pool_source(
    engine: Any | None,
    *,
    live_snapshot: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Resolve the one KV-pool stats mapping this scrape will normalize."""

    snapshot = live_snapshot if live_snapshot is not None else _STATIC_METRIC_SNAPSHOT
    stats = _kv_pool_stats_object(engine, live_snapshot=snapshot)
    return None if stats is None else _stats_to_mapping(stats)


def _metrics_graph_source(
    engine: Any | None,
    *,
    live_snapshot: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
    """Resolve the live graph bucket snapshot or the engine's stats mapping.

    The second element stays ``None`` when the engine exposes no graph stats
    object, so the owner can distinguish that from an empty stats mapping.
    """

    snapshot = live_snapshot if live_snapshot is not None else _STATIC_METRIC_SNAPSHOT
    live_graph = _nested_mapping(_nested_mapping(snapshot, "runner"), "graph_buckets")
    if live_graph:
        return live_graph, None
    stats = _first_stats_object(
        engine, ("graph_buckets", "graph_bucket_cache", "graph_bucket_stats")
    )
    if stats is None:
        return {}, None
    return {}, _stats_to_mapping(stats)


def _metrics_snapshot(
    *,
    engine: Any | None,
    live_snapshot: Mapping[str, Any],
    generation_batcher: Any | None,
    chat_sessions_active: int | None,
    chat_sessions_pending: int | None,
    max_chat_sessions: int | None,
    config: ServerConfig | None,
) -> _MetricsSnapshot:
    """Collect one scrape's explicit inputs without reading the live loop again."""

    pool = _kv_pool_metric_values(
        _metrics_pool_source(engine, live_snapshot=live_snapshot)
    )
    live_graph, graph_stats = _metrics_graph_source(engine, live_snapshot=live_snapshot)
    graph = _graph_bucket_metric_values(
        live_graph,
        graph_stats,
        kernel_time_buckets=GRAPH_KERNEL_TIME_HISTOGRAM_BUCKETS,
    )
    resident = _resident_loop_metric_values(live_snapshot)
    # The resident normalizer leaves the manifest raw; select its consumed
    # fields before the immutable snapshot so unknown extras never cross.
    resident["last_execution_manifest"] = _execution_manifest_metric_values(
        resident["last_execution_manifest"]
    )
    queue: Mapping[str, Any] | None = None
    if generation_batcher is not None:
        queue = {
            "depth": _call_metric_getter(generation_batcher, "queue_depth"),
            "max_depth": _call_metric_getter(generation_batcher, "max_queue_size"),
            "worker_active": _call_metric_getter(generation_batcher, "active"),
            "active_requests": _call_metric_getter(generation_batcher, "active_requests"),
            "max_active_requests": _call_metric_getter(
                generation_batcher, "max_active_requests"
            ),
        }
    return _MetricsSnapshot(
        resident=resident,
        pool=pool,
        graph=graph,
        queue=_generation_queue_metric_values(queue or {}),
        chat_sessions_active=chat_sessions_active,
        chat_sessions_pending=chat_sessions_pending,
        chat_sessions_max_active=max_chat_sessions,
        mtp_serving=_mtp_serving_metric(config, engine),
        scheduler_fairness=_scheduler_metric_values(
            _scheduler_fairness_capability(
                continuous_decode=_engine_supports_controlled_streaming(engine)
            )
        ),
    )


def _live_pool_metric_values(
    engine: Any | None,
    *,
    live_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    return _kv_pool_metric_values(
        _metrics_pool_source(engine, live_snapshot=live_snapshot)
    )


def _kv_pool_stats_object(
    engine: Any | None,
    *,
    live_snapshot: Mapping[str, Any] | None = None,
) -> Any | None:
    snapshot = live_snapshot if live_snapshot is not None else _live_loop_snapshot(engine)
    runner = _nested_mapping(snapshot, "runner")
    live_pool = runner.get("kv_pool")
    if isinstance(live_pool, Mapping):
        return live_pool
    return _first_stats_object(engine, _KV_POOL_STATS_ATTRS)


def _kv_pool_metric_values_from_stats(stats: Any) -> dict[str, float]:
    return _kv_pool_metric_values(_stats_to_mapping(stats))


def _kv_pool_stream_payload(engine: Any | None) -> dict[str, float] | None:
    stats = _kv_pool_stats_object(engine)
    if stats is None:
        return None
    values = _kv_pool_metric_values_from_stats(stats)
    # Keep the established streaming payload compact and backwards-compatible;
    # readiness and Prometheus expose the independent budget fields.
    return {
        key: value
        for key, value in values.items()
        if key not in {"max_pages", "budget_bytes"}
    }


async def _kv_pool_stream_payload_async(engine: Any | None) -> dict[str, float] | None:
    # Live snapshots are serialized behind GPU work on the engine driver.
    return await asyncio.to_thread(_kv_pool_stream_payload, engine)


def _call_metric_getter(owner: Any, name: str) -> Any:
    value = getattr(owner, name, None)
    return value() if callable(value) else value


def _live_graph_metric_values(
    engine: Any | None,
    *,
    live_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    live_graph, graph_stats = _metrics_graph_source(engine, live_snapshot=live_snapshot)
    return _graph_bucket_metric_values(
        live_graph,
        graph_stats,
        kernel_time_buckets=GRAPH_KERNEL_TIME_HISTOGRAM_BUCKETS,
    )


def _first_stats_object(engine: Any | None, names: Sequence[str]) -> Any | None:
    if engine is None:
        return None
    session = _resident_session_for_engine(engine)
    for owner in (engine, session):
        if owner is None:
            continue
        for name in names:
            candidate = getattr(owner, name, None)
            if candidate is None:
                continue
            stats = getattr(candidate, "stats", candidate)
            return stats() if callable(stats) else stats
    return None


def _stats_to_mapping(stats: Any) -> Mapping[str, Any]:
    if isinstance(stats, Mapping):
        return stats
    to_json = getattr(stats, "to_json_dict", None)
    if callable(to_json):
        data = to_json()
        if isinstance(data, Mapping):
            return data
    keys = (
        "current_bytes",
        "high_water_observed_bytes",
        "current_pages",
        "high_water_observed_pages",
        "grow_events",
        "grow_failures",
        "shrink_events",
        "free_pages",
        "refcounted_pages",
        "pinned_pages",
        "retired_pages",
        "retired_bytes",
        "entries",
        "hits",
        "misses",
        "miss_reasons",
        "kernel_time_histogram_ns",
    )
    return {key: getattr(stats, key) for key in keys if hasattr(stats, key)}


def _resident_session_for_engine(engine: Any) -> Any | None:
    if hasattr(engine, "kv_capacity_estimate"):
        return engine
    generator = getattr(engine, "_text_generator", None)
    if generator is not None:
        session = getattr(generator, "_session", None)
        if session is not None:
            return session
        resident_owner = getattr(generator, "_resident_model_runner", None)
        session = getattr(resident_owner, "_session", None)
        if session is not None:
            return session
    session = getattr(engine, "_session", None)
    if session is not None:
        return session
    return None
