"""Per-GPU performance regression baselines and two-strike comparison.

A compact regression check stores a JSON baseline per host and GPU model and compares
fresh best-of-two measurements against it.  Kernel/operator groups use a wider
8% tolerance than end-to-end serving groups (6%) because shared-host noise is
larger on short kernel timings.  A metric that looks worse on the first
measurement is re-measured once; only a metric that is still over tolerance is
reported as a confirmed regression.

The module is torch-free and has no HIP dependency: callers supply the GPU
identity, metric samples, and a measurement callback, which keeps the baseline
format and the two-strike rule testable on CPU-only hosts.
"""

from __future__ import annotations

import json
import math
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "hipengine.perf_regression_baseline.v1"
REPORT_SCHEMA = "hipengine.perf_regression_report.v1"
KERNEL_TOLERANCE = 0.08
E2E_TOLERANCE = 0.06
KIND_TOLERANCES = {"kernel": KERNEL_TOLERANCE, "e2e": E2E_TOLERANCE}
DEFAULT_BASELINE_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "perf-baselines"


class PerfBaselineError(RuntimeError):
    """Invalid baseline/report data or an incompatible measurement."""


def slugify(text: str) -> str:
    """Lowercase ASCII slug used for per-GPU baseline filenames."""

    slug = re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-")
    return slug or "unknown"


def gpu_slug(arch: str, device_name: str | None = None) -> str:
    """Stable filename stem for one GPU architecture/model pair."""

    arch_slug = slugify(arch)
    name_slug = slugify(device_name or "")
    if not name_slug or name_slug in {"unknown", arch_slug}:
        return arch_slug
    if name_slug.startswith(arch_slug + "-"):
        return name_slug
    return f"{arch_slug}-{name_slug}"


def gpu_identity(arch: str, device_name: str | None = None) -> dict[str, Any]:
    """Normalized GPU identity stored beside a baseline."""

    arch_text = str(arch).strip()
    if not arch_text:
        raise PerfBaselineError("GPU architecture must be a non-empty string")
    name_text = str(device_name).strip() if device_name is not None else ""
    if not name_text:
        name_text = arch_text
    return {"arch": arch_text, "device_name": name_text, "slug": gpu_slug(arch_text, name_text)}


def _host_name(host: str | None) -> str:
    name = (platform.node() if host is None else host).strip()
    if not name or slugify(name) == 'unknown':
        raise PerfBaselineError('missing baseline host identity')
    return name


def default_baseline_path(gpu: Mapping[str, Any], *, directory: Path | None = None,
                          host: str | None = None) -> Path:
    """Keep independent physical hosts separate even for identical GPU models."""
    root = DEFAULT_BASELINE_DIR if directory is None else Path(directory)
    return root / slugify(_host_name(host)) / f"{_validate_gpu(gpu)['slug']}.json"


def check_baseline_identity(baseline: Mapping[str, Any], gpu: Mapping[str, Any], *,
                            host: str | None = None) -> None:
    if baseline.get('host') != _host_name(host):
        raise PerfBaselineError('missing or different baseline host; measure a fresh host baseline')
    recorded = _validate_gpu(baseline.get('gpu'))
    if recorded != _validate_gpu(gpu):
        raise PerfBaselineError(f'baseline belongs to {recorded!r}; use a different --baseline path')


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _positive_finite(value: Any, *, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PerfBaselineError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise PerfBaselineError(f"{name} must be positive and finite, got {value!r}")
    return number


def _tolerance_for(kind: str, tolerances: Mapping[str, float] | None) -> float:
    if tolerances is not None and kind in tolerances:
        value = float(tolerances[kind])
    else:
        value = float(KIND_TOLERANCES.get(kind, KERNEL_TOLERANCE))
    if not math.isfinite(value) or value < 0.0:
        raise PerfBaselineError(f"tolerance for {kind!r} must be non-negative and finite")
    return value


def metric_sample(
    *,
    key: str,
    group: str,
    value: float,
    unit: str = "us",
    higher_is_better: bool = False,
    kind: str = "kernel",
    tolerance: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one JSON-safe metric sample."""

    key_text = str(key).strip()
    group_text = str(group).strip()
    if not key_text or not group_text:
        raise PerfBaselineError("metric key and group must be non-empty strings")
    kind_text = str(kind).strip()
    if kind_text not in KIND_TOLERANCES:
        raise PerfBaselineError(f"unknown metric kind {kind_text!r}")
    number = _positive_finite(value, name=f"metric {key_text!r}")
    resolved_tolerance = (
        _tolerance_for(kind_text, None) if tolerance is None else float(tolerance)
    )
    if not math.isfinite(resolved_tolerance) or resolved_tolerance < 0.0:
        raise PerfBaselineError(f"metric {key_text!r} tolerance must be non-negative and finite")
    sample: dict[str, Any] = {
        "key": key_text,
        "group": group_text,
        "value": number,
        "unit": str(unit),
        "higher_is_better": bool(higher_is_better),
        "kind": kind_text,
        "tolerance": resolved_tolerance,
    }
    if metadata:
        sample["metadata"] = dict(metadata)
    return sample


def _validate_metric_entry(key: str, entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise PerfBaselineError(f"baseline metric {key!r} must be an object")
    value = _positive_finite(entry.get("value"), name=f"baseline metric {key!r} value")
    group = str(entry.get("group") or "").strip()
    if not group:
        raise PerfBaselineError(f"baseline metric {key!r} has no group")
    kind = str(entry.get("kind") or "kernel")
    if kind not in KIND_TOLERANCES:
        raise PerfBaselineError(f"baseline metric {key!r} has unknown kind {kind!r}")
    tolerance = entry.get("tolerance", KIND_TOLERANCES[kind])
    tolerance_value = float(tolerance)
    if not math.isfinite(tolerance_value) or tolerance_value < 0.0:
        raise PerfBaselineError(f"baseline metric {key!r} has invalid tolerance")
    normalized = dict(entry)
    normalized.update(
        {
            "key": key,
            "group": group,
            "value": value,
            "unit": str(entry.get("unit") or "us"),
            "higher_is_better": bool(entry.get("higher_is_better", False)),
            "kind": kind,
            "tolerance": tolerance_value,
        }
    )
    return normalized


def _validate_gpu(gpu: Any) -> dict[str, Any]:
    if not isinstance(gpu, Mapping):
        raise PerfBaselineError("baseline gpu must be an object")
    arch = str(gpu.get("arch") or "").strip()
    if not arch:
        raise PerfBaselineError("baseline gpu.arch must be a non-empty string")
    return gpu_identity(arch, str(gpu.get("device_name") or ""))


def _validate_toolchain(toolchain: Any) -> dict[str, str] | None:
    if toolchain is None:
        return None
    if not isinstance(toolchain, Mapping):
        raise PerfBaselineError("baseline toolchain must be an object")
    normalized: dict[str, str] = {}
    for key, value in toolchain.items():
        if value is None:
            continue
        text = str(value).strip()
        if text:
            normalized[str(key)] = text
    return normalized or None


def validate_toolchain(toolchain: Mapping[str, Any] | None) -> dict[str, str]:
    identity = _validate_toolchain(toolchain)
    if not identity or not {'hipcc_version', 'compiler_version'} <= identity.keys():
        raise PerfBaselineError('missing or incomplete toolchain; need hipcc and compiler versions')
    return identity


def toolchain_mismatch(
    baseline_toolchain: Mapping[str, Any] | None,
    current_toolchain: Mapping[str, Any] | None,
) -> dict[str, tuple[str | None, str | None]]:
    """Return toolchain fields whose baseline and current values differ."""

    baseline = validate_toolchain(baseline_toolchain)
    current = validate_toolchain(current_toolchain)
    return {
        key: (baseline.get(key), current.get(key))
        for key in sorted(set(baseline) | set(current))
        if baseline.get(key) != current.get(key)
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    """Read and validate one per-GPU baseline JSON file."""

    baseline_path = Path(path)
    try:
        payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PerfBaselineError(f"cannot read baseline {baseline_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PerfBaselineError(f"baseline {baseline_path} must contain a JSON object")
    if payload.get("schema") != SCHEMA:
        raise PerfBaselineError(
            f"baseline {baseline_path} has schema {payload.get('schema')!r}, expected {SCHEMA!r}"
        )
    gpu = _validate_gpu(payload.get("gpu"))
    raw_metrics = payload.get("metrics")
    if not isinstance(raw_metrics, Mapping):
        raise PerfBaselineError(f"baseline {baseline_path} metrics must be an object")
    metrics = {
        str(key): _validate_metric_entry(str(key), entry)
        for key, entry in raw_metrics.items()
    }
    payload = dict(payload)
    payload["gpu"] = gpu
    payload["metrics"] = metrics
    if "toolchain" in payload:
        toolchain = _validate_toolchain(payload.get("toolchain"))
        if toolchain is None:
            payload.pop("toolchain", None)
        else:
            payload["toolchain"] = toolchain
    return payload


def select_best(
    first: Mapping[str, Mapping[str, Any]],
    second: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Keep the better of two samples per metric key.

    Lower is better for times and higher is better for throughput, as declared
    by each sample's ``higher_is_better`` field.
    """

    selected: dict[str, dict[str, Any]] = {}
    for key in sorted(set(first) | set(second)):
        left = first.get(key)
        right = second.get(key)
        if left is None:
            selected[key] = dict(right)  # type: ignore[arg-type]
            continue
        if right is None:
            selected[key] = dict(left)
            continue
        left_value = _positive_finite(left.get("value"), name=f"sample {key!r}")
        right_value = _positive_finite(right.get("value"), name=f"sample {key!r}")
        higher = bool(left.get("higher_is_better", False))
        choose_left = left_value >= right_value if higher else left_value <= right_value
        selected[key] = dict(left if choose_left else right)
    return selected


def _sample_mapping(samples: Any, *, label: str = "measurements") -> dict[str, dict[str, Any]]:
    if not isinstance(samples, Mapping):
        raise PerfBaselineError(f"{label} must be a mapping keyed by metric key")
    normalized: dict[str, dict[str, Any]] = {}
    for raw_key, raw_sample in samples.items():
        key = str(raw_key)
        if not isinstance(raw_sample, Mapping):
            raise PerfBaselineError(f"{label}[{key!r}] must be an object")
        value = _positive_finite(raw_sample.get("value"), name=f"{label}[{key!r}] value")
        group = str(raw_sample.get("group") or "").strip()
        if not group:
            raise PerfBaselineError(f"{label}[{key!r}] has no group")
        kind = str(raw_sample.get("kind") or "kernel")
        if kind not in KIND_TOLERANCES:
            raise PerfBaselineError(f"{label}[{key!r}] has unknown kind {kind!r}")
        sample = dict(raw_sample)
        sample.update(
            {
                "key": key,
                "group": group,
                "value": value,
                "unit": str(raw_sample.get("unit") or "us"),
                "higher_is_better": bool(raw_sample.get("higher_is_better", False)),
                "kind": kind,
            }
        )
        normalized[key] = sample
    return normalized


def compare_metrics(
    baseline_metrics: Mapping[str, Mapping[str, Any]],
    current_samples: Mapping[str, Mapping[str, Any]],
    *,
    tolerances: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare current samples with baseline metrics.

    ``tolerances`` overrides per-kind limits (``{"kernel": 0.08, "e2e": 0.06}``).
    Metrics present in the baseline but absent from the current run are
    reported as skipped, not failed: a model file that is absent on this host
    skips its serving metrics.
    """

    current = _sample_mapping(current_samples, label="current_samples")
    baseline: dict[str, dict[str, Any]] = {}
    for raw_key, raw_entry in baseline_metrics.items():
        key = str(raw_key)
        baseline[key] = _validate_metric_entry(key, raw_entry)
    rows: dict[str, dict[str, Any]] = {}
    for key in sorted(current):
        sample = current[key]
        kind = sample["kind"]
        tolerance = _tolerance_for(kind, tolerances)
        higher = bool(sample.get("higher_is_better", False))
        base_entry = baseline.get(key)
        if base_entry is None:
            rows[key] = {
                "key": key,
                "group": sample["group"],
                "unit": sample.get("unit", "us"),
                "higher_is_better": higher,
                "kind": kind,
                "baseline": None,
                "current": sample["value"],
                "delta": None,
                "tolerance": tolerance,
                "status": "new",
                "regressed": False,
                "improved": False,
            }
            continue
        base_value = float(base_entry["value"])
        current_value = float(sample["value"])
        delta = current_value / base_value - 1.0
        if higher:
            regressed = delta < -tolerance
            improved = delta > tolerance
        else:
            regressed = delta > tolerance
            improved = delta < -tolerance
        rows[key] = {
            "key": key,
            "group": sample["group"],
            "unit": sample.get("unit", "us"),
            "higher_is_better": higher,
            "kind": kind,
            "baseline": base_value,
            "current": current_value,
            "delta": delta,
            "tolerance": tolerance,
            "status": "regressed" if regressed else ("improved" if improved else "ok"),
            "regressed": bool(regressed),
            "improved": bool(improved),
        }
    skipped = {
        key: {
            "key": key,
            "group": entry["group"],
            "baseline": float(entry["value"]),
            "unit": entry.get("unit", "us"),
        }
        for key, entry in sorted(baseline.items())
        if key not in current
    }
    regressions = [rows[key] for key in sorted(rows) if rows[key]["regressed"]]
    new_metrics = [rows[key] for key in sorted(rows) if rows[key]["status"] == "new"]
    regression_groups = sorted({row["group"] for row in regressions})
    return {
        "rows": rows,
        "regressions": regressions,
        "new_metrics": new_metrics,
        "skipped_metrics": list(skipped.values()),
        "regression_groups": regression_groups,
        "passed": not regressions,
    }


def run_regression_check(
    baseline_metrics: Mapping[str, Mapping[str, Any]],
    measure: Callable[[Sequence[str] | None], Mapping[str, Mapping[str, Any]]],
    *,
    groups: Sequence[str] | None = None,
    tolerances: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run best-of-two measurement and confirm failures with one re-measure.

    ``measure(groups)`` runs each requested group best-of-two and returns a
    mapping keyed by metric key.  On the first pass all selected groups are
    measured.  If any metrics exceed tolerance, only their groups are measured
    once more; a metric is a confirmed regression only when the re-measurement
    is still over tolerance.
    """

    first = _sample_mapping(measure(None if groups is None else tuple(groups)), label="first")
    comparison = compare_metrics(baseline_metrics, first, tolerances=tolerances)
    failing_groups = list(comparison["regression_groups"])
    rows = {key: dict(row) for key, row in comparison["rows"].items()}
    remeasured_groups: list[str] = []
    transient: list[dict[str, Any]] = []
    new_regressions: list[dict[str, Any]] = []
    if failing_groups:
        second = _sample_mapping(measure(tuple(failing_groups)), label="remeasurement")
        remeasured_groups = failing_groups
        final_samples = dict(first)
        final_samples.update(second)
        final_comparison = compare_metrics(
            baseline_metrics, final_samples, tolerances=tolerances
        )
        for key in sorted(rows):
            first_row = rows[key]
            final_row = dict(final_comparison["rows"][key])
            final_row["first_current"] = first_row["current"]
            final_row["first_delta"] = first_row["delta"]
            final_row["remeasured"] = key in second
            if first_row["regressed"] and final_row["regressed"]:
                final_row["confirmed"] = True
                final_row["status"] = "regressed"
            elif first_row["regressed"] and not final_row["regressed"]:
                final_row["confirmed"] = False
                final_row["status"] = "transient"
                transient.append(final_row)
            elif not first_row["regressed"] and final_row["regressed"]:
                final_row["confirmed"] = False
                final_row["status"] = "new_regression"
                new_regressions.append(final_row)
            else:
                final_row["confirmed"] = False
            rows[key] = final_row
        skipped = final_comparison["skipped_metrics"]
        new_metrics = final_comparison["new_metrics"]
    else:
        skipped = comparison["skipped_metrics"]
        new_metrics = comparison["new_metrics"]
        for row in rows.values():
            row["confirmed"] = False
            row["remeasured"] = False
    regressions = [rows[key] for key in sorted(rows) if rows[key].get("confirmed")]
    return {
        "schema": REPORT_SCHEMA,
        "passed": not regressions,
        "rows": rows,
        "regressions": regressions,
        "transient": transient,
        "new_regressions": new_regressions,
        "remeasured_groups": remeasured_groups,
        "new_metrics": new_metrics,
        "skipped_metrics": skipped,
        "measurements": {key: rows[key]["current"] for key in sorted(rows)},
    }


def save_baseline(
    path: str | Path,
    *,
    gpu: Mapping[str, Any],
    samples: Mapping[str, Mapping[str, Any]],
    commit: str | None = None,
    toolchain: Mapping[str, Any] | None = None,
    existing: Mapping[str, Any] | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Merge only comparable rows. Never relabel previous measurements."""

    baseline_path = Path(path)
    identity = _validate_gpu(gpu)
    normalized = _sample_mapping(samples, label="samples")
    previous: dict[str, Any] | None = None
    if existing is not None:
        previous = dict(existing)
    elif baseline_path.exists():
        previous = load_baseline(baseline_path)
    host = _host_name(host)
    recorded_toolchain = validate_toolchain(toolchain)
    if previous is not None:
        check_baseline_identity(previous, identity, host=host)
        if toolchain_mismatch(previous.get('toolchain'), recorded_toolchain):
            raise PerfBaselineError('different baseline toolchain; use a fresh --baseline path')
    now = _now()
    created = (
        str(previous.get("created_at"))
        if previous is not None and previous.get("created_at")
        else now
    )
    metrics: dict[str, dict[str, Any]] = {}
    if previous is not None:
        for key, entry in _sample_mapping(
            previous.get("metrics", {}), label="existing metrics"
        ).items():
            metrics[key] = dict(entry)
    for key, sample in normalized.items():
        metrics[key] = dict(sample)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "gpu": identity,
        "host": host,
        "created_at": created,
        "updated_at": now,
        "commit": commit or (previous.get("commit") if previous is not None else None),
        "tolerances": {
            "kernel": KERNEL_TOLERANCE,
            "e2e": E2E_TOLERANCE,
        },
        "metrics": {key: metrics[key] for key in sorted(metrics)},
    }
    payload['toolchain'] = recorded_toolchain
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
