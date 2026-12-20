"""Operator-gate soak helpers: record per-check margins and estimate failure tails.

A fixed-shape operator gate answers "did these inputs pass?".  A soak answers
"how close did they come, and what is the chance a fresh run fails?".  This
module is the reusable, torch-free part of that measurement:

* :func:`margin_record` records one check's metric/bound pair and normalized
  margin (``value / bound``);
* :func:`summarize_margins` reports the tightest margin, observed failures and
  a per-check/per-run failure probability with a confidence interval.  With
  observed failures it uses the empirical binomial rate (Wilson interval); with
  zero failures it fits an exponential tail to the upper margin excesses and
  bootstraps the placement/input-level estimate.

Callers must supply fresh, seeded inputs and an independent oracle (the
existing fixed-shape gate or a float64 reference); this module never calls a
candidate as its own oracle.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_CONFIDENCE = 0.95
DEFAULT_TAIL_QUANTILE = 0.8
DEFAULT_MIN_TAIL_EXCEEDANCES = 5
DEFAULT_BOOTSTRAP_SAMPLES = 400
DEFAULT_BOOTSTRAP_SEED = 20261221


def margin_record(
    case_id: str,
    metric: str,
    value: float,
    bound: float,
    *,
    shape: Sequence[int] | None = None,
    seed: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record one operator check and its normalized margin ``value / bound``."""

    number = float(value)
    limit = float(bound)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError("operator check value must be finite and non-negative")
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("operator check bound must be finite and positive")
    margin = number / limit
    return {
        "case_id": str(case_id),
        "metric": str(metric),
        "value": number,
        "bound": limit,
        "margin": margin,
        "passed": number <= limit,
        "shape": [int(v) for v in shape] if shape is not None else None,
        "seed": None if seed is None else int(seed),
        "metadata": dict(metadata or {}),
    }


def _validate_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if not records:
        raise ValueError("at least one operator check record is required")
    validated = []
    for index, record in enumerate(records):
        margin = float(record["margin"])
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError(f"record {index} has a non-finite or negative margin")
        validated.append(record)
    return validated


def _per_run_probability(p_check: float, checks_per_run: int) -> float:
    if checks_per_run < 1:
        raise ValueError("checks_per_run must be positive")
    if p_check <= 0.0:
        return 0.0
    if p_check >= 1.0:
        return 1.0
    return -math.expm1(checks_per_run * math.log1p(-p_check))


def _wilson_interval(failures: int, checks: int, confidence: float) -> tuple[float, float]:
    if checks <= 0:
        raise ValueError("checks must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = failures / checks
    denominator = 1.0 + z * z / checks
    center = (p + z * z / (2.0 * checks)) / denominator
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * checks)) / checks) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _quantile(ordered: Sequence[float], probability: float) -> float:
    if not ordered:
        raise ValueError("cannot take a quantile of an empty sequence")
    position = (len(ordered) - 1) * probability
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _auto_tail_threshold(
    margins: Sequence[float],
    *,
    tail_quantile: float,
    min_exceedances: int,
) -> float:
    ordered = sorted(margins)
    n = len(ordered)
    if n < 2:
        return ordered[0]
    if not 0.0 <= tail_quantile < 1.0:
        raise ValueError("tail_quantile must be in [0, 1)")
    min_count = min(max(1, int(min_exceedances)), n - 1)
    q_index = min(n - 1, max(0, int(math.floor(tail_quantile * (n - 1)))))
    index = min(q_index, n - min_count - 1)
    threshold = ordered[index]
    if not any(value > threshold for value in margins):
        lower = [value for value in ordered if value < ordered[-1]]
        if lower:
            threshold = lower[-1]
    return float(threshold)


def _exponential_tail(
    margins: Sequence[float],
    threshold: float,
) -> dict[str, Any] | None:
    exceedances = [value - threshold for value in margins if value > threshold]
    if not exceedances:
        return None
    mean_excess = sum(exceedances) / len(exceedances)
    if mean_excess <= 0.0:
        return None
    fraction = len(exceedances) / len(margins)
    if threshold >= 1.0:
        p_check = fraction
    else:
        p_check = fraction * math.exp(-(1.0 - threshold) / mean_excess)
    return {
        "p_check": min(1.0, max(0.0, p_check)),
        "threshold": threshold,
        "exceedances": len(exceedances),
        "mean_excess": mean_excess,
        "rate": 1.0 / mean_excess,
    }


def _bootstrap_zero_failure_interval(
    margins: Sequence[float],
    *,
    threshold: float,
    checks_per_run: int,
    confidence: float,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = random.Random(int(seed))
    n = len(margins)
    estimates = []
    for _ in range(int(samples)):
        resampled = [margins[rng.randrange(n)] for _ in range(n)]
        fit = _exponential_tail(resampled, threshold)
        p_check = 0.0 if fit is None else fit["p_check"]
        estimates.append(_per_run_probability(p_check, checks_per_run))
    estimates.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = max(0, min(len(estimates) - 1, int(math.floor(alpha * len(estimates)))))
    high_index = max(
        0,
        min(
            len(estimates) - 1,
            int(math.ceil((1.0 - alpha) * len(estimates))) - 1,
        ),
    )
    return estimates[low_index], estimates[high_index], _per_run_probability(
        0.0, checks_per_run
    )


def summarize_margins(
    records: Sequence[Mapping[str, Any]],
    *,
    checks_per_run: int = 1,
    confidence: float = DEFAULT_CONFIDENCE,
    tail_threshold: float | None = None,
    tail_quantile: float = DEFAULT_TAIL_QUANTILE,
    min_tail_exceedances: int = DEFAULT_MIN_TAIL_EXCEEDANCES,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    include_records: bool = False,
) -> dict[str, Any]:
    """Summarize operator check margins and estimate per-run failure risk."""

    validated = _validate_records(records)
    if int(checks_per_run) < 1:
        raise ValueError("checks_per_run must be positive")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if int(bootstrap_samples) < 1:
        raise ValueError("bootstrap_samples must be positive")
    checks = len(validated)
    margins = [float(record["margin"]) for record in validated]
    failures = sum(
        1
        for record in validated
        if not bool(record.get("passed", float(record["margin"]) <= 1.0))
        or float(record["margin"]) > 1.0
    )
    tightest = max(validated, key=lambda record: float(record["margin"]))
    ordered = sorted(margins)

    if failures:
        method = "empirical_binomial"
        p_check = failures / checks
        p_check_low, p_check_high = _wilson_interval(
            failures, checks, float(confidence)
        )
        per_check = {
            "point": p_check,
            "ci_lower": p_check_low,
            "ci_upper": p_check_high,
        }
        per_run = {
            "point": _per_run_probability(p_check, int(checks_per_run)),
            "ci_lower": _per_run_probability(p_check_low, int(checks_per_run)),
            "ci_upper": _per_run_probability(p_check_high, int(checks_per_run)),
        }
        tail: dict[str, Any] = {
            "method": method,
            "available": False,
            "threshold": None,
            "exceedances": 0,
            "mean_excess": None,
            "rate": None,
        }
    else:
        if tail_threshold is None:
            threshold = _auto_tail_threshold(
                margins,
                tail_quantile=float(tail_quantile),
                min_exceedances=int(min_tail_exceedances),
            )
        else:
            threshold = float(tail_threshold)
            if not math.isfinite(threshold):
                raise ValueError("tail_threshold must be finite")
        fit = _exponential_tail(margins, threshold)
        if fit is None:
            method = "zero_failure_bound"
            alpha = (1.0 - float(confidence)) / 2.0
            p_check_low = 0.0
            p_check_high = 1.0 - alpha ** (1.0 / checks)
            p_check = 0.0
            per_check = {
                "point": p_check,
                "ci_lower": p_check_low,
                "ci_upper": p_check_high,
            }
            per_run = {
                "point": _per_run_probability(p_check, int(checks_per_run)),
                "ci_lower": _per_run_probability(p_check_low, int(checks_per_run)),
                "ci_upper": _per_run_probability(p_check_high, int(checks_per_run)),
            }
            tail = {
                "method": method,
                "available": False,
                "threshold": threshold,
                "exceedances": 0,
                "mean_excess": None,
                "rate": None,
            }
        else:
            method = "exponential_tail"
            p_check = float(fit["p_check"])
            low, high, _ = _bootstrap_zero_failure_interval(
                margins,
                threshold=threshold,
                checks_per_run=int(checks_per_run),
                confidence=float(confidence),
                samples=int(bootstrap_samples),
                seed=int(bootstrap_seed),
            )
            per_check = {
                "point": p_check,
                "ci_lower": max(0.0, min(p_check, low)),
                "ci_upper": max(p_check, high),
            }
            per_run = {
                "point": _per_run_probability(p_check, int(checks_per_run)),
                "ci_lower": low,
                "ci_upper": high,
            }
            tail = {
                "method": method,
                "available": True,
                "threshold": threshold,
                "exceedances": int(fit["exceedances"]),
                "mean_excess": float(fit["mean_excess"]),
                "rate": float(fit["rate"]),
            }

    result: dict[str, Any] = {
        "checks": checks,
        "failures": failures,
        "passed": failures == 0,
        "closest_margin": float(tightest["margin"]),
        "closest_case_id": tightest["case_id"],
        "closest_metric": tightest["metric"],
        "closest_value": float(tightest["value"]),
        "closest_bound": float(tightest["bound"]),
        "margin_quantiles": {
            "min": ordered[0],
            "median": statistics.median(ordered),
            "p80": _quantile(ordered, 0.8),
            "p90": _quantile(ordered, 0.9),
            "max": ordered[-1],
        },
        "checks_per_run": int(checks_per_run),
        "confidence": float(confidence),
        "method": method,
        "tail": tail,
        "per_check_failure_probability": per_check,
        "per_run_failure_probability": per_run,
        "bootstrap_samples": int(bootstrap_samples) if method == "exponential_tail" else 0,
    }
    if include_records:
        result["records"] = [dict(record) for record in validated]
    return result


__all__ = [
    "DEFAULT_BOOTSTRAP_SAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_MIN_TAIL_EXCEEDANCES",
    "DEFAULT_TAIL_QUANTILE",
    "margin_record",
    "summarize_margins",
]
