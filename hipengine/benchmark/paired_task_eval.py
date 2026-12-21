"""Paired task-eval comparison against a reference arm.

Task evals on local hardware are expensive, so small samples need a paired
comparison rather than two independent pass rates.  This module owns the
torch-free accounting: Wilson intervals per arm, exact McNemar p-values and a
matched-pair 95% interval on the row-level difference, strict category grouping,
timeout accounting, token/time ratios and a reference-noise comparison for
repeated reference runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any
import math

KIND = "hipengine_paired_task_eval"
NOISE_KIND = "hipengine_reference_noise"
SCHEMA_VERSION = 1
_Z95 = 1.959963984540054


def wilson_interval(successes: int, total: int, *, z: float = _Z95) -> tuple[float, float]:
    """Wilson score 95% interval for ``successes / total``."""

    n = int(total)
    k = int(successes)
    if n <= 0:
        raise ValueError("total must be positive")
    if k < 0 or k > n:
        raise ValueError("successes must be in 0..total")
    p = k / n
    z2 = float(z) * float(z)
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    margin = float(z) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denominator
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    if low < 1e-15:
        low = 0.0
    if high > 1.0 - 1e-15:
        high = 1.0
    return low, high


def mcnemar_exact_p_value(candidate_only: int, reference_only: int) -> float:
    """Two-sided exact McNemar p-value on discordant row counts."""

    a = int(candidate_only)
    b = int(reference_only)
    if a < 0 or b < 0:
        raise ValueError("discordant counts must be non-negative")
    discordant = a + b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(a, b) + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def _validate_bool(value: Any, *, name: str, row_id: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"row {row_id!r} {name} must be a bool")
    return value


def paired_difference_stats(
    candidate_passes: Sequence[bool],
    reference_passes: Sequence[bool],
    *,
    z: float = _Z95,
) -> dict[str, Any]:
    """Paired row-level difference, exact McNemar p-value and 95% interval."""

    candidate = list(candidate_passes)
    reference = list(reference_passes)
    if len(candidate) != len(reference):
        raise ValueError("candidate and reference pass lists must have the same length")
    for index, value in enumerate(candidate):
        if not isinstance(value, bool):
            raise ValueError(f"candidate pass {index} must be a bool")
    for index, value in enumerate(reference):
        if not isinstance(value, bool):
            raise ValueError(f"reference pass {index} must be a bool")
    n = len(candidate)
    candidate_only = sum(1 for a, b in zip(candidate, reference) if a and not b)
    reference_only = sum(1 for a, b in zip(candidate, reference) if b and not a)
    both_pass = sum(1 for a, b in zip(candidate, reference) if a and b)
    both_fail = n - candidate_only - reference_only - both_pass
    if n == 0:
        return {
            "n": 0,
            "both_pass": 0,
            "both_fail": 0,
            "candidate_only_pass": 0,
            "reference_only_pass": 0,
            "candidate_minus_reference": None,
            "ci95": None,
            "mcnemar_exact_p": 1.0,
            "significant_95": False,
        }
    difference = (candidate_only - reference_only) / n
    variance_of_d = (candidate_only + reference_only) / n - difference * difference
    standard_error = math.sqrt(max(0.0, variance_of_d) / n)
    low = max(-1.0, difference - float(z) * standard_error)
    high = min(1.0, difference + float(z) * standard_error)
    p_value = mcnemar_exact_p_value(candidate_only, reference_only)
    return {
        "n": n,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "candidate_only_pass": candidate_only,
        "reference_only_pass": reference_only,
        "candidate_minus_reference": difference,
        "ci95": [low, high],
        "mcnemar_exact_p": p_value,
        "significant_95": p_value < 0.05,
    }


def _validate_number(value: Any, *, name: str, row_id: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"row {row_id!r} {name} must be a non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"row {row_id!r} {name} must be a finite non-negative number")
    return number


def _median_or_none(values: Sequence[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(median(present)) if present else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator) / float(denominator)


def _arm_stats(rows: Sequence[Mapping[str, Any]], prefix: str) -> dict[str, Any]:
    answered = [row for row in rows if not row[f"{prefix}_timeout"]]
    passes = sum(1 for row in answered if row[f"{prefix}_pass"])
    timeouts = len(rows) - len(answered)
    all_passes = sum(1 for row in rows if row[f"{prefix}_pass"])
    return {
        "rows": len(rows),
        "answered_rows": len(answered),
        "timeouts": timeouts,
        "answered_passes": passes,
        "answered_pass_rate": passes / len(answered) if answered else None,
        "answered_wilson95": (
            list(wilson_interval(passes, len(answered))) if answered else None
        ),
        "all_rows_passes": all_passes,
        "all_rows_pass_rate": all_passes / len(rows) if rows else None,
        "all_rows_wilson95": list(wilson_interval(all_passes, len(rows))) if rows else None,
    }


def _ratio_summary(rows: Sequence[Mapping[str, Any]], numerator_key: str, denominator_key: str) -> dict[str, Any]:
    ratios: list[float] = []
    numerators: list[float] = []
    denominators: list[float] = []
    for row in rows:
        if row["candidate_timeout"] or row["reference_timeout"]:
            continue
        numerator = row.get(numerator_key)
        denominator = row.get(denominator_key)
        if numerator is None or denominator is None or denominator <= 0.0:
            continue
        ratios.append(float(numerator) / float(denominator))
        numerators.append(float(numerator))
        denominators.append(float(denominator))
    return {
        "rows": len(ratios),
        "median": float(median(ratios)) if ratios else None,
        "total_ratio": (
            sum(numerators) / sum(denominators) if denominators and sum(denominators) > 0 else None
        ),
    }


def _decode_speed_median(rows: Sequence[Mapping[str, Any]], prefix: str) -> float | None:
    speeds: list[float] = []
    for row in rows:
        if row[f"{prefix}_timeout"]:
            continue
        tokens = row.get(f"{prefix}_tokens")
        seconds = row.get(f"{prefix}_seconds")
        if tokens is None or seconds is None or seconds <= 0.0:
            continue
        speeds.append(float(tokens) / float(seconds))
    return float(median(speeds)) if speeds else None


def _group_report(rows: Sequence[Mapping[str, Any]], candidate_label: str, reference_label: str) -> dict[str, Any]:
    scored = [row for row in rows if not row["candidate_timeout"] and not row["reference_timeout"]]
    candidate_timeout_only = sum(
        1 for row in rows if row["candidate_timeout"] and not row["reference_timeout"]
    )
    reference_timeout_only = sum(
        1 for row in rows if row["reference_timeout"] and not row["candidate_timeout"]
    )
    both_timeout = sum(
        1 for row in rows if row["candidate_timeout"] and row["reference_timeout"]
    )
    warnings: list[str] = []
    if candidate_timeout_only or reference_timeout_only or both_timeout:
        warnings.append(
            "timeout rows are excluded from paired scoring; report their counts beside accuracy"
        )
    if scored and len(scored) < 20:
        warnings.append(
            f"paired sample has only {len(scored)} scored rows; intervals are wide and descriptive"
        )
    return {
        "rows": len(rows),
        "scored_rows": len(scored),
        "arms": {
            candidate_label: _arm_stats(rows, "candidate"),
            reference_label: _arm_stats(rows, "reference"),
        },
        "paired": paired_difference_stats(
            [bool(row["candidate_pass"]) for row in scored],
            [bool(row["reference_pass"]) for row in scored],
        ),
        "timeouts": {
            "candidate": sum(1 for row in rows if row["candidate_timeout"]),
            "reference": sum(1 for row in rows if row["reference_timeout"]),
            "both": both_timeout,
            "candidate_only": candidate_timeout_only,
            "reference_only": reference_timeout_only,
        },
        "token_ratio": _ratio_summary(scored, "candidate_tokens", "reference_tokens"),
        "time_ratio": _ratio_summary(scored, "candidate_seconds", "reference_seconds"),
        "decode_tok_s_median": {
            candidate_label: _decode_speed_median(scored, "candidate"),
            reference_label: _decode_speed_median(scored, "reference"),
        },
        "warnings": warnings,
    }


def compare_task_eval(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_label: str = "candidate",
    reference_label: str = "reference",
    group_by: str = "category",
) -> dict[str, Any]:
    """Compare paired task-eval rows with a strict category field.

    Required row fields: ``id``, ``candidate_pass``, ``reference_pass`` and the
    ``group_by`` field (default ``category``).  Optional: ``candidate_tokens``,
    ``reference_tokens``, ``candidate_seconds``, ``reference_seconds``,
    ``candidate_timeout``, ``reference_timeout``.  Unknown or missing group
    fields are rejected rather than silently collapsing to one group.
    """

    if not isinstance(candidate_label, str) or not candidate_label.strip():
        raise ValueError("candidate_label must be non-empty")
    if not isinstance(reference_label, str) or not reference_label.strip():
        raise ValueError("reference_label must be non-empty")
    if candidate_label == reference_label:
        raise ValueError("candidate_label and reference_label must differ")
    if not isinstance(group_by, str) or not group_by.strip():
        raise ValueError("group_by must be a non-empty field name")
    if not rows:
        raise ValueError("rows must be non-empty")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"row {index} must be an object")
        if group_by not in raw:
            raise ValueError(
                f"row {index} is missing grouping field {group_by!r}; "
                "refusing to collapse unknown groups"
            )
        group_value = raw.get(group_by)
        if not isinstance(group_value, str) or not group_value.strip():
            raise ValueError(f"row {index} grouping field {group_by!r} must be a non-empty string")
        identifier = str(raw.get("id", "")).strip()
        if not identifier:
            raise ValueError(f"row {index} needs a non-empty id")
        if identifier in seen_ids:
            raise ValueError(f"duplicate row id {identifier!r}")
        seen_ids.add(identifier)
        if "candidate_pass" not in raw or "reference_pass" not in raw:
            raise ValueError(f"row {identifier!r} needs candidate_pass and reference_pass")
        candidate_pass = _validate_bool(
            raw.get("candidate_pass"), name="candidate_pass", row_id=identifier
        )
        reference_pass = _validate_bool(
            raw.get("reference_pass"), name="reference_pass", row_id=identifier
        )
        candidate_timeout = _validate_bool(
            raw.get("candidate_timeout", False), name="candidate_timeout", row_id=identifier
        )
        reference_timeout = _validate_bool(
            raw.get("reference_timeout", False), name="reference_timeout", row_id=identifier
        )
        if candidate_timeout and candidate_pass:
            raise ValueError(f"row {identifier!r} cannot be both candidate_pass and candidate_timeout")
        if reference_timeout and reference_pass:
            raise ValueError(f"row {identifier!r} cannot be both reference_pass and reference_timeout")
        normalized.append(
            {
                "id": identifier,
                group_by: group_value.strip(),
                "candidate_pass": candidate_pass,
                "reference_pass": reference_pass,
                "candidate_timeout": candidate_timeout,
                "reference_timeout": reference_timeout,
                "candidate_tokens": _validate_number(
                    raw.get("candidate_tokens"), name="candidate_tokens", row_id=identifier
                ),
                "reference_tokens": _validate_number(
                    raw.get("reference_tokens"), name="reference_tokens", row_id=identifier
                ),
                "candidate_seconds": _validate_number(
                    raw.get("candidate_seconds"), name="candidate_seconds", row_id=identifier
                ),
                "reference_seconds": _validate_number(
                    raw.get("reference_seconds"), name="reference_seconds", row_id=identifier
                ),
            }
        )
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in normalized:
        groups.setdefault(row[group_by], []).append(row)
    overall = _group_report(normalized, candidate_label, reference_label)
    by_category = {
        category: _group_report(group_rows, candidate_label, reference_label)
        for category, group_rows in sorted(groups.items())
    }
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "candidate": candidate_label,
        "reference": reference_label,
        "group_by": group_by,
        "categories": sorted(groups),
        **overall,
        "by_category": by_category,
    }


def reference_noise_report(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure reference-run flips between two runs of the same rows.

    Each row needs a unique ``id`` and a boolean ``pass`` field.  The paired
    stats treat run A and run B as two arms; ``flipped_rows`` lists ids that
    changed verdict.
    """

    def normalize(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"{label} row {index} must be an object")
            identifier = str(row.get("id", "")).strip()
            if not identifier:
                raise ValueError(f"{label} row {index} needs a non-empty id")
            if identifier in result:
                raise ValueError(f"{label} duplicate row id {identifier!r}")
            result[identifier] = _validate_bool(row.get("pass"), name="pass", row_id=identifier)
        if not result:
            raise ValueError(f"{label} rows must be non-empty")
        return result

    run_a = normalize(rows_a, "run_a")
    run_b = normalize(rows_b, "run_b")
    if set(run_a) != set(run_b):
        missing_a = sorted(set(run_b) - set(run_a))
        missing_b = sorted(set(run_a) - set(run_b))
        raise ValueError(
            f"reference runs cover different ids (missing from A: {missing_a}; missing from B: {missing_b})"
        )
    ids = sorted(run_a)
    paired = paired_difference_stats([run_a[i] for i in ids], [run_b[i] for i in ids])
    flipped = [i for i in ids if run_a[i] != run_b[i]]
    return {
        "kind": NOISE_KIND,
        "schema_version": SCHEMA_VERSION,
        "rows": len(ids),
        "flipped_rows": flipped,
        "flip_count": len(flipped),
        "flip_rate": len(flipped) / len(ids),
        "paired": paired,
    }
