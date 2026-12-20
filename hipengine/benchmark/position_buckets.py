"""Position-bucketed KL/NLL/top-1 summaries for long-context evaluations.

Long-context quality work needs more than one aggregate mean: an engine or
kernel indexing bug often appears as a spike in a middle position bucket or in
one domain, while low-bit weight damage tends to grow smoothly with context.
This module provides the shared, torch-free aggregation half:

* :func:`bucketize_position_rows` groups per-position rows (``position``,
  ``kl``/``kl_topk_nats``, ``nll``/``candidate_nll_nats``, ``top1_equal``,
  optional ``category``/``domain``) into position buckets and per-domain
  summaries, with deterministic percentile bootstrap confidence intervals;
* :func:`compare_window_and_cut` aligns a fresh short cut with the same last
  tokens inside a long window and reports window, cut and delta summaries in
  the same buckets.

The default buckets are half-open ranges ``0-16``, ``16-64``, ``64-256``,
``256-512`` and ``512+``.  Rows are normalized from the naming conventions used
by the teacher-fixture scorer (``kl_topk_nats``, ``candidate_nll_nats``) and
profile comparison (``kl``, ``candidate_teacher_nll``, ``strict_teacher_nll``).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_POSITION_BUCKETS: tuple[tuple[int, int | None], ...] = (
    (0, 16),
    (16, 64),
    (64, 256),
    (256, 512),
    (512, None),
)
DEFAULT_BOOTSTRAP_SAMPLES = 400
DEFAULT_BOOTSTRAP_SEED = 20261221
DEFAULT_CONFIDENCE = 0.95
BOOTSTRAP_METHOD = "percentile_bootstrap"


def _validate_buckets(
    buckets: Sequence[Sequence[int | None]],
) -> tuple[tuple[int, int | None], ...]:
    if not buckets:
        raise ValueError("at least one position bucket is required")
    normalized: list[tuple[int, int | None]] = []
    expected_start = 0
    for index, raw in enumerate(buckets):
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise ValueError(f"bucket {index} must be a (start, end) pair")
        start, end = raw
        if type(start) is not int or start < 0:
            raise ValueError(f"bucket {index} start must be a non-negative integer")
        if end is not None and (type(end) is not int or end <= start):
            raise ValueError(f"bucket {index} end must be greater than start or None")
        if start != expected_start:
            raise ValueError(
                f"buckets must be contiguous from 0; bucket {index} starts at {start}, "
                f"expected {expected_start}"
            )
        if end is None and index != len(buckets) - 1:
            raise ValueError("only the last bucket may have an open end")
        normalized.append((start, end))
        if end is not None:
            expected_start = end
    if normalized[-1][1] is not None:
        raise ValueError("the last position bucket must be open-ended (end=None)")
    return tuple(normalized)


def bucket_label(start: int, end: int | None) -> str:
    return f"{int(start)}+" if end is None else f"{int(start)}-{int(end)}"


def bucket_definition(
    buckets: Sequence[Sequence[int | None]] = DEFAULT_POSITION_BUCKETS,
) -> list[dict[str, Any]]:
    return [
        {"label": bucket_label(start, end), "start": int(start), "end": end}
        for start, end in _validate_buckets(buckets)
    ]


def position_bucket(
    position: int,
    buckets: Sequence[Sequence[int | None]] = DEFAULT_POSITION_BUCKETS,
) -> str:
    """Return the bucket label containing a zero-based token position."""

    if type(position) is not int or position < 0:
        raise ValueError("position must be a non-negative integer")
    for start, end in _validate_buckets(buckets):
        if position >= start and (end is None or position < end):
            return bucket_label(start, end)
    raise ValueError(f"position {position} is outside the bucket definition")


def _optional_float(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric or None") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _optional_token_id(value: Any, *, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return int(value)


def _first_present(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def _normalize_row(row: Mapping[str, Any], *, index: int) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"position row {index} must be an object")
    position = row.get("position")
    if type(position) is not int or position < 0:
        raise ValueError(f"position row {index} needs a non-negative integer position")
    category = _first_present(row, ("category", "domain"))
    category_text = str(category).strip() if category is not None else ""
    if not category_text:
        category_text = "uncategorized"
    sequence = row.get("sequence_id", row.get("request_id"))
    top1_raw = _first_present(row, ("top1_equal", "top1_match"))
    if top1_raw is not None:
        if type(top1_raw) is bool:
            top1_equal: bool | None = top1_raw
        elif top1_raw in (0, 1):
            top1_equal = bool(top1_raw)
        else:
            raise ValueError(f"position row {index} top1_equal must be boolean")
    else:
        top1_equal = None
    normalized = {
        "sequence_id": None if sequence is None else str(sequence),
        "category": category_text,
        "position": int(position),
        "kl": _optional_float(
            _first_present(row, ("kl", "kl_topk_nats", "kl_nats")),
            name=f"position row {index} kl",
        ),
        "kl_delta": _optional_float(
            _first_present(row, ("kl_delta", "delta_kl")),
            name=f"position row {index} kl_delta",
        ),
        "nll": _optional_float(
            _first_present(row, ("nll", "candidate_nll_nats", "candidate_teacher_nll")),
            name=f"position row {index} nll",
        ),
        "reference_nll": _optional_float(
            _first_present(row, ("reference_nll", "reference_nll_nats", "strict_teacher_nll")),
            name=f"position row {index} reference_nll",
        ),
        "nll_delta": _optional_float(
            _first_present(row, ("nll_delta", "delta_nll")),
            name=f"position row {index} nll_delta",
        ),
        "top1_equal": top1_equal,
        "token_id": _optional_token_id(
            _first_present(row, ("token_id", "target_id")), name=f"position row {index} token_id"
        ),
        "teacher_mass": _optional_float(
            row.get("teacher_mass"), name=f"position row {index} teacher_mass"
        ),
    }
    if (
        normalized["nll_delta"] is None
        and normalized["nll"] is not None
        and normalized["reference_nll"] is not None
    ):
        normalized["nll_delta"] = normalized["nll"] - normalized["reference_nll"]
    return normalized


def _normalize_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [_normalize_row(row, index=index) for index, row in enumerate(rows)]


def _bootstrap_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    count = int(values.size)
    if count == 0:
        return {
            "method": BOOTSTRAP_METHOD,
            "confidence": float(confidence),
            "samples": int(samples),
            "seed": int(seed),
            "mean": None,
            "ci_lower": None,
            "ci_upper": None,
        }
    mean = float(values.mean())
    if count == 1:
        lower = upper = mean
    else:
        rng = np.random.default_rng(int(seed))
        means = np.empty(int(samples), dtype=np.float64)
        for index in range(int(samples)):
            means[index] = values[rng.integers(0, count, size=count)].mean()
        alpha = (1.0 - float(confidence)) / 2.0
        lower = float(np.quantile(means, alpha))
        upper = float(np.quantile(means, 1.0 - alpha))
    return {
        "method": BOOTSTRAP_METHOD,
        "confidence": float(confidence),
        "samples": int(samples),
        "seed": int(seed),
        "mean": mean,
        "ci_lower": lower,
        "ci_upper": upper,
    }


def _value_summary(
    values: Sequence[float | None],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence: float,
) -> dict[str, Any] | None:
    present = np.asarray([float(value) for value in values if value is not None], dtype=np.float64)
    if present.size == 0:
        return None
    percentiles = np.percentile(present, (50.0, 90.0, 99.0))
    return {
        "count": int(present.size),
        "mean": float(present.mean()),
        "max": float(present.max()),
        "p50": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p99": float(percentiles[2]),
        "bootstrap_ci": _bootstrap_ci(
            present,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
            confidence=confidence,
        ),
    }


def summarize_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Aggregate normalized per-position rows into one summary block."""

    if not math.isfinite(float(confidence)) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if int(bootstrap_samples) < 1:
        raise ValueError("bootstrap_samples must be positive")
    normalized = _normalize_rows(rows)
    if not normalized:
        return {
            "rows": 0,
            "finite": True,
            "kl": None,
            "kl_delta": None,
            "nll": None,
            "reference_nll": None,
            "nll_delta": None,
            "top1": None,
            "teacher_mass": None,
            "mean_kl": None,
            "max_kl": None,
            "mean_kl_delta": None,
            "mean_nll": None,
            "mean_nll_delta": None,
            "top1_agreement_pct": None,
            "teacher_mass_mean": None,
        }
    top1_values = [row["top1_equal"] for row in normalized if row["top1_equal"] is not None]
    top1 = (
        {
            "count": len(top1_values),
            "matches": int(sum(bool(value) for value in top1_values)),
            "mismatches": int(sum(not bool(value) for value in top1_values)),
            "agreement_pct": float(100.0 * sum(bool(value) for value in top1_values) / len(top1_values)),
        }
        if top1_values
        else None
    )
    masses = [row["teacher_mass"] for row in normalized if row["teacher_mass"] is not None]
    teacher_mass = (
        {
            "count": len(masses),
            "mean": float(np.mean(masses)),
            "min": float(np.min(masses)),
            "max": float(np.max(masses)),
        }
        if masses
        else None
    )
    summaries = {
        name: _value_summary(
            [row[name] for row in normalized],
            bootstrap_samples=int(bootstrap_samples),
            bootstrap_seed=int(bootstrap_seed),
            confidence=float(confidence),
        )
        for name in ("kl", "kl_delta", "nll", "reference_nll", "nll_delta")
    }
    return {
        "rows": len(normalized),
        "finite": True,
        **summaries,
        "top1": top1,
        "teacher_mass": teacher_mass,
        "mean_kl": None if summaries["kl"] is None else summaries["kl"]["mean"],
        "max_kl": None if summaries["kl"] is None else summaries["kl"]["max"],
        "mean_kl_delta": None if summaries["kl_delta"] is None else summaries["kl_delta"]["mean"],
        "mean_nll": None if summaries["nll"] is None else summaries["nll"]["mean"],
        "mean_nll_delta": None if summaries["nll_delta"] is None else summaries["nll_delta"]["mean"],
        "top1_agreement_pct": None if top1 is None else top1["agreement_pct"],
        "teacher_mass_mean": None if teacher_mass is None else teacher_mass["mean"],
    }


def _empty_buckets(
    buckets: tuple[tuple[int, int | None], ...],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence: float,
) -> dict[str, dict[str, Any]]:
    return {
        bucket_label(start, end): summarize_rows(
            [],
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
            confidence=confidence,
        )
        for start, end in buckets
    }


def bucketize_position_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    buckets: Sequence[Sequence[int | None]] = DEFAULT_POSITION_BUCKETS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Group rows into position buckets, overall and per category/domain."""

    normalized_buckets = _validate_buckets(buckets)
    normalized = _normalize_rows(rows)
    grouped: dict[str, list[dict[str, Any]]] = {
        bucket_label(start, end): [] for start, end in normalized_buckets
    }
    by_domain_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in normalized:
        label = position_bucket(row["position"], normalized_buckets)
        grouped[label].append(row)
        domain = row["category"]
        by_domain_rows.setdefault(
            domain,
            {bucket_label(start, end): [] for start, end in normalized_buckets},
        )[label].append(row)
    kwargs = {
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence": float(confidence),
    }
    bucket_summaries = {
        label: summarize_rows(grouped[label], **kwargs)
        for label in grouped
    }
    by_domain = {}
    for domain in sorted(by_domain_rows):
        domain_buckets = by_domain_rows[domain]
        domain_rows = [row for rows in domain_buckets.values() for row in rows]
        by_domain[domain] = {
            "overall": summarize_rows(domain_rows, **kwargs),
            "buckets": {
                label: summarize_rows(domain_buckets[label], **kwargs)
                for label in domain_buckets
            },
        }
    return {
        "rows": len(normalized),
        "overall": summarize_rows(normalized, **kwargs),
        "buckets": bucket_summaries,
        "by_domain": by_domain,
        "buckets_definition": bucket_definition(normalized_buckets),
        "bootstrap": {
            "method": BOOTSTRAP_METHOD,
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence": float(confidence),
        },
    }


def _select_sequence_rows(
    rows: Sequence[Mapping[str, Any]],
    sequence_id: str | None,
    *,
    label: str,
) -> tuple[list[dict[str, Any]], str | None]:
    normalized = _normalize_rows(rows)
    if not normalized:
        raise ValueError(f"{label} rows must not be empty")
    sequence_ids = {row["sequence_id"] for row in normalized}
    if sequence_id is not None:
        selected = [row for row in normalized if row["sequence_id"] == str(sequence_id)]
        if not selected:
            raise ValueError(
                f"{label} sequence {sequence_id!r} not found; available: "
                f"{sorted(str(item) for item in sequence_ids)}"
            )
        return selected, str(sequence_id)
    if len(sequence_ids) > 1:
        raise ValueError(
            f"{label} rows contain multiple sequences; pass the sequence id explicitly"
        )
    return normalized, next(iter(sequence_ids))


def _position_map(rows: Sequence[Mapping[str, Any]], *, label: str) -> dict[int, Mapping[str, Any]]:
    mapping: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        position = int(row["position"])
        if position in mapping:
            raise ValueError(f"{label} rows have duplicate position {position}")
        mapping[position] = row
    return mapping


def compare_window_and_cut(
    window_rows: Sequence[Mapping[str, Any]],
    cut_rows: Sequence[Mapping[str, Any]],
    *,
    window_sequence_id: str | None = None,
    cut_sequence_id: str | None = None,
    cut_offset: int | None = None,
    buckets: Sequence[Sequence[int | None]] = DEFAULT_POSITION_BUCKETS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Compare the same last-N tokens inside a long window and a fresh cut.

    ``cut_offset`` maps a cut position to its window position; when omitted the
    cut is aligned to the window's suffix by maximum position (for example cut
    positions 0..2047 align to window positions 6144..8191).  All cut positions
    must match a window position.
    """

    normalized_buckets = _validate_buckets(buckets)
    window_selected, resolved_window_id = _select_sequence_rows(
        window_rows, window_sequence_id, label="window"
    )
    cut_selected, resolved_cut_id = _select_sequence_rows(
        cut_rows, cut_sequence_id, label="cut"
    )
    window_map = _position_map(window_selected, label="window")
    cut_map = _position_map(cut_selected, label="cut")
    window_positions = sorted(window_map)
    cut_positions = sorted(cut_map)
    if cut_offset is None:
        resolved_offset = int(window_positions[-1]) - int(cut_positions[-1])
    else:
        if type(cut_offset) is not int or cut_offset < 0:
            raise ValueError("cut_offset must be a non-negative integer")
        resolved_offset = int(cut_offset)
    if resolved_offset < 0:
        raise ValueError(
            "cut positions do not align to a window suffix; pass cut_offset explicitly"
        )
    cut_start = cut_positions[0]
    delta_rows: list[dict[str, Any]] = []
    matched_window_positions: list[int] = []
    token_ids_checked = True
    for cut_position in cut_positions:
        window_position = cut_position + resolved_offset
        if window_position not in window_map:
            raise ValueError(
                f"cut position {cut_position} maps to window position "
                f"{window_position}, which is not present"
            )
        window_row = window_map[window_position]
        cut_row = cut_map[cut_position]
        window_token = window_row["token_id"]
        cut_token = cut_row["token_id"]
        if window_token is not None and cut_token is not None:
            if window_token != cut_token:
                raise ValueError(
                    f"window token {window_token} at position {window_position} != "
                    f"cut token {cut_token} at position {cut_position}; "
                    "window-vs-cut must compare the same tokens"
                )
        else:
            token_ids_checked = False
        matched_window_positions.append(window_position)
        relative_position = cut_position - cut_start
        category = cut_row["category"]
        if category == "uncategorized":
            category = window_row["category"]
        window_kl = window_row["kl"]
        cut_kl = cut_row["kl"]
        window_nll = window_row["nll"]
        cut_nll = cut_row["nll"]
        delta_rows.append(
            {
                "sequence_id": resolved_cut_id,
                "category": category,
                "position": int(relative_position),
                "kl_delta": None if window_kl is None or cut_kl is None else window_kl - cut_kl,
                "nll_delta": None if window_nll is None or cut_nll is None else window_nll - cut_nll,
                "window_kl": window_kl,
                "cut_kl": cut_kl,
                "window_nll": window_nll,
                "cut_nll": cut_nll,
                "window_top1_equal": window_row["top1_equal"],
                "cut_top1_equal": cut_row["top1_equal"],
            }
        )
    kwargs = {
        "buckets": normalized_buckets,
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence": float(confidence),
    }
    window_summary = bucketize_position_rows(window_selected, **kwargs)
    cut_summary = bucketize_position_rows(cut_selected, **kwargs)
    delta_summary = bucketize_position_rows(delta_rows, **kwargs)
    return {
        "matched_tokens": len(delta_rows),
        "token_ids_checked": token_ids_checked,
        "same_token_positions": True if token_ids_checked else None,
        "window_sequence_id": resolved_window_id,
        "cut_sequence_id": resolved_cut_id,
        "cut_offset": resolved_offset,
        "window_position_range": [window_positions[0], window_positions[-1]],
        "cut_position_range": [cut_positions[0], cut_positions[-1]],
        "matched_window_position_range": [
            matched_window_positions[0],
            matched_window_positions[-1],
        ],
        "window": window_summary,
        "cut": cut_summary,
        "delta": delta_summary,
        "buckets_definition": bucket_definition(normalized_buckets),
        "bootstrap": {
            "method": BOOTSTRAP_METHOD,
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "confidence": float(confidence),
        },
    }


__all__ = [
    "BOOTSTRAP_METHOD",
    "DEFAULT_BOOTSTRAP_SAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_POSITION_BUCKETS",
    "bucket_definition",
    "bucket_label",
    "bucketize_position_rows",
    "compare_window_and_cut",
    "position_bucket",
    "summarize_rows",
]
