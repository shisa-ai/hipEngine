"""Teacher-mass buckets for teacher-logit KL scoring.

Chat-templated system/user prompt tokens are often loss-masked in post-training:
the teacher is high-entropy there and small perturbations produce large KL that
swamps the confident prose/assistant positions.  This module splits per-position
scoring rows into all positions, high-teacher-mass positions, high-mean-mass
sequences, and optional non-prompt positions when a chat-template mask is
supplied.  It is torch-free and consumes the per-position rows emitted by
``cross_quant_eval.score_teacher_fixture_logits``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import math

KIND = "hipengine_teacher_mass_buckets"
SCHEMA_VERSION = 1
DEFAULT_HIGH_MASS_THRESHOLD = 0.995


def _validate_float(value: Any, *, name: str, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be finite")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _validate_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _bucket_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "rows": 0,
            "mean_kl_topk_nats": None,
            "mean_nll_nats": None,
            "top1_agreement_pct": None,
            "mean_teacher_mass": None,
        }
    kls = [float(row["kl_topk_nats"]) for row in rows]
    masses = [float(row["teacher_mass"]) for row in rows]
    nlls = [row.get("candidate_nll_nats") for row in rows]
    top1s = [row.get("top1_equal") for row in rows]
    nll_values = [float(value) for value in nlls if value is not None]
    top1_values = [bool(value) for value in top1s if value is not None]
    return {
        "rows": len(rows),
        "mean_kl_topk_nats": sum(kls) / len(kls),
        "mean_nll_nats": sum(nll_values) / len(nll_values) if len(nll_values) == len(rows) else None,
        "top1_agreement_pct": (
            100.0 * sum(1 for value in top1_values if value) / len(top1_values)
            if len(top1_values) == len(rows)
            else None
        ),
        "mean_teacher_mass": sum(masses) / len(masses),
    }


def summarize_teacher_mass_buckets(
    rows: Sequence[Mapping[str, Any]],
    *,
    high_mass_threshold: float = DEFAULT_HIGH_MASS_THRESHOLD,
) -> dict[str, Any]:
    """Bucket per-position rows by teacher confidence and optional prompt mask.

    Required row fields: ``sequence_id``, ``teacher_mass``, ``kl_topk_nats``.
    Optional: ``candidate_nll_nats``, ``top1_equal``, ``is_prompt_token``
    (bool).  A sequence enters ``high_mass_sequences`` when its mean
    ``teacher_mass`` is strictly greater than ``high_mass_threshold``; a
    position enters ``high_mass_positions`` when its ``teacher_mass`` is
    strictly greater than the threshold.
    """

    threshold = float(high_mass_threshold)
    if not math.isfinite(threshold) or threshold <= 0.0 or threshold > 1.0:
        raise ValueError("high_mass_threshold must be in (0, 1]")
    if not rows:
        raise ValueError("rows must be non-empty")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"row {index} must be an object")
        sequence_id = str(raw.get("sequence_id", "")).strip()
        if not sequence_id:
            raise ValueError(f"row {index} needs a non-empty sequence_id")
        mass = _validate_float(raw.get("teacher_mass"), name=f"row {index} teacher_mass")
        if mass <= 0.0 or mass > 1.0 + 1e-5:
            raise ValueError(f"row {index} teacher_mass must be in (0, 1]")
        kl = _validate_float(raw.get("kl_topk_nats"), name=f"row {index} kl_topk_nats")
        if kl < -1e-12:
            raise ValueError(f"row {index} kl_topk_nats must be non-negative")
        nll = _validate_float(
            raw.get("candidate_nll_nats"),
            name=f"row {index} candidate_nll_nats",
            allow_none=True,
        )
        top1_raw = raw.get("top1_equal")
        top1 = None if top1_raw is None else _validate_bool(top1_raw, name=f"row {index} top1_equal")
        prompt_raw = raw.get("is_prompt_token")
        prompt = None if prompt_raw is None else _validate_bool(prompt_raw, name=f"row {index} is_prompt_token")
        normalized.append(
            {
                "sequence_id": sequence_id,
                "teacher_mass": mass,
                "kl_topk_nats": max(0.0, kl),
                "candidate_nll_nats": nll,
                "top1_equal": top1,
                "is_prompt_token": prompt,
            }
        )
    high_positions = [row for row in normalized if row["teacher_mass"] > threshold]
    low_positions = [row for row in normalized if row["teacher_mass"] <= threshold]
    by_sequence_rows: dict[str, list[dict[str, Any]]] = {}
    for row in normalized:
        by_sequence_rows.setdefault(row["sequence_id"], []).append(row)
    sequence_mean_mass = {
        sequence_id: sum(row["teacher_mass"] for row in group) / len(group)
        for sequence_id, group in by_sequence_rows.items()
    }
    high_sequences = sorted(
        sequence_id for sequence_id, mean_mass in sequence_mean_mass.items() if mean_mass > threshold
    )
    high_sequence_rows = [
        row for sequence_id in high_sequences for row in by_sequence_rows[sequence_id]
    ]
    by_sequence = {
        sequence_id: {
            "rows": len(group),
            "mean_teacher_mass": sequence_mean_mass[sequence_id],
            "high_mass_sequence": sequence_mean_mass[sequence_id] > threshold,
            **_bucket_metrics(group),
        }
        for sequence_id, group in sorted(by_sequence_rows.items())
    }
    prompt_rows = [row for row in normalized if row["is_prompt_token"] is True]
    non_prompt_rows = [row for row in normalized if row["is_prompt_token"] is False]
    unmasked_rows = sum(1 for row in normalized if row["is_prompt_token"] is None)
    result: dict[str, Any] = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "high_mass_threshold": threshold,
        "bucket_definitions": {
            "high_mass_positions": "teacher_mass > high_mass_threshold",
            "high_mass_sequences": "sequence mean teacher_mass > high_mass_threshold",
            "prompt_masked_positions": "is_prompt_token is False; present when rows carry a mask",
        },
        "all_positions": _bucket_metrics(normalized),
        "high_mass_positions": _bucket_metrics(high_positions),
        "low_mass_positions": _bucket_metrics(low_positions),
        "high_mass_sequences": {
            "sequence_ids": high_sequences,
            **_bucket_metrics(high_sequence_rows),
        },
        "by_sequence": by_sequence,
        "prompt_mask": None,
    }
    if any(row["is_prompt_token"] is not None for row in normalized):
        result["prompt_mask"] = {
            "prompt_positions": _bucket_metrics(prompt_rows),
            "non_prompt_positions": _bucket_metrics(non_prompt_rows),
            "unmasked_rows": unmasked_rows,
        }
    return result
