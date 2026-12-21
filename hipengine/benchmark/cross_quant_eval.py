"""Cross-quant teacher-logit scoring on one fixed fixture and engine build.

A publisher's KL/top-1/perplexity number is tied to that publisher's eval set
and engine.  This module provides the shared, torch-free scoring half of a
re-scoring workflow: capture a compact teacher top-k log-probability fixture
once (from a high-precision reference file), then score any number of
candidate quant files through the same engine build on that fixture.

The fixture stores, per scored position, the teacher's true full-vocabulary
top-k log-probabilities (normalized over the full vocabulary before
truncation), the teacher-forced target token for NLL/PPL, and the teacher's
top-k mass.  Scoring reports truncated KL over the teacher's top-k support,
top-1 agreement, PPL, teacher mass, and an optional one-tail-bucket lower
bound.  It never compares a candidate number with a publisher number on
another eval set.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.benchmark.position_buckets import (
    bucketize_position_rows,
    compare_window_and_cut,
)
from hipengine.benchmark.teacher_mass_buckets import (
    DEFAULT_HIGH_MASS_THRESHOLD,
    summarize_teacher_mass_buckets,
)

FIXTURE_KIND = "hipengine_teacher_logit_fixture"
FIXTURE_SCHEMA_VERSION = 1
RESULT_KIND = "hipengine_cross_quant_eval"
RESULT_SCHEMA_VERSION = 1
KL_ESTIMATOR = "truncated_topk_teacher_logprobs"
DEFAULT_TOP_K = 16
SCORED_POSITION_RULE = "row i predicts target_ids[i]; positions i >= from_position are scored"
DEFAULT_SCORING_POSITIONS: dict[str, Any] = {
    "from_position": 0,
    "rule": SCORED_POSITION_RULE,
}


def _log_softmax(row: np.ndarray) -> np.ndarray:
    values = np.asarray(row, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("logits must be nonempty and finite")
    shifted = values - float(values.max())
    return shifted - math.log(float(np.exp(shifted).sum()))


def topk_teacher_row(logits: np.ndarray, top_k: int) -> dict[str, Any]:
    """Return teacher top-k ids/log-probs and the teacher's top-k mass."""

    row = np.asarray(logits, dtype=np.float64).reshape(-1)
    if row.size == 0 or not np.isfinite(row).all():
        raise ValueError("teacher logits must be nonempty and finite")
    if int(top_k) <= 0 or int(top_k) > row.size:
        raise ValueError(f"top_k must be in [1, {row.size}], got {top_k}")
    logp = _log_softmax(row)
    # Deterministic tie order by token id, matching np.argmax's first-max.
    order = np.lexsort((np.arange(row.size), -logp))[: int(top_k)]
    ids = [int(index) for index in order]
    logprobs = [float(logp[index]) for index in order]
    mass = float(sum(math.exp(value) for value in logprobs))
    return {"ids": ids, "logprobs": logprobs, "mass": mass}


def _is_int(value: Any) -> bool:
    return type(value) is int


def _validate_token_ids(
    value: Any, *, name: str, vocab_size: int, nonempty: bool = True
) -> list[int]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{name} must be a {'nonempty ' if nonempty else ''}list of token IDs")
    out = []
    for token in value:
        if not _is_int(token) or token < 0 or token >= vocab_size:
            raise ValueError(f"{name} contains a token ID outside [0, {vocab_size})")
        out.append(int(token))
    return out


def validate_teacher_fixture(fixture: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a compact teacher-logit fixture and return it unchanged."""

    if not isinstance(fixture, Mapping):
        raise ValueError("teacher fixture must be an object")
    if fixture.get("schema") != FIXTURE_SCHEMA_VERSION:
        raise ValueError("teacher fixture schema must be 1")
    if fixture.get("kind") != FIXTURE_KIND:
        raise ValueError(f"teacher fixture kind must be {FIXTURE_KIND!r}")
    if not isinstance(fixture.get("fixture_id"), str) or not fixture["fixture_id"].strip():
        raise ValueError("teacher fixture fixture_id must be a nonempty string")
    vocab_size = fixture.get("vocab_size")
    if not _is_int(vocab_size) or vocab_size <= 0:
        raise ValueError("teacher fixture vocab_size must be a positive integer")
    top_k = fixture.get("top_k")
    if not _is_int(top_k) or top_k <= 0 or top_k > vocab_size:
        raise ValueError(f"teacher fixture top_k must be in [1, {vocab_size}]")
    if fixture.get("kl_estimator") != KL_ESTIMATOR:
        raise ValueError(f"teacher fixture kl_estimator must be {KL_ESTIMATOR!r}")
    eval_set = fixture.get("eval_set")
    if not isinstance(eval_set, Mapping):
        raise ValueError("teacher fixture eval_set must be an object")
    if not isinstance(eval_set.get("name"), str) or not eval_set["name"].strip():
        raise ValueError("teacher fixture eval_set.name must be a nonempty string")
    scoring = eval_set.get("scoring_positions", DEFAULT_SCORING_POSITIONS)
    if not isinstance(scoring, Mapping):
        raise ValueError("eval_set.scoring_positions must be an object")
    from_position = scoring.get("from_position", 0)
    if not _is_int(from_position) or from_position < 0:
        raise ValueError("eval_set.scoring_positions.from_position must be nonnegative")
    if not isinstance(scoring.get("rule"), str) or not scoring["rule"].strip():
        raise ValueError("eval_set.scoring_positions.rule must be a nonempty string")
    sequences = fixture.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("teacher fixture sequences must be a nonempty list")
    seen_ids: set[str] = set()
    for sequence in sequences:
        if not isinstance(sequence, Mapping):
            raise ValueError("teacher fixture sequence must be an object")
        sequence_id = sequence.get("id")
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise ValueError("teacher fixture sequence id must be a nonempty string")
        if sequence_id in seen_ids:
            raise ValueError(f"teacher fixture has duplicate sequence id {sequence_id!r}")
        seen_ids.add(sequence_id)
        if not isinstance(sequence.get("category"), str):
            raise ValueError(f"teacher fixture sequence {sequence_id!r} category must be a string")
        prompt_ids = _validate_token_ids(
            sequence.get("prompt_ids"),
            name=f"{sequence_id}.prompt_ids",
            vocab_size=vocab_size,
        )
        target_ids = _validate_token_ids(
            sequence.get("target_ids"),
            name=f"{sequence_id}.target_ids",
            vocab_size=vocab_size,
        )
        del prompt_ids
        length = len(target_ids)
        if "prompt_mask" in sequence:
            mask = sequence.get("prompt_mask")
            if not isinstance(mask, list) or len(mask) != length:
                raise ValueError(f"{sequence_id}.prompt_mask must have one bool per target")
            if any(not isinstance(flag, bool) for flag in mask):
                raise ValueError(f"{sequence_id}.prompt_mask must contain bools")
        topk_ids = sequence.get("teacher_topk_ids")
        topk_logprobs = sequence.get("teacher_topk_logprobs")
        masses = sequence.get("teacher_mass")
        if not isinstance(topk_ids, list) or len(topk_ids) != length:
            raise ValueError(f"{sequence_id}.teacher_topk_ids must have one row per target")
        if not isinstance(topk_logprobs, list) or len(topk_logprobs) != length:
            raise ValueError(f"{sequence_id}.teacher_topk_logprobs must have one row per target")
        if not isinstance(masses, list) or len(masses) != length:
            raise ValueError(f"{sequence_id}.teacher_mass must have one row per target")
        for row_index, (ids, logprobs, stored_mass) in enumerate(
            zip(topk_ids, topk_logprobs, masses, strict=True)
        ):
            row_name = f"{sequence_id}[{row_index}]"
            if not isinstance(ids, list) or len(ids) != top_k:
                raise ValueError(f"{row_name}.teacher_topk_ids must contain {top_k} IDs")
            if any(not _is_int(token) or token < 0 or token >= vocab_size for token in ids):
                raise ValueError(f"{row_name}.teacher_topk_ids has an out-of-vocabulary ID")
            if len(set(ids)) != top_k:
                raise ValueError(f"{row_name}.teacher_topk_ids contains duplicate IDs")
            if not isinstance(logprobs, list) or len(logprobs) != top_k:
                raise ValueError(f"{row_name}.teacher_topk_logprobs must contain {top_k} values")
            numeric = [float(value) for value in logprobs]
            if any(not math.isfinite(value) for value in numeric):
                raise ValueError(f"{row_name}.teacher_topk_logprobs must be finite")
            if any(value > 1e-6 for value in numeric):
                raise ValueError(f"{row_name}.teacher_topk_logprobs must be log-probabilities <= 0")
            if any(
                numeric[index] + 1e-6 < numeric[index + 1]
                for index in range(len(numeric) - 1)
            ):
                raise ValueError(f"{row_name}.teacher_topk_logprobs must be non-increasing")
            recomputed = float(sum(math.exp(value) for value in numeric))
            if not math.isfinite(recomputed) or recomputed <= 0.0 or recomputed > 1.0 + 1e-5:
                raise ValueError(f"{row_name}.teacher_mass is outside (0, 1]")
            if abs(float(stored_mass) - recomputed) > 1e-5:
                raise ValueError(f"{row_name}.teacher_mass does not match the stored log-probabilities")
    return dict(fixture)


def teacher_fixture_eval_set_sha256(fixture: Mapping[str, Any]) -> str:
    """Canonical hash of the eval set, scored positions and target tokens."""

    validate_teacher_fixture(fixture)
    payload = {
        "fixture_id": fixture["fixture_id"],
        "vocab_size": fixture["vocab_size"],
        "top_k": fixture["top_k"],
        "kl_estimator": fixture["kl_estimator"],
        "eval_set": fixture["eval_set"],
        "sequences": [
            {
                "id": sequence["id"],
                "category": sequence["category"],
                "prompt_ids": sequence["prompt_ids"],
                "target_ids": sequence["target_ids"],
                **(
                    {"prompt_mask": sequence["prompt_mask"]}
                    if "prompt_mask" in sequence
                    else {}
                ),
            }
            for sequence in fixture["sequences"]
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_teacher_fixture(
    sequences: Sequence[Mapping[str, Any]],
    *,
    fixture_id: str,
    description: str,
    eval_set: Mapping[str, Any],
    reference_model: Mapping[str, Any],
    reference_runtime: Mapping[str, Any],
    vocab_size: int,
    top_k: int = DEFAULT_TOP_K,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a compact teacher top-k fixture from full-vocabulary logits."""

    if not _is_int(vocab_size) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if not _is_int(top_k) or top_k <= 0 or top_k > vocab_size:
        raise ValueError(f"top_k must be in [1, {vocab_size}]")
    if not sequences:
        raise ValueError("at least one sequence is required")
    built_sequences = []
    seen: set[str] = set()
    for sequence in sequences:
        sequence_id = str(sequence["id"])
        if not sequence_id or sequence_id in seen:
            raise ValueError(f"duplicate or empty sequence id {sequence_id!r}")
        seen.add(sequence_id)
        prompt_ids = _validate_token_ids(
            list(sequence["prompt_ids"]),
            name=f"{sequence_id}.prompt_ids",
            vocab_size=vocab_size,
        )
        logits = np.asarray(sequence["logits"], dtype=np.float64)
        if logits.ndim != 2 or logits.shape[1] != vocab_size or logits.shape[0] == 0:
            raise ValueError(
                f"{sequence_id}.logits must have shape [rows>0, {vocab_size}], got {logits.shape}"
            )
        if not np.isfinite(logits).all():
            raise ValueError(f"{sequence_id}.logits must be finite")
        topk_ids: list[list[int]] = []
        topk_logprobs: list[list[float]] = []
        masses: list[float] = []
        for row_index in range(logits.shape[0]):
            row = topk_teacher_row(logits[row_index], top_k)
            topk_ids.append(row["ids"])
            topk_logprobs.append(row["logprobs"])
            masses.append(row["mass"])
        if sequence.get("target_ids") is None:
            target_ids = [ids[0] for ids in topk_ids]
        else:
            target_ids = _validate_token_ids(
                list(sequence["target_ids"]),
                name=f"{sequence_id}.target_ids",
                vocab_size=vocab_size,
            )
            if len(target_ids) != logits.shape[0]:
                raise ValueError(f"{sequence_id}.target_ids length must match logits rows")
        built = {
            "id": sequence_id,
            "category": str(sequence.get("category", "uncategorized")),
            "prompt_ids": prompt_ids,
            "target_ids": target_ids,
            "teacher_topk_ids": topk_ids,
            "teacher_topk_logprobs": topk_logprobs,
            "teacher_mass": masses,
        }
        if "prompt_mask" in sequence:
            mask = sequence.get("prompt_mask")
            if not isinstance(mask, list) or len(mask) != len(target_ids):
                raise ValueError(f"{sequence_id}.prompt_mask must have one bool per target")
            if any(not isinstance(flag, bool) for flag in mask):
                raise ValueError(f"{sequence_id}.prompt_mask must contain bools")
            built["prompt_mask"] = list(mask)
        built_sequences.append(built)
    fixture = {
        "schema": FIXTURE_SCHEMA_VERSION,
        "kind": FIXTURE_KIND,
        "fixture_id": str(fixture_id),
        "description": str(description),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "vocab_size": int(vocab_size),
        "top_k": int(top_k),
        "kl_estimator": KL_ESTIMATOR,
        "eval_set": dict(eval_set),
        "reference_model": dict(reference_model),
        "reference_runtime": dict(reference_runtime),
        "sequences": built_sequences,
    }
    validate_teacher_fixture(fixture)
    return fixture


def load_teacher_fixture(path: str | Path) -> dict[str, Any]:
    """Load and validate a teacher-logit fixture JSON file."""

    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_teacher_fixture(fixture)


def _fixture_from_position(fixture: Mapping[str, Any], from_position: int | None) -> int:
    if from_position is not None:
        start = int(from_position)
    else:
        scoring = fixture.get("eval_set", {}).get("scoring_positions", {})
        start = int(scoring.get("from_position", 0))
    if start < 0:
        raise ValueError("from_position must be nonnegative")
    return start


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no scored rows")
    kls = np.asarray([row["kl_topk_nats"] for row in rows], dtype=np.float64)
    nlls = np.asarray([row["candidate_nll_nats"] for row in rows], dtype=np.float64)
    masses = np.asarray([row["teacher_mass"] for row in rows], dtype=np.float64)
    candidate_masses = np.asarray(
        [row["candidate_mass_on_teacher_topk"] for row in rows], dtype=np.float64
    )
    top1_equal = np.asarray([row["top1_equal"] for row in rows], dtype=bool)
    reference_nlls = [row["reference_nll_nats"] for row in rows]
    mean_nll = float(nlls.mean())
    reference_mean_nll = (
        float(np.mean(reference_nlls))
        if all(value is not None for value in reference_nlls)
        else None
    )
    bucketed = [row["kl_bucketed_nats"] for row in rows if row["kl_bucketed_nats"] is not None]
    percentiles = np.percentile(kls, (50.0, 90.0, 99.0))
    return {
        "rows": len(rows),
        "mean_kl_topk_nats": float(kls.mean()),
        "max_kl_topk_nats": float(kls.max()),
        "kl_percentiles": {
            "p50": float(percentiles[0]),
            "p90": float(percentiles[1]),
            "p99": float(percentiles[2]),
        },
        "top1_agreement_pct": float(100.0 * top1_equal.mean()),
        "top1_mismatch_count": int(np.count_nonzero(~top1_equal)),
        "mean_nll_nats": mean_nll,
        "ppl": float(math.exp(mean_nll)),
        "reference_mean_nll_nats": reference_mean_nll,
        "reference_ppl": None if reference_mean_nll is None else float(math.exp(reference_mean_nll)),
        "ppl_ratio": None
        if reference_mean_nll is None
        else float(math.exp(mean_nll - reference_mean_nll)),
        "teacher_mass": {
            "mean": float(masses.mean()),
            "min": float(masses.min()),
            "max": float(masses.max()),
        },
        "candidate_mass_on_teacher_topk_mean": float(candidate_masses.mean()),
        "kl_bucketed_lower_bound_nats": None
        if not bucketed
        else float(np.mean(bucketed)),
        "kl_bucketed_rows": len(bucketed),
    }


def score_teacher_fixture_logits(
    fixture: Mapping[str, Any],
    candidate_logits: Mapping[str, np.ndarray],
    *,
    from_position: int | None = None,
    include_position_rows: bool = False,
    high_teacher_mass_threshold: float = DEFAULT_HIGH_MASS_THRESHOLD,
) -> dict[str, Any]:
    """Score candidate full-vocabulary logits against a teacher fixture.

    In addition to the aggregate metrics, the result carries position-bucketed
    KL/top-1/NLL summaries overall and per category.  ``include_position_rows``
    also returns the raw per-position rows for window-vs-cut diagnostics; keep
    it off for large long-context fixtures where the JSON would be dominated by
    row data.
    """

    validate_teacher_fixture(fixture)
    start = _fixture_from_position(fixture, from_position)
    fixture_ids = [sequence["id"] for sequence in fixture["sequences"]]
    missing = [sequence_id for sequence_id in fixture_ids if sequence_id not in candidate_logits]
    unexpected = sorted(set(candidate_logits) - set(fixture_ids))
    if missing:
        raise ValueError(f"candidate logits missing fixture sequences: {missing}")
    if unexpected:
        raise ValueError(f"candidate logits contain unexpected sequences: {unexpected}")
    vocab_size = int(fixture["vocab_size"])
    all_rows: list[dict[str, Any]] = []
    rows_by_sequence: dict[str, list[dict[str, Any]]] = {}
    by_sequence: dict[str, Any] = {}
    for sequence in fixture["sequences"]:
        sequence_id = sequence["id"]
        target_ids = sequence["target_ids"]
        length = len(target_ids)
        if start >= length:
            raise ValueError(
                f"from_position {start} leaves no scored rows for sequence {sequence_id!r} "
                f"of length {length}"
            )
        logits = np.asarray(candidate_logits[sequence_id], dtype=np.float64)
        if logits.ndim != 2 or logits.shape != (length, vocab_size):
            raise ValueError(
                f"{sequence_id} candidate logits must have shape [{length}, {vocab_size}], "
                f"got {logits.shape}"
            )
        if not np.isfinite(logits).all():
            raise ValueError(f"{sequence_id} candidate logits contain non-finite values")
        sequence_rows = []
        for row_index in range(start, length):
            candidate_lp = _log_softmax(logits[row_index])
            teacher_ids = [int(token) for token in sequence["teacher_topk_ids"][row_index]]
            teacher_lp = np.asarray(
                sequence["teacher_topk_logprobs"][row_index], dtype=np.float64
            )
            teacher_p = np.exp(teacher_lp)
            teacher_mass = float(teacher_p.sum())
            candidate_on_support = candidate_lp[teacher_ids]
            kl_topk = float(np.sum(teacher_p * (teacher_lp - candidate_on_support)))
            target_id = int(target_ids[row_index])
            candidate_nll = -float(candidate_lp[target_id])
            if target_id in teacher_ids:
                reference_nll = -float(teacher_lp[teacher_ids.index(target_id)])
            else:
                reference_nll = None
            candidate_mass = float(np.exp(candidate_on_support).sum())
            teacher_tail = max(0.0, 1.0 - teacher_mass)
            candidate_tail = max(0.0, 1.0 - candidate_mass)
            if teacher_tail > 0.0 and candidate_tail > 0.0:
                kl_bucketed = kl_topk + teacher_tail * (
                    math.log(teacher_tail) - math.log(candidate_tail)
                )
            elif teacher_tail <= 1e-15:
                kl_bucketed = kl_topk
            else:
                kl_bucketed = None
            row = {
                "sequence_id": sequence_id,
                "category": str(sequence.get("category", "uncategorized")),
                "position": row_index,
                "target_id": target_id,
                "kl_topk_nats": kl_topk,
                "candidate_nll_nats": candidate_nll,
                "reference_nll_nats": reference_nll,
                "top1_equal": int(np.argmax(logits[row_index])) == int(teacher_ids[0]),
                "teacher_mass": teacher_mass,
                "candidate_mass_on_teacher_topk": candidate_mass,
                "kl_bucketed_nats": kl_bucketed,
            }
            prompt_mask = sequence.get("prompt_mask")
            if prompt_mask is not None:
                row["is_prompt_token"] = bool(prompt_mask[row_index])
            sequence_rows.append(row)
            all_rows.append(row)
        rows_by_sequence[sequence_id] = sequence_rows
        sequence_summary = _summarize_rows(sequence_rows)
        sequence_buckets = bucketize_position_rows(sequence_rows)
        sequence_summary["position_buckets"] = sequence_buckets["buckets"]
        sequence_summary["position_buckets_by_domain"] = sequence_buckets["by_domain"]
        by_sequence[sequence_id] = sequence_summary
    summary = _summarize_rows(all_rows)
    position_summary = bucketize_position_rows(all_rows)
    summary.update(
        {
            "sequences": len(by_sequence),
            "top_k": int(fixture["top_k"]),
            "kl_estimator": fixture["kl_estimator"],
            "teacher_topk_truncated": True,
            "kl_truncation_note": (
                "KL is computed over the teacher's top-k support only "
                "(teacher log-probabilities normalized over the full vocabulary); "
                "rows outside that support contribute zero to kl_topk_nats. "
                "kl_bucketed_lower_bound_nats adds the single tail bucket when finite."
            ),
            "from_position": start,
            "scored_positions_rule": SCORED_POSITION_RULE,
            "finite": True,
            "position_buckets": position_summary["buckets"],
            "position_buckets_by_domain": position_summary["by_domain"],
            "position_buckets_overall": position_summary["overall"],
            "position_buckets_definition": position_summary["buckets_definition"],
            "position_buckets_bootstrap": position_summary["bootstrap"],
            "by_sequence": by_sequence,
            "teacher_mass_buckets": summarize_teacher_mass_buckets(
                all_rows, high_mass_threshold=high_teacher_mass_threshold
            ),
        }
    )
    if include_position_rows:
        summary["per_position"] = all_rows
    return summary


def compare_window_and_cut_logits(
    fixture: Mapping[str, Any],
    candidate_logits: Mapping[str, np.ndarray],
    *,
    window_sequence_id: str,
    cut_sequence_id: str,
    from_position: int | None = None,
    cut_offset: int | None = None,
) -> dict[str, Any]:
    """Score one candidate and compare a long window with a fresh short cut.

    The fixture must contain both sequences (for example a long window sequence
    and a fresh cut containing the same last-N tokens).  The candidate is
    scored on the full fixture, then the two sequences' per-position rows are
    aligned and compared with :func:`compare_window_and_cut`.
    """

    metrics = score_teacher_fixture_logits(
        fixture,
        candidate_logits,
        from_position=from_position,
        include_position_rows=True,
    )
    rows = metrics["per_position"]
    window_rows = [row for row in rows if row["sequence_id"] == str(window_sequence_id)]
    cut_rows = [row for row in rows if row["sequence_id"] == str(cut_sequence_id)]
    if not window_rows:
        raise ValueError(f"window sequence {window_sequence_id!r} has no scored rows")
    if not cut_rows:
        raise ValueError(f"cut sequence {cut_sequence_id!r} has no scored rows")
    comparison = compare_window_and_cut(
        window_rows,
        cut_rows,
        window_sequence_id=str(window_sequence_id),
        cut_sequence_id=str(cut_sequence_id),
        cut_offset=cut_offset,
    )
    return {
        "window_sequence_id": str(window_sequence_id),
        "cut_sequence_id": str(cut_sequence_id),
        "metrics": metrics,
        "window_cut": comparison,
    }


def file_sha256(path: str | Path, *, chunk_size: int = 8 << 20) -> str:
    """Streaming SHA-256 of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(int(chunk_size)), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_file_identity(path: str | Path) -> dict[str, Any]:
    """Record a quant file's path, size and content hash (or directory manifest)."""

    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return {
            "path": str(resolved),
            "path_type": "file",
            "size_bytes": int(resolved.stat().st_size),
            "sha256": file_sha256(resolved),
        }
    if resolved.is_dir():
        digest = hashlib.sha256()
        file_count = 0
        total_size = 0
        for child in sorted(
            (item for item in resolved.rglob("*") if item.is_file()),
            key=lambda item: str(item.relative_to(resolved)),
        ):
            relative = child.relative_to(resolved).as_posix()
            size = int(child.stat().st_size)
            child_hash = file_sha256(child)
            digest.update(f"{relative}\0{size}\0{child_hash}\n".encode("utf-8"))
            file_count += 1
            total_size += size
        return {
            "path": str(resolved),
            "path_type": "directory",
            "file_count": file_count,
            "size_bytes": total_size,
            "sha256": digest.hexdigest(),
        }
    raise FileNotFoundError(f"model path does not exist: {resolved}")


def _git_output(repo_root: Path, *args: str) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return 127, ""
    return int(completed.returncode), completed.stdout.strip()


def repo_build_identity(repo_root: str | Path) -> dict[str, Any]:
    """Identify the engine build used for every file in one scoring run."""

    root = Path(repo_root).expanduser().resolve()
    head_rc, head = _git_output(root, "rev-parse", "HEAD")
    if head_rc != 0 or not head:
        raise ValueError(f"not a readable git worktree: {root}")
    _, branch = _git_output(root, "branch", "--show-current")
    tracked_rc, tracked = _git_output(
        root, "status", "--porcelain", "--untracked-files=no"
    )
    if tracked_rc != 0:
        raise ValueError(f"could not inspect tracked worktree state: {root}")
    untracked_rc, untracked = _git_output(
        root, "ls-files", "--others", "--exclude-standard"
    )
    if untracked_rc != 0:
        raise ValueError(f"could not inspect untracked worktree state: {root}")
    untracked_lines = [line for line in untracked.splitlines() if line.strip()]
    return {
        "repo_root": str(root),
        "head": head,
        "branch": branch or None,
        "tracked_clean": not bool(tracked.strip()),
        "untracked_count": len(untracked_lines),
    }


__all__ = [
    "DEFAULT_SCORING_POSITIONS",
    "DEFAULT_TOP_K",
    "FIXTURE_KIND",
    "FIXTURE_SCHEMA_VERSION",
    "KL_ESTIMATOR",
    "RESULT_KIND",
    "RESULT_SCHEMA_VERSION",
    "SCORED_POSITION_RULE",
    "build_teacher_fixture",
    "compare_window_and_cut_logits",
    "file_sha256",
    "load_teacher_fixture",
    "model_file_identity",
    "repo_build_identity",
    "score_teacher_fixture_logits",
    "teacher_fixture_eval_set_sha256",
    "topk_teacher_row",
    "validate_teacher_fixture",
]
